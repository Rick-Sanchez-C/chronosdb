//! Append-only write-ahead log (`wal.log`, `CKCM`) with strict open and crash recovery (`US-02`, `US-06`).

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::path::Path;

use crc32c::crc32c;

use crate::error::{ChronosError, Result};
use crate::segment::{
    read_exact_at, stream_crc32c_at, sync_dir, validate_pred_chain_depth, SegBlockEntry,
    SegSmallEntry, SegSummaryEntry, SegViewEntry, MAX_SMALL_NAME_BYTES,
};
use crate::summary::{TensorSummary, SUMMARY_RECORD_LEN_V2};
use crate::types::{
    TensorClass, MAGIC_BLOCK, MAGIC_COMMIT, MAGIC_SMALL, MAGIC_SUMMARY, MAGIC_VIEW,
};
use crate::view::{ViewHeader, VIEW_HEADER_LEN_V2};
use crate::wire::{
    BlockHeader, ByteCursor, SmallRecord, BLOCK_HEADER_LEN_V2, SMALL_HEADER_LEN_V2, WIRE_VERSION_V3,
};

/// Canonical WAL filename inside a v3 series directory.
pub const WAL_FILENAME: &str = "wal.log";
/// Fixed header byte length of a v3 `CKCM` WAL commit record.
pub const COMMIT_HEADER_LEN_V3: u32 = 68;
/// Backwards-named alias kept for crate re-export ergonomics.
pub const COMMIT_HEADER_LEN_V2: u32 = COMMIT_HEADER_LEN_V3;

/// `CKCM` v3 commit flag bits persisting online batch state across crashes.
pub const COMMIT_FLAG_FORCE_NEXT_BATCH_RESET: u16 = 1 << 0;
pub const COMMIT_FLAG_EMA_NEEDS_RESEED: u16 = 1 << 1;
pub const COMMIT_FLAG_HAS_EMA_UPD_RATIO: u16 = 1 << 2;
const COMMIT_FLAGS_KNOWN_MASK: u16 = COMMIT_FLAG_FORCE_NEXT_BATCH_RESET
    | COMMIT_FLAG_EMA_NEEDS_RESEED
    | COMMIT_FLAG_HAS_EMA_UPD_RATIO;
/// Fixed serialized byte length of each `WalRecordEntry` inside `CKCM`.
pub const WAL_RECORD_ENTRY_LEN: usize = 24;
/// Upper bound on `CKCM` payload size (`64 MiB`).
pub const MAX_COMMIT_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;
/// Upper cap on variable-length headers scanned from untrusted WAL bytes.
const MAX_WAL_HEADER_LEN: usize = 64 * 1024;

/// Discriminant for records referenced by a `CKCM` commit entry (`US-02`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WalRecordKind {
    ExactBlock = 0,
    Small = 1,
    View = 2,
    Summary = 3,
}

impl TryFrom<u8> for WalRecordKind {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::ExactBlock),
            1 => Ok(Self::Small),
            2 => Ok(Self::View),
            3 => Ok(Self::Summary),
            _ => Err(ChronosError::InvalidEnum {
                field: "WalRecordKind",
                value,
            }),
        }
    }
}

/// 24-byte record pointer inside a `CKCM` commit payload (`US-02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalRecordEntry {
    pub kind: WalRecordKind,
    pub tensor_class: u8,
    pub tensor_id: u32,
    pub file_offset: u64,
    pub total_len: u64,
}

impl WalRecordEntry {
    /// Serializes this entry into 24 little-endian bytes.
    #[must_use]
    pub fn encode(&self) -> [u8; WAL_RECORD_ENTRY_LEN] {
        let mut out = [0u8; WAL_RECORD_ENTRY_LEN];
        out[0] = self.kind as u8;
        out[1] = self.tensor_class;
        // bytes 2..4 reserved = 0
        out[4..8].copy_from_slice(&self.tensor_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.file_offset.to_le_bytes());
        out[16..24].copy_from_slice(&self.total_len.to_le_bytes());
        out
    }

    /// Parses one 24-byte `WalRecordEntry` from `cur`.
    pub fn decode(cur: &mut ByteCursor<'_>) -> Result<Self> {
        let kind = WalRecordKind::try_from(cur.read_u8()?)?;
        let tensor_class = cur.read_u8()?;
        let reserved = cur.read_u16()?;
        if reserved != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "WalRecordEntry non-zero reserved field: 0x{reserved:04x}"
            )));
        }
        let tensor_id = cur.read_u32()?;
        let file_offset = cur.read_u64()?;
        let total_len = cur.read_u64()?;
        Ok(Self {
            kind,
            tensor_class,
            tensor_id,
            file_offset,
            total_len,
        })
    }
}

/// Batch state metadata persisted in each `CKCM` v3 WAL commit header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalCommitBatchMeta {
    pub batch_id: u64,
    pub steps_in_batch: u32,
    pub batch_anchor_step_id: u64,
    pub force_next_batch_reset: bool,
    pub ema_needs_reseed: bool,
    pub ema_median_upd_ratio: Option<f64>,
}

impl Default for WalCommitBatchMeta {
    fn default() -> Self {
        Self {
            batch_id: 0,
            steps_in_batch: 1,
            batch_anchor_step_id: 0,
            force_next_batch_reset: false,
            ema_needs_reseed: false,
            ema_median_upd_ratio: None,
        }
    }
}

/// Step commit record (`CKCM`) appended at the end of every ingested step in `wal.log` (`US-02`).
#[derive(Debug, Clone, PartialEq)]
pub struct WalCommitRecord {
    pub step_id: u64,
    pub batch_meta: WalCommitBatchMeta,
    pub entries: Vec<WalRecordEntry>,
}

impl WalCommitRecord {
    /// Serializes this v3 `CKCM` commit record into little-endian bytes with header + payload CRCs.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let n_entries = u32::try_from(self.entries.len())
            .map_err(|_| ChronosError::CorruptBlock("CKCM n_entries overflows u32".to_string()))?;
        let payload_len_usize = self
            .entries
            .len()
            .checked_mul(WAL_RECORD_ENTRY_LEN)
            .ok_or_else(|| ChronosError::CorruptBlock("CKCM payload_len overflow".to_string()))?;
        if payload_len_usize > MAX_COMMIT_PAYLOAD_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM payload_len {payload_len_usize} exceeds max {MAX_COMMIT_PAYLOAD_BYTES}"
            )));
        }
        let payload_len = payload_len_usize as u64;
        let mut flags = 0u16;
        if self.batch_meta.force_next_batch_reset {
            flags |= COMMIT_FLAG_FORCE_NEXT_BATCH_RESET;
        }
        if self.batch_meta.ema_needs_reseed {
            flags |= COMMIT_FLAG_EMA_NEEDS_RESEED;
        }
        let ema_bits = match self.batch_meta.ema_median_upd_ratio {
            Some(v) => {
                if !v.is_finite() || v < 0.0 {
                    return Err(ChronosError::CorruptBlock(format!(
                        "CKCM ema_median_upd_ratio must be finite and >= 0, got {v}"
                    )));
                }
                flags |= COMMIT_FLAG_HAS_EMA_UPD_RATIO;
                v.to_bits()
            }
            None => 0u64,
        };

        let mut out = Vec::with_capacity(COMMIT_HEADER_LEN_V3 as usize + payload_len_usize + 4);
        out.extend_from_slice(&MAGIC_COMMIT);
        out.extend_from_slice(&WIRE_VERSION_V3.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&COMMIT_HEADER_LEN_V3.to_le_bytes());
        out.extend_from_slice(&self.step_id.to_le_bytes());
        out.extend_from_slice(&n_entries.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&self.batch_meta.batch_id.to_le_bytes());
        out.extend_from_slice(&self.batch_meta.steps_in_batch.to_le_bytes());
        out.extend_from_slice(&self.batch_meta.batch_anchor_step_id.to_le_bytes());
        out.extend_from_slice(&ema_bits.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved
        let hcrc = crc32c(&out);
        out.extend_from_slice(&hcrc.to_le_bytes());
        debug_assert_eq!(out.len(), COMMIT_HEADER_LEN_V3 as usize);

        let payload_start = out.len();
        for entry in &self.entries {
            out.extend_from_slice(&entry.encode());
        }
        let pcrc = crc32c(&out[payload_start..]);
        out.extend_from_slice(&pcrc.to_le_bytes());
        Ok(out)
    }

    /// Parses and validates the 68-byte v3 `CKCM` header, returning `(step_id, batch_meta, n_entries, payload_len, header_len)`.
    pub fn decode_header(buf: &[u8]) -> Result<(u64, WalCommitBatchMeta, usize, usize, usize)> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_COMMIT {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < 6 {
            return Err(ChronosError::TruncatedInput);
        }
        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        if buf.len() < COMMIT_HEADER_LEN_V3 as usize {
            return Err(ChronosError::TruncatedInput);
        }
        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < COMMIT_HEADER_LEN_V3 {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM header_len {header_len_u32} < {COMMIT_HEADER_LEN_V3}"
            )));
        }
        let header_len = usize::try_from(header_len_u32)
            .map_err(|_| ChronosError::CorruptBlock("CKCM header_len overflows usize".to_string()))?;
        if buf.len() < header_len {
            return Err(ChronosError::TruncatedInput);
        }

        let crc_off = header_len - 4;
        let expected_hcrc = ByteCursor::new(&buf[crc_off..header_len]).read_u32()?;
        let actual_hcrc = crc32c(&buf[..crc_off]);
        if expected_hcrc != actual_hcrc {
            return Err(ChronosError::CrcMismatch {
                context: "CKCM header",
                expected: expected_hcrc,
                actual: actual_hcrc,
            });
        }
        if (flags & !COMMIT_FLAGS_KNOWN_MASK) != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM non-zero reserved flags: 0x{flags:04x}"
            )));
        }

        let step_id = cur.read_u64()?;
        let n_entries = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("CKCM n_entries overflows usize".to_string()))?;
        let payload_len = usize::try_from(cur.read_u64()?)
            .map_err(|_| ChronosError::CorruptBlock("CKCM payload_len overflows usize".to_string()))?;
        let batch_id = cur.read_u64()?;
        let steps_in_batch = cur.read_u32()?;
        let batch_anchor_step_id = cur.read_u64()?;
        let ema_bits = cur.read_u64()?;
        let reserved = cur.read_u32()?;
        if reserved != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM non-zero reserved field: 0x{reserved:08x}"
            )));
        }
        let ema_median_upd_ratio = if (flags & COMMIT_FLAG_HAS_EMA_UPD_RATIO) != 0 {
            let v = f64::from_bits(ema_bits);
            if !v.is_finite() || v < 0.0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "CKCM invalid ema_median_upd_ratio: {v}"
                )));
            }
            Some(v)
        } else {
            if ema_bits != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "CKCM non-zero ema_bits without HAS_EMA_UPD_RATIO: 0x{ema_bits:016x}"
                )));
            }
            None
        };
        if payload_len > MAX_COMMIT_PAYLOAD_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM payload_len {payload_len} exceeds max {MAX_COMMIT_PAYLOAD_BYTES}"
            )));
        }
        let expected_plen = n_entries
            .checked_mul(WAL_RECORD_ENTRY_LEN)
            .ok_or_else(|| ChronosError::CorruptBlock("CKCM payload size overflow".to_string()))?;
        if payload_len != expected_plen {
            return Err(ChronosError::CorruptBlock(format!(
                "CKCM payload_len {payload_len} != expected {expected_plen}"
            )));
        }
        let batch_meta = WalCommitBatchMeta {
            batch_id,
            steps_in_batch,
            batch_anchor_step_id,
            force_next_batch_reset: (flags & COMMIT_FLAG_FORCE_NEXT_BATCH_RESET) != 0,
            ema_needs_reseed: (flags & COMMIT_FLAG_EMA_NEEDS_RESEED) != 0,
            ema_median_upd_ratio,
        };
        Ok((step_id, batch_meta, n_entries, payload_len, header_len))
    }

    /// Decodes and validates a complete `CKCM` record buffer, returning `(record, total_bytes_consumed)`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize)> {
        let (step_id, batch_meta, n_entries, payload_len, header_len) = Self::decode_header(buf)?;
        let payload_end = header_len
            .checked_add(payload_len)
            .ok_or_else(|| ChronosError::CorruptBlock("CKCM payload_end overflow".to_string()))?;
        let total_len = payload_end
            .checked_add(4)
            .ok_or_else(|| ChronosError::CorruptBlock("CKCM total_len overflow".to_string()))?;
        if buf.len() < total_len {
            return Err(ChronosError::TruncatedInput);
        }

        let payload = buf.get(header_len..payload_end).ok_or(ChronosError::TruncatedInput)?;
        let expected_pcrc = ByteCursor::new(&buf[payload_end..total_len]).read_u32()?;
        let actual_pcrc = crc32c(payload);
        if expected_pcrc != actual_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "CKCM payload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }

        let mut pcur = ByteCursor::new(payload);
        let mut entries = Vec::with_capacity(n_entries.min(4096));
        for _ in 0..n_entries {
            entries.push(WalRecordEntry::decode(&mut pcur)?);
        }
        pcur.ensure_eof("CKCM payload")?;
        Ok((
            Self {
                step_id,
                batch_meta,
                entries,
            },
            total_len,
        ))
    }
}

/// In-memory index for one committed step living inside `wal.log`.
#[derive(Debug, Clone, PartialEq)]
pub struct WalCommittedStep {
    pub step_id: u64,
    pub batch_meta: WalCommitBatchMeta,
    pub blocks: Vec<SegBlockEntry>,
    pub smalls: Vec<SegSmallEntry>,
    pub views: Vec<SegViewEntry>,
    pub summaries: Vec<SegSummaryEntry>,
}

/// Scans `wal.log` from offset `0`.
///
/// - When `recover == false` (strict `open`), any corrupt/truncated record or uncommitted trailing bytes fails fast.
/// - When `recover == true` (`open_recover`), truncates `wal.log` back to the end of the last valid `CKCM` commit.
///
/// Returns `(committed_steps, valid_len, truncated_tail_bytes)`.
pub fn scan_wal(wal_path: &Path, recover: bool) -> Result<(Vec<WalCommittedStep>, u64, u64)> {
    if !wal_path.exists() {
        return Ok((Vec::new(), 0, 0));
    }

    let file = File::open(wal_path)?;
    let file_len = file.metadata()?.len();
    let mut offset: u64 = 0;
    let mut step_start: u64 = 0;
    let mut valid_len: u64 = 0;

    let mut pending_blocks: HashMap<(u64, u64), SegBlockEntry> = HashMap::new();
    let mut pending_smalls: HashMap<(u64, u64), SegSmallEntry> = HashMap::new();
    let mut pending_views: HashMap<(u64, u64), SegViewEntry> = HashMap::new();
    let mut pending_summaries: HashMap<(u64, u64), SegSummaryEntry> = HashMap::new();

    let mut committed = Vec::new();
    let mut seen_steps = HashSet::new();

    macro_rules! fail_or_break {
        ($err:expr) => {
            if !recover {
                return Err($err);
            }
            break;
        };
    }

    while file_len.saturating_sub(offset) >= 4 {
        let magic_bytes = match read_exact_at(&file, offset, 4) {
            Ok(b) => b,
            Err(e) => {
                fail_or_break!(e);
            }
        };
        let magic: [u8; 4] = [magic_bytes[0], magic_bytes[1], magic_bytes[2], magic_bytes[3]];
        let remaining = file_len - offset;

        if magic == MAGIC_BLOCK {
            if remaining < u64::from(BLOCK_HEADER_LEN_V2) {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let fixed = match read_exact_at(&file, offset, BLOCK_HEADER_LEN_V2 as usize) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen_u32 = match (|| -> Result<u32> {
                let mut c = ByteCursor::new(&fixed);
                let _ = c.read_array::<4>()?;
                let _ = c.read_u16()?;
                let _ = c.read_u16()?;
                c.read_u32()
            })() {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen = hlen_u32 as usize;
            if hlen_u32 < BLOCK_HEADER_LEN_V2 || hlen > MAX_WAL_HEADER_LEN || u64::from(hlen_u32) > remaining {
                fail_or_break!(ChronosError::CorruptBlock("invalid WAL BlockHeader header_len".to_string()));
            }
            let hbuf = if hlen == BLOCK_HEADER_LEN_V2 as usize {
                fixed
            } else {
                match read_exact_at(&file, offset, hlen) {
                    Ok(b) => b,
                    Err(e) => {
                        fail_or_break!(e);
                    }
                }
            };
            let hdr = match BlockHeader::decode(&hbuf) {
                Ok((h, _)) => h,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            if let Err(e) = validate_pred_chain_depth(hdr.pred_mode, hdr.chain_depth) {
                fail_or_break!(e);
            }
            let Some(total_len) = u64::from(hdr.header_len)
                .checked_add(hdr.payload_len)
                .and_then(|v| v.checked_add(4))
            else {
                fail_or_break!(ChronosError::CorruptBlock("WAL CKBK total_len overflow".to_string()));
            };
            if total_len > remaining {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let payload_off = offset + u64::from(hdr.header_len);
            let actual_pcrc = match stream_crc32c_at(&file, payload_off, hdr.payload_len) {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let crc_bytes = match read_exact_at(&file, payload_off + hdr.payload_len, 4) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let expected_pcrc = match ByteCursor::new(&crc_bytes).read_u32() {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            if actual_pcrc != expected_pcrc {
                fail_or_break!(ChronosError::CrcMismatch {
                    context: "BlockPayload",
                    expected: expected_pcrc,
                    actual: actual_pcrc,
                });
            }
            pending_blocks.insert(
                (offset, total_len),
                SegBlockEntry {
                    step_id: hdr.step_id,
                    tensor_id: hdr.tensor_id,
                    tensor_class: hdr.tensor_class,
                    pred_mode: hdr.pred_mode,
                    chain_depth: hdr.chain_depth,
                    ref_step_id: hdr.ref_step_id,
                    file_offset: offset,
                    total_len,
                },
            );
            offset += total_len;
        } else if magic == MAGIC_SMALL {
            if remaining < u64::from(SMALL_HEADER_LEN_V2) {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let fixed = match read_exact_at(&file, offset, SMALL_HEADER_LEN_V2 as usize) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen_u32 = match (|| -> Result<u32> {
                let mut c = ByteCursor::new(&fixed);
                let _ = c.read_array::<4>()?;
                let _ = c.read_u16()?;
                let _ = c.read_u16()?;
                c.read_u32()
            })() {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen = hlen_u32 as usize;
            if hlen_u32 < SMALL_HEADER_LEN_V2 || hlen > MAX_WAL_HEADER_LEN || u64::from(hlen_u32) > remaining {
                fail_or_break!(ChronosError::CorruptBlock("invalid WAL SmallRecord header_len".to_string()));
            }
            let hbuf = if hlen == SMALL_HEADER_LEN_V2 as usize {
                fixed
            } else {
                match read_exact_at(&file, offset, hlen) {
                    Ok(b) => b,
                    Err(e) => {
                        fail_or_break!(e);
                    }
                }
            };
            let (step_id, parsed_hlen, name_len, total_len_usize) = match SmallRecord::parse_header_meta(&hbuf) {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            if name_len > MAX_SMALL_NAME_BYTES {
                fail_or_break!(ChronosError::CorruptBlock(format!(
                    "WAL SmallRecord name_len {name_len} exceeds max {MAX_SMALL_NAME_BYTES}"
                )));
            }
            let total_len = total_len_usize as u64;
            if total_len > remaining {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let name_bytes = match read_exact_at(&file, offset + parsed_hlen as u64, name_len) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let name = match std::str::from_utf8(&name_bytes) {
                Ok(s) => s.to_string(),
                Err(e) => {
                    fail_or_break!(ChronosError::CorruptBlock(format!("invalid UTF-8 WAL SmallRecord name: {e}")));
                }
            };
            let body_off = offset + parsed_hlen as u64;
            let body_len = total_len - parsed_hlen as u64 - 4;
            let actual_pcrc = match stream_crc32c_at(&file, body_off, body_len) {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let crc_bytes = match read_exact_at(&file, body_off + body_len, 4) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let expected_pcrc = match ByteCursor::new(&crc_bytes).read_u32() {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            if actual_pcrc != expected_pcrc {
                fail_or_break!(ChronosError::CrcMismatch {
                    context: "SmallRecord payload",
                    expected: expected_pcrc,
                    actual: actual_pcrc,
                });
            }
            pending_smalls.insert(
                (offset, total_len),
                SegSmallEntry {
                    step_id,
                    name,
                    file_offset: offset,
                    total_len,
                },
            );
            offset += total_len;
        } else if magic == MAGIC_VIEW {
            if remaining < u64::from(VIEW_HEADER_LEN_V2) {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let fixed = match read_exact_at(&file, offset, VIEW_HEADER_LEN_V2 as usize) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen_u32 = match (|| -> Result<u32> {
                let mut c = ByteCursor::new(&fixed);
                let _ = c.read_array::<4>()?;
                let _ = c.read_u16()?;
                let _ = c.read_u16()?;
                c.read_u32()
            })() {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen = hlen_u32 as usize;
            if hlen_u32 < VIEW_HEADER_LEN_V2 || hlen > MAX_WAL_HEADER_LEN || u64::from(hlen_u32) > remaining {
                fail_or_break!(ChronosError::CorruptBlock("invalid WAL ViewHeader header_len".to_string()));
            }
            let hbuf = if hlen == VIEW_HEADER_LEN_V2 as usize {
                fixed
            } else {
                match read_exact_at(&file, offset, hlen) {
                    Ok(b) => b,
                    Err(e) => {
                        fail_or_break!(e);
                    }
                }
            };
            let (vhdr, _) = match ViewHeader::decode(&hbuf) {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let Some(total_len) = u64::from(vhdr.header_len)
                .checked_add(vhdr.payload_len)
                .and_then(|v| v.checked_add(4))
            else {
                fail_or_break!(ChronosError::CorruptBlock("WAL CKVW total_len overflow".to_string()));
            };
            if total_len > remaining {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let payload_off = offset + u64::from(vhdr.header_len);
            let actual_pcrc = match stream_crc32c_at(&file, payload_off, vhdr.payload_len) {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let crc_bytes = match read_exact_at(&file, payload_off + vhdr.payload_len, 4) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let expected_pcrc = match ByteCursor::new(&crc_bytes).read_u32() {
                Ok(c) => c,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            if actual_pcrc != expected_pcrc {
                fail_or_break!(ChronosError::CrcMismatch {
                    context: "ViewPayload",
                    expected: expected_pcrc,
                    actual: actual_pcrc,
                });
            }
            pending_views.insert(
                (offset, total_len),
                SegViewEntry {
                    step_id: vhdr.step_id,
                    tensor_id: vhdr.tensor_id,
                    ref_step_id: vhdr.ref_step_id,
                    file_offset: offset,
                    total_len,
                },
            );
            offset += total_len;
        } else if magic == MAGIC_SUMMARY {
            if remaining < SUMMARY_RECORD_LEN_V2 as u64 {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let sbytes = match read_exact_at(&file, offset, SUMMARY_RECORD_LEN_V2) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let summary = match TensorSummary::decode(&sbytes) {
                Ok(s) => s,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let total_len = SUMMARY_RECORD_LEN_V2 as u64;
            pending_summaries.insert(
                (offset, total_len),
                SegSummaryEntry {
                    step_id: summary.step_id,
                    tensor_id: summary.tensor_id,
                    file_offset: offset,
                    total_len,
                },
            );
            offset += total_len;
        } else if magic == MAGIC_COMMIT {
            if remaining < u64::from(COMMIT_HEADER_LEN_V3) {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let hprefix = match read_exact_at(&file, offset, COMMIT_HEADER_LEN_V3 as usize) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let hlen_u32 = u32::from_le_bytes([hprefix[8], hprefix[9], hprefix[10], hprefix[11]]);
            if hlen_u32 < COMMIT_HEADER_LEN_V3 || (hlen_u32 as usize) > MAX_WAL_HEADER_LEN {
                fail_or_break!(ChronosError::CorruptBlock(
                    "invalid WAL WalCommitRecord header_len".to_string()
                ));
            }
            let hlen = hlen_u32 as usize;
            if (hlen as u64) > remaining {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let hbuf = if hlen == COMMIT_HEADER_LEN_V3 as usize {
                hprefix
            } else {
                match read_exact_at(&file, offset, hlen) {
                    Ok(b) => b,
                    Err(e) => {
                        fail_or_break!(e);
                    }
                }
            };
            let (step_id, _batch_meta, _n_entries, payload_len, header_len) =
                match WalCommitRecord::decode_header(&hbuf) {
                    Ok(v) => v,
                    Err(e) => {
                        fail_or_break!(e);
                    }
                };
            let total_len_usize = match header_len
                .checked_add(payload_len)
                .and_then(|v| v.checked_add(4))
            {
                Some(v) => v,
                None => {
                    fail_or_break!(ChronosError::CorruptBlock("CKCM total_len overflow".to_string()));
                }
            };
            let total_len = total_len_usize as u64;
            if total_len > remaining {
                fail_or_break!(ChronosError::TruncatedInput);
            }
            let full_cm = match read_exact_at(&file, offset, total_len_usize) {
                Ok(b) => b,
                Err(e) => {
                    fail_or_break!(e);
                }
            };
            let (cm, _) = match WalCommitRecord::decode(&full_cm) {
                Ok(v) => v,
                Err(e) => {
                    fail_or_break!(e);
                }
            };

            if !seen_steps.insert(step_id) {
                fail_or_break!(ChronosError::CorruptBlock(format!(
                    "duplicate committed step_id {step_id} in wal.log"
                )));
            }

            let mut step_blocks = Vec::new();
            let mut step_smalls = Vec::new();
            let mut step_views = Vec::new();
            let mut step_summaries = Vec::new();
            let mut valid_step = true;

            for entry in &cm.entries {
                if entry.file_offset < step_start
                    || entry.file_offset.checked_add(entry.total_len).is_none_or(|e| e > offset)
                {
                    valid_step = false;
                    break;
                }
                let key = (entry.file_offset, entry.total_len);
                match entry.kind {
                    WalRecordKind::ExactBlock => {
                        if let Some(b) = pending_blocks.remove(&key) {
                            if b.step_id != step_id
                                || b.tensor_id != entry.tensor_id
                                || (b.tensor_class as u8) != entry.tensor_class
                            {
                                valid_step = false;
                                break;
                            }
                            step_blocks.push(b);
                        } else {
                            valid_step = false;
                            break;
                        }
                    }
                    WalRecordKind::Small => {
                        if let Some(s) = pending_smalls.remove(&key) {
                            if s.step_id != step_id || entry.tensor_id != 0 || entry.tensor_class != 0 {
                                valid_step = false;
                                break;
                            }
                            step_smalls.push(s);
                        } else {
                            valid_step = false;
                            break;
                        }
                    }
                    WalRecordKind::View => {
                        if let Some(v) = pending_views.remove(&key) {
                            if v.step_id != step_id
                                || v.tensor_id != entry.tensor_id
                                || entry.tensor_class != (TensorClass::Master as u8)
                            {
                                valid_step = false;
                                break;
                            }
                            step_views.push(v);
                        } else {
                            valid_step = false;
                            break;
                        }
                    }
                    WalRecordKind::Summary => {
                        if let Some(s) = pending_summaries.remove(&key) {
                            if s.step_id != step_id
                                || s.tensor_id != entry.tensor_id
                                || entry.tensor_class != (TensorClass::Master as u8)
                            {
                                valid_step = false;
                                break;
                            }
                            step_summaries.push(s);
                        } else {
                            valid_step = false;
                            break;
                        }
                    }
                }
            }

            if !valid_step
                || !pending_blocks.is_empty()
                || !pending_smalls.is_empty()
                || !pending_views.is_empty()
                || !pending_summaries.is_empty()
            {
                fail_or_break!(ChronosError::CorruptBlock(format!(
                    "CKCM commit for step {step_id} does not match preceding WAL records"
                )));
            }

            committed.push(WalCommittedStep {
                step_id,
                batch_meta: cm.batch_meta,
                blocks: step_blocks,
                smalls: step_smalls,
                views: step_views,
                summaries: step_summaries,
            });
            offset += total_len;
            step_start = offset;
            valid_len = offset;
        } else {
            fail_or_break!(ChronosError::InvalidMagic);
        }
    }

    if !recover && valid_len != file_len {
        return Err(ChronosError::TruncatedInput);
    }

    let truncated_tail_bytes = file_len.saturating_sub(valid_len);
    if recover && truncated_tail_bytes > 0 {
        drop(file);
        let trunc_file = OpenOptions::new().write(true).open(wal_path)?;
        trunc_file.set_len(valid_len)?;
        trunc_file.sync_all()?;
        if let Some(parent) = wal_path.parent() {
            sync_dir(parent);
        }
    }

    Ok((committed, valid_len, truncated_tail_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "chronosdb_wal_v2_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn wal_commit_record_and_entry_nonzero_roundtrip() {
        let cm = WalCommitRecord {
            step_id: 987_654_321,
            batch_meta: WalCommitBatchMeta {
                batch_id: 7,
                steps_in_batch: 3,
                batch_anchor_step_id: 100,
                force_next_batch_reset: true,
                ema_needs_reseed: true,
                ema_median_upd_ratio: Some(0.03125),
            },
            entries: vec![
                WalRecordEntry {
                    kind: WalRecordKind::ExactBlock,
                    tensor_class: TensorClass::Master as u8,
                    tensor_id: 3,
                    file_offset: 64,
                    total_len: 1024,
                },
                WalRecordEntry {
                    kind: WalRecordKind::Small,
                    tensor_class: 0,
                    tensor_id: 0,
                    file_offset: 1088,
                    total_len: 128,
                },
                WalRecordEntry {
                    kind: WalRecordKind::View,
                    tensor_class: TensorClass::Master as u8,
                    tensor_id: 3,
                    file_offset: 1216,
                    total_len: 512,
                },
                WalRecordEntry {
                    kind: WalRecordKind::Summary,
                    tensor_class: TensorClass::Master as u8,
                    tensor_id: 3,
                    file_offset: 1728,
                    total_len: SUMMARY_RECORD_LEN_V2 as u64,
                },
            ],
        };
        let encoded = cm.encode().unwrap();
        let (decoded, consumed) = WalCommitRecord::decode(&encoded).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, cm);

        // Bit flip in payload -> CrcMismatch
        let mut flipped = encoded;
        flipped[COMMIT_HEADER_LEN_V3 as usize + 2] ^= 0x01;
        assert!(matches!(
            WalCommitRecord::decode(&flipped).unwrap_err(),
            ChronosError::CrcMismatch { context: "CKCM payload", .. }
        ));
    }

    #[test]
    fn wal_strict_rejects_uncommitted_tail_and_recover_truncates() {
        let dir = temp_dir("trunc");
        let wal_path = dir.join(WAL_FILENAME);

        let w: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let sum = TensorSummary::compute(0, 0, &w, crate::types::DType::F32, None, None, None)
            .unwrap()
            .encode()
            .unwrap();
        let cm = WalCommitRecord {
            step_id: 0,
            batch_meta: WalCommitBatchMeta::default(),
            entries: vec![WalRecordEntry {
                kind: WalRecordKind::Summary,
                tensor_class: TensorClass::Master as u8,
                tensor_id: 0,
                file_offset: 0,
                total_len: sum.len() as u64,
            }],
        }
        .encode()
        .unwrap();

        let valid_len = (sum.len() + cm.len()) as u64;
        {
            let mut f = File::create(&wal_path).unwrap();
            f.write_all(&sum).unwrap();
            f.write_all(&cm).unwrap();
            // Append uncommitted torn bytes (step 1 half-written)
            f.write_all(&sum[..100]).unwrap();
            f.sync_all().unwrap();
        }

        // Strict scan fails fast
        assert!(scan_wal(&wal_path, false).is_err());

        // Recovery scan truncates torn tail cleanly
        let (steps, recovered_len, truncated) = scan_wal(&wal_path, true).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].step_id, 0);
        assert_eq!(recovered_len, valid_len);
        assert_eq!(truncated, 100);
        assert_eq!(fs::metadata(&wal_path).unwrap().len(), valid_len);

        // Subsequent strict scan succeeds with 0 truncated tail
        let (steps2, _, trunc2) = scan_wal(&wal_path, false).unwrap();
        assert_eq!(steps2.len(), 1);
        assert_eq!(trunc2, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
