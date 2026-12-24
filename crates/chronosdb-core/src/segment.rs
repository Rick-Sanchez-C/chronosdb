//! Unified 5-section segment (`sNNNNNN.seg`, `CKSG`) writer, reader, and index table (`US-03`, `US-04`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crc32c::{crc32c, crc32c_append};

use crate::error::{ChronosError, Result};
use crate::manifest::SegmentMeta;
use crate::summary::SUMMARY_RECORD_LEN_V2;
use crate::types::{PredMode, SegmentTierState, TensorClass, MAGIC_SEGMENT, MAX_CHAIN_DEPTH};
use crate::wal::WalCommittedStep;
use crate::wire::{ByteCursor, STREAM_PREALLOC_CAP, WIRE_VERSION_V3};

/// Fixed EOF footer length for unified segment files (`CKSG`).
pub const SEG_FOOTER_LEN_V2: usize = 64;
/// Maximum allowed uncompressed `SegmentIndexTable` byte length (`64 MiB`).
pub const MAX_SEG_INDEX_RAW_BYTES: usize = 64 * 1024 * 1024;
/// Maximum allowed compressed `SegmentIndexTable` byte length (`64 MiB`).
pub const MAX_SEG_INDEX_COMP_BYTES: usize = 64 * 1024 * 1024;
/// Maximum allowed UTF-8 `SmallRecord` name byte length (`64 KiB`).
pub const MAX_SMALL_NAME_BYTES: usize = 64 * 1024;
/// Default zstd compression level for `SegmentIndexTable`.
pub const DEFAULT_SEG_INDEX_ZSTD_LEVEL: i32 = 3;

/// Fixed serialized lengths of index entries inside `SegmentIndexTable`.
pub const SEG_SUMMARY_ENTRY_LEN: usize = 28;
pub const SEG_VIEW_ENTRY_LEN: usize = 36;
pub const SEG_BLOCK_ENTRY_LEN: usize = 40;
const MIN_SEG_SMALL_ENTRY_LEN: usize = 28;

/// Section indices inside `SegmentIndexTable.section_spans` (`CKSG` v3 `C3` single-pass order).
pub const SEC_SUMMARY: usize = 0;
pub const SEC_WEIGHTS: usize = 1;
pub const SEC_OPTIMIZER: usize = 2;
pub const SEC_VIEW: usize = 3;
pub const SEC_SMALL: usize = 4;

/// Streaming chunk size for `stream_crc32c_at` and raw segment copying (`1 MiB`).
const IO_CHUNK_BYTES: usize = 1024 * 1024;
/// Buffered writer capacity for Direct-to-Segment streaming (`2 MiB`).
const STREAM_WRITER_BUF_BYTES: usize = 2 * 1024 * 1024;

/// Returns canonical unified segment filename (`sNNNNNN.seg`).
#[must_use]
pub fn segment_filename(segment_id: u32) -> String {
    format!("s{segment_id:06}.seg")
}

/// Validates `pred_mode` vs `chain_depth` invariants (`US-05`).
pub(crate) fn validate_pred_chain_depth(pred_mode: PredMode, chain_depth: u8) -> Result<()> {
    match pred_mode {
        PredMode::None => {
            if chain_depth != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "PredMode::None must have chain_depth == 0, got {chain_depth}"
                )));
            }
        }
        PredMode::SubPrev | PredMode::SubKeyframe => {
            if chain_depth == 0 || chain_depth > MAX_CHAIN_DEPTH {
                return Err(ChronosError::CorruptBlock(format!(
                    "delta PredMode {pred_mode:?} chain_depth {chain_depth} outside 1..={MAX_CHAIN_DEPTH}"
                )));
            }
        }
    }
    Ok(())
}

/// Lock-free positional read into `dst` from `&File` at `offset` (`pread` on Unix, `OVERLAPPED` `seek_read` on Windows).
pub(crate) fn read_slice_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)?;
        let _ = (&mut offset, &mut dst);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !dst.is_empty() {
            match file.seek_read(dst, offset) {
                Ok(0) => {
                    return Err(ChronosError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer in positional seek_read",
                    )));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        ChronosError::CorruptBlock("positional read offset overflow".to_string())
                    })?;
                    dst = &mut dst[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(ChronosError::Io(e)),
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read as _, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(dst)?;
    }
    Ok(())
}

/// Lock-free positional read of `len` bytes from `&File` at `offset`.
pub(crate) fn read_exact_at(file: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    read_slice_exact_at(file, offset, &mut buf)?;
    Ok(buf)
}

/// Computes `CRC32C` over `[offset, offset + len)` on `&File` in bounded 64 KiB chunks.
pub(crate) fn stream_crc32c_at(file: &File, offset: u64, len: u64) -> Result<u32> {
    let mut remaining = len;
    let mut cur_off = offset;
    let mut crc = 0u32;
    let buf_len = len.min(IO_CHUNK_BYTES as u64) as usize;
    let mut scratch = vec![0u8; buf_len];
    while remaining > 0 {
        let to_read = remaining.min(scratch.len() as u64) as usize;
        read_slice_exact_at(file, cur_off, &mut scratch[..to_read])?;
        crc = crc32c_append(crc, &scratch[..to_read]);
        cur_off = cur_off.checked_add(to_read as u64).ok_or_else(|| {
            ChronosError::CorruptBlock("stream_crc32c_at offset overflow".to_string())
        })?;
        remaining -= to_read as u64;
    }
    Ok(crc)
}

pub(crate) fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

/// Positional write of `data` at `offset` on `&File`.
pub(crate) fn write_all_at(file: &File, mut offset: u64, mut data: &[u8]) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(data, offset)?;
        let _ = (&mut offset, &mut data);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !data.is_empty() {
            match file.seek_write(data, offset) {
                Ok(0) => {
                    return Err(ChronosError::Io(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "failed to write whole buffer in positional seek_write",
                    )));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        ChronosError::CorruptBlock("positional write offset overflow".to_string())
                    })?;
                    data = &data[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(ChronosError::Io(e)),
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.write_all(data)?;
    }
    Ok(())
}

/// Returns `true` if `class` belongs in Section 2 (`WEIGHTS`), `false` if Section 3 (`OPTIMIZER`).
#[inline]
#[must_use]
pub const fn is_weights_section_class(class: TensorClass) -> bool {
    matches!(
        class,
        TensorClass::Master | TensorClass::Derived | TensorClass::Buffer
    )
}

/// Pointer entry for a `CKSU` summary record (`28` bytes on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegSummaryEntry {
    pub step_id: u64,
    pub tensor_id: u32,
    pub file_offset: u64,
    pub total_len: u64,
}

/// Pointer entry for a `CKVW` view unit (`36` bytes on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegViewEntry {
    pub step_id: u64,
    pub tensor_id: u32,
    pub ref_step_id: u64,
    pub file_offset: u64,
    pub total_len: u64,
}

/// Pointer entry for a `CKBK` exact tensor block (`40` bytes on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegBlockEntry {
    pub step_id: u64,
    pub tensor_id: u32,
    pub tensor_class: TensorClass,
    pub pred_mode: PredMode,
    pub chain_depth: u8,
    pub ref_step_id: u64,
    pub file_offset: u64,
    pub total_len: u64,
}

/// Pointer entry for a `CKSM` small record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegSmallEntry {
    pub step_id: u64,
    pub name: String,
    pub file_offset: u64,
    pub total_len: u64,
}

/// Zstd-compressed index payload stored immediately before the 64-byte `CKSG` EOF footer (`US-03`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegmentIndexTable {
    /// `(offset, byte_len)` spans for `[SUMMARY, WEIGHTS, OPTIMIZER, VIEW, SMALL]`.
    pub section_spans: [(u64, u64); 5],
    pub summaries: Vec<SegSummaryEntry>,
    pub views: Vec<SegViewEntry>,
    pub blocks: Vec<SegBlockEntry>,
    pub smalls: Vec<SegSmallEntry>,
}

fn span_contains(span: (u64, u64), off: u64, len: u64) -> bool {
    let Some(span_end) = span.0.checked_add(span.1) else {
        return false;
    };
    let Some(item_end) = off.checked_add(len) else {
        return false;
    };
    off >= span.0 && item_end <= span_end
}

impl SegmentIndexTable {
    /// Serializes this index table into little-endian bytes (`US-03`).
    pub fn encode_raw(&self) -> Result<Vec<u8>> {
        let n_summaries = u32::try_from(self.summaries.len())
            .map_err(|_| ChronosError::CorruptBlock("n_summaries overflows u32".to_string()))?;
        let n_views = u32::try_from(self.views.len())
            .map_err(|_| ChronosError::CorruptBlock("n_views overflows u32".to_string()))?;
        let n_blocks = u32::try_from(self.blocks.len())
            .map_err(|_| ChronosError::CorruptBlock("n_blocks overflows u32".to_string()))?;
        let n_smalls = u32::try_from(self.smalls.len())
            .map_err(|_| ChronosError::CorruptBlock("n_smalls overflows u32".to_string()))?;

        let fixed_header = 80usize + 16usize;
        let mut total_bytes = fixed_header
            .checked_add(
                self.summaries
                    .len()
                    .checked_mul(SEG_SUMMARY_ENTRY_LEN)
                    .ok_or_else(|| ChronosError::CorruptBlock("summary index size overflow".to_string()))?,
            )
            .and_then(|v| {
                v.checked_add(
                    self.views
                        .len()
                        .checked_mul(SEG_VIEW_ENTRY_LEN)
                        .ok_or_else(|| ChronosError::CorruptBlock("view index size overflow".to_string()))
                        .ok()?,
                )
            })
            .and_then(|v| {
                v.checked_add(
                    self.blocks
                        .len()
                        .checked_mul(SEG_BLOCK_ENTRY_LEN)
                        .ok_or_else(|| ChronosError::CorruptBlock("block index size overflow".to_string()))
                        .ok()?,
                )
            })
            .ok_or_else(|| ChronosError::CorruptBlock("SegmentIndexTable size overflow".to_string()))?;

        for s in &self.smalls {
            if s.name.len() > MAX_SMALL_NAME_BYTES {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegSmallEntry name len {} exceeds max {MAX_SMALL_NAME_BYTES}",
                    s.name.len()
                )));
            }
            total_bytes = total_bytes
                .checked_add(MIN_SEG_SMALL_ENTRY_LEN)
                .and_then(|v| v.checked_add(s.name.len()))
                .ok_or_else(|| ChronosError::CorruptBlock("small index size overflow".to_string()))?;
        }
        if total_bytes > MAX_SEG_INDEX_RAW_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentIndexTable raw len {total_bytes} exceeds max {MAX_SEG_INDEX_RAW_BYTES}"
            )));
        }

        let mut out = Vec::with_capacity(total_bytes);
        for &(off, len) in &self.section_spans {
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(&n_summaries.to_le_bytes());
        out.extend_from_slice(&n_views.to_le_bytes());
        out.extend_from_slice(&n_blocks.to_le_bytes());
        out.extend_from_slice(&n_smalls.to_le_bytes());

        for s in &self.summaries {
            out.extend_from_slice(&s.step_id.to_le_bytes());
            out.extend_from_slice(&s.tensor_id.to_le_bytes());
            out.extend_from_slice(&s.file_offset.to_le_bytes());
            out.extend_from_slice(&s.total_len.to_le_bytes());
        }
        for v in &self.views {
            out.extend_from_slice(&v.step_id.to_le_bytes());
            out.extend_from_slice(&v.tensor_id.to_le_bytes());
            out.extend_from_slice(&v.ref_step_id.to_le_bytes());
            out.extend_from_slice(&v.file_offset.to_le_bytes());
            out.extend_from_slice(&v.total_len.to_le_bytes());
        }
        for b in &self.blocks {
            out.extend_from_slice(&b.step_id.to_le_bytes());
            out.extend_from_slice(&b.tensor_id.to_le_bytes());
            out.push(b.tensor_class as u8);
            out.push(b.pred_mode as u8);
            out.push(b.chain_depth);
            out.push(0u8); // reserved
            out.extend_from_slice(&b.ref_step_id.to_le_bytes());
            out.extend_from_slice(&b.file_offset.to_le_bytes());
            out.extend_from_slice(&b.total_len.to_le_bytes());
        }
        for s in &self.smalls {
            let name_bytes = s.name.as_bytes();
            let name_len = name_bytes.len() as u32;
            out.extend_from_slice(&s.step_id.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&s.file_offset.to_le_bytes());
            out.extend_from_slice(&s.total_len.to_le_bytes());
        }
        debug_assert_eq!(out.len(), total_bytes);
        Ok(out)
    }

    /// Decodes and validates a `SegmentIndexTable` from uncompressed bytes via `ByteCursor` (`US-03`).
    pub fn decode_raw(buf: &[u8]) -> Result<Self> {
        let mut cur = ByteCursor::new(buf);
        let mut section_spans = [(0u64, 0u64); 5];
        let mut expected_off = 0u64;
        for span in &mut section_spans {
            let off = cur.read_u64()?;
            let len = cur.read_u64()?;
            if off != expected_off {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegmentIndexTable non-contiguous section span: off={off}, expected={expected_off}"
                )));
            }
            expected_off = off.checked_add(len).ok_or_else(|| {
                ChronosError::CorruptBlock("SegmentIndexTable section span overflow".to_string())
            })?;
            *span = (off, len);
        }

        let n_summaries = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_summaries overflows usize".to_string()))?;
        let n_views = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_views overflows usize".to_string()))?;
        let n_blocks = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_blocks overflows usize".to_string()))?;
        let n_smalls = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_smalls overflows usize".to_string()))?;

        let mut summaries = Vec::with_capacity(n_summaries.min(4096));
        let mut seen_summaries = HashSet::new();
        for _ in 0..n_summaries {
            let step_id = cur.read_u64()?;
            let tensor_id = cur.read_u32()?;
            let file_offset = cur.read_u64()?;
            let total_len = cur.read_u64()?;
            if !span_contains(section_spans[SEC_SUMMARY], file_offset, total_len) {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegSummaryEntry ({step_id}, {tensor_id}) outside SUMMARY section"
                )));
            }
            if !seen_summaries.insert((step_id, tensor_id)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate SegSummaryEntry ({step_id}, {tensor_id})"
                )));
            }
            summaries.push(SegSummaryEntry {
                step_id,
                tensor_id,
                file_offset,
                total_len,
            });
        }

        let mut views = Vec::with_capacity(n_views.min(4096));
        let mut seen_views = HashSet::new();
        for _ in 0..n_views {
            let step_id = cur.read_u64()?;
            let tensor_id = cur.read_u32()?;
            let ref_step_id = cur.read_u64()?;
            let file_offset = cur.read_u64()?;
            let total_len = cur.read_u64()?;
            if !span_contains(section_spans[SEC_VIEW], file_offset, total_len) {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegViewEntry ({step_id}, {tensor_id}) outside VIEW section"
                )));
            }
            if !seen_views.insert((step_id, tensor_id)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate SegViewEntry ({step_id}, {tensor_id})"
                )));
            }
            views.push(SegViewEntry {
                step_id,
                tensor_id,
                ref_step_id,
                file_offset,
                total_len,
            });
        }

        let mut blocks = Vec::with_capacity(n_blocks.min(4096));
        let mut seen_blocks = HashSet::new();
        for _ in 0..n_blocks {
            let step_id = cur.read_u64()?;
            let tensor_id = cur.read_u32()?;
            let tensor_class = TensorClass::try_from(cur.read_u8()?)?;
            let pred_mode = PredMode::try_from(cur.read_u8()?)?;
            let chain_depth = cur.read_u8()?;
            let reserved = cur.read_u8()?;
            if reserved != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegBlockEntry non-zero reserved byte: 0x{reserved:02x}"
                )));
            }
            validate_pred_chain_depth(pred_mode, chain_depth)?;
            let ref_step_id = cur.read_u64()?;
            let file_offset = cur.read_u64()?;
            let total_len = cur.read_u64()?;
            let target_sec = if is_weights_section_class(tensor_class) {
                SEC_WEIGHTS
            } else {
                SEC_OPTIMIZER
            };
            if !span_contains(section_spans[target_sec], file_offset, total_len) {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegBlockEntry ({step_id}, {tensor_id}, {tensor_class:?}) outside target section"
                )));
            }
            if !seen_blocks.insert((step_id, tensor_id, tensor_class)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate SegBlockEntry ({step_id}, {tensor_id}, {tensor_class:?})"
                )));
            }
            blocks.push(SegBlockEntry {
                step_id,
                tensor_id,
                tensor_class,
                pred_mode,
                chain_depth,
                ref_step_id,
                file_offset,
                total_len,
            });
        }

        let mut smalls = Vec::with_capacity(n_smalls.min(4096));
        let mut seen_smalls = HashSet::new();
        for _ in 0..n_smalls {
            let step_id = cur.read_u64()?;
            let name_len = usize::try_from(cur.read_u32()?)
                .map_err(|_| ChronosError::CorruptBlock("small name_len overflows usize".to_string()))?;
            if name_len > MAX_SMALL_NAME_BYTES {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegSmallEntry name_len {name_len} exceeds max {MAX_SMALL_NAME_BYTES}"
                )));
            }
            let name_bytes = cur.read_slice(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| ChronosError::CorruptBlock(format!("invalid UTF-8 small name: {e}")))?
                .to_string();
            let file_offset = cur.read_u64()?;
            let total_len = cur.read_u64()?;
            if !span_contains(section_spans[SEC_SMALL], file_offset, total_len) {
                return Err(ChronosError::CorruptBlock(format!(
                    "SegSmallEntry ({step_id}, {name}) outside SMALL section"
                )));
            }
            if !seen_smalls.insert((step_id, name.clone())) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate SegSmallEntry ({step_id}, {name})"
                )));
            }
            smalls.push(SegSmallEntry {
                step_id,
                name,
                file_offset,
                total_len,
            });
        }
        cur.ensure_eof("SegmentIndexTable")?;

        Ok(Self {
            section_spans,
            summaries,
            views,
            blocks,
            smalls,
        })
    }

    /// Returns sorted distinct `step_id`s covered by this segment.
    #[must_use]
    pub fn step_ids(&self) -> Vec<u64> {
        let mut set = BTreeSet::new();
        for s in &self.summaries {
            set.insert(s.step_id);
        }
        for v in &self.views {
            set.insert(v.step_id);
        }
        for b in &self.blocks {
            set.insert(b.step_id);
        }
        for s in &self.smalls {
            set.insert(s.step_id);
        }
        set.into_iter().collect()
    }
}

/// Fixed 64-byte `CKSG` EOF footer for unified segment files (`US-03`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentFooter {
    pub version: u16,
    pub flags: u16,
    pub segment_id: u32,
    pub index_offset: u64,
    pub index_comp_len: u64,
    pub index_raw_len: u64,
    pub index_crc: u32,
    pub first_step: u64,
    pub last_step: u64,
    pub footer_crc: u32,
}

impl SegmentFooter {
    /// Serializes this 64-byte `CKSG` footer with computed `footer_crc`.
    #[must_use]
    pub fn encode(&self) -> [u8; SEG_FOOTER_LEN_V2] {
        let mut out = [0u8; SEG_FOOTER_LEN_V2];
        out[0..4].copy_from_slice(&MAGIC_SEGMENT);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.segment_id.to_le_bytes());
        // bytes 12..16 reserved = 0
        out[16..24].copy_from_slice(&self.index_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.index_comp_len.to_le_bytes());
        out[32..40].copy_from_slice(&self.index_raw_len.to_le_bytes());
        out[40..44].copy_from_slice(&self.index_crc.to_le_bytes());
        out[44..52].copy_from_slice(&self.first_step.to_le_bytes());
        out[52..60].copy_from_slice(&self.last_step.to_le_bytes());
        let crc = crc32c(&out[..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses and validates a 64-byte `CKSG` footer via `ByteCursor`.
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_SEGMENT {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < SEG_FOOTER_LEN_V2 {
            return Err(ChronosError::TruncatedInput);
        }
        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        if flags != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter non-zero reserved flags: 0x{flags:04x}"
            )));
        }
        let segment_id = cur.read_u32()?;
        let reserved = cur.read_u32()?;
        if reserved != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter non-zero reserved bytes: 0x{reserved:08x}"
            )));
        }
        let index_offset = cur.read_u64()?;
        let index_comp_len = cur.read_u64()?;
        let index_raw_len = cur.read_u64()?;
        let index_crc = cur.read_u32()?;
        let first_step = cur.read_u64()?;
        let last_step = cur.read_u64()?;
        let expected_fcrc = cur.read_u32()?;
        cur.ensure_eof("SegmentFooter")?;

        let actual_fcrc = crc32c(&buf[..60]);
        if expected_fcrc != actual_fcrc {
            return Err(ChronosError::CrcMismatch {
                context: "SegmentFooter",
                expected: expected_fcrc,
                actual: actual_fcrc,
            });
        }
        if index_raw_len > MAX_SEG_INDEX_RAW_BYTES as u64 {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter index_raw_len {index_raw_len} exceeds max {MAX_SEG_INDEX_RAW_BYTES}"
            )));
        }
        if index_comp_len > MAX_SEG_INDEX_COMP_BYTES as u64 {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter index_comp_len {index_comp_len} exceeds max {MAX_SEG_INDEX_COMP_BYTES}"
            )));
        }

        Ok(Self {
            version,
            flags,
            segment_id,
            index_offset,
            index_comp_len,
            index_raw_len,
            index_crc,
            first_step,
            last_step,
            footer_crc: expected_fcrc,
        })
    }
}

fn copy_file_slice<W: Write>(
    src_file: &File,
    src_offset: u64,
    len: u64,
    dst: &mut W,
    scratch: &mut [u8],
) -> Result<()> {
    let mut remaining = len;
    let mut cur = src_offset;
    while remaining > 0 {
        let to_read = remaining.min(scratch.len() as u64) as usize;
        read_slice_exact_at(src_file, cur, &mut scratch[..to_read])?;
        dst.write_all(&scratch[..to_read])?;
        cur = cur
            .checked_add(to_read as u64)
            .ok_or_else(|| ChronosError::CorruptBlock("file copy offset overflow".to_string()))?;
        remaining -= to_read as u64;
    }
    Ok(())
}

fn write_index_and_footer(
    writer: &mut BufWriter<File>,
    table: &SegmentIndexTable,
    segment_id: u32,
    index_offset: u64,
    first_step: u64,
    last_step: u64,
) -> Result<u64> {
    let raw_index = table.encode_raw()?;
    let comp_index = zstd::bulk::compress(&raw_index, DEFAULT_SEG_INDEX_ZSTD_LEVEL)
        .map_err(|e| ChronosError::CodecError(e.to_string()))?;
    if comp_index.len() > MAX_SEG_INDEX_COMP_BYTES {
        return Err(ChronosError::CorruptBlock(format!(
            "compressed SegmentIndexTable len {} exceeds max {MAX_SEG_INDEX_COMP_BYTES}",
            comp_index.len()
        )));
    }
    let index_crc = crc32c(&comp_index);
    let footer = SegmentFooter {
        version: WIRE_VERSION_V3,
        flags: 0,
        segment_id,
        index_offset,
        index_comp_len: comp_index.len() as u64,
        index_raw_len: raw_index.len() as u64,
        index_crc,
        first_step,
        last_step,
        footer_crc: 0,
    };
    writer.write_all(&comp_index)?;
    writer.write_all(&footer.encode())?;
    writer.flush()?;
    Ok(index_offset + comp_index.len() as u64 + SEG_FOOTER_LEN_V2 as u64)
}

/// Zero-recompression unified segment writer (`US-03`).
pub struct SegmentWriter;

impl SegmentWriter {
    /// Copies committed WAL steps into `sNNNNNN.seg` sorted across the 5 contiguous v3 sections.
    pub fn write_segment_from_wal(
        dir: &Path,
        segment_id: u32,
        batch_id: u64,
        wal_file: &File,
        wal_steps: &[&WalCommittedStep],
    ) -> Result<(SegmentMeta, SegmentReader)> {
        if wal_steps.is_empty() {
            return Err(ChronosError::InvalidState(
                "cannot flush empty WAL step list to segment".to_string(),
            ));
        }
        fs::create_dir_all(dir)?;
        let seg_name = segment_filename(segment_id);
        let seg_path = dir.join(&seg_name);
        let tmp_path = dir.join(format!("{seg_name}.tmp"));

        let mut summaries_src: Vec<&SegSummaryEntry> = Vec::new();
        let mut views_src: Vec<&SegViewEntry> = Vec::new();
        let mut weights_src: Vec<&SegBlockEntry> = Vec::new();
        let mut opt_src: Vec<&SegBlockEntry> = Vec::new();
        let mut smalls_src: Vec<&SegSmallEntry> = Vec::new();

        let mut first_step = u64::MAX;
        let mut last_step = 0u64;
        for step in wal_steps {
            first_step = first_step.min(step.step_id);
            last_step = last_step.max(step.step_id);
            summaries_src.extend(step.summaries.iter());
            views_src.extend(step.views.iter());
            for b in &step.blocks {
                if is_weights_section_class(b.tensor_class) {
                    weights_src.push(b);
                } else {
                    opt_src.push(b);
                }
            }
            smalls_src.extend(step.smalls.iter());
        }

        summaries_src.sort_by_key(|s| (s.step_id, s.tensor_id));
        views_src.sort_by_key(|v| (v.step_id, v.tensor_id));
        weights_src.sort_by_key(|b| (b.step_id, b.tensor_id, b.tensor_class));
        opt_src.sort_by_key(|b| (b.step_id, b.tensor_id, b.tensor_class));
        smalls_src.sort_by(|a, b| a.step_id.cmp(&b.step_id).then_with(|| a.name.cmp(&b.name)));

        let mut table = SegmentIndexTable::default();
        let mut cursor: u64 = 0;
        let mut scratch = vec![0u8; IO_CHUNK_BYTES];

        let file_len = {
            let f = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(f);

            // Section 0: SUMMARY
            let sec0_start = cursor;
            for s in &summaries_src {
                copy_file_slice(wal_file, s.file_offset, s.total_len, &mut writer, &mut scratch)?;
                table.summaries.push(SegSummaryEntry {
                    step_id: s.step_id,
                    tensor_id: s.tensor_id,
                    file_offset: cursor,
                    total_len: s.total_len,
                });
                cursor += s.total_len;
            }
            table.section_spans[SEC_SUMMARY] = (sec0_start, cursor - sec0_start);

            // Section 1: WEIGHTS (Master, Derived, Buffer)
            let sec1_start = cursor;
            for b in &weights_src {
                copy_file_slice(wal_file, b.file_offset, b.total_len, &mut writer, &mut scratch)?;
                table.blocks.push(SegBlockEntry {
                    step_id: b.step_id,
                    tensor_id: b.tensor_id,
                    tensor_class: b.tensor_class,
                    pred_mode: b.pred_mode,
                    chain_depth: b.chain_depth,
                    ref_step_id: b.ref_step_id,
                    file_offset: cursor,
                    total_len: b.total_len,
                });
                cursor += b.total_len;
            }
            table.section_spans[SEC_WEIGHTS] = (sec1_start, cursor - sec1_start);

            // Section 2: OPTIMIZER (M, V)
            let sec2_start = cursor;
            for b in &opt_src {
                copy_file_slice(wal_file, b.file_offset, b.total_len, &mut writer, &mut scratch)?;
                table.blocks.push(SegBlockEntry {
                    step_id: b.step_id,
                    tensor_id: b.tensor_id,
                    tensor_class: b.tensor_class,
                    pred_mode: b.pred_mode,
                    chain_depth: b.chain_depth,
                    ref_step_id: b.ref_step_id,
                    file_offset: cursor,
                    total_len: b.total_len,
                });
                cursor += b.total_len;
            }
            table.section_spans[SEC_OPTIMIZER] = (sec2_start, cursor - sec2_start);

            // Section 3: VIEW
            let sec3_start = cursor;
            for v in &views_src {
                copy_file_slice(wal_file, v.file_offset, v.total_len, &mut writer, &mut scratch)?;
                table.views.push(SegViewEntry {
                    step_id: v.step_id,
                    tensor_id: v.tensor_id,
                    ref_step_id: v.ref_step_id,
                    file_offset: cursor,
                    total_len: v.total_len,
                });
                cursor += v.total_len;
            }
            table.section_spans[SEC_VIEW] = (sec3_start, cursor - sec3_start);

            // Section 4: SMALL
            let sec4_start = cursor;
            for s in &smalls_src {
                copy_file_slice(wal_file, s.file_offset, s.total_len, &mut writer, &mut scratch)?;
                table.smalls.push(SegSmallEntry {
                    step_id: s.step_id,
                    name: s.name.clone(),
                    file_offset: cursor,
                    total_len: s.total_len,
                });
                cursor += s.total_len;
            }
            table.section_spans[SEC_SMALL] = (sec4_start, cursor - sec4_start);

            let total_len = write_index_and_footer(
                &mut writer,
                &table,
                segment_id,
                cursor,
                first_step,
                last_step,
            )?;
            let inner = writer
                .into_inner()
                .map_err(|e| ChronosError::Io(e.into_error()))?;
            inner.sync_all()?;
            total_len
        };

        fs::rename(&tmp_path, &seg_path)?;
        sync_dir(dir);

        let n_records = (table.summaries.len()
            + table.views.len()
            + table.blocks.len()
            + table.smalls.len()) as u64;
        let meta = SegmentMeta {
            segment_id,
            tier_state: SegmentTierState::Full,
            batch_id,
            first_step,
            last_step,
            step_count: wal_steps.len() as u32,
            n_records,
            file_len,
        };
        let reader = SegmentReader::open(&seg_path, segment_id)?;
        Ok((meta, reader))
    }
}

/// Ordered 5-section streaming writer for multi-step segment compaction/pruning (`prune_steps`).
pub(crate) struct CompactedSegmentWriter {
    dir: PathBuf,
    segment_id: u32,
    seg_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    table: SegmentIndexTable,
    cursor: u64,
    stage: usize,
    sec_start: u64,
    scratch: Vec<u8>,
    finished: bool,
}

impl Drop for CompactedSegmentWriter {
    fn drop(&mut self) {
        drop(self.writer.take());
        if !self.finished {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

impl CompactedSegmentWriter {
    pub(crate) fn create(dir: &Path, segment_id: u32) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let seg_name = segment_filename(segment_id);
        let seg_path = dir.join(&seg_name);
        let tmp_path = dir.join(format!("{seg_name}.tmp"));
        let file = File::create(&tmp_path)?;
        let writer = BufWriter::with_capacity(STREAM_WRITER_BUF_BYTES, file);
        Ok(Self {
            dir: dir.to_path_buf(),
            segment_id,
            seg_path,
            tmp_path,
            writer: Some(writer),
            table: SegmentIndexTable::default(),
            cursor: 0,
            stage: SEC_SUMMARY,
            sec_start: 0,
            scratch: vec![0u8; IO_CHUNK_BYTES],
            finished: false,
        })
    }

    fn advance_stage(&mut self, target: usize) -> Result<()> {
        if target < self.stage {
            return Err(ChronosError::InvalidState(format!(
                "out-of-order CompactedSegmentWriter section transition {} -> {target}",
                self.stage
            )));
        }
        while self.stage < target {
            self.table.section_spans[self.stage] = (self.sec_start, self.cursor - self.sec_start);
            self.stage += 1;
            self.sec_start = self.cursor;
        }
        Ok(())
    }

    pub(crate) fn copy_summary(&mut self, src: &File, entry: &SegSummaryEntry) -> Result<()> {
        self.advance_stage(SEC_SUMMARY)?;
        let w = self.writer.as_mut().expect("CompactedSegmentWriter active");
        copy_file_slice(src, entry.file_offset, entry.total_len, w, &mut self.scratch)?;
        self.table.summaries.push(SegSummaryEntry {
            step_id: entry.step_id,
            tensor_id: entry.tensor_id,
            file_offset: self.cursor,
            total_len: entry.total_len,
        });
        self.cursor += entry.total_len;
        Ok(())
    }

    pub(crate) fn copy_view(&mut self, src: &File, entry: &SegViewEntry) -> Result<()> {
        self.advance_stage(SEC_VIEW)?;
        let w = self.writer.as_mut().expect("CompactedSegmentWriter active");
        copy_file_slice(src, entry.file_offset, entry.total_len, w, &mut self.scratch)?;
        self.table.views.push(SegViewEntry {
            step_id: entry.step_id,
            tensor_id: entry.tensor_id,
            ref_step_id: entry.ref_step_id,
            file_offset: self.cursor,
            total_len: entry.total_len,
        });
        self.cursor += entry.total_len;
        Ok(())
    }

    pub(crate) fn write_view_bytes(
        &mut self,
        step_id: u64,
        tensor_id: u32,
        ref_step_id: u64,
        bytes: &[u8],
    ) -> Result<()> {
        self.advance_stage(SEC_VIEW)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("CompactedSegmentWriter active")
            .write_all(bytes)?;
        self.table.views.push(SegViewEntry {
            step_id,
            tensor_id,
            ref_step_id,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    pub(crate) fn copy_block(&mut self, src: &File, entry: &SegBlockEntry) -> Result<()> {
        let target_sec = if is_weights_section_class(entry.tensor_class) {
            SEC_WEIGHTS
        } else {
            SEC_OPTIMIZER
        };
        self.advance_stage(target_sec)?;
        let w = self.writer.as_mut().expect("CompactedSegmentWriter active");
        copy_file_slice(src, entry.file_offset, entry.total_len, w, &mut self.scratch)?;
        self.table.blocks.push(SegBlockEntry {
            step_id: entry.step_id,
            tensor_id: entry.tensor_id,
            tensor_class: entry.tensor_class,
            pred_mode: entry.pred_mode,
            chain_depth: entry.chain_depth,
            ref_step_id: entry.ref_step_id,
            file_offset: self.cursor,
            total_len: entry.total_len,
        });
        self.cursor += entry.total_len;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_block_bytes(
        &mut self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
        pred_mode: PredMode,
        chain_depth: u8,
        ref_step_id: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let target_sec = if is_weights_section_class(tensor_class) {
            SEC_WEIGHTS
        } else {
            SEC_OPTIMIZER
        };
        self.advance_stage(target_sec)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("CompactedSegmentWriter active")
            .write_all(bytes)?;
        self.table.blocks.push(SegBlockEntry {
            step_id,
            tensor_id,
            tensor_class,
            pred_mode,
            chain_depth,
            ref_step_id,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    pub(crate) fn copy_small(&mut self, src: &File, entry: &SegSmallEntry) -> Result<()> {
        self.advance_stage(SEC_SMALL)?;
        let w = self.writer.as_mut().expect("CompactedSegmentWriter active");
        copy_file_slice(src, entry.file_offset, entry.total_len, w, &mut self.scratch)?;
        self.table.smalls.push(SegSmallEntry {
            step_id: entry.step_id,
            name: entry.name.clone(),
            file_offset: self.cursor,
            total_len: entry.total_len,
        });
        self.cursor += entry.total_len;
        Ok(())
    }

    pub(crate) fn copy_file_range(
        &mut self,
        target_sec: usize,
        src: &File,
        src_offset: u64,
        len: u64,
    ) -> Result<u64> {
        self.advance_stage(target_sec)?;
        let out_off = self.cursor;
        let w = self.writer.as_mut().expect("CompactedSegmentWriter active");
        copy_file_slice(src, src_offset, len, w, &mut self.scratch)?;
        self.cursor += len;
        Ok(out_off)
    }

    pub(crate) fn push_summary_entry(&mut self, entry: SegSummaryEntry) {
        self.table.summaries.push(entry);
    }

    pub(crate) fn push_block_entry(&mut self, entry: SegBlockEntry) {
        self.table.blocks.push(entry);
    }

    pub(crate) fn push_view_entry(&mut self, entry: SegViewEntry) {
        self.table.views.push(entry);
    }

    #[allow(dead_code)]
    pub(crate) fn push_small_entry(&mut self, entry: SegSmallEntry) {
        self.table.smalls.push(entry);
    }

    pub(crate) fn write_small_bytes(&mut self, step_id: u64, name: String, bytes: &[u8]) -> Result<()> {
        self.advance_stage(SEC_SMALL)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("CompactedSegmentWriter active")
            .write_all(bytes)?;
        self.table.smalls.push(SegSmallEntry {
            step_id,
            name,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        first_step: u64,
        last_step: u64,
        step_count: u32,
        batch_id: u64,
        tier_state: SegmentTierState,
    ) -> Result<(SegmentMeta, SegmentReader)> {
        self.advance_stage(SEC_SMALL)?;
        self.table.section_spans[SEC_SMALL] = (self.sec_start, self.cursor - self.sec_start);
        self.table.summaries.sort_by_key(|s| (s.step_id, s.tensor_id));
        self.table.views.sort_by_key(|v| (v.step_id, v.tensor_id));
        self.table
            .blocks
            .sort_by_key(|b| (b.step_id, b.tensor_id, b.tensor_class));
        self.table
            .smalls
            .sort_by(|a, b| a.step_id.cmp(&b.step_id).then_with(|| a.name.cmp(&b.name)));

        let mut writer = self.writer.take().expect("CompactedSegmentWriter active");
        let file_len = write_index_and_footer(
            &mut writer,
            &self.table,
            self.segment_id,
            self.cursor,
            first_step,
            last_step,
        )?;
        let inner = writer
            .into_inner()
            .map_err(|e| ChronosError::Io(e.into_error()))?;
        inner.sync_all()?;
        drop(inner);

        fs::rename(&self.tmp_path, &self.seg_path)?;
        self.finished = true;
        sync_dir(&self.dir);

        let n_records = (self.table.summaries.len()
            + self.table.views.len()
            + self.table.blocks.len()
            + self.table.smalls.len()) as u64;
        let meta = SegmentMeta {
            segment_id: self.segment_id,
            tier_state,
            batch_id,
            first_step,
            last_step,
            step_count,
            n_records,
            file_len,
        };
        let reader = SegmentReader::open(&self.seg_path, self.segment_id)?;
        Ok((meta, reader))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StreamSectionStage {
    Weights = 1,
    Optimizer = 2,
    View = 3,
    Small = 4,
}

/// Single-pass Direct-to-Segment streaming writer (`US-08`).
///
/// Reserves `[0 .. 356 * reserved_summary_slots)` for Section 0 (`SUMMARY`), streams
/// Sections 1..=4 directly to `sNNNNNN.seg.tmp` in 1x physical I/O, appends the index + footer,
/// then backfills Section 0 via `write_all_at(0, ...)` before `sync_all` + atomic `rename`.
pub struct StreamingSegmentWriter {
    dir: PathBuf,
    segment_id: u32,
    step_id: u64,
    seg_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    table: SegmentIndexTable,
    reserved_summary_slots: usize,
    summary_reserved_bytes: u64,
    cursor: u64,
    stage: StreamSectionStage,
    sec_start: u64,
    finished: bool,
}

impl Drop for StreamingSegmentWriter {
    fn drop(&mut self) {
        drop(self.writer.take());
        if !self.finished {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

impl StreamingSegmentWriter {
    /// Creates `sNNNNNN.seg.tmp` and reserves fixed-width Section 0 (`356 * n_summary_slots`).
    pub fn create(
        dir: &Path,
        segment_id: u32,
        step_id: u64,
        n_summary_slots: usize,
    ) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let seg_name = segment_filename(segment_id);
        let seg_path = dir.join(&seg_name);
        let tmp_path = dir.join(format!("{seg_name}.tmp"));

        let summary_reserved_bytes = (n_summary_slots as u64)
            .checked_mul(SUMMARY_RECORD_LEN_V2 as u64)
            .ok_or_else(|| ChronosError::CorruptBlock("summary_reserved_bytes overflow".to_string()))?;

        let mut file = File::create(&tmp_path)?;
        if summary_reserved_bytes > 0 {
            file.seek(SeekFrom::Start(summary_reserved_bytes))?;
        }
        let writer = BufWriter::with_capacity(STREAM_WRITER_BUF_BYTES, file);
        let mut table = SegmentIndexTable::default();
        table.section_spans[SEC_SUMMARY] = (0, summary_reserved_bytes);
        table.section_spans[SEC_WEIGHTS] = (summary_reserved_bytes, 0);
        table.section_spans[SEC_OPTIMIZER] = (summary_reserved_bytes, 0);
        table.section_spans[SEC_VIEW] = (summary_reserved_bytes, 0);
        table.section_spans[SEC_SMALL] = (summary_reserved_bytes, 0);

        Ok(Self {
            dir: dir.to_path_buf(),
            segment_id,
            step_id,
            seg_path,
            tmp_path,
            writer: Some(writer),
            table,
            reserved_summary_slots: n_summary_slots,
            summary_reserved_bytes,
            cursor: summary_reserved_bytes,
            stage: StreamSectionStage::Weights,
            sec_start: summary_reserved_bytes,
            finished: false,
        })
    }

    fn advance_stage(&mut self, target: StreamSectionStage) -> Result<()> {
        if target < self.stage {
            return Err(ChronosError::InvalidState(format!(
                "out-of-order StreamingSegmentWriter section transition {:?} -> {:?}",
                self.stage, target
            )));
        }
        while self.stage < target {
            let cur_idx = self.stage as usize;
            self.table.section_spans[cur_idx] = (self.sec_start, self.cursor - self.sec_start);
            self.stage = match self.stage {
                StreamSectionStage::Weights => StreamSectionStage::Optimizer,
                StreamSectionStage::Optimizer => StreamSectionStage::View,
                StreamSectionStage::View => StreamSectionStage::Small,
                StreamSectionStage::Small => break,
            };
            self.sec_start = self.cursor;
        }
        Ok(())
    }

    /// Streams one `CKVW` record into Section 3 (`VIEW`).
    pub fn write_view(&mut self, tensor_id: u32, ref_step_id: u64, bytes: &[u8]) -> Result<()> {
        self.advance_stage(StreamSectionStage::View)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("StreamingSegmentWriter active")
            .write_all(bytes)?;
        self.table.views.push(SegViewEntry {
            step_id: self.step_id,
            tensor_id,
            ref_step_id,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    /// Streams one `CKBK` weight-class (`Master`, `Derived`, `Buffer`) record into Section 1 (`WEIGHTS`).
    pub fn write_weight_block(
        &mut self,
        tensor_id: u32,
        tensor_class: TensorClass,
        pred_mode: PredMode,
        chain_depth: u8,
        ref_step_id: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if !is_weights_section_class(tensor_class) {
            return Err(ChronosError::InvalidState(format!(
                "write_weight_block called with optimizer class {tensor_class:?}"
            )));
        }
        self.advance_stage(StreamSectionStage::Weights)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("StreamingSegmentWriter active")
            .write_all(bytes)?;
        self.table.blocks.push(SegBlockEntry {
            step_id: self.step_id,
            tensor_id,
            tensor_class,
            pred_mode,
            chain_depth,
            ref_step_id,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    /// Streams one `CKBK` optimizer-class (`M`, `V`) record into Section 2 (`OPTIMIZER`).
    pub fn write_optimizer_block(
        &mut self,
        tensor_id: u32,
        tensor_class: TensorClass,
        pred_mode: PredMode,
        chain_depth: u8,
        ref_step_id: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if is_weights_section_class(tensor_class) {
            return Err(ChronosError::InvalidState(format!(
                "write_optimizer_block called with weights class {tensor_class:?}"
            )));
        }
        self.advance_stage(StreamSectionStage::Optimizer)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("StreamingSegmentWriter active")
            .write_all(bytes)?;
        self.table.blocks.push(SegBlockEntry {
            step_id: self.step_id,
            tensor_id,
            tensor_class,
            pred_mode,
            chain_depth,
            ref_step_id,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    /// Streams one `CKSM` record into Section 4 (`SMALL`).
    pub fn write_small(&mut self, name: String, bytes: &[u8]) -> Result<()> {
        self.advance_stage(StreamSectionStage::Small)?;
        let len = bytes.len() as u64;
        self.writer
            .as_mut()
            .expect("StreamingSegmentWriter active")
            .write_all(bytes)?;
        self.table.smalls.push(SegSmallEntry {
            step_id: self.step_id,
            name,
            file_offset: self.cursor,
            total_len: len,
        });
        self.cursor += len;
        Ok(())
    }

    /// Finalizes `SegmentIndexTable`, `CKSG` footer, backfills Section 0 (`SUMMARY`), syncs, and atomically renames.
    pub fn finish(
        self,
        summaries: Vec<(u32, Vec<u8>)>,
    ) -> Result<(SegmentMeta, SegmentReader)> {
        self.finish_with_batch(summaries, 0)
    }

    /// Finalizes `StreamingSegmentWriter` tagging the output `SegmentMeta` with `batch_id`.
    pub fn finish_with_batch(
        mut self,
        mut summaries: Vec<(u32, Vec<u8>)>,
        batch_id: u64,
    ) -> Result<(SegmentMeta, SegmentReader)> {
        if summaries.len() != self.reserved_summary_slots {
            return Err(ChronosError::InvalidState(format!(
                "StreamingSegmentWriter summary count {} != reserved {}",
                summaries.len(),
                self.reserved_summary_slots
            )));
        }
        self.advance_stage(StreamSectionStage::Small)?;
        self.table.section_spans[SEC_SMALL] = (self.sec_start, self.cursor - self.sec_start);

        summaries.sort_by_key(|(tid, _)| *tid);
        let mut summary_buf = Vec::with_capacity(self.summary_reserved_bytes as usize);
        let mut sum_off = 0u64;
        for (tid, bytes) in summaries {
            if bytes.len() != SUMMARY_RECORD_LEN_V2 {
                return Err(ChronosError::CorruptBlock(format!(
                    "CKSU len {} != {SUMMARY_RECORD_LEN_V2}",
                    bytes.len()
                )));
            }
            self.table.summaries.push(SegSummaryEntry {
                step_id: self.step_id,
                tensor_id: tid,
                file_offset: sum_off,
                total_len: SUMMARY_RECORD_LEN_V2 as u64,
            });
            summary_buf.extend_from_slice(&bytes);
            sum_off += SUMMARY_RECORD_LEN_V2 as u64;
        }
        debug_assert_eq!(sum_off, self.summary_reserved_bytes);

        self.table.views.sort_by_key(|v| (v.step_id, v.tensor_id));
        self.table
            .blocks
            .sort_by_key(|b| (b.step_id, b.tensor_id, b.tensor_class));
        self.table
            .smalls
            .sort_by(|a, b| a.step_id.cmp(&b.step_id).then_with(|| a.name.cmp(&b.name)));

        let raw_index = self.table.encode_raw()?;
        let comp_index = zstd::bulk::compress(&raw_index, DEFAULT_SEG_INDEX_ZSTD_LEVEL)
            .map_err(|e| ChronosError::CodecError(e.to_string()))?;
        if comp_index.len() > MAX_SEG_INDEX_COMP_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "compressed SegmentIndexTable len {} exceeds max {MAX_SEG_INDEX_COMP_BYTES}",
                comp_index.len()
            )));
        }
        let index_crc = crc32c(&comp_index);
        let footer = SegmentFooter {
            version: WIRE_VERSION_V3,
            flags: 0,
            segment_id: self.segment_id,
            index_offset: self.cursor,
            index_comp_len: comp_index.len() as u64,
            index_raw_len: raw_index.len() as u64,
            index_crc,
            first_step: self.step_id,
            last_step: self.step_id,
            footer_crc: 0,
        };
        let mut writer = self.writer.take().expect("StreamingSegmentWriter active");
        writer.write_all(&comp_index)?;
        writer.write_all(&footer.encode())?;
        writer.flush()?;
        let file_len = self.cursor + comp_index.len() as u64 + SEG_FOOTER_LEN_V2 as u64;

        let inner = writer
            .into_inner()
            .map_err(|e| ChronosError::Io(e.into_error()))?;
        if !summary_buf.is_empty() {
            write_all_at(&inner, 0, &summary_buf)?;
        }
        inner.sync_all()?;
        drop(inner);

        fs::rename(&self.tmp_path, &self.seg_path)?;
        self.finished = true;
        sync_dir(&self.dir);

        let n_records = (self.table.summaries.len()
            + self.table.views.len()
            + self.table.blocks.len()
            + self.table.smalls.len()) as u64;
        let meta = SegmentMeta {
            segment_id: self.segment_id,
            tier_state: SegmentTierState::Full,
            batch_id,
            first_step: self.step_id,
            last_step: self.step_id,
            step_count: 1,
            n_records,
            file_len,
        };
        let reader = SegmentReader::open(&self.seg_path, self.segment_id)?;
        Ok((meta, reader))
    }
}

/// Strict O(1)-trailer reader for an immutable unified segment (`sNNNNNN.seg`).
pub struct SegmentReader {
    path: PathBuf,
    segment_id: u32,
    file: File,
    file_len: u64,
    footer: SegmentFooter,
    index: SegmentIndexTable,
    summary_by_key: HashMap<(u64, u32), usize>,
    view_by_key: HashMap<(u64, u32), usize>,
    block_by_key: HashMap<(u64, u32, TensorClass), usize>,
    blocks_by_step: HashMap<u64, Vec<usize>>,
    smalls_by_step: HashMap<u64, Vec<usize>>,
    summaries_by_step: HashMap<u64, Vec<usize>>,
    views_by_step: HashMap<u64, Vec<usize>>,
}

impl SegmentReader {
    /// Strictly opens and validates a unified segment file in a single `64 KiB` tail `pread`
    /// whenever `SegmentFooter` + compressed `SegmentIndexTable` fit in `64 KiB` (`US-03`, `US-06`).
    pub fn open(path: &Path, expected_segment_id: u32) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < SEG_FOOTER_LEN_V2 as u64 {
            return Err(ChronosError::TruncatedInput);
        }

        let tail_len = usize::try_from(file_len.min(65_536)).unwrap_or(65_536);
        let tail_off = file_len - tail_len as u64;
        let tail_buf = read_exact_at(&file, tail_off, tail_len)?;

        let footer_off = file_len - SEG_FOOTER_LEN_V2 as u64;
        let footer = SegmentFooter::decode(&tail_buf[tail_len - SEG_FOOTER_LEN_V2..])?;
        if footer.segment_id != expected_segment_id {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter segment_id {} != expected {expected_segment_id}",
                footer.segment_id
            )));
        }

        let expected_footer_off = footer
            .index_offset
            .checked_add(footer.index_comp_len)
            .ok_or_else(|| ChronosError::CorruptBlock("segment footer offset overflow".to_string()))?;
        if expected_footer_off != footer_off {
            return Err(ChronosError::CorruptBlock(format!(
                "SegmentFooter index_offset+index_comp_len ({expected_footer_off}) != footer_off ({footer_off})"
            )));
        }

        let comp_len_usize = usize::try_from(footer.index_comp_len)
            .map_err(|_| ChronosError::CorruptBlock("index_comp_len overflows usize".to_string()))?;
        let raw_len_usize = usize::try_from(footer.index_raw_len)
            .map_err(|_| ChronosError::CorruptBlock("index_raw_len overflows usize".to_string()))?;

        let owned_comp_fallback;
        let comp_bytes: &[u8] = if footer.index_offset >= tail_off {
            let rel_start = (footer.index_offset - tail_off) as usize;
            let rel_end = rel_start + comp_len_usize;
            &tail_buf[rel_start..rel_end]
        } else {
            owned_comp_fallback = read_exact_at(&file, footer.index_offset, comp_len_usize)?;
            &owned_comp_fallback
        };
        let actual_icrc = crc32c(comp_bytes);
        if actual_icrc != footer.index_crc {
            return Err(ChronosError::CrcMismatch {
                context: "SegmentIndexTable",
                expected: footer.index_crc,
                actual: actual_icrc,
            });
        }

        let dec = zstd::stream::Decoder::new(Cursor::new(comp_bytes))
            .map_err(|e| ChronosError::CodecError(e.to_string()))?;
        let mut raw_bytes = Vec::with_capacity(raw_len_usize.min(STREAM_PREALLOC_CAP));
        dec.take(footer.index_raw_len.saturating_add(1))
            .read_to_end(&mut raw_bytes)
            .map_err(|e| ChronosError::CodecError(e.to_string()))?;
        if raw_bytes.len() != raw_len_usize {
            return Err(ChronosError::CorruptBlock(format!(
                "decompressed SegmentIndexTable len {} != expected {raw_len_usize}",
                raw_bytes.len()
            )));
        }

        let index = SegmentIndexTable::decode_raw(&raw_bytes)?;
        let sections_end = index.section_spans[SEC_SMALL]
            .0
            .checked_add(index.section_spans[SEC_SMALL].1)
            .ok_or_else(|| ChronosError::CorruptBlock("sections_end overflow".to_string()))?;
        if sections_end != footer.index_offset {
            return Err(ChronosError::CorruptBlock(format!(
                "sections_end {sections_end} != footer.index_offset {}",
                footer.index_offset
            )));
        }

        let mut summary_by_key = HashMap::with_capacity(index.summaries.len());
        let mut summaries_by_step: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, s) in index.summaries.iter().enumerate() {
            summary_by_key.insert((s.step_id, s.tensor_id), idx);
            summaries_by_step.entry(s.step_id).or_default().push(idx);
        }

        let mut view_by_key = HashMap::with_capacity(index.views.len());
        let mut views_by_step: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, v) in index.views.iter().enumerate() {
            view_by_key.insert((v.step_id, v.tensor_id), idx);
            views_by_step.entry(v.step_id).or_default().push(idx);
        }

        let mut block_by_key = HashMap::with_capacity(index.blocks.len());
        let mut blocks_by_step: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, b) in index.blocks.iter().enumerate() {
            block_by_key.insert((b.step_id, b.tensor_id, b.tensor_class), idx);
            blocks_by_step.entry(b.step_id).or_default().push(idx);
        }

        let mut smalls_by_step: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, s) in index.smalls.iter().enumerate() {
            smalls_by_step.entry(s.step_id).or_default().push(idx);
        }

        Ok(Self {
            path: path.to_path_buf(),
            segment_id: footer.segment_id,
            file,
            file_len,
            footer,
            index,
            summary_by_key,
            view_by_key,
            block_by_key,
            blocks_by_step,
            smalls_by_step,
            summaries_by_step,
            views_by_step,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn segment_id(&self) -> u32 {
        self.segment_id
    }

    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    #[must_use]
    pub const fn footer(&self) -> &SegmentFooter {
        &self.footer
    }

    #[must_use]
    pub const fn index(&self) -> &SegmentIndexTable {
        &self.index
    }

    #[must_use]
    pub const fn file(&self) -> &File {
        &self.file
    }

    /// Reads raw bytes for an arbitrary indexed slice from this segment.
    pub fn read_slice(&self, offset: u64, total_len: u64) -> Result<Vec<u8>> {
        let len_usize = usize::try_from(total_len)
            .map_err(|_| ChronosError::CorruptBlock("segment slice len overflows usize".to_string()))?;
        read_exact_at(&self.file, offset, len_usize)
    }

    /// Reads the entire contiguous Section 0 (`SUMMARY`) span in a single `pread` syscall (`US-10`).
    pub fn read_summary_section(&self) -> Result<(u64, Vec<u8>)> {
        let (off, len) = self.index.section_spans[SEC_SUMMARY];
        let bytes = self.read_slice(off, len)?;
        Ok((off, bytes))
    }

    #[must_use]
    pub fn find_summary(&self, step_id: u64, tensor_id: u32) -> Option<&SegSummaryEntry> {
        self.summary_by_key
            .get(&(step_id, tensor_id))
            .map(|&i| &self.index.summaries[i])
    }

    #[must_use]
    pub fn find_view(&self, step_id: u64, tensor_id: u32) -> Option<&SegViewEntry> {
        self.view_by_key
            .get(&(step_id, tensor_id))
            .map(|&i| &self.index.views[i])
    }

    #[must_use]
    pub fn find_block(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
    ) -> Option<&SegBlockEntry> {
        self.block_by_key
            .get(&(step_id, tensor_id, tensor_class))
            .map(|&i| &self.index.blocks[i])
    }

    pub fn step_blocks(&self, step_id: u64) -> Vec<&SegBlockEntry> {
        self.blocks_by_step
            .get(&step_id)
            .map(|idxs| idxs.iter().map(|&i| &self.index.blocks[i]).collect())
            .unwrap_or_default()
    }

    pub fn step_smalls(&self, step_id: u64) -> Vec<&SegSmallEntry> {
        self.smalls_by_step
            .get(&step_id)
            .map(|idxs| idxs.iter().map(|&i| &self.index.smalls[i]).collect())
            .unwrap_or_default()
    }

    pub fn step_summaries(&self, step_id: u64) -> Vec<&SegSummaryEntry> {
        self.summaries_by_step
            .get(&step_id)
            .map(|idxs| idxs.iter().map(|&i| &self.index.summaries[i]).collect())
            .unwrap_or_default()
    }

    pub fn step_views(&self, step_id: u64) -> Vec<&SegViewEntry> {
        self.views_by_step
            .get(&step_id)
            .map(|idxs| idxs.iter().map(|&i| &self.index.views[i]).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_footer_and_index_table_nonzero_roundtrip() {
        let footer = SegmentFooter {
            version: WIRE_VERSION_V3,
            flags: 0,
            segment_id: 7,
            index_offset: 123_456,
            index_comp_len: 4_096,
            index_raw_len: 16_384,
            index_crc: 0xdead_beef,
            first_step: 100,
            last_step: 115,
            footer_crc: 0,
        };
        let fbytes = footer.encode();
        let fdec = SegmentFooter::decode(&fbytes).unwrap();
        assert_eq!(fdec.segment_id, 7);
        assert_eq!(fdec.index_offset, 123_456);
        assert_eq!(fdec.index_comp_len, 4_096);
        assert_eq!(fdec.index_raw_len, 16_384);
        assert_eq!(fdec.index_crc, 0xdead_beef);
        assert_eq!(fdec.first_step, 100);
        assert_eq!(fdec.last_step, 115);

        let table = SegmentIndexTable {
            section_spans: [(0, 356), (356, 1024), (1380, 2048), (3428, 512), (3940, 200)],
            summaries: vec![SegSummaryEntry {
                step_id: 100,
                tensor_id: 1,
                file_offset: 0,
                total_len: 356,
            }],
            views: vec![SegViewEntry {
                step_id: 100,
                tensor_id: 1,
                ref_step_id: u64::MAX,
                file_offset: 3428,
                total_len: 512,
            }],
            blocks: vec![
                SegBlockEntry {
                    step_id: 100,
                    tensor_id: 1,
                    tensor_class: TensorClass::Master,
                    pred_mode: PredMode::SubPrev,
                    chain_depth: 3,
                    ref_step_id: 99,
                    file_offset: 356,
                    total_len: 1024,
                },
                SegBlockEntry {
                    step_id: 100,
                    tensor_id: 2,
                    tensor_class: TensorClass::V,
                    pred_mode: PredMode::None,
                    chain_depth: 0,
                    ref_step_id: 0,
                    file_offset: 1380,
                    total_len: 2048,
                },
            ],
            smalls: vec![SegSmallEntry {
                step_id: 100,
                name: "trainer_state".to_string(),
                file_offset: 3940,
                total_len: 200,
            }],
        };

        let raw = table.encode_raw().unwrap();
        let dec = SegmentIndexTable::decode_raw(&raw).unwrap();
        assert_eq!(dec, table);
    }

    #[test]
    fn segment_index_rejects_out_of_span_and_corrupt_footer() {
        let mut table = SegmentIndexTable {
            section_spans: [(0, 356), (356, 0), (356, 0), (356, 0), (356, 0)],
            summaries: vec![SegSummaryEntry {
                step_id: 0,
                tensor_id: 0,
                file_offset: 100,
                total_len: 300, // ends at 400 > 356!
            }],
            ..Default::default()
        };
        let bad_raw = table.encode_raw().unwrap();
        assert!(matches!(
            SegmentIndexTable::decode_raw(&bad_raw).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Block placed in wrong section (M in WEIGHTS span) rejected
        table.summaries.clear();
        table.section_spans = [(0, 0), (0, 100), (100, 0), (100, 0), (100, 0)];
        table.blocks.push(SegBlockEntry {
            step_id: 0,
            tensor_id: 0,
            tensor_class: TensorClass::M,
            pred_mode: PredMode::None,
            chain_depth: 0,
            ref_step_id: 0,
            file_offset: 0,
            total_len: 100,
        });
        let wrong_sec = table.encode_raw().unwrap();
        assert!(matches!(
            SegmentIndexTable::decode_raw(&wrong_sec).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Footer bit flip -> CrcMismatch
        let footer = SegmentFooter {
            version: WIRE_VERSION_V3,
            flags: 0,
            segment_id: 1,
            index_offset: 0,
            index_comp_len: 10,
            index_raw_len: 20,
            index_crc: 1,
            first_step: 0,
            last_step: 1,
            footer_crc: 0,
        };
        let mut fbytes = footer.encode();
        fbytes[10] ^= 0x01;
        assert!(matches!(
            SegmentFooter::decode(&fbytes).unwrap_err(),
            ChronosError::CrcMismatch { context: "SegmentFooter", .. }
        ));
    }
}
