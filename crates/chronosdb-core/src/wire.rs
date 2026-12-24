//! Little-endian wire serialization for `BlockHeader`, `ChunkDir`, `PlaneDesc`, and `SmallRecord`.

use std::borrow::Cow;

use crc32c::crc32c;
use xxhash_rust::xxh3::xxh3_64;

use crate::block::{compress_zstd_tls, decompress_zstd_tls_exact};
use crate::error::{ChronosError, Result};
use crate::types::{
    Codec, DType, DerivedRule, PlaneCodec, PredMode, TensorClass, TransformMode, MAGIC_BLOCK,
    MAGIC_SMALL,
};

/// Legacy v1 wire format version (rejected by all v3 decoders).
pub const WIRE_VERSION_V1: u16 = 1;
/// Legacy v2 wire format version (rejected by all v3 decoders).
pub const WIRE_VERSION_V2: u16 = 2;
/// Current v3 wire format version.
pub const WIRE_VERSION_V3: u16 = 3;
/// Minimum v2 `BlockHeader` length in bytes.
pub const BLOCK_HEADER_LEN_V2: u32 = 80;
/// Minimum v2 `SmallRecord` header length in bytes.
pub const SMALL_HEADER_LEN_V2: u32 = 56;
/// On-disk size of each packed `PlaneDesc` entry in bytes (`CKBK` v2).
pub const PLANE_DESC_WIRE_LEN: usize = 4;
/// Number of low bits reserved for `compressed_len` in packed `PlaneDesc`.
pub const PLANE_LEN_BITS: u32 = 29;
/// Bitmask for `compressed_len` in packed `PlaneDesc`.
pub const PLANE_LEN_MASK: u32 = (1u32 << PLANE_LEN_BITS) - 1;
/// Maximum allowed compressed byte length of a single plane (`512 MiB - 1 B`).
pub const MAX_PLANE_COMPRESSED_LEN: u32 = PLANE_LEN_MASK;

/// Upper cap for initial `Vec::with_capacity` during streaming decompression of untrusted inputs.
pub(crate) const STREAM_PREALLOC_CAP: usize = 64 * 1024;
/// Maximum allowed uncompressed `SmallRecord` payload size (256 MiB) to prevent OOM DoS.
const MAX_SMALL_RECORD_RAW_BYTES: usize = 256 * 1024 * 1024;

/// Sequential little-endian slice reader that advances its cursor automatically.
#[derive(Debug, Clone, Copy)]
pub struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    /// Creates a new cursor at offset 0 over `buf`.
    #[must_use]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Returns the current byte offset within the underlying slice.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Returns the number of unread bytes remaining.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Returns `true` when all bytes have been consumed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// Returns the unread tail slice without advancing the cursor.
    #[must_use]
    pub fn remaining_slice(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    /// Reads `n` bytes and advances `pos` by `n`, returning `TruncatedInput` without advancing on bounds failure.
    pub fn read_slice(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ChronosError::TruncatedInput)?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ChronosError::TruncatedInput)?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a fixed-size `[u8; N]` array and advances `pos` by `N`.
    pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.read_slice(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    /// Advances the cursor by `n` bytes, returning `TruncatedInput` if fewer than `n` bytes remain.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        let _ = self.read_slice(n)?;
        Ok(())
    }

    /// Reads a single `u8` and advances `pos` by 1.
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    /// Reads a little-endian `u16` and advances `pos` by 2.
    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    /// Reads a little-endian `u32` and advances `pos` by 4.
    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    /// Reads a little-endian `u64` and advances `pos` by 8.
    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Verifies that no trailing unparsed bytes remain in the slice.
    pub fn ensure_eof(&self, context: &str) -> Result<()> {
        if self.remaining() != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "{context} trailing unparsed bytes: parsed {} != len {}",
                self.pos,
                self.buf.len()
            )));
        }
        Ok(())
    }
}

/// Header for every `CKBK` tensor data block (`BF-03`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockHeader {
    pub version: u16,
    pub flags: u16,
    pub header_len: u32,
    pub tensor_id: u32,
    pub step_id: u64,
    pub ref_step_id: u64,
    pub block_version: u32,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub pred_mode: PredMode,
    pub transform_mode: TransformMode,
    pub derived_rule: DerivedRule,
    pub codec: Codec,
    pub chain_depth: u8,
    pub zstd_level: u8,
    pub chunk_elems: u32,
    pub n_chunks: u32,
    pub n_elems: u64,
    pub payload_len: u64,
    pub value_hash: u64,
    pub header_crc: u32,
}

impl BlockHeader {
    /// Serializes this `BlockHeader` into an explicit little-endian 80-byte buffer with fresh `header_crc`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let header_len = BLOCK_HEADER_LEN_V2;
        let mut buf = Vec::with_capacity(header_len as usize);
        buf.extend_from_slice(&MAGIC_BLOCK);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&self.flags.to_le_bytes());
        buf.extend_from_slice(&header_len.to_le_bytes());
        buf.extend_from_slice(&self.tensor_id.to_le_bytes());
        buf.extend_from_slice(&self.step_id.to_le_bytes());
        buf.extend_from_slice(&self.ref_step_id.to_le_bytes());
        buf.extend_from_slice(&self.block_version.to_le_bytes());
        buf.push(self.tensor_class as u8);
        buf.push(self.dtype as u8);
        buf.push(self.pred_mode as u8);
        buf.push(self.transform_mode as u8);
        buf.push(self.derived_rule as u8);
        buf.push(self.codec as u8);
        buf.push(self.chain_depth);
        buf.push(self.zstd_level);
        buf.extend_from_slice(&self.chunk_elems.to_le_bytes());
        buf.extend_from_slice(&self.n_chunks.to_le_bytes());
        buf.extend_from_slice(&self.n_elems.to_le_bytes());
        buf.extend_from_slice(&self.payload_len.to_le_bytes());
        buf.extend_from_slice(&self.value_hash.to_le_bytes());
        let crc = crc32c(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(buf.len(), BLOCK_HEADER_LEN_V2 as usize);
        buf
    }

    /// Decodes a `CKBK` v2 `BlockHeader` from `buf`, returning `(header, actual_header_len_usize)` (`BF-03`, `BF-07`).
    ///
    /// Supports forward-compatible `header_len >= 80` by validating `CRC32C` over `buf[..header_len - 4]`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize)> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_BLOCK {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < BLOCK_HEADER_LEN_V2 as usize {
            return Err(ChronosError::TruncatedInput);
        }

        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < BLOCK_HEADER_LEN_V2 {
            return Err(ChronosError::CorruptBlock(format!(
                "BlockHeader header_len {header_len_u32} < {BLOCK_HEADER_LEN_V2}"
            )));
        }
        let header_len = usize::try_from(header_len_u32)
            .map_err(|_| ChronosError::CorruptBlock("header_len overflows usize".to_string()))?;
        if buf.len() < header_len {
            return Err(ChronosError::TruncatedInput);
        }

        let crc_offset = header_len - 4;
        let expected_crc = ByteCursor::new(&buf[crc_offset..header_len]).read_u32()?;
        let header_prefix = buf.get(..crc_offset).ok_or(ChronosError::TruncatedInput)?;
        let actual_crc = crc32c(header_prefix);
        if expected_crc != actual_crc {
            return Err(ChronosError::CrcMismatch {
                context: "BlockHeader",
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let tensor_id = cur.read_u32()?;
        let step_id = cur.read_u64()?;
        let ref_step_id = cur.read_u64()?;
        let block_version = cur.read_u32()?;
        let tensor_class = TensorClass::try_from(cur.read_u8()?)?;
        let dtype = DType::try_from(cur.read_u8()?)?;
        let pred_mode = PredMode::try_from(cur.read_u8()?)?;
        let transform_mode = TransformMode::try_from(cur.read_u8()?)?;
        let derived_rule = DerivedRule::try_from(cur.read_u8()?)?;
        let codec = Codec::try_from(cur.read_u8()?)?;
        let chain_depth = cur.read_u8()?;
        let zstd_level = cur.read_u8()?;
        let chunk_elems = cur.read_u32()?;
        let n_chunks = cur.read_u32()?;
        let n_elems = cur.read_u64()?;
        let payload_len = cur.read_u64()?;
        let value_hash = cur.read_u64()?;
        debug_assert_eq!(cur.pos(), BLOCK_HEADER_LEN_V2 as usize - 4);

        Ok((
            Self {
                version,
                flags,
                header_len: header_len_u32,
                tensor_id,
                step_id,
                ref_step_id,
                block_version,
                tensor_class,
                dtype,
                pred_mode,
                transform_mode,
                derived_rule,
                codec,
                chain_depth,
                zstd_level,
                chunk_elems,
                n_chunks,
                n_elems,
                payload_len,
                value_hash,
                header_crc: expected_crc,
            },
            header_len,
        ))
    }
}

/// Descriptor for a single compressed/raw byte plane inside a `CKBK` v2 standard payload (`4 B` on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneDesc {
    pub codec: PlaneCodec,
    pub payload_offset: u64,
    pub compressed_len: u32,
}

impl PlaneDesc {
    /// Packs `(codec, compressed_len)` into a 32-bit wire word (`[3b codec | 29b len]`).
    pub fn to_wire_u32(self) -> Result<u32> {
        if self.compressed_len > MAX_PLANE_COMPRESSED_LEN {
            return Err(ChronosError::CorruptBlock(format!(
                "plane compressed_len {} exceeds 29-bit max {MAX_PLANE_COMPRESSED_LEN}",
                self.compressed_len
            )));
        }
        Ok(((self.codec as u32) << PLANE_LEN_BITS) | self.compressed_len)
    }

    /// Unpacks a 32-bit wire word together with its prefix-summed `payload_offset`.
    pub fn from_wire_u32(raw: u32, payload_offset: u64) -> Result<Self> {
        let codec = PlaneCodec::try_from((raw >> PLANE_LEN_BITS) as u8)?;
        let compressed_len = raw & PLANE_LEN_MASK;
        Ok(Self {
            codec,
            payload_offset,
            compressed_len,
        })
    }
}

/// Decoded views over `ChunkDir`, `ChunkHashes`, `PlaneDesc`, and the plane data region (`BF-05`).
pub struct StandardPayloadView<'a> {
    pub chunk_elem_counts: Vec<u32>,
    pub chunk_hashes_bytes: &'a [u8],
    pub plane_descs: Vec<PlaneDesc>,
    pub dir_len: usize,
    pub plane_data: &'a [u8],
}

impl<'a> StandardPayloadView<'a> {
    /// Reads `chunk_hashes[chunk_idx]` directly from `chunk_hashes_bytes` without allocation.
    #[inline]
    #[must_use]
    pub fn chunk_hash(&self, chunk_idx: usize) -> u64 {
        let off = chunk_idx * 8;
        u64::from_le_bytes([
            self.chunk_hashes_bytes[off],
            self.chunk_hashes_bytes[off + 1],
            self.chunk_hashes_bytes[off + 2],
            self.chunk_hashes_bytes[off + 3],
            self.chunk_hashes_bytes[off + 4],
            self.chunk_hashes_bytes[off + 5],
            self.chunk_hashes_bytes[off + 6],
            self.chunk_hashes_bytes[off + 7],
        ])
    }
}

/// Serializes `[ChunkDir][ChunkHashes][PlaneDescs]` into a contiguous `CKBK` v2 directory buffer.
pub fn encode_standard_directory(
    chunk_elem_counts: &[u32],
    chunk_hashes: &[u64],
    plane_descs: &[PlaneDesc],
) -> Result<Vec<u8>> {
    if chunk_elem_counts.len() != chunk_hashes.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "ChunkDir len {} != ChunkHashes len {}",
            chunk_elem_counts.len(),
            chunk_hashes.len()
        )));
    }
    let dir_bytes =
        chunk_elem_counts.len() * 4 + chunk_hashes.len() * 8 + plane_descs.len() * PLANE_DESC_WIRE_LEN;
    let mut out = Vec::with_capacity(dir_bytes);
    for &c in chunk_elem_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for &h in chunk_hashes {
        out.extend_from_slice(&h.to_le_bytes());
    }
    for &desc in plane_descs {
        out.extend_from_slice(&desc.to_wire_u32()?.to_le_bytes());
    }
    Ok(out)
}

/// Serializes `ChunkDir`, `ChunkHashes`, `PlaneDesc`, and `plane_data` into a `CKBK` v2 standard payload (`BF-05`).
pub fn encode_standard_payload(
    chunk_elem_counts: &[u32],
    chunk_hashes: &[u64],
    plane_descs: &[PlaneDesc],
    plane_data: &[u8],
) -> Result<Vec<u8>> {
    let mut out = encode_standard_directory(chunk_elem_counts, chunk_hashes, plane_descs)?;
    out.reserve(plane_data.len());
    out.extend_from_slice(plane_data);
    Ok(out)
}

/// Parses and bounds-checks `ChunkDir`, `ChunkHashes`, `PlaneDesc`, and `plane_data` without panicking (`BF-05`).
pub fn parse_standard_payload<'a>(
    payload: &'a [u8],
    header: &BlockHeader,
) -> Result<StandardPayloadView<'a>> {
    if header.n_chunks > 0 && header.chunk_elems == 0 {
        return Err(ChronosError::CorruptBlock(
            "n_chunks > 0 with chunk_elems == 0".to_string(),
        ));
    }
    if u64::from(header.n_chunks) > header.n_elems {
        return Err(ChronosError::CorruptBlock(format!(
            "n_chunks {} exceeds n_elems {}",
            header.n_chunks, header.n_elems
        )));
    }
    let n_chunks = usize::try_from(header.n_chunks)
        .map_err(|_| ChronosError::CorruptBlock("n_chunks overflows usize".to_string()))?;
    let k_planes = header.transform_mode.plane_count(header.dtype);
    if k_planes == 0 {
        return Err(ChronosError::CorruptBlock(
            "standard payload cannot have 0 planes per chunk".to_string(),
        ));
    }

    let chunk_dir_bytes = n_chunks
        .checked_mul(4)
        .ok_or_else(|| ChronosError::CorruptBlock("ChunkDir byte size overflow".to_string()))?;
    let chunk_hashes_len = n_chunks
        .checked_mul(8)
        .ok_or_else(|| ChronosError::CorruptBlock("ChunkHashes byte size overflow".to_string()))?;
    let n_descs = n_chunks
        .checked_mul(k_planes)
        .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc count overflow".to_string()))?;
    let plane_desc_bytes = n_descs
        .checked_mul(PLANE_DESC_WIRE_LEN)
        .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc byte size overflow".to_string()))?;
    let dir_total = chunk_dir_bytes
        .checked_add(chunk_hashes_len)
        .and_then(|v| v.checked_add(plane_desc_bytes))
        .ok_or_else(|| ChronosError::CorruptBlock("directory size overflow".to_string()))?;

    if payload.len() < dir_total {
        return Err(ChronosError::TruncatedInput);
    }

    let mut cur = ByteCursor::new(payload);
    let mut chunk_elem_counts = Vec::with_capacity(n_chunks);
    let mut total_elems: u64 = 0;
    for _ in 0..n_chunks {
        let count = cur.read_u32()?;
        if count == 0 {
            return Err(ChronosError::CorruptBlock(
                "zero-element chunk entry in ChunkDir".to_string(),
            ));
        }
        if count > header.chunk_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "chunk_elem_count {count} > header.chunk_elems {}",
                header.chunk_elems
            )));
        }
        total_elems = total_elems
            .checked_add(u64::from(count))
            .ok_or_else(|| ChronosError::CorruptBlock("chunk element sum overflow".to_string()))?;
        chunk_elem_counts.push(count);
    }
    if total_elems != header.n_elems {
        return Err(ChronosError::CorruptBlock(format!(
            "sum(chunk_elem_count)={total_elems} != header.n_elems={}",
            header.n_elems
        )));
    }

    let chunk_hashes_bytes = cur.read_slice(chunk_hashes_len)?;

    let plane_data = payload.get(dir_total..).ok_or(ChronosError::TruncatedInput)?;
    let plane_data_len = plane_data.len() as u64;
    let mut plane_descs = Vec::with_capacity(n_descs);
    let mut prev_end: u64 = 0;
    for _ in 0..n_descs {
        let raw_desc = cur.read_u32()?;
        let desc = PlaneDesc::from_wire_u32(raw_desc, prev_end)?;
        let end = prev_end
            .checked_add(u64::from(desc.compressed_len))
            .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc span overflow".to_string()))?;
        if end > plane_data_len {
            return Err(ChronosError::CorruptBlock(format!(
                "PlaneDesc range {prev_end}..{end} exceeds plane_data_len {plane_data_len}"
            )));
        }
        prev_end = end;
        plane_descs.push(desc);
    }
    debug_assert_eq!(cur.pos(), dir_total);
    debug_assert_eq!(cur.remaining_slice().len(), plane_data.len());
    if prev_end != plane_data_len {
        return Err(ChronosError::CorruptBlock(format!(
            "unreferenced trailing bytes in plane_data: used {prev_end} != len {plane_data_len}"
        )));
    }

    Ok(StandardPayloadView {
        chunk_elem_counts,
        chunk_hashes_bytes,
        plane_descs,
        dir_len: dir_total,
        plane_data,
    })
}

/// Simplified non-tensor record (`CKSM`) for scheduler, scaler, RNG, or JSON config (`BF-06`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmallRecord {
    pub step_id: u64,
    pub name: String,
    pub data: Vec<u8>,
}

impl SmallRecord {
    /// Serializes a `SmallRecord` (`CKSM` v2, 56-byte header + name + payload + trailing CRC32C).
    ///
    /// Uses `xxh3_64` for `value_hash` and automatically falls back to `Codec::None` if
    /// `Codec::Zstd` produces no savings or if the payload is empty.
    pub fn encode(&self, codec: Codec, zstd_level: i32) -> Result<Vec<u8>> {
        let name_bytes = self.name.as_bytes();
        let name_len = u32::try_from(name_bytes.len())
            .map_err(|_| ChronosError::CorruptBlock("SmallRecord name too long".to_string()))?;
        let raw_len = self.data.len() as u64;
        let value_hash = xxh3_64(&self.data);

        let (stored_codec, stored_payload): (Codec, Cow<'_, [u8]>) = match codec {
            Codec::None => (Codec::None, Cow::Borrowed(self.data.as_slice())),
            Codec::Zstd => {
                if self.data.is_empty() {
                    (Codec::None, Cow::Borrowed(&[]))
                } else {
                    let compressed = compress_zstd_tls(&self.data, zstd_level)?;
                    if compressed.len() < self.data.len() {
                        (Codec::Zstd, Cow::Owned(compressed))
                    } else {
                        (Codec::None, Cow::Borrowed(self.data.as_slice()))
                    }
                }
            }
        };
        let payload_len = stored_payload.len() as u64;

        let mut out = Vec::with_capacity(
            SMALL_HEADER_LEN_V2 as usize + name_bytes.len() + stored_payload.len() + 4,
        );
        out.extend_from_slice(&MAGIC_SMALL);
        out.extend_from_slice(&WIRE_VERSION_V3.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&SMALL_HEADER_LEN_V2.to_le_bytes());
        out.extend_from_slice(&self.step_id.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.push(stored_codec as u8);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&value_hash.to_le_bytes());
        let header_crc = crc32c(&out);
        out.extend_from_slice(&header_crc.to_le_bytes());
        debug_assert_eq!(out.len(), SMALL_HEADER_LEN_V2 as usize);

        let body_start = out.len();
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&stored_payload);
        let payload_crc = crc32c(&out[body_start..]);
        out.extend_from_slice(&payload_crc.to_le_bytes());
        Ok(out)
    }

    /// Validates CRCs, header invariants, O(1) payload-length invariants, and UTF-8 `name` without decompressing `stored_payload`.
    /// Returns `(step_id, name, total_bytes_consumed)`.
    pub fn inspect_meta(buf: &[u8]) -> Result<(u64, String, usize)> {
        let frame = Self::parse_frame(buf)?;
        Ok((frame.step_id, frame.name, frame.total_len))
    }

    /// Validates only the `CKSM` header prefix (and `header_crc`), returning `(step_id, header_len, name_len, total_len)`
    /// without requiring the full body or payload to be buffered.
    pub(crate) fn parse_header_meta(buf: &[u8]) -> Result<(u64, usize, usize, usize)> {
        let h = Self::parse_header_fields(buf)?;
        Ok((h.step_id, h.header_len, h.name_len, h.total_len))
    }

    fn parse_header_fields(buf: &[u8]) -> Result<SmallHeaderFields> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_SMALL {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < SMALL_HEADER_LEN_V2 as usize {
            return Err(ChronosError::TruncatedInput);
        }

        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < SMALL_HEADER_LEN_V2 {
            return Err(ChronosError::CorruptBlock(format!(
                "SmallRecord header_len {header_len_u32} < {SMALL_HEADER_LEN_V2}"
            )));
        }
        let header_len = usize::try_from(header_len_u32)
            .map_err(|_| ChronosError::CorruptBlock("SmallRecord header_len overflow".to_string()))?;
        if buf.len() < header_len {
            return Err(ChronosError::TruncatedInput);
        }

        let crc_off = header_len - 4;
        let expected_hcrc = ByteCursor::new(&buf[crc_off..header_len]).read_u32()?;
        let header_prefix = buf.get(..crc_off).ok_or(ChronosError::TruncatedInput)?;
        let actual_hcrc = crc32c(header_prefix);
        if expected_hcrc != actual_hcrc {
            return Err(ChronosError::CrcMismatch {
                context: "SmallRecord header",
                expected: expected_hcrc,
                actual: actual_hcrc,
            });
        }
        if flags != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "SmallRecord non-zero reserved flags: 0x{flags:04x}"
            )));
        }

        let step_id = cur.read_u64()?;
        let name_len = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("name_len overflow".to_string()))?;
        let codec = Codec::try_from(cur.read_u8()?)?;
        cur.skip(3)?;
        let raw_len = usize::try_from(cur.read_u64()?)
            .map_err(|_| ChronosError::CorruptBlock("raw_len overflow".to_string()))?;
        if raw_len > MAX_SMALL_RECORD_RAW_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "SmallRecord raw_len {raw_len} exceeds max {MAX_SMALL_RECORD_RAW_BYTES}"
            )));
        }
        let payload_len = usize::try_from(cur.read_u64()?)
            .map_err(|_| ChronosError::CorruptBlock("payload_len overflow".to_string()))?;
        let value_hash = cur.read_u64()?;
        debug_assert_eq!(cur.pos(), SMALL_HEADER_LEN_V2 as usize - 4);

        let body_len = name_len
            .checked_add(payload_len)
            .ok_or_else(|| ChronosError::CorruptBlock("SmallRecord body overflow".to_string()))?;
        let body_end = header_len
            .checked_add(body_len)
            .ok_or_else(|| ChronosError::CorruptBlock("SmallRecord body_end overflow".to_string()))?;
        let total_len = body_end
            .checked_add(4)
            .ok_or_else(|| ChronosError::CorruptBlock("SmallRecord total len overflow".to_string()))?;

        Ok(SmallHeaderFields {
            header_len,
            step_id,
            name_len,
            codec,
            raw_len,
            payload_len,
            value_hash,
            body_end,
            total_len,
        })
    }

    fn parse_frame(buf: &[u8]) -> Result<SmallRecordFrame<'_>> {
        let h = Self::parse_header_fields(buf)?;
        if buf.len() < h.total_len {
            return Err(ChronosError::TruncatedInput);
        }

        let body_slice = buf
            .get(h.header_len..h.body_end)
            .ok_or(ChronosError::TruncatedInput)?;
        let expected_pcrc = ByteCursor::new(&buf[h.body_end..h.total_len]).read_u32()?;
        let actual_pcrc = crc32c(body_slice);
        if expected_pcrc != actual_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "SmallRecord payload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }

        let mut body_cur = ByteCursor::new(body_slice);
        let name_slice = body_cur.read_slice(h.name_len)?;
        let name = std::str::from_utf8(name_slice)
            .map_err(|e| ChronosError::CorruptBlock(format!("invalid UTF-8 name: {e}")))?
            .to_string();
        let stored_payload = body_cur.read_slice(h.payload_len)?;
        body_cur.ensure_eof("SmallRecord body")?;

        match h.codec {
            Codec::None => {
                if stored_payload.len() != h.raw_len {
                    return Err(ChronosError::CorruptBlock(format!(
                        "SmallRecord raw_len {} != payload_len {}",
                        h.raw_len,
                        stored_payload.len()
                    )));
                }
            }
            Codec::Zstd => {
                if stored_payload.is_empty() {
                    return Err(ChronosError::CorruptBlock(
                        "SmallRecord Codec::Zstd cannot have empty payload".to_string(),
                    ));
                }
            }
        }

        Ok(SmallRecordFrame {
            step_id: h.step_id,
            name,
            codec: h.codec,
            raw_len: h.raw_len,
            value_hash: h.value_hash,
            stored_payload,
            total_len: h.total_len,
        })
    }

    /// Decodes and verifies a `SmallRecord` (`CKSM` v2), returning `(record, total_bytes_consumed)`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize)> {
        let frame = Self::parse_frame(buf)?;
        let data = match frame.codec {
            Codec::None => frame.stored_payload.to_vec(),
            Codec::Zstd => decompress_zstd_tls_exact(frame.stored_payload, frame.raw_len)?,
        };

        let actual_hash = xxh3_64(&data);
        if actual_hash != frame.value_hash {
            return Err(ChronosError::HashMismatch {
                expected: frame.value_hash,
                actual: actual_hash,
            });
        }

        Ok((
            Self {
                step_id: frame.step_id,
                name: frame.name,
                data,
            },
            frame.total_len,
        ))
    }
}

struct SmallHeaderFields {
    header_len: usize,
    step_id: u64,
    name_len: usize,
    codec: Codec,
    raw_len: usize,
    payload_len: usize,
    value_hash: u64,
    body_end: usize,
    total_len: usize,
}

struct SmallRecordFrame<'a> {
    step_id: u64,
    name: String,
    codec: Codec,
    raw_len: usize,
    value_hash: u64,
    stored_payload: &'a [u8],
    total_len: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header() -> BlockHeader {
        BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 7,
            step_id: 42,
            ref_step_id: 41,
            block_version: 2,
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            pred_mode: PredMode::SubPrev,
            transform_mode: TransformMode::BytePlanes,
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: 3,
            zstd_level: 22,
            chunk_elems: 65_536,
            n_chunks: 1,
            n_elems: 1024,
            payload_len: 512,
            value_hash: 0x1234_5678_9abc_def0,
            header_crc: 0,
        }
    }

    #[test]
    fn block_header_roundtrip_and_forward_compat_header_len() {
        let h = sample_header();
        let bytes = h.encode();
        assert_eq!(bytes.len(), 80);
        let (decoded, len) = BlockHeader::decode(&bytes).unwrap();
        assert_eq!(len, 80);
        assert_eq!(decoded.tensor_id, 7);
        assert_eq!(decoded.value_hash, 0x1234_5678_9abc_def0);

        // Reject v1 CKBK headers cleanly (no backward compatibility)
        let mut v1_bytes = bytes.clone();
        v1_bytes[4..6].copy_from_slice(&WIRE_VERSION_V1.to_le_bytes());
        assert!(matches!(
            BlockHeader::decode(&v1_bytes).unwrap_err(),
            ChronosError::UnsupportedVersion(1)
        ));

        // Extend header_len to 88 bytes with 8 future extension bytes before header_crc
        let mut ext = Vec::with_capacity(88);
        ext.extend_from_slice(&bytes[..76]);
        ext[8..12].copy_from_slice(&88u32.to_le_bytes());
        ext.extend_from_slice(&[0xAA; 8]);
        let crc = crc32c(&ext);
        ext.extend_from_slice(&crc.to_le_bytes());

        let (dec_ext, len_ext) = BlockHeader::decode(&ext).unwrap();
        assert_eq!(len_ext, 88);
        assert_eq!(dec_ext.header_len, 88);
        assert_eq!(dec_ext.step_id, 42);
    }

    #[test]
    fn rejects_invalid_magic_enum_and_truncated_in_order() {
        let mut bytes = sample_header().encode();
        // < 4 bytes -> TruncatedInput
        assert!(matches!(
            BlockHeader::decode(&bytes[..3]).unwrap_err(),
            ChronosError::TruncatedInput
        ));
        // 4..79 bytes with valid magic -> TruncatedInput
        assert!(matches!(
            BlockHeader::decode(&bytes[..20]).unwrap_err(),
            ChronosError::TruncatedInput
        ));
        // 4 bytes with bad magic -> InvalidMagic (BF-01)
        assert!(matches!(
            BlockHeader::decode(b"XXXX").unwrap_err(),
            ChronosError::InvalidMagic
        ));

        // Bad enum with recomputed CRC
        bytes[37] = 250; // invalid DType
        let new_crc = crc32c(&bytes[..76]);
        bytes[76..80].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            BlockHeader::decode(&bytes).unwrap_err(),
            ChronosError::InvalidEnum {
                field: "DType",
                value: 250
            }
        ));
    }

    #[test]
    fn plane_desc_v2_packing_and_payload_validation() {
        // 4-byte PlaneDesc roundtrip + reserved codec rejection
        for codec in [
            PlaneCodec::Raw,
            PlaneCodec::Zstd,
            PlaneCodec::ConstByte,
            PlaneCodec::RleZero,
            PlaneCodec::Huffman,
        ] {
            let d = PlaneDesc {
                codec,
                payload_offset: 123,
                compressed_len: if matches!(codec, PlaneCodec::ConstByte) {
                    0
                } else {
                    65_536
                },
            };
            let packed = d.to_wire_u32().unwrap();
            let unpacked = PlaneDesc::from_wire_u32(packed, 123).unwrap();
            assert_eq!(unpacked, d);
        }
        assert!(matches!(
            PlaneDesc::from_wire_u32(5u32 << PLANE_LEN_BITS, 0).unwrap_err(),
            ChronosError::InvalidEnum {
                field: "PlaneCodec",
                value: 5
            }
        ));
        assert!(matches!(
            (PlaneDesc {
                codec: PlaneCodec::Raw,
                payload_offset: 0,
                compressed_len: MAX_PLANE_COMPRESSED_LEN + 1,
            })
            .to_wire_u32()
            .unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        let mut h = sample_header();
        h.pred_mode = PredMode::None;
        h.transform_mode = TransformMode::Rotl1BytePlanes;
        h.n_chunks = 1;
        h.n_elems = 4;

        // PlaneDesc exceeds plane_data_len
        let payload = encode_standard_payload(
            &[4],
            &[0xAA55],
            &[
                PlaneDesc {
                    codec: PlaneCodec::Raw,
                    payload_offset: 0,
                    compressed_len: 10,
                },
                PlaneDesc {
                    codec: PlaneCodec::ConstByte,
                    payload_offset: 10,
                    compressed_len: 0,
                },
                PlaneDesc {
                    codec: PlaneCodec::ConstByte,
                    payload_offset: 10,
                    compressed_len: 0,
                },
                PlaneDesc {
                    codec: PlaneCodec::ConstByte,
                    payload_offset: 10,
                    compressed_len: 0,
                },
            ],
            &[0u8; 4],
        )
        .unwrap();
        assert!(matches!(
            parse_standard_payload(&payload, &h),
            Err(ChronosError::CorruptBlock(_))
        ));

        // Zero-element chunk rejected
        h.n_elems = 0;
        let zero_chunk = encode_standard_payload(
            &[0],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::ConstByte,
                payload_offset: 0,
                compressed_len: 0,
            }; 4],
            &[],
        )
        .unwrap();
        assert!(matches!(
            parse_standard_payload(&zero_chunk, &h),
            Err(ChronosError::CorruptBlock(_))
        ));

        // sum(chunk_elem_count) != n_elems rejected
        h.n_elems = 8;
        let mismatch = encode_standard_payload(
            &[4],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::ConstByte,
                payload_offset: 0,
                compressed_len: 0,
            }; 4],
            &[],
        )
        .unwrap();
        assert!(matches!(
            parse_standard_payload(&mismatch, &h),
            Err(ChronosError::CorruptBlock(_))
        ));

        // Unreferenced trailing bytes in plane_data rejected (M3)
        h.n_elems = 4;
        let trailing = encode_standard_payload(
            &[4],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::ConstByte,
                payload_offset: 0,
                compressed_len: 0,
            }; 4],
            &[0u8; 2],
        )
        .unwrap();
        assert!(matches!(
            parse_standard_payload(&trailing, &h),
            Err(ChronosError::CorruptBlock(_))
        ));

        // chunk_elem_count > header.chunk_elems rejected (M3)
        h.chunk_elems = 2;
        let over_chunk = encode_standard_payload(
            &[4],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::ConstByte,
                payload_offset: 0,
                compressed_len: 0,
            }; 4],
            &[],
        )
        .unwrap();
        assert!(matches!(
            parse_standard_payload(&over_chunk, &h),
            Err(ChronosError::CorruptBlock(_))
        ));

        // Directory byte sizes match v2 budget: f32=28B/chunk, bf16=20B/chunk, u8=16B/chunk
        let f32_dir = encode_standard_directory(
            &[4],
            &[0x11],
            &[PlaneDesc {
                codec: PlaneCodec::Raw,
                payload_offset: 0,
                compressed_len: 4,
            }; 4],
        )
        .unwrap();
        assert_eq!(f32_dir.len(), 28);
        let bf16_dir = encode_standard_directory(
            &[4],
            &[0x11],
            &[PlaneDesc {
                codec: PlaneCodec::Raw,
                payload_offset: 0,
                compressed_len: 4,
            }; 2],
        )
        .unwrap();
        assert_eq!(bf16_dir.len(), 20);
        let u8_dir = encode_standard_directory(
            &[4],
            &[0x11],
            &[PlaneDesc {
                codec: PlaneCodec::Raw,
                payload_offset: 0,
                compressed_len: 4,
            }; 1],
        )
        .unwrap();
        assert_eq!(u8_dir.len(), 16);
    }

    #[test]
    fn small_record_roundtrip_codecs_and_adversarial_decode() {
        for &(codec, level) in &[(Codec::None, 0), (Codec::Zstd, 3)] {
            let rec = SmallRecord {
                step_id: 12,
                name: "rng_state".to_string(),
                data: vec![0x5a; 5120],
            };
            let mut encoded = rec.encode(codec, level).unwrap();
            assert_eq!(u16::from_le_bytes(encoded[4..6].try_into().unwrap()), WIRE_VERSION_V3);
            assert_eq!(
                u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
                SMALL_HEADER_LEN_V2
            );
            assert_eq!(
                u64::from_le_bytes(encoded[44..52].try_into().unwrap()),
                xxh3_64(&rec.data)
            );

            let (decoded, total) = SmallRecord::decode(&encoded).unwrap();
            assert_eq!(total, encoded.len());
            assert_eq!(decoded, rec);

            // Flip 1 bit in payload
            let mid = encoded.len() - 10;
            encoded[mid] ^= 1;
            assert!(SmallRecord::decode(&encoded).is_err());
        }

        // Reject v1 CKSM records cleanly (no backward compatibility)
        let rec_v2 = SmallRecord {
            step_id: 9,
            name: "state".to_string(),
            data: b"abc".to_vec(),
        };
        let mut v1_bytes = rec_v2.encode(Codec::None, 0).unwrap();
        v1_bytes[4..6].copy_from_slice(&WIRE_VERSION_V1.to_le_bytes());
        assert!(matches!(
            SmallRecord::decode(&v1_bytes).unwrap_err(),
            ChronosError::UnsupportedVersion(1)
        ));
        assert!(matches!(
            SmallRecord::parse_header_meta(&v1_bytes).unwrap_err(),
            ChronosError::UnsupportedVersion(1)
        ));

        // Corrupted value_hash (with valid header CRC) triggers HashMismatch
        let mut bad_hash = rec_v2.encode(Codec::None, 0).unwrap();
        bad_hash[44] ^= 0x01;
        let hcrc = crc32c(&bad_hash[..52]);
        bad_hash[52..56].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::decode(&bad_hash).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));

        // Empty and incompressible payloads automatically fall back to Codec::None
        let empty_rec = SmallRecord {
            step_id: 2,
            name: "empty".to_string(),
            data: Vec::new(),
        };
        let empty_enc = empty_rec.encode(Codec::Zstd, 3).unwrap();
        assert_eq!(empty_enc[24], Codec::None as u8);
        assert_eq!(SmallRecord::decode(&empty_enc).unwrap().0, empty_rec);

        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let random_bytes: Vec<u8> = (0..1024)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 56) as u8
            })
            .collect();
        let rand_rec = SmallRecord {
            step_id: 3,
            name: "rng".to_string(),
            data: random_bytes,
        };
        let rand_enc = rand_rec.encode(Codec::Zstd, 3).unwrap();
        assert_eq!(rand_enc[24], Codec::None as u8);
        assert_eq!(SmallRecord::decode(&rand_enc).unwrap().0, rand_rec);

        // Bad magic on 4-byte slice
        assert!(matches!(
            SmallRecord::decode(b"BAD!").unwrap_err(),
            ChronosError::InvalidMagic
        ));

        // Forward-compatible header_len > 56
        let rec = SmallRecord {
            step_id: 1,
            name: "cfg".to_string(),
            data: b"{}".to_vec(),
        };
        let orig = rec.encode(Codec::None, 0).unwrap();
        let mut ext = Vec::new();
        ext.extend_from_slice(&orig[..52]);
        ext[8..12].copy_from_slice(&64u32.to_le_bytes());
        ext.extend_from_slice(&[0x77; 8]);
        let hcrc = crc32c(&ext);
        ext.extend_from_slice(&hcrc.to_le_bytes());
        ext.extend_from_slice(&orig[56..]);
        let (dec_ext, consumed) = SmallRecord::decode(&ext).unwrap();
        assert_eq!(consumed, ext.len());
        assert_eq!(dec_ext, rec);

        // Adversarial raw_len = u64::MAX must return Err without panic/OOM
        let zstd_rec = SmallRecord {
            step_id: 1,
            name: "k".to_string(),
            data: vec![1u8; 64],
        };
        let mut crafted = zstd_rec.encode(Codec::Zstd, 3).unwrap();
        crafted[28..36].copy_from_slice(&u64::MAX.to_le_bytes());
        let hcrc = crc32c(&crafted[..52]);
        crafted[52..56].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::decode(&crafted).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Invalid UTF-8 in name
        let mut bad_utf8 = rec.encode(Codec::None, 0).unwrap();
        bad_utf8[56] = 0xFF;
        let pcrc = crc32c(&bad_utf8[56..bad_utf8.len() - 4]);
        let end = bad_utf8.len();
        bad_utf8[end - 4..end].copy_from_slice(&pcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::decode(&bad_utf8).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // 1-bit flip in flags returns CrcMismatch before flags validation (M1)
        let mut flipped_flags = rec.encode(Codec::None, 0).unwrap();
        flipped_flags[6] ^= 0x01;
        assert!(matches!(
            SmallRecord::decode(&flipped_flags).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));

        // Empty zstd payload rejected (M1)
        let empty_raw = SmallRecord {
            step_id: 1,
            name: "e".to_string(),
            data: Vec::new(),
        };
        let mut empty_zstd = empty_raw.encode(Codec::None, 0).unwrap();
        empty_zstd[24] = Codec::Zstd as u8;
        let hcrc = crc32c(&empty_zstd[..52]);
        empty_zstd[52..56].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::decode(&empty_zstd).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn byte_cursor_reads_skips_and_bounds_checks() {
        let mut buf = Vec::new();
        buf.push(0xAB);
        buf.extend_from_slice(&0x1234u16.to_le_bytes());
        buf.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        buf.extend_from_slice(&[0x55, 0x66, 0x77]);
        buf.extend_from_slice(b"TAIL");

        let mut cur = ByteCursor::new(&buf);
        assert_eq!(cur.pos(), 0);
        assert_eq!(cur.remaining(), buf.len());
        assert!(!cur.is_empty());

        assert_eq!(cur.read_u8().unwrap(), 0xAB);
        assert_eq!(cur.pos(), 1);
        assert_eq!(cur.read_u16().unwrap(), 0x1234);
        assert_eq!(cur.pos(), 3);
        assert_eq!(cur.read_u32().unwrap(), 0xDEAD_BEEF);
        assert_eq!(cur.pos(), 7);
        assert_eq!(cur.read_u64().unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(cur.pos(), 15);

        // Unconsumed bytes fail ensure_eof
        assert!(matches!(
            cur.ensure_eof("test").unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        cur.skip(3).unwrap();
        assert_eq!(cur.pos(), 18);
        assert_eq!(cur.remaining_slice(), b"TAIL");
        assert_eq!(cur.read_array::<4>().unwrap(), *b"TAIL");
        assert!(cur.is_empty());
        assert_eq!(cur.remaining(), 0);
        cur.ensure_eof("test").unwrap();

        // Short read and overflow leave cursor position untouched
        let mut short = ByteCursor::new(&[1u8, 2, 3]);
        assert_eq!(short.read_u8().unwrap(), 1);
        assert_eq!(short.pos(), 1);
        assert!(matches!(short.read_u32().unwrap_err(), ChronosError::TruncatedInput));
        assert_eq!(short.pos(), 1);
        assert!(matches!(
            short.read_slice(usize::MAX).unwrap_err(),
            ChronosError::TruncatedInput
        ));
        assert_eq!(short.pos(), 1);
    }

    #[test]
    fn block_header_roundtrip_all_nonzero_fields() {
        let hdr = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0x0005,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 0x1122_3344,
            step_id: 0x0102_0304_0506_0708,
            ref_step_id: 0x1020_3040_5060_7080,
            block_version: 9,
            tensor_class: TensorClass::Derived,
            dtype: DType::F16,
            pred_mode: PredMode::SubKeyframe,
            transform_mode: TransformMode::Rotl1BytePlanes,
            derived_rule: DerivedRule::RneFp16,
            codec: Codec::Zstd,
            chain_depth: 11,
            zstd_level: 19,
            chunk_elems: 65_536,
            n_chunks: 17,
            n_elems: 1_100_000,
            payload_len: 987_654,
            value_hash: 0xDEAD_BEEF_CAFE_BABE,
            header_crc: 0,
        };
        let bytes = hdr.encode();
        let (decoded, consumed) = BlockHeader::decode(&bytes).unwrap();
        assert_eq!(consumed, BLOCK_HEADER_LEN_V2 as usize);
        assert_ne!(decoded.header_crc, 0);
        let mut expected = hdr;
        expected.header_crc = decoded.header_crc;
        assert_eq!(decoded, expected);
    }

    #[test]
    fn small_record_inspect_meta_and_o1_payload_checks() {
        for &(codec, level) in &[(Codec::None, 0), (Codec::Zstd, 3)] {
            let rec = SmallRecord {
                step_id: 77,
                name: "rng_cuda".to_string(),
                data: vec![0x3c; 4096],
            };
            let encoded = rec.encode(codec, level).unwrap();
            let (step_id, name, total) = SmallRecord::inspect_meta(&encoded).unwrap();
            assert_eq!(step_id, 77);
            assert_eq!(name, "rng_cuda");
            assert_eq!(total, encoded.len());

            let (hdr_step, hlen, nlen, hdr_total) =
                SmallRecord::parse_header_meta(&encoded[..SMALL_HEADER_LEN_V2 as usize]).unwrap();
            assert_eq!(hdr_step, 77);
            assert_eq!(hlen, SMALL_HEADER_LEN_V2 as usize);
            assert_eq!(nlen, "rng_cuda".len());
            assert_eq!(hdr_total, encoded.len());
        }

        // Codec::None with raw_len != payload_len (re-signed CRCs) rejected by inspect_meta
        let rec_none = SmallRecord {
            step_id: 5,
            name: "s".to_string(),
            data: vec![1, 2, 3, 4],
        };
        let mut mismatch_none = rec_none.encode(Codec::None, 0).unwrap();
        mismatch_none[28..36].copy_from_slice(&8u64.to_le_bytes());
        let hcrc = crc32c(&mismatch_none[..52]);
        mismatch_none[52..56].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::inspect_meta(&mismatch_none).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Codec::Zstd with empty payload rejected by inspect_meta
        let rec_empty = SmallRecord {
            step_id: 5,
            name: "s".to_string(),
            data: Vec::new(),
        };
        let mut empty_zstd = rec_empty.encode(Codec::None, 0).unwrap();
        empty_zstd[24] = Codec::Zstd as u8;
        let hcrc = crc32c(&empty_zstd[..52]);
        empty_zstd[52..56].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(
            SmallRecord::inspect_meta(&empty_zstd).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Bad header CRC and bad payload CRC rejected with CrcMismatch
        let mut bad_hcrc = rec_none.encode(Codec::None, 0).unwrap();
        bad_hcrc[12] ^= 0x01;
        assert!(matches!(
            SmallRecord::inspect_meta(&bad_hcrc).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));
        let mut bad_pcrc = rec_none.encode(Codec::None, 0).unwrap();
        let last = bad_pcrc.len() - 1;
        bad_pcrc[last] ^= 0x01;
        assert!(matches!(
            SmallRecord::inspect_meta(&bad_pcrc).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));
    }
}
