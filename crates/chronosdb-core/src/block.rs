//! Parallel chunked `CKBK` v2 block encoder/decoder (`BF-07`) with `rayon`, per-plane codecs, fused `CRC32C`, and `xxh3_64`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::fs::File;
use std::io::{Cursor, Read};

use crc32c::{crc32c, crc32c_append, crc32c_combine};
use rayon::prelude::*;
use xxhash_rust::xxh3::xxh3_64;
use zstd::dict::{DecoderDictionary, EncoderDictionary};

use crate::derived::{decode_derived_rne, encode_derived_rne};
use crate::error::{ChronosError, Result};
use crate::huffman::{compress_huffman, decompress_huffman_exact};
use crate::math::{bf16_to_f32, f16_to_f32};
use crate::planes::{
    delta_split_planes, merge_planes_and_delta_decode_in_place, merge_planes_and_delta_decode_into,
};
use crate::segment::read_exact_at;
use crate::types::{
    Codec, DType, DerivedRule, PlaneCodec, PredMode, TensorClass, TransformMode,
    DEFAULT_CHUNK_ELEMS, MAX_CHAIN_DEPTH,
};
use crate::wire::{
    encode_standard_directory, parse_standard_payload, BlockHeader, ByteCursor, PlaneDesc,
    BLOCK_HEADER_LEN_V2, MAX_PLANE_COMPRESSED_LEN, PLANE_DESC_WIRE_LEN, STREAM_PREALLOC_CAP,
    WIRE_VERSION_V3,
};

/// BlockHeader flag bit indicating the zstd payload used an external dictionary.
pub const BLOCK_FLAG_HAS_DICT: u16 = 1;
/// Upper bound on decoded raw tensor bytes per `CKBK` block (`16 GiB`) to block OOM DoS headers.
pub const MAX_BLOCK_RAW_BYTES: usize = 16 * 1024 * 1024 * 1024;
/// Threshold above which decompression uses bounded streaming instead of upfront `vec![0; len]`.
const DIRECT_DECOMPRESS_ALLOC_CAP: usize = 4 * 1024 * 1024;
/// Shared static zero buffer enabling zero-copy borrow for `PlaneCodec::ConstByte(0x00)` up to 64 KiB.
static ZERO_PLANE_64K: [u8; 65_536] = [0u8; 65_536];

const GF2_DIM: usize = 32;
const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn gf2_matrix_times_const(mat: &[u32; GF2_DIM], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

const fn gf2_matrix_square_const(mat: &[u32; GF2_DIM]) -> [u32; GF2_DIM] {
    let mut square = [0u32; GF2_DIM];
    let mut n = 0usize;
    while n < GF2_DIM {
        square[n] = gf2_matrix_times_const(mat, mat[n]);
        n += 1;
    }
    square
}

const fn build_crc32c_combine_tables() -> [[u32; GF2_DIM]; GF2_DIM] {
    let mut tables = [[0u32; GF2_DIM]; GF2_DIM];
    // 1 zero bit operator
    let mut m1 = [0u32; GF2_DIM];
    m1[0] = CRC32C_POLY;
    let mut row = 1u32;
    let mut n = 1usize;
    while n < GF2_DIM {
        m1[n] = row;
        row <<= 1;
        n += 1;
    }
    let m2 = gf2_matrix_square_const(&m1);
    let m4 = gf2_matrix_square_const(&m2);
    // tables[0] = 8 zero bits = 1 zero byte
    tables[0] = gf2_matrix_square_const(&m4);
    let mut k = 1usize;
    while k < GF2_DIM {
        tables[k] = gf2_matrix_square_const(&tables[k - 1]);
        k += 1;
    }
    tables
}

/// Static 4 KiB GF(2) squaring tables for `2^k`-byte zero shifts (`k = 0..31`).
static CRC32C_COMBINE_TABLES: [[u32; GF2_DIM]; GF2_DIM] = build_crc32c_combine_tables();

#[inline]
fn gf2_matrix_times(mat: &[u32; GF2_DIM], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    while vec != 0 {
        let idx = vec.trailing_zeros() as usize;
        sum ^= mat[idx];
        vec &= vec - 1;
    }
    sum
}

/// Combines `crc1 = crc32c(A)` and `crc2 = crc32c(B)` into `crc32c(A || B)` in O(popcount(len2))
/// using precomputed static GF(2) tables instead of squaring matrices per call.
#[inline]
pub(crate) fn crc32c_combine_fast(mut crc1: u32, crc2: u32, len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    if len2 > u32::MAX as usize {
        return crc32c_combine(crc1, crc2, len2);
    }
    let mut rem = len2 as u32;
    while rem != 0 {
        let bit = rem.trailing_zeros() as usize;
        crc1 = gf2_matrix_times(&CRC32C_COMBINE_TABLES[bit], crc1);
        rem &= rem - 1;
    }
    crc1 ^ crc2
}

/// Policy controlling how `SeriesStore` chooses between `SUB_PREV`/`SUB_KEYFRAME` and `NONE` (`US-11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PredictorPolicy {
    /// Sample up to 2 chunks (<= 1 MiB) before compressing the full tensor once.
    #[default]
    Sampled,
    /// Full dual-compression (`SUB_PREV` vs `NONE`) for every eligible tensor.
    ExactDual,
}

thread_local! {
    static TLS_ZSTD_COMP: RefCell<Option<(i32, zstd::bulk::Compressor<'static>)>> = const { RefCell::new(None) };
    static TLS_ZSTD_DECOMP: RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { RefCell::new(None) };
}

/// Thread-local pooled `zstd::bulk::Compressor` avoiding per-chunk `ZSTD_CCtx` allocations (`US-11`).
pub(crate) fn compress_zstd_tls(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    TLS_ZSTD_COMP.with(|cell| {
        let mut guard = cell.borrow_mut();
        match guard.as_mut() {
            Some((cached_lvl, comp)) => {
                if *cached_lvl != level {
                    if comp.set_compression_level(level).is_ok() {
                        *cached_lvl = level;
                    } else {
                        *guard = Some((
                            level,
                            zstd::bulk::Compressor::new(level)
                                .map_err(|e| ChronosError::CodecError(e.to_string()))?,
                        ));
                    }
                }
            }
            None => {
                let comp = zstd::bulk::Compressor::new(level)
                    .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                *guard = Some((level, comp));
            }
        }
        let (_, comp) = guard.as_mut().expect("initialized");
        comp.compress(raw)
            .map_err(|e| ChronosError::CodecError(e.to_string()))
    })
}

/// Thread-local pooled `zstd::bulk::Decompressor` bounded strictly to `expected_raw_len` (`US-11`).
pub(crate) fn decompress_zstd_tls_exact(comp: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    if comp.is_empty() {
        return Err(ChronosError::CorruptBlock(
            "empty zstd plane payload".to_string(),
        ));
    }
    if expected_raw_len <= DIRECT_DECOMPRESS_ALLOC_CAP {
        return TLS_ZSTD_DECOMP.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.is_none() {
                *guard = Some(
                    zstd::bulk::Decompressor::new()
                        .map_err(|e| ChronosError::CodecError(e.to_string()))?,
                );
            }
            let decomp = guard.as_mut().expect("initialized");
            let mut out = vec![0u8; expected_raw_len];
            match decomp.decompress_to_buffer(comp, out.as_mut_slice()) {
                Ok(written) => {
                    if written != expected_raw_len {
                        return Err(ChronosError::CorruptBlock(format!(
                            "decompressed plane len {written} != expected {expected_raw_len}"
                        )));
                    }
                    Ok(out)
                }
                Err(err) => {
                    let msg = err.to_string();
                    if msg.contains("Destination buffer is too small") {
                        Err(ChronosError::CorruptBlock(format!(
                            "decompressed plane len exceeded expected {expected_raw_len}"
                        )))
                    } else {
                        Err(ChronosError::CodecError(msg))
                    }
                }
            }
        });
    }

    let mut decoded = Vec::with_capacity(expected_raw_len.min(STREAM_PREALLOC_CAP));
    let limit = (expected_raw_len as u64).saturating_add(1);
    let dec = zstd::stream::Decoder::new(Cursor::new(comp))
        .map_err(|e| ChronosError::CodecError(e.to_string()))?;
    dec.take(limit)
        .read_to_end(&mut decoded)
        .map_err(|e| ChronosError::CodecError(e.to_string()))?;
    if decoded.len() != expected_raw_len {
        return Err(ChronosError::CorruptBlock(format!(
            "decompressed plane len {} != expected {expected_raw_len}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

/// Configuration parameters for encoding a single tensor block.
#[derive(Debug, Clone)]
pub struct EncodeConfig {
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
    pub zstd_level: i32,
    pub chunk_elems: u32,
}

impl EncodeConfig {
    /// Creates a baseline `PredMode::None` configuration using default chunking and transform policy.
    #[must_use]
    pub fn baseline(
        tensor_id: u32,
        step_id: u64,
        tensor_class: TensorClass,
        dtype: DType,
        zstd_level: i32,
    ) -> Self {
        Self {
            tensor_id,
            step_id,
            ref_step_id: 0,
            block_version: 1,
            tensor_class,
            dtype,
            pred_mode: PredMode::None,
            transform_mode: default_transform_mode(dtype, PredMode::None),
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: 0,
            zstd_level,
            chunk_elems: DEFAULT_CHUNK_ELEMS,
        }
    }
}

/// Default transform mode policy (`CM-05`): `ROTL1_BYTEPLANES` for `NONE` on floats, `BYTEPLANES` for deltas.
#[must_use]
pub const fn default_transform_mode(dtype: DType, pred_mode: PredMode) -> TransformMode {
    if dtype.byte_size() == 1 {
        return TransformMode::Identity;
    }
    match pred_mode {
        PredMode::None if dtype.is_float() => TransformMode::Rotl1BytePlanes,
        PredMode::None | PredMode::SubPrev | PredMode::SubKeyframe => TransformMode::BytePlanes,
    }
}

fn validate_derived_rule_dtype(rule: DerivedRule, dtype: DType) -> Result<()> {
    match (rule, dtype) {
        (DerivedRule::RneBf16, DType::BF16) | (DerivedRule::RneFp16, DType::F16) => Ok(()),
        _ => Err(ChronosError::CorruptBlock(format!(
            "incompatible derived_rule {rule:?} with dtype {dtype:?}"
        ))),
    }
}

fn validate_chain_depth(pred_mode: PredMode, chain_depth: u8) -> Result<()> {
    match pred_mode {
        PredMode::None if chain_depth != 0 => Err(ChronosError::CorruptBlock(format!(
            "PredMode::None requires chain_depth == 0, got {chain_depth}"
        ))),
        PredMode::SubPrev | PredMode::SubKeyframe
            if chain_depth == 0 || chain_depth > MAX_CHAIN_DEPTH =>
        {
            Err(ChronosError::CorruptBlock(format!(
                "delta PredMode::{pred_mode:?} requires chain_depth in 1..={MAX_CHAIN_DEPTH}, got {chain_depth}"
            )))
        }
        _ => Ok(()),
    }
}

#[inline]
fn detect_const_byte(src: &[u8]) -> Option<u8> {
    let &first = src.first()?;
    let word = u64::from_ne_bytes([first; 8]);
    let (chunks, rem) = src.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_ne_bytes(c);
        if w != word {
            return None;
        }
    }
    if rem.iter().any(|&b| b != first) {
        return None;
    }
    Some(first)
}

#[inline]
fn count_zeros_exact(src: &[u8]) -> usize {
    let mut total = 0usize;
    let (chunks, rem) = src.as_chunks::<64>();
    for c in chunks {
        let mut local = 0u8;
        for &b in c {
            local += u8::from(b == 0);
        }
        total += usize::from(local);
    }
    for &b in rem {
        total += usize::from(b == 0);
    }
    total
}

#[inline]
fn count_zero_run(src: &[u8], mut i: usize) -> usize {
    let start = i;
    while i + 8 <= src.len() {
        let w = u64::from_ne_bytes([
            src[i],
            src[i + 1],
            src[i + 2],
            src[i + 3],
            src[i + 4],
            src[i + 5],
            src[i + 6],
            src[i + 7],
        ]);
        if w != 0 {
            break;
        }
        i += 8;
    }
    while i < src.len() && src[i] == 0 {
        i += 1;
    }
    i - start
}

/// Escape-0 RLE encoder for sparse byte planes (`98% <= zeros < 100%`):
/// - Non-zero byte `b` -> `[b]`
/// - Run of `1..=255` zeros -> `[0x00, k as u8]`
/// - Run of `256..=65535` zeros -> `[0x00, 0x00, k_lo, k_hi]`
fn rle_zero_encode(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity((src.len() / 16).max(64));
    let mut i = 0usize;
    while i < src.len() {
        let b = src[i];
        if b != 0 {
            dst.push(b);
            i += 1;
        } else {
            let mut run = count_zero_run(src, i);
            i += run;
            while run > 0 {
                if run <= 255 {
                    dst.push(0);
                    dst.push(run as u8);
                    run = 0;
                } else {
                    let chunk = run.min(65_535);
                    dst.push(0);
                    dst.push(0);
                    dst.extend_from_slice(&(chunk as u16).to_le_bytes());
                    run -= chunk;
                }
            }
        }
    }
    dst
}

fn rle_zero_decode(src: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    if expected_raw_len == 0 {
        if !src.is_empty() {
            return Err(ChronosError::CorruptBlock(
                "non-empty RleZero payload for empty plane".to_string(),
            ));
        }
        return Ok(Vec::new());
    }
    if src.is_empty() {
        return Err(ChronosError::CorruptBlock(
            "empty RleZero payload for non-empty plane".to_string(),
        ));
    }

    let bounded = expected_raw_len <= DIRECT_DECOMPRESS_ALLOC_CAP;
    let mut dst = if bounded {
        vec![0u8; expected_raw_len]
    } else {
        Vec::with_capacity(expected_raw_len.min(STREAM_PREALLOC_CAP))
    };

    let mut si = 0usize;
    let mut di = 0usize;
    while si < src.len() {
        let b = src[si];
        si += 1;
        if b != 0 {
            if di >= expected_raw_len {
                return Err(ChronosError::CorruptBlock(format!(
                    "RleZero decode exceeded expected_raw_len {expected_raw_len}"
                )));
            }
            if bounded {
                dst[di] = b;
            } else {
                dst.push(b);
            }
            di += 1;
        } else {
            let c = *src.get(si).ok_or_else(|| {
                ChronosError::CorruptBlock("truncated RleZero zero-run escape".to_string())
            })?;
            si += 1;
            let run = if c != 0 {
                usize::from(c)
            } else {
                let lo = *src.get(si).ok_or_else(|| {
                    ChronosError::CorruptBlock("truncated RleZero extended run".to_string())
                })?;
                let hi = *src.get(si + 1).ok_or_else(|| {
                    ChronosError::CorruptBlock("truncated RleZero extended run".to_string())
                })?;
                si += 2;
                let len = usize::from(u16::from_le_bytes([lo, hi]));
                if len == 0 {
                    return Err(ChronosError::CorruptBlock(
                        "zero-length RleZero extended run".to_string(),
                    ));
                }
                len
            };
            let next_di = di.checked_add(run).ok_or_else(|| {
                ChronosError::CorruptBlock("RleZero output offset overflow".to_string())
            })?;
            if next_di > expected_raw_len {
                return Err(ChronosError::CorruptBlock(format!(
                    "RleZero output {next_di} exceeds expected {expected_raw_len}"
                )));
            }
            if !bounded {
                dst.resize(next_di, 0);
            }
            di = next_di;
        }
    }

    if di != expected_raw_len {
        return Err(ChronosError::CorruptBlock(format!(
            "RleZero decoded len {di} != expected {expected_raw_len}"
        )));
    }
    Ok(dst)
}

fn compress_plane_v2(
    raw_plane: Vec<u8>,
    transform_mode: TransformMode,
    codec: Codec,
    zstd_level: i32,
    enc_dict: Option<&EncoderDictionary<'_>>,
) -> Result<(PlaneCodec, Vec<u8>)> {
    match codec {
        Codec::None => Ok((PlaneCodec::Raw, raw_plane)),
        Codec::Zstd => match enc_dict {
            Some(prepared) => {
                let mut out = Vec::new();
                let mut enc = zstd::stream::Encoder::with_prepared_dictionary(&mut out, prepared)
                    .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                std::io::copy(&mut Cursor::new(&raw_plane), &mut enc)
                    .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                enc.finish()
                    .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                Ok((PlaneCodec::Zstd, out))
            }
            None => {
                if raw_plane.is_empty() {
                    return Ok((PlaneCodec::Raw, raw_plane));
                }
                if let Some(b) = detect_const_byte(&raw_plane) {
                    return if b == 0 {
                        Ok((PlaneCodec::ConstByte, Vec::new()))
                    } else {
                        Ok((PlaneCodec::ConstByte, vec![b]))
                    };
                }
                let zeros = count_zeros_exact(&raw_plane);
                if zeros < raw_plane.len()
                    && zeros.saturating_mul(100) >= raw_plane.len().saturating_mul(98)
                {
                    let rle = rle_zero_encode(&raw_plane);
                    if rle.len() < raw_plane.len() {
                        return Ok((PlaneCodec::RleZero, rle));
                    }
                }
                // ZipNN (`arXiv:2411.05239`): dense byte-plane streams (`Rotl1BytePlanes` exponent/mantissa
                // and low-zero-density `< 50%` `BytePlanes`) derive compressibility from 0-th order symbol
                // skew. Try 4-stream SIMD `Huff0` first (`HUF_flags_suspectUncompressible` bails out on a
                // 409-byte subsample when uniform). For float keyframes (`Rotl1BytePlanes`), uniform
                // mantissa planes return `PlaneCodec::Raw` directly without wasting LZ77 work; for
                // `BytePlanes` (deltas / integers), fall through to the 4 KiB Zstd probe so periodic
                // uniform-histogram integer sequences (`0..255` tiled) still compress via LZ77.
                if transform_mode != TransformMode::Identity
                    && zeros.saturating_mul(100) < raw_plane.len().saturating_mul(50)
                {
                    if let Some(huf) = compress_huffman(&raw_plane)? {
                        return Ok((PlaneCodec::Huffman, huf));
                    }
                    if transform_mode == TransformMode::Rotl1BytePlanes {
                        return Ok((PlaneCodec::Raw, raw_plane));
                    }
                }
                if raw_plane.len() >= 8192 {
                    let sample_len = 4096usize;
                    let sample_comp = compress_zstd_tls(&raw_plane[..sample_len], 1)?;
                    if sample_comp.len().saturating_mul(100) >= sample_len * 98 {
                        return Ok((PlaneCodec::Raw, raw_plane));
                    }
                }
                let comp = compress_zstd_tls(&raw_plane, zstd_level)?;
                if comp.len().saturating_mul(100) >= raw_plane.len().saturating_mul(98) {
                    Ok((PlaneCodec::Raw, raw_plane))
                } else {
                    Ok((PlaneCodec::Zstd, comp))
                }
            }
        },
    }
}

pub(crate) fn decompress_plane_v2<'a>(
    compressed_plane: &'a [u8],
    expected_raw_len: usize,
    plane_codec: PlaneCodec,
    dec_dict: Option<&DecoderDictionary<'_>>,
) -> Result<Cow<'a, [u8]>> {
    match plane_codec {
        PlaneCodec::Raw => {
            if compressed_plane.len() != expected_raw_len {
                return Err(ChronosError::CorruptBlock(format!(
                    "raw plane len {} != expected {}",
                    compressed_plane.len(),
                    expected_raw_len
                )));
            }
            Ok(Cow::Borrowed(compressed_plane))
        }
        PlaneCodec::ConstByte => {
            if expected_raw_len == 0 && !compressed_plane.is_empty() {
                return Err(ChronosError::CorruptBlock(
                    "non-empty ConstByte payload for empty plane".to_string(),
                ));
            }
            let byte = match compressed_plane {
                [] => 0u8,
                [b] => *b,
                _ => {
                    return Err(ChronosError::CorruptBlock(format!(
                        "ConstByte plane len {} > 1",
                        compressed_plane.len()
                    )));
                }
            };
            if byte == 0 && expected_raw_len <= ZERO_PLANE_64K.len() {
                Ok(Cow::Borrowed(&ZERO_PLANE_64K[..expected_raw_len]))
            } else {
                Ok(Cow::Owned(vec![byte; expected_raw_len]))
            }
        }
        PlaneCodec::RleZero => Ok(Cow::Owned(rle_zero_decode(
            compressed_plane,
            expected_raw_len,
        )?)),
        PlaneCodec::Huffman => Ok(Cow::Owned(decompress_huffman_exact(
            compressed_plane,
            expected_raw_len,
        )?)),
        PlaneCodec::Zstd => match dec_dict {
            Some(prepared) => {
                if compressed_plane.is_empty() {
                    return Err(ChronosError::CorruptBlock(
                        "empty zstd plane payload".to_string(),
                    ));
                }
                let mut decoded = Vec::with_capacity(expected_raw_len.min(STREAM_PREALLOC_CAP));
                let limit = (expected_raw_len as u64).saturating_add(1);
                let dec = zstd::stream::Decoder::with_prepared_dictionary(
                    Cursor::new(compressed_plane),
                    prepared,
                )
                .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                dec.take(limit)
                    .read_to_end(&mut decoded)
                    .map_err(|e| ChronosError::CodecError(e.to_string()))?;
                if decoded.len() != expected_raw_len {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decompressed plane len {} != expected {}",
                        decoded.len(),
                        expected_raw_len
                    )));
                }
                Ok(Cow::Owned(decoded))
            }
            None => Ok(Cow::Owned(decompress_zstd_tls_exact(
                compressed_plane,
                expected_raw_len,
            )?)),
        },
    }
}

fn validate_plane_desc(
    block_codec: Codec,
    desc: PlaneDesc,
    expected_plane_len: usize,
) -> Result<()> {
    if block_codec == Codec::None && desc.codec != PlaneCodec::Raw {
        return Err(ChronosError::CorruptBlock(format!(
            "Codec::None block cannot contain {:?} plane",
            desc.codec
        )));
    }
    let len = desc.compressed_len as usize;
    match desc.codec {
        PlaneCodec::Raw if len != expected_plane_len => Err(ChronosError::CorruptBlock(format!(
            "PlaneCodec::Raw len {len} != expected {expected_plane_len}"
        ))),
        PlaneCodec::ConstByte if len > 1 || (expected_plane_len == 0 && len != 0) => {
            Err(ChronosError::CorruptBlock(format!(
                "invalid PlaneCodec::ConstByte len {len} for expected {expected_plane_len}"
            )))
        }
        PlaneCodec::RleZero
            if (expected_plane_len == 0 && len != 0) || (expected_plane_len > 0 && len == 0) =>
        {
            Err(ChronosError::CorruptBlock(format!(
                "invalid PlaneCodec::RleZero len {len} for expected {expected_plane_len}"
            )))
        }
        PlaneCodec::Zstd if len == 0 => Err(ChronosError::CorruptBlock(
            "PlaneCodec::Zstd plane len cannot be 0".to_string(),
        )),
        PlaneCodec::Huffman if len < 2 || expected_plane_len == 0 => {
            Err(ChronosError::CorruptBlock(format!(
                "invalid PlaneCodec::Huffman len {len} for expected {expected_plane_len}"
            )))
        }
        _ => Ok(()),
    }
}

struct EncodedChunk {
    elem_cnt: u32,
    chunk_hash: u64,
    planes: Vec<(PlaneCodec, Vec<u8>)>,
    chunk_crc: u32,
    chunk_data_len: usize,
}

pub(crate) type EncodedChunkPlanes = (u64, Vec<(PlaneCodec, Vec<u8>)>, u32, usize);

pub(crate) fn encode_chunk_planes(
    curr_chunk: &[u8],
    ref_chunk: Option<&[u8]>,
    dtype: DType,
    transform_mode: TransformMode,
    codec: Codec,
    zstd_level: i32,
    enc_dict: Option<&EncoderDictionary<'_>>,
) -> Result<EncodedChunkPlanes> {
    let chunk_hash = xxh3_64(curr_chunk);
    let planes = delta_split_planes(curr_chunk, ref_chunk, dtype, transform_mode)?;
    let mut comp_planes = Vec::with_capacity(planes.len());
    let mut chunk_crc = 0u32;
    let mut chunk_data_len = 0usize;
    for plane in planes {
        let (pcodec, cp) = compress_plane_v2(plane, transform_mode, codec, zstd_level, enc_dict)?;
        chunk_crc = crc32c_append(chunk_crc, &cp);
        chunk_data_len = chunk_data_len
            .checked_add(cp.len())
            .ok_or_else(|| ChronosError::CorruptBlock("chunk_data_len overflow".to_string()))?;
        comp_planes.push((pcodec, cp));
    }
    Ok((chunk_hash, comp_planes, chunk_crc, chunk_data_len))
}

fn assemble_standard_block(
    cfg: &EncodeConfig,
    pred_mode: PredMode,
    has_dict: bool,
    chunk_elems: u32,
    n_elems: u64,
    encoded_chunks: Vec<EncodedChunk>,
) -> Result<Vec<u8>> {
    let n_chunks = u32::try_from(encoded_chunks.len())
        .map_err(|_| ChronosError::CorruptBlock("n_chunks overflows u32".to_string()))?;
    let mut chunk_elem_counts = Vec::with_capacity(encoded_chunks.len());
    let mut chunk_hashes = Vec::with_capacity(encoded_chunks.len());
    let k_planes = cfg.transform_mode.plane_count(cfg.dtype);
    let mut plane_descs = Vec::with_capacity(encoded_chunks.len().saturating_mul(k_planes));
    let mut plane_data_len = 0usize;

    for chunk in &encoded_chunks {
        chunk_elem_counts.push(chunk.elem_cnt);
        chunk_hashes.push(chunk.chunk_hash);
        for (pcodec, cp) in &chunk.planes {
            let compressed_len = u32::try_from(cp.len()).map_err(|_| {
                ChronosError::CorruptBlock("plane compressed_len overflows u32".to_string())
            })?;
            if compressed_len > MAX_PLANE_COMPRESSED_LEN {
                return Err(ChronosError::CorruptBlock(format!(
                    "plane compressed_len {compressed_len} exceeds max {MAX_PLANE_COMPRESSED_LEN}"
                )));
            }
            plane_descs.push(PlaneDesc {
                codec: *pcodec,
                payload_offset: plane_data_len as u64,
                compressed_len,
            });
            plane_data_len = plane_data_len
                .checked_add(cp.len())
                .ok_or_else(|| ChronosError::CorruptBlock("plane_data_len overflow".to_string()))?;
        }
    }

    let dir_bytes = encode_standard_directory(&chunk_elem_counts, &chunk_hashes, &plane_descs)?;
    let hashes_start = chunk_elem_counts.len() * 4;
    let hashes_end = hashes_start + chunk_hashes.len() * 8;
    let value_hash = xxh3_64(&dir_bytes[hashes_start..hashes_end]);

    let payload_crc = encoded_chunks.iter().fold(crc32c(&dir_bytes), |acc, c| {
        crc32c_combine_fast(acc, c.chunk_crc, c.chunk_data_len)
    });
    let payload_len = (dir_bytes.len() + plane_data_len) as u64;

    let zstd_level_byte = if cfg.codec == Codec::Zstd {
        cfg.zstd_level.clamp(0, 255) as u8
    } else {
        0
    };
    let header = BlockHeader {
        version: WIRE_VERSION_V3,
        flags: u16::from(has_dict),
        header_len: BLOCK_HEADER_LEN_V2,
        tensor_id: cfg.tensor_id,
        step_id: cfg.step_id,
        ref_step_id: cfg.ref_step_id,
        block_version: cfg.block_version,
        tensor_class: cfg.tensor_class,
        dtype: cfg.dtype,
        pred_mode,
        transform_mode: cfg.transform_mode,
        derived_rule: DerivedRule::None,
        codec: cfg.codec,
        chain_depth: cfg.chain_depth,
        zstd_level: zstd_level_byte,
        chunk_elems,
        n_chunks,
        n_elems,
        payload_len,
        value_hash,
        header_crc: 0,
    };

    let header_bytes = header.encode();
    let mut out = Vec::with_capacity(header_bytes.len() + dir_bytes.len() + plane_data_len + 4);
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&dir_bytes);
    for chunk in encoded_chunks {
        for (_, cp) in chunk.planes {
            out.extend_from_slice(&cp);
        }
    }
    out.extend_from_slice(&payload_crc.to_le_bytes());
    debug_assert_eq!(
        payload_crc,
        crc32c(&out[header_bytes.len()..out.len() - 4])
    );
    Ok(out)
}

/// Encodes a complete `CKBK` v2 tensor block (`BlockHeader` + payload + `payload_crc`).
pub fn encode_block(
    raw_bytes: &[u8],
    reference_bytes: Option<&[u8]>,
    cfg: &EncodeConfig,
    dict: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let elem_size = cfg.dtype.byte_size();
    if !raw_bytes.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "raw_bytes len {} not divisible by dtype size {}",
            raw_bytes.len(),
            elem_size
        )));
    }
    let n_elems_usize = raw_bytes.len() / elem_size;
    let n_elems = n_elems_usize as u64;

    // Path A: DERIVED_RNE (`spec.md` §2.2 / `BF-04`, n_chunks == 0 -> xxh3_64 of raw_bytes)
    if cfg.derived_rule != DerivedRule::None {
        if cfg.tensor_class != TensorClass::Derived {
            return Err(ChronosError::CorruptBlock(format!(
                "derived_rule {:?} requires TensorClass::Derived, got {:?}",
                cfg.derived_rule, cfg.tensor_class
            )));
        }
        validate_derived_rule_dtype(cfg.derived_rule, cfg.dtype)?;

        let value_hash = xxh3_64(raw_bytes);
        let master = reference_bytes.ok_or_else(|| {
            ChronosError::InvalidState("DERIVED_RNE requires master reference bytes".to_string())
        })?;
        let payload = encode_derived_rne(master, raw_bytes, cfg.derived_rule)?;
        let header = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: cfg.tensor_id,
            step_id: cfg.step_id,
            ref_step_id: cfg.ref_step_id,
            block_version: cfg.block_version,
            tensor_class: TensorClass::Derived,
            dtype: cfg.dtype,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::DerivedExceptions,
            derived_rule: cfg.derived_rule,
            codec: Codec::None,
            chain_depth: 0,
            zstd_level: 0,
            chunk_elems: 0,
            n_chunks: 0,
            n_elems,
            payload_len: payload.len() as u64,
            value_hash,
            header_crc: 0,
        };
        let header_bytes = header.encode();
        let payload_crc = crc32c(&payload);
        let mut out = Vec::with_capacity(header_bytes.len() + payload.len() + 4);
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out.extend_from_slice(&payload_crc.to_le_bytes());
        return Ok(out);
    }

    // Path B: Standard chunked plane encoding (`BF-05`)
    if cfg.transform_mode == TransformMode::DerivedExceptions {
        return Err(ChronosError::CorruptBlock(
            "DerivedExceptions transform invalid for non-DERIVED_RNE block".to_string(),
        ));
    }
    validate_chain_depth(cfg.pred_mode, cfg.chain_depth)?;

    let ref_slice = match cfg.pred_mode {
        PredMode::None => None,
        PredMode::SubPrev | PredMode::SubKeyframe => {
            let r = reference_bytes.ok_or_else(|| {
                ChronosError::InvalidState(format!(
                    "PredMode::{:?} requires reference bytes",
                    cfg.pred_mode
                ))
            })?;
            if r.len() != raw_bytes.len() {
                return Err(ChronosError::CorruptBlock(format!(
                    "reference byte length {} != raw_bytes length {}",
                    r.len(),
                    raw_bytes.len()
                )));
            }
            Some(r)
        }
    };

    let chunk_elems = if cfg.chunk_elems == 0 {
        DEFAULT_CHUNK_ELEMS
    } else {
        cfg.chunk_elems
    };
    let chunk_bytes_stride = (chunk_elems as usize)
        .checked_mul(elem_size)
        .ok_or_else(|| ChronosError::CorruptBlock("chunk_bytes_stride overflow".to_string()))?;

    let enc_dict = match (cfg.codec, dict) {
        (Codec::Zstd, Some(dict_bytes)) => {
            if dict_bytes.is_empty() {
                return Err(ChronosError::CorruptBlock(
                    "dictionary bytes must not be empty".to_string(),
                ));
            }
            Some(EncoderDictionary::copy(dict_bytes, cfg.zstd_level))
        }
        _ => None,
    };
    let has_dict = enc_dict.is_some();

    // Fast-path for single-chunk blocks (`n_chunks == 1`): zero Rayon dispatch, zero directory Vec, crc32c_append directly.
    if !raw_bytes.is_empty() && raw_bytes.len() <= chunk_bytes_stride {
        let elem_cnt = u32::try_from(n_elems_usize)
            .map_err(|_| ChronosError::CorruptBlock("chunk_elem_cnt overflows u32".to_string()))?;
        let chunk_hash = xxh3_64(raw_bytes);
        let planes = delta_split_planes(raw_bytes, ref_slice, cfg.dtype, cfg.transform_mode)?;
        let k_planes = planes.len();
        debug_assert!(k_planes <= 8);

        let mut comp_planes: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
        let mut dir_buf = [0u8; 44]; // max 1 chunk: 4 + 8 + 8*4 = 44 bytes
        dir_buf[0..4].copy_from_slice(&elem_cnt.to_le_bytes());
        dir_buf[4..12].copy_from_slice(&chunk_hash.to_le_bytes());
        let mut plane_data_len = 0usize;
        for (p, plane) in planes.into_iter().enumerate() {
            let (pcodec, cp) = compress_plane_v2(
                plane,
                cfg.transform_mode,
                cfg.codec,
                cfg.zstd_level,
                enc_dict.as_ref(),
            )?;
            let compressed_len = u32::try_from(cp.len()).map_err(|_| {
                ChronosError::CorruptBlock("plane compressed_len overflows u32".to_string())
            })?;
            let desc = PlaneDesc {
                codec: pcodec,
                payload_offset: plane_data_len as u64,
                compressed_len,
            };
            let desc_off = 12 + p * PLANE_DESC_WIRE_LEN;
            dir_buf[desc_off..desc_off + 4].copy_from_slice(&desc.to_wire_u32()?.to_le_bytes());
            plane_data_len = plane_data_len
                .checked_add(cp.len())
                .ok_or_else(|| ChronosError::CorruptBlock("plane_data_len overflow".to_string()))?;
            comp_planes[p] = cp;
        }
        let dir_len = 12 + k_planes * PLANE_DESC_WIRE_LEN;
        let value_hash = xxh3_64(&dir_buf[4..12]);
        let mut payload_crc = crc32c(&dir_buf[..dir_len]);
        for cp in &comp_planes[..k_planes] {
            payload_crc = crc32c_append(payload_crc, cp);
        }
        let payload_len = (dir_len + plane_data_len) as u64;
        let zstd_level_byte = if cfg.codec == Codec::Zstd {
            cfg.zstd_level.clamp(0, 255) as u8
        } else {
            0
        };
        let header = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: u16::from(has_dict),
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: cfg.tensor_id,
            step_id: cfg.step_id,
            ref_step_id: cfg.ref_step_id,
            block_version: cfg.block_version,
            tensor_class: cfg.tensor_class,
            dtype: cfg.dtype,
            pred_mode: cfg.pred_mode,
            transform_mode: cfg.transform_mode,
            derived_rule: DerivedRule::None,
            codec: cfg.codec,
            chain_depth: cfg.chain_depth,
            zstd_level: zstd_level_byte,
            chunk_elems,
            n_chunks: 1,
            n_elems,
            payload_len,
            value_hash,
            header_crc: 0,
        };
        let header_bytes = header.encode();
        let mut out = Vec::with_capacity(header_bytes.len() + dir_len + plane_data_len + 4);
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&dir_buf[..dir_len]);
        for cp in &comp_planes[..k_planes] {
            out.extend_from_slice(cp);
        }
        out.extend_from_slice(&payload_crc.to_le_bytes());
        debug_assert_eq!(
            payload_crc,
            crc32c(&out[header_bytes.len()..out.len() - 4])
        );
        return Ok(out);
    }

    let chunk_ranges: Vec<(usize, usize)> = if raw_bytes.is_empty() {
        Vec::new()
    } else {
        (0..raw_bytes.len())
            .step_by(chunk_bytes_stride)
            .map(|start| (start, start.saturating_add(chunk_bytes_stride).min(raw_bytes.len())))
            .collect()
    };

    let encoded_chunks: Vec<EncodedChunk> = chunk_ranges
        .par_iter()
        .map(|&(start, end)| {
            let curr_chunk = &raw_bytes[start..end];
            let elem_cnt = u32::try_from(curr_chunk.len() / elem_size)
                .map_err(|_| ChronosError::CorruptBlock("chunk_elem_cnt overflows u32".to_string()))?;
            let ref_chunk = ref_slice.map(|r| &r[start..end]);
            let (chunk_hash, planes, chunk_crc, chunk_data_len) = encode_chunk_planes(
                curr_chunk,
                ref_chunk,
                cfg.dtype,
                cfg.transform_mode,
                cfg.codec,
                cfg.zstd_level,
                enc_dict.as_ref(),
            )?;
            Ok(EncodedChunk {
                elem_cnt,
                chunk_hash,
                planes,
                chunk_crc,
                chunk_data_len,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    assemble_standard_block(
        cfg,
        cfg.pred_mode,
        has_dict,
        chunk_elems,
        n_elems,
        encoded_chunks,
    )
}

enum DecodeTarget<'a> {
    Allocate { reference_bytes: Option<&'a [u8]> },
    InPlace { buf: &'a mut [u8] },
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_chunk_planes_and_merge<'a>(
    chunk_span: &'a [u8],
    span_start: u64,
    descs: &[PlaneDesc],
    cnt: usize,
    dtype: DType,
    transform_mode: TransformMode,
    expected_plane_len: usize,
    dec_dict: Option<&DecoderDictionary<'_>>,
    ref_chunk: Option<&[u8]>,
    is_in_place: bool,
    out_slice: &mut [u8],
) -> Result<()> {
    let k_planes = descs.len();
    let mut planes: [Cow<'a, [u8]>; 8] = std::array::from_fn(|_| Cow::Borrowed(&[][..]));
    for (p, &desc) in descs.iter().enumerate() {
        let rel_u64 = desc.payload_offset.checked_sub(span_start).ok_or_else(|| {
            ChronosError::CorruptBlock(format!(
                "plane payload_offset {} precedes batch span_start {span_start}",
                desc.payload_offset
            ))
        })?;
        let rel_off = usize::try_from(rel_u64)
            .map_err(|_| ChronosError::CorruptBlock("plane relative offset overflows usize".to_string()))?;
        let len = desc.compressed_len as usize;
        let rel_end = rel_off
            .checked_add(len)
            .ok_or_else(|| ChronosError::CorruptBlock("plane slice end overflow".to_string()))?;
        let comp_slice = chunk_span
            .get(rel_off..rel_end)
            .ok_or_else(|| ChronosError::CorruptBlock("plane slice out of bounds".to_string()))?;
        planes[p] = decompress_plane_v2(comp_slice, expected_plane_len, desc.codec, dec_dict)?;
    }
    let mut plane_refs: [&[u8]; 8] = [&[]; 8];
    for p in 0..k_planes {
        plane_refs[p] = planes[p].as_ref();
    }
    if is_in_place {
        merge_planes_and_delta_decode_in_place(
            &plane_refs[..k_planes],
            cnt,
            dtype,
            transform_mode,
            out_slice,
        )
    } else {
        merge_planes_and_delta_decode_into(
            &plane_refs[..k_planes],
            cnt,
            dtype,
            transform_mode,
            ref_chunk,
            out_slice,
        )
    }
}

type PreparedDecodeTarget<'a> = (Option<&'a [u8]>, Option<Vec<u8>>, Option<&'a mut [u8]>);

fn prepare_decode_target<'a>(
    header: &BlockHeader,
    total_out_bytes: usize,
    target: DecodeTarget<'a>,
    verify_full_payload_crc: &dyn Fn() -> Result<()>,
) -> Result<PreparedDecodeTarget<'a>> {
    match target {
        DecodeTarget::Allocate { reference_bytes } => {
            let rs = match header.pred_mode {
                PredMode::None => None,
                PredMode::SubPrev | PredMode::SubKeyframe => {
                    let Some(r) = reference_bytes else {
                        verify_full_payload_crc()?;
                        return Err(ChronosError::InvalidState(format!(
                            "PredMode::{:?} decode requires reference bytes",
                            header.pred_mode
                        )));
                    };
                    if r.len() != total_out_bytes {
                        verify_full_payload_crc()?;
                        return Err(ChronosError::CorruptBlock(format!(
                            "reference len {} != expected {}",
                            r.len(),
                            total_out_bytes
                        )));
                    }
                    Some(r)
                }
            };
            Ok((rs, Some(vec![0u8; total_out_bytes]), None))
        }
        DecodeTarget::InPlace { buf } => {
            if header.pred_mode == PredMode::None {
                verify_full_payload_crc()?;
                return Err(ChronosError::InvalidState(
                    "decode_block_in_place requires SubPrev or SubKeyframe block".to_string(),
                ));
            }
            if buf.len() != total_out_bytes {
                verify_full_payload_crc()?;
                return Err(ChronosError::CorruptBlock(format!(
                    "in-place buffer len {} != expected {}",
                    buf.len(),
                    total_out_bytes
                )));
            }
            Ok((None, None, Some(buf)))
        }
    }
}

fn decode_block_core(
    block_bytes: &[u8],
    target: DecodeTarget<'_>,
    dict: Option<&[u8]>,
) -> Result<(BlockHeader, Option<Vec<u8>>)> {
    let (header, header_len) = BlockHeader::decode(block_bytes)?;
    if (header.flags & !BLOCK_FLAG_HAS_DICT) != 0 {
        return Err(ChronosError::CorruptBlock(format!(
            "unsupported BlockHeader reserved flags: 0x{:04x}",
            header.flags
        )));
    }
    let has_dict = (header.flags & BLOCK_FLAG_HAS_DICT) != 0;

    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| ChronosError::CorruptBlock("payload_len overflows usize".to_string()))?;
    let payload_end = header_len
        .checked_add(payload_len)
        .ok_or_else(|| ChronosError::CorruptBlock("payload_end overflow".to_string()))?;
    let total_end = payload_end
        .checked_add(4)
        .ok_or_else(|| ChronosError::CorruptBlock("total_end overflow".to_string()))?;

    if block_bytes.len() < total_end {
        return Err(ChronosError::TruncatedInput);
    }

    let payload = block_bytes
        .get(header_len..payload_end)
        .ok_or(ChronosError::TruncatedInput)?;
    let expected_pcrc = ByteCursor::new(&block_bytes[payload_end..total_end]).read_u32()?;
    let verify_full_payload_crc = || -> Result<()> {
        let actual_pcrc = crc32c(payload);
        if expected_pcrc != actual_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "BlockPayload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }
        Ok(())
    };

    if header.derived_rule != DerivedRule::None {
        verify_full_payload_crc()?;
        let DecodeTarget::Allocate { reference_bytes } = target else {
            return Err(ChronosError::InvalidState(
                "decode_block_in_place does not support DERIVED_RNE blocks".to_string(),
            ));
        };
        if header.tensor_class != TensorClass::Derived {
            return Err(ChronosError::CorruptBlock(format!(
                "non-Derived class {:?} cannot carry derived_rule {:?}",
                header.tensor_class, header.derived_rule
            )));
        }
        validate_derived_rule_dtype(header.derived_rule, header.dtype)?;
        if header.pred_mode != PredMode::None
            || header.transform_mode != TransformMode::DerivedExceptions
            || header.codec != Codec::None
            || header.flags != 0
            || header.chain_depth != 0
            || header.n_chunks != 0
            || header.chunk_elems != 0
        {
            return Err(ChronosError::CorruptBlock(
                "invalid header invariants for DERIVED_RNE block".to_string(),
            ));
        }
        let master = reference_bytes.ok_or_else(|| {
            ChronosError::InvalidState("DERIVED_RNE decode requires master reference".to_string())
        })?;
        let out = decode_derived_rne(master, payload, header.n_elems, header.derived_rule)?;
        let actual_hash = xxh3_64(&out);
        if actual_hash != header.value_hash {
            return Err(ChronosError::HashMismatch {
                expected: header.value_hash,
                actual: actual_hash,
            });
        }
        return Ok((header, Some(out)));
    }

    if let Err(e) = validate_chain_depth(header.pred_mode, header.chain_depth) {
        verify_full_payload_crc()?;
        return Err(e);
    }
    if has_dict && header.codec != Codec::Zstd {
        verify_full_payload_crc()?;
        return Err(ChronosError::CorruptBlock(
            "BLOCK_FLAG_HAS_DICT set on non-Zstd block".to_string(),
        ));
    }
    let dec_dict = if has_dict {
        let dict_bytes = match dict {
            Some(b) => b,
            None => {
                verify_full_payload_crc()?;
                return Err(ChronosError::InvalidState(
                    "block requires zstd dictionary (BLOCK_FLAG_HAS_DICT=1)".to_string(),
                ));
            }
        };
        if dict_bytes.is_empty() {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "dictionary bytes must not be empty".to_string(),
            ));
        }
        Some(DecoderDictionary::copy(dict_bytes))
    } else {
        None
    };

    let elem_size = header.dtype.byte_size();
    let k_planes = header.transform_mode.plane_count(header.dtype);
    if k_planes == 0 || k_planes > 8 {
        verify_full_payload_crc()?;
        return Err(ChronosError::CorruptBlock(format!(
            "invalid plane count {k_planes} for standard block"
        )));
    }
    let n_elems_usize = match usize::try_from(header.n_elems) {
        Ok(n) => n,
        Err(_) => {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "n_elems overflows usize".to_string(),
            ));
        }
    };
    let total_out_bytes = match n_elems_usize.checked_mul(elem_size) {
        Some(n) => n,
        None => {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "output byte size overflow".to_string(),
            ));
        }
    };
    if total_out_bytes > MAX_BLOCK_RAW_BYTES {
        verify_full_payload_crc()?;
        return Err(ChronosError::CorruptBlock(format!(
            "block decoded size {total_out_bytes} exceeds max {MAX_BLOCK_RAW_BYTES}"
        )));
    }

    // Fast-path for single-chunk blocks (`n_chunks == 1`): zero directory Vecs, zero Rayon, crc32c_append directly.
    if header.n_chunks == 1 {
        if header.chunk_elems == 0 {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "n_chunks > 0 with chunk_elems == 0".to_string(),
            ));
        }
        let dir_len = 12 + k_planes * PLANE_DESC_WIRE_LEN;
        if payload.len() < dir_len {
            verify_full_payload_crc()?;
            return Err(ChronosError::TruncatedInput);
        }
        let cnt = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        if cnt == 0 || cnt > header.chunk_elems || u64::from(cnt) != header.n_elems {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(format!(
                "invalid single-chunk elem_count {cnt} (chunk_elems={}, n_elems={})",
                header.chunk_elems, header.n_elems
            )));
        }
        let chunk_hashes_bytes = &payload[4..12];
        let expected_chunk_hash = u64::from_le_bytes([
            chunk_hashes_bytes[0],
            chunk_hashes_bytes[1],
            chunk_hashes_bytes[2],
            chunk_hashes_bytes[3],
            chunk_hashes_bytes[4],
            chunk_hashes_bytes[5],
            chunk_hashes_bytes[6],
            chunk_hashes_bytes[7],
        ]);
        let plane_data = &payload[dir_len..];
        let plane_data_len = plane_data.len() as u64;
        let cnt_usize = cnt as usize;
        let expected_plane_len = if header.transform_mode == TransformMode::Identity {
            total_out_bytes
        } else {
            cnt_usize
        };
        let mut descs = [PlaneDesc {
            codec: PlaneCodec::Raw,
            payload_offset: 0,
            compressed_len: 0,
        }; 8];
        let mut prev_end = 0u64;
        for (p, slot) in descs[..k_planes].iter_mut().enumerate() {
            let off = 12 + p * PLANE_DESC_WIRE_LEN;
            let raw_desc = u32::from_le_bytes([
                payload[off],
                payload[off + 1],
                payload[off + 2],
                payload[off + 3],
            ]);
            let desc = match PlaneDesc::from_wire_u32(raw_desc, prev_end) {
                Ok(d) => d,
                Err(e) => {
                    verify_full_payload_crc()?;
                    return Err(e);
                }
            };
            let Some(end) = prev_end.checked_add(u64::from(desc.compressed_len)) else {
                verify_full_payload_crc()?;
                return Err(ChronosError::CorruptBlock(
                    "PlaneDesc span overflow".to_string(),
                ));
            };
            if end > plane_data_len {
                verify_full_payload_crc()?;
                return Err(ChronosError::CorruptBlock(format!(
                    "PlaneDesc range {prev_end}..{end} exceeds plane_data_len {plane_data_len}"
                )));
            }
            if let Err(e) = validate_plane_desc(header.codec, desc, expected_plane_len) {
                verify_full_payload_crc()?;
                return Err(e);
            }
            prev_end = end;
            *slot = desc;
        }
        if prev_end != plane_data_len {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(format!(
                "unreferenced trailing bytes in plane_data: used {prev_end} != len {plane_data_len}"
            )));
        }

        let dir_crc = crc32c(&payload[..dir_len]);
        let actual_pcrc = crc32c_append(dir_crc, plane_data);
        if actual_pcrc != expected_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "BlockPayload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }

        let root_hash = xxh3_64(chunk_hashes_bytes);
        if root_hash != header.value_hash {
            return Err(ChronosError::HashMismatch {
                expected: header.value_hash,
                actual: root_hash,
            });
        }

        let (ref_slice, mut owned_out, in_place_buf) =
            prepare_decode_target(&header, total_out_bytes, target, &verify_full_payload_crc)?;
        let is_in_place = in_place_buf.is_some();
        let target_slice: &mut [u8] = if let Some(b) = in_place_buf {
            b
        } else if let Some(ref mut v) = owned_out {
            v.as_mut_slice()
        } else {
            unreachable!()
        };

        decode_chunk_planes_and_merge(
            plane_data,
            0,
            &descs[..k_planes],
            cnt_usize,
            header.dtype,
            header.transform_mode,
            expected_plane_len,
            dec_dict.as_ref(),
            ref_slice,
            is_in_place,
            target_slice,
        )?;

        let actual_chunk_hash = xxh3_64(target_slice);
        if actual_chunk_hash != expected_chunk_hash {
            return Err(ChronosError::HashMismatch {
                expected: expected_chunk_hash,
                actual: actual_chunk_hash,
            });
        }
        return Ok((header, owned_out));
    }

    let view = match parse_standard_payload(payload, &header) {
        Ok(v) => v,
        Err(e) => {
            verify_full_payload_crc()?;
            return Err(e);
        }
    };

    let mut sum_chunk_elems = 0usize;
    for (chunk_idx, &cnt) in view.chunk_elem_counts.iter().enumerate() {
        let cnt_usize = cnt as usize;
        let Some(chunk_bytes) = cnt_usize.checked_mul(elem_size) else {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "chunk bytes overflow".to_string(),
            ));
        };
        let Some(next_sum) = sum_chunk_elems.checked_add(cnt_usize) else {
            verify_full_payload_crc()?;
            return Err(ChronosError::CorruptBlock(
                "chunk element sum overflow".to_string(),
            ));
        };
        sum_chunk_elems = next_sum;
        let expected_plane_len = if header.transform_mode == TransformMode::Identity {
            chunk_bytes
        } else {
            cnt_usize
        };
        let desc_base = chunk_idx * k_planes;
        for p in 0..k_planes {
            let desc = view.plane_descs[desc_base + p];
            if let Err(e) = validate_plane_desc(header.codec, desc, expected_plane_len) {
                verify_full_payload_crc()?;
                return Err(e);
            }
        }
    }
    if sum_chunk_elems != n_elems_usize {
        verify_full_payload_crc()?;
        return Err(ChronosError::CorruptBlock(
            "chunk_elem_counts sum != header.n_elems".to_string(),
        ));
    }

    let root_hash = xxh3_64(view.chunk_hashes_bytes);
    if root_hash != header.value_hash {
        verify_full_payload_crc()?;
        return Err(ChronosError::HashMismatch {
            expected: header.value_hash,
            actual: root_hash,
        });
    }

    let (ref_slice, mut owned_out, in_place_buf) =
        prepare_decode_target(&header, total_out_bytes, target, &verify_full_payload_crc)?;
    let is_in_place = in_place_buf.is_some();
    let target_slice: &mut [u8] = if let Some(b) = in_place_buf {
        b
    } else if let Some(ref mut v) = owned_out {
        v.as_mut_slice()
    } else {
        unreachable!()
    };

    let mut out_slices: Vec<(usize, usize, &mut [u8])> =
        Vec::with_capacity(view.chunk_elem_counts.len());
    let mut rest = &mut *target_slice;
    let mut byte_cursor = 0usize;
    for (chunk_idx, &cnt) in view.chunk_elem_counts.iter().enumerate() {
        let cnt_usize = cnt as usize;
        let chunk_bytes = cnt_usize
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk bytes overflow".to_string()))?;
        let (head, tail) = rest.split_at_mut(chunk_bytes);
        out_slices.push((chunk_idx, byte_cursor, head));
        byte_cursor = byte_cursor
            .checked_add(chunk_bytes)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk offset overflow".to_string()))?;
        rest = tail;
    }

    let dir_crc = crc32c(&payload[..view.dir_len]);
    let chunk_results: Vec<Result<(u32, usize)>> = out_slices
        .into_par_iter()
        .map(|(chunk_idx, byte_start, out_slice)| {
            let cnt = view.chunk_elem_counts[chunk_idx] as usize;
            let chunk_bytes = out_slice.len();
            let expected_plane_len = if header.transform_mode == TransformMode::Identity {
                chunk_bytes
            } else {
                cnt
            };

            let desc_base = chunk_idx * k_planes;
            let span_start_u64 = view.plane_descs[desc_base].payload_offset;
            let span_start = usize::try_from(span_start_u64)
                .map_err(|_| ChronosError::CorruptBlock("plane offset overflows usize".to_string()))?;
            let last_desc = view.plane_descs[desc_base + k_planes - 1];
            let span_end = usize::try_from(
                last_desc.payload_offset + u64::from(last_desc.compressed_len),
            )
            .map_err(|_| ChronosError::CorruptBlock("plane span overflows usize".to_string()))?;
            let chunk_span = view
                .plane_data
                .get(span_start..span_end)
                .ok_or_else(|| ChronosError::CorruptBlock("chunk span out of bounds".to_string()))?;
            let chunk_crc = crc32c(chunk_span);

            let ref_chunk = match ref_slice {
                Some(r) if !is_in_place => {
                    let byte_end = byte_start
                        .checked_add(chunk_bytes)
                        .ok_or_else(|| ChronosError::CorruptBlock("ref byte_end overflow".to_string()))?;
                    let slice = r
                        .get(byte_start..byte_end)
                        .ok_or_else(|| ChronosError::CorruptBlock("ref slice out of bounds".to_string()))?;
                    Some(slice)
                }
                _ => None,
            };

            decode_chunk_planes_and_merge(
                chunk_span,
                span_start_u64,
                &view.plane_descs[desc_base..desc_base + k_planes],
                cnt,
                header.dtype,
                header.transform_mode,
                expected_plane_len,
                dec_dict.as_ref(),
                ref_chunk,
                is_in_place,
                out_slice,
            )?;

            let actual_chunk_hash = xxh3_64(out_slice);
            let expected_chunk_hash = view.chunk_hash(chunk_idx);
            if actual_chunk_hash != expected_chunk_hash {
                return Err(ChronosError::HashMismatch {
                    expected: expected_chunk_hash,
                    actual: actual_chunk_hash,
                });
            }
            Ok((chunk_crc, chunk_span.len()))
        })
        .collect();

    let mut actual_pcrc = dir_crc;
    for res in chunk_results {
        match res {
            Ok((chunk_crc, span_len)) => {
                actual_pcrc = crc32c_combine_fast(actual_pcrc, chunk_crc, span_len);
            }
            Err(err) => {
                verify_full_payload_crc()?;
                return Err(err);
            }
        }
    }
    if actual_pcrc != expected_pcrc {
        return Err(ChronosError::CrcMismatch {
            context: "BlockPayload",
            expected: expected_pcrc,
            actual: actual_pcrc,
        });
    }

    Ok((header, owned_out))
}

/// Decodes and strictly verifies a serialized `CKBK` block (`BF-07`).
pub fn decode_block(
    block_bytes: &[u8],
    reference_bytes: Option<&[u8]>,
    dict: Option<&[u8]>,
) -> Result<(BlockHeader, Vec<u8>)> {
    let (hdr, out_opt) = decode_block_core(
        block_bytes,
        DecodeTarget::Allocate { reference_bytes },
        dict,
    )?;
    let out = out_opt.ok_or_else(|| {
        ChronosError::InvalidState("missing allocated decode output buffer".to_string())
    })?;
    Ok((hdr, out))
}

/// Decodes a `SubPrev` or `SubKeyframe` `CKBK` block strictly in place onto `buf` (which holds the reference tensor).
pub fn decode_block_in_place(
    block_bytes: &[u8],
    buf: &mut [u8],
    dict: Option<&[u8]>,
) -> Result<BlockHeader> {
    let (hdr, _) = decode_block_core(block_bytes, DecodeTarget::InPlace { buf }, dict)?;
    Ok(hdr)
}

/// Parsed header and chunk directory of an on-disk `PredMode::None` keyframe `CKBK` v2 block (`US-09`).
///
/// Allows chunk-by-chunk positional `pread` decoding (`<= 4 MiB` per worker) without loading the full block into RAM.
#[derive(Debug)]
pub struct ParsedDiskBlock<'a> {
    file: &'a File,
    pub header: BlockHeader,
    pub chunk_elem_counts: Vec<u32>,
    pub chunk_hashes: Vec<u64>,
    pub plane_descs: Vec<PlaneDesc>,
    pub plane_data_file_offset: u64,
}

impl<'a> ParsedDiskBlock<'a> {
    /// Parses only the `BlockHeader` + `ChunkDir` + `ChunkHashes` + `PlaneDesc`s of a `PredMode::None` keyframe block on disk.
    pub fn open(file: &'a File, block_offset: u64, block_len: u64) -> Result<Self> {
        let parsed = Self::open_any(file, block_offset, block_len)?;
        if parsed.header.pred_mode != PredMode::None {
            return Err(ChronosError::CorruptBlock(format!(
                "streaming keyframe must have PredMode::None, got {:?}",
                parsed.header.pred_mode
            )));
        }
        Ok(parsed)
    }

    /// Parses only the `BlockHeader` + `ChunkDir` + `ChunkHashes` + `PlaneDesc`s of any standard `CKBK` v3 block on disk
    /// (`PredMode::None`, `SubPrev`, or `SubKeyframe`) in a single `64 KiB` `pread` whenever the directory fits.
    pub fn open_any(file: &'a File, block_offset: u64, block_len: u64) -> Result<Self> {
        if block_len < u64::from(BLOCK_HEADER_LEN_V2) + 4 {
            return Err(ChronosError::TruncatedInput);
        }
        let initial_probe_len = usize::try_from(block_len.min(65_536)).unwrap_or(65_536);
        let mut probe = read_exact_at(file, block_offset, initial_probe_len)?;
        let (header, header_len) = match BlockHeader::decode(&probe) {
            Ok(res) => res,
            Err(ChronosError::TruncatedInput) if block_len > probe.len() as u64 => {
                let wider_len = usize::try_from(block_len.min(262_144)).unwrap_or(262_144);
                probe = read_exact_at(file, block_offset, wider_len)?;
                BlockHeader::decode(&probe)?
            }
            Err(e) => return Err(e),
        };

        if header.derived_rule != DerivedRule::None {
            return Err(ChronosError::CorruptBlock(
                "cannot use DERIVED_RNE block as chunked disk block".to_string(),
            ));
        }
        validate_chain_depth(header.pred_mode, header.chain_depth)?;
        if (header.flags & BLOCK_FLAG_HAS_DICT) != 0 {
            return Err(ChronosError::InvalidState(
                "cannot stream dictionary-encoded block without dictionary".to_string(),
            ));
        }
        let elem_size = header.dtype.byte_size();
        let n_elems_usize = usize::try_from(header.n_elems)
            .map_err(|_| ChronosError::CorruptBlock("n_elems overflows usize".to_string()))?;
        let total_out_bytes = n_elems_usize
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("disk keyframe raw len overflow".to_string()))?;
        if total_out_bytes > MAX_BLOCK_RAW_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "disk keyframe raw size {total_out_bytes} exceeds max {MAX_BLOCK_RAW_BYTES}"
            )));
        }
        if header.n_chunks > 0 && header.chunk_elems == 0 {
            return Err(ChronosError::CorruptBlock(
                "n_chunks > 0 with chunk_elems == 0".to_string(),
            ));
        }
        let expected_total = u64::try_from(header_len)
            .ok()
            .and_then(|h| h.checked_add(header.payload_len))
            .and_then(|hp| hp.checked_add(4))
            .ok_or_else(|| ChronosError::CorruptBlock("disk keyframe len overflow".to_string()))?;
        if expected_total != block_len {
            return Err(ChronosError::CorruptBlock(format!(
                "disk keyframe block_len {block_len} != header+payload+crc {expected_total}"
            )));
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
                "streaming keyframe cannot have 0 planes per chunk".to_string(),
            ));
        }
        let chunk_dir_bytes = n_chunks
            .checked_mul(4)
            .ok_or_else(|| ChronosError::CorruptBlock("ChunkDir overflow".to_string()))?;
        let chunk_hashes_bytes_len = n_chunks
            .checked_mul(8)
            .ok_or_else(|| ChronosError::CorruptBlock("ChunkHashes overflow".to_string()))?;
        let n_descs = n_chunks
            .checked_mul(k_planes)
            .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc count overflow".to_string()))?;
        let plane_desc_bytes = n_descs
            .checked_mul(PLANE_DESC_WIRE_LEN)
            .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc bytes overflow".to_string()))?;
        let dir_total = chunk_dir_bytes
            .checked_add(chunk_hashes_bytes_len)
            .and_then(|v| v.checked_add(plane_desc_bytes))
            .ok_or_else(|| ChronosError::CorruptBlock("directory size overflow".to_string()))?;

        let payload_len_usize = usize::try_from(header.payload_len)
            .map_err(|_| ChronosError::CorruptBlock("payload_len overflows usize".to_string()))?;
        if dir_total > payload_len_usize {
            return Err(ChronosError::TruncatedInput);
        }

        let dir_end_in_probe = header_len.checked_add(dir_total).ok_or_else(|| {
            ChronosError::CorruptBlock("header_len + dir_total overflow".to_string())
        })?;
        let owned_dir_fallback;
        let dir_slice: &[u8] = if dir_end_in_probe <= probe.len() {
            &probe[header_len..dir_end_in_probe]
        } else {
            owned_dir_fallback = read_exact_at(
                file,
                block_offset
                    .checked_add(header_len as u64)
                    .ok_or_else(|| ChronosError::CorruptBlock("dir offset overflow".to_string()))?,
                dir_total,
            )?;
            &owned_dir_fallback
        };
        let mut cur = ByteCursor::new(dir_slice);
        let mut chunk_elem_counts = Vec::with_capacity(n_chunks.min(4096));
        let mut total_elems: u64 = 0;
        for _ in 0..n_chunks {
            let count = cur.read_u32()?;
            if count == 0 || count > header.chunk_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "invalid chunk_elem_count {count} in disk keyframe"
                )));
            }
            total_elems = total_elems
                .checked_add(u64::from(count))
                .ok_or_else(|| ChronosError::CorruptBlock("chunk elems sum overflow".to_string()))?;
            chunk_elem_counts.push(count);
        }
        if total_elems != header.n_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "disk keyframe sum(chunk_elem_count)={total_elems} != header.n_elems={}",
                header.n_elems
            )));
        }

        let chunk_hashes_slice = cur.read_slice(chunk_hashes_bytes_len)?;
        let actual_root_hash = xxh3_64(chunk_hashes_slice);
        if actual_root_hash != header.value_hash {
            return Err(ChronosError::HashMismatch {
                expected: header.value_hash,
                actual: actual_root_hash,
            });
        }
        let mut chunk_hashes = Vec::with_capacity(n_chunks.min(4096));
        for &hbytes in chunk_hashes_slice.as_chunks::<8>().0 {
            chunk_hashes.push(u64::from_le_bytes(hbytes));
        }

        let plane_data_len = (payload_len_usize - dir_total) as u64;
        let mut plane_descs = Vec::with_capacity(n_descs.min(4096));
        let mut prev_end: u64 = 0;
        for idx in 0..n_descs {
            let chunk_idx = idx / k_planes;
            let cnt_usize = chunk_elem_counts[chunk_idx] as usize;
            let chunk_bytes = cnt_usize
                .checked_mul(elem_size)
                .ok_or_else(|| ChronosError::CorruptBlock("chunk bytes overflow".to_string()))?;
            if chunk_bytes > MAX_BLOCK_RAW_BYTES {
                return Err(ChronosError::CorruptBlock(format!(
                    "disk keyframe chunk size {chunk_bytes} exceeds max {MAX_BLOCK_RAW_BYTES}"
                )));
            }
            let expected_plane_len = if header.transform_mode == TransformMode::Identity {
                chunk_bytes
            } else {
                cnt_usize
            };

            let raw_desc = cur.read_u32()?;
            let desc = PlaneDesc::from_wire_u32(raw_desc, prev_end)?;
            let end = prev_end
                .checked_add(u64::from(desc.compressed_len))
                .ok_or_else(|| ChronosError::CorruptBlock("PlaneDesc span overflow".to_string()))?;
            if end > plane_data_len {
                return Err(ChronosError::CorruptBlock(
                    "PlaneDesc exceeds plane_data_len".to_string(),
                ));
            }
            validate_plane_desc(header.codec, desc, expected_plane_len)?;
            prev_end = end;
            plane_descs.push(desc);
        }
        if prev_end != plane_data_len {
            return Err(ChronosError::CorruptBlock(
                "unreferenced trailing bytes in disk keyframe plane_data".to_string(),
            ));
        }

        let plane_data_file_offset = block_offset
            .checked_add(header_len as u64)
            .and_then(|o| o.checked_add(dir_total as u64))
            .ok_or_else(|| ChronosError::CorruptBlock("plane_data_file_offset overflow".to_string()))?;

        Ok(Self {
            file,
            header,
            chunk_elem_counts,
            chunk_hashes,
            plane_descs,
            plane_data_file_offset,
        })
    }

    /// Returns `(span_start_in_plane_data, span_byte_len)` for contiguous chunks `[chunk_start..chunk_end)`.
    pub fn batch_compressed_span_bounds(
        &self,
        chunk_start: usize,
        chunk_end: usize,
    ) -> Result<(u64, usize)> {
        if chunk_start >= chunk_end || chunk_end > self.chunk_elem_counts.len() {
            return Err(ChronosError::CorruptBlock(format!(
                "invalid chunk range [{chunk_start}..{chunk_end}) for n_chunks {}",
                self.chunk_elem_counts.len()
            )));
        }
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let first = self.plane_descs[chunk_start * k_planes];
        let last = self.plane_descs[chunk_end * k_planes - 1];
        let span_start = first.payload_offset;
        let span_end = last.payload_offset + u64::from(last.compressed_len);
        let span_len = usize::try_from(span_end - span_start)
            .map_err(|_| ChronosError::CorruptBlock("batch chunk span overflows usize".to_string()))?;
        Ok((span_start, span_len))
    }

    /// Reads the entire compressed byte span covering `[chunk_start..chunk_end)` in ONE contiguous `pread64`.
    pub fn read_chunk_batch_span(
        &self,
        chunk_start: usize,
        chunk_end: usize,
    ) -> Result<(Vec<u8>, u64)> {
        let (span_start, span_len) = self.batch_compressed_span_bounds(chunk_start, chunk_end)?;
        let file_off = self
            .plane_data_file_offset
            .checked_add(span_start)
            .ok_or_else(|| ChronosError::CorruptBlock("batch span file offset overflow".to_string()))?;
        let raw_span = read_exact_at(self.file, file_off, span_len)?;
        Ok((raw_span, span_start))
    }

    /// Decodes a `PredMode::None` chunk `chunk_idx` directly from a prefetched `read_chunk_batch_span` buffer
    /// in memory (`0` kernel syscalls), verifying `xxh3_64` against `chunk_hashes[chunk_idx]`.
    pub fn decode_chunk_from_batch_span(
        &self,
        chunk_idx: usize,
        batch_raw: &[u8],
        batch_span_start: u64,
    ) -> Result<Vec<u8>> {
        if self.header.pred_mode != PredMode::None {
            return Err(ChronosError::InvalidState(format!(
                "decode_chunk_from_batch_span requires PredMode::None, got {:?}",
                self.header.pred_mode
            )));
        }
        if chunk_idx >= self.chunk_elem_counts.len() {
            return Err(ChronosError::CorruptBlock(format!(
                "chunk_idx {chunk_idx} >= n_chunks {}",
                self.chunk_elem_counts.len()
            )));
        }
        let cnt = self.chunk_elem_counts[chunk_idx] as usize;
        let elem_size = self.header.dtype.byte_size();
        let chunk_bytes = cnt
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk bytes overflow".to_string()))?;
        let expected_plane_len = if self.header.transform_mode == TransformMode::Identity {
            chunk_bytes
        } else {
            cnt
        };
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let base = chunk_idx * k_planes;
        let mut out = vec![0u8; chunk_bytes];
        decode_chunk_planes_and_merge(
            batch_raw,
            batch_span_start,
            &self.plane_descs[base..base + k_planes],
            cnt,
            self.header.dtype,
            self.header.transform_mode,
            expected_plane_len,
            None,
            None,
            false,
            &mut out,
        )?;
        let actual_hash = xxh3_64(&out);
        let expected_hash = self.chunk_hashes[chunk_idx];
        if actual_hash != expected_hash {
            return Err(ChronosError::HashMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }
        Ok(out)
    }

    /// Decodes a delta chunk (`SubPrev`/`SubKeyframe`) in place onto `buf` directly from a prefetched
    /// `read_chunk_batch_span` buffer in memory (`0` kernel syscalls), verifying `xxh3_64`.
    pub fn decode_chunk_in_place_from_batch_span(
        &self,
        chunk_idx: usize,
        batch_raw: &[u8],
        batch_span_start: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        if self.header.pred_mode == PredMode::None {
            return Err(ChronosError::InvalidState(
                "decode_chunk_in_place_from_batch_span requires SubPrev or SubKeyframe".to_string(),
            ));
        }
        if chunk_idx >= self.chunk_elem_counts.len() {
            return Err(ChronosError::CorruptBlock(format!(
                "chunk_idx {chunk_idx} >= n_chunks {}",
                self.chunk_elem_counts.len()
            )));
        }
        let cnt = self.chunk_elem_counts[chunk_idx] as usize;
        let elem_size = self.header.dtype.byte_size();
        let chunk_bytes = cnt
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk bytes overflow".to_string()))?;
        if buf.len() != chunk_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decode_chunk_in_place_from_batch_span buffer len {} != expected {chunk_bytes}",
                buf.len()
            )));
        }
        let expected_plane_len = if self.header.transform_mode == TransformMode::Identity {
            chunk_bytes
        } else {
            cnt
        };
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let base = chunk_idx * k_planes;
        decode_chunk_planes_and_merge(
            batch_raw,
            batch_span_start,
            &self.plane_descs[base..base + k_planes],
            cnt,
            self.header.dtype,
            self.header.transform_mode,
            expected_plane_len,
            None,
            None,
            true,
            buf,
        )?;
        let actual_hash = xxh3_64(buf);
        let expected_hash = self.chunk_hashes[chunk_idx];
        if actual_hash != expected_hash {
            return Err(ChronosError::HashMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }
        Ok(())
    }

    fn read_chunk_span(&self, chunk_idx: usize) -> Result<(usize, usize, usize, Vec<u8>, u64)> {
        if chunk_idx >= self.chunk_elem_counts.len() {
            return Err(ChronosError::CorruptBlock(format!(
                "chunk_idx {chunk_idx} >= n_chunks {}",
                self.chunk_elem_counts.len()
            )));
        }
        let cnt = self.chunk_elem_counts[chunk_idx] as usize;
        let elem_size = self.header.dtype.byte_size();
        let chunk_bytes = cnt
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk bytes overflow".to_string()))?;
        let expected_plane_len = if self.header.transform_mode == TransformMode::Identity {
            chunk_bytes
        } else {
            cnt
        };
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let base = chunk_idx * k_planes;
        let first = self.plane_descs[base];
        let last = self.plane_descs[base + k_planes - 1];
        let span_start = first.payload_offset;
        let span_end = last.payload_offset + u64::from(last.compressed_len);
        let span_len = usize::try_from(span_end - span_start)
            .map_err(|_| ChronosError::CorruptBlock("chunk span overflows usize".to_string()))?;
        let file_off = self
            .plane_data_file_offset
            .checked_add(span_start)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk span file offset overflow".to_string()))?;
        let raw_span = read_exact_at(self.file, file_off, span_len)?;
        Ok((cnt, chunk_bytes, expected_plane_len, raw_span, span_start))
    }

    /// Reads and decodes a single `PredMode::None` chunk `chunk_idx` via one contiguous `pread`,
    /// verifying `xxh3_64` against `chunk_hashes[chunk_idx]`.
    pub fn decode_chunk(&self, chunk_idx: usize) -> Result<Vec<u8>> {
        if self.header.pred_mode != PredMode::None {
            return Err(ChronosError::InvalidState(format!(
                "decode_chunk requires PredMode::None, got {:?}",
                self.header.pred_mode
            )));
        }
        let (cnt, chunk_bytes, expected_plane_len, raw_span, span_start) =
            self.read_chunk_span(chunk_idx)?;
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let base = chunk_idx * k_planes;
        let mut out = vec![0u8; chunk_bytes];
        decode_chunk_planes_and_merge(
            &raw_span,
            span_start,
            &self.plane_descs[base..base + k_planes],
            cnt,
            self.header.dtype,
            self.header.transform_mode,
            expected_plane_len,
            None,
            None,
            false,
            &mut out,
        )?;
        let actual_hash = xxh3_64(&out);
        let expected_hash = self.chunk_hashes[chunk_idx];
        if actual_hash != expected_hash {
            return Err(ChronosError::HashMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }
        Ok(out)
    }

    /// Reads a single delta chunk (`SubPrev`/`SubKeyframe`) via one contiguous `pread`, decodes it in place onto `buf`,
    /// and verifies `xxh3_64` against `chunk_hashes[chunk_idx]`.
    pub fn decode_chunk_in_place(&self, chunk_idx: usize, buf: &mut [u8]) -> Result<()> {
        if self.header.pred_mode == PredMode::None {
            return Err(ChronosError::InvalidState(
                "decode_chunk_in_place requires SubPrev or SubKeyframe".to_string(),
            ));
        }
        let (cnt, chunk_bytes, expected_plane_len, raw_span, span_start) =
            self.read_chunk_span(chunk_idx)?;
        if buf.len() != chunk_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decode_chunk_in_place buffer len {} != expected {chunk_bytes}",
                buf.len()
            )));
        }
        let k_planes = self.header.transform_mode.plane_count(self.header.dtype);
        let base = chunk_idx * k_planes;
        decode_chunk_planes_and_merge(
            &raw_span,
            span_start,
            &self.plane_descs[base..base + k_planes],
            cnt,
            self.header.dtype,
            self.header.transform_mode,
            expected_plane_len,
            None,
            None,
            true,
            buf,
        )?;
        let actual_hash = xxh3_64(buf);
        let expected_hash = self.chunk_hashes[chunk_idx];
        if actual_hash != expected_hash {
            return Err(ChronosError::HashMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }
        Ok(())
    }
}

/// Validates an on-disk `CKBK` block's header and payload `CRC32C` without decompressing planes,
/// then patches `(pred_mode, chain_depth, ref_step_id)` and re-signs `header_crc` in place (`optimize_chains`).
#[allow(dead_code)]
pub(crate) fn verify_and_patch_raw_block_header(
    raw_block: &mut [u8],
    new_pred_mode: PredMode,
    new_chain_depth: u8,
    new_ref_step_id: u64,
) -> Result<()> {
    validate_chain_depth(new_pred_mode, new_chain_depth)?;
    let (mut hdr, hdr_len) = BlockHeader::decode(raw_block)?;
    if hdr.derived_rule != DerivedRule::None
        || hdr.transform_mode == TransformMode::DerivedExceptions
    {
        return Err(ChronosError::InvalidState(
            "cannot patch pred_mode/chain_depth on a DERIVED_RNE block".to_string(),
        ));
    }
    if (hdr.pred_mode == PredMode::None) != (new_pred_mode == PredMode::None) {
        return Err(ChronosError::InvalidState(format!(
            "cannot patch raw block across keyframe/delta boundary ({:?} -> {:?})",
            hdr.pred_mode, new_pred_mode
        )));
    }
    if new_pred_mode != PredMode::None && hdr.ref_step_id != new_ref_step_id {
        return Err(ChronosError::InvalidState(format!(
            "cannot patch delta raw block ref_step_id {} -> {new_ref_step_id} without recompression",
            hdr.ref_step_id
        )));
    }
    let payload_len = usize::try_from(hdr.payload_len)
        .map_err(|_| ChronosError::CorruptBlock("payload_len overflows usize".to_string()))?;
    let payload_end = hdr_len
        .checked_add(payload_len)
        .ok_or_else(|| ChronosError::CorruptBlock("payload_end overflow".to_string()))?;
    if payload_end.checked_add(4) != Some(raw_block.len()) {
        return Err(ChronosError::TruncatedInput);
    }
    let expected_pcrc = ByteCursor::new(&raw_block[payload_end..payload_end + 4]).read_u32()?;
    let actual_pcrc = crc32c(&raw_block[hdr_len..payload_end]);
    if expected_pcrc != actual_pcrc {
        return Err(ChronosError::CrcMismatch {
            context: "BlockPayload",
            expected: expected_pcrc,
            actual: actual_pcrc,
        });
    }
    if hdr_len != BLOCK_HEADER_LEN_V2 as usize {
        return Err(ChronosError::CorruptBlock(format!(
            "cannot in-place patch extended BlockHeader len {hdr_len}"
        )));
    }
    hdr.pred_mode = new_pred_mode;
    hdr.chain_depth = new_chain_depth;
    hdr.ref_step_id = if new_pred_mode == PredMode::None {
        0
    } else {
        new_ref_step_id
    };
    let patched = hdr.encode();
    raw_block[..hdr_len].copy_from_slice(&patched);
    Ok(())
}

/// Computes exact `f64` sum of squared element differences `sum((curr[i] - prev[i])^2)` for a chunk (`SU-01`/`SU-06`).
pub(crate) fn chunk_diff_sq_f64(dtype: DType, curr: &[u8], prev: &[u8]) -> Result<f64> {
    if curr.len() != prev.len() {
        return Err(ChronosError::CorruptBlock(
            "chunk_diff_sq_f64 length mismatch".to_string(),
        ));
    }
    let mut sum = 0.0_f64;
    match dtype {
        DType::F32 => {
            for (&c, &p) in curr.as_chunks::<4>().0.iter().zip(prev.as_chunks::<4>().0) {
                let cw = f32::from_bits(u32::from_le_bytes(c)) as f64;
                let pw = f32::from_bits(u32::from_le_bytes(p)) as f64;
                let d = cw - pw;
                sum += d * d;
            }
        }
        DType::BF16 => {
            for (&c, &p) in curr.as_chunks::<2>().0.iter().zip(prev.as_chunks::<2>().0) {
                let cw = bf16_to_f32(u16::from_le_bytes(c)) as f64;
                let pw = bf16_to_f32(u16::from_le_bytes(p)) as f64;
                let d = cw - pw;
                sum += d * d;
            }
        }
        DType::F16 => {
            for (&c, &p) in curr.as_chunks::<2>().0.iter().zip(prev.as_chunks::<2>().0) {
                let cw = f16_to_f32(u16::from_le_bytes(c)) as f64;
                let pw = f16_to_f32(u16::from_le_bytes(p)) as f64;
                let d = cw - pw;
                sum += d * d;
            }
        }
        _ => {
            return Err(ChronosError::CorruptBlock(format!(
                "unsupported float dtype {dtype:?} for chunk_diff_sq_f64"
            )));
        }
    }
    Ok(sum)
}

fn sample_chunk_indices(n_chunks: usize) -> Vec<usize> {
    match n_chunks {
        0 => Vec::new(),
        1 => vec![0],
        _ => vec![0, n_chunks / 2],
    }
}

/// Evaluates up to 2 chunks (<= 1 MiB) to decide if `SUB_PREV` saves at least `min_savings_pct`% vs `NONE` (`US-10`, `US-11`).
pub fn sample_prefers_delta(
    curr: &[u8],
    reference: &[u8],
    dtype: DType,
    zstd_level: i32,
    chunk_elems: u32,
    min_savings_pct: u8,
) -> Result<bool> {
    if curr.len() != reference.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "sample_prefers_delta len mismatch: curr {} != reference {}",
            curr.len(),
            reference.len()
        )));
    }
    if curr.is_empty() {
        return Ok(false);
    }
    let elem_size = dtype.byte_size();
    let ce = if chunk_elems == 0 {
        DEFAULT_CHUNK_ELEMS
    } else {
        chunk_elems
    } as usize;
    let stride = ce.saturating_mul(elem_size).max(elem_size);
    let n_chunks = curr.len().div_ceil(stride);
    let indices = sample_chunk_indices(n_chunks);
    let delta_mode = default_transform_mode(dtype, PredMode::SubPrev);
    let none_mode = default_transform_mode(dtype, PredMode::None);

    let mut delta_bytes = 0usize;
    let mut none_bytes = 0usize;
    for idx in indices {
        let start = idx * stride;
        let end = (start + stride).min(curr.len());
        let c_slice = &curr[start..end];
        let r_slice = &reference[start..end];
        for p in delta_split_planes(c_slice, Some(r_slice), dtype, delta_mode)? {
            delta_bytes += compress_plane_v2(p, delta_mode, Codec::Zstd, zstd_level, None)?.1.len();
        }
        for p in delta_split_planes(c_slice, None, dtype, none_mode)? {
            none_bytes += compress_plane_v2(p, none_mode, Codec::Zstd, zstd_level, None)?.1.len();
        }
    }
    let keep_pct = usize::from(100u8.saturating_sub(min_savings_pct.min(100)));
    Ok(delta_bytes.saturating_mul(100) <= none_bytes.saturating_mul(keep_pct))
}

/// Evaluates up to 2 streamed disk-keyframe chunks to decide if `SUB_KEYFRAME` saves `>= min_savings_pct`% vs `NONE` (`US-09`, `US-10`).
pub fn sample_prefers_disk_keyframe(
    curr: &[u8],
    disk_kf: &ParsedDiskBlock<'_>,
    zstd_level: i32,
    min_savings_pct: u8,
) -> Result<bool> {
    if curr.is_empty() || disk_kf.chunk_elem_counts.is_empty() {
        return Ok(false);
    }
    let elem_size = disk_kf.header.dtype.byte_size();
    let n_chunks = disk_kf.chunk_elem_counts.len();
    let mut chunk_starts = Vec::with_capacity(n_chunks);
    let mut off = 0usize;
    for &c in &disk_kf.chunk_elem_counts {
        chunk_starts.push(off);
        off = off
            .checked_add((c as usize).saturating_mul(elem_size))
            .ok_or_else(|| ChronosError::CorruptBlock("chunk offset overflow".to_string()))?;
    }
    let delta_mode = default_transform_mode(disk_kf.header.dtype, PredMode::SubKeyframe);
    let none_mode = default_transform_mode(disk_kf.header.dtype, PredMode::None);

    let mut delta_bytes = 0usize;
    let mut none_bytes = 0usize;
    for idx in sample_chunk_indices(n_chunks) {
        let start = chunk_starts[idx];
        let cnt = disk_kf.chunk_elem_counts[idx] as usize;
        let end = start + cnt * elem_size;
        let c_slice = curr
            .get(start..end)
            .ok_or_else(|| ChronosError::CorruptBlock("sample keyframe chunk OOB".to_string()))?;
        let kf_chunk = disk_kf.decode_chunk(idx)?;
        for p in delta_split_planes(c_slice, Some(&kf_chunk), disk_kf.header.dtype, delta_mode)? {
            delta_bytes += compress_plane_v2(p, delta_mode, Codec::Zstd, zstd_level, None)?.1.len();
        }
        for p in delta_split_planes(c_slice, None, disk_kf.header.dtype, none_mode)? {
            none_bytes += compress_plane_v2(p, none_mode, Codec::Zstd, zstd_level, None)?.1.len();
        }
    }
    let keep_pct = usize::from(100u8.saturating_sub(min_savings_pct.min(100)));
    Ok(delta_bytes.saturating_mul(100) <= none_bytes.saturating_mul(keep_pct))
}

/// Encodes a `PredMode::SubKeyframe` (`chain_depth = 1`) block by streaming an on-disk keyframe chunk-by-chunk (`US-09`).
///
/// Optionally accumulates exact `f64` squared difference against the streamed keyframe for `TensorSummary.upd_norm` (`SU-06`).
pub fn encode_block_streaming_keyframe(
    raw_bytes: &[u8],
    disk_kf: &ParsedDiskBlock<'_>,
    cfg: &EncodeConfig,
    compute_diff_sq: bool,
) -> Result<(Vec<u8>, Option<f64>)> {
    if cfg.pred_mode != PredMode::SubKeyframe || cfg.chain_depth != 1 {
        return Err(ChronosError::InvalidState(
            "encode_block_streaming_keyframe requires PredMode::SubKeyframe and chain_depth == 1"
                .to_string(),
        ));
    }
    if cfg.dtype != disk_kf.header.dtype {
        return Err(ChronosError::CorruptBlock(format!(
            "streaming keyframe dtype {:?} != {:?}",
            disk_kf.header.dtype, cfg.dtype
        )));
    }
    let elem_size = cfg.dtype.byte_size();
    if !raw_bytes.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(
            "raw_bytes len not divisible by dtype size".to_string(),
        ));
    }
    let n_elems_usize = raw_bytes.len() / elem_size;
    let n_elems = n_elems_usize as u64;
    if n_elems != disk_kf.header.n_elems {
        return Err(ChronosError::CorruptBlock(format!(
            "streaming keyframe n_elems {} != {n_elems}",
            disk_kf.header.n_elems
        )));
    }

    let chunk_elems = disk_kf.header.chunk_elems;
    let mut chunk_spans: Vec<(usize, usize, usize)> =
        Vec::with_capacity(disk_kf.chunk_elem_counts.len());
    let mut byte_pos = 0usize;
    for (idx, &cnt) in disk_kf.chunk_elem_counts.iter().enumerate() {
        let len = (cnt as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("chunk span overflow".to_string()))?;
        chunk_spans.push((idx, byte_pos, byte_pos + len));
        byte_pos += len;
    }
    if byte_pos != raw_bytes.len() {
        return Err(ChronosError::CorruptBlock(
            "streaming keyframe byte total mismatch".to_string(),
        ));
    }

    let encoded_results: Vec<(EncodedChunk, f64)> = chunk_spans
        .par_iter()
        .map(|&(chunk_idx, start, end)| {
            let curr_chunk = &raw_bytes[start..end];
            let elem_cnt = disk_kf.chunk_elem_counts[chunk_idx];
            let kf_chunk = disk_kf.decode_chunk(chunk_idx)?;
            let diff_sq = if compute_diff_sq {
                chunk_diff_sq_f64(cfg.dtype, curr_chunk, &kf_chunk)?
            } else {
                0.0
            };
            let (chunk_hash, planes, chunk_crc, chunk_data_len) = encode_chunk_planes(
                curr_chunk,
                Some(&kf_chunk),
                cfg.dtype,
                cfg.transform_mode,
                cfg.codec,
                cfg.zstd_level,
                None,
            )?;
            Ok((
                EncodedChunk {
                    elem_cnt,
                    chunk_hash,
                    planes,
                    chunk_crc,
                    chunk_data_len,
                },
                diff_sq,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut total_diff_sq = 0.0_f64;
    let mut encoded_chunks = Vec::with_capacity(encoded_results.len());
    for (chunk, diff_sq) in encoded_results {
        if compute_diff_sq {
            total_diff_sq += diff_sq;
        }
        encoded_chunks.push(chunk);
    }

    let out = assemble_standard_block(
        cfg,
        PredMode::SubKeyframe,
        false,
        chunk_elems,
        n_elems,
        encoded_chunks,
    )?;

    Ok((out, compute_diff_sq.then_some(total_diff_sq)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::encode_standard_payload;

    fn re_sign_block(block: &mut [u8]) {
        let hcrc = crc32c(&block[..76]);
        block[76..80].copy_from_slice(&hcrc.to_le_bytes());
        let len = block.len();
        let pcrc = crc32c(&block[80..len - 4]);
        block[len - 4..len].copy_from_slice(&pcrc.to_le_bytes());
    }

    #[test]
    fn derived_rne_zero_exceptions_total_92_bytes() {
        let master_vals = [1.0f32, -2.0, 0.5, 128.25];
        let master_bytes: Vec<u8> = master_vals
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let derived_bytes: Vec<u8> = master_vals
            .iter()
            .flat_map(|v| crate::derived::rne_f32_to_bf16(v.to_bits()).to_le_bytes())
            .collect();

        let cfg = EncodeConfig {
            tensor_id: 1,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Derived,
            dtype: DType::BF16,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::DerivedExceptions,
            derived_rule: DerivedRule::RneBf16,
            codec: Codec::None,
            chain_depth: 0,
            zstd_level: 0,
            chunk_elems: 0,
        };
        let block = encode_block(&derived_bytes, Some(&master_bytes), &cfg, None).unwrap();
        // 80 header + 8 payload + 4 payload_crc = 92 bytes (`BF-04`)
        assert_eq!(block.len(), 92);

        let (hdr, decoded) = decode_block(&block, Some(&master_bytes), None).unwrap();
        assert_eq!(hdr.payload_len, 8);
        assert_eq!(hdr.flags, 0);
        assert_eq!(decoded, derived_bytes);
    }

    #[test]
    fn codec_none_and_all_integer_f64_bool_dtypes_roundtrip() {
        for &dtype in &[
            DType::F64,
            DType::I8,
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::U32,
            DType::I64,
            DType::U64,
            DType::Bool,
        ] {
            let elem_sz = dtype.byte_size();
            let curr: Vec<u8> = (0..(128 * elem_sz))
                .map(|i| if dtype == DType::Bool { (i % 2) as u8 } else { (i * 37 + 5) as u8 })
                .collect();
            let prev: Vec<u8> = (0..(128 * elem_sz))
                .map(|i| if dtype == DType::Bool { ((i + 1) % 2) as u8 } else { (i * 19 + 3) as u8 })
                .collect();

            for &codec in &[Codec::None, Codec::Zstd] {
                for &(pred, r) in &[(PredMode::None, None), (PredMode::SubPrev, Some(prev.as_slice()))] {
                    let mut cfg = EncodeConfig::baseline(0, 1, TensorClass::Buffer, dtype, 3);
                    cfg.codec = codec;
                    cfg.pred_mode = pred;
                    cfg.transform_mode = default_transform_mode(dtype, pred);
                    cfg.chain_depth = u8::from(pred != PredMode::None);

                    let encoded = encode_block(&curr, r, &cfg, None).unwrap();
                    let (_hdr, decoded) = decode_block(&encoded, r, None).unwrap();
                    assert_eq!(decoded, curr, "failed for {dtype:?}, {codec:?}, {pred:?}");
                }
            }
        }
    }

    #[test]
    fn zstd_dictionary_roundtrip_and_flag_validation() {
        let sample_a = [0x3f, 0x80, 0x00, 0x00].repeat(1024);
        let sample_b = [0xbf, 0x80, 0x01, 0x00].repeat(1024);
        let samples: Vec<&[u8]> = (0..16)
            .map(|i| if i % 2 == 0 { &sample_a[..] } else { &sample_b[..] })
            .collect();
        let dict = zstd::dict::from_samples(&samples, 1024).unwrap();

        let cfg = EncodeConfig::baseline(2, 5, TensorClass::Master, DType::F32, 3);
        let enc_with_dict = encode_block(&sample_a, None, &cfg, Some(&dict)).unwrap();
        let (hdr_with_dict, _) = BlockHeader::decode(&enc_with_dict).unwrap();
        assert_eq!(hdr_with_dict.flags, BLOCK_FLAG_HAS_DICT);

        // Missing dict fails with InvalidState
        assert!(matches!(
            decode_block(&enc_with_dict, None, None).unwrap_err(),
            ChronosError::InvalidState(_)
        ));
        // Correct dict succeeds
        let (_hdr, decoded) = decode_block(&enc_with_dict, None, Some(&dict)).unwrap();
        assert_eq!(decoded, sample_a);

        // Block without dict succeeds even if caller passes an extraneous dict (has_dict==0 ignores dict)
        let enc_no_dict = encode_block(&sample_a, None, &cfg, None).unwrap();
        let (_hdr2, decoded2) = decode_block(&enc_no_dict, None, Some(&dict)).unwrap();
        assert_eq!(decoded2, sample_a);

        // Reserved flag bit rejected
        let mut bad_flags = enc_no_dict;
        bad_flags[6..8].copy_from_slice(&0x0002u16.to_le_bytes());
        re_sign_block(&mut bad_flags);
        assert!(matches!(
            decode_block(&bad_flags, None, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Empty dict_bytes rejected on encode & decode (C1)
        assert!(matches!(
            encode_block(&sample_a, None, &cfg, Some(&[])).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
        assert!(matches!(
            decode_block(&enc_with_dict, None, Some(&[])).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn multi_chunk_single_buffer_parallel_decode() {
        let data: Vec<u8> = (0..(130 * 4)).map(|i| (i * 13 + 7) as u8).collect();
        let mut cfg = EncodeConfig::baseline(1, 3, TensorClass::Master, DType::F32, 3);
        cfg.chunk_elems = 32; // forces 5 chunks (4 x 32 + 1 x 2)
        let encoded = encode_block(&data, None, &cfg, None).unwrap();
        let (hdr, decoded) = decode_block(&encoded, None, None).unwrap();
        assert_eq!(hdr.n_chunks, 5);
        assert_eq!(decoded, data);
    }

    #[test]
    fn rejects_zip_bomb_and_upfront_oom_plane_counts() {
        // 1) Upfront OOM: chunk_elem_counts = [u32::MAX] with F64 Identity
        let n_elems = u32::MAX as u64;
        let payload = encode_standard_payload(
            &[u32::MAX],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::Zstd,
                payload_offset: 0,
                compressed_len: 0,
            }],
            &[],
        )
        .unwrap();
        let hdr = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Master,
            dtype: DType::F64,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::Identity,
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: 0,
            zstd_level: 3,
            chunk_elems: DEFAULT_CHUNK_ELEMS,
            n_chunks: 1,
            n_elems,
            payload_len: payload.len() as u64,
            value_hash: xxh3_64(&0u64.to_le_bytes()),
            header_crc: 0,
        };
        let mut crafted = hdr.encode();
        crafted.extend_from_slice(&payload);
        crafted.extend_from_slice(&crc32c(&payload).to_le_bytes());
        assert!(matches!(
            decode_block(&crafted, None, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // 2) Zip bomb with dict=Some: compress 4096 zeros, claim chunk has only 4 bytes
        let big_zeros = vec![0u8; 4096];
        let dict_samples = vec![&big_zeros[..]; 8];
        let dict = zstd::dict::from_samples(&dict_samples, 512).unwrap();
        let mut comp_bomb = Vec::new();
        {
            let mut enc = zstd::stream::Encoder::with_dictionary(&mut comp_bomb, 3, &dict).unwrap();
            std::io::copy(&mut Cursor::new(&big_zeros), &mut enc).unwrap();
            enc.finish().unwrap();
        }
        let chunk_h = xxh3_64(&[0u8; 4]);
        let bomb_payload = encode_standard_payload(
            &[4],
            &[chunk_h],
            &[PlaneDesc {
                codec: PlaneCodec::Zstd,
                payload_offset: 0,
                compressed_len: comp_bomb.len() as u32,
            }],
            &comp_bomb,
        )
        .unwrap();
        let bomb_hdr = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: BLOCK_FLAG_HAS_DICT,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Buffer,
            dtype: DType::U8,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::Identity,
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: 0,
            zstd_level: 3,
            chunk_elems: 64,
            n_chunks: 1,
            n_elems: 4,
            payload_len: bomb_payload.len() as u64,
            value_hash: xxh3_64(&chunk_h.to_le_bytes()),
            header_crc: 0,
        };
        let mut bomb_block = bomb_hdr.encode();
        bomb_block.extend_from_slice(&bomb_payload);
        bomb_block.extend_from_slice(&crc32c(&bomb_payload).to_le_bytes());
        assert!(matches!(
            decode_block(&bomb_block, None, Some(&dict)).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn rejects_derived_rne_and_chain_depth_header_invariants() {
        let master = vec![0u8; 16];
        let derived = vec![0u8; 8];
        let mut cfg = EncodeConfig {
            tensor_id: 0,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Derived,
            dtype: DType::BF16,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::DerivedExceptions,
            derived_rule: DerivedRule::RneBf16,
            codec: Codec::None,
            chain_depth: 0,
            zstd_level: 0,
            chunk_elems: 0,
        };

        // Incompatible dtype with RneBf16 rejected on encode
        let mut bad_cfg = cfg.clone();
        bad_cfg.dtype = DType::F16;
        assert!(encode_block(&derived, Some(&master), &bad_cfg, None).is_err());

        // Non-Derived class with DerivedRule rejected on encode
        bad_cfg.dtype = DType::BF16;
        bad_cfg.tensor_class = TensorClass::Master;
        assert!(encode_block(&derived, Some(&master), &bad_cfg, None).is_err());

        // Valid block mutated on decode to break invariants
        let valid = encode_block(&derived, Some(&master), &cfg, None).unwrap();

        let mut mut_class = valid.clone();
        mut_class[36] = TensorClass::Master as u8;
        re_sign_block(&mut mut_class);
        assert!(matches!(
            decode_block(&mut_class, Some(&master), None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        let mut mut_dtype = valid.clone();
        mut_dtype[37] = DType::F16 as u8;
        re_sign_block(&mut mut_dtype);
        assert!(matches!(
            decode_block(&mut_dtype, Some(&master), None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        let mut mut_codec = valid;
        mut_codec[41] = Codec::Zstd as u8;
        re_sign_block(&mut mut_codec);
        assert!(matches!(
            decode_block(&mut_codec, Some(&master), None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // chain_depth > MAX_CHAIN_DEPTH rejected on encode & decode
        cfg = EncodeConfig::baseline(0, 1, TensorClass::Master, DType::F32, 3);
        cfg.pred_mode = PredMode::SubPrev;
        cfg.transform_mode = TransformMode::BytePlanes;
        cfg.chain_depth = MAX_CHAIN_DEPTH + 1;
        assert!(encode_block(&master, Some(&master), &cfg, None).is_err());

        cfg.chain_depth = 1;
        let mut valid_delta = encode_block(&master, Some(&master), &cfg, None).unwrap();
        valid_delta[42] = MAX_CHAIN_DEPTH + 1;
        re_sign_block(&mut valid_delta);
        assert!(matches!(
            decode_block(&valid_delta, Some(&master), None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn truncation_at_every_byte_offset_never_panics() {
        let data = vec![0x42u8; 256];
        let cfg = EncodeConfig::baseline(0, 0, TensorClass::Master, DType::F32, 3);
        let block = encode_block(&data, None, &cfg, None).unwrap();
        for cut in 0..block.len() {
            let err = decode_block(&block[..cut], None, None).unwrap_err();
            assert!(
                matches!(err, ChronosError::TruncatedInput),
                "unexpected error at cut={cut}: {err:?}"
            );
        }
    }

    #[test]
    fn detects_value_hash_mismatch_even_with_valid_crcs() {
        let data = vec![1u8; 64];
        let cfg = EncodeConfig::baseline(0, 0, TensorClass::Master, DType::F32, 3);
        let mut block = encode_block(&data, None, &cfg, None).unwrap();

        // Tamper with value_hash inside BlockHeader and recompute header_crc
        block[68] ^= 0x01;
        let new_hcrc = crc32c(&block[..76]);
        block[76..80].copy_from_slice(&new_hcrc.to_le_bytes());

        let err = decode_block(&block, None, None).unwrap_err();
        assert!(matches!(err, ChronosError::HashMismatch { .. }));
    }

    #[test]
    fn empty_tensor_roundtrip() {
        let cfg = EncodeConfig::baseline(0, 0, TensorClass::Buffer, DType::F32, 3);
        let block = encode_block(&[], None, &cfg, None).unwrap();
        let (hdr, decoded) = decode_block(&block, None, None).unwrap();
        assert_eq!(hdr.n_elems, 0);
        assert!(decoded.is_empty());
    }

    #[test]
    fn rejects_upfront_oom_block_and_mismatched_none_plane() {
        // 1) Crafted small CKBK block claiming F64 with chunk_elems = u32::MAX under Zstd
        let n_elems = u64::from(u32::MAX);
        let oom_payload = encode_standard_payload(
            &[u32::MAX],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::Zstd,
                payload_offset: 0,
                compressed_len: 0,
            }; 8],
            &[],
        )
        .unwrap();
        let oom_hdr = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Buffer,
            dtype: DType::F64,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::BytePlanes,
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: 0,
            zstd_level: 3,
            chunk_elems: u32::MAX,
            n_chunks: 1,
            n_elems,
            payload_len: oom_payload.len() as u64,
            value_hash: 0,
            header_crc: 0,
        };
        let mut crafted_oom = oom_hdr.encode();
        crafted_oom.extend_from_slice(&oom_payload);
        crafted_oom.extend_from_slice(&crc32c(&oom_payload).to_le_bytes());
        assert!(matches!(
            decode_block(&crafted_oom, None, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // 2) Codec::None with compressed_len != expected_plane_len rejected upfront
        let none_payload = encode_standard_payload(
            &[8],
            &[0],
            &[PlaneDesc {
                codec: PlaneCodec::Raw,
                payload_offset: 0,
                compressed_len: 1,
            }],
            &[0xAA],
        )
        .unwrap();
        let none_hdr = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 0,
            ref_step_id: 0,
            block_version: 1,
            tensor_class: TensorClass::Buffer,
            dtype: DType::U8,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::Identity,
            derived_rule: DerivedRule::None,
            codec: Codec::None,
            chain_depth: 0,
            zstd_level: 0,
            chunk_elems: 64,
            n_chunks: 1,
            n_elems: 8,
            payload_len: none_payload.len() as u64,
            value_hash: 0,
            header_crc: 0,
        };
        let mut crafted_none = none_hdr.encode();
        crafted_none.extend_from_slice(&none_payload);
        crafted_none.extend_from_slice(&crc32c(&none_payload).to_le_bytes());
        assert!(matches!(
            decode_block(&crafted_none, None, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn disk_streaming_keyframe_and_sampling_roundtrip() {
        use std::io::Write;
        let tmp_path = std::env::temp_dir().join(format!(
            "chronosdb_disk_kf_test_{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_path);

        let n_elems = 300usize;
        let kf_vals: Vec<f32> = (0..n_elems).map(|i| (i as f32) * 0.01 - 1.5).collect();
        let cur_vals: Vec<f32> = kf_vals.iter().map(|&v| v + 1e-4).collect();
        let kf_bytes: Vec<u8> = kf_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let cur_bytes: Vec<u8> = cur_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();

        let mut kf_cfg = EncodeConfig::baseline(1, 0, TensorClass::Master, DType::F32, 3);
        kf_cfg.chunk_elems = 64; // 5 chunks
        let kf_block = encode_block(&kf_bytes, None, &kf_cfg, None).unwrap();

        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&[0xAA; 17]).unwrap(); // non-zero file offset
            f.write_all(&kf_block).unwrap();
            f.sync_all().unwrap();
        }

        let f_ro = File::open(&tmp_path).unwrap();
        let disk_kf = ParsedDiskBlock::open(&f_ro, 17, kf_block.len() as u64).unwrap();
        assert_eq!(disk_kf.chunk_elem_counts.len(), 5);

        assert!(sample_prefers_delta(&cur_bytes, &kf_bytes, DType::F32, 3, 64, 10).unwrap());
        assert!(sample_prefers_disk_keyframe(&cur_bytes, &disk_kf, 3, 10).unwrap());

        let mut sub_cfg = EncodeConfig::baseline(1, 1, TensorClass::Master, DType::F32, 3);
        sub_cfg.pred_mode = PredMode::SubKeyframe;
        sub_cfg.ref_step_id = 0;
        sub_cfg.transform_mode = default_transform_mode(DType::F32, PredMode::SubKeyframe);
        sub_cfg.chain_depth = 1;

        let (sub_block, diff_sq) =
            encode_block_streaming_keyframe(&cur_bytes, &disk_kf, &sub_cfg, true).unwrap();
        let expected_diff_sq: f64 = cur_vals
            .iter()
            .zip(kf_vals.iter())
            .map(|(&c, &k)| {
                let d = c as f64 - k as f64;
                d * d
            })
            .sum();
        assert!((diff_sq.unwrap() - expected_diff_sq).abs() < 1e-12);

        let (hdr, decoded) = decode_block(&sub_block, Some(&kf_bytes), None).unwrap();
        assert_eq!(hdr.pred_mode, PredMode::SubKeyframe);
        assert_eq!(hdr.chain_depth, 1);
        assert_eq!(decoded, cur_bytes);

        // High-noise random data rejects delta under 10% savings margin
        let noisy_bytes: Vec<u8> = (0..n_elems * 4)
            .map(|i| ((i * 197 + 31) ^ (i >> 2)) as u8)
            .collect();
        assert!(!sample_prefers_disk_keyframe(&noisy_bytes, &disk_kf, 3, 10).unwrap());

        // TLS zstd rejects zip-bomb without dictionary
        let big = vec![0u8; 4096];
        let comp = compress_zstd_tls(&big, 3).unwrap();
        assert!(matches!(
            decompress_zstd_tls_exact(&comp, 8).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn decode_block_in_place_matches_out_of_place_across_modes() {
        let mut s0 = Vec::with_capacity(64 * 4);
        let mut s1 = Vec::with_capacity(64 * 4);
        let mut s2 = Vec::with_capacity(64 * 4);
        for i in 0..64 {
            let v0 = 1.0f32 + (i as f32) * 0.01;
            let v1 = v0 + 0.0005;
            let v2 = v1 + 0.0005;
            s0.extend_from_slice(&v0.to_bits().to_le_bytes());
            s1.extend_from_slice(&v1.to_bits().to_le_bytes());
            s2.extend_from_slice(&v2.to_bits().to_le_bytes());
        }
        let b0 = encode_block(&s0, None, &EncodeConfig::baseline(1, 0, TensorClass::Master, DType::F32, 3), None).unwrap();
        let mut sub_cfg = EncodeConfig::baseline(1, 1, TensorClass::Master, DType::F32, 3);
        sub_cfg.pred_mode = PredMode::SubPrev;
        sub_cfg.ref_step_id = 0;
        sub_cfg.chain_depth = 1;
        for tm in [TransformMode::Identity, TransformMode::BytePlanes, TransformMode::Rotl1BytePlanes] {
            sub_cfg.transform_mode = tm;
            sub_cfg.step_id = 1;
            let b1 = encode_block(&s1, Some(&s0), &sub_cfg, None).unwrap();
            sub_cfg.step_id = 2;
            sub_cfg.ref_step_id = 1;
            sub_cfg.chain_depth = 2;
            let b2 = encode_block(&s2, Some(&s1), &sub_cfg, None).unwrap();

            let (_, mut buf) = decode_block(&b0, None, None).unwrap();
            let h1 = decode_block_in_place(&b1, &mut buf, None).unwrap();
            assert_eq!(h1.step_id, 1);
            assert_eq!(buf, s1);
            let h2 = decode_block_in_place(&b2, &mut buf, None).unwrap();
            assert_eq!(h2.step_id, 2);
            assert_eq!(buf, s2);
        }
    }

    #[test]
    fn v2_per_plane_codec_dispatch_thresholds_and_zero_copy() {
        // 1) All-zero plane -> ConstByte with 0-byte payload
        let zeros = vec![0u8; 65_536];
        let (c_zero, enc_zero) =
            compress_plane_v2(zeros.clone(), TransformMode::BytePlanes, Codec::Zstd, 3, None)
                .unwrap();
        assert_eq!(c_zero, PlaneCodec::ConstByte);
        assert!(enc_zero.is_empty());
        let dec_zero = decompress_plane_v2(&enc_zero, zeros.len(), c_zero, None).unwrap();
        assert!(matches!(dec_zero, Cow::Borrowed(_)));
        assert_eq!(dec_zero.as_ref(), zeros.as_slice());

        // 2) Constant non-zero byte -> ConstByte with 1-byte payload
        let const_nz = vec![0x7Bu8; 65_536];
        let (c_cnz, enc_cnz) =
            compress_plane_v2(const_nz.clone(), TransformMode::BytePlanes, Codec::Zstd, 3, None).unwrap();
        assert_eq!(c_cnz, PlaneCodec::ConstByte);
        assert_eq!(enc_cnz, vec![0x7B]);
        let dec_cnz = decompress_plane_v2(&enc_cnz, const_nz.len(), c_cnz, None).unwrap();
        assert_eq!(dec_cnz.as_ref(), const_nz.as_slice());

        // 3) 99% zeros (< 100%) -> RleZero
        let mut sparse_99 = vec![0u8; 65_536];
        for i in (0..sparse_99.len()).step_by(100) {
            sparse_99[i] = ((i % 250) + 1) as u8;
        }
        let (c_99, enc_99) =
            compress_plane_v2(sparse_99.clone(), TransformMode::BytePlanes, Codec::Zstd, 3, None).unwrap();
        assert_eq!(c_99, PlaneCodec::RleZero);
        assert!(enc_99.len() < sparse_99.len());
        let dec_99 = decompress_plane_v2(&enc_99, sparse_99.len(), c_99, None).unwrap();
        assert_eq!(dec_99.as_ref(), sparse_99.as_slice());

        // 4) 90% zeros (< 98%) -> Zstd (must NOT pick RleZero)
        let mut sparse_90 = vec![0u8; 65_536];
        for i in (0..sparse_90.len()).step_by(10) {
            sparse_90[i] = ((i % 250) + 1) as u8;
        }
        let (c_90, enc_90) =
            compress_plane_v2(sparse_90.clone(), TransformMode::BytePlanes, Codec::Zstd, 3, None).unwrap();
        assert_eq!(c_90, PlaneCodec::Zstd);
        let dec_90 = decompress_plane_v2(&enc_90, sparse_90.len(), c_90, None).unwrap();
        assert_eq!(dec_90.as_ref(), sparse_90.as_slice());

        // 4b) Skewed exponent plane (< 50% zeros on Rotl1BytePlanes) -> Huffman (Huff0 4X)
        let skewed_exp: Vec<u8> = (0..65_536).map(|i| 120 + ((i * 13) % 6) as u8).collect();
        let (c_huf, enc_huf) = compress_plane_v2(
            skewed_exp.clone(),
            TransformMode::Rotl1BytePlanes,
            Codec::Zstd,
            3,
            None,
        )
        .unwrap();
        assert_eq!(c_huf, PlaneCodec::Huffman);
        assert!(enc_huf.len() < skewed_exp.len() / 2);
        let dec_huf = decompress_plane_v2(&enc_huf, skewed_exp.len(), c_huf, None).unwrap();
        assert_eq!(dec_huf.as_ref(), skewed_exp.as_slice());

        // 5) Incompressible bytes -> Raw (true zero-copy Cow::Borrowed on decode)
        let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
        let mut incomp = Vec::with_capacity(65_536);
        for _ in 0..(65_536 / 8) {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            incomp.extend_from_slice(&rng_state.to_le_bytes());
        }
        let (c_inc, enc_inc) = compress_plane_v2(
            incomp.clone(),
            TransformMode::Rotl1BytePlanes,
            Codec::Zstd,
            3,
            None,
        )
        .unwrap();
        assert_eq!(c_inc, PlaneCodec::Raw);
        assert_eq!(enc_inc.len(), incomp.len());
        let dec_inc = decompress_plane_v2(&enc_inc, incomp.len(), c_inc, None).unwrap();
        assert!(matches!(dec_inc, Cow::Borrowed(_)));
        assert_eq!(dec_inc.as_ref(), incomp.as_slice());

        // 6) Multi-chunk block roundtrip mixing incompressible + sparse + constant planes
        let mut f32_bytes = Vec::with_capacity(130_000 * 4);
        for i in 0..130_000u32 {
            // Small constant-exponent floats with high-entropy mantissa-like bits
            let val = if i < 65_536 {
                0x3f80_0000u32 ^ (i.wrapping_mul(0x9E37_79B9) & 0x007F_FFFF)
            } else {
                0x0000_0000u32
            };
            f32_bytes.extend_from_slice(&val.to_le_bytes());
        }
        let cfg = EncodeConfig::baseline(1, 0, TensorClass::Master, DType::F32, 3);
        let block = encode_block(&f32_bytes, None, &cfg, None).unwrap();
        let (hdr, decoded) = decode_block(&block, None, None).unwrap();
        assert_eq!(hdr.version, WIRE_VERSION_V3);
        assert_eq!(decoded, f32_bytes);
    }

    #[test]
    fn rle_zero_boundaries_and_adversarial_decode() {
        // Test exact run lengths: 1, 255, 256, 65535, 65536, plus non-zero boundaries
        let mut raw = Vec::new();
        raw.push(0xAA);
        raw.extend(std::iter::repeat_n(0u8, 1));
        raw.push(0xBB);
        raw.extend(std::iter::repeat_n(0u8, 255));
        raw.push(0xCC);
        raw.extend(std::iter::repeat_n(0u8, 256));
        raw.push(0xDD);
        raw.extend(std::iter::repeat_n(0u8, 65_535));
        raw.push(0xEE);
        raw.extend(std::iter::repeat_n(0u8, 65_536));
        raw.push(0xFF);

        let enc = rle_zero_encode(&raw);
        let dec = rle_zero_decode(&enc, raw.len()).unwrap();
        assert_eq!(dec, raw);

        // Large expected_raw_len (> DIRECT_DECOMPRESS_ALLOC_CAP) streaming path
        let big_enc = rle_zero_encode(&vec![0u8; DIRECT_DECOMPRESS_ALLOC_CAP + 128]);
        let big_dec = rle_zero_decode(&big_enc, DIRECT_DECOMPRESS_ALLOC_CAP + 128).unwrap();
        assert_eq!(big_dec.len(), DIRECT_DECOMPRESS_ALLOC_CAP + 128);
        assert!(big_dec.iter().all(|&b| b == 0));

        // Adversarial inputs must return Err(CorruptBlock), never panic
        assert!(matches!(rle_zero_decode(&[0x00], 1), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x00, 0x00, 0x01], 1), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x00, 0x00, 0x00, 0x00], 1), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x00, 0x05], 4), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x00, 0x02], 4), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x11, 0x22], 1), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[], 1), Err(ChronosError::CorruptBlock(_))));
        assert!(matches!(rle_zero_decode(&[0x01], 0), Err(ChronosError::CorruptBlock(_))));
    }

    #[test]
    fn v2_fused_crc_precedence_and_partial_chunk_hash_verification() {
        use std::io::Write;
        // Multi-chunk incompressible U8 block -> PlaneCodec::Raw zero-copy
        let mut rng_state = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut raw = Vec::with_capacity(200);
        for _ in 0..200 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            raw.push((rng_state >> 24) as u8);
        }
        let mut cfg = EncodeConfig::baseline(3, 7, TensorClass::Buffer, DType::U8, 3);
        cfg.chunk_elems = 64; // 4 chunks (64, 64, 64, 8)
        let block = encode_block(&raw, None, &cfg, None).unwrap();
        let (hdr, _) = BlockHeader::decode(&block).unwrap();
        assert_eq!(hdr.n_chunks, 4);

        // 1) Flip 1 bit at every region inside payload (ChunkDir, ChunkHashes, PlaneDescs, PlaneData)
        // -> must fail with CrcMismatch (BF-07 priority)
        let dir_start = BLOCK_HEADER_LEN_V2 as usize;
        let chunk_hashes_off = dir_start + 4 * 4;
        let plane_descs_off = chunk_hashes_off + 4 * 8;
        let plane_data_off = plane_descs_off + 4 * 4;
        for &off in &[dir_start, chunk_hashes_off, plane_descs_off, plane_data_off, block.len() - 6] {
            let mut bad = block.clone();
            bad[off] ^= 0x01;
            assert!(
                matches!(
                    decode_block(&bad, None, None).unwrap_err(),
                    ChronosError::CrcMismatch { context: "BlockPayload", .. }
                ),
                "expected CrcMismatch at offset {off}"
            );
        }

        // 2) Flip 1 bit in ChunkHashes[1] AND re-sign payload_crc -> root value_hash mismatch!
        let mut bad_ch = block.clone();
        bad_ch[chunk_hashes_off + 8] ^= 0x01;
        re_sign_block(&mut bad_ch);
        assert!(matches!(
            decode_block(&bad_ch, None, None).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));

        // 3) Flip 1 bit in Raw PlaneData of chunk 1 AND update ChunkHashes[1] AND re-sign root -> wait:
        // If we only flip PlaneData and re-sign payload_crc, decode_block catches ChunkHashes[1] HashMismatch.
        let mut bad_raw = block.clone();
        bad_raw[plane_data_off + 64] ^= 0x01;
        re_sign_block(&mut bad_raw);
        assert!(matches!(
            decode_block(&bad_raw, None, None).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));

        // 4) ParsedDiskBlock catches bit-flip in Raw zero-copy plane on partial read (chunk 1)
        let tmp_path = std::env::temp_dir().join(format!(
            "chronosdb_v2_partial_hash_{}.bin",
            std::process::id()
        ));
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&bad_raw).unwrap();
            f.sync_all().unwrap();
        }
        let f_ro = File::open(&tmp_path).unwrap();
        let disk = ParsedDiskBlock::open(&f_ro, 0, bad_raw.len() as u64).unwrap();
        // Chunk 0 is uncorrupted -> succeeds
        assert_eq!(disk.decode_chunk(0).unwrap(), raw[..64]);
        // Chunk 1 has 1-bit flip in Raw plane -> HashMismatch immediately!
        assert!(matches!(
            disk.decode_chunk(1).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));

        // 5) ParsedDiskBlock::open_any catches bit-flip in ChunkHashes directory
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&bad_ch).unwrap();
            f.sync_all().unwrap();
        }
        let f_ro2 = File::open(&tmp_path).unwrap();
        assert!(matches!(
            ParsedDiskBlock::open_any(&f_ro2, 0, bad_ch.len() as u64).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn crc32c_combine_fast_matches_reference_across_edge_lengths() {
        let a = b"chronosdb-prefix-bytes-for-crc32c-combine-verification";
        for &len2 in &[
            0usize, 1, 2, 3, 7, 8, 63, 64, 255, 256, 4096, 65_535, 65_536, 1_000_000,
            u32::MAX as usize,
        ] {
            let c1 = 0x1234_5678u32;
            let c2 = 0x9ABC_DEF0u32;
            assert_eq!(
                crc32c_combine_fast(c1, c2, len2),
                crc32c_combine(c1, c2, len2),
                "mismatch at len2={len2}"
            );
        }
        let b: Vec<u8> = (0..131_077).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
        let mut ab = a.to_vec();
        ab.extend_from_slice(&b);
        assert_eq!(
            crc32c_combine_fast(crc32c(a), crc32c(&b), b.len()),
            crc32c(&ab)
        );
    }

    #[test]
    fn v3_huffman_float_planes_batch_span_decode_and_header_patch() {
        // Construct realistic neural-weight F32 & BF16 payloads across 3 chunks (196,608 elems):
        // exponents concentrated around ~2^-6..2^-1 with pseudo-random mantissa bits.
        let n_elems = 65_536 * 3;
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut f32_bytes = Vec::with_capacity(n_elems * 4);
        let mut bf16_bytes = Vec::with_capacity(n_elems * 2);
        for i in 0..n_elems {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let sign = ((s >> 63) as u32) << 31;
            let exp = (121u32 + ((i * 13 + ((s >> 40) as usize)) % 6) as u32) << 23;
            let mant = ((s >> 17) as u32) & 0x007F_FFFF;
            let bits = sign | exp | mant;
            f32_bytes.extend_from_slice(&bits.to_le_bytes());
            bf16_bytes.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
        }

        for (dt, raw) in [(DType::F32, &f32_bytes), (DType::BF16, &bf16_bytes)] {
            let cfg = EncodeConfig::baseline(7, 10, TensorClass::Master, dt, 3);
            let block = encode_block(raw, None, &cfg, None).unwrap();

            let tmp_path = std::env::temp_dir().join(format!(
                "chronosdb_v3_huf_batch_{}_{:?}.bin",
                std::process::id(),
                dt
            ));
            std::fs::write(&tmp_path, &block).unwrap();
            let f_ro = File::open(&tmp_path).unwrap();
            let parsed = ParsedDiskBlock::open_any(&f_ro, 0, block.len() as u64).unwrap();
            assert_eq!(parsed.header.version, WIRE_VERSION_V3);
            // Exponent plane must pick PlaneCodec::Huffman, mantissa planes PlaneCodec::Raw.
            assert!(
                parsed.plane_descs.iter().any(|d| d.codec == PlaneCodec::Huffman),
                "expected PlaneCodec::Huffman on {dt:?} exponent plane, got {:?}",
                parsed.plane_descs
            );
            assert!(
                parsed.plane_descs.iter().any(|d| d.codec == PlaneCodec::Raw),
                "expected PlaneCodec::Raw bail-out on {dt:?} mantissa plane"
            );

            // Contiguous multi-chunk batch span read (`1` pread for chunks `0..3`)
            let (span, base_off) = parsed.read_chunk_batch_span(0, 3).unwrap();
            let mut reassembled = Vec::with_capacity(raw.len());
            for c_idx in 0..3 {
                let c_out = parsed
                    .decode_chunk_from_batch_span(c_idx, &span, base_off)
                    .unwrap();
                reassembled.extend_from_slice(&c_out);
            }
            assert_eq!(&reassembled, raw);

            let (_, full_dec) = decode_block(&block, None, None).unwrap();
            assert_eq!(&full_dec, raw);
            let _ = std::fs::remove_file(&tmp_path);
        }

        // Also test verify_and_patch_raw_block_header + decode_chunk_in_place_from_batch_span on a SubPrev delta block:
        let mut prev_f32 = f32_bytes.clone();
        prev_f32[0] ^= 0x01;
        let mut sub_cfg = EncodeConfig::baseline(7, 11, TensorClass::Master, DType::F32, 3);
        sub_cfg.pred_mode = PredMode::SubPrev;
        sub_cfg.ref_step_id = 10;
        sub_cfg.transform_mode = TransformMode::BytePlanes;
        sub_cfg.chain_depth = 1;
        let mut sub_block = encode_block(&f32_bytes, Some(&prev_f32), &sub_cfg, None).unwrap();
        verify_and_patch_raw_block_header(&mut sub_block, PredMode::SubKeyframe, 4, 10).unwrap();
        let (patched_hdr, patched_dec) = decode_block(&sub_block, Some(&prev_f32), None).unwrap();
        assert_eq!(patched_hdr.pred_mode, PredMode::SubKeyframe);
        assert_eq!(patched_hdr.chain_depth, 4);
        assert_eq!(patched_hdr.ref_step_id, 10);
        assert_eq!(patched_dec, f32_bytes);

        let sub_path = std::env::temp_dir().join(format!(
            "chronosdb_v3_huf_sub_batch_{}.bin",
            std::process::id()
        ));
        std::fs::write(&sub_path, &sub_block).unwrap();
        let f_sub = File::open(&sub_path).unwrap();
        let parsed_sub = ParsedDiskBlock::open_any(&f_sub, 0, sub_block.len() as u64).unwrap();
        let (sub_span, sub_base) = parsed_sub.read_chunk_batch_span(0, 3).unwrap();
        let mut in_place_buf = prev_f32.clone();
        for c_idx in 0..3 {
            let start = c_idx * 65_536 * 4;
            let end = start + 65_536 * 4;
            parsed_sub
                .decode_chunk_in_place_from_batch_span(
                    c_idx,
                    &sub_span,
                    sub_base,
                    &mut in_place_buf[start..end],
                )
                .unwrap();
        }
        assert_eq!(in_place_buf, f32_bytes);
        // Out-of-span chunk_idx must return CorruptBlock cleanly without underflow panic (`M2`):
        let (span_tail, base_tail) = parsed_sub.read_chunk_batch_span(1, 3).unwrap();
        let mut dummy_buf = vec![0u8; 65_536 * 4];
        assert!(parsed_sub
            .decode_chunk_in_place_from_batch_span(0, &span_tail, base_tail, &mut dummy_buf)
            .is_err());
        // Invalid ref_step_id or keyframe/delta transition in verify_and_patch_raw_block_header must error (`M3`):
        assert!(verify_and_patch_raw_block_header(&mut sub_block, PredMode::SubKeyframe, 2, 99).is_err());
        assert!(verify_and_patch_raw_block_header(&mut sub_block, PredMode::None, 0, 0).is_err());
        let _ = std::fs::remove_file(&sub_path);

        // Corrupting 1 payload byte before patching must fail CRC verification:
        let bad_idx = sub_block.len() - 10;
        sub_block[bad_idx] ^= 0x40;
        assert!(matches!(
            verify_and_patch_raw_block_header(&mut sub_block, PredMode::SubKeyframe, 2, 10),
            Err(ChronosError::CrcMismatch { .. })
        ));
    }
}
