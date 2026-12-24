//! Fast 4-stream SIMD/BMI2 canonical Huffman (`Huff0`) plane codec (`arXiv:2411.05239`).
//!
//! Binds the `HUF_*` C symbols already compiled inside `libzstd` (`zstd-sys`) with
//! thread-local aligned workspaces so per-plane encoding/decoding performs zero
//! scratch-table heap allocations across `rayon` worker threads.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;

use crate::block::MAX_BLOCK_RAW_BYTES;
use crate::error::{ChronosError, Result};
use crate::wire::{ByteCursor, STREAM_PREALLOC_CAP};

// Ensure `libzstd_sys` is always linked whenever `chronosdb_core` is linked.
const _: fn() = || {
    let _ = zstd::zstd_safe::version_number();
};

/// Maximum uncompressed input block size accepted by a single `Huff0` frame (`128 KiB`).
pub const HUF_BLOCKSIZE_MAX: usize = 128 * 1024;
/// Default `Huff0` table log (`11`, matching `HUF_TABLELOG_DEFAULT` in `libzstd`).
const HUF_TABLELOG_DEFAULT: c_uint = 11;
/// Maximum `Huff0` table log (`12`, matching `HUF_TABLELOG_MAX` in `libzstd`).
const HUF_TABLELOG_MAX: u32 = 12;
/// Maximum byte symbol value (`255`).
const HUF_SYMBOLVALUE_MAX: c_uint = 255;

/// Minimum input size for 4-stream (`4X`) Huffman; smaller slices use single-stream (`1X`).
const HUF_4X_MIN_SRC_BYTES: usize = 256;
/// Direct allocation cap (`4 MiB`) before multi-block streaming incremental growth.
const DIRECT_HUFFMAN_ALLOC_CAP: usize = 4 * 1024 * 1024;

/// `HUF_flags_bmi2` (`1 << 0` in `huf.h`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const HUF_FLAG_BMI2: c_int = 1 << 0;
/// `HUF_flags_suspectUncompressible` (`1 << 3` in `huf.h`).
const HUF_FLAG_SUSPECT_UNCOMPRESSIBLE: c_int = 1 << 3;

/// Wire framing tags for `PlaneCodec::Huffman` payloads.
const FRAME_SINGLE_1X: u8 = 0x01;
const FRAME_SINGLE_4X: u8 = 0x04;
const FRAME_MULTI: u8 = 0x80;

/// Sub-block mode tags inside `FRAME_MULTI`.
const SUB_RAW: u8 = 0;
const SUB_1X: u8 = 1;
const SUB_RLE: u8 = 2;
const SUB_4X: u8 = 4;

/// Workspace sizes (over-provisioned and 8-byte aligned above `HUF_WORKSPACE_SIZE = 8704 B`
/// and `HUF_DECOMPRESS_WORKSPACE_SIZE = 2560 B`).
const COMP_WKSP_U64S: usize = 2048; // 16 KiB
const DECOMP_WKSP_U64S: usize = 1024; // 8 KiB
const DTABLE_U32S: usize = 8193; // > 1 + (1 << HUF_TABLELOG_MAX)

extern "C" {
    fn HUF_compressBound(size: usize) -> usize;
    fn HUF_isError(code: usize) -> c_uint;
    fn HUF_getErrorName(code: usize) -> *const c_char;

    fn HUF_compress4X_repeat(
        dst: *mut c_void,
        dst_size: usize,
        src: *const c_void,
        src_size: usize,
        max_symbol_value: c_uint,
        table_log: c_uint,
        work_space: *mut c_void,
        wksp_size: usize,
        huf_table: *mut usize,
        repeat: *mut c_int,
        flags: c_int,
    ) -> usize;

    fn HUF_compress1X_repeat(
        dst: *mut c_void,
        dst_size: usize,
        src: *const c_void,
        src_size: usize,
        max_symbol_value: c_uint,
        table_log: c_uint,
        work_space: *mut c_void,
        wksp_size: usize,
        huf_table: *mut usize,
        repeat: *mut c_int,
        flags: c_int,
    ) -> usize;

    fn HUF_decompress4X_hufOnly_wksp(
        dctx: *mut u32,
        dst: *mut c_void,
        dst_size: usize,
        c_src: *const c_void,
        c_src_size: usize,
        work_space: *mut c_void,
        wksp_size: usize,
        flags: c_int,
    ) -> usize;

    fn HUF_decompress1X_DCtx_wksp(
        dctx: *mut u32,
        dst: *mut c_void,
        dst_size: usize,
        c_src: *const c_void,
        c_src_size: usize,
        work_space: *mut c_void,
        wksp_size: usize,
        flags: c_int,
    ) -> usize;
}

struct HuffCompTls {
    wksp: Vec<u64>,
    scratch: Vec<u8>,
}

impl HuffCompTls {
    fn new() -> Self {
        Self {
            wksp: vec![0u64; COMP_WKSP_U64S],
            scratch: Vec::new(),
        }
    }
}

struct HuffDecompTls {
    dctx: Vec<u32>,
    wksp: Vec<u64>,
}

impl HuffDecompTls {
    fn new() -> Self {
        Self {
            dctx: vec![0u32; DTABLE_U32S],
            wksp: vec![0u64; DECOMP_WKSP_U64S],
        }
    }
}

thread_local! {
    static TLS_HUF_COMP: RefCell<HuffCompTls> = RefCell::new(HuffCompTls::new());
    static TLS_HUF_DECOMP: RefCell<HuffDecompTls> = RefCell::new(HuffDecompTls::new());
}

#[inline]
fn runtime_bmi2_flag() -> c_int {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            return HUF_FLAG_BMI2;
        }
    }
    0
}

fn huf_error_message(code: usize) -> String {
    // SAFETY: `HUF_getErrorName` returns a static NUL-terminated ASCII string in `libzstd`.
    unsafe {
        let ptr = HUF_getErrorName(code);
        if ptr.is_null() {
            format!("Huff0 error code {code}")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

enum SubEncResult {
    Incompressible,
    Rle(u8),
    Compressed1X(usize),
    Compressed4X(usize),
}

fn encode_subblock_into_scratch(
    src: &[u8],
    tls: &mut HuffCompTls,
    flags: c_int,
) -> Result<SubEncResult> {
    debug_assert!(!src.is_empty() && src.len() <= HUF_BLOCKSIZE_MAX);
    if src.len() < 4 {
        return Ok(SubEncResult::Incompressible);
    }

    // SAFETY: `HUF_compressBound` is a pure arithmetic function on `src.len() <= 128 KiB`.
    let bound = unsafe { HUF_compressBound(src.len()) }.saturating_add(16);
    if tls.scratch.len() < bound {
        tls.scratch.resize(bound, 0);
    }
    let wksp_bytes = tls.wksp.len() * std::mem::size_of::<u64>();

    if src.len() >= HUF_4X_MIN_SRC_BYTES {
        // SAFETY: `tls.scratch` has length >= `bound`, `src` is valid for `src.len()`,
        // `tls.wksp` is 8-byte aligned and >= `HUF_WORKSPACE_SIZE`, and `huf_table`/`repeat`
        // are null (explicitly supported by `HUF_compress_internal`).
        let rc = unsafe {
            HUF_compress4X_repeat(
                tls.scratch.as_mut_ptr().cast::<c_void>(),
                bound,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                HUF_SYMBOLVALUE_MAX,
                HUF_TABLELOG_DEFAULT,
                tls.wksp.as_mut_ptr().cast::<c_void>(),
                wksp_bytes,
                ptr::null_mut(),
                ptr::null_mut(),
                flags,
            )
        };
        // SAFETY: `HUF_isError` is a pure predicate over `size_t`.
        if unsafe { HUF_isError(rc) } != 0 {
            return Err(ChronosError::CodecError(format!(
                "HUF_compress4X_repeat failed: {}",
                huf_error_message(rc)
            )));
        }
        match rc {
            0 => return Ok(SubEncResult::Incompressible),
            1 => return Ok(SubEncResult::Rle(tls.scratch[0])),
            n => return Ok(SubEncResult::Compressed4X(n)),
        }
    }

    // Small block (`4..256 B`): use single-stream `1X`.
    // SAFETY: Same buffer and workspace invariants as `HUF_compress4X_repeat`.
    let rc = unsafe {
        HUF_compress1X_repeat(
            tls.scratch.as_mut_ptr().cast::<c_void>(),
            bound,
            src.as_ptr().cast::<c_void>(),
            src.len(),
            HUF_SYMBOLVALUE_MAX,
            HUF_TABLELOG_DEFAULT,
            tls.wksp.as_mut_ptr().cast::<c_void>(),
            wksp_bytes,
            ptr::null_mut(),
            ptr::null_mut(),
            flags,
        )
    };
    if unsafe { HUF_isError(rc) } != 0 {
        return Err(ChronosError::CodecError(format!(
            "HUF_compress1X_repeat failed: {}",
            huf_error_message(rc)
        )));
    }
    match rc {
        0 => Ok(SubEncResult::Incompressible),
        1 => Ok(SubEncResult::Rle(tls.scratch[0])),
        n => Ok(SubEncResult::Compressed1X(n)),
    }
}

/// Compresses `raw` using `Huff0` (`4X` SIMD/BMI2 for `>= 256 B`, `1X` for `< 256 B`),
/// returning `Ok(Some(framed_bytes))` iff compressed output shrinks `raw` by at least `2%`
/// (`framed.len() * 100 < raw.len() * 98`), or `Ok(None)` when incompressible (or when a
/// single-frame `<= 128 KiB` input collapses to a constant byte, which callers handle via
/// `PlaneCodec::ConstByte`).
pub fn compress_huffman(raw: &[u8]) -> Result<Option<Vec<u8>>> {
    if raw.len() < 8 {
        return Ok(None);
    }
    let flags = runtime_bmi2_flag() | HUF_FLAG_SUSPECT_UNCOMPRESSIBLE;

    TLS_HUF_COMP.with(|cell| {
        let mut tls = cell.borrow_mut();
        if raw.len() <= HUF_BLOCKSIZE_MAX {
            let res = encode_subblock_into_scratch(raw, &mut tls, flags)?;
            let (tag, n) = match res {
                SubEncResult::Incompressible | SubEncResult::Rle(_) => return Ok(None),
                SubEncResult::Compressed1X(n) => (FRAME_SINGLE_1X, n),
                SubEncResult::Compressed4X(n) => (FRAME_SINGLE_4X, n),
            };
            let total_len = 1 + n;
            if total_len.saturating_mul(100) >= raw.len().saturating_mul(98) {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(total_len);
            out.push(tag);
            out.extend_from_slice(&tls.scratch[..n]);
            return Ok(Some(out));
        }

        // Multi-subblock framing for oversized planes (`> 128 KiB`).
        let mut out = Vec::with_capacity(raw.len() / 2);
        out.push(FRAME_MULTI);
        for sub in raw.chunks(HUF_BLOCKSIZE_MAX) {
            match encode_subblock_into_scratch(sub, &mut tls, flags)? {
                SubEncResult::Incompressible => {
                    let c_len = u32::try_from(sub.len()).map_err(|_| {
                        ChronosError::CorruptBlock("sub-block len overflows u32".to_string())
                    })?;
                    out.push(SUB_RAW);
                    out.extend_from_slice(&c_len.to_le_bytes());
                    out.extend_from_slice(sub);
                }
                SubEncResult::Rle(b) => {
                    out.push(SUB_RLE);
                    out.extend_from_slice(&1u32.to_le_bytes());
                    out.push(b);
                }
                SubEncResult::Compressed1X(n) => {
                    if n + 5 >= sub.len() {
                        let c_len = sub.len() as u32;
                        out.push(SUB_RAW);
                        out.extend_from_slice(&c_len.to_le_bytes());
                        out.extend_from_slice(sub);
                    } else {
                        out.push(SUB_1X);
                        out.extend_from_slice(&(n as u32).to_le_bytes());
                        out.extend_from_slice(&tls.scratch[..n]);
                    }
                }
                SubEncResult::Compressed4X(n) => {
                    if n + 5 >= sub.len() {
                        let c_len = sub.len() as u32;
                        out.push(SUB_RAW);
                        out.extend_from_slice(&c_len.to_le_bytes());
                        out.extend_from_slice(sub);
                    } else {
                        out.push(SUB_4X);
                        out.extend_from_slice(&(n as u32).to_le_bytes());
                        out.extend_from_slice(&tls.scratch[..n]);
                    }
                }
            }
            if out.len().saturating_mul(100) >= raw.len().saturating_mul(98) {
                return Ok(None);
            }
        }
        if out.len().saturating_mul(100) >= raw.len().saturating_mul(98) {
            Ok(None)
        } else {
            Ok(Some(out))
        }
    })
}

fn decode_huf_stream(
    is_4x: bool,
    c_src: &[u8],
    dst: &mut [u8],
    tls: &mut HuffDecompTls,
    flags: c_int,
) -> Result<()> {
    if c_src.is_empty()
        || dst.is_empty()
        || dst.len() > HUF_BLOCKSIZE_MAX
        || (is_4x && dst.len() < 6)
    {
        return Err(ChronosError::CorruptBlock(format!(
            "invalid Huff0 sub-block sizes: is_4x={is_4x} c_src={} dst={}",
            c_src.len(),
            dst.len()
        )));
    }
    // Initialize `DTableDesc` header (`maxTableLog = 12`).
    tls.dctx[0] = HUF_TABLELOG_MAX * 0x0100_0001;
    let wksp_bytes = tls.wksp.len() * std::mem::size_of::<u64>();

    let rc = if is_4x {
        // SAFETY: `tls.dctx` holds `8193` u32s (`> 1 + (1 << 12)`), `dst` and `c_src` are valid
        // non-empty slices with `dst.len() <= 128 KiB`, and `tls.wksp` is 8-byte aligned `8 KiB`.
        unsafe {
            HUF_decompress4X_hufOnly_wksp(
                tls.dctx.as_mut_ptr(),
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                c_src.as_ptr().cast::<c_void>(),
                c_src.len(),
                tls.wksp.as_mut_ptr().cast::<c_void>(),
                wksp_bytes,
                flags,
            )
        }
    } else {
        // SAFETY: Same buffer and workspace bounds as `HUF_decompress4X_hufOnly_wksp`.
        unsafe {
            HUF_decompress1X_DCtx_wksp(
                tls.dctx.as_mut_ptr(),
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                c_src.as_ptr().cast::<c_void>(),
                c_src.len(),
                tls.wksp.as_mut_ptr().cast::<c_void>(),
                wksp_bytes,
                flags,
            )
        }
    };

    if unsafe { HUF_isError(rc) } != 0 {
        return Err(ChronosError::CodecError(format!(
            "Huff0 decompression failed: {}",
            huf_error_message(rc)
        )));
    }
    if rc != dst.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "Huff0 decoded length {rc} != expected {}",
            dst.len()
        )));
    }
    Ok(())
}

/// Decompresses a `PlaneCodec::Huffman` payload into an exact `expected_raw_len`-byte buffer.
pub fn decompress_huffman_exact(comp: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    if expected_raw_len == 0 {
        return Err(ChronosError::CorruptBlock(
            "PlaneCodec::Huffman cannot decode 0-byte plane".to_string(),
        ));
    }
    if expected_raw_len > MAX_BLOCK_RAW_BYTES {
        return Err(ChronosError::CorruptBlock(format!(
            "PlaneCodec::Huffman expected_raw_len {expected_raw_len} exceeds max {MAX_BLOCK_RAW_BYTES}"
        )));
    }
    if comp.len() < 2 {
        return Err(ChronosError::TruncatedInput);
    }

    let flags = runtime_bmi2_flag();
    let tag = comp[0];

    TLS_HUF_DECOMP.with(|cell| {
        let mut tls = cell.borrow_mut();
        match tag {
            FRAME_SINGLE_1X | FRAME_SINGLE_4X => {
                if expected_raw_len > HUF_BLOCKSIZE_MAX {
                    return Err(ChronosError::CorruptBlock(format!(
                        "single-frame Huffman tag 0x{tag:02x} invalid for expected_raw_len {expected_raw_len} > {HUF_BLOCKSIZE_MAX}"
                    )));
                }
                let mut out = vec![0u8; expected_raw_len];
                decode_huf_stream(
                    tag == FRAME_SINGLE_4X,
                    &comp[1..],
                    &mut out,
                    &mut tls,
                    flags,
                )?;
                Ok(out)
            }
            FRAME_MULTI => {
                let mut cur = ByteCursor::new(&comp[1..]);
                let prealloc = if expected_raw_len <= DIRECT_HUFFMAN_ALLOC_CAP {
                    expected_raw_len
                } else {
                    expected_raw_len.min(STREAM_PREALLOC_CAP)
                };
                let mut out = Vec::with_capacity(prealloc);
                let mut remaining = expected_raw_len;

                while remaining > 0 {
                    let sub_raw_len = remaining.min(HUF_BLOCKSIZE_MAX);
                    let mode = cur.read_u8()?;
                    let c_len = usize::try_from(cur.read_u32()?).map_err(|_| {
                        ChronosError::CorruptBlock("Huffman sub-block c_len overflow".to_string())
                    })?;
                    let c_slice = cur.read_slice(c_len)?;

                    match mode {
                        SUB_RAW => {
                            if c_len != sub_raw_len {
                                return Err(ChronosError::CorruptBlock(format!(
                                    "Huffman SUB_RAW len {c_len} != expected {sub_raw_len}"
                                )));
                            }
                            out.extend_from_slice(c_slice);
                        }
                        SUB_RLE => {
                            if c_len != 1 {
                                return Err(ChronosError::CorruptBlock(format!(
                                    "Huffman SUB_RLE len {c_len} != 1"
                                )));
                            }
                            out.resize(out.len() + sub_raw_len, c_slice[0]);
                        }
                        SUB_1X | SUB_4X => {
                            let start = out.len();
                            out.resize(start + sub_raw_len, 0);
                            decode_huf_stream(
                                mode == SUB_4X,
                                c_slice,
                                &mut out[start..start + sub_raw_len],
                                &mut tls,
                                flags,
                            )?;
                        }
                        other => {
                            return Err(ChronosError::InvalidEnum {
                                field: "HuffmanSubMode",
                                value: other,
                            });
                        }
                    }
                    remaining -= sub_raw_len;
                }
                cur.ensure_eof("PlaneCodec::Huffman multi-frame")?;
                Ok(out)
            }
            other => Err(ChronosError::InvalidEnum {
                field: "HuffmanFrameTag",
                value: other,
            }),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_skewed_exponent_plane_4x_and_1x() {
        // Simulate skewed BF16/FP32 exponent plane (heavily concentrated around 120..127).
        for &len in &[64usize, 255, 256, 1024, 65_536, 300_000] {
            let src: Vec<u8> = (0..len)
                .map(|i| 120 + ((i * 17 + (i >> 3)) % 7) as u8)
                .collect();
            let comp = compress_huffman(&src)
                .expect("compress ok")
                .expect("skewed plane must compress");
            if len >= 255 {
                assert!(comp.len() < src.len() / 2, "len={len} comp={}", comp.len());
            } else {
                assert!(comp.len() < src.len(), "len={len} comp={}", comp.len());
            }
            let dec = decompress_huffman_exact(&comp, len).expect("decompress ok");
            assert_eq!(dec, src);
        }
    }

    #[test]
    fn incompressible_uniform_noise_returns_none() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let noisy: Vec<u8> = (0..65_536)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (s >> 56) as u8
            })
            .collect();
        assert!(compress_huffman(&noisy).unwrap().is_none());
    }

    #[test]
    fn corrupted_huffman_payload_is_rejected() {
        let src: Vec<u8> = (0..4096).map(|i| 124 + (i % 4) as u8).collect();
        let mut comp = compress_huffman(&src).unwrap().unwrap();
        // Truncated or bit-flipped header/stream must error cleanly without panicking.
        assert!(decompress_huffman_exact(&comp[..1], src.len()).is_err());
        // Crafted 4X frame targeting dst.len() < 6 must be rejected before FFI (`M1`).
        for small_dst in 1..6 {
            assert!(decompress_huffman_exact(&comp, small_dst).is_err());
        }
        comp[0] = 0xFF;
        assert!(decompress_huffman_exact(&comp, src.len()).is_err());
    }
}
