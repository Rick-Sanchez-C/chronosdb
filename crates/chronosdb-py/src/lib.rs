use std::io::{Cursor, Read};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use chronosdb_core::planes::{merge_planes, split_planes};
use chronosdb_core::{ByteCursor, ChronosError as CoreError, TransformMode};

pub mod buffers;
pub mod staging;
pub mod store;

use buffers::{extract_raw_bytes, parse_dtype};
use store::PySeriesStore;

// Typed exception hierarchy mapping every ChronosError variant (`PB-04`).
pyo3::create_exception!(_core, ChronosError, pyo3::exceptions::PyException, "Base exception for ChronosDB operations.");
pyo3::create_exception!(_core, ChronosCorruptionError, ChronosError, "Raised on CRC32C, xxh3_64 value hash, truncation, or structural corruption errors.");
pyo3::create_exception!(_core, ChronosFormatError, ChronosError, "Raised on invalid magic bytes, unsupported versions, invalid enums, or codec errors.");
pyo3::create_exception!(_core, ChronosStateError, ChronosError, "Raised on invalid store state, missing steps/tensors, or invalid parameters.");
pyo3::create_exception!(_core, ChronosIoError, ChronosError, "Raised on underlying filesystem I/O failures.");
pyo3::create_exception!(_core, ChronosConfigWarning, pyo3::exceptions::PyUserWarning, "Warning emitted when cache or view configuration mismatches the model or host RAM.");

const DEFAULT_MAX_ZSTD_DECOMPRESS_BYTES: usize = 512 * 1024 * 1024;
const STREAM_PREALLOC_CAP: usize = 4 * 1024 * 1024;

pub(crate) fn map_chronos_err(err: CoreError) -> PyErr {
    let msg = err.to_string();
    match err {
        CoreError::CrcMismatch { .. }
        | CoreError::HashMismatch { .. }
        | CoreError::CorruptBlock(_)
        | CoreError::TruncatedInput => ChronosCorruptionError::new_err(msg),
        CoreError::InvalidMagic
        | CoreError::UnsupportedVersion(_)
        | CoreError::InvalidEnum { .. }
        | CoreError::CodecError(_) => ChronosFormatError::new_err(msg),
        CoreError::InvalidState(_) | CoreError::SchemaMismatch(_) => {
            ChronosStateError::new_err(msg)
        }
        CoreError::Io(_) => ChronosIoError::new_err(msg),
    }
}

fn bounded_zstd_decompress(comp: &[u8], max_bytes: usize) -> chronosdb_core::Result<Vec<u8>> {
    if comp.is_empty() {
        return Err(CoreError::TruncatedInput);
    }
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut dec = zstd::stream::Decoder::new(Cursor::new(comp))
        .map_err(|e| CoreError::CodecError(e.to_string()))?
        .take(limit);
    let mut out = Vec::with_capacity(comp.len().saturating_mul(2).min(STREAM_PREALLOC_CAP));
    dec.read_to_end(&mut out)
        .map_err(|e| CoreError::CodecError(e.to_string()))?;
    if out.len() > max_bytes {
        return Err(CoreError::CorruptBlock(format!(
            "decompressed zstd payload exceeded cap {max_bytes} bytes"
        )));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (data, level=3))]
fn zstd_compress(py: Python<'_>, data: Bound<'_, PyAny>, level: i32) -> PyResult<Py<PyBytes>> {
    let raw = extract_raw_bytes(&data)?;
    let comp = py
        .detach(|| {
            zstd::bulk::compress(&raw, level)
                .map_err(|e| CoreError::CodecError(e.to_string()))
        })
        .map_err(map_chronos_err)?;
    Ok(PyBytes::new(py, &comp).unbind())
}

#[pyfunction]
#[pyo3(signature = (data, max_raw_bytes=DEFAULT_MAX_ZSTD_DECOMPRESS_BYTES))]
fn zstd_decompress(
    py: Python<'_>,
    data: Bound<'_, PyAny>,
    max_raw_bytes: usize,
) -> PyResult<Py<PyBytes>> {
    let comp = extract_raw_bytes(&data)?;
    let raw = py
        .detach(|| bounded_zstd_decompress(&comp, max_raw_bytes))
        .map_err(map_chronos_err)?;
    Ok(PyBytes::new(py, &raw).unbind())
}

/// Lossless ZipNN baseline emulation for benchmarks (`VB-01`):
/// splits fp32/bf16/fp16 into `ROTL1_BYTEPLANES` (exponent byte isolated) and compresses each plane independently with zstd.
#[pyfunction]
#[pyo3(signature = (data, dtype, level=22))]
fn zipnn_compress_tensor(
    py: Python<'_>,
    data: Bound<'_, PyAny>,
    dtype: &str,
    level: i32,
) -> PyResult<Py<PyBytes>> {
    let dt = parse_dtype(dtype)?;
    let raw = extract_raw_bytes(&data)?;
    let elem_size = dt.byte_size();
    if raw.len() % elem_size != 0 {
        return Err(PyValueError::new_err(format!(
            "byte length {} is not divisible by {dtype} width {elem_size}",
            raw.len()
        )));
    }
    let encoded = py
        .detach(|| -> chronosdb_core::Result<Vec<u8>> {
            let mode = if dt.is_float() && elem_size <= 4 {
                TransformMode::Rotl1BytePlanes
            } else {
                TransformMode::Identity
            };
            let planes = split_planes(&raw, dt, mode)?;
            let n_planes = u8::try_from(planes.len())
                .map_err(|_| CoreError::CorruptBlock("plane count overflows u8".to_string()))?;
            let mut out = Vec::new();
            out.push(n_planes);
            for p in planes {
                let raw_len = u32::try_from(p.len())
                    .map_err(|_| CoreError::CorruptBlock("plane raw_len overflows u32".to_string()))?;
                let comp = zstd::bulk::compress(&p, level)
                    .map_err(|e| CoreError::CodecError(e.to_string()))?;
                let comp_len = u32::try_from(comp.len())
                    .map_err(|_| CoreError::CorruptBlock("plane comp_len overflows u32".to_string()))?;
                out.extend_from_slice(&raw_len.to_le_bytes());
                out.extend_from_slice(&comp_len.to_le_bytes());
                out.extend_from_slice(&comp);
            }
            Ok(out)
        })
        .map_err(map_chronos_err)?;
    Ok(PyBytes::new(py, &encoded).unbind())
}

#[pyfunction]
fn zipnn_decompress_tensor(
    py: Python<'_>,
    data: Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<Py<PyBytes>> {
    let dt = parse_dtype(dtype)?;
    let encoded = extract_raw_bytes(&data)?;
    let raw = py
        .detach(|| -> chronosdb_core::Result<Vec<u8>> {
            let mode = if dt.is_float() && dt.byte_size() <= 4 {
                TransformMode::Rotl1BytePlanes
            } else {
                TransformMode::Identity
            };
            let mut cur = ByteCursor::new(&encoded);
            let n_planes = usize::from(cur.read_u8()?);
            if n_planes != mode.plane_count(dt) {
                return Err(CoreError::CorruptBlock(format!(
                    "zipnn plane count {n_planes} != expected {}",
                    mode.plane_count(dt)
                )));
            }
            let mut planes = Vec::with_capacity(n_planes);
            let mut expected_plane_len: Option<usize> = None;
            for _ in 0..n_planes {
                let raw_len = cur.read_u32()? as usize;
                if raw_len > DEFAULT_MAX_ZSTD_DECOMPRESS_BYTES {
                    return Err(CoreError::CorruptBlock(format!(
                        "zipnn plane raw_len {raw_len} exceeds cap {DEFAULT_MAX_ZSTD_DECOMPRESS_BYTES}"
                    )));
                }
                let comp_len = cur.read_u32()? as usize;
                if comp_len == 0 || comp_len > cur.remaining() {
                    return Err(CoreError::TruncatedInput);
                }
                let comp_slice = cur.read_slice(comp_len)?;
                let dec = bounded_zstd_decompress(comp_slice, raw_len)?;
                if dec.len() != raw_len {
                    return Err(CoreError::CorruptBlock(format!(
                        "zipnn decompressed plane len {} != header raw_len {raw_len}",
                        dec.len()
                    )));
                }
                if let Some(prev_len) = expected_plane_len {
                    if dec.len() != prev_len {
                        return Err(CoreError::CorruptBlock(
                            "zipnn mismatched plane byte lengths".to_string(),
                        ));
                    }
                } else {
                    expected_plane_len = Some(dec.len());
                }
                planes.push(dec);
            }
            cur.ensure_eof("zipnn container")?;
            let plane_refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
            let first_len = plane_refs.first().map_or(0, |p| p.len());
            let n_elems = match mode {
                TransformMode::Identity => {
                    if !first_len.is_multiple_of(dt.byte_size()) {
                        return Err(CoreError::CorruptBlock(
                            "zipnn Identity payload length not divisible by dtype size".to_string(),
                        ));
                    }
                    first_len / dt.byte_size()
                }
                _ => first_len,
            };
            merge_planes(&plane_refs, n_elems, dt, mode)
        })
        .map_err(map_chronos_err)?;
    Ok(PyBytes::new(py, &raw).unbind())
}

#[pyfunction]
fn available_host_ram_bytes() -> Option<u64> {
    chronosdb_core::available_host_ram_bytes()
}

#[pyfunction]
fn available_ram_per_rank_bytes() -> Option<u64> {
    chronosdb_core::available_ram_per_rank_bytes()
}

#[pyfunction]
fn local_world_size() -> u64 {
    chronosdb_core::local_world_size()
}

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ChronosError", py.get_type::<ChronosError>())?;
    m.add("ChronosCorruptionError", py.get_type::<ChronosCorruptionError>())?;
    m.add("ChronosFormatError", py.get_type::<ChronosFormatError>())?;
    m.add("ChronosStateError", py.get_type::<ChronosStateError>())?;
    m.add("ChronosIoError", py.get_type::<ChronosIoError>())?;
    m.add("ChronosConfigWarning", py.get_type::<ChronosConfigWarning>())?;
    m.add_class::<PySeriesStore>()?;
    m.add_class::<buffers::PySealedPinnedBuffer>()?;
    m.add_function(wrap_pyfunction!(zstd_compress, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_decompress, m)?)?;
    m.add_function(wrap_pyfunction!(zipnn_compress_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(zipnn_decompress_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(available_host_ram_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(available_ram_per_rank_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(local_world_size, m)?)?;
    Ok(())
}
