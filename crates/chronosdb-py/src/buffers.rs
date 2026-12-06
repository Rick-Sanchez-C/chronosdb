use std::ffi::CStr;
use std::os::raw::c_char;

use numpy::{PyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};
use rayon::prelude::*;

use chronosdb_core::manifest::TensorSchema;
use chronosdb_core::types::{DType, PredMode, TensorClass};

const PARALLEL_COPY_THRESHOLD_BYTES: usize = 512 * 1024;
const COPY_STRIPE_BYTES: usize = 2 * 1024 * 1024;
#[cfg(target_os = "linux")]
const HUGEPAGE_ADVISORY_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;

pub fn parse_tensor_class(value: &str) -> PyResult<TensorClass> {
    match value.trim().to_ascii_lowercase().as_str() {
        "master" => Ok(TensorClass::Master),
        "derived" => Ok(TensorClass::Derived),
        "m" => Ok(TensorClass::M),
        "v" => Ok(TensorClass::V),
        "buffer" => Ok(TensorClass::Buffer),
        other => Err(PyValueError::new_err(format!(
            "unknown tensor_class '{other}'; expected one of master, derived, m, v, buffer"
        ))),
    }
}

#[must_use]
pub const fn tensor_class_str(class: TensorClass) -> &'static str {
    match class {
        TensorClass::Master => "master",
        TensorClass::Derived => "derived",
        TensorClass::M => "m",
        TensorClass::V => "v",
        TensorClass::Buffer => "buffer",
    }
}

pub fn parse_dtype(value: &str) -> PyResult<DType> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(DType::F32),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f16" | "float16" => Ok(DType::F16),
        "f64" | "float64" => Ok(DType::F64),
        "i8" | "int8" => Ok(DType::I8),
        "u8" | "uint8" => Ok(DType::U8),
        "i16" | "int16" => Ok(DType::I16),
        "u16" | "uint16" => Ok(DType::U16),
        "i32" | "int32" => Ok(DType::I32),
        "u32" | "uint32" => Ok(DType::U32),
        "i64" | "int64" => Ok(DType::I64),
        "u64" | "uint64" => Ok(DType::U64),
        "bool" | "bool_" => Ok(DType::Bool),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype '{other}'"
        ))),
    }
}

#[must_use]
pub const fn dtype_str(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F64 => "f64",
        DType::I8 => "i8",
        DType::U8 => "u8",
        DType::I16 => "i16",
        DType::U16 => "u16",
        DType::I32 => "i32",
        DType::U32 => "u32",
        DType::I64 => "i64",
        DType::U64 => "u64",
        DType::Bool => "bool",
    }
}

#[must_use]
pub const fn numpy_le_dtype_str(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "<f4",
        // NumPy has no native bfloat16; expose exact raw 16-bit bit patterns as little-endian uint16 (`PB-03`).
        DType::BF16 => "<u2",
        DType::F16 => "<f2",
        DType::F64 => "<f8",
        DType::I8 => "|i1",
        DType::U8 => "|u1",
        DType::I16 => "<i2",
        DType::U16 => "<u2",
        DType::I32 => "<i4",
        DType::U32 => "<u4",
        DType::I64 => "<i8",
        DType::U64 => "<u8",
        DType::Bool => "|b1",
    }
}

#[must_use]
pub const fn pred_mode_str(mode: PredMode) -> &'static str {
    match mode {
        PredMode::None => "none",
        PredMode::SubPrev => "sub_prev",
        PredMode::SubKeyframe => "sub_keyframe",
    }
}

pub fn checked_expected_bytes(name: &str, dtype: DType, shape: &[u64]) -> PyResult<usize> {
    let schema = TensorSchema {
        tensor_id: 0,
        tensor_class: TensorClass::Master,
        dtype,
        shape: shape.to_vec(),
        name: name.to_string(),
    };
    schema
        .byte_len()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

struct PyBufGuard(ffi::Py_buffer);

impl Drop for PyBufGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was initialized by a successful `PyObject_GetBuffer` call
        // and `PyBufGuard` never escapes the GIL frame.
        unsafe {
            ffi::PyBuffer_Release(&mut self.0);
        }
    }
}

enum PinnedSource<'py> {
    Bytes(#[allow(dead_code)] Bound<'py, PyBytes>),
    Pep3118(#[allow(dead_code)] PyBufGuard),
}

/// RAII handle keeping a Python buffer pinned under the GIL while exposing its raw read pointer.
pub struct PinnedReadBuffer<'py> {
    _source: PinnedSource<'py>,
    ptr: *const u8,
    len: usize,
}

impl<'py> PinnedReadBuffer<'py> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

#[cfg(target_os = "linux")]
fn advise_hugepage_interior(ptr: *mut u8, byte_len: usize) {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no pointer arguments.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 {
        return;
    }
    let page_size = ps as usize;
    if !page_size.is_power_of_two() {
        return;
    }
    let addr = ptr as usize;
    let Some(end) = addr.checked_add(byte_len) else {
        return;
    };
    let mask = page_size - 1;
    let Some(aligned_start_unmasked) = addr.checked_add(mask) else {
        return;
    };
    // Round start UP and end DOWN so [aligned_start, aligned_end) stays strictly inside [addr, end).
    let aligned_start = aligned_start_unmasked & !mask;
    let aligned_end = end & !mask;
    if aligned_end > aligned_start {
        let advised_len = aligned_end - aligned_start;
        // SAFETY: `[aligned_start, aligned_end)` is page-aligned and strictly within the live allocation.
        unsafe {
            let _ = libc::madvise(
                aligned_start as *mut libc::c_void,
                advised_len,
                libc::MADV_HUGEPAGE,
            );
        }
    }
}

/// Allocates an uninitialized `Vec<u8>` with capacity `byte_len` (and `MADV_HUGEPAGE` on Linux for >= 2 MiB).
#[must_use]
pub fn alloc_uninit_u8_vec(byte_len: usize) -> Vec<u8> {
    if byte_len == 0 {
        return Vec::new();
    }
    #[cfg(target_os = "linux")]
    {
        let mut out = Vec::<u8>::with_capacity(byte_len);
        if byte_len >= HUGEPAGE_ADVISORY_THRESHOLD_BYTES {
            advise_hugepage_interior(out.as_mut_ptr(), byte_len);
        }
        out
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::<u8>::with_capacity(byte_len)
    }
}

fn format_contains_object_pointer(fmt: &str) -> bool {
    let mut in_field_name = false;
    for ch in fmt.chars() {
        if ch == ':' {
            in_field_name = !in_field_name;
            continue;
        }
        if !in_field_name && ch == 'O' {
            return true;
        }
    }
    false
}

fn validate_pep3118_format(fmt: &str, target_big_endian: bool) -> Result<(), &'static str> {
    if format_contains_object_pointer(fmt) {
        return Err(
            "object-dtype PEP-3118 buffers ('O') containing Python pointers are unsupported",
        );
    }
    if fmt.starts_with('>') || fmt.starts_with('!') {
        return Err(
            "big-endian buffer format is unsupported; convert to little-endian first",
        );
    }
    if target_big_endian {
        let is_le = fmt.starts_with('<');
        let stripped = fmt.trim_start_matches(['@', '=']);
        let is_one_byte = matches!(stripped, "b" | "B" | "?" | "c" | "x");
        if !is_le && !is_one_byte {
            return Err(
                "big-endian buffer format is unsupported; convert to little-endian first",
            );
        }
    }
    Ok(())
}

fn acquire_pep3118_buffer<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PinnedReadBuffer<'py>> {
    let mut view = std::mem::MaybeUninit::<ffi::Py_buffer>::zeroed();
    // SAFETY: `obj.as_ptr()` is valid under the active GIL; `PyBUF_FULL_RO` requests
    // read-only shape, strides, and format metadata.
    let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_FULL_RO) };
    if rc != 0 {
        return Err(PyErr::fetch(obj.py()));
    }
    // SAFETY: `PyObject_GetBuffer` returned 0, so `view` is initialized until `guard` drops.
    let guard = PyBufGuard(unsafe { view.assume_init() });
    let buf_view = &guard.0;

    if !buf_view.suboffsets.is_null() {
        return Err(PyValueError::new_err(
            "indirect suboffsets PEP-3118 buffers are unsupported",
        ));
    }
    // SAFETY: `buf_view` is an active initialized `Py_buffer` held under the GIL.
    let is_c = unsafe { ffi::PyBuffer_IsContiguous(buf_view, b'C' as c_char) == 1 };
    if !is_c {
        return Err(PyValueError::new_err("buffer must be C-contiguous"));
    }
    if !buf_view.format.is_null() {
        // SAFETY: PEP-3118 guarantees non-null `format` strings are NUL-terminated.
        let fmt = unsafe { CStr::from_ptr(buf_view.format) }
            .to_str()
            .map_err(|_| PyValueError::new_err("non-UTF-8 PEP-3118 buffer format"))?;
        validate_pep3118_format(fmt, cfg!(target_endian = "big"))
            .map_err(PyValueError::new_err)?;
    }
    if buf_view.len < 0 {
        return Err(PyValueError::new_err("negative PEP-3118 buffer length"));
    }
    let byte_len = usize::try_from(buf_view.len)
        .map_err(|_| PyValueError::new_err("buffer length overflows usize"))?;
    if byte_len == 0 {
        return Ok(PinnedReadBuffer {
            _source: PinnedSource::Pep3118(guard),
            ptr: std::ptr::null(),
            len: 0,
        });
    }
    if buf_view.buf.is_null() {
        return Err(PyValueError::new_err(
            "non-empty PEP-3118 buffer has null data pointer",
        ));
    }
    let ptr = buf_view.buf.cast::<u8>().cast_const();
    Ok(PinnedReadBuffer {
        _source: PinnedSource::Pep3118(guard),
        ptr,
        len: byte_len,
    })
}

/// Acquires and validates a pinned read handle to `bytes`, `bytearray`, `np.ndarray`, or PEP-3118 buffer under the GIL.
pub fn acquire_pinned_read_buffer<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PinnedReadBuffer<'py>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        let slice = b.as_bytes();
        let len = slice.len();
        let ptr = if len == 0 {
            std::ptr::null()
        } else {
            slice.as_ptr()
        };
        return Ok(PinnedReadBuffer {
            _source: PinnedSource::Bytes(b.clone()),
            ptr,
            len,
        });
    }
    if obj.is_instance_of::<PyByteArray>() {
        return acquire_pep3118_buffer(obj);
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "NumPy array must be C-contiguous (call np.ascontiguousarray(arr) first)",
            ));
        }
        let byteorder: String = arr
            .getattr("dtype")?
            .getattr("byteorder")?
            .extract()?;
        if byteorder == ">" || (cfg!(target_endian = "big") && byteorder == "=") {
            return Err(PyValueError::new_err(
                "big-endian NumPy arrays ('>') are unsupported; convert to little-endian/native order first",
            ));
        }
        return acquire_pep3118_buffer(obj);
    }
    // SAFETY: `obj.as_ptr()` is a live borrowed PyObject under the GIL.
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) == 1 } {
        return acquire_pep3118_buffer(obj);
    }
    Err(PyTypeError::new_err(
        "expected bytes, bytearray, memoryview, or C-contiguous numpy.ndarray",
    ))
}

#[derive(Clone, Copy)]
struct CopyStripe {
    src: usize,
    dst: usize,
    len: usize,
}

/// Copies a batch of pinned Python buffers into uninitialized owned `Vec<u8>`s using 2 MiB Rayon stripes.
///
/// Caller MUST hold the Python GIL for the entire duration so `pinned` remains valid and immutable
/// against Python mutations while worker threads copy disjoint destination stripes.
#[must_use]
pub fn copy_pinned_buffers_parallel(pinned: &[PinnedReadBuffer<'_>]) -> Vec<Vec<u8>> {
    let mut outputs: Vec<Vec<u8>> = pinned
        .iter()
        .map(|p| alloc_uninit_u8_vec(p.len()))
        .collect();

    let total_bytes = pinned
        .iter()
        .map(PinnedReadBuffer::len)
        .fold(0usize, usize::saturating_add);
    if total_bytes == 0 {
        return outputs;
    }

    let approx_stripes = (total_bytes / COPY_STRIPE_BYTES).saturating_add(pinned.len());
    let mut stripes = Vec::with_capacity(approx_stripes);
    for (p, dst_vec) in pinned.iter().zip(outputs.iter_mut()) {
        let n = p.len();
        if n == 0 {
            continue;
        }
        let src_base = p.as_ptr() as usize;
        let dst_base = dst_vec.as_mut_ptr() as usize;
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(COPY_STRIPE_BYTES);
            stripes.push(CopyStripe {
                src: src_base + off,
                dst: dst_base + off,
                len: chunk,
            });
            off += chunk;
        }
    }

    if total_bytes < PARALLEL_COPY_THRESHOLD_BYTES || stripes.len() <= 1 {
        for s in stripes {
            // SAFETY: `s.src` points to `s.len` readable pinned bytes while the GIL is held;
            // `s.dst` points into a disjoint writable region of `outputs` with capacity >= `n`.
            unsafe {
                std::ptr::copy_nonoverlapping(s.src as *const u8, s.dst as *mut u8, s.len);
            }
        }
    } else {
        stripes.into_par_iter().for_each(|s| {
            // SAFETY: Each stripe targets a mutually disjoint range within uniquely owned
            // `outputs` allocations, and `pinned` keeps source Python memory alive under the GIL.
            unsafe {
                std::ptr::copy_nonoverlapping(s.src as *const u8, s.dst as *mut u8, s.len);
            }
        });
    }

    for (p, dst_vec) in pinned.iter().zip(outputs.iter_mut()) {
        let n = p.len();
        if n > 0 {
            // SAFETY: Every byte in `0..n` was written by the disjoint stripe copies above.
            unsafe {
                dst_vec.set_len(n);
            }
        }
    }

    outputs
}

/// Extracts raw little-endian C-contiguous bytes from `bytes`, `bytearray`, `np.ndarray`, or PEP-3118 buffers under the GIL.
pub fn extract_raw_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let pinned = acquire_pinned_read_buffer(obj)?;
    let len = pinned.len();
    if len == 0 {
        return Ok(Vec::new());
    }
    if len > COPY_STRIPE_BYTES {
        let mut copied = copy_pinned_buffers_parallel(&[pinned]);
        return Ok(copied.pop().unwrap_or_default());
    }
    let mut out = alloc_uninit_u8_vec(len);
    // SAFETY: `pinned` holds `len` readable bytes under the GIL and `out` has capacity `len`.
    unsafe {
        std::ptr::copy_nonoverlapping(pinned.as_ptr(), out.as_mut_ptr(), len);
        out.set_len(len);
    }
    Ok(out)
}

/// Transfers ownership of decoded `Vec<u8>` into a typed little-endian NumPy `ndarray` without float reinterpretation (`PB-03`).
pub fn bytes_to_numpy(
    py: Python<'_>,
    data: Vec<u8>,
    dtype: DType,
    shape: &[u64],
) -> PyResult<Py<PyAny>> {
    let expected = checked_expected_bytes("decoded_tensor", dtype, shape)?;
    if data.len() != expected {
        return Err(super::ChronosCorruptionError::new_err(format!(
            "decoded tensor byte length {} != expected {expected}",
            data.len()
        )));
    }
    let mut shape_usize = Vec::with_capacity(shape.len());
    for &d in shape {
        shape_usize.push(
            usize::try_from(d)
                .map_err(|_| PyValueError::new_err("tensor dimension overflows usize"))?,
        );
    }

    let u8_arr = PyArray1::from_vec(py, data);
    let np = py.import("numpy")?;
    let dtype_arg = np.call_method1("dtype", (numpy_le_dtype_str(dtype),))?;
    let viewed = u8_arr.call_method1("view", (dtype_arg,))?;
    let shaped = viewed.call_method1("reshape", (shape_usize,))?;
    Ok(shaped.unbind())
}

/// Transfers ownership of `Vec<f32>` into a contiguous little-endian `np.float32` array (`PB-v2-03`).
pub fn f32_vec_to_numpy(py: Python<'_>, data: Vec<f32>, shape: &[u64]) -> PyResult<Py<PyAny>> {
    #[cfg(target_endian = "little")]
    {
        let expected_bytes = checked_expected_bytes("decoded_view", DType::F32, shape)?;
        let expected_elems = expected_bytes / DType::F32.byte_size();
        if data.len() != expected_elems {
            return Err(super::ChronosCorruptionError::new_err(format!(
                "decoded view element length {} != expected {expected_elems}",
                data.len()
            )));
        }
        let mut shape_usize = Vec::with_capacity(shape.len());
        for &d in shape {
            shape_usize.push(
                usize::try_from(d)
                    .map_err(|_| PyValueError::new_err("tensor dimension overflows usize"))?,
            );
        }
        let arr = PyArray1::from_vec(py, data);
        if shape_usize.len() == 1 {
            return Ok(arr.into_any().unbind());
        }
        let shaped = arr.call_method1("reshape", (shape_usize,))?;
        Ok(shaped.unbind())
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(data.len().saturating_mul(4));
        for v in data {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        bytes_to_numpy(py, bytes, DType::F32, shape)
    }
}

/// Transfers a `[u32; 64]` histogram into a 1D `np.uint32` NumPy array (`PB-v2-02`).
pub fn u32_hist_to_numpy(py: Python<'_>, hist: [u32; 64]) -> PyResult<Py<PyAny>> {
    #[cfg(target_endian = "little")]
    {
        Ok(PyArray1::from_vec(py, hist.to_vec()).into_any().unbind())
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(64 * 4);
        for count in hist {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes_to_numpy(py, bytes, DType::U32, &[64])
    }
}
