use std::ffi::CStr;
use std::os::raw::c_char;
use std::ptr::NonNull;
use std::sync::Mutex;

use numpy::{
    IxDyn, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyByteArray, PyBytes};
use rayon::prelude::*;

use chronosdb_core::types::{DType, PredMode, TensorClass};
use chronosdb_core::TensorBytes;

use crate::staging::{PooledSlot, StagingPool};

const PARALLEL_COPY_THRESHOLD_BYTES: usize = 512 * 1024;
const COPY_STRIPE_BYTES: usize = 2 * 1024 * 1024;
#[cfg(target_os = "linux")]
const HUGEPAGE_ADVISORY_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;

pub fn parse_tensor_class(value: &str) -> PyResult<TensorClass> {
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("master") {
        Ok(TensorClass::Master)
    } else if trimmed.eq_ignore_ascii_case("derived") {
        Ok(TensorClass::Derived)
    } else if trimmed.eq_ignore_ascii_case("m") {
        Ok(TensorClass::M)
    } else if trimmed.eq_ignore_ascii_case("v") {
        Ok(TensorClass::V)
    } else if trimmed.eq_ignore_ascii_case("buffer") {
        Ok(TensorClass::Buffer)
    } else {
        Err(PyValueError::new_err(format!(
            "unknown tensor_class '{value}'; expected one of master, derived, m, v, buffer"
        )))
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
    let s = value.trim();
    if s.eq_ignore_ascii_case("f32") || s.eq_ignore_ascii_case("float32") {
        Ok(DType::F32)
    } else if s.eq_ignore_ascii_case("bf16") || s.eq_ignore_ascii_case("bfloat16") {
        Ok(DType::BF16)
    } else if s.eq_ignore_ascii_case("f16") || s.eq_ignore_ascii_case("float16") {
        Ok(DType::F16)
    } else if s.eq_ignore_ascii_case("f64") || s.eq_ignore_ascii_case("float64") {
        Ok(DType::F64)
    } else if s.eq_ignore_ascii_case("i8") || s.eq_ignore_ascii_case("int8") {
        Ok(DType::I8)
    } else if s.eq_ignore_ascii_case("u8") || s.eq_ignore_ascii_case("uint8") {
        Ok(DType::U8)
    } else if s.eq_ignore_ascii_case("i16") || s.eq_ignore_ascii_case("int16") {
        Ok(DType::I16)
    } else if s.eq_ignore_ascii_case("u16") || s.eq_ignore_ascii_case("uint16") {
        Ok(DType::U16)
    } else if s.eq_ignore_ascii_case("i32") || s.eq_ignore_ascii_case("int32") {
        Ok(DType::I32)
    } else if s.eq_ignore_ascii_case("u32") || s.eq_ignore_ascii_case("uint32") {
        Ok(DType::U32)
    } else if s.eq_ignore_ascii_case("i64") || s.eq_ignore_ascii_case("int64") {
        Ok(DType::I64)
    } else if s.eq_ignore_ascii_case("u64") || s.eq_ignore_ascii_case("uint64") {
        Ok(DType::U64)
    } else if s.eq_ignore_ascii_case("bool") || s.eq_ignore_ascii_case("bool_") {
        Ok(DType::Bool)
    } else {
        Err(PyValueError::new_err(format!("unsupported dtype '{value}'")))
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
    let mut elems: u64 = 1;
    for &dim in shape {
        elems = elems.checked_mul(dim).ok_or_else(|| {
            PyValueError::new_err(format!("tensor '{name}' shape product overflow"))
        })?;
    }
    let elems_usize = usize::try_from(elems).map_err(|_| {
        PyValueError::new_err(format!("tensor '{name}' element count overflows usize"))
    })?;
    elems_usize.checked_mul(dtype.byte_size()).ok_or_else(|| {
        PyValueError::new_err(format!("tensor '{name}' byte length overflow"))
    })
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
fn cached_linux_page_size() -> Option<usize> {
    static PAGE_SIZE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no pointer arguments.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps <= 0 {
            return None;
        }
        let page_size = ps as usize;
        if page_size.is_power_of_two() {
            Some(page_size)
        } else {
            None
        }
    })
}

#[cfg(target_os = "linux")]
fn advise_hugepage_interior(ptr: *mut u8, byte_len: usize) {
    let Some(page_size) = cached_linux_page_size() else {
        return;
    };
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

/// Allocates an uninitialized `Vec<u8>` with capacity `byte_len` (and `MADV_HUGEPAGE` on Linux for >= 64 MiB).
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
            ptr: NonNull::<u8>::dangling().as_ptr(),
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
            NonNull::<u8>::dangling().as_ptr()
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
        let dt = arr.dtype();
        if dt.has_object() {
            return Err(PyValueError::new_err(
                "object-dtype PEP-3118 buffers ('O') containing Python pointers are unsupported",
            ));
        }
        let bo = dt.byteorder();
        if bo == b'>' || (cfg!(target_endian = "big") && bo == b'=') {
            return Err(PyValueError::new_err(
                "big-endian NumPy arrays ('>') are unsupported; convert to little-endian/native order first",
            ));
        }
        if !dt.has_fields() && !dt.has_subarray() {
            let mut view = std::mem::MaybeUninit::<ffi::Py_buffer>::zeroed();
            // SAFETY: `obj.as_ptr()` is a valid C-contiguous non-object `ndarray` under the GIL.
            let rc = unsafe {
                ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_SIMPLE)
            };
            if rc != 0 {
                return Err(PyErr::fetch(obj.py()));
            }
            // SAFETY: `PyObject_GetBuffer` returned 0, so `view` is initialized until `guard` drops.
            let guard = PyBufGuard(unsafe { view.assume_init() });
            let buf_view = &guard.0;
            if buf_view.len < 0 {
                return Err(PyValueError::new_err("negative PEP-3118 buffer length"));
            }
            let byte_len = usize::try_from(buf_view.len)
                .map_err(|_| PyValueError::new_err("buffer length overflows usize"))?;
            if byte_len == 0 {
                return Ok(PinnedReadBuffer {
                    _source: PinnedSource::Pep3118(guard),
                    ptr: NonNull::<u8>::dangling().as_ptr(),
                    len: 0,
                });
            }
            if buf_view.buf.is_null() {
                return Err(PyValueError::new_err(
                    "non-empty PEP-3118 buffer has null data pointer",
                ));
            }
            let ptr = buf_view.buf.cast::<u8>().cast_const();
            return Ok(PinnedReadBuffer {
                _source: PinnedSource::Pep3118(guard),
                ptr,
                len: byte_len,
            });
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

/// Zero-copy owner retaining an immutable Python `bytes` object across threads (`C3`/`C4`).
pub struct PyBytesOwner {
    _obj: Py<PyBytes>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `Py<PyBytes>` is `Send + Sync` in PyO3 and `bytes` payload memory is immutable for the object's lifetime.
unsafe impl Send for PyBytesOwner {}
// SAFETY: Shared access only reads immutable `PyBytes` buffer bytes while `_obj` keeps the object alive.
unsafe impl Sync for PyBytesOwner {}

impl PyBytesOwner {
    #[must_use]
    pub fn from_bound(b: &Bound<'_, PyBytes>) -> Self {
        let slice = b.as_bytes();
        let len = slice.len();
        let ptr = if len == 0 {
            NonNull::<u8>::dangling().as_ptr()
        } else {
            slice.as_ptr()
        };
        Self {
            _obj: b.clone().unbind(),
            ptr,
            len,
        }
    }
}

impl AsRef<[u8]> for PyBytesOwner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `_obj` holds a live reference to an immutable `PyBytes` of `self.len` bytes at `self.ptr`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

enum PinnedBacking {
    Bytes {
        #[allow(dead_code)]
        obj: Py<PyBytes>,
        ptr: NonNull<u8>,
        len: usize,
    },
    Pep3118 {
        view: Box<ffi::Py_buffer>,
        ptr: NonNull<u8>,
        len: usize,
    },
}

struct BoxedPyBufGuard(Option<Box<ffi::Py_buffer>>);

impl BoxedPyBufGuard {
    fn into_inner(mut self) -> Box<ffi::Py_buffer> {
        self.0
            .take()
            .expect("BoxedPyBufGuard still holds boxed Py_buffer")
    }
}

impl Drop for BoxedPyBufGuard {
    fn drop(&mut self) {
        if let Some(mut view) = self.0.take() {
            // SAFETY: `view` was initialized by a successful `PyObject_GetBuffer` on the
            // active GIL thread and we still hold the GIL in the constructor's unwind path.
            unsafe {
                ffi::PyBuffer_Release(&mut *view);
            }
        }
    }
}

/// Zero-copy owner pinning a read-only Python `bytes` or `numpy.ndarray` PEP-3118 export
/// across worker threads, releasing the `Py_buffer` strictly before recycling any pool slot.
pub struct PyPinnedOwner {
    backing: Option<PinnedBacking>,
    recycle: Option<(Py<PyAny>, Py<PyAny>)>,
}

// SAFETY: `Py<PyBytes>` and `Py<PyAny>` are `Send + Sync` in PyO3. `Box<ffi::Py_buffer>` stays
// at a fixed heap address, is validated read-only (`view.readonly != 0`), and `Drop` attaches
// via `Python::try_attach` before calling `PyBuffer_Release` or touching any `Py<PyAny>`.
unsafe impl Send for PyPinnedOwner {}
// SAFETY: Shared `&self` access only exposes immutable slice bytes while `backing` keeps the
// exported buffer pinned; mutable release only occurs in `Drop` under `Python::try_attach`.
unsafe impl Sync for PyPinnedOwner {}

impl PyPinnedOwner {
    /// Pins a read-only `bytes` or C-contiguous `numpy.ndarray` via a heap-pinned `Py_buffer`
    /// export (`PyBUF_FULL_RO`), optionally recycling `(pool, handle)` via `pool.release(handle)`
    /// strictly after `PyBuffer_Release` completes.
    pub fn from_readonly_object(
        obj: &Bound<'_, PyAny>,
        recycle: Option<(Py<PyAny>, Py<PyAny>)>,
    ) -> PyResult<Self> {
        if let Ok(b) = obj.cast::<PyBytes>() {
            let slice = b.as_bytes();
            let len = slice.len();
            let ptr = if len == 0 {
                NonNull::<u8>::dangling()
            } else {
                NonNull::new(slice.as_ptr().cast_mut())
                    .ok_or_else(|| PyValueError::new_err("non-empty bytes has null pointer"))?
            };
            return Ok(Self {
                backing: Some(PinnedBacking::Bytes {
                    obj: b.clone().unbind(),
                    ptr,
                    len,
                }),
                recycle,
            });
        }

        let Ok(arr) = obj.cast::<PyUntypedArray>() else {
            return Err(PyTypeError::new_err(
                "sealed pinned buffer requires bytes or read-only C-contiguous numpy.ndarray",
            ));
        };
        if !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "NumPy array must be C-contiguous (call np.ascontiguousarray(arr) first)",
            ));
        }
        let dt = arr.dtype();
        if dt.has_object() {
            return Err(PyValueError::new_err(
                "object-dtype PEP-3118 buffers ('O') containing Python pointers are unsupported",
            ));
        }
        let bo = dt.byteorder();
        if bo == b'>' || (cfg!(target_endian = "big") && bo == b'=') {
            return Err(PyValueError::new_err(
                "big-endian NumPy arrays ('>') are unsupported; convert to little-endian/native order first",
            ));
        }

        // Allocate `Py_buffer` directly on the heap BEFORE calling `PyObject_GetBuffer` so its
        // internal `smalltable` pointers remain at a stable address across moves.
        let mut uninit: Box<std::mem::MaybeUninit<ffi::Py_buffer>> =
            Box::new(std::mem::MaybeUninit::zeroed());
        // SAFETY: `arr.as_ptr()` is valid under the active GIL and `uninit` provides pinned storage.
        let rc = unsafe {
            ffi::PyObject_GetBuffer(arr.as_ptr(), uninit.as_mut_ptr(), ffi::PyBUF_FULL_RO)
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        // SAFETY: `PyObject_GetBuffer` returned 0, initializing the `Py_buffer` in-place on the heap.
        let view_box: Box<ffi::Py_buffer> =
            unsafe { Box::from_raw(Box::into_raw(uninit).cast::<ffi::Py_buffer>()) };
        let guard = BoxedPyBufGuard(Some(view_box));
        let buf_view = guard
            .0
            .as_deref()
            .expect("BoxedPyBufGuard initialized above");

        if buf_view.readonly == 0 {
            return Err(PyValueError::new_err(
                "sealed pinned buffer must be read-only (set arr.flags.writeable = False)",
            ));
        }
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
        let len = usize::try_from(buf_view.len)
            .map_err(|_| PyValueError::new_err("buffer length overflows usize"))?;
        let ptr = if len == 0 {
            NonNull::<u8>::dangling()
        } else {
            NonNull::new(buf_view.buf.cast::<u8>()).ok_or_else(|| {
                PyValueError::new_err("non-empty PEP-3118 buffer has null data pointer")
            })?
        };
        let pinned_view = guard.into_inner();
        Ok(Self {
            backing: Some(PinnedBacking::Pep3118 {
                view: pinned_view,
                ptr,
                len,
            }),
            recycle,
        })
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.backing {
            None => 0,
            Some(PinnedBacking::Bytes { len, .. } | PinnedBacking::Pep3118 { len, .. }) => *len,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl AsRef<[u8]> for PyPinnedOwner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match &self.backing {
            None => &[],
            Some(PinnedBacking::Bytes { ptr, len, .. } | PinnedBacking::Pep3118 { ptr, len, .. }) => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: While `self.backing` is `Some(...)`, either `Py<PyBytes>` or the
                    // live `Py_buffer` export keeps `[ptr, ptr + len)` valid and immutable.
                    unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) }
                }
            }
        }
    }
}

impl Drop for PyPinnedOwner {
    fn drop(&mut self) {
        let mut backing = self.backing.take();
        let mut recycle = self.recycle.take();
        if backing.is_none() && recycle.is_none() {
            return;
        }
        let attached = Python::try_attach(|py| {
            // Release the `Py_buffer` / `Py<PyBytes>` STRICTLY BEFORE calling `pool.release(...)`
            // so the staging slot cannot be reused while still exported/pinned.
            if let Some(b) = backing.take() {
                match b {
                    PinnedBacking::Bytes { obj, .. } => drop(obj),
                    PinnedBacking::Pep3118 { mut view, .. } => {
                        // SAFETY: Attached to active Python interpreter with GIL held; `view` was
                        // obtained from `PyObject_GetBuffer` and has not been released yet.
                        unsafe {
                            ffi::PyBuffer_Release(&mut *view);
                        }
                    }
                }
            }
            if let Some((pool, handle)) = recycle.take() {
                let _ = pool.bind(py).call_method1(pyo3::intern!(py, "release"), (handle,));
            }
        });
        if attached.is_none() {
            // Interpreter is already finalized/shutting down: avoid touching CPython API or Py_DECREF.
            std::mem::forget(backing);
            std::mem::forget(recycle);
        }
    }
}

/// Opaque frozen single-use capsule owning a sealed read-only pinned host buffer (`_SealedPinnedBuffer`).
#[pyclass(frozen, name = "_SealedPinnedBuffer", module = "chronosdb._core")]
pub struct PySealedPinnedBuffer {
    inner: Mutex<Option<PyPinnedOwner>>,
}

#[pymethods]
impl PySealedPinnedBuffer {
    #[new]
    #[pyo3(signature = (buffer, pool=None, handle=None))]
    fn py_new(
        buffer: Bound<'_, PyAny>,
        pool: Option<Py<PyAny>>,
        handle: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let recycle = match (pool, handle) {
            (Some(p), Some(h)) => Some((p, h)),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "_SealedPinnedBuffer requires both pool and handle, or neither",
                ));
            }
        };
        let owner = PyPinnedOwner::from_readonly_object(&buffer, recycle)?;
        Ok(Self {
            inner: Mutex::new(Some(owner)),
        })
    }

    /// Releases the pinned buffer and recycles any associated pool slot if not yet consumed by Rust.
    pub fn release(&self, py: Python<'_>) {
        let taken = self.inner.lock().ok().and_then(|mut g| g.take());
        py.detach(move || drop(taken));
    }

    #[getter]
    pub fn nbytes(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(PyPinnedOwner::len))
            .unwrap_or(0)
    }

    #[getter]
    pub fn consumed(&self) -> bool {
        self.inner.lock().map(|g| g.is_none()).unwrap_or(true)
    }
}

impl PySealedPinnedBuffer {
    /// Atomically transfers ownership of the inner `PyPinnedOwner` after verifying `expected_bytes`.
    pub fn take_owner(&self, expected_bytes: usize) -> PyResult<PyPinnedOwner> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("sealed pinned buffer mutex poisoned"))?;
        let actual = match guard.as_ref() {
            Some(owner) => owner.len(),
            None => {
                return Err(PyValueError::new_err(
                    "sealed pinned buffer has already been consumed or released",
                ));
            }
        };
        if actual != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "sealed pinned buffer expected {expected_bytes} bytes, got {actual}"
            )));
        }
        Ok(guard
            .take()
            .expect("sealed pinned buffer verified non-empty above"))
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);

// SAFETY: Only constructed from pinned Python buffers held immutable under the GIL for the
// duration of `copy_stripes_parallel`.
unsafe impl Send for SendConstPtr {}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

// SAFETY: Each `CopyStripe` targets a disjoint byte range of uniquely owned destination buffers.
unsafe impl Send for SendMutPtr {}

#[derive(Clone, Copy)]
struct CopyStripe {
    src: SendConstPtr,
    dst: SendMutPtr,
    len: usize,
}

fn copy_stripes_parallel(pinned: &[PinnedReadBuffer<'_>], dst_ptrs: &[*mut u8]) {
    let total_bytes = pinned
        .iter()
        .map(PinnedReadBuffer::len)
        .fold(0usize, usize::saturating_add);
    if total_bytes == 0 {
        return;
    }

    let approx_stripes = (total_bytes / COPY_STRIPE_BYTES).saturating_add(pinned.len());
    let mut stripes = Vec::with_capacity(approx_stripes);
    for (p, &dst_base) in pinned.iter().zip(dst_ptrs.iter()) {
        let n = p.len();
        if n == 0 {
            continue;
        }
        let src_base = p.as_ptr();
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(COPY_STRIPE_BYTES);
            // SAFETY: `off < n` keeps both pointers within the allocated bounds of `p` and destination.
            let (src, dst) = unsafe { (src_base.add(off), dst_base.add(off)) };
            stripes.push(CopyStripe {
                src: SendConstPtr(src),
                dst: SendMutPtr(dst),
                len: chunk,
            });
            off += chunk;
        }
    }

    if total_bytes < PARALLEL_COPY_THRESHOLD_BYTES || stripes.len() <= 1 {
        for s in stripes {
            // SAFETY: `s.src` points to `s.len` readable pinned bytes while the GIL is held;
            // `s.dst` points into a disjoint writable destination region with capacity >= `n`.
            unsafe {
                std::ptr::copy_nonoverlapping(s.src.0, s.dst.0, s.len);
            }
        }
    } else {
        stripes.into_par_iter().for_each(|s| {
            // SAFETY: Each stripe targets a mutually disjoint range within uniquely owned
            // destination allocations, and `pinned` keeps source Python memory alive under the GIL.
            unsafe {
                std::ptr::copy_nonoverlapping(s.src.0, s.dst.0, s.len);
            }
        });
    }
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
    let dst_ptrs: Vec<*mut u8> = outputs.iter_mut().map(Vec::as_mut_ptr).collect();
    copy_stripes_parallel(pinned, &dst_ptrs);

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

enum StagingTarget {
    Pooled(PooledSlot),
    Owned(Vec<u8>),
}

/// Copies pinned Python buffers into `TensorBytes` using `StagingPool` (when available) or owned `Vec<u8>` fallback.
///
/// Caller MUST hold the Python GIL for the entire duration (`C4-GIL-A`).
#[must_use]
pub fn copy_pinned_buffers_parallel_into_payloads(
    pinned: &[PinnedReadBuffer<'_>],
    pool: Option<&StagingPool>,
) -> Vec<TensorBytes> {
    let mut targets: Vec<StagingTarget> = Vec::with_capacity(pinned.len());
    let mut dst_ptrs: Vec<*mut u8> = Vec::with_capacity(pinned.len());

    for p in pinned {
        let len = p.len();
        if len > 0 {
            if let Some(pool_ref) = pool {
                if let Some(mut slot) = pool_ref.acquire(len) {
                    dst_ptrs.push(slot.as_mut_ptr());
                    targets.push(StagingTarget::Pooled(slot));
                    continue;
                }
            }
        }
        let mut vec = alloc_uninit_u8_vec(len);
        dst_ptrs.push(vec.as_mut_ptr());
        targets.push(StagingTarget::Owned(vec));
    }

    copy_stripes_parallel(pinned, &dst_ptrs);

    pinned
        .iter()
        .zip(targets)
        .map(|(p, target)| match target {
            StagingTarget::Pooled(slot) => TensorBytes::from_shared(slot),
            StagingTarget::Owned(mut vec) => {
                let n = p.len();
                if n > 0 {
                    // SAFETY: Every byte in `0..n` was written by `copy_stripes_parallel`.
                    unsafe {
                        vec.set_len(n);
                    }
                }
                TensorBytes::from_vec(vec)
            }
        })
        .collect()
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

/// Shrinks `data` only when spare capacity exceeds 12.5% (intended to run inside `py.detach`).
pub fn shrink_if_excess_capacity(data: &mut Vec<u8>) {
    if data.capacity() > data.len().saturating_add(data.len() / 8) {
        data.shrink_to_fit();
    }
}

fn cached_le_dtype<'py>(py: Python<'py>, dtype: DType) -> PyResult<Bound<'py, PyArrayDescr>> {
    static LE_DTYPES: PyOnceLock<[Py<PyArrayDescr>; 13]> = PyOnceLock::new();
    let arr = LE_DTYPES.get_or_try_init(py, || -> PyResult<[Py<PyArrayDescr>; 13]> {
        Ok([
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::F32))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::BF16))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::F16))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::F64))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::I8))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::U8))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::I16))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::U16))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::I32))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::U32))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::I64))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::U64))?.unbind(),
            PyArrayDescr::new(py, numpy_le_dtype_str(DType::Bool))?.unbind(),
        ])
    })?;
    let idx = match dtype {
        DType::F32 => 0,
        DType::BF16 => 1,
        DType::F16 => 2,
        DType::F64 => 3,
        DType::I8 => 4,
        DType::U8 => 5,
        DType::I16 => 6,
        DType::U16 => 7,
        DType::I32 => 8,
        DType::U32 => 9,
        DType::I64 => 10,
        DType::U64 => 11,
        DType::Bool => 12,
    };
    Ok(arr[idx].bind(py).clone())
}

fn reshape_typed_array<'py, T: numpy::Element>(
    arr: Bound<'py, PyArray1<T>>,
    shape_usize: &[usize],
) -> PyResult<Py<PyAny>> {
    if shape_usize.len() == 1 {
        return Ok(arr.into_any().unbind());
    }
    Ok(arr.reshape(IxDyn(shape_usize))?.into_any().unbind())
}

fn bytes_to_aligned_numpy(
    py: Python<'_>,
    data: &[u8],
    dtype: DType,
    shape_usize: &[usize],
) -> PyResult<Py<PyAny>> {
    #[cfg(target_endian = "little")]
    {
        match dtype {
            DType::U16 | DType::BF16 => {
                let typed: Vec<u16> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::I16 => {
                let typed: Vec<i16> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::F16 => {
                let typed: Vec<u16> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_le_bytes)
                    .collect();
                let arr = PyArray1::from_vec(py, typed);
                let viewed = arr.call_method1(
                    pyo3::intern!(py, "view"),
                    (cached_le_dtype(py, DType::F16)?,),
                )?;
                if shape_usize.len() == 1 {
                    Ok(viewed.unbind())
                } else {
                    Ok(viewed
                        .call_method1(pyo3::intern!(py, "reshape"), (shape_usize.to_vec(),))?
                        .unbind())
                }
            }
            DType::F32 => {
                let typed: Vec<f32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::I32 => {
                let typed: Vec<i32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::U32 => {
                let typed: Vec<u32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::F64 => {
                let typed: Vec<f64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::I64 => {
                let typed: Vec<i64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(i64::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::U64 => {
                let typed: Vec<u64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(u64::from_le_bytes)
                    .collect();
                reshape_typed_array(PyArray1::from_vec(py, typed), shape_usize)
            }
            DType::U8 | DType::I8 | DType::Bool => unreachable!("1-byte dtypes are always aligned"),
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let viewed = match dtype.byte_size() {
            2 => {
                let typed: Vec<u16> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_ne_bytes)
                    .collect();
                PyArray1::from_vec(py, typed).call_method1(
                    pyo3::intern!(py, "view"),
                    (cached_le_dtype(py, dtype)?,),
                )?
            }
            4 => {
                let typed: Vec<u32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect();
                PyArray1::from_vec(py, typed).call_method1(
                    pyo3::intern!(py, "view"),
                    (cached_le_dtype(py, dtype)?,),
                )?
            }
            8 => {
                let typed: Vec<u64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(u64::from_ne_bytes)
                    .collect();
                PyArray1::from_vec(py, typed).call_method1(
                    pyo3::intern!(py, "view"),
                    (cached_le_dtype(py, dtype)?,),
                )?
            }
            _ => unreachable!("1-byte dtypes are always aligned"),
        };
        if shape_usize.len() == 1 {
            Ok(viewed.unbind())
        } else {
            Ok(viewed
                .call_method1(pyo3::intern!(py, "reshape"), (shape_usize.to_vec(),))?
                .unbind())
        }
    }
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

    if dtype == DType::U8 {
        return reshape_typed_array(PyArray1::from_vec(py, data), &shape_usize);
    }

    let req_align = dtype.byte_size();
    if !data.is_empty() && !(data.as_ptr() as usize).is_multiple_of(req_align) {
        return bytes_to_aligned_numpy(py, &data, dtype, &shape_usize);
    }

    let u8_arr = PyArray1::from_vec(py, data);
    let viewed = u8_arr.call_method1(pyo3::intern!(py, "view"), (cached_le_dtype(py, dtype)?,))?;
    if shape_usize.len() == 1 {
        return Ok(viewed.unbind());
    }
    let shaped = viewed.call_method1(pyo3::intern!(py, "reshape"), (shape_usize,))?;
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
        reshape_typed_array(PyArray1::from_vec(py, data), &shape_usize)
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
