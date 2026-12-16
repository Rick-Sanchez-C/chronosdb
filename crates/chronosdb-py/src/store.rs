use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, RwLock};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyString, PyTuple};

use chronosdb_core::{
    BatchTensorProvider, CacheBudget, ChronosError, ConfigWarning, DType, FileRangeSpec,
    MultiFileRangeSpec, OfflineStepInput, OfflineTensorEntry, OfflineTensorSource, OptimizeConfig,
    OptimizePreset, OptimizeReport, PredMode, SeriesConfig, SeriesStore, SharedTensorInput,
    StepData, TensorBatchMeta, TensorBytes, TensorClass, TensorInput, TensorSummary, ViewConfig,
    WarningSeverity, DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES, DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
    DEFAULT_ASYNC_STAGING_POOL_BYTES, DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
    DEFAULT_DELTA_BATCH_STEPS, DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES, DEFAULT_MAX_CHAIN_DEPTH,
    DEFAULT_MAX_EXACT_PREV_CACHE_BYTES, DEFAULT_MAX_KEYFRAME_SPAN, DEFAULT_MAX_VIEW_CACHE_BYTES,
    DEFAULT_MIN_DELTA_SAVINGS_PCT, DEFAULT_OPTIMIZE_MAX_DEPTH, DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS,
    DEFAULT_OPTIMIZE_MAX_OPEN_FDS, DEFAULT_OPTIMIZE_MAX_READ_AMP, DEFAULT_OPTIMIZE_STRIPE_BYTES,
    DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES, DEFAULT_SEGMENT_MAX_BYTES, SUMMARY_FLAG_HAS_M,
    SUMMARY_FLAG_HAS_NEG_V, SUMMARY_FLAG_HAS_UPD_REF, SUMMARY_FLAG_HAS_V, VIEW_DTYPE_MASK_F32,
};

use crate::buffers::{
    acquire_pinned_read_buffer, bytes_to_numpy, checked_expected_bytes,
    copy_pinned_buffers_parallel, copy_pinned_buffers_parallel_into_payloads, extract_raw_bytes,
    f32_vec_to_numpy, parse_dtype, parse_tensor_class, shrink_if_excess_capacity,
    u32_hist_to_numpy, PinnedReadBuffer, PyBytesOwner, PySealedPinnedBuffer,
};
use crate::map_chronos_err;
use crate::staging::{StagingPool, StagingPoolConfig};

type RawTensorTuple = (String, Py<PyString>, Py<PyString>, Vec<u64>, Py<PyAny>);
type RawTensorArg<'py> = (String, String, String, Vec<u64>, Bound<'py, PyAny>);
type RawStepTuple = (Vec<RawTensorTuple>, Vec<(String, Py<PyBytes>)>);
type StepSummariesRow = (u64, Vec<(String, Py<PyDict>)>);
type TrajectoryRow = (u64, Py<PyString>, Vec<u64>, Py<PyAny>);
type SchemaTuple = (String, String, String, Vec<u64>);
type ViewOutputTuple = (String, u32, Vec<u64>, Py<PyAny>);
type MultiFileRangeEntryArg = (String, String, String, Vec<u64>, usize, u64, usize);
type SmallRecordsArg<'py> = Option<Vec<(String, Bound<'py, PyAny>)>>;
type OfflineStepArg<'py> = (
    u64,
    Vec<RawTensorArg<'py>>,
    Vec<MultiFileRangeEntryArg>,
    SmallRecordsArg<'py>,
);

fn intern_tensor_class(py: Python<'_>, class: TensorClass) -> Py<PyString> {
    match class {
        TensorClass::Master => pyo3::intern!(py, "master").clone().unbind(),
        TensorClass::Derived => pyo3::intern!(py, "derived").clone().unbind(),
        TensorClass::M => pyo3::intern!(py, "m").clone().unbind(),
        TensorClass::V => pyo3::intern!(py, "v").clone().unbind(),
        TensorClass::Buffer => pyo3::intern!(py, "buffer").clone().unbind(),
    }
}

fn intern_dtype(py: Python<'_>, dtype: DType) -> Py<PyString> {
    match dtype {
        DType::F32 => pyo3::intern!(py, "f32").clone().unbind(),
        DType::BF16 => pyo3::intern!(py, "bf16").clone().unbind(),
        DType::F16 => pyo3::intern!(py, "f16").clone().unbind(),
        DType::F64 => pyo3::intern!(py, "f64").clone().unbind(),
        DType::I8 => pyo3::intern!(py, "i8").clone().unbind(),
        DType::U8 => pyo3::intern!(py, "u8").clone().unbind(),
        DType::I16 => pyo3::intern!(py, "i16").clone().unbind(),
        DType::U16 => pyo3::intern!(py, "u16").clone().unbind(),
        DType::I32 => pyo3::intern!(py, "i32").clone().unbind(),
        DType::U32 => pyo3::intern!(py, "u32").clone().unbind(),
        DType::I64 => pyo3::intern!(py, "i64").clone().unbind(),
        DType::U64 => pyo3::intern!(py, "u64").clone().unbind(),
        DType::Bool => pyo3::intern!(py, "bool").clone().unbind(),
    }
}

fn intern_pred_mode(py: Python<'_>, mode: PredMode) -> Py<PyString> {
    match mode {
        PredMode::None => pyo3::intern!(py, "none").clone().unbind(),
        PredMode::SubPrev => pyo3::intern!(py, "sub_prev").clone().unbind(),
        PredMode::SubKeyframe => pyo3::intern!(py, "sub_keyframe").clone().unbind(),
    }
}

enum PyBatchSource {
    PyObj(Py<PyAny>),
    Pinned(TensorBytes),
}

struct PyBatchProvider {
    sources: Vec<PyBatchSource>,
    metas: Vec<TensorBatchMeta>,
    last_py_err: Option<PyErr>,
}

impl BatchTensorProvider for PyBatchProvider {
    fn len(&self) -> usize {
        self.metas.len()
    }

    fn meta(&self, idx: usize) -> &TensorBatchMeta {
        &self.metas[idx]
    }

    fn extract_batch(&mut self, indices: &[usize]) -> chronosdb_core::Result<Vec<TensorBytes>> {
        let mut out: Vec<Option<TensorBytes>> = vec![None; indices.len()];
        let mut need_gil = false;
        for (pos, &idx) in indices.iter().enumerate() {
            match &self.sources[idx] {
                PyBatchSource::Pinned(tb) => {
                    out[pos] = Some(tb.clone());
                }
                PyBatchSource::PyObj(_) => {
                    need_gil = true;
                }
            }
        }
        if !need_gil {
            return Ok(out
                .into_iter()
                .map(|item| item.expect("all batch positions populated"))
                .collect());
        }
        Python::attach(|py| {
            let mut copy_slots: Vec<usize> = Vec::with_capacity(indices.len());
            let mut pinned: Vec<PinnedReadBuffer<'_>> = Vec::with_capacity(indices.len());
            for (pos, &idx) in indices.iter().enumerate() {
                if out[pos].is_some() {
                    continue;
                }
                let PyBatchSource::PyObj(ref py_obj) = self.sources[idx] else {
                    continue;
                };
                let meta = &self.metas[idx];
                let obj = py_obj.bind(py);
                if let Ok(b) = obj.cast::<PyBytes>() {
                    let slice = b.as_bytes();
                    if slice.len() != meta.expected_bytes {
                        self.last_py_err = Some(PyValueError::new_err(format!(
                            "tensor '{}' ({:?}, {:?}, shape={:?}) expected {} bytes, got {}",
                            meta.name,
                            meta.tensor_class,
                            meta.dtype,
                            meta.shape,
                            meta.expected_bytes,
                            slice.len()
                        )));
                        return Err(ChronosError::CorruptBlock(
                            "tensor byte length mismatch".to_string(),
                        ));
                    }
                    out[pos] = Some(TensorBytes::from_shared(PyBytesOwner::from_bound(b)));
                    continue;
                }
                let buf = match acquire_pinned_read_buffer(obj) {
                    Ok(b) => b,
                    Err(e) => {
                        self.last_py_err = Some(e);
                        return Err(ChronosError::InvalidState(
                            "Python buffer extraction failed".to_string(),
                        ));
                    }
                };
                if buf.len() != meta.expected_bytes {
                    self.last_py_err = Some(PyValueError::new_err(format!(
                        "tensor '{}' ({:?}, {:?}, shape={:?}) expected {} bytes, got {}",
                        meta.name,
                        meta.tensor_class,
                        meta.dtype,
                        meta.shape,
                        meta.expected_bytes,
                        buf.len()
                    )));
                    return Err(ChronosError::CorruptBlock(
                        "tensor byte length mismatch".to_string(),
                    ));
                }
                copy_slots.push(pos);
                pinned.push(buf);
            }
            if !pinned.is_empty() {
                let copied = copy_pinned_buffers_parallel(&pinned);
                drop(pinned);
                for (pos, vec) in copy_slots.into_iter().zip(copied) {
                    out[pos] = Some(TensorBytes::from_vec(vec));
                }
            }
            Ok(out
                .into_iter()
                .map(|item| item.expect("all batch positions populated"))
                .collect())
        })
    }
}

struct AsyncSubmitPermit {
    gate: Arc<(Mutex<bool>, Condvar)>,
}

impl AsyncSubmitPermit {
    fn acquire(gate: &Arc<(Mutex<bool>, Condvar)>) -> Self {
        let (lock, cvar) = &**gate;
        let mut busy = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *busy {
            busy = cvar.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy = true;
        Self {
            gate: Arc::clone(gate),
        }
    }
}

impl Drop for AsyncSubmitPermit {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.gate;
        let mut busy = lock.lock().unwrap_or_else(|e| e.into_inner());
        *busy = false;
        cvar.notify_one();
    }
}

/// Unified v2 store handle exposed to Python (`PB-v2-01`).
/// All disk I/O, compression, decompression, hashing, flush, and verification calls release the Python GIL (`py.detach`).
#[pyclass(frozen, name = "PySeriesStore", module = "chronosdb._core")]
pub struct PySeriesStore {
    root_path: PathBuf,
    inner: RwLock<Option<Arc<SeriesStore>>>,
    async_submit_gate: Arc<(Mutex<bool>, Condvar)>,
    staging_pool: RwLock<Option<Arc<StagingPool>>>,
}

impl PySeriesStore {
    fn get_inner(&self) -> PyResult<Arc<SeriesStore>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| crate::ChronosStateError::new_err("SeriesStore lock poisoned"))?;
        guard
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| crate::ChronosStateError::new_err("SeriesStore is closed"))
    }

    fn tensor_inputs_to_py(
        py: Python<'_>,
        tensors: Vec<TensorInput>,
    ) -> PyResult<Vec<RawTensorTuple>> {
        let mut out = Vec::with_capacity(tensors.len());
        for t in tensors {
            let class_s = intern_tensor_class(py, t.tensor_class);
            let dt_s = intern_dtype(py, t.dtype);
            let arr = bytes_to_numpy(py, t.data, t.dtype, &t.shape)?;
            out.push((t.name, class_s, dt_s, t.shape, arr));
        }
        Ok(out)
    }

    fn step_data_to_py(py: Python<'_>, step: StepData) -> PyResult<RawStepTuple> {
        let tensors = Self::tensor_inputs_to_py(py, step.tensors)?;
        let mut smalls = Vec::with_capacity(step.small_records.len());
        for s in step.small_records {
            smalls.push((s.name, PyBytes::new(py, &s.data).unbind()));
        }
        Ok((tensors, smalls))
    }

    fn summary_to_py(py: Python<'_>, s: &TensorSummary) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "step_id"), s.step_id)?;
        d.set_item(pyo3::intern!(py, "tensor_id"), s.tensor_id)?;
        d.set_item(pyo3::intern!(py, "flags"), s.flags)?;
        d.set_item(
            pyo3::intern!(py, "has_m"),
            (s.flags & SUMMARY_FLAG_HAS_M) != 0,
        )?;
        d.set_item(
            pyo3::intern!(py, "has_v"),
            (s.flags & SUMMARY_FLAG_HAS_V) != 0,
        )?;
        d.set_item(
            pyo3::intern!(py, "has_upd_ref"),
            (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0,
        )?;
        d.set_item(
            pyo3::intern!(py, "has_neg_v"),
            (s.flags & SUMMARY_FLAG_HAS_NEG_V) != 0,
        )?;
        if (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0 && s.upd_ref_step != u64::MAX {
            d.set_item(pyo3::intern!(py, "upd_ref_step"), Some(s.upd_ref_step))?;
        } else {
            d.set_item(pyo3::intern!(py, "upd_ref_step"), None::<u64>)?;
        }
        d.set_item(pyo3::intern!(py, "w_norm"), s.w_norm)?;
        d.set_item(pyo3::intern!(py, "m_norm"), s.m_norm)?;
        d.set_item(pyo3::intern!(py, "m_absmax"), s.m_absmax)?;
        d.set_item(pyo3::intern!(py, "v_min"), s.v_min)?;
        d.set_item(pyo3::intern!(py, "v_max"), s.v_max)?;
        d.set_item(pyo3::intern!(py, "upd_norm"), s.upd_norm)?;
        d.set_item(pyo3::intern!(py, "upd_ratio"), s.upd_ratio)?;
        d.set_item(pyo3::intern!(py, "nonfinite"), s.nonfinite)?;
        d.set_item(pyo3::intern!(py, "v_zeros"), s.v_zeros)?;
        d.set_item(pyo3::intern!(py, "v_hist"), u32_hist_to_numpy(py, s.v_hist)?)?;
        Ok(d.unbind())
    }

    fn parse_cache_budget(obj: &Bound<'_, PyAny>) -> PyResult<CacheBudget> {
        if let Ok(s) = obj.extract::<String>() {
            if s.eq_ignore_ascii_case("auto") {
                return Ok(CacheBudget::Auto);
            }
            return Err(PyValueError::new_err(format!(
                "invalid max_exact_prev_cache_bytes string {s:?}; expected 'auto' or non-negative integer bytes"
            )));
        }
        if obj.is_instance_of::<pyo3::types::PyBool>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "max_exact_prev_cache_bytes must be int or 'auto', not bool",
            ));
        }
        if let Ok(v) = obj.extract::<i128>() {
            if v < 0 {
                return Err(PyValueError::new_err(
                    "max_exact_prev_cache_bytes must be >= 0 or 'auto'",
                ));
            }
            let bytes = usize::try_from(v).map_err(|_| {
                PyValueError::new_err("max_exact_prev_cache_bytes overflows usize")
            })?;
            return Ok(CacheBudget::Bytes(bytes));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "max_exact_prev_cache_bytes must be non-negative int or 'auto'",
        ))
    }

    fn warning_skip_prefixes(py: Python<'_>) -> Option<Bound<'_, PyTuple>> {
        static WARNING_SKIP_PREFIXES: PyOnceLock<Option<Py<PyTuple>>> = PyOnceLock::new();
        let cached = WARNING_SKIP_PREFIXES.get_or_init(py, || {
            let pkg = py.import(pyo3::intern!(py, "chronosdb")).ok()?;
            let file_attr = pkg.getattr(pyo3::intern!(py, "__file__")).ok()?;
            let file_str: String = file_attr.extract().ok()?;
            let parent = std::path::Path::new(&file_str).parent()?;
            let mut prefix = parent.to_string_lossy().into_owned();
            if !prefix.ends_with(std::path::MAIN_SEPARATOR) {
                prefix.push(std::path::MAIN_SEPARATOR);
            }
            PyTuple::new(py, [prefix]).ok().map(Bound::unbind)
        });
        cached.as_ref().map(|t| t.bind(py).clone())
    }

    fn emit_warnings_vec(py: Python<'_>, pending: Vec<ConfigWarning>) -> PyResult<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let warnings_mod = py.import(pyo3::intern!(py, "warnings"))?;
        let warn_fn = warnings_mod.getattr(pyo3::intern!(py, "warn"))?;
        let cfg_cls = py.get_type::<crate::ChronosConfigWarning>();
        let res_cls = py.get_type::<pyo3::exceptions::PyResourceWarning>();
        let skip_prefixes = Self::warning_skip_prefixes(py);
        let kwargs = if let Some(ref prefixes) = skip_prefixes {
            let kw = PyDict::new(py);
            kw.set_item(pyo3::intern!(py, "skip_file_prefixes"), prefixes)?;
            Some(kw)
        } else {
            None
        };
        for w in pending {
            let msg = format!("[{}] {} Recommended: {}", w.code, w.message, w.recommended_action);
            let cls = match w.severity {
                WarningSeverity::Config => cfg_cls.as_any(),
                WarningSeverity::Resource => res_cls.as_any(),
            };
            if let Some(ref kw) = kwargs {
                warn_fn.call((msg, cls), Some(kw))?;
            } else {
                warn_fn.call1((msg, cls, 2))?;
            }
        }
        Ok(())
    }

    fn parse_optimize_preset(preset: &str) -> PyResult<OptimizePreset> {
        if preset.eq_ignore_ascii_case("auto_knee") {
            Ok(OptimizePreset::AutoKnee)
        } else if preset.eq_ignore_ascii_case("min_storage") {
            Ok(OptimizePreset::MinStorage)
        } else if preset.eq_ignore_ascii_case("fast_restore") {
            Ok(OptimizePreset::FastRestore)
        } else {
            Err(PyValueError::new_err(format!(
                "invalid optimize preset {preset:?}; expected 'auto_knee', 'min_storage', or 'fast_restore'"
            )))
        }
    }

    fn optimize_report_to_py(py: Python<'_>, rep: &OptimizeReport) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "optimized_steps"), rep.optimized_steps)?;
        d.set_item(
            pyo3::intern!(py, "preserved_analytics_steps"),
            rep.preserved_analytics_steps,
        )?;
        d.set_item(pyo3::intern!(py, "optimized_tensors"), rep.optimized_tensors)?;
        d.set_item(pyo3::intern!(py, "reused_raw_blocks"), rep.reused_raw_blocks)?;
        d.set_item(
            pyo3::intern!(py, "patched_header_blocks"),
            rep.patched_header_blocks,
        )?;
        d.set_item(pyo3::intern!(py, "reencoded_blocks"), rep.reencoded_blocks)?;
        d.set_item(pyo3::intern!(py, "striped_tensors"), rep.striped_tensors)?;
        d.set_item(
            pyo3::intern!(py, "peak_open_bucket_fds"),
            rep.peak_open_bucket_fds,
        )?;
        d.set_item(
            pyo3::intern!(py, "selected_max_depth"),
            rep.selected_max_depth,
        )?;
        d.set_item(pyo3::intern!(py, "bytes_before"), rep.bytes_before)?;
        d.set_item(pyo3::intern!(py, "bytes_after"), rep.bytes_after)?;
        Ok(d.unbind())
    }
}

#[pymethods]
impl PySeriesStore {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        schema=None,
        segment_steps=16,
        max_chain_depth=DEFAULT_MAX_CHAIN_DEPTH,
        exact_zstd_level=3,
        fast_ingest=false,
        view_enabled=true,
        view_block_elems=65536,
        view_keyframe=16,
        view_zstd_level=1,
        tau_f32=1e-3,
        tau_bf16=5e-3,
        tau_f16=1e-3,
        view_dtype_mask=VIEW_DTYPE_MASK_F32,
        max_view_cache_bytes=DEFAULT_MAX_VIEW_CACHE_BYTES,
        max_exact_prev_cache_bytes=None,
        segment_max_bytes=DEFAULT_SEGMENT_MAX_BYTES,
        direct_segment_threshold_bytes=DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES,
        min_delta_savings_pct=DEFAULT_MIN_DELTA_SAVINGS_PCT,
        m_max_chain_depth=0,
        max_keyframe_span=DEFAULT_MAX_KEYFRAME_SPAN,
        async_staging_pool_bytes=DEFAULT_ASYNC_STAGING_POOL_BYTES,
        async_staging_pressure_relief=DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
        async_staging_min_avail_bytes=DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES,
        async_staging_min_avail_pct=DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
        delta_batch_steps=DEFAULT_DELTA_BATCH_STEPS,
        early_batch_reset=true,
        auto_prune_keep_steps=None,
        auto_prune_keep_views=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        py: Python<'_>,
        path: PathBuf,
        schema: Option<Vec<SchemaTuple>>,
        segment_steps: u32,
        max_chain_depth: u8,
        exact_zstd_level: u8,
        fast_ingest: bool,
        view_enabled: bool,
        view_block_elems: u32,
        view_keyframe: u32,
        view_zstd_level: u8,
        tau_f32: f32,
        tau_bf16: f32,
        tau_f16: f32,
        view_dtype_mask: u8,
        max_view_cache_bytes: usize,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: u64,
        direct_segment_threshold_bytes: u64,
        min_delta_savings_pct: u8,
        m_max_chain_depth: u8,
        max_keyframe_span: u32,
        async_staging_pool_bytes: usize,
        async_staging_pressure_relief: bool,
        async_staging_min_avail_bytes: u64,
        async_staging_min_avail_pct: u8,
        delta_batch_steps: u32,
        early_batch_reset: bool,
        auto_prune_keep_steps: Option<u32>,
        auto_prune_keep_views: bool,
    ) -> PyResult<Self> {
        let mut parsed_schemas: Vec<(String, TensorClass, DType, Vec<u64>)> = Vec::new();
        if let Some(items) = schema {
            parsed_schemas.reserve(items.len());
            for (name, class_s, dtype_s, shape) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("schema tensor name cannot be empty"));
                }
                let tc = parse_tensor_class(&class_s)?;
                let dt = parse_dtype(&dtype_s)?;
                parsed_schemas.push((name, tc, dt, shape));
            }
        }

        let exact_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Self::parse_cache_budget(obj)?,
            None => CacheBudget::Auto,
        };
        let legacy_exact_bytes = match exact_budget {
            CacheBudget::Bytes(b) => b,
            CacheBudget::Auto => DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
        };

        let view_cfg = ViewConfig {
            enabled: view_enabled,
            block_elems: view_block_elems,
            view_keyframe,
            zstd_level: view_zstd_level,
            tau_f32,
            tau_bf16,
            tau_f16,
            dtype_mask: view_dtype_mask,
        };
        let cfg = SeriesConfig {
            segment_steps,
            delta_batch_steps,
            early_batch_reset,
            auto_prune_keep_steps,
            auto_prune_keep_views,
            segment_max_bytes,
            direct_segment_threshold_bytes,
            max_chain_depth,
            m_max_chain_depth,
            min_delta_savings_pct,
            max_keyframe_span,
            exact_zstd_level,
            fast_ingest,
            predictor_policy: chronosdb_core::PredictorPolicy::Sampled,
            view: view_cfg,
            max_view_cache_bytes,
            exact_cache_budget: exact_budget,
            max_exact_prev_cache_bytes: legacy_exact_bytes,
            async_staging_pool_bytes,
            async_staging_pressure_relief,
            async_staging_min_avail_bytes,
            async_staging_min_avail_pct,
        };

        let dir = path;
        let (store, pending) = py
            .detach(|| -> chronosdb_core::Result<(SeriesStore, Vec<ConfigWarning>)> {
                let s = SeriesStore::create_with_schema(&dir, cfg, &parsed_schemas)?;
                let pending = s.drain_pending_warnings();
                Ok((s, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;

        let staging_pool = if async_staging_pool_bytes > 0 {
            Some(Arc::new(StagingPool::new(StagingPoolConfig {
                max_bytes: async_staging_pool_bytes,
                pressure_relief: async_staging_pressure_relief,
                min_avail_bytes: async_staging_min_avail_bytes,
                min_avail_pct: async_staging_min_avail_pct,
            })))
        } else {
            None
        };

        Ok(Self {
            root_path: dir,
            inner: RwLock::new(Some(Arc::new(store))),
            async_submit_gate: Arc::new((Mutex::new(false), Condvar::new())),
            staging_pool: RwLock::new(staging_pool),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        fast_ingest=None,
        max_view_cache_bytes=None,
        max_exact_prev_cache_bytes=None,
        segment_max_bytes=None,
        direct_segment_threshold_bytes=None,
        min_delta_savings_pct=None,
        m_max_chain_depth=None,
        max_keyframe_span=None,
        async_staging_pool_bytes=None,
        async_staging_pressure_relief=None,
        async_staging_min_avail_bytes=None,
        async_staging_min_avail_pct=None,
        early_batch_reset=None,
        auto_prune_keep_steps=None,
        disable_auto_prune=false,
        auto_prune_keep_views=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        py: Python<'_>,
        path: PathBuf,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: Option<u64>,
        direct_segment_threshold_bytes: Option<u64>,
        min_delta_savings_pct: Option<u8>,
        m_max_chain_depth: Option<u8>,
        max_keyframe_span: Option<u32>,
        async_staging_pool_bytes: Option<usize>,
        async_staging_pressure_relief: Option<bool>,
        async_staging_min_avail_bytes: Option<u64>,
        async_staging_min_avail_pct: Option<u8>,
        early_batch_reset: Option<bool>,
        auto_prune_keep_steps: Option<u32>,
        disable_auto_prune: bool,
        auto_prune_keep_views: Option<bool>,
    ) -> PyResult<Self> {
        if disable_auto_prune && auto_prune_keep_steps.is_some() {
            return Err(PyValueError::new_err(
                "cannot specify both auto_prune_keep_steps and disable_auto_prune=True",
            ));
        }
        let ap_override: Option<Option<u32>> = if disable_auto_prune {
            Some(None)
        } else {
            auto_prune_keep_steps.map(Some)
        };
        let parsed_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Some(Self::parse_cache_budget(obj)?),
            None => None,
        };
        let dir = path;
        let (store, pending) = py
            .detach(|| -> chronosdb_core::Result<(SeriesStore, Vec<ConfigWarning>)> {
                let s = SeriesStore::open(&dir, fast_ingest)?;
                if max_view_cache_bytes.is_some()
                    || parsed_budget.is_some()
                    || segment_max_bytes.is_some()
                    || direct_segment_threshold_bytes.is_some()
                    || min_delta_savings_pct.is_some()
                    || m_max_chain_depth.is_some()
                    || max_keyframe_span.is_some()
                {
                    s.configure_runtime_v2(
                        fast_ingest,
                        max_view_cache_bytes,
                        parsed_budget,
                        segment_max_bytes,
                        direct_segment_threshold_bytes,
                        min_delta_savings_pct,
                        m_max_chain_depth,
                        max_keyframe_span,
                    )?;
                }
                if async_staging_pool_bytes.is_some()
                    || async_staging_pressure_relief.is_some()
                    || async_staging_min_avail_bytes.is_some()
                    || async_staging_min_avail_pct.is_some()
                {
                    s.configure_async_staging(
                        async_staging_pool_bytes,
                        async_staging_pressure_relief,
                        async_staging_min_avail_bytes,
                        async_staging_min_avail_pct,
                    )?;
                }
                if early_batch_reset.is_some()
                    || ap_override.is_some()
                    || auto_prune_keep_views.is_some()
                {
                    s.configure_batch_policy(
                        early_batch_reset,
                        ap_override,
                        auto_prune_keep_views,
                    )?;
                }
                let pending = s.drain_pending_warnings();
                Ok((s, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;

        let staging_pool = match async_staging_pool_bytes {
            Some(pool_bytes) if pool_bytes > 0 => Some(Arc::new(StagingPool::new(StagingPoolConfig {
                max_bytes: pool_bytes,
                pressure_relief: async_staging_pressure_relief
                    .unwrap_or(DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF),
                min_avail_bytes: async_staging_min_avail_bytes
                    .unwrap_or(DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES),
                min_avail_pct: async_staging_min_avail_pct
                    .unwrap_or(DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT),
            }))),
            _ => None,
        };

        Ok(Self {
            root_path: dir,
            inner: RwLock::new(Some(Arc::new(store))),
            async_submit_gate: Arc::new((Mutex::new(false), Condvar::new())),
            staging_pool: RwLock::new(staging_pool),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        fast_ingest=None,
        max_view_cache_bytes=None,
        max_exact_prev_cache_bytes=None,
        segment_max_bytes=None,
        direct_segment_threshold_bytes=None,
        min_delta_savings_pct=None,
        m_max_chain_depth=None,
        max_keyframe_span=None,
        async_staging_pool_bytes=None,
        async_staging_pressure_relief=None,
        async_staging_min_avail_bytes=None,
        async_staging_min_avail_pct=None,
        early_batch_reset=None,
        auto_prune_keep_steps=None,
        disable_auto_prune=false,
        auto_prune_keep_views=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn open_recover(
        py: Python<'_>,
        path: PathBuf,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: Option<u64>,
        direct_segment_threshold_bytes: Option<u64>,
        min_delta_savings_pct: Option<u8>,
        m_max_chain_depth: Option<u8>,
        max_keyframe_span: Option<u32>,
        async_staging_pool_bytes: Option<usize>,
        async_staging_pressure_relief: Option<bool>,
        async_staging_min_avail_bytes: Option<u64>,
        async_staging_min_avail_pct: Option<u8>,
        early_batch_reset: Option<bool>,
        auto_prune_keep_steps: Option<u32>,
        disable_auto_prune: bool,
        auto_prune_keep_views: Option<bool>,
    ) -> PyResult<(Self, Py<PyDict>)> {
        if disable_auto_prune && auto_prune_keep_steps.is_some() {
            return Err(PyValueError::new_err(
                "cannot specify both auto_prune_keep_steps and disable_auto_prune=True",
            ));
        }
        let ap_override: Option<Option<u32>> = if disable_auto_prune {
            Some(None)
        } else {
            auto_prune_keep_steps.map(Some)
        };
        let parsed_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Some(Self::parse_cache_budget(obj)?),
            None => None,
        };
        let dir = path;
        let (store, rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(SeriesStore, _, Vec<ConfigWarning>)> {
                let (s, rep) = SeriesStore::open_recover(&dir, fast_ingest)?;
                if max_view_cache_bytes.is_some()
                    || parsed_budget.is_some()
                    || segment_max_bytes.is_some()
                    || direct_segment_threshold_bytes.is_some()
                    || min_delta_savings_pct.is_some()
                    || m_max_chain_depth.is_some()
                    || max_keyframe_span.is_some()
                {
                    s.configure_runtime_v2(
                        fast_ingest,
                        max_view_cache_bytes,
                        parsed_budget,
                        segment_max_bytes,
                        direct_segment_threshold_bytes,
                        min_delta_savings_pct,
                        m_max_chain_depth,
                        max_keyframe_span,
                    )?;
                }
                if async_staging_pool_bytes.is_some()
                    || async_staging_pressure_relief.is_some()
                    || async_staging_min_avail_bytes.is_some()
                    || async_staging_min_avail_pct.is_some()
                {
                    s.configure_async_staging(
                        async_staging_pool_bytes,
                        async_staging_pressure_relief,
                        async_staging_min_avail_bytes,
                        async_staging_min_avail_pct,
                    )?;
                }
                if early_batch_reset.is_some()
                    || ap_override.is_some()
                    || auto_prune_keep_views.is_some()
                {
                    s.configure_batch_policy(
                        early_batch_reset,
                        ap_override,
                        auto_prune_keep_views,
                    )?;
                }
                let pending = s.drain_pending_warnings();
                Ok((s, rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;

        let staging_pool = match async_staging_pool_bytes {
            Some(pool_bytes) if pool_bytes > 0 => Some(Arc::new(StagingPool::new(StagingPoolConfig {
                max_bytes: pool_bytes,
                pressure_relief: async_staging_pressure_relief
                    .unwrap_or(DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF),
                min_avail_bytes: async_staging_min_avail_bytes
                    .unwrap_or(DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES),
                min_avail_pct: async_staging_min_avail_pct
                    .unwrap_or(DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT),
            }))),
            _ => None,
        };

        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "used_prev_manifest"), rep.used_prev_manifest)?;
        d.set_item(
            pyo3::intern!(py, "recovered_wal_steps"),
            rep.recovered_wal_steps,
        )?;
        d.set_item(
            pyo3::intern!(py, "deduplicated_wal_steps"),
            rep.deduplicated_wal_steps,
        )?;
        d.set_item(
            pyo3::intern!(py, "truncated_wal_tail_bytes"),
            rep.truncated_wal_tail_bytes,
        )?;
        d.set_item(
            pyo3::intern!(py, "cleaned_temp_files"),
            rep.cleaned_temp_files,
        )?;

        Ok((
            Self {
                root_path: dir,
                inner: RwLock::new(Some(Arc::new(store))),
                async_submit_gate: Arc::new((Mutex::new(false), Condvar::new())),
                staging_pool: RwLock::new(staging_pool),
            },
            d.unbind(),
        ))
    }

    #[getter]
    pub fn path(&self) -> String {
        self.root_path.to_string_lossy().into_owned()
    }

    #[getter]
    pub fn closed(&self) -> bool {
        self.inner.read().map(|g| g.is_none()).unwrap_or(true)
    }

    pub fn close(&self, py: Python<'_>) -> PyResult<()> {
        let store_opt = {
            let mut guard = self
                .inner
                .write()
                .map_err(|_| crate::ChronosStateError::new_err("SeriesStore lock poisoned"))?;
            guard.take()
        };
        let pool_opt = self
            .staging_pool
            .write()
            .ok()
            .and_then(|mut g| g.take());
        let Some(store) = store_opt else {
            if let Some(pool) = pool_opt {
                py.detach(|| pool.close_and_clear());
            }
            return Ok(());
        };
        let (res, pending) = py.detach(move || {
            let res = store.wait_async();
            let pending = if res.is_ok() {
                store.drain_pending_warnings()
            } else {
                Vec::new()
            };
            drop(store);
            if let Some(pool) = pool_opt {
                pool.close_and_clear();
            }
            (res, pending)
        });
        res.map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Ok(())
    }

    pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (exc_type=None, exc_value=None, traceback=None))]
    pub fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        exc_value: Option<&Bound<'_, PyAny>>,
        traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let _ = (exc_type, exc_value, traceback);
        self.close(py)?;
        Ok(false)
    }

    pub fn step_ids(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let store = self.get_inner()?;
        Ok(py.detach(|| store.step_ids()))
    }

    pub fn analytics_step_ids(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let store = self.get_inner()?;
        Ok(py.detach(|| store.analytics_step_ids()))
    }

    pub fn batch_policy(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let snap = py.detach(|| store.batch_policy_snapshot());
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "delta_batch_steps"), snap.delta_batch_steps)?;
        d.set_item(pyo3::intern!(py, "early_batch_reset"), snap.early_batch_reset)?;
        d.set_item(
            pyo3::intern!(py, "auto_prune_keep_steps"),
            snap.auto_prune_keep_steps,
        )?;
        d.set_item(
            pyo3::intern!(py, "auto_prune_keep_views"),
            snap.auto_prune_keep_views,
        )?;
        d.set_item(pyo3::intern!(py, "current_batch_id"), snap.current_batch_id)?;
        d.set_item(pyo3::intern!(py, "steps_in_batch"), snap.steps_in_batch)?;
        d.set_item(
            pyo3::intern!(py, "batch_anchor_step_id"),
            snap.batch_anchor_step_id,
        )?;
        d.set_item(
            pyo3::intern!(py, "force_next_batch_reset"),
            snap.force_next_batch_reset,
        )?;
        d.set_item(pyo3::intern!(py, "max_chain_depth"), snap.max_chain_depth)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (
        early_batch_reset=None,
        auto_prune_keep_steps=None,
        disable_auto_prune=false,
        auto_prune_keep_views=None,
    ))]
    pub fn configure_batch_policy(
        &self,
        py: Python<'_>,
        early_batch_reset: Option<bool>,
        auto_prune_keep_steps: Option<u32>,
        disable_auto_prune: bool,
        auto_prune_keep_views: Option<bool>,
    ) -> PyResult<()> {
        if disable_auto_prune && auto_prune_keep_steps.is_some() {
            return Err(PyValueError::new_err(
                "cannot specify both auto_prune_keep_steps and disable_auto_prune=True",
            ));
        }
        let ap_override: Option<Option<u32>> = if disable_auto_prune {
            Some(None)
        } else {
            auto_prune_keep_steps.map(Some)
        };
        let store = self.get_inner()?;
        let pending = py
            .detach(|| -> chronosdb_core::Result<Vec<ConfigWarning>> {
                store.configure_batch_policy(
                    early_batch_reset,
                    ap_override,
                    auto_prune_keep_views,
                )?;
                Ok(store.drain_pending_warnings())
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Ok(())
    }

    pub fn segment_ids(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        let store = self.get_inner()?;
        Ok(py.detach(|| store.segment_ids()))
    }

    pub fn wal_step_ids(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let store = self.get_inner()?;
        Ok(py.detach(|| store.wal_step_ids()))
    }

    pub fn schema(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.get_inner()?;
        let manifest = py.detach(|| store.manifest_snapshot());
        let mut out = Vec::with_capacity(manifest.tensors.len());
        for s in &manifest.tensors {
            let d = PyDict::new(py);
            d.set_item(pyo3::intern!(py, "tensor_id"), s.tensor_id)?;
            d.set_item(pyo3::intern!(py, "name"), &s.name)?;
            d.set_item(
                pyo3::intern!(py, "tensor_class"),
                intern_tensor_class(py, s.tensor_class),
            )?;
            d.set_item(pyo3::intern!(py, "dtype"), intern_dtype(py, s.dtype))?;
            d.set_item(pyo3::intern!(py, "shape"), &s.shape)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn view_config(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let vc = py.detach(|| store.manifest_snapshot().view_config);
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "enabled"), vc.enabled)?;
        d.set_item(pyo3::intern!(py, "block_elems"), vc.block_elems)?;
        d.set_item(pyo3::intern!(py, "view_keyframe"), vc.view_keyframe)?;
        d.set_item(pyo3::intern!(py, "zstd_level"), vc.zstd_level)?;
        d.set_item(pyo3::intern!(py, "tau_f32"), vc.tau_f32)?;
        d.set_item(pyo3::intern!(py, "tau_bf16"), vc.tau_bf16)?;
        d.set_item(pyo3::intern!(py, "tau_f16"), vc.tau_f16)?;
        d.set_item(pyo3::intern!(py, "dtype_mask"), vc.dtype_mask)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (step_id, tensors, small_records=None))]
    pub fn ingest_step(
        &self,
        py: Python<'_>,
        step_id: u64,
        tensors: Vec<RawTensorArg<'_>>,
        small_records: Option<Vec<(String, Bound<'_, PyAny>)>>,
    ) -> PyResult<usize> {
        let store = self.get_inner()?;
        let mut metas = Vec::with_capacity(tensors.len());
        let mut sources = Vec::with_capacity(tensors.len());
        for (name, tc_s, dt_s, shape, data_obj) in tensors {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
            if let Ok(sealed) = data_obj.cast::<PySealedPinnedBuffer>() {
                let pinned_owner = sealed.get().take_owner(expected_bytes)?;
                metas.push(TensorBatchMeta {
                    name,
                    tensor_class: tc,
                    dtype: dt,
                    shape,
                    expected_bytes,
                });
                sources.push(PyBatchSource::Pinned(TensorBytes::from_pinned_external(
                    pinned_owner,
                )));
                continue;
            }
            {
                let buf = acquire_pinned_read_buffer(&data_obj)?;
                if buf.len() != expected_bytes {
                    return Err(PyValueError::new_err(format!(
                        "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {}",
                        buf.len()
                    )));
                }
            }
            metas.push(TensorBatchMeta {
                name,
                tensor_class: tc,
                dtype: dt,
                shape,
                expected_bytes,
            });
            sources.push(PyBatchSource::PyObj(data_obj.unbind()));
        }

        let mut parsed_smalls = Vec::new();
        if let Some(items) = small_records {
            parsed_smalls.reserve(items.len());
            for (name, data_obj) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("small_record name cannot be empty"));
                }
                let data = extract_raw_bytes(&data_obj)?;
                parsed_smalls.push(chronosdb_core::SmallRecord {
                    step_id,
                    name,
                    data,
                });
            }
        }

        let mut provider = PyBatchProvider {
            sources,
            metas,
            last_py_err: None,
        };
        let res = py.detach(|| {
            let n = store.ingest_step_streaming(step_id, &mut provider, &parsed_smalls)?;
            let pending = store.drain_pending_warnings();
            Ok((n, pending))
        });
        let (bytes_written, pending) = match res {
            Ok(ok) => ok,
            Err(core_err) => {
                if let Some(py_err) = provider.last_py_err.take() {
                    return Err(py_err);
                }
                return Err(map_chronos_err(core_err));
            }
        };
        Self::emit_warnings_vec(py, pending)?;
        Ok(bytes_written)
    }

    #[pyo3(signature = (step_id, tensors, small_records=None))]
    pub fn ingest_step_async(
        &self,
        py: Python<'_>,
        step_id: u64,
        tensors: Vec<RawTensorArg<'_>>,
        small_records: Option<Vec<(String, Bound<'_, PyAny>)>>,
    ) -> PyResult<()> {
        // C4: Serialize concurrent callers BEFORE copying any snapshot buffers, acquiring
        // the gate strictly outside the GIL (`async_submit_gate -> GIL` lock order).
        let _permit = py.detach(|| AsyncSubmitPermit::acquire(&self.async_submit_gate));
        let store = self.get_inner()?;
        let pending = py
            .detach(|| -> chronosdb_core::Result<Vec<ConfigWarning>> {
                store.wait_async()?;
                Ok(store.try_drain_pending_warnings())
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;

        let pool_opt = self
            .staging_pool
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(Arc::clone));

        let n_tensors = tensors.len();
        let mut metas = Vec::with_capacity(n_tensors);
        let mut payloads: Vec<Option<TensorBytes>> = vec![None; n_tensors];
        let mut copy_slots: Vec<usize> = Vec::with_capacity(n_tensors);
        let mut pinned: Vec<PinnedReadBuffer<'_>> = Vec::with_capacity(n_tensors);

        for (pos, (name, tc_s, dt_s, shape, data_obj)) in tensors.into_iter().enumerate() {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
            if let Ok(b) = data_obj.cast::<PyBytes>() {
                let len = b.as_bytes().len();
                if len != expected_bytes {
                    return Err(PyValueError::new_err(format!(
                        "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {len}"
                    )));
                }
                metas.push((name, tc, dt, shape));
                payloads[pos] = Some(TensorBytes::from_shared(PyBytesOwner::from_bound(b)));
                continue;
            }
            if let Ok(sealed) = data_obj.cast::<PySealedPinnedBuffer>() {
                let pinned_owner = sealed.get().take_owner(expected_bytes)?;
                metas.push((name, tc, dt, shape));
                payloads[pos] = Some(TensorBytes::from_pinned_external(pinned_owner));
                continue;
            }
            let buf = acquire_pinned_read_buffer(&data_obj)?;
            if buf.len() != expected_bytes {
                return Err(PyValueError::new_err(format!(
                    "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {}",
                    buf.len()
                )));
            }
            metas.push((name, tc, dt, shape));
            copy_slots.push(pos);
            pinned.push(buf);
        }

        if !pinned.is_empty() {
            let copied = copy_pinned_buffers_parallel_into_payloads(&pinned, pool_opt.as_deref());
            drop(pinned);
            for (pos, payload) in copy_slots.into_iter().zip(copied) {
                payloads[pos] = Some(payload);
            }
        }

        let parsed_tensors: Vec<SharedTensorInput> = metas
            .into_iter()
            .zip(payloads)
            .map(|((name, tensor_class, dtype, shape), data_opt)| SharedTensorInput {
                name,
                tensor_class,
                dtype,
                shape,
                data: data_opt.expect("all tensor payloads populated"),
            })
            .collect();

        let mut parsed_smalls = Vec::new();
        if let Some(items) = small_records {
            parsed_smalls.reserve(items.len());
            for (name, data_obj) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("small_record name cannot be empty"));
                }
                let data = extract_raw_bytes(&data_obj)?;
                parsed_smalls.push(chronosdb_core::SmallRecord {
                    step_id,
                    name,
                    data,
                });
            }
        }

        py.detach(move || store.ingest_step_async_shared(step_id, parsed_tensors, parsed_smalls))
            .map_err(map_chronos_err)?;
        Ok(())
    }

    #[pyo3(signature = (step_id, path, entries, small_records=None))]
    pub fn ingest_file_ranges(
        &self,
        py: Python<'_>,
        step_id: u64,
        path: PathBuf,
        entries: Vec<(String, String, String, Vec<u64>, u64, usize)>,
        small_records: Option<Vec<(String, Bound<'_, PyAny>)>>,
    ) -> PyResult<usize> {
        let store = self.get_inner()?;
        let mut specs = Vec::with_capacity(entries.len());
        for (name, tc_s, dt_s, shape, file_offset, expected_len) in entries {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
            if expected_len != expected_bytes {
                return Err(PyValueError::new_err(format!(
                    "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {expected_len}"
                )));
            }
            specs.push(FileRangeSpec {
                meta: TensorBatchMeta {
                    name,
                    tensor_class: tc,
                    dtype: dt,
                    shape,
                    expected_bytes,
                },
                file_offset,
            });
        }

        let mut parsed_smalls = Vec::new();
        if let Some(items) = small_records {
            parsed_smalls.reserve(items.len());
            for (name, data_obj) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("small_record name cannot be empty"));
                }
                let data = extract_raw_bytes(&data_obj)?;
                parsed_smalls.push(chronosdb_core::SmallRecord {
                    step_id,
                    name,
                    data,
                });
            }
        }

        let (bytes_written, pending) = py
            .detach(|| -> chronosdb_core::Result<(usize, Vec<ConfigWarning>)> {
                let n = store.ingest_step_from_file_ranges(step_id, &path, specs, &parsed_smalls)?;
                let pending = store.drain_pending_warnings();
                Ok((n, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Ok(bytes_written)
    }

    #[pyo3(signature = (step_id, paths, entries, small_records=None))]
    pub fn ingest_multi_file_ranges(
        &self,
        py: Python<'_>,
        step_id: u64,
        paths: Vec<PathBuf>,
        entries: Vec<MultiFileRangeEntryArg>,
        small_records: Option<Vec<(String, Bound<'_, PyAny>)>>,
    ) -> PyResult<usize> {
        let store = self.get_inner()?;
        let mut specs = Vec::with_capacity(entries.len());
        for (name, tc_s, dt_s, shape, file_idx, file_offset, expected_len) in entries {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            if file_idx >= paths.len() {
                return Err(PyValueError::new_err(format!(
                    "tensor '{name}' file_idx {file_idx} out of range ({} paths)",
                    paths.len()
                )));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
            if expected_len != expected_bytes {
                return Err(PyValueError::new_err(format!(
                    "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {expected_len}"
                )));
            }
            specs.push(MultiFileRangeSpec {
                meta: TensorBatchMeta {
                    name,
                    tensor_class: tc,
                    dtype: dt,
                    shape,
                    expected_bytes,
                },
                file_idx,
                file_offset,
            });
        }

        let mut parsed_smalls = Vec::new();
        if let Some(items) = small_records {
            parsed_smalls.reserve(items.len());
            for (name, data_obj) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("small_record name cannot be empty"));
                }
                let data = extract_raw_bytes(&data_obj)?;
                parsed_smalls.push(chronosdb_core::SmallRecord {
                    step_id,
                    name,
                    data,
                });
            }
        }

        let (bytes_written, pending) = py
            .detach(|| -> chronosdb_core::Result<(usize, Vec<ConfigWarning>)> {
                let n =
                    store.ingest_step_from_multi_file_ranges(step_id, &paths, specs, &parsed_smalls)?;
                let pending = store.drain_pending_warnings();
                Ok((n, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Ok(bytes_written)
    }

    pub fn async_staging_pool_stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let stats = self
            .staging_pool
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|p| p.stats()))
            .unwrap_or_default();
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "max_bytes"), stats.max_bytes)?;
        d.set_item(pyo3::intern!(py, "allocated_bytes"), stats.allocated_bytes)?;
        d.set_item(pyo3::intern!(py, "idle_bytes"), stats.idle_bytes)?;
        d.set_item(pyo3::intern!(py, "hits"), stats.hits)?;
        d.set_item(pyo3::intern!(py, "misses"), stats.misses)?;
        d.set_item(pyo3::intern!(py, "recycled"), stats.recycled)?;
        d.set_item(pyo3::intern!(py, "shed"), stats.shed)?;
        Ok(d.unbind())
    }

    pub fn wait_async(&self, py: Python<'_>) -> PyResult<()> {
        let store = self.get_inner()?;
        let pending = py
            .detach(|| -> chronosdb_core::Result<Vec<ConfigWarning>> {
                store.wait_async()?;
                Ok(store.drain_pending_warnings())
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Ok(())
    }

    pub fn diagnostics(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.get_inner()?;
        let items = py.detach(|| store.diagnostics());
        let mut out = Vec::with_capacity(items.len());
        for w in items {
            let d = PyDict::new(py);
            d.set_item(pyo3::intern!(py, "code"), w.code)?;
            let sev = match w.severity {
                WarningSeverity::Config => pyo3::intern!(py, "config"),
                WarningSeverity::Resource => pyo3::intern!(py, "resource"),
            };
            d.set_item(pyo3::intern!(py, "severity"), sev)?;
            d.set_item(pyo3::intern!(py, "message"), w.message)?;
            d.set_item(
                pyo3::intern!(py, "recommended_action"),
                w.recommended_action,
            )?;
            d.set_item(pyo3::intern!(py, "schema_epoch"), w.schema_epoch)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let m = store.metrics();
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "steps_ingested"), m.steps_ingested)?;
        d.set_item(
            pyo3::intern!(py, "raw_bytes_ingested"),
            m.raw_bytes_ingested,
        )?;
        d.set_item(
            pyo3::intern!(py, "disk_bytes_written"),
            m.disk_bytes_written,
        )?;
        d.set_item(pyo3::intern!(py, "ingest_time_ns"), m.ingest_time_ns)?;
        d.set_item(
            pyo3::intern!(py, "async_wait_time_ns"),
            m.async_wait_time_ns,
        )?;
        d.set_item(pyo3::intern!(py, "flushes"), m.flushes)?;
        d.set_item(pyo3::intern!(py, "flush_time_ns"), m.flush_time_ns)?;
        d.set_item(pyo3::intern!(py, "blocks_keyframe"), m.blocks_keyframe)?;
        d.set_item(pyo3::intern!(py, "blocks_sub_prev"), m.blocks_sub_prev)?;
        d.set_item(
            pyo3::intern!(py, "blocks_sub_keyframe"),
            m.blocks_sub_keyframe,
        )?;
        d.set_item(
            pyo3::intern!(py, "blocks_derived_rne"),
            m.blocks_derived_rne,
        )?;
        d.set_item(pyo3::intern!(py, "exact_cache_hits"), m.exact_cache_hits)?;
        d.set_item(
            pyo3::intern!(py, "exact_cache_misses"),
            m.exact_cache_misses,
        )?;
        d.set_item(
            pyo3::intern!(py, "exact_cache_evictions"),
            m.exact_cache_evictions,
        )?;
        d.set_item(
            pyo3::intern!(py, "exact_cache_used_bytes"),
            m.exact_cache_used_bytes,
        )?;
        d.set_item(
            pyo3::intern!(py, "view_cache_used_bytes"),
            m.view_cache_used_bytes,
        )?;
        d.set_item(pyo3::intern!(py, "steps_read"), m.steps_read)?;
        d.set_item(pyo3::intern!(py, "blocks_decoded"), m.blocks_decoded)?;
        d.set_item(pyo3::intern!(py, "slices_read"), m.slices_read)?;
        Ok(d.unbind())
    }

    pub fn flush(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let store = self.get_inner()?;
        let (meta_opt, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let m = store.flush()?;
                let pending = store.drain_pending_warnings();
                Ok((m, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        match meta_opt {
            None => Ok(None),
            Some(m) => {
                let d = PyDict::new(py);
                d.set_item(pyo3::intern!(py, "segment_id"), m.segment_id)?;
                d.set_item(pyo3::intern!(py, "first_step"), m.first_step)?;
                d.set_item(pyo3::intern!(py, "last_step"), m.last_step)?;
                d.set_item(pyo3::intern!(py, "step_count"), m.step_count)?;
                d.set_item(pyo3::intern!(py, "n_records"), m.n_records)?;
                d.set_item(pyo3::intern!(py, "file_len"), m.file_len)?;
                Ok(Some(d.unbind()))
            }
        }
    }

    pub fn read_step(&self, py: Python<'_>, step_id: u64) -> PyResult<RawStepTuple> {
        let store = self.get_inner()?;
        let (step_data, pending) = py
            .detach(|| -> chronosdb_core::Result<(StepData, Vec<ConfigWarning>)> {
                let mut sd = store.read_step(step_id)?;
                for t in &mut sd.tensors {
                    shrink_if_excess_capacity(&mut t.data);
                }
                let pending = store.drain_pending_warnings();
                Ok((sd, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Self::step_data_to_py(py, step_data)
    }

    #[pyo3(signature = (step_ids, tensor_class=None))]
    pub fn read_weights(
        &self,
        py: Python<'_>,
        step_ids: Vec<u64>,
        tensor_class: Option<&str>,
    ) -> PyResult<Vec<(u64, Vec<RawTensorTuple>)>> {
        let store = self.get_inner()?;
        let tc = match tensor_class {
            Some(s) => Some(parse_tensor_class(s)?),
            None => None,
        };
        let (rows, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let mut rows = store.read_weights_filtered(&step_ids, tc)?;
                for (_, tensors) in &mut rows {
                    for t in tensors {
                        shrink_if_excess_capacity(&mut t.data);
                    }
                }
                let pending = store.drain_pending_warnings();
                Ok((rows, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(rows.len());
        for (sid, tensors) in rows {
            out.push((sid, Self::tensor_inputs_to_py(py, tensors)?));
        }
        Ok(out)
    }

    #[pyo3(signature = (step_ids=None, tensors=None))]
    pub fn read_view(
        &self,
        py: Python<'_>,
        step_ids: Option<Vec<u64>>,
        tensors: Option<Vec<String>>,
    ) -> PyResult<Vec<(u64, Vec<ViewOutputTuple>)>> {
        let store = self.get_inner()?;
        let (rows, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let rows = store.read_view(step_ids.as_deref(), tensors.as_deref())?;
                let pending = store.drain_pending_warnings();
                Ok((rows, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(rows.len());
        for (sid, items) in rows {
            let mut py_items = Vec::with_capacity(items.len());
            for item in items {
                let arr = f32_vec_to_numpy(py, item.data, &item.shape)?;
                py_items.push((item.name, item.tensor_id, item.shape, arr));
            }
            out.push((sid, py_items));
        }
        Ok(out)
    }

    #[pyo3(signature = (step_ids=None, tensors=None))]
    pub fn read_summary(
        &self,
        py: Python<'_>,
        step_ids: Option<Vec<u64>>,
        tensors: Option<Vec<String>>,
    ) -> PyResult<Vec<StepSummariesRow>> {
        let store = self.get_inner()?;
        let (rows, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let rows = store.read_summary(step_ids.as_deref(), tensors.as_deref())?;
                let pending = store.drain_pending_warnings();
                Ok((rows, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(rows.len());
        for (sid, items) in rows {
            let mut py_items = Vec::with_capacity(items.len());
            for (name, sum) in items {
                py_items.push((name, Self::summary_to_py(py, &sum)?));
            }
            out.push((sid, py_items));
        }
        Ok(out)
    }

    #[pyo3(signature = (tensor_name, tensor_class="master", step_ids=None))]
    pub fn read_tensor_trajectory(
        &self,
        py: Python<'_>,
        tensor_name: String,
        tensor_class: &str,
        step_ids: Option<Vec<u64>>,
    ) -> PyResult<Vec<TrajectoryRow>> {
        let store = self.get_inner()?;
        let tc = parse_tensor_class(tensor_class)?;
        let (rows, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let mut rows =
                    store.read_tensor_trajectory(&tensor_name, tc, step_ids.as_deref())?;
                for (_, _, _, data) in &mut rows {
                    shrink_if_excess_capacity(data);
                }
                let pending = store.drain_pending_warnings();
                Ok((rows, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(rows.len());
        for (sid, dt, shape, data) in rows {
            let arr = bytes_to_numpy(py, data, dt, &shape)?;
            out.push((sid, intern_dtype(py, dt), shape, arr));
        }
        Ok(out)
    }

    #[pyo3(signature = (step_id, tensor_name, elem_start, elem_end, tensor_class="master"))]
    pub fn read_tensor_slice(
        &self,
        py: Python<'_>,
        step_id: u64,
        tensor_name: String,
        elem_start: u64,
        elem_end: u64,
        tensor_class: &str,
    ) -> PyResult<(Py<PyString>, Vec<u64>, Py<PyAny>)> {
        let store = self.get_inner()?;
        let tc = parse_tensor_class(tensor_class)?;
        let ((dt, full_shape, data), pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let (dt, full_shape, mut data) =
                    store.read_tensor_slice(step_id, &tensor_name, tc, elem_start, elem_end)?;
                shrink_if_excess_capacity(&mut data);
                let pending = store.drain_pending_warnings();
                Ok(((dt, full_shape, data), pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let slice_elems = elem_end.saturating_sub(elem_start);
        let arr = bytes_to_numpy(py, data, dt, &[slice_elems])?;
        Ok((intern_dtype(py, dt), full_shape, arr))
    }

    pub fn read_small_records(
        &self,
        py: Python<'_>,
        step_id: u64,
    ) -> PyResult<Vec<(String, Py<PyBytes>)>> {
        let store = self.get_inner()?;
        let (records, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let recs = store.read_small_records(step_id)?;
                let pending = store.drain_pending_warnings();
                Ok((recs, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(records.len());
        for s in records {
            out.push((s.name, PyBytes::new(py, &s.data).unbind()));
        }
        Ok(out)
    }

    pub fn list_step_tensors(&self, py: Python<'_>, step_id: u64) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.get_inner()?;
        let (schemas, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let schemas = store.list_step_tensors(step_id)?;
                let pending = store.drain_pending_warnings();
                Ok((schemas, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let mut out = Vec::with_capacity(schemas.len());
        for s in schemas {
            let d = PyDict::new(py);
            d.set_item(pyo3::intern!(py, "tensor_id"), s.tensor_id)?;
            d.set_item(pyo3::intern!(py, "name"), s.name)?;
            d.set_item(
                pyo3::intern!(py, "tensor_class"),
                intern_tensor_class(py, s.tensor_class),
            )?;
            d.set_item(pyo3::intern!(py, "dtype"), intern_dtype(py, s.dtype))?;
            d.set_item(pyo3::intern!(py, "shape"), s.shape)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn read_tensors(
        &self,
        py: Python<'_>,
        step_id: u64,
        keys: Vec<(String, String)>,
    ) -> PyResult<Vec<RawTensorTuple>> {
        let store = self.get_inner()?;
        let mut parsed_keys = Vec::with_capacity(keys.len());
        for (name, tc_s) in keys {
            parsed_keys.push((name, parse_tensor_class(&tc_s)?));
        }
        let (tensors, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let mut tensors = store.read_tensors(step_id, &parsed_keys)?;
                for t in &mut tensors {
                    shrink_if_excess_capacity(&mut t.data);
                }
                let pending = store.drain_pending_warnings();
                Ok((tensors, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Self::tensor_inputs_to_py(py, tensors)
    }

    #[pyo3(signature = (step_id, tensor_name, offsets, lengths, tensor_class="master"))]
    pub fn read_tensor_nd_slice(
        &self,
        py: Python<'_>,
        step_id: u64,
        tensor_name: String,
        offsets: Vec<u64>,
        lengths: Vec<u64>,
        tensor_class: &str,
    ) -> PyResult<(Py<PyString>, Vec<u64>, Py<PyAny>)> {
        let store = self.get_inner()?;
        let tc = parse_tensor_class(tensor_class)?;
        let ((dt, sl_shape, data), pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let (dt, sl_shape, mut data) = store.read_tensor_nd_slice(
                    step_id,
                    &tensor_name,
                    tc,
                    &offsets,
                    &lengths,
                )?;
                shrink_if_excess_capacity(&mut data);
                let pending = store.drain_pending_warnings();
                Ok(((dt, sl_shape, data), pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let arr = bytes_to_numpy(py, data, dt, &sl_shape)?;
        Ok((intern_dtype(py, dt), sl_shape, arr))
    }

    pub fn prune_steps(&self, py: Python<'_>, keep_step_ids: Vec<u64>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let (rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let rep = store.prune_steps(&keep_step_ids)?;
                let pending = store.drain_pending_warnings();
                Ok((rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "kept_steps"), rep.kept_steps)?;
        d.set_item(pyo3::intern!(py, "removed_steps"), rep.removed_steps)?;
        d.set_item(pyo3::intern!(py, "rebased_blocks"), rep.rebased_blocks)?;
        d.set_item(pyo3::intern!(py, "rebased_views"), rep.rebased_views)?;
        d.set_item(
            pyo3::intern!(py, "rewritten_segments"),
            rep.rewritten_segments,
        )?;
        d.set_item(pyo3::intern!(py, "removed_segments"), rep.removed_segments)?;
        d.set_item(pyo3::intern!(py, "bytes_rewritten"), rep.bytes_rewritten)?;
        d.set_item(pyo3::intern!(py, "bytes_reclaimed"), rep.bytes_reclaimed)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (step_ids, out_path, weights=None, tensor_class="derived"))]
    pub fn average_steps(
        &self,
        py: Python<'_>,
        step_ids: Vec<u64>,
        out_path: PathBuf,
        weights: Option<Vec<f64>>,
        tensor_class: &str,
    ) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let tc = parse_tensor_class(tensor_class)?;
        let (rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let rep =
                    store.average_steps_to_safetensors(&step_ids, weights.as_deref(), tc, &out_path)?;
                let pending = store.drain_pending_warnings();
                Ok((rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "n_steps"), rep.n_steps)?;
        d.set_item(pyo3::intern!(py, "n_tensors"), rep.n_tensors)?;
        d.set_item(pyo3::intern!(py, "output_bytes"), rep.output_bytes)?;
        Ok(d.unbind())
    }

    pub fn verify(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let (rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let rep = store.verify()?;
                let pending = store.drain_pending_warnings();
                Ok((rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "n_segments"), rep.n_segments)?;
        d.set_item(pyo3::intern!(py, "n_wal_steps"), rep.n_wal_steps)?;
        d.set_item(pyo3::intern!(py, "n_steps"), rep.n_steps)?;
        d.set_item(
            pyo3::intern!(py, "verified_summaries"),
            rep.verified_summaries,
        )?;
        d.set_item(pyo3::intern!(py, "verified_views"), rep.verified_views)?;
        d.set_item(pyo3::intern!(py, "verified_blocks"), rep.verified_blocks)?;
        d.set_item(pyo3::intern!(py, "verified_smalls"), rep.verified_smalls)?;
        d.set_item(
            pyo3::intern!(py, "verified_records"),
            rep.verified_summaries + rep.verified_views + rep.verified_blocks + rep.verified_smalls,
        )?;
        Ok(d.unbind())
    }

    pub fn storage_breakdown(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let (bd, pending) = py
            .detach(|| -> chronosdb_core::Result<(_, Vec<ConfigWarning>)> {
                let bd = store.storage_breakdown()?;
                let pending = store.drain_pending_warnings();
                Ok((bd, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        let d = PyDict::new(py);
        d.set_item(pyo3::intern!(py, "summary_bytes"), bd.summary_bytes)?;
        d.set_item(pyo3::intern!(py, "view_bytes"), bd.view_bytes)?;
        d.set_item(pyo3::intern!(py, "weights_bytes"), bd.weights_bytes)?;
        d.set_item(pyo3::intern!(py, "optimizer_bytes"), bd.optimizer_bytes)?;
        d.set_item(pyo3::intern!(py, "small_bytes"), bd.small_bytes)?;
        d.set_item(pyo3::intern!(py, "wal_bytes"), bd.wal_bytes)?;
        d.set_item(
            pyo3::intern!(py, "index_and_footer_bytes"),
            bd.index_and_footer_bytes,
        )?;
        d.set_item(pyo3::intern!(py, "manifest_bytes"), bd.manifest_bytes)?;
        d.set_item(pyo3::intern!(py, "total_bytes"), bd.total_bytes)?;
        Ok(d.unbind())
    }

    pub fn inspect_blocks(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.get_inner()?;
        let items = py.detach(|| store.inspect_blocks());
        let mut out = Vec::with_capacity(items.len());
        for (step_id, tensor_id, tc, pm, depth, ref_step_id) in items {
            let d = PyDict::new(py);
            d.set_item(pyo3::intern!(py, "step_id"), step_id)?;
            d.set_item(pyo3::intern!(py, "tensor_id"), tensor_id)?;
            d.set_item(
                pyo3::intern!(py, "tensor_class"),
                intern_tensor_class(py, tc),
            )?;
            d.set_item(pyo3::intern!(py, "pred_mode"), intern_pred_mode(py, pm))?;
            d.set_item(pyo3::intern!(py, "chain_depth"), depth)?;
            d.set_item(pyo3::intern!(py, "ref_step_id"), ref_step_id)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn inspect_views(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.get_inner()?;
        let items = py.detach(|| store.inspect_views());
        let mut out = Vec::with_capacity(items.len());
        for (step_id, tensor_id, ref_step_id) in items {
            let d = PyDict::new(py);
            d.set_item(pyo3::intern!(py, "step_id"), step_id)?;
            d.set_item(pyo3::intern!(py, "tensor_id"), tensor_id)?;
            d.set_item(pyo3::intern!(py, "ref_step_id"), ref_step_id)?;
            d.set_item(
                pyo3::intern!(py, "is_keyframe"),
                ref_step_id == u64::MAX,
            )?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    #[pyo3(signature = (
        preset="auto_knee",
        max_epoch_steps=DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS,
        max_depth=DEFAULT_OPTIMIZE_MAX_DEPTH,
        max_read_amplification=DEFAULT_OPTIMIZE_MAX_READ_AMP,
        stripe_threshold_bytes=DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES,
        stripe_chunk_bytes=DEFAULT_OPTIMIZE_STRIPE_BYTES,
        max_open_bucket_fds=DEFAULT_OPTIMIZE_MAX_OPEN_FDS,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn optimize_chains(
        &self,
        py: Python<'_>,
        preset: &str,
        max_epoch_steps: usize,
        max_depth: u8,
        max_read_amplification: f64,
        stripe_threshold_bytes: usize,
        stripe_chunk_bytes: usize,
        max_open_bucket_fds: usize,
    ) -> PyResult<Py<PyDict>> {
        let store = self.get_inner()?;
        let opt_cfg = OptimizeConfig {
            preset: Self::parse_optimize_preset(preset)?,
            max_epoch_steps,
            max_depth,
            max_read_amplification,
            stripe_threshold_bytes,
            stripe_chunk_bytes,
            max_open_bucket_fds,
        };
        let (rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(OptimizeReport, Vec<ConfigWarning>)> {
                let rep = store.optimize_chains(opt_cfg)?;
                let pending = store.drain_pending_warnings();
                Ok((rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;
        Self::optimize_report_to_py(py, &rep)
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        steps,
        file_paths=None,
        preset="auto_knee",
        max_epoch_steps=DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS,
        max_depth=DEFAULT_OPTIMIZE_MAX_DEPTH,
        max_read_amplification=DEFAULT_OPTIMIZE_MAX_READ_AMP,
        stripe_threshold_bytes=DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES,
        stripe_chunk_bytes=DEFAULT_OPTIMIZE_STRIPE_BYTES,
        max_open_bucket_fds=DEFAULT_OPTIMIZE_MAX_OPEN_FDS,
        segment_steps=16,
        max_chain_depth=DEFAULT_MAX_CHAIN_DEPTH,
        exact_zstd_level=3,
        fast_ingest=false,
        view_enabled=true,
        view_block_elems=65536,
        view_keyframe=16,
        view_zstd_level=1,
        tau_f32=1e-3,
        tau_bf16=5e-3,
        tau_f16=1e-3,
        view_dtype_mask=VIEW_DTYPE_MASK_F32,
        max_view_cache_bytes=DEFAULT_MAX_VIEW_CACHE_BYTES,
        max_exact_prev_cache_bytes=None,
        segment_max_bytes=DEFAULT_SEGMENT_MAX_BYTES,
        direct_segment_threshold_bytes=DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES,
        min_delta_savings_pct=DEFAULT_MIN_DELTA_SAVINGS_PCT,
        m_max_chain_depth=0,
        max_keyframe_span=DEFAULT_MAX_KEYFRAME_SPAN,
        async_staging_pool_bytes=DEFAULT_ASYNC_STAGING_POOL_BYTES,
        async_staging_pressure_relief=DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
        async_staging_min_avail_bytes=DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES,
        async_staging_min_avail_pct=DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
        delta_batch_steps=DEFAULT_DELTA_BATCH_STEPS,
        early_batch_reset=true,
        auto_prune_keep_steps=None,
        auto_prune_keep_views=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_offline_series(
        py: Python<'_>,
        path: PathBuf,
        steps: Vec<OfflineStepArg<'_>>,
        file_paths: Option<Vec<PathBuf>>,
        preset: &str,
        max_epoch_steps: usize,
        max_depth: u8,
        max_read_amplification: f64,
        stripe_threshold_bytes: usize,
        stripe_chunk_bytes: usize,
        max_open_bucket_fds: usize,
        segment_steps: u32,
        max_chain_depth: u8,
        exact_zstd_level: u8,
        fast_ingest: bool,
        view_enabled: bool,
        view_block_elems: u32,
        view_keyframe: u32,
        view_zstd_level: u8,
        tau_f32: f32,
        tau_bf16: f32,
        tau_f16: f32,
        view_dtype_mask: u8,
        max_view_cache_bytes: usize,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: u64,
        direct_segment_threshold_bytes: u64,
        min_delta_savings_pct: u8,
        m_max_chain_depth: u8,
        max_keyframe_span: u32,
        async_staging_pool_bytes: usize,
        async_staging_pressure_relief: bool,
        async_staging_min_avail_bytes: u64,
        async_staging_min_avail_pct: u8,
        delta_batch_steps: u32,
        early_batch_reset: bool,
        auto_prune_keep_steps: Option<u32>,
        auto_prune_keep_views: bool,
    ) -> PyResult<(Self, Py<PyDict>)> {
        let opt_cfg = OptimizeConfig {
            preset: Self::parse_optimize_preset(preset)?,
            max_epoch_steps,
            max_depth,
            max_read_amplification,
            stripe_threshold_bytes,
            stripe_chunk_bytes,
            max_open_bucket_fds,
        };
        let exact_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Self::parse_cache_budget(obj)?,
            None => CacheBudget::Auto,
        };
        let legacy_exact_bytes = match exact_budget {
            CacheBudget::Bytes(b) => b,
            CacheBudget::Auto => DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
        };
        let view_cfg = ViewConfig {
            enabled: view_enabled,
            block_elems: view_block_elems,
            view_keyframe,
            zstd_level: view_zstd_level,
            tau_f32,
            tau_bf16,
            tau_f16,
            dtype_mask: view_dtype_mask,
        };
        let cfg = SeriesConfig {
            segment_steps,
            delta_batch_steps,
            early_batch_reset,
            auto_prune_keep_steps,
            auto_prune_keep_views,
            segment_max_bytes,
            direct_segment_threshold_bytes,
            max_chain_depth,
            m_max_chain_depth,
            min_delta_savings_pct,
            max_keyframe_span,
            exact_zstd_level,
            fast_ingest,
            predictor_policy: chronosdb_core::PredictorPolicy::Sampled,
            view: view_cfg,
            max_view_cache_bytes,
            exact_cache_budget: exact_budget,
            max_exact_prev_cache_bytes: legacy_exact_bytes,
            async_staging_pool_bytes,
            async_staging_pressure_relief,
            async_staging_min_avail_bytes,
            async_staging_min_avail_pct,
        };

        let resolved_paths = file_paths.unwrap_or_default();
        let mut offline_steps = Vec::with_capacity(steps.len());
        for (step_id, mem_tensors, file_tensors, small_records) in steps {
            let mut entries = Vec::with_capacity(mem_tensors.len() + file_tensors.len());
            for (name, tc_s, dt_s, shape, data_obj) in mem_tensors {
                if name.is_empty() {
                    return Err(PyValueError::new_err("tensor name cannot be empty"));
                }
                let tc = parse_tensor_class(&tc_s)?;
                let dt = parse_dtype(&dt_s)?;
                let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
                let tb = if let Ok(b) = data_obj.cast::<PyBytes>() {
                    let len = b.as_bytes().len();
                    if len != expected_bytes {
                        return Err(PyValueError::new_err(format!(
                            "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {len}"
                        )));
                    }
                    TensorBytes::from_shared(PyBytesOwner::from_bound(b))
                } else if let Ok(sealed) = data_obj.cast::<PySealedPinnedBuffer>() {
                    let pinned_owner = sealed.get().take_owner(expected_bytes)?;
                    TensorBytes::from_pinned_external(pinned_owner)
                } else {
                    let raw = extract_raw_bytes(&data_obj)?;
                    if raw.len() != expected_bytes {
                        return Err(PyValueError::new_err(format!(
                            "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {}",
                            raw.len()
                        )));
                    }
                    TensorBytes::from_vec(raw)
                };
                entries.push(OfflineTensorEntry {
                    name,
                    tensor_class: tc,
                    dtype: dt,
                    shape,
                    source: OfflineTensorSource::Memory(tb),
                });
            }
            for (name, tc_s, dt_s, shape, file_idx, file_offset, expected_len) in file_tensors {
                if name.is_empty() {
                    return Err(PyValueError::new_err("tensor name cannot be empty"));
                }
                if file_idx >= resolved_paths.len() {
                    return Err(PyValueError::new_err(format!(
                        "tensor '{name}' file_idx {file_idx} out of range ({} file_paths)",
                        resolved_paths.len()
                    )));
                }
                let tc = parse_tensor_class(&tc_s)?;
                let dt = parse_dtype(&dt_s)?;
                let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
                if expected_len != expected_bytes {
                    return Err(PyValueError::new_err(format!(
                        "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {expected_len}"
                    )));
                }
                entries.push(OfflineTensorEntry {
                    name,
                    tensor_class: tc,
                    dtype: dt,
                    shape,
                    source: OfflineTensorSource::FileRange {
                        path: resolved_paths[file_idx].clone(),
                        offset: file_offset,
                        byte_len: expected_bytes,
                    },
                });
            }

            let mut parsed_smalls = Vec::new();
            if let Some(items) = small_records {
                parsed_smalls.reserve(items.len());
                for (name, data_obj) in items {
                    if name.is_empty() {
                        return Err(PyValueError::new_err("small_record name cannot be empty"));
                    }
                    let data = extract_raw_bytes(&data_obj)?;
                    parsed_smalls.push(chronosdb_core::SmallRecord {
                        step_id,
                        name,
                        data,
                    });
                }
            }
            offline_steps.push(OfflineStepInput {
                step_id,
                tensors: entries,
                small_records: parsed_smalls,
            });
        }

        let dir = path;
        let (store, rep, pending) = py
            .detach(|| -> chronosdb_core::Result<(SeriesStore, OptimizeReport, Vec<ConfigWarning>)> {
                let (s, rep) = SeriesStore::ingest_offline_series(&dir, cfg, opt_cfg, offline_steps)?;
                let pending = s.drain_pending_warnings();
                Ok((s, rep, pending))
            })
            .map_err(map_chronos_err)?;
        Self::emit_warnings_vec(py, pending)?;

        let staging_pool = if async_staging_pool_bytes > 0 {
            Some(Arc::new(StagingPool::new(StagingPoolConfig {
                max_bytes: async_staging_pool_bytes,
                pressure_relief: async_staging_pressure_relief,
                min_avail_bytes: async_staging_min_avail_bytes,
                min_avail_pct: async_staging_min_avail_pct,
            })))
        } else {
            None
        };
        let rep_dict = Self::optimize_report_to_py(py, &rep)?;
        Ok((
            Self {
                root_path: dir,
                inner: RwLock::new(Some(Arc::new(store))),
                async_submit_gate: Arc::new((Mutex::new(false), Condvar::new())),
                staging_pool: RwLock::new(staging_pool),
            },
            rep_dict,
        ))
    }
}
