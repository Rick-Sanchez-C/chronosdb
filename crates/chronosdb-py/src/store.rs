use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use chronosdb_core::{
    BatchTensorProvider, CacheBudget, ChronosError, DType, SeriesConfig, SeriesStore, StepData,
    TensorBatchMeta, TensorClass, TensorInput, TensorSummary, ViewConfig, WarningSeverity,
    DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES, DEFAULT_MAX_CHAIN_DEPTH,
    DEFAULT_MAX_EXACT_PREV_CACHE_BYTES, DEFAULT_MAX_KEYFRAME_SPAN, DEFAULT_MAX_VIEW_CACHE_BYTES,
    DEFAULT_MIN_DELTA_SAVINGS_PCT, DEFAULT_SEGMENT_MAX_BYTES, SUMMARY_FLAG_HAS_M,
    SUMMARY_FLAG_HAS_NEG_V, SUMMARY_FLAG_HAS_UPD_REF, SUMMARY_FLAG_HAS_V, VIEW_DTYPE_MASK_F32,
};

use crate::buffers::{
    acquire_pinned_read_buffer, bytes_to_numpy, checked_expected_bytes,
    copy_pinned_buffers_parallel, dtype_str, extract_raw_bytes, f32_vec_to_numpy, parse_dtype,
    parse_tensor_class, pred_mode_str, tensor_class_str, u32_hist_to_numpy, PinnedReadBuffer,
};
use crate::map_chronos_err;

type RawTensorTuple = (String, String, String, Vec<u64>, Py<PyAny>);
type RawTensorArg<'py> = (String, String, String, Vec<u64>, Bound<'py, PyAny>);
type RawStepTuple = (Vec<RawTensorTuple>, Vec<(String, Py<PyBytes>)>);
type StepSummariesRow = (u64, Vec<(String, Py<PyDict>)>);
type TrajectoryRow = (u64, String, Vec<u64>, Py<PyAny>);
type SchemaTuple = (String, String, String, Vec<u64>);
type ViewOutputTuple = (String, u32, Vec<u64>, Py<PyAny>);

struct PyBatchProvider {
    objs: Vec<Py<PyAny>>,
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

    fn extract_batch(&mut self, indices: &[usize]) -> chronosdb_core::Result<Vec<Arc<Vec<u8>>>> {
        Python::attach(|py| {
            let mut pinned: Vec<PinnedReadBuffer<'_>> = Vec::with_capacity(indices.len());
            for &idx in indices {
                let meta = &self.metas[idx];
                let obj = self.objs[idx].bind(py);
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
                pinned.push(buf);
            }
            let copied = copy_pinned_buffers_parallel(&pinned);
            drop(pinned);
            Ok(copied.into_iter().map(Arc::new).collect())
        })
    }
}

/// Unified v2 store handle exposed to Python (`PB-v2-01`).
/// All disk I/O, compression, decompression, hashing, flush, and verification calls release the Python GIL (`py.detach`).
#[pyclass(name = "PySeriesStore", module = "chronosdb._core")]
pub struct PySeriesStore {
    root_path: PathBuf,
    inner: Arc<SeriesStore>,
}

impl PySeriesStore {
    fn tensor_inputs_to_py(
        py: Python<'_>,
        tensors: Vec<TensorInput>,
    ) -> PyResult<Vec<RawTensorTuple>> {
        let mut out = Vec::with_capacity(tensors.len());
        for t in tensors {
            let class_s = tensor_class_str(t.tensor_class).to_string();
            let dt_s = dtype_str(t.dtype).to_string();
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
        d.set_item("step_id", s.step_id)?;
        d.set_item("tensor_id", s.tensor_id)?;
        d.set_item("flags", s.flags)?;
        d.set_item("has_m", (s.flags & SUMMARY_FLAG_HAS_M) != 0)?;
        d.set_item("has_v", (s.flags & SUMMARY_FLAG_HAS_V) != 0)?;
        d.set_item("has_upd_ref", (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0)?;
        d.set_item("has_neg_v", (s.flags & SUMMARY_FLAG_HAS_NEG_V) != 0)?;
        if (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0 && s.upd_ref_step != u64::MAX {
            d.set_item("upd_ref_step", Some(s.upd_ref_step))?;
        } else {
            d.set_item("upd_ref_step", None::<u64>)?;
        }
        d.set_item("w_norm", s.w_norm)?;
        d.set_item("m_norm", s.m_norm)?;
        d.set_item("m_absmax", s.m_absmax)?;
        d.set_item("v_min", s.v_min)?;
        d.set_item("v_max", s.v_max)?;
        d.set_item("upd_norm", s.upd_norm)?;
        d.set_item("upd_ratio", s.upd_ratio)?;
        d.set_item("nonfinite", s.nonfinite)?;
        d.set_item("v_zeros", s.v_zeros)?;
        d.set_item("v_hist", u32_hist_to_numpy(py, s.v_hist)?)?;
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

    fn emit_pending_warnings(py: Python<'_>, store: &SeriesStore) -> PyResult<()> {
        let pending = py.detach(|| store.try_drain_pending_warnings());
        if pending.is_empty() {
            return Ok(());
        }
        let warnings_mod = py.import("warnings")?;
        let cfg_cls = py.get_type::<crate::ChronosConfigWarning>();
        let res_cls = py.get_type::<pyo3::exceptions::PyResourceWarning>();
        for w in pending {
            let msg = format!("[{}] {} Recommended: {}", w.code, w.message, w.recommended_action);
            let cls = match w.severity {
                WarningSeverity::Config => cfg_cls.as_any(),
                WarningSeverity::Resource => res_cls.as_any(),
            };
            warnings_mod.call_method1("warn", (msg, cls, 2))?;
        }
        Ok(())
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
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        py: Python<'_>,
        path: String,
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
        };

        let dir = PathBuf::from(&path);
        let store = py
            .detach(|| SeriesStore::create_with_schema(&dir, cfg, &parsed_schemas))
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &store)?;

        Ok(Self {
            root_path: dir,
            inner: Arc::new(store),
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
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        py: Python<'_>,
        path: String,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: Option<u64>,
        direct_segment_threshold_bytes: Option<u64>,
        min_delta_savings_pct: Option<u8>,
        m_max_chain_depth: Option<u8>,
        max_keyframe_span: Option<u32>,
    ) -> PyResult<Self> {
        let parsed_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Some(Self::parse_cache_budget(obj)?),
            None => None,
        };
        let dir = PathBuf::from(&path);
        let store = py
            .detach(|| -> chronosdb_core::Result<SeriesStore> {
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
                Ok(s)
            })
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &store)?;

        Ok(Self {
            root_path: dir,
            inner: Arc::new(store),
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
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn open_recover(
        py: Python<'_>,
        path: String,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        max_exact_prev_cache_bytes: Option<Bound<'_, PyAny>>,
        segment_max_bytes: Option<u64>,
        direct_segment_threshold_bytes: Option<u64>,
        min_delta_savings_pct: Option<u8>,
        m_max_chain_depth: Option<u8>,
        max_keyframe_span: Option<u32>,
    ) -> PyResult<(Self, Py<PyDict>)> {
        let parsed_budget = match max_exact_prev_cache_bytes {
            Some(ref obj) => Some(Self::parse_cache_budget(obj)?),
            None => None,
        };
        let dir = PathBuf::from(&path);
        let (store, rep) = py
            .detach(|| -> chronosdb_core::Result<(SeriesStore, _)> {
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
                Ok((s, rep))
            })
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &store)?;

        let d = PyDict::new(py);
        d.set_item("used_prev_manifest", rep.used_prev_manifest)?;
        d.set_item("recovered_wal_steps", rep.recovered_wal_steps)?;
        d.set_item("deduplicated_wal_steps", rep.deduplicated_wal_steps)?;
        d.set_item("truncated_wal_tail_bytes", rep.truncated_wal_tail_bytes)?;
        d.set_item("cleaned_temp_files", rep.cleaned_temp_files)?;

        Ok((
            Self {
                root_path: dir,
                inner: Arc::new(store),
            },
            d.unbind(),
        ))
    }

    #[getter]
    pub fn path(&self) -> String {
        self.root_path.to_string_lossy().into_owned()
    }

    pub fn step_ids(&self, py: Python<'_>) -> Vec<u64> {
        let store = Arc::clone(&self.inner);
        py.detach(|| store.step_ids())
    }

    pub fn segment_ids(&self, py: Python<'_>) -> Vec<u32> {
        let store = Arc::clone(&self.inner);
        py.detach(|| store.segment_ids())
    }

    pub fn wal_step_ids(&self, py: Python<'_>) -> Vec<u64> {
        let store = Arc::clone(&self.inner);
        py.detach(|| store.wal_step_ids())
    }

    pub fn schema(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = Arc::clone(&self.inner);
        let manifest = py.detach(|| store.manifest_snapshot());
        let mut out = Vec::with_capacity(manifest.tensors.len());
        for s in &manifest.tensors {
            let d = PyDict::new(py);
            d.set_item("tensor_id", s.tensor_id)?;
            d.set_item("name", &s.name)?;
            d.set_item("tensor_class", tensor_class_str(s.tensor_class))?;
            d.set_item("dtype", dtype_str(s.dtype))?;
            d.set_item("shape", &s.shape)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn view_config(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = Arc::clone(&self.inner);
        let vc = py.detach(|| store.manifest_snapshot().view_config);
        let d = PyDict::new(py);
        d.set_item("enabled", vc.enabled)?;
        d.set_item("block_elems", vc.block_elems)?;
        d.set_item("view_keyframe", vc.view_keyframe)?;
        d.set_item("zstd_level", vc.zstd_level)?;
        d.set_item("tau_f32", vc.tau_f32)?;
        d.set_item("tau_bf16", vc.tau_bf16)?;
        d.set_item("tau_f16", vc.tau_f16)?;
        d.set_item("dtype_mask", vc.dtype_mask)?;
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
        let mut metas = Vec::with_capacity(tensors.len());
        let mut objs = Vec::with_capacity(tensors.len());
        for (name, tc_s, dt_s, shape, data_obj) in tensors {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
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
            objs.push(data_obj.unbind());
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
            objs,
            metas,
            last_py_err: None,
        };
        let store = Arc::clone(&self.inner);
        let res = py.detach(|| store.ingest_step_streaming(step_id, &mut provider, &parsed_smalls));
        let bytes_written = match res {
            Ok(n) => n,
            Err(core_err) => {
                if let Some(py_err) = provider.last_py_err.take() {
                    return Err(py_err);
                }
                return Err(map_chronos_err(core_err));
            }
        };
        Self::emit_pending_warnings(py, &self.inner)?;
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
        // Enforce max_inflight=1 backpressure and propagate prior async error BEFORE extracting new snapshots.
        let store_wait = Arc::clone(&self.inner);
        py.detach(|| store_wait.wait_async())
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &self.inner)?;

        let mut metas = Vec::with_capacity(tensors.len());
        let mut pinned: Vec<PinnedReadBuffer<'_>> = Vec::with_capacity(tensors.len());
        for (name, tc_s, dt_s, shape, data_obj) in tensors {
            if name.is_empty() {
                return Err(PyValueError::new_err("tensor name cannot be empty"));
            }
            let tc = parse_tensor_class(&tc_s)?;
            let dt = parse_dtype(&dt_s)?;
            let expected_bytes = checked_expected_bytes(&name, dt, &shape)?;
            let buf = acquire_pinned_read_buffer(&data_obj)?;
            if buf.len() != expected_bytes {
                return Err(PyValueError::new_err(format!(
                    "tensor '{name}' ({tc_s}, {dt_s}, shape={shape:?}) expected {expected_bytes} bytes, got {}",
                    buf.len()
                )));
            }
            metas.push((name, tc, dt, shape));
            pinned.push(buf);
        }

        let copied = copy_pinned_buffers_parallel(&pinned);
        drop(pinned);

        let parsed_tensors: Vec<TensorInput> = metas
            .into_iter()
            .zip(copied)
            .map(|((name, tensor_class, dtype, shape), data)| TensorInput {
                name,
                tensor_class,
                dtype,
                shape,
                data,
            })
            .collect();

        let mut parsed_smalls = Vec::new();
        if let Some(items) = small_records {
            parsed_smalls.reserve(items.len());
            for (name, data_obj) in items {
                if name.is_empty() {
                    return Err(PyValueError::new_err("small_record name cannot be empty"));
                }
                let data = crate::buffers::extract_raw_bytes(&data_obj)?;
                parsed_smalls.push(chronosdb_core::SmallRecord {
                    step_id,
                    name,
                    data,
                });
            }
        }

        let store = Arc::clone(&self.inner);
        py.detach(move || store.ingest_step_async(step_id, parsed_tensors, parsed_smalls))
            .map_err(map_chronos_err)?;
        Ok(())
    }

    pub fn wait_async(&self, py: Python<'_>) -> PyResult<()> {
        let store = Arc::clone(&self.inner);
        py.detach(|| store.wait_async())
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &self.inner)?;
        Ok(())
    }

    pub fn diagnostics(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = Arc::clone(&self.inner);
        let items = py.detach(|| store.diagnostics());
        let mut out = Vec::with_capacity(items.len());
        for w in items {
            let d = PyDict::new(py);
            d.set_item("code", w.code)?;
            d.set_item(
                "severity",
                match w.severity {
                    WarningSeverity::Config => "config",
                    WarningSeverity::Resource => "resource",
                },
            )?;
            d.set_item("message", w.message)?;
            d.set_item("recommended_action", w.recommended_action)?;
            d.set_item("schema_epoch", w.schema_epoch)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let m = self.inner.metrics();
        let d = PyDict::new(py);
        d.set_item("steps_ingested", m.steps_ingested)?;
        d.set_item("raw_bytes_ingested", m.raw_bytes_ingested)?;
        d.set_item("disk_bytes_written", m.disk_bytes_written)?;
        d.set_item("ingest_time_ns", m.ingest_time_ns)?;
        d.set_item("async_wait_time_ns", m.async_wait_time_ns)?;
        d.set_item("flushes", m.flushes)?;
        d.set_item("flush_time_ns", m.flush_time_ns)?;
        d.set_item("blocks_keyframe", m.blocks_keyframe)?;
        d.set_item("blocks_sub_prev", m.blocks_sub_prev)?;
        d.set_item("blocks_sub_keyframe", m.blocks_sub_keyframe)?;
        d.set_item("blocks_derived_rne", m.blocks_derived_rne)?;
        d.set_item("exact_cache_hits", m.exact_cache_hits)?;
        d.set_item("exact_cache_misses", m.exact_cache_misses)?;
        d.set_item("exact_cache_evictions", m.exact_cache_evictions)?;
        d.set_item("exact_cache_used_bytes", m.exact_cache_used_bytes)?;
        d.set_item("view_cache_used_bytes", m.view_cache_used_bytes)?;
        d.set_item("steps_read", m.steps_read)?;
        d.set_item("blocks_decoded", m.blocks_decoded)?;
        d.set_item("slices_read", m.slices_read)?;
        Ok(d.unbind())
    }

    pub fn flush(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let store = Arc::clone(&self.inner);
        let meta_opt = py
            .detach(|| store.flush())
            .map_err(map_chronos_err)?;
        Self::emit_pending_warnings(py, &self.inner)?;
        match meta_opt {
            None => Ok(None),
            Some(m) => {
                let d = PyDict::new(py);
                d.set_item("segment_id", m.segment_id)?;
                d.set_item("first_step", m.first_step)?;
                d.set_item("last_step", m.last_step)?;
                d.set_item("step_count", m.step_count)?;
                d.set_item("n_records", m.n_records)?;
                d.set_item("file_len", m.file_len)?;
                Ok(Some(d.unbind()))
            }
        }
    }

    pub fn read_step(&self, py: Python<'_>, step_id: u64) -> PyResult<RawStepTuple> {
        let store = Arc::clone(&self.inner);
        let step_data = py
            .detach(|| store.read_step(step_id))
            .map_err(map_chronos_err)?;
        Self::step_data_to_py(py, step_data)
    }

    #[pyo3(signature = (step_ids, tensor_class=None))]
    pub fn read_weights(
        &self,
        py: Python<'_>,
        step_ids: Vec<u64>,
        tensor_class: Option<&str>,
    ) -> PyResult<Vec<(u64, Vec<RawTensorTuple>)>> {
        let tc = match tensor_class {
            Some(s) => Some(parse_tensor_class(s)?),
            None => None,
        };
        let store = Arc::clone(&self.inner);
        let rows = py
            .detach(|| store.read_weights_filtered(&step_ids, tc))
            .map_err(map_chronos_err)?;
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
        let store = Arc::clone(&self.inner);
        let rows = py
            .detach(|| store.read_view(step_ids.as_deref(), tensors.as_deref()))
            .map_err(map_chronos_err)?;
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
        let store = Arc::clone(&self.inner);
        let rows = py
            .detach(|| store.read_summary(step_ids.as_deref(), tensors.as_deref()))
            .map_err(map_chronos_err)?;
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
        let tc = parse_tensor_class(tensor_class)?;
        let store = Arc::clone(&self.inner);
        let rows = py
            .detach(|| store.read_tensor_trajectory(&tensor_name, tc, step_ids.as_deref()))
            .map_err(map_chronos_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for (sid, dt, shape, data) in rows {
            let arr = bytes_to_numpy(py, data, dt, &shape)?;
            out.push((sid, dtype_str(dt).to_string(), shape, arr));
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
    ) -> PyResult<(String, Vec<u64>, Py<PyAny>)> {
        let tc = parse_tensor_class(tensor_class)?;
        let store = Arc::clone(&self.inner);
        let (dt, full_shape, data) = py
            .detach(|| {
                store.read_tensor_slice(step_id, &tensor_name, tc, elem_start, elem_end)
            })
            .map_err(map_chronos_err)?;
        let slice_elems = elem_end.saturating_sub(elem_start);
        let arr = bytes_to_numpy(py, data, dt, &[slice_elems])?;
        Ok((dtype_str(dt).to_string(), full_shape, arr))
    }

    pub fn prune_steps(&self, py: Python<'_>, keep_step_ids: Vec<u64>) -> PyResult<Py<PyDict>> {
        let store = Arc::clone(&self.inner);
        let rep = py
            .detach(|| store.prune_steps(&keep_step_ids))
            .map_err(map_chronos_err)?;
        let d = PyDict::new(py);
        d.set_item("kept_steps", rep.kept_steps)?;
        d.set_item("removed_steps", rep.removed_steps)?;
        d.set_item("rebased_blocks", rep.rebased_blocks)?;
        d.set_item("rebased_views", rep.rebased_views)?;
        d.set_item("rewritten_segments", rep.rewritten_segments)?;
        d.set_item("removed_segments", rep.removed_segments)?;
        d.set_item("bytes_rewritten", rep.bytes_rewritten)?;
        d.set_item("bytes_reclaimed", rep.bytes_reclaimed)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (step_ids, out_path, weights=None, tensor_class="derived"))]
    pub fn average_steps(
        &self,
        py: Python<'_>,
        step_ids: Vec<u64>,
        out_path: String,
        weights: Option<Vec<f64>>,
        tensor_class: &str,
    ) -> PyResult<Py<PyDict>> {
        let tc = parse_tensor_class(tensor_class)?;
        let store = Arc::clone(&self.inner);
        let dest = PathBuf::from(out_path);
        let rep = py
            .detach(|| {
                store.average_steps_to_safetensors(&step_ids, weights.as_deref(), tc, &dest)
            })
            .map_err(map_chronos_err)?;
        let d = PyDict::new(py);
        d.set_item("n_steps", rep.n_steps)?;
        d.set_item("n_tensors", rep.n_tensors)?;
        d.set_item("output_bytes", rep.output_bytes)?;
        Ok(d.unbind())
    }

    pub fn verify(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = Arc::clone(&self.inner);
        let rep = py
            .detach(|| store.verify())
            .map_err(map_chronos_err)?;
        let d = PyDict::new(py);
        d.set_item("n_segments", rep.n_segments)?;
        d.set_item("n_wal_steps", rep.n_wal_steps)?;
        d.set_item("n_steps", rep.n_steps)?;
        d.set_item("verified_summaries", rep.verified_summaries)?;
        d.set_item("verified_views", rep.verified_views)?;
        d.set_item("verified_blocks", rep.verified_blocks)?;
        d.set_item("verified_smalls", rep.verified_smalls)?;
        d.set_item(
            "verified_records",
            rep.verified_summaries + rep.verified_views + rep.verified_blocks + rep.verified_smalls,
        )?;
        Ok(d.unbind())
    }

    pub fn storage_breakdown(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = Arc::clone(&self.inner);
        let bd = py
            .detach(|| store.storage_breakdown())
            .map_err(map_chronos_err)?;
        let d = PyDict::new(py);
        d.set_item("summary_bytes", bd.summary_bytes)?;
        d.set_item("view_bytes", bd.view_bytes)?;
        d.set_item("weights_bytes", bd.weights_bytes)?;
        d.set_item("optimizer_bytes", bd.optimizer_bytes)?;
        d.set_item("small_bytes", bd.small_bytes)?;
        d.set_item("wal_bytes", bd.wal_bytes)?;
        d.set_item("index_and_footer_bytes", bd.index_and_footer_bytes)?;
        d.set_item("manifest_bytes", bd.manifest_bytes)?;
        d.set_item("total_bytes", bd.total_bytes)?;
        Ok(d.unbind())
    }

    pub fn inspect_blocks(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = Arc::clone(&self.inner);
        let items = py.detach(|| store.inspect_blocks());
        let mut out = Vec::with_capacity(items.len());
        for (step_id, tensor_id, tc, pm, depth, ref_step_id) in items {
            let d = PyDict::new(py);
            d.set_item("step_id", step_id)?;
            d.set_item("tensor_id", tensor_id)?;
            d.set_item("tensor_class", tensor_class_str(tc))?;
            d.set_item("pred_mode", pred_mode_str(pm))?;
            d.set_item("chain_depth", depth)?;
            d.set_item("ref_step_id", ref_step_id)?;
            out.push(d.unbind());
        }
        Ok(out)
    }

    pub fn inspect_views(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let store = Arc::clone(&self.inner);
        let items = py.detach(|| store.inspect_views());
        let mut out = Vec::with_capacity(items.len());
        for (step_id, tensor_id, ref_step_id) in items {
            let d = PyDict::new(py);
            d.set_item("step_id", step_id)?;
            d.set_item("tensor_id", tensor_id)?;
            d.set_item("ref_step_id", ref_step_id)?;
            d.set_item("is_keyframe", ref_step_id == u64::MAX)?;
            out.push(d.unbind());
        }
        Ok(out)
    }
}
