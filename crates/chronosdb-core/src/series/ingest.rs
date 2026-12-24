//! Synchronous, streaming, and two-phase async step ingestion plus segment flushing.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::block::{
    default_transform_mode, encode_block, encode_block_streaming_keyframe, sample_prefers_delta,
    sample_prefers_disk_keyframe, EncodeConfig, ParsedDiskBlock, PredictorPolicy,
};
use crate::error::{ChronosError, Result};
use crate::manifest::{SegmentMeta, SeriesManifest, TensorSchema};
use crate::segment::{
    is_weights_section_class, sync_dir, SegBlockEntry, SegSmallEntry, SegSummaryEntry, SegViewEntry,
    SegmentWriter, StreamingSegmentWriter,
};
use crate::summary::{
    is_summary_eligible_dtype, MStats, SummaryAccumulator, TensorSummary, VStats,
    SUMMARY_FLAG_HAS_UPD_REF, SUMMARY_FLAG_HAS_V,
};
use crate::types::{
    Codec, DType, DerivedRule, PredMode, SegmentTierState, TensorClass, TransformMode,
    BATCH_ID_UNPARTITIONED, DEFAULT_CHUNK_ELEMS, MAX_CHAIN_DEPTH,
};
use crate::view::{encode_view_unit, ViewConfig};
use crate::wal::{
    WalCommitBatchMeta, WalCommitRecord, WalCommittedStep, WalRecordEntry, WalRecordKind,
    WAL_FILENAME,
};
use crate::wire::SmallRecord;

use super::cache::{class_cache_priority, ExactCacheItem, ViewCacheItem};
use super::metrics::{elapsed_ns, AtomicMetrics};
use super::{
    AsyncFinishGuard, AsyncIngestJob, AsyncIngestWorker, AsyncStatus, SeriesState, SeriesStore,
    SharedTensorInput, StepLoc, TensorBytes, TensorInput, WriteState, INGEST_BATCH_TARGET_BYTES,
};

#[derive(Clone)]
struct StepBatchPlan {
    batch_id: u64,
    /// `0`-based step position inside `batch_id` (`0` = 100% Keyframe barrier).
    step_pos_in_batch: u32,
    batch_anchor_step_id: u64,
    opening_new_batch: bool,
    step_ordinal: u64,
}

fn median_f64(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

/// Evaluates `SEC_SUMMARY`-guided Early Batch Reset (`early_batch_reset`) and updates post-step
/// batch metadata without touching disk (0 extra I/O).
#[allow(clippy::type_complexity)]
fn evaluate_post_step_batch_meta(
    ws: &WriteState,
    plan: &StepBatchPlan,
    summaries: &[TensorSummary],
) -> (
    WalCommitBatchMeta,
    HashMap<u32, [u32; 64]>,
    HashMap<u32, u64>,
) {
    let mut next_v_hist = ws.prev_v_hist.clone();
    let mut next_nonfinite = ws.prev_nonfinite.clone();
    let mut has_nonfinite_regime_change = false;
    for s in summaries {
        let prev_nf = ws.prev_nonfinite.get(&s.tensor_id).copied();
        if (s.nonfinite > 0 && prev_nf != Some(s.nonfinite) && !(prev_nf.is_none() && plan.step_pos_in_batch == 0))
            || (plan.step_pos_in_batch > 0 && s.nonfinite != prev_nf.unwrap_or(0))
        {
            has_nonfinite_regime_change = true;
        }
        next_nonfinite.insert(s.tensor_id, s.nonfinite);
    }

    let mut upd_vals: Vec<f64> = Vec::with_capacity(summaries.len());
    let mut vhist_l1_vals: Vec<f64> = Vec::with_capacity(summaries.len());

    for s in summaries {
        if (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0 && s.upd_ref_step != u64::MAX {
            let delta_ord = match ws.step_ordinals.get(&s.upd_ref_step) {
                Some(&ref_ord) if plan.step_ordinal > ref_ord => {
                    (plan.step_ordinal - ref_ord) as f64
                }
                _ => 1.0,
            };
            let per_step = s.upd_ratio / delta_ord;
            if per_step.is_finite() && per_step >= 0.0 {
                upd_vals.push(per_step);
            }
        }
        if (s.flags & SUMMARY_FLAG_HAS_V) != 0 {
            if let Some(prev_h) = ws.prev_v_hist.get(&s.tensor_id) {
                let sum_curr: u64 = s.v_hist.iter().map(|&x| u64::from(x)).sum();
                let sum_prev: u64 = prev_h.iter().map(|&x| u64::from(x)).sum();
                let tv_dist = if sum_curr == 0 && sum_prev == 0 {
                    0.0
                } else if sum_curr == 0 || sum_prev == 0 {
                    1.0
                } else {
                    let inv_c = 1.0 / (sum_curr as f64);
                    let inv_p = 1.0 / (sum_prev as f64);
                    let mut l1 = 0.0_f64;
                    for (&cv, &pv) in s.v_hist.iter().zip(prev_h.iter()) {
                        let p_b = (cv as f64) * inv_c;
                        let q_b = (pv as f64) * inv_p;
                        l1 += (p_b - q_b).abs();
                    }
                    0.5 * l1
                };
                vhist_l1_vals.push(tv_dist);
            }
            next_v_hist.insert(s.tensor_id, s.v_hist);
        }
    }

    let med_upd = median_f64(&mut upd_vals);
    let med_vhist_l1 = median_f64(&mut vhist_l1_vals);

    let mut next_force_reset = false;
    let mut next_needs_reseed = ws.ema_needs_reseed;
    let mut next_ema = ws.ema_median_upd_ratio;

    if ws.config.early_batch_reset {
        let mut anomaly = has_nonfinite_regime_change;
        if !anomaly {
            match plan.step_pos_in_batch {
                0 => {
                    // Rule 2 (`steps_in_batch == 0`): do NOT seed or update EMA because any
                    // cached reference belongs to the regime prior to the batch boundary.
                }
                1 => {
                    // Rule 3 (`steps_in_batch == 1`): seed/re-seed EMA directly with clean intra-batch baseline.
                    if let Some(m_upd) = med_upd {
                        if next_ema.is_none() || next_needs_reseed {
                            next_ema = Some(m_upd);
                            next_needs_reseed = false;
                        } else if let Some(ema) = next_ema {
                            next_ema = Some(0.8 * ema + 0.2 * m_upd);
                        }
                    }
                }
                _ => {
                    // Rule 4 (`steps_in_batch >= 2`): detect regime spikes in `upd_ratio` or `v_hist` L1 shift.
                    if !next_needs_reseed {
                        if let (Some(m_upd), Some(ema)) = (med_upd, next_ema) {
                            let thresh = (4.0 * ema).max(0.05);
                            if m_upd > thresh {
                                anomaly = true;
                            }
                        }
                    }
                    if let Some(m_l1) = med_vhist_l1 {
                        if m_l1 > 0.35 {
                            anomaly = true;
                        }
                    }
                    if !anomaly {
                        if let Some(m_upd) = med_upd {
                            if next_ema.is_none() || next_needs_reseed {
                                next_ema = Some(m_upd);
                                next_needs_reseed = false;
                            } else if let Some(ema) = next_ema {
                                next_ema = Some(0.8 * ema + 0.2 * m_upd);
                            }
                        }
                    }
                }
            }
        }
        if anomaly {
            next_force_reset = true;
            next_needs_reseed = true;
            // Do NOT update `next_ema` with the anomalous spike so the detector is never poisoned.
        }
    }

    (
        WalCommitBatchMeta {
            batch_id: plan.batch_id,
            steps_in_batch: plan.step_pos_in_batch.saturating_add(1),
            batch_anchor_step_id: plan.batch_anchor_step_id,
            force_next_batch_reset: next_force_reset,
            ema_needs_reseed: next_needs_reseed,
            ema_median_upd_ratio: next_ema,
        },
        next_v_hist,
        next_nonfinite,
    )
}

#[derive(Default)]
struct IngestBlockCounts {
    keyframe: u64,
    sub_prev: u64,
    sub_keyframe: u64,
    derived_rne: u64,
}

impl IngestBlockCounts {
    #[inline]
    fn record(&mut self, pred_mode: PredMode, is_derived_rne: bool) {
        if is_derived_rne {
            self.derived_rne += 1;
        } else {
            match pred_mode {
                PredMode::None => self.keyframe += 1,
                PredMode::SubPrev => self.sub_prev += 1,
                PredMode::SubKeyframe => self.sub_keyframe += 1,
            }
        }
    }
}

impl SeriesStore {
    /// Two-phase owned-snapshot asynchronous ingestion with strict `max_inflight = 1` backpressure (`PB-v2-07`).
    pub fn ingest_step_async(
        &self,
        step_id: u64,
        tensors: Vec<TensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<()> {
        let shared: Vec<SharedTensorInput> =
            tensors.into_iter().map(SharedTensorInput::from).collect();
        self.ingest_step_async_shared(step_id, shared, small_records)
    }

    /// Two-phase shared-payload asynchronous ingestion supporting zero-copy immutable buffers (`C4`).
    pub fn ingest_step_async_shared(
        &self,
        step_id: u64,
        tensors: Vec<SharedTensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<()> {
        // Hold `async_worker` across `wait_async()` + `active = true` + `tx.send()` so
        // concurrent callers are strictly serialized under `max_inflight = 1`.
        let mut wk_guard = self.async_worker.lock().map_err(|_| {
            ChronosError::InvalidState("async_worker mutex poisoned".to_string())
        })?;
        self.wait_async()?;

        if wk_guard.is_none() {
            let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncIngestJob>(1);
            let worker_store = SeriesStore {
                dir: self.dir.clone(),
                write_state: Arc::clone(&self.write_state),
                state: Arc::clone(&self.state),
                metrics: Arc::clone(&self.metrics),
                async_worker: Mutex::new(None),
                async_status: Arc::new((
                    Mutex::new(AsyncStatus {
                        active: false,
                        last_err: None,
                    }),
                    Condvar::new(),
                )),
            };
            let status_shared = Arc::clone(&self.async_status);
            let handle = std::thread::Builder::new()
                .name("chronosdb-async-writer".to_string())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let guard = AsyncFinishGuard {
                            status: &status_shared,
                            finished: false,
                        };
                        let res = worker_store.ingest_step_shared_no_wait(
                            job.step_id,
                            job.tensors,
                            job.small_records,
                        );
                        guard.complete(res);
                    }
                })
                .map_err(ChronosError::Io)?;
            *wk_guard = Some(AsyncIngestWorker {
                tx: Some(tx),
                handle: Some(handle),
            });
        }

        let worker = wk_guard.as_ref().ok_or_else(|| {
            ChronosError::InvalidState("missing async ingest worker".to_string())
        })?;
        let tx = worker.tx.as_ref().ok_or_else(|| {
            ChronosError::InvalidState("async ingest channel closed".to_string())
        })?;

        {
            let (lock, _) = &*self.async_status;
            let mut st = lock.lock().map_err(|_| {
                ChronosError::InvalidState("async_status mutex poisoned".to_string())
            })?;
            st.active = true;
        }
        if tx
            .send(AsyncIngestJob {
                step_id,
                tensors,
                small_records,
            })
            .is_err()
        {
            let (lock, cvar) = &*self.async_status;
            if let Ok(mut st) = lock.lock() {
                st.active = false;
                cvar.notify_all();
            }
            return Err(ChronosError::InvalidState(
                "async ingest worker disconnected".to_string(),
            ));
        }
        Ok(())
    }

    /// Ingests one full checkpoint step atomically into `wal.log` or directly to `sNNNNNN.seg`,
    /// extracting tensor payloads in bounded `<= 96 MiB` batches (`PB-v2-05`).
    pub fn ingest_step(
        &self,
        step_id: u64,
        tensors: &[TensorInput],
        small_records: &[SmallRecord],
    ) -> Result<usize> {
        self.wait_async()?;
        let mut provider = SliceBatchProvider::new(tensors)?;
        self.ingest_step_with_provider(step_id, &mut provider, small_records)
    }

    /// Zero-copy owned ingestion: moves each `TensorInput.data` buffer into `TensorBytes`
    /// batch-by-batch, dropping uncached tensors before extracting subsequent batches.
    pub fn ingest_step_owned(
        &self,
        step_id: u64,
        tensors: Vec<TensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<usize> {
        self.wait_async()?;
        let shared: Vec<SharedTensorInput> =
            tensors.into_iter().map(SharedTensorInput::from).collect();
        self.ingest_step_shared_no_wait(step_id, shared, small_records)
    }

    /// Streams one checkpoint step lazily from a caller-provided [`BatchTensorProvider`] in `<= 96 MiB` batches (`PB-v2-05`).
    pub fn ingest_step_streaming(
        &self,
        step_id: u64,
        provider: &mut dyn BatchTensorProvider,
        small_records: &[SmallRecord],
    ) -> Result<usize> {
        self.wait_async()?;
        self.ingest_step_with_provider(step_id, provider, small_records)
    }

    /// Streams one checkpoint step directly from file byte ranges in bounded `<= 96 MiB` `pread` batches (`P6.1-B`).
    pub fn ingest_step_from_file_ranges(
        &self,
        step_id: u64,
        path: &Path,
        specs: Vec<FileRangeSpec>,
        small_records: &[SmallRecord],
    ) -> Result<usize> {
        let mut provider = FileRangeBatchProvider::open(path, specs)?;
        self.ingest_step_streaming(step_id, &mut provider, small_records)
    }

    /// Streams one checkpoint step directly from multiple files' byte ranges in bounded `<= 96 MiB` `pread` batches.
    pub fn ingest_step_from_multi_file_ranges(
        &self,
        step_id: u64,
        paths: &[std::path::PathBuf],
        specs: Vec<MultiFileRangeSpec>,
        small_records: &[SmallRecord],
    ) -> Result<usize> {
        let mut provider = MultiFileRangeBatchProvider::open(paths, specs)?;
        self.ingest_step_streaming(step_id, &mut provider, small_records)
    }

    pub(super) fn ingest_step_shared_no_wait(
        &self,
        step_id: u64,
        tensors: Vec<SharedTensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<usize> {
        let mut provider = OwnedBatchProvider::new(tensors)?;
        self.ingest_step_with_provider(step_id, &mut provider, &small_records)
    }

    fn ingest_step_with_provider(
        &self,
        step_id: u64,
        provider: &mut dyn BatchTensorProvider,
        small_records: &[SmallRecord],
    ) -> Result<usize> {
        let ingest_start = Instant::now();
        // Declared BEFORE `ws` so Rust's reverse-declaration drop order guarantees any external
        // pinned Python owners are dropped strictly AFTER `write_state` is unlocked.
        let mut deferred_drops: Vec<TensorBytes> = Vec::new();
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;

        let n_tensors = provider.len();
        let mut metas: Vec<TensorBatchMeta> = Vec::with_capacity(n_tensors);
        let mut seen_tensor_keys: HashSet<(String, TensorClass)> = HashSet::new();
        for idx in 0..n_tensors {
            let m = provider.meta(idx).clone();
            if m.name.is_empty() {
                return Err(ChronosError::InvalidState(
                    "tensor name cannot be empty".to_string(),
                ));
            }
            if !seen_tensor_keys.insert((m.name.clone(), m.tensor_class)) {
                return Err(ChronosError::InvalidState(format!(
                    "duplicate tensor ({}, {:?}) in step {step_id}",
                    m.name, m.tensor_class
                )));
            }
            let tmp_schema = TensorSchema {
                tensor_id: 0,
                tensor_class: m.tensor_class,
                dtype: m.dtype,
                shape: m.shape.clone(),
                name: m.name.clone(),
            };
            let expected_len = tmp_schema.byte_len()?;
            if m.expected_bytes != expected_len {
                return Err(ChronosError::CorruptBlock(format!(
                    "tensor '{}' ({:?}) expected_bytes {} != schema len {expected_len}",
                    m.name, m.tensor_class, m.expected_bytes
                )));
            }
            metas.push(m);
        }

        let mut seen_small_names: HashSet<&str> = HashSet::new();
        for s in small_records {
            if s.name.is_empty() {
                return Err(ChronosError::InvalidState(
                    "SmallRecord name cannot be empty".to_string(),
                ));
            }
            if s.name.len() > crate::segment::MAX_SMALL_NAME_BYTES {
                return Err(ChronosError::InvalidState(format!(
                    "SmallRecord '{}' name len {} exceeds max {}",
                    s.name,
                    s.name.len(),
                    crate::segment::MAX_SMALL_NAME_BYTES
                )));
            }
            if s.step_id != step_id {
                return Err(ChronosError::InvalidState(format!(
                    "SmallRecord '{}' step_id {} != step {step_id}",
                    s.name, s.step_id
                )));
            }
            if !seen_small_names.insert(s.name.as_str()) {
                return Err(ChronosError::InvalidState(format!(
                    "duplicate SmallRecord '{}' in step {step_id}",
                    s.name
                )));
            }
        }

        let (has_prior_wal, latest_full_unpartitioned, had_any_history) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            if st.has_any_step(step_id) {
                return Err(ChronosError::InvalidState(format!(
                    "step_id {step_id} already exists in series"
                )));
            }
            ws.ensure_prev_summaries_rehydrated(&st);
            let latest_unpart = st.wal_steps.is_empty()
                && st
                    .manifest
                    .segments
                    .iter()
                    .rev()
                    .find(|m| m.tier_state == SegmentTierState::Full)
                    .is_some_and(|m| m.batch_id == BATCH_ID_UNPARTITIONED);
            let any_hist = !st.manifest.segments.is_empty()
                || !st.manifest.empty_analytics_steps.is_empty()
                || !st.wal_steps.is_empty();
            (!st.wal_steps.is_empty(), latest_unpart, any_hist)
        };

        let opening_new_batch = ws.steps_in_batch == 0
            || ws.force_next_batch_reset
            || ws.steps_in_batch >= ws.config.delta_batch_steps.max(1)
            || latest_full_unpartitioned;

        // If opening a new batch while prior-batch steps still live in `wal.log`, flush first so
        // every `.seg` belongs strictly to a single `batch_id` (`1..N` `.seg` per `batch_id`).
        if opening_new_batch && has_prior_wal {
            self.flush_with_write_state(&mut ws)?;
        }

        let mut working_manifest = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            st.manifest.clone()
        };

        let batch_plan = if opening_new_batch {
            let is_very_first_batch = !had_any_history
                && ws.steps_in_batch == 0
                && ws.current_batch_id == 0
                && !ws.force_next_batch_reset;
            let next_bid = if is_very_first_batch {
                0
            } else {
                let max_seg_bid = working_manifest
                    .segments
                    .iter()
                    .filter(|m| m.batch_id != BATCH_ID_UNPARTITIONED)
                    .map(|m| m.batch_id)
                    .max();
                max_seg_bid
                    .map_or(ws.current_batch_id, |m| m.max(ws.current_batch_id))
                    .saturating_add(1)
            };
            StepBatchPlan {
                batch_id: next_bid,
                step_pos_in_batch: 0,
                batch_anchor_step_id: step_id,
                opening_new_batch: true,
                step_ordinal: ws.next_step_ordinal,
            }
        } else {
            StepBatchPlan {
                batch_id: ws.current_batch_id,
                step_pos_in_batch: ws.steps_in_batch,
                batch_anchor_step_id: ws.batch_anchor_step_id,
                opening_new_batch: false,
                step_ordinal: ws.next_step_ordinal,
            }
        };

        let mut manifest_dirty = false;
        let mut tensor_ids: Vec<u32> = Vec::with_capacity(metas.len());
        for m in &metas {
            let (tid, created) = working_manifest.register_or_resolve_tensor(
                &m.name,
                m.tensor_class,
                m.dtype,
                &m.shape,
            )?;
            if created {
                manifest_dirty = true;
            }
            tensor_ids.push(tid);
        }

        let mut master_by_name: HashMap<&str, (usize, u32)> = HashMap::new();
        for (idx, (m, &tid)) in metas.iter().zip(tensor_ids.iter()).enumerate() {
            if m.tensor_class == TensorClass::Master {
                master_by_name.insert(m.name.as_str(), (idx, tid));
            }
        }

        if manifest_dirty {
            ws.sync_batch_state_to_manifest(&mut working_manifest);
            working_manifest.save_atomic(&self.dir)?;
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = working_manifest.clone();
        }

        let active_tids: HashSet<u32> = tensor_ids.iter().copied().collect();
        ws.exact_prev_cache.retain_keys(&active_tids);

        let step_raw_bytes: u64 = metas.iter().map(|m| m.expected_bytes as u64).sum();
        let mut master_v_bytes = 0u64;
        let mut view_f32_bytes = 0u64;
        let mut has_low_prec_view_master = false;
        let view_cfg = ws.config.view;
        for m in &metas {
            if matches!(m.tensor_class, TensorClass::Master | TensorClass::V) {
                master_v_bytes = master_v_bytes.saturating_add(m.expected_bytes as u64);
            }
            if m.tensor_class == TensorClass::Master
                && is_summary_eligible_dtype(m.dtype)
                && view_cfg.tau_for(m.dtype).is_some()
            {
                let n_elems = m.shape.iter().copied().product::<u64>();
                view_f32_bytes = view_f32_bytes.saturating_add(n_elems.saturating_mul(4));
                if matches!(m.dtype, DType::BF16 | DType::F16) {
                    has_low_prec_view_master = true;
                }
            }
        }
        let schema_epoch = working_manifest.next_tensor_id as u64;
        ws.evaluate_step_warnings(
            schema_epoch,
            master_v_bytes,
            view_f32_bytes,
            has_low_prec_view_master,
        );

        let small_raw_bytes: u64 = small_records.iter().map(|s| s.data.len() as u64).sum();
        let total_raw_bytes = step_raw_bytes.saturating_add(small_raw_bytes);

        let res = if step_raw_bytes >= ws.config.direct_segment_threshold_bytes {
            self.ingest_step_direct_to_segment(
                &mut ws,
                step_id,
                &batch_plan,
                &metas,
                provider,
                &tensor_ids,
                small_records,
                working_manifest,
                &master_by_name,
                &mut deferred_drops,
            )
        } else {
            self.ingest_step_to_wal(
                &mut ws,
                step_id,
                &batch_plan,
                &metas,
                provider,
                &tensor_ids,
                small_records,
                &master_by_name,
                &mut deferred_drops,
            )
        };
        let out = match res {
            Ok((written, counts)) => {
                if ws.config.auto_prune_keep_steps.is_some() {
                    self.auto_prune_closed_batches(&mut ws)?;
                }
                self.metrics.record_ingest(
                    total_raw_bytes,
                    written as u64,
                    elapsed_ns(ingest_start),
                    counts.keyframe,
                    counts.sub_prev,
                    counts.sub_keyframe,
                    counts.derived_rne,
                );
                Ok(written)
            }
            Err(e) => {
                if let Ok(st) = self.state.read() {
                    ws.reset_volatile_caches(&st);
                }
                Err(e)
            }
        };
        self.metrics.set_cache_used_bytes(
            ws.exact_prev_cache.used_bytes() as u64,
            ws.view_prev_cache.used_bytes() as u64,
        );
        drop(ws);
        drop(deferred_drops);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_batch_jobs<'a>(
        ws: &mut WriteState,
        st: &SeriesState,
        metrics: &AtomicMetrics,
        batch_plan: &StepBatchPlan,
        batch_indices: &[usize],
        metas: &'a [TensorBatchMeta],
        extracted: &HashMap<usize, TensorBytes>,
        tensor_ids: &[u32],
        master_by_name: &HashMap<&str, (usize, u32)>,
        compute_exact: bool,
        compute_view: bool,
    ) -> Result<Vec<BatchEncodeJob<'a>>> {
        let mut jobs = Vec::with_capacity(batch_indices.len());
        let view_cfg = ws.config.view;
        let force_keyframe = batch_plan.step_pos_in_batch == 0;

        for &idx in batch_indices {
            let m = &metas[idx];
            let data = extracted
                .get(&idx)
                .ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing extracted tensor payload for idx {idx}"))
                })?
                .clone();
            let tid = tensor_ids[idx];
            let n_elems = m.shape.iter().copied().product::<u64>();
            let name_key = (m.name.clone(), m.tensor_class);
            let same_active_tid = ws
                .last_saved
                .get(&name_key)
                .is_none_or(|&(_, prev_tid)| prev_tid == tid);

            if compute_exact && !same_active_tid {
                if let Some(&(_, old_tid)) = ws.last_saved.get(&name_key) {
                    ws.exact_prev_cache.remove(&old_tid);
                    ws.view_prev_cache.remove(&old_tid);
                    ws.last_keyframe.remove(&old_tid);
                }
            }

            let derived_pair = if compute_exact
                && m.tensor_class == TensorClass::Derived
                && matches!(m.dtype, DType::BF16 | DType::F16)
            {
                if let Some(&(m_idx, _)) = master_by_name.get(m.name.as_str()) {
                    let m_meta = &metas[m_idx];
                    let m_elems = m_meta.shape.iter().copied().product::<u64>();
                    if m_meta.dtype == DType::F32 && m_elems == n_elems {
                        let m_data = extracted
                            .get(&m_idx)
                            .ok_or_else(|| {
                                ChronosError::InvalidState(format!(
                                    "missing extracted Master payload for Derived '{}'",
                                    m.name
                                ))
                            })?
                            .clone();
                        Some((
                            m_data,
                            match m.dtype {
                                DType::BF16 => DerivedRule::RneBf16,
                                DType::F16 => DerivedRule::RneFp16,
                                _ => unreachable!(),
                            },
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let class_max_depth = if m.tensor_class == TensorClass::M {
                ws.config.m_max_chain_depth.min(MAX_CHAIN_DEPTH)
            } else {
                ws.config.max_chain_depth.min(MAX_CHAIN_DEPTH)
            };

            let (prev_for_summary, prev_exact, kf_disk) = if compute_exact && derived_pair.is_none()
            {
                let cached = if same_active_tid {
                    ws.exact_prev_cache.get(&tid).cloned()
                } else {
                    None
                };
                if let Some(prev) = cached {
                    metrics.add_exact_cache_hits(1);
                    let in_curr_batch = !force_keyframe
                        && !batch_plan.opening_new_batch
                        && ws.batch_step_set.contains(&prev.step_id);
                    let delta_prev = if in_curr_batch {
                        Some(prev.clone())
                    } else {
                        None
                    };
                    (Some(prev), delta_prev, None)
                } else {
                    metrics.add_exact_cache_misses(1);
                    let kf_opt = if !force_keyframe
                        && !batch_plan.opening_new_batch
                        && same_active_tid
                        && class_max_depth >= 1
                    {
                        ws.last_keyframe
                            .get(&tid)
                            .copied()
                            .filter(|&(kf_step, span)| {
                                span < ws.config.max_keyframe_span
                                    && ws.batch_step_set.contains(&kf_step)
                            })
                            .and_then(|(kf_step, _)| {
                                st.get_block_entry(kf_step, tid, m.tensor_class)
                                    .ok()
                                    .map(|(entry, loc)| (kf_step, loc, entry.clone()))
                            })
                    } else {
                        None
                    };
                    (None, None, kf_opt)
                }
            } else {
                (None, None, None)
            };

            let prev_view = if compute_view
                && m.tensor_class == TensorClass::Master
                && is_summary_eligible_dtype(m.dtype)
                && view_cfg.tau_for(m.dtype).is_some()
            {
                let pv = if !force_keyframe && !batch_plan.opening_new_batch && same_active_tid {
                    ws.view_prev_cache
                        .get(&tid)
                        .filter(|pv| ws.batch_step_set.contains(&pv.step_id))
                        .cloned()
                } else {
                    None
                };
                Some(pv)
            } else {
                None
            };

            let master_elems = master_by_name.get(m.name.as_str()).map(|&(m_idx, _)| {
                metas[m_idx].shape.iter().copied().product::<u64>()
            });
            let need_m_stats = compute_exact
                && m.tensor_class == TensorClass::M
                && is_summary_eligible_dtype(m.dtype)
                && master_elems == Some(n_elems);
            let need_v_stats = compute_exact
                && m.tensor_class == TensorClass::V
                && is_summary_eligible_dtype(m.dtype)
                && master_elems == Some(n_elems);

            jobs.push(BatchEncodeJob {
                meta: m,
                data,
                tid,
                n_elems,
                derived_pair,
                prev_for_summary,
                prev_exact,
                kf_disk,
                prev_view,
                need_m_stats,
                need_v_stats,
                exact_zstd_level: i32::from(ws.config.exact_zstd_level),
                fast_ingest: ws.config.fast_ingest,
                policy: ws.config.predictor_policy,
                min_savings_pct: ws.config.min_delta_savings_pct.min(100),
                class_max_depth,
                view_cfg,
            });
        }
        Ok(jobs)
    }

    fn encode_tensor_job(
        st: &SeriesState,
        step_id: u64,
        job: &BatchEncodeJob<'_>,
        compute_exact: bool,
    ) -> Result<BatchEncodedOutput> {
        let t = job.meta;
        let data_slice = job.data.as_slice();
        let tid = job.tid;
        let is_eligible_master =
            t.tensor_class == TensorClass::Master && is_summary_eligible_dtype(t.dtype);

        let exact = if compute_exact {
            let mut summary_acc: Option<SummaryAccumulator> = None;
            let (block_bytes, pred_mode, chain_depth, ref_step_id) =
                if let Some((ref master_arc, rule)) = job.derived_pair {
                    let cfg = EncodeConfig {
                        tensor_id: tid,
                        step_id,
                        ref_step_id: 0,
                        block_version: 1,
                        tensor_class: TensorClass::Derived,
                        dtype: t.dtype,
                        pred_mode: PredMode::None,
                        transform_mode: TransformMode::DerivedExceptions,
                        derived_rule: rule,
                        codec: Codec::None,
                        chain_depth: 0,
                        zstd_level: 0,
                        chunk_elems: DEFAULT_CHUNK_ELEMS,
                    };
                    let bytes = encode_block(data_slice, Some(master_arc.as_slice()), &cfg, None)?;
                    (bytes, PredMode::None, 0u8, 0u64)
                } else if let Some(ref prev) = job.prev_exact {
                    if is_eligible_master {
                        summary_acc = Some(SummaryAccumulator::from_master(
                            step_id,
                            tid,
                            data_slice,
                            t.dtype,
                            Some((prev.step_id, prev.raw_bytes.as_slice(), t.dtype)),
                        )?);
                    }
                    if prev.chain_depth < job.class_max_depth {
                        let next_depth = prev.chain_depth + 1;
                        let mut sub_cfg = EncodeConfig::baseline(
                            tid,
                            step_id,
                            t.tensor_class,
                            t.dtype,
                            job.exact_zstd_level,
                        );
                        sub_cfg.pred_mode = PredMode::SubPrev;
                        sub_cfg.ref_step_id = prev.step_id;
                        sub_cfg.transform_mode =
                            default_transform_mode(t.dtype, PredMode::SubPrev);
                        sub_cfg.chain_depth = next_depth;

                        let skip_none_compare = job.fast_ingest
                            && matches!(t.tensor_class, TensorClass::Master | TensorClass::V)
                            && prev.chain_depth >= 1;

                        let use_sub = if skip_none_compare {
                            true
                        } else {
                            match job.policy {
                                PredictorPolicy::Sampled => sample_prefers_delta(
                                    data_slice,
                                    prev.raw_bytes.as_slice(),
                                    t.dtype,
                                    job.exact_zstd_level,
                                    DEFAULT_CHUNK_ELEMS,
                                    job.min_savings_pct,
                                )?,
                                PredictorPolicy::ExactDual => false,
                            }
                        };

                        if job.policy == PredictorPolicy::ExactDual && !skip_none_compare {
                            let sub_bytes = encode_block(
                                data_slice,
                                Some(prev.raw_bytes.as_slice()),
                                &sub_cfg,
                                None,
                            )?;
                            let none_cfg = EncodeConfig::baseline(
                                tid,
                                step_id,
                                t.tensor_class,
                                t.dtype,
                                job.exact_zstd_level,
                            );
                            let none_bytes = encode_block(data_slice, None, &none_cfg, None)?;
                            let keep_pct = usize::from(100u8 - job.min_savings_pct);
                            if sub_bytes.len().saturating_mul(100)
                                <= none_bytes.len().saturating_mul(keep_pct)
                            {
                                (sub_bytes, PredMode::SubPrev, next_depth, prev.step_id)
                            } else {
                                (none_bytes, PredMode::None, 0u8, 0u64)
                            }
                        } else if use_sub {
                            let sub_bytes = encode_block(
                                data_slice,
                                Some(prev.raw_bytes.as_slice()),
                                &sub_cfg,
                                None,
                            )?;
                            (sub_bytes, PredMode::SubPrev, next_depth, prev.step_id)
                        } else {
                            let none_cfg = EncodeConfig::baseline(
                                tid,
                                step_id,
                                t.tensor_class,
                                t.dtype,
                                job.exact_zstd_level,
                            );
                            let none_bytes = encode_block(data_slice, None, &none_cfg, None)?;
                            (none_bytes, PredMode::None, 0u8, 0u64)
                        }
                    } else {
                        let none_cfg = EncodeConfig::baseline(
                            tid,
                            step_id,
                            t.tensor_class,
                            t.dtype,
                            job.exact_zstd_level,
                        );
                        let none_bytes = encode_block(data_slice, None, &none_cfg, None)?;
                        (none_bytes, PredMode::None, 0u8, 0u64)
                    }
                } else {
                    let mut encoded_from_kf: Option<(Vec<u8>, PredMode, u8, u64)> = None;
                    if let Some((kf_step, loc, ref entry)) = job.kf_disk {
                        let file_opt: Option<&File> = match loc {
                            StepLoc::Segment(seg_id) => st.segments.get(&seg_id).map(|s| s.file()),
                            StepLoc::Wal => st.wal_file_ro.as_ref(),
                        };
                        if let Some(file) = file_opt {
                            let disk_kf = match ParsedDiskBlock::open(
                                file,
                                entry.file_offset,
                                entry.total_len,
                            ) {
                                Ok(kf) => Some(kf),
                                Err(ChronosError::InvalidState(_)) => None,
                                Err(e) => return Err(e),
                            };
                            if let Some(disk_kf) = disk_kf {
                                if disk_kf.header.n_elems == job.n_elems
                                    && disk_kf.header.dtype == t.dtype
                                {
                                    let mut sub_cfg = EncodeConfig::baseline(
                                        tid,
                                        step_id,
                                        t.tensor_class,
                                        t.dtype,
                                        job.exact_zstd_level,
                                    );
                                    sub_cfg.pred_mode = PredMode::SubKeyframe;
                                    sub_cfg.ref_step_id = kf_step;
                                    sub_cfg.transform_mode =
                                        default_transform_mode(t.dtype, PredMode::SubKeyframe);
                                    sub_cfg.chain_depth = 1;

                                    match job.policy {
                                        PredictorPolicy::Sampled => {
                                            if sample_prefers_disk_keyframe(
                                                data_slice,
                                                &disk_kf,
                                                job.exact_zstd_level,
                                                job.min_savings_pct,
                                            )? {
                                                let (sub_bytes, diff_sq_opt) =
                                                    encode_block_streaming_keyframe(
                                                        data_slice,
                                                        &disk_kf,
                                                        &sub_cfg,
                                                        is_eligible_master,
                                                    )?;
                                                if is_eligible_master {
                                                    summary_acc = Some(
                                                        SummaryAccumulator::from_master_with_diff_sq(
                                                            step_id,
                                                            tid,
                                                            data_slice,
                                                            t.dtype,
                                                            diff_sq_opt.map(|d| (kf_step, d)),
                                                        )?,
                                                    );
                                                }
                                                encoded_from_kf = Some((
                                                    sub_bytes,
                                                    PredMode::SubKeyframe,
                                                    1u8,
                                                    kf_step,
                                                ));
                                            }
                                        }
                                        PredictorPolicy::ExactDual => {
                                            let (sub_bytes, diff_sq_opt) =
                                                encode_block_streaming_keyframe(
                                                    data_slice,
                                                    &disk_kf,
                                                    &sub_cfg,
                                                    is_eligible_master,
                                                )?;
                                            let none_cfg = EncodeConfig::baseline(
                                                tid,
                                                step_id,
                                                t.tensor_class,
                                                t.dtype,
                                                job.exact_zstd_level,
                                            );
                                            let none_bytes =
                                                encode_block(data_slice, None, &none_cfg, None)?;
                                            let keep_pct = usize::from(100u8 - job.min_savings_pct);
                                            if sub_bytes.len().saturating_mul(100)
                                                <= none_bytes.len().saturating_mul(keep_pct)
                                            {
                                                if is_eligible_master {
                                                    summary_acc = Some(
                                                        SummaryAccumulator::from_master_with_diff_sq(
                                                            step_id,
                                                            tid,
                                                            data_slice,
                                                            t.dtype,
                                                            diff_sq_opt.map(|d| (kf_step, d)),
                                                        )?,
                                                    );
                                                }
                                                encoded_from_kf = Some((
                                                    sub_bytes,
                                                    PredMode::SubKeyframe,
                                                    1u8,
                                                    kf_step,
                                                ));
                                            } else {
                                                encoded_from_kf = Some((
                                                    none_bytes,
                                                    PredMode::None,
                                                    0u8,
                                                    0u64,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(res) = encoded_from_kf {
                        res
                    } else {
                        let none_cfg = EncodeConfig::baseline(
                            tid,
                            step_id,
                            t.tensor_class,
                            t.dtype,
                            job.exact_zstd_level,
                        );
                        let none_bytes = encode_block(data_slice, None, &none_cfg, None)?;
                        (none_bytes, PredMode::None, 0u8, 0u64)
                    }
                };

            if is_eligible_master && summary_acc.is_none() {
                let prev_ref = job
                    .prev_for_summary
                    .as_ref()
                    .map(|p| (p.step_id, p.raw_bytes.as_slice(), t.dtype));
                summary_acc = Some(SummaryAccumulator::from_master(
                    step_id, tid, data_slice, t.dtype, prev_ref,
                )?);
            }

            let m_stats = if job.need_m_stats {
                let exp_usize = usize::try_from(job.n_elems).map_err(|_| {
                    ChronosError::CorruptBlock("m element count overflows usize".to_string())
                })?;
                Some(SummaryAccumulator::compute_m_stats(
                    data_slice, t.dtype, exp_usize,
                )?)
            } else {
                None
            };
            let v_stats = if job.need_v_stats {
                let exp_usize = usize::try_from(job.n_elems).map_err(|_| {
                    ChronosError::CorruptBlock("v element count overflows usize".to_string())
                })?;
                Some(SummaryAccumulator::compute_v_stats(
                    data_slice, t.dtype, exp_usize,
                )?)
            } else {
                None
            };

            Some(ExactEncodedItem {
                block_bytes,
                pred_mode,
                chain_depth,
                ref_step_id,
                summary_acc,
                m_stats,
                v_stats,
                skip_cache: job.derived_pair.is_some(),
            })
        } else {
            None
        };

        let view = if let Some(ref pv_opt) = job.prev_view {
            let (ref_arg, prev_slice, units_since_kf) = match pv_opt {
                Some(pv) if pv.units_since_keyframe < job.view_cfg.view_keyframe => (
                    Some(pv.step_id),
                    Some(pv.w_hat.as_slice()),
                    pv.units_since_keyframe + 1,
                ),
                _ => (None, None, 1u32),
            };
            let (view_bytes, w_hat) = encode_view_unit(
                tid,
                step_id,
                ref_arg,
                data_slice,
                t.dtype,
                prev_slice,
                &job.view_cfg,
            )?;
            Some((
                ref_arg.unwrap_or(u64::MAX),
                units_since_kf,
                view_bytes,
                Arc::new(w_hat),
            ))
        } else {
            None
        };

        Ok(BatchEncodedOutput { exact, view })
    }

    fn extract_batch_map(
        provider: &mut dyn BatchTensorProvider,
        batch: &[usize],
        metas: &[TensorBatchMeta],
        master_by_name: &HashMap<&str, (usize, u32)>,
        include_derived_masters: bool,
    ) -> Result<HashMap<usize, TensorBytes>> {
        let mut extract_indices = batch.to_vec();
        if include_derived_masters {
            let in_batch: HashSet<usize> = batch.iter().copied().collect();
            let mut extra_seen: HashSet<usize> = HashSet::new();
            for &idx in batch {
                let m = &metas[idx];
                if m.tensor_class == TensorClass::Derived && matches!(m.dtype, DType::BF16 | DType::F16) {
                    if let Some(&(m_idx, _)) = master_by_name.get(m.name.as_str()) {
                        let m_meta = &metas[m_idx];
                        let n_elems = m.shape.iter().copied().product::<u64>();
                        let m_elems = m_meta.shape.iter().copied().product::<u64>();
                        if m_meta.dtype == DType::F32
                            && m_elems == n_elems
                            && !in_batch.contains(&m_idx)
                            && extra_seen.insert(m_idx)
                        {
                            extract_indices.push(m_idx);
                        }
                    }
                }
            }
        }
        let bufs = provider.extract_batch(&extract_indices)?;
        if bufs.len() != extract_indices.len() {
            return Err(ChronosError::InvalidState(format!(
                "BatchTensorProvider returned {} buffers for {} requested indices",
                bufs.len(),
                extract_indices.len()
            )));
        }
        let mut map = HashMap::with_capacity(extract_indices.len());
        for (idx, buf) in extract_indices.into_iter().zip(bufs) {
            map.insert(idx, buf);
        }
        Ok(map)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_exact_cache_update(
        ws: &mut WriteState,
        metrics: &AtomicMetrics,
        step_id: u64,
        m: &TensorBatchMeta,
        raw_arc: TensorBytes,
        tid: u32,
        pred_mode: PredMode,
        chain_depth: u8,
        skip_cache: bool,
        deferred_drops: &mut Vec<TensorBytes>,
    ) {
        let mut pinned_to_defer: Option<TensorBytes> = None;
        if !skip_cache {
            if pred_mode == PredMode::None {
                ws.last_keyframe.insert(tid, (step_id, 0));
            } else if let Some((_, span)) = ws.last_keyframe.get_mut(&tid) {
                *span = span.saturating_add(1);
            }
            let should_cache =
                m.tensor_class != TensorClass::M || ws.config.m_max_chain_depth > 0;
            if should_cache {
                let prio = class_cache_priority(m.tensor_class);
                let byte_len = raw_arc.len();
                if raw_arc.is_pinned_external() {
                    if ws.exact_prev_cache.can_accept_with_priority(&tid, prio, byte_len) {
                        // Copy pinned external buffer to pageable Vec on background Rust thread so
                        // `mlock` host slots return promptly to `PinnedBufferPool`.
                        let copied = TensorBytes::from_vec(raw_arc.as_slice().to_vec());
                        pinned_to_defer = Some(raw_arc);
                        let (_, evicted) = ws.exact_prev_cache.insert_with_priority(
                            tid,
                            prio,
                            byte_len,
                            ExactCacheItem {
                                step_id,
                                chain_depth,
                                raw_bytes: copied,
                            },
                        );
                        metrics.add_exact_cache_evictions(evicted);
                    } else {
                        ws.exact_prev_cache.remove(&tid);
                        pinned_to_defer = Some(raw_arc);
                    }
                } else {
                    let (_, evicted) = ws.exact_prev_cache.insert_with_priority(
                        tid,
                        prio,
                        byte_len,
                        ExactCacheItem {
                            step_id,
                            chain_depth,
                            raw_bytes: raw_arc,
                        },
                    );
                    metrics.add_exact_cache_evictions(evicted);
                }
            } else if raw_arc.is_pinned_external() {
                pinned_to_defer = Some(raw_arc);
            }
        } else if raw_arc.is_pinned_external() {
            pinned_to_defer = Some(raw_arc);
        }
        if let Some(p) = pinned_to_defer {
            deferred_drops.push(p);
        }
        ws.last_saved
            .insert((m.name.clone(), m.tensor_class), (step_id, tid));
    }

    #[inline]
    fn defer_pinned_bytes(bytes: TensorBytes, deferred_drops: &mut Vec<TensorBytes>) {
        if bytes.is_pinned_external() {
            deferred_drops.push(bytes);
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn write_step_records_to_wal(
        &self,
        ws: &mut WriteState,
        step_id: u64,
        batch_plan: &StepBatchPlan,
        metas: &[TensorBatchMeta],
        provider: &mut dyn BatchTensorProvider,
        tensor_ids: &[u32],
        small_records: &[SmallRecord],
        master_by_name: &HashMap<&str, (usize, u32)>,
        orig_wal_len: u64,
        deferred_drops: &mut Vec<TensorBytes>,
    ) -> Result<(
        u64,
        usize,
        IngestBlockCounts,
        WalCommittedStep,
        HashMap<u32, [u32; 64]>,
        HashMap<u32, u64>,
    )> {
        let exact_zstd_level = i32::from(ws.config.exact_zstd_level);

        let mut wal_entries: Vec<WalRecordEntry> =
            Vec::with_capacity(metas.len() * 2 + small_records.len());
        let mut step_blocks_meta: Vec<SegBlockEntry> = Vec::with_capacity(metas.len());
        let mut step_smalls_meta: Vec<SegSmallEntry> = Vec::with_capacity(small_records.len());
        let mut step_views_meta: Vec<SegViewEntry> = Vec::new();
        let mut step_summaries_meta: Vec<SegSummaryEntry> = Vec::new();

        let mut summary_accs: HashMap<&str, (u32, SummaryAccumulator)> = HashMap::new();
        let mut master_order: Vec<&str> = Vec::new();
        let mut m_stats_by_name: HashMap<&str, MStats> = HashMap::new();
        let mut v_stats_by_name: HashMap<&str, VStats> = HashMap::new();

        let mut cursor = orig_wal_len;
        let mut total_written = 0usize;
        let mut block_counts = IngestBlockCounts::default();

        let all_indices: Vec<usize> = (0..metas.len()).collect();
        let batches = partition_index_batches(&all_indices, metas, master_by_name, true);

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for batch in batches {
                let mut scope = DeferredBatchScope::new(deferred_drops);
                scope.extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, true)?;
                scope.jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &self.metrics,
                    batch_plan,
                    &batch,
                    metas,
                    &scope.extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    true,
                )?;
                let encoded = scope
                    .jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;

                for (job_idx, item) in encoded.into_iter().enumerate() {
                    let t = scope.jobs[job_idx].meta;
                    let tid = scope.jobs[job_idx].tid;
                    if let Some(ex) = item.exact {
                        let block_len = ex.block_bytes.len() as u64;
                        ws.wal_file.write_all(&ex.block_bytes)?;
                        total_written += ex.block_bytes.len();
                        block_counts.record(ex.pred_mode, ex.skip_cache);
                        wal_entries.push(WalRecordEntry {
                            kind: WalRecordKind::ExactBlock,
                            tensor_class: t.tensor_class as u8,
                            tensor_id: tid,
                            file_offset: cursor,
                            total_len: block_len,
                        });
                        step_blocks_meta.push(SegBlockEntry {
                            step_id,
                            tensor_id: tid,
                            tensor_class: t.tensor_class,
                            pred_mode: ex.pred_mode,
                            chain_depth: ex.chain_depth,
                            ref_step_id: ex.ref_step_id,
                            file_offset: cursor,
                            total_len: block_len,
                        });
                        cursor += block_len;

                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::commit_exact_cache_update(
                            ws,
                            &self.metrics,
                            step_id,
                            t,
                            job_data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                            scope.deferred,
                        );
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }

                        if let Some(acc) = ex.summary_acc {
                            master_order.push(t.name.as_str());
                            summary_accs.insert(t.name.as_str(), (tid, acc));
                        }
                        if let Some(ms) = ex.m_stats {
                            m_stats_by_name.insert(t.name.as_str(), ms);
                        }
                        if let Some(vs) = ex.v_stats {
                            v_stats_by_name.insert(t.name.as_str(), vs);
                        }
                    } else {
                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::defer_pinned_bytes(job_data, scope.deferred);
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }
                    }

                    if let Some((ref_step_or_max, units_since_kf, view_bytes, w_hat)) = item.view
                    {
                        let view_len = view_bytes.len() as u64;
                        ws.wal_file.write_all(&view_bytes)?;
                        total_written += view_bytes.len();
                        wal_entries.push(WalRecordEntry {
                            kind: WalRecordKind::View,
                            tensor_class: TensorClass::Master as u8,
                            tensor_id: tid,
                            file_offset: cursor,
                            total_len: view_len,
                        });
                        step_views_meta.push(SegViewEntry {
                            step_id,
                            tensor_id: tid,
                            ref_step_id: ref_step_or_max,
                            file_offset: cursor,
                            total_len: view_len,
                        });
                        cursor += view_len;

                        let sz = w_hat.len() * 4;
                        ws.view_prev_cache.insert(
                            tid,
                            sz,
                            ViewCacheItem {
                                step_id,
                                units_since_keyframe: units_since_kf,
                                w_hat,
                            },
                        );
                    }
                }
            }
        }

        let mut finished_summaries: Vec<TensorSummary> = Vec::with_capacity(master_order.len());
        for name in master_order {
            if let Some((tid, mut acc)) = summary_accs.remove(name) {
                if let Some(ms) = m_stats_by_name.get(name) {
                    acc.apply_m_stats(ms);
                }
                if let Some(vs) = v_stats_by_name.get(name) {
                    acc.apply_v_stats(vs);
                }
                let finished = acc.finish();
                let sum_bytes = finished.encode()?;
                finished_summaries.push(finished);
                let sum_len = sum_bytes.len() as u64;
                ws.wal_file.write_all(&sum_bytes)?;
                total_written += sum_bytes.len();
                wal_entries.push(WalRecordEntry {
                    kind: WalRecordKind::Summary,
                    tensor_class: TensorClass::Master as u8,
                    tensor_id: tid,
                    file_offset: cursor,
                    total_len: sum_len,
                });
                step_summaries_meta.push(SegSummaryEntry {
                    step_id,
                    tensor_id: tid,
                    file_offset: cursor,
                    total_len: sum_len,
                });
                cursor += sum_len;
            }
        }

        for s in small_records {
            let s_bytes = s.encode(Codec::Zstd, exact_zstd_level)?;
            let s_len = s_bytes.len() as u64;
            ws.wal_file.write_all(&s_bytes)?;
            total_written += s_bytes.len();
            wal_entries.push(WalRecordEntry {
                kind: WalRecordKind::Small,
                tensor_class: 0,
                tensor_id: 0,
                file_offset: cursor,
                total_len: s_len,
            });
            step_smalls_meta.push(SegSmallEntry {
                step_id,
                name: s.name.clone(),
                file_offset: cursor,
                total_len: s_len,
            });
            cursor += s_len;
        }

        let (batch_meta, next_v_hist, next_nonfinite) =
            evaluate_post_step_batch_meta(ws, batch_plan, &finished_summaries);
        let commit_bytes = WalCommitRecord {
            step_id,
            batch_meta,
            entries: wal_entries,
        }
        .encode()?;
        cursor += commit_bytes.len() as u64;
        ws.wal_file.write_all(&commit_bytes)?;
        total_written += commit_bytes.len();
        ws.wal_file.flush()?;
        ws.wal_file.sync_all()?;

        Ok((
            cursor,
            total_written,
            block_counts,
            WalCommittedStep {
                step_id,
                batch_meta,
                blocks: step_blocks_meta,
                smalls: step_smalls_meta,
                views: step_views_meta,
                summaries: step_summaries_meta,
            },
            next_v_hist,
            next_nonfinite,
        ))
    }

    fn commit_ws_batch_advance(
        ws: &mut WriteState,
        step_id: u64,
        plan: &StepBatchPlan,
        batch_meta: WalCommitBatchMeta,
        next_v_hist: HashMap<u32, [u32; 64]>,
        next_nonfinite: HashMap<u32, u64>,
    ) {
        if plan.opening_new_batch {
            ws.batch_step_set.clear();
        }
        ws.batch_step_set.insert(step_id);
        ws.current_batch_id = batch_meta.batch_id;
        ws.steps_in_batch = batch_meta.steps_in_batch;
        ws.batch_anchor_step_id = batch_meta.batch_anchor_step_id;
        ws.force_next_batch_reset = batch_meta.force_next_batch_reset;
        ws.ema_needs_reseed = batch_meta.ema_needs_reseed;
        ws.ema_median_upd_ratio = batch_meta.ema_median_upd_ratio;
        ws.prev_v_hist = next_v_hist;
        ws.prev_nonfinite = next_nonfinite;
        ws.step_ordinals.insert(step_id, plan.step_ordinal);
        ws.next_step_ordinal = plan.step_ordinal.saturating_add(1);
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_step_to_wal(
        &self,
        ws: &mut WriteState,
        step_id: u64,
        batch_plan: &StepBatchPlan,
        metas: &[TensorBatchMeta],
        provider: &mut dyn BatchTensorProvider,
        tensor_ids: &[u32],
        small_records: &[SmallRecord],
        master_by_name: &HashMap<&str, (usize, u32)>,
        deferred_drops: &mut Vec<TensorBytes>,
    ) -> Result<(usize, IngestBlockCounts)> {
        let orig_wal_len = ws.wal_len;
        let write_res = self.write_step_records_to_wal(
            ws,
            step_id,
            batch_plan,
            metas,
            provider,
            tensor_ids,
            small_records,
            master_by_name,
            orig_wal_len,
            deferred_drops,
        );
        let (cursor, total_written, block_counts, wal_step, next_v_hist, next_nonfinite) =
            match write_res {
                Ok(res) => res,
                Err(e) => {
                    // Roll back any partially appended bytes on O_APPEND WAL file so `ws.wal_len`
                    // and on-disk file length never diverge.
                    if ws.wal_file.set_len(orig_wal_len).is_err() {
                        if let Ok(trunc) =
                            OpenOptions::new().write(true).open(self.dir.join(WAL_FILENAME))
                        {
                            let _ = trunc.set_len(orig_wal_len);
                            let _ = trunc.sync_all();
                        }
                    } else {
                        let _ = ws.wal_file.sync_all();
                    }
                    ws.wal_len = orig_wal_len;
                    return Err(e);
                }
            };
        ws.wal_len = cursor;
        let committed_bm = wal_step.batch_meta;
        Self::commit_ws_batch_advance(
            ws,
            step_id,
            batch_plan,
            committed_bm,
            next_v_hist,
            next_nonfinite,
        );

        let should_flush = {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            ws.sync_batch_state_to_manifest(&mut st.manifest);
            st.wal_steps.insert(step_id, wal_step);
            st.step_to_loc.insert(step_id, StepLoc::Wal);
            st.wal_steps.len() >= ws.config.segment_steps as usize
                || ws.wal_len >= ws.config.segment_max_bytes
        };

        if should_flush {
            self.flush_with_write_state(ws)?;
        }

        Ok((total_written, block_counts))
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_step_direct_to_segment(
        &self,
        ws: &mut WriteState,
        step_id: u64,
        batch_plan: &StepBatchPlan,
        metas: &[TensorBatchMeta],
        provider: &mut dyn BatchTensorProvider,
        tensor_ids: &[u32],
        small_records: &[SmallRecord],
        mut next_manifest: SeriesManifest,
        master_by_name: &HashMap<&str, (usize, u32)>,
        deferred_drops: &mut Vec<TensorBytes>,
    ) -> Result<(usize, IngestBlockCounts)> {
        let has_wal_steps = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            !st.wal_steps.is_empty()
        };
        if has_wal_steps {
            self.flush_with_write_state(ws)?;
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            next_manifest = st.manifest.clone();
        }

        let next_seg_id = next_manifest.next_segment_id();
        let n_summary_slots = metas
            .iter()
            .filter(|m| m.tensor_class == TensorClass::Master && is_summary_eligible_dtype(m.dtype))
            .count();

        let exact_zstd_level = i32::from(ws.config.exact_zstd_level);

        let mut writer =
            StreamingSegmentWriter::create(&self.dir, next_seg_id, step_id, n_summary_slots)?;
        let mut summary_accs: HashMap<&str, (u32, SummaryAccumulator)> = HashMap::new();
        let mut pending_views: Vec<(u32, u64, Vec<u8>)> = Vec::new();
        let mut block_counts = IngestBlockCounts::default();

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;

            // Section 1: WEIGHTS (Master, Derived, Buffer) + fused single-pass VIEW & SUMMARY (`C3`)
            let weight_indices: Vec<usize> = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| is_weights_section_class(m.tensor_class))
                .map(|(i, _)| i)
                .collect();
            for batch in partition_index_batches(&weight_indices, metas, master_by_name, true) {
                let mut scope = DeferredBatchScope::new(deferred_drops);
                scope.extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, true)?;
                scope.jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &self.metrics,
                    batch_plan,
                    &batch,
                    metas,
                    &scope.extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    true,
                )?;
                let encoded = scope
                    .jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;
                for (job_idx, item) in encoded.into_iter().enumerate() {
                    let t = scope.jobs[job_idx].meta;
                    let tid = scope.jobs[job_idx].tid;
                    if let Some(ex) = item.exact {
                        block_counts.record(ex.pred_mode, ex.skip_cache);
                        writer.write_weight_block(
                            tid,
                            t.tensor_class,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.ref_step_id,
                            &ex.block_bytes,
                        )?;
                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::commit_exact_cache_update(
                            ws,
                            &self.metrics,
                            step_id,
                            t,
                            job_data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                            scope.deferred,
                        );
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }
                        if let Some(acc) = ex.summary_acc {
                            summary_accs.insert(t.name.as_str(), (tid, acc));
                        }
                    } else {
                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::defer_pinned_bytes(job_data, scope.deferred);
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }
                    }

                    if let Some((ref_step_or_max, units_since_kf, view_bytes, w_hat)) = item.view {
                        pending_views.push((tid, ref_step_or_max, view_bytes));
                        let sz = w_hat.len() * 4;
                        ws.view_prev_cache.insert(
                            tid,
                            sz,
                            ViewCacheItem {
                                step_id,
                                units_since_keyframe: units_since_kf,
                                w_hat,
                            },
                        );
                    }
                }
            }

            // Section 2: OPTIMIZER (M, V) in bounded parallel batches
            let opt_indices: Vec<usize> = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| !is_weights_section_class(m.tensor_class))
                .map(|(i, _)| i)
                .collect();
            for batch in partition_index_batches(&opt_indices, metas, master_by_name, false) {
                let mut scope = DeferredBatchScope::new(deferred_drops);
                scope.extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, false)?;
                scope.jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &self.metrics,
                    batch_plan,
                    &batch,
                    metas,
                    &scope.extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    false,
                )?;
                let encoded = scope
                    .jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;
                for (job_idx, item) in encoded.into_iter().enumerate() {
                    if let Some(ex) = item.exact {
                        let t = scope.jobs[job_idx].meta;
                        let tid = scope.jobs[job_idx].tid;
                        block_counts.record(ex.pred_mode, ex.skip_cache);
                        writer.write_optimizer_block(
                            tid,
                            t.tensor_class,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.ref_step_id,
                            &ex.block_bytes,
                        )?;
                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::commit_exact_cache_update(
                            ws,
                            &self.metrics,
                            step_id,
                            t,
                            job_data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                            scope.deferred,
                        );
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }
                        if let Some((_, acc)) = summary_accs.get_mut(t.name.as_str()) {
                            if let Some(ref ms) = ex.m_stats {
                                acc.apply_m_stats(ms);
                            }
                            if let Some(ref vs) = ex.v_stats {
                                acc.apply_v_stats(vs);
                            }
                        }
                    } else {
                        let job_data = std::mem::replace(
                            &mut scope.jobs[job_idx].data,
                            TensorBytes::from_vec(Vec::new()),
                        );
                        Self::defer_pinned_bytes(job_data, scope.deferred);
                        if let Some((master_b, _)) = scope.jobs[job_idx].derived_pair.take() {
                            Self::defer_pinned_bytes(master_b, scope.deferred);
                        }
                    }
                }
            }
        }

        // Section 3: VIEW (flush compressed ViewUnits buffered during Section 1 pass)
        pending_views.sort_by_key(|(tid, _, _)| *tid);
        for (tid, ref_step_or_max, view_bytes) in pending_views {
            writer.write_view(tid, ref_step_or_max, &view_bytes)?;
        }

        // Section 4: SMALL
        for s in small_records {
            let s_bytes = s.encode(Codec::Zstd, exact_zstd_level)?;
            writer.write_small(s.name.clone(), &s_bytes)?;
        }

        // Section 0 backfill + sync + atomic rename + manifest commit
        let mut encoded_summaries = Vec::with_capacity(summary_accs.len());
        let mut finished_summaries = Vec::with_capacity(summary_accs.len());
        for (_, (tid, acc)) in summary_accs {
            let finished = acc.finish();
            let sum_bytes = finished.encode()?;
            finished_summaries.push(finished);
            encoded_summaries.push((tid, sum_bytes));
        }
        finished_summaries.sort_by_key(|s| s.tensor_id);
        let (batch_meta, next_v_hist, next_nonfinite) =
            evaluate_post_step_batch_meta(ws, batch_plan, &finished_summaries);
        let seg_batch_id = batch_plan.batch_id;
        let (meta, reader) = writer.finish_with_batch(encoded_summaries, seg_batch_id)?;

        Self::commit_ws_batch_advance(
            ws,
            step_id,
            batch_plan,
            batch_meta,
            next_v_hist,
            next_nonfinite,
        );
        next_manifest.segments.push(meta.clone());
        ws.sync_batch_state_to_manifest(&mut next_manifest);
        next_manifest.save_atomic(&self.dir)?;

        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            st.segments.insert(meta.segment_id, Arc::new(reader));
            st.step_to_loc
                .insert(step_id, StepLoc::Segment(meta.segment_id));
        }

        Ok((meta.file_len as usize, block_counts))
    }

    /// Explicitly flushes all committed WAL steps into a new unified `sNNNNNN.seg` (`US-03`).
    pub fn flush(&self) -> Result<Option<SegmentMeta>> {
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        self.flush_with_write_state(&mut ws)
    }

    pub(super) fn flush_with_write_state(&self, ws: &mut WriteState) -> Result<Option<SegmentMeta>> {
        let (next_seg_id, wal_steps_vec, mut next_manifest) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            if st.wal_steps.is_empty() {
                return Ok(None);
            }
            let steps: Vec<WalCommittedStep> = st.wal_steps.values().cloned().collect();
            (st.manifest.next_segment_id(), steps, st.manifest.clone())
        };

        let flush_start = Instant::now();

        let wal_refs: Vec<&WalCommittedStep> = wal_steps_vec.iter().collect();
        let seg_batch_id = wal_steps_vec
            .last()
            .map(|s| s.batch_meta.batch_id)
            .unwrap_or(next_manifest.current_batch_id);
        let wal_ro = File::open(self.dir.join(WAL_FILENAME))?;
        let (meta, reader) = SegmentWriter::write_segment_from_wal(
            &self.dir,
            next_seg_id,
            seg_batch_id,
            &wal_ro,
            &wal_refs,
        )?;

        next_manifest.segments.push(meta.clone());
        ws.sync_batch_state_to_manifest(&mut next_manifest);
        next_manifest.save_atomic(&self.dir)?;

        // Update state mapping to the flushed segment BEFORE truncating wal.log so concurrent
        // readers holding `state.read()` never see `StepLoc::Wal` against a zero-length WAL.
        let wal_path = self.dir.join(WAL_FILENAME);
        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            st.segments.insert(meta.segment_id, Arc::new(reader));
            st.wal_steps.clear();
            for step in &wal_steps_vec {
                st.step_to_loc
                    .insert(step.step_id, StepLoc::Segment(meta.segment_id));
            }

            let trunc = OpenOptions::new().write(true).open(&wal_path)?;
            trunc.set_len(0)?;
            trunc.sync_all()?;
            drop(trunc);
            sync_dir(&self.dir);
            ws.wal_file = OpenOptions::new()
                .create(true)
                .read(true)
                .append(true)
                .open(&wal_path)?;
            ws.wal_len = 0;
            st.wal_file_ro = Some(File::open(&wal_path)?);
        }

        self.metrics.record_flush(elapsed_ns(flush_start));
        Ok(Some(meta))
    }
}

/// Metadata for a single tensor supplied via [`BatchTensorProvider`].
#[derive(Debug, Clone)]
pub struct TensorBatchMeta {
    pub name: String,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub expected_bytes: usize,
}

/// Streaming tensor payload provider extracting bounded `<= 96 MiB` batches lazily (`PB-v2-05`).
pub trait BatchTensorProvider: Send {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn meta(&self, idx: usize) -> &TensorBatchMeta;
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>>;
}

/// File byte-range descriptor for native `O(96 MiB)` streaming ingestion (`P6.1-B`).
#[derive(Debug, Clone)]
pub struct FileRangeSpec {
    pub meta: TensorBatchMeta,
    pub file_offset: u64,
}

/// Native Rust `pread`-backed provider reading bounded `<= 96 MiB` batches directly from a checkpoint file (`P6.1-B`).
pub(super) struct FileRangeBatchProvider {
    file: File,
    specs: Vec<FileRangeSpec>,
}

impl FileRangeBatchProvider {
    pub(super) fn open(path: &Path, specs: Vec<FileRangeSpec>) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        for spec in &specs {
            let tmp_schema = TensorSchema {
                tensor_id: 0,
                tensor_class: spec.meta.tensor_class,
                dtype: spec.meta.dtype,
                shape: spec.meta.shape.clone(),
                name: spec.meta.name.clone(),
            };
            let expected_bytes = tmp_schema.byte_len()?;
            if spec.meta.expected_bytes != expected_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "tensor '{}' ({:?}) expected_bytes {} != schema len {expected_bytes}",
                    spec.meta.name, spec.meta.tensor_class, spec.meta.expected_bytes
                )));
            }
            let end = spec
                .file_offset
                .checked_add(expected_bytes as u64)
                .ok_or_else(|| {
                    ChronosError::CorruptBlock(format!(
                        "file range overflow for tensor '{}'",
                        spec.meta.name
                    ))
                })?;
            if end > file_len {
                return Err(ChronosError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "tensor '{}' byte range [{}, {}) exceeds file length {}",
                        spec.meta.name, spec.file_offset, end, file_len
                    ),
                )));
            }
        }
        Ok(Self { file, specs })
    }
}

impl BatchTensorProvider for FileRangeBatchProvider {
    fn len(&self) -> usize {
        self.specs.len()
    }

    fn meta(&self, idx: usize) -> &TensorBatchMeta {
        &self.specs[idx].meta
    }

    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
        if indices.len() <= 1 {
            let mut out = Vec::with_capacity(indices.len());
            for &idx in indices {
                let spec = &self.specs[idx];
                let raw = crate::segment::read_exact_at(
                    &self.file,
                    spec.file_offset,
                    spec.meta.expected_bytes,
                )?;
                out.push(TensorBytes::from_vec(raw));
            }
            return Ok(out);
        }
        indices
            .par_iter()
            .map(|&idx| {
                let spec = &self.specs[idx];
                let raw = crate::segment::read_exact_at(
                    &self.file,
                    spec.file_offset,
                    spec.meta.expected_bytes,
                )?;
                Ok(TensorBytes::from_vec(raw))
            })
            .collect()
    }
}

/// File byte-range descriptor targeting one file in a multi-file sharded checkpoint.
#[derive(Debug, Clone)]
pub struct MultiFileRangeSpec {
    pub meta: TensorBatchMeta,
    pub file_idx: usize,
    pub file_offset: u64,
}

/// Native Rust `pread`-backed provider streaming bounded `<= 96 MiB` batches across multiple files.
pub(super) struct MultiFileRangeBatchProvider {
    files: Vec<File>,
    specs: Vec<MultiFileRangeSpec>,
}

impl MultiFileRangeBatchProvider {
    pub(super) fn open(paths: &[std::path::PathBuf], specs: Vec<MultiFileRangeSpec>) -> Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        let mut file_lens = Vec::with_capacity(paths.len());
        for p in paths {
            let f = File::open(p)?;
            let len = f.metadata()?.len();
            files.push(f);
            file_lens.push(len);
        }
        for spec in &specs {
            if spec.file_idx >= files.len() {
                return Err(ChronosError::InvalidState(format!(
                    "tensor '{}' file_idx {} out of range ({} files)",
                    spec.meta.name,
                    spec.file_idx,
                    files.len()
                )));
            }
            let tmp_schema = TensorSchema {
                tensor_id: 0,
                tensor_class: spec.meta.tensor_class,
                dtype: spec.meta.dtype,
                shape: spec.meta.shape.clone(),
                name: spec.meta.name.clone(),
            };
            let expected_bytes = tmp_schema.byte_len()?;
            if spec.meta.expected_bytes != expected_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "tensor '{}' ({:?}) expected_bytes {} != schema len {expected_bytes}",
                    spec.meta.name, spec.meta.tensor_class, spec.meta.expected_bytes
                )));
            }
            let end = spec
                .file_offset
                .checked_add(expected_bytes as u64)
                .ok_or_else(|| {
                    ChronosError::CorruptBlock(format!(
                        "file range overflow for tensor '{}'",
                        spec.meta.name
                    ))
                })?;
            let file_len = file_lens[spec.file_idx];
            if end > file_len {
                return Err(ChronosError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "tensor '{}' byte range [{}, {}) exceeds file[{}] length {}",
                        spec.meta.name, spec.file_offset, end, spec.file_idx, file_len
                    ),
                )));
            }
        }
        Ok(Self { files, specs })
    }
}

impl BatchTensorProvider for MultiFileRangeBatchProvider {
    fn len(&self) -> usize {
        self.specs.len()
    }

    fn meta(&self, idx: usize) -> &TensorBatchMeta {
        &self.specs[idx].meta
    }

    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
        if indices.len() <= 1 {
            let mut out = Vec::with_capacity(indices.len());
            for &idx in indices {
                let spec = &self.specs[idx];
                let raw = crate::segment::read_exact_at(
                    &self.files[spec.file_idx],
                    spec.file_offset,
                    spec.meta.expected_bytes,
                )?;
                out.push(TensorBytes::from_vec(raw));
            }
            return Ok(out);
        }
        indices
            .par_iter()
            .map(|&idx| {
                let spec = &self.specs[idx];
                let raw = crate::segment::read_exact_at(
                    &self.files[spec.file_idx],
                    spec.file_offset,
                    spec.meta.expected_bytes,
                )?;
                Ok(TensorBytes::from_vec(raw))
            })
            .collect()
    }
}

/// Helper adapter wrapping borrowed `&[TensorInput]` for batched ingestion.
pub(super) struct SliceBatchProvider<'a> {
    tensors: &'a [TensorInput],
    metas: Vec<TensorBatchMeta>,
}

impl<'a> SliceBatchProvider<'a> {
    pub(super) fn new(tensors: &'a [TensorInput]) -> Result<Self> {
        let mut metas = Vec::with_capacity(tensors.len());
        for t in tensors {
            let tmp_schema = TensorSchema {
                tensor_id: 0,
                tensor_class: t.tensor_class,
                dtype: t.dtype,
                shape: t.shape.clone(),
                name: t.name.clone(),
            };
            let expected_bytes = tmp_schema.byte_len()?;
            if t.data.len() != expected_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "tensor '{}' ({:?}) data len {} != expected schema len {}",
                    t.name,
                    t.tensor_class,
                    t.data.len(),
                    expected_bytes
                )));
            }
            metas.push(TensorBatchMeta {
                name: t.name.clone(),
                tensor_class: t.tensor_class,
                dtype: t.dtype,
                shape: t.shape.clone(),
                expected_bytes,
            });
        }
        Ok(Self { tensors, metas })
    }
}

impl BatchTensorProvider for SliceBatchProvider<'_> {
    fn len(&self) -> usize {
        self.metas.len()
    }
    fn meta(&self, idx: usize) -> &TensorBatchMeta {
        &self.metas[idx]
    }
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
        Ok(indices
            .iter()
            .map(|&idx| TensorBytes::from_vec(self.tensors[idx].data.clone()))
            .collect())
    }
}

/// Zero-copy adapter moving owned/shared `Vec<SharedTensorInput>` buffers out batch-by-batch.
pub(super) struct OwnedBatchProvider {
    metas: Vec<TensorBatchMeta>,
    payloads: Vec<Option<TensorBytes>>,
    remaining_uses: Vec<u8>,
}

impl OwnedBatchProvider {
    pub(super) fn new(tensors: Vec<SharedTensorInput>) -> Result<Self> {
        let mut metas = Vec::with_capacity(tensors.len());
        let mut payloads = Vec::with_capacity(tensors.len());
        for t in tensors {
            let tmp_schema = TensorSchema {
                tensor_id: 0,
                tensor_class: t.tensor_class,
                dtype: t.dtype,
                shape: t.shape.clone(),
                name: t.name.clone(),
            };
            let expected_bytes = tmp_schema.byte_len()?;
            if t.data.len() != expected_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "tensor '{}' ({:?}) data len {} != expected schema len {}",
                    t.name,
                    t.tensor_class,
                    t.data.len(),
                    expected_bytes
                )));
            }
            metas.push(TensorBatchMeta {
                name: t.name,
                tensor_class: t.tensor_class,
                dtype: t.dtype,
                shape: t.shape,
                expected_bytes,
            });
            payloads.push(Some(t.data));
        }
        // In CKSG v3 (`C3`), both WAL and Direct-to-Segment modes perform a single pass over
        // `Master` (fusing `SEC_WEIGHTS` + `SEC_VIEW` + `SEC_SUMMARY` and pairing `Derived`
        // inside the same batch). Every tensor is extracted at most once (`1u8`).
        let remaining_uses = vec![1u8; metas.len()];
        Ok(Self {
            metas,
            payloads,
            remaining_uses,
        })
    }
}

impl BatchTensorProvider for OwnedBatchProvider {
    fn len(&self) -> usize {
        self.metas.len()
    }
    fn meta(&self, idx: usize) -> &TensorBatchMeta {
        &self.metas[idx]
    }
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let rem = self.remaining_uses[idx];
            if rem > 1 {
                self.remaining_uses[idx] = rem - 1;
                let payload = self.payloads[idx].as_ref().ok_or_else(|| {
                    ChronosError::InvalidState(format!(
                        "OwnedBatchProvider missing retained payload for idx {idx}"
                    ))
                })?;
                out.push(payload.clone());
            } else {
                self.remaining_uses[idx] = 0;
                let payload = self.payloads[idx].take().ok_or_else(|| {
                    ChronosError::InvalidState(format!(
                        "OwnedBatchProvider payload already consumed for idx {idx}"
                    ))
                })?;
                out.push(payload);
            }
        }
        Ok(out)
    }
}

struct DeferredBatchScope<'a, 'm> {
    extracted: HashMap<usize, TensorBytes>,
    jobs: Vec<BatchEncodeJob<'m>>,
    deferred: &'a mut Vec<TensorBytes>,
}

impl<'a, 'm> DeferredBatchScope<'a, 'm> {
    fn new(deferred: &'a mut Vec<TensorBytes>) -> Self {
        Self {
            extracted: HashMap::new(),
            jobs: Vec::new(),
            deferred,
        }
    }
}

impl Drop for DeferredBatchScope<'_, '_> {
    fn drop(&mut self) {
        for mut job in self.jobs.drain(..) {
            if job.data.is_pinned_external() {
                self.deferred.push(job.data);
            }
            if let Some((master_b, _)) = job.derived_pair.take() {
                if master_b.is_pinned_external() {
                    self.deferred.push(master_b);
                }
            }
        }
        for (_, b) in self.extracted.drain() {
            if b.is_pinned_external() {
                self.deferred.push(b);
            }
        }
    }
}

struct BatchEncodeJob<'a> {
    meta: &'a TensorBatchMeta,
    data: TensorBytes,
    tid: u32,
    n_elems: u64,
    derived_pair: Option<(TensorBytes, DerivedRule)>,
    prev_for_summary: Option<ExactCacheItem>,
    prev_exact: Option<ExactCacheItem>,
    kf_disk: Option<(u64, StepLoc, SegBlockEntry)>,
    prev_view: Option<Option<ViewCacheItem>>,
    need_m_stats: bool,
    need_v_stats: bool,
    exact_zstd_level: i32,
    fast_ingest: bool,
    policy: PredictorPolicy,
    min_savings_pct: u8,
    class_max_depth: u8,
    view_cfg: ViewConfig,
}

struct ExactEncodedItem {
    block_bytes: Vec<u8>,
    pred_mode: PredMode,
    chain_depth: u8,
    ref_step_id: u64,
    summary_acc: Option<SummaryAccumulator>,
    m_stats: Option<MStats>,
    v_stats: Option<VStats>,
    skip_cache: bool,
}

type EncodedViewOutput = (u64, u32, Vec<u8>, Arc<Vec<f32>>);

struct BatchEncodedOutput {
    exact: Option<ExactEncodedItem>,
    view: Option<EncodedViewOutput>,
}

pub(super) fn partition_index_batches(
    indices: &[usize],
    metas: &[TensorBatchMeta],
    master_by_name: &HashMap<&str, (usize, u32)>,
    pair_derived_with_master: bool,
) -> Vec<Vec<usize>> {
    partition_index_batches_with_target(
        indices,
        metas,
        master_by_name,
        pair_derived_with_master,
        INGEST_BATCH_TARGET_BYTES,
    )
}

pub(super) fn partition_index_batches_with_target(
    indices: &[usize],
    metas: &[TensorBatchMeta],
    master_by_name: &HashMap<&str, (usize, u32)>,
    pair_derived_with_master: bool,
    target_bytes: usize,
) -> Vec<Vec<usize>> {
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0usize;

    if !pair_derived_with_master {
        for &idx in indices {
            let len = metas[idx].expected_bytes;
            if !current.is_empty() && current_bytes.saturating_add(len) > target_bytes {
                batches.push(std::mem::take(&mut current));
                current_bytes = 0;
            }
            current.push(idx);
            current_bytes = current_bytes.saturating_add(len);
        }
        if !current.is_empty() {
            batches.push(current);
        }
        return batches;
    }

    let in_scope: HashSet<usize> = indices.iter().copied().collect();
    let mut derived_for_master: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut paired_derived: HashSet<usize> = HashSet::new();
    for &idx in indices {
        let m = &metas[idx];
        if m.tensor_class == TensorClass::Derived && matches!(m.dtype, DType::BF16 | DType::F16) {
            if let Some(&(m_idx, _)) = master_by_name.get(m.name.as_str()) {
                let m_meta = &metas[m_idx];
                let d_elems: u64 = m.shape.iter().copied().product();
                let m_elems: u64 = m_meta.shape.iter().copied().product();
                if m_meta.dtype == DType::F32 && m_elems == d_elems && in_scope.contains(&m_idx) {
                    derived_for_master.entry(m_idx).or_default().push(idx);
                    paired_derived.insert(idx);
                }
            }
        }
    }

    let mut units: Vec<Vec<usize>> = Vec::with_capacity(indices.len());
    for &idx in indices {
        if paired_derived.contains(&idx) {
            continue;
        }
        let mut unit = vec![idx];
        if let Some(ds) = derived_for_master.get(&idx) {
            unit.extend(ds.iter().copied());
        }
        units.push(unit);
    }

    units.sort_by(|a, b| {
        let ma = &metas[a[0]];
        let mb = &metas[b[0]];
        (ma.name.as_str(), ma.tensor_class as u8, a[0]).cmp(&(
            mb.name.as_str(),
            mb.tensor_class as u8,
            b[0],
        ))
    });

    for unit in units {
        let unit_bytes: usize = unit.iter().map(|&i| metas[i].expected_bytes).sum();
        if !current.is_empty() && current_bytes.saturating_add(unit_bytes) > target_bytes {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.extend(unit);
        current_bytes = current_bytes.saturating_add(unit_bytes);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}
