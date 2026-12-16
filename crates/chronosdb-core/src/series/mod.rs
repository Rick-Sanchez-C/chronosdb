//! Unified ChronosDB v2 storage engine (`SeriesStore`): WAL + single segment format + online `SUB_PREV`, `View`, and `Summary`.

mod average;
mod cache;
mod forest;
mod ingest;
mod metrics;
mod optimize;
mod prune;
mod read;
#[cfg(test)]
mod tests;

pub use ingest::{BatchTensorProvider, FileRangeSpec, MultiFileRangeSpec, TensorBatchMeta};
pub use metrics::StoreMetrics;
pub use optimize::{
    OfflineStepInput, OfflineTensorEntry, OfflineTensorSource, OptimizeConfig, OptimizePreset,
    OptimizeReport, DEFAULT_OPTIMIZE_MAX_DEPTH, DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS,
    DEFAULT_OPTIMIZE_MAX_OPEN_FDS, DEFAULT_OPTIMIZE_MAX_READ_AMP, DEFAULT_OPTIMIZE_STRIPE_BYTES,
    DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES,
};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

use rayon::prelude::*;

use crate::block::PredictorPolicy;
use crate::error::{ChronosError, Result};
use crate::manifest::{
    SeriesManifest, DEFAULT_DELTA_BATCH_STEPS, DEFAULT_EXACT_ZSTD_LEVEL, DEFAULT_SEGMENT_STEPS,
};
use crate::segment::{segment_filename, sync_dir, SegmentReader};
use crate::summary::{TensorSummary, SUMMARY_FLAG_HAS_V};
use crate::sysmem::{auto_exact_cache_budget, available_ram_per_rank_bytes, local_world_size};
use crate::types::{
    DType, PredMode, SegmentTierState, TensorClass, BATCH_ID_UNPARTITIONED,
    DEFAULT_MAX_CHAIN_DEPTH, MAX_CHAIN_DEPTH,
};
use crate::view::ViewConfig;
use crate::wal::{scan_wal, WalCommittedStep, WAL_FILENAME};
use crate::wire::{BlockHeader, SmallRecord};

use cache::{ExactCacheItem, PriorityByteLruCache, ViewCacheItem};
use metrics::{elapsed_ns, AtomicMetrics};

/// Default byte budget per parallel encoding batch during step ingestion (`96 MiB`).
const INGEST_BATCH_TARGET_BYTES: usize = 96 * 1024 * 1024;

/// Default byte budget for cached reconstructed `View` `ŵ_prev` buffers (`512 MiB`).
pub const DEFAULT_MAX_VIEW_CACHE_BYTES: usize = 512 * 1024 * 1024;
/// Legacy constant byte budget for cached exact previous-step buffers (`512 MiB`).
pub const DEFAULT_MAX_EXACT_PREV_CACHE_BYTES: usize = 512 * 1024 * 1024;
/// Default max WAL byte threshold before triggering an automatic segment flush (`4 GiB`).
pub const DEFAULT_SEGMENT_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Default step payload threshold above which steps stream directly to `sNNNNNN.seg.tmp` (`256 MiB`, `US-08`).
pub const DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;
/// Default minimum compression savings percentage (`10%`) required to select delta coding (`US-10`).
pub const DEFAULT_MIN_DELTA_SAVINGS_PCT: u8 = 10;
/// Default maximum step span before refreshing an on-disk `SUB_KEYFRAME` anchor (`US-09`).
pub const DEFAULT_MAX_KEYFRAME_SPAN: u32 = 8;
/// Default opt-in async staging pool capacity (`0` = disabled by default).
pub const DEFAULT_ASYNC_STAGING_POOL_BYTES: usize = 0;
/// Default memory-pressure relief policy for the async staging pool (`true`).
pub const DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF: bool = true;
/// Default minimum per-rank available RAM floor (`2 GiB`) before shedding recycled staging buffers.
pub const DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default minimum per-rank available RAM percentage (`15%`) before shedding recycled staging buffers.
pub const DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT: u8 = 15;

/// Memory budget policy for `exact_prev_cache` (`US-09`, `PB-v2-06`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheBudget {
    /// Automatically size to `min(2 GiB, 5% of available host RAM)` at store creation/open.
    #[default]
    Auto,
    /// Explicit byte cap.
    Bytes(usize),
}

/// Diagnostic warning categories emitted when cache/view configuration mismatches model or host RAM (`PB-v2-06`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConfigWarningKind {
    CacheUndersizedForModel,
    AutoCacheHybridSpill,
    CacheOomRisk,
    StagingPoolOomRisk,
    ViewEnabledForLowPrecision,
    ViewCacheUndersized,
    DeltaBatchStepsTooSmall,
}

impl ConfigWarningKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::CacheUndersizedForModel => "cache_undersized_for_model",
            Self::AutoCacheHybridSpill => "auto_cache_hybrid_spill",
            Self::CacheOomRisk => "cache_oom_risk",
            Self::StagingPoolOomRisk => "staging_pool_oom_risk",
            Self::ViewEnabledForLowPrecision => "view_enabled_for_low_precision",
            Self::ViewCacheUndersized => "view_cache_undersized",
            Self::DeltaBatchStepsTooSmall => "delta_batch_steps_too_small",
        }
    }
}

/// Severity mapped to Python `ChronosConfigWarning` (`Config`) or `ResourceWarning` (`Resource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningSeverity {
    Config,
    Resource,
}

/// Structured configuration diagnostic entry (`PB-v2-06`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigWarning {
    pub kind: ConfigWarningKind,
    pub code: &'static str,
    pub severity: WarningSeverity,
    pub message: String,
    pub recommended_action: String,
    pub schema_epoch: u64,
}

/// Snapshot of online delta-batch isolation, early-reset, and O(1) auto-prune state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPolicySnapshot {
    pub delta_batch_steps: u32,
    pub early_batch_reset: bool,
    pub auto_prune_keep_steps: Option<u32>,
    pub auto_prune_keep_views: bool,
    pub current_batch_id: u64,
    pub steps_in_batch: u32,
    pub batch_anchor_step_id: Option<u64>,
    pub force_next_batch_reset: bool,
    pub max_chain_depth: u8,
}

/// Configuration for creating or opening a v3 [`SeriesStore`].
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesConfig {
    pub segment_steps: u32,
    pub delta_batch_steps: u32,
    pub early_batch_reset: bool,
    pub auto_prune_keep_steps: Option<u32>,
    pub auto_prune_keep_views: bool,
    pub segment_max_bytes: u64,
    pub direct_segment_threshold_bytes: u64,
    pub max_chain_depth: u8,
    pub m_max_chain_depth: u8,
    pub min_delta_savings_pct: u8,
    pub max_keyframe_span: u32,
    pub exact_zstd_level: u8,
    /// When `true`, skips `NONE` dual-encoding on `Master` and `V` for `k >= 2` (`prev_chain_depth >= 1`).
    pub fast_ingest: bool,
    pub predictor_policy: PredictorPolicy,
    pub view: ViewConfig,
    pub max_view_cache_bytes: usize,
    pub exact_cache_budget: CacheBudget,
    pub max_exact_prev_cache_bytes: usize,
    pub async_staging_pool_bytes: usize,
    pub async_staging_pressure_relief: bool,
    pub async_staging_min_avail_bytes: u64,
    pub async_staging_min_avail_pct: u8,
}

impl SeriesConfig {
    /// Resolves `(effective_budget_mode, effective_byte_cap)` respecting both `exact_cache_budget` and
    /// direct edits to `max_exact_prev_cache_bytes`.
    #[must_use]
    pub fn resolve_exact_cache_budget(&self) -> (CacheBudget, usize) {
        let mode = if self.exact_cache_budget == CacheBudget::Auto
            && self.max_exact_prev_cache_bytes != DEFAULT_MAX_EXACT_PREV_CACHE_BYTES
        {
            CacheBudget::Bytes(self.max_exact_prev_cache_bytes)
        } else {
            self.exact_cache_budget
        };
        let bytes = match mode {
            CacheBudget::Auto => auto_exact_cache_budget(),
            CacheBudget::Bytes(b) => b,
        };
        (mode, bytes)
    }
}

impl Default for SeriesConfig {
    fn default() -> Self {
        Self {
            segment_steps: DEFAULT_SEGMENT_STEPS,
            delta_batch_steps: DEFAULT_DELTA_BATCH_STEPS,
            early_batch_reset: true,
            auto_prune_keep_steps: None,
            auto_prune_keep_views: false,
            segment_max_bytes: DEFAULT_SEGMENT_MAX_BYTES,
            direct_segment_threshold_bytes: DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES,
            max_chain_depth: DEFAULT_MAX_CHAIN_DEPTH,
            m_max_chain_depth: 0,
            min_delta_savings_pct: DEFAULT_MIN_DELTA_SAVINGS_PCT,
            max_keyframe_span: DEFAULT_MAX_KEYFRAME_SPAN,
            exact_zstd_level: DEFAULT_EXACT_ZSTD_LEVEL,
            fast_ingest: false,
            predictor_policy: PredictorPolicy::Sampled,
            view: ViewConfig::default(),
            max_view_cache_bytes: DEFAULT_MAX_VIEW_CACHE_BYTES,
            exact_cache_budget: CacheBudget::Auto,
            max_exact_prev_cache_bytes: DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
            async_staging_pool_bytes: DEFAULT_ASYNC_STAGING_POOL_BYTES,
            async_staging_pressure_relief: DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
            async_staging_min_avail_bytes: DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES,
            async_staging_min_avail_pct: DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
        }
    }
}

/// Shared or owned byte payload backing zero-copy `PyBytes`, staging pools, pinned D2H buffers, and `exact_prev_cache`.
#[derive(Clone)]
pub enum TensorBytes {
    Vec(Arc<Vec<u8>>),
    Shared(Arc<dyn AsRef<[u8]> + Send + Sync>),
    /// External page-locked (`mlock`) buffer: never retained directly in `exact_prev_cache`,
    /// and deferred for drop outside `write_state` so `Drop` never contends on locks.
    PinnedExternal(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

impl TensorBytes {
    #[inline]
    #[must_use]
    pub fn from_vec(data: Vec<u8>) -> Self {
        Self::Vec(Arc::new(data))
    }

    #[inline]
    #[must_use]
    pub fn from_shared<T>(owner: T) -> Self
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self::Shared(Arc::new(owner))
    }

    #[inline]
    #[must_use]
    pub fn from_pinned_external<T>(owner: T) -> Self
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self::PinnedExternal(Arc::new(owner))
    }

    #[inline]
    #[must_use]
    pub const fn is_pinned_external(&self) -> bool {
        matches!(self, Self::PinnedExternal(_))
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::Shared(s) | Self::PinnedExternal(s) => {
                let inner: &(dyn AsRef<[u8]> + Send + Sync) = &**s;
                inner.as_ref()
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

impl AsRef<[u8]> for TensorBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for TensorBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for TensorBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorBytes")
            .field("len", &self.len())
            .finish()
    }
}

/// Owned or shared-buffer tensor input for zero-copy async ingestion.
#[derive(Debug, Clone)]
pub struct SharedTensorInput {
    pub name: String,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub data: TensorBytes,
}

impl From<TensorInput> for SharedTensorInput {
    fn from(t: TensorInput) -> Self {
        Self {
            name: t.name,
            tensor_class: t.tensor_class,
            dtype: t.dtype,
            shape: t.shape,
            data: TensorBytes::from_vec(t.data),
        }
    }
}

/// Input/output tensor representation for step ingestion and exact reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInput {
    pub name: String,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

/// Decoded or ingested checkpoint payload for a single training step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepData {
    pub step_id: u64,
    pub tensors: Vec<TensorInput>,
    pub small_records: Vec<SmallRecord>,
}

/// Decoded controlled-lossy `f32` weight view output for a single tensor at a step.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewOutput {
    pub name: String,
    pub tensor_id: u32,
    pub shape: Vec<u64>,
    pub data: Vec<f32>,
}

/// Crash-recovery summary returned by [`SeriesStore::open_recover`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    pub used_prev_manifest: bool,
    pub recovered_wal_steps: usize,
    pub deduplicated_wal_steps: usize,
    pub truncated_wal_tail_bytes: u64,
    pub cleaned_temp_files: usize,
}

/// Integrity verification summary returned by [`SeriesStore::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub n_segments: usize,
    pub n_wal_steps: usize,
    pub n_steps: usize,
    pub verified_summaries: usize,
    pub verified_views: usize,
    pub verified_blocks: usize,
    pub verified_smalls: usize,
}

/// Per-section and WAL disk usage breakdown returned by [`SeriesStore::storage_breakdown`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageBreakdown {
    pub summary_bytes: u64,
    pub view_bytes: u64,
    pub weights_bytes: u64,
    pub optimizer_bytes: u64,
    pub small_bytes: u64,
    pub wal_bytes: u64,
    pub index_and_footer_bytes: u64,
    pub manifest_bytes: u64,
    pub total_bytes: u64,
}

/// Summary returned by [`SeriesStore::prune_steps`] after step rotation and delta-chain rebasing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneReport {
    pub kept_steps: usize,
    pub removed_steps: usize,
    pub rebased_blocks: usize,
    pub rebased_views: usize,
    pub rewritten_segments: usize,
    pub removed_segments: usize,
    pub bytes_rewritten: u64,
    pub bytes_reclaimed: u64,
}

/// Summary returned by [`SeriesStore::average_steps_to_safetensors`] after O(1)-RAM streaming merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AverageReport {
    pub n_steps: usize,
    pub n_tensors: usize,
    pub output_bytes: u64,
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepLoc {
    Segment(u32),
    Wal,
}

#[derive(Default)]
struct DiagnosticsState {
    emitted_keys: HashSet<(ConfigWarningKind, u64)>,
    history: Vec<ConfigWarning>,
    pending: Vec<ConfigWarning>,
}

impl DiagnosticsState {
    fn record(&mut self, warning: ConfigWarning) {
        if self.emitted_keys.insert((warning.kind, warning.schema_epoch)) {
            self.pending.push(warning.clone());
            self.history.push(warning);
        }
    }
}

fn fmt_bytes_human(bytes: u64) -> String {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    const MIB: f64 = (1024 * 1024) as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", (bytes as f64) / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", (bytes as f64) / MIB)
    } else {
        format!("{bytes} B")
    }
}

struct WriteState {
    wal_file: File,
    wal_len: u64,
    config: SeriesConfig,
    resolved_exact_budget_mode: CacheBudget,
    resolved_exact_cache_bytes: usize,
    exact_prev_cache: PriorityByteLruCache<u32, ExactCacheItem>,
    view_prev_cache: PriorityByteLruCache<u32, ViewCacheItem>,
    /// Tracks `(step_id, tensor_id)` of the most recently saved step for each `(name, tensor_class)`.
    last_saved: HashMap<(String, TensorClass), (u64, u32)>,
    /// Tracks `(keyframe_step_id, steps_since_keyframe)` for each `tensor_id` (`PredMode::None` anchor).
    last_keyframe: HashMap<u32, (u64, u32)>,
    /// Active monotonic batch identifier (`delta_batch_steps` package isolation).
    current_batch_id: u64,
    /// Number of committed steps currently inside `current_batch_id` (`0` before first step).
    steps_in_batch: u32,
    /// First `step_id` of `current_batch_id` (`u64::MAX` when `steps_in_batch == 0`).
    batch_anchor_step_id: u64,
    /// Set by `CKSU` Early Batch Reset (or unpartitioned optimization) to force a new batch on the next step.
    force_next_batch_reset: bool,
    /// When `true`, re-seeds `ema_median_upd_ratio` on `step_pos_in_batch == 1` of the next batch.
    ema_needs_reseed: bool,
    /// Running EMA of per-step median `upd_ratio` (`None` until seeded at `step_pos_in_batch == 1`).
    ema_median_upd_ratio: Option<f64>,
    /// Set of `step_id`s committed inside `current_batch_id` (enforces strict intra-batch delta isolation).
    batch_step_set: HashSet<u64>,
    /// Previous step's `v_hist[64]` per `tensor_id` for 0-I/O L1 regime-shift detection.
    prev_v_hist: HashMap<u32, [u32; 64]>,
    /// Previous step's `nonfinite` count per `tensor_id` so static `-inf` masks do not thrash while any new/changed `NaN`/`Inf` triggers reset.
    prev_nonfinite: HashMap<u32, u64>,
    /// Deferred last-committed `step_id` whose `CKSU` records re-hydrate `prev_v_hist` / `prev_nonfinite` lazily on the first `ingest_step` after `open`.
    pending_summary_rehydrate_step: Option<u64>,
    /// Monotonic step ordinal index (`0, 1, 2, ...`) per `step_id` for `SubKeyframe` spill normalization.
    step_ordinals: BTreeMap<u64, u64>,
    next_step_ordinal: u64,
    diagnostics: DiagnosticsState,
}

impl WriteState {
    fn sync_batch_state_to_manifest(&self, manifest: &mut SeriesManifest) {
        manifest.delta_batch_steps = self.config.delta_batch_steps;
        manifest.early_batch_reset = self.config.early_batch_reset;
        manifest.auto_prune_keep_steps = self.config.auto_prune_keep_steps;
        manifest.auto_prune_keep_views = self.config.auto_prune_keep_views;
        manifest.current_batch_id = self.current_batch_id;
        manifest.steps_in_batch = self.steps_in_batch;
        manifest.batch_anchor_step_id = if self.steps_in_batch == 0 {
            u64::MAX
        } else {
            self.batch_anchor_step_id
        };
        manifest.force_next_batch_reset = self.force_next_batch_reset;
        manifest.ema_needs_reseed = self.ema_needs_reseed;
        manifest.ema_median_upd_ratio = self.ema_median_upd_ratio;
    }

    fn reset_volatile_caches(&mut self, state: &SeriesState) {
        self.exact_prev_cache.clear();
        self.view_prev_cache.clear();
        let (last_saved, last_keyframe) = rebuild_write_tracking(state);
        self.last_saved = last_saved;
        self.last_keyframe = last_keyframe;
    }

    pub(super) fn ensure_prev_summaries_rehydrated(&mut self, state: &SeriesState) {
        let Some(lsid) = self.pending_summary_rehydrate_step.take() else {
            return;
        };
        let Ok((sum_entries, sum_loc)) = state.step_summaries_any(lsid) else {
            return;
        };
        if sum_entries.is_empty() {
            return;
        }
        if matches!(sum_loc, StepLoc::Segment(_)) {
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            for se in &sum_entries {
                min_off = min_off.min(se.file_offset);
                max_end = max_end.max(se.file_offset.saturating_add(se.total_len));
            }
            if max_end > min_off && (max_end - min_off) <= 64 * 1024 * 1024 {
                if let Ok(bulk) = state.read_entry_bytes(sum_loc, min_off, max_end - min_off) {
                    for se in &sum_entries {
                        let start = (se.file_offset - min_off) as usize;
                        let end = start.saturating_add(se.total_len as usize);
                        if let Some(raw) = bulk.get(start..end) {
                            if let Ok(sum) = TensorSummary::decode(raw) {
                                self.prev_nonfinite.insert(sum.tensor_id, sum.nonfinite);
                                if (sum.flags & SUMMARY_FLAG_HAS_V) != 0 {
                                    self.prev_v_hist.insert(sum.tensor_id, sum.v_hist);
                                }
                            }
                        }
                    }
                    return;
                }
            }
        }
        for se in sum_entries {
            if let Ok(raw) = state.read_entry_bytes(sum_loc, se.file_offset, se.total_len) {
                if let Ok(sum) = TensorSummary::decode(&raw) {
                    self.prev_nonfinite.insert(sum.tensor_id, sum.nonfinite);
                    if (sum.flags & SUMMARY_FLAG_HAS_V) != 0 {
                        self.prev_v_hist.insert(sum.tensor_id, sum.v_hist);
                    }
                }
            }
        }
    }

    fn evaluate_static_warnings(&mut self, schema_epoch: u64) {
        let b = self.config.delta_batch_steps;
        if b < 4 {
            let kf_floor_pct = 100.0 / (b.max(1) as f64);
            self.diagnostics.record(ConfigWarning {
                kind: ConfigWarningKind::DeltaBatchStepsTooSmall,
                code: ConfigWarningKind::DeltaBatchStepsTooSmall.code(),
                severity: WarningSeverity::Config,
                message: format!(
                    "delta_batch_steps={b} (< 4) forces a minimum 100%-keyframe floor of {kf_floor_pct:.0}% (1/{b} steps) and flushes segments at every batch boundary, severely degrading delta compression ratio and multiplying NVMe write bandwidth and fsync latency."
                ),
                recommended_action: "Set delta_batch_steps >= 8 (recommended default: 16) so temporal delta chains amortize keyframe size.".to_string(),
                schema_epoch,
            });
        }
        let Some(per_rank_avail) = available_ram_per_rank_bytes() else {
            return;
        };
        let lws = local_world_size();
        let rank_suffix = if lws > 1 {
            format!(" (LOCAL_WORLD_SIZE={lws})")
        } else {
            String::new()
        };
        if let CacheBudget::Bytes(cap) = self.resolved_exact_budget_mode {
            if (cap as u64) > per_rank_avail / 2 {
                self.diagnostics.record(ConfigWarning {
                    kind: ConfigWarningKind::CacheOomRisk,
                    code: ConfigWarningKind::CacheOomRisk.code(),
                    severity: WarningSeverity::Resource,
                    message: format!(
                        "Configured max_exact_prev_cache_bytes ({}) exceeds 50% of per-rank available host RAM ({}){rank_suffix}. High OOM risk during checkpointing.",
                        fmt_bytes_human(cap as u64),
                        fmt_bytes_human(per_rank_avail),
                    ),
                    recommended_action: "Use max_exact_prev_cache_bytes='auto' to stay bounded per rank with streaming SUB_KEYFRAME fallback.".to_string(),
                    schema_epoch,
                });
            }
        }
        let pool_bytes = self.config.async_staging_pool_bytes as u64;
        if pool_bytes > 0 {
            let combined = (self.resolved_exact_cache_bytes as u64).saturating_add(pool_bytes);
            if pool_bytes > per_rank_avail / 2 || combined > per_rank_avail / 2 {
                self.diagnostics.record(ConfigWarning {
                    kind: ConfigWarningKind::StagingPoolOomRisk,
                    code: ConfigWarningKind::StagingPoolOomRisk.code(),
                    severity: WarningSeverity::Resource,
                    message: format!(
                        "Configured async_staging_pool_bytes ({}) + exact_prev_cache ({}) = {} exceeds 50% of per-rank available host RAM ({}){rank_suffix}. High OOM risk under multi-rank training.",
                        fmt_bytes_human(pool_bytes),
                        fmt_bytes_human(self.resolved_exact_cache_bytes as u64),
                        fmt_bytes_human(combined),
                        fmt_bytes_human(per_rank_avail),
                    ),
                    recommended_action: "Lower async_staging_pool_bytes, keep async_staging_pressure_relief=True, or reduce max_exact_prev_cache_bytes.".to_string(),
                    schema_epoch,
                });
            }
        }
    }

    fn evaluate_step_warnings(
        &mut self,
        schema_epoch: u64,
        master_v_bytes: u64,
        view_f32_bytes: u64,
        has_low_prec_view_master: bool,
    ) {
        let cap_u64 = self.resolved_exact_cache_bytes as u64;
        if master_v_bytes > cap_u64 {
            match self.resolved_exact_budget_mode {
                CacheBudget::Bytes(_) => {
                    self.diagnostics.record(ConfigWarning {
                        kind: ConfigWarningKind::CacheUndersizedForModel,
                        code: ConfigWarningKind::CacheUndersizedForModel.code(),
                        severity: WarningSeverity::Config,
                        message: format!(
                            "Master+V payload ({}) exceeds configured max_exact_prev_cache_bytes ({}). Switching spilled tensors to disk-streaming SUB_KEYFRAME mode (<256 MiB RAM, depth=1).",
                            fmt_bytes_human(master_v_bytes),
                            fmt_bytes_human(cap_u64),
                        ),
                        recommended_action: format!(
                            "Set max_exact_prev_cache_bytes='auto' or >= {} for full in-RAM SUB_PREV.",
                            fmt_bytes_human(master_v_bytes),
                        ),
                        schema_epoch,
                    });
                }
                CacheBudget::Auto => {
                    if !self
                        .diagnostics
                        .emitted_keys
                        .contains(&(ConfigWarningKind::AutoCacheHybridSpill, schema_epoch))
                    {
                        let avail_msg = available_ram_per_rank_bytes()
                            .map(fmt_bytes_human)
                            .unwrap_or_else(|| "unknown".to_string());
                        self.diagnostics.record(ConfigWarning {
                            kind: ConfigWarningKind::AutoCacheHybridSpill,
                            code: ConfigWarningKind::AutoCacheHybridSpill.code(),
                            severity: WarningSeverity::Config,
                            message: format!(
                                "Model Master+V size ({}) exceeds auto RAM cache cap ({}; 5% of {} per-rank available RAM). Using hybrid RAM SUB_PREV (top tensors) + streaming SUB_KEYFRAME fallback (<256 MiB extra RAM).",
                                fmt_bytes_human(master_v_bytes),
                                fmt_bytes_human(cap_u64),
                                avail_msg,
                            ),
                            recommended_action: "No action required; hybrid streaming SUB_KEYFRAME preserves ~2x compression safely.".to_string(),
                            schema_epoch,
                        });
                    }
                }
            }
        }

        if has_low_prec_view_master {
            self.diagnostics.record(ConfigWarning {
                kind: ConfigWarningKind::ViewEnabledForLowPrecision,
                code: ConfigWarningKind::ViewEnabledForLowPrecision.code(),
                severity: WarningSeverity::Config,
                message: "VIEW plane is enabled for bf16/f16 Master weights, adding ~70-85% extra weight storage and 2x f32 cache RAM with minimal benefit over SEC_WEIGHTS.".to_string(),
                recommended_action: "Restrict ViewConfig dtypes to ('f32',) (default) or disable VIEW for bf16/f16 Master weights.".to_string(),
                schema_epoch,
            });
        }

        if self.config.view.enabled && view_f32_bytes > self.config.max_view_cache_bytes as u64 {
            self.diagnostics.record(ConfigWarning {
                kind: ConfigWarningKind::ViewCacheUndersized,
                code: ConfigWarningKind::ViewCacheUndersized.code(),
                severity: WarningSeverity::Config,
                message: format!(
                    "Eligible VIEW Master tensors require {} in f32 but max_view_cache_bytes is {}; ViewUnits will thrash to keyframes every step.",
                    fmt_bytes_human(view_f32_bytes),
                    fmt_bytes_human(self.config.max_view_cache_bytes as u64),
                ),
                recommended_action: format!(
                    "Increase max_view_cache_bytes to >= {} or disable VIEW.",
                    fmt_bytes_human(view_f32_bytes),
                ),
                schema_epoch,
            });
        }
    }
}

struct SeriesState {
    manifest: SeriesManifest,
    segments: BTreeMap<u32, Arc<SegmentReader>>,
    wal_file_ro: Option<File>,
    wal_steps: BTreeMap<u64, WalCommittedStep>,
    /// Restorable `Full` steps (`SegmentTierState::Full` segments + `wal_steps`).
    step_to_loc: BTreeMap<u64, StepLoc>,
    /// Tiered `AnalyticsOnly` steps (`Some(seg_id)` when backed by an `AnalyticsOnly` segment,
    /// `None` when recorded in `manifest.empty_analytics_steps`).
    analytics_only_locs: BTreeMap<u64, Option<u32>>,
    metrics: Arc<AtomicMetrics>,
}

impl SeriesState {
    fn step_ids(&self) -> Vec<u64> {
        self.step_to_loc.keys().copied().collect()
    }

    fn analytics_step_ids(&self) -> Vec<u64> {
        let mut all: BTreeSet<u64> = self.step_to_loc.keys().copied().collect();
        all.extend(self.analytics_only_locs.keys().copied());
        all.into_iter().collect()
    }

    pub(super) fn analytics_step_had_stripped_views(&self, step_id: u64) -> bool {
        let Some(&seg_opt) = self.analytics_only_locs.get(&step_id) else {
            return false;
        };
        let Some(seg_id) = seg_opt else {
            // `empty_analytics_steps` had zero `CKSU` summary records and therefore zero float `Master` tensors.
            return false;
        };
        let Some(seg) = self.segments.get(&seg_id) else {
            return false;
        };
        if !seg.step_views(step_id).is_empty() {
            return false;
        }
        seg.step_summaries(step_id).into_iter().any(|se| {
            self.manifest.tensor_by_id(se.tensor_id).is_some_and(|s| {
                s.tensor_class == TensorClass::Master
                    && crate::summary::is_summary_eligible_dtype(s.dtype)
                    && self.manifest.view_config.tau_for(s.dtype).is_some()
            })
        })
    }

    fn view_step_ids(&self) -> Vec<u64> {
        let mut all: BTreeSet<u64> = self.step_to_loc.keys().copied().collect();
        for (&sid, &seg_opt) in &self.analytics_only_locs {
            if self.analytics_step_had_stripped_views(sid) {
                continue;
            }
            match seg_opt {
                Some(seg_id) => {
                    if let Some(seg) = self.segments.get(&seg_id) {
                        if !seg.index().views.is_empty()
                            || !self.manifest.view_config.enabled
                            || self.manifest.auto_prune_keep_views
                        {
                            all.insert(sid);
                        }
                    }
                }
                None => {
                    if !self.manifest.view_config.enabled || self.manifest.auto_prune_keep_views {
                        all.insert(sid);
                    }
                }
            }
        }
        all.into_iter().collect()
    }

    fn has_any_step(&self, step_id: u64) -> bool {
        self.step_to_loc.contains_key(&step_id) || self.analytics_only_locs.contains_key(&step_id)
    }

    fn rebuild_step_maps(&mut self) -> Result<()> {
        let mut next_full = BTreeMap::new();
        let mut next_analytics = BTreeMap::new();
        let tier_by_seg: HashMap<u32, SegmentTierState> = self
            .manifest
            .segments
            .iter()
            .map(|m| (m.segment_id, m.tier_state))
            .collect();

        for (&seg_id, reader) in &self.segments {
            let tier = tier_by_seg
                .get(&seg_id)
                .copied()
                .unwrap_or(SegmentTierState::Full);
            for sid in reader.index().step_ids() {
                if next_full.contains_key(&sid) || next_analytics.contains_key(&sid) {
                    return Err(ChronosError::CorruptBlock(format!(
                        "duplicate step_id {sid} across segments"
                    )));
                }
                match tier {
                    SegmentTierState::Full => {
                        next_full.insert(sid, StepLoc::Segment(seg_id));
                    }
                    SegmentTierState::AnalyticsOnly => {
                        next_analytics.insert(sid, Some(seg_id));
                    }
                }
            }
        }
        for &sid in &self.manifest.empty_analytics_steps {
            if next_full.contains_key(&sid) || next_analytics.contains_key(&sid) {
                return Err(ChronosError::CorruptBlock(format!(
                    "empty_analytics_steps step_id {sid} duplicates segment step"
                )));
            }
            next_analytics.insert(sid, None);
        }
        for &sid in self.wal_steps.keys() {
            if next_full.contains_key(&sid) || next_analytics.contains_key(&sid) {
                return Err(ChronosError::CorruptBlock(format!(
                    "WAL step {sid} duplicates step already committed in segment"
                )));
            }
            next_full.insert(sid, StepLoc::Wal);
        }
        self.step_to_loc = next_full;
        self.analytics_only_locs = next_analytics;
        Ok(())
    }

    fn file_for_loc(&self, loc: StepLoc) -> Result<&File> {
        match loc {
            StepLoc::Segment(seg_id) => self
                .segments
                .get(&seg_id)
                .map(|s| s.file())
                .ok_or_else(|| ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))),
            StepLoc::Wal => self
                .wal_file_ro
                .as_ref()
                .ok_or_else(|| ChronosError::InvalidState("WAL file handle not initialized".to_string())),
        }
    }

    fn read_header_probe(&self, loc: StepLoc, offset: u64, total_len: u64) -> Result<(BlockHeader, usize)> {
        let file = self.file_for_loc(loc)?;
        if total_len < u64::from(crate::wire::BLOCK_HEADER_LEN_V2) + 4 {
            return Err(ChronosError::TruncatedInput);
        }
        let probe_len = usize::try_from(total_len.min(4096)).unwrap_or(4096);
        let probe = crate::segment::read_exact_at(file, offset, probe_len)?;
        match BlockHeader::decode(&probe) {
            Ok(res) => Ok(res),
            Err(ChronosError::TruncatedInput) if total_len > probe_len as u64 => {
                let wider_len = usize::try_from(total_len.min(65536)).unwrap_or(65536);
                let wider = crate::segment::read_exact_at(file, offset, wider_len)?;
                BlockHeader::decode(&wider)
            }
            Err(e) => Err(e),
        }
    }

}

struct AsyncIngestJob {
    step_id: u64,
    tensors: Vec<SharedTensorInput>,
    small_records: Vec<SmallRecord>,
}

struct AsyncStatus {
    active: bool,
    last_err: Option<ChronosError>,
}

struct AsyncIngestWorker {
    tx: Option<std::sync::mpsc::SyncSender<AsyncIngestJob>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct AsyncFinishGuard<'a> {
    status: &'a Arc<(Mutex<AsyncStatus>, Condvar)>,
    finished: bool,
}

impl<'a> AsyncFinishGuard<'a> {
    fn complete(mut self, res: Result<usize>) {
        self.finished = true;
        let (lock, cvar) = &**self.status;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.active = false;
        if let Err(e) = res {
            if st.last_err.is_none() {
                st.last_err = Some(e);
            }
        }
        cvar.notify_all();
    }
}

impl Drop for AsyncFinishGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let (lock, cvar) = &**self.status;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.active = false;
            if st.last_err.is_none() {
                st.last_err = Some(ChronosError::InvalidState(
                    "async ingest worker terminated unexpectedly".to_string(),
                ));
            }
            cvar.notify_all();
        }
    }
}

/// Unified ChronosDB v2 storage handle (`manifest.bin` + `wal.log` + `sNNNNNN.seg`).
pub struct SeriesStore {
    dir: PathBuf,
    write_state: Arc<Mutex<WriteState>>,
    state: Arc<RwLock<SeriesState>>,
    metrics: Arc<AtomicMetrics>,
    async_worker: Mutex<Option<AsyncIngestWorker>>,
    async_status: Arc<(Mutex<AsyncStatus>, Condvar)>,
}

impl Drop for SeriesStore {
    fn drop(&mut self) {
        let worker_opt = {
            let mut wk = self.async_worker.lock().unwrap_or_else(|e| e.into_inner());
            wk.take()
        };
        if let Some(mut worker) = worker_opt {
            drop(worker.tx.take());
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

fn cleanup_temp_and_orphan_files(
    dir: &Path,
    registered_segments: &HashSet<u32>,
) -> Result<usize> {
    let mut cleaned = 0usize;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let name = fname.to_string_lossy();
        let path = entry.path();
        if path.is_dir() && name.starts_with(".optimize_tmp_") {
            fs::remove_dir_all(&path)?;
            cleaned += 1;
            continue;
        }
        if !path.is_file() {
            continue;
        }
        if name == "manifest.bin.tmp"
            || name == "manifest.bin.prev.tmp"
            || (name.starts_with('s') && name.ends_with(".seg.tmp"))
        {
            fs::remove_file(&path)?;
            cleaned += 1;
            continue;
        }
        if name.starts_with('s') && name.ends_with(".seg") && name.len() == 11 {
            if let Ok(seg_id) = name[1..7].parse::<u32>() {
                if !registered_segments.contains(&seg_id) {
                    fs::remove_file(&path)?;
                    cleaned += 1;
                }
            }
        }
    }
    if cleaned > 0 {
        sync_dir(dir);
    }
    Ok(cleaned)
}

type RebuildWriteTrackingResult = (
    HashMap<(String, TensorClass), (u64, u32)>,
    HashMap<u32, (u64, u32)>,
);

fn rebuild_write_tracking(state: &SeriesState) -> RebuildWriteTrackingResult {
    let mut last_saved = HashMap::new();
    let mut last_keyframe: HashMap<u32, (u64, u32)> = HashMap::new();
    for &step_id in state.step_to_loc.keys() {
        if let Ok((blocks, _)) = state.step_blocks(step_id) {
            for b in blocks {
                if let Some(schema) = state.manifest.tensor_by_id(b.tensor_id) {
                    last_saved.insert(
                        (schema.name.clone(), schema.tensor_class),
                        (step_id, b.tensor_id),
                    );
                }
                if b.pred_mode == PredMode::None {
                    last_keyframe.insert(b.tensor_id, (step_id, 0));
                } else if let Some((_, steps_since)) = last_keyframe.get_mut(&b.tensor_id) {
                    *steps_since = steps_since.saturating_add(1);
                }
            }
        }
    }
    (last_saved, last_keyframe)
}

impl SeriesStore {
    /// Creates a new v2 series in `dir` (failing if `manifest.bin` already exists).
    pub fn create(dir: &Path, config: SeriesConfig) -> Result<Self> {
        Self::create_with_schema(dir, config, &[])
    }

    /// Creates a new v2 series in `dir` with optional pre-registered initial schemas.
    pub fn create_with_schema(
        dir: &Path,
        config: SeriesConfig,
        initial_schema: &[(String, TensorClass, DType, Vec<u64>)],
    ) -> Result<Self> {
        if config.segment_steps == 0 {
            return Err(ChronosError::InvalidState(
                "segment_steps must be > 0".to_string(),
            ));
        }
        if config.delta_batch_steps == 0 {
            return Err(ChronosError::InvalidState(
                "delta_batch_steps must be >= 1".to_string(),
            ));
        }
        if config.auto_prune_keep_steps == Some(0) {
            return Err(ChronosError::InvalidState(
                "auto_prune_keep_steps must be >= 1 when enabled".to_string(),
            ));
        }
        if config.m_max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "m_max_chain_depth {} exceeds MAX_CHAIN_DEPTH={MAX_CHAIN_DEPTH}",
                config.m_max_chain_depth
            )));
        }
        if config.async_staging_min_avail_pct > 95 {
            return Err(ChronosError::InvalidState(format!(
                "async_staging_min_avail_pct {} exceeds max 95",
                config.async_staging_min_avail_pct
            )));
        }
        config.view.validate()?;
        if SeriesManifest::manifest_path(dir).exists() {
            return Err(ChronosError::InvalidState(format!(
                "series already exists at {}",
                dir.display()
            )));
        }

        let mut manifest = SeriesManifest::new(
            config.segment_steps,
            config.max_chain_depth,
            config.exact_zstd_level,
            config.view,
        )?;
        manifest.delta_batch_steps = config.delta_batch_steps;
        manifest.early_batch_reset = config.early_batch_reset;
        manifest.auto_prune_keep_steps = config.auto_prune_keep_steps;
        manifest.auto_prune_keep_views = config.auto_prune_keep_views;
        manifest.m_max_chain_depth = config.m_max_chain_depth;
        manifest.min_delta_savings_pct = config.min_delta_savings_pct.min(100);
        manifest.max_keyframe_span = config.max_keyframe_span;
        manifest.segment_max_bytes = config.segment_max_bytes;
        manifest.direct_segment_threshold_bytes = config.direct_segment_threshold_bytes;
        for (name, tc, dt, shape) in initial_schema {
            if name.is_empty() {
                return Err(ChronosError::InvalidState(
                    "schema tensor name cannot be empty".to_string(),
                ));
            }
            manifest.register_or_resolve_tensor(name, *tc, *dt, shape)?;
        }
        fs::create_dir_all(dir)?;
        manifest.save_atomic(dir)?;

        let wal_path = dir.join(WAL_FILENAME);
        let wal_file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&wal_path)?;
        wal_file.sync_all()?;
        sync_dir(dir);
        let wal_file_ro = File::open(&wal_path)?;

        let (resolved_mode, resolved_exact_bytes) = config.resolve_exact_cache_budget();
        let schema_epoch = manifest.next_tensor_id as u64;
        let mut write_state = WriteState {
            wal_file,
            wal_len: 0,
            config: config.clone(),
            resolved_exact_budget_mode: resolved_mode,
            resolved_exact_cache_bytes: resolved_exact_bytes,
            exact_prev_cache: PriorityByteLruCache::new_scan_resistant(resolved_exact_bytes),
            view_prev_cache: PriorityByteLruCache::new(config.max_view_cache_bytes),
            last_saved: HashMap::new(),
            last_keyframe: HashMap::new(),
            current_batch_id: 0,
            steps_in_batch: 0,
            batch_anchor_step_id: u64::MAX,
            force_next_batch_reset: false,
            ema_needs_reseed: false,
            ema_median_upd_ratio: None,
            batch_step_set: HashSet::new(),
            prev_v_hist: HashMap::new(),
            prev_nonfinite: HashMap::new(),
            pending_summary_rehydrate_step: None,
            step_ordinals: BTreeMap::new(),
            next_step_ordinal: 0,
            diagnostics: DiagnosticsState::default(),
        };
        write_state.evaluate_static_warnings(schema_epoch);
        let metrics = Arc::new(AtomicMetrics::default());
        let state = SeriesState {
            manifest,
            segments: BTreeMap::new(),
            wal_file_ro: Some(wal_file_ro),
            wal_steps: BTreeMap::new(),
            step_to_loc: BTreeMap::new(),
            analytics_only_locs: BTreeMap::new(),
            metrics: Arc::clone(&metrics),
        };

        Ok(Self {
            dir: dir.to_path_buf(),
            write_state: Arc::new(Mutex::new(write_state)),
            state: Arc::new(RwLock::new(state)),
            metrics,
            async_worker: Mutex::new(None),
            async_status: Arc::new((
                Mutex::new(AsyncStatus {
                    active: false,
                    last_err: None,
                }),
                Condvar::new(),
            )),
        })
    }

    /// Strictly opens an existing series without `.prev` fallback or WAL truncation (`US-06`).
    pub fn open(dir: &Path, fast_ingest: Option<bool>) -> Result<Self> {
        let (store, _rep) = Self::open_internal(dir, false, fast_ingest)?;
        Ok(store)
    }

    /// Opens an existing series with crash recovery (`.prev` fallback, temp/orphan cleanup, WAL truncation/dedup).
    pub fn open_recover(dir: &Path, fast_ingest: Option<bool>) -> Result<(Self, RecoveryReport)> {
        Self::open_internal(dir, true, fast_ingest)
    }

    fn open_internal(
        dir: &Path,
        recover: bool,
        fast_ingest_override: Option<bool>,
    ) -> Result<(Self, RecoveryReport)> {
        let (mut manifest, used_prev_manifest) = if recover {
            SeriesManifest::load_with_prev_fallback(dir)?
        } else {
            (SeriesManifest::load_strict(dir)?, false)
        };
        if recover && used_prev_manifest {
            manifest.save_atomic(dir)?;
        }

        let registered_ids: HashSet<u32> =
            manifest.segments.iter().map(|s| s.segment_id).collect();
        let cleaned_temp_files = if recover {
            cleanup_temp_and_orphan_files(dir, &registered_ids)?
        } else {
            0
        };

        let opened_readers: Vec<(u32, SegmentReader)> = manifest
            .segments
            .par_iter()
            .map(|seg_meta| {
                let seg_path = dir.join(segment_filename(seg_meta.segment_id));
                let reader = SegmentReader::open(&seg_path, seg_meta.segment_id)?;
                if reader.file_len() != seg_meta.file_len {
                    return Err(ChronosError::CorruptBlock(format!(
                        "segment {} file_len {} != manifest file_len {}",
                        seg_meta.segment_id,
                        reader.file_len(),
                        seg_meta.file_len
                    )));
                }
                Ok((seg_meta.segment_id, reader))
            })
            .collect::<Result<Vec<_>>>()?;

        let tier_by_seg: HashMap<u32, SegmentTierState> = manifest
            .segments
            .iter()
            .map(|m| (m.segment_id, m.tier_state))
            .collect();
        let mut segments = BTreeMap::new();
        let mut step_to_loc = BTreeMap::new();
        let mut analytics_only_locs = BTreeMap::new();
        for (seg_id, reader) in opened_readers {
            let tier = tier_by_seg
                .get(&seg_id)
                .copied()
                .unwrap_or(SegmentTierState::Full);
            if tier == SegmentTierState::AnalyticsOnly
                && (!reader.index().blocks.is_empty() || !reader.index().smalls.is_empty())
            {
                return Err(ChronosError::CorruptBlock(format!(
                    "AnalyticsOnly segment {seg_id} contains exact blocks or small records"
                )));
            }
            for step_id in reader.index().step_ids() {
                if step_to_loc.contains_key(&step_id) || analytics_only_locs.contains_key(&step_id)
                {
                    return Err(ChronosError::CorruptBlock(format!(
                        "duplicate step_id {step_id} across segments"
                    )));
                }
                match tier {
                    SegmentTierState::Full => {
                        step_to_loc.insert(step_id, StepLoc::Segment(seg_id));
                    }
                    SegmentTierState::AnalyticsOnly => {
                        analytics_only_locs.insert(step_id, Some(seg_id));
                    }
                }
            }
            segments.insert(seg_id, Arc::new(reader));
        }
        for &sid in &manifest.empty_analytics_steps {
            if step_to_loc.contains_key(&sid) || analytics_only_locs.contains_key(&sid) {
                return Err(ChronosError::CorruptBlock(format!(
                    "empty_analytics_steps step_id {sid} duplicates segment step"
                )));
            }
            analytics_only_locs.insert(sid, None);
        }

        let wal_path = dir.join(WAL_FILENAME);
        let (scanned_steps, mut valid_wal_len, truncated_wal_tail_bytes) =
            scan_wal(&wal_path, recover)?;

        let mut wal_steps = BTreeMap::new();
        let mut recovered_wal_steps = 0usize;
        let mut deduplicated_wal_steps = 0usize;
        let mut last_kept_wal_step: Option<WalCommittedStep> = None;

        for wstep in scanned_steps {
            if step_to_loc.contains_key(&wstep.step_id)
                || analytics_only_locs.contains_key(&wstep.step_id)
            {
                if recover {
                    deduplicated_wal_steps += 1;
                    continue;
                }
                return Err(ChronosError::CorruptBlock(format!(
                    "WAL step {} duplicates step already committed in segment",
                    wstep.step_id
                )));
            }
            step_to_loc.insert(wstep.step_id, StepLoc::Wal);
            last_kept_wal_step = Some(wstep.clone());
            wal_steps.insert(wstep.step_id, wstep);
            recovered_wal_steps += 1;
        }

        // If crash happened right after segment commit before WAL truncation, clear redundant WAL now
        if recover && deduplicated_wal_steps > 0 && wal_steps.is_empty() && wal_path.exists() {
            let f = OpenOptions::new().write(true).open(&wal_path)?;
            f.set_len(0)?;
            f.sync_all()?;
            sync_dir(dir);
            valid_wal_len = 0;
        }

        // Reconstruct active batch state from the latest surviving WAL commit (`CKCM` v3),
        // or from `manifest.bin` (`CKMF` v3) when `wal.log` is empty.
        let (
            mut current_batch_id,
            steps_in_batch,
            batch_anchor_step_id,
            mut force_next_batch_reset,
            ema_needs_reseed,
            ema_median_upd_ratio,
        ) = if let Some(ref lw) = last_kept_wal_step {
            let bm = lw.batch_meta;
            manifest.current_batch_id = bm.batch_id;
            manifest.steps_in_batch = bm.steps_in_batch;
            manifest.batch_anchor_step_id = if bm.steps_in_batch == 0 {
                u64::MAX
            } else {
                bm.batch_anchor_step_id
            };
            manifest.force_next_batch_reset = bm.force_next_batch_reset;
            manifest.ema_needs_reseed = bm.ema_needs_reseed;
            manifest.ema_median_upd_ratio = bm.ema_median_upd_ratio;
            (
                bm.batch_id,
                bm.steps_in_batch,
                bm.batch_anchor_step_id,
                bm.force_next_batch_reset,
                bm.ema_needs_reseed,
                bm.ema_median_upd_ratio,
            )
        } else {
            (
                manifest.current_batch_id,
                manifest.steps_in_batch,
                manifest.batch_anchor_step_id,
                manifest.force_next_batch_reset,
                manifest.ema_needs_reseed,
                manifest.ema_median_upd_ratio,
            )
        };

        // Ensure `current_batch_id` is at least the maximum partitioned `batch_id` in `manifest.segments`.
        if let Some(max_seg_bid) = manifest
            .segments
            .iter()
            .filter(|m| m.batch_id != BATCH_ID_UNPARTITIONED)
            .map(|m| m.batch_id)
            .max()
        {
            if max_seg_bid > current_batch_id {
                current_batch_id = max_seg_bid;
            }
        }
        // If the most recent `Full` segment is `BATCH_ID_UNPARTITIONED` (e.g. post-`optimize_chains`)
        // and `wal_steps` is empty, force opening a fresh partitioned batch with 100% Keyframe barrier.
        if wal_steps.is_empty()
            && manifest
                .segments
                .iter()
                .rev()
                .find(|m| m.tier_state == SegmentTierState::Full)
                .is_some_and(|m| m.batch_id == BATCH_ID_UNPARTITIONED)
        {
            force_next_batch_reset = true;
            manifest.force_next_batch_reset = true;
        }

        let mut batch_step_set: HashSet<u64> = HashSet::new();
        if steps_in_batch > 0 && !force_next_batch_reset {
            for seg_meta in &manifest.segments {
                if seg_meta.tier_state == SegmentTierState::Full
                    && seg_meta.batch_id == current_batch_id
                {
                    if let Some(r) = segments.get(&seg_meta.segment_id) {
                        for sid in r.index().step_ids() {
                            batch_step_set.insert(sid);
                        }
                    }
                }
            }
            for wstep in wal_steps.values() {
                if wstep.batch_meta.batch_id == current_batch_id {
                    batch_step_set.insert(wstep.step_id);
                }
            }
        }

        let wal_file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&wal_path)?;
        let wal_file_ro = File::open(&wal_path)?;

        let config = SeriesConfig {
            segment_steps: manifest.segment_steps,
            delta_batch_steps: manifest.delta_batch_steps,
            early_batch_reset: manifest.early_batch_reset,
            auto_prune_keep_steps: manifest.auto_prune_keep_steps,
            auto_prune_keep_views: manifest.auto_prune_keep_views,
            segment_max_bytes: manifest.segment_max_bytes,
            direct_segment_threshold_bytes: manifest.direct_segment_threshold_bytes,
            max_chain_depth: manifest.max_chain_depth,
            m_max_chain_depth: manifest.m_max_chain_depth,
            min_delta_savings_pct: manifest.min_delta_savings_pct,
            max_keyframe_span: manifest.max_keyframe_span,
            exact_zstd_level: manifest.exact_zstd_level,
            fast_ingest: fast_ingest_override.unwrap_or(false),
            predictor_policy: PredictorPolicy::Sampled,
            view: manifest.view_config,
            max_view_cache_bytes: DEFAULT_MAX_VIEW_CACHE_BYTES,
            exact_cache_budget: CacheBudget::Auto,
            max_exact_prev_cache_bytes: DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
            async_staging_pool_bytes: DEFAULT_ASYNC_STAGING_POOL_BYTES,
            async_staging_pressure_relief: DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
            async_staging_min_avail_bytes: DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES,
            async_staging_min_avail_pct: DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
        };

        let metrics = Arc::new(AtomicMetrics::default());
        let state = SeriesState {
            manifest,
            segments,
            wal_file_ro: Some(wal_file_ro),
            wal_steps,
            step_to_loc,
            analytics_only_locs,
            metrics: Arc::clone(&metrics),
        };

        // Reconstruct step ordinals across all historical + active steps, and defer `CKSU`
        // re-hydration of `prev_v_hist` / `prev_nonfinite` until the first `ingest_step` so
        // read-only `SeriesStore::open` executes zero `SEC_SUMMARY` disk reads.
        let all_known_steps = state.analytics_step_ids();
        let mut step_ordinals = BTreeMap::new();
        for (ord, &sid) in all_known_steps.iter().enumerate() {
            step_ordinals.insert(sid, ord as u64);
        }
        let next_step_ordinal = all_known_steps.len() as u64;
        let last_committed_sid = last_kept_wal_step
            .as_ref()
            .map(|w| w.step_id)
            .or_else(|| all_known_steps.last().copied());

        // Ensure WAL steps are ordered in `step_to_loc`; BTreeMap already keeps sorted step_ids.
        let (last_saved, last_keyframe) = rebuild_write_tracking(&state);
        let (resolved_mode, resolved_exact_bytes) = config.resolve_exact_cache_budget();
        let schema_epoch = state.manifest.next_tensor_id as u64;
        // On reopen/WAL replay, view_prev_cache and exact_prev_cache start empty (VW-04 trigger #4).
        let mut write_state = WriteState {
            wal_file,
            wal_len: valid_wal_len,
            config,
            resolved_exact_budget_mode: resolved_mode,
            resolved_exact_cache_bytes: resolved_exact_bytes,
            exact_prev_cache: PriorityByteLruCache::new_scan_resistant(resolved_exact_bytes),
            view_prev_cache: PriorityByteLruCache::new(DEFAULT_MAX_VIEW_CACHE_BYTES),
            last_saved,
            last_keyframe,
            current_batch_id,
            steps_in_batch,
            batch_anchor_step_id,
            force_next_batch_reset,
            ema_needs_reseed,
            ema_median_upd_ratio,
            batch_step_set,
            prev_v_hist: HashMap::new(),
            prev_nonfinite: HashMap::new(),
            pending_summary_rehydrate_step: last_committed_sid,
            step_ordinals,
            next_step_ordinal,
            diagnostics: DiagnosticsState::default(),
        };
        write_state.evaluate_static_warnings(schema_epoch);

        let report = RecoveryReport {
            used_prev_manifest,
            recovered_wal_steps,
            deduplicated_wal_steps,
            truncated_wal_tail_bytes,
            cleaned_temp_files,
        };

        Ok((
            Self {
                dir: dir.to_path_buf(),
                write_state: Arc::new(Mutex::new(write_state)),
                state: Arc::new(RwLock::new(state)),
                metrics,
                async_worker: Mutex::new(None),
                async_status: Arc::new((
                    Mutex::new(AsyncStatus {
                        active: false,
                        last_err: None,
                    }),
                    Condvar::new(),
                )),
            },
            report,
        ))
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Lock-free snapshot of operational counters and gauges (`store.metrics()`).
    #[must_use]
    pub fn metrics(&self) -> StoreMetrics {
        self.metrics.snapshot()
    }

    /// Updates in-memory cache byte budgets and `fast_ingest` without rewriting on-disk manifest.
    pub fn configure_runtime(
        &self,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        max_exact_prev_cache_bytes: Option<usize>,
        segment_max_bytes: Option<u64>,
    ) -> Result<()> {
        self.configure_runtime_v2(
            fast_ingest,
            max_view_cache_bytes,
            max_exact_prev_cache_bytes.map(CacheBudget::Bytes),
            segment_max_bytes,
            None,
            None,
            None,
            None,
        )
    }

    /// Extended runtime configuration (`US-08`, `US-09`, `US-10`, `PB-v2-06`).
    #[allow(clippy::too_many_arguments)]
    pub fn configure_runtime_v2(
        &self,
        fast_ingest: Option<bool>,
        max_view_cache_bytes: Option<usize>,
        exact_cache_budget: Option<CacheBudget>,
        segment_max_bytes: Option<u64>,
        direct_segment_threshold_bytes: Option<u64>,
        min_delta_savings_pct: Option<u8>,
        m_max_chain_depth: Option<u8>,
        max_keyframe_span: Option<u32>,
    ) -> Result<()> {
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        if let Some(fi) = fast_ingest {
            ws.config.fast_ingest = fi;
        }
        if let Some(sm) = segment_max_bytes {
            ws.config.segment_max_bytes = sm;
        }
        if let Some(dt) = direct_segment_threshold_bytes {
            ws.config.direct_segment_threshold_bytes = dt;
        }
        if let Some(pct) = min_delta_savings_pct {
            ws.config.min_delta_savings_pct = pct.min(100);
        }
        if let Some(md) = m_max_chain_depth {
            if md > MAX_CHAIN_DEPTH {
                return Err(ChronosError::InvalidState(format!(
                    "m_max_chain_depth {md} exceeds MAX_CHAIN_DEPTH={MAX_CHAIN_DEPTH}"
                )));
            }
            ws.config.m_max_chain_depth = md;
        }
        if let Some(ks) = max_keyframe_span {
            ws.config.max_keyframe_span = ks;
        }
        if let Some(mv) = max_view_cache_bytes {
            ws.config.max_view_cache_bytes = mv;
            ws.view_prev_cache = PriorityByteLruCache::new(mv);
        }
        if let Some(budget) = exact_cache_budget {
            ws.config.exact_cache_budget = budget;
            if let CacheBudget::Bytes(b) = budget {
                ws.config.max_exact_prev_cache_bytes = b;
            }
            let (mode, bytes) = ws.config.resolve_exact_cache_budget();
            ws.resolved_exact_budget_mode = mode;
            ws.resolved_exact_cache_bytes = bytes;
            ws.exact_prev_cache = PriorityByteLruCache::new_scan_resistant(bytes);
        }
        let schema_epoch = self
            .state
            .read()
            .map(|st| st.manifest.next_tensor_id as u64)
            .unwrap_or(0);
        ws.evaluate_static_warnings(schema_epoch);
        self.metrics.set_cache_used_bytes(
            ws.exact_prev_cache.used_bytes() as u64,
            ws.view_prev_cache.used_bytes() as u64,
        );
        Ok(())
    }

    /// Updates online batch reset and O(1) auto-prune retention policies on an open store,
    /// persisting changes to `manifest.bin` and evaluating any newly eligible closed batches.
    pub fn configure_batch_policy(
        &self,
        early_batch_reset: Option<bool>,
        auto_prune_keep_steps: Option<Option<u32>>,
        auto_prune_keep_views: Option<bool>,
    ) -> Result<()> {
        if let Some(Some(0)) = auto_prune_keep_steps {
            return Err(ChronosError::InvalidState(
                "auto_prune_keep_steps must be >= 1 when enabled".to_string(),
            ));
        }
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        let mut dirty = false;
        if let Some(ebr) = early_batch_reset {
            if ws.config.early_batch_reset != ebr {
                ws.config.early_batch_reset = ebr;
                dirty = true;
            }
        }
        if let Some(ap_steps) = auto_prune_keep_steps {
            if ws.config.auto_prune_keep_steps != ap_steps {
                ws.config.auto_prune_keep_steps = ap_steps;
                dirty = true;
            }
        }
        if let Some(ap_views) = auto_prune_keep_views {
            if ws.config.auto_prune_keep_views != ap_views {
                ws.config.auto_prune_keep_views = ap_views;
                dirty = true;
            }
        }
        if dirty {
            let mut next_manifest = {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                st.manifest.clone()
            };
            ws.sync_batch_state_to_manifest(&mut next_manifest);
            next_manifest.save_atomic(&self.dir)?;
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
        }
        if ws.config.auto_prune_keep_steps.is_some() {
            let _ = self.auto_prune_closed_batches(&mut ws)?;
        }
        Ok(())
    }

    /// Configures opt-in async staging pool metadata and re-evaluates per-rank static OOM warnings.
    pub fn configure_async_staging(
        &self,
        pool_bytes: Option<usize>,
        pressure_relief: Option<bool>,
        min_avail_bytes: Option<u64>,
        min_avail_pct: Option<u8>,
    ) -> Result<()> {
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        if let Some(pct) = min_avail_pct {
            if pct > 95 {
                return Err(ChronosError::InvalidState(format!(
                    "async_staging_min_avail_pct {pct} exceeds max 95"
                )));
            }
            ws.config.async_staging_min_avail_pct = pct;
        }
        if let Some(pb) = pool_bytes {
            ws.config.async_staging_pool_bytes = pb;
        }
        if let Some(pr) = pressure_relief {
            ws.config.async_staging_pressure_relief = pr;
        }
        if let Some(mb) = min_avail_bytes {
            ws.config.async_staging_min_avail_bytes = mb;
        }
        let schema_epoch = self
            .state
            .read()
            .map(|st| st.manifest.next_tensor_id as u64)
            .unwrap_or(0);
        ws.evaluate_static_warnings(schema_epoch);
        Ok(())
    }

    fn wait_until_idle(&self) -> Result<()> {
        let (lock, cvar) = &*self.async_status;
        let mut st = lock.lock().map_err(|_| {
            ChronosError::InvalidState("async_status mutex poisoned".to_string())
        })?;
        if st.active {
            let t0 = Instant::now();
            while st.active {
                st = cvar.wait(st).map_err(|_| {
                    ChronosError::InvalidState("async_status condvar poisoned".to_string())
                })?;
            }
            self.metrics.add_async_wait_ns(elapsed_ns(t0));
        }
        Ok(())
    }

    /// Blocks until any in-flight background async ingestion finishes and propagates any error (`PB-v2-07`).
    pub fn wait_async(&self) -> Result<()> {
        self.wait_until_idle()?;
        let (lock, _) = &*self.async_status;
        let mut st = lock.lock().map_err(|_| {
            ChronosError::InvalidState("async_status mutex poisoned".to_string())
        })?;
        if let Some(err) = st.last_err.take() {
            return Err(err);
        }
        Ok(())
    }


    /// Returns all configuration/resource diagnostic warnings recorded by this store (`PB-v2-06`).
    #[must_use]
    pub fn diagnostics(&self) -> Vec<ConfigWarning> {
        let _ = self.wait_until_idle();
        self.write_state
            .lock()
            .map(|ws| ws.diagnostics.history.clone())
            .unwrap_or_default()
    }

    /// Drains newly recorded diagnostic warnings since the last drain (`PB-v2-06`).
    #[must_use]
    pub fn drain_pending_warnings(&self) -> Vec<ConfigWarning> {
        let _ = self.wait_until_idle();
        self.write_state
            .lock()
            .map(|mut ws| std::mem::take(&mut ws.diagnostics.pending))
            .unwrap_or_default()
    }

    /// Non-blocking drain for async submission paths so caller does not block on in-flight work.
    #[must_use]
    pub fn try_drain_pending_warnings(&self) -> Vec<ConfigWarning> {
        self.write_state
            .try_lock()
            .map(|mut ws| std::mem::take(&mut ws.diagnostics.pending))
            .unwrap_or_default()
    }

    #[must_use]
    pub fn manifest_snapshot(&self) -> SeriesManifest {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .manifest
            .clone()
    }

    /// Returns a consistent snapshot of the active batch policy and live batch counters.
    #[must_use]
    pub fn batch_policy_snapshot(&self) -> BatchPolicySnapshot {
        let _ = self.wait_until_idle();
        let ws = self
            .write_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let max_chain_depth = self
            .state
            .read()
            .map(|st| st.manifest.max_chain_depth)
            .unwrap_or(ws.config.max_chain_depth);
        BatchPolicySnapshot {
            delta_batch_steps: ws.config.delta_batch_steps,
            early_batch_reset: ws.config.early_batch_reset,
            auto_prune_keep_steps: ws.config.auto_prune_keep_steps,
            auto_prune_keep_views: ws.config.auto_prune_keep_views,
            current_batch_id: ws.current_batch_id,
            steps_in_batch: ws.steps_in_batch,
            batch_anchor_step_id: if ws.steps_in_batch == 0 || ws.batch_anchor_step_id == u64::MAX {
                None
            } else {
                Some(ws.batch_anchor_step_id)
            },
            force_next_batch_reset: ws.force_next_batch_reset,
            max_chain_depth,
        }
    }

    #[must_use]
    pub fn step_ids(&self) -> Vec<u64> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .step_ids()
    }

    /// Returns sorted `step_id`s across both tiered `AnalyticsOnly` batches and restorable `Full` steps.
    #[must_use]
    pub fn analytics_step_ids(&self) -> Vec<u64> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .analytics_step_ids()
    }

    #[must_use]
    pub fn segment_ids(&self) -> Vec<u32> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .segments
            .keys()
            .copied()
            .collect()
    }

}
