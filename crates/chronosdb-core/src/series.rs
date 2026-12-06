//! Unified ChronosDB v2 storage engine (`SeriesStore`): WAL + single segment format + online `SUB_PREV`, `View`, and `Summary`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::Hash;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crc32c::crc32c;
use rayon::prelude::*;

use crate::block::{
    decode_block, decode_block_in_place, default_transform_mode, encode_block,
    encode_block_streaming_keyframe, sample_prefers_delta, sample_prefers_disk_keyframe,
    EncodeConfig, ParsedDiskBlock, PredictorPolicy,
};
use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16, rne_f64_to_bf16, rne_f64_to_fp16};
use crate::error::{ChronosError, Result};
use crate::manifest::{
    SegmentMeta, SeriesManifest, TensorSchema, DEFAULT_EXACT_ZSTD_LEVEL, DEFAULT_SEGMENT_STEPS,
};
use crate::math::{bf16_to_f32, f16_to_f32};
use crate::segment::{
    is_weights_section_class, segment_filename, sync_dir, CompactedSegmentWriter, SegBlockEntry,
    SegSmallEntry, SegSummaryEntry, SegViewEntry, SegmentReader, SegmentWriter,
    StreamingSegmentWriter, SEC_OPTIMIZER, SEC_SMALL, SEC_SUMMARY, SEC_VIEW, SEC_WEIGHTS,
};
use crate::summary::{is_summary_eligible_dtype, MStats, SummaryAccumulator, TensorSummary, VStats};
use crate::sysmem::{auto_exact_cache_budget, available_host_ram_bytes};
use crate::types::{
    Codec, DType, DerivedRule, PredMode, TensorClass, TransformMode, DEFAULT_CHUNK_ELEMS,
    DEFAULT_MAX_CHAIN_DEPTH, MAX_CHAIN_DEPTH,
};
use crate::view::{decode_view_unit, encode_view_unit, ViewConfig};
use crate::wal::{
    scan_wal, WalCommitRecord, WalCommittedStep, WalRecordEntry, WalRecordKind, WAL_FILENAME,
};
use crate::wire::{BlockHeader, ByteCursor, SmallRecord};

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
    ViewEnabledForLowPrecision,
    ViewCacheUndersized,
}

impl ConfigWarningKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::CacheUndersizedForModel => "cache_undersized_for_model",
            Self::AutoCacheHybridSpill => "auto_cache_hybrid_spill",
            Self::CacheOomRisk => "cache_oom_risk",
            Self::ViewEnabledForLowPrecision => "view_enabled_for_low_precision",
            Self::ViewCacheUndersized => "view_cache_undersized",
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

/// Configuration for creating or opening a v2 [`SeriesStore`].
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesConfig {
    pub segment_steps: u32,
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

#[inline]
const fn class_cache_priority(tc: TensorClass) -> u8 {
    match tc {
        TensorClass::Master => 0,
        TensorClass::V => 1,
        TensorClass::Buffer => 2,
        TensorClass::M | TensorClass::Derived => 3,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheEvictionPolicy {
    Lru,
    PinSamePriority,
}

/// Priority-ordered, byte-budgeted cache enforcing `used_bytes <= max_bytes` (`US-09`).
///
/// Admission priority is strict (`0 = Master > 1 = V > 2 = Buffer > 3 = M`): inserting a
/// lower-priority item never evicts a higher-priority item.
/// Under `PinSamePriority` (used for `exact_prev_cache`), inserting a tensor never evicts
/// an already-pinned tensor of the same or higher priority, preventing 0% hit-rate thrashing
/// during sequential multi-tensor scans when `working_set > max_bytes`.
struct PriorityByteLruCache<K, V> {
    max_bytes: usize,
    used_bytes: usize,
    seq: u64,
    policy: CacheEvictionPolicy,
    entries: HashMap<K, (u8, u64, usize, V)>,
    order: BTreeMap<(Reverse<u8>, u64), K>,
}

impl<K: Eq + Hash + Clone, V> PriorityByteLruCache<K, V> {
    fn new(max_bytes: usize) -> Self {
        Self::with_policy(max_bytes, CacheEvictionPolicy::Lru)
    }

    fn new_scan_resistant(max_bytes: usize) -> Self {
        Self::with_policy(max_bytes, CacheEvictionPolicy::PinSamePriority)
    }

    fn with_policy(max_bytes: usize, policy: CacheEvictionPolicy) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            seq: 0,
            policy,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        let new_seq = self.seq.wrapping_add(1);
        self.seq = new_seq;
        if let Some((prio, old_seq, _, _)) = self.entries.get_mut(key) {
            let p = *prio;
            self.order.remove(&(Reverse(p), *old_seq));
            *old_seq = new_seq;
            self.order.insert((Reverse(p), new_seq), key.clone());
            return self.entries.get(key).map(|(_, _, _, v)| v);
        }
        None
    }

    #[inline]
    fn can_evict(&self, existing_prio: u8, incoming_prio: u8) -> bool {
        match self.policy {
            CacheEvictionPolicy::Lru => existing_prio >= incoming_prio,
            CacheEvictionPolicy::PinSamePriority => existing_prio > incoming_prio,
        }
    }

    /// Evicts `key` if present, then inserts `(priority, value)` iff `byte_size <= max_bytes`
    /// and evicting entries permitted by `policy` can free enough budget.
    fn insert_with_priority(&mut self, key: K, priority: u8, byte_size: usize, value: V) -> bool {
        self.remove(&key);
        if self.max_bytes == 0 || byte_size > self.max_bytes {
            return false;
        }
        if self.used_bytes.saturating_add(byte_size) > self.max_bytes {
            let mut reclaimable = self.max_bytes.saturating_sub(self.used_bytes);
            for (&(Reverse(eprio), _), k) in &self.order {
                if !self.can_evict(eprio, priority) {
                    break;
                }
                if let Some((_, _, ebytes, _)) = self.entries.get(k) {
                    reclaimable = reclaimable.saturating_add(*ebytes);
                    if reclaimable >= byte_size {
                        break;
                    }
                }
            }
            if reclaimable < byte_size {
                return false;
            }
            while self.used_bytes.saturating_add(byte_size) > self.max_bytes {
                let Some((&(Reverse(eprio), eseq), oldest_key)) = self.order.iter().next() else {
                    break;
                };
                if !self.can_evict(eprio, priority) {
                    break;
                }
                let k_owned = oldest_key.clone();
                self.order.remove(&(Reverse(eprio), eseq));
                if let Some((_, _, evicted_bytes, _)) = self.entries.remove(&k_owned) {
                    self.used_bytes = self.used_bytes.saturating_sub(evicted_bytes);
                }
            }
        }
        let s = self.seq.wrapping_add(1);
        self.seq = s;
        self.used_bytes += byte_size;
        self.entries
            .insert(key.clone(), (priority, s, byte_size, value));
        self.order.insert((Reverse(priority), s), key);
        true
    }

    fn insert(&mut self, key: K, byte_size: usize, value: V) {
        let _ = self.insert_with_priority(key, 0, byte_size, value);
    }

    fn remove(&mut self, key: &K) {
        if let Some((prio, seq, bytes, _)) = self.entries.remove(key) {
            self.order.remove(&(Reverse(prio), seq));
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
        }
    }

    fn retain_keys(&mut self, keep: &HashSet<K>) {
        let stale: Vec<K> = self
            .entries
            .keys()
            .filter(|k| !keep.contains(*k))
            .cloned()
            .collect();
        for k in stale {
            self.remove(&k);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used_bytes = 0;
    }

    #[cfg(test)]
    fn used_bytes(&self) -> usize {
        self.used_bytes
    }
}

#[derive(Clone)]
struct ExactCacheItem {
    step_id: u64,
    chain_depth: u8,
    raw_bytes: Arc<Vec<u8>>,
}

#[derive(Clone)]
struct ViewCacheItem {
    step_id: u64,
    units_since_keyframe: u32,
    w_hat: Arc<Vec<f32>>,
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
    diagnostics: DiagnosticsState,
}

impl WriteState {
    fn reset_volatile_caches(&mut self, state: &SeriesState) {
        self.exact_prev_cache.clear();
        self.view_prev_cache.clear();
        let (last_saved, last_keyframe) = rebuild_write_tracking(state);
        self.last_saved = last_saved;
        self.last_keyframe = last_keyframe;
    }

    fn evaluate_static_warnings(&mut self, schema_epoch: u64) {
        if let CacheBudget::Bytes(cap) = self.resolved_exact_budget_mode {
            if let Some(avail) = available_host_ram_bytes() {
                if (cap as u64) > avail / 2 {
                    self.diagnostics.record(ConfigWarning {
                        kind: ConfigWarningKind::CacheOomRisk,
                        code: ConfigWarningKind::CacheOomRisk.code(),
                        severity: WarningSeverity::Resource,
                        message: format!(
                            "Configured max_exact_prev_cache_bytes ({}) exceeds 50% of currently available host RAM ({}). High OOM risk during checkpointing.",
                            fmt_bytes_human(cap as u64),
                            fmt_bytes_human(avail),
                        ),
                        recommended_action: "Use max_exact_prev_cache_bytes='auto' (<= 2.00 GiB) to stay bounded with streaming SUB_KEYFRAME fallback.".to_string(),
                        schema_epoch,
                    });
                }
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
                        let avail_msg = available_host_ram_bytes()
                            .map(fmt_bytes_human)
                            .unwrap_or_else(|| "unknown".to_string());
                        self.diagnostics.record(ConfigWarning {
                            kind: ConfigWarningKind::AutoCacheHybridSpill,
                            code: ConfigWarningKind::AutoCacheHybridSpill.code(),
                            severity: WarningSeverity::Config,
                            message: format!(
                                "Model Master+V size ({}) exceeds auto RAM cache cap ({}; 5% of {} available RAM). Using hybrid RAM SUB_PREV (top tensors) + streaming SUB_KEYFRAME fallback (<256 MiB extra RAM).",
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
    step_to_loc: BTreeMap<u64, StepLoc>,
}

impl SeriesState {
    fn step_ids(&self) -> Vec<u64> {
        self.step_to_loc.keys().copied().collect()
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

    fn parse_derived_rne_block(
        &self,
        loc: StepLoc,
        entry: &SegBlockEntry,
        step_id: u64,
        expected_elems: u64,
        expected_dtype: DType,
    ) -> Result<Option<DerivedRneParsed>> {
        let (raw_derived, hdr, hdr_len) = if entry.total_len <= 65_536 {
            if entry.total_len < u64::from(crate::wire::BLOCK_HEADER_LEN_V2) + 4 {
                return Err(ChronosError::TruncatedInput);
            }
            let raw = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
            let (hdr, hdr_len) = BlockHeader::decode(&raw)?;
            (Some(raw), hdr, hdr_len)
        } else {
            let (hdr, hdr_len) = self.read_header_probe(loc, entry.file_offset, entry.total_len)?;
            (None, hdr, hdr_len)
        };
        if hdr.step_id != step_id || hdr.tensor_id != entry.tensor_id || hdr.tensor_class != entry.tensor_class {
            return Err(ChronosError::CorruptBlock(
                "BlockHeader identity mismatch vs index entry".to_string(),
            ));
        }
        if hdr.dtype != expected_dtype || hdr.n_elems != expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "BlockHeader schema mismatch for tensor_id {}: hdr=({:?}, {}) vs manifest=({:?}, {})",
                entry.tensor_id, hdr.dtype, hdr.n_elems, expected_dtype, expected_elems
            )));
        }
        if hdr.derived_rule == DerivedRule::None {
            return Ok(None);
        }
        let raw_derived = match raw_derived {
            Some(r) => r,
            None => self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?,
        };
        let payload_start = hdr_len;
        let payload_len = usize::try_from(hdr.payload_len).map_err(|_| {
            ChronosError::CorruptBlock("derived payload_len overflows usize".to_string())
        })?;
        let payload_end = payload_start
            .checked_add(payload_len)
            .ok_or_else(|| ChronosError::CorruptBlock("derived payload end overflow".to_string()))?;
        if payload_end + 4 != raw_derived.len() {
            return Err(ChronosError::TruncatedInput);
        }
        let payload = &raw_derived[payload_start..payload_end];
        let expected_pcrc = ByteCursor::new(&raw_derived[payload_end..payload_end + 4]).read_u32()?;
        let actual_pcrc = crc32c(payload);
        if expected_pcrc != actual_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "BlockPayload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }
        let mut cur = ByteCursor::new(payload);
        let n_exc_u64 = cur.read_u64()?;
        if n_exc_u64 > expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "n_exceptions {n_exc_u64} > n_elems {expected_elems}"
            )));
        }
        let n_exc = usize::try_from(n_exc_u64)
            .map_err(|_| ChronosError::CorruptBlock("n_exceptions overflows usize".to_string()))?;
        let expected_payload_len = n_exc
            .checked_mul(10)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| ChronosError::CorruptBlock("derived payload size overflow".to_string()))?;
        if payload.len() != expected_payload_len {
            return Err(ChronosError::CorruptBlock(format!(
                "derived payload len {} != expected {}",
                payload.len(),
                expected_payload_len
            )));
        }
        let mut exceptions = Vec::with_capacity(n_exc.min(4096));
        let mut prev_idx: Option<u64> = None;
        for _ in 0..n_exc {
            let elem_idx = cur.read_u64()?;
            if elem_idx >= expected_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "derived exception index {elem_idx} >= n_elems {expected_elems}"
                )));
            }
            if let Some(prev) = prev_idx {
                if elem_idx <= prev {
                    return Err(ChronosError::CorruptBlock(format!(
                        "derived exception indices not strictly increasing: {elem_idx} after {prev}"
                    )));
                }
            }
            prev_idx = Some(elem_idx);
            let raw_bits = cur.read_u16()?;
            exceptions.push((elem_idx, raw_bits));
        }
        cur.ensure_eof("derived RNE payload")?;
        Ok(Some(DerivedRneParsed {
            rule: hdr.derived_rule,
            exceptions,
        }))
    }

    fn build_tensor_forest_plan<'a>(
        &'a self,
        tensor_name: &str,
        tensor_class: TensorClass,
        step_ids: &[u64],
        step_entry_hint: Option<&HashMap<u64, HashMap<(&'a str, TensorClass), SegBlockEntry>>>,
    ) -> Result<TensorForestPlan<'a>> {
        let mut target_dtype: Option<DType> = None;
        let mut target_shape: Option<Vec<u64>> = None;
        let mut target_elems: u64 = 0;

        let mut resolved_targets: Vec<(u64, SegBlockEntry, StepLoc)> =
            Vec::with_capacity(step_ids.len());
        for &sid in step_ids {
            let entry = if let Some(hint) = step_entry_hint {
                hint.get(&sid)
                    .and_then(|m| m.get(&(tensor_name, tensor_class)))
                    .cloned()
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {sid}"
                        ))
                    })?
            } else {
                let (blocks, _) = self.step_blocks(sid)?;
                blocks
                    .into_iter()
                    .find(|b| {
                        b.tensor_class == tensor_class
                            && self
                                .manifest
                                .tensor_by_id(b.tensor_id)
                                .is_some_and(|s| s.name == tensor_name)
                    })
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {sid}"
                        ))
                    })?
            };
            let loc = *self.step_to_loc.get(&sid).ok_or_else(|| {
                ChronosError::InvalidState(format!("step {sid} not found in series"))
            })?;
            let schema = self.manifest.tensor_by_id(entry.tensor_id).ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id))
            })?;
            let elems = schema.n_elems()?;
            match (&target_dtype, &target_shape) {
                (None, None) => {
                    target_dtype = Some(schema.dtype);
                    target_shape = Some(schema.shape.clone());
                    target_elems = elems;
                }
                (Some(dt), Some(sh)) if *dt == schema.dtype && *sh == schema.shape => {}
                _ => {
                    return Err(ChronosError::SchemaMismatch(format!(
                        "step {sid} mismatched tensor '{tensor_name}' ({:?}, {:?})",
                        schema.dtype, schema.shape
                    )));
                }
            }
            resolved_targets.push((sid, entry, loc));
        }

        let dtype = target_dtype.ok_or_else(|| {
            ChronosError::InvalidState("tensor forest plan requires at least one step_id".to_string())
        })?;
        let shape = target_shape.unwrap_or_default();
        if target_elems == 0 {
            return Ok(TensorForestPlan::Empty { dtype, shape });
        }

        let mut derived_cache: HashMap<(u64, u32), Option<(u32, Arc<DerivedRneParsed>)>> =
            HashMap::new();
        let mut fallback_targets: Vec<(u64, u32, TensorClass)> =
            Vec::with_capacity(resolved_targets.len());
        let mut anchor_bindings: Vec<(ForestNodeKey, TargetBinding)> =
            Vec::with_capacity(resolved_targets.len());

        for (target_idx, (sid, entry, loc)) in resolved_targets.iter().enumerate() {
            fallback_targets.push((*sid, entry.tensor_id, tensor_class));
            if tensor_class == TensorClass::Derived {
                let parsed_opt = if let Some(cached) = derived_cache.get(&(*sid, entry.tensor_id)) {
                    cached.clone()
                } else {
                    let parsed = self.parse_derived_rne_block(
                        *loc,
                        entry,
                        *sid,
                        target_elems,
                        dtype,
                    )?;
                    let val = match parsed {
                        Some(p) => {
                            let master_tid = if let Some(hint) = step_entry_hint {
                                hint.get(sid)
                                    .and_then(|m| m.get(&(tensor_name, TensorClass::Master)))
                                    .map(|e| e.tensor_id)
                                    .ok_or_else(|| {
                                        ChronosError::CorruptBlock(format!(
                                            "DERIVED_RNE block '{tensor_name}' at step {sid} missing matching Master",
                                        ))
                                    })?
                            } else {
                                self.find_derived_master_entry(*sid, tensor_name)?
                            };
                            Some((master_tid, Arc::new(p)))
                        }
                        None => None,
                    };
                    derived_cache.insert((*sid, entry.tensor_id), val.clone());
                    val
                };

                if let Some((master_tid, parsed_arc)) = parsed_opt {
                    anchor_bindings.push((
                        ForestNodeKey {
                            step_id: *sid,
                            tensor_id: master_tid,
                            tensor_class: TensorClass::Master,
                        },
                        TargetBinding::DerivedRne {
                            target_idx,
                            parsed: parsed_arc,
                        },
                    ));
                    continue;
                }
            }
            anchor_bindings.push((
                ForestNodeKey {
                    step_id: *sid,
                    tensor_id: entry.tensor_id,
                    tensor_class,
                },
                TargetBinding::Direct { target_idx },
            ));
        }

        let mut nodes: Vec<ForestNode<'a>> = Vec::new();
        let mut node_map: HashMap<ForestNodeKey, usize> = HashMap::new();
        let mut roots: Vec<usize> = Vec::new();

        for (anchor_key, binding) in anchor_bindings {
            let anchor_idx = if let Some(&existing_idx) = node_map.get(&anchor_key) {
                existing_idx
            } else {
                let mut chain_nodes: Vec<(ForestNodeKey, Option<ForestNodeKey>, ParsedDiskBlock<'a>)> =
                    Vec::new();
                let mut visited: HashSet<ForestNodeKey> = HashSet::new();
                let mut cur_key = anchor_key;
                let mut attach_to_existing: Option<usize> = None;

                loop {
                    if let Some(&existing_idx) = node_map.get(&cur_key) {
                        attach_to_existing = Some(existing_idx);
                        break;
                    }
                    if !visited.insert(cur_key) {
                        return Err(ChronosError::CorruptBlock(format!(
                            "cycle in exact block dependency chain at step={}, tensor_id={}",
                            cur_key.step_id, cur_key.tensor_id
                        )));
                    }
                    if chain_nodes.len() > (self.manifest.max_chain_depth as usize) + 2 {
                        return Err(ChronosError::CorruptBlock(format!(
                            "exact block chain exceeded max_chain_depth {}",
                            self.manifest.max_chain_depth
                        )));
                    }
                    let (entry, loc) = self.get_block_entry(
                        cur_key.step_id,
                        cur_key.tensor_id,
                        cur_key.tensor_class,
                    )?;
                    let file = self.file_for_loc(loc)?;
                    let parsed = match ParsedDiskBlock::open_any(file, entry.file_offset, entry.total_len) {
                        Ok(p) => p,
                        Err(ChronosError::InvalidState(_)) => {
                            return Ok(TensorForestPlan::Fallback {
                                dtype,
                                shape,
                                targets: fallback_targets,
                            });
                        }
                        Err(e) => return Err(e),
                    };
                    let node_schema = self.manifest.tensor_by_id(cur_key.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", cur_key.tensor_id))
                    })?;
                    let expected_node_elems = node_schema.n_elems()?;
                    if parsed.header.step_id != cur_key.step_id
                        || parsed.header.tensor_id != cur_key.tensor_id
                        || parsed.header.tensor_class != cur_key.tensor_class
                        || parsed.header.pred_mode != entry.pred_mode
                        || parsed.header.ref_step_id != entry.ref_step_id
                        || parsed.header.dtype != node_schema.dtype
                        || parsed.header.n_elems != expected_node_elems
                    {
                        return Err(ChronosError::CorruptBlock(
                            "BlockHeader identity/schema mismatch vs index/manifest".to_string(),
                        ));
                    }
                    let parent_key = if entry.pred_mode == PredMode::None {
                        None
                    } else {
                        Some(ForestNodeKey {
                            step_id: entry.ref_step_id,
                            tensor_id: cur_key.tensor_id,
                            tensor_class: cur_key.tensor_class,
                        })
                    };
                    chain_nodes.push((cur_key, parent_key, parsed));
                    match parent_key {
                        None => break,
                        Some(pk) => cur_key = pk,
                    }
                }

                let mut prev_idx = attach_to_existing;
                for (key, _parent_key, block) in chain_nodes.into_iter().rev() {
                    let idx = nodes.len();
                    nodes.push(ForestNode {
                        key,
                        block,
                        children: Vec::new(),
                        targets: Vec::new(),
                        min_target_idx: usize::MAX,
                    });
                    node_map.insert(key, idx);
                    if let Some(p_idx) = prev_idx {
                        nodes[p_idx].children.push(idx);
                    } else {
                        roots.push(idx);
                    }
                    prev_idx = Some(idx);
                }
                prev_idx.expect("non-empty chain_nodes when anchor not in node_map")
            };
            nodes[anchor_idx].targets.push(binding);
        }

        if nodes.is_empty() {
            return Ok(TensorForestPlan::Empty { dtype, shape });
        }

        let chunk_elem_counts = nodes[0].block.chunk_elem_counts.clone();
        for node in &nodes[1..] {
            if node.block.chunk_elem_counts != chunk_elem_counts {
                return Ok(TensorForestPlan::Fallback {
                    dtype,
                    shape,
                    targets: fallback_targets,
                });
            }
        }
        let mut chunk_elem_starts = Vec::with_capacity(chunk_elem_counts.len());
        let mut cursor = 0u64;
        for &cnt in &chunk_elem_counts {
            chunk_elem_starts.push(cursor);
            cursor = cursor
                .checked_add(u64::from(cnt))
                .ok_or_else(|| ChronosError::CorruptBlock("chunk start elem overflow".to_string()))?;
        }
        if cursor != target_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "forest chunk total elems {cursor} != expected {target_elems}"
            )));
        }

        for node in &mut nodes {
            node.targets.sort_by_key(|tb| tb.target_idx());
        }
        for &r in &roots {
            compute_forest_order(r, &mut nodes);
        }
        roots.sort_by_key(|&r| (nodes[r].min_target_idx, nodes[r].key.step_id));

        let mut emitted = Vec::with_capacity(resolved_targets.len());
        for &r in &roots {
            collect_dfs_target_order(r, &nodes, &mut emitted);
        }
        let dfs_matches_target_order = emitted.iter().copied().eq(0..resolved_targets.len());

        Ok(TensorForestPlan::Chunked {
            dtype,
            shape,
            chunk_elem_counts,
            chunk_elem_starts,
            nodes,
            roots,
            n_targets: resolved_targets.len(),
            dfs_matches_target_order,
        })
    }

    fn read_wal_slice(&self, offset: u64, total_len: u64) -> Result<Vec<u8>> {
        let file = self.wal_file_ro.as_ref().ok_or_else(|| {
            ChronosError::InvalidState("WAL file handle not initialized".to_string())
        })?;
        let len_usize = usize::try_from(total_len)
            .map_err(|_| ChronosError::CorruptBlock("WAL slice len overflows usize".to_string()))?;
        crate::segment::read_exact_at(file, offset, len_usize)
    }

    fn get_block_entry(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
    ) -> Result<(&SegBlockEntry, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                let entry = seg
                    .find_block(step_id, tensor_id, tensor_class)
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "block (step={step_id}, tensor_id={tensor_id}, {tensor_class:?}) not found in segment {seg_id}"
                        ))
                    })?;
                Ok((entry, loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                let entry = wstep
                    .blocks
                    .iter()
                    .find(|b| {
                        b.step_id == step_id
                            && b.tensor_id == tensor_id
                            && b.tensor_class == tensor_class
                    })
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "block (step={step_id}, tensor_id={tensor_id}, {tensor_class:?}) not found in WAL"
                        ))
                    })?;
                Ok((entry, loc))
            }
        }
    }

    fn read_entry_bytes(&self, loc: StepLoc, offset: u64, total_len: u64) -> Result<Vec<u8>> {
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                seg.read_slice(offset, total_len)
            }
            StepLoc::Wal => self.read_wal_slice(offset, total_len),
        }
    }

    fn step_blocks(&self, step_id: u64) -> Result<(Vec<SegBlockEntry>, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_blocks(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.blocks.clone(), loc))
            }
        }
    }

    fn step_smalls(&self, step_id: u64) -> Result<(Vec<SegSmallEntry>, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_smalls(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.smalls.clone(), loc))
            }
        }
    }

    fn step_summaries(&self, step_id: u64) -> Result<(Vec<SegSummaryEntry>, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_summaries(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.summaries.clone(), loc))
            }
        }
    }

    fn step_views(&self, step_id: u64) -> Result<(Vec<SegViewEntry>, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_views(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.views.clone(), loc))
            }
        }
    }

    fn get_view_entry(&self, step_id: u64, tensor_id: u32) -> Result<(&SegViewEntry, StepLoc)> {
        let loc = *self.step_to_loc.get(&step_id).ok_or_else(|| {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        })?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                let entry = seg.find_view(step_id, tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!(
                        "ViewUnit (step={step_id}, tensor_id={tensor_id}) missing in segment {seg_id}"
                    ))
                })?;
                Ok((entry, loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                let entry = wstep
                    .views
                    .iter()
                    .find(|v| v.step_id == step_id && v.tensor_id == tensor_id)
                    .ok_or_else(|| {
                        ChronosError::CorruptBlock(format!(
                            "ViewUnit (step={step_id}, tensor_id={tensor_id}) missing in WAL"
                        ))
                    })?;
                Ok((entry, loc))
            }
        }
    }

    fn read_and_validate_block(
        &self,
        cur_step: u64,
        cur_tid: u32,
        cur_class: TensorClass,
    ) -> Result<(SegBlockEntry, Vec<u8>, crate::wire::BlockHeader, usize)> {
        let (entry_ref, loc) = self.get_block_entry(cur_step, cur_tid, cur_class)?;
        let entry = entry_ref.clone();
        let raw_block = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;

        let (hdr, _) = crate::wire::BlockHeader::decode(&raw_block)?;
        if hdr.step_id != cur_step || hdr.tensor_id != cur_tid || hdr.tensor_class != cur_class {
            return Err(ChronosError::CorruptBlock(
                "BlockHeader identity mismatch vs index entry".to_string(),
            ));
        }
        let cur_schema = self.manifest.tensor_by_id(cur_tid).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {cur_tid}"))
        })?;
        let expected_cur_elems = cur_schema.n_elems()?;
        if hdr.dtype != cur_schema.dtype || hdr.n_elems != expected_cur_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "BlockHeader schema mismatch for tensor_id {cur_tid}: hdr=({:?}, {}) vs manifest=({:?}, {})",
                hdr.dtype, hdr.n_elems, cur_schema.dtype, expected_cur_elems
            )));
        }
        let expected_cur_bytes = cur_schema.byte_len()?;
        Ok((entry, raw_block, hdr, expected_cur_bytes))
    }

    fn find_derived_master_entry(
        &self,
        step_id: u64,
        derived_schema_name: &str,
    ) -> Result<u32> {
        let (step_blks, _) = self.step_blocks(step_id)?;
        step_blks
            .into_iter()
            .find(|b| {
                b.tensor_class == TensorClass::Master
                    && self
                        .manifest
                        .tensor_by_id(b.tensor_id)
                        .is_some_and(|s| s.name == derived_schema_name)
            })
            .map(|b| b.tensor_id)
            .ok_or_else(|| {
                ChronosError::CorruptBlock(format!(
                    "DERIVED_RNE block '{derived_schema_name}' at step {step_id} missing matching Master",
                ))
            })
    }

    /// Decodes a single exact tensor block (`SUB_PREV`/`SUB_KEYFRAME`/`DERIVED_RNE`) strictly
    /// in place along its chain (`0 -> ... -> k`) using a single allocation (no intermediate memo clones).
    fn decode_tensor_chain(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
    ) -> Result<Vec<u8>> {
        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {tensor_id} in manifest"))
        })?;
        let expected_bytes = schema.byte_len()?;

        let mut chain: Vec<(u64, u32, usize, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32, TensorClass)> = HashSet::new();
        let mut cur_step = step_id;
        let cur_tid = tensor_id;
        let cur_class = tensor_class;

        let mut acc_buf: Option<Vec<u8>> = loop {
            if !visited.insert((cur_step, cur_tid, cur_class)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in exact block dependency chain at step={cur_step}, tensor_id={cur_tid}"
                )));
            }
            if chain.len() > (self.manifest.max_chain_depth as usize) + 2 {
                return Err(ChronosError::CorruptBlock(format!(
                    "exact block chain exceeded max_chain_depth {}",
                    self.manifest.max_chain_depth
                )));
            }

            let (entry, raw_block, hdr, expected_cur_bytes) =
                self.read_and_validate_block(cur_step, cur_tid, cur_class)?;

            if hdr.derived_rule != DerivedRule::None {
                let cur_name = self
                    .manifest
                    .tensor_by_id(cur_tid)
                    .map(|s| s.name.as_str())
                    .unwrap_or("");
                let master_tid = self.find_derived_master_entry(cur_step, cur_name)?;
                let master_bytes =
                    self.decode_tensor_chain(cur_step, master_tid, TensorClass::Master)?;
                let (_, decoded) = decode_block(&raw_block, Some(&master_bytes), None)?;
                if decoded.len() != expected_cur_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded derived block len {} != expected {expected_cur_bytes}",
                        decoded.len()
                    )));
                }
                break Some(decoded);
            }

            match entry.pred_mode {
                PredMode::None => {
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    break None;
                }
                PredMode::SubPrev | PredMode::SubKeyframe => {
                    let ref_step = entry.ref_step_id;
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    cur_step = ref_step;
                }
            }
        };

        let mut iter = chain.into_iter().rev();
        if acc_buf.is_none() {
            if let Some((s_id, t_id, exp_bytes, raw0)) = iter.next() {
                let (hdr, decoded) = decode_block(&raw0, None, None)?;
                if decoded.len() != exp_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded block len {} != manifest schema len {exp_bytes}",
                        decoded.len()
                    )));
                }
                if hdr.step_id != s_id || hdr.tensor_id != t_id {
                    return Err(ChronosError::CorruptBlock(
                        "decoded BlockHeader identity mismatch".to_string(),
                    ));
                }
                acc_buf = Some(decoded);
            }
        }

        let mut buf = acc_buf.ok_or_else(|| {
            ChronosError::CorruptBlock("empty decode chain".to_string())
        })?;
        for (s_id, t_id, exp_bytes, raw_link) in iter {
            let hdr = decode_block_in_place(&raw_link, &mut buf, None)?;
            if buf.len() != exp_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "decoded block len {} != manifest schema len {exp_bytes}",
                    buf.len()
                )));
            }
            if hdr.step_id != s_id || hdr.tensor_id != t_id {
                return Err(ChronosError::CorruptBlock(
                    "decoded BlockHeader identity mismatch".to_string(),
                ));
            }
        }

        if buf.len() != expected_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decoded byte len {} != expected {expected_bytes}",
                buf.len()
            )));
        }
        Ok(buf)
    }

    /// Decodes a single exact tensor block (resolving `SUB_PREV`/`SUB_KEYFRAME` or `DERIVED_RNE`)
    /// using iterative chain walking and caller `memo` without retaining intermediate ancestor steps (`US-10`).
    fn decode_block_cached(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
        memo: &mut HashMap<(u64, u32, TensorClass), Vec<u8>>,
    ) -> Result<Vec<u8>> {
        if let Some(cached) = memo.get(&(step_id, tensor_id, tensor_class)) {
            return Ok(cached.clone());
        }

        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {tensor_id} in manifest"))
        })?;
        let expected_bytes = schema.byte_len()?;

        // Walk dependency chain iteratively to prevent deep-recursion stack overflow
        let mut chain: Vec<(u64, u32, usize, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32, TensorClass)> = HashSet::new();
        let mut cur_step = step_id;
        let cur_tid = tensor_id;
        let cur_class = tensor_class;

        let mut acc_buf: Option<Vec<u8>> = loop {
            if let Some(hit) = memo.get(&(cur_step, cur_tid, cur_class)) {
                break Some(hit.clone());
            }
            if !visited.insert((cur_step, cur_tid, cur_class)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in exact block dependency chain at step={cur_step}, tensor_id={cur_tid}"
                )));
            }
            if chain.len() > (self.manifest.max_chain_depth as usize) + 2 {
                return Err(ChronosError::CorruptBlock(format!(
                    "exact block chain exceeded max_chain_depth {}",
                    self.manifest.max_chain_depth
                )));
            }

            let (entry, raw_block, hdr, expected_cur_bytes) =
                self.read_and_validate_block(cur_step, cur_tid, cur_class)?;

            if hdr.derived_rule != DerivedRule::None {
                let cur_name = self
                    .manifest
                    .tensor_by_id(cur_tid)
                    .map(|s| s.name.as_str())
                    .unwrap_or("");
                let master_tid = self.find_derived_master_entry(cur_step, cur_name)?;
                let master_bytes =
                    self.decode_block_cached(cur_step, master_tid, TensorClass::Master, memo)?;
                let (_, decoded) = decode_block(&raw_block, Some(&master_bytes), None)?;
                if decoded.len() != expected_cur_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded derived block len {} != expected {expected_cur_bytes}",
                        decoded.len()
                    )));
                }
                memo.insert((cur_step, cur_tid, cur_class), decoded.clone());
                break Some(decoded);
            }

            match entry.pred_mode {
                PredMode::None => {
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    break None;
                }
                PredMode::SubPrev | PredMode::SubKeyframe => {
                    let ref_step = entry.ref_step_id;
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    cur_step = ref_step;
                }
            }
        };

        let mut iter = chain.into_iter().rev();
        if acc_buf.is_none() {
            if let Some((s_id, t_id, exp_bytes, raw0)) = iter.next() {
                let (hdr, decoded) = decode_block(&raw0, None, None)?;
                if decoded.len() != exp_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded block len {} != manifest schema len {exp_bytes}",
                        decoded.len()
                    )));
                }
                if hdr.step_id != s_id || hdr.tensor_id != t_id {
                    return Err(ChronosError::CorruptBlock(
                        "decoded BlockHeader identity mismatch".to_string(),
                    ));
                }
                acc_buf = Some(decoded);
            }
        }

        let mut buf = acc_buf.ok_or_else(|| {
            ChronosError::CorruptBlock("empty decode chain".to_string())
        })?;
        for (s_id, t_id, exp_bytes, raw_link) in iter {
            let hdr = decode_block_in_place(&raw_link, &mut buf, None)?;
            if buf.len() != exp_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "decoded block len {} != manifest schema len {exp_bytes}",
                    buf.len()
                )));
            }
            if hdr.step_id != s_id || hdr.tensor_id != t_id {
                return Err(ChronosError::CorruptBlock(
                    "decoded BlockHeader identity mismatch".to_string(),
                ));
            }
        }

        if buf.len() != expected_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decoded byte len {} != expected {expected_bytes}",
                buf.len()
            )));
        }
        memo.insert((step_id, tensor_id, tensor_class), buf.clone());
        Ok(buf)
    }

    /// Decodes a single `ViewUnit` (`CKVW`) resolving its `ref_step_id` keyframe chain iteratively.
    fn decode_view_cached(
        &self,
        step_id: u64,
        tensor_id: u32,
        memo: &mut HashMap<(u64, u32), Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if let Some(cached) = memo.get(&(step_id, tensor_id)) {
            return Ok(cached.clone());
        }

        let max_chain = (self.manifest.view_config.view_keyframe as usize).max(1024);
        let mut chain: Vec<(u64, u32, SegViewEntry, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32)> = HashSet::new();
        let mut cur_step = step_id;

        let base_w_hat: Option<Vec<f32>> = loop {
            if let Some(hit) = memo.get(&(cur_step, tensor_id)) {
                break Some(hit.clone());
            }
            if !visited.insert((cur_step, tensor_id)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in ViewUnit chain at step={cur_step}, tensor_id={tensor_id}"
                )));
            }
            if chain.len() > max_chain {
                return Err(ChronosError::CorruptBlock(format!(
                    "ViewUnit chain exceeded safety limit {max_chain}"
                )));
            }
            let (entry_ref, loc) = self.get_view_entry(cur_step, tensor_id)?;
            let entry = entry_ref.clone();
            let raw_unit = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
            let next_ref = entry.ref_step_id;
            chain.push((cur_step, tensor_id, entry, raw_unit));
            if next_ref == u64::MAX {
                break None;
            }
            cur_step = next_ref;
        };

        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown view tensor_id {tensor_id}"))
        })?;
        let expected_elems = usize::try_from(schema.n_elems()?)
            .map_err(|_| ChronosError::CorruptBlock("view n_elems overflows usize".to_string()))?;

        let mut acc_prev = base_w_hat;
        for (s_id, t_id, entry, raw_unit) in chain.into_iter().rev() {
            let (vhdr, w_hat) = decode_view_unit(&raw_unit, acc_prev.as_deref())?;
            if vhdr.step_id != s_id
                || vhdr.tensor_id != t_id
                || vhdr.ref_step_id != entry.ref_step_id
            {
                return Err(ChronosError::CorruptBlock(
                    "ViewHeader does not match segment/WAL view index entry".to_string(),
                ));
            }
            if w_hat.len() != expected_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "ViewUnit decoded {} elems != schema {expected_elems}",
                    w_hat.len()
                )));
            }
            memo.insert((s_id, t_id), w_hat.clone());
            acc_prev = Some(w_hat);
        }

        acc_prev.ok_or_else(|| ChronosError::CorruptBlock("empty view decode chain".to_string()))
    }

    fn decode_tensor_slice_state(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        elem_start: u64,
        elem_end: u64,
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        let (blocks, _loc) = self.step_blocks(step_id)?;
        let mut target_entry: Option<SegBlockEntry> = None;
        let mut master_entry: Option<SegBlockEntry> = None;
        for b in blocks {
            if self
                .manifest
                .tensor_by_id(b.tensor_id)
                .is_some_and(|s| s.name == tensor_name)
            {
                if b.tensor_class == tensor_class && target_entry.is_none() {
                    target_entry = Some(b.clone());
                }
                if b.tensor_class == TensorClass::Master && master_entry.is_none() {
                    master_entry = Some(b);
                }
            }
        }
        let target_entry = target_entry.ok_or_else(|| {
            ChronosError::InvalidState(format!(
                "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {step_id}"
            ))
        })?;
        let schema = self
            .manifest
            .tensor_by_id(target_entry.tensor_id)
            .ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", target_entry.tensor_id))
            })?;
        let total_elems = schema.n_elems()?;
        if elem_start > elem_end || elem_end > total_elems {
            return Err(ChronosError::InvalidState(format!(
                "slice [{elem_start}..{elem_end}) out of bounds for tensor '{tensor_name}' ({total_elems} elems)"
            )));
        }
        let elem_size = schema.dtype.byte_size();
        let slice_elems = usize::try_from(elem_end - elem_start)
            .map_err(|_| ChronosError::CorruptBlock("slice element count overflows usize".to_string()))?;
        let slice_bytes = slice_elems
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("slice byte len overflows usize".to_string()))?;
        if slice_elems == 0 {
            return Ok((schema.dtype, schema.shape.clone(), Vec::new()));
        }

        let mut single_hint: HashMap<u64, HashMap<(&str, TensorClass), SegBlockEntry>> =
            HashMap::with_capacity(1);
        let mut step_map: HashMap<(&str, TensorClass), SegBlockEntry> = HashMap::with_capacity(2);
        step_map.insert((schema.name.as_str(), tensor_class), target_entry.clone());
        if let Some(m_entry) = master_entry {
            step_map.insert((schema.name.as_str(), TensorClass::Master), m_entry);
        }
        single_hint.insert(step_id, step_map);

        let plan = self.build_tensor_forest_plan(
            tensor_name,
            tensor_class,
            &[step_id],
            Some(&single_hint),
        )?;
        match plan {
            TensorForestPlan::Empty { dtype, shape } => Ok((dtype, shape, Vec::new())),
            TensorForestPlan::Fallback { dtype, shape, .. } => {
                let full = self.decode_tensor_chain(step_id, target_entry.tensor_id, tensor_class)?;
                let byte_start = usize::try_from(elem_start)
                    .ok()
                    .and_then(|e| e.checked_mul(elem_size))
                    .ok_or_else(|| ChronosError::CorruptBlock("slice start overflow".to_string()))?;
                let byte_end = byte_start
                    .checked_add(slice_bytes)
                    .ok_or_else(|| ChronosError::CorruptBlock("slice end overflow".to_string()))?;
                let sliced = full
                    .get(byte_start..byte_end)
                    .ok_or_else(|| ChronosError::CorruptBlock("slice out of bounds".to_string()))?
                    .to_vec();
                Ok((dtype, shape, sliced))
            }
            chunked @ TensorForestPlan::Chunked { .. } => {
                let TensorForestPlan::Chunked {
                    dtype,
                    ref shape,
                    ref chunk_elem_counts,
                    ref chunk_elem_starts,
                    ..
                } = chunked
                else {
                    unreachable!();
                };
                let mut selected_chunks: Vec<(usize, u64, u64)> = Vec::new();
                for (c_idx, (&cnt, &c_start)) in chunk_elem_counts
                    .iter()
                    .zip(chunk_elem_starts.iter())
                    .enumerate()
                {
                    let c_end = c_start + u64::from(cnt);
                    if c_end > elem_start && c_start < elem_end {
                        selected_chunks.push((c_idx, c_start, c_end));
                    }
                    if c_start >= elem_end {
                        break;
                    }
                }

                let decode_one = |&(c_idx, c_start, c_end): &(usize, u64, u64)| -> Result<Vec<u8>> {
                    let slice_start = elem_start.max(c_start);
                    let slice_end = elem_end.min(c_end);
                    let mut piece: Option<Vec<u8>> = None;
                    chunked.decode_chunk_forest(c_idx, None, |tb, raw_buf| {
                        let part = match tb {
                            TargetBinding::Direct { .. } => {
                                let local_start =
                                    usize::try_from(slice_start - c_start).unwrap() * elem_size;
                                let local_end =
                                    usize::try_from(slice_end - c_start).unwrap() * elem_size;
                                raw_buf[local_start..local_end].to_vec()
                            }
                            TargetBinding::DerivedRne { parsed, .. } => {
                                materialize_derived_slice_bytes(
                                    raw_buf,
                                    c_start,
                                    slice_start,
                                    slice_end,
                                    parsed,
                                )
                            }
                        };
                        piece = Some(part);
                        Ok(())
                    })?;
                    piece.ok_or_else(|| {
                        ChronosError::CorruptBlock("missing target binding in forest slice".to_string())
                    })
                };

                let pieces: Vec<Vec<u8>> = if selected_chunks.len() > 1 {
                    selected_chunks
                        .par_iter()
                        .map(decode_one)
                        .collect::<Result<Vec<_>>>()?
                } else {
                    selected_chunks
                        .iter()
                        .map(decode_one)
                        .collect::<Result<Vec<_>>>()?
                };

                let mut out = Vec::with_capacity(slice_bytes);
                for part in pieces {
                    out.extend_from_slice(&part);
                }
                Ok((dtype, shape.clone(), out))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ForestNodeKey {
    step_id: u64,
    tensor_id: u32,
    tensor_class: TensorClass,
}

#[derive(Debug)]
struct DerivedRneParsed {
    rule: DerivedRule,
    exceptions: Vec<(u64, u16)>,
}

#[derive(Debug)]
enum TargetBinding {
    Direct {
        target_idx: usize,
    },
    DerivedRne {
        target_idx: usize,
        parsed: Arc<DerivedRneParsed>,
    },
}

impl TargetBinding {
    fn target_idx(&self) -> usize {
        match self {
            TargetBinding::Direct { target_idx } | TargetBinding::DerivedRne { target_idx, .. } => {
                *target_idx
            }
        }
    }
}

struct ForestNode<'a> {
    key: ForestNodeKey,
    block: ParsedDiskBlock<'a>,
    children: Vec<usize>,
    targets: Vec<TargetBinding>,
    min_target_idx: usize,
}

fn compute_forest_order(node_idx: usize, nodes: &mut [ForestNode<'_>]) -> usize {
    let mut min_idx = nodes[node_idx]
        .targets
        .first()
        .map_or(usize::MAX, TargetBinding::target_idx);
    let mut children = std::mem::take(&mut nodes[node_idx].children);
    for &c_idx in &children {
        let child_min = compute_forest_order(c_idx, nodes);
        if child_min < min_idx {
            min_idx = child_min;
        }
    }
    children.sort_by_key(|&c| (nodes[c].min_target_idx, nodes[c].key.step_id));
    nodes[node_idx].children = children;
    nodes[node_idx].min_target_idx = min_idx;
    min_idx
}

fn collect_dfs_target_order(node_idx: usize, nodes: &[ForestNode<'_>], out: &mut Vec<usize>) {
    for tb in &nodes[node_idx].targets {
        out.push(tb.target_idx());
    }
    for &c_idx in &nodes[node_idx].children {
        collect_dfs_target_order(c_idx, nodes, out);
    }
}

enum TensorForestPlan<'a> {
    Empty {
        dtype: DType,
        shape: Vec<u64>,
    },
    Chunked {
        dtype: DType,
        shape: Vec<u64>,
        chunk_elem_counts: Vec<u32>,
        chunk_elem_starts: Vec<u64>,
        nodes: Vec<ForestNode<'a>>,
        roots: Vec<usize>,
        n_targets: usize,
        dfs_matches_target_order: bool,
    },
    Fallback {
        dtype: DType,
        shape: Vec<u64>,
        targets: Vec<(u64, u32, TensorClass)>,
    },
}

impl TensorForestPlan<'_> {
    fn decode_chunk_forest<F>(
        &self,
        c_idx: usize,
        decode_counter: Option<&AtomicUsize>,
        mut on_target: F,
    ) -> Result<()>
    where
        F: FnMut(&TargetBinding, &[u8]) -> Result<()>,
    {
        let TensorForestPlan::Chunked { nodes, roots, .. } = self else {
            return Err(ChronosError::InvalidState(
                "decode_chunk_forest called on non-chunked plan".to_string(),
            ));
        };
        for &root_idx in roots {
            let buf = nodes[root_idx].block.decode_chunk(c_idx)?;
            if let Some(c) = decode_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            visit_forest_node(root_idx, buf, nodes, c_idx, decode_counter, &mut on_target)?;
        }
        Ok(())
    }
}

fn visit_forest_node<F>(
    node_idx: usize,
    mut buf: Vec<u8>,
    nodes: &[ForestNode<'_>],
    c_idx: usize,
    decode_counter: Option<&AtomicUsize>,
    on_target: &mut F,
) -> Result<()>
where
    F: FnMut(&TargetBinding, &[u8]) -> Result<()>,
{
    let node = &nodes[node_idx];
    for tb in &node.targets {
        on_target(tb, &buf)?;
    }
    let n_children = node.children.len();
    if n_children == 0 {
        return Ok(());
    }
    for &child_idx in &node.children[..n_children - 1] {
        let mut child_buf = buf.clone();
        nodes[child_idx].block.decode_chunk_in_place(c_idx, &mut child_buf)?;
        if let Some(c) = decode_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        visit_forest_node(child_idx, child_buf, nodes, c_idx, decode_counter, on_target)?;
    }
    let last_child = node.children[n_children - 1];
    nodes[last_child].block.decode_chunk_in_place(c_idx, &mut buf)?;
    if let Some(c) = decode_counter {
        c.fetch_add(1, Ordering::Relaxed);
    }
    visit_forest_node(last_child, buf, nodes, c_idx, decode_counter, on_target)
}

fn materialize_derived_slice_bytes(
    master_chunk: &[u8],
    c_start: u64,
    slice_start: u64,
    slice_end: u64,
    parsed: &DerivedRneParsed,
) -> Vec<u8> {
    let local_start = (slice_start - c_start) as usize;
    let local_end = (slice_end - c_start) as usize;
    let n_elems = local_end - local_start;
    let master_slice = &master_chunk[local_start * 4..local_end * 4];
    let mut out = Vec::with_capacity(n_elems * 2);
    match parsed.rule {
        DerivedRule::RneBf16 => {
            for m in master_slice.chunks_exact(4) {
                let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                out.extend_from_slice(&rne_f32_to_bf16(m_bits).to_le_bytes());
            }
        }
        DerivedRule::RneFp16 => {
            for m in master_slice.chunks_exact(4) {
                let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                out.extend_from_slice(&rne_f32_to_fp16(m_bits).to_le_bytes());
            }
        }
        DerivedRule::None => unreachable!("validated in parse_derived_rne_block"),
    }
    let mut exc_pos = parsed.exceptions.partition_point(|&(idx, _)| idx < slice_start);
    while exc_pos < parsed.exceptions.len() && parsed.exceptions[exc_pos].0 < slice_end {
        let (e_idx, e_bits) = parsed.exceptions[exc_pos];
        let rel = (e_idx - slice_start) as usize * 2;
        out[rel..rel + 2].copy_from_slice(&e_bits.to_le_bytes());
        exc_pos += 1;
    }
    out
}

fn materialize_derived_chunk_bytes(
    master_chunk: &[u8],
    c_start: u64,
    parsed: &DerivedRneParsed,
) -> Vec<u8> {
    let c_end = c_start + (master_chunk.len() / 4) as u64;
    materialize_derived_slice_bytes(master_chunk, c_start, c_start, c_end, parsed)
}

fn accumulate_direct_bytes_into_f64(
    bytes: &[u8],
    dtype: DType,
    w: f64,
    is_uniform: bool,
    acc: &mut [f64],
) {
    match dtype {
        DType::F32 => {
            for (dst, c) in acc.iter_mut().zip(bytes.chunks_exact(4)) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::BF16 => {
            for (dst, c) in acc.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::F16 => {
            for (dst, c) in acc.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::F64 => {
            for (dst, c) in acc.iter_mut().zip(bytes.chunks_exact(8)) {
                let v = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                *dst += if is_uniform { v } else { w * v };
            }
        }
        _ => unreachable!("non-float dtype filtered before accumulation"),
    }
}

fn accumulate_derived_master_into_f64(
    master_chunk: &[u8],
    c_start: u64,
    parsed: &DerivedRneParsed,
    w: f64,
    is_uniform: bool,
    acc: &mut [f64],
) {
    let c_end = c_start + acc.len() as u64;
    let mut exc_pos = parsed.exceptions.partition_point(|&(idx, _)| idx < c_start);
    let has_exc = exc_pos < parsed.exceptions.len() && parsed.exceptions[exc_pos].0 < c_end;

    if !has_exc {
        match parsed.rule {
            DerivedRule::RneBf16 => {
                for (dst, m) in acc.iter_mut().zip(master_chunk.chunks_exact(4)) {
                    let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                    let v = bf16_to_f32(rne_f32_to_bf16(m_bits)) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::RneFp16 => {
                for (dst, m) in acc.iter_mut().zip(master_chunk.chunks_exact(4)) {
                    let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                    let v = f16_to_f32(rne_f32_to_fp16(m_bits)) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::None => unreachable!(),
        }
    } else {
        match parsed.rule {
            DerivedRule::RneBf16 => {
                for (i, (dst, m)) in acc.iter_mut().zip(master_chunk.chunks_exact(4)).enumerate() {
                    let g_idx = c_start + i as u64;
                    let bits = if exc_pos < parsed.exceptions.len()
                        && parsed.exceptions[exc_pos].0 == g_idx
                    {
                        let b = parsed.exceptions[exc_pos].1;
                        exc_pos += 1;
                        b
                    } else {
                        rne_f32_to_bf16(u32::from_le_bytes([m[0], m[1], m[2], m[3]]))
                    };
                    let v = bf16_to_f32(bits) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::RneFp16 => {
                for (i, (dst, m)) in acc.iter_mut().zip(master_chunk.chunks_exact(4)).enumerate() {
                    let g_idx = c_start + i as u64;
                    let bits = if exc_pos < parsed.exceptions.len()
                        && parsed.exceptions[exc_pos].0 == g_idx
                    {
                        let b = parsed.exceptions[exc_pos].1;
                        exc_pos += 1;
                        b
                    } else {
                        rne_f32_to_fp16(u32::from_le_bytes([m[0], m[1], m[2], m[3]]))
                    };
                    let v = f16_to_f32(bits) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::None => unreachable!(),
        }
    }
}

fn finalize_acc_to_dtype_bytes(acc: &[f64], dtype: DType, weight_sum: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(acc.len() * dtype.byte_size());
    match dtype {
        DType::F32 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&(v as f32).to_bits().to_le_bytes());
            }
        }
        DType::BF16 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&rne_f64_to_bf16(v.to_bits()).to_le_bytes());
            }
        }
        DType::F16 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&rne_f64_to_fp16(v.to_bits()).to_le_bytes());
            }
        }
        DType::F64 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        _ => unreachable!("non-float dtype filtered before finalization"),
    }
    out
}

struct AsyncIngestJob {
    step_id: u64,
    tensors: Vec<TensorInput>,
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

fn rebuild_write_tracking(
    state: &SeriesState,
) -> (HashMap<(String, TensorClass), (u64, u32)>, HashMap<u32, (u64, u32)>) {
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
        if config.m_max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "m_max_chain_depth {} exceeds MAX_CHAIN_DEPTH={MAX_CHAIN_DEPTH}",
                config.m_max_chain_depth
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
            config.view.clone(),
        )?;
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
        let schema_epoch = manifest.tensors.len() as u64;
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
            diagnostics: DiagnosticsState::default(),
        };
        write_state.evaluate_static_warnings(schema_epoch);
        let state = SeriesState {
            manifest,
            segments: BTreeMap::new(),
            wal_file_ro: Some(wal_file_ro),
            wal_steps: BTreeMap::new(),
            step_to_loc: BTreeMap::new(),
        };

        Ok(Self {
            dir: dir.to_path_buf(),
            write_state: Arc::new(Mutex::new(write_state)),
            state: Arc::new(RwLock::new(state)),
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

        let mut segments = BTreeMap::new();
        let mut step_to_loc = BTreeMap::new();
        for (seg_id, reader) in opened_readers {
            for step_id in reader.index().step_ids() {
                if step_to_loc
                    .insert(step_id, StepLoc::Segment(seg_id))
                    .is_some()
                {
                    return Err(ChronosError::CorruptBlock(format!(
                        "duplicate step_id {step_id} across segments"
                    )));
                }
            }
            segments.insert(seg_id, Arc::new(reader));
        }

        let wal_path = dir.join(WAL_FILENAME);
        let (scanned_steps, mut valid_wal_len, truncated_wal_tail_bytes) =
            scan_wal(&wal_path, recover)?;

        let mut wal_steps = BTreeMap::new();
        let mut recovered_wal_steps = 0usize;
        let mut deduplicated_wal_steps = 0usize;

        for wstep in scanned_steps {
            if step_to_loc.contains_key(&wstep.step_id) {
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

        let wal_file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&wal_path)?;
        let wal_file_ro = File::open(&wal_path)?;

        let config = SeriesConfig {
            segment_steps: manifest.segment_steps,
            segment_max_bytes: DEFAULT_SEGMENT_MAX_BYTES,
            direct_segment_threshold_bytes: DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES,
            max_chain_depth: manifest.max_chain_depth,
            m_max_chain_depth: 0,
            min_delta_savings_pct: DEFAULT_MIN_DELTA_SAVINGS_PCT,
            max_keyframe_span: DEFAULT_MAX_KEYFRAME_SPAN,
            exact_zstd_level: manifest.exact_zstd_level,
            fast_ingest: fast_ingest_override.unwrap_or(false),
            predictor_policy: PredictorPolicy::Sampled,
            view: manifest.view_config,
            max_view_cache_bytes: DEFAULT_MAX_VIEW_CACHE_BYTES,
            exact_cache_budget: CacheBudget::Auto,
            max_exact_prev_cache_bytes: DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
        };

        let mut state = SeriesState {
            manifest,
            segments,
            wal_file_ro: Some(wal_file_ro),
            wal_steps,
            step_to_loc,
        };
        // Ensure WAL steps are ordered in `step_to_loc`; BTreeMap already keeps sorted step_ids.
        let (last_saved, last_keyframe) = rebuild_write_tracking(&state);
        let (resolved_mode, resolved_exact_bytes) = config.resolve_exact_cache_budget();
        let schema_epoch = state.manifest.tensors.len() as u64;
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
            diagnostics: DiagnosticsState::default(),
        };
        write_state.evaluate_static_warnings(schema_epoch);

        // Keep unused mut warning away if needed
        let _ = &mut state;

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
            .map(|st| st.manifest.tensors.len() as u64)
            .unwrap_or(0);
        ws.evaluate_static_warnings(schema_epoch);
        Ok(())
    }

    fn wait_until_idle(&self) -> Result<()> {
        let (lock, cvar) = &*self.async_status;
        let mut st = lock.lock().map_err(|_| {
            ChronosError::InvalidState("async_status mutex poisoned".to_string())
        })?;
        while st.active {
            st = cvar.wait(st).map_err(|_| {
                ChronosError::InvalidState("async_status condvar poisoned".to_string())
            })?;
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

    /// Two-phase owned-snapshot asynchronous ingestion with strict `max_inflight = 1` backpressure (`PB-v2-07`).
    pub fn ingest_step_async(
        &self,
        step_id: u64,
        tensors: Vec<TensorInput>,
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
                        let res = worker_store.ingest_step_owned_no_wait(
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

    #[must_use]
    pub fn step_ids(&self) -> Vec<u64> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .step_ids()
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

    /// Zero-copy owned ingestion: moves each `TensorInput.data` buffer into `Arc<Vec<u8>>`
    /// batch-by-batch, dropping uncached tensors before extracting subsequent batches.
    pub fn ingest_step_owned(
        &self,
        step_id: u64,
        tensors: Vec<TensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<usize> {
        self.wait_async()?;
        self.ingest_step_owned_no_wait(step_id, tensors, small_records)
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

    fn ingest_step_owned_no_wait(
        &self,
        step_id: u64,
        tensors: Vec<TensorInput>,
        small_records: Vec<SmallRecord>,
    ) -> Result<usize> {
        let (view_cfg, direct_threshold) = {
            let ws = self.write_state.lock().map_err(|_| {
                ChronosError::InvalidState("write_state mutex poisoned".to_string())
            })?;
            (ws.config.view, ws.config.direct_segment_threshold_bytes)
        };
        let mut provider = OwnedBatchProvider::new(tensors, &view_cfg, direct_threshold)?;
        self.ingest_step_with_provider(step_id, &mut provider, &small_records)
    }

    fn ingest_step_with_provider(
        &self,
        step_id: u64,
        provider: &mut dyn BatchTensorProvider,
        small_records: &[SmallRecord],
    ) -> Result<usize> {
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

        let mut working_manifest = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            if st.step_to_loc.contains_key(&step_id) {
                return Err(ChronosError::InvalidState(format!(
                    "step_id {step_id} already exists in series"
                )));
            }
            st.manifest.clone()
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
            if m.tensor_class == TensorClass::Master && is_summary_eligible_dtype(m.dtype) {
                if view_cfg.tau_for(m.dtype).is_some() {
                    let n_elems = m.shape.iter().copied().product::<u64>();
                    view_f32_bytes = view_f32_bytes.saturating_add(n_elems.saturating_mul(4));
                    if matches!(m.dtype, DType::BF16 | DType::F16) {
                        has_low_prec_view_master = true;
                    }
                }
            }
        }
        let schema_epoch = working_manifest.tensors.len() as u64;
        ws.evaluate_step_warnings(
            schema_epoch,
            master_v_bytes,
            view_f32_bytes,
            has_low_prec_view_master,
        );

        let res = if step_raw_bytes >= ws.config.direct_segment_threshold_bytes {
            self.ingest_step_direct_to_segment(
                &mut ws,
                step_id,
                &metas,
                provider,
                &tensor_ids,
                small_records,
                working_manifest,
                &master_by_name,
            )
        } else {
            self.ingest_step_to_wal(
                &mut ws,
                step_id,
                &metas,
                provider,
                &tensor_ids,
                small_records,
                &master_by_name,
            )
        };
        if res.is_err() {
            if let Ok(st) = self.state.read() {
                ws.reset_volatile_caches(&st);
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_batch_jobs<'a>(
        ws: &mut WriteState,
        st: &SeriesState,
        batch_indices: &[usize],
        metas: &'a [TensorBatchMeta],
        extracted: &HashMap<usize, Arc<Vec<u8>>>,
        tensor_ids: &[u32],
        master_by_name: &HashMap<&str, (usize, u32)>,
        compute_exact: bool,
        compute_view: bool,
    ) -> Result<Vec<BatchEncodeJob<'a>>> {
        let mut jobs = Vec::with_capacity(batch_indices.len());
        let view_cfg = ws.config.view;

        for &idx in batch_indices {
            let m = &metas[idx];
            let data = Arc::clone(extracted.get(&idx).ok_or_else(|| {
                ChronosError::InvalidState(format!("missing extracted tensor payload for idx {idx}"))
            })?);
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
                        let m_data = Arc::clone(extracted.get(&m_idx).ok_or_else(|| {
                            ChronosError::InvalidState(format!(
                                "missing extracted Master payload for Derived '{}'",
                                m.name
                            ))
                        })?);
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
                ws.config.m_max_chain_depth
            } else {
                ws.config.max_chain_depth
            };

            let (prev_exact, kf_disk) = if compute_exact && derived_pair.is_none() {
                if let Some(prev) = if same_active_tid {
                    ws.exact_prev_cache.get(&tid).cloned()
                } else {
                    None
                } {
                    (Some(prev), None)
                } else {
                    let kf_opt = if same_active_tid && class_max_depth >= 1 {
                        ws.last_keyframe
                            .get(&tid)
                            .copied()
                            .filter(|&(_, span)| span < ws.config.max_keyframe_span)
                            .and_then(|(kf_step, _)| {
                                st.get_block_entry(kf_step, tid, m.tensor_class)
                                    .ok()
                                    .map(|(entry, loc)| (kf_step, loc, entry.clone()))
                            })
                    } else {
                        None
                    };
                    (None, kf_opt)
                }
            } else {
                (None, None)
            };

            let prev_view = if compute_view
                && m.tensor_class == TensorClass::Master
                && is_summary_eligible_dtype(m.dtype)
                && view_cfg.tau_for(m.dtype).is_some()
            {
                let pv = if same_active_tid {
                    ws.view_prev_cache.get(&tid).cloned()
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
                summary_acc = Some(SummaryAccumulator::from_master(
                    step_id, tid, data_slice, t.dtype, None,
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
    ) -> Result<HashMap<usize, Arc<Vec<u8>>>> {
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
        for (idx, buf) in extract_indices.into_iter().zip(bufs.into_iter()) {
            map.insert(idx, buf);
        }
        Ok(map)
    }

    fn commit_exact_cache_update(
        ws: &mut WriteState,
        step_id: u64,
        m: &TensorBatchMeta,
        raw_arc: Arc<Vec<u8>>,
        tid: u32,
        pred_mode: PredMode,
        chain_depth: u8,
        skip_cache: bool,
    ) {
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
                ws.exact_prev_cache.insert_with_priority(
                    tid,
                    prio,
                    byte_len,
                    ExactCacheItem {
                        step_id,
                        chain_depth,
                        raw_bytes: raw_arc,
                    },
                );
            }
        }
        ws.last_saved
            .insert((m.name.clone(), m.tensor_class), (step_id, tid));
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_step_to_wal(
        &self,
        ws: &mut WriteState,
        step_id: u64,
        metas: &[TensorBatchMeta],
        provider: &mut dyn BatchTensorProvider,
        tensor_ids: &[u32],
        small_records: &[SmallRecord],
        master_by_name: &HashMap<&str, (usize, u32)>,
    ) -> Result<usize> {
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

        let mut cursor = ws.wal_len;
        let mut total_written = 0usize;

        let all_indices: Vec<usize> = (0..metas.len()).collect();
        let batches = partition_index_batches(&all_indices, metas, master_by_name, true);

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for batch in batches {
                let extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, true)?;
                let jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &batch,
                    metas,
                    &extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    true,
                )?;
                let encoded = jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;

                for (job, item) in jobs.into_iter().zip(encoded.into_iter()) {
                    let t = job.meta;
                    let tid = job.tid;
                    if let Some(ex) = item.exact {
                        let block_len = ex.block_bytes.len() as u64;
                        ws.wal_file.write_all(&ex.block_bytes)?;
                        total_written += ex.block_bytes.len();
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

                        Self::commit_exact_cache_update(
                            ws,
                            step_id,
                            t,
                            job.data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                        );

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

        for name in master_order {
            if let Some((tid, mut acc)) = summary_accs.remove(name) {
                if let Some(ms) = m_stats_by_name.get(name) {
                    acc.apply_m_stats(ms);
                }
                if let Some(vs) = v_stats_by_name.get(name) {
                    acc.apply_v_stats(vs);
                }
                let sum_bytes = acc.finish().encode()?;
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

        let commit_bytes = WalCommitRecord {
            step_id,
            entries: wal_entries,
        }
        .encode()?;
        cursor += commit_bytes.len() as u64;
        ws.wal_file.write_all(&commit_bytes)?;
        total_written += commit_bytes.len();
        ws.wal_file.flush()?;
        ws.wal_file.sync_all()?;
        ws.wal_len = cursor;

        let should_flush = {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.wal_steps.insert(
                step_id,
                WalCommittedStep {
                    step_id,
                    blocks: step_blocks_meta,
                    smalls: step_smalls_meta,
                    views: step_views_meta,
                    summaries: step_summaries_meta,
                },
            );
            st.step_to_loc.insert(step_id, StepLoc::Wal);
            st.wal_steps.len() >= ws.config.segment_steps as usize
                || ws.wal_len >= ws.config.segment_max_bytes
        };

        if should_flush {
            self.flush_with_write_state(ws)?;
        }

        Ok(total_written)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_step_direct_to_segment(
        &self,
        ws: &mut WriteState,
        step_id: u64,
        metas: &[TensorBatchMeta],
        provider: &mut dyn BatchTensorProvider,
        tensor_ids: &[u32],
        small_records: &[SmallRecord],
        mut next_manifest: SeriesManifest,
        master_by_name: &HashMap<&str, (usize, u32)>,
    ) -> Result<usize> {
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
        let view_cfg = ws.config.view;

        let mut writer =
            StreamingSegmentWriter::create(&self.dir, next_seg_id, step_id, n_summary_slots)?;
        let mut summary_accs: HashMap<&str, (u32, SummaryAccumulator)> = HashMap::new();

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;

            // Section 1: VIEW (eligible Master tensors) in bounded parallel batches
            let view_indices: Vec<usize> = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| {
                    m.tensor_class == TensorClass::Master
                        && is_summary_eligible_dtype(m.dtype)
                        && view_cfg.tau_for(m.dtype).is_some()
                })
                .map(|(i, _)| i)
                .collect();
            for batch in partition_index_batches(&view_indices, metas, master_by_name, false) {
                let extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, false)?;
                let jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &batch,
                    metas,
                    &extracted,
                    tensor_ids,
                    master_by_name,
                    false,
                    true,
                )?;
                let encoded = jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, false))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;
                for (job, item) in jobs.into_iter().zip(encoded.into_iter()) {
                    if let Some((ref_step_or_max, units_since_kf, view_bytes, w_hat)) = item.view
                    {
                        writer.write_view(job.tid, ref_step_or_max, &view_bytes)?;
                        let sz = w_hat.len() * 4;
                        ws.view_prev_cache.insert(
                            job.tid,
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

            // Section 2: WEIGHTS (Master, Derived, Buffer) in bounded parallel batches
            let weight_indices: Vec<usize> = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| is_weights_section_class(m.tensor_class))
                .map(|(i, _)| i)
                .collect();
            for batch in partition_index_batches(&weight_indices, metas, master_by_name, true) {
                let extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, true)?;
                let jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &batch,
                    metas,
                    &extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    false,
                )?;
                let encoded = jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;
                for (job, item) in jobs.into_iter().zip(encoded.into_iter()) {
                    if let Some(ex) = item.exact {
                        let t = job.meta;
                        let tid = job.tid;
                        writer.write_weight_block(
                            tid,
                            t.tensor_class,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.ref_step_id,
                            &ex.block_bytes,
                        )?;
                        Self::commit_exact_cache_update(
                            ws,
                            step_id,
                            t,
                            job.data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                        );
                        if let Some(acc) = ex.summary_acc {
                            summary_accs.insert(t.name.as_str(), (tid, acc));
                        }
                    }
                }
            }

            // Section 3: OPTIMIZER (M, V) in bounded parallel batches
            let opt_indices: Vec<usize> = metas
                .iter()
                .enumerate()
                .filter(|(_, m)| !is_weights_section_class(m.tensor_class))
                .map(|(i, _)| i)
                .collect();
            for batch in partition_index_batches(&opt_indices, metas, master_by_name, false) {
                let extracted =
                    Self::extract_batch_map(provider, &batch, metas, master_by_name, false)?;
                let jobs = Self::prepare_batch_jobs(
                    ws,
                    &st,
                    &batch,
                    metas,
                    &extracted,
                    tensor_ids,
                    master_by_name,
                    true,
                    false,
                )?;
                let encoded = jobs
                    .par_iter()
                    .map(|job| Self::encode_tensor_job(&st, step_id, job, true))
                    .collect::<Result<Vec<BatchEncodedOutput>>>()?;
                for (job, item) in jobs.into_iter().zip(encoded.into_iter()) {
                    if let Some(ex) = item.exact {
                        let t = job.meta;
                        let tid = job.tid;
                        writer.write_optimizer_block(
                            tid,
                            t.tensor_class,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.ref_step_id,
                            &ex.block_bytes,
                        )?;
                        Self::commit_exact_cache_update(
                            ws,
                            step_id,
                            t,
                            job.data,
                            tid,
                            ex.pred_mode,
                            ex.chain_depth,
                            ex.skip_cache,
                        );
                        if let Some((_, acc)) = summary_accs.get_mut(t.name.as_str()) {
                            if let Some(ref ms) = ex.m_stats {
                                acc.apply_m_stats(ms);
                            }
                            if let Some(ref vs) = ex.v_stats {
                                acc.apply_v_stats(vs);
                            }
                        }
                    }
                }
            }
        }

        // Section 4: SMALL
        for s in small_records {
            let s_bytes = s.encode(Codec::Zstd, exact_zstd_level)?;
            writer.write_small(s.name.clone(), &s_bytes)?;
        }

        // Section 0 backfill + sync + atomic rename + manifest commit
        let mut encoded_summaries = Vec::with_capacity(summary_accs.len());
        for (_, (tid, acc)) in summary_accs {
            let sum_bytes = acc.finish().encode()?;
            encoded_summaries.push((tid, sum_bytes));
        }
        let (meta, reader) = writer.finish(encoded_summaries)?;

        next_manifest.segments.push(meta.clone());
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

        Ok(meta.file_len as usize)
    }

    /// Explicitly flushes all committed WAL steps into a new unified `sNNNNNN.seg` (`US-03`).
    pub fn flush(&self) -> Result<Option<SegmentMeta>> {
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        self.flush_with_write_state(&mut ws)
    }

    fn flush_with_write_state(&self, ws: &mut WriteState) -> Result<Option<SegmentMeta>> {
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

        let wal_refs: Vec<&WalCommittedStep> = wal_steps_vec.iter().collect();
        let wal_ro = File::open(self.dir.join(WAL_FILENAME))?;
        let (meta, reader) =
            SegmentWriter::write_segment_from_wal(&self.dir, next_seg_id, &wal_ro, &wal_refs)?;

        next_manifest.segments.push(meta.clone());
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

        Ok(Some(meta))
    }

    /// Reads and bit-exactly reconstructs a complete checkpoint step (`Master`, `Derived`, `M`, `V`, `Buffer`, `SmallRecord`s).
    pub fn read_step(&self, step_id: u64) -> Result<StepData> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let (blocks, _) = st.step_blocks(step_id)?;
        let (small_entries, small_loc) = st.step_smalls(step_id)?;

        let has_derived = blocks.iter().any(|b| b.tensor_class == TensorClass::Derived);
        let tensors = if !has_derived {
            blocks
                .par_iter()
                .map(|b| {
                    let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                    })?;
                    let data = st.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?;
                    Ok(TensorInput {
                        name: schema.name.clone(),
                        tensor_class: schema.tensor_class,
                        dtype: schema.dtype,
                        shape: schema.shape.clone(),
                        data,
                    })
                })
                .collect::<Result<Vec<TensorInput>>>()?
        } else {
            let non_derived: Vec<(usize, &SegBlockEntry)> = blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.tensor_class != TensorClass::Derived)
                .collect();
            let decoded_non = non_derived
                .par_iter()
                .map(|&(idx, b)| {
                    let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                    })?;
                    let data = st.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?;
                    Ok((
                        idx,
                        TensorInput {
                            name: schema.name.clone(),
                            tensor_class: schema.tensor_class,
                            dtype: schema.dtype,
                            shape: schema.shape.clone(),
                            data,
                        },
                    ))
                })
                .collect::<Result<Vec<(usize, TensorInput)>>>()?;

            let mut slots: Vec<Option<TensorInput>> = (0..blocks.len()).map(|_| None).collect();
            for (idx, ti) in decoded_non {
                slots[idx] = Some(ti);
            }
            let master_refs: HashMap<&str, &[u8]> = slots
                .iter()
                .filter_map(|s| s.as_ref())
                .filter(|t| t.tensor_class == TensorClass::Master)
                .map(|t| (t.name.as_str(), t.data.as_slice()))
                .collect();

            let derived_list: Vec<(usize, &SegBlockEntry)> = blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.tensor_class == TensorClass::Derived)
                .collect();
            let decoded_der = derived_list
                .par_iter()
                .map(|&(idx, b)| {
                    let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                    })?;
                    let (_entry, raw_block, hdr, exp_bytes) =
                        st.read_and_validate_block(step_id, b.tensor_id, b.tensor_class)?;
                    let data = if hdr.derived_rule != DerivedRule::None {
                        let master_bytes = master_refs.get(schema.name.as_str()).ok_or_else(|| {
                            ChronosError::CorruptBlock(format!(
                                "DERIVED_RNE block '{}' at step {step_id} missing matching Master",
                                schema.name
                            ))
                        })?;
                        let (_, dec) = decode_block(&raw_block, Some(master_bytes), None)?;
                        if dec.len() != exp_bytes {
                            return Err(ChronosError::CorruptBlock(format!(
                                "decoded derived block len {} != expected {exp_bytes}",
                                dec.len()
                            )));
                        }
                        dec
                    } else {
                        st.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?
                    };
                    Ok((
                        idx,
                        TensorInput {
                            name: schema.name.clone(),
                            tensor_class: schema.tensor_class,
                            dtype: schema.dtype,
                            shape: schema.shape.clone(),
                            data,
                        },
                    ))
                })
                .collect::<Result<Vec<(usize, TensorInput)>>>()?;
            for (idx, ti) in decoded_der {
                slots[idx] = Some(ti);
            }
            slots
                .into_iter()
                .map(|s| {
                    s.ok_or_else(|| {
                        ChronosError::InvalidState("missing decoded tensor slot".to_string())
                    })
                })
                .collect::<Result<Vec<TensorInput>>>()?
        };

        let mut small_records = Vec::with_capacity(small_entries.len());
        for se in small_entries {
            let raw_small = st.read_entry_bytes(small_loc, se.file_offset, se.total_len)?;
            let (rec, _) = SmallRecord::decode(&raw_small)?;
            if rec.step_id != step_id || rec.name != se.name {
                return Err(ChronosError::CorruptBlock(
                    "SmallRecord metadata mismatch vs index".to_string(),
                ));
            }
            small_records.push(rec);
        }

        Ok(StepData {
            step_id,
            tensors,
            small_records,
        })
    }

    /// Reads ONLY weight-section tensors (`Master`, `Derived`, `Buffer`) across `step_ids` without touching `M` or `V` (`US-04`).
    pub fn read_weights(&self, step_ids: &[u64]) -> Result<Vec<(u64, Vec<TensorInput>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        if step_ids.len() <= 1 {
            let mut out = Vec::with_capacity(step_ids.len());
            for &sid in step_ids {
                let (blocks, _) = st.step_blocks(sid)?;
                let weight_blocks: Vec<SegBlockEntry> = blocks
                    .into_iter()
                    .filter(|b| is_weights_section_class(b.tensor_class))
                    .collect();
                let items = weight_blocks
                    .par_iter()
                    .map(|b| {
                        let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                            ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                        })?;
                        let data = st.decode_tensor_chain(sid, b.tensor_id, b.tensor_class)?;
                        Ok(TensorInput {
                            name: schema.name.clone(),
                            tensor_class: schema.tensor_class,
                            dtype: schema.dtype,
                            shape: schema.shape.clone(),
                            data,
                        })
                    })
                    .collect::<Result<Vec<TensorInput>>>()?;
                out.push((sid, items));
            }
            return Ok(out);
        }

        let mut step_skeletons: Vec<(u64, Vec<Option<TensorInput>>)> =
            Vec::with_capacity(step_ids.len());
        let mut by_tensor: BTreeMap<(u32, TensorClass), Vec<(usize, u64, usize)>> = BTreeMap::new();
        for (step_idx, &sid) in step_ids.iter().enumerate() {
            let (blocks, _) = st.step_blocks(sid)?;
            let mut w_count = 0usize;
            for b in blocks {
                if !is_weights_section_class(b.tensor_class) {
                    continue;
                }
                let blk_idx = w_count;
                w_count += 1;
                by_tensor
                    .entry((b.tensor_id, b.tensor_class))
                    .or_default()
                    .push((step_idx, sid, blk_idx));
            }
            step_skeletons.push((sid, (0..w_count).map(|_| None).collect()));
        }

        let groups: Vec<((u32, TensorClass), Vec<(usize, u64, usize)>)> =
            by_tensor.into_iter().collect();
        let decoded_groups = groups
            .into_par_iter()
            .map(|((tid, tclass), mut targets)| {
                let schema = st.manifest.tensor_by_id(tid).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown tensor_id {tid}"))
                })?;
                targets.sort_by_key(|&(_, sid, _)| sid);
                let mut local_memo: HashMap<(u64, u32, TensorClass), Vec<u8>> = HashMap::new();
                let mut out_items = Vec::with_capacity(targets.len());
                for (step_idx, sid, blk_idx) in targets {
                    let data = st.decode_block_cached(sid, tid, tclass, &mut local_memo)?;
                    local_memo.retain(|&(cached_sid, _, _), _| cached_sid == sid);
                    out_items.push((
                        step_idx,
                        blk_idx,
                        TensorInput {
                            name: schema.name.clone(),
                            tensor_class: schema.tensor_class,
                            dtype: schema.dtype,
                            shape: schema.shape.clone(),
                            data,
                        },
                    ));
                }
                Ok(out_items)
            })
            .collect::<Result<Vec<Vec<(usize, usize, TensorInput)>>>>()?;

        for grp in decoded_groups {
            for (step_idx, blk_idx, item) in grp {
                step_skeletons[step_idx].1[blk_idx] = Some(item);
            }
        }

        let mut out = Vec::with_capacity(step_skeletons.len());
        for (sid, slots) in step_skeletons {
            let items = slots
                .into_iter()
                .map(|s| {
                    s.ok_or_else(|| {
                        ChronosError::InvalidState("missing decoded weight tensor slot".to_string())
                    })
                })
                .collect::<Result<Vec<TensorInput>>>()?;
            out.push((sid, items));
        }
        Ok(out)
    }

    /// Reads ONLY `ViewUnit` (`CKVW`) Section 1 data as `f32` arrays without touching `M`, `V`, or exact chains (`US-04`).
    pub fn read_view(
        &self,
        step_ids: Option<&[u64]>,
        tensor_names: Option<&[String]>,
    ) -> Result<Vec<(u64, Vec<ViewOutput>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.step_ids(),
        };
        let filter_set: Option<HashSet<&str>> =
            tensor_names.map(|names| names.iter().map(String::as_str).collect());

        let mut memo: HashMap<(u64, u32), Vec<f32>> = HashMap::new();
        let mut out = Vec::with_capacity(target_steps.len());

        for sid in target_steps {
            let (views, _) = st.step_views(sid)?;
            let mut step_out = Vec::new();
            for v in views {
                let schema = st.manifest.tensor_by_id(v.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown view tensor_id {}", v.tensor_id))
                })?;
                if let Some(ref fset) = filter_set {
                    if !fset.contains(schema.name.as_str()) {
                        continue;
                    }
                }
                let data = st.decode_view_cached(sid, v.tensor_id, &mut memo)?;
                step_out.push(ViewOutput {
                    name: schema.name.clone(),
                    tensor_id: v.tensor_id,
                    shape: schema.shape.clone(),
                    data,
                });
            }
            out.push((sid, step_out));
        }
        Ok(out)
    }

    /// Reads ONLY `TensorSummary` (`CKSU`) Section 0 records without decompressing any tensor weights or optimizer states (`US-04`).
    pub fn read_summary(
        &self,
        step_ids: Option<&[u64]>,
        tensor_names: Option<&[String]>,
    ) -> Result<Vec<(u64, Vec<(String, TensorSummary)>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.step_ids(),
        };
        let filter_set: Option<HashSet<&str>> =
            tensor_names.map(|names| names.iter().map(String::as_str).collect());

        let mut seg_summary_cache: HashMap<u32, (u64, Vec<u8>)> = HashMap::new();
        let mut out = Vec::with_capacity(target_steps.len());
        for sid in target_steps {
            let (entries, loc) = st.step_summaries(sid)?;
            let mut step_out = Vec::new();
            for se in entries {
                let schema = st.manifest.tensor_by_id(se.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown summary tensor_id {}", se.tensor_id))
                })?;
                if let Some(ref fset) = filter_set {
                    if !fset.contains(schema.name.as_str()) {
                        continue;
                    }
                }
                let sum = match loc {
                    StepLoc::Segment(seg_id) => {
                        if !seg_summary_cache.contains_key(&seg_id) {
                            let seg = st.segments.get(&seg_id).ok_or_else(|| {
                                ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                            })?;
                            seg_summary_cache.insert(seg_id, seg.read_summary_section()?);
                        }
                        let (sec_off, sec_bytes) = &seg_summary_cache[&seg_id];
                        let rel_off_u64 = se.file_offset.checked_sub(*sec_off).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary offset precedes Section 0".to_string())
                        })?;
                        let rel_off = usize::try_from(rel_off_u64)
                            .map_err(|_| ChronosError::CorruptBlock("summary offset overflow".to_string()))?;
                        let len = usize::try_from(se.total_len)
                            .map_err(|_| ChronosError::CorruptBlock("summary len overflow".to_string()))?;
                        let end = rel_off.checked_add(len).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary slice end overflow".to_string())
                        })?;
                        let slice = sec_bytes.get(rel_off..end).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary entry outside Section 0".to_string())
                        })?;
                        TensorSummary::decode(slice)?
                    }
                    StepLoc::Wal => {
                        let raw = st.read_entry_bytes(loc, se.file_offset, se.total_len)?;
                        TensorSummary::decode(&raw)?
                    }
                };
                if sum.step_id != sid || sum.tensor_id != se.tensor_id {
                    return Err(ChronosError::CorruptBlock(
                        "TensorSummary identity mismatch vs index".to_string(),
                    ));
                }
                step_out.push((schema.name.clone(), sum));
            }
            out.push((sid, step_out));
        }
        Ok(out)
    }

    /// Reads exact tensor bytes for `(step_id, tensor_name, tensor_class)` over element span `[elem_start, elem_end)`.
    pub fn read_tensor_slice(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        elem_start: u64,
        elem_end: u64,
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        st.decode_tensor_slice_state(step_id, tensor_name, tensor_class, elem_start, elem_end)
    }

    /// Reads exact bit-identical trajectory of a single `(tensor_name, tensor_class)` across `step_ids`.
    pub fn read_tensor_trajectory(
        &self,
        tensor_name: &str,
        tensor_class: TensorClass,
        step_ids: Option<&[u64]>,
    ) -> Result<Vec<(u64, DType, Vec<u64>, Vec<u8>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.step_ids(),
        };

        let mut present: Vec<(u64, u32, DType, Vec<u64>)> = Vec::new();
        for sid in target_steps {
            let (blocks, _) = st.step_blocks(sid)?;
            for b in blocks {
                if b.tensor_class != tensor_class {
                    continue;
                }
                let Some(schema) = st.manifest.tensor_by_id(b.tensor_id) else {
                    continue;
                };
                if schema.name != tensor_name {
                    continue;
                }
                present.push((sid, b.tensor_id, schema.dtype, schema.shape.clone()));
                break;
            }
        }
        if present.is_empty() {
            return Ok(Vec::new());
        }

        const TRAJ_PAR_BATCH_CHUNKS: usize = 32;
        let mut out = Vec::with_capacity(present.len());
        let mut idx = 0usize;
        while idx < present.len() {
            let dt = present[idx].2;
            let sh = &present[idx].3;
            let mut end = idx + 1;
            while end < present.len() && present[end].2 == dt && &present[end].3 == sh {
                end += 1;
            }
            let run = &present[idx..end];
            let run_sids: Vec<u64> = run.iter().map(|r| r.0).collect();
            let plan = st.build_tensor_forest_plan(tensor_name, tensor_class, &run_sids, None)?;
            match plan {
                TensorForestPlan::Empty { dtype, shape } => {
                    for (sid, _, _, _) in run {
                        out.push((*sid, dtype, shape.clone(), Vec::new()));
                    }
                }
                TensorForestPlan::Fallback { dtype, shape, targets } => {
                    let mut memo = HashMap::new();
                    for ((sid, _, _, _), &(_, tid, tc)) in run.iter().zip(targets.iter()) {
                        let bytes = st.decode_block_cached(*sid, tid, tc, &mut memo)?;
                        out.push((*sid, dtype, shape.clone(), bytes));
                    }
                }
                chunked @ TensorForestPlan::Chunked { .. } => {
                    let TensorForestPlan::Chunked {
                        dtype,
                        ref shape,
                        ref chunk_elem_counts,
                        ref chunk_elem_starts,
                        n_targets,
                        ..
                    } = chunked
                    else {
                        unreachable!();
                    };
                    let total_bytes: usize = chunk_elem_counts
                        .iter()
                        .map(|&c| c as usize * dtype.byte_size())
                        .sum();
                    let mut run_bufs: Vec<Vec<u8>> =
                        (0..n_targets).map(|_| Vec::with_capacity(total_bytes)).collect();
                    let n_chunks = chunk_elem_counts.len();

                    for batch_start in (0..n_chunks).step_by(TRAJ_PAR_BATCH_CHUNKS) {
                        let batch_end = (batch_start + TRAJ_PAR_BATCH_CHUNKS).min(n_chunks);
                        let decode_chunk_targets = |c_idx: usize| -> Result<Vec<Vec<u8>>> {
                            let c_start = chunk_elem_starts[c_idx];
                            let mut slots: Vec<Option<Vec<u8>>> = vec![None; n_targets];
                            chunked.decode_chunk_forest(c_idx, None, |tb, raw_buf| {
                                let piece = match tb {
                                    TargetBinding::Direct { .. } => raw_buf.to_vec(),
                                    TargetBinding::DerivedRne { parsed, .. } => {
                                        materialize_derived_chunk_bytes(raw_buf, c_start, parsed)
                                    }
                                };
                                slots[tb.target_idx()] = Some(piece);
                                Ok(())
                            })?;
                            slots
                                .into_iter()
                                .map(|s| {
                                    s.ok_or_else(|| {
                                        ChronosError::CorruptBlock(
                                            "missing target piece in forest trajectory".to_string(),
                                        )
                                    })
                                })
                                .collect()
                        };
                        let batch_pieces: Vec<Vec<Vec<u8>>> = if batch_end - batch_start > 1 {
                            (batch_start..batch_end)
                                .into_par_iter()
                                .map(decode_chunk_targets)
                                .collect::<Result<Vec<_>>>()?
                        } else {
                            (batch_start..batch_end)
                                .map(decode_chunk_targets)
                                .collect::<Result<Vec<_>>>()?
                        };
                        for chunk_slots in batch_pieces {
                            for (t_idx, piece) in chunk_slots.into_iter().enumerate() {
                                run_bufs[t_idx].extend_from_slice(&piece);
                            }
                        }
                    }

                    for ((sid, _, _, _), buf) in run.iter().zip(run_bufs.into_iter()) {
                        out.push((*sid, dtype, shape.clone(), buf));
                    }
                }
            }
            idx = end;
        }
        Ok(out)
    }

    /// Runs full end-to-end cryptographic/checksum integrity verification (`CRC32C` + `xxh3_64`) across all segments, manifest, and WAL (`US-07`).
    pub fn verify(&self) -> Result<VerifyReport> {
        self.wait_async()?;
        let _ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;

        // Re-validate manifest.bin and WAL strictly on disk
        let _disk_manifest = SeriesManifest::load_strict(&self.dir)?;
        let wal_path = self.dir.join(WAL_FILENAME);
        let _ = scan_wal(&wal_path, false)?;

        let mut verified_summaries = 0usize;
        let mut verified_views = 0usize;
        let mut verified_blocks = 0usize;
        let mut verified_smalls = 0usize;
        let mut block_memo = HashMap::new();
        let mut view_memo = HashMap::new();

        // Re-validate segment footers/indices and decode every record across all steps
        for (&seg_id, seg) in &st.segments {
            let _reopened = SegmentReader::open(seg.path(), seg_id)?;
        }

        let all_steps = st.step_ids();
        for &sid in &all_steps {
            let (sums, sum_loc) = st.step_summaries(sid)?;
            for su in sums {
                let raw = st.read_entry_bytes(sum_loc, su.file_offset, su.total_len)?;
                let decoded = TensorSummary::decode(&raw)?;
                if decoded.step_id != sid || decoded.tensor_id != su.tensor_id {
                    return Err(ChronosError::CorruptBlock(
                        "TensorSummary verification mismatch".to_string(),
                    ));
                }
                verified_summaries += 1;
            }

            let (views, _) = st.step_views(sid)?;
            for v in views {
                let _ = st.decode_view_cached(sid, v.tensor_id, &mut view_memo)?;
                verified_views += 1;
            }

            let (blocks, _) = st.step_blocks(sid)?;
            block_memo.clear();
            for b in blocks {
                let _ = st.decode_block_cached(sid, b.tensor_id, b.tensor_class, &mut block_memo)?;
                verified_blocks += 1;
            }
            block_memo.clear();

            let (smalls, small_loc) = st.step_smalls(sid)?;
            for sm in smalls {
                let raw = st.read_entry_bytes(small_loc, sm.file_offset, sm.total_len)?;
                let (rec, _) = SmallRecord::decode(&raw)?;
                if rec.step_id != sid || rec.name != sm.name {
                    return Err(ChronosError::CorruptBlock(
                        "SmallRecord verification mismatch".to_string(),
                    ));
                }
                verified_smalls += 1;
            }
        }

        Ok(VerifyReport {
            n_segments: st.segments.len(),
            n_wal_steps: st.wal_steps.len(),
            n_steps: all_steps.len(),
            verified_summaries,
            verified_views,
            verified_blocks,
            verified_smalls,
        })
    }

    /// Returns exact byte accounting per section (`SUMMARY`, `VIEW`, `WEIGHTS`, `OPTIMIZER`, `SMALL`), WAL, indices, and manifest.
    pub fn storage_breakdown(&self) -> Result<StorageBreakdown> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let mut summary_bytes = 0u64;
        let mut view_bytes = 0u64;
        let mut weights_bytes = 0u64;
        let mut optimizer_bytes = 0u64;
        let mut small_bytes = 0u64;
        let mut index_and_footer_bytes = 0u64;

        for seg in st.segments.values() {
            let spans = seg.index().section_spans;
            summary_bytes += spans[SEC_SUMMARY].1;
            view_bytes += spans[SEC_VIEW].1;
            weights_bytes += spans[SEC_WEIGHTS].1;
            optimizer_bytes += spans[SEC_OPTIMIZER].1;
            small_bytes += spans[SEC_SMALL].1;
            let data_total: u64 = spans.iter().map(|s| s.1).sum();
            index_and_footer_bytes += seg.file_len().saturating_sub(data_total);
        }

        let wal_path = self.dir.join(WAL_FILENAME);
        let wal_bytes = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
        let manifest_bytes = fs::metadata(SeriesManifest::manifest_path(&self.dir))
            .map(|m| m.len())
            .unwrap_or(0);
        let total_bytes = summary_bytes
            + view_bytes
            + weights_bytes
            + optimizer_bytes
            + small_bytes
            + index_and_footer_bytes
            + wal_bytes
            + manifest_bytes;

        Ok(StorageBreakdown {
            summary_bytes,
            view_bytes,
            weights_bytes,
            optimizer_bytes,
            small_bytes,
            wal_bytes,
            index_and_footer_bytes,
            manifest_bytes,
            total_bytes,
        })
    }

    /// Inspects exact block metadata across all segments and WAL (helpful for tests and telemetry).
    pub fn inspect_blocks(&self) -> Vec<(u64, u32, TensorClass, PredMode, u8, u64)> {
        let _ = self.wait_until_idle();
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for &sid in &st.step_ids() {
            if let Ok((blocks, _)) = st.step_blocks(sid) {
                for b in blocks {
                    out.push((
                        b.step_id,
                        b.tensor_id,
                        b.tensor_class,
                        b.pred_mode,
                        b.chain_depth,
                        b.ref_step_id,
                    ));
                }
            }
        }
        out
    }

    /// Inspects `ViewUnit` metadata `(step_id, tensor_id, ref_step_id)` across all segments and WAL.
    pub fn inspect_views(&self) -> Vec<(u64, u32, u64)> {
        let _ = self.wait_until_idle();
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for &sid in &st.step_ids() {
            if let Ok((views, _)) = st.step_views(sid) {
                for v in views {
                    out.push((v.step_id, v.tensor_id, v.ref_step_id));
                }
            }
        }
        out
    }

    /// Lists distinct `step_id`s currently residing in uncommitted-to-segment `wal.log`.
    #[must_use]
    pub fn wal_step_ids(&self) -> Vec<u64> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .wal_steps
            .keys()
            .copied()
            .collect()
    }

    /// Rotates/prunes checkpoints keeping only `keep_step_ids`, rebasing any broken delta chains
    /// into standalone keyframes (`PredMode::None`), rewriting affected segments atomically, and
    /// unlinking obsolete segment files to reclaim NVMe space (`B6` GC/Rotation).
    pub fn prune_steps(&self, keep_step_ids: &[u64]) -> Result<PruneReport> {
        if keep_step_ids.is_empty() {
            return Err(ChronosError::InvalidState(
                "prune_steps requires at least one step_id to keep".to_string(),
            ));
        }
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        // Flush any uncommitted WAL steps so every step resides in an immutable segment.
        self.flush_with_write_state(&mut ws)?;

        let keep_set: BTreeSet<u64> = keep_step_ids.iter().copied().collect();
        let (
            untouched_metas,
            affected_seg_ids,
            affected_old_bytes,
            affected_kept_steps,
            total_steps_before,
            segment_steps,
            mut next_manifest,
            old_paths,
        ) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for &sid in &keep_set {
                if !st.step_to_loc.contains_key(&sid) {
                    return Err(ChronosError::InvalidState(format!(
                        "prune_steps: step_id {sid} does not exist in series"
                    )));
                }
            }
            if keep_set.len() == st.step_to_loc.len() {
                return Ok(PruneReport {
                    kept_steps: keep_set.len(),
                    removed_steps: 0,
                    rebased_blocks: 0,
                    rebased_views: 0,
                    rewritten_segments: 0,
                    removed_segments: 0,
                    bytes_rewritten: 0,
                    bytes_reclaimed: 0,
                });
            }

            let mut seg_has_steps: HashMap<u32, Vec<u64>> = HashMap::new();
            for (&sid, &loc) in &st.step_to_loc {
                if let StepLoc::Segment(seg_id) = loc {
                    seg_has_steps.entry(seg_id).or_default().push(sid);
                }
            }

            let mut affected_seg_set: BTreeSet<u32> = BTreeSet::new();
            for (&seg_id, seg) in &st.segments {
                let steps_in_seg = seg_has_steps.get(&seg_id).map(Vec::as_slice).unwrap_or(&[]);
                let has_deleted = steps_in_seg.iter().any(|sid| !keep_set.contains(sid));
                let has_broken_block = seg.index().blocks.iter().any(|b| {
                    keep_set.contains(&b.step_id)
                        && b.pred_mode != PredMode::None
                        && !keep_set.contains(&b.ref_step_id)
                });
                let has_broken_view = seg.index().views.iter().any(|v| {
                    keep_set.contains(&v.step_id)
                        && v.ref_step_id != u64::MAX
                        && !keep_set.contains(&v.ref_step_id)
                });
                if has_deleted || has_broken_block || has_broken_view {
                    affected_seg_set.insert(seg_id);
                }
            }

            let mut untouched = Vec::new();
            let mut old_affected_bytes = 0u64;
            let mut old_paths = Vec::new();
            for meta in &st.manifest.segments {
                if affected_seg_set.contains(&meta.segment_id) {
                    old_affected_bytes += meta.file_len;
                    if let Some(seg) = st.segments.get(&meta.segment_id) {
                        old_paths.push(seg.path().to_path_buf());
                    }
                } else {
                    untouched.push(meta.clone());
                }
            }

            let mut kept_in_affected: Vec<u64> = Vec::new();
            for &sid in &keep_set {
                if let Some(StepLoc::Segment(seg_id)) = st.step_to_loc.get(&sid) {
                    if affected_seg_set.contains(seg_id) {
                        kept_in_affected.push(sid);
                    }
                }
            }

            (
                untouched,
                affected_seg_set,
                old_affected_bytes,
                kept_in_affected,
                st.step_to_loc.len(),
                st.manifest.segment_steps.max(1) as usize,
                st.manifest.clone(),
                old_paths,
            )
        };

        let mut new_metas: Vec<SegmentMeta> = Vec::new();
        let mut new_readers: Vec<(u32, Arc<SegmentReader>)> = Vec::new();
        let mut rebased_blocks = 0usize;
        let mut rebased_views = 0usize;
        let mut bytes_rewritten = 0u64;
        let mut next_seg_id = next_manifest.next_segment_id();

        if !affected_kept_steps.is_empty() {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for chunk in affected_kept_steps.chunks(segment_steps) {
                let seg_id = next_seg_id;
                next_seg_id = next_seg_id.checked_add(1).ok_or_else(|| {
                    ChronosError::InvalidState("segment_id space exhausted".to_string())
                })?;
                let mut writer = CompactedSegmentWriter::create(&self.dir, seg_id)?;

                // Section 0: SUMMARY
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut sums = src_seg.step_summaries(sid);
                    sums.sort_by_key(|s| s.tensor_id);
                    for s in sums {
                        writer.copy_summary(src_seg.file(), s)?;
                    }
                }

                // Section 1: VIEW (rebase broken views into standalone keyframes)
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut views = src_seg.step_views(sid);
                    views.sort_by_key(|v| v.tensor_id);
                    for v in views {
                        if v.ref_step_id == u64::MAX || keep_set.contains(&v.ref_step_id) {
                            writer.copy_view(src_seg.file(), v)?;
                        } else {
                            let schema = st.manifest.tensor_by_id(v.tensor_id).ok_or_else(|| {
                                ChronosError::CorruptBlock(format!("unknown tensor_id {}", v.tensor_id))
                            })?;
                            let raw = st.decode_tensor_chain(sid, v.tensor_id, schema.tensor_class)?;
                            let (unit_bytes, _) = encode_view_unit(
                                v.tensor_id,
                                sid,
                                None,
                                &raw,
                                schema.dtype,
                                None,
                                &st.manifest.view_config,
                            )?;
                            writer.write_view_bytes(sid, v.tensor_id, u64::MAX, &unit_bytes)?;
                            rebased_views += 1;
                        }
                    }
                }

                // Section 2: WEIGHTS (`Master`, `Derived`, `Buffer`) & Section 3: OPTIMIZER (`M`, `V`)
                for want_weights in [true, false] {
                    for &sid in chunk {
                        let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                            unreachable!();
                        };
                        let src_seg = &st.segments[&src_seg_id];
                        let mut blocks: Vec<&SegBlockEntry> = src_seg
                            .step_blocks(sid)
                            .into_iter()
                            .filter(|b| is_weights_section_class(b.tensor_class) == want_weights)
                            .collect();
                        blocks.sort_by_key(|b| (b.tensor_id, b.tensor_class));
                        for b in blocks {
                            if b.pred_mode == PredMode::None || keep_set.contains(&b.ref_step_id) {
                                writer.copy_block(src_seg.file(), b)?;
                            } else {
                                let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                                    ChronosError::CorruptBlock(format!(
                                        "unknown tensor_id {}",
                                        b.tensor_id
                                    ))
                                })?;
                                let raw =
                                    st.decode_tensor_chain(sid, b.tensor_id, b.tensor_class)?;
                                let cfg = EncodeConfig::baseline(
                                    b.tensor_id,
                                    sid,
                                    b.tensor_class,
                                    schema.dtype,
                                    i32::from(st.manifest.exact_zstd_level),
                                );
                                let kf_bytes = encode_block(&raw, None, &cfg, None)?;
                                writer.write_block_bytes(
                                    sid,
                                    b.tensor_id,
                                    b.tensor_class,
                                    PredMode::None,
                                    0,
                                    0,
                                    &kf_bytes,
                                )?;
                                rebased_blocks += 1;
                            }
                        }
                    }
                }

                // Section 4: SMALL
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut smalls = src_seg.step_smalls(sid);
                    smalls.sort_by(|a, b| a.name.cmp(&b.name));
                    for s in smalls {
                        writer.copy_small(src_seg.file(), s)?;
                    }
                }

                let first_step = *chunk.first().unwrap();
                let last_step = *chunk.last().unwrap();
                let (meta, reader) = writer.finish(first_step, last_step, chunk.len() as u32)?;
                bytes_rewritten += meta.file_len;
                new_readers.push((meta.segment_id, Arc::new(reader)));
                new_metas.push(meta);
            }
        }

        let mut combined_metas = untouched_metas;
        combined_metas.extend(new_metas.iter().cloned());
        combined_metas.sort_by_key(|m| (m.first_step, m.segment_id));
        next_manifest.segments = combined_metas;
        next_manifest.save_atomic(&self.dir)?;

        let mut retired_readers = Vec::new();
        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            for seg_id in &affected_seg_ids {
                if let Some(old_r) = st.segments.remove(seg_id) {
                    retired_readers.push(old_r);
                }
            }
            for (seg_id, reader) in new_readers {
                st.segments.insert(seg_id, reader);
            }
            st.step_to_loc.clear();
            let seg_steps: Vec<(u32, Vec<u64>)> = st
                .segments
                .iter()
                .map(|(&seg_id, seg)| {
                    let mut sids: BTreeSet<u64> = BTreeSet::new();
                    for b in &seg.index().blocks {
                        sids.insert(b.step_id);
                    }
                    for s in &seg.index().summaries {
                        sids.insert(s.step_id);
                    }
                    for v in &seg.index().views {
                        sids.insert(v.step_id);
                    }
                    for sm in &seg.index().smalls {
                        sids.insert(sm.step_id);
                    }
                    (seg_id, sids.into_iter().collect())
                })
                .collect();
            for (seg_id, sids) in seg_steps {
                for sid in sids {
                    st.step_to_loc.insert(sid, StepLoc::Segment(seg_id));
                }
            }
            ws.reset_volatile_caches(&st);
        }
        drop(retired_readers);

        for old_path in old_paths {
            let _ = fs::remove_file(&old_path);
        }
        sync_dir(&self.dir);

        Ok(PruneReport {
            kept_steps: keep_set.len(),
            removed_steps: total_steps_before.saturating_sub(keep_set.len()),
            rebased_blocks,
            rebased_views,
            rewritten_segments: new_metas.len(),
            removed_segments: affected_seg_ids.len(),
            bytes_rewritten,
            bytes_reclaimed: affected_old_bytes.saturating_sub(bytes_rewritten),
        })
    }

    /// Computes a streaming O(1)-RAM weighted/uniform checkpoint average across `step_ids`
    /// and writes a bit-exact Safetensors file atomically to `out_path` (`B7` Checkpoint Averaging / EMA).
    pub fn average_steps_to_safetensors(
        &self,
        step_ids: &[u64],
        weights: Option<&[f64]>,
        tensor_class: TensorClass,
        out_path: &Path,
    ) -> Result<AverageReport> {
        self.average_steps_to_safetensors_impl(step_ids, weights, tensor_class, out_path, None)
    }

    fn average_steps_to_safetensors_impl(
        &self,
        step_ids: &[u64],
        weights: Option<&[f64]>,
        tensor_class: TensorClass,
        out_path: &Path,
        decode_counter: Option<&AtomicUsize>,
    ) -> Result<AverageReport> {
        if step_ids.is_empty() {
            return Err(ChronosError::InvalidState(
                "average_steps requires at least one step_id".to_string(),
            ));
        }
        let (raw_weights, weight_sum, is_uniform): (Vec<f64>, f64, bool) = match weights {
            None => (vec![1.0; step_ids.len()], step_ids.len() as f64, true),
            Some(ws_in) => {
                if ws_in.len() != step_ids.len() {
                    return Err(ChronosError::InvalidState(format!(
                        "weights len {} != step_ids len {}",
                        ws_in.len(),
                        step_ids.len()
                    )));
                }
                if ws_in.iter().any(|w| !w.is_finite()) {
                    return Err(ChronosError::InvalidState(
                        "weights must be finite".to_string(),
                    ));
                }
                let sum: f64 = ws_in.iter().sum();
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(ChronosError::InvalidState(format!(
                        "weights sum must be positive and finite, got {sum}"
                    )));
                }
                (ws_in.to_vec(), sum, false)
            }
        };

        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;

        // Build per-unique-step block lookup hint and collect target tensor schemas from step_ids[0].
        let mut step_entry_hint: HashMap<u64, HashMap<(&str, TensorClass), SegBlockEntry>> =
            HashMap::new();
        for &sid in step_ids {
            if step_entry_hint.contains_key(&sid) {
                continue;
            }
            let (blocks, _) = st.step_blocks(sid)?;
            let mut by_key: HashMap<(&str, TensorClass), SegBlockEntry> = HashMap::new();
            for b in blocks {
                if let Some(s) = st.manifest.tensor_by_id(b.tensor_id) {
                    by_key.insert((s.name.as_str(), b.tensor_class), b);
                }
            }
            step_entry_hint.insert(sid, by_key);
        }

        let first_map = &step_entry_hint[&step_ids[0]];
        let mut target_schemas: Vec<TensorSchema> = Vec::new();
        for (&(_, tc), entry) in first_map {
            if tc != tensor_class {
                continue;
            }
            let schema = st
                .manifest
                .tensor_by_id(entry.tensor_id)
                .ok_or_else(|| ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id)))?;
            target_schemas.push(schema.clone());
        }
        target_schemas.sort_by(|a, b| a.name.cmp(&b.name));

        // Verify all steps contain matching tensor schemas.
        for &sid in &step_ids[1..] {
            let map = &step_entry_hint[&sid];
            for ts in &target_schemas {
                match map.get(&(ts.name.as_str(), tensor_class)) {
                    Some(entry) => {
                        let s = st.manifest.tensor_by_id(entry.tensor_id).ok_or_else(|| {
                            ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id))
                        })?;
                        if s.dtype != ts.dtype || s.shape != ts.shape {
                            return Err(ChronosError::SchemaMismatch(format!(
                                "step {sid} missing or mismatched tensor '{}' ({:?}, {:?})",
                                ts.name, ts.dtype, ts.shape
                            )));
                        }
                    }
                    None => {
                        return Err(ChronosError::SchemaMismatch(format!(
                            "step {sid} missing or mismatched tensor '{}' ({:?}, {:?})",
                            ts.name, ts.dtype, ts.shape
                        )));
                    }
                }
            }
        }

        // Build Safetensors JSON header.
        let mut header_json = String::from("{");
        let mut data_offset: u64 = 0;
        for (idx, ts) in target_schemas.iter().enumerate() {
            if idx > 0 {
                header_json.push(',');
            }
            let st_dt = safetensors_dtype_str(ts.dtype);
            let byte_len = ts.byte_len()? as u64;
            let end_off = data_offset + byte_len;
            header_json.push('"');
            for ch in ts.name.chars() {
                match ch {
                    '"' => header_json.push_str("\\\""),
                    '\\' => header_json.push_str("\\\\"),
                    c => header_json.push(c),
                }
            }
            header_json.push_str("\":{\"dtype\":\"");
            header_json.push_str(st_dt);
            header_json.push_str("\",\"shape\":[");
            for (di, dim) in ts.shape.iter().enumerate() {
                if di > 0 {
                    header_json.push(',');
                }
                header_json.push_str(&dim.to_string());
            }
            header_json.push_str(&format!("],\"data_offsets\":[{data_offset},{end_off}]}}"));
            data_offset = end_off;
        }
        header_json.push('}');
        let mut header_bytes = header_json.into_bytes();
        let pad = (8 - (header_bytes.len() % 8)) % 8;
        header_bytes.resize(header_bytes.len() + pad, b' ');

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            "{}.tmp",
            out_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("averaged.safetensors")
        );
        let tmp_path = out_path.with_file_name(tmp_name);

        const AVG_PAR_BATCH_CHUNKS: usize = 32;
        const AVG_FALLBACK_CHUNK_ELEMS: usize = 65_536;

        let write_result = (|| -> Result<u64> {
            let f = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, f);
            let hlen_u64 = header_bytes.len() as u64;
            writer.write_all(&hlen_u64.to_le_bytes())?;
            writer.write_all(&header_bytes)?;
            let mut total_written = 8u64 + hlen_u64;

            for ts in &target_schemas {
                let n_elems = ts.n_elems()?;
                if n_elems == 0 {
                    continue;
                }
                if ts.dtype.is_float() {
                    let plan = st.build_tensor_forest_plan(
                        &ts.name,
                        tensor_class,
                        step_ids,
                        Some(&step_entry_hint),
                    )?;
                    match plan {
                        TensorForestPlan::Empty { .. } => {}
                        chunked @ TensorForestPlan::Chunked { .. } => {
                            let TensorForestPlan::Chunked {
                                dtype,
                                ref chunk_elem_counts,
                                ref chunk_elem_starts,
                                n_targets,
                                dfs_matches_target_order,
                                ..
                            } = chunked
                            else {
                                unreachable!();
                            };
                            let n_chunks = chunk_elem_counts.len();
                            for batch_start in (0..n_chunks).step_by(AVG_PAR_BATCH_CHUNKS) {
                                let batch_end = (batch_start + AVG_PAR_BATCH_CHUNKS).min(n_chunks);
                                let process_chunk = |c_idx: usize| -> Result<Vec<u8>> {
                                    let chunk_len = chunk_elem_counts[c_idx] as usize;
                                    let c_start = chunk_elem_starts[c_idx];
                                    let mut acc = vec![0.0_f64; chunk_len];
                                    if dfs_matches_target_order {
                                        chunked.decode_chunk_forest(
                                            c_idx,
                                            decode_counter,
                                            |tb, raw_buf| {
                                                let t_idx = tb.target_idx();
                                                let w = raw_weights[t_idx];
                                                match tb {
                                                    TargetBinding::Direct { .. } => {
                                                        accumulate_direct_bytes_into_f64(
                                                            raw_buf,
                                                            dtype,
                                                            w,
                                                            is_uniform,
                                                            &mut acc,
                                                        );
                                                    }
                                                    TargetBinding::DerivedRne { parsed, .. } => {
                                                        accumulate_derived_master_into_f64(
                                                            raw_buf,
                                                            c_start,
                                                            parsed,
                                                            w,
                                                            is_uniform,
                                                            &mut acc,
                                                        );
                                                    }
                                                }
                                                Ok(())
                                            },
                                        )?;
                                    } else {
                                        let mut target_chunks: Vec<Option<Vec<u8>>> =
                                            vec![None; n_targets];
                                        chunked.decode_chunk_forest(
                                            c_idx,
                                            decode_counter,
                                            |tb, raw_buf| {
                                                let piece = match tb {
                                                    TargetBinding::Direct { .. } => raw_buf.to_vec(),
                                                    TargetBinding::DerivedRne { parsed, .. } => {
                                                        materialize_derived_chunk_bytes(
                                                            raw_buf, c_start, parsed,
                                                        )
                                                    }
                                                };
                                                target_chunks[tb.target_idx()] = Some(piece);
                                                Ok(())
                                            },
                                        )?;
                                        for (t_idx, piece_opt) in
                                            target_chunks.into_iter().enumerate()
                                        {
                                            let bytes = piece_opt.ok_or_else(|| {
                                                ChronosError::CorruptBlock(
                                                    "missing target piece in average_steps"
                                                        .to_string(),
                                                )
                                            })?;
                                            accumulate_direct_bytes_into_f64(
                                                &bytes,
                                                dtype,
                                                raw_weights[t_idx],
                                                is_uniform,
                                                &mut acc,
                                            );
                                        }
                                    }
                                    Ok(finalize_acc_to_dtype_bytes(&acc, dtype, weight_sum))
                                };

                                let out_chunks: Vec<Vec<u8>> = if batch_end - batch_start > 1 {
                                    (batch_start..batch_end)
                                        .into_par_iter()
                                        .map(process_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                } else {
                                    (batch_start..batch_end)
                                        .map(process_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                };
                                for out_bytes in out_chunks {
                                    writer.write_all(&out_bytes)?;
                                    total_written += out_bytes.len() as u64;
                                }
                            }
                        }
                        TensorForestPlan::Fallback { targets, .. } => {
                            let mut decoded_by_step: HashMap<u64, Vec<u8>> = HashMap::new();
                            for &(sid, tid, tc) in &targets {
                                if !decoded_by_step.contains_key(&sid) {
                                    decoded_by_step
                                        .insert(sid, st.decode_tensor_chain(sid, tid, tc)?);
                                }
                            }
                            let elem_size = ts.dtype.byte_size();
                            let total_elems_usize = usize::try_from(n_elems).map_err(|_| {
                                ChronosError::CorruptBlock("n_elems overflows usize".to_string())
                            })?;
                            let mut acc = Vec::new();
                            for elem_off in (0..total_elems_usize).step_by(AVG_FALLBACK_CHUNK_ELEMS)
                            {
                                let elem_end =
                                    (elem_off + AVG_FALLBACK_CHUNK_ELEMS).min(total_elems_usize);
                                let chunk_len = elem_end - elem_off;
                                acc.resize(chunk_len, 0.0);
                                acc.fill(0.0);
                                let b_start = elem_off * elem_size;
                                let b_end = elem_end * elem_size;
                                for (&sid, &w) in step_ids.iter().zip(raw_weights.iter()) {
                                    let bytes = &decoded_by_step[&sid][b_start..b_end];
                                    accumulate_direct_bytes_into_f64(
                                        bytes,
                                        ts.dtype,
                                        w,
                                        is_uniform,
                                        &mut acc,
                                    );
                                }
                                let out_bytes =
                                    finalize_acc_to_dtype_bytes(&acc, ts.dtype, weight_sum);
                                writer.write_all(&out_bytes)?;
                                total_written += out_bytes.len() as u64;
                            }
                        }
                    }
                } else {
                    let last_sid = *step_ids.last().unwrap();
                    let plan = st.build_tensor_forest_plan(
                        &ts.name,
                        tensor_class,
                        &[last_sid],
                        Some(&step_entry_hint),
                    )?;
                    match plan {
                        TensorForestPlan::Empty { .. } => {}
                        chunked @ TensorForestPlan::Chunked { .. } => {
                            let TensorForestPlan::Chunked {
                                ref chunk_elem_counts,
                                ref chunk_elem_starts,
                                ..
                            } = chunked
                            else {
                                unreachable!();
                            };
                            let n_chunks = chunk_elem_counts.len();
                            for batch_start in (0..n_chunks).step_by(AVG_PAR_BATCH_CHUNKS) {
                                let batch_end = (batch_start + AVG_PAR_BATCH_CHUNKS).min(n_chunks);
                                let decode_chunk = |c_idx: usize| -> Result<Vec<u8>> {
                                    let c_start = chunk_elem_starts[c_idx];
                                    let mut piece: Option<Vec<u8>> = None;
                                    chunked.decode_chunk_forest(
                                        c_idx,
                                        decode_counter,
                                        |tb, raw_buf| {
                                            piece = Some(match tb {
                                                TargetBinding::Direct { .. } => raw_buf.to_vec(),
                                                TargetBinding::DerivedRne { parsed, .. } => {
                                                    materialize_derived_chunk_bytes(
                                                        raw_buf, c_start, parsed,
                                                    )
                                                }
                                            });
                                            Ok(())
                                        },
                                    )?;
                                    piece.ok_or_else(|| {
                                        ChronosError::CorruptBlock(
                                            "missing non-float chunk in average_steps".to_string(),
                                        )
                                    })
                                };
                                let chunks: Vec<Vec<u8>> = if batch_end - batch_start > 1 {
                                    (batch_start..batch_end)
                                        .into_par_iter()
                                        .map(decode_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                } else {
                                    (batch_start..batch_end)
                                        .map(decode_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                };
                                for bytes in chunks {
                                    writer.write_all(&bytes)?;
                                    total_written += bytes.len() as u64;
                                }
                            }
                        }
                        TensorForestPlan::Fallback { targets, .. } => {
                            let (sid, tid, tc) = targets[0];
                            let bytes = st.decode_tensor_chain(sid, tid, tc)?;
                            writer.write_all(&bytes)?;
                            total_written += bytes.len() as u64;
                        }
                    }
                }
            }

            writer.flush()?;
            let inner = writer
                .into_inner()
                .map_err(|e| ChronosError::Io(e.into_error()))?;
            inner.sync_all()?;
            Ok(total_written)
        })();

        let output_bytes = match write_result {
            Ok(n) => {
                fs::rename(&tmp_path, out_path)?;
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        sync_dir(parent);
                    }
                }
                n
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };

        Ok(AverageReport {
            n_steps: step_ids.len(),
            n_tensors: target_schemas.len(),
            output_bytes,
        })
    }
}

fn safetensors_dtype_str(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::F16 => "F16",
        DType::F64 => "F64",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::I16 => "I16",
        DType::U16 => "U16",
        DType::I32 => "I32",
        DType::U32 => "U32",
        DType::I64 => "I64",
        DType::U64 => "U64",
        DType::Bool => "BOOL",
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
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<Arc<Vec<u8>>>>;
}

/// Helper adapter wrapping borrowed `&[TensorInput]` for batched ingestion.
struct SliceBatchProvider<'a> {
    tensors: &'a [TensorInput],
    metas: Vec<TensorBatchMeta>,
}

impl<'a> SliceBatchProvider<'a> {
    fn new(tensors: &'a [TensorInput]) -> Result<Self> {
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
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<Arc<Vec<u8>>>> {
        Ok(indices
            .iter()
            .map(|&idx| Arc::new(self.tensors[idx].data.clone()))
            .collect())
    }
}

/// Zero-copy adapter moving owned `Vec<TensorInput>` buffers out batch-by-batch.
struct OwnedBatchProvider {
    tensors: Vec<TensorInput>,
    metas: Vec<TensorBatchMeta>,
    retained: Vec<Option<Arc<Vec<u8>>>>,
    remaining_uses: Vec<u8>,
}

impl OwnedBatchProvider {
    fn new(tensors: Vec<TensorInput>, view_cfg: &ViewConfig, direct_threshold: u64) -> Result<Self> {
        let mut metas = Vec::with_capacity(tensors.len());
        let mut step_bytes = 0u64;
        let mut derived_pairs: std::collections::HashSet<(String, u64)> =
            std::collections::HashSet::new();
        for t in &tensors {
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
            if t.tensor_class == TensorClass::Derived {
                let n_elems: u64 = t.shape.iter().copied().product();
                derived_pairs.insert((t.name.clone(), n_elems));
            }
            step_bytes = step_bytes.saturating_add(expected_bytes as u64);
            metas.push(TensorBatchMeta {
                name: t.name.clone(),
                tensor_class: t.tensor_class,
                dtype: t.dtype,
                shape: t.shape.clone(),
                expected_bytes,
            });
        }
        let is_direct = step_bytes >= direct_threshold;
        let remaining_uses: Vec<u8> = metas
            .iter()
            .map(|m| {
                let n_elems: u64 = m.shape.iter().copied().product();
                let used_by_view = is_direct
                    && m.tensor_class == TensorClass::Master
                    && is_summary_eligible_dtype(m.dtype)
                    && view_cfg.tau_for(m.dtype).is_some();
                let used_by_derived = m.tensor_class == TensorClass::Master
                    && m.dtype == DType::F32
                    && derived_pairs.contains(&(m.name.clone(), n_elems));
                1u8 + u8::from(used_by_view) + u8::from(used_by_derived)
            })
            .collect();
        let n = metas.len();
        Ok(Self {
            tensors,
            metas,
            retained: vec![None; n],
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
    fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<Arc<Vec<u8>>>> {
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let rem = self.remaining_uses[idx];
            if rem > 1 {
                self.remaining_uses[idx] = rem - 1;
                if let Some(arc) = &self.retained[idx] {
                    out.push(Arc::clone(arc));
                } else {
                    let raw = std::mem::take(&mut self.tensors[idx].data);
                    let arc = Arc::new(raw);
                    self.retained[idx] = Some(Arc::clone(&arc));
                    out.push(arc);
                }
            } else {
                self.remaining_uses[idx] = 0;
                if let Some(arc) = self.retained[idx].take() {
                    out.push(arc);
                } else {
                    let raw = std::mem::take(&mut self.tensors[idx].data);
                    out.push(Arc::new(raw));
                }
            }
        }
        Ok(out)
    }
}

struct BatchEncodeJob<'a> {
    meta: &'a TensorBatchMeta,
    data: Arc<Vec<u8>>,
    tid: u32,
    n_elems: u64,
    derived_pair: Option<(Arc<Vec<u8>>, DerivedRule)>,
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

struct BatchEncodedOutput {
    exact: Option<ExactEncodedItem>,
    view: Option<(u64, u32, Vec<u8>, Arc<Vec<f32>>)>,
}

fn partition_index_batches(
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

fn partition_index_batches_with_target(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derived::rne_f32_to_bf16;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "chronosdb_series_v2_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    }

    #[test]
    fn byte_lru_cache_enforces_budget_and_evicts_oldest() {
        let mut cache = PriorityByteLruCache::new(20);
        assert!(cache.insert_with_priority(1u32, 0, 10, vec![1u8; 10]));
        assert!(cache.insert_with_priority(2u32, 0, 10, vec![2u8; 10]));
        assert_eq!(cache.used_bytes(), 20);

        // Touch key 1 so key 2 becomes LRU
        assert!(cache.get(&1).is_some());
        assert!(cache.insert_with_priority(3u32, 0, 10, vec![3u8; 10]));
        assert_eq!(cache.used_bytes(), 20);
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&2).is_none());
        assert!(cache.get(&3).is_some());

        // Lower-priority item (priority 1 = V) must NOT evict higher-priority (priority 0 = Master)
        assert!(!cache.insert_with_priority(5u32, 1, 10, vec![5u8; 10]));
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&3).is_some());

        // Oversized item is skipped without exceeding budget
        assert!(!cache.insert_with_priority(4u32, 0, 25, vec![4u8; 25]));
        assert!(cache.used_bytes() <= 20);
        assert!(cache.get(&4).is_none());
    }

    #[test]
    fn series_v2_wal_flush_reopen_append_view_and_summary_end_to_end() {
        let dir = temp_dir("e2e");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 4;
        cfg.view.block_elems = 64;
        cfg.view.view_keyframe = 3;

        {
            let store = SeriesStore::create(&dir, cfg.clone()).unwrap();
            for step in 0u64..6 {
                let w_vals: Vec<f32> = (0..128)
                    .map(|i| 1.5 + 0.05 * ((i as f32).sin()) + (step as f32) * 0.0002)
                    .collect();
                let m_vals: Vec<f32> = (0..128).map(|i| (i as f32) * 1e-4).collect();
                let v_vals: Vec<f32> = (0..128).map(|i| ((i + 1) as f32) * 1e-5).collect();
                let w_bytes = make_f32_bytes(&w_vals);
                let derived_bytes: Vec<u8> = w_vals
                    .iter()
                    .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
                    .collect();

                store
                    .ingest_step(
                        step,
                        &[
                            TensorInput {
                                name: "layer.weight".to_string(),
                                tensor_class: TensorClass::Master,
                                dtype: DType::F32,
                                shape: vec![128],
                                data: w_bytes,
                            },
                            TensorInput {
                                name: "layer.weight".to_string(),
                                tensor_class: TensorClass::Derived,
                                dtype: DType::BF16,
                                shape: vec![128],
                                data: derived_bytes,
                            },
                            TensorInput {
                                name: "layer.weight".to_string(),
                                tensor_class: TensorClass::M,
                                dtype: DType::F32,
                                shape: vec![128],
                                data: make_f32_bytes(&m_vals),
                            },
                            TensorInput {
                                name: "layer.weight".to_string(),
                                tensor_class: TensorClass::V,
                                dtype: DType::F32,
                                shape: vec![128],
                                data: make_f32_bytes(&v_vals),
                            },
                        ],
                        &[SmallRecord {
                            step_id: step,
                            name: "meta".to_string(),
                            data: format!("step={step}").into_bytes(),
                        }],
                    )
                    .unwrap();
            }
            // Steps 0..3 auto-flushed to s000000.seg; steps 4..5 remain in WAL
            assert_eq!(store.segment_ids(), vec![0]);
            assert_eq!(store.wal_step_ids(), vec![4, 5]);
        }

        // Drop and reopen from disk, then append step 100 (sparse!)
        let store = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(store.step_ids(), vec![0, 1, 2, 3, 4, 5]);

        let w100: Vec<f32> = (0..128)
            .map(|i| 1.5 + 0.05 * ((i as f32).sin()) + 6.0 * 0.0002)
            .collect();
        store
            .ingest_step(
                100,
                &[TensorInput {
                    name: "layer.weight".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![128],
                    data: make_f32_bytes(&w100),
                }],
                &[],
            )
            .unwrap();

        // Step 100 is first unit after reopen -> MUST be View keyframe, and under Option A streaming
        // SUB_KEYFRAME fallback, Summary upd_ref_step MUST equal keyframe step 0!
        let views_meta = store.inspect_views();
        let v100 = views_meta.iter().find(|v| v.0 == 100).unwrap();
        assert_eq!(v100.2, u64::MAX, "first view unit after reopen must be keyframe");

        let sums = store.read_summary(Some(&[5, 100]), None).unwrap();
        assert_eq!(sums[0].1[0].1.upd_ref_step, 4);
        assert_eq!(sums[1].1[0].1.upd_ref_step, 0);
        assert!(sums[1].1[0].1.upd_norm.is_finite());

        // Read back view & exact step
        let views = store.read_view(None, None).unwrap();
        assert_eq!(views.len(), 7);
        let step100 = store.read_step(100).unwrap();
        assert_eq!(step100.tensors[0].data, make_f32_bytes(&w100));

        let rep = store.verify().unwrap();
        assert_eq!(rep.n_steps, 7);
        assert_eq!(rep.verified_views, 7);
        assert_eq!(rep.verified_summaries, 7);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_with_schema_persists_across_reopen() {
        let dir = temp_dir("schema");
        let schema = vec![
            ("w".to_string(), TensorClass::Master, DType::F32, vec![4, 8]),
            ("b".to_string(), TensorClass::Buffer, DType::I64, vec![8]),
        ];
        let store = SeriesStore::create_with_schema(&dir, SeriesConfig::default(), &schema).unwrap();
        assert_eq!(store.manifest_snapshot().tensors.len(), 2);
        drop(store);

        let reopened = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(reopened.manifest_snapshot().tensors.len(), 2);
        assert_eq!(reopened.manifest_snapshot().tensors[0].name, "w");
        assert_eq!(reopened.manifest_snapshot().tensors[1].name, "b");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_recover_persists_prev_manifest_and_verify_catches_manifest_bitrot() {
        let dir = temp_dir("recover_manifest");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 2;
        {
            let store = SeriesStore::create(&dir, cfg).unwrap();
            for step in 0..4u64 {
                store
                    .ingest_step(
                        step,
                        &[TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![16],
                            data: make_f32_bytes(&vec![1.0 + step as f32 * 0.1; 16]),
                        }],
                        &[],
                    )
                    .unwrap();
            }
        }

        // Corrupt manifest.bin while leaving valid manifest.bin.prev (created during flush)
        let mf_path = dir.join("manifest.bin");
        let mut mf_bytes = fs::read(&mf_path).unwrap();
        mf_bytes[24] ^= 0x01;
        fs::write(&mf_path, &mf_bytes).unwrap();

        assert!(matches!(
            SeriesStore::open(&dir, None),
            Err(ChronosError::CrcMismatch { .. })
        ));

        // open_recover restores via .prev and atomically heals manifest.bin on disk
        let (recovered, rep) = SeriesStore::open_recover(&dir, None).unwrap();
        assert!(rep.used_prev_manifest);
        drop(recovered);

        // Subsequent strict open now succeeds without fallback
        let reopened = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(reopened.verify().unwrap().n_steps, 2);

        // Now corrupt manifest.bin while store is open -> verify() must catch on-disk corruption
        let mut bad = fs::read(&mf_path).unwrap();
        bad[24] ^= 0x01;
        fs::write(&mf_path, &bad).unwrap();
        assert!(matches!(
            reopened.verify().unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_float_or_mismatched_optimizer_and_shape_revert_emit_valid_summary_and_keyframes() {
        let dir = temp_dir("mixed_opt_shape_revert");
        let store = SeriesStore::create(&dir, SeriesConfig::default()).unwrap();

        // Step 0: Master F32 [16] + M I8 [16] + V F64 [16] (neither M nor V eligible for float32/bf16/f16 summary)
        store
            .ingest_step(
                0,
                &[
                    TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![16],
                        data: make_f32_bytes(&vec![1.0; 16]),
                    },
                    TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::M,
                        dtype: DType::I8,
                        shape: vec![16],
                        data: vec![7u8; 16],
                    },
                    TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::V,
                        dtype: DType::F64,
                        shape: vec![16],
                        data: vec![0u8; 16 * 8],
                    },
                ],
                &[],
            )
            .unwrap();
        let s0 = &store.read_summary(Some(&[0]), None).unwrap()[0].1[0].1;
        assert_eq!(s0.flags & crate::summary::SUMMARY_FLAG_HAS_M, 0);
        assert_eq!(s0.flags & crate::summary::SUMMARY_FLAG_HAS_V, 0);

        // Step 1: shape change [32] -> View keyframe (new tid)
        store
            .ingest_step(
                1,
                &[TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![32],
                    data: make_f32_bytes(&vec![2.0; 32]),
                }],
                &[],
            )
            .unwrap();

        // Step 2: revert back to shape [16] -> MUST emit View keyframe even though tid=0 existed at step 0
        store
            .ingest_step(
                2,
                &[TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![16],
                    data: make_f32_bytes(&vec![3.0; 16]),
                }],
                &[],
            )
            .unwrap();

        let views_meta = store.inspect_views();
        assert_eq!(views_meta.len(), 3);
        assert!(views_meta.iter().all(|v| v.2 == u64::MAX), "all 3 shape-evolving steps must be keyframes: {views_meta:?}");
        assert_eq!(store.read_view(Some(&[2]), None).unwrap()[0].1[0].shape, vec![16]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_to_segment_hybrid_wal_flush_and_contiguous_summary() {
        let dir = temp_dir("direct_seg");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 16;
        cfg.direct_segment_threshold_bytes = 2048; // trigger on step >= 2 KiB
        cfg.view.block_elems = 64;

        let make_tensors = |step: u64, n: usize| {
            let w: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 + step as f32 * 1e-4).collect();
            let m: Vec<f32> = (0..n).map(|i| (i as f32) * 1e-4).collect();
            let v: Vec<f32> = (0..n).map(|i| ((i + 1) as f32) * 1e-5).collect();
            vec![
                TensorInput {
                    name: "layer.weight".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&w),
                },
                TensorInput {
                    name: "layer.weight".to_string(),
                    tensor_class: TensorClass::M,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&m),
                },
                TensorInput {
                    name: "layer.weight".to_string(),
                    tensor_class: TensorClass::V,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&v),
                },
            ]
        };

        let t0 = make_tensors(0, 64); // 768 B < 2048 B -> goes to WAL
        let t1 = make_tensors(1, 256); // 3072 B >= 2048 B -> flushes WAL to seg 0, writes step 1 directly to seg 1!
        let t2 = make_tensors(2, 256); // 3072 B >= 2048 B -> writes step 2 directly to seg 2!
        {
            let store = SeriesStore::create(&dir, cfg).unwrap();
            store.ingest_step(0, &t0, &[]).unwrap();
            assert_eq!(store.wal_step_ids(), vec![0]);
            assert!(store.segment_ids().is_empty());

            store
                .ingest_step(
                    1,
                    &t1,
                    &[SmallRecord {
                        step_id: 1,
                        name: "meta".to_string(),
                        data: b"direct1".to_vec(),
                    }],
                )
                .unwrap();
            assert_eq!(store.segment_ids(), vec![0, 1]);
            assert!(store.wal_step_ids().is_empty());
            assert_eq!(store.storage_breakdown().unwrap().wal_bytes, 0);

            store.ingest_step(2, &t2, &[]).unwrap();
            assert_eq!(store.segment_ids(), vec![0, 1, 2]);
            assert_eq!(store.storage_breakdown().unwrap().wal_bytes, 0);
        }

        // Drop & reopen from disk
        let reopened = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(reopened.step_ids(), vec![0, 1, 2]);
        assert_eq!(reopened.read_step(0).unwrap().tensors, t0);
        let s1 = reopened.read_step(1).unwrap();
        assert_eq!(s1.tensors, t1);
        assert_eq!(s1.small_records.len(), 1);
        assert_eq!(reopened.read_step(2).unwrap().tensors, t2);
        let sums = reopened.read_summary(None, None).unwrap();
        assert_eq!(sums.len(), 3);
        assert_eq!(sums[2].1[0].1.upd_ref_step, 1);
        assert_ne!(sums[2].1[0].1.flags & crate::summary::SUMMARY_FLAG_HAS_M, 0);
        assert_ne!(sums[2].1[0].1.flags & crate::summary::SUMMARY_FLAG_HAS_V, 0);
        assert_eq!(reopened.verify().unwrap().n_steps, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_warnings_deduplicate_per_schema_epoch_and_priority_evicts_v_before_master() {
        let dir = temp_dir("warnings_dedup");
        let mut cfg = SeriesConfig::default();
        cfg.exact_cache_budget = CacheBudget::Bytes(48); // 48 bytes -> fits 1 Master (32B), spills V (32B)!
        cfg.view.dtype_mask = crate::view::VIEW_DTYPE_MASK_BF16;
        cfg.max_view_cache_bytes = 32; // undersized for 16 * 4 = 64B view!

        let store = SeriesStore::create(&dir, cfg).unwrap();
        for step in 0..3u64 {
            let w_bf16: Vec<u8> = (0..16u16)
                .flat_map(|i| (0x3f80u16 + i + step as u16).to_le_bytes())
                .collect();
            let v_bf16 = w_bf16.clone();
            store
                .ingest_step(
                    step,
                    &[
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::BF16,
                            shape: vec![16],
                            data: w_bf16,
                        },
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::V,
                            dtype: DType::BF16,
                            shape: vec![16],
                            data: v_bf16,
                        },
                    ],
                    &[],
                )
                .unwrap();
        }
        // Only 1 warning of each triggered kind for schema_epoch=2 (across 3 steps)
        let diags = store.diagnostics();
        let kinds: Vec<ConfigWarningKind> = diags.iter().map(|d| d.kind).collect();
        assert_eq!(
            kinds.iter().filter(|&&k| k == ConfigWarningKind::CacheUndersizedForModel).count(),
            1
        );
        assert_eq!(
            kinds.iter().filter(|&&k| k == ConfigWarningKind::ViewEnabledForLowPrecision).count(),
            1
        );
        assert_eq!(
            kinds.iter().filter(|&&k| k == ConfigWarningKind::ViewCacheUndersized).count(),
            1
        );
        assert_eq!(store.drain_pending_warnings().len(), diags.len());
        assert!(store.drain_pending_warnings().is_empty());

        // Master stayed in cache (SUB_PREV) while spilled V used SUB_KEYFRAME!
        let blocks = store.inspect_blocks();
        let m_step1 = blocks.iter().find(|b| b.0 == 1 && b.2 == TensorClass::Master).unwrap();
        let v_step1 = blocks.iter().find(|b| b.0 == 1 && b.2 == TensorClass::V).unwrap();
        assert_eq!(m_step1.3, PredMode::SubPrev);
        assert_eq!(v_step1.3, PredMode::SubKeyframe);
        assert_eq!(v_step1.4, 1);

        // Shape evolution changes schema_epoch -> warnings re-fire once for new epoch
        let w_big: Vec<u8> = vec![0u8; 32 * 2];
        store
            .ingest_step(
                3,
                &[TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::BF16,
                    shape: vec![32],
                    data: w_big,
                }],
                &[],
            )
            .unwrap();
        assert!(!store.drain_pending_warnings().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_chain_depth_8_owned_ingest_and_parallel_multi_step_read_weights() {
        let cfg = SeriesConfig::default();
        assert_eq!(cfg.max_chain_depth, DEFAULT_MAX_CHAIN_DEPTH);
        assert_eq!(DEFAULT_MAX_CHAIN_DEPTH, 8);

        let dir = temp_dir("owned_par");
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let mut expected_steps = Vec::new();
        for step in 0u64..12 {
            let w_bytes: Vec<u8> = (0..256)
                .flat_map(|i| {
                    let v = 1.5f32 + 0.01 * (i as f32).sin() + (step as f32) * 0.0001;
                    v.to_bits().to_le_bytes()
                })
                .collect();
            let v_bytes: Vec<u8> = (0..256)
                .flat_map(|i| {
                    let v = 1e-4f32 * ((i + 1) as f32) + (step as f32) * 1e-7;
                    v.to_bits().to_le_bytes()
                })
                .collect();
            let tensors = vec![
                TensorInput {
                    name: "proj.weight".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![16, 16],
                    data: w_bytes,
                },
                TensorInput {
                    name: "proj.weight".to_string(),
                    tensor_class: TensorClass::V,
                    dtype: DType::F32,
                    shape: vec![16, 16],
                    data: v_bytes,
                },
            ];
            expected_steps.push(tensors.clone());
            store.ingest_step_owned(step, tensors, vec![]).unwrap();
        }

        // Depth cap defaults to 8 (resets at step 9)
        let blocks = store.inspect_blocks();
        let max_depth = blocks.iter().map(|b| b.4).max().unwrap();
        assert!(max_depth <= DEFAULT_MAX_CHAIN_DEPTH);

        // Single step parallel read_step & multi-step parallel read_weights
        for step in [0u64, 8, 11] {
            let s = store.read_step(step).unwrap();
            assert_eq!(s.tensors, expected_steps[step as usize]);
        }
        let weights_only = store.read_weights(&[2, 5, 8, 11]).unwrap();
        assert_eq!(weights_only.len(), 4);
        for (idx, &(sid, ref items)) in weights_only.iter().enumerate() {
            let target_step = [2u64, 5, 8, 11][idx];
            assert_eq!(sid, target_step);
            assert_eq!(items.len(), 1);
            assert_eq!(items[0], expected_steps[target_step as usize][0]);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_ingest_owned_snapshot_backpressure_reopen_and_error_propagation() {
        let dir = temp_dir("async_ingest");
        let expected0 = vec![
            TensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![128],
                data: (0..128)
                    .flat_map(|i| (1.0f32 + i as f32 * 1e-3).to_bits().to_le_bytes())
                    .collect(),
            },
        ];
        let expected1 = vec![
            TensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![128],
                data: (0..128)
                    .flat_map(|i| (1.001f32 + i as f32 * 1e-3).to_bits().to_le_bytes())
                    .collect(),
            },
        ];

        {
            let store = SeriesStore::create(&dir, SeriesConfig::default()).unwrap();
            store.ingest_step_async(0, expected0.clone(), vec![]).unwrap();
            store.ingest_step_async(1, expected1.clone(), vec![]).unwrap();
            // Submitting duplicate step_id=1 must surface error on wait_async()
            store.ingest_step_async(1, expected1.clone(), vec![]).unwrap();
            let err = store.wait_async().unwrap_err();
            assert!(matches!(err, ChronosError::InvalidState(_)));
            // Wait cleared error; clean flush & drop join
            store.wait_async().unwrap();
            store.flush().unwrap();
        }

        let reopened = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(reopened.step_ids(), vec![0, 1]);
        assert_eq!(reopened.read_step(0).unwrap().tensors, expected0);
        assert_eq!(reopened.read_step(1).unwrap().tensors, expected1);
        assert_eq!(reopened.verify().unwrap().n_steps, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn m_max_chain_depth_validation_and_auto_hybrid_spill_warning() {
        let dir = temp_dir("m_depth_auto");
        let mut bad_cfg = SeriesConfig::default();
        bad_cfg.m_max_chain_depth = MAX_CHAIN_DEPTH + 1;
        assert!(matches!(
            SeriesStore::create(&dir, bad_cfg).err().unwrap(),
            ChronosError::InvalidState(_)
        ));

        let store = SeriesStore::create(&dir, SeriesConfig::default()).unwrap();
        assert!(matches!(
            store
                .configure_runtime_v2(None, None, None, None, None, None, Some(MAX_CHAIN_DEPTH + 1), None)
                .unwrap_err(),
            ChronosError::InvalidState(_)
        ));

        // Deterministic AutoCacheHybridSpill + deduplication check without multi-GiB test allocation
        {
            let mut ws = store.write_state.lock().unwrap();
            ws.resolved_exact_budget_mode = CacheBudget::Auto;
            ws.resolved_exact_cache_bytes = 64;
            ws.evaluate_step_warnings(1, 128, 0, false);
            ws.evaluate_step_warnings(1, 128, 0, false);
        }
        let diags = store.diagnostics();
        let spill_cnt = diags
            .iter()
            .filter(|d| d.kind == ConfigWarningKind::AutoCacheHybridSpill)
            .count();
        assert_eq!(spill_cnt, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tensor_slice_multichunk_wal_and_oob_errors() {
        let dir = temp_dir("v22_slice");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 2;
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 70_000usize; // crosses DEFAULT_CHUNK_ELEMS (65_536)
        let mk_f32_bytes = |offset: f32| -> Vec<u8> {
            (0..n_elems)
                .flat_map(|i| (offset + i as f32 * 0.25).to_bits().to_le_bytes())
                .collect()
        };
        let b0 = mk_f32_bytes(0.0);
        let b1 = mk_f32_bytes(1.0);
        let b2 = mk_f32_bytes(2.0); // stays in WAL

        for (sid, bytes) in [(0u64, &b0), (1u64, &b1), (2u64, &b2)] {
            store
                .ingest_step_owned(
                    sid,
                    vec![TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        data: bytes.clone(),
                    }],
                    vec![],
                )
                .unwrap();
        }
        assert_eq!(store.segment_ids(), vec![0]);
        assert_eq!(store.wal_step_ids(), vec![2]);

        let (dt, shape, seg_slice) = store
            .read_tensor_slice(1, "w", TensorClass::Master, 65_500, 65_600)
            .unwrap();
        assert_eq!(dt, DType::F32);
        assert_eq!(shape, vec![n_elems as u64]);
        assert_eq!(seg_slice, b1[65_500 * 4..65_600 * 4]);

        let (_, _, wal_slice) = store
            .read_tensor_slice(2, "w", TensorClass::Master, 10, 42)
            .unwrap();
        assert_eq!(wal_slice, b2[10 * 4..42 * 4]);

        assert!(matches!(
            store.read_tensor_slice(0, "w", TensorClass::Master, 10, 5),
            Err(ChronosError::InvalidState(_))
        ));
        assert!(matches!(
            store.read_tensor_slice(0, "w", TensorClass::Master, 0, n_elems as u64 + 1),
            Err(ChronosError::InvalidState(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_steps_rebases_wal_and_rejects_invalid_inputs() {
        let dir = temp_dir("v22_prune");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 2;
        cfg.max_chain_depth = 8;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let mk = |sid: u64| -> Vec<u8> {
            (0..256)
                .flat_map(|i| (1.0f32 + sid as f32 * 0.01 + i as f32 * 1e-4).to_bits().to_le_bytes())
                .collect()
        };
        for sid in 0u64..5 {
            store
                .ingest_step_owned(
                    sid,
                    vec![TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![256],
                        data: mk(sid),
                    }],
                    vec![],
                )
                .unwrap();
        }
        assert!(matches!(store.prune_steps(&[]), Err(ChronosError::InvalidState(_))));
        assert!(matches!(
            store.prune_steps(&[0, 99]),
            Err(ChronosError::InvalidState(_))
        ));

        let rep = store.prune_steps(&[0, 4]).unwrap();
        assert_eq!(rep.kept_steps, 2);
        assert_eq!(rep.removed_steps, 3);
        assert_eq!(store.step_ids(), vec![0, 4]);
        assert_eq!(store.read_step(4).unwrap().tensors[0].data, mk(4));
        assert_eq!(store.verify().unwrap().n_steps, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn average_steps_uniform_weighted_multichunk_dtypes_and_errors() {
        let dir = temp_dir("v22_avg");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 2;
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 270_000usize; // > AVG_CHUNK_ELEMS (262_144)
        for sid in 0u64..3 {
            let f16_bytes: Vec<u8> = (0..n_elems)
                .flat_map(|i| {
                    let v = ((i % 17) as f32 - 8.0) * 0.1 + sid as f32 * 0.5;
                    crate::derived::rne_f32_to_fp16(v.to_bits()).to_le_bytes()
                })
                .collect();
            let f64_bytes: Vec<u8> = (0..16)
                .flat_map(|i| ((i as f64) + sid as f64 * 2.0).to_bits().to_le_bytes())
                .collect();
            let i32_bytes: Vec<u8> = (0..4)
                .flat_map(|i| ((i + sid as i32 * 10) as i32).to_le_bytes())
                .collect();
            store
                .ingest_step_owned(
                    sid,
                    vec![
                        TensorInput {
                            name: "t_f16".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::F16,
                            shape: vec![n_elems as u64],
                            data: f16_bytes,
                        },
                        TensorInput {
                            name: "t_f64".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::F64,
                            shape: vec![16],
                            data: f64_bytes,
                        },
                        TensorInput {
                            name: "t_i32".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::I32,
                            shape: vec![4],
                            data: i32_bytes,
                        },
                    ],
                    vec![],
                )
                .unwrap();
        }

        let out_uniform = dir.join("uniform.safetensors");
        let rep_u = store
            .average_steps_to_safetensors(&[0, 1, 2], None, TensorClass::Derived, &out_uniform)
            .unwrap();
        assert_eq!(rep_u.n_steps, 3);
        assert_eq!(rep_u.n_tensors, 3);
        assert!(rep_u.output_bytes > 0 && out_uniform.exists());

        let out_weighted = dir.join("weighted.safetensors");
        let rep_w = store
            .average_steps_to_safetensors(
                &[0, 1, 2],
                Some(&[0.2, 0.3, 0.5]),
                TensorClass::Derived,
                &out_weighted,
            )
            .unwrap();
        assert_eq!(rep_w.n_steps, 3);
        assert_eq!(rep_w.n_tensors, 3);

        // Verify error guards
        let err_out = dir.join("err.safetensors");
        assert!(matches!(
            store.average_steps_to_safetensors(&[], None, TensorClass::Derived, &err_out),
            Err(ChronosError::InvalidState(_))
        ));
        assert!(matches!(
            store.average_steps_to_safetensors(&[0, 1], Some(&[1.0]), TensorClass::Derived, &err_out),
            Err(ChronosError::InvalidState(_))
        ));
        assert!(matches!(
            store.average_steps_to_safetensors(&[0, 1], Some(&[0.0, 0.0]), TensorClass::Derived, &err_out),
            Err(ChronosError::InvalidState(_))
        ));
        assert!(matches!(
            store.average_steps_to_safetensors(&[0, 1], Some(&[1.0, f64::NAN]), TensorClass::Derived, &err_out),
            Err(ChronosError::InvalidState(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    fn parse_safetensors_single_tensor(path: &Path, name: &str) -> Vec<u8> {
        let bytes = fs::read(path).unwrap();
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let hdr = std::str::from_utf8(&bytes[8..8 + hlen]).unwrap();
        let key = format!("\"{name}\":");
        let start_k = hdr.find(&key).unwrap();
        let off_key = "\"data_offsets\":[";
        let start_off = hdr[start_k..].find(off_key).unwrap() + start_k + off_key.len();
        let end_off = hdr[start_off..].find(']').unwrap() + start_off;
        let parts: Vec<&str> = hdr[start_off..end_off].split(',').collect();
        let s: usize = parts[0].trim().parse().unwrap();
        let e: usize = parts[1].trim().parse().unwrap();
        bytes[8 + hlen + s..8 + hlen + e].to_vec()
    }

    #[test]
    fn forest_average_sub_prev_chain_depth8_single_decode_per_block() {
        let dir = temp_dir("forest_sub_prev_d8");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 16;
        cfg.max_chain_depth = 8;
        cfg.min_delta_savings_pct = 0;
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 150_000usize; // 3 chunks (65_536 + 65_536 + 18_928)
        let mut step_derived: Vec<Vec<u8>> = Vec::new();
        for sid in 0u64..10 {
            let mut m_bytes = Vec::with_capacity(n_elems * 4);
            let mut d_bytes = Vec::with_capacity(n_elems * 2);
            for i in 0..n_elems {
                let v = (((i % 512) as f32) - 256.0) * 1e-3 + (sid as f32) * 1e-4;
                m_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                let mut db = crate::derived::rne_f32_to_bf16(v.to_bits());
                if i == 5 || i == 65_536 || i == 149_990 {
                    db ^= 0x0001; // exceptions spanning all 3 chunks
                }
                d_bytes.extend_from_slice(&db.to_le_bytes());
            }
            step_derived.push(d_bytes.clone());
            store
                .ingest_step_owned(
                    sid,
                    vec![
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![n_elems as u64],
                            data: m_bytes,
                        },
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::BF16,
                            shape: vec![n_elems as u64],
                            data: d_bytes,
                        },
                    ],
                    vec![],
                )
                .unwrap();
        }
        store.flush().unwrap();

        let target_steps = [1u64, 2, 3, 4, 5, 6, 7, 8];
        let out_st = dir.join("avg_d8.safetensors");
        let counter = AtomicUsize::new(0);
        store
            .average_steps_to_safetensors_impl(
                &target_steps,
                None,
                TensorClass::Derived,
                &out_st,
                Some(&counter),
            )
            .unwrap();

        // Steps 0..=8 form a single chain of 9 unique Master nodes across 3 chunks => exactly 27 decodes!
        assert_eq!(counter.load(Ordering::Relaxed), 9 * 3);

        let got = parse_safetensors_single_tensor(&out_st, "w");
        let mut expected = Vec::with_capacity(n_elems * 2);
        for i in 0..n_elems {
            let mut sum = 0.0_f64;
            for &sid in &target_steps {
                let b = u16::from_le_bytes([
                    step_derived[sid as usize][i * 2],
                    step_derived[sid as usize][i * 2 + 1],
                ]);
                sum += bf16_to_f32(b) as f64;
            }
            let avg = sum / target_steps.len() as f64;
            expected.extend_from_slice(&rne_f64_to_bf16(avg.to_bits()).to_le_bytes());
        }
        assert_eq!(got, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forest_average_sub_keyframe_star_and_duplicate_unsorted_steps() {
        let dir = temp_dir("forest_kf_star");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 16;
        cfg.max_chain_depth = 8;
        cfg.min_delta_savings_pct = 0;
        cfg.exact_cache_budget = CacheBudget::Bytes(0); // forces streaming SUB_KEYFRAME star onto step 0
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 140_000usize; // 3 chunks
        let mut step_bytes: Vec<Vec<u8>> = Vec::new();
        for sid in 0u64..7 {
            let mut m_bytes = Vec::with_capacity(n_elems * 4);
            for i in 0..n_elems {
                let v = (((i % 256) as f32) - 128.0) * 1e-3 + (sid as f32) * 2e-4;
                m_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            step_bytes.push(m_bytes.clone());
            store
                .ingest_step_owned(
                    sid,
                    vec![TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        data: m_bytes,
                    }],
                    vec![],
                )
                .unwrap();
        }
        store.flush().unwrap();

        let target_steps = [5u64, 2, 5, 3, 0, 2];
        let weights = [0.15_f64, 0.25, 0.1, 0.2, 0.1, 0.2];
        let out_st = dir.join("avg_star.safetensors");
        let counter = AtomicUsize::new(0);
        store
            .average_steps_to_safetensors_impl(
                &target_steps,
                Some(&weights),
                TensorClass::Master,
                &out_st,
                Some(&counter),
            )
            .unwrap();

        // Unique nodes needed: {0, 2, 3, 5} = 4 nodes across 3 chunks => 12 decodes despite 6 targets!
        assert_eq!(counter.load(Ordering::Relaxed), 4 * 3);

        let got = parse_safetensors_single_tensor(&out_st, "w");
        let w_sum: f64 = weights.iter().sum();
        let mut expected = Vec::with_capacity(n_elems * 4);
        for i in 0..n_elems {
            let mut sum = 0.0_f64;
            for (&sid, &w) in target_steps.iter().zip(weights.iter()) {
                let v = f32::from_le_bytes(
                    step_bytes[sid as usize][i * 4..i * 4 + 4].try_into().unwrap(),
                ) as f64;
                sum += w * v;
            }
            let avg = (sum / w_sum) as f32;
            expected.extend_from_slice(&avg.to_bits().to_le_bytes());
        }
        assert_eq!(got, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forest_average_mixed_wal_segment_and_derived_rne_standalone() {
        let dir = temp_dir("forest_mixed_wal_derived");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 2; // steps 0,1 flush to segment 0; step 2 stays in WAL
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 70_000usize; // 2 chunks
        let mut step_derived: Vec<Vec<u8>> = Vec::new();
        for sid in 0u64..3 {
            let mut m_bytes = Vec::with_capacity(n_elems * 4);
            let mut d_bytes = Vec::with_capacity(n_elems * 2);
            for i in 0..n_elems {
                let v = (((i % 128) as f32) - 64.0) * 1e-3 + (sid as f32) * 1e-3;
                m_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                d_bytes.extend_from_slice(&crate::derived::rne_f32_to_bf16(v.to_bits()).to_le_bytes());
            }
            step_derived.push(d_bytes.clone());
            // Step 0 & 2 include Master + Derived (DERIVED_RNE); Step 1 is standalone Derived (no Master)
            let mut inputs = Vec::new();
            if sid != 1 {
                inputs.push(TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n_elems as u64],
                    data: m_bytes,
                });
            }
            inputs.push(TensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![n_elems as u64],
                data: d_bytes,
            });
            store.ingest_step_owned(sid, inputs, vec![]).unwrap();
        }
        assert_eq!(store.segment_ids(), vec![0]);
        assert_eq!(store.wal_step_ids(), vec![2]);

        let out_st = dir.join("avg_mixed.safetensors");
        store
            .average_steps_to_safetensors(&[0, 1, 2], None, TensorClass::Derived, &out_st)
            .unwrap();
        let got = parse_safetensors_single_tensor(&out_st, "w");
        let mut expected = Vec::with_capacity(n_elems * 2);
        for i in 0..n_elems {
            let mut sum = 0.0_f64;
            for sid in 0..3 {
                let b = u16::from_le_bytes([step_derived[sid][i * 2], step_derived[sid][i * 2 + 1]]);
                sum += bf16_to_f32(b) as f64;
            }
            let avg = sum / 3.0;
            expected.extend_from_slice(&rne_f64_to_bf16(avg.to_bits()).to_le_bytes());
        }
        assert_eq!(got, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tensor_trajectory_shared_forest_matches_read_step() {
        let dir = temp_dir("forest_traj");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 4;
        cfg.max_chain_depth = 8;
        cfg.min_delta_savings_pct = 0;
        cfg.view.enabled = false;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 80_000usize; // 2 chunks
        for sid in 0u64..6 {
            let mut m_bytes = Vec::with_capacity(n_elems * 4);
            let mut d_bytes = Vec::with_capacity(n_elems * 2);
            for i in 0..n_elems {
                let v = (((i % 300) as f32) - 150.0) * 1e-3 + (sid as f32) * 1e-4;
                m_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                let mut db = crate::derived::rne_f32_to_bf16(v.to_bits());
                if i == 70_000 {
                    db ^= 0x0001;
                }
                d_bytes.extend_from_slice(&db.to_le_bytes());
            }
            store
                .ingest_step_owned(
                    sid,
                    vec![
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![n_elems as u64],
                            data: m_bytes,
                        },
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::BF16,
                            shape: vec![n_elems as u64],
                            data: d_bytes,
                        },
                    ],
                    vec![],
                )
                .unwrap();
        }
        // Steps 0..4 in segment 0; steps 4..6 in WAL
        let query_steps = [5u64, 1, 3, 5, 0, 4];
        let traj_m = store
            .read_tensor_trajectory("w", TensorClass::Master, Some(&query_steps))
            .unwrap();
        let traj_d = store
            .read_tensor_trajectory("w", TensorClass::Derived, Some(&query_steps))
            .unwrap();
        assert_eq!(traj_m.len(), query_steps.len());
        assert_eq!(traj_d.len(), query_steps.len());

        for (idx, &sid) in query_steps.iter().enumerate() {
            let step = store.read_step(sid).unwrap();
            let expected_m = step
                .tensors
                .iter()
                .find(|t| t.name == "w" && t.tensor_class == TensorClass::Master)
                .unwrap();
            let expected_d = step
                .tensors
                .iter()
                .find(|t| t.name == "w" && t.tensor_class == TensorClass::Derived)
                .unwrap();
            assert_eq!(traj_m[idx].0, sid);
            assert_eq!(traj_m[idx].3, expected_m.data);
            assert_eq!(traj_d[idx].0, sid);
            assert_eq!(traj_d[idx].3, expected_d.data);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partition_batches_pairs_master_and_derived_indivisibly() {
        let metas = vec![
            TensorBatchMeta {
                name: "layer1".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![16],
                expected_bytes: 64,
            },
            TensorBatchMeta {
                name: "layer0".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![16],
                expected_bytes: 64,
            },
            TensorBatchMeta {
                name: "layer2".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![16],
                expected_bytes: 64,
            },
            TensorBatchMeta {
                name: "layer1".to_string(),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![16],
                expected_bytes: 32,
            },
            TensorBatchMeta {
                name: "layer0".to_string(),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![16],
                expected_bytes: 32,
            },
            TensorBatchMeta {
                name: "layer2".to_string(),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![16],
                expected_bytes: 32,
            },
        ];
        let mut master_by_name = HashMap::new();
        master_by_name.insert("layer1", (0, 0));
        master_by_name.insert("layer0", (1, 1));
        master_by_name.insert("layer2", (2, 2));

        let indices: Vec<usize> = (0..metas.len()).collect();
        let batches = partition_index_batches_with_target(&indices, &metas, &master_by_name, true, 100);
        // Deterministic sort puts layer0 -> layer1 -> layer2, each (Master, Derived) = 96B <= 100B
        assert_eq!(batches, vec![vec![1, 4], vec![0, 3], vec![2, 5]]);
    }

    #[test]
    fn ingest_master_plus_derived_extracts_each_master_once() {
        struct CountingProvider {
            metas: Vec<TensorBatchMeta>,
            payloads: Vec<Arc<Vec<u8>>>,
            extract_counts: Vec<usize>,
        }
        impl BatchTensorProvider for CountingProvider {
            fn len(&self) -> usize {
                self.metas.len()
            }
            fn meta(&self, idx: usize) -> &TensorBatchMeta {
                &self.metas[idx]
            }
            fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<Arc<Vec<u8>>>> {
                let mut out = Vec::with_capacity(indices.len());
                for &idx in indices {
                    self.extract_counts[idx] += 1;
                    out.push(Arc::clone(&self.payloads[idx]));
                }
                Ok(out)
            }
        }

        // 28 tensors * (4 MiB Master F32 + 2 MiB Derived BF16) = 168 MiB > INGEST_BATCH_TARGET_BYTES (96 MiB)
        let n_tensors = 28usize;
        let n_elems = 1024 * 1024usize;
        let mut master_payloads = Vec::with_capacity(n_tensors);
        let mut derived_payloads = Vec::with_capacity(n_tensors);
        for t in 0..n_tensors {
            let val = 0.25f32 + (t as f32) * 0.01;
            let mb: Vec<u8> = std::iter::repeat_n(val.to_bits().to_le_bytes(), n_elems)
                .flatten()
                .collect();
            let db: Vec<u8> = std::iter::repeat_n(rne_f32_to_bf16(val.to_bits()).to_le_bytes(), n_elems)
                .flatten()
                .collect();
            master_payloads.push(Arc::new(mb));
            derived_payloads.push(Arc::new(db));
        }

        // Worst-case input order: all Masters first, then all Deriveds
        let mut metas = Vec::with_capacity(n_tensors * 2);
        let mut payloads = Vec::with_capacity(n_tensors * 2);
        for t in 0..n_tensors {
            metas.push(TensorBatchMeta {
                name: format!("layer.{t:02}.weight"),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![n_elems as u64],
                expected_bytes: n_elems * 4,
            });
            payloads.push(Arc::clone(&master_payloads[t]));
        }
        for t in 0..n_tensors {
            metas.push(TensorBatchMeta {
                name: format!("layer.{t:02}.weight"),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![n_elems as u64],
                expected_bytes: n_elems * 2,
            });
            payloads.push(Arc::clone(&derived_payloads[t]));
        }

        for (label, direct_threshold) in [("wal", u64::MAX), ("direct", 0u64)] {
            let dir = temp_dir(&format!("pair_{label}"));
            let mut cfg = SeriesConfig::default();
            cfg.view.enabled = false;
            cfg.exact_zstd_level = 1;
            cfg.direct_segment_threshold_bytes = direct_threshold;
            let store = SeriesStore::create(&dir, cfg).unwrap();

            let mut provider = CountingProvider {
                metas: metas.clone(),
                payloads: payloads.clone(),
                extract_counts: vec![0; metas.len()],
            };
            store.ingest_step_streaming(0, &mut provider, &[]).unwrap();

            for idx in 0..metas.len() {
                assert_eq!(
                    provider.extract_counts[idx], 1,
                    "mode={label} tensor idx {idx} ({:?} {}) extracted {} times != 1",
                    metas[idx].tensor_class, metas[idx].name, provider.extract_counts[idx]
                );
            }

            let step0 = store.read_step(0).unwrap();
            assert_eq!(step0.tensors.len(), n_tensors * 2);
            for t in 0..n_tensors {
                let name = format!("layer.{t:02}.weight");
                let m = step0
                    .tensors
                    .iter()
                    .find(|x| x.name == name && x.tensor_class == TensorClass::Master)
                    .unwrap();
                let d = step0
                    .tensors
                    .iter()
                    .find(|x| x.name == name && x.tensor_class == TensorClass::Derived)
                    .unwrap();
                assert_eq!(m.data, *master_payloads[t]);
                assert_eq!(d.data, *derived_payloads[t]);
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn exact_prev_cache_scan_resistant_sequential_scan_100pct_pinned_hit_rate() {
        let dir = temp_dir("scan_resistant");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 16;
        cfg.max_chain_depth = 8;
        cfg.min_delta_savings_pct = 0;
        cfg.view.enabled = false;
        // Budget = 1024B; 8 Masters * 256B = 2048B = 2 * max_bytes -> pins 4, spills 4
        cfg.exact_cache_budget = CacheBudget::Bytes(1024);
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let n_elems = 64usize; // 256B F32
        let mut step_payloads: Vec<Vec<Vec<u8>>> = Vec::new();
        for step in 0u64..5 {
            let mut inputs = Vec::new();
            let mut per_step = Vec::new();
            for t in 0..8usize {
                let data: Vec<u8> = (0..n_elems)
                    .flat_map(|i| (((i + t * 10) as f32) * 1e-3 + (step as f32) * 1e-4).to_bits().to_le_bytes())
                    .collect();
                per_step.push(data.clone());
                inputs.push(TensorInput {
                    name: format!("w{t}"),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n_elems as u64],
                    data,
                });
            }
            step_payloads.push(per_step);
            store.ingest_step_owned(step, inputs, vec![]).unwrap();
        }
        store.flush().unwrap();

        let blocks = store.inspect_blocks();
        for step in 1u64..=4 {
            // Pinned first 4 tensors (tids 0..4) achieve 100% SUB_PREV hit rate!
            for tid in 0u32..4 {
                let b = blocks
                    .iter()
                    .find(|x| x.0 == step && x.1 == tid && x.2 == TensorClass::Master)
                    .unwrap();
                assert_eq!(b.3, PredMode::SubPrev, "pinned tid={tid} step={step}");
                assert_eq!(b.4, step as u8);
            }
            // Spilled 4 tensors (tids 4..8) stay on SUB_KEYFRAME (depth=1) without thrashing pinned entries
            for tid in 4u32..8 {
                let b = blocks
                    .iter()
                    .find(|x| x.0 == step && x.1 == tid && x.2 == TensorClass::Master)
                    .unwrap();
                assert_eq!(b.3, PredMode::SubKeyframe, "spilled tid={tid} step={step}");
                assert_eq!(b.4, 1);
            }
        }
        for step in 0u64..5 {
            let rd = store.read_step(step).unwrap();
            for t in 0..8usize {
                let name = format!("w{t}");
                let got = rd.tensors.iter().find(|x| x.name == name).unwrap();
                assert_eq!(got.data, step_payloads[step as usize][t]);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_prev_cache_sweeps_stale_names_and_enforces_priority() {
        let mut cache = PriorityByteLruCache::new_scan_resistant(20);
        // Pin two Master (priority 0) items filling 20/20 bytes
        assert!(cache.insert_with_priority(1u32, 0, 10, vec![1u8; 10]));
        assert!(cache.insert_with_priority(2u32, 0, 10, vec![2u8; 10]));
        // Third Master must NOT evict pinned Master (scan-resistant)
        assert!(!cache.insert_with_priority(3u32, 0, 10, vec![3u8; 10]));
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&2).is_some());
        assert_eq!(cache.used_bytes(), 20);

        // Lower priority V (1) does not evict Master (0), but Master (0) DOES evict V (1)
        cache.clear();
        assert!(cache.insert_with_priority(10u32, 0, 10, vec![10u8; 10]));
        assert!(cache.insert_with_priority(11u32, 1, 10, vec![11u8; 10]));
        assert!(!cache.insert_with_priority(12u32, 1, 10, vec![12u8; 10])); // V cannot evict Master or pinned V
        assert!(cache.insert_with_priority(13u32, 0, 10, vec![13u8; 10])); // Master evicts V (11)
        assert!(cache.get(&10).is_some());
        assert!(cache.get(&11).is_none());
        assert!(cache.get(&13).is_some());
        assert!(cache.used_bytes() <= 20);

        // retain_keys sweeps unseen keys
        let keep: HashSet<u32> = [13u32].into_iter().collect();
        cache.retain_keys(&keep);
        assert_eq!(cache.used_bytes(), 10);
        assert!(cache.get(&10).is_none());
        assert!(cache.insert_with_priority(14u32, 0, 10, vec![14u8; 10]));

        // End-to-end LoRA adapter swap: step 0 fills cache with lora_a_*, step 1 swaps to lora_b_*,
        // stale sweep evicts lora_a_* so lora_b_* gets admitted and hits SUB_PREV at step 2!
        let dir = temp_dir("lora_sweep");
        let mut cfg = SeriesConfig::default();
        cfg.segment_steps = 8;
        cfg.min_delta_savings_pct = 0;
        cfg.view.enabled = false;
        cfg.exact_cache_budget = CacheBudget::Bytes(1024); // fits exactly 4 * 256B
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let mk_tensors = |prefix: &str, step: u64| -> Vec<TensorInput> {
            (0..4usize)
                .map(|i| TensorInput {
                    name: format!("{prefix}_{i}"),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![64],
                    data: (0..64)
                        .flat_map(|j| (((j + i) as f32) * 1e-3 + (step as f32) * 1e-4).to_bits().to_le_bytes())
                        .collect(),
                })
                .collect()
        };

        store.ingest_step_owned(0, mk_tensors("lora_a", 0), vec![]).unwrap();
        store.ingest_step_owned(1, mk_tensors("lora_b", 1), vec![]).unwrap();
        store.ingest_step_owned(2, mk_tensors("lora_b", 2), vec![]).unwrap();

        let step2_blocks: Vec<_> = store
            .inspect_blocks()
            .into_iter()
            .filter(|b| b.0 == 2)
            .collect();
        assert_eq!(step2_blocks.len(), 4);
        for b in step2_blocks {
            assert_eq!(b.3, PredMode::SubPrev);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
