//! Post-training variable-length Skip-Tree delta reorganization (`optimize_chains` & `ingest_offline_series`).
//!
//! Optimizes delta topologies independently per tensor without fixed online batch boundaries:
//! 1. Dyadic Skip-Tree candidate parents (`j - 1` `SubPrev` + `{j - 2, j - 4, j - 8, j - 16}` `SubKeyframe`)
//!    with O(1) `SEC_SUMMARY` regime-break pruning.
//! 2. Adaptive stratified chunk sampling (`8 -> 16` stripes via deterministic `splitmix64`) weighted by exact
//!    stripe byte sizes, plus separate multiplicative `beta_KF` / `beta_Delta` calibration in `[0.5, 2.0]`.
//! 3. Exact interval DP over non-crossing ordered trees (`W_max <= 64`, `D_max <= 16`) maintaining 3D Pareto
//!    frontiers `(cost, max_allowed_r, height)` to enforce hard per-step read amplification (`R_u <= alpha_max * K_u`)
//!    and chain depth caps without losing Bellman optimality, paired with lower-left convex-hull Kneedle selection.
//! 4. Tensor-Major materialization with Bélády optimal ancestor eviction (`rem_uses == 0`), horizontal `64 MiB`
//!    chunk-striping + `.part` assembly for `> 256 MiB` tensors, raw on-disk block reuse with 80-byte `BlockHeader`
//!    in-place patching, and bounded-FD (`<= 32` LRU FDs) `(step_id, section)` bucketed writers producing
//!    100% step-contiguous `BATCH_ID_UNPARTITIONED` segments.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crc32c::crc32c;
use rayon::prelude::*;
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

use crate::block::{
    crc32c_combine_fast, default_transform_mode, encode_block, encode_chunk_planes,
    verify_and_patch_raw_block_header, EncodeConfig, BLOCK_FLAG_HAS_DICT,
};
use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16};
use crate::error::{ChronosError, Result};
use crate::manifest::{SegmentMeta, SeriesManifest, TensorSchema};
use crate::segment::{
    is_weights_section_class, read_exact_at, segment_filename, sync_dir, CompactedSegmentWriter,
    SegBlockEntry, SegSummaryEntry, SegViewEntry, SegmentReader, SEC_OPTIMIZER, SEC_SUMMARY,
    SEC_VIEW, SEC_WEIGHTS,
};
use crate::summary::{
    is_summary_eligible_dtype, SummaryAccumulator, TensorSummary, SUMMARY_FLAG_HAS_UPD_REF,
    SUMMARY_FLAG_HAS_V,
};
use crate::types::{
    Codec, DType, DerivedRule, PredMode, SegmentTierState, TensorClass, TransformMode,
     ViewResidualCodec, BATCH_ID_UNPARTITIONED, DEFAULT_CHUNK_ELEMS, MAX_CHAIN_DEPTH,
};
use crate::view::{
    compute_q_from_stats, encode_view_stripe_blocks, encode_view_unit, view_finite_sq_and_count,
    ViewBlockEntry, ViewHeader, MAX_VIEW_BLOCKS, MAX_VIEW_BLOCK_RAW_BYTES, VIEW_BLOCK_ENTRY_LEN,
    VIEW_HEADER_LEN_V2,
};
use crate::wal::WAL_FILENAME;
use crate::wire::{
    encode_standard_directory, BlockHeader, ByteCursor, PlaneDesc, SmallRecord,
    BLOCK_HEADER_LEN_V2, MAX_PLANE_COMPRESSED_LEN, WIRE_VERSION_V3,
};

use super::forest::{TargetBinding, TensorForestPlan};
use super::{SeriesConfig, SeriesStore, StepLoc, TensorBytes};

/// Default maximum epoch window length (`32` steps, `<= 528` intervals per epoch).
pub const DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS: usize = 32;
/// Default maximum delta tree depth (`16`, matching format hard ceiling `MAX_CHAIN_DEPTH`).
pub const DEFAULT_OPTIMIZE_MAX_DEPTH: u8 = MAX_CHAIN_DEPTH;
/// Default hard per-step read amplification ceiling (`R_u <= 3.0 * K_u`).
pub const DEFAULT_OPTIMIZE_MAX_READ_AMP: f64 = 3.0;
/// Default tensor raw byte threshold (`256 MiB`) above which horizontal chunk-striping activates.
pub const DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES: usize = 256 * 1024 * 1024;
/// Default horizontal stripe byte width (`64 MiB`) for giant tensors.
pub const DEFAULT_OPTIMIZE_STRIPE_BYTES: usize = 64 * 1024 * 1024;
/// Default LRU open file-descriptor cap (`32`) for `(step_id, section)` bucket writers.
pub const DEFAULT_OPTIMIZE_MAX_OPEN_FDS: usize = 32;

const DYADIC_JUMPS: [usize; 5] = [1, 2, 4, 8, 16];
const LAMBDA_GRID: [f64; 17] = [
    0.0, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2, 1.25e-1, 2.5e-1, 5e-1, 1.0, 2.0, 4.0,
    8.0, 16.0, 64.0,
];
const FAST_RESTORE_LAMBDA: f64 = 0.5;
const BUCKET_WRITER_BUF_BYTES: usize = 64 * 1024;
const STREAM_COPY_BUF_BYTES: usize = 1024 * 1024;

static OPTIMIZE_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Trade-off selection preset on the storage-vs-read-cost Pareto frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptimizePreset {
    /// Automatically selects the maximum-curvature knee (*Kneedle*) on the normalized decreasing convex hull.
    #[default]
    AutoKnee,
    /// Minimizes compressed storage bytes subject to hard `max_read_amplification` and `max_depth` caps.
    MinStorage,
    /// Prioritizes low restore amplification while retaining high-yield short delta chains.
    FastRestore,
}

/// Configuration parameters for post-training Skip-Tree optimization (`optimize_chains` / `ingest_offline_series`).
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeConfig {
    pub preset: OptimizePreset,
    pub max_epoch_steps: usize,
    pub max_depth: u8,
    pub max_read_amplification: f64,
    pub stripe_threshold_bytes: usize,
    pub stripe_chunk_bytes: usize,
    pub max_open_bucket_fds: usize,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            preset: OptimizePreset::AutoKnee,
            max_epoch_steps: DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS,
            max_depth: DEFAULT_OPTIMIZE_MAX_DEPTH,
            max_read_amplification: DEFAULT_OPTIMIZE_MAX_READ_AMP,
            stripe_threshold_bytes: DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES,
            stripe_chunk_bytes: DEFAULT_OPTIMIZE_STRIPE_BYTES,
            max_open_bucket_fds: DEFAULT_OPTIMIZE_MAX_OPEN_FDS,
        }
    }
}

impl OptimizeConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_epoch_steps < 2 || self.max_epoch_steps > 64 {
            return Err(ChronosError::InvalidState(format!(
                "OptimizeConfig.max_epoch_steps {} must be in 2..=64",
                self.max_epoch_steps
            )));
        }
        if self.max_depth == 0 || self.max_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "OptimizeConfig.max_depth {} must be in 1..={MAX_CHAIN_DEPTH}",
                self.max_depth
            )));
        }
        if !self.max_read_amplification.is_finite() || self.max_read_amplification < 1.0 {
            return Err(ChronosError::InvalidState(format!(
                "OptimizeConfig.max_read_amplification {} must be finite and >= 1.0",
                self.max_read_amplification
            )));
        }
        if self.stripe_threshold_bytes == 0 || self.stripe_chunk_bytes == 0 {
            return Err(ChronosError::InvalidState(
                "OptimizeConfig stripe byte thresholds must be > 0".to_string(),
            ));
        }
        if self.max_open_bucket_fds == 0 {
            return Err(ChronosError::InvalidState(
                "OptimizeConfig.max_open_bucket_fds must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Summary report emitted by [`SeriesStore::optimize_chains`] and [`SeriesStore::ingest_offline_series`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OptimizeReport {
    pub optimized_steps: usize,
    pub preserved_analytics_steps: usize,
    pub optimized_tensors: usize,
    pub reused_raw_blocks: usize,
    pub patched_header_blocks: usize,
    pub reencoded_blocks: usize,
    pub striped_tensors: usize,
    pub peak_open_bucket_fds: usize,
    pub selected_max_depth: u8,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Backing payload descriptor for an external tensor in [`SeriesStore::ingest_offline_series`].
#[derive(Debug, Clone)]
pub enum OfflineTensorSource {
    /// Already resident in memory (`Vec<u8>`, shared `Arc`, or `PyBytes`).
    Memory(TensorBytes),
    /// Byte slice `[offset .. offset + byte_len)` inside an external file (e.g. `.safetensors`).
    /// Only sampled `256 KiB` chunks or active `64 MiB` stripes are read via `pread`.
    FileRange {
        path: PathBuf,
        offset: u64,
        byte_len: usize,
    },
}

impl OfflineTensorSource {
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Memory(tb) => tb.len(),
            Self::FileRange { byte_len, .. } => *byte_len,
        }
    }

    fn read_range(&self, rel_offset: usize, len: usize) -> Result<Vec<u8>> {
        let total = self.byte_len();
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| ChronosError::CorruptBlock("offline slice end overflow".to_string()))?;
        if end > total {
            return Err(ChronosError::TruncatedInput);
        }
        match self {
            Self::Memory(tb) => Ok(tb.as_slice()[rel_offset..end].to_vec()),
            Self::FileRange { path, offset, .. } => {
                let file = File::open(path)?;
                let abs_off = offset
                    .checked_add(rel_offset as u64)
                    .ok_or_else(|| ChronosError::CorruptBlock("offline file offset overflow".to_string()))?;
                read_exact_at(&file, abs_off, len)
            }
        }
    }

    fn read_all(&self) -> Result<TensorBytes> {
        match self {
            Self::Memory(tb) => Ok(tb.clone()),
            Self::FileRange {
                path,
                offset,
                byte_len,
            } => {
                let file = File::open(path)?;
                let v = read_exact_at(&file, *offset, *byte_len)?;
                Ok(TensorBytes::from_vec(v))
            }
        }
    }
}

/// Single tensor descriptor for an external checkpoint step in [`OfflineStepInput`].
#[derive(Debug, Clone)]
pub struct OfflineTensorEntry {
    pub name: String,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub source: OfflineTensorSource,
}

/// Complete external checkpoint step descriptor for [`SeriesStore::ingest_offline_series`].
#[derive(Debug, Clone)]
pub struct OfflineStepInput {
    pub step_id: u64,
    pub tensors: Vec<OfflineTensorEntry>,
    pub small_records: Vec<SmallRecord>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn v_hist_tv_distance(a: &[u32; 64], b: &[u32; 64]) -> f64 {
    let sum_a: u64 = a.iter().map(|&x| u64::from(x)).sum();
    let sum_b: u64 = b.iter().map(|&x| u64::from(x)).sum();
    if sum_a == 0 && sum_b == 0 {
        return 0.0;
    }
    if sum_a == 0 || sum_b == 0 {
        return 1.0;
    }
    let inv_a = 1.0 / (sum_a as f64);
    let inv_b = 1.0 / (sum_b as f64);
    let mut l1 = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        l1 += ((va as f64) * inv_a - (vb as f64) * inv_b).abs();
    }
    0.5 * l1
}

/// Deterministic stratified stripe plan `(chunk_idx, stripe_raw_bytes, chunk_raw_bytes)`.
#[derive(Debug, Clone)]
struct SampleStripe {
    chunk_idx: usize,
    stripe_raw_bytes: usize,
    chunk_raw_bytes: usize,
}

fn build_stratified_stripes(
    chunk_elem_counts: &[u32],
    elem_size: usize,
    k_stripes: usize,
    seed_base: u64,
) -> Vec<SampleStripe> {
    let n_chunks = chunk_elem_counts.len();
    if n_chunks == 0 {
        return Vec::new();
    }
    let k = k_stripes.clamp(1, n_chunks);
    let mut out = Vec::with_capacity(k);
    for s in 0..k {
        let c_start = s * n_chunks / k;
        let c_end = ((s + 1) * n_chunks / k).max(c_start + 1).min(n_chunks);
        let span = c_end - c_start;
        let pick = if span == 1 {
            c_start
        } else {
            let h = splitmix64(seed_base ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
            c_start + (h as usize) % span
        };
        let stripe_elems: usize = chunk_elem_counts[c_start..c_end]
            .iter()
            .map(|&c| c as usize)
            .sum();
        let stripe_raw_bytes = stripe_elems.saturating_mul(elem_size);
        let chunk_raw_bytes = (chunk_elem_counts[pick] as usize).saturating_mul(elem_size);
        out.push(SampleStripe {
            chunk_idx: pick,
            stripe_raw_bytes,
            chunk_raw_bytes,
        });
    }
    out
}

/// Estimates full `CKBK` v3 compressed byte size (and optional per-stripe compression ratios)
/// from sampled chunk buffers using the exact v3 plane compressor (`Huffman`/`Zstd`/`RleZero`/`ConstByte`/`Raw`).
fn estimate_block_bytes_from_stripes(
    stripes: &[SampleStripe],
    curr_chunks: &HashMap<usize, Vec<u8>>,
    ref_chunks: Option<&HashMap<usize, Vec<u8>>>,
    dtype: DType,
    pred_mode: PredMode,
    zstd_level: i32,
    n_chunks: usize,
) -> Result<(f64, Vec<f64>)> {
    let transform_mode = default_transform_mode(dtype, pred_mode);
    let k_planes = transform_mode.plane_count(dtype);
    let fixed_overhead = (BLOCK_HEADER_LEN_V2 as usize + 4)
        .saturating_add(n_chunks.saturating_mul(12 + k_planes * 4)) as f64;
    let mut est_plane_bytes = 0.0_f64;
    let mut ratios = Vec::with_capacity(stripes.len());

    for st in stripes {
        let curr = curr_chunks.get(&st.chunk_idx).ok_or_else(|| {
            ChronosError::InvalidState(format!("missing sampled chunk {}", st.chunk_idx))
        })?;
        let r_opt = match ref_chunks {
            Some(rmap) => Some(
                rmap.get(&st.chunk_idx)
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "missing sampled ref chunk {}",
                            st.chunk_idx
                        ))
                    })?
                    .as_slice(),
            ),
            None => None,
        };
        let (_, _, _, comp_len) = encode_chunk_planes(
            curr,
            r_opt,
            dtype,
            transform_mode,
            Codec::Zstd,
            zstd_level,
            None,
        )?;
        let denom = (st.chunk_raw_bytes.max(1)) as f64;
        let ratio = (comp_len as f64) / denom;
        ratios.push(ratio);
        est_plane_bytes += (comp_len as f64) * ((st.stripe_raw_bytes as f64) / denom);
    }

    Ok(((fixed_overhead + est_plane_bytes).max(84.0), ratios))
}

fn should_upgrade_stripes_to_16(ratios: &[f64]) -> bool {
    if ratios.len() < 2 {
        return false;
    }
    let mut scratch = ratios.to_vec();
    let med = median_f64(&mut scratch);
    let mx = ratios.iter().copied().fold(0.0_f64, f64::max);
    mx > 1.8 * med
}

/// Planned encoding decision for one step of a tensor run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedStepEdge {
    /// `None` => Keyframe (`PredMode::None`, `chain_depth = 0`), `Some(parent_idx)` => delta from `parent_idx < idx`.
    pub parent_idx: Option<usize>,
    pub pred_mode: PredMode,
    pub chain_depth: u8,
}

#[derive(Debug, Clone)]
struct ParetoEntry {
    cost: f64,
    max_allowed_r: i64,
    height: u8,
    arena_id: usize,
}

#[derive(Debug, Clone, Copy)]
enum BacktraceNode {
    /// Leaf `Subtree(l, l)`.
    Leaf,
    /// `Subtree(l, r)` wrapping `ForestFrom(l, l + 1, r)` entry `forest_arena_id`.
    SubtreeWrap { forest_arena_id: usize },
    /// `ForestFrom(l, a, r)` with single child `l -> a` covering `[a .. r]`.
    ForestSingle {
        child_idx: usize,
        child_subtree_arena_id: usize,
    },
    /// `ForestFrom(l, a, r)` splitting into `l -> a` covering `[a .. mid]` + `ForestFrom(l, mid + 1, r)`.
    ForestSplit {
        child_idx: usize,
        child_subtree_arena_id: usize,
        rest_forest_arena_id: usize,
    },
}

/// Prunes dominated 3D states `(cost, max_allowed_r, height)` in place.
///
/// State `A` dominates `B` iff `A.cost <= B.cost`, `A.max_allowed_r >= B.max_allowed_r`, and `A.height <= B.height`.
/// Because `height in 0..=16`, we bucket by `height` and maintain the strictly decreasing 2D envelope in
/// `(cost ascending, max_allowed_r strictly ascending -> wait: lower cost must have strictly smaller max_allowed_r to avoid dominating)`.
fn prune_3d_pareto(mut candidates: Vec<ParetoEntry>, max_depth: u8) -> Vec<ParetoEntry> {
    if candidates.len() <= 1 {
        candidates.retain(|c| c.height <= max_depth && c.max_allowed_r >= 0);
        return candidates;
    }
    candidates.retain(|c| c.height <= max_depth && c.max_allowed_r >= 0);
    // Sort by (cost ASC, max_allowed_r DESC, height ASC) so potential dominators always appear first!
    candidates.sort_by(|a, b| {
        a.cost
            .total_cmp(&b.cost)
            .then_with(|| b.max_allowed_r.cmp(&a.max_allowed_r))
            .then_with(|| a.height.cmp(&b.height))
    });

    // Track `best_max_r_by_height[h]` = largest `max_allowed_r` seen so far among states with
    // `cost <= current.cost` and `height <= h`!
    let mut best_max_r_up_to_h = [i64::MIN; (MAX_CHAIN_DEPTH as usize) + 1];
    let mut kept = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let h = cand.height as usize;
        if best_max_r_up_to_h[h] >= cand.max_allowed_r {
            // Earlier state had `cost <= cand.cost`, `height <= cand.height`, and `max_allowed_r >= cand.max_allowed_r`!
            continue;
        }
        for slot in &mut best_max_r_up_to_h[h..=(max_depth as usize)] {
            if cand.max_allowed_r > *slot {
                *slot = cand.max_allowed_r;
            }
        }
        kept.push(cand);
    }
    kept
}

/// Solves the exact non-crossing ordered Skip-Tree DP for a fixed Lagrangian multiplier `lambda >= 0.0`.
///
/// Enforces for every step `u` in every epoch rooted at `r0`:
/// - `R_u = K_{r0} + DeltaR_{r0 -> u} <= floor(alpha_max * K_u)`
/// - `chain_depth(u) <= max_depth`
/// - `epoch_len <= max_epoch_steps`
pub(crate) fn solve_interval_dp_for_lambda(
    kf_bytes: &[u64],
    delta_edges: &[Vec<(usize, u64)>], // `delta_edges[l]` sorted list of `(child_idx, delta_bytes)` with `child_idx > l`
    weights: &[f64],
    lambda: f64,
    alpha_max: f64,
    max_epoch_steps: usize,
    max_depth: u8,
) -> (Vec<PlannedStepEdge>, u64, f64) {
    let n = kf_bytes.len();
    if n == 0 {
        return (Vec::new(), 0, 0.0);
    }
    let w_max = max_epoch_steps.max(1).min(n);

    // Prefix sums of step weights `W(a..=b) = pref_w[b + 1] - pref_w[a]`.
    let mut pref_w = vec![0.0_f64; n + 1];
    for i in 0..n {
        pref_w[i + 1] = pref_w[i] + weights[i];
    }
    let weight_range = |a: usize, b: usize| -> f64 { pref_w[b + 1] - pref_w[a] };

    // Per-step hard read budget `cap_r[u] = floor(alpha_max * K_u)` (at least `K_u` since `alpha_max >= 1.0`).
    let cap_r: Vec<i64> = kf_bytes
        .iter()
        .map(|&k| {
            let raw = ((k as f64) * alpha_max).floor();
            let k_i64 = i64::try_from(k).unwrap_or(i64::MAX / 4);
            if !raw.is_finite() || raw >= (i64::MAX / 4) as f64 {
                i64::MAX / 4
            } else {
                (raw as i64).max(k_i64)
            }
        })
        .collect();

    // Fast lookup `edge_cost_map[l]` from `child_idx -> delta_bytes`.
    let mut edge_lookup: Vec<HashMap<usize, u64>> = Vec::with_capacity(n);
    for edges in delta_edges {
        let mut m = HashMap::with_capacity(edges.len());
        for &(c, d) in edges {
            m.insert(c, d);
        }
        edge_lookup.push(m);
    }

    let mut arena: Vec<BacktraceNode> = Vec::with_capacity(n * 16);
    // `subtree_dp[l][r - l]` stores Pareto frontier for `Subtree(l, r)` (`0 <= r - l < w_max`).
    let mut subtree_dp: Vec<Vec<Vec<ParetoEntry>>> = (0..n)
        .map(|l| vec![Vec::new(); (n - l).min(w_max)])
        .collect();
    // `forest_dp[l]` keyed by `(a, r)` where `(l -> a)` is a valid candidate edge and `a <= r < min(n, l + w_max)`.
    let mut forest_dp: Vec<HashMap<(usize, usize), Vec<ParetoEntry>>> =
        (0..n).map(|_| HashMap::new()).collect();

    let leaf_id = arena.len();
    arena.push(BacktraceNode::Leaf);
    for l in 0..n {
        subtree_dp[l][0].push(ParetoEntry {
            cost: 0.0,
            max_allowed_r: cap_r[l],
            height: 0,
            arena_id: leaf_id,
        });
    }

    // Bottom-up by interval span `span = r - l` from `1` up to `w_max - 1`.
    // Note: inside `ForestFrom(l, a, r)`, `Subtree(a, mid)` has span `mid - a <= r - a < r - l = span`,
    // so every required `Subtree(a, mid)` is strictly smaller than `span` and ALREADY finalized!
    // And for fixed `(l, r)` with `span = r - l`, iterating candidate children `a` of `l` in
    // DESCENDING order (`a <= r`) guarantees `ForestFrom(l, mid + 1, r)` (`mid + 1 > a`) is ALREADY finalized!
    for span in 1..w_max {
        for l in 0..(n - span) {
            let r = l + span;
            // Collect candidate children `a` of `l` with `l < a <= r` in descending order.
            let mut valid_as: Vec<(usize, u64)> = delta_edges[l]
                .iter()
                .copied()
                .filter(|&(a, _)| a > l && a <= r)
                .collect();
            valid_as.sort_unstable_by_key(|y| std::cmp::Reverse(y.0));

            for &(a, d_la) in &valid_as {
                let d_i64 = i64::try_from(d_la).unwrap_or(i64::MAX / 4);
                let mut cands: Vec<ParetoEntry> = Vec::new();

                // Choice 1: child `a` covers the entire suffix `[a .. r]` (`mid == r`).
                let sub_full = &subtree_dp[a][r - a];
                if !sub_full.is_empty() {
                    let edge_obj = (d_la as f64) * (1.0 + lambda * weight_range(a, r));
                    for s1 in sub_full {
                        let next_h = s1.height.saturating_add(1);
                        if next_h > max_depth {
                            continue;
                        }
                        let next_m = s1.max_allowed_r.saturating_sub(d_i64);
                        if next_m < 0 {
                            continue;
                        }
                        let bt_id = arena.len();
                        arena.push(BacktraceNode::ForestSingle {
                            child_idx: a,
                            child_subtree_arena_id: s1.arena_id,
                        });
                        cands.push(ParetoEntry {
                            cost: s1.cost + edge_obj,
                            max_allowed_r: next_m,
                            height: next_h,
                            arena_id: bt_id,
                        });
                    }
                }

                // Choice 2: child `a` covers `[a .. mid]` (`a <= mid < r`) and remaining siblings
                // cover `[mid + 1 .. r]` via `ForestFrom(l, mid + 1, r)`.
                // Only `mid` where `l -> (mid + 1)` is a candidate edge can have non-empty `ForestFrom`!
                for &(next_sibling, _) in &delta_edges[l] {
                    if next_sibling <= a || next_sibling > r {
                        continue;
                    }
                    let mid = next_sibling - 1;
                    let sub_left = &subtree_dp[a][mid - a];
                    if sub_left.is_empty() {
                        continue;
                    }
                    let Some(forest_right) = forest_dp[l].get(&(next_sibling, r)) else {
                        continue;
                    };
                    if forest_right.is_empty() {
                        continue;
                    }
                    let edge_obj = (d_la as f64) * (1.0 + lambda * weight_range(a, mid));
                    for s1 in sub_left {
                        let h1 = s1.height.saturating_add(1);
                        if h1 > max_depth {
                            continue;
                        }
                        let m1 = s1.max_allowed_r.saturating_sub(d_i64);
                        if m1 < 0 {
                            continue;
                        }
                        let c1 = s1.cost + edge_obj;
                        for s2 in forest_right {
                            let next_m = m1.min(s2.max_allowed_r);
                            if next_m < 0 {
                                continue;
                            }
                            let next_h = h1.max(s2.height);
                            if next_h > max_depth {
                                continue;
                            }
                            let bt_id = arena.len();
                            arena.push(BacktraceNode::ForestSplit {
                                child_idx: a,
                                child_subtree_arena_id: s1.arena_id,
                                rest_forest_arena_id: s2.arena_id,
                            });
                            cands.push(ParetoEntry {
                                cost: c1 + s2.cost,
                                max_allowed_r: next_m,
                                height: next_h,
                                arena_id: bt_id,
                            });
                        }
                    }
                }

                let pruned = prune_3d_pareto(cands, max_depth);
                if !pruned.is_empty() {
                    forest_dp[l].insert((a, r), pruned);
                }
            }

            // Finalize `Subtree(l, r)` from `ForestFrom(l, l + 1, r)` intersected with `cap_r[l]`.
            if let Some(f_entries) = forest_dp[l].get(&(l + 1, r)) {
                let mut sub_cands = Vec::with_capacity(f_entries.len());
                for fe in f_entries {
                    let m = fe.max_allowed_r.min(cap_r[l]);
                    if m < 0 {
                        continue;
                    }
                    let bt_id = arena.len();
                    arena.push(BacktraceNode::SubtreeWrap {
                        forest_arena_id: fe.arena_id,
                    });
                    sub_cands.push(ParetoEntry {
                        cost: fe.cost,
                        max_allowed_r: m,
                        height: fe.height,
                        arena_id: bt_id,
                    });
                }
                subtree_dp[l][span] = prune_3d_pareto(sub_cands, max_depth);
            }
        }
    }

    // Outer sequence DP partitioning `[0 .. n - 1]` into variable-length epochs `[r0 ..= r_end]` (`<= w_max`).
    let mut best_seq_cost = vec![f64::INFINITY; n + 1];
    let mut best_seq_epoch: Vec<(usize, usize)> = vec![(0, leaf_id); n + 1];
    best_seq_cost[0] = 0.0;

    for r_end in 0..n {
        let min_r0 = (r_end + 1).saturating_sub(w_max);
        for r0 in min_r0..=r_end {
            let prev_cost = best_seq_cost[r0];
            if !prev_cost.is_finite() {
                continue;
            }
            let kf_i64 = i64::try_from(kf_bytes[r0]).unwrap_or(i64::MAX / 4);
            let root_obj = (kf_bytes[r0] as f64) * (1.0 + lambda * weight_range(r0, r_end));
            let mut best_sub: Option<(f64, usize)> = None;
            for se in &subtree_dp[r0][r_end - r0] {
                if se.max_allowed_r >= kf_i64 && se.height <= max_depth {
                    let tot = prev_cost + root_obj + se.cost;
                    if best_sub.is_none_or(|(bc, _)| tot < bc) {
                        best_sub = Some((tot, se.arena_id));
                    }
                }
            }
            if let Some((tot, sub_arena_id)) = best_sub {
                if tot < best_seq_cost[r_end + 1] {
                    best_seq_cost[r_end + 1] = tot;
                    best_seq_epoch[r_end + 1] = (r0, sub_arena_id);
                }
            }
        }
    }

    // Backtrack optimal tree across all epochs.
    let mut plan = vec![
        PlannedStepEdge {
            parent_idx: None,
            pred_mode: PredMode::None,
            chain_depth: 0,
        };
        n
    ];

    fn assign_subtree(
        parent_opt: Option<usize>,
        node_idx: usize,
        depth: u8,
        arena_id: usize,
        arena: &[BacktraceNode],
        plan: &mut [PlannedStepEdge],
    ) {
        if let Some(p) = parent_opt {
            let pred_mode = if node_idx == p + 1 {
                PredMode::SubPrev
            } else {
                PredMode::SubKeyframe
            };
            plan[node_idx] = PlannedStepEdge {
                parent_idx: Some(p),
                pred_mode,
                chain_depth: depth,
            };
        } else {
            plan[node_idx] = PlannedStepEdge {
                parent_idx: None,
                pred_mode: PredMode::None,
                chain_depth: 0,
            };
        }
        match arena[arena_id] {
            BacktraceNode::Leaf => {}
            BacktraceNode::SubtreeWrap { forest_arena_id } => {
                assign_forest(node_idx, depth, forest_arena_id, arena, plan);
            }
            BacktraceNode::ForestSingle { .. } | BacktraceNode::ForestSplit { .. } => {
                unreachable!("Subtree must point to Leaf or SubtreeWrap");
            }
        }
    }

    fn assign_forest(
        parent_idx: usize,
        parent_depth: u8,
        arena_id: usize,
        arena: &[BacktraceNode],
        plan: &mut [PlannedStepEdge],
    ) {
        match arena[arena_id] {
            BacktraceNode::ForestSingle {
                child_idx,
                child_subtree_arena_id,
            } => {
                assign_subtree(
                    Some(parent_idx),
                    child_idx,
                    parent_depth + 1,
                    child_subtree_arena_id,
                    arena,
                    plan,
                );
            }
            BacktraceNode::ForestSplit {
                child_idx,
                child_subtree_arena_id,
                rest_forest_arena_id,
            } => {
                assign_subtree(
                    Some(parent_idx),
                    child_idx,
                    parent_depth + 1,
                    child_subtree_arena_id,
                    arena,
                    plan,
                );
                assign_forest(parent_idx, parent_depth, rest_forest_arena_id, arena, plan);
            }
            BacktraceNode::Leaf | BacktraceNode::SubtreeWrap { .. } => {
                unreachable!("Forest must point to ForestSingle or ForestSplit");
            }
        }
    }

    let mut cur_end = n;
    while cur_end > 0 {
        let (r0, sub_arena_id) = best_seq_epoch[cur_end];
        assign_subtree(None, r0, 0, sub_arena_id, &arena, &mut plan);
        cur_end = r0;
    }

    // Compute exact `(storage_bytes, weighted_read_cost)` of `plan`.
    let mut storage_bytes: u64 = 0;
    let mut restore_r = vec![0u64; n];
    let mut weighted_read_cost = 0.0_f64;
    for u in 0..n {
        match plan[u].parent_idx {
            None => {
                storage_bytes = storage_bytes.saturating_add(kf_bytes[u]);
                restore_r[u] = kf_bytes[u];
            }
            Some(p) => {
                let d = edge_lookup[p].get(&u).copied().unwrap_or(kf_bytes[u]);
                storage_bytes = storage_bytes.saturating_add(d);
                restore_r[u] = restore_r[p].saturating_add(d);
            }
        }
        weighted_read_cost += weights[u] * (restore_r[u] as f64);
    }

    (plan, storage_bytes, weighted_read_cost)
}

#[derive(Debug, Clone)]
pub(crate) struct FrontierPoint {
    pub read_cost: f64,
    pub storage_bytes: u64,
    pub plan: Vec<PlannedStepEdge>,
}

/// Computes the decreasing lower-left convex hull of `(x = read_cost, y = storage_bytes)` and
/// selects the maximum-curvature knee (*Kneedle*: `max(1.0 - x_norm - y_norm)`), with a `< 1%`
/// flat-frontier guard that chooses minimum read cost without `0/0 = NaN`.
pub(crate) fn select_kneedle_plan(points: Vec<FrontierPoint>) -> Vec<PlannedStepEdge> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut sorted = points;
    sorted.sort_by(|a, b| {
        a.read_cost
            .total_cmp(&b.read_cost)
            .then_with(|| a.storage_bytes.cmp(&b.storage_bytes))
    });

    // 1. Keep strictly Pareto-non-dominated points (`x` strictly increasing, `y` strictly decreasing).
    let mut pareto: Vec<FrontierPoint> = Vec::with_capacity(sorted.len());
    for pt in sorted {
        if let Some(last) = pareto.last_mut() {
            if (pt.read_cost - last.read_cost).abs() <= 1e-9 {
                if pt.storage_bytes < last.storage_bytes {
                    *last = pt;
                }
                continue;
            }
            if pt.storage_bytes >= last.storage_bytes {
                continue;
            }
        }
        pareto.push(pt);
    }

    if pareto.len() <= 1 {
        return pareto.into_iter().next().unwrap().plan;
    }

    let y_max = pareto.first().unwrap().storage_bytes as f64;
    let y_min = pareto.last().unwrap().storage_bytes as f64;
    let x_min = pareto.first().unwrap().read_cost;
    let x_max = pareto.last().unwrap().read_cost;

    // 2. Flat-frontier guard (`Storage_max - Storage_min < 1%` or zero X span): pick minimum ReadCost!
    if (y_max - y_min) < 0.01 * y_max.max(1.0) || (x_max - x_min) <= 1e-9 {
        return pareto.into_iter().next().unwrap().plan;
    }

    // 3. Lower-left convex hull of `(x, y)` (cross product `(p2 - p1) x (p3 - p1) > 0` for left turn).
    let mut hull: Vec<FrontierPoint> = Vec::with_capacity(pareto.len());
    for pt in pareto {
        while hull.len() >= 2 {
            let p1 = &hull[hull.len() - 2];
            let p2 = &hull[hull.len() - 1];
            let dx1 = p2.read_cost - p1.read_cost;
            let dy1 = (p2.storage_bytes as f64) - (p1.storage_bytes as f64);
            let dx2 = pt.read_cost - p1.read_cost;
            let dy2 = (pt.storage_bytes as f64) - (p1.storage_bytes as f64);
            let cross = dx1 * dy2 - dy1 * dx2;
            if cross <= 1e-12 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(pt);
    }

    let hx_min = hull.first().unwrap().read_cost;
    let hx_max = hull.last().unwrap().read_cost;
    let hy_max = hull.first().unwrap().storage_bytes as f64;
    let hy_min = hull.last().unwrap().storage_bytes as f64;

    if (hy_max - hy_min) < 0.01 * hy_max.max(1.0) || (hx_max - hx_min) <= 1e-9 {
        return hull.into_iter().next().unwrap().plan;
    }

    let x_span = hx_max - hx_min;
    let y_span = hy_max - hy_min;

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, pt) in hull.iter().enumerate() {
        let x_norm = (pt.read_cost - hx_min) / x_span;
        let y_norm = ((pt.storage_bytes as f64) - hy_min) / y_span;
        let score = 1.0 - x_norm - y_norm;
        if score > best_score + 1e-12 {
            best_score = score;
            best_idx = idx;
        }
    }
    hull.swap_remove(best_idx).plan
}

fn optimize_topology_plan(
    kf_bytes: &[u64],
    delta_edges: &[Vec<(usize, u64)>],
    cfg: &OptimizeConfig,
) -> Vec<PlannedStepEdge> {
    let n = kf_bytes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![PlannedStepEdge {
            parent_idx: None,
            pred_mode: PredMode::None,
            chain_depth: 0,
        }];
    }
    let weights = vec![1.0_f64; n];
    match cfg.preset {
        OptimizePreset::MinStorage => {
            let (plan, _, _) = solve_interval_dp_for_lambda(
                kf_bytes,
                delta_edges,
                &weights,
                0.0,
                cfg.max_read_amplification,
                cfg.max_epoch_steps,
                cfg.max_depth,
            );
            plan
        }
        OptimizePreset::FastRestore => {
            let (plan, _, _) = solve_interval_dp_for_lambda(
                kf_bytes,
                delta_edges,
                &weights,
                FAST_RESTORE_LAMBDA,
                cfg.max_read_amplification,
                cfg.max_epoch_steps,
                cfg.max_depth,
            );
            plan
        }
        OptimizePreset::AutoKnee => {
            let mut pts = Vec::with_capacity(LAMBDA_GRID.len());
            for &lam in &LAMBDA_GRID {
                let (plan, storage_bytes, read_cost) = solve_interval_dp_for_lambda(
                    kf_bytes,
                    delta_edges,
                    &weights,
                    lam,
                    cfg.max_read_amplification,
                    cfg.max_epoch_steps,
                    cfg.max_depth,
                );
                pts.push(FrontierPoint {
                    read_cost,
                    storage_bytes,
                    plan,
                });
            }
            select_kneedle_plan(pts)
        }
    }
}

/// RAII temporary working directory cleaned up automatically on drop.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(parent: &Path) -> Result<Self> {
        fs::create_dir_all(parent)?;
        let nonce = OPTIMIZE_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = parent.join(format!(".optimize_tmp_{pid}_{nonce}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Unlinks newly created `.seg` files if an error occurs before `manifest.save_atomic(...)` commits them.
/// Declared strictly BEFORE `new_readers` so Rust's reverse drop order closes all `SegmentReader` FDs first.
struct CreatedSegmentsRollbackGuard {
    paths: Vec<PathBuf>,
    committed: bool,
}

impl CreatedSegmentsRollbackGuard {
    fn new() -> Self {
        Self {
            paths: Vec::new(),
            committed: false,
        }
    }

    fn push(&mut self, path: PathBuf) {
        self.paths.push(path);
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for CreatedSegmentsRollbackGuard {
    fn drop(&mut self) {
        if !self.committed {
            for p in &self.paths {
                let _ = fs::remove_file(p);
            }
        }
    }
}

fn partition_plan_epochs(plan: &[PlannedStepEdge]) -> Vec<(usize, usize)> {
    if plan.is_empty() {
        return Vec::new();
    }
    let mut epochs = Vec::new();
    let mut r0 = 0usize;
    for (idx, pe) in plan.iter().enumerate().skip(1) {
        if pe.parent_idx.is_none() {
            epochs.push((r0, idx - 1));
            r0 = idx;
        }
    }
    epochs.push((r0, plan.len() - 1));
    epochs
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PoolFileKey {
    Bucket { step_id: u64, section: usize },
    Part { tensor_id: u32, step_id: u64 },
    ViewPart { tensor_id: u32, step_id: u64 },
}

/// Bounded-FD LRU writer pool shared across `(step_id, section)` buckets AND horizontal `.part`/`.vpart`
/// stripe files, preventing `RLIMIT_NOFILE` exhaustion (`EMFILE`) while ensuring 100% per-step disk contiguity.
struct BucketWriterPool {
    dir: PathBuf,
    max_open_fds: usize,
    peak_open_fds: usize,
    file_paths: HashMap<PoolFileKey, (PathBuf, u64)>,
    lru_order: VecDeque<PoolFileKey>,
    open_writers: HashMap<PoolFileKey, BufWriter<File>>,
}

impl BucketWriterPool {
    fn new(dir: PathBuf, max_open_fds: usize) -> Self {
        Self {
            dir,
            max_open_fds: max_open_fds.max(1),
            peak_open_fds: 0,
            file_paths: HashMap::new(),
            lru_order: VecDeque::new(),
            open_writers: HashMap::new(),
        }
    }

    fn filename_for_key(key: PoolFileKey) -> String {
        match key {
            PoolFileKey::Bucket { step_id, section } => format!("b_{step_id}_{section}.bin"),
            PoolFileKey::Part { tensor_id, step_id } => format!("stripe_t{tensor_id}_s{step_id}.part"),
            PoolFileKey::ViewPart { tensor_id, step_id } => {
                format!("vstripe_t{tensor_id}_s{step_id}.vpart")
            }
        }
    }

    fn evict_down_to(&mut self, cap: usize) -> Result<()> {
        while self.open_writers.len() > cap {
            let evict_key = self.lru_order.pop_front().ok_or_else(|| {
                ChronosError::InvalidState("LRU queue empty while open_writers over cap".to_string())
            })?;
            if let Some(mut w) = self.open_writers.remove(&evict_key) {
                w.flush()?;
            }
        }
        Ok(())
    }

    fn close_key(&mut self, key: PoolFileKey) -> Result<()> {
        if let Some(mut w) = self.open_writers.remove(&key) {
            self.lru_order.retain(|&k| k != key);
            w.flush()?;
        }
        Ok(())
    }

    fn acquire_writer(&mut self, key: PoolFileKey) -> Result<&mut BufWriter<File>> {
        if self.open_writers.contains_key(&key) {
            if self.lru_order.back() != Some(&key) {
                self.lru_order.retain(|&k| k != key);
                self.lru_order.push_back(key);
            }
            return Ok(self.open_writers.get_mut(&key).expect("checked contains_key"));
        }

        self.evict_down_to(self.max_open_fds.saturating_sub(1))?;

        let dir = &self.dir;
        let (path, _) = self
            .file_paths
            .entry(key)
            .or_insert_with(|| (dir.join(Self::filename_for_key(key)), 0));
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.as_path())?;
        let writer = BufWriter::with_capacity(BUCKET_WRITER_BUF_BYTES, file);
        self.open_writers.insert(key, writer);
        self.lru_order.push_back(key);
        if self.open_writers.len() > self.peak_open_fds {
            self.peak_open_fds = self.open_writers.len();
        }
        Ok(self.open_writers.get_mut(&key).expect("just inserted"))
    }

    fn append_key(&mut self, key: PoolFileKey, bytes: &[u8]) -> Result<(u64, u64)> {
        let _ = self.acquire_writer(key)?;
        let start_off = self.file_paths.get(&key).map_or(0, |(_, len)| *len);
        {
            let w = self.open_writers.get_mut(&key).expect("acquired");
            w.write_all(bytes)?;
        }
        let len_u64 = bytes.len() as u64;
        if let Some((_, len_slot)) = self.file_paths.get_mut(&key) {
            *len_slot = len_slot.saturating_add(len_u64);
        }
        Ok((start_off, len_u64))
    }

    /// Appends `bytes` to bucket `(step_id, section)` and returns `(rel_offset_in_bucket, byte_len)`.
    fn append_bytes(&mut self, step_id: u64, section: usize, bytes: &[u8]) -> Result<(u64, u64)> {
        self.append_key(PoolFileKey::Bucket { step_id, section }, bytes)
    }

    /// Flushes & closes `part_key`, streams `[header_bytes][dir_bytes][part_file][payload_crc]` into
    /// bucket `(step_id, section)` while respecting `max_open_fds`, and unlinks `part_file`.
    #[allow(clippy::too_many_arguments)]
    fn finish_part_into_bucket(
        &mut self,
        part_key: PoolFileKey,
        step_id: u64,
        section: usize,
        header_bytes: &[u8],
        dir_bytes: &[u8],
        part_len: usize,
        payload_crc: u32,
        copy_buf: &mut [u8],
    ) -> Result<(u64, u64)> {
        self.close_key(part_key)?;
        let dest_key = PoolFileKey::Bucket { step_id, section };
        if self.max_open_fds >= 2 && part_len > 0 {
            // Reserve 1 FD slot for the temporary read-only `File::open(&part_path)` handle so
            // `open_writers.len() + 1 <= max_open_fds` holds strictly!
            let need_room = if self.open_writers.contains_key(&dest_key) {
                self.max_open_fds - 1
            } else {
                self.max_open_fds.saturating_sub(2)
            };
            self.evict_down_to(need_room)?;
        }
        let _ = self.acquire_writer(dest_key)?;
        let start_off = self.file_paths.get(&dest_key).map_or(0, |(_, len)| *len);
        let part_path_opt = self.file_paths.remove(&part_key).map(|(p, _)| p);

        let cur_open_len = self.open_writers.len();
        let copy_res = (|| -> Result<()> {
            let w = self.open_writers.get_mut(&dest_key).expect("acquired");
            w.write_all(header_bytes)?;
            w.write_all(dir_bytes)?;
            if part_len > 0 {
                let p_path = part_path_opt.as_ref().ok_or_else(|| {
                    ChronosError::CorruptBlock(format!(
                        "missing striped .part file for non-zero part_len {part_len}"
                    ))
                })?;
                let mut copied_part = 0usize;
                let mut pf = File::open(p_path)?;
                let active_total = cur_open_len + 1;
                if active_total > self.peak_open_fds {
                    self.peak_open_fds = active_total;
                }
                loop {
                    let n = pf.read(copy_buf)?;
                    if n == 0 {
                        break;
                    }
                    w.write_all(&copy_buf[..n])?;
                    copied_part += n;
                }
                if copied_part != part_len {
                    return Err(ChronosError::CorruptBlock(format!(
                        "striped .part len {copied_part} != expected {part_len}"
                    )));
                }
            }
            w.write_all(&payload_crc.to_le_bytes())?;
            Ok(())
        })();

        if let Some(p) = part_path_opt {
            let _ = fs::remove_file(&p);
        }
        copy_res?;

        let total_len = (header_bytes.len() + dir_bytes.len() + part_len + 4) as u64;
        if let Some((_, len_slot)) = self.file_paths.get_mut(&dest_key) {
            *len_slot = len_slot.saturating_add(total_len);
        }
        Ok((start_off, total_len))
    }

    fn close_all(&mut self) -> Result<()> {
        self.lru_order.clear();
        for (_, mut w) in self.open_writers.drain() {
            w.flush()?;
        }
        Ok(())
    }

    fn bucket_info(&self, step_id: u64, section: usize) -> Option<&(PathBuf, u64)> {
        self.file_paths.get(&PoolFileKey::Bucket { step_id, section })
    }
}

struct PendingBucketBlock {
    tensor_id: u32,
    tensor_class: TensorClass,
    pred_mode: PredMode,
    chain_depth: u8,
    ref_step_id: u64,
    rel_offset: u64,
    total_len: u64,
}

struct PendingBucketSummary {
    tensor_id: u32,
    rel_offset: u64,
    total_len: u64,
}

struct PendingBucketView {
    tensor_id: u32,
    ref_step_id: u64,
    rel_offset: u64,
    total_len: u64,
}

#[derive(Default)]
struct StepPendingRecords {
    summaries: Vec<PendingBucketSummary>,
    weights: Vec<PendingBucketBlock>,
    optimizer: Vec<PendingBucketBlock>,
    views: Vec<PendingBucketView>,
}

/// Incremental per-step accumulator during horizontal `64 MiB` chunk-striping of a `> 256 MiB` tensor.
/// Holds zero file descriptors itself — all `.part` writes go through [`BucketWriterPool`].
struct StripedBlockBuilder {
    step_id: u64,
    tensor_id: u32,
    tensor_class: TensorClass,
    dtype: DType,
    pred_mode: PredMode,
    transform_mode: TransformMode,
    chain_depth: u8,
    ref_step_id: u64,
    zstd_level: i32,
    chunk_elems: u32,
    n_elems: u64,
    chunk_elem_counts: Vec<u32>,
    chunk_hashes: Vec<u64>,
    plane_descs: Vec<PlaneDesc>,
    plane_data_len: usize,
    plane_data_crc: u32,
    part_key: PoolFileKey,
}

impl StripedBlockBuilder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tensor_id: u32,
        step_id: u64,
        tensor_class: TensorClass,
        dtype: DType,
        pred_mode: PredMode,
        chain_depth: u8,
        ref_step_id: u64,
        zstd_level: i32,
        n_chunks: usize,
        n_elems: u64,
    ) -> Self {
        let transform_mode = default_transform_mode(dtype, pred_mode);
        let k_planes = transform_mode.plane_count(dtype);
        Self {
            step_id,
            tensor_id,
            tensor_class,
            dtype,
            pred_mode,
            transform_mode,
            chain_depth,
            ref_step_id,
            zstd_level,
            chunk_elems: DEFAULT_CHUNK_ELEMS,
            n_elems,
            chunk_elem_counts: Vec::with_capacity(n_chunks),
            chunk_hashes: Vec::with_capacity(n_chunks),
            plane_descs: Vec::with_capacity(n_chunks.saturating_mul(k_planes)),
            plane_data_len: 0,
            plane_data_crc: 0,
            part_key: PoolFileKey::Part { tensor_id, step_id },
        }
    }

    fn append_stripe(
        &mut self,
        pool: &mut BucketWriterPool,
        curr_stripe: &[u8],
        ref_stripe: Option<&[u8]>,
        stripe_chunk_counts: &[u32],
    ) -> Result<()> {
        let elem_size = self.dtype.byte_size();
        let mut offsets = Vec::with_capacity(stripe_chunk_counts.len());
        let mut cur_byte = 0usize;
        for &cnt in stripe_chunk_counts {
            let cb = (cnt as usize).saturating_mul(elem_size);
            offsets.push((cnt, cur_byte, cur_byte + cb));
            cur_byte += cb;
        }
        debug_assert_eq!(cur_byte, curr_stripe.len());

        let transform_mode = self.transform_mode;
        let dtype = self.dtype;
        let zstd_level = self.zstd_level;
        let encoded = offsets
            .par_iter()
            .map(|&(cnt, s, e)| {
                let c_slice = &curr_stripe[s..e];
                let r_slice = ref_stripe.map(|r| &r[s..e]);
                let (chash, planes, ccrc, clen) = encode_chunk_planes(
                    c_slice,
                    r_slice,
                    dtype,
                    transform_mode,
                    Codec::Zstd,
                    zstd_level,
                    None,
                )?;
                Ok((cnt, chash, planes, ccrc, clen))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut stripe_comp_len = 0usize;
        for &(_, _, _, _, clen) in &encoded {
            stripe_comp_len = stripe_comp_len
                .checked_add(clen)
                .ok_or_else(|| ChronosError::CorruptBlock("stripe_comp_len overflow".to_string()))?;
        }
        let mut stripe_payload = Vec::with_capacity(stripe_comp_len);
        for (cnt, chash, planes, ccrc, clen) in encoded {
            self.chunk_elem_counts.push(cnt);
            self.chunk_hashes.push(chash);
            for (pcodec, cp) in planes {
                let comp_u32 = u32::try_from(cp.len()).map_err(|_| {
                    ChronosError::CorruptBlock("plane compressed_len overflows u32".to_string())
                })?;
                if comp_u32 > MAX_PLANE_COMPRESSED_LEN {
                    return Err(ChronosError::CorruptBlock(format!(
                        "plane compressed_len {comp_u32} exceeds max {MAX_PLANE_COMPRESSED_LEN}"
                    )));
                }
                self.plane_descs.push(PlaneDesc {
                    codec: pcodec,
                    payload_offset: self.plane_data_len as u64,
                    compressed_len: comp_u32,
                });
                stripe_payload.extend_from_slice(&cp);
                self.plane_data_len = self
                    .plane_data_len
                    .checked_add(cp.len())
                    .ok_or_else(|| ChronosError::CorruptBlock("plane_data_len overflow".to_string()))?;
            }
            self.plane_data_crc = crc32c_combine_fast(self.plane_data_crc, ccrc, clen);
        }
        if !stripe_payload.is_empty() {
            pool.append_key(self.part_key, &stripe_payload)?;
        }
        Ok(())
    }

    fn finish_into_bucket(
        self,
        pool: &mut BucketWriterPool,
        section: usize,
        copy_buf: &mut [u8],
    ) -> Result<(u64, u64)> {
        let n_chunks = u32::try_from(self.chunk_elem_counts.len())
            .map_err(|_| ChronosError::CorruptBlock("n_chunks overflows u32".to_string()))?;
        let dir_bytes = encode_standard_directory(
            &self.chunk_elem_counts,
            &self.chunk_hashes,
            &self.plane_descs,
        )?;
        let hashes_start = self.chunk_elem_counts.len() * 4;
        let hashes_end = hashes_start + self.chunk_hashes.len() * 8;
        let value_hash = xxh3_64(&dir_bytes[hashes_start..hashes_end]);
        let payload_crc =
            crc32c_combine_fast(crc32c(&dir_bytes), self.plane_data_crc, self.plane_data_len);
        let payload_len = (dir_bytes.len() + self.plane_data_len) as u64;

        let header = BlockHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: BLOCK_HEADER_LEN_V2,
            tensor_id: self.tensor_id,
            step_id: self.step_id,
            ref_step_id: if self.pred_mode == PredMode::None {
                0
            } else {
                self.ref_step_id
            },
            block_version: 1,
            tensor_class: self.tensor_class,
            dtype: self.dtype,
            pred_mode: self.pred_mode,
            transform_mode: self.transform_mode,
            derived_rule: DerivedRule::None,
            codec: Codec::Zstd,
            chain_depth: self.chain_depth,
            zstd_level: self.zstd_level.clamp(0, 255) as u8,
            chunk_elems: self.chunk_elems,
            n_chunks,
            n_elems: self.n_elems,
            payload_len,
            value_hash,
            header_crc: 0,
        };
        let header_bytes = header.encode();
        pool.finish_part_into_bucket(
            self.part_key,
            self.step_id,
            section,
            &header_bytes,
            &dir_bytes,
            self.plane_data_len,
            payload_crc,
            copy_buf,
        )
    }
}

/// Incremental per-step `CKVW` builder streaming compressed view block payloads through [`BucketWriterPool`]
/// so `> 256 MiB` `Master` tensors never call `read_all()` during `SEC_VIEW` materialization.
struct StripedViewBuilder {
    tensor_id: u32,
    step_id: u64,
    ref_step_id: u64,
    is_keyframe: bool,
    n_elems: u64,
    block_elems: u32,
    zstd_level: u8,
    q: f32,
    entries: Vec<ViewBlockEntry>,
    data_len: usize,
    data_crc: u32,
    vpart_key: PoolFileKey,
}

impl StripedViewBuilder {
    fn new(
        tensor_id: u32,
        step_id: u64,
        ref_step_id: Option<u64>,
        n_elems: u64,
        q: f32,
        cfg: & crate::view::ViewConfig,
    ) -> Result<Self> {
        let block_elems_usize = cfg.block_elems as usize;
        if block_elems_usize
            .checked_mul(4)
            .is_none_or(|b| b > MAX_VIEW_BLOCK_RAW_BYTES)
        {
            return Err(ChronosError::CorruptBlock(format!(
                "block_elems {} exceeds max raw block bytes",
                cfg.block_elems
            )));
        }
        let n_blocks_u64 = if n_elems == 0 {
            0
        } else {
            n_elems.div_ceil(u64::from(cfg.block_elems))
        };
        if n_blocks_u64 > u64::from(MAX_VIEW_BLOCKS) {
            return Err(ChronosError::CorruptBlock(format!(
                "n_blocks {n_blocks_u64} exceeds max {MAX_VIEW_BLOCKS}"
            )));
        }
        let (is_keyframe, effective_ref) = match ref_step_id {
            Some(rs) => (false, rs),
            None => (true, u64::MAX),
        };
        Ok(Self {
            tensor_id,
            step_id,
            ref_step_id: effective_ref,
            is_keyframe,
            n_elems,
            block_elems: cfg.block_elems,
            zstd_level: cfg.zstd_level,
            q,
            entries: Vec::with_capacity(n_blocks_u64 as usize),
            data_len: 0,
            data_crc: 0,
            vpart_key: PoolFileKey::ViewPart { tensor_id, step_id },
        })
    }

    fn append_stripe(
        &mut self,
        pool: &mut BucketWriterPool,
        stripe_entries: Vec<ViewBlockEntry>,
        stripe_payloads: &[u8],
        stripe_crc: u32,
    ) -> Result<()> {
        self.entries.extend(stripe_entries);
        if !stripe_payloads.is_empty() {
            pool.append_key(self.vpart_key, stripe_payloads)?;
            self.data_crc = crc32c_combine_fast(self.data_crc, stripe_crc, stripe_payloads.len());
            self.data_len = self
                .data_len
                .checked_add(stripe_payloads.len())
                .ok_or_else(|| ChronosError::CorruptBlock("view data_len overflow".to_string()))?;
        }
        Ok(())
    }

    fn finish_into_bucket(
        self,
        pool: &mut BucketWriterPool,
        copy_buf: &mut [u8],
    ) -> Result<(u64, u64)> {
        let n_blocks = u32::try_from(self.entries.len())
            .map_err(|_| ChronosError::CorruptBlock("view n_blocks overflows u32".to_string()))?;
        let mut dir_bytes = Vec::with_capacity(self.entries.len() * VIEW_BLOCK_ENTRY_LEN);
        for entry in &self.entries {
            dir_bytes.extend_from_slice(&entry.encode());
        }
        let payload_len = dir_bytes
            .len()
            .checked_add(self.data_len)
            .ok_or_else(|| ChronosError::CorruptBlock("view payload size overflow".to_string()))?
            as u64;
        let payload_crc = crc32c_combine_fast(crc32c(&dir_bytes), self.data_crc, self.data_len);
        let header = ViewHeader {
            version: WIRE_VERSION_V3,
            flags: u16::from(self.is_keyframe),
            header_len: VIEW_HEADER_LEN_V2,
            tensor_id: self.tensor_id,
            step_id: self.step_id,
            ref_step_id: self.ref_step_id,
            n_elems: self.n_elems,
            block_elems: self.block_elems,
            n_blocks,
            q: self.q,
            residual_codec: ViewResidualCodec::ZstdBytePlanes,
            zstd_level: self.zstd_level,
            payload_len,
            header_crc: 0,
        };
        let header_bytes = header.encode();
        pool.finish_part_into_bucket(
            self.vpart_key,
            self.step_id,
            SEC_VIEW,
            &header_bytes,
            &dir_bytes,
            self.data_len,
            payload_crc,
            copy_buf,
        )
    }
}

fn chunk_counts_for_elems(n_elems: u64) -> Result<Vec<u32>> {
    if n_elems == 0 {
        return Ok(Vec::new());
    }
    let chunk_elems = u64::from(DEFAULT_CHUNK_ELEMS);
    let n_chunks_u64 = n_elems.div_ceil(chunk_elems);
    let n_chunks = usize::try_from(n_chunks_u64)
        .map_err(|_| ChronosError::CorruptBlock("n_chunks overflows usize".to_string()))?;
    let mut counts = Vec::with_capacity(n_chunks);
    let mut rem = n_elems;
    while rem > 0 {
        let take = rem.min(chunk_elems) as u32;
        counts.push(take);
        rem -= u64::from(take);
    }
    Ok(counts)
}

/// Prunes long dyadic Skip-Tree jumps `i -> j` (`j - i >= 2`) in O(1) using `SEC_SUMMARY` (`CKSU`)
/// records when available, keeping `j - 1` (`SubPrev`) always eligible.
fn build_candidate_parents(
    step_ids: &[u64],
    tensor_class: TensorClass,
    step_summaries: Option<&HashMap<u64, TensorSummary>>,
    step_ordinals: &HashMap<u64, u64>,
) -> Vec<Vec<usize>> {
    let m = step_ids.len();
    let mut parents: Vec<Vec<usize>> = (0..m).map(|_| Vec::new()).collect();
    if m <= 1 {
        return parents;
    }

    // Precompute normalized per-step `upd_ratio` prefix sums and median when summaries exist.
    let (upd_pref, upd_jump_cap) = if let Some(smap) = step_summaries {
        let mut pref = vec![0.0_f64; m + 1];
        let mut samples = Vec::with_capacity(m);
        for idx in 0..m {
            let sid = step_ids[idx];
            let per_step = smap
                .get(&sid)
                .and_then(|s| {
                    if (s.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0
                        && s.upd_ref_step != u64::MAX
                        && s.upd_ratio.is_finite()
                        && s.upd_ratio >= 0.0
                    {
                        let d_ord = match (step_ordinals.get(&sid), step_ordinals.get(&s.upd_ref_step))
                        {
                            (Some(&co), Some(&ro)) if co > ro => (co - ro) as f64,
                            _ => 1.0,
                        };
                        Some(s.upd_ratio / d_ord)
                    } else {
                        None
                    }
                })
                .unwrap_or(0.0);
            if per_step > 0.0 {
                samples.push(per_step);
            }
            pref[idx + 1] = pref[idx] + per_step;
        }
        let med = median_f64(&mut samples);
        (Some(pref), (6.0 * med).max(0.25))
    } else {
        (None, f64::INFINITY)
    };

    for j in 1..m {
        for &jump in &DYADIC_JUMPS {
            if j < jump {
                continue;
            }
            let i = j - jump;
            if jump >= 2 {
                if let Some(smap) = step_summaries {
                    let mut prune_jump = false;
                    let base_nf = smap.get(&step_ids[i]).map_or(0, |s| s.nonfinite);
                    for &sid_u in &step_ids[i..=j] {
                        if smap.get(&sid_u).map_or(0, |su| su.nonfinite) != base_nf {
                            prune_jump = true;
                            break;
                        }
                    }
                    if !prune_jump && tensor_class == TensorClass::Master {
                        if let Some(ref pref) = upd_pref {
                            let drift = pref[j + 1] - pref[i + 1];
                            if drift > upd_jump_cap {
                                prune_jump = true;
                            }
                        }
                    }
                    if !prune_jump && tensor_class == TensorClass::V {
                        if let (Some(si), Some(sj)) =
                            (smap.get(&step_ids[i]), smap.get(&step_ids[j]))
                        {
                            if (si.flags & SUMMARY_FLAG_HAS_V) != 0
                                && (sj.flags & SUMMARY_FLAG_HAS_V) != 0
                                && v_hist_tv_distance(&si.v_hist, &sj.v_hist) > 0.35
                            {
                                prune_jump = true;
                            }
                        }
                    }
                    if prune_jump {
                        continue;
                    }
                }
            }
            parents[j].push(i);
        }
    }
    parents
}

fn verify_raw_derived_block_crc(raw_block: &[u8]) -> Result<()> {
    let (hdr, hdr_len) = BlockHeader::decode(raw_block)?;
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
    Ok(())
}

impl SeriesStore {
    /// Post-training variable-length Skip-Tree reorganization over an existing [`SeriesStore`].
    ///
    /// Flushes any pending WAL steps, leaves existing `AnalyticsOnly` segments untouched, preserves
    /// `SEC_SUMMARY`, `SEC_VIEW`, and `SEC_SMALL` on all `Full` steps, rewrites exact `CKBK` chains
    /// into 100% step-contiguous `BATCH_ID_UNPARTITIONED` segments, updates `manifest.max_chain_depth`,
    /// drops old `Arc<SegmentReader>` handles prior to `unlink`, and primes subsequent online ingestion
    /// to open a fresh `batch_id` with a 100% Keyframe barrier.
    pub fn optimize_chains(&self, config: OptimizeConfig) -> Result<OptimizeReport> {
        config.validate()?;
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        self.flush_with_write_state(&mut ws)?;

        let (
            full_steps,
            preserved_analytics_steps,
            analytics_metas,
            old_full_seg_ids,
            old_full_paths,
            bytes_before,
            mut next_manifest,
        ) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            let fsteps = st.step_ids();
            let a_count = st.analytics_only_locs.len();
            let mut a_metas = Vec::new();
            let mut f_seg_ids = BTreeSet::new();
            let mut f_paths = Vec::new();
            let mut b_before = 0u64;
            for meta in &st.manifest.segments {
                match meta.tier_state {
                    SegmentTierState::AnalyticsOnly => a_metas.push(meta.clone()),
                    SegmentTierState::Full => {
                        b_before = b_before.saturating_add(meta.file_len);
                        f_seg_ids.insert(meta.segment_id);
                        if let Some(seg) = st.segments.get(&meta.segment_id) {
                            f_paths.push(seg.path().to_path_buf());
                        }
                    }
                }
            }
            (
                fsteps,
                a_count,
                a_metas,
                f_seg_ids,
                f_paths,
                b_before,
                st.manifest.clone(),
            )
        };

        if full_steps.is_empty() {
            return Ok(OptimizeReport {
                optimized_steps: 0,
                preserved_analytics_steps,
                ..Default::default()
            });
        }

        let tmp_guard = TempDirGuard::create(&self.dir)?;
        let mut bucket_pool =
            BucketWriterPool::new(tmp_guard.path.clone(), config.max_open_bucket_fds);
        let mut pending_by_step: BTreeMap<u64, StepPendingRecords> = full_steps
            .iter()
            .map(|&sid| (sid, StepPendingRecords::default()))
            .collect();

        let mut report = OptimizeReport {
            optimized_steps: full_steps.len(),
            preserved_analytics_steps,
            bytes_before,
            ..Default::default()
        };

        // Preload `SEC_SUMMARY` records across `full_steps` in O(1) (1 `pread` per segment) for Skip-Tree jump pruning.
        let (summaries_by_master_name, step_ordinals_map, runs_by_tid) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            let all_hist = st.analytics_step_ids();
            let ord_map: HashMap<u64, u64> = all_hist
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, i as u64))
                .collect();

            let mut sum_by_name: HashMap<String, HashMap<u64, TensorSummary>> = HashMap::new();
            for (&seg_id, seg) in &st.segments {
                if !old_full_seg_ids.contains(&seg_id) {
                    continue;
                }
                if !seg.index().summaries.is_empty() {
                    let (sec_off, sec_bytes) = seg.read_summary_section()?;
                    for se in &seg.index().summaries {
                        let rel = (se.file_offset - sec_off) as usize;
                        let end = rel + (se.total_len as usize);
                        if let Some(slice) = sec_bytes.get(rel..end) {
                            if let Ok(ts) = TensorSummary::decode(slice) {
                                if let Some(schema) = st.manifest.tensor_by_id(se.tensor_id) {
                                    sum_by_name
                                        .entry(schema.name.clone())
                                        .or_default()
                                        .insert(se.step_id, ts);
                                }
                            }
                        }
                    }
                }
            }

            // Group exact block occurrences by `tensor_id` in ascending `step_id` order.
            let mut by_tid: BTreeMap<u32, Vec<(u64, SegBlockEntry, StepLoc)>> = BTreeMap::new();
            for &sid in &full_steps {
                let (blocks, loc) = st.step_blocks(sid)?;
                for b in blocks {
                    by_tid.entry(b.tensor_id).or_default().push((sid, b, loc));
                }
            }
            (sum_by_name, ord_map, by_tid)
        };

        let zstd_level = i32::from(next_manifest.exact_zstd_level);
        let mut copy_buf = vec![0u8; STREAM_COPY_BUF_BYTES];

        // Process strictly Tensor-Major: one `tensor_id` at a time!
        for (tid, occurrences) in runs_by_tid {
            let schema = next_manifest
                .tensor_by_id(tid)
                .ok_or_else(|| ChronosError::CorruptBlock(format!("unknown tensor_id {tid}")))?
                .clone();
            let target_sec = if is_weights_section_class(schema.tensor_class) {
                SEC_WEIGHTS
            } else {
                SEC_OPTIMIZER
            };
            let n_elems = schema.n_elems()?;
            let raw_byte_len = schema.byte_len()?;

            // Separate `DERIVED_RNE` occurrences (copied raw after CRC32C check) from chunked standard occurrences.
            let mut chunked_occ: Vec<(u64, SegBlockEntry, StepLoc)> =
                Vec::with_capacity(occurrences.len());
            {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                for (sid, entry, loc) in occurrences {
                    if schema.tensor_class == TensorClass::Derived {
                        let (hdr, _) =
                            st.read_header_probe(loc, entry.file_offset, entry.total_len)?;
                        if hdr.derived_rule != DerivedRule::None {
                            let mut raw_blk =
                                st.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
                            verify_raw_derived_block_crc(&raw_blk)?;
                            let (rel_off, len_u64) =
                                bucket_pool.append_bytes(sid, target_sec, &raw_blk)?;
                            raw_blk.clear();
                            let slot = pending_by_step.get_mut(&sid).unwrap();
                            slot.weights.push(PendingBucketBlock {
                                tensor_id: tid,
                                tensor_class: TensorClass::Derived,
                                pred_mode: PredMode::None,
                                chain_depth: 0,
                                ref_step_id: 0,
                                rel_offset: rel_off,
                                total_len: len_u64,
                            });
                            report.reused_raw_blocks += 1;
                            continue;
                        }
                    }
                    chunked_occ.push((sid, entry, loc));
                }
            }

            if chunked_occ.is_empty() {
                continue;
            }
            report.optimized_tensors += 1;
            let run_sids: Vec<u64> = chunked_occ.iter().map(|(s, _, _)| *s).collect();
            let sid_to_idx: HashMap<u64, usize> = run_sids
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, i))
                .collect();
            let m_steps = run_sids.len();

            if n_elems == 0 {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                for &(sid, ref entry, loc) in &chunked_occ {
                    if entry.pred_mode == PredMode::None {
                        let mut raw_blk =
                            st.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
                        verify_and_patch_raw_block_header(&mut raw_blk, PredMode::None, 0, 0)?;
                        let (rel_off, len_u64) =
                            bucket_pool.append_bytes(sid, target_sec, &raw_blk)?;
                        let list = if target_sec == SEC_WEIGHTS {
                            &mut pending_by_step.get_mut(&sid).unwrap().weights
                        } else {
                            &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                        };
                        list.push(PendingBucketBlock {
                            tensor_id: tid,
                            tensor_class: schema.tensor_class,
                            pred_mode: PredMode::None,
                            chain_depth: 0,
                            ref_step_id: 0,
                            rel_offset: rel_off,
                            total_len: len_u64,
                        });
                        report.reused_raw_blocks += 1;
                    } else {
                        let cfg = EncodeConfig::baseline(
                            tid,
                            sid,
                            schema.tensor_class,
                            schema.dtype,
                            zstd_level,
                        );
                        let blk = encode_block(&[], None, &cfg, None)?;
                        let (rel_off, len_u64) = bucket_pool.append_bytes(sid, target_sec, &blk)?;
                        let list = if target_sec == SEC_WEIGHTS {
                            &mut pending_by_step.get_mut(&sid).unwrap().weights
                        } else {
                            &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                        };
                        list.push(PendingBucketBlock {
                            tensor_id: tid,
                            tensor_class: schema.tensor_class,
                            pred_mode: PredMode::None,
                            chain_depth: 0,
                            ref_step_id: 0,
                            rel_offset: rel_off,
                            total_len: len_u64,
                        });
                        report.reencoded_blocks += 1;
                    }
                }
                continue;
            }

            let chunk_counts = chunk_counts_for_elems(n_elems)?;
            let n_chunks = chunk_counts.len();
            let elem_size = schema.dtype.byte_size();
            let seed_base =
                xxh3_64(schema.name.as_bytes()) ^ (u64::from(tid) << 32) ^ (schema.tensor_class as u64);

            // 1. Build Skip-Tree candidate parents + O(1) `SEC_SUMMARY` jump pruning.
            let cand_parents = build_candidate_parents(
                &run_sids,
                schema.tensor_class,
                summaries_by_master_name.get(&schema.name),
                &step_ordinals_map,
            );

            // 2. Adaptive Stratified Sampling (`8 -> 16` stripes) decoding ONLY sampled chunks across `TensorForestPlan`!
            let k0 = 8.min(n_chunks);
            let mut stripes = build_stratified_stripes(&chunk_counts, elem_size, k0, seed_base);
            let mut sampled_chunks_per_step: Vec<HashMap<usize, Vec<u8>>> =
                (0..m_steps).map(|_| HashMap::new()).collect();

            {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                let decode_sampled_set =
                    |needed: &[usize],
                     dest: &mut [HashMap<usize, Vec<u8>>]|
                     -> Result<()> {
                        let unique_c: BTreeSet<usize> = needed
                            .iter()
                            .copied()
                            .filter(|c| !dest[0].contains_key(c))
                            .collect();
                        if unique_c.is_empty() {
                            return Ok(());
                        }
                        let plan = st.build_tensor_forest_plan(
                            &schema.name,
                            schema.tensor_class,
                            &run_sids,
                            None,
                        )?;
                        match plan {
                            TensorForestPlan::Chunked { .. } => {
                                for c_idx in unique_c {
                                    let spans = plan.prefetch_batch_spans(c_idx, c_idx + 1)?;
                                    plan.decode_chunk_forest_from_spans(
                                        c_idx,
                                        &spans,
                                        None,
                                        |tb, raw_buf| {
                                            let t_idx = tb.target_idx();
                                            if let TargetBinding::Direct { .. } = tb {
                                                dest[t_idx].insert(c_idx, raw_buf.to_vec());
                                            }
                                            Ok(())
                                        },
                                    )?;
                                }
                            }
                            _ => {
                                let mut memo = HashMap::new();
                                for (t_idx, &sid) in run_sids.iter().enumerate() {
                                    let full = st.decode_block_cached(
                                        sid,
                                        tid,
                                        schema.tensor_class,
                                        &mut memo,
                                    )?;
                                    let mut cur_off = 0usize;
                                    for (ci, &cnt) in chunk_counts.iter().enumerate() {
                                        let cb = (cnt as usize) * elem_size;
                                        if unique_c.contains(&ci) {
                                            dest[t_idx]
                                                .insert(ci, full[cur_off..cur_off + cb].to_vec());
                                        }
                                        cur_off += cb;
                                    }
                                }
                            }
                        }
                        Ok(())
                    };

                let init_c: Vec<usize> = stripes.iter().map(|s| s.chunk_idx).collect();
                decode_sampled_set(&init_c, &mut sampled_chunks_per_step)?;

                if n_chunks > 8 {
                    let (_, ratios0) = estimate_block_bytes_from_stripes(
                        &stripes,
                        &sampled_chunks_per_step[0],
                        None,
                        schema.dtype,
                        PredMode::None,
                        zstd_level,
                        n_chunks,
                    )?;
                    let (_, ratios_mid) = estimate_block_bytes_from_stripes(
                        &stripes,
                        &sampled_chunks_per_step[m_steps / 2],
                        None,
                        schema.dtype,
                        PredMode::None,
                        zstd_level,
                        n_chunks,
                    )?;
                    if should_upgrade_stripes_to_16(&ratios0)
                        || should_upgrade_stripes_to_16(&ratios_mid)
                    {
                        stripes = build_stratified_stripes(
                            &chunk_counts,
                            elem_size,
                            16.min(n_chunks),
                            seed_base ^ 0x517C_C1B7_2722_0A95,
                        );
                        let ext_c: Vec<usize> = stripes.iter().map(|s| s.chunk_idx).collect();
                        decode_sampled_set(&ext_c, &mut sampled_chunks_per_step)?;
                    }
                }
            }

            // Evaluate uncalibrated KF & candidate Delta sizes + separate `beta_KF` / `beta_Delta` calibration!
            let mut raw_est_kf = vec![0.0_f64; m_steps];
            for t in 0..m_steps {
                let (est, _) = estimate_block_bytes_from_stripes(
                    &stripes,
                    &sampled_chunks_per_step[t],
                    None,
                    schema.dtype,
                    PredMode::None,
                    zstd_level,
                    n_chunks,
                )?;
                raw_est_kf[t] = est;
            }

            let mut actual_kf_sum = 0.0_f64;
            let mut est_kf_sum = 0.0_f64;
            let mut actual_delta_sum = 0.0_f64;
            let mut est_delta_sum = 0.0_f64;

            let mut raw_est_deltas: Vec<HashMap<usize, f64>> =
                (0..m_steps).map(|_| HashMap::new()).collect();
            for j in 1..m_steps {
                for &i in &cand_parents[j] {
                    let pm = if j == i + 1 {
                        PredMode::SubPrev
                    } else {
                        PredMode::SubKeyframe
                    };
                    let (est_d, _) = estimate_block_bytes_from_stripes(
                        &stripes,
                        &sampled_chunks_per_step[j],
                        Some(&sampled_chunks_per_step[i]),
                        schema.dtype,
                        pm,
                        zstd_level,
                        n_chunks,
                    )?;
                    raw_est_deltas[i].insert(j, est_d);
                }
            }

            for (t, (_, entry, _)) in chunked_occ.iter().enumerate() {
                if entry.pred_mode == PredMode::None {
                    actual_kf_sum += entry.total_len as f64;
                    est_kf_sum += raw_est_kf[t];
                } else if let Some(&p_idx) = sid_to_idx.get(&entry.ref_step_id) {
                    if p_idx < t {
                        let est_d = if let Some(&cached_est) = raw_est_deltas[p_idx].get(&t) {
                            cached_est
                        } else {
                            let (e, _) = estimate_block_bytes_from_stripes(
                                &stripes,
                                &sampled_chunks_per_step[t],
                                Some(&sampled_chunks_per_step[p_idx]),
                                schema.dtype,
                                entry.pred_mode,
                                zstd_level,
                                n_chunks,
                            )?;
                            e
                        };
                        actual_delta_sum += entry.total_len as f64;
                        est_delta_sum += est_d;
                    }
                }
            }
            drop(sampled_chunks_per_step);

            let beta_kf = if est_kf_sum > 0.0 {
                (actual_kf_sum / est_kf_sum).clamp(0.5, 2.0)
            } else {
                1.0
            };
            let beta_delta = if est_delta_sum > 0.0 {
                (actual_delta_sum / est_delta_sum).clamp(0.5, 2.0)
            } else {
                1.0
            };

            let mut kf_bytes = vec![84u64; m_steps];
            for (t, (_, entry, _)) in chunked_occ.iter().enumerate() {
                kf_bytes[t] = if entry.pred_mode == PredMode::None {
                    entry.total_len.max(84)
                } else {
                    ((raw_est_kf[t] * beta_kf).round() as u64).max(84)
                };
            }

            let mut forward_edges: Vec<Vec<(usize, u64)>> =
                (0..m_steps).map(|_| Vec::new()).collect();
            for j in 1..m_steps {
                let entry_j = &chunked_occ[j].1;
                for &i in &cand_parents[j] {
                    let cal_d = if entry_j.pred_mode != PredMode::None
                        && entry_j.ref_step_id == run_sids[i]
                    {
                        entry_j.total_len.max(84)
                    } else {
                        let raw_d = raw_est_deltas[i][&j];
                        ((raw_d * beta_delta).round() as u64).max(84)
                    };
                    forward_edges[i].push((j, cal_d));
                }
            }
            for list in &mut forward_edges {
                list.sort_unstable_by_key(|&(child, _)| child);
            }

            // 3. Solve 3D-Pareto Interval DP + Kneedle!
            let plan = optimize_topology_plan(&kf_bytes, &forward_edges, &config);
            for pe in &plan {
                if pe.chain_depth > report.selected_max_depth {
                    report.selected_max_depth = pe.chain_depth;
                }
            }

            // 4. Determine raw on-disk block reuse (`can_reuse_raw[t]`) and Bélády `rem_uses[t]`!
            let mut can_reuse_raw = vec![false; m_steps];
            {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                for (t, &(_, ref entry, loc)) in chunked_occ.iter().enumerate() {
                    let pe = plan[t];
                    let same_ref = match pe.parent_idx {
                        None => entry.pred_mode == PredMode::None,
                        Some(p_idx) => {
                            entry.pred_mode != PredMode::None && entry.ref_step_id == run_sids[p_idx]
                        }
                    };
                    if same_ref {
                        let (hdr, hdr_len) =
                            st.read_header_probe(loc, entry.file_offset, entry.total_len)?;
                        if (hdr.flags & BLOCK_FLAG_HAS_DICT) == 0
                            && hdr_len == BLOCK_HEADER_LEN_V2 as usize
                        {
                            can_reuse_raw[t] = true;
                        }
                    }
                }
            }

            let mut rem_uses = vec![0usize; m_steps];
            for t in 0..m_steps {
                if !can_reuse_raw[t] {
                    if let Some(p_idx) = plan[t].parent_idx {
                        rem_uses[p_idx] += 1;
                    }
                }
            }

            // First copy/patch all `can_reuse_raw[t]` blocks directly into their `(step_id, section)` buckets!
            {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                for t in 0..m_steps {
                    if !can_reuse_raw[t] {
                        continue;
                    }
                    let (sid, ref entry, loc) = chunked_occ[t];
                    let pe = plan[t];
                    let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                    let mut raw_blk =
                        st.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
                    let needs_patch = entry.pred_mode != pe.pred_mode
                        || entry.chain_depth != pe.chain_depth;
                    verify_and_patch_raw_block_header(
                        &mut raw_blk,
                        pe.pred_mode,
                        pe.chain_depth,
                        new_ref,
                    )?;
                    if needs_patch {
                        report.patched_header_blocks += 1;
                    }
                    report.reused_raw_blocks += 1;
                    let (rel_off, len_u64) =
                        bucket_pool.append_bytes(sid, target_sec, &raw_blk)?;
                    let list = if target_sec == SEC_WEIGHTS {
                        &mut pending_by_step.get_mut(&sid).unwrap().weights
                    } else {
                        &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                    };
                    list.push(PendingBucketBlock {
                        tensor_id: tid,
                        tensor_class: schema.tensor_class,
                        pred_mode: pe.pred_mode,
                        chain_depth: pe.chain_depth,
                        ref_step_id: new_ref,
                        rel_offset: rel_off,
                        total_len: len_u64,
                    });
                }
            }

            let any_reencode = can_reuse_raw.iter().any(|&r| !r);
            if !any_reencode {
                continue;
            }

            // Indices `t` that need their raw bytes materialized (either to re-encode `t` itself, or as Bélády parent of a re-encoded child!).
            let needed_indices: Vec<usize> = (0..m_steps)
                .filter(|&t| !can_reuse_raw[t] || rem_uses[t] > 0)
                .collect();
            let needed_sids: Vec<u64> = needed_indices.iter().map(|&t| run_sids[t]).collect();
            let can_chunk_forest = if raw_byte_len > config.stripe_threshold_bytes && n_chunks > 1 {
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;
                matches!(
                    st.build_tensor_forest_plan(&schema.name, schema.tensor_class, &needed_sids, None)?,
                    TensorForestPlan::Chunked { .. }
                )
            } else {
                false
            };
            let use_striping =
                raw_byte_len > config.stripe_threshold_bytes && n_chunks > 1 && can_chunk_forest;

            if !use_striping {
                // Standard Tensor-Major Bélády materialization for `<= 256 MiB` tensor:
                // Decode needed steps of THIS single tensor, encode in topological order, and evict immediately when `rem_uses[p] == 0`!
                let mut active_ancestors: HashMap<usize, Vec<u8>> = HashMap::new();
                let st = self.state.read().map_err(|_| {
                    ChronosError::InvalidState("state lock poisoned".to_string())
                })?;

                // Group into epochs or decode step-by-step with bounded memo so we never hold all steps at once!
                let mut disk_decode_memo: HashMap<(u64, u32, TensorClass), Vec<u8>> = HashMap::new();
                let mut curr_disk_root: Option<u64> = None;

                for t in 0..m_steps {
                    let need_self = !can_reuse_raw[t];
                    let need_as_parent = rem_uses[t] > 0;
                    if !need_self && !need_as_parent {
                        continue;
                    }
                    let sid = run_sids[t];
                    // Clear `disk_decode_memo` whenever on-disk chain resets to a new keyframe so memo stays bounded by 1 chain!
                    if chunked_occ[t].1.pred_mode == PredMode::None
                        && curr_disk_root != Some(sid)
                    {
                        disk_decode_memo.clear();
                        curr_disk_root = Some(sid);
                    }
                    let raw_t = st.decode_block_cached(
                        sid,
                        tid,
                        schema.tensor_class,
                        &mut disk_decode_memo,
                    )?;

                    if need_self {
                        let pe = plan[t];
                        let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                        let ref_slice = match pe.parent_idx {
                            None => None,
                            Some(p_idx) => Some(
                                active_ancestors
                                    .get(&p_idx)
                                    .ok_or_else(|| {
                                        ChronosError::InvalidState(format!(
                                            "missing Bélády ancestor {p_idx} for step index {t}"
                                        ))
                                    })?
                                    .as_slice(),
                            ),
                        };
                        let mut enc_cfg = EncodeConfig::baseline(
                            tid,
                            sid,
                            schema.tensor_class,
                            schema.dtype,
                            zstd_level,
                        );
                        enc_cfg.pred_mode = pe.pred_mode;
                        enc_cfg.transform_mode = default_transform_mode(schema.dtype, pe.pred_mode);
                        enc_cfg.chain_depth = pe.chain_depth;
                        enc_cfg.ref_step_id = new_ref;
                        let encoded_blk = encode_block(&raw_t, ref_slice, &enc_cfg, None)?;
                        let (rel_off, len_u64) =
                            bucket_pool.append_bytes(sid, target_sec, &encoded_blk)?;
                        let list = if target_sec == SEC_WEIGHTS {
                            &mut pending_by_step.get_mut(&sid).unwrap().weights
                        } else {
                            &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                        };
                        list.push(PendingBucketBlock {
                            tensor_id: tid,
                            tensor_class: schema.tensor_class,
                            pred_mode: pe.pred_mode,
                            chain_depth: pe.chain_depth,
                            ref_step_id: new_ref,
                            rel_offset: rel_off,
                            total_len: len_u64,
                        });
                        report.reencoded_blocks += 1;

                        // Bélády optimal immediate eviction of parent once its last child is encoded!
                        if let Some(p_idx) = pe.parent_idx {
                            rem_uses[p_idx] = rem_uses[p_idx].saturating_sub(1);
                            if rem_uses[p_idx] == 0 {
                                active_ancestors.remove(&p_idx);
                            }
                        }
                    }

                    if rem_uses[t] > 0 {
                        active_ancestors.insert(t, raw_t);
                    }
                }
            } else {
                // Epoch-bounded Horizontal Chunk-Striping (`> stripe_threshold_bytes`, default `256 MiB`):
                // Partition `0..m_steps` at planned keyframe roots `[r0..=r_end]` (`<= max_epoch_steps <= 64`)
                // so peak stripe buffer RAM is `O(stripe_chunk_bytes)` (never `O(m_steps * 64 MiB)`), and
                // `.part` writes flow through `BucketWriterPool` so total open FDs stay `<= max_open_bucket_fds`!
                report.striped_tensors += 1;
                let chunk_raw_bytes_max = (DEFAULT_CHUNK_ELEMS as usize).saturating_mul(elem_size).max(1);

                for (r0, r_end) in partition_plan_epochs(&plan) {
                    if (r0..=r_end).all(|t| can_reuse_raw[t]) {
                        continue;
                    }
                    let epoch_needed: Vec<usize> = (r0..=r_end)
                        .filter(|&t| !can_reuse_raw[t] || rem_uses[t] > 0)
                        .collect();
                    let epoch_needed_sids: Vec<u64> =
                        epoch_needed.iter().map(|&t| run_sids[t]).collect();
                    let epoch_ram_budget = config
                        .stripe_chunk_bytes
                        .saturating_mul(4)
                        .max(config.stripe_chunk_bytes);
                    let per_step_stripe_cap =
                        (epoch_ram_budget / epoch_needed.len().max(1)).max(chunk_raw_bytes_max);
                    let effective_stripe_bytes =
                        config.stripe_chunk_bytes.min(per_step_stripe_cap);
                    let chunks_per_stripe = (effective_stripe_bytes / chunk_raw_bytes_max)
                        .max(1)
                        .min(n_chunks);

                    let mut builders: HashMap<usize, StripedBlockBuilder> = HashMap::new();
                    for t in r0..=r_end {
                        if !can_reuse_raw[t] {
                            let pe = plan[t];
                            let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                            builders.insert(
                                t,
                                StripedBlockBuilder::new(
                                    tid,
                                    run_sids[t],
                                    schema.tensor_class,
                                    schema.dtype,
                                    pe.pred_mode,
                                    pe.chain_depth,
                                    new_ref,
                                    zstd_level,
                                    n_chunks,
                                    n_elems,
                                ),
                            );
                        }
                    }

                    {
                        let st = self.state.read().map_err(|_| {
                            ChronosError::InvalidState("state lock poisoned".to_string())
                        })?;
                        let forest = st.build_tensor_forest_plan(
                            &schema.name,
                            schema.tensor_class,
                            &epoch_needed_sids,
                            None,
                        )?;
                        let TensorForestPlan::Chunked { .. } = forest else {
                            return Err(ChronosError::InvalidState(
                                "expected Chunked TensorForestPlan for striped multi-chunk tensor"
                                    .to_string(),
                            ));
                        };

                        for c_start in (0..n_chunks).step_by(chunks_per_stripe) {
                            let c_end = (c_start + chunks_per_stripe).min(n_chunks);
                            let stripe_counts = &chunk_counts[c_start..c_end];
                            let mut stripe_byte_starts = Vec::with_capacity(c_end - c_start + 1);
                            let mut stripe_total_bytes = 0usize;
                            for &cnt in stripe_counts {
                                stripe_byte_starts.push(stripe_total_bytes);
                                stripe_total_bytes += (cnt as usize) * elem_size;
                            }
                            stripe_byte_starts.push(stripe_total_bytes);

                            let spans = forest.prefetch_batch_spans(c_start, c_end)?;
                            let n_needed = epoch_needed.len();
                            let mut stripe_bufs: Vec<Vec<u8>> =
                                (0..n_needed).map(|_| vec![0u8; stripe_total_bytes]).collect();
                            {
                                let mut tails: Vec<&mut [u8]> = stripe_bufs
                                    .iter_mut()
                                    .map(|b| b.as_mut_slice())
                                    .collect();
                                let mut per_chunk_dsts: Vec<Vec<&mut [u8]>> =
                                    Vec::with_capacity(c_end - c_start);
                                for local_ci in 0..(c_end - c_start) {
                                    let cb = stripe_byte_starts[local_ci + 1]
                                        - stripe_byte_starts[local_ci];
                                    let mut dsts = Vec::with_capacity(n_needed);
                                    for tail in &mut tails {
                                        let (h, r) = std::mem::take(tail).split_at_mut(cb);
                                        dsts.push(h);
                                        *tail = r;
                                    }
                                    per_chunk_dsts.push(dsts);
                                }

                                (c_start..c_end)
                                    .into_par_iter()
                                    .zip(per_chunk_dsts.into_par_iter())
                                    .try_for_each(|(c_idx, mut dsts)| -> Result<()> {
                                        forest.decode_chunk_forest_from_spans(
                                            c_idx,
                                            &spans,
                                            None,
                                            |tb, raw_buf| {
                                                let t_pos = tb.target_idx();
                                                dsts[t_pos].copy_from_slice(raw_buf);
                                                Ok(())
                                            },
                                        )
                                    })?;
                            }

                            let mut stripe_by_t: HashMap<usize, Vec<u8>> = epoch_needed
                                .iter()
                                .copied()
                                .zip(stripe_bufs)
                                .collect();
                            let mut stripe_rem: Vec<usize> =
                                rem_uses[r0..=r_end].to_vec();
                            let mut active_stripe_anc: HashMap<usize, Vec<u8>> = HashMap::new();

                            for t in r0..=r_end {
                                let Some(raw_stripe_t) = stripe_by_t.remove(&t) else {
                                    continue;
                                };
                                if !can_reuse_raw[t] {
                                    let pe = plan[t];
                                    let ref_slice = match pe.parent_idx {
                                        None => None,
                                        Some(p_idx) => Some(
                                            active_stripe_anc
                                                .get(&p_idx)
                                                .ok_or_else(|| {
                                                    ChronosError::InvalidState(
                                                        "missing striped Bélády ancestor"
                                                            .to_string(),
                                                    )
                                                })?
                                                .as_slice(),
                                        ),
                                    };
                                    builders.get_mut(&t).unwrap().append_stripe(
                                        &mut bucket_pool,
                                        &raw_stripe_t,
                                        ref_slice,
                                        stripe_counts,
                                    )?;
                                    if let Some(p_idx) = pe.parent_idx {
                                        let p_rel = p_idx - r0;
                                        stripe_rem[p_rel] = stripe_rem[p_rel].saturating_sub(1);
                                        if stripe_rem[p_rel] == 0 {
                                            active_stripe_anc.remove(&p_idx);
                                        }
                                    }
                                }
                                if stripe_rem[t - r0] > 0 {
                                    active_stripe_anc.insert(t, raw_stripe_t);
                                }
                            }
                        }
                    }

                    // Finalize this epoch's `.part` files into `(step_id, section)` buckets immediately!
                    let mut ordered_builders: Vec<(usize, StripedBlockBuilder)> =
                        builders.into_iter().collect();
                    ordered_builders.sort_unstable_by_key(|(t, _)| *t);
                    for (t, builder) in ordered_builders {
                        let sid = run_sids[t];
                        let pe = plan[t];
                        let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                        let (rel_off, len_u64) =
                            builder.finish_into_bucket(&mut bucket_pool, target_sec, &mut copy_buf)?;
                        let list = if target_sec == SEC_WEIGHTS {
                            &mut pending_by_step.get_mut(&sid).unwrap().weights
                        } else {
                            &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                        };
                        list.push(PendingBucketBlock {
                            tensor_id: tid,
                            tensor_class: schema.tensor_class,
                            pred_mode: pe.pred_mode,
                            chain_depth: pe.chain_depth,
                            ref_step_id: new_ref,
                            rel_offset: rel_off,
                            total_len: len_u64,
                        });
                        report.reencoded_blocks += 1;
                    }
                }
            }
        }

        report.peak_open_bucket_fds = bucket_pool.peak_open_fds;
        bucket_pool.close_all()?;

        // 5. Assemble unified `CKSG` v3 segments (`batch_id = BATCH_ID_UNPARTITIONED`, 100% step-contiguous)!
        let seg_steps_cap = next_manifest.segment_steps.max(1) as usize;
        let seg_bytes_cap = next_manifest.segment_max_bytes.max(1);
        let mut step_groups: Vec<Vec<u64>> = Vec::new();
        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            let mut cur_group: Vec<u64> = Vec::new();
            let mut cur_bytes: u64 = 0;
            for &sid in &full_steps {
                let mut step_est = 0u64;
                if let Some((_, len)) = bucket_pool.bucket_info(sid, SEC_WEIGHTS) {
                    step_est = step_est.saturating_add(*len);
                }
                if let Some((_, len)) = bucket_pool.bucket_info(sid, SEC_OPTIMIZER) {
                    step_est = step_est.saturating_add(*len);
                }
                if let Ok((sums, _)) = st.step_summaries_any(sid) {
                    step_est = step_est.saturating_add(sums.iter().map(|s| s.total_len).sum::<u64>());
                }
                if let Ok((views, _)) = st.step_views_any(sid) {
                    step_est =
                        step_est.saturating_add(views.iter().map(|v| v.total_len).sum::<u64>());
                }
                if let Ok((smalls, _)) = st.step_smalls(sid) {
                    step_est =
                        step_est.saturating_add(smalls.iter().map(|s| s.total_len).sum::<u64>());
                }

                if !cur_group.is_empty()
                    && (cur_group.len() >= seg_steps_cap
                        || cur_bytes.saturating_add(step_est) > seg_bytes_cap)
                {
                    step_groups.push(std::mem::take(&mut cur_group));
                    cur_bytes = 0;
                }
                cur_group.push(sid);
                cur_bytes = cur_bytes.saturating_add(step_est);
            }
            if !cur_group.is_empty() {
                step_groups.push(cur_group);
            }
        }

        let mut next_seg_id = next_manifest.next_segment_id();
        // Declared BEFORE `new_readers` so on unwind `new_readers` closes FDs first before `seg_rollback` unlinks!
        let mut seg_rollback = CreatedSegmentsRollbackGuard::new();
        let mut new_metas: Vec<SegmentMeta> = Vec::with_capacity(step_groups.len());
        let mut new_readers: Vec<(u32, Arc<SegmentReader>)> = Vec::with_capacity(step_groups.len());

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for group in &step_groups {
                let seg_id = next_seg_id;
                next_seg_id = next_seg_id.checked_add(1).ok_or_else(|| {
                    ChronosError::InvalidState("segment_id space exhausted".to_string())
                })?;
                let mut writer = CompactedSegmentWriter::create(&self.dir, seg_id)?;

                // Section 0: SEC_SUMMARY (copied intact from existing `Full` segments)
                for &sid in group {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        return Err(ChronosError::InvalidState(
                            "expected flushed segment step".to_string(),
                        ));
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut sums = src_seg.step_summaries(sid);
                    sums.sort_by_key(|s| s.tensor_id);
                    for s in sums {
                        writer.copy_summary(src_seg.file(), s)?;
                    }
                }

                // Section 1 (`SEC_WEIGHTS`) & Section 2 (`SEC_OPTIMIZER`): 100% step-contiguous sequential stream from buckets!
                for (sec_idx, is_weights) in [(SEC_WEIGHTS, true), (SEC_OPTIMIZER, false)] {
                    for &sid in group {
                        if let Some((b_path, b_len)) = bucket_pool.bucket_info(sid, sec_idx) {
                            if *b_len > 0 {
                                let bf = File::open(b_path)?;
                                let base_off = writer.copy_file_range(sec_idx, &bf, 0, *b_len)?;
                                let recs = if is_weights {
                                    &pending_by_step[&sid].weights
                                } else {
                                    &pending_by_step[&sid].optimizer
                                };
                                for blk in recs {
                                    writer.push_block_entry(SegBlockEntry {
                                        step_id: sid,
                                        tensor_id: blk.tensor_id,
                                        tensor_class: blk.tensor_class,
                                        pred_mode: blk.pred_mode,
                                        chain_depth: blk.chain_depth,
                                        ref_step_id: blk.ref_step_id,
                                        file_offset: base_off + blk.rel_offset,
                                        total_len: blk.total_len,
                                    });
                                }
                            }
                        }
                    }
                }

                // Section 3: SEC_VIEW (copied intact from existing `Full` segments)
                for &sid in group {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut views = src_seg.step_views(sid);
                    views.sort_by_key(|v| v.tensor_id);
                    for v in views {
                        writer.copy_view(src_seg.file(), v)?;
                    }
                }

                // Section 4: SEC_SMALL (copied intact from existing `Full` segments)
                for &sid in group {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut smalls = src_seg.step_smalls(sid);
                    smalls.sort_by(|a, b| a.name.cmp(&b.name));
                    for sm in smalls {
                        writer.copy_small(src_seg.file(), sm)?;
                    }
                }

                let first_step = *group.first().unwrap();
                let last_step = *group.last().unwrap();
                let (meta, reader) = writer.finish(
                    first_step,
                    last_step,
                    group.len() as u32,
                    BATCH_ID_UNPARTITIONED,
                    SegmentTierState::Full,
                )?;
                seg_rollback.push(self.dir.join(segment_filename(meta.segment_id)));
                report.bytes_after = report.bytes_after.saturating_add(meta.file_len);
                new_readers.push((meta.segment_id, Arc::new(reader)));
                new_metas.push(meta);
            }
        }

        report.peak_open_bucket_fds = bucket_pool.peak_open_fds;
        drop(bucket_pool);
        drop(tmp_guard);

        // Update `manifest.max_chain_depth = max(manifest.max_chain_depth, config.max_depth)` and
        // reset batch state so any subsequent online training opens a fresh `batch_id` with a 100% Keyframe barrier.
        next_manifest.max_chain_depth = next_manifest.max_chain_depth.max(config.max_depth);
        ws.config.max_chain_depth = next_manifest.max_chain_depth;
        ws.steps_in_batch = 0;
        ws.batch_anchor_step_id = u64::MAX;
        ws.force_next_batch_reset = true;
        ws.ema_needs_reseed = true;
        ws.batch_step_set.clear();
        ws.prev_v_hist.clear();
        ws.prev_nonfinite.clear();

        let mut combined_metas = analytics_metas;
        combined_metas.extend(new_metas);
        combined_metas.sort_by_key(|m| (m.first_step, m.segment_id));
        next_manifest.segments = combined_metas;
        ws.sync_batch_state_to_manifest(&mut next_manifest);
        next_manifest.save_atomic(&self.dir)?;
        seg_rollback.commit();

        let mut retired_readers = Vec::with_capacity(old_full_seg_ids.len());
        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            for seg_id in &old_full_seg_ids {
                if let Some(old_r) = st.segments.remove(seg_id) {
                    retired_readers.push(old_r);
                }
            }
            for (seg_id, reader) in new_readers {
                st.segments.insert(seg_id, reader);
            }
            st.rebuild_step_maps()?;
            ws.pending_summary_rehydrate_step = st.analytics_step_ids().last().copied();
            ws.reset_volatile_caches(&st);
            self.metrics.set_cache_used_bytes(
                ws.exact_prev_cache.used_bytes() as u64,
                ws.view_prev_cache.used_bytes() as u64,
            );
        }
        // Drop old `Arc<SegmentReader>`s strictly BEFORE unlinking old `.seg` files (Windows/POSIX safe).
        drop(retired_readers);
        for old_path in old_full_paths {
            let _ = fs::remove_file(&old_path);
        }
        sync_dir(&self.dir);

        Ok(report)
    }

    /// Creates a new v3 [`SeriesStore`] at `dir` by batch-ingesting an offline series of already-exported
    /// checkpoints using variable-length Skip-Tree DP optimization, Tensor-Major Bélády materialization,
    /// horizontal `> 256 MiB` chunk-striping, and bounded-FD `(step_id, section)` bucketed writers.
    pub fn ingest_offline_series(
        dir: &Path,
        mut series_config: SeriesConfig,
        optimize_config: OptimizeConfig,
        mut steps: Vec<OfflineStepInput>,
    ) -> Result<(Self, OptimizeReport)> {
        optimize_config.validate()?;
        if series_config.segment_steps == 0 {
            return Err(ChronosError::InvalidState(
                "segment_steps must be > 0".to_string(),
            ));
        }
        if series_config.delta_batch_steps == 0 {
            return Err(ChronosError::InvalidState(
                "delta_batch_steps must be >= 1".to_string(),
            ));
        }
        if series_config.auto_prune_keep_steps == Some(0) {
            return Err(ChronosError::InvalidState(
                "auto_prune_keep_steps must be >= 1 when enabled".to_string(),
            ));
        }
        if series_config.max_chain_depth == 0 || series_config.max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "max_chain_depth {} must be in 1..={MAX_CHAIN_DEPTH}",
                series_config.max_chain_depth
            )));
        }
        if series_config.m_max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "m_max_chain_depth {} exceeds MAX_CHAIN_DEPTH={MAX_CHAIN_DEPTH}",
                series_config.m_max_chain_depth
            )));
        }
        if series_config.async_staging_min_avail_pct > 95 {
            return Err(ChronosError::InvalidState(format!(
                "async_staging_min_avail_pct {} exceeds max 95",
                series_config.async_staging_min_avail_pct
            )));
        }
        series_config.view.validate()?;
        if SeriesManifest::manifest_path(dir).exists() {
            return Err(ChronosError::InvalidState(format!(
                "series already exists at {}",
                dir.display()
            )));
        }

        // Sort steps in ascending `step_id` order and reject duplicate `step_id`s.
        steps.sort_by_key(|s| s.step_id);
        for w in steps.windows(2) {
            if w[0].step_id == w[1].step_id {
                return Err(ChronosError::InvalidState(format!(
                    "duplicate step_id {} in ingest_offline_series",
                    w[0].step_id
                )));
            }
        }

        if steps.is_empty() {
            let store = Self::create(dir, series_config)?;
            return Ok((store, OptimizeReport::default()));
        }

        series_config.max_chain_depth = series_config.max_chain_depth.max(optimize_config.max_depth);
        let mut manifest = SeriesManifest::new(
            series_config.segment_steps,
            series_config.max_chain_depth,
            series_config.exact_zstd_level,
            series_config.view,
        )?;
        manifest.delta_batch_steps = series_config.delta_batch_steps;
        manifest.early_batch_reset = series_config.early_batch_reset;
        manifest.auto_prune_keep_steps = series_config.auto_prune_keep_steps;
        manifest.auto_prune_keep_views = series_config.auto_prune_keep_views;
        manifest.m_max_chain_depth = series_config.m_max_chain_depth;
        manifest.min_delta_savings_pct = series_config.min_delta_savings_pct.min(100);
        manifest.max_keyframe_span = series_config.max_keyframe_span;
        manifest.segment_max_bytes = series_config.segment_max_bytes;
        manifest.direct_segment_threshold_bytes = series_config.direct_segment_threshold_bytes;

        fs::create_dir_all(dir)?;
        let tmp_guard = TempDirGuard::create(dir)?;
        let mut bucket_pool =
            BucketWriterPool::new(tmp_guard.path.clone(), optimize_config.max_open_bucket_fds);

        let mut report = OptimizeReport {
            optimized_steps: steps.len(),
            ..Default::default()
        };

        // Validate all step schemas/lengths and group occurrences by `tensor_id`.
        // Also track `(step_idx, name) -> Master entry_idx` and `M`/`V` indices for `SEC_SUMMARY` + `DERIVED_RNE`.
        let mut step_tids: Vec<Vec<u32>> = Vec::with_capacity(steps.len());
        let mut occ_by_tid: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new(); // tid -> Vec<(step_idx, tensor_pos)>
        let mut master_at_step: HashMap<(usize, String), (usize, u32)> = HashMap::new();
        let mut m_at_step: HashMap<(usize, String), usize> = HashMap::new();
        let mut v_at_step: HashMap<(usize, String), usize> = HashMap::new();
        let mut pending_by_step: BTreeMap<u64, StepPendingRecords> = BTreeMap::new();

        for (s_idx, step) in steps.iter().enumerate() {
            pending_by_step.insert(step.step_id, StepPendingRecords::default());
            let mut seen_keys: HashSet<(String, TensorClass)> = HashSet::new();
            let mut tids_for_step = Vec::with_capacity(step.tensors.len());
            for (t_pos, te) in step.tensors.iter().enumerate() {
                if te.name.is_empty() {
                    return Err(ChronosError::InvalidState(
                        "tensor name cannot be empty".to_string(),
                    ));
                }
                if !seen_keys.insert((te.name.clone(), te.tensor_class)) {
                    return Err(ChronosError::InvalidState(format!(
                        "duplicate tensor ({}, {:?}) in offline step {}",
                        te.name, te.tensor_class, step.step_id
                    )));
                }
                let tmp_schema = TensorSchema {
                    tensor_id: 0,
                    tensor_class: te.tensor_class,
                    dtype: te.dtype,
                    shape: te.shape.clone(),
                    name: te.name.clone(),
                };
                let expected_bytes = tmp_schema.byte_len()?;
                if te.source.byte_len() != expected_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "offline tensor '{}' ({:?}) byte_len {} != schema len {expected_bytes}",
                        te.name,
                        te.tensor_class,
                        te.source.byte_len()
                    )));
                }
                report.bytes_before = report.bytes_before.saturating_add(expected_bytes as u64);
                let (tid, _) = manifest.register_or_resolve_tensor(
                    &te.name,
                    te.tensor_class,
                    te.dtype,
                    &te.shape,
                )?;
                tids_for_step.push(tid);
                occ_by_tid.entry(tid).or_default().push((s_idx, t_pos));
                match te.tensor_class {
                    TensorClass::Master => {
                        master_at_step.insert((s_idx, te.name.clone()), (t_pos, tid));
                    }
                    TensorClass::M => {
                        m_at_step.insert((s_idx, te.name.clone()), t_pos);
                    }
                    TensorClass::V => {
                        v_at_step.insert((s_idx, te.name.clone()), t_pos);
                    }
                    _ => {}
                }
            }
            let mut seen_smalls: HashSet<&str> = HashSet::new();
            for sm in &step.small_records {
                if sm.name.is_empty() || sm.name.len() > crate::segment::MAX_SMALL_NAME_BYTES {
                    return Err(ChronosError::InvalidState(format!(
                        "invalid SmallRecord name '{}' at offline step {}",
                        sm.name, step.step_id
                    )));
                }
                if !seen_smalls.insert(sm.name.as_str()) {
                    return Err(ChronosError::InvalidState(format!(
                        "duplicate SmallRecord '{}' at offline step {}",
                        sm.name, step.step_id
                    )));
                }
                report.bytes_before = report.bytes_before.saturating_add(sm.data.len() as u64);
            }
            step_tids.push(tids_for_step);
        }

        // Pre-allocate `SummaryAccumulator` table `(step_idx, master_tid) -> TensorSummary` populated Tensor-Major!
        // Specifically: when processing `M` or `V`, we compute `(MStats / VStats)` per step; when processing `Master`,
        // we compute `SummaryAccumulator` (with previous `Master` step for continuous `upd_norm`/`upd_ratio`),
        // merge `M`/`V` stats when finished, and write `CKSU`!
        let mut partial_summaries: HashMap<(usize, u32), TensorSummary> = HashMap::new();
        let mut pending_m_stats: HashMap<(usize, u32), crate::summary::MStats> = HashMap::new();
        let mut pending_v_stats: HashMap<(usize, u32), crate::summary::VStats> = HashMap::new();

        // Map paired `DERIVED_RNE` occurrences `(step_idx, master_tid) -> Vec<(derived_t_pos, derived_tid, DerivedRule)>`
        // so `DERIVED_RNE` blocks are encoded in the exact same Tensor-Major pass as their `Master`!
        type PairedDerivedList = Vec<(usize, u32, DerivedRule)>;
        let mut paired_derived_by_master: HashMap<(usize, u32), PairedDerivedList> =
            HashMap::new();
        let mut is_paired_derived_occ: HashSet<(usize, usize)> = HashSet::new();
        for (&tid, occs) in &occ_by_tid {
            let schema = manifest.tensor_by_id(tid).unwrap().clone();
            if schema.tensor_class != TensorClass::Derived {
                continue;
            }
            let rule_opt = match schema.dtype {
                DType::BF16 => Some(DerivedRule::RneBf16),
                DType::F16 => Some(DerivedRule::RneFp16),
                _ => None,
            };
            let Some(rule) = rule_opt else {
                continue;
            };
            for &(s_idx, t_pos) in occs {
                if let Some(&(m_pos, m_tid)) = master_at_step.get(&(s_idx, schema.name.clone())) {
                    let m_te = &steps[s_idx].tensors[m_pos];
                    if m_te.dtype == DType::F32 && m_te.shape == schema.shape {
                        paired_derived_by_master
                            .entry((s_idx, m_tid))
                            .or_default()
                            .push((t_pos, tid, rule));
                        is_paired_derived_occ.insert((s_idx, t_pos));
                    }
                }
            }
        }
        let _ = &step_tids;

        let zstd_level = i32::from(manifest.exact_zstd_level);
        let view_cfg = manifest.view_config;
        let mut copy_buf = vec![0u8; STREAM_COPY_BUF_BYTES];

        // Process strictly Tensor-Major across `occ_by_tid`!
        for (tid, occs) in occ_by_tid {
            let schema = manifest.tensor_by_id(tid).unwrap().clone();
            let chunked_occs: Vec<(usize, usize)> = occs
                .into_iter()
                .filter(|pair| !is_paired_derived_occ.contains(pair))
                .collect();
            if chunked_occs.is_empty() {
                continue;
            }

            report.optimized_tensors += 1;
            let target_sec = if is_weights_section_class(schema.tensor_class) {
                SEC_WEIGHTS
            } else {
                SEC_OPTIMIZER
            };
            let n_elems = schema.n_elems()?;
            let n_elems_usize = usize::try_from(n_elems)
                .map_err(|_| ChronosError::CorruptBlock("n_elems overflows usize".to_string()))?;
            let raw_byte_len = schema.byte_len()?;
            let elem_size = schema.dtype.byte_size();
            let run_sids: Vec<u64> = chunked_occs
                .iter()
                .map(|&(s_idx, _)| steps[s_idx].step_id)
                .collect();
            let m_steps = chunked_occs.len();

            if n_elems == 0 {
                for &(s_idx, _) in &chunked_occs {
                    let sid = steps[s_idx].step_id;
                    let cfg = EncodeConfig::baseline(
                        tid,
                        sid,
                        schema.tensor_class,
                        schema.dtype,
                        zstd_level,
                    );
                    let blk = encode_block(&[], None, &cfg, None)?;
                    let (rel_off, len_u64) = bucket_pool.append_bytes(sid, target_sec, &blk)?;
                    let list = if target_sec == SEC_WEIGHTS {
                        &mut pending_by_step.get_mut(&sid).unwrap().weights
                    } else {
                        &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                    };
                    list.push(PendingBucketBlock {
                        tensor_id: tid,
                        tensor_class: schema.tensor_class,
                        pred_mode: PredMode::None,
                        chain_depth: 0,
                        ref_step_id: 0,
                        rel_offset: rel_off,
                        total_len: len_u64,
                    });
                    report.reencoded_blocks += 1;
                    if schema.tensor_class == TensorClass::Master
                        && is_summary_eligible_dtype(schema.dtype)
                    {
                        let mut acc =
                            SummaryAccumulator::from_master(sid, tid, &[], schema.dtype, None)?;
                        if let Some(ms) = pending_m_stats.remove(&(s_idx, tid)) {
                            acc.apply_m_stats(&ms);
                        }
                        if let Some(vs) = pending_v_stats.remove(&(s_idx, tid)) {
                            acc.apply_v_stats(&vs);
                        }
                        partial_summaries.insert((s_idx, tid), acc.finish());
                        if view_cfg.tau_for(schema.dtype).is_some() {
                            let (vbytes, _) = encode_view_unit(
                                tid,
                                sid,
                                None,
                                &[],
                                schema.dtype,
                                None,
                                &view_cfg,
                            )?;
                            let (v_off, v_len) =
                                bucket_pool.append_bytes(sid, SEC_VIEW, &vbytes)?;
                            pending_by_step.get_mut(&sid).unwrap().views.push(
                                PendingBucketView {
                                    tensor_id: tid,
                                    ref_step_id: u64::MAX,
                                    rel_offset: v_off,
                                    total_len: v_len,
                                },
                            );
                        }
                    }
                    if let Some(d_list) = paired_derived_by_master.get(&(s_idx, tid)) {
                        for &(_, d_tid, rule) in d_list {
                            let d_schema = manifest.tensor_by_id(d_tid).unwrap();
                            let mut d_cfg = EncodeConfig::baseline(
                                d_tid,
                                sid,
                                TensorClass::Derived,
                                d_schema.dtype,
                                zstd_level,
                            );
                            d_cfg.derived_rule = rule;
                            d_cfg.transform_mode = TransformMode::DerivedExceptions;
                            d_cfg.codec = Codec::None;
                            let d_blk = encode_block(&[], Some(&[]), &d_cfg, None)?;
                            let (d_off, d_len) =
                                bucket_pool.append_bytes(sid, SEC_WEIGHTS, &d_blk)?;
                            pending_by_step.get_mut(&sid).unwrap().weights.push(
                                PendingBucketBlock {
                                    tensor_id: d_tid,
                                    tensor_class: TensorClass::Derived,
                                    pred_mode: PredMode::None,
                                    chain_depth: 0,
                                    ref_step_id: 0,
                                    rel_offset: d_off,
                                    total_len: d_len,
                                },
                            );
                            report.reencoded_blocks += 1;
                        }
                    }
                }
                continue;
            }

            let chunk_counts = chunk_counts_for_elems(n_elems)?;
            let n_chunks = chunk_counts.len();
            let mut chunk_byte_offsets = Vec::with_capacity(n_chunks + 1);
            let mut acc_bytes = 0usize;
            for &cnt in &chunk_counts {
                chunk_byte_offsets.push(acc_bytes);
                acc_bytes += (cnt as usize) * elem_size;
            }
            chunk_byte_offsets.push(acc_bytes);

            let ord_map: HashMap<u64, u64> = run_sids
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, i as u64))
                .collect();
            let cand_parents =
                build_candidate_parents(&run_sids, schema.tensor_class, None, &ord_map);

            // Stratified sampling (`8 -> 16` stripes), reading ONLY the sampled `256 KiB` chunks via `pread`!
            let seed_base =
                xxh3_64(schema.name.as_bytes()) ^ (u64::from(tid) << 32) ^ (schema.tensor_class as u64);
            let mut stripes =
                build_stratified_stripes(&chunk_counts, elem_size, 8.min(n_chunks), seed_base);
            let mut sampled_chunks: Vec<HashMap<usize, Vec<u8>>> =
                (0..m_steps).map(|_| HashMap::new()).collect();

            let load_sampled_offline =
                |needed: &[usize], dest: &mut [HashMap<usize, Vec<u8>>]| -> Result<()> {
                    let unique_c: BTreeSet<usize> = needed
                        .iter()
                        .copied()
                        .filter(|c| !dest[0].contains_key(c))
                        .collect();
                    for (t, &(s_idx, t_pos)) in chunked_occs.iter().enumerate() {
                        let src = &steps[s_idx].tensors[t_pos].source;
                        for &ci in &unique_c {
                            let b_start = chunk_byte_offsets[ci];
                            let b_len = chunk_byte_offsets[ci + 1] - b_start;
                            dest[t].insert(ci, src.read_range(b_start, b_len)?);
                        }
                    }
                    Ok(())
                };

            let init_c: Vec<usize> = stripes.iter().map(|s| s.chunk_idx).collect();
            load_sampled_offline(&init_c, &mut sampled_chunks)?;
            if n_chunks > 8 {
                let (_, r0) = estimate_block_bytes_from_stripes(
                    &stripes,
                    &sampled_chunks[0],
                    None,
                    schema.dtype,
                    PredMode::None,
                    zstd_level,
                    n_chunks,
                )?;
                let (_, r_mid) = estimate_block_bytes_from_stripes(
                    &stripes,
                    &sampled_chunks[m_steps / 2],
                    None,
                    schema.dtype,
                    PredMode::None,
                    zstd_level,
                    n_chunks,
                )?;
                if should_upgrade_stripes_to_16(&r0) || should_upgrade_stripes_to_16(&r_mid) {
                    stripes = build_stratified_stripes(
                        &chunk_counts,
                        elem_size,
                        16.min(n_chunks),
                        seed_base ^ 0x517C_C1B7_2722_0A95,
                    );
                    let ext_c: Vec<usize> = stripes.iter().map(|s| s.chunk_idx).collect();
                    load_sampled_offline(&ext_c, &mut sampled_chunks)?;
                }
            }

            let mut kf_bytes = vec![84u64; m_steps];
            for t in 0..m_steps {
                let (est, _) = estimate_block_bytes_from_stripes(
                    &stripes,
                    &sampled_chunks[t],
                    None,
                    schema.dtype,
                    PredMode::None,
                    zstd_level,
                    n_chunks,
                )?;
                kf_bytes[t] = (est.round() as u64).max(84);
            }
            let mut forward_edges: Vec<Vec<(usize, u64)>> =
                (0..m_steps).map(|_| Vec::new()).collect();
            for j in 1..m_steps {
                for &i in &cand_parents[j] {
                    let pm = if j == i + 1 {
                        PredMode::SubPrev
                    } else {
                        PredMode::SubKeyframe
                    };
                    let (est_d, _) = estimate_block_bytes_from_stripes(
                        &stripes,
                        &sampled_chunks[j],
                        Some(&sampled_chunks[i]),
                        schema.dtype,
                        pm,
                        zstd_level,
                        n_chunks,
                    )?;
                    forward_edges[i].push((j, (est_d.round() as u64).max(84)));
                }
            }
            for list in &mut forward_edges {
                list.sort_unstable_by_key(|&(c, _)| c);
            }
            drop(sampled_chunks);

            let plan = optimize_topology_plan(&kf_bytes, &forward_edges, &optimize_config);
            for pe in &plan {
                if pe.chain_depth > report.selected_max_depth {
                    report.selected_max_depth = pe.chain_depth;
                }
            }

            let mut rem_uses = vec![0usize; m_steps];
            for pe in &plan {
                if let Some(p_idx) = pe.parent_idx {
                    rem_uses[p_idx] += 1;
                }
            }

            let use_striping =
                raw_byte_len > optimize_config.stripe_threshold_bytes && n_chunks > 1;

            if !use_striping {
                let mut active_ancestors: HashMap<usize, TensorBytes> = HashMap::new();
                let mut prev_master_for_summary: Option<(u64, TensorBytes)> = None;
                let mut prev_view_state: Option<(u64, Vec<f32>, u32)> = None;

                for (t, &(s_idx, t_pos)) in chunked_occs.iter().enumerate() {
                    let sid = steps[s_idx].step_id;
                    let raw_t = steps[s_idx].tensors[t_pos].source.read_all()?;
                    let pe = plan[t];
                    let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                    let ref_slice = match pe.parent_idx {
                        None => None,
                        Some(p_idx) => Some(
                            active_ancestors
                                .get(&p_idx)
                                .ok_or_else(|| {
                                    ChronosError::InvalidState(
                                        "missing offline Bélády ancestor".to_string(),
                                    )
                                })?
                                .as_slice(),
                        ),
                    };

                    let mut enc_cfg = EncodeConfig::baseline(
                        tid,
                        sid,
                        schema.tensor_class,
                        schema.dtype,
                        zstd_level,
                    );
                    enc_cfg.pred_mode = pe.pred_mode;
                    enc_cfg.transform_mode = default_transform_mode(schema.dtype, pe.pred_mode);
                    enc_cfg.chain_depth = pe.chain_depth;
                    enc_cfg.ref_step_id = new_ref;
                    let blk = encode_block(raw_t.as_slice(), ref_slice, &enc_cfg, None)?;
                    let (rel_off, len_u64) = bucket_pool.append_bytes(sid, target_sec, &blk)?;
                    let list = if target_sec == SEC_WEIGHTS {
                        &mut pending_by_step.get_mut(&sid).unwrap().weights
                    } else {
                        &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                    };
                    list.push(PendingBucketBlock {
                        tensor_id: tid,
                        tensor_class: schema.tensor_class,
                        pred_mode: pe.pred_mode,
                        chain_depth: pe.chain_depth,
                        ref_step_id: new_ref,
                        rel_offset: rel_off,
                        total_len: len_u64,
                    });
                    report.reencoded_blocks += 1;

                    if let Some(p_idx) = pe.parent_idx {
                        rem_uses[p_idx] = rem_uses[p_idx].saturating_sub(1);
                        if rem_uses[p_idx] == 0 {
                            active_ancestors.remove(&p_idx);
                        }
                    }

                    // Companion planes (`SEC_SUMMARY`, `SEC_VIEW`, and paired `DERIVED_RNE`)
                    if schema.tensor_class == TensorClass::Master
                        && is_summary_eligible_dtype(schema.dtype)
                    {
                        let prev_arg = prev_master_for_summary
                            .as_ref()
                            .map(|(psid, pb)| (*psid, pb.as_slice(), schema.dtype));
                        let mut acc = SummaryAccumulator::from_master(
                            sid,
                            tid,
                            raw_t.as_slice(),
                            schema.dtype,
                            prev_arg,
                        )?;
                        if let Some(ms) = pending_m_stats.remove(&(s_idx, tid)) {
                            acc.apply_m_stats(&ms);
                        }
                        if let Some(vs) = pending_v_stats.remove(&(s_idx, tid)) {
                            acc.apply_v_stats(&vs);
                        }
                        partial_summaries.insert((s_idx, tid), acc.finish());
                        prev_master_for_summary = Some((sid, raw_t.clone()));

                        if view_cfg.tau_for(schema.dtype).is_some() {
                            let use_prev_view = prev_view_state
                                .as_ref()
                                .filter(|(_, _, span)| *span + 1 < view_cfg.view_keyframe);
                            let (vbytes, w_hat) = match use_prev_view {
                                Some((p_sid, p_hat, _)) => encode_view_unit(
                                    tid,
                                    sid,
                                    Some(*p_sid),
                                    raw_t.as_slice(),
                                    schema.dtype,
                                    Some(p_hat.as_slice()),
                                    &view_cfg,
                                )?,
                                None => encode_view_unit(
                                    tid,
                                    sid,
                                    None,
                                    raw_t.as_slice(),
                                    schema.dtype,
                                    None,
                                    &view_cfg,
                                )?,
                            };
                            let (v_ref, next_span) = match use_prev_view {
                                Some((p_sid, _, sp)) => (*p_sid, sp + 1),
                                None => (u64::MAX, 0),
                            };
                            let (v_off, v_len) =
                                bucket_pool.append_bytes(sid, SEC_VIEW, &vbytes)?;
                            pending_by_step.get_mut(&sid).unwrap().views.push(
                                PendingBucketView {
                                    tensor_id: tid,
                                    ref_step_id: v_ref,
                                    rel_offset: v_off,
                                    total_len: v_len,
                                },
                            );
                            if w_hat.len() * 4 <= series_config.max_view_cache_bytes {
                                prev_view_state = Some((sid, w_hat, next_span));
                            } else {
                                prev_view_state = None;
                            }
                        }
                    } else if schema.tensor_class == TensorClass::M
                        && is_summary_eligible_dtype(schema.dtype)
                        && m_at_step.get(&(s_idx, schema.name.clone())) == Some(&t_pos)
                    {
                        if let Some(&(m_pos, m_tid)) =
                            master_at_step.get(&(s_idx, schema.name.clone()))
                        {
                            let m_elems = steps[s_idx].tensors[m_pos]
                                .shape
                                .iter()
                                .copied()
                                .product::<u64>();
                            if m_elems == n_elems {
                                let stats = SummaryAccumulator::compute_m_stats(
                                    raw_t.as_slice(),
                                    schema.dtype,
                                    n_elems_usize,
                                )?;
                                if let Some(ts) = partial_summaries.get_mut(&(s_idx, m_tid)) {
                                    ts.flags |= crate::summary::SUMMARY_FLAG_HAS_M;
                                    ts.nonfinite = ts.nonfinite.saturating_add(stats.nonfinite);
                                    ts.m_norm = stats.m_norm;
                                    ts.m_absmax = stats.m_absmax;
                                } else {
                                    pending_m_stats.insert((s_idx, m_tid), stats);
                                }
                            }
                        }
                    } else if schema.tensor_class == TensorClass::V
                        && is_summary_eligible_dtype(schema.dtype)
                        && v_at_step.get(&(s_idx, schema.name.clone())) == Some(&t_pos)
                    {
                        if let Some(&(m_pos, m_tid)) =
                            master_at_step.get(&(s_idx, schema.name.clone()))
                        {
                            let m_elems = steps[s_idx].tensors[m_pos]
                                .shape
                                .iter()
                                .copied()
                                .product::<u64>();
                            if m_elems == n_elems {
                                let stats = SummaryAccumulator::compute_v_stats(
                                    raw_t.as_slice(),
                                    schema.dtype,
                                    n_elems_usize,
                                )?;
                                if let Some(ts) = partial_summaries.get_mut(&(s_idx, m_tid)) {
                                    ts.flags |= SUMMARY_FLAG_HAS_V;
                                    if stats.has_neg_v {
                                        ts.flags |= crate::summary::SUMMARY_FLAG_HAS_NEG_V;
                                    }
                                    ts.nonfinite = ts.nonfinite.saturating_add(stats.nonfinite);
                                    ts.v_min = stats.v_min;
                                    ts.v_max = stats.v_max;
                                    ts.v_zeros = stats.v_zeros;
                                    ts.v_hist = stats.v_hist;
                                } else {
                                    pending_v_stats.insert((s_idx, m_tid), stats);
                                }
                            }
                        }
                    }

                    if let Some(d_list) = paired_derived_by_master.get(&(s_idx, tid)) {
                        for &(d_pos, d_tid, rule) in d_list {
                            let d_te = &steps[s_idx].tensors[d_pos];
                            let d_raw = d_te.source.read_all()?;
                            let mut d_cfg = EncodeConfig::baseline(
                                d_tid,
                                sid,
                                TensorClass::Derived,
                                d_te.dtype,
                                zstd_level,
                            );
                            d_cfg.derived_rule = rule;
                            d_cfg.transform_mode = TransformMode::DerivedExceptions;
                            d_cfg.codec = Codec::None;
                            let d_blk =
                                encode_block(d_raw.as_slice(), Some(raw_t.as_slice()), &d_cfg, None)?;
                            let (d_off, d_len) =
                                bucket_pool.append_bytes(sid, SEC_WEIGHTS, &d_blk)?;
                            pending_by_step.get_mut(&sid).unwrap().weights.push(
                                PendingBucketBlock {
                                    tensor_id: d_tid,
                                    tensor_class: TensorClass::Derived,
                                    pred_mode: PredMode::None,
                                    chain_depth: 0,
                                    ref_step_id: 0,
                                    rel_offset: d_off,
                                    total_len: d_len,
                                },
                            );
                            report.reencoded_blocks += 1;
                        }
                    }

                    if rem_uses[t] > 0 {
                        active_ancestors.insert(t, raw_t);
                    }
                }
            } else {
                // Epoch-bounded Horizontal Chunk-Striping (`> stripe_threshold_bytes`) for offline checkpoints!
                // Both `CKBK` `.part` and `CKVW` `.vpart` writes flow through `BucketWriterPool` (`<= max_open_bucket_fds`),
                // and `SEC_VIEW` streams in `view_cfg.block_elems`-aligned `64 MiB` stripes without calling `read_all()`.
                report.striped_tensors += 1;
                let chunk_raw_bytes_max =
                    (DEFAULT_CHUNK_ELEMS as usize).saturating_mul(elem_size).max(1);
                let chunks_per_stripe = (optimize_config.stripe_chunk_bytes / chunk_raw_bytes_max)
                    .max(1)
                    .min(n_chunks);

                let want_master_sum = schema.tensor_class == TensorClass::Master
                    && is_summary_eligible_dtype(schema.dtype);
                let view_tau_opt = if want_master_sum {
                    view_cfg.tau_for(schema.dtype)
                } else {
                    None
                };

                let mut sum_w_sq = vec![0.0_f64; m_steps];
                let mut sum_diff_sq = vec![0.0_f64; m_steps];
                let mut sum_nf = vec![0u64; m_steps];
                let mut view_fin_sq = vec![0.0_f64; m_steps];
                let mut view_fin_cnt = vec![0usize; m_steps];

                let mut m_sq_acc = vec![0.0_f64; m_steps];
                let mut m_absmax_acc = vec![0.0_f64; m_steps];
                let mut m_nan_acc = vec![false; m_steps];
                let mut m_nf_acc = vec![0u64; m_steps];

                let mut v_min_acc = vec![f64::INFINITY; m_steps];
                let mut v_max_acc = vec![f64::NEG_INFINITY; m_steps];
                let mut v_nan_acc = vec![false; m_steps];
                let mut v_nf_acc = vec![0u64; m_steps];
                let mut v_zeros_acc = vec![0u32; m_steps];
                let mut v_neg_acc = vec![false; m_steps];
                let mut v_hist_acc = vec![[0u32; 64]; m_steps];

                for (r0, r_end) in partition_plan_epochs(&plan) {
                    let epoch_len = r_end - r0 + 1;
                    let mut builders: Vec<StripedBlockBuilder> = Vec::with_capacity(epoch_len);
                    for t in r0..=r_end {
                        let pe = plan[t];
                        let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                        builders.push(StripedBlockBuilder::new(
                            tid,
                            run_sids[t],
                            schema.tensor_class,
                            schema.dtype,
                            pe.pred_mode,
                            pe.chain_depth,
                            new_ref,
                            zstd_level,
                            n_chunks,
                            n_elems,
                        ));
                    }

                    type DerivedStreamAcc = (Xxh3, Vec<(u64, u16)>);
                    let mut derived_stream: HashMap<(usize, usize), DerivedStreamAcc> =
                        HashMap::new();
                    if schema.tensor_class == TensorClass::Master {
                        for (t, &(s_idx, _)) in
                            chunked_occs.iter().enumerate().take(r_end + 1).skip(r0)
                        {
                            if let Some(d_list) = paired_derived_by_master.get(&(s_idx, tid)) {
                                for idx_d in 0..d_list.len() {
                                    derived_stream.insert((t, idx_d), (Xxh3::new(), Vec::new()));
                                }
                            }
                        }
                    }

                    let mut global_elem_cursor = 0u64;
                    for c_start in (0..n_chunks).step_by(chunks_per_stripe) {
                        let c_end = (c_start + chunks_per_stripe).min(n_chunks);
                        let stripe_counts = &chunk_counts[c_start..c_end];
                        let stripe_elems_usize: usize =
                            stripe_counts.iter().map(|&c| c as usize).sum();
                        let b_start = chunk_byte_offsets[c_start];
                        let b_len = chunk_byte_offsets[c_end] - b_start;

                        let mut stripe_rem: Vec<usize> = rem_uses[r0..=r_end].to_vec();
                        let mut active_stripe_anc: HashMap<usize, Vec<u8>> = HashMap::new();
                        // Seed `prev_master_stripe` across epoch boundaries (`r0 > 0`) so `upd_norm` is continuous!
                        let mut prev_master_stripe: Option<Vec<u8>> =
                            if want_master_sum && r0 > 0 {
                                let (ps_idx, pt_pos) = chunked_occs[r0 - 1];
                                Some(
                                    steps[ps_idx].tensors[pt_pos]
                                        .source
                                        .read_range(b_start, b_len)?,
                                )
                            } else {
                                None
                            };

                        for t in r0..=r_end {
                            let (s_idx, t_pos) = chunked_occs[t];
                            let raw_stripe = steps[s_idx].tensors[t_pos]
                                .source
                                .read_range(b_start, b_len)?;
                            let pe = plan[t];
                            let ref_slice = match pe.parent_idx {
                                None => None,
                                Some(p_idx) => Some(
                                    active_stripe_anc
                                        .get(&p_idx)
                                        .ok_or_else(|| {
                                            ChronosError::InvalidState(
                                                "missing offline striped Bélády ancestor"
                                                    .to_string(),
                                            )
                                        })?
                                        .as_slice(),
                                ),
                            };
                            builders[t - r0].append_stripe(
                                &mut bucket_pool,
                                &raw_stripe,
                                ref_slice,
                                stripe_counts,
                            )?;
                            if let Some(p_idx) = pe.parent_idx {
                                let p_rel = p_idx - r0;
                                stripe_rem[p_rel] = stripe_rem[p_rel].saturating_sub(1);
                                if stripe_rem[p_rel] == 0 {
                                    active_stripe_anc.remove(&p_idx);
                                }
                            }

                            if want_master_sum {
                                let partials = SummaryAccumulator::compute_master_chunk_partials(
                                    &raw_stripe,
                                    schema.dtype,
                                    prev_master_stripe.as_ref().map(|p| (p.as_slice(), schema.dtype)),
                                )?;
                                for (cw, cd, cnf) in partials {
                                    sum_w_sq[t] += cw;
                                    if t > 0 {
                                        sum_diff_sq[t] += cd;
                                    }
                                    sum_nf[t] = sum_nf[t].saturating_add(cnf);
                                }
                                if view_tau_opt.is_some() {
                                    let (v_sq, v_cnt) =
                                        view_finite_sq_and_count(&raw_stripe, schema.dtype)?;
                                    view_fin_sq[t] += v_sq;
                                    view_fin_cnt[t] += v_cnt;
                                }
                                prev_master_stripe = Some(raw_stripe.clone());
                            } else if schema.tensor_class == TensorClass::M
                                && is_summary_eligible_dtype(schema.dtype)
                            {
                                let partials = SummaryAccumulator::compute_m_chunk_partials(
                                    &raw_stripe,
                                    schema.dtype,
                                    stripe_elems_usize,
                                )?;
                                for (cm_sq, c_abs, c_nan, c_nf) in partials {
                                    m_sq_acc[t] += cm_sq;
                                    if c_nan {
                                        m_nan_acc[t] = true;
                                    } else if c_abs > m_absmax_acc[t] {
                                        m_absmax_acc[t] = c_abs;
                                    }
                                    m_nf_acc[t] = m_nf_acc[t].saturating_add(c_nf);
                                }
                            } else if schema.tensor_class == TensorClass::V
                                && is_summary_eligible_dtype(schema.dtype)
                            {
                                let vs = SummaryAccumulator::compute_v_stats(
                                    &raw_stripe,
                                    schema.dtype,
                                    stripe_elems_usize,
                                )?;
                                if vs.v_min.is_nan() || vs.v_max.is_nan() {
                                    v_nan_acc[t] = true;
                                } else {
                                    if vs.v_min < v_min_acc[t] {
                                        v_min_acc[t] = vs.v_min;
                                    }
                                    if vs.v_max > v_max_acc[t] {
                                        v_max_acc[t] = vs.v_max;
                                    }
                                }
                                v_nf_acc[t] = v_nf_acc[t].saturating_add(vs.nonfinite);
                                v_zeros_acc[t] = v_zeros_acc[t].saturating_add(vs.v_zeros);
                                v_neg_acc[t] |= vs.has_neg_v;
                                for (dst, &src_c) in
                                    v_hist_acc[t].iter_mut().zip(vs.v_hist.iter())
                                {
                                    *dst = dst.saturating_add(src_c);
                                }
                            }

                            if let Some(d_list) = paired_derived_by_master.get(&(s_idx, tid)) {
                                let d_b_start = (global_elem_cursor as usize) * 2;
                                let d_b_len = stripe_elems_usize * 2;
                                for (idx_d, &(d_pos, _, rule)) in d_list.iter().enumerate() {
                                    let d_stripe = steps[s_idx].tensors[d_pos]
                                        .source
                                        .read_range(d_b_start, d_b_len)?;
                                    let (hasher, excs) =
                                        derived_stream.get_mut(&(t, idx_d)).unwrap();
                                    hasher.update(&d_stripe);
                                    for (local_i, (&mc, &dc)) in raw_stripe
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(d_stripe.as_chunks::<2>().0)
                                        .enumerate()
                                    {
                                        let mbits = u32::from_le_bytes(mc);
                                        let dbits = u16::from_le_bytes(dc);
                                        let pred_u16 = match rule {
                                            DerivedRule::RneBf16 => rne_f32_to_bf16(mbits),
                                            DerivedRule::RneFp16 => rne_f32_to_fp16(mbits),
                                            DerivedRule::None => unreachable!(),
                                        };
                                        if pred_u16 != dbits {
                                            excs.push((
                                                global_elem_cursor + (local_i as u64),
                                                dbits,
                                            ));
                                        }
                                    }
                                }
                            }

                            if stripe_rem[t - r0] > 0 {
                                active_stripe_anc.insert(t, raw_stripe);
                            }
                        }
                        global_elem_cursor += stripe_elems_usize as u64;
                    }

                    // Finalize this epoch's `CKBK` `.part` files and paired `DERIVED_RNE` blocks immediately!
                    for (local_i, builder) in builders.into_iter().enumerate() {
                        let t = r0 + local_i;
                        let (s_idx, _) = chunked_occs[t];
                        let sid = run_sids[t];
                        let pe = plan[t];
                        let new_ref = pe.parent_idx.map_or(0, |p| run_sids[p]);
                        let (rel_off, len_u64) = builder.finish_into_bucket(
                            &mut bucket_pool,
                            target_sec,
                            &mut copy_buf,
                        )?;
                        let list = if target_sec == SEC_WEIGHTS {
                            &mut pending_by_step.get_mut(&sid).unwrap().weights
                        } else {
                            &mut pending_by_step.get_mut(&sid).unwrap().optimizer
                        };
                        list.push(PendingBucketBlock {
                            tensor_id: tid,
                            tensor_class: schema.tensor_class,
                            pred_mode: pe.pred_mode,
                            chain_depth: pe.chain_depth,
                            ref_step_id: new_ref,
                            rel_offset: rel_off,
                            total_len: len_u64,
                        });
                        report.reencoded_blocks += 1;

                        if let Some(d_list) = paired_derived_by_master.get(&(s_idx, tid)) {
                            for (idx_d, &(d_pos, d_tid, rule)) in d_list.iter().enumerate() {
                                let d_te = &steps[s_idx].tensors[d_pos];
                                let (hasher, excs) = derived_stream.remove(&(t, idx_d)).unwrap();
                                let value_hash = hasher.digest();
                                let mut payload = Vec::with_capacity(8 + excs.len() * 10);
                                payload.extend_from_slice(&(excs.len() as u64).to_le_bytes());
                                for (e_idx, raw_bits) in excs {
                                    payload.extend_from_slice(&e_idx.to_le_bytes());
                                    payload.extend_from_slice(&raw_bits.to_le_bytes());
                                }
                                let hdr = BlockHeader {
                                    version: WIRE_VERSION_V3,
                                    flags: 0,
                                    header_len: BLOCK_HEADER_LEN_V2,
                                    tensor_id: d_tid,
                                    step_id: sid,
                                    ref_step_id: 0,
                                    block_version: 1,
                                    tensor_class: TensorClass::Derived,
                                    dtype: d_te.dtype,
                                    pred_mode: PredMode::None,
                                    transform_mode: TransformMode::DerivedExceptions,
                                    derived_rule: rule,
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
                                let hbytes = hdr.encode();
                                let pcrc = crc32c(&payload);
                                let mut d_blk = Vec::with_capacity(hbytes.len() + payload.len() + 4);
                                d_blk.extend_from_slice(&hbytes);
                                d_blk.extend_from_slice(&payload);
                                d_blk.extend_from_slice(&pcrc.to_le_bytes());
                                let (d_off, d_len) =
                                    bucket_pool.append_bytes(sid, SEC_WEIGHTS, &d_blk)?;
                                pending_by_step.get_mut(&sid).unwrap().weights.push(
                                    PendingBucketBlock {
                                        tensor_id: d_tid,
                                        tensor_class: TensorClass::Derived,
                                        pred_mode: PredMode::None,
                                        chain_depth: 0,
                                        ref_step_id: 0,
                                        rel_offset: d_off,
                                        total_len: d_len,
                                    },
                                );
                                report.reencoded_blocks += 1;
                            }
                        }
                    }
                }

                // Finalize per-step `TensorSummary` stats across all `0..m_steps`
                for (t, &(s_idx, _)) in chunked_occs.iter().enumerate() {
                    let sid = run_sids[t];
                    if want_master_sum {
                        let w_norm = sum_w_sq[t].sqrt();
                        let (flags, upd_ref_step, upd_norm, upd_ratio) = if t > 0 {
                            let un = sum_diff_sq[t].sqrt();
                            let ur = if w_norm == 0.0 || !w_norm.is_finite() || !un.is_finite() {
                                f64::NAN
                            } else {
                                un / w_norm
                            };
                            (SUMMARY_FLAG_HAS_UPD_REF, run_sids[t - 1], un, ur)
                        } else {
                            (0u16, u64::MAX, f64::NAN, f64::NAN)
                        };
                        let mut ts = TensorSummary {
                            step_id: sid,
                            tensor_id: tid,
                            flags,
                            upd_ref_step,
                            w_norm,
                            m_norm: f64::NAN,
                            m_absmax: f64::NAN,
                            v_min: f64::NAN,
                            v_max: f64::NAN,
                            upd_norm,
                            upd_ratio,
                            nonfinite: sum_nf[t],
                            v_zeros: 0,
                            v_hist: [0u32; 64],
                        };
                        if let Some(ms) = pending_m_stats.remove(&(s_idx, tid)) {
                            ts.flags |= crate::summary::SUMMARY_FLAG_HAS_M;
                            ts.nonfinite = ts.nonfinite.saturating_add(ms.nonfinite);
                            ts.m_norm = ms.m_norm;
                            ts.m_absmax = ms.m_absmax;
                        }
                        if let Some(vs) = pending_v_stats.remove(&(s_idx, tid)) {
                            ts.flags |= SUMMARY_FLAG_HAS_V;
                            if vs.has_neg_v {
                                ts.flags |= crate::summary::SUMMARY_FLAG_HAS_NEG_V;
                            }
                            ts.nonfinite = ts.nonfinite.saturating_add(vs.nonfinite);
                            ts.v_min = vs.v_min;
                            ts.v_max = vs.v_max;
                            ts.v_zeros = vs.v_zeros;
                            ts.v_hist = vs.v_hist;
                        }
                        partial_summaries.insert((s_idx, tid), ts);
                    } else if schema.tensor_class == TensorClass::M
                        && is_summary_eligible_dtype(schema.dtype)
                    {
                        if let Some(&(m_pos, m_tid)) =
                            master_at_step.get(&(s_idx, schema.name.clone()))
                        {
                            let m_elems = steps[s_idx].tensors[m_pos]
                                .shape
                                .iter()
                                .copied()
                                .product::<u64>();
                            if m_elems == n_elems {
                                let stats = crate::summary::MStats {
                                    m_norm: m_sq_acc[t].sqrt(),
                                    m_absmax: if m_nan_acc[t] {
                                        f64::NAN
                                    } else {
                                        m_absmax_acc[t]
                                    },
                                    nonfinite: m_nf_acc[t],
                                };
                                if let Some(ts) = partial_summaries.get_mut(&(s_idx, m_tid)) {
                                    ts.flags |= crate::summary::SUMMARY_FLAG_HAS_M;
                                    ts.nonfinite = ts.nonfinite.saturating_add(stats.nonfinite);
                                    ts.m_norm = stats.m_norm;
                                    ts.m_absmax = stats.m_absmax;
                                } else {
                                    pending_m_stats.insert((s_idx, m_tid), stats);
                                }
                            }
                        }
                    } else if schema.tensor_class == TensorClass::V
                        && is_summary_eligible_dtype(schema.dtype)
                    {
                        if let Some(&(m_pos, m_tid)) =
                            master_at_step.get(&(s_idx, schema.name.clone()))
                        {
                            let m_elems = steps[s_idx].tensors[m_pos]
                                .shape
                                .iter()
                                .copied()
                                .product::<u64>();
                            if m_elems == n_elems {
                                let stats = crate::summary::VStats {
                                    v_min: if v_nan_acc[t] { f64::NAN } else { v_min_acc[t] },
                                    v_max: if v_nan_acc[t] { f64::NAN } else { v_max_acc[t] },
                                    v_zeros: v_zeros_acc[t],
                                    nonfinite: v_nf_acc[t],
                                    has_neg_v: v_neg_acc[t],
                                    v_hist: v_hist_acc[t],
                                };
                                if let Some(ts) = partial_summaries.get_mut(&(s_idx, m_tid)) {
                                    ts.flags |= SUMMARY_FLAG_HAS_V;
                                    if stats.has_neg_v {
                                        ts.flags |= crate::summary::SUMMARY_FLAG_HAS_NEG_V;
                                    }
                                    ts.nonfinite = ts.nonfinite.saturating_add(stats.nonfinite);
                                    ts.v_min = stats.v_min;
                                    ts.v_max = stats.v_max;
                                    ts.v_zeros = stats.v_zeros;
                                    ts.v_hist = stats.v_hist;
                                } else {
                                    pending_v_stats.insert((s_idx, m_tid), stats);
                                }
                            }
                        }
                    }
                }

                // Striped `SEC_VIEW` (`CKVW`) materialization in `view_cfg.block_elems`-aligned `64 MiB` stripes!
                // Uses precomputed global `q_t` (`0` full-tensor `read_all()` allocations!) and holds at most ONE
                // `~64 MiB` `prev_w_hat_stripe` buffer in RAM across each view-keyframe epoch!
                if let Some(tau) = view_tau_opt {
                    let vblock_elems = view_cfg.block_elems as usize;
                    let vblock_raw_bytes = vblock_elems.saturating_mul(elem_size).max(1);
                    let vstripe_blocks =
                        (optimize_config.stripe_chunk_bytes / vblock_raw_bytes).max(1);
                    let vstripe_elems = vstripe_blocks.saturating_mul(vblock_elems);
                    let can_delta_view = n_elems_usize.saturating_mul(4)
                        <= series_config.max_view_cache_bytes
                        && view_cfg.view_keyframe > 1;
                    let v_epoch_len = if can_delta_view {
                        (view_cfg.view_keyframe as usize).max(1)
                    } else {
                        1usize
                    };

                    for vr0 in (0..m_steps).step_by(v_epoch_len) {
                        let vr_end = (vr0 + v_epoch_len - 1).min(m_steps - 1);
                        let mut vbuilders: Vec<StripedViewBuilder> =
                            Vec::with_capacity(vr_end - vr0 + 1);
                        for t in vr0..=vr_end {
                            let q_t =
                                compute_q_from_stats(view_fin_sq[t], view_fin_cnt[t], tau)?;
                            let ref_opt = if t > vr0 && can_delta_view {
                                Some(run_sids[t - 1])
                            } else {
                                None
                            };
                            vbuilders.push(StripedViewBuilder::new(
                                tid,
                                run_sids[t],
                                ref_opt,
                                n_elems,
                                q_t,
                                &view_cfg,
                            )?);
                        }

                        for e_start in (0..n_elems_usize).step_by(vstripe_elems) {
                            let e_end = (e_start + vstripe_elems).min(n_elems_usize);
                            let b_start = e_start * elem_size;
                            let b_len = (e_end - e_start) * elem_size;
                            let mut prev_w_hat_stripe: Option<Vec<f32>> = None;

                            for t in vr0..=vr_end {
                                let (s_idx, t_pos) = chunked_occs[t];
                                let raw_v_stripe = steps[s_idx].tensors[t_pos]
                                    .source
                                    .read_range(b_start, b_len)?;
                                let vb = &mut vbuilders[t - vr0];
                                let prev_arg = if vb.is_keyframe {
                                    None
                                } else {
                                    prev_w_hat_stripe.as_deref()
                                };
                                let (v_entries, v_payloads, v_crc, w_hat_stripe) =
                                    encode_view_stripe_blocks(
                                        &raw_v_stripe,
                                        schema.dtype,
                                        prev_arg,
                                        vb.q,
                                        &view_cfg,
                                    )?;
                                vb.append_stripe(
                                    &mut bucket_pool,
                                    v_entries,
                                    &v_payloads,
                                    v_crc,
                                )?;
                                if can_delta_view && t < vr_end {
                                    prev_w_hat_stripe = Some(w_hat_stripe);
                                } else {
                                    prev_w_hat_stripe = None;
                                }
                            }
                        }

                        for (local_i, vb) in vbuilders.into_iter().enumerate() {
                            let t = vr0 + local_i;
                            let sid = run_sids[t];
                            let v_ref = vb.ref_step_id;
                            let (v_off, v_len) =
                                vb.finish_into_bucket(&mut bucket_pool, &mut copy_buf)?;
                            pending_by_step.get_mut(&sid).unwrap().views.push(
                                PendingBucketView {
                                    tensor_id: tid,
                                    ref_step_id: v_ref,
                                    rel_offset: v_off,
                                    total_len: v_len,
                                },
                            );
                        }
                    }
                }
            }
        }

        // Write finalized `CKSU` summary records per step sorted by `tensor_id` into `(sid, SEC_SUMMARY)` buckets!
        let mut sums_by_step_idx: Vec<Vec<(u32, TensorSummary)>> =
            (0..steps.len()).map(|_| Vec::new()).collect();
        for ((s_idx, m_tid), ts) in partial_summaries {
            sums_by_step_idx[s_idx].push((m_tid, ts));
        }
        for (s_idx, mut list) in sums_by_step_idx.into_iter().enumerate() {
            list.sort_by_key(|(tid, _)| *tid);
            let sid = steps[s_idx].step_id;
            for (m_tid, ts) in list {
                let sbytes = ts.encode()?;
                let (s_off, s_len) = bucket_pool.append_bytes(sid, SEC_SUMMARY, &sbytes)?;
                pending_by_step
                    .get_mut(&sid)
                    .unwrap()
                    .summaries
                    .push(PendingBucketSummary {
                        tensor_id: m_tid,
                        rel_offset: s_off,
                        total_len: s_len,
                    });
            }
        }

        report.peak_open_bucket_fds = bucket_pool.peak_open_fds;
        bucket_pool.close_all()?;

        // Assemble unified `CKSG` v3 segments stamped `BATCH_ID_UNPARTITIONED`!
        let seg_steps_cap = manifest.segment_steps.max(1) as usize;
        let seg_bytes_cap = manifest.segment_max_bytes.max(1);
        let mut step_groups: Vec<Vec<usize>> = Vec::new();
        {
            let mut cur_group: Vec<usize> = Vec::new();
            let mut cur_bytes: u64 = 0;
            for (s_idx, step) in steps.iter().enumerate() {
                let sid = step.step_id;
                let mut step_est = 0u64;
                for sec in [SEC_SUMMARY, SEC_WEIGHTS, SEC_OPTIMIZER, SEC_VIEW] {
                    if let Some((_, len)) = bucket_pool.bucket_info(sid, sec) {
                        step_est = step_est.saturating_add(*len);
                    }
                }
                for sm in &step.small_records {
                    step_est = step_est.saturating_add((sm.data.len() + sm.name.len() + 40) as u64);
                }
                if !cur_group.is_empty()
                    && (cur_group.len() >= seg_steps_cap
                        || cur_bytes.saturating_add(step_est) > seg_bytes_cap)
                {
                    step_groups.push(std::mem::take(&mut cur_group));
                    cur_bytes = 0;
                }
                cur_group.push(s_idx);
                cur_bytes = cur_bytes.saturating_add(step_est);
            }
            if !cur_group.is_empty() {
                step_groups.push(cur_group);
            }
        }

        let mut seg_rollback = CreatedSegmentsRollbackGuard::new();
        let mut next_seg_id = 0u32;
        for group in &step_groups {
            let seg_id = next_seg_id;
            next_seg_id = next_seg_id
                .checked_add(1)
                .ok_or_else(|| ChronosError::InvalidState("segment_id space exhausted".to_string()))?;
            let mut writer = CompactedSegmentWriter::create(dir, seg_id)?;

            // Section 0: SEC_SUMMARY
            for &s_idx in group {
                let sid = steps[s_idx].step_id;
                if let Some((b_path, b_len)) = bucket_pool.bucket_info(sid, SEC_SUMMARY) {
                    if *b_len > 0 {
                        let bf = File::open(b_path)?;
                        let base_off = writer.copy_file_range(SEC_SUMMARY, &bf, 0, *b_len)?;
                        for su in &pending_by_step[&sid].summaries {
                            writer.push_summary_entry(SegSummaryEntry {
                                step_id: sid,
                                tensor_id: su.tensor_id,
                                file_offset: base_off + su.rel_offset,
                                total_len: su.total_len,
                            });
                        }
                    }
                }
            }

            // Section 1 (`SEC_WEIGHTS`) & Section 2 (`SEC_OPTIMIZER`)
            for (sec_idx, is_weights) in [(SEC_WEIGHTS, true), (SEC_OPTIMIZER, false)] {
                for &s_idx in group {
                    let sid = steps[s_idx].step_id;
                    if let Some((b_path, b_len)) = bucket_pool.bucket_info(sid, sec_idx) {
                        if *b_len > 0 {
                            let bf = File::open(b_path)?;
                            let base_off = writer.copy_file_range(sec_idx, &bf, 0, *b_len)?;
                            let recs = if is_weights {
                                &pending_by_step[&sid].weights
                            } else {
                                &pending_by_step[&sid].optimizer
                            };
                            for blk in recs {
                                writer.push_block_entry(SegBlockEntry {
                                    step_id: sid,
                                    tensor_id: blk.tensor_id,
                                    tensor_class: blk.tensor_class,
                                    pred_mode: blk.pred_mode,
                                    chain_depth: blk.chain_depth,
                                    ref_step_id: blk.ref_step_id,
                                    file_offset: base_off + blk.rel_offset,
                                    total_len: blk.total_len,
                                });
                            }
                        }
                    }
                }
            }

            // Section 3: SEC_VIEW
            for &s_idx in group {
                let sid = steps[s_idx].step_id;
                if let Some((b_path, b_len)) = bucket_pool.bucket_info(sid, SEC_VIEW) {
                    if *b_len > 0 {
                        let bf = File::open(b_path)?;
                        let base_off = writer.copy_file_range(SEC_VIEW, &bf, 0, *b_len)?;
                        for vw in &pending_by_step[&sid].views {
                            writer.push_view_entry(SegViewEntry {
                                step_id: sid,
                                tensor_id: vw.tensor_id,
                                ref_step_id: vw.ref_step_id,
                                file_offset: base_off + vw.rel_offset,
                                total_len: vw.total_len,
                            });
                        }
                    }
                }
            }

            // Section 4: SEC_SMALL
            for &s_idx in group {
                let sid = steps[s_idx].step_id;
                let mut sorted_smalls = steps[s_idx].small_records.clone();
                sorted_smalls.sort_by(|a, b| a.name.cmp(&b.name));
                for mut sm in sorted_smalls {
                    sm.step_id = sid;
                    let enc = sm.encode(Codec::Zstd, zstd_level)?;
                    writer.write_small_bytes(sid, sm.name, &enc)?;
                }
            }

            let first_step = steps[*group.first().unwrap()].step_id;
            let last_step = steps[*group.last().unwrap()].step_id;
            let (meta, reader) = writer.finish(
                first_step,
                last_step,
                group.len() as u32,
                BATCH_ID_UNPARTITIONED,
                SegmentTierState::Full,
            )?;
            drop(reader);
            seg_rollback.push(dir.join(segment_filename(meta.segment_id)));
            report.bytes_after = report.bytes_after.saturating_add(meta.file_len);
            manifest.segments.push(meta);
        }

        report.peak_open_bucket_fds = bucket_pool.peak_open_fds;
        drop(bucket_pool);
        drop(tmp_guard);

        // Prime batch state so any subsequent online `ingest_step` opens a fresh `batch_id` with 100% Keyframe barrier.
        manifest.current_batch_id = 0;
        manifest.steps_in_batch = 0;
        manifest.batch_anchor_step_id = u64::MAX;
        manifest.force_next_batch_reset = true;
        manifest.ema_needs_reseed = true;
        manifest.ema_median_upd_ratio = None;
        manifest.save_atomic(dir)?;
        seg_rollback.commit();

        let wal_path = dir.join(WAL_FILENAME);
        let wal_file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&wal_path)?;
        wal_file.sync_all()?;
        sync_dir(dir);
        drop(wal_file);

        let store = Self::open(dir, Some(series_config.fast_ingest))?;
        let (resolved_mode, _) = series_config.resolve_exact_cache_budget();
        store.configure_runtime_v2(
            Some(series_config.fast_ingest),
            Some(series_config.max_view_cache_bytes),
            Some(resolved_mode),
            Some(series_config.segment_max_bytes),
            Some(series_config.direct_segment_threshold_bytes),
            Some(series_config.min_delta_savings_pct),
            Some(series_config.m_max_chain_depth),
            Some(series_config.max_keyframe_span),
        )?;
        store.configure_async_staging(
            Some(series_config.async_staging_pool_bytes),
            Some(series_config.async_staging_pressure_relief),
            Some(series_config.async_staging_min_avail_bytes),
            Some(series_config.async_staging_min_avail_pct),
        )?;

        Ok((store, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derived::rne_f32_to_bf16;
    use crate::series::TensorInput;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nonce = OPTIMIZE_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "chronosdb_opt_test_{tag}_{}_{nonce}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn u16_to_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Brute-force exhaustive enumeration of ALL valid non-crossing ordered forward trees
    /// across variable-length epochs (`<= max_epoch_steps`) enforcing `R_u <= floor(alpha_max * K_u)`
    /// and `depth(u) <= max_depth`.
    fn brute_force_optimal_noncrossing_objective(
        kf_bytes: &[u64],
        delta_edges: &[Vec<(usize, u64)>],
        weights: &[f64],
        lambda: f64,
        alpha_max: f64,
        max_epoch_steps: usize,
        max_depth: u8,
    ) -> f64 {
        let n = kf_bytes.len();
        let mut edge_map: Vec<HashMap<usize, u64>> = Vec::with_capacity(n);
        for e in delta_edges {
            edge_map.push(e.iter().copied().collect());
        }
        let cap_r: Vec<u64> = kf_bytes
            .iter()
            .map(|&k| (((k as f64) * alpha_max).floor() as u64).max(k))
            .collect();

        // Check whether `parents[0..n]` (`None` = root, `Some(p)` = parent `p < u`) is a valid
        // non-crossing ordered tree forest satisfying epoch span, depth, and read amplification caps.
        #[allow(clippy::too_many_arguments)]
        fn eval_assignment(
            parents: &[Option<usize>],
            kf_bytes: &[u64],
            edge_map: &[HashMap<usize, u64>],
            weights: &[f64],
            lambda: f64,
            cap_r: &[u64],
            max_epoch_steps: usize,
            max_depth: u8,
        ) -> Option<f64> {
            let n = parents.len();
            // 1. Roots partition `[0..n)` into contiguous epochs `[r0 ..= r_end]` with `len <= max_epoch_steps`,
            //    and every non-root in `[r0 + 1 ..= r_end]` must have `r0 <= parent < u`.
            let mut roots: Vec<usize> = Vec::new();
            for (u, &p) in parents.iter().enumerate() {
                if p.is_none() {
                    roots.push(u);
                }
            }
            if roots.is_empty() || roots[0] != 0 {
                return None;
            }
            for w_idx in 0..roots.len() {
                let r0 = roots[w_idx];
                let r_end = if w_idx + 1 < roots.len() {
                    roots[w_idx + 1] - 1
                } else {
                    n - 1
                };
                if r_end - r0 + 1 > max_epoch_steps {
                    return None;
                }
                for (u, &p_opt) in parents.iter().enumerate().take(r_end + 1).skip(r0 + 1) {
                    let p = p_opt?;
                    if p < r0 || p >= u {
                        return None;
                    }
                }
                // Non-crossing ordered tree condition within epoch `[r0..=r_end]`:
                // No two edges `(p1 -> u1)` and `(p2 -> u2)` can strictly interleave `p1 < p2 < u1 < u2`,
                // AND if `p2` is inside `(p1 .. u1)`, `p2` must be a descendant of some earlier child of `p1` (which
                // in forward trees is equivalent to NO `p1 < p2 < u1 < u2` AND every node's subtree is contiguous!).
                // Explicitly check that for every node `v in r0..=r_end`, the set of descendants of `v` forms a
                // contiguous interval `[v ..= max_desc(v)]`!
                for v in r0..=r_end {
                    let mut is_desc = vec![false; n];
                    is_desc[v] = true;
                    let mut max_d = v;
                    for u in (v + 1)..=r_end {
                        if let Some(pu) = parents[u] {
                            if is_desc[pu] {
                                is_desc[u] = true;
                                max_d = u;
                            }
                        }
                    }
                    for (u, &flag) in is_desc.iter().enumerate().take(max_d + 1).skip(v) {
                        if !flag {
                            let _ = u;
                            return None;
                        }
                    }
                }
            }

            // 2. Check candidate edge existence, depth <= max_depth, and R_u <= cap_r[u], accumulating objective!
            let mut depth = vec![0u8; n];
            let mut restore_r = vec![0u64; n];
            let mut storage = 0u64;
            let mut read_cost = 0.0_f64;
            for u in 0..n {
                match parents[u] {
                    None => {
                        depth[u] = 0;
                        restore_r[u] = kf_bytes[u];
                        storage += kf_bytes[u];
                    }
                    Some(p) => {
                        let d_cost = *edge_map[p].get(&u)?;
                        let next_d = depth[p] + 1;
                        if next_d > max_depth {
                            return None;
                        }
                        depth[u] = next_d;
                        restore_r[u] = restore_r[p] + d_cost;
                        storage += d_cost;
                    }
                }
                if restore_r[u] > cap_r[u] {
                    return None;
                }
                read_cost += weights[u] * (restore_r[u] as f64);
            }
            Some((storage as f64) + lambda * read_cost)
        }

        fn dfs(
            u: usize,
            n: usize,
            delta_edges: &[Vec<(usize, u64)>],
            cur: &mut Vec<Option<usize>>,
            best: &mut f64,
            eval: &dyn Fn(&[Option<usize>]) -> Option<f64>,
        ) {
            if u == n {
                if let Some(obj) = eval(cur) {
                    if obj < *best {
                        *best = obj;
                    }
                }
                return;
            }
            // Option A: Keyframe root at `u`
            cur.push(None);
            dfs(u + 1, n, delta_edges, cur, best, eval);
            cur.pop();

            // Option B: Any parent `p < u` with an outgoing candidate edge `p -> u`
            if u > 0 {
                for p in 0..u {
                    if delta_edges[p].iter().any(|&(c, _)| c == u) {
                        cur.push(Some(p));
                        dfs(u + 1, n, delta_edges, cur, best, eval);
                        cur.pop();
                    }
                }
            }
        }

        let mut best = f64::INFINITY;
        let mut cur = Vec::with_capacity(n);
        let eval_clos = |assign: &[Option<usize>]| {
            eval_assignment(
                assign,
                kf_bytes,
                &edge_map,
                weights,
                lambda,
                &cap_r,
                max_epoch_steps,
                max_depth,
            )
        };
        dfs(0, n, delta_edges, &mut cur, &mut best, &eval_clos);
        best
    }

    #[test]
    fn interval_dp_3d_pareto_matches_bruteforce_oracle_across_random_instances() {
        let n = 7usize;
        for seed in 0..40u64 {
            let mut st = seed.wrapping_add(17);
            let mut next_rng = || -> u64 {
                st = splitmix64(st);
                st
            };
            let kf_bytes: Vec<u64> = (0..n).map(|_| 500 + (next_rng() % 2500)).collect();
            let weights: Vec<f64> = (0..n)
                .map(|_| 0.5 + ((next_rng() % 200) as f64) / 100.0)
                .collect();
            let mut delta_edges: Vec<Vec<(usize, u64)>> = (0..n).map(|_| Vec::new()).collect();
            for (i, edges_i) in delta_edges.iter_mut().enumerate().take(n) {
                for &jump in &[1usize, 2, 4] {
                    let j = i + jump;
                    if j < n && (jump == 1 || (next_rng() % 4 != 0)) {
                        let d_cost = 84 + (next_rng() % 1800);
                        edges_i.push((j, d_cost));
                    }
                }
            }
            let lambda = [0.0, 0.02, 0.25, 1.5][(seed as usize) % 4];
            let alpha_max = [1.15, 1.6, 2.4, 4.0][((seed / 4) as usize) % 4];
            let max_epoch_steps = [3usize, 5, 7][((seed / 7) as usize) % 3];
            let max_depth = [1u8, 2, 3, 5][((seed / 11) as usize) % 4];

            let (plan, dp_storage, dp_read) = solve_interval_dp_for_lambda(
                &kf_bytes,
                &delta_edges,
                &weights,
                lambda,
                alpha_max,
                max_epoch_steps,
                max_depth,
            );
            let dp_obj = (dp_storage as f64) + lambda * dp_read;
            let oracle_obj = brute_force_optimal_noncrossing_objective(
                &kf_bytes,
                &delta_edges,
                &weights,
                lambda,
                alpha_max,
                max_epoch_steps,
                max_depth,
            );
            assert!(
                (dp_obj - oracle_obj).abs() < 1e-6,
                "seed={seed}: DP objective {dp_obj} != brute-force oracle {oracle_obj} (plan={plan:?})"
            );

            // Verify hard depth and per-step read amplification constraints on returned `plan`.
            let mut r_u = vec![0u64; n];
            for u in 0..n {
                assert!(plan[u].chain_depth <= max_depth);
                match plan[u].parent_idx {
                    None => {
                        assert_eq!(plan[u].pred_mode, PredMode::None);
                        assert_eq!(plan[u].chain_depth, 0);
                        r_u[u] = kf_bytes[u];
                    }
                    Some(p) => {
                        let expected_pm = if u == p + 1 {
                            PredMode::SubPrev
                        } else {
                            PredMode::SubKeyframe
                        };
                        assert_eq!(plan[u].pred_mode, expected_pm);
                        assert_eq!(plan[u].chain_depth, plan[p].chain_depth + 1);
                        let d_val = delta_edges[p]
                            .iter()
                            .find(|&&(c, _)| c == u)
                            .unwrap()
                            .1;
                        r_u[u] = r_u[p] + d_val;
                    }
                }
                let cap_u = (((kf_bytes[u] as f64) * alpha_max).floor() as u64).max(kf_bytes[u]);
                assert!(
                    r_u[u] <= cap_u,
                    "seed={seed} step={u}: R_u={} exceeded cap={cap_u}",
                    r_u[u]
                );
            }
        }
    }

    #[test]
    fn kneedle_flat_frontier_guard_and_convex_hull_elbow_selection() {
        let mk_plan = |tag_depth: u8| {
            vec![PlannedStepEdge {
                parent_idx: None,
                pred_mode: PredMode::None,
                chain_depth: tag_depth,
            }]
        };

        // 1. Flat frontier (`< 1%` storage difference: 100_000 vs 99_400 = 0.6%): MUST select lowest read_cost without NaN!
        let flat_pts = vec![
            FrontierPoint {
                read_cost: 500_000.0,
                storage_bytes: 99_400,
                plan: mk_plan(9),
            },
            FrontierPoint {
                read_cost: 100_000.0,
                storage_bytes: 100_000,
                plan: mk_plan(0),
            },
        ];
        let picked_flat = select_kneedle_plan(flat_pts);
        assert_eq!(
            picked_flat[0].chain_depth, 0,
            "flat (<1%) frontier must select minimum read cost"
        );

        // 2. Sharp convex elbow:
        //    P0: (read = 100, storage = 1000) -> norm (0.0, 1.0), score = 0.0
        //    P1 (knee!): (read = 140, storage = 250) -> norm (0.044, 0.0625), score = 0.893
        //    P2 (dominated/interior non-hull): (read = 400, storage = 240)
        //    P3: (read = 1000, storage = 200) -> norm (1.0, 0.0), score = 0.0
        let elbow_pts = vec![
            FrontierPoint {
                read_cost: 100.0,
                storage_bytes: 1000,
                plan: mk_plan(1),
            },
            FrontierPoint {
                read_cost: 140.0,
                storage_bytes: 250,
                plan: mk_plan(2),
            },
            FrontierPoint {
                read_cost: 400.0,
                storage_bytes: 240,
                plan: mk_plan(3),
            },
            FrontierPoint {
                read_cost: 1000.0,
                storage_bytes: 200,
                plan: mk_plan(4),
            },
        ];
        let picked_elbow = select_kneedle_plan(elbow_pts);
        assert_eq!(picked_elbow[0].chain_depth, 2);
    }

    #[test]
    fn optimize_chains_preserves_analytics_tiers_reuses_blocks_stripes_bounds_fds_and_resumes_online()
    {
        let dir = temp_test_dir("optimize_chains_e2e");
        let mut cfg = SeriesConfig {
            segment_steps: 3,
            delta_batch_steps: 3,
            auto_prune_keep_steps: Some(6),
            auto_prune_keep_views: true,
            max_chain_depth: 4,
            ..Default::default()
        };
        cfg.view.enabled = true;
        cfg.view.block_elems = 65_536;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        // Heterogeneous 12-chunk tensor (`12 * 65_536 = 786_432` f32 = `3 MiB` raw):
        // first 7 chunks are all-zero (inactive vocab tail) and last 5 chunks evolve smoothly ->
        // triggers `8 -> 16` (`min(16, 12) = 12`) stratified stripe auto-upgrade!
        let n_elems = 12 * 65_536usize;
        let make_hetero_f32 = |step: u64| -> Vec<f32> {
            let mut v = vec![0.0_f32; n_elems];
            for (idx, slot) in v.iter_mut().enumerate().skip(7 * 65_536) {
                let base = ((idx % 1024) as f32) * 1e-3 + 0.25;
                // Only mutate every 64th weight per step so deltas compress ~15x smaller than keyframes!
                let delta = if (idx + (step as usize)).is_multiple_of(64) {
                    (step as f32) * 1e-4
                } else {
                    0.0
                };
                *slot = base + delta;
            }
            v
        };

        // Ingest 9 steps (`0..9`): Batch 0 (`0..=2`) gets auto-pruned into `AnalyticsOnly` when step 8 finishes!
        // Steps `3..=8` (`6` Full steps across Batch 1 `3..=5` and Batch 2 `6..=8`) remain `Full`, with a forced
        // Keyframe barrier at step `6` (`Batch 2` start)!
        let mut expected_steps: HashMap<u64, Vec<u8>> = HashMap::new();
        for step in 0..9u64 {
            let fvals = make_hetero_f32(step);
            let raw_w = f32_to_bytes(&fvals);
            let bf16_vals: Vec<u16> = fvals.iter().map(|&x| rne_f32_to_bf16(x.to_bits())).collect();
            let raw_d = u16_to_bytes(&bf16_vals);
            let v_vals = vec![1e-4_f32 + (step as f32) * 1e-7; 4096];
            if step >= 3 {
                expected_steps.insert(step, raw_w.clone());
            }
            store
                .ingest_step(
                    step,
                    &[
                        TensorInput {
                            name: "embed".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![n_elems as u64],
                            data: raw_w,
                        },
                        TensorInput {
                            name: "embed".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::BF16,
                            shape: vec![n_elems as u64],
                            data: raw_d,
                        },
                        TensorInput {
                            name: "small_v".to_string(),
                            tensor_class: TensorClass::V,
                            dtype: DType::F32,
                            shape: vec![4096],
                            data: f32_to_bytes(&v_vals),
                        },
                    ],
                    &[SmallRecord {
                        step_id: step,
                        name: "lr".to_string(),
                        data: format!("step={step}").into_bytes(),
                    }],
                )
                .unwrap();
        }
        assert_eq!(store.step_ids(), vec![3, 4, 5, 6, 7, 8]);
        assert_eq!(store.analytics_step_ids(), (0..9).collect::<Vec<u64>>());

        // Run `optimize_chains` with lowered `stripe_threshold_bytes = 512 KiB` (`embed` is `3 MiB` -> forces horizontal chunk-striping!)
        // and tight `max_open_bucket_fds = 3` (`6 steps * 2 sections = 12` buckets -> forces LRU FD eviction!).
        let opt_rep = store
            .optimize_chains(OptimizeConfig {
                preset: OptimizePreset::MinStorage,
                max_epoch_steps: 16,
                max_depth: 12,
                max_read_amplification: 3.5,
                stripe_threshold_bytes: 512 * 1024,
                stripe_chunk_bytes: 512 * 1024,
                max_open_bucket_fds: 3,
            })
            .unwrap();

        assert_eq!(opt_rep.optimized_steps, 6);
        assert_eq!(opt_rep.preserved_analytics_steps, 3);
        assert!(
            opt_rep.striped_tensors >= 1,
            "3 MiB tensor above 512 KiB threshold must use horizontal chunk-striping"
        );
        assert!(
            opt_rep.peak_open_bucket_fds <= 3,
            "bucket LRU FD pool exceeded cap: {}",
            opt_rep.peak_open_bucket_fds
        );
        assert!(
            opt_rep.reused_raw_blocks >= 6,
            "existing DERIVED_RNE + matching parent blocks must be reused raw without recompression"
        );
        assert!(
            opt_rep.bytes_after < opt_rep.bytes_before,
            "removing Batch 2 artificial keyframe barrier at step 6 must shrink storage ({} vs {})",
            opt_rep.bytes_after,
            opt_rep.bytes_before
        );

        // Check `manifest.max_chain_depth` upgraded from `4` to `12`, `AnalyticsOnly` preserved, and `Full` segments marked `BATCH_ID_UNPARTITIONED`!
        let mf = store.manifest_snapshot();
        assert_eq!(mf.max_chain_depth, 12);
        for seg in &mf.segments {
            match seg.tier_state {
                SegmentTierState::AnalyticsOnly => assert_eq!(seg.batch_id, 0),
                SegmentTierState::Full => {
                    assert_eq!(seg.batch_id, BATCH_ID_UNPARTITIONED);
                    // Verify 100% per-step block contiguity on disk inside each section!
                    let r = SegmentReader::open(&dir.join(crate::segment::segment_filename(seg.segment_id)), seg.segment_id).unwrap();
                    for want_w in [true, false] {
                        let mut sec_blocks: Vec<&SegBlockEntry> = r
                            .index()
                            .blocks
                            .iter()
                            .filter(|b| is_weights_section_class(b.tensor_class) == want_w)
                            .collect();
                        sec_blocks.sort_by_key(|b| b.file_offset);
                        for win in sec_blocks.windows(2) {
                            assert!(
                                win[0].step_id <= win[1].step_id,
                                "blocks in section must be monotonically grouped by step_id"
                            );
                            assert_eq!(win[0].file_offset + win[0].total_len, win[1].file_offset);
                        }
                    }
                }
            }
        }

        // Bit-exact verification of all `Full` steps, `AnalyticsOnly` summaries/views, and `SmallRecord`s!
        for (&sid, exp_w) in &expected_steps {
            let sd = store.read_step(sid).unwrap();
            let w_got = sd
                .tensors
                .iter()
                .find(|t| t.name == "embed" && t.tensor_class == TensorClass::Master)
                .unwrap();
            assert_eq!(&w_got.data, exp_w);
            assert_eq!(store.read_small_records(sid).unwrap()[0].data, format!("step={sid}").into_bytes());
        }
        assert_eq!(store.read_summary(None, None).unwrap().len(), 9);
        assert_eq!(store.read_view(None, None).unwrap().len(), 9);
        assert_eq!(store.verify().unwrap().n_steps, 9);

        // Resume online ingestion at step 9 (with `auto_prune_keep_steps = Some(2)`):
        // Step 9 MUST open a fresh partitioned `batch_id` with 100% Keyframe barrier, AND auto-prune MUST NOT unlink
        // the `BATCH_ID_UNPARTITIONED` optimized segments (`3..=8`)!
        store.configure_batch_policy(None, Some(Some(2)), None).unwrap();
        let f9 = make_hetero_f32(9);
        let raw_w9 = f32_to_bytes(&f9);
        let raw_d9 = u16_to_bytes(&f9.iter().map(|&x| rne_f32_to_bf16(x.to_bits())).collect::<Vec<_>>());
        store
            .ingest_step(
                9,
                &[
                    TensorInput {
                        name: "embed".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        data: raw_w9,
                    },
                    TensorInput {
                        name: "embed".to_string(),
                        tensor_class: TensorClass::Derived,
                        dtype: DType::BF16,
                        shape: vec![n_elems as u64],
                        data: raw_d9,
                    },
                    TensorInput {
                        name: "small_v".to_string(),
                        tensor_class: TensorClass::V,
                        dtype: DType::F32,
                        shape: vec![4096],
                        data: f32_to_bytes(&vec![1e-4_f32; 4096]),
                    },
                ],
                &[],
            )
            .unwrap();
        store.flush().unwrap();
        assert_eq!(
            store.step_ids(),
            vec![3, 4, 5, 6, 7, 8, 9],
            "UNPARTITIONED optimized segments must never be unlinked without rebase by O(1) auto-prune"
        );
        let blocks9: Vec<_> = store
            .inspect_blocks()
            .into_iter()
            .filter(|b| b.0 == 9)
            .collect();
        assert_eq!(blocks9.len(), 3);
        for (_, _, tc, pm, depth, _) in blocks9 {
            if tc != TensorClass::Derived {
                assert_eq!(pm, PredMode::None, "post-optimize online resume must emit 100% Keyframe barrier");
                assert_eq!(depth, 0);
            }
        }
        assert_eq!(store.verify().unwrap().n_steps, 10);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ingest_offline_series_file_ranges_striping_derived_rne_summaries_and_views() {
        let work = temp_test_dir("offline_ingest_e2e");
        fs::create_dir_all(&work).unwrap();
        let raw_blob_path = work.join("external_checkpoints.bin");
        let series_dir = work.join("series_out");

        // Write 6 steps of a 3-chunk (`3 * 65_536 = 196_608` elems = `768 KiB` f32) checkpoint into an external file
        // to exercise `OfflineTensorSource::FileRange` + horizontal striping (`stripe_threshold_bytes = 256 KiB`)!
        let n_elems = 3 * 65_536usize;
        let mut blob_file = File::create(&raw_blob_path).unwrap();
        let mut file_cursor = 0u64;
        let mut offline_steps = Vec::new();
        let mut expected_w: HashMap<u64, Vec<u8>> = HashMap::new();
        let mut expected_d: HashMap<u64, Vec<u8>> = HashMap::new();

        for s in 0..6u64 {
            let sid = (s + 1) * 100;
            let w_f32: Vec<f32> = (0..n_elems)
                .map(|i| {
                    let base = ((i % 2048) as f32) * 5e-4 - 0.5;
                    let upd = if (i + s as usize).is_multiple_of(32) {
                        (s as f32) * 2e-4
                    } else {
                        0.0
                    };
                    base + upd
                })
                .collect();
            let mut d_u16: Vec<u16> = w_f32.iter().map(|&x| rne_f32_to_bf16(x.to_bits())).collect();
            // Inject sparse non-RNE exception bits at index `65_540` (in stripe 1!) to test striped `DERIVED_RNE` exceptions!
            d_u16[65_540] ^= 1;

            let m_f32: Vec<f32> = vec![0.01 * (s as f32 + 1.0); n_elems];
            let v_f32: Vec<f32> = vec![1e-4 * (s as f32 + 1.0); n_elems];

            let w_bytes = f32_to_bytes(&w_f32);
            let d_bytes = u16_to_bytes(&d_u16);
            let m_bytes = f32_to_bytes(&m_f32);
            let v_bytes = f32_to_bytes(&v_f32);

            let w_off = file_cursor;
            blob_file.write_all(&w_bytes).unwrap();
            file_cursor += w_bytes.len() as u64;

            let d_off = file_cursor;
            blob_file.write_all(&d_bytes).unwrap();
            file_cursor += d_bytes.len() as u64;

            expected_w.insert(sid, w_bytes.clone());
            expected_d.insert(sid, d_bytes.clone());

            offline_steps.push(OfflineStepInput {
                step_id: sid,
                tensors: vec![
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::FileRange {
                            path: raw_blob_path.clone(),
                            offset: w_off,
                            byte_len: w_bytes.len(),
                        },
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::Derived,
                        dtype: DType::BF16,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::FileRange {
                            path: raw_blob_path.clone(),
                            offset: d_off,
                            byte_len: d_bytes.len(),
                        },
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::M,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(m_bytes)),
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::V,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(v_bytes)),
                    },
                ],
                small_records: vec![SmallRecord {
                    step_id: sid,
                    name: "tag".to_string(),
                    data: format!("offline-{sid}").into_bytes(),
                }],
            });
        }
        blob_file.sync_all().unwrap();
        drop(blob_file);

        // Pass steps out-of-order to verify automatic ascending `step_id` sorting!
        offline_steps.reverse();

        let mut scfg = SeriesConfig {
            segment_steps: 4,
            ..Default::default()
        };
        scfg.view.enabled = true;
        scfg.view.block_elems = 65_536;

        let (store, rep) = SeriesStore::ingest_offline_series(
            &series_dir,
            scfg,
            OptimizeConfig {
                preset: OptimizePreset::AutoKnee,
                stripe_threshold_bytes: 256 * 1024,
                stripe_chunk_bytes: 256 * 1024,
                max_open_bucket_fds: 4,
                ..Default::default()
            },
            offline_steps,
        )
        .unwrap();

        assert_eq!(rep.optimized_steps, 6);
        assert!(rep.striped_tensors >= 3);
        assert!(rep.peak_open_bucket_fds <= 4);
        assert_eq!(store.step_ids(), vec![100, 200, 300, 400, 500, 600]);

        for &sid in &[100u64, 200, 300, 400, 500, 600] {
            let sd = store.read_step(sid).unwrap();
            let got_w = sd
                .tensors
                .iter()
                .find(|t| t.name == "proj" && t.tensor_class == TensorClass::Master)
                .unwrap();
            let got_d = sd
                .tensors
                .iter()
                .find(|t| t.name == "proj" && t.tensor_class == TensorClass::Derived)
                .unwrap();
            assert_eq!(&got_w.data, &expected_w[&sid]);
            assert_eq!(&got_d.data, &expected_d[&sid], "striped DERIVED_RNE exception bit must roundtrip bit-identically");
            assert_eq!(
                store.read_small_records(sid).unwrap()[0].data,
                format!("offline-{sid}").into_bytes()
            );
        }

        let sums = store.read_summary(None, None).unwrap();
        assert_eq!(sums.len(), 6);
        for (idx, (_, row)) in sums.iter().enumerate() {
            let ts = &row[0].1;
            assert!((ts.flags & crate::summary::SUMMARY_FLAG_HAS_M) != 0);
            assert!((ts.flags & SUMMARY_FLAG_HAS_V) != 0);
            if idx > 0 {
                assert!((ts.flags & SUMMARY_FLAG_HAS_UPD_REF) != 0);
                assert!(ts.upd_ratio.is_finite() && ts.upd_ratio > 0.0);
            }
        }
        assert_eq!(store.read_view(None, None).unwrap().len(), 6);
        assert_eq!(store.verify().unwrap().n_steps, 6);

        // Compare striped `SEC_VIEW` + `SEC_SUMMARY` output against non-striped `ingest_offline_series` (`stripe_threshold = 64 MiB`)
        // to prove 100% bit-exact equivalence of striped `CKVW` + multi-epoch `CKSU` streaming!
        let unstriped_dir = work.join("series_unstriped_ref");
        let mut ref_steps = Vec::new();
        for (&sid, w_bytes) in &expected_w {
            let s = (sid / 100) - 1;
            let d_bytes = expected_d[&sid].clone();
            let m_bytes = f32_to_bytes(&vec![0.01 * (s as f32 + 1.0); n_elems]);
            let v_bytes = f32_to_bytes(&vec![1e-4 * (s as f32 + 1.0); n_elems]);
            ref_steps.push(OfflineStepInput {
                step_id: sid,
                tensors: vec![
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(w_bytes.clone())),
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::Derived,
                        dtype: DType::BF16,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(d_bytes)),
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::M,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(m_bytes)),
                    },
                    OfflineTensorEntry {
                        name: "proj".to_string(),
                        tensor_class: TensorClass::V,
                        dtype: DType::F32,
                        shape: vec![n_elems as u64],
                        source: OfflineTensorSource::Memory(TensorBytes::from_vec(v_bytes)),
                    },
                ],
                small_records: Vec::new(),
            });
        }
        let mut ref_scfg = SeriesConfig {
            segment_steps: 4,
            ..Default::default()
        };
        ref_scfg.view.enabled = true;
        ref_scfg.view.block_elems = 65_536;
        ref_scfg.view.view_keyframe = 3; // also test multi-epoch view keyframing!

        let striped_v_dir = work.join("series_striped_vkf3");
        let (store_striped_v, rep_sv) = SeriesStore::ingest_offline_series(
            &striped_v_dir,
            ref_scfg.clone(),
            OptimizeConfig {
                preset: OptimizePreset::AutoKnee,
                max_epoch_steps: 3, // multi-epoch CKBK + CKSU boundary test (`r0 = 0`, `r0 = 3`)!
                stripe_threshold_bytes: 256 * 1024,
                stripe_chunk_bytes: 256 * 1024,
                max_open_bucket_fds: 2, // strict 2-FD cap across 6 steps * (buckets + .part + .vpart)!
                ..Default::default()
            },
            ref_steps.clone(),
        )
        .unwrap();
        assert!(
            rep_sv.peak_open_bucket_fds <= 2,
            "peak_open_bucket_fds {} exceeded strict cap 2",
            rep_sv.peak_open_bucket_fds
        );

        let (store_ref_v, rep_rv) = SeriesStore::ingest_offline_series(
            &unstriped_dir,
            ref_scfg,
            OptimizeConfig {
                preset: OptimizePreset::AutoKnee,
                max_epoch_steps: 3,
                stripe_threshold_bytes: 64 * 1024 * 1024,
                stripe_chunk_bytes: 16 * 1024 * 1024,
                max_open_bucket_fds: 16,
                ..Default::default()
            },
            ref_steps,
        )
        .unwrap();
        assert_eq!(rep_rv.striped_tensors, 0);
        assert_eq!(
            store_striped_v.read_view(None, None).unwrap(),
            store_ref_v.read_view(None, None).unwrap(),
            "striped CKVW view reconstruction must be 100% bit-identical to unstriped encode_view_unit"
        );
        assert_eq!(
            store_striped_v.read_summary(None, None).unwrap(),
            store_ref_v.read_summary(None, None).unwrap(),
            "multi-epoch striped CKSU summary must be 100% bit-identical to unstriped SummaryAccumulator"
        );

        // Simulate a leftover `.optimize_tmp_99999_1/` directory from a `SIGKILL` crash and verify `open_recover` removes it!
        drop(store);
        let fake_crash_tmp = series_dir.join(".optimize_tmp_99999_1");
        fs::create_dir_all(&fake_crash_tmp).unwrap();
        fs::write(fake_crash_tmp.join("b_100_1.bin"), b"stale_bucket_bytes").unwrap();
        let (_recovered, rec_rep) = SeriesStore::open_recover(&series_dir, None).unwrap();
        assert!(!fake_crash_tmp.exists(), "open_recover must purge leftover .optimize_tmp_* directories");
        assert!(rec_rep.cleaned_temp_files >= 1);

        let _ = fs::remove_dir_all(&work);
    }
}
