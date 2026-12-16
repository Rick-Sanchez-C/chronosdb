//! Per-tensor, per-step exact `f64` summary statistics (`CKSU`, `SU-01`..`SU-05`).

use crc32c::crc32c;
use rayon::prelude::*;

use crate::error::{ChronosError, Result};
use crate::math::{bf16_to_f32, f16_to_f32};
use crate::types::{DType, MAGIC_SUMMARY};
use crate::wire::{ByteCursor, WIRE_VERSION_V3};

const SUMMARY_CHUNK_ELEMS: usize = 65_536;
const SUMMARY_PAR_THRESHOLD_ELEMS: usize = 262_144;

/// Fixed serialized byte length of a `CKSU` summary record (`SU-05`).
pub const SUMMARY_RECORD_LEN_V2: usize = 356;

/// Flag bit indicating Adam first-moment (`M`) stats are populated (`m_norm`, `m_absmax`).
pub const SUMMARY_FLAG_HAS_M: u16 = 1 << 0;
/// Flag bit indicating Adam second-moment (`V`) stats are populated (`v_min`, `v_max`, `v_hist`, `v_zeros`).
pub const SUMMARY_FLAG_HAS_V: u16 = 1 << 1;
/// Flag bit indicating `upd_norm`, `upd_ratio`, and `upd_ref_step` are populated against a prior saved step.
pub const SUMMARY_FLAG_HAS_UPD_REF: u16 = 1 << 2;
/// Flag bit indicating at least one finite negative `v < 0.0` value was observed.
pub const SUMMARY_FLAG_HAS_NEG_V: u16 = 1 << 3;
/// Mask of all defined `CKSU` flag bits.
pub const SUMMARY_FLAGS_KNOWN_MASK: u16 =
    SUMMARY_FLAG_HAS_M | SUMMARY_FLAG_HAS_V | SUMMARY_FLAG_HAS_UPD_REF | SUMMARY_FLAG_HAS_NEG_V;

/// Number of binary-exponent buckets in `v_hist`.
pub const V_HIST_BUCKETS: usize = 64;
/// Exponent offset such that bucket `i` covers `[2^(i - 56), 2^(i - 55))`.
pub const V_HIST_EXP_OFFSET: i32 = 56;

/// Exact `f64` statistics and `v` exponent histogram for a floating-point `Master` tensor at one step.
#[derive(Debug, Clone)]
pub struct TensorSummary {
    pub step_id: u64,
    pub tensor_id: u32,
    pub flags: u16,
    pub upd_ref_step: u64,
    pub w_norm: f64,
    pub m_norm: f64,
    pub m_absmax: f64,
    pub v_min: f64,
    pub v_max: f64,
    pub upd_norm: f64,
    pub upd_ratio: f64,
    pub nonfinite: u64,
    pub v_zeros: u32,
    pub v_hist: [u32; V_HIST_BUCKETS],
}

#[inline]
fn f64_eq_nan_aware(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

impl PartialEq for TensorSummary {
    fn eq(&self, other: &Self) -> bool {
        self.step_id == other.step_id
            && self.tensor_id == other.tensor_id
            && self.flags == other.flags
            && self.upd_ref_step == other.upd_ref_step
            && f64_eq_nan_aware(self.w_norm, other.w_norm)
            && f64_eq_nan_aware(self.m_norm, other.m_norm)
            && f64_eq_nan_aware(self.m_absmax, other.m_absmax)
            && f64_eq_nan_aware(self.v_min, other.v_min)
            && f64_eq_nan_aware(self.v_max, other.v_max)
            && f64_eq_nan_aware(self.upd_norm, other.upd_norm)
            && f64_eq_nan_aware(self.upd_ratio, other.upd_ratio)
            && self.nonfinite == other.nonfinite
            && self.v_zeros == other.v_zeros
            && self.v_hist == other.v_hist
    }
}

impl Eq for TensorSummary {}

/// Returns whether `dtype` is eligible for `TensorSummary` (`F32`, `BF16`, `F16`).
#[must_use]
pub const fn is_summary_eligible_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

#[inline]
fn validate_float_slice(raw: &[u8], dtype: DType, label: &str) -> Result<usize> {
    if !is_summary_eligible_dtype(dtype) {
        return Err(ChronosError::CorruptBlock(format!(
            "{label} dtype {dtype:?} is not eligible for TensorSummary (expected F32/BF16/F16)"
        )));
    }
    let elem_size = dtype.byte_size();
    if !raw.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "{label} buffer len {} not divisible by {elem_size}",
            raw.len()
        )));
    }
    Ok(raw.len() / elem_size)
}

#[inline]
fn read_elem_f64(raw: &[u8], dtype: DType, idx: usize) -> f64 {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            let bits = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            f32::from_bits(bits) as f64
        }
        DType::BF16 => {
            let off = idx * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            bf16_to_f32(bits) as f64
        }
        DType::F16 => {
            let off = idx * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            f16_to_f32(bits) as f64
        }
        _ => unreachable!("validated by validate_float_slice"),
    }
}

#[inline(always)]
fn for_each_f64(raw: &[u8], dtype: DType, mut f: impl FnMut(f64)) {
    match dtype {
        DType::F32 => {
            for &c in raw.as_chunks::<4>().0 {
                let bits = u32::from_le_bytes(c);
                f(f32::from_bits(bits) as f64);
            }
        }
        DType::BF16 => {
            for &c in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(c);
                f(bf16_to_f32(bits) as f64);
            }
        }
        DType::F16 => {
            for &c in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(c);
                f(f16_to_f32(bits) as f64);
            }
        }
        _ => unreachable!("validated by validate_float_slice"),
    }
}

#[inline(always)]
fn for_each_f64_pair(
    w_raw: &[u8],
    w_dtype: DType,
    p_raw: &[u8],
    p_dtype: DType,
    mut f: impl FnMut(f64, f64),
) {
    match (w_dtype, p_dtype) {
        (DType::F32, DType::F32) => {
            for (&wc, &pc) in w_raw.as_chunks::<4>().0.iter().zip(p_raw.as_chunks::<4>().0) {
                let wx = f32::from_bits(u32::from_le_bytes(wc)) as f64;
                let px = f32::from_bits(u32::from_le_bytes(pc)) as f64;
                f(wx, px);
            }
        }
        (DType::BF16, DType::BF16) => {
            for (&wc, &pc) in w_raw.as_chunks::<2>().0.iter().zip(p_raw.as_chunks::<2>().0) {
                let wx = bf16_to_f32(u16::from_le_bytes(wc)) as f64;
                let px = bf16_to_f32(u16::from_le_bytes(pc)) as f64;
                f(wx, px);
            }
        }
        (DType::F16, DType::F16) => {
            for (&wc, &pc) in w_raw.as_chunks::<2>().0.iter().zip(p_raw.as_chunks::<2>().0) {
                let wx = f16_to_f32(u16::from_le_bytes(wc)) as f64;
                let px = f16_to_f32(u16::from_le_bytes(pc)) as f64;
                f(wx, px);
            }
        }
        _ => {
            let n_elems = w_raw.len() / w_dtype.byte_size();
            for i in 0..n_elems {
                f(read_elem_f64(w_raw, w_dtype, i), read_elem_f64(p_raw, p_dtype, i));
            }
        }
    }
}

/// Partial `M` statistics computed in parallel for merging into [`SummaryAccumulator`].
#[derive(Debug, Clone, PartialEq)]
pub struct MStats {
    pub m_norm: f64,
    pub m_absmax: f64,
    pub nonfinite: u64,
}

/// Partial `V` statistics computed in parallel for merging into [`SummaryAccumulator`].
#[derive(Debug, Clone, PartialEq)]
pub struct VStats {
    pub v_min: f64,
    pub v_max: f64,
    pub v_zeros: u32,
    pub nonfinite: u64,
    pub has_neg_v: bool,
    pub v_hist: [u32; V_HIST_BUCKETS],
}

/// Incremental builder for [`TensorSummary`] allowing Section 2 (`Master`) and Section 3 (`M`/`V`)
/// to be streamed without keeping all three tensor classes resident in RAM simultaneously (`US-08`, `SU-06`).
#[derive(Debug, Clone)]
pub struct SummaryAccumulator {
    n_elems: usize,
    summary: TensorSummary,
}

impl SummaryAccumulator {
    /// Initializes a summary from `Master` weights and optional prior `Master` slice.
    pub fn from_master(
        step_id: u64,
        tensor_id: u32,
        w_raw: &[u8],
        w_dtype: DType,
        prev_w_opt: Option<(u64, &[u8], DType)>,
    ) -> Result<Self> {
        let n_elems = validate_float_slice(w_raw, w_dtype, "master")?;
        let mut flags: u16 = 0;
        let mut nonfinite: u64 = 0;
        let mut w_sq_sum = 0.0_f64;
        let w_es = w_dtype.byte_size();
        let n_chunks = n_elems.div_ceil(SUMMARY_CHUNK_ELEMS);

        let (upd_ref_step, upd_norm, w_norm) = if let Some((prev_step, prev_raw, prev_dtype)) =
            prev_w_opt
        {
            let prev_elems = validate_float_slice(prev_raw, prev_dtype, "prev_master")?;
            if prev_elems != n_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "prev_master element count {prev_elems} != master element count {n_elems}"
                )));
            }
            flags |= SUMMARY_FLAG_HAS_UPD_REF;
            let p_es = prev_dtype.byte_size();
            let chunk_fn = |c_idx: usize| -> (f64, f64, u64) {
                let start = c_idx * SUMMARY_CHUNK_ELEMS;
                let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
                let mut c_w_sq = 0.0_f64;
                let mut c_diff_sq = 0.0_f64;
                let mut c_nf = 0u64;
                for_each_f64_pair(
                    &w_raw[start * w_es..end * w_es],
                    w_dtype,
                    &prev_raw[start * p_es..end * p_es],
                    prev_dtype,
                    |wt, wp| {
                        if !wt.is_finite() {
                            c_nf = c_nf.saturating_add(1);
                        }
                        c_w_sq += wt * wt;
                        let d = wt - wp;
                        c_diff_sq += d * d;
                    },
                );
                (c_w_sq, c_diff_sq, c_nf)
            };
            let partials: Vec<(f64, f64, u64)> = if n_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
                (0..n_chunks).into_par_iter().map(chunk_fn).collect()
            } else {
                (0..n_chunks).map(chunk_fn).collect()
            };
            let mut diff_sq = 0.0_f64;
            for (c_w_sq, c_diff_sq, c_nf) in partials {
                w_sq_sum += c_w_sq;
                diff_sq += c_diff_sq;
                nonfinite = nonfinite.saturating_add(c_nf);
            }
            (prev_step, diff_sq.sqrt(), w_sq_sum.sqrt())
        } else {
            let chunk_fn = |c_idx: usize| -> (f64, u64) {
                let start = c_idx * SUMMARY_CHUNK_ELEMS;
                let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
                let mut c_w_sq = 0.0_f64;
                let mut c_nf = 0u64;
                for_each_f64(&w_raw[start * w_es..end * w_es], w_dtype, |x| {
                    if !x.is_finite() {
                        c_nf = c_nf.saturating_add(1);
                    }
                    c_w_sq += x * x;
                });
                (c_w_sq, c_nf)
            };
            let partials: Vec<(f64, u64)> = if n_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
                (0..n_chunks).into_par_iter().map(chunk_fn).collect()
            } else {
                (0..n_chunks).map(chunk_fn).collect()
            };
            for (c_w_sq, c_nf) in partials {
                w_sq_sum += c_w_sq;
                nonfinite = nonfinite.saturating_add(c_nf);
            }
            (u64::MAX, f64::NAN, w_sq_sum.sqrt())
        };

        let upd_ratio = if (flags & SUMMARY_FLAG_HAS_UPD_REF) == 0
            || w_norm == 0.0
            || !w_norm.is_finite()
            || !upd_norm.is_finite()
        {
            f64::NAN
        } else {
            upd_norm / w_norm
        };

        Ok(Self {
            n_elems,
            summary: TensorSummary {
                step_id,
                tensor_id,
                flags,
                upd_ref_step,
                w_norm,
                m_norm: f64::NAN,
                m_absmax: f64::NAN,
                v_min: f64::NAN,
                v_max: f64::NAN,
                upd_norm,
                upd_ratio,
                nonfinite,
                v_zeros: 0,
                v_hist: [0u32; V_HIST_BUCKETS],
            },
        })
    }

    /// Initializes a summary from `Master` weights with pre-accumulated `diff_sq` against `upd_ref_step` (`SU-06`).
    pub fn from_master_with_diff_sq(
        step_id: u64,
        tensor_id: u32,
        w_raw: &[u8],
        w_dtype: DType,
        upd_ref_step: Option<(u64, f64)>,
    ) -> Result<Self> {
        let mut acc = Self::from_master(step_id, tensor_id, w_raw, w_dtype, None)?;
        if let Some((ref_step, diff_sq)) = upd_ref_step {
            let unorm = diff_sq.sqrt();
            let uratio = if acc.summary.w_norm == 0.0
                || !acc.summary.w_norm.is_finite()
                || !unorm.is_finite()
            {
                f64::NAN
            } else {
                unorm / acc.summary.w_norm
            };
            acc.summary.flags |= SUMMARY_FLAG_HAS_UPD_REF;
            acc.summary.upd_ref_step = ref_step;
            acc.summary.upd_norm = unorm;
            acc.summary.upd_ratio = uratio;
        }
        Ok(acc)
    }

    /// Computes per-`65,536`-element `(c_w_sq, c_diff_sq, c_nonfinite)` partials for a chunk-aligned
    /// horizontal `Master` stripe so sequential accumulation across stripes achieves `0`-ULP IEEE-754
    /// equivalence with single-pass [`Self::from_master`].
    pub(crate) fn compute_master_chunk_partials(
        w_raw: &[u8],
        w_dtype: DType,
        prev_opt: Option<(&[u8], DType)>,
    ) -> Result<Vec<(f64, f64, u64)>> {
        let n_elems = validate_float_slice(w_raw, w_dtype, "master")?;
        let w_es = w_dtype.byte_size();
        let n_chunks = n_elems.div_ceil(SUMMARY_CHUNK_ELEMS);
        if let Some((prev_raw, prev_dtype)) = prev_opt {
            let prev_elems = validate_float_slice(prev_raw, prev_dtype, "prev_master")?;
            if prev_elems != n_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "prev_master element count {prev_elems} != master element count {n_elems}"
                )));
            }
            let p_es = prev_dtype.byte_size();
            let chunk_fn = |c_idx: usize| -> (f64, f64, u64) {
                let start = c_idx * SUMMARY_CHUNK_ELEMS;
                let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
                let mut c_w_sq = 0.0_f64;
                let mut c_diff_sq = 0.0_f64;
                let mut c_nf = 0u64;
                for_each_f64_pair(
                    &w_raw[start * w_es..end * w_es],
                    w_dtype,
                    &prev_raw[start * p_es..end * p_es],
                    prev_dtype,
                    |wt, wp| {
                        if !wt.is_finite() {
                            c_nf = c_nf.saturating_add(1);
                        }
                        c_w_sq += wt * wt;
                        let d = wt - wp;
                        c_diff_sq += d * d;
                    },
                );
                (c_w_sq, c_diff_sq, c_nf)
            };
            Ok(if n_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
                (0..n_chunks).into_par_iter().map(chunk_fn).collect()
            } else {
                (0..n_chunks).map(chunk_fn).collect()
            })
        } else {
            let chunk_fn = |c_idx: usize| -> (f64, f64, u64) {
                let start = c_idx * SUMMARY_CHUNK_ELEMS;
                let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
                let mut c_w_sq = 0.0_f64;
                let mut c_nf = 0u64;
                for_each_f64(&w_raw[start * w_es..end * w_es], w_dtype, |x| {
                    if !x.is_finite() {
                        c_nf = c_nf.saturating_add(1);
                    }
                    c_w_sq += x * x;
                });
                (c_w_sq, 0.0, c_nf)
            };
            Ok(if n_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
                (0..n_chunks).into_par_iter().map(chunk_fn).collect()
            } else {
                (0..n_chunks).map(chunk_fn).collect()
            })
        }
    }

    /// Computes per-`65,536`-element `(c_m_sq, c_absmax, c_has_nan, c_nonfinite)` partials for a
    /// chunk-aligned horizontal `M` stripe with `0`-ULP equivalence to [`Self::compute_m_stats`].
    pub(crate) fn compute_m_chunk_partials(
        m_raw: &[u8],
        m_dtype: DType,
        expected_elems: usize,
    ) -> Result<Vec<(f64, f64, bool, u64)>> {
        let m_elems = validate_float_slice(m_raw, m_dtype, "m")?;
        if m_elems != expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "m element count {m_elems} != master element count {expected_elems}",
            )));
        }
        let m_es = m_dtype.byte_size();
        let n_chunks = m_elems.div_ceil(SUMMARY_CHUNK_ELEMS);
        let chunk_fn = |c_idx: usize| -> (f64, f64, bool, u64) {
            let start = c_idx * SUMMARY_CHUNK_ELEMS;
            let end = (start + SUMMARY_CHUNK_ELEMS).min(m_elems);
            let mut c_m_sq = 0.0_f64;
            let mut c_absmax = 0.0_f64;
            let mut c_nan = false;
            let mut c_nf = 0u64;
            for_each_f64(&m_raw[start * m_es..end * m_es], m_dtype, |x| {
                if !x.is_finite() {
                    c_nf = c_nf.saturating_add(1);
                }
                if x.is_nan() {
                    c_nan = true;
                } else {
                    let ax = x.abs();
                    if ax > c_absmax {
                        c_absmax = ax;
                    }
                }
                c_m_sq += x * x;
            });
            (c_m_sq, c_absmax, c_nan, c_nf)
        };
        Ok(if m_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
            (0..n_chunks).into_par_iter().map(chunk_fn).collect()
        } else {
            (0..n_chunks).map(chunk_fn).collect()
        })
    }

    /// Computes partial `M` summary stats without mutating self (safe for parallel batch reduction).
    pub fn compute_m_stats(m_raw: &[u8], m_dtype: DType, expected_elems: usize) -> Result<MStats> {
        let m_elems = validate_float_slice(m_raw, m_dtype, "m")?;
        if m_elems != expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "m element count {m_elems} != master element count {expected_elems}",
            )));
        }
        let m_es = m_dtype.byte_size();
        let n_chunks = m_elems.div_ceil(SUMMARY_CHUNK_ELEMS);
        let chunk_fn = |c_idx: usize| -> (f64, f64, bool, u64) {
            let start = c_idx * SUMMARY_CHUNK_ELEMS;
            let end = (start + SUMMARY_CHUNK_ELEMS).min(m_elems);
            let mut c_m_sq = 0.0_f64;
            let mut c_absmax = 0.0_f64;
            let mut c_nan = false;
            let mut c_nf = 0u64;
            for_each_f64(&m_raw[start * m_es..end * m_es], m_dtype, |x| {
                if !x.is_finite() {
                    c_nf = c_nf.saturating_add(1);
                }
                if x.is_nan() {
                    c_nan = true;
                } else {
                    let ax = x.abs();
                    if ax > c_absmax {
                        c_absmax = ax;
                    }
                }
                c_m_sq += x * x;
            });
            (c_m_sq, c_absmax, c_nan, c_nf)
        };
        let partials: Vec<(f64, f64, bool, u64)> = if m_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
            (0..n_chunks).into_par_iter().map(chunk_fn).collect()
        } else {
            (0..n_chunks).map(chunk_fn).collect()
        };
        let mut m_sq_sum = 0.0_f64;
        let mut absmax = 0.0_f64;
        let mut has_nan = false;
        let mut nonfinite = 0u64;
        for (c_m_sq, c_absmax, c_nan, c_nf) in partials {
            m_sq_sum += c_m_sq;
            if c_absmax > absmax {
                absmax = c_absmax;
            }
            has_nan |= c_nan;
            nonfinite = nonfinite.saturating_add(c_nf);
        }
        Ok(MStats {
            m_norm: m_sq_sum.sqrt(),
            m_absmax: if has_nan { f64::NAN } else { absmax },
            nonfinite,
        })
    }

    /// Merges precomputed `MStats` into this accumulator.
    pub fn apply_m_stats(&mut self, stats: &MStats) {
        self.summary.flags |= SUMMARY_FLAG_HAS_M;
        self.summary.nonfinite = self.summary.nonfinite.saturating_add(stats.nonfinite);
        self.summary.m_norm = stats.m_norm;
        self.summary.m_absmax = stats.m_absmax;
    }

    /// Incorporates Adam first-moment (`M`) stats into this summary accumulator.
    pub fn add_m(&mut self, m_raw: &[u8], m_dtype: DType) -> Result<()> {
        let stats = Self::compute_m_stats(m_raw, m_dtype, self.n_elems)?;
        self.apply_m_stats(&stats);
        Ok(())
    }

    /// Computes partial `V` summary stats without mutating self (safe for parallel batch reduction).
    pub fn compute_v_stats(v_raw: &[u8], v_dtype: DType, expected_elems: usize) -> Result<VStats> {
        let v_elems = validate_float_slice(v_raw, v_dtype, "v")?;
        if v_elems != expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "v element count {v_elems} != master element count {expected_elems}",
            )));
        }
        if expected_elems == 0 {
            return Ok(VStats {
                v_min: f64::NAN,
                v_max: f64::NAN,
                v_zeros: 0,
                nonfinite: 0,
                has_neg_v: false,
                v_hist: [0u32; V_HIST_BUCKETS],
            });
        }
        let v_es = v_dtype.byte_size();
        let n_chunks = expected_elems.div_ceil(SUMMARY_CHUNK_ELEMS);
        let chunk_fn = |c_idx: usize| -> (f64, f64, bool, u64, u32, bool, [u32; V_HIST_BUCKETS]) {
            let start = c_idx * SUMMARY_CHUNK_ELEMS;
            let end = (start + SUMMARY_CHUNK_ELEMS).min(expected_elems);
            let mut c_min = f64::INFINITY;
            let mut c_max = f64::NEG_INFINITY;
            let mut c_nan = false;
            let mut c_nf = 0u64;
            let mut c_zeros = 0u32;
            let mut c_neg = false;
            let mut c_hist = [0u32; V_HIST_BUCKETS];

            for_each_f64(&v_raw[start * v_es..end * v_es], v_dtype, |x| {
                if !x.is_finite() {
                    c_nf = c_nf.saturating_add(1);
                    if x.is_nan() {
                        c_nan = true;
                    }
                } else if x == 0.0 {
                    c_zeros = c_zeros.saturating_add(1);
                } else if x < 0.0 {
                    c_neg = true;
                } else {
                    let raw_exp = ((x.to_bits() >> 52) & 0x7FF) as i32;
                    let bucket = if raw_exp == 0 {
                        0
                    } else {
                        ((raw_exp - 1023) + V_HIST_EXP_OFFSET).clamp(0, 63) as usize
                    };
                    c_hist[bucket] = c_hist[bucket].saturating_add(1);
                }
                if !x.is_nan() {
                    if x < c_min {
                        c_min = x;
                    }
                    if x > c_max {
                        c_max = x;
                    }
                }
            });
            (c_min, c_max, c_nan, c_nf, c_zeros, c_neg, c_hist)
        };
        let partials = if expected_elems >= SUMMARY_PAR_THRESHOLD_ELEMS {
            (0..n_chunks).into_par_iter().map(chunk_fn).collect::<Vec<_>>()
        } else {
            (0..n_chunks).map(chunk_fn).collect::<Vec<_>>()
        };

        let mut cur_min = f64::INFINITY;
        let mut cur_max = f64::NEG_INFINITY;
        let mut has_nan = false;
        let mut nonfinite = 0u64;
        let mut v_zeros = 0u32;
        let mut has_neg_v = false;
        let mut v_hist = [0u32; V_HIST_BUCKETS];

        for (c_min, c_max, c_nan, c_nf, c_zeros, c_neg, c_hist) in partials {
            if c_min < cur_min {
                cur_min = c_min;
            }
            if c_max > cur_max {
                cur_max = c_max;
            }
            has_nan |= c_nan;
            nonfinite = nonfinite.saturating_add(c_nf);
            v_zeros = v_zeros.saturating_add(c_zeros);
            has_neg_v |= c_neg;
            for (dst, &src) in v_hist.iter_mut().zip(c_hist.iter()) {
                *dst = dst.saturating_add(src);
            }
        }

        Ok(VStats {
            v_min: if has_nan { f64::NAN } else { cur_min },
            v_max: if has_nan { f64::NAN } else { cur_max },
            v_zeros,
            nonfinite,
            has_neg_v,
            v_hist,
        })
    }

    /// Merges precomputed `VStats` into this accumulator.
    pub fn apply_v_stats(&mut self, stats: &VStats) {
        self.summary.flags |= SUMMARY_FLAG_HAS_V;
        if stats.has_neg_v {
            self.summary.flags |= SUMMARY_FLAG_HAS_NEG_V;
        }
        self.summary.nonfinite = self.summary.nonfinite.saturating_add(stats.nonfinite);
        self.summary.v_zeros = self.summary.v_zeros.saturating_add(stats.v_zeros);
        self.summary.v_min = stats.v_min;
        self.summary.v_max = stats.v_max;
        for (dst, &src) in self.summary.v_hist.iter_mut().zip(stats.v_hist.iter()) {
            *dst = dst.saturating_add(src);
        }
    }

    /// Incorporates Adam second-moment (`V`) stats and exponent histogram into this summary accumulator.
    pub fn add_v(&mut self, v_raw: &[u8], v_dtype: DType) -> Result<()> {
        let stats = Self::compute_v_stats(v_raw, v_dtype, self.n_elems)?;
        self.apply_v_stats(&stats);
        Ok(())
    }

    /// Finalizes and returns the built [`TensorSummary`].
    #[must_use]
    pub fn finish(self) -> TensorSummary {
        self.summary
    }
}

impl TensorSummary {
    /// Computes exact `f64` summary statistics for a `Master` tensor and optional `M`, `V`, and `prev_w` tensors.
    pub fn compute(
        step_id: u64,
        tensor_id: u32,
        w_raw: &[u8],
        w_dtype: DType,
        m_opt: Option<(&[u8], DType)>,
        v_opt: Option<(&[u8], DType)>,
        prev_w_opt: Option<(u64, &[u8], DType)>,
    ) -> Result<Self> {
        let mut acc = SummaryAccumulator::from_master(step_id, tensor_id, w_raw, w_dtype, prev_w_opt)?;
        if let Some((m_raw, m_dtype)) = m_opt {
            acc.add_m(m_raw, m_dtype)?;
        }
        if let Some((v_raw, v_dtype)) = v_opt {
            acc.add_v(v_raw, v_dtype)?;
        }
        Ok(acc.finish())
    }

    /// Computes an approximate quantile `p in [0.0, 1.0]` from `v_zeros` and `v_hist` (`SU-02`).
    ///
    /// Returns `0.0` when the quantile falls in `v_zeros`, the bucket's lower bound `2^(i - 56)`
    /// when it falls in bucket `i`, or `f64::NAN` if `V` is absent, empty, or `p` is outside `[0, 1]`.
    #[must_use]
    pub fn quantile(&self, p: f64) -> f64 {
        if (self.flags & SUMMARY_FLAG_HAS_V) == 0 || !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let mut total: u64 = self.v_zeros as u64;
        for &cnt in &self.v_hist {
            total = total.saturating_add(cnt as u64);
        }
        if total == 0 {
            return f64::NAN;
        }
        let rank = ((p * ((total - 1) as f64)).floor() as u64).min(total - 1);
        let mut acc: u64 = self.v_zeros as u64;
        if rank < acc {
            return 0.0;
        }
        for (i, &cnt) in self.v_hist.iter().enumerate() {
            acc = acc.saturating_add(cnt as u64);
            if acc > rank {
                return 2.0_f64.powi(i as i32 - V_HIST_EXP_OFFSET);
            }
        }
        2.0_f64.powi(63 - V_HIST_EXP_OFFSET)
    }

    /// Returns the 1st percentile estimate (`p = 0.01`) from `v_hist`.
    #[must_use]
    pub fn p1(&self) -> f64 {
        self.quantile(0.01)
    }

    /// Returns the median estimate (`p = 0.50`) from `v_hist`.
    #[must_use]
    pub fn p50(&self) -> f64 {
        self.quantile(0.50)
    }

    /// Returns the 99th percentile estimate (`p = 0.99`) from `v_hist`.
    #[must_use]
    pub fn p99(&self) -> f64 {
        self.quantile(0.99)
    }

    /// Serializes this summary into an exact 356-byte little-endian `CKSU` record (`SU-05`).
    pub fn encode(&self) -> Result<Vec<u8>> {
        if (self.flags & !SUMMARY_FLAGS_KNOWN_MASK) != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "unsupported TensorSummary reserved flags: 0x{:04x}",
                self.flags
            )));
        }
        let mut out = Vec::with_capacity(SUMMARY_RECORD_LEN_V2);
        out.extend_from_slice(&MAGIC_SUMMARY);
        out.extend_from_slice(&WIRE_VERSION_V3.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.step_id.to_le_bytes());
        out.extend_from_slice(&self.tensor_id.to_le_bytes());
        out.extend_from_slice(&self.v_zeros.to_le_bytes());
        out.extend_from_slice(&self.nonfinite.to_le_bytes());
        out.extend_from_slice(&self.upd_ref_step.to_le_bytes());
        out.extend_from_slice(&self.w_norm.to_bits().to_le_bytes());
        out.extend_from_slice(&self.m_norm.to_bits().to_le_bytes());
        out.extend_from_slice(&self.m_absmax.to_bits().to_le_bytes());
        out.extend_from_slice(&self.v_min.to_bits().to_le_bytes());
        out.extend_from_slice(&self.v_max.to_bits().to_le_bytes());
        out.extend_from_slice(&self.upd_norm.to_bits().to_le_bytes());
        out.extend_from_slice(&self.upd_ratio.to_bits().to_le_bytes());
        for &cnt in &self.v_hist {
            out.extend_from_slice(&cnt.to_le_bytes());
        }
        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), SUMMARY_RECORD_LEN_V2);
        Ok(out)
    }

    /// Decodes and validates a 356-byte `CKSU` summary record (`SU-05`).
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_SUMMARY {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < SUMMARY_RECORD_LEN_V2 {
            return Err(ChronosError::TruncatedInput);
        }
        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;

        let step_id = cur.read_u64()?;
        let tensor_id = cur.read_u32()?;
        let v_zeros = cur.read_u32()?;
        let nonfinite = cur.read_u64()?;
        let upd_ref_step = cur.read_u64()?;
        let w_norm = f64::from_bits(cur.read_u64()?);
        let m_norm = f64::from_bits(cur.read_u64()?);
        let m_absmax = f64::from_bits(cur.read_u64()?);
        let v_min = f64::from_bits(cur.read_u64()?);
        let v_max = f64::from_bits(cur.read_u64()?);
        let upd_norm = f64::from_bits(cur.read_u64()?);
        let upd_ratio = f64::from_bits(cur.read_u64()?);
        let mut v_hist = [0u32; V_HIST_BUCKETS];
        for slot in &mut v_hist {
            *slot = cur.read_u32()?;
        }
        let expected_crc = cur.read_u32()?;
        cur.ensure_eof("TensorSummary")?;

        let actual_crc = crc32c(&buf[..SUMMARY_RECORD_LEN_V2 - 4]);
        if expected_crc != actual_crc {
            return Err(ChronosError::CrcMismatch {
                context: "TensorSummary",
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        if (flags & !SUMMARY_FLAGS_KNOWN_MASK) != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "TensorSummary non-zero reserved flags: 0x{flags:04x}"
            )));
        }

        Ok(Self {
            step_id,
            tensor_id,
            flags,
            upd_ref_step,
            w_norm,
            m_norm,
            m_absmax,
            v_min,
            v_max,
            upd_norm,
            upd_ratio,
            nonfinite,
            v_zeros,
            v_hist,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16};

    fn to_le_f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    }

    #[test]
    fn summary_wire_roundtrip_all_nonzero_fields() {
        let mut v_hist = [0u32; V_HIST_BUCKETS];
        for (i, slot) in v_hist.iter_mut().enumerate() {
            *slot = (i as u32) * 17 + 3;
        }
        let s = TensorSummary {
            step_id: 0x0123_4567_89ab_cdef,
            tensor_id: 42,
            flags: SUMMARY_FLAG_HAS_M
                | SUMMARY_FLAG_HAS_V
                | SUMMARY_FLAG_HAS_UPD_REF
                | SUMMARY_FLAG_HAS_NEG_V,
            upd_ref_step: 41,
            w_norm: 12.345,
            m_norm: 0.678,
            m_absmax: 0.25,
            v_min: -1e-5,
            v_max: 4.5,
            upd_norm: 0.0123,
            upd_ratio: 0.001,
            nonfinite: 7,
            v_zeros: 19,
            v_hist,
        };
        let encoded = s.encode().unwrap();
        assert_eq!(encoded.len(), SUMMARY_RECORD_LEN_V2);
        let decoded = TensorSummary::decode(&encoded).unwrap();
        assert_eq!(decoded, s);
    }

    #[test]
    fn summary_nan_equality_and_nan_propagation() {
        let w = to_le_f32_bytes(&[1.0, 2.0, -2.0]);
        let m = to_le_f32_bytes(&[3.5, f32::NAN, -10.0]);
        let v = to_le_f32_bytes(&[1e-4, f32::NAN, 0.5]);

        let s1 = TensorSummary::compute(0, 1, &w, DType::F32, Some((&m, DType::F32)), Some((&v, DType::F32)), None).unwrap();
        let s2 = TensorSummary::decode(&s1.encode().unwrap()).unwrap();

        assert_eq!(s1, s2);
        assert!(s1.m_absmax.is_nan(), "m_absmax must propagate NaN");
        assert!(s1.m_norm.is_nan());
        assert!(s1.v_min.is_nan(), "v_min must propagate NaN");
        assert!(s1.v_max.is_nan(), "v_max must propagate NaN");
        assert!(s1.upd_norm.is_nan());
        assert!(s1.upd_ratio.is_nan());
        assert_eq!(s1.upd_ref_step, u64::MAX);
        assert_eq!(s1.flags & SUMMARY_FLAG_HAS_UPD_REF, 0);
        assert_eq!(s1.nonfinite, 2);
    }

    #[test]
    fn summary_histogram_clamping_zeros_negative_and_quantiles() {
        let w = to_le_f32_bytes(&[1.0; 10]);
        let v = to_le_f32_bytes(&[
            -0.0,
            0.0,
            2.0_f32.powi(-80), // -> bucket 0
            2.0_f32.powi(-56), // -> bucket 0
            2.0_f32.powi(-55), // -> bucket 1
            2.0_f32.powi(-10), // -> bucket 46
            2.0_f32.powi(7),   // -> bucket 63
            2.0_f32.powi(8),   // -> bucket 63
            2.0_f32.powi(20),  // -> bucket 63
            f32::INFINITY,     // -> nonfinite only
        ]);
        let s = TensorSummary::compute(5, 0, &w, DType::F32, None, Some((&v, DType::F32)), None).unwrap();
        assert_eq!(s.v_zeros, 2);
        assert_eq!(s.v_hist[0], 2);
        assert_eq!(s.v_hist[1], 1);
        assert_eq!(s.v_hist[46], 1);
        assert_eq!(s.v_hist[63], 3);
        assert_eq!(s.nonfinite, 1);
        assert_eq!(s.flags & SUMMARY_FLAG_HAS_NEG_V, 0);
        assert_eq!(s.p1(), 0.0);
        assert_eq!(s.p50(), 2.0_f64.powi(-55));
        assert_eq!(s.p99(), 2.0_f64.powi(7));
        assert!(s.quantile(-0.1).is_nan());
        assert!(s.quantile(1.1).is_nan());

        // Negative finite v sets FLAG_HAS_NEG_V without entering v_hist
        let v_neg = to_le_f32_bytes(&[-0.25; 10]);
        let s_neg = TensorSummary::compute(6, 0, &w, DType::F32, None, Some((&v_neg, DType::F32)), None).unwrap();
        assert_ne!(s_neg.flags & SUMMARY_FLAG_HAS_NEG_V, 0);
        assert_eq!(s_neg.v_min, -0.25);
        assert_eq!(s_neg.v_max, -0.25);
        assert!(s_neg.p50().is_nan());
    }

    #[test]
    fn summary_sparse_upd_ref_step_and_bf16_f16() {
        let w0_vals = [1.0f32, -2.0, 0.5, 4.0];
        let w1_vals = [1.5f32, -2.0, 1.5, 4.0];
        let w0_bf16: Vec<u8> = w0_vals
            .iter()
            .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
            .collect();
        let w1_bf16: Vec<u8> = w1_vals
            .iter()
            .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
            .collect();

        let s_bf16 = TensorSummary::compute(
            500,
            3,
            &w1_bf16,
            DType::BF16,
            None,
            None,
            Some((0, &w0_bf16, DType::BF16)),
        )
        .unwrap();
        assert_eq!(s_bf16.upd_ref_step, 0);
        assert_ne!(s_bf16.flags & SUMMARY_FLAG_HAS_UPD_REF, 0);
        let expected_upd = (0.5_f64 * 0.5 + 1.0 * 1.0).sqrt();
        assert!((s_bf16.upd_norm - expected_upd).abs() < 1e-12);
        assert!((s_bf16.upd_ratio - (expected_upd / s_bf16.w_norm)).abs() < 1e-12);

        let w0_f16: Vec<u8> = w0_vals
            .iter()
            .flat_map(|v| rne_f32_to_fp16(v.to_bits()).to_le_bytes())
            .collect();
        let s_f16 = TensorSummary::compute(10, 4, &w0_f16, DType::F16, None, None, None).unwrap();
        let expected_w_norm = (1.0_f64 + 4.0 + 0.25 + 16.0).sqrt();
        assert!((s_f16.w_norm - expected_w_norm).abs() < 1e-12);

        // SummaryAccumulator with precomputed diff_sq matches TensorSummary::compute identically
        let diff_sq = (1.5f64 - 1.0).powi(2) + (1.5f64 - 0.5).powi(2);
        let acc = SummaryAccumulator::from_master_with_diff_sq(
            500,
            3,
            &w1_bf16,
            DType::BF16,
            Some((0, diff_sq)),
        )
        .unwrap();
        assert_eq!(acc.finish(), s_bf16);
    }

    #[test]
    fn summary_rejects_corruption_and_truncation() {
        let w = to_le_f32_bytes(&[1.0, 2.0]);
        let s = TensorSummary::compute(1, 0, &w, DType::F32, None, None, None).unwrap();
        let bytes = s.encode().unwrap();

        // Bad magic
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(matches!(TensorSummary::decode(&bad).unwrap_err(), ChronosError::InvalidMagic));

        // Wrong version
        let mut bad = bytes.clone();
        bad[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(
            TensorSummary::decode(&bad).unwrap_err(),
            ChronosError::UnsupportedVersion(99)
        ));

        // 1-bit flip in flags without re-signing CRC -> CrcMismatch (CRC checked before reserved bits)
        let mut flipped_flag = bytes.clone();
        flipped_flag[7] ^= 0x80;
        assert!(matches!(
            TensorSummary::decode(&flipped_flag).unwrap_err(),
            ChronosError::CrcMismatch { context: "TensorSummary", .. }
        ));

        // Reserved flag bit with valid re-signed CRC -> CorruptBlock
        let mut bad = bytes.clone();
        bad[6..8].copy_from_slice(&0x8000u16.to_le_bytes());
        let new_crc = crc32c(&bad[..SUMMARY_RECORD_LEN_V2 - 4]);
        bad[SUMMARY_RECORD_LEN_V2 - 4..].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            TensorSummary::decode(&bad).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Truncated
        assert!(matches!(
            TensorSummary::decode(&bytes[..SUMMARY_RECORD_LEN_V2 - 1]).unwrap_err(),
            ChronosError::TruncatedInput
        ));

        // Trailing bytes
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(matches!(
            TensorSummary::decode(&extra).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // 1-bit flip -> CrcMismatch
        let mut flipped = bytes;
        flipped[120] ^= 0x01;
        assert!(matches!(
            TensorSummary::decode(&flipped).unwrap_err(),
            ChronosError::CrcMismatch { context: "TensorSummary", .. }
        ));
    }

    #[test]
    fn summary_parallel_large_multichunk_determinism_and_parity() {
        let n_elems = 300_000usize; // > SUMMARY_PAR_THRESHOLD_ELEMS (262_144), 5 chunks
        let w_f32: Vec<f32> = (0..n_elems)
            .map(|i| (((i % 1024) as f32) - 512.0) * 1e-3)
            .collect();
        let prev_f32: Vec<f32> = (0..n_elems)
            .map(|i| (((i % 1024) as f32) - 512.0) * 1e-3 - 1e-4)
            .collect();
        let mut m_f32: Vec<f32> = (0..n_elems)
            .map(|i| (((i % 257) as f32) - 128.0) * 1e-4)
            .collect();
        let mut v_f32: Vec<f32> = (0..n_elems)
            .map(|i| {
                if i % 10 == 0 {
                    if i % 20 == 0 { -0.0 } else { 0.0 }
                } else {
                    2.0_f32.powi(((i % 60) as i32) - 50)
                }
            })
            .collect();

        // Inject negative v in tail chunk
        v_f32[n_elems - 5] = -0.125;

        let w_raw = to_le_f32_bytes(&w_f32);
        let prev_raw = to_le_f32_bytes(&prev_f32);
        let m_raw = to_le_f32_bytes(&m_f32);
        let v_raw = to_le_f32_bytes(&v_f32);

        let s_compute = TensorSummary::compute(
            7,
            2,
            &w_raw,
            DType::F32,
            Some((&m_raw, DType::F32)),
            Some((&v_raw, DType::F32)),
            Some((6, &prev_raw, DType::F32)),
        )
        .unwrap();

        let mut acc = SummaryAccumulator::from_master(
            7,
            2,
            &w_raw,
            DType::F32,
            Some((6, &prev_raw, DType::F32)),
        )
        .unwrap();
        acc.add_m(&m_raw, DType::F32).unwrap();
        acc.add_v(&v_raw, DType::F32).unwrap();
        let s_acc = acc.finish();
        assert_eq!(s_compute, s_acc);

        // Bit-identical determinism across repeated parallel runs
        let s_repeat = TensorSummary::compute(
            7,
            2,
            &w_raw,
            DType::F32,
            Some((&m_raw, DType::F32)),
            Some((&v_raw, DType::F32)),
            Some((6, &prev_raw, DType::F32)),
        )
        .unwrap();
        assert_eq!(s_compute.w_norm.to_bits(), s_repeat.w_norm.to_bits());
        assert_eq!(s_compute.upd_norm.to_bits(), s_repeat.upd_norm.to_bits());
        assert_eq!(s_compute.upd_ratio.to_bits(), s_repeat.upd_ratio.to_bits());
        assert_eq!(s_compute.m_norm.to_bits(), s_repeat.m_norm.to_bits());
        assert_eq!(s_compute.m_absmax.to_bits(), s_repeat.m_absmax.to_bits());
        assert_eq!(s_compute.v_min.to_bits(), s_repeat.v_min.to_bits());
        assert_eq!(s_compute.v_max.to_bits(), s_repeat.v_max.to_bits());
        assert_eq!(s_compute.v_hist, s_repeat.v_hist);
        assert_eq!(s_compute.v_zeros, 30_000);
        assert_ne!(s_compute.flags & SUMMARY_FLAG_HAS_NEG_V, 0);

        // Parity with from_master_with_diff_sq using identical 65_536-elem chunk summation tree
        let mut chunk_diff_sq = 0.0_f64;
        for c_idx in 0..n_elems.div_ceil(SUMMARY_CHUNK_ELEMS) {
            let start = c_idx * SUMMARY_CHUNK_ELEMS;
            let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
            chunk_diff_sq += crate::block::chunk_diff_sq_f64(
                DType::F32,
                &w_raw[start * 4..end * 4],
                &prev_raw[start * 4..end * 4],
            )
            .unwrap();
        }
        let mut acc_diff = SummaryAccumulator::from_master_with_diff_sq(
            7,
            2,
            &w_raw,
            DType::F32,
            Some((6, chunk_diff_sq)),
        )
        .unwrap();
        acc_diff.add_m(&m_raw, DType::F32).unwrap();
        acc_diff.add_v(&v_raw, DType::F32).unwrap();
        let s_diff = acc_diff.finish();
        assert_eq!(s_diff, s_compute);
        assert_eq!(s_diff.upd_norm.to_bits(), s_compute.upd_norm.to_bits());
        assert_eq!(s_diff.upd_ratio.to_bits(), s_compute.upd_ratio.to_bits());

        // Mixed dtypes (w=F32, prev=BF16) parity and NaN propagation across chunk boundaries
        let prev_bf16: Vec<u8> = prev_f32
            .iter()
            .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
            .collect();
        let s_mixed = TensorSummary::compute(
            8,
            3,
            &w_raw,
            DType::F32,
            None,
            None,
            Some((7, &prev_bf16, DType::BF16)),
        )
        .unwrap();
        let mut mixed_diff_sq = 0.0_f64;
        for c_idx in 0..n_elems.div_ceil(SUMMARY_CHUNK_ELEMS) {
            let start = c_idx * SUMMARY_CHUNK_ELEMS;
            let end = (start + SUMMARY_CHUNK_ELEMS).min(n_elems);
            let mut c_sum = 0.0_f64;
            for_each_f64_pair(
                &w_raw[start * 4..end * 4],
                DType::F32,
                &prev_bf16[start * 2..end * 2],
                DType::BF16,
                |wt, wp| {
                    let d = wt - wp;
                    c_sum += d * d;
                },
            );
            mixed_diff_sq += c_sum;
        }
        let s_mixed_diff = SummaryAccumulator::from_master_with_diff_sq(
            8,
            3,
            &w_raw,
            DType::F32,
            Some((7, mixed_diff_sq)),
        )
        .unwrap()
        .finish();
        assert_eq!(s_mixed, s_mixed_diff);
        assert_eq!(s_mixed.upd_norm.to_bits(), s_mixed_diff.upd_norm.to_bits());

        // NaN injected in chunk 2 and chunk 4 propagates
        m_f32[150_000] = f32::NAN;
        v_f32[290_000] = f32::NAN;
        let m_nan = to_le_f32_bytes(&m_f32);
        let v_nan = to_le_f32_bytes(&v_f32);
        let s_nan = TensorSummary::compute(
            9,
            4,
            &w_raw,
            DType::F32,
            Some((&m_nan, DType::F32)),
            Some((&v_nan, DType::F32)),
            None,
        )
        .unwrap();
        assert!(s_nan.m_absmax.is_nan());
        assert!(s_nan.m_norm.is_nan());
        assert!(s_nan.v_min.is_nan());
        assert!(s_nan.v_max.is_nan());
        assert_eq!(s_nan.nonfinite, 2);
    }
}
