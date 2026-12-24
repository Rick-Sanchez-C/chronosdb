//! Controlled-lossy `f32` weight view codec (`CKVW`, `VW-01`..`VW-05`) with closed-loop reconstruction and per-block `xxh3_64`.

use crc32c::crc32c;
use rayon::prelude::*;
use xxhash_rust::xxh3::xxh3_64;

use crate::block::{compress_zstd_tls, decompress_zstd_tls_exact};
use crate::error::{ChronosError, Result};
use crate::math::{inv_zz32, raw_floats_to_f32, zz32};
use crate::types::{DType, ViewBlockMode, ViewResidualCodec, MAGIC_VIEW};
use crate::wire::{ByteCursor, WIRE_VERSION_V3};

/// Fixed v2 header byte length for `CKVW` view units (`VW-05`).
pub const VIEW_HEADER_LEN_V2: u32 = 68;
/// Fixed serialized byte length of a `ViewBlockEntry` inside `CKVW`.
pub const VIEW_BLOCK_ENTRY_LEN: usize = 16;
/// Fixed serialized byte length of `ViewConfig` inside `manifest.bin` v2.
pub const VIEW_CONFIG_BODY_LEN_V2: usize = 32;

/// `ViewHeader.flags` bit indicating a keyframe unit (all blocks `Intra` or `Raw`, `ref_step_id == u64::MAX`).
pub const VIEW_FLAG_IS_KEYFRAME: u16 = 1 << 0;

/// Maximum permitted absolute integer quantization index `|k| <= 2^30`.
pub const VIEW_MAX_K_ABS: i64 = 1 << 30;
/// Upper bound on blocks per `ViewUnit` to prevent OOM on untrusted inputs.
pub const MAX_VIEW_BLOCKS: u32 = 1_048_576;
/// Upper bound on decoded raw `f32` bytes per `ViewUnit` block (256 MiB).
pub const MAX_VIEW_BLOCK_RAW_BYTES: usize = 256 * 1024 * 1024;

/// Default elements per `ViewUnit` block.
pub const DEFAULT_VIEW_BLOCK_ELEMS: u32 = 65_536;
/// Default keyframe cadence (in `ViewUnit` emissions per tensor).
pub const DEFAULT_VIEW_KEYFRAME: u32 = 16;
/// Default zstd compression level for `ViewUnit` byte planes.
pub const DEFAULT_VIEW_ZSTD_LEVEL: u8 = 1;
/// Default quantization tolerance for `F32` master weights.
pub const DEFAULT_TAU_F32: f32 = 1e-3;
/// Default quantization tolerance for `BF16` master weights (`ULP_bf16 ≈ 7.8e-3`).
pub const DEFAULT_TAU_BF16: f32 = 5e-3;
/// Default quantization tolerance for `F16` master weights.
pub const DEFAULT_TAU_F16: f32 = 1e-3;

/// `ViewConfig.dtype_mask` bit enabling `DType::F32` master views.
pub const VIEW_DTYPE_MASK_F32: u8 = 1 << 0;
/// `ViewConfig.dtype_mask` bit enabling `DType::BF16` master views.
pub const VIEW_DTYPE_MASK_BF16: u8 = 1 << 1;
/// `ViewConfig.dtype_mask` bit enabling `DType::F16` master views.
pub const VIEW_DTYPE_MASK_F16: u8 = 1 << 2;
/// Bitmask of all supported `View` master float dtypes (`F32 | BF16 | F16`).
pub const VIEW_DTYPE_MASK_ALL: u8 =
    VIEW_DTYPE_MASK_F32 | VIEW_DTYPE_MASK_BF16 | VIEW_DTYPE_MASK_F16;

/// Configuration governing controlled-lossy `ViewUnit` generation (`VW-01`..`VW-05`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewConfig {
    pub enabled: bool,
    pub block_elems: u32,
    pub view_keyframe: u32,
    pub zstd_level: u8,
    pub tau_f32: f32,
    pub tau_bf16: f32,
    pub tau_f16: f32,
    pub dtype_mask: u8,
}

impl Default for ViewConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            block_elems: DEFAULT_VIEW_BLOCK_ELEMS,
            view_keyframe: DEFAULT_VIEW_KEYFRAME,
            zstd_level: DEFAULT_VIEW_ZSTD_LEVEL,
            tau_f32: DEFAULT_TAU_F32,
            tau_bf16: DEFAULT_TAU_BF16,
            tau_f16: DEFAULT_TAU_F16,
            dtype_mask: VIEW_DTYPE_MASK_F32,
        }
    }
}

impl ViewConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.block_elems == 0 {
            return Err(ChronosError::InvalidState(
                "ViewConfig.block_elems must be > 0".to_string(),
            ));
        }
        if self.view_keyframe == 0 {
            return Err(ChronosError::InvalidState(
                "ViewConfig.view_keyframe must be > 0".to_string(),
            ));
        }
        for (label, tau) in [
            ("tau_f32", self.tau_f32),
            ("tau_bf16", self.tau_bf16),
            ("tau_f16", self.tau_f16),
        ] {
            if !tau.is_finite() || tau <= 0.0 {
                return Err(ChronosError::InvalidState(format!(
                    "ViewConfig.{label} must be finite and > 0, got {tau}"
                )));
            }
        }
        if (self.dtype_mask & !VIEW_DTYPE_MASK_ALL) != 0 {
            return Err(ChronosError::InvalidState(format!(
                "ViewConfig.dtype_mask has unknown bits: 0x{:02x}",
                self.dtype_mask
            )));
        }
        Ok(())
    }

    /// Returns `Some(tau)` if `ViewConfig` is enabled and `dtype` is enabled in `dtype_mask`.
    #[must_use]
    pub const fn tau_for(&self, dtype: DType) -> Option<f32> {
        if !self.enabled {
            return None;
        }
        match dtype {
            DType::F32 if (self.dtype_mask & VIEW_DTYPE_MASK_F32) != 0 => Some(self.tau_f32),
            DType::BF16 if (self.dtype_mask & VIEW_DTYPE_MASK_BF16) != 0 => Some(self.tau_bf16),
            DType::F16 if (self.dtype_mask & VIEW_DTYPE_MASK_F16) != 0 => Some(self.tau_f16),
            _ => None,
        }
    }

    /// Serializes the 32-byte `ViewConfig` body block for `manifest.bin` v2.
    #[must_use]
    pub fn encode_body(&self) -> [u8; VIEW_CONFIG_BODY_LEN_V2] {
        let mut out = [0u8; VIEW_CONFIG_BODY_LEN_V2];
        out[0..4].copy_from_slice(&self.block_elems.to_le_bytes());
        out[4..8].copy_from_slice(&self.view_keyframe.to_le_bytes());
        out[8..12].copy_from_slice(&self.tau_f32.to_bits().to_le_bytes());
        out[12..16].copy_from_slice(&self.tau_bf16.to_bits().to_le_bytes());
        out[16..20].copy_from_slice(&self.tau_f16.to_bits().to_le_bytes());
        out[20] = self.dtype_mask;
        // bytes 21..32 reserved = 0
        out
    }

    /// Decodes the 32-byte `ViewConfig` body block from `manifest.bin` v2.
    pub fn decode_body(
        cur: &mut ByteCursor<'_>,
        enabled: bool,
        zstd_level: u8,
    ) -> Result<Self> {
        let block_elems = cur.read_u32()?;
        let view_keyframe = cur.read_u32()?;
        let tau_f32 = f32::from_bits(cur.read_u32()?);
        let tau_bf16 = f32::from_bits(cur.read_u32()?);
        let tau_f16 = f32::from_bits(cur.read_u32()?);
        let dtype_mask = cur.read_u8()?;
        let reserved = cur.read_array::<11>()?;
        if reserved != [0u8; 11] {
            return Err(ChronosError::CorruptBlock(
                "ViewConfig non-zero reserved bytes in manifest".to_string(),
            ));
        }
        let cfg = Self {
            enabled,
            block_elems,
            view_keyframe,
            zstd_level,
            tau_f32,
            tau_bf16,
            tau_f16,
            dtype_mask,
        };
        cfg.validate().map_err(|e| match e {
            ChronosError::InvalidState(msg) => ChronosError::CorruptBlock(msg),
            other => other,
        })?;
        Ok(cfg)
    }
}

/// Fixed 68-byte header for every `CKVW` view unit (`VW-05`).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewHeader {
    pub version: u16,
    pub flags: u16,
    pub header_len: u32,
    pub tensor_id: u32,
    pub step_id: u64,
    pub ref_step_id: u64,
    pub n_elems: u64,
    pub block_elems: u32,
    pub n_blocks: u32,
    pub q: f32,
    pub residual_codec: ViewResidualCodec,
    pub zstd_level: u8,
    pub payload_len: u64,
    pub header_crc: u32,
}

impl ViewHeader {
    /// Returns `true` when `VIEW_FLAG_IS_KEYFRAME` is set.
    #[must_use]
    pub const fn is_keyframe(&self) -> bool {
        (self.flags & VIEW_FLAG_IS_KEYFRAME) != 0
    }

    /// Serializes this `ViewHeader` to 68 little-endian bytes with computed `header_crc`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let hlen = self.header_len.max(VIEW_HEADER_LEN_V2);
        let mut out = Vec::with_capacity(hlen as usize);
        out.extend_from_slice(&MAGIC_VIEW);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&hlen.to_le_bytes());
        out.extend_from_slice(&self.tensor_id.to_le_bytes());
        out.extend_from_slice(&self.step_id.to_le_bytes());
        out.extend_from_slice(&self.ref_step_id.to_le_bytes());
        out.extend_from_slice(&self.n_elems.to_le_bytes());
        out.extend_from_slice(&self.block_elems.to_le_bytes());
        out.extend_from_slice(&self.n_blocks.to_le_bytes());
        out.extend_from_slice(&self.q.to_bits().to_le_bytes());
        out.push(self.residual_codec as u8);
        out.push(self.zstd_level);
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&self.payload_len.to_le_bytes());
        if hlen > VIEW_HEADER_LEN_V2 {
            out.resize(hlen as usize - 4, 0);
        }
        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), hlen as usize);
        out
    }

    /// Parses and validates a `ViewHeader` via `ByteCursor`, returning `(header, header_len)`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize)> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_VIEW {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < VIEW_HEADER_LEN_V2 as usize {
            return Err(ChronosError::TruncatedInput);
        }

        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < VIEW_HEADER_LEN_V2 {
            return Err(ChronosError::CorruptBlock(format!(
                "ViewHeader header_len {header_len_u32} < {VIEW_HEADER_LEN_V2}"
            )));
        }
        let header_len = usize::try_from(header_len_u32).map_err(|_| {
            ChronosError::CorruptBlock("ViewHeader header_len overflows usize".to_string())
        })?;
        if buf.len() < header_len {
            return Err(ChronosError::TruncatedInput);
        }

        let crc_off = header_len - 4;
        let expected_hcrc = ByteCursor::new(&buf[crc_off..header_len]).read_u32()?;
        let actual_hcrc = crc32c(&buf[..crc_off]);
        if expected_hcrc != actual_hcrc {
            return Err(ChronosError::CrcMismatch {
                context: "ViewHeader",
                expected: expected_hcrc,
                actual: actual_hcrc,
            });
        }
        if (flags & !VIEW_FLAG_IS_KEYFRAME) != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "ViewHeader non-zero reserved flags: 0x{flags:04x}"
            )));
        }

        let tensor_id = cur.read_u32()?;
        let step_id = cur.read_u64()?;
        let ref_step_id = cur.read_u64()?;
        let n_elems = cur.read_u64()?;
        let block_elems = cur.read_u32()?;
        let n_blocks = cur.read_u32()?;
        let q = f32::from_bits(cur.read_u32()?);
        let residual_codec = ViewResidualCodec::try_from(cur.read_u8()?)?;
        let zstd_level = cur.read_u8()?;
        let reserved = cur.read_u16()?;
        if reserved != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "ViewHeader non-zero reserved bytes: 0x{reserved:04x}"
            )));
        }
        let payload_len = cur.read_u64()?;
        debug_assert_eq!(cur.pos(), VIEW_HEADER_LEN_V2 as usize - 4);

        Ok((
            Self {
                version,
                flags,
                header_len: header_len_u32,
                tensor_id,
                step_id,
                ref_step_id,
                n_elems,
                block_elems,
                n_blocks,
                q,
                residual_codec,
                zstd_level,
                payload_len,
                header_crc: expected_hcrc,
            },
            header_len,
        ))
    }
}

/// Per-block directory entry inside a `CKVW` payload (`16` bytes on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewBlockEntry {
    pub mode: ViewBlockMode,
    pub n_active_planes: u8,
    pub data_len: u32,
    pub xxh3_64: u64,
}

impl ViewBlockEntry {
    /// Serializes this entry into 16 little-endian bytes.
    #[must_use]
    pub fn encode(&self) -> [u8; VIEW_BLOCK_ENTRY_LEN] {
        let mut out = [0u8; VIEW_BLOCK_ENTRY_LEN];
        out[0] = self.mode as u8;
        out[1] = self.n_active_planes;
        // bytes 2..4 reserved = 0
        out[4..8].copy_from_slice(&self.data_len.to_le_bytes());
        out[8..16].copy_from_slice(&self.xxh3_64.to_le_bytes());
        out
    }

    /// Parses one 16-byte `ViewBlockEntry` from `cur`.
    pub fn decode(cur: &mut ByteCursor<'_>) -> Result<Self> {
        let mode = ViewBlockMode::try_from(cur.read_u8()?)?;
        let n_active_planes = cur.read_u8()?;
        let reserved = cur.read_u16()?;
        if reserved != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "ViewBlockEntry non-zero reserved field: 0x{reserved:04x}"
            )));
        }
        let data_len = cur.read_u32()?;
        let xxh3_64 = cur.read_u64()?;
        Ok(Self {
            mode,
            n_active_planes,
            data_len,
            xxh3_64,
        })
    }
}

/// Computes `q_t = max(tau * rms_finite(w_t), f32::MIN_POSITIVE)` in `f64`, returned as `f32` (`VW-01`).
pub fn compute_q(w: &[f32], tau: f32) -> Result<f32> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(ChronosError::InvalidState(format!(
            "tau must be finite and > 0, got {tau}"
        )));
    }
    let mut sq_sum = 0.0_f64;
    let mut finite_count = 0usize;
    for &val in w {
        if val.is_finite() {
            let d = val as f64;
            sq_sum += d * d;
            finite_count += 1;
        }
    }
    compute_q_from_stats(sq_sum, finite_count, tau)
}

/// Computes `(finite_sq_sum, finite_count)` over raw float bytes without retaining the decoded `Vec<f32>`.
pub(crate) fn view_finite_sq_and_count(w_raw: &[u8], w_dtype: DType) -> Result<(f64, usize)> {
    let w_f32 = raw_floats_to_f32(w_raw, w_dtype)?;
    let mut sq_sum = 0.0_f64;
    let mut finite_count = 0usize;
    for val in w_f32 {
        if val.is_finite() {
            let d = val as f64;
            sq_sum += d * d;
            finite_count += 1;
        }
    }
    Ok((sq_sum, finite_count))
}

/// Finalizes global `q_t` from stripe-accumulated `(finite_sq_sum, finite_count)` (`VW-01`).
pub(crate) fn compute_q_from_stats(sq_sum: f64, finite_count: usize, tau: f32) -> Result<f32> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(ChronosError::InvalidState(format!(
            "tau must be finite and > 0, got {tau}"
        )));
    }
    let rms = if finite_count == 0 {
        0.0_f64
    } else {
        (sq_sum / (finite_count as f64)).sqrt()
    };
    Ok(((tau as f64) * rms).max(f32::MIN_POSITIVE as f64) as f32)
}

pub(crate) type EncodedViewStripe = (Vec<ViewBlockEntry>, Vec<u8>, u32, Vec<f32>);

/// Encodes a `cfg.block_elems`-aligned horizontal stripe of `CKVW` blocks using a precomputed global `q`,
/// returning `(entries, concatenated_block_payloads, payload_crc32c, w_hat_stripe)` so `> 256 MiB` tensors
/// stream `SEC_VIEW` in bounded `64 MiB` stripes with bit-identical wire output to [`encode_view_unit`].
pub(crate) fn encode_view_stripe_blocks(
    w_raw_stripe: &[u8],
    w_dtype: DType,
    prev_w_hat_stripe: Option<&[f32]>,
    q: f32,
    cfg: &ViewConfig,
) -> Result<EncodedViewStripe> {
    cfg.validate()?;
    let w_f32 = raw_floats_to_f32(w_raw_stripe, w_dtype)?;
    let n_elems_usize = w_f32.len();
    if let Some(p) = prev_w_hat_stripe {
        if p.len() != n_elems_usize {
            return Err(ChronosError::CorruptBlock(format!(
                "prev_w_hat_stripe len {} != w_stripe len {n_elems_usize}",
                p.len()
            )));
        }
    }
    if n_elems_usize == 0 {
        return Ok((Vec::new(), Vec::new(), 0, Vec::new()));
    }
    let block_elems = cfg.block_elems as usize;
    let ranges: Vec<(usize, usize)> = (0..n_elems_usize)
        .step_by(block_elems)
        .map(|s| (s, s.saturating_add(block_elems).min(n_elems_usize)))
        .collect();

    let encoded_blocks: Vec<(ViewBlockEntry, Vec<u8>, Vec<f32>)> = ranges
        .par_iter()
        .map(|&(start, end)| {
            let w_blk = &w_f32[start..end];
            let p_blk = prev_w_hat_stripe.map(|p| &p[start..end]);

            let k_intra_opt = try_quantize_k(w_blk, None, q);
            let k_delta_opt = p_blk.and_then(|pb| try_quantize_k(w_blk, Some(pb), q));

            let (mode, n_active_planes, block_payload, w_hat_blk) =
                match (k_intra_opt, k_delta_opt) {
                    (Some(k_i), Some(k_d)) => {
                        let cost_i = estimate_zstd_byteplane_cost(&k_i);
                        let cost_d = estimate_zstd_byteplane_cost(&k_d);
                        if cost_d < cost_i {
                            let (np_d, pay_d) = encode_zstd_byteplanes(&k_d, cfg.zstd_level)?;
                            let wh = reconstruct(p_blk, &k_d, q)?;
                            (ViewBlockMode::Delta, np_d, pay_d, wh)
                        } else {
                            let (np_i, pay_i) = encode_zstd_byteplanes(&k_i, cfg.zstd_level)?;
                            let wh = reconstruct(None, &k_i, q)?;
                            (ViewBlockMode::Intra, np_i, pay_i, wh)
                        }
                    }
                    (Some(k_i), None) => {
                        let (np_i, pay_i) = encode_zstd_byteplanes(&k_i, cfg.zstd_level)?;
                        let wh = reconstruct(None, &k_i, q)?;
                        (ViewBlockMode::Intra, np_i, pay_i, wh)
                    }
                    (None, Some(k_d)) => {
                        let (np_d, pay_d) = encode_zstd_byteplanes(&k_d, cfg.zstd_level)?;
                        let wh = reconstruct(p_blk, &k_d, q)?;
                        (ViewBlockMode::Delta, np_d, pay_d, wh)
                    }
                    (None, None) => {
                        let raw_bytes = f32_slice_to_le_bytes(w_blk);
                        (ViewBlockMode::Raw, 0u8, raw_bytes, w_blk.to_vec())
                    }
                };

            let w_hat_bytes = f32_slice_to_le_bytes(&w_hat_blk);
            let hash = xxh3_64(&w_hat_bytes);
            let data_len = u32::try_from(block_payload.len()).map_err(|_| {
                ChronosError::CorruptBlock("view block payload overflows u32".to_string())
            })?;
            let entry = ViewBlockEntry {
                mode,
                n_active_planes,
                data_len,
                xxh3_64: hash,
            };
            Ok((entry, block_payload, w_hat_blk))
        })
        .collect::<Result<Vec<_>>>()?;

    let total_payload: usize = encoded_blocks.iter().map(|(_, p, _)| p.len()).sum();
    let mut entries = Vec::with_capacity(encoded_blocks.len());
    let mut payloads = Vec::with_capacity(total_payload);
    let mut w_hat_out = Vec::with_capacity(n_elems_usize);
    for (entry, block_payload, w_hat_blk) in encoded_blocks {
        entries.push(entry);
        payloads.extend_from_slice(&block_payload);
        w_hat_out.extend_from_slice(&w_hat_blk);
    }
    let stripe_crc = crc32c(&payloads);
    Ok((entries, payloads, stripe_crc, w_hat_out))
}

/// Shared closed-loop reconstruction function used identically by encoder and decoder (`VW-02`).
///
/// Computes `(prev_f64 + k as f64 * q as f64) as f32`, using `prev_f64 = 0.0` for `Intra` (`prev = None`).
pub fn reconstruct(prev: Option<&[f32]>, k: &[i64], q: f32) -> Result<Vec<f32>> {
    if !q.is_finite() || q <= 0.0 {
        return Err(ChronosError::CorruptBlock(format!(
            "reconstruct requires finite q > 0, got {q}"
        )));
    }
    let q64 = q as f64;
    let mut out = Vec::with_capacity(k.len());
    match prev {
        Some(p) => {
            if p.len() != k.len() {
                return Err(ChronosError::CorruptBlock(format!(
                    "reconstruct prev len {} != k len {}",
                    p.len(),
                    k.len()
                )));
            }
            for (&pv, &kv) in p.iter().zip(k.iter()) {
                out.push(((pv as f64) + (kv as f64) * q64) as f32);
            }
        }
        None => {
            for &kv in k {
                out.push(((kv as f64) * q64) as f32);
            }
        }
    }
    Ok(out)
}

#[inline]
fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn try_quantize_k(w: &[f32], prev: Option<&[f32]>, q: f32) -> Option<Vec<i64>> {
    let q64 = q as f64;
    let max_k = VIEW_MAX_K_ABS as f64;
    let mut k = Vec::with_capacity(w.len());
    match prev {
        Some(p) => {
            for (&wv, &pv) in w.iter().zip(p.iter()) {
                if !wv.is_finite() || !pv.is_finite() {
                    return None;
                }
                let qval = ((wv as f64 - pv as f64) / q64).round_ties_even();
                if !qval.is_finite() || qval.abs() > max_k {
                    return None;
                }
                k.push(qval as i64);
            }
        }
        None => {
            for &wv in w {
                if !wv.is_finite() {
                    return None;
                }
                let qval = ((wv as f64) / q64).round_ties_even();
                if !qval.is_finite() || qval.abs() > max_k {
                    return None;
                }
                k.push(qval as i64);
            }
        }
    }
    Some(k)
}

fn encode_zstd_byteplanes(k: &[i64], zstd_level: u8) -> Result<(u8, Vec<u8>)> {
    let mut zz = Vec::with_capacity(k.len());
    let mut max_zz = 0u32;
    for &kv in k {
        let z = zz32(kv as i32);
        if z > max_zz {
            max_zz = z;
        }
        zz.push(z);
    }

    if max_zz == 0 {
        return Ok((0, Vec::new()));
    }
    let n_planes: usize = if max_zz <= 0xFF {
        1
    } else if max_zz <= 0xFFFF {
        2
    } else if max_zz <= 0xFF_FFFF {
        3
    } else {
        4
    };

    let n_elems = zz.len();
    let mut planes = vec![Vec::with_capacity(n_elems); n_planes];
    for z in zz {
        for (p, plane) in planes.iter_mut().enumerate() {
            plane.push(((z >> (8 * p)) & 0xFF) as u8);
        }
    }

    let mut comp_planes = Vec::with_capacity(n_planes);
    let mut total_comp_bytes = 4 * n_planes;
    for plane in &planes {
        let cp = compress_zstd_tls(plane, zstd_level as i32)?;
        total_comp_bytes += cp.len();
        comp_planes.push(cp);
    }

    let mut out = Vec::with_capacity(total_comp_bytes);
    for cp in &comp_planes {
        let len_u32 = u32::try_from(cp.len())
            .map_err(|_| ChronosError::CorruptBlock("view plane len overflows u32".to_string()))?;
        out.extend_from_slice(&len_u32.to_le_bytes());
    }
    for cp in comp_planes {
        out.extend_from_slice(&cp);
    }
    Ok((n_planes as u8, out))
}

#[inline]
fn estimate_zstd_byteplane_cost(k: &[i64]) -> (u8, u64) {
    let mut max_zz = 0u32;
    let mut sum_zz = 0u64;
    for &kv in k {
        let z = zz32(kv as i32);
        if z > max_zz {
            max_zz = z;
        }
        sum_zz = sum_zz.saturating_add(u64::from(z));
    }
    if max_zz == 0 {
        return (0, 0);
    }
    let n_planes = if max_zz <= 0xFF {
        1
    } else if max_zz <= 0xFFFF {
        2
    } else if max_zz <= 0xFF_FFFF {
        3
    } else {
        4
    };
    (n_planes, sum_zz)
}

fn decode_zstd_byteplanes(
    payload: &[u8],
    n_elems: usize,
    n_active_planes: u8,
) -> Result<Vec<i64>> {
    if n_active_planes == 0 {
        if !payload.is_empty() {
            return Err(ChronosError::CorruptBlock(format!(
                "n_active_planes == 0 must have empty payload, got {} bytes",
                payload.len()
            )));
        }
        return Ok(vec![0i64; n_elems]);
    }
    if n_active_planes > 4 {
        return Err(ChronosError::CorruptBlock(format!(
            "invalid n_active_planes {n_active_planes} > 4"
        )));
    }
    let p_cnt = n_active_planes as usize;
    let mut cur = ByteCursor::new(payload);
    let mut plane_lens = Vec::with_capacity(p_cnt);
    for _ in 0..p_cnt {
        plane_lens.push(usize::try_from(cur.read_u32()?).map_err(|_| {
            ChronosError::CorruptBlock("view plane len overflows usize".to_string())
        })?);
    }

    let mut planes = Vec::with_capacity(p_cnt);
    for comp_len in plane_lens {
        let comp_slice = cur.read_slice(comp_len)?;
        if comp_slice.is_empty() {
            return Err(ChronosError::CorruptBlock(
                "empty zstd plane in ViewUnit".to_string(),
            ));
        }
        planes.push(decompress_zstd_tls_exact(comp_slice, n_elems)?);
    }
    cur.ensure_eof("ViewUnit block zstd planes")?;

    let mut out = Vec::with_capacity(n_elems);
    for i in 0..n_elems {
        let mut z = 0u32;
        for (p, plane) in planes.iter().enumerate() {
            z |= (plane[i] as u32) << (8 * p);
        }
        let kv = inv_zz32(z) as i64;
        if kv.abs() > VIEW_MAX_K_ABS {
            return Err(ChronosError::CorruptBlock(format!(
                "decoded view residual |k|={} exceeds limit {}",
                kv.abs(),
                VIEW_MAX_K_ABS
            )));
        }
        out.push(kv);
    }
    Ok(out)
}

/// Encodes a controlled-lossy `CKVW` unit (`VW-01`..`VW-05`) and returns `(encoded_unit, w_hat)`.
pub fn encode_view_unit(
    tensor_id: u32,
    step_id: u64,
    ref_step_id: Option<u64>,
    w_raw: &[u8],
    w_dtype: DType,
    prev_w_hat: Option<&[f32]>,
    cfg: &ViewConfig,
) -> Result<(Vec<u8>, Vec<f32>)> {
    cfg.validate()?;
    let tau = cfg.tau_for(w_dtype).ok_or_else(|| {
        ChronosError::InvalidState(format!(
            "dtype {w_dtype:?} is not enabled in ViewConfig"
        ))
    })?;

    let w_f32 = raw_floats_to_f32(w_raw, w_dtype)?;
    let n_elems_usize = w_f32.len();
    let n_elems = n_elems_usize as u64;

    let (is_keyframe, effective_ref_step, prev_slice) = match (ref_step_id, prev_w_hat) {
        (Some(rs), Some(p)) => {
            if p.len() != n_elems_usize {
                return Err(ChronosError::CorruptBlock(format!(
                    "prev_w_hat len {} != w len {}",
                    p.len(),
                    n_elems_usize
                )));
            }
            (false, rs, Some(p))
        }
        _ => (true, u64::MAX, None),
    };

    let q = compute_q(&w_f32, tau)?;
    let block_elems = cfg.block_elems as usize;
    let ranges: Vec<(usize, usize)> = if n_elems_usize == 0 {
        Vec::new()
    } else {
        (0..n_elems_usize)
            .step_by(block_elems)
            .map(|s| (s, s.saturating_add(block_elems).min(n_elems_usize)))
            .collect()
    };

    let n_blocks = u32::try_from(ranges.len())
        .map_err(|_| ChronosError::CorruptBlock("n_blocks overflows u32".to_string()))?;
    if n_blocks > MAX_VIEW_BLOCKS {
        return Err(ChronosError::CorruptBlock(format!(
            "n_blocks {n_blocks} exceeds max {MAX_VIEW_BLOCKS}"
        )));
    }
    if block_elems
        .checked_mul(4)
        .is_none_or(|b| b > MAX_VIEW_BLOCK_RAW_BYTES)
    {
        return Err(ChronosError::CorruptBlock(format!(
            "block_elems {block_elems} exceeds max raw block bytes"
        )));
    }

    let encoded_blocks: Vec<(ViewBlockEntry, Vec<u8>, Vec<f32>)> = ranges
        .par_iter()
        .map(|&(start, end)| {
            let w_blk = &w_f32[start..end];
            let p_blk = prev_slice.map(|p| &p[start..end]);

            let k_intra_opt = try_quantize_k(w_blk, None, q);
            let k_delta_opt = p_blk.and_then(|pb| try_quantize_k(w_blk, Some(pb), q));

            let (mode, n_active_planes, block_payload, w_hat_blk) =
                match (k_intra_opt, k_delta_opt) {
                    (Some(k_i), Some(k_d)) => {
                        let cost_i = estimate_zstd_byteplane_cost(&k_i);
                        let cost_d = estimate_zstd_byteplane_cost(&k_d);
                        if cost_d < cost_i {
                            let (np_d, pay_d) = encode_zstd_byteplanes(&k_d, cfg.zstd_level)?;
                            let wh = reconstruct(p_blk, &k_d, q)?;
                            (ViewBlockMode::Delta, np_d, pay_d, wh)
                        } else {
                            // Ties break in favor of Intra (shorter dependency chain).
                            let (np_i, pay_i) = encode_zstd_byteplanes(&k_i, cfg.zstd_level)?;
                            let wh = reconstruct(None, &k_i, q)?;
                            (ViewBlockMode::Intra, np_i, pay_i, wh)
                        }
                    }
                    (Some(k_i), None) => {
                        let (np_i, pay_i) = encode_zstd_byteplanes(&k_i, cfg.zstd_level)?;
                        let wh = reconstruct(None, &k_i, q)?;
                        (ViewBlockMode::Intra, np_i, pay_i, wh)
                    }
                    (None, Some(k_d)) => {
                        let (np_d, pay_d) = encode_zstd_byteplanes(&k_d, cfg.zstd_level)?;
                        let wh = reconstruct(p_blk, &k_d, q)?;
                        (ViewBlockMode::Delta, np_d, pay_d, wh)
                    }
                    (None, None) => {
                        let raw_bytes = f32_slice_to_le_bytes(w_blk);
                        (ViewBlockMode::Raw, 0u8, raw_bytes, w_blk.to_vec())
                    }
                };

            let w_hat_bytes = f32_slice_to_le_bytes(&w_hat_blk);
            let hash = xxh3_64(&w_hat_bytes);
            let data_len = u32::try_from(block_payload.len()).map_err(|_| {
                ChronosError::CorruptBlock("view block payload overflows u32".to_string())
            })?;
            let entry = ViewBlockEntry {
                mode,
                n_active_planes,
                data_len,
                xxh3_64: hash,
            };
            Ok((entry, block_payload, w_hat_blk))
        })
        .collect::<Result<Vec<_>>>()?;

    let dir_bytes = (n_blocks as usize)
        .checked_mul(VIEW_BLOCK_ENTRY_LEN)
        .ok_or_else(|| ChronosError::CorruptBlock("view dir size overflow".to_string()))?;
    let data_bytes: usize = encoded_blocks.iter().map(|(_, p, _)| p.len()).sum();
    let payload_len_usize = dir_bytes
        .checked_add(data_bytes)
        .ok_or_else(|| ChronosError::CorruptBlock("view payload size overflow".to_string()))?;

    let mut payload = Vec::with_capacity(payload_len_usize);
    for (entry, _, _) in &encoded_blocks {
        payload.extend_from_slice(&entry.encode());
    }
    let mut w_hat_full = Vec::with_capacity(n_elems_usize);
    for (_, block_payload, w_hat_blk) in encoded_blocks {
        payload.extend_from_slice(&block_payload);
        w_hat_full.extend_from_slice(&w_hat_blk);
    }

    let header = ViewHeader {
        version: WIRE_VERSION_V3,
        flags: u16::from(is_keyframe),
        header_len: VIEW_HEADER_LEN_V2,
        tensor_id,
        step_id,
        ref_step_id: effective_ref_step,
        n_elems,
        block_elems: cfg.block_elems,
        n_blocks,
        q,
        residual_codec: ViewResidualCodec::ZstdBytePlanes,
        zstd_level: cfg.zstd_level,
        payload_len: payload.len() as u64,
        header_crc: 0,
    };

    let header_bytes = header.encode();
    let payload_crc = crc32c(&payload);
    let mut out = Vec::with_capacity(header_bytes.len() + payload.len() + 4);
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&payload_crc.to_le_bytes());
    Ok((out, w_hat_full))
}

/// Decodes and strictly verifies a `CKVW` view unit (`VW-02`..`VW-05`).
pub fn decode_view_unit(
    unit_bytes: &[u8],
    prev_w_hat: Option<&[f32]>,
) -> Result<(ViewHeader, Vec<f32>)> {
    let (header, header_len) = ViewHeader::decode(unit_bytes)?;
    if !header.q.is_finite() || header.q <= 0.0 {
        return Err(ChronosError::CorruptBlock(format!(
            "ViewHeader invalid q={}",
            header.q
        )));
    }
    if header.n_blocks > MAX_VIEW_BLOCKS {
        return Err(ChronosError::CorruptBlock(format!(
            "ViewHeader n_blocks {} exceeds max {MAX_VIEW_BLOCKS}",
            header.n_blocks
        )));
    }
    if header.is_keyframe() && header.ref_step_id != u64::MAX {
        return Err(ChronosError::CorruptBlock(format!(
            "keyframe ViewUnit must have ref_step_id == u64::MAX, got {}",
            header.ref_step_id
        )));
    }
    if !header.is_keyframe() && header.ref_step_id == u64::MAX {
        return Err(ChronosError::CorruptBlock(
            "non-keyframe ViewUnit must specify ref_step_id != u64::MAX".to_string(),
        ));
    }

    let n_elems_usize = usize::try_from(header.n_elems)
        .map_err(|_| ChronosError::CorruptBlock("n_elems overflows usize".to_string()))?;
    if header.n_elems == 0 {
        if header.n_blocks != 0 {
            return Err(ChronosError::CorruptBlock(
                "empty ViewUnit must have n_blocks == 0".to_string(),
            ));
        }
    } else {
        if header.block_elems == 0 {
            return Err(ChronosError::CorruptBlock(
                "non-empty ViewUnit cannot have block_elems == 0".to_string(),
            ));
        }
        let block_raw_bytes = (header.block_elems as usize)
            .checked_mul(4)
            .ok_or_else(|| ChronosError::CorruptBlock("view block bytes overflow".to_string()))?;
        if block_raw_bytes > MAX_VIEW_BLOCK_RAW_BYTES {
            return Err(ChronosError::CorruptBlock(format!(
                "view block_raw_bytes {block_raw_bytes} exceeds max {MAX_VIEW_BLOCK_RAW_BYTES}"
            )));
        }
        let expected_blocks = header.n_elems.div_ceil(header.block_elems as u64);
        if expected_blocks != header.n_blocks as u64 {
            return Err(ChronosError::CorruptBlock(format!(
                "ViewHeader n_blocks {} != expected {expected_blocks}",
                header.n_blocks
            )));
        }
    }

    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| ChronosError::CorruptBlock("ViewUnit payload_len overflows usize".to_string()))?;
    let payload_end = header_len
        .checked_add(payload_len)
        .ok_or_else(|| ChronosError::CorruptBlock("ViewUnit payload_end overflow".to_string()))?;
    let total_end = payload_end
        .checked_add(4)
        .ok_or_else(|| ChronosError::CorruptBlock("ViewUnit total_end overflow".to_string()))?;
    if unit_bytes.len() < total_end {
        return Err(ChronosError::TruncatedInput);
    }

    let payload = unit_bytes
        .get(header_len..payload_end)
        .ok_or(ChronosError::TruncatedInput)?;
    let expected_pcrc = ByteCursor::new(&unit_bytes[payload_end..total_end]).read_u32()?;
    let actual_pcrc = crc32c(payload);
    if expected_pcrc != actual_pcrc {
        return Err(ChronosError::CrcMismatch {
            context: "ViewPayload",
            expected: expected_pcrc,
            actual: actual_pcrc,
        });
    }

    let mut cur = ByteCursor::new(payload);
    let n_blocks_usize = header.n_blocks as usize;
    let mut entries = Vec::with_capacity(n_blocks_usize.min(4096));
    let mut has_delta = false;
    for _ in 0..n_blocks_usize {
        let entry = ViewBlockEntry::decode(&mut cur)?;
        if entry.mode == ViewBlockMode::Delta {
            has_delta = true;
        }
        entries.push(entry);
    }

    if has_delta && header.is_keyframe() {
        return Err(ChronosError::CorruptBlock(
            "keyframe ViewUnit contains Delta block".to_string(),
        ));
    }
    if has_delta {
        match prev_w_hat {
            None => {
                return Err(ChronosError::InvalidState(
                    "Delta ViewUnit requires prev_w_hat".to_string(),
                ));
            }
            Some(p) if p.len() != n_elems_usize => {
                return Err(ChronosError::CorruptBlock(format!(
                    "prev_w_hat len {} != ViewUnit n_elems {n_elems_usize}",
                    p.len()
                )));
            }
            Some(_) => {}
        }
    }

    let block_elems_usize = header.block_elems as usize;
    let mut block_tasks: Vec<(usize, usize, ViewBlockEntry, &[u8])> =
        Vec::with_capacity(n_blocks_usize);
    let mut elem_start = 0usize;
    for entry in entries {
        let elem_end = elem_start
            .saturating_add(block_elems_usize)
            .min(n_elems_usize);
        let data_len = usize::try_from(entry.data_len)
            .map_err(|_| ChronosError::CorruptBlock("block data_len overflows usize".to_string()))?;
        let block_slice = cur.read_slice(data_len)?;
        block_tasks.push((elem_start, elem_end, entry, block_slice));
        elem_start = elem_end;
    }
    cur.ensure_eof("ViewUnit payload")?;

    let decoded_blocks: Vec<Vec<f32>> = block_tasks
        .par_iter()
        .map(|&(start, end, entry, block_slice)| {
            let block_n = end - start;
            let w_hat_blk = match entry.mode {
                ViewBlockMode::Raw => {
                    if entry.n_active_planes != 0 {
                        return Err(ChronosError::CorruptBlock(
                            "Raw ViewBlock must have n_active_planes == 0".to_string(),
                        ));
                    }
                    let expected_bytes = block_n.checked_mul(4).ok_or_else(|| {
                        ChronosError::CorruptBlock("Raw block bytes overflow".to_string())
                    })?;
                    if block_slice.len() != expected_bytes {
                        return Err(ChronosError::CorruptBlock(format!(
                            "Raw block len {} != expected {expected_bytes}",
                            block_slice.len()
                        )));
                    }
                    raw_floats_to_f32(block_slice, DType::F32)?
                }
                ViewBlockMode::Intra => {
                    let k = decode_zstd_byteplanes(block_slice, block_n, entry.n_active_planes)?;
                    reconstruct(None, &k, header.q)?
                }
                ViewBlockMode::Delta => {
                    let prev_slice = prev_w_hat.ok_or_else(|| {
                        ChronosError::InvalidState(
                            "Delta ViewBlock requires prev_w_hat".to_string(),
                        )
                    })?;
                    let k = decode_zstd_byteplanes(block_slice, block_n, entry.n_active_planes)?;
                    reconstruct(Some(&prev_slice[start..end]), &k, header.q)?
                }
            };

            let w_hat_bytes = f32_slice_to_le_bytes(&w_hat_blk);
            let actual_hash = xxh3_64(&w_hat_bytes);
            if actual_hash != entry.xxh3_64 {
                return Err(ChronosError::HashMismatch {
                    expected: entry.xxh3_64,
                    actual: actual_hash,
                });
            }
            Ok(w_hat_blk)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut out = Vec::with_capacity(n_elems_usize);
    for blk in decoded_blocks {
        out.extend_from_slice(&blk);
    }
    Ok((header, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16};

    fn ulp_f32(v: f32) -> f64 {
        let bits = v.abs().to_bits();
        if !v.is_finite() {
            return f64::INFINITY;
        }
        let next = f32::from_bits(bits + 1);
        (next as f64) - (v.abs() as f64)
    }

    fn to_raw_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
        match dtype {
            DType::F32 => vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
            DType::BF16 => vals
                .iter()
                .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
                .collect(),
            DType::F16 => vals
                .iter()
                .flat_map(|v| rne_f32_to_fp16(v.to_bits()).to_le_bytes())
                .collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn view_header_and_block_entry_nonzero_wire_roundtrip() {
        let cfg = ViewConfig {
            enabled: true,
            block_elems: 16_384,
            view_keyframe: 8,
            zstd_level: 3,
            tau_f32: 2e-3,
            tau_bf16: 6e-3,
            tau_f16: 1.5e-3,
            dtype_mask: VIEW_DTYPE_MASK_F32 | VIEW_DTYPE_MASK_BF16,
        };
        let cfg_bytes = cfg.encode_body();
        let mut cur = ByteCursor::new(&cfg_bytes);
        let cfg_dec = ViewConfig::decode_body(&mut cur, true, 3).unwrap();
        cur.ensure_eof("ViewConfig").unwrap();
        assert_eq!(cfg_dec, cfg);

        let hdr = ViewHeader {
            version: WIRE_VERSION_V3,
            flags: VIEW_FLAG_IS_KEYFRAME,
            header_len: VIEW_HEADER_LEN_V2,
            tensor_id: 7,
            step_id: 123,
            ref_step_id: u64::MAX,
            n_elems: 100_000,
            block_elems: 16_384,
            n_blocks: 7,
            q: 0.000125,
            residual_codec: ViewResidualCodec::ZstdBytePlanes,
            zstd_level: 3,
            payload_len: 4096,
            header_crc: 0,
        };
        let hdr_bytes = hdr.encode();
        assert_eq!(hdr_bytes.len(), VIEW_HEADER_LEN_V2 as usize);
        let (hdr_dec, hlen) = ViewHeader::decode(&hdr_bytes).unwrap();
        assert_eq!(hlen, VIEW_HEADER_LEN_V2 as usize);
        assert_eq!(hdr_dec.tensor_id, 7);
        assert_eq!(hdr_dec.step_id, 123);
        assert_eq!(hdr_dec.ref_step_id, u64::MAX);
        assert_eq!(hdr_dec.n_elems, 100_000);
        assert_eq!(hdr_dec.block_elems, 16_384);
        assert_eq!(hdr_dec.n_blocks, 7);
        assert_eq!(hdr_dec.q, 0.000125);
        assert_eq!(hdr_dec.residual_codec, ViewResidualCodec::ZstdBytePlanes);
        assert_eq!(hdr_dec.zstd_level, 3);
        assert_eq!(hdr_dec.payload_len, 4096);

        let entry = ViewBlockEntry {
            mode: ViewBlockMode::Delta,
            n_active_planes: 3,
            data_len: 999,
            xxh3_64: 0xdead_beef_cafe_babe,
        };
        let entry_bytes = entry.encode();
        let mut ecur = ByteCursor::new(&entry_bytes);
        let entry_dec = ViewBlockEntry::decode(&mut ecur).unwrap();
        assert_eq!(entry_dec, entry);
    }

    #[test]
    fn view_multistep_error_bound_and_bit_exact_encoder_decoder_across_dtypes() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let cfg = ViewConfig {
                block_elems: 128,
                dtype_mask: VIEW_DTYPE_MASK_ALL,
                ..Default::default()
            };
            let n = 300usize;
            let mut w: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.137).sin()) * 0.25)
                .collect();

            let mut prev_enc: Option<Vec<f32>> = None;
            let mut prev_dec: Option<Vec<f32>> = None;

            for step in 0u64..16 {
                for (i, val) in w.iter_mut().enumerate() {
                    *val += (((step * 31 + i as u64) % 17) as f32 - 8.0) * 1e-4;
                }
                let raw = to_raw_bytes(&w, dtype);
                let w_true = raw_floats_to_f32(&raw, dtype).unwrap();
                let is_kf = step == 0 || step % 8 == 0;
                let ref_arg = if is_kf { None } else { Some(step - 1) };
                let prev_arg = if is_kf { None } else { prev_enc.as_deref() };

                let (unit, w_hat_enc) =
                    encode_view_unit(3, step, ref_arg, &raw, dtype, prev_arg, &cfg).unwrap();
                let prev_dec_arg = if is_kf { None } else { prev_dec.as_deref() };
                let (hdr, w_hat_dec) = decode_view_unit(&unit, prev_dec_arg).unwrap();

                assert_eq!(hdr.is_keyframe(), is_kf);
                assert_eq!(hdr.n_blocks, 3);
                // Bit-identical encoder and decoder reconstruction
                for (a, b) in w_hat_enc.iter().zip(w_hat_dec.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "encoder/decoder drift at step {step}");
                }
                // Guaranteed error bound |w - w_hat| <= q/2 + ulp(w_hat)
                for (&wt, &wh) in w_true.iter().zip(w_hat_dec.iter()) {
                    let err = (wt as f64 - wh as f64).abs();
                    let bound = (hdr.q as f64) * 0.5 + ulp_f32(wh);
                    assert!(
                        err <= bound + 1e-12,
                        "bound violated for {dtype:?} step {step}: err={err} > bound={bound}"
                    );
                }

                prev_enc = Some(w_hat_enc);
                prev_dec = Some(w_hat_dec);
            }
        }
    }

    #[test]
    fn view_delta_overflow_falls_back_to_intra_and_nonfinite_uses_raw() {
        let cfg = ViewConfig {
            block_elems: 4,
            ..Default::default()
        };

        // Step 0: normal weights in block 0 and block 1
        let w0 = [1.0f32, -2.0, 0.5, 3.0, 1.0, 2.0, 3.0, 4.0];
        let (u0, wh0) = encode_view_unit(
            0,
            0,
            None,
            &to_raw_bytes(&w0, DType::F32),
            DType::F32,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(decode_view_unit(&u0, None).unwrap().1.len(), 8);

        // Step 1:
        // - block 0 drops to all zeros -> q_t = f32::MIN_POSITIVE -> Delta overflows |k| > 2^30, Intra has k=0!
        // - block 1 contains NaN and -inf -> forces Raw preserving exact bit patterns!
        let nan_bits = 0x7fc0_1234u32;
        let w1 = [
            0.0f32,
            0.0,
            0.0,
            0.0,
            f32::from_bits(nan_bits),
            f32::NEG_INFINITY,
            -0.0,
            0.0,
        ];
        let (u1, wh1) = encode_view_unit(
            0,
            1,
            Some(0),
            &to_raw_bytes(&w1, DType::F32),
            DType::F32,
            Some(&wh0),
            &cfg,
        )
        .unwrap();
        let (hdr1, dec1) = decode_view_unit(&u1, Some(&wh0)).unwrap();
        assert_eq!(hdr1.q, f32::MIN_POSITIVE);
        assert_eq!(dec1[..4], [0.0; 4]);
        assert_eq!(dec1[4].to_bits(), nan_bits);
        assert_eq!(dec1[5], f32::NEG_INFINITY);
        assert_eq!(dec1[6].to_bits(), (-0.0f32).to_bits());
        assert_eq!(wh1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), dec1.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        // Inspect block directory directly: block 0 is Intra (0 active planes), block 1 is Raw
        let mut pcur = ByteCursor::new(&u1[VIEW_HEADER_LEN_V2 as usize..]);
        let b0 = ViewBlockEntry::decode(&mut pcur).unwrap();
        let b1 = ViewBlockEntry::decode(&mut pcur).unwrap();
        assert_eq!(b0.mode, ViewBlockMode::Intra);
        assert_eq!(b0.n_active_planes, 0);
        assert_eq!(b0.data_len, 0);
        assert_eq!(b1.mode, ViewBlockMode::Raw);
        assert_eq!(b1.data_len, 16);
    }

    #[test]
    fn view_empty_and_negative_corruption_cases() {
        let cfg = ViewConfig::default();
        let (empty_unit, empty_wh) =
            encode_view_unit(1, 0, None, &[], DType::F32, None, &cfg).unwrap();
        assert!(empty_wh.is_empty());
        let (ehdr, edec) = decode_view_unit(&empty_unit, None).unwrap();
        assert_eq!(ehdr.n_elems, 0);
        assert_eq!(ehdr.n_blocks, 0);
        assert!(edec.is_empty());

        // Non-empty Delta + corruption tests
        let w0: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let w1: Vec<f32> = (0..64).map(|i| i as f32 * 0.01 + 0.002).collect();
        let (_, wh0) = encode_view_unit(
            2,
            0,
            None,
            &to_raw_bytes(&w0, DType::F32),
            DType::F32,
            None,
            &cfg,
        )
        .unwrap();
        let (u1, _) = encode_view_unit(
            2,
            1,
            Some(0),
            &to_raw_bytes(&w1, DType::F32),
            DType::F32,
            Some(&wh0),
            &cfg,
        )
        .unwrap();

        // Missing prev_w_hat on Delta -> InvalidState
        assert!(matches!(
            decode_view_unit(&u1, None).unwrap_err(),
            ChronosError::InvalidState(_)
        ));

        // Truncated input
        assert!(matches!(
            decode_view_unit(&u1[..u1.len() - 1], Some(&wh0)).unwrap_err(),
            ChronosError::TruncatedInput
        ));

        // Flip bit in header -> CrcMismatch
        let mut bad_hdr = u1.clone();
        bad_hdr[16] ^= 0x01;
        assert!(matches!(
            decode_view_unit(&bad_hdr, Some(&wh0)).unwrap_err(),
            ChronosError::CrcMismatch { context: "ViewHeader", .. }
        ));

        // Flip bit in payload -> CrcMismatch
        let mut bad_pay = u1.clone();
        let pay_off = VIEW_HEADER_LEN_V2 as usize + 1;
        bad_pay[pay_off] ^= 0x01;
        assert!(matches!(
            decode_view_unit(&bad_pay, Some(&wh0)).unwrap_err(),
            ChronosError::CrcMismatch { context: "ViewPayload", .. }
        ));

        // Tamper xxh3_64 and re-sign payload CRC -> HashMismatch
        let mut bad_hash = u1.clone();
        let hash_off = VIEW_HEADER_LEN_V2 as usize + 8;
        bad_hash[hash_off] ^= 0x01;
        let len = bad_hash.len();
        let new_pcrc = crc32c(&bad_hash[VIEW_HEADER_LEN_V2 as usize..len - 4]);
        bad_hash[len - 4..len].copy_from_slice(&new_pcrc.to_le_bytes());
        assert!(matches!(
            decode_view_unit(&bad_hash, Some(&wh0)).unwrap_err(),
            ChronosError::HashMismatch { .. }
        ));

        // Reject oversized n_blocks in ViewHeader
        let evil_hdr = ViewHeader {
            version: WIRE_VERSION_V3,
            flags: VIEW_FLAG_IS_KEYFRAME,
            header_len: VIEW_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 0,
            ref_step_id: u64::MAX,
            n_elems: 64,
            block_elems: 64,
            n_blocks: MAX_VIEW_BLOCKS + 1,
            q: 1e-3,
            residual_codec: ViewResidualCodec::ZstdBytePlanes,
            zstd_level: 1,
            payload_len: 0,
            header_crc: 0,
        };
        let mut evil = evil_hdr.encode();
        evil.extend_from_slice(&crc32c(&[]).to_le_bytes());
        assert!(matches!(
            decode_view_unit(&evil, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Reject !is_keyframe() && ref_step_id == u64::MAX
        let bad_non_kf = ViewHeader {
            version: WIRE_VERSION_V3,
            flags: 0,
            header_len: VIEW_HEADER_LEN_V2,
            tensor_id: 0,
            step_id: 1,
            ref_step_id: u64::MAX,
            n_elems: 0,
            block_elems: 64,
            n_blocks: 0,
            q: 1e-3,
            residual_codec: ViewResidualCodec::ZstdBytePlanes,
            zstd_level: 1,
            payload_len: 0,
            header_crc: 0,
        };
        let mut bad_non_kf_bytes = bad_non_kf.encode();
        bad_non_kf_bytes.extend_from_slice(&crc32c(&[]).to_le_bytes());
        assert!(matches!(
            decode_view_unit(&bad_non_kf_bytes, None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn view_config_default_f32_only_and_single_pass_selection() {
        let def = ViewConfig::default();
        assert_eq!(def.dtype_mask, VIEW_DTYPE_MASK_F32);
        assert!(def.tau_for(DType::F32).is_some());
        assert!(def.tau_for(DType::BF16).is_none());
        assert!(def.tau_for(DType::F16).is_none());
        let bf16_raw = [0x3f80u16.to_le_bytes()].concat();
        assert!(matches!(
            encode_view_unit(0, 0, None, &bf16_raw, DType::BF16, None, &def).unwrap_err(),
            ChronosError::InvalidState(_)
        ));
    }
}
