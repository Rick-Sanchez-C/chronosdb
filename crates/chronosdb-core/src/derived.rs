//! Deterministic IEEE-754 `DERIVED_RNE` (`fp32 -> bf16` / `fp16`) + sparse exceptions (`CM-06`..`CM-08`).

use rayon::prelude::*;

use crate::error::{ChronosError, Result};
use crate::types::DerivedRule;
use crate::wire::ByteCursor;

const DERIVED_PAR_THRESHOLD_ELEMS: usize = 262_144;
const DERIVED_PAR_CHUNK_ELEMS: usize = 65_536;

/// Deterministic software IEEE-754 Round-to-Nearest-Even from `fp32` bits to `bf16` bits (`CM-06`).
#[inline]
#[must_use]
pub const fn rne_f32_to_bf16(bits: u32) -> u16 {
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // Preserve sign and upper payload while ensuring quiet NaN bit.
        ((bits >> 16) as u16) | 0x0040
    } else {
        let bias = 0x7FFF_u32 + ((bits >> 16) & 1);
        (bits.wrapping_add(bias) >> 16) as u16
    }
}

/// Deterministic software IEEE-754 Round-to-Nearest-Even from `fp32` bits to `fp16` bits (`CM-07`).
#[inline]
#[must_use]
pub const fn rne_f32_to_fp16(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let h_exp = exp - 112;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }

    if h_exp >= 1 {
        let rem = mant & 0x1FFF;
        let lsb = (mant >> 13) & 1;
        let round_up = rem > 0x1000 || (rem == 0x1000 && lsb == 1);
        let h_bits = (((h_exp as u32) << 10) | (mant >> 13)) + (round_up as u32);
        return sign | (h_bits as u16);
    }

    if h_exp < -10 {
        return sign;
    }

    // Subnormal fp16 (h_exp in -10..=0, so exp in 102..=112)
    let sig = 0x0080_0000_u32 | mant;
    let shift = (14 - h_exp) as u32;
    let q = sig >> shift;
    let half = 1_u32 << (shift - 1);
    let rem = sig & ((1_u32 << shift) - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    sign | ((q + (round_up as u32)) as u16)
}

/// Deterministic software IEEE-754 Round-to-Nearest-Even directly from `f64` bits to `bf16` bits (no f32 double rounding).
#[inline]
#[must_use]
pub const fn rne_f64_to_bf16(bits: u64) -> u16 {
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF_u64;

    if exp == 0x7FF {
        return if mant == 0 {
            sign | 0x7F80
        } else {
            sign | 0x7FC0 | ((mant >> 45) as u16)
        };
    }

    let b_exp = exp - 896; // exp - 1023 + 127
    if b_exp >= 255 {
        return sign | 0x7F80;
    }

    if b_exp >= 1 {
        let q = mant >> 45; // 7 bits
        let rem = mant & 0x0000_1FFF_FFFF_FFFF_u64; // lower 45 bits
        let half = 1_u64 << 44;
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        let b_bits = (((b_exp as u32) << 7) | (q as u32)) + (round_up as u32);
        return sign | (b_bits as u16);
    }

    if b_exp < -7 {
        // |x| < 2^-134 = 0.5 * min_bf16_subnormal (also covers exp == 0 zeros & f64 subnormals)
        return sign;
    }

    // Subnormal bf16: b_exp in -7..=0 (exp in 889..=896)
    let sig = (1_u64 << 52) | mant;
    let shift = (46 - b_exp) as u32; // in 46..=53 (< 64)
    let q = sig >> shift;
    let half = 1_u64 << (shift - 1);
    let rem = sig & ((1_u64 << shift) - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    sign | ((q + (round_up as u64)) as u16)
}

/// Deterministic software IEEE-754 Round-to-Nearest-Even directly from `f64` bits to `fp16` bits (no f32 double rounding).
#[inline]
#[must_use]
pub const fn rne_f64_to_fp16(bits: u64) -> u16 {
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF_u64;

    if exp == 0x7FF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 42) as u16)
        };
    }

    let h_exp = exp - 1008; // exp - 1023 + 15
    if h_exp >= 31 {
        return sign | 0x7C00;
    }

    if h_exp >= 1 {
        let q = mant >> 42; // 10 bits
        let rem = mant & 0x0000_03FF_FFFF_FFFF_u64; // lower 42 bits
        let half = 1_u64 << 41;
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        let h_bits = (((h_exp as u32) << 10) | (q as u32)) + (round_up as u32);
        return sign | (h_bits as u16);
    }

    if h_exp < -10 {
        // |x| < 2^-25 = 0.5 * min_fp16_subnormal (also covers exp == 0 zeros & f64 subnormals)
        return sign;
    }

    // Subnormal fp16: h_exp in -10..=0 (exp in 998..=1008)
    let sig = (1_u64 << 52) | mant;
    let shift = (43 - h_exp) as u32; // in 43..=53 (< 64)
    let q = sig >> shift;
    let half = 1_u64 << (shift - 1);
    let rem = sig & ((1_u64 << shift) - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    sign | ((q + (round_up as u64)) as u16)
}

#[inline]
fn ensure_derived_rule(rule: DerivedRule) -> Result<()> {
    if rule == DerivedRule::None {
        return Err(ChronosError::CorruptBlock(
            "DerivedRule::None invalid in derived RNE path".to_string(),
        ));
    }
    Ok(())
}

fn encode_derived_chunk(
    m_chunk: &[u8],
    d_chunk: &[u8],
    base_elem: usize,
    rule: DerivedRule,
) -> Vec<(u64, u16)> {
    let mut exceptions: Vec<(u64, u16)> = Vec::new();
    match rule {
        DerivedRule::RneBf16 => {
            for (local_idx, (&m, &d)) in m_chunk
                .as_chunks::<4>()
                .0
                .iter()
                .zip(d_chunk.as_chunks::<2>().0)
                .enumerate()
            {
                let m_bits = u32::from_le_bytes(m);
                let d_bits = u16::from_le_bytes(d);
                if rne_f32_to_bf16(m_bits) != d_bits {
                    exceptions.push(((base_elem + local_idx) as u64, d_bits));
                }
            }
        }
        DerivedRule::RneFp16 => {
            for (local_idx, (&m, &d)) in m_chunk
                .as_chunks::<4>()
                .0
                .iter()
                .zip(d_chunk.as_chunks::<2>().0)
                .enumerate()
            {
                let m_bits = u32::from_le_bytes(m);
                let d_bits = u16::from_le_bytes(d);
                if rne_f32_to_fp16(m_bits) != d_bits {
                    exceptions.push(((base_elem + local_idx) as u64, d_bits));
                }
            }
        }
        DerivedRule::None => unreachable!("validated by ensure_derived_rule"),
    }
    exceptions
}

fn convert_master_chunk(m_chunk: &[u8], out_chunk: &mut [u8], rule: DerivedRule) {
    match rule {
        DerivedRule::RneBf16 => {
            for (&m, dst) in m_chunk
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out_chunk.as_chunks_mut::<2>().0)
            {
                let m_bits = u32::from_le_bytes(m);
                *dst = rne_f32_to_bf16(m_bits).to_le_bytes();
            }
        }
        DerivedRule::RneFp16 => {
            for (&m, dst) in m_chunk
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out_chunk.as_chunks_mut::<2>().0)
            {
                let m_bits = u32::from_le_bytes(m);
                *dst = rne_f32_to_fp16(m_bits).to_le_bytes();
            }
        }
        DerivedRule::None => unreachable!("validated by ensure_derived_rule"),
    }
}

/// Encodes `DERIVED_RNE` payload (`n_exceptions: u64` + `(elem_idx: u64, raw_bits: u16)` pairs, `CM-08` & `BF-04`).
pub fn encode_derived_rne(
    master_bytes: &[u8],
    derived_bytes: &[u8],
    rule: DerivedRule,
) -> Result<Vec<u8>> {
    ensure_derived_rule(rule)?;
    if !master_bytes.len().is_multiple_of(4) || !derived_bytes.len().is_multiple_of(2) {
        return Err(ChronosError::CorruptBlock(
            "derived RNE inputs must be aligned to fp32/16-bit elements".to_string(),
        ));
    }
    let n_master = master_bytes.len() / 4;
    let n_derived = derived_bytes.len() / 2;
    if n_master != n_derived {
        return Err(ChronosError::CorruptBlock(format!(
            "master element count {n_master} != derived element count {n_derived}"
        )));
    }

    if n_master >= DERIVED_PAR_THRESHOLD_ELEMS {
        let chunk_excs: Vec<Vec<(u64, u16)>> = master_bytes
            .par_chunks(DERIVED_PAR_CHUNK_ELEMS * 4)
            .zip(derived_bytes.par_chunks(DERIVED_PAR_CHUNK_ELEMS * 2))
            .enumerate()
            .map(|(c_idx, (mc, dc))| {
                encode_derived_chunk(mc, dc, c_idx * DERIVED_PAR_CHUNK_ELEMS, rule)
            })
            .collect();
        let total_exc: usize = chunk_excs.iter().map(Vec::len).sum();
        let payload_cap = total_exc
            .checked_mul(10)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| {
                ChronosError::CorruptBlock("derived payload capacity overflow".to_string())
            })?;
        let mut payload = Vec::with_capacity(payload_cap);
        payload.extend_from_slice(&(total_exc as u64).to_le_bytes());
        for excs in chunk_excs {
            for (idx, raw_bits) in excs {
                payload.extend_from_slice(&idx.to_le_bytes());
                payload.extend_from_slice(&raw_bits.to_le_bytes());
            }
        }
        return Ok(payload);
    }

    let exceptions = encode_derived_chunk(master_bytes, derived_bytes, 0, rule);
    let payload_cap = exceptions
        .len()
        .checked_mul(10)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ChronosError::CorruptBlock("derived payload capacity overflow".to_string()))?;
    let mut payload = Vec::with_capacity(payload_cap);
    payload.extend_from_slice(&(exceptions.len() as u64).to_le_bytes());
    for (idx, raw_bits) in exceptions {
        payload.extend_from_slice(&idx.to_le_bytes());
        payload.extend_from_slice(&raw_bits.to_le_bytes());
    }
    Ok(payload)
}

/// Reconstructs exact derived 16-bit tensor bytes from `master_bytes` and `DERIVED_RNE` exception payload (`CM-08`).
pub fn decode_derived_rne(
    master_bytes: &[u8],
    payload: &[u8],
    n_elems: u64,
    rule: DerivedRule,
) -> Result<Vec<u8>> {
    ensure_derived_rule(rule)?;
    let n_elems_usize = usize::try_from(n_elems)
        .map_err(|_| ChronosError::CorruptBlock("n_elems overflows usize".to_string()))?;
    let expected_master_bytes = n_elems_usize
        .checked_mul(4)
        .ok_or_else(|| ChronosError::CorruptBlock("master byte size overflow".to_string()))?;
    if master_bytes.len() != expected_master_bytes {
        return Err(ChronosError::CorruptBlock(format!(
            "master byte length {} != expected {}",
            master_bytes.len(),
            expected_master_bytes
        )));
    }
    if payload.len() < 8 {
        return Err(ChronosError::TruncatedInput);
    }

    let mut cur = ByteCursor::new(payload);
    let n_exceptions_u64 = cur.read_u64()?;
    if n_exceptions_u64 > n_elems {
        return Err(ChronosError::CorruptBlock(format!(
            "n_exceptions {n_exceptions_u64} > n_elems {n_elems}"
        )));
    }
    let n_exceptions = usize::try_from(n_exceptions_u64)
        .map_err(|_| ChronosError::CorruptBlock("n_exceptions overflows usize".to_string()))?;
    let expected_payload_len = n_exceptions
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

    let out_len = n_elems_usize
        .checked_mul(2)
        .ok_or_else(|| ChronosError::CorruptBlock("derived byte size overflow".to_string()))?;
    let mut out = vec![0u8; out_len];
    if n_elems_usize >= DERIVED_PAR_THRESHOLD_ELEMS {
        master_bytes
            .par_chunks(DERIVED_PAR_CHUNK_ELEMS * 4)
            .zip(out.par_chunks_mut(DERIVED_PAR_CHUNK_ELEMS * 2))
            .for_each(|(mc, oc)| convert_master_chunk(mc, oc, rule));
    } else {
        convert_master_chunk(master_bytes, &mut out, rule);
    }

    let mut prev_idx: Option<u64> = None;
    for _ in 0..n_exceptions {
        let elem_idx = cur.read_u64()?;
        if elem_idx >= n_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "derived exception index {elem_idx} >= n_elems {n_elems}"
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
        let pos = usize::try_from(elem_idx)
            .ok()
            .and_then(|i| i.checked_mul(2))
            .ok_or_else(|| ChronosError::CorruptBlock("derived exception offset overflow".to_string()))?;
        let dst = out
            .get_mut(pos..pos + 2)
            .ok_or_else(|| ChronosError::CorruptBlock("derived exception out of bounds".to_string()))?;
        dst.copy_from_slice(&raw_bits.to_le_bytes());
    }
    cur.ensure_eof("derived RNE payload")?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rne_boundaries_ties_and_specials() {
        // Tie to even (normal)
        assert_eq!(rne_f32_to_bf16(0x3f80_8000), 0x3f80);
        assert_eq!(rne_f32_to_bf16(0x3f81_8000), 0x3f82);
        assert_eq!(rne_f32_to_bf16(0x3f80_8001), 0x3f81);
        // Overflow near FLT_MAX
        assert_eq!(rne_f32_to_bf16(0x7f7f_7fff), 0x7f7f); // max finite bf16
        assert_eq!(rne_f32_to_bf16(0x7f7f_8000), 0x7f80); // odd LSB tie -> +inf
        assert_eq!(rne_f32_to_bf16(0x7f7f_ffff), 0x7f80); // +FLT_MAX -> +inf
        assert_eq!(rne_f32_to_bf16(0xff7f_ffff), 0xff80); // -FLT_MAX -> -inf
        // Subnormal ties and subnormal-to-normal carry
        assert_eq!(rne_f32_to_bf16(0x0000_8000), 0x0000); // even LSB tie -> +0.0
        assert_eq!(rne_f32_to_bf16(0x0001_8000), 0x0002); // odd LSB tie -> 0x0002
        assert_eq!(rne_f32_to_bf16(0x007f_ffff), 0x0080); // carry into min normal
        // +0.0 / -0.0 / +inf / -inf / NaNs
        assert_eq!(rne_f32_to_bf16(0x0000_0000), 0x0000);
        assert_eq!(rne_f32_to_bf16(0x8000_0000), 0x8000);
        assert_eq!(rne_f32_to_bf16(0x7f80_0000), 0x7f80);
        assert_eq!(rne_f32_to_bf16(0xff80_0000), 0xff80);
        assert_eq!(rne_f32_to_bf16(0x7f80_0001) & 0x7fc0, 0x7fc0);
        assert_eq!(rne_f32_to_bf16(0xffff_ffff) & 0xffc0, 0xffc0);
    }

    #[test]
    fn fp16_rne_boundaries_ties_and_specials() {
        // Overflow boundaries (+ and -)
        assert_eq!(rne_f32_to_fp16(65504.0f32.to_bits()), 0x7BFF);
        assert_eq!(rne_f32_to_fp16(65519.996f32.to_bits()), 0x7BFF);
        assert_eq!(rne_f32_to_fp16(65520.0f32.to_bits()), 0x7C00);
        assert_eq!(rne_f32_to_fp16((-65520.0f32).to_bits()), 0xFC00);
        // Normal ties (1.0 + 2^-11 vs 1.0 + 2^-10 + 2^-11)
        assert_eq!(rne_f32_to_fp16(0x3f80_1000), 0x3C00); // even LSB tie -> 0x3C00
        assert_eq!(rne_f32_to_fp16(0x3f80_3000), 0x3C02); // odd LSB tie -> 0x3C02
        // Zeros & infinities
        assert_eq!(rne_f32_to_fp16(0.0f32.to_bits()), 0x0000);
        assert_eq!(rne_f32_to_fp16((-0.0f32).to_bits()), 0x8000);
        assert_eq!(rne_f32_to_fp16(f32::INFINITY.to_bits()), 0x7C00);
        assert_eq!(rne_f32_to_fp16(f32::NEG_INFINITY.to_bits()), 0xFC00);
        // Subnormals, ties, and carry to min normal
        assert_eq!(rne_f32_to_fp16((2.0f32).powi(-14).to_bits()), 0x0400);
        assert_eq!(rne_f32_to_fp16((2.0f32).powi(-24).to_bits()), 0x0001);
        assert_eq!(rne_f32_to_fp16((2.0f32).powi(-25).to_bits()), 0x0000); // tie to even zero
        assert_eq!(rne_f32_to_fp16((-2.0f32.powi(-25)).to_bits()), 0x8000); // -0.0
        assert_eq!(rne_f32_to_fp16(0x3300_0001), 0x0001); // 2^-25 + eps -> 0x0001
        assert_eq!(rne_f32_to_fp16((1.5 * 2.0f32.powi(-24)).to_bits()), 0x0002); // odd subnormal tie -> 2
        assert_eq!(rne_f32_to_fp16((2.5 * 2.0f32.powi(-24)).to_bits()), 0x0002); // even subnormal tie -> 2
        assert_eq!(
            rne_f32_to_fp16((2.0f32.powi(-14) - 2.0f32.powi(-25)).to_bits()),
            0x0400
        ); // subnormal carry to min normal
        // sNaN & qNaN
        assert_eq!(rne_f32_to_fp16(0x7f80_0001) & 0x7E00, 0x7E00);
        assert_eq!(rne_f32_to_fp16(0x7fc0_0001) & 0x7E00, 0x7E00);
    }

    #[test]
    fn derived_rne_rejects_none_rule_even_on_empty() {
        assert!(matches!(
            encode_derived_rne(&[], &[], DerivedRule::None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
        assert!(matches!(
            decode_derived_rne(&[], &0u64.to_le_bytes(), 0, DerivedRule::None).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn derived_rne_zero_and_nonzero_exceptions() {
        let vals = [1.0f32, -2.5, 0.0, -0.0, 42.125];
        let master: Vec<u8> = vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let derived_exact: Vec<u8> = vals
            .iter()
            .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
            .collect();

        let p0 = encode_derived_rne(&master, &derived_exact, DerivedRule::RneBf16).unwrap();
        assert_eq!(p0.len(), 8);
        assert_eq!(u64::from_le_bytes(p0[..8].try_into().unwrap()), 0);
        let d0 = decode_derived_rne(&master, &p0, vals.len() as u64, DerivedRule::RneBf16).unwrap();
        assert_eq!(d0, derived_exact);

        let mut derived_mod = derived_exact;
        // Inject 2 exceptions (including a custom NaN payload)
        derived_mod[2..4].copy_from_slice(&0xffffu16.to_le_bytes());
        derived_mod[8..10].copy_from_slice(&0x1234u16.to_le_bytes());
        let p2 = encode_derived_rne(&master, &derived_mod, DerivedRule::RneBf16).unwrap();
        assert_eq!(p2.len(), 8 + 20);
        let d2 = decode_derived_rne(&master, &p2, vals.len() as u64, DerivedRule::RneBf16).unwrap();
        assert_eq!(d2, derived_mod);
    }

    #[test]
    fn derived_rne_rejects_out_of_bounds_exception() {
        let master = 1.0f32.to_bits().to_le_bytes();
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u64.to_le_bytes());
        payload.extend_from_slice(&99u64.to_le_bytes()); // out of bounds
        payload.extend_from_slice(&0u16.to_le_bytes());
        let err = decode_derived_rne(&master, &payload, 1, DerivedRule::RneBf16).unwrap_err();
        assert!(matches!(err, ChronosError::CorruptBlock(_)));
    }

    #[test]
    fn derived_rne_rejects_duplicate_unsorted_and_excess_exceptions() {
        let master: Vec<u8> = [1.0f32, 2.0f32]
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();

        // n_exceptions > n_elems (3 > 2)
        let mut excess = Vec::new();
        excess.extend_from_slice(&3u64.to_le_bytes());
        for i in 0u64..3 {
            excess.extend_from_slice(&i.to_le_bytes());
            excess.extend_from_slice(&0u16.to_le_bytes());
        }
        assert!(matches!(
            decode_derived_rne(&master, &excess, 2, DerivedRule::RneBf16).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Duplicate index (0, 0)
        let mut dup = Vec::new();
        dup.extend_from_slice(&2u64.to_le_bytes());
        dup.extend_from_slice(&0u64.to_le_bytes());
        dup.extend_from_slice(&0u16.to_le_bytes());
        dup.extend_from_slice(&0u64.to_le_bytes());
        dup.extend_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            decode_derived_rne(&master, &dup, 2, DerivedRule::RneBf16).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));

        // Out-of-order index (1, 0)
        let mut unsorted = Vec::new();
        unsorted.extend_from_slice(&2u64.to_le_bytes());
        unsorted.extend_from_slice(&1u64.to_le_bytes());
        unsorted.extend_from_slice(&0u16.to_le_bytes());
        unsorted.extend_from_slice(&0u64.to_le_bytes());
        unsorted.extend_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            decode_derived_rne(&master, &unsorted, 2, DerivedRule::RneBf16).unwrap_err(),
            ChronosError::CorruptBlock(_)
        ));
    }

    #[test]
    fn f64_to_bf16_rne_boundaries_double_rounding_subnormals_and_specials() {
        // Ties to even in normal range
        assert_eq!(rne_f64_to_bf16((1.0_f64 + 2.0_f64.powi(-8)).to_bits()), 0x3F80);
        assert_eq!(
            rne_f64_to_bf16((1.0_f64 + 2.0_f64.powi(-7) + 2.0_f64.powi(-8)).to_bits()),
            0x3F82
        );
        assert_eq!(
            rne_f64_to_bf16((1.0_f64 + 2.0_f64.powi(-8) + 2.0_f64.powi(-52)).to_bits()),
            0x3F81
        );

        // Double-rounding witness: 1.0 + 2^-7 + 2^-8 - 2^-26
        // f64 -> f32 rounds up to 1.0 + 2^-7 + 2^-8 -> bf16 0x3F82, whereas strict f64 -> bf16 is 0x3F81
        let witness = 1.0_f64 + 2.0_f64.powi(-7) + 2.0_f64.powi(-8) - 2.0_f64.powi(-26);
        assert_eq!(rne_f32_to_bf16((witness as f32).to_bits()), 0x3F82);
        assert_eq!(rne_f64_to_bf16(witness.to_bits()), 0x3F81);
        assert_eq!(rne_f64_to_bf16((-witness).to_bits()), 0xBF81);

        // Overflow boundaries (+ and -)
        let max_finite = (2.0_f64 - 2.0_f64.powi(-7)) * 2.0_f64.powi(127);
        let below_half = (2.0_f64 - 2.0_f64.powi(-8) - 2.0_f64.powi(-50)) * 2.0_f64.powi(127);
        let half_to_inf = (2.0_f64 - 2.0_f64.powi(-8)) * 2.0_f64.powi(127);
        assert_eq!(rne_f64_to_bf16(max_finite.to_bits()), 0x7F7F);
        assert_eq!(rne_f64_to_bf16(below_half.to_bits()), 0x7F7F);
        assert_eq!(rne_f64_to_bf16(half_to_inf.to_bits()), 0x7F80);
        assert_eq!(rne_f64_to_bf16((-half_to_inf).to_bits()), 0xFF80);
        assert_eq!(rne_f64_to_bf16(1e300_f64.to_bits()), 0x7F80);
        assert_eq!(rne_f64_to_bf16((-1e300_f64).to_bits()), 0xFF80);

        // Subnormals, ties, carry to min normal, f64 subnormals
        assert_eq!(rne_f64_to_bf16(2.0_f64.powi(-126).to_bits()), 0x0080);
        assert_eq!(rne_f64_to_bf16(2.0_f64.powi(-127).to_bits()), 0x0040);
        assert_eq!(rne_f64_to_bf16(2.0_f64.powi(-133).to_bits()), 0x0001);
        assert_eq!(rne_f64_to_bf16(2.0_f64.powi(-134).to_bits()), 0x0000);
        assert_eq!(rne_f64_to_bf16((-2.0_f64.powi(-134)).to_bits()), 0x8000);
        assert_eq!(
            rne_f64_to_bf16((2.0_f64.powi(-134) + 2.0_f64.powi(-186)).to_bits()),
            0x0001
        );
        assert_eq!(rne_f64_to_bf16((1.5 * 2.0_f64.powi(-133)).to_bits()), 0x0002);
        assert_eq!(rne_f64_to_bf16((2.5 * 2.0_f64.powi(-133)).to_bits()), 0x0002);
        assert_eq!(
            rne_f64_to_bf16((2.0_f64.powi(-126) - 2.0_f64.powi(-134)).to_bits()),
            0x0080
        );
        assert_eq!(rne_f64_to_bf16(1), 0x0000);
        assert_eq!(rne_f64_to_bf16(0x8000_0000_0000_0001), 0x8000);

        // Zeros, infinities, qNaN/sNaN
        assert_eq!(rne_f64_to_bf16(0.0_f64.to_bits()), 0x0000);
        assert_eq!(rne_f64_to_bf16((-0.0_f64).to_bits()), 0x8000);
        assert_eq!(rne_f64_to_bf16(f64::INFINITY.to_bits()), 0x7F80);
        assert_eq!(rne_f64_to_bf16(f64::NEG_INFINITY.to_bits()), 0xFF80);
        assert_eq!(rne_f64_to_bf16(0x7FF0_0000_0000_0001) & 0x7FC0, 0x7FC0);
        assert_eq!(rne_f64_to_bf16(0xFFF0_0000_0000_0001) & 0xFFC0, 0xFFC0);
        assert_eq!(rne_f64_to_bf16(0x7FF8_0000_0000_0000) & 0x7FC0, 0x7FC0);

        // Agreement with rne_f32_to_bf16 for representable f32 values widened to f64
        for exp in [-140i32, -134, -133, -126, -10, 0, 10, 127] {
            for sign in [1.0f32, -1.0f32] {
                let v = sign * 1.375f32 * 2.0f32.powi(exp);
                assert_eq!(rne_f64_to_bf16((v as f64).to_bits()), rne_f32_to_bf16(v.to_bits()));
            }
        }
    }

    #[test]
    fn f64_to_fp16_rne_boundaries_double_rounding_subnormals_and_specials() {
        // Ties to even in normal range
        assert_eq!(rne_f64_to_fp16((1.0_f64 + 2.0_f64.powi(-11)).to_bits()), 0x3C00);
        assert_eq!(
            rne_f64_to_fp16((1.0_f64 + 2.0_f64.powi(-10) + 2.0_f64.powi(-11)).to_bits()),
            0x3C02
        );

        // Double-rounding witness: 1.0 + 2^-10 + 2^-11 - 2^-26
        let witness = 1.0_f64 + 2.0_f64.powi(-10) + 2.0_f64.powi(-11) - 2.0_f64.powi(-26);
        assert_eq!(rne_f32_to_fp16((witness as f32).to_bits()), 0x3C02);
        assert_eq!(rne_f64_to_fp16(witness.to_bits()), 0x3C01);
        assert_eq!(rne_f64_to_fp16((-witness).to_bits()), 0xBC01);

        // Overflow boundaries (+ and -)
        assert_eq!(rne_f64_to_fp16(65504.0_f64.to_bits()), 0x7BFF);
        assert_eq!(rne_f64_to_fp16((65520.0_f64 - 2.0_f64.powi(-37)).to_bits()), 0x7BFF);
        assert_eq!(rne_f64_to_fp16(65520.0_f64.to_bits()), 0x7C00);
        assert_eq!(rne_f64_to_fp16((-65520.0_f64).to_bits()), 0xFC00);
        assert_eq!(rne_f64_to_fp16(1e100_f64.to_bits()), 0x7C00);
        assert_eq!(rne_f64_to_fp16((-1e100_f64).to_bits()), 0xFC00);

        // Subnormals, ties, carry to min normal, f64 subnormals
        assert_eq!(rne_f64_to_fp16(2.0_f64.powi(-14).to_bits()), 0x0400);
        assert_eq!(rne_f64_to_fp16(2.0_f64.powi(-24).to_bits()), 0x0001);
        assert_eq!(rne_f64_to_fp16(2.0_f64.powi(-25).to_bits()), 0x0000);
        assert_eq!(rne_f64_to_fp16((-2.0_f64.powi(-25)).to_bits()), 0x8000);
        assert_eq!(
            rne_f64_to_fp16((2.0_f64.powi(-25) + 2.0_f64.powi(-77)).to_bits()),
            0x0001
        );
        assert_eq!(rne_f64_to_fp16((1.5 * 2.0_f64.powi(-24)).to_bits()), 0x0002);
        assert_eq!(rne_f64_to_fp16((2.5 * 2.0_f64.powi(-24)).to_bits()), 0x0002);
        assert_eq!(
            rne_f64_to_fp16((2.0_f64.powi(-14) - 2.0_f64.powi(-25)).to_bits()),
            0x0400
        );
        assert_eq!(rne_f64_to_fp16(1), 0x0000);
        assert_eq!(rne_f64_to_fp16(0x8000_0000_0000_0001), 0x8000);

        // Zeros, infinities, qNaN/sNaN
        assert_eq!(rne_f64_to_fp16(0.0_f64.to_bits()), 0x0000);
        assert_eq!(rne_f64_to_fp16((-0.0_f64).to_bits()), 0x8000);
        assert_eq!(rne_f64_to_fp16(f64::INFINITY.to_bits()), 0x7C00);
        assert_eq!(rne_f64_to_fp16(f64::NEG_INFINITY.to_bits()), 0xFC00);
        assert_eq!(rne_f64_to_fp16(0x7FF0_0000_0000_0001) & 0x7E00, 0x7E00);
        assert_eq!(rne_f64_to_fp16(0xFFF0_0000_0000_0001) & 0xFE00, 0xFE00);
        assert_eq!(rne_f64_to_fp16(0x7FF8_0000_0000_0000) & 0x7E00, 0x7E00);

        for exp in [-30i32, -25, -24, -14, -5, 0, 10, 15] {
            for sign in [1.0f32, -1.0f32] {
                let v = sign * 1.25f32 * 2.0f32.powi(exp);
                assert_eq!(rne_f64_to_fp16((v as f64).to_bits()), rne_f32_to_fp16(v.to_bits()));
            }
        }
    }

    #[test]
    fn derived_rne_parallel_large_chunks_zero_and_boundary_exceptions() {
        let n_elems = 300_000usize; // > DERIVED_PAR_THRESHOLD_ELEMS (262_144)
        let mut master = Vec::with_capacity(n_elems * 4);
        for i in 0..n_elems {
            let v = ((i % 4096) as f32 - 2048.0) * 1e-3;
            master.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        let boundary_indices = [
            0usize,
            65_535,
            65_536,
            131_071,
            131_072,
            262_143,
            262_144,
            n_elems - 1,
        ];

        for rule in [DerivedRule::RneBf16, DerivedRule::RneFp16] {
            let mut derived_zero = vec![0u8; n_elems * 2];
            convert_master_chunk(&master, &mut derived_zero, rule);

            let p0 = encode_derived_rne(&master, &derived_zero, rule).unwrap();
            assert_eq!(p0.len(), 8);
            assert_eq!(u64::from_le_bytes(p0[..8].try_into().unwrap()), 0);
            let dec0 = decode_derived_rne(&master, &p0, n_elems as u64, rule).unwrap();
            assert_eq!(dec0, derived_zero);

            let mut derived_exc = derived_zero.clone();
            for &idx in &boundary_indices {
                let off = idx * 2;
                let cur = u16::from_le_bytes([derived_exc[off], derived_exc[off + 1]]);
                derived_exc[off..off + 2].copy_from_slice(&(cur ^ 0x0001).to_le_bytes());
            }

            let p_exc = encode_derived_rne(&master, &derived_exc, rule).unwrap();
            assert_eq!(p_exc.len(), 8 + boundary_indices.len() * 10);
            let n_exc = u64::from_le_bytes(p_exc[..8].try_into().unwrap()) as usize;
            assert_eq!(n_exc, boundary_indices.len());
            for (pos, &expected_idx) in boundary_indices.iter().enumerate() {
                let off = 8 + pos * 10;
                let got_idx = u64::from_le_bytes(p_exc[off..off + 8].try_into().unwrap()) as usize;
                assert_eq!(got_idx, expected_idx);
            }
            let dec_exc = decode_derived_rne(&master, &p_exc, n_elems as u64, rule).unwrap();
            assert_eq!(dec_exc, derived_exc);
        }
    }
}
