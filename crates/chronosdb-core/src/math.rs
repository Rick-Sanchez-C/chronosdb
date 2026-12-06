//! Bijective IEEE-754 order mappings (`ord` / `inv_ord`), ZigZag, and modular deltas.

use crate::error::{ChronosError, Result};
use crate::types::DType;

/// Bijective 32-bit IEEE-754 order-preserving mapping (`CM-01`).
#[inline]
#[must_use]
pub const fn ord32(u: u32) -> u32 {
    if (u & 0x8000_0000) != 0 {
        !u
    } else {
        u ^ 0x8000_0000
    }
}

/// Exact inverse of [`ord32`] (`CM-01`).
#[inline]
#[must_use]
pub const fn inv_ord32(o: u32) -> u32 {
    if (o & 0x8000_0000) != 0 {
        o ^ 0x8000_0000
    } else {
        !o
    }
}

/// Bijective 16-bit IEEE-754 / bfloat16 order-preserving mapping (`CM-02`).
#[inline]
#[must_use]
pub const fn ord16(u: u16) -> u16 {
    if (u & 0x8000) != 0 {
        !u
    } else {
        u ^ 0x8000
    }
}

/// Exact inverse of [`ord16`] (`CM-02`).
#[inline]
#[must_use]
pub const fn inv_ord16(o: u16) -> u16 {
    if (o & 0x8000) != 0 {
        o ^ 0x8000
    } else {
        !o
    }
}

/// Bijective 64-bit IEEE-754 order-preserving mapping.
#[inline]
#[must_use]
pub const fn ord64(u: u64) -> u64 {
    if (u & 0x8000_0000_0000_0000) != 0 {
        !u
    } else {
        u ^ 0x8000_0000_0000_0000
    }
}

/// Exact inverse of [`ord64`].
#[inline]
#[must_use]
pub const fn inv_ord64(o: u64) -> u64 {
    if (o & 0x8000_0000_0000_0000) != 0 {
        o ^ 0x8000_0000_0000_0000
    } else {
        !o
    }
}

/// ZigZag encoding for signed 32-bit integer (`CM-03`).
#[inline]
#[must_use]
pub const fn zz32(s: i32) -> u32 {
    ((s << 1) ^ (s >> 31)) as u32
}

/// Inverse ZigZag decoding to signed 32-bit integer (`CM-03`).
#[inline]
#[must_use]
pub const fn inv_zz32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

/// ZigZag encoding for signed 16-bit integer (`CM-03`).
#[inline]
#[must_use]
pub const fn zz16(s: i16) -> u16 {
    ((s << 1) ^ (s >> 15)) as u16
}

/// Inverse ZigZag decoding to signed 16-bit integer (`CM-03`).
#[inline]
#[must_use]
pub const fn inv_zz16(z: u16) -> i16 {
    ((z >> 1) as i16) ^ -((z & 1) as i16)
}

/// ZigZag encoding for signed 64-bit integer.
#[inline]
#[must_use]
pub const fn zz64(s: i64) -> u64 {
    ((s << 1) ^ (s >> 63)) as u64
}

/// Inverse ZigZag decoding to signed 64-bit integer.
#[inline]
#[must_use]
pub const fn inv_zz64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

/// ZigZag encoding for signed 8-bit integer.
#[inline]
#[must_use]
pub const fn zz8(s: i8) -> u8 {
    ((s << 1) ^ (s >> 7)) as u8
}

/// Inverse ZigZag decoding to signed 8-bit integer.
#[inline]
#[must_use]
pub const fn inv_zz8(z: u8) -> i8 {
    ((z >> 1) as i8) ^ -((z & 1) as i8)
}

/// Computes wrapping modular `ord`/integer delta + ZigZag over little-endian byte slices (`CM-03`, `CM-04`).
pub fn delta_encode_bytes(dtype: DType, curr: &[u8], reference: &[u8]) -> Result<Vec<u8>> {
    if curr.len() != reference.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "delta encode length mismatch: curr={} vs ref={}",
            curr.len(),
            reference.len()
        )));
    }
    let elem_size = dtype.byte_size();
    if !curr.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "byte length {} not aligned to dtype size {}",
            curr.len(),
            elem_size
        )));
    }

    let mut out = Vec::with_capacity(curr.len());
    match dtype {
        DType::F32 => {
            for (c, r) in curr.chunks_exact(4).zip(reference.chunks_exact(4)) {
                let cw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let rw = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let d = ord32(cw).wrapping_sub(ord32(rw)) as i32;
                out.extend_from_slice(&zz32(d).to_le_bytes());
            }
        }
        DType::BF16 | DType::F16 => {
            for (c, r) in curr.chunks_exact(2).zip(reference.chunks_exact(2)) {
                let cw = u16::from_le_bytes([c[0], c[1]]);
                let rw = u16::from_le_bytes([r[0], r[1]]);
                let d = ord16(cw).wrapping_sub(ord16(rw)) as i16;
                out.extend_from_slice(&zz16(d).to_le_bytes());
            }
        }
        DType::F64 => {
            for (c, r) in curr.chunks_exact(8).zip(reference.chunks_exact(8)) {
                let cw = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let rw = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let d = ord64(cw).wrapping_sub(ord64(rw)) as i64;
                out.extend_from_slice(&zz64(d).to_le_bytes());
            }
        }
        DType::I8 | DType::U8 => {
            for (&c, &r) in curr.iter().zip(reference.iter()) {
                let d = c.wrapping_sub(r) as i8;
                out.push(zz8(d));
            }
        }
        DType::I16 | DType::U16 => {
            for (c, r) in curr.chunks_exact(2).zip(reference.chunks_exact(2)) {
                let cw = u16::from_le_bytes([c[0], c[1]]);
                let rw = u16::from_le_bytes([r[0], r[1]]);
                let d = cw.wrapping_sub(rw) as i16;
                out.extend_from_slice(&zz16(d).to_le_bytes());
            }
        }
        DType::I32 | DType::U32 => {
            for (c, r) in curr.chunks_exact(4).zip(reference.chunks_exact(4)) {
                let cw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let rw = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let d = cw.wrapping_sub(rw) as i32;
                out.extend_from_slice(&zz32(d).to_le_bytes());
            }
        }
        DType::I64 | DType::U64 => {
            for (c, r) in curr.chunks_exact(8).zip(reference.chunks_exact(8)) {
                let cw = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let rw = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let d = cw.wrapping_sub(rw) as i64;
                out.extend_from_slice(&zz64(d).to_le_bytes());
            }
        }
        DType::Bool => {
            for (&c, &r) in curr.iter().zip(reference.iter()) {
                out.push(c ^ r);
            }
        }
    }
    Ok(out)
}

/// Reconstructs raw little-endian bytes from ZigZag modular delta + reference (`CM-03`, `CM-04`).
pub fn delta_decode_bytes(dtype: DType, delta: &[u8], reference: &[u8]) -> Result<Vec<u8>> {
    if delta.len() != reference.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "delta decode length mismatch: delta={} vs ref={}",
            delta.len(),
            reference.len()
        )));
    }
    let elem_size = dtype.byte_size();
    if !delta.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "byte length {} not aligned to dtype size {}",
            delta.len(),
            elem_size
        )));
    }

    let mut out = Vec::with_capacity(delta.len());
    match dtype {
        DType::F32 => {
            for (d, r) in delta.chunks_exact(4).zip(reference.chunks_exact(4)) {
                let z = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                let rw = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let s = inv_zz32(z) as u32;
                let cw = inv_ord32(ord32(rw).wrapping_add(s));
                out.extend_from_slice(&cw.to_le_bytes());
            }
        }
        DType::BF16 | DType::F16 => {
            for (d, r) in delta.chunks_exact(2).zip(reference.chunks_exact(2)) {
                let z = u16::from_le_bytes([d[0], d[1]]);
                let rw = u16::from_le_bytes([r[0], r[1]]);
                let s = inv_zz16(z) as u16;
                let cw = inv_ord16(ord16(rw).wrapping_add(s));
                out.extend_from_slice(&cw.to_le_bytes());
            }
        }
        DType::F64 => {
            for (d, r) in delta.chunks_exact(8).zip(reference.chunks_exact(8)) {
                let z = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
                let rw = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let s = inv_zz64(z) as u64;
                let cw = inv_ord64(ord64(rw).wrapping_add(s));
                out.extend_from_slice(&cw.to_le_bytes());
            }
        }
        DType::I8 | DType::U8 => {
            for (&z, &r) in delta.iter().zip(reference.iter()) {
                let s = inv_zz8(z) as u8;
                out.push(r.wrapping_add(s));
            }
        }
        DType::I16 | DType::U16 => {
            for (d, r) in delta.chunks_exact(2).zip(reference.chunks_exact(2)) {
                let z = u16::from_le_bytes([d[0], d[1]]);
                let rw = u16::from_le_bytes([r[0], r[1]]);
                let s = inv_zz16(z) as u16;
                out.extend_from_slice(&rw.wrapping_add(s).to_le_bytes());
            }
        }
        DType::I32 | DType::U32 => {
            for (d, r) in delta.chunks_exact(4).zip(reference.chunks_exact(4)) {
                let z = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                let rw = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let s = inv_zz32(z) as u32;
                out.extend_from_slice(&rw.wrapping_add(s).to_le_bytes());
            }
        }
        DType::I64 | DType::U64 => {
            for (d, r) in delta.chunks_exact(8).zip(reference.chunks_exact(8)) {
                let z = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
                let rw = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let s = inv_zz64(z) as u64;
                out.extend_from_slice(&rw.wrapping_add(s).to_le_bytes());
            }
        }
        DType::Bool => {
            for (&d, &r) in delta.iter().zip(reference.iter()) {
                out.push(d ^ r);
            }
        }
    }
    Ok(out)
}

/// Losslessly widens raw IEEE-754 `bf16` bits into `f32`.
#[inline]
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Losslessly widens raw IEEE-754 `fp16` bits into `f32`, preserving `±0.0`, subnormals, `±inf`, and `NaN` payloads.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 113u32; // 127 - 14
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }

    if exp == 0x1F {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        };
    }

    let f32_exp = ((exp as u32) + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Decodes little-endian `F32`, `BF16`, or `F16` tensor bytes into `Vec<f32>` without normalizing special values.
pub fn raw_floats_to_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>> {
    let elem_size = dtype.byte_size();
    if !raw.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "float buffer len {} not divisible by {:?} size {}",
            raw.len(),
            dtype,
            elem_size
        )));
    }
    let n_elems = raw.len() / elem_size;
    let mut out = Vec::with_capacity(n_elems);
    match dtype {
        DType::F32 => {
            for c in raw.chunks_exact(4) {
                out.push(f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
        }
        DType::BF16 => {
            for c in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        DType::F16 => {
            for c in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        _ => {
            return Err(ChronosError::CorruptBlock(format!(
                "unsupported float dtype {dtype:?} for f32 conversion"
            )));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_16bit_ord_and_zigzag() {
        for u in 0u32..=0xFFFF {
            let u = u as u16;
            assert_eq!(inv_ord16(ord16(u)), u, "ord16 failed for 0x{u:04x}");
            let s = u as i16;
            assert_eq!(inv_zz16(zz16(s)), s, "zz16 failed for {s}");
        }
    }

    #[test]
    fn ord32_special_values_and_ordering() {
        let specials = [
            0x0000_0000u32, // +0.0
            0x8000_0000u32, // -0.0
            0x0000_0001u32, // +min subnormal
            0x8000_0001u32, // -min subnormal
            0x7f7f_ffffu32, // +FLT_MAX
            0xff7f_ffffu32, // -FLT_MAX
            0x7f80_0000u32, // +inf
            0xff80_0000u32, // -inf
            0x7fc0_0001u32, // qNaN
            0xffff_ffffu32, // all-ones NaN
        ];
        for &u in &specials {
            assert_eq!(inv_ord32(ord32(u)), u);
        }
        // Negative finite < +0.0 < positive finite
        let neg = (-1.5f32).to_bits();
        let neg_zero = (-0.0f32).to_bits();
        let pos_zero = 0.0f32.to_bits();
        let pos = 1.5f32.to_bits();
        assert!(ord32(neg) < ord32(neg_zero));
        assert!(ord32(neg_zero) < ord32(pos_zero));
        assert!(ord32(pos_zero) < ord32(pos));
    }

    #[test]
    fn delta_wrap_around_extremes() {
        let ref_bytes = [
            (-0.0f32).to_bits().to_le_bytes(),
            0xff7f_ffffu32.to_le_bytes(),
        ]
        .concat();
        let curr_bytes = [
            0x7f7f_ffffu32.to_le_bytes(),
            0xffff_ffffu32.to_le_bytes(),
        ]
        .concat();
        let delta = delta_encode_bytes(DType::F32, &curr_bytes, &ref_bytes).unwrap();
        let decoded = delta_decode_bytes(DType::F32, &delta, &ref_bytes).unwrap();
        assert_eq!(decoded, curr_bytes);
    }

    #[test]
    fn integer_delta_roundtrip() {
        let r: Vec<u8> = [0i64, i64::MIN, i64::MAX, -42]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let c: Vec<u8> = [i64::MAX, 123, i64::MIN, 99]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let d = delta_encode_bytes(DType::I64, &c, &r).unwrap();
        let out = delta_decode_bytes(DType::I64, &d, &r).unwrap();
        assert_eq!(out, c);
    }

    #[test]
    fn f16_and_bf16_lossless_widen_to_f32() {
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(bf16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(bf16_to_f32(0x3f80), 1.0f32);
        assert_eq!(bf16_to_f32(0x7f80), f32::INFINITY);
        assert_eq!(bf16_to_f32(0xff80), f32::NEG_INFINITY);
        assert!(bf16_to_f32(0x7fc1).is_nan());

        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0f32 * 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x3c00), 1.0f32);
        assert_eq!(f16_to_f32(0xc200), -3.0f32);
        assert_eq!(f16_to_f32(0x7bff), 65504.0f32);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e01).is_nan());
        assert!(f16_to_f32(0xfe01).is_nan());
        assert_eq!(f16_to_f32(0xfe01).to_bits() >> 31, 1);

        let raw_f16: Vec<u8> = [0x3c00u16, 0xc200u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(raw_floats_to_f32(&raw_f16, DType::F16).unwrap(), vec![1.0, -3.0]);
        assert!(raw_floats_to_f32(&[0u8; 4], DType::I32).is_err());
    }
}
