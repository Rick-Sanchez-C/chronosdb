//! Byte-plane transforms (`BYTEPLANES` and `ROTL1_BYTEPLANES`, `CM-05`).

use crate::error::{ChronosError, Result};
use crate::math::{
    delta_decode_bytes, delta_encode_bytes, inv_ord16, inv_ord32, inv_ord64, inv_zz16, inv_zz32,
    inv_zz64, inv_zz8, ord16, ord32, ord64, zz16, zz32, zz64, zz8,
};
use crate::types::{DType, TransformMode};

/// Splits a raw little-endian chunk into byte planes `P_{K-1} .. P_0` (`CM-05`).
pub fn split_planes(raw_chunk: &[u8], dtype: DType, mode: TransformMode) -> Result<Vec<Vec<u8>>> {
    let elem_size = dtype.byte_size();
    if !raw_chunk.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "chunk byte length {} not divisible by dtype size {}",
            raw_chunk.len(),
            elem_size
        )));
    }

    match mode {
        TransformMode::Identity => Ok(vec![raw_chunk.to_vec()]),
        TransformMode::BytePlanes | TransformMode::Rotl1BytePlanes => {
            let rotl = mode == TransformMode::Rotl1BytePlanes;
            let n_elems = raw_chunk.len() / elem_size;
            let mut planes: Vec<Vec<u8>> = (0..elem_size)
                .map(|_| Vec::with_capacity(n_elems))
                .collect();

            match elem_size {
                1 => {
                    for &b in raw_chunk {
                        let w = if rotl { b.rotate_left(1) } else { b };
                        planes[0].push(w);
                    }
                }
                2 => {
                    for c in raw_chunk.chunks_exact(2) {
                        let mut w = u16::from_le_bytes([c[0], c[1]]);
                        if rotl {
                            w = w.rotate_left(1);
                        }
                        planes[0].push((w >> 8) as u8);
                        planes[1].push(w as u8);
                    }
                }
                4 => {
                    for c in raw_chunk.chunks_exact(4) {
                        let mut w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if rotl {
                            w = w.rotate_left(1);
                        }
                        planes[0].push((w >> 24) as u8);
                        planes[1].push((w >> 16) as u8);
                        planes[2].push((w >> 8) as u8);
                        planes[3].push(w as u8);
                    }
                }
                8 => {
                    for c in raw_chunk.chunks_exact(8) {
                        let mut w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                        if rotl {
                            w = w.rotate_left(1);
                        }
                        for (p, plane) in planes.iter_mut().enumerate() {
                            let shift = 8 * (7 - p);
                            plane.push((w >> shift) as u8);
                        }
                    }
                }
                _ => {
                    return Err(ChronosError::CorruptBlock(format!(
                        "unsupported element byte size {elem_size}"
                    )))
                }
            }
            Ok(planes)
        }
        TransformMode::DerivedExceptions => Err(ChronosError::CorruptBlock(
            "DerivedExceptions cannot be split into byte planes".to_string(),
        )),
    }
}

/// Recombines byte planes `P_{K-1} .. P_0` back into raw little-endian bytes (`CM-05`).
pub fn merge_planes(
    planes: &[&[u8]],
    n_elems: usize,
    dtype: DType,
    mode: TransformMode,
) -> Result<Vec<u8>> {
    let elem_size = dtype.byte_size();
    let expected_bytes = n_elems.checked_mul(elem_size).ok_or_else(|| {
        ChronosError::CorruptBlock("n_elems * elem_size overflow".to_string())
    })?;

    match mode {
        TransformMode::Identity => {
            if planes.len() != 1 || planes[0].len() != expected_bytes {
                return Err(ChronosError::CorruptBlock(
                    "invalid plane count or length for Identity transform".to_string(),
                ));
            }
            Ok(planes[0].to_vec())
        }
        TransformMode::BytePlanes | TransformMode::Rotl1BytePlanes => {
            let rotl = mode == TransformMode::Rotl1BytePlanes;
            if planes.len() != elem_size || planes.iter().any(|p| p.len() != n_elems) {
                return Err(ChronosError::CorruptBlock(format!(
                    "plane mismatch: expected {} planes of len {}",
                    elem_size, n_elems
                )));
            }

            let mut out = Vec::with_capacity(expected_bytes);
            match elem_size {
                1 => {
                    for &b in planes[0] {
                        let w = if rotl { b.rotate_right(1) } else { b };
                        out.push(w);
                    }
                }
                2 => {
                    let (p1, p0) = (planes[0], planes[1]);
                    for i in 0..n_elems {
                        let mut w = ((p1[i] as u16) << 8) | (p0[i] as u16);
                        if rotl {
                            w = w.rotate_right(1);
                        }
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                4 => {
                    let (p3, p2, p1, p0) = (planes[0], planes[1], planes[2], planes[3]);
                    for i in 0..n_elems {
                        let mut w = ((p3[i] as u32) << 24)
                            | ((p2[i] as u32) << 16)
                            | ((p1[i] as u32) << 8)
                            | (p0[i] as u32);
                        if rotl {
                            w = w.rotate_right(1);
                        }
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                8 => {
                    for i in 0..n_elems {
                        let mut w = 0u64;
                        for (p, plane) in planes.iter().enumerate() {
                            let shift = 8 * (7 - p);
                            w |= (plane[i] as u64) << shift;
                        }
                        if rotl {
                            w = w.rotate_right(1);
                        }
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                _ => {
                    return Err(ChronosError::CorruptBlock(format!(
                        "unsupported element byte size {elem_size}"
                    )))
                }
            }
            Ok(out)
        }
        TransformMode::DerivedExceptions => Err(ChronosError::CorruptBlock(
            "DerivedExceptions cannot be merged as byte planes".to_string(),
        )),
    }
}

/// Fused single-pass delta encode (`ord`/`sub`/`zz`) + byte-plane split, avoiding intermediate chunk buffers.
pub fn delta_split_planes(
    curr: &[u8],
    reference: Option<&[u8]>,
    dtype: DType,
    mode: TransformMode,
) -> Result<Vec<Vec<u8>>> {
    let Some(r) = reference else {
        return split_planes(curr, dtype, mode);
    };
    if curr.len() != r.len() {
        return Err(ChronosError::CorruptBlock(format!(
            "delta encode length mismatch: curr={} vs ref={}",
            curr.len(),
            r.len()
        )));
    }
    let elem_size = dtype.byte_size();
    if !curr.len().is_multiple_of(elem_size) {
        return Err(ChronosError::CorruptBlock(format!(
            "chunk byte length {} not divisible by dtype size {elem_size}",
            curr.len()
        )));
    }

    match mode {
        TransformMode::Identity => Ok(vec![delta_encode_bytes(dtype, curr, r)?]),
        TransformMode::BytePlanes | TransformMode::Rotl1BytePlanes => {
            let rotl = mode == TransformMode::Rotl1BytePlanes;
            let n_elems = curr.len() / elem_size;
            let mut planes: Vec<Vec<u8>> = (0..elem_size)
                .map(|_| Vec::with_capacity(n_elems))
                .collect();

            match dtype {
                DType::F32 => {
                    let (p3, rest) = planes.split_at_mut(1);
                    let (p2, rest) = rest.split_at_mut(1);
                    let (p1, p0) = rest.split_at_mut(1);
                    for (c, rf) in curr.chunks_exact(4).zip(r.chunks_exact(4)) {
                        let cw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let rw = u32::from_le_bytes([rf[0], rf[1], rf[2], rf[3]]);
                        let mut z = zz32(ord32(cw).wrapping_sub(ord32(rw)) as i32);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        p3[0].push((z >> 24) as u8);
                        p2[0].push((z >> 16) as u8);
                        p1[0].push((z >> 8) as u8);
                        p0[0].push(z as u8);
                    }
                }
                DType::I32 | DType::U32 => {
                    let (p3, rest) = planes.split_at_mut(1);
                    let (p2, rest) = rest.split_at_mut(1);
                    let (p1, p0) = rest.split_at_mut(1);
                    for (c, rf) in curr.chunks_exact(4).zip(r.chunks_exact(4)) {
                        let cw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let rw = u32::from_le_bytes([rf[0], rf[1], rf[2], rf[3]]);
                        let mut z = zz32(cw.wrapping_sub(rw) as i32);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        p3[0].push((z >> 24) as u8);
                        p2[0].push((z >> 16) as u8);
                        p1[0].push((z >> 8) as u8);
                        p0[0].push(z as u8);
                    }
                }
                DType::BF16 | DType::F16 => {
                    let (p1, p0) = planes.split_at_mut(1);
                    for (c, rf) in curr.chunks_exact(2).zip(r.chunks_exact(2)) {
                        let cw = u16::from_le_bytes([c[0], c[1]]);
                        let rw = u16::from_le_bytes([rf[0], rf[1]]);
                        let mut z = zz16(ord16(cw).wrapping_sub(ord16(rw)) as i16);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        p1[0].push((z >> 8) as u8);
                        p0[0].push(z as u8);
                    }
                }
                DType::I16 | DType::U16 => {
                    let (p1, p0) = planes.split_at_mut(1);
                    for (c, rf) in curr.chunks_exact(2).zip(r.chunks_exact(2)) {
                        let cw = u16::from_le_bytes([c[0], c[1]]);
                        let rw = u16::from_le_bytes([rf[0], rf[1]]);
                        let mut z = zz16(cw.wrapping_sub(rw) as i16);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        p1[0].push((z >> 8) as u8);
                        p0[0].push(z as u8);
                    }
                }
                DType::F64 => {
                    for (c, rf) in curr.chunks_exact(8).zip(r.chunks_exact(8)) {
                        let cw = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                        let rw = u64::from_le_bytes([rf[0], rf[1], rf[2], rf[3], rf[4], rf[5], rf[6], rf[7]]);
                        let mut z = zz64(ord64(cw).wrapping_sub(ord64(rw)) as i64);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        for (p, plane) in planes.iter_mut().enumerate() {
                            plane.push((z >> (8 * (7 - p))) as u8);
                        }
                    }
                }
                DType::I64 | DType::U64 => {
                    for (c, rf) in curr.chunks_exact(8).zip(r.chunks_exact(8)) {
                        let cw = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                        let rw = u64::from_le_bytes([rf[0], rf[1], rf[2], rf[3], rf[4], rf[5], rf[6], rf[7]]);
                        let mut z = zz64(cw.wrapping_sub(rw) as i64);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        for (p, plane) in planes.iter_mut().enumerate() {
                            plane.push((z >> (8 * (7 - p))) as u8);
                        }
                    }
                }
                DType::I8 | DType::U8 => {
                    for (&c, &rf) in curr.iter().zip(r.iter()) {
                        let mut z = zz8(c.wrapping_sub(rf) as i8);
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        planes[0].push(z);
                    }
                }
                DType::Bool => {
                    for (&c, &rf) in curr.iter().zip(r.iter()) {
                        let mut z = c ^ rf;
                        if rotl {
                            z = z.rotate_left(1);
                        }
                        planes[0].push(z);
                    }
                }
            }
            Ok(planes)
        }
        TransformMode::DerivedExceptions => Err(ChronosError::CorruptBlock(
            "DerivedExceptions cannot be split into byte planes".to_string(),
        )),
    }
}

#[derive(Clone, Copy)]
enum DeltaTarget<'a> {
    OutOfPlace(Option<&'a [u8]>),
    InPlace,
}

#[inline]
fn apply_delta_chunks<const N: usize>(
    out_slice: &mut [u8],
    reference: Option<&[u8]>,
    step_fn: impl Fn(usize, [u8; N]) -> [u8; N],
) {
    match reference {
        Some(r) => {
            for (i, (dst, rf)) in out_slice.chunks_exact_mut(N).zip(r.chunks_exact(N)).enumerate()
            {
                let mut arr = [0u8; N];
                arr.copy_from_slice(rf);
                dst.copy_from_slice(&step_fn(i, arr));
            }
        }
        None => {
            for (i, dst) in out_slice.chunks_exact_mut(N).enumerate() {
                let mut arr = [0u8; N];
                arr.copy_from_slice(dst);
                dst.copy_from_slice(&step_fn(i, arr));
            }
        }
    }
}

fn merge_planes_delta_core(
    planes: &[&[u8]],
    n_elems: usize,
    dtype: DType,
    mode: TransformMode,
    target: DeltaTarget<'_>,
    out_slice: &mut [u8],
) -> Result<()> {
    let elem_size = dtype.byte_size();
    let expected_bytes = n_elems.checked_mul(elem_size).ok_or_else(|| {
        ChronosError::CorruptBlock("n_elems * elem_size overflow".to_string())
    })?;
    if out_slice.len() != expected_bytes {
        return Err(ChronosError::CorruptBlock(format!(
            "out_slice len {} != expected {expected_bytes}",
            out_slice.len()
        )));
    }
    let delta_ref = match target {
        DeltaTarget::OutOfPlace(None) => None,
        DeltaTarget::OutOfPlace(Some(r)) => {
            if r.len() != expected_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "delta decode reference len {} != expected {expected_bytes}",
                    r.len()
                )));
            }
            Some(Some(r))
        }
        DeltaTarget::InPlace => Some(None),
    };

    match mode {
        TransformMode::Identity => {
            if planes.len() != 1 || planes[0].len() != expected_bytes {
                return Err(ChronosError::CorruptBlock(
                    "invalid plane count or length for Identity transform".to_string(),
                ));
            }
            match delta_ref {
                None => out_slice.copy_from_slice(planes[0]),
                Some(Some(r)) => {
                    let decoded = delta_decode_bytes(dtype, planes[0], r)?;
                    out_slice.copy_from_slice(&decoded);
                }
                Some(None) => {
                    let decoded = delta_decode_bytes(dtype, planes[0], out_slice)?;
                    out_slice.copy_from_slice(&decoded);
                }
            }
            Ok(())
        }
        TransformMode::BytePlanes | TransformMode::Rotl1BytePlanes => {
            let rotl = mode == TransformMode::Rotl1BytePlanes;
            if planes.len() != elem_size || planes.iter().any(|p| p.len() != n_elems) {
                return Err(ChronosError::CorruptBlock(format!(
                    "plane mismatch: expected {} planes of len {}",
                    elem_size, n_elems
                )));
            }
            let Some(ref_opt) = delta_ref else {
                match elem_size {
                    1 => {
                        for (dst, &b) in out_slice.iter_mut().zip(planes[0].iter()) {
                            *dst = if rotl { b.rotate_right(1) } else { b };
                        }
                    }
                    2 => {
                        let (p1, p0) = (planes[0], planes[1]);
                        for (i, dst) in out_slice.chunks_exact_mut(2).enumerate() {
                            let mut w = ((p1[i] as u16) << 8) | (p0[i] as u16);
                            if rotl {
                                w = w.rotate_right(1);
                            }
                            dst.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    4 => {
                        let (p3, p2, p1, p0) = (planes[0], planes[1], planes[2], planes[3]);
                        for (i, dst) in out_slice.chunks_exact_mut(4).enumerate() {
                            let mut w = ((p3[i] as u32) << 24)
                                | ((p2[i] as u32) << 16)
                                | ((p1[i] as u32) << 8)
                                | (p0[i] as u32);
                            if rotl {
                                w = w.rotate_right(1);
                            }
                            dst.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    8 => {
                        for (i, dst) in out_slice.chunks_exact_mut(8).enumerate() {
                            let mut w = 0u64;
                            for (p, plane) in planes.iter().enumerate() {
                                w |= (plane[i] as u64) << (8 * (7 - p));
                            }
                            if rotl {
                                w = w.rotate_right(1);
                            }
                            dst.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    _ => {
                        return Err(ChronosError::CorruptBlock(format!(
                            "unsupported element byte size {elem_size}"
                        )))
                    }
                }
                return Ok(());
            };

            match dtype {
                DType::F32 | DType::I32 | DType::U32 => {
                    let is_float = dtype == DType::F32;
                    let (p3, p2, p1, p0) = (planes[0], planes[1], planes[2], planes[3]);
                    apply_delta_chunks::<4>(out_slice, ref_opt, |i, rf| {
                        let mut z = ((p3[i] as u32) << 24)
                            | ((p2[i] as u32) << 16)
                            | ((p1[i] as u32) << 8)
                            | (p0[i] as u32);
                        if rotl {
                            z = z.rotate_right(1);
                        }
                        let rw = u32::from_le_bytes(rf);
                        let s = inv_zz32(z) as u32;
                        let cw = if is_float {
                            inv_ord32(ord32(rw).wrapping_add(s))
                        } else {
                            rw.wrapping_add(s)
                        };
                        cw.to_le_bytes()
                    });
                }
                DType::BF16 | DType::F16 | DType::I16 | DType::U16 => {
                    let is_float = matches!(dtype, DType::BF16 | DType::F16);
                    let (p1, p0) = (planes[0], planes[1]);
                    apply_delta_chunks::<2>(out_slice, ref_opt, |i, rf| {
                        let mut z = ((p1[i] as u16) << 8) | (p0[i] as u16);
                        if rotl {
                            z = z.rotate_right(1);
                        }
                        let rw = u16::from_le_bytes(rf);
                        let s = inv_zz16(z) as u16;
                        let cw = if is_float {
                            inv_ord16(ord16(rw).wrapping_add(s))
                        } else {
                            rw.wrapping_add(s)
                        };
                        cw.to_le_bytes()
                    });
                }
                DType::F64 | DType::I64 | DType::U64 => {
                    let is_float = dtype == DType::F64;
                    apply_delta_chunks::<8>(out_slice, ref_opt, |i, rf| {
                        let mut z = 0u64;
                        for (p, plane) in planes.iter().enumerate() {
                            z |= (plane[i] as u64) << (8 * (7 - p));
                        }
                        if rotl {
                            z = z.rotate_right(1);
                        }
                        let rw = u64::from_le_bytes(rf);
                        let s = inv_zz64(z) as u64;
                        let cw = if is_float {
                            inv_ord64(ord64(rw).wrapping_add(s))
                        } else {
                            rw.wrapping_add(s)
                        };
                        cw.to_le_bytes()
                    });
                }
                DType::I8 | DType::U8 => {
                    let p0 = planes[0];
                    apply_delta_chunks::<1>(out_slice, ref_opt, |i, rf| {
                        let z = if rotl { p0[i].rotate_right(1) } else { p0[i] };
                        let s = inv_zz8(z) as u8;
                        [rf[0].wrapping_add(s)]
                    });
                }
                DType::Bool => {
                    let p0 = planes[0];
                    apply_delta_chunks::<1>(out_slice, ref_opt, |i, rf| {
                        let z = if rotl { p0[i].rotate_right(1) } else { p0[i] };
                        [z ^ rf[0]]
                    });
                }
            }
            Ok(())
        }
        TransformMode::DerivedExceptions => Err(ChronosError::CorruptBlock(
            "DerivedExceptions cannot be merged as byte planes".to_string(),
        )),
    }
}

/// Fused single-pass plane merge + optional delta decode directly into `out_slice`, avoiding extra chunk allocations.
pub fn merge_planes_and_delta_decode_into(
    planes: &[&[u8]],
    n_elems: usize,
    dtype: DType,
    mode: TransformMode,
    reference: Option<&[u8]>,
    out_slice: &mut [u8],
) -> Result<()> {
    merge_planes_delta_core(
        planes,
        n_elems,
        dtype,
        mode,
        DeltaTarget::OutOfPlace(reference),
        out_slice,
    )
}

/// In-place fused plane merge + delta decode where `inout_slice` starts containing the reference tensor bytes.
pub fn merge_planes_and_delta_decode_in_place(
    planes: &[&[u8]],
    n_elems: usize,
    dtype: DType,
    mode: TransformMode,
    inout_slice: &mut [u8],
) -> Result<()> {
    merge_planes_delta_core(planes, n_elems, dtype, mode, DeltaTarget::InPlace, inout_slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotl1_aligns_f32_exponent_into_p3() {
        // 1.0f32 = 0x3f80_0000 (sign=0, exp=0x7f, mant=0) -> rotl1 = 0x7f00_0000 -> P3 = 0x7f
        // -1.0f32 = 0xbf80_0000 (sign=1, exp=0x7f, mant=0) -> rotl1 = 0x7f00_0001 -> P3 = 0x7f, P0 bit0 = 1
        let input: Vec<u8> = [1.0f32.to_bits(), (-1.0f32).to_bits()]
            .into_iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let planes = split_planes(&input, DType::F32, TransformMode::Rotl1BytePlanes).unwrap();
        assert_eq!(planes.len(), 4);
        assert_eq!(planes[0], vec![0x7f, 0x7f]);
        assert_eq!(planes[3], vec![0x00, 0x01]);

        let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
        let merged = merge_planes(&refs, 2, DType::F32, TransformMode::Rotl1BytePlanes).unwrap();
        assert_eq!(merged, input);
    }

    #[test]
    fn roundtrip_all_modes_and_widths() {
        for &(dtype, bytes_per_elem) in &[
            (DType::U8, 1usize),
            (DType::BF16, 2),
            (DType::F32, 4),
            (DType::F64, 8),
        ] {
            let n = 17usize;
            let raw: Vec<u8> = (0..(n * bytes_per_elem))
                .map(|i| ((i * 73 + 19) & 0xff) as u8)
                .collect();
            for &mode in &[
                TransformMode::Identity,
                TransformMode::BytePlanes,
                TransformMode::Rotl1BytePlanes,
            ] {
                let planes = split_planes(&raw, dtype, mode).unwrap();
                let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
                let merged = merge_planes(&refs, n, dtype, mode).unwrap();
                assert_eq!(merged, raw);
            }
        }
    }
}
