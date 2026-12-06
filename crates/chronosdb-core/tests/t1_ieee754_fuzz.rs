//! Acceptance Test T1: IEEE-754 Fuzzing (`spec.md` §4 / `codec-math` `CM-09`).
//!
//! Verifies 100% bit-for-bit (`memcmp == 0`) reconstruction across `fp32`, `bf16`, and `fp16`
//! containing `±0.0`, subnormals, `±inf`, multiple `NaN` payloads (`0x7fc00001`, `0xffffffff`, etc.),
//! extreme finite values, constant tensors, and PRNG bit patterns across `NONE`, `SUB_PREV`, and `DERIVED_RNE`.

use chronosdb_core::math::raw_floats_to_f32;
use chronosdb_core::{
    decode_block, decode_view_unit, encode_block, encode_view_unit, Codec, DType, DerivedRule,
    EncodeConfig, PredMode, TensorClass, TransformMode, ViewConfig, DEFAULT_CHUNK_ELEMS,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }
}

const F32_ADVERSARIAL: &[u32] = &[
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // smallest +subnormal
    0x007f_ffff, // largest +subnormal
    0x8000_0001, // smallest -subnormal
    0x807f_ffff, // largest -subnormal
    0x0080_0000, // smallest +normal
    0x8080_0000, // smallest -normal
    0x7f7f_ffff, // +FLT_MAX
    0xff7f_ffff, // -FLT_MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // canonical qNaN
    0x7fc0_0001, // qNaN with payload
    0x7f80_0001, // sNaN with payload
    0xffc0_1234, // negative qNaN with payload
    0xffff_ffff, // all-ones NaN
    0x3f80_0000, // 1.0
    0xbf80_0000, // -1.0
];

const F16_OR_BF16_ADVERSARIAL: &[u16] = &[
    0x0000, // +0.0
    0x8000, // -0.0
    0x0001, // +min subnormal
    0x007f, // +subnormal
    0x03ff, // +max fp16 subnormal
    0x8001, // -min subnormal
    0x83ff, // -max fp16 subnormal
    0x0400, // +min fp16 normal
    0x0080, // +min bf16 normal
    0x7bff, // +fp16 max
    0x7f7f, // +bf16 max
    0xff7f, // -bf16 max
    0xfbff, // -fp16 max
    0x7c00, // +fp16 inf
    0xfc00, // -fp16 inf
    0x7f80, // +bf16 inf
    0xff80, // -bf16 inf
    0x7e01, // fp16 NaN payload
    0x7fc1, // bf16 qNaN payload
    0x7f81, // bf16 sNaN payload
    0xffff, // all-ones NaN
    0x3f80, // bf16 1.0 / fp16 value
    0x3c00, // fp16 1.0
];

fn gen_adversarial_f32(n_elems: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(n_elems * 4);
    for i in 0..n_elems {
        let bits = if let Some(&adv) = F32_ADVERSARIAL.get(i) {
            adv
        } else if i % 11 == 0 {
            F32_ADVERSARIAL[(rng.next_u32() as usize) % F32_ADVERSARIAL.len()]
        } else {
            rng.next_u32()
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn gen_adversarial_16(n_elems: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(n_elems * 2);
    for i in 0..n_elems {
        let bits = if let Some(&adv) = F16_OR_BF16_ADVERSARIAL.get(i) {
            adv
        } else if i % 11 == 0 {
            F16_OR_BF16_ADVERSARIAL[(rng.next_u32() as usize) % F16_OR_BF16_ADVERSARIAL.len()]
        } else {
            rng.next_u16()
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn gen_constant_bytes(elem_bytes: &[u8], n_elems: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(elem_bytes.len() * n_elems);
    for _ in 0..n_elems {
        out.extend_from_slice(elem_bytes);
    }
    out
}

#[test]
fn t1_ieee754_fuzzing_none_and_sub_prev() {
    // Sizes cover single element, sub-chunk, exact chunk boundary, chunk+1, and multi-chunk.
    let sizes = [1usize, 7, 65_535, 65_536, 65_537, 131_072];

    for &dtype in &[DType::F32, DType::BF16, DType::F16] {
        for &n_elems in &sizes {
            let (curr, prev, const_buf) = match dtype {
                DType::F32 => (
                    gen_adversarial_f32(n_elems, 0x1111_2222_3333_4444 + n_elems as u64),
                    gen_adversarial_f32(n_elems, 0xaaaa_bbbb_cccc_dddd + n_elems as u64),
                    gen_constant_bytes(&0x7fc0_0001u32.to_le_bytes(), n_elems),
                ),
                DType::BF16 | DType::F16 => (
                    gen_adversarial_16(n_elems, 0x5555_6666_7777_8888 + n_elems as u64),
                    gen_adversarial_16(n_elems, 0x9999_0000_1111_2222 + n_elems as u64),
                    gen_constant_bytes(&0xffffu16.to_le_bytes(), n_elems),
                ),
                _ => unreachable!(),
            };

            for &(pred_mode, ref_opt) in &[
                (PredMode::None, None),
                (PredMode::SubPrev, Some(prev.as_slice())),
                (PredMode::SubKeyframe, Some(prev.as_slice())),
            ] {
                for &transform_mode in &[
                    TransformMode::Identity,
                    TransformMode::BytePlanes,
                    TransformMode::Rotl1BytePlanes,
                ] {
                    let cfg = EncodeConfig {
                        tensor_id: 0,
                        step_id: 1,
                        ref_step_id: 0,
                        block_version: 1,
                        tensor_class: TensorClass::Master,
                        dtype,
                        pred_mode,
                        transform_mode,
                        derived_rule: DerivedRule::None,
                        codec: Codec::Zstd,
                        chain_depth: u8::from(pred_mode != PredMode::None),
                        zstd_level: 3,
                        chunk_elems: DEFAULT_CHUNK_ELEMS,
                    };

                    // Adversarial pattern roundtrip
                    let encoded = encode_block(&curr, ref_opt, &cfg, None).unwrap();
                    let (_hdr, decoded) = decode_block(&encoded, ref_opt, None).unwrap();
                    assert_eq!(
                        decoded, curr,
                        "bit mismatch for dtype={dtype:?}, n={n_elems}, pred={pred_mode:?}, xform={transform_mode:?}"
                    );

                    // Constant NaN-payload tensor roundtrip
                    let enc_const = encode_block(&const_buf, ref_opt, &cfg, None).unwrap();
                    let (_hdr_c, dec_const) = decode_block(&enc_const, ref_opt, None).unwrap();
                    assert_eq!(dec_const, const_buf);
                }
            }
        }
    }
}

#[test]
fn t1_ieee754_fuzzing_derived_rne() {
    let n_elems = 70_000usize;
    let master = gen_adversarial_f32(n_elems, 0xfeed_face_cafe_beef);

    for &(dtype, rule) in &[
        (DType::BF16, DerivedRule::RneBf16),
        (DType::F16, DerivedRule::RneFp16),
    ] {
        let derived = gen_adversarial_16(n_elems, 0x1234_abcd_ef56_7890);
        let cfg = EncodeConfig {
            tensor_id: 3,
            step_id: 5,
            ref_step_id: 5,
            block_version: 1,
            tensor_class: TensorClass::Derived,
            dtype,
            pred_mode: PredMode::None,
            transform_mode: TransformMode::DerivedExceptions,
            derived_rule: rule,
            codec: Codec::None,
            chain_depth: 0,
            zstd_level: 0,
            chunk_elems: 0,
        };
        let encoded = encode_block(&derived, Some(&master), &cfg, None).unwrap();
        let (_hdr, decoded) = decode_block(&encoded, Some(&master), None).unwrap();
        assert_eq!(decoded, derived, "DERIVED_RNE mismatch for {dtype:?}");
    }
}

fn ulp_f32(v: f32) -> f64 {
    if !v.is_finite() {
        return f64::INFINITY;
    }
    let next = f32::from_bits(v.abs().to_bits() + 1);
    (next as f64) - (v.abs() as f64)
}

#[test]
fn t1_view_ieee754_fuzz_and_error_bound() {
    let cfg = ViewConfig {
        block_elems: 1024,
        dtype_mask: chronosdb_core::VIEW_DTYPE_MASK_ALL,
        ..Default::default()
    };
    let n_elems = 2_500usize;

    for &dtype in &[DType::F32, DType::BF16, DType::F16] {
        // 1) Adversarial non-finite/subnormal/NaN-payload buffer -> Raw blocks preserve exact finite/non-finite patterns
        let adv = match dtype {
            DType::F32 => gen_adversarial_f32(n_elems, 0xabcd_0001),
            DType::BF16 | DType::F16 => gen_adversarial_16(n_elems, 0xabcd_0002),
            _ => unreachable!(),
        };
        let adv_f32 = raw_floats_to_f32(&adv, dtype).unwrap();
        let (unit0, wh0) =
            encode_view_unit(0, 0, None, &adv, dtype, None, &cfg).unwrap();
        let (_h0, dec0) = decode_view_unit(&unit0, None).unwrap();
        assert_eq!(dec0.len(), n_elems);
        for (a, b) in wh0.iter().zip(dec0.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Raw fallback preserves exact NaNs, ±inf, and -0.0 in the adversarial block
        let adv_len = match dtype {
            DType::F32 => F32_ADVERSARIAL.len(),
            _ => F16_OR_BF16_ADVERSARIAL.len(),
        };
        for i in 0..adv_len {
            assert_eq!(dec0[i].to_bits(), adv_f32[i].to_bits());
        }

        // 2) Normal finite multi-step trajectory -> guaranteed bound |w - w_hat| <= q/2 + ulp(w_hat)
        let mut vals: Vec<f32> = (0..n_elems)
            .map(|i| 0.1 * ((i as f32 * 0.037).cos()))
            .collect();
        let mut prev_wh: Option<Vec<f32>> = None;
        for step in 0u64..8 {
            for (i, v) in vals.iter_mut().enumerate() {
                *v += (((step * 19 + i as u64) % 13) as f32 - 6.0) * 1e-4;
            }
            let raw: Vec<u8> = match dtype {
                DType::F32 => vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
                DType::BF16 => vals
                    .iter()
                    .flat_map(|v| chronosdb_core::derived::rne_f32_to_bf16(v.to_bits()).to_le_bytes())
                    .collect(),
                DType::F16 => vals
                    .iter()
                    .flat_map(|v| chronosdb_core::derived::rne_f32_to_fp16(v.to_bits()).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            let w_true = raw_floats_to_f32(&raw, dtype).unwrap();
            let is_kf = step == 0 || step == 4;
            let (unit, enc_wh) = encode_view_unit(
                1,
                step,
                if is_kf { None } else { Some(step - 1) },
                &raw,
                dtype,
                if is_kf { None } else { prev_wh.as_deref() },
                &cfg,
            )
            .unwrap();
            let (hdr, dec_wh) =
                decode_view_unit(&unit, if is_kf { None } else { prev_wh.as_deref() }).unwrap();
            assert_eq!(enc_wh.len(), dec_wh.len());
            for ((a, b), &wt) in enc_wh.iter().zip(dec_wh.iter()).zip(w_true.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
                let err = (wt as f64 - *b as f64).abs();
                let bound = (hdr.q as f64) * 0.5 + ulp_f32(*b);
                assert!(err <= bound + 1e-12, "bound violated: {err} > {bound}");
            }
            prev_wh = Some(dec_wh);
        }
    }
}
