//! Acceptance Test T5: 116-Step Multi-Segment Integrity, `View` SWA Fidelity, `Summary`, and Section Isolation (`US-04`, `US-07`).

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use chronosdb_core::derived::rne_f32_to_bf16;
use chronosdb_core::math::raw_floats_to_f32;
use chronosdb_core::{
    segment_filename, ChronosError, DType, SegmentReader, SeriesConfig, SeriesStore, SmallRecord,
    StepData, TensorClass, TensorInput, SEC_OPTIMIZER,
};
use xxhash_rust::xxh3::xxh3_64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "chronosdb_t5_v2_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn build_e5_step(step: u64) -> (Vec<TensorInput>, Vec<SmallRecord>) {
    let n = 4096usize;
    let mut master_bytes = Vec::with_capacity(n * 4);
    let mut derived_bytes = Vec::with_capacity(n * 2);
    let mut m_bytes = Vec::with_capacity(n * 4);
    let mut v_bytes = Vec::with_capacity(n * 4);

    for i in 0..n {
        let w_bits: u32 = match i {
            0 => 0x8000_0000, // -0.0
            1 => 0x0000_0001, // smallest subnormal
            2 => 0x7f80_0000, // +inf
            3 => 0xff80_0000, // -inf
            4 => 0x7fc0_1234, // qNaN payload
            5 => 0x7f80_0007, // sNaN payload
            _ => {
                let val = 0.02f32 * (((i as f32) * 0.13).sin()) + (step as f32) * 1e-5;
                val.to_bits()
            }
        };
        master_bytes.extend_from_slice(&w_bits.to_le_bytes());
        let mut bf16_bits = rne_f32_to_bf16(w_bits);
        if i == 5 {
            bf16_bits = 0x7f81;
        } else if i == 17 {
            bf16_bits ^= 0x0001;
        }
        derived_bytes.extend_from_slice(&bf16_bits.to_le_bytes());

        let m_val = 1e-3f32 * (((i as f32) * 0.07).cos()) + (step as f32) * 1e-6;
        let v_val = (1e-6f32 + ((i % 97) as f32) * 1e-7 + (step as f32) * 1e-8).abs();
        m_bytes.extend_from_slice(&m_val.to_bits().to_le_bytes());
        v_bytes.extend_from_slice(&v_val.to_bits().to_le_bytes());
    }

    let buf_bytes: Vec<u8> = (0..1024usize)
        .map(|i| ((i as u64).wrapping_add(step * 3) & 0xFF) as u8)
        .collect();

    let tensors = vec![
        TensorInput {
            name: "transformer.h.3.attn.c_proj.weight".to_string(),
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            shape: vec![64, 64],
            data: master_bytes,
        },
        TensorInput {
            name: "transformer.h.3.attn.c_proj.weight".to_string(),
            tensor_class: TensorClass::Derived,
            dtype: DType::BF16,
            shape: vec![64, 64],
            data: derived_bytes,
        },
        TensorInput {
            name: "transformer.h.3.attn.c_proj.weight".to_string(),
            tensor_class: TensorClass::M,
            dtype: DType::F32,
            shape: vec![64, 64],
            data: m_bytes,
        },
        TensorInput {
            name: "transformer.h.3.attn.c_proj.weight".to_string(),
            tensor_class: TensorClass::V,
            dtype: DType::F32,
            shape: vec![64, 64],
            data: v_bytes,
        },
        TensorInput {
            name: "transformer.h.3.attn.bias_mask".to_string(),
            tensor_class: TensorClass::Buffer,
            dtype: DType::U8,
            shape: vec![1, 1024],
            data: buf_bytes,
        },
    ];
    let smalls = vec![
        SmallRecord {
            step_id: step,
            name: "rng".to_string(),
            data: vec![(step & 0xFF) as u8; 64],
        },
        SmallRecord {
            step_id: step,
            name: "trainer_state".to_string(),
            data: format!("{{\"step\":{step},\"loss\":{:.4}}}", 5.0 - step as f64 * 0.02)
                .into_bytes(),
        },
    ];
    (tensors, smalls)
}

fn canonical_step_hashes(step: &StepData) -> Vec<(String, TensorClass, DType, Vec<u64>, u64)> {
    let mut items: Vec<_> = step
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                t.tensor_class,
                t.dtype,
                t.shape.clone(),
                xxh3_64(&t.data),
            )
        })
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    items
}

#[test]
fn t5_116_step_unified_segments_bit_exact_and_section_isolation() {
    let dir = temp_dir("116steps");
    let n_steps = 116u64;

    let mut cfg = SeriesConfig {
        segment_steps: 16,
        ..Default::default()
    };
    cfg.view.block_elems = 1024;
    cfg.view.view_keyframe = 16;

    let mut expected_hashes = Vec::with_capacity(n_steps as usize);
    let mut expected_smalls = Vec::with_capacity(n_steps as usize);
    let mut swa_exact = vec![0.0_f64; 4096];

    {
        let store = SeriesStore::create(&dir, cfg).unwrap();
        for step in 0..n_steps {
            let (tensors, smalls) = build_e5_step(step);
            let w_f32 = raw_floats_to_f32(&tensors[0].data, DType::F32).unwrap();
            for (acc, &v) in swa_exact.iter_mut().zip(w_f32.iter()) {
                if v.is_finite() {
                    *acc += v as f64;
                }
            }
            expected_hashes.push(canonical_step_hashes(&StepData {
                step_id: step,
                tensors: tensors.clone(),
                small_records: smalls.clone(),
            }));
            let mut sm_sorted = smalls.clone();
            sm_sorted.sort_by(|a, b| a.name.cmp(&b.name));
            expected_smalls.push(sm_sorted);

            store.ingest_step(step, &tensors, &smalls).unwrap();
        }
        // 116 = 7 * 16 + 4 -> 7 segments flushed automatically + 4 steps in WAL!
        assert_eq!(store.segment_ids(), vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(store.wal_step_ids(), vec![112, 113, 114, 115]);
    }

    // Drop and reopen from disk; verify across segments + WAL seamlessly
    let reopened = SeriesStore::open(&dir, None).unwrap();
    assert_eq!(reopened.step_ids().len(), n_steps as usize);
    let vrep = reopened.verify().unwrap();
    assert_eq!(vrep.n_segments, 7);
    assert_eq!(vrep.n_wal_steps, 4);
    assert_eq!(vrep.n_steps, 116);
    assert_eq!(vrep.verified_summaries, 116);
    assert_eq!(vrep.verified_views, 116);
    assert_eq!(vrep.verified_blocks, 116 * 5);
    assert_eq!(vrep.verified_smalls, 116 * 2);

    for step in 0..n_steps {
        let got = reopened.read_step(step).unwrap();
        assert_eq!(
            canonical_step_hashes(&got),
            expected_hashes[step as usize],
            "bit mismatch at step {step}"
        );
        let mut got_sm = got.small_records;
        got_sm.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(got_sm, expected_smalls[step as usize]);
    }

    // Verify View accuracy on SWA across all 116 steps (finite entries)
    let views = reopened.read_view(None, None).unwrap();
    assert_eq!(views.len(), 116);
    let mut swa_view = vec![0.0_f64; 4096];
    for (_sid, items) in &views {
        assert_eq!(items.len(), 1);
        for (acc, &v) in swa_view.iter_mut().zip(items[0].data.iter()) {
            if v.is_finite() {
                *acc += v as f64;
            }
        }
    }
    let mut sq_err = 0.0_f64;
    let mut sq_ref = 0.0_f64;
    for (&ex, &vw) in swa_exact[6..].iter().zip(swa_view[6..].iter()) {
        let d = (ex - vw) / (n_steps as f64);
        let r = ex / (n_steps as f64);
        sq_err += d * d;
        sq_ref += r * r;
    }
    let rel_l2 = (sq_err / sq_ref).sqrt();
    assert!(rel_l2 < 5e-4, "SWA relative L2 error too high: {rel_l2}");

    // Verify Summary across all 116 steps (including M & V summary metrics)
    let summaries = reopened.read_summary(None, None).unwrap();
    assert_eq!(summaries.len(), 116);
    assert_eq!(summaries[0].1[0].1.upd_ref_step, u64::MAX);
    let s115 = &summaries[115].1[0].1;
    assert_eq!(s115.upd_ref_step, 114);
    assert_eq!(s115.nonfinite, 4); // +inf, -inf, qNaN, sNaN
    assert_ne!(s115.flags & chronosdb_core::SUMMARY_FLAG_HAS_M, 0);
    assert_ne!(s115.flags & chronosdb_core::SUMMARY_FLAG_HAS_V, 0);
    assert!(s115.m_norm > 0.0);
    assert!(s115.v_min.is_finite() && s115.v_min > 0.0);
    assert!(s115.p50().is_finite());

    // Check storage breakdown non-zero sections
    let bd = reopened.storage_breakdown().unwrap();
    assert!(bd.summary_bytes > 0);
    assert!(bd.view_bytes > 0);
    assert!(bd.weights_bytes > 0);
    assert!(bd.optimizer_bytes > 0);
    assert!(bd.small_bytes > 0);
    drop(reopened);

    // Physical section isolation test (`US-04`):
    // 1. Copy series and zero out Section 3 (OPTIMIZER) in s000000.seg!
    let dir_opt = std::env::temp_dir().join(format!(
        "chronosdb_t5_iso_opt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir_opt);
    fs::create_dir_all(&dir_opt).unwrap();
    for entry in fs::read_dir(&dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            fs::copy(entry.path(), dir_opt.join(entry.file_name())).unwrap();
        }
    }

    let seg0_path = dir.join(segment_filename(0));
    let seg0_reader = SegmentReader::open(&seg0_path, 0).unwrap();
    let (wts_off, wts_len) = seg0_reader.index().section_spans[chronosdb_core::SEC_WEIGHTS];
    let (opt_off, opt_len) = seg0_reader.index().section_spans[SEC_OPTIMIZER];
    assert!(wts_len > 0 && opt_len > 0);
    drop(seg0_reader);
    {
        let mut f = OpenOptions::new()
            .write(true)
            .open(dir_opt.join(segment_filename(0)))
            .unwrap();
        f.seek(SeekFrom::Start(opt_off)).unwrap();
        f.write_all(&vec![0u8; opt_len as usize]).unwrap();
        f.sync_all().unwrap();
    }

    let isolated = SeriesStore::open(&dir_opt, None).unwrap();
    // Summary, View, and Weights from step 0..15 MUST still succeed!
    assert_eq!(isolated.read_summary(Some(&[0, 15]), None).unwrap().len(), 2);
    assert_eq!(isolated.read_view(Some(&[0, 15]), None).unwrap().len(), 2);
    assert_eq!(isolated.read_weights(&[0, 15]).unwrap().len(), 2);
    // Full read_step on step 0 MUST fail with CrcMismatch / InvalidMagic because M/V were zeroed!
    assert!(matches!(
        isolated.read_step(0).unwrap_err(),
        ChronosError::CrcMismatch { .. } | ChronosError::InvalidMagic
    ));
    drop(isolated);
    let _ = fs::remove_dir_all(&dir_opt);

    // 2. Zero out Section 2 (WEIGHTS) in s000000.seg -> Summary & View MUST still succeed!
    {
        let mut f = OpenOptions::new().write(true).open(&seg0_path).unwrap();
        f.seek(SeekFrom::Start(wts_off)).unwrap();
        f.write_all(&vec![0u8; wts_len as usize]).unwrap();
        f.sync_all().unwrap();
    }
    let isolated_wts = SeriesStore::open(&dir, None).unwrap();
    assert_eq!(isolated_wts.read_summary(Some(&[0, 15]), None).unwrap().len(), 2);
    assert_eq!(isolated_wts.read_view(Some(&[0, 15]), None).unwrap().len(), 2);
    assert!(matches!(
        isolated_wts.read_weights(&[0]).unwrap_err(),
        ChronosError::CrcMismatch { .. } | ChronosError::InvalidMagic
    ));

    let _ = fs::remove_dir_all(&dir);
}
