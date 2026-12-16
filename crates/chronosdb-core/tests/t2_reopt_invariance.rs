//! Acceptance Test T2: v2 Online Chain-Depth Capping, `fast_ingest`, Keyframe Triggers, Reopen/Append, and Sparse `Summary`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use chronosdb_core::derived::rne_f32_to_bf16;
use chronosdb_core::{
    DType, PredMode, SeriesConfig, SeriesStore, SmallRecord, TensorClass, TensorInput,
    MAX_CHAIN_DEPTH, SUMMARY_FLAG_HAS_UPD_REF,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "chronosdb_t2_v2_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn build_step_payload(step: u64, n_elems: usize) -> (Vec<TensorInput>, Vec<SmallRecord>) {
    let mut master = Vec::with_capacity(n_elems * 4);
    let mut derived = Vec::with_capacity(n_elems * 2);
    let mut m_buf = Vec::with_capacity(n_elems * 4);
    let mut v_buf = Vec::with_capacity(n_elems * 4);
    let mut buf_i32 = Vec::with_capacity(64 * 4);

    for i in 0..n_elems {
        let w = ((i as f32) * 0.001 + (step as f32) * 1e-4) * if i % 2 == 0 { 1.0 } else { -1.0 };
        let w_bits = w.to_bits();
        master.extend_from_slice(&w_bits.to_le_bytes());

        let d_bits = if step.is_multiple_of(3) && i == 7 {
            0x7fc1u16
        } else {
            rne_f32_to_bf16(w_bits)
        };
        derived.extend_from_slice(&d_bits.to_le_bytes());

        let m_val = (w * 0.1).to_bits();
        let v_val = (w.abs() * 0.01 + 1e-6).to_bits();
        m_buf.extend_from_slice(&m_val.to_le_bytes());
        v_buf.extend_from_slice(&v_val.to_le_bytes());
    }
    for i in 0..64i32 {
        buf_i32.extend_from_slice(&(i + step as i32).to_le_bytes());
    }

    let tensors = vec![
        TensorInput {
            name: "layer0.weight".to_string(),
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            shape: vec![n_elems as u64],
            data: master,
        },
        TensorInput {
            name: "layer0.weight".to_string(),
            tensor_class: TensorClass::Derived,
            dtype: DType::BF16,
            shape: vec![n_elems as u64],
            data: derived,
        },
        TensorInput {
            name: "layer0.weight".to_string(),
            tensor_class: TensorClass::M,
            dtype: DType::F32,
            shape: vec![n_elems as u64],
            data: m_buf,
        },
        TensorInput {
            name: "layer0.weight".to_string(),
            tensor_class: TensorClass::V,
            dtype: DType::F32,
            shape: vec![n_elems as u64],
            data: v_buf,
        },
        TensorInput {
            name: "pos_ids".to_string(),
            tensor_class: TensorClass::Buffer,
            dtype: DType::I32,
            shape: vec![64],
            data: buf_i32,
        },
    ];
    let smalls = vec![SmallRecord {
        step_id: step,
        name: "trainer_state".to_string(),
        data: format!("{{\"step\":{step}}}").into_bytes(),
    }];
    (tensors, smalls)
}

#[test]
fn t2_chain_cap_16_and_fast_ingest_bit_exact_equivalence() {
    let dir_dual = temp_dir("dual");
    let dir_fast = temp_dir("fast");
    let n_elems = 1024usize;
    let total_steps = 40u64;

    let cfg_dual = SeriesConfig {
        segment_steps: 16,
        delta_batch_steps: 32,
        max_chain_depth: MAX_CHAIN_DEPTH,
        min_delta_savings_pct: 0,
        fast_ingest: false,
        ..Default::default()
    };

    let mut cfg_fast = cfg_dual.clone();
    cfg_fast.fast_ingest = true;

    let mut payloads = Vec::new();
    {
        let s_dual = SeriesStore::create(&dir_dual, cfg_dual).unwrap();
        let s_fast = SeriesStore::create(&dir_fast, cfg_fast).unwrap();
        for step in 0..total_steps {
            let (tensors, smalls) = build_step_payload(step, n_elems);
            s_dual.ingest_step(step, &tensors, &smalls).unwrap();
            s_fast.ingest_step(step, &tensors, &smalls).unwrap();
            payloads.push((tensors, smalls));
        }
        assert!(s_dual.segment_ids().len() >= 2);
        assert!(s_fast.segment_ids().len() >= 2);
    }

    // Drop and reopen from disk before verifying
    let s_dual = SeriesStore::open(&dir_dual, None).unwrap();
    let s_fast = SeriesStore::open(&dir_fast, Some(true)).unwrap();

    for meta in s_dual.inspect_blocks().into_iter().chain(s_fast.inspect_blocks()) {
        assert!(
            meta.4 <= MAX_CHAIN_DEPTH,
            "chain_depth {} exceeded MAX_CHAIN_DEPTH={MAX_CHAIN_DEPTH}",
            meta.4
        );
        if meta.3 == PredMode::None {
            assert_eq!(meta.4, 0);
        }
    }

    // Confirm fast_ingest still produces SubPrev chains up to MAX_CHAIN_DEPTH
    let max_seen_fast = s_fast
        .inspect_blocks()
        .into_iter()
        .map(|m| m.4)
        .max()
        .unwrap();
    assert_eq!(max_seen_fast, MAX_CHAIN_DEPTH);

    for (step, (orig_t, orig_s)) in payloads.iter().enumerate() {
        let mut d_dual = s_dual.read_step(step as u64).unwrap();
        let mut d_fast = s_fast.read_step(step as u64).unwrap();
        let mut exp_t = orig_t.clone();
        exp_t.sort_by(|a, b| (a.name.as_str(), a.tensor_class).cmp(&(b.name.as_str(), b.tensor_class)));
        d_dual.tensors.sort_by(|a, b| (a.name.as_str(), a.tensor_class).cmp(&(b.name.as_str(), b.tensor_class)));
        d_fast.tensors.sort_by(|a, b| (a.name.as_str(), a.tensor_class).cmp(&(b.name.as_str(), b.tensor_class)));
        assert_eq!(d_dual.tensors, exp_t);
        assert_eq!(d_dual.small_records, *orig_s);
        assert_eq!(d_fast.tensors, exp_t);
        assert_eq!(d_fast.small_records, *orig_s);
    }

    let _ = fs::remove_dir_all(&dir_dual);
    let _ = fs::remove_dir_all(&dir_fast);
}

#[test]
fn t2_view_keyframe_triggers_lru_eviction_shape_evolution_and_sparse_summary() {
    let dir = temp_dir("kf_triggers");
    let mut cfg = SeriesConfig {
        segment_steps: 8,
        // Budget holds at most 1 tensor of 128 f32 elements (512 B) -> evicts when 2nd tensor is inserted
        max_view_cache_bytes: 600,
        max_exact_prev_cache_bytes: 600,
        ..Default::default()
    };
    cfg.view.block_elems = 64;
    cfg.view.view_keyframe = 4;

    let make_w = |n: usize, offset: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| ((i as f32) * 0.01 + offset).to_bits().to_le_bytes())
            .collect()
    };

    {
        let store = SeriesStore::create(&dir, cfg).unwrap();

        // Steps 0, 500, 1000 (sparse): 2 tensors A and B cause LRU eviction of view_prev_cache & exact_prev_cache!
        for &step in &[0u64, 500, 1000] {
            store
                .ingest_step(
                    step,
                    &[
                        TensorInput {
                            name: "A".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![128],
                            data: make_w(128, step as f32 * 1e-4),
                        },
                        TensorInput {
                            name: "B".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![128],
                            data: make_w(128, step as f32 * 2e-4),
                        },
                    ],
                    &[],
                )
                .unwrap();
        }
    }

    // Reopen from disk and ingest step 1500 (same shape -> post-open keyframe, Summary upd_ref_step = 1000)
    // and step 2000 (shape evolution for A -> [256], new tensor_id, keyframe, Summary upd_norm = NaN!)
    let store = SeriesStore::open(&dir, None).unwrap();
    store
        .ingest_step(
            1500,
            &[TensorInput {
                name: "A".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![128],
                data: make_w(128, 0.25),
            }],
            &[],
        )
        .unwrap();
    store
        .ingest_step(
            2000,
            &[TensorInput {
                name: "A".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![256],
                data: make_w(256, 0.50),
            }],
            &[],
        )
        .unwrap();
    store.flush().unwrap();

    // Drop & reopen again to verify everything from segment on disk
    drop(store);
    let reopened = SeriesStore::open(&dir, None).unwrap();

    // Because of LRU eviction in view_prev_cache (A evicted by B at every step), reopen (step 1500), and shape evolution (step 2000),
    // every ViewUnit for tensor A (both old and evolved tensor_ids) MUST be a keyframe (u64::MAX).
    let a_tids: Vec<u32> = reopened
        .manifest_snapshot()
        .tensors
        .iter()
        .filter(|t| t.name == "A")
        .map(|t| t.tensor_id)
        .collect();
    let views_meta = reopened.inspect_views();
    assert!(!views_meta.is_empty());
    for &(step, tid, ref_step) in &views_meta {
        if a_tids.contains(&tid) {
            assert_eq!(ref_step, u64::MAX, "expected keyframe for evicted/reopened/evolved A at step {step}");
        }
    }

    // Under scan-resistant exact_prev_cache (600 B budget, A=512B, B=512B):
    // A stays pinned across steps 0 -> 500 -> 1000 (SUB_PREV: upd_ref_step = 500 at step 1000),
    // then falls back to streamed keyframe 0 after reopen (step 1500) and resets on shape evolution (step 2000).
    // B spills to streamed keyframe 0 at steps 500 and 1000.
    let sums = reopened.read_summary(None, Some(&["A".to_string()])).unwrap();
    assert_eq!(sums.len(), 5);
    assert_eq!(sums[0].1[0].1.upd_ref_step, u64::MAX);
    assert_eq!(sums[0].1[0].1.flags & SUMMARY_FLAG_HAS_UPD_REF, 0);

    assert_eq!(sums[1].1[0].1.step_id, 500);
    assert_eq!(sums[1].1[0].1.upd_ref_step, 0);
    assert!(sums[1].1[0].1.upd_norm.is_finite());

    assert_eq!(sums[2].1[0].1.step_id, 1000);
    assert_eq!(sums[2].1[0].1.upd_ref_step, 500);

    assert_eq!(sums[3].1[0].1.step_id, 1500);
    assert_eq!(sums[3].1[0].1.upd_ref_step, 0);
    assert!(sums[3].1[0].1.upd_norm.is_finite());

    assert_eq!(sums[4].1[0].1.step_id, 2000);
    assert_eq!(sums[4].1[0].1.upd_ref_step, u64::MAX);
    assert_eq!(sums[4].1[0].1.flags & SUMMARY_FLAG_HAS_UPD_REF, 0);
    assert!(sums[4].1[0].1.upd_norm.is_nan());

    let sums_b = reopened.read_summary(None, Some(&["B".to_string()])).unwrap();
    assert_eq!(sums_b.len(), 5);
    assert_eq!(sums_b[1].1[0].1.step_id, 500);
    assert_eq!(sums_b[1].1[0].1.upd_ref_step, 0);
    assert_eq!(sums_b[2].1[0].1.step_id, 1000);
    assert_eq!(sums_b[2].1[0].1.upd_ref_step, 0);
    assert!(sums_b[3].1.is_empty());
    assert!(sums_b[4].1.is_empty());

    // Old step 0 shape [128] and new step 2000 shape [256] both decode bit-exactly
    assert_eq!(
        reopened.read_step(0).unwrap().tensors[0].data,
        make_w(128, 0.0)
    );
    assert_eq!(
        reopened.read_step(2000).unwrap().tensors[0].data,
        make_w(256, 0.50)
    );

    let rep = reopened.verify().unwrap();
    assert_eq!(rep.n_steps, 5);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t2_tight_budget_sub_keyframe_spill_and_auto_refresh() {
    let dir = temp_dir("sub_kf_spill");
    let cfg = SeriesConfig {
        segment_steps: 4,
        max_keyframe_span: 3, // refresh keyframe every 3 steps
        exact_cache_budget: chronosdb_core::CacheBudget::Bytes(0), // force 100% disk streaming SUB_KEYFRAME
        ..Default::default()
    };

    let make_vec = |n: usize, delta: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((i as f32) * 0.01) + delta).to_bits().to_le_bytes())
            .collect()
    };

    let mut raw_steps = Vec::new();
    {
        let store = SeriesStore::create(&dir, cfg).unwrap();
        for step in 0u64..8 {
            // At step 6, inject large uncorrelated noise so auto-refresh triggers via sampling too
            let w_data = if step == 6 {
                (0..2048u32)
                    .flat_map(|i| ((i.wrapping_mul(1664525).wrapping_add(1013904223) & 0xFFFF) as f32).to_bits().to_le_bytes())
                    .collect()
            } else {
                make_vec(2048, step as f32 * 1e-4)
            };
            raw_steps.push(w_data.clone());
            store
                .ingest_step(
                    step,
                    &[TensorInput {
                        name: "w".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![2048],
                        data: w_data,
                    }],
                    &[],
                )
                .unwrap();
        }
    }

    let reopened = SeriesStore::open(&dir, None).unwrap();
    let blocks = reopened.inspect_blocks();
    assert_eq!(blocks.len(), 8);
    // Step 0: None; Steps 1..=3: SubKeyframe(depth=1, ref=0); Step 4: refreshed None (span=3); Step 5: SubKeyframe(ref=4); Step 6: None (noisy drift)
    assert_eq!(blocks[0].3, PredMode::None);
    assert_eq!(blocks[1].3, PredMode::SubKeyframe);
    assert_eq!(blocks[1].4, 1);
    assert_eq!(blocks[1].5, 0);
    assert_eq!(blocks[3].3, PredMode::SubKeyframe);
    assert_eq!(blocks[3].5, 0);
    assert_eq!(blocks[4].3, PredMode::None);
    assert_eq!(blocks[5].3, PredMode::SubKeyframe);
    assert_eq!(blocks[5].5, 4);
    assert_eq!(blocks[6].3, PredMode::None);

    for (step, expected) in raw_steps.iter().enumerate() {
        assert_eq!(reopened.read_step(step as u64).unwrap().tensors[0].data, *expected);
    }
    assert_eq!(reopened.verify().unwrap().n_steps, 8);

    let _ = fs::remove_dir_all(&dir);
}
