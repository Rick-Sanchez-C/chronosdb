use std::sync::atomic::AtomicUsize;

use crate::derived::rne_f64_to_bf16;
use crate::math::bf16_to_f32;

use super::cache::PriorityByteLruCache;
use super::ingest::{partition_index_batches_with_target, TensorBatchMeta};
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
        assert_eq!(cache.insert_with_priority(1u32, 0, 10, vec![1u8; 10]), (true, 0));
        assert_eq!(cache.insert_with_priority(2u32, 0, 10, vec![2u8; 10]), (true, 0));
        assert_eq!(cache.used_bytes(), 20);

        // Touch key 1 so key 2 becomes LRU
        assert!(cache.get(&1).is_some());
        assert_eq!(cache.insert_with_priority(3u32, 0, 10, vec![3u8; 10]), (true, 1));
        assert_eq!(cache.used_bytes(), 20);
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&2).is_none());
        assert!(cache.get(&3).is_some());

        // Lower-priority item (priority 1 = V) must NOT evict higher-priority (priority 0 = Master)
        assert_eq!(cache.insert_with_priority(5u32, 1, 10, vec![5u8; 10]), (false, 0));
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&3).is_some());

        // Oversized item is skipped without exceeding budget
        assert_eq!(cache.insert_with_priority(4u32, 0, 25, vec![4u8; 25]), (false, 0));
        assert!(cache.used_bytes() <= 20);
        assert!(cache.get(&4).is_none());
    }

    #[test]
    fn priority_cache_can_accept_matches_pin_same_priority_and_lru() {
        let mut pinned = PriorityByteLruCache::new_scan_resistant(20);
        assert!(pinned.can_accept_with_priority(&1u32, 0, 10));
        assert_eq!(pinned.insert_with_priority(1u32, 0, 10, vec![1u8; 10]), (true, 0));
        assert!(pinned.can_accept_with_priority(&2u32, 0, 10));
        assert_eq!(pinned.insert_with_priority(2u32, 0, 10, vec![2u8; 10]), (true, 0));

        // Same-priority incoming key 3 cannot evict pinned key 1 or 2
        assert!(!pinned.can_accept_with_priority(&3u32, 0, 10));
        // Updating existing key 1 with same size fits because key 1's existing bytes are freed
        assert!(pinned.can_accept_with_priority(&1u32, 0, 10));
        assert!(!pinned.can_accept_with_priority(&1u32, 0, 15));

        // Lower-priority key 4 (priority 1) can be evicted by higher-priority key 5 (priority 0)
        assert_eq!(pinned.insert_with_priority(1u32, 0, 10, vec![1u8; 10]), (true, 0));
        pinned.remove(&2u32);
        assert_eq!(pinned.insert_with_priority(4u32, 1, 10, vec![4u8; 10]), (true, 0));
        assert!(pinned.can_accept_with_priority(&5u32, 0, 10));
        assert!(!pinned.can_accept_with_priority(&6u32, 1, 10));
    }

    #[test]
    fn series_v2_wal_flush_reopen_append_view_and_summary_end_to_end() {
        let dir = temp_dir("e2e");
        let mut cfg = SeriesConfig {
            segment_steps: 4,
            ..Default::default()
        };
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
        let cfg = SeriesConfig {
            segment_steps: 2,
            ..Default::default()
        };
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
                            data: make_f32_bytes(&[1.0 + step as f32 * 0.1; 16]),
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
                        data: make_f32_bytes(&[1.0; 16]),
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
                    data: make_f32_bytes(&[2.0; 32]),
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
                    data: make_f32_bytes(&[3.0; 16]),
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
        let mut cfg = SeriesConfig {
            segment_steps: 16,
            direct_segment_threshold_bytes: 2048, // trigger on step >= 2 KiB
            ..Default::default()
        };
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
        let mut cfg = SeriesConfig {
            exact_cache_budget: CacheBudget::Bytes(48), // 48 bytes -> fits 1 Master (32B), spills V (32B)!
            max_view_cache_bytes: 32,                   // undersized for 16 * 4 = 64B view!
            ..Default::default()
        };
        cfg.view.dtype_mask = crate::view::VIEW_DTYPE_MASK_BF16;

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
        let bad_cfg = SeriesConfig {
            m_max_chain_depth: MAX_CHAIN_DEPTH + 1,
            ..Default::default()
        };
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
        let mut cfg = SeriesConfig {
            segment_steps: 2,
            ..Default::default()
        };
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
        let cfg = SeriesConfig {
            segment_steps: 2,
            max_chain_depth: 8,
            ..Default::default()
        };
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
        let mut cfg = SeriesConfig {
            segment_steps: 2,
            ..Default::default()
        };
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
                .flat_map(|i| (i + sid as i32 * 10).to_le_bytes())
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
        let mut cfg = SeriesConfig {
            segment_steps: 16,
            max_chain_depth: 8,
            min_delta_savings_pct: 0,
            ..Default::default()
        };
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
        let mut cfg = SeriesConfig {
            segment_steps: 16,
            max_chain_depth: 8,
            min_delta_savings_pct: 0,
            exact_cache_budget: CacheBudget::Bytes(0), // forces streaming SUB_KEYFRAME star onto step 0
            ..Default::default()
        };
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
        let mut cfg = SeriesConfig {
            segment_steps: 2, // steps 0,1 flush to segment 0; step 2 stays in WAL
            ..Default::default()
        };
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
            for derived_buf in step_derived.iter().take(3) {
                let b = u16::from_le_bytes([derived_buf[i * 2], derived_buf[i * 2 + 1]]);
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
        let mut cfg = SeriesConfig {
            segment_steps: 4,
            max_chain_depth: 8,
            min_delta_savings_pct: 0,
            ..Default::default()
        };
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
            payloads: Vec<TensorBytes>,
            extract_counts: Vec<usize>,
        }
        impl BatchTensorProvider for CountingProvider {
            fn len(&self) -> usize {
                self.metas.len()
            }
            fn meta(&self, idx: usize) -> &TensorBatchMeta {
                &self.metas[idx]
            }
            fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
                let mut out = Vec::with_capacity(indices.len());
                for &idx in indices {
                    self.extract_counts[idx] += 1;
                    out.push(self.payloads[idx].clone());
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
            master_payloads.push(TensorBytes::from_vec(mb));
            derived_payloads.push(TensorBytes::from_vec(db));
        }

        // Worst-case input order: all Masters first, then all Deriveds
        let mut metas = Vec::with_capacity(n_tensors * 2);
        let mut payloads = Vec::with_capacity(n_tensors * 2);
        for (t, mp) in master_payloads.iter().enumerate() {
            metas.push(TensorBatchMeta {
                name: format!("layer.{t:02}.weight"),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![n_elems as u64],
                expected_bytes: n_elems * 4,
            });
            payloads.push(mp.clone());
        }
        for (t, dp) in derived_payloads.iter().enumerate() {
            metas.push(TensorBatchMeta {
                name: format!("layer.{t:02}.weight"),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![n_elems as u64],
                expected_bytes: n_elems * 2,
            });
            payloads.push(dp.clone());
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

            for (idx, meta) in metas.iter().enumerate() {
                assert_eq!(
                    provider.extract_counts[idx], 1,
                    "mode={label} tensor idx {idx} ({:?} {}) extracted {} times != 1",
                    meta.tensor_class, meta.name, provider.extract_counts[idx]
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
        let mut cfg = SeriesConfig {
            segment_steps: 16,
            max_chain_depth: 8,
            min_delta_savings_pct: 0,
            // Budget = 1024B; 8 Masters * 256B = 2048B = 2 * max_bytes -> pins 4, spills 4
            exact_cache_budget: CacheBudget::Bytes(1024),
            ..Default::default()
        };
        cfg.view.enabled = false;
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
        for (step, per_step) in step_payloads.iter().enumerate() {
            let rd = store.read_step(step as u64).unwrap();
            for (t, expected_bytes) in per_step.iter().enumerate() {
                let name = format!("w{t}");
                let got = rd.tensors.iter().find(|x| x.name == name).unwrap();
                assert_eq!(got.data, *expected_bytes);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_prev_cache_sweeps_stale_names_and_enforces_priority() {
        let mut cache = PriorityByteLruCache::new_scan_resistant(20);
        // Pin two Master (priority 0) items filling 20/20 bytes
        assert_eq!(cache.insert_with_priority(1u32, 0, 10, vec![1u8; 10]), (true, 0));
        assert_eq!(cache.insert_with_priority(2u32, 0, 10, vec![2u8; 10]), (true, 0));
        // Third Master must NOT evict pinned Master (scan-resistant)
        assert_eq!(cache.insert_with_priority(3u32, 0, 10, vec![3u8; 10]), (false, 0));
        assert!(cache.get(&1).is_some());
        assert!(cache.get(&2).is_some());
        assert_eq!(cache.used_bytes(), 20);

        // Lower priority V (1) does not evict Master (0), but Master (0) DOES evict V (1)
        cache.clear();
        assert_eq!(cache.insert_with_priority(10u32, 0, 10, vec![10u8; 10]), (true, 0));
        assert_eq!(cache.insert_with_priority(11u32, 1, 10, vec![11u8; 10]), (true, 0));
        assert_eq!(cache.insert_with_priority(12u32, 1, 10, vec![12u8; 10]), (false, 0)); // V cannot evict Master or pinned V
        assert_eq!(cache.insert_with_priority(13u32, 0, 10, vec![13u8; 10]), (true, 1)); // Master evicts V (11)
        assert!(cache.get(&10).is_some());
        assert!(cache.get(&11).is_none());
        assert!(cache.get(&13).is_some());
        assert!(cache.used_bytes() <= 20);

        // retain_keys sweeps unseen keys
        let keep: HashSet<u32> = [13u32].into_iter().collect();
        cache.retain_keys(&keep);
        assert_eq!(cache.used_bytes(), 10);
        assert!(cache.get(&10).is_none());
        assert_eq!(cache.insert_with_priority(14u32, 0, 10, vec![14u8; 10]), (true, 0));

        // End-to-end LoRA adapter swap: step 0 fills cache with lora_a_*, step 1 swaps to lora_b_*,
        // stale sweep evicts lora_a_* so lora_b_* gets admitted and hits SUB_PREV at step 2!
        let dir = temp_dir("lora_sweep");
        let mut cfg = SeriesConfig {
            segment_steps: 8,
            min_delta_savings_pct: 0,
            exact_cache_budget: CacheBudget::Bytes(1024), // fits exactly 4 * 256B
            ..Default::default()
        };
        cfg.view.enabled = false;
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

    #[test]
    fn store_metrics_tracks_ingest_cache_compression_flush_reads_and_async() {
        let dir = temp_dir("metrics");
        let n_elems = 1024usize;
        let master_bytes = n_elems * 4; // 4096 bytes
        let mut cfg = SeriesConfig {
            segment_steps: 16,
            min_delta_savings_pct: 0,
            max_keyframe_span: 8,
            // Fits one Master (4096B) + one V (4096B), so Master can evict V when needed.
            exact_cache_budget: CacheBudget::Bytes(master_bytes),
            ..Default::default()
        };
        cfg.view.enabled = true;
        let store = SeriesStore::create(&dir, cfg).unwrap();

        assert_eq!(store.metrics(), StoreMetrics::default());

        let mk_master_v = |step: u64, bias: f32| -> Vec<TensorInput> {
            let f32_vals: Vec<f32> = (0..n_elems)
                .map(|i| (i as f32) * 1e-3 + bias + (step as f32) * 1e-4)
                .collect();
            let raw_f32: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let raw_bf16: Vec<u8> = f32_vals
                .iter()
                .flat_map(|v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
                .collect();
            let raw_v: Vec<u8> = (0..n_elems)
                .flat_map(|i| ((i as f32) * 1e-5 + (step as f32) * 1e-6).to_le_bytes())
                .collect();
            vec![
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n_elems as u64],
                    data: raw_f32,
                },
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Derived,
                    dtype: DType::BF16,
                    shape: vec![n_elems as u64],
                    data: raw_bf16,
                },
                TensorInput {
                    name: "opt_v".to_string(),
                    tensor_class: TensorClass::V,
                    dtype: DType::F32,
                    shape: vec![n_elems as u64],
                    data: raw_v,
                },
            ]
        };

        // Step 0: misses for Master + V; Master (prio 0) is cached, V (prio 1) is rejected/evicted if full.
        let small0 = SmallRecord {
            step_id: 0,
            name: "meta".to_string(),
            data: b"step0".to_vec(),
        };
        let written0 = store.ingest_step_owned(0, mk_master_v(0, 0.0), vec![small0]).unwrap();
        let m0 = store.metrics();
        assert_eq!(m0.steps_ingested, 1);
        assert_eq!(
            m0.raw_bytes_ingested,
            (master_bytes * 2 + n_elems * 2 + 5) as u64
        );
        assert_eq!(m0.disk_bytes_written, written0 as u64);
        assert!(m0.ingest_time_ns > 0);
        assert_eq!(m0.blocks_keyframe, 2); // Master + V
        assert_eq!(m0.blocks_derived_rne, 1);
        assert_eq!(m0.blocks_sub_prev, 0);
        assert_eq!(m0.blocks_sub_keyframe, 0);
        assert_eq!(m0.exact_cache_misses, 2);
        assert_eq!(m0.exact_cache_hits, 0);
        assert_eq!(m0.exact_cache_used_bytes, master_bytes as u64);
        assert_eq!(m0.view_cache_used_bytes, master_bytes as u64);

        // Step 1: Master hits exact cache (SUB_PREV), V misses cache and hits SUB_KEYFRAME fallback.
        store.ingest_step_owned(1, mk_master_v(1, 0.0), vec![]).unwrap();
        let m1 = store.metrics();
        assert_eq!(m1.steps_ingested, 2);
        assert_eq!(m1.exact_cache_hits, 1);
        assert_eq!(m1.exact_cache_misses, 3);
        assert_eq!(m1.blocks_sub_prev, 1);
        assert_eq!(m1.blocks_sub_keyframe, 1);
        assert_eq!(m1.blocks_derived_rne, 2);

        // Explicit flush + no-op flush
        assert!(store.flush().unwrap().is_some());
        let mf1 = store.metrics();
        assert_eq!(mf1.flushes, 1);
        assert!(mf1.flush_time_ns > 0);
        assert!(store.flush().unwrap().is_none());
        assert_eq!(store.metrics().flushes, 1);

        // Test cache eviction path via PriorityByteLruCache budget permitting two items -> third Master evicts V
        store
            .configure_runtime_v2(
                None,
                None,
                Some(CacheBudget::Bytes(master_bytes * 2)),
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let m_reset = store.metrics();
        assert_eq!(m_reset.exact_cache_used_bytes, 0);
        let extra = |name: &str, tc: TensorClass| TensorInput {
            name: name.to_string(),
            tensor_class: tc,
            dtype: DType::F32,
            shape: vec![n_elems as u64],
            data: vec![0u8; master_bytes],
        };
        store
            .ingest_step_owned(
                2,
                vec![
                    extra("w1", TensorClass::Master),
                    extra("v1", TensorClass::V),
                ],
                vec![],
            )
            .unwrap();
        store
            .ingest_step_owned(
                3,
                vec![
                    extra("w1", TensorClass::Master),
                    extra("v1", TensorClass::V),
                    extra("w2", TensorClass::Master),
                ],
                vec![],
            )
            .unwrap();
        let m_evict = store.metrics();
        assert!(m_evict.exact_cache_evictions >= 1);

        // Reads: full step and tensor slice
        let _ = store.read_step(1).unwrap();
        let _ = store
            .read_tensor_slice(1, "w", TensorClass::Master, 0, 128)
            .unwrap();
        let m_read = store.metrics();
        assert_eq!(m_read.steps_read, 1);
        assert_eq!(m_read.slices_read, 1);
        assert!(m_read.blocks_decoded >= 4);

        // Async ingest shares Arc<AtomicMetrics> with worker thread
        store
            .ingest_step_async(4, mk_master_v(4, 0.0), vec![])
            .unwrap();
        store.wait_async().unwrap();
        let m_async = store.metrics();
        assert_eq!(m_async.steps_ingested, 5);
        assert!(m_async.async_wait_time_ns > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_rollback_truncates_partial_writes_on_multi_batch_error() {
        struct FailingBatch2Provider {
            metas: Vec<TensorBatchMeta>,
            calls: usize,
        }
        impl BatchTensorProvider for FailingBatch2Provider {
            fn len(&self) -> usize {
                self.metas.len()
            }
            fn meta(&self, idx: usize) -> &TensorBatchMeta {
                &self.metas[idx]
            }
            fn extract_batch(&mut self, indices: &[usize]) -> Result<Vec<TensorBytes>> {
                self.calls += 1;
                if self.calls >= 2 {
                    return Err(ChronosError::InvalidState(
                        "simulated batch 2 failure".to_string(),
                    ));
                }
                Ok(indices
                    .iter()
                    .map(|&idx| TensorBytes::from_vec(vec![0u8; self.metas[idx].expected_bytes]))
                    .collect())
            }
        }

        let dir = temp_dir("wal_rollback");
        let cfg = SeriesConfig {
            segment_steps: 8,
            direct_segment_threshold_bytes: 512 * 1024 * 1024,
            view: ViewConfig {
                enabled: false,
                ..ViewConfig::default()
            },
            ..SeriesConfig::default()
        };
        let store = SeriesStore::create(&dir, cfg).unwrap();

        let seed = TensorInput {
            name: "seed".to_string(),
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            shape: vec![64],
            data: make_f32_bytes(&(0..64).map(|i| i as f32).collect::<Vec<_>>()),
        };
        store
            .ingest_step_owned(0, vec![seed.clone()], vec![])
            .unwrap();
        let wal_len_after_0 = fs::metadata(dir.join(WAL_FILENAME)).unwrap().len();

        // 2 x 56 MiB = 112 MiB (> 96 MiB INGEST_BATCH_TARGET_BYTES -> 2 batches)
        let elem_count = 14 * 1024 * 1024u64;
        let expected_bytes = (elem_count as usize) * 4;
        let mut provider = FailingBatch2Provider {
            metas: vec![
                TensorBatchMeta {
                    name: "big_a".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![elem_count],
                    expected_bytes,
                },
                TensorBatchMeta {
                    name: "big_b".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![elem_count],
                    expected_bytes,
                },
            ],
            calls: 0,
        };

        let err = store.ingest_step_streaming(1, &mut provider, &[]).unwrap_err();
        assert!(matches!(err, ChronosError::InvalidState(_)));
        assert_eq!(
            fs::metadata(dir.join(WAL_FILENAME)).unwrap().len(),
            wal_len_after_0
        );
        assert_eq!(store.step_ids(), vec![0]);

        let step1 = TensorInput {
            name: "seed".to_string(),
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            shape: vec![64],
            data: make_f32_bytes(&(0..64).map(|i| i as f32 + 1.0).collect::<Vec<_>>()),
        };
        store
            .ingest_step_owned(1, vec![step1.clone()], vec![])
            .unwrap();
        assert_eq!(store.read_step(0).unwrap().tensors, vec![seed]);
        assert_eq!(store.read_step(1).unwrap().tensors, vec![step1]);
        assert_eq!(store.verify().unwrap().n_steps, 2);
        drop(store);

        let reopened = SeriesStore::open(&dir, None).unwrap();
        assert_eq!(reopened.verify().unwrap().n_steps, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_weights_filtered_avoids_duplicate_master_decode_and_skips_unwanted_classes() {
        let dir = temp_dir("read_weights_filtered");
        let store = SeriesStore::create(&dir, SeriesConfig::default()).unwrap();

        let mk_step = |step: u64| -> Vec<TensorInput> {
            let n = 64usize;
            let w_vals: Vec<f32> = (0..n)
                .map(|i| 0.25 + (i as f32) * 0.03125 + (step as f32) * 0.125)
                .collect();
            let other_vals: Vec<f32> = (0..n).map(|i| -1.0 - (i as f32) * 0.05).collect();
            let d_bytes: Vec<u8> = w_vals
                .iter()
                .flat_map(|&v| rne_f32_to_bf16(v.to_bits()).to_le_bytes())
                .collect();
            vec![
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&w_vals),
                },
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Derived,
                    dtype: DType::BF16,
                    shape: vec![n as u64],
                    data: d_bytes,
                },
                TensorInput {
                    name: "other".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&other_vals),
                },
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::M,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&w_vals),
                },
                TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::V,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&other_vals),
                },
                TensorInput {
                    name: "buf".to_string(),
                    tensor_class: TensorClass::Buffer,
                    dtype: DType::F32,
                    shape: vec![n as u64],
                    data: make_f32_bytes(&other_vals),
                },
            ]
        };

        let s0 = mk_step(0);
        let s1 = mk_step(1);
        store.ingest_step_owned(0, s0.clone(), vec![]).unwrap();
        store.ingest_step_owned(1, s1.clone(), vec![]).unwrap();
        assert!(store.metrics().blocks_derived_rne >= 2);

        // 1. Derived-only single step: decodes 1 Master + 1 Derived = 2 blocks (no other/buf/M/V).
        let before_der = store.metrics().blocks_decoded;
        let der0 = store
            .read_weights_filtered(&[0], Some(TensorClass::Derived))
            .unwrap();
        let delta_der = store.metrics().blocks_decoded - before_der;
        assert_eq!(delta_der, 2);
        assert_eq!(der0.len(), 1);
        assert_eq!(der0[0].0, 0);
        assert_eq!(der0[0].1, vec![s0[1].clone()]);

        // 2. All weights single step: Master "w" decoded ONCE and shared with Derived "w" => 4 blocks total.
        let before_all = store.metrics().blocks_decoded;
        let all0 = store.read_weights_filtered(&[0], None).unwrap();
        let delta_all = store.metrics().blocks_decoded - before_all;
        assert_eq!(delta_all, 4);
        assert_eq!(all0[0].1.len(), 4);
        for exp in [&s0[0], &s0[1], &s0[2], &s0[5]] {
            assert!(all0[0].1.contains(exp));
        }

        // 3. Non-weights class (M / V) returns empty tensor list for valid steps and errors on missing step.
        let before_m = store.metrics().blocks_decoded;
        let m0 = store
            .read_weights_filtered(&[0], Some(TensorClass::M))
            .unwrap();
        assert_eq!(store.metrics().blocks_decoded - before_m, 0);
        assert_eq!(m0, vec![(0, Vec::new())]);
        assert!(store
            .read_weights_filtered(&[99], Some(TensorClass::M))
            .is_err());

        // 4. Multi-step filtered to Derived.
        let multi_der = store
            .read_weights_filtered(&[0, 1], Some(TensorClass::Derived))
            .unwrap();
        assert_eq!(multi_der.len(), 2);
        assert_eq!(multi_der[0], (0, vec![s0[1].clone()]));
        assert_eq!(multi_der[1], (1, vec![s1[1].clone()]));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn owned_batch_provider_releases_master_paired_with_derived_immediately() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct TrackedPayload {
            bytes: Vec<u8>,
            drops: Arc<AtomicUsize>,
        }
        impl AsRef<[u8]> for TrackedPayload {
            fn as_ref(&self) -> &[u8] {
                &self.bytes
            }
        }
        impl Drop for TrackedPayload {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let n_elems = 64usize;
        let master_bytes = make_f32_bytes(&vec![0.5f32; n_elems]);
        let derived_bytes: Vec<u8> =
            std::iter::repeat_n(rne_f32_to_bf16(0.5f32.to_bits()).to_le_bytes(), n_elems)
                .flatten()
                .collect();

        // In CKSG v3 (`C3`), both direct-to-segment (view_enabled = true) and WAL modes extract
        // Master paired with Derived in a single pass and drop the payload immediately.
        let master_drops_view = Arc::new(AtomicUsize::new(0));
        let mut provider_view = super::ingest::OwnedBatchProvider::new(vec![
            SharedTensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![n_elems as u64],
                data: TensorBytes::from_shared(TrackedPayload {
                    bytes: master_bytes.clone(),
                    drops: Arc::clone(&master_drops_view),
                }),
            },
            SharedTensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                shape: vec![n_elems as u64],
                data: TensorBytes::from_vec(derived_bytes.clone()),
            },
        ])
        .unwrap();

        let b1 = provider_view.extract_batch(&[0, 1]).unwrap();
        drop(b1);
        assert_eq!(
            master_drops_view.load(Ordering::SeqCst),
            1,
            "Master paired with Derived must drop immediately after single fused C3 pass"
        );
        assert!(
            provider_view.extract_batch(&[0]).is_err(),
            "second extraction after single-pass consumption must error"
        );
    }

    #[test]
    fn file_range_batch_provider_streams_and_rejects_truncation() {
        let dir = temp_dir("file_range_provider");
        let bin_path = dir.join("raw_tensors.bin");
        let w_vals: Vec<f32> = (0..128).map(|i| i as f32 * 0.25).collect();
        let m_vals: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.125).collect();
        let w_bytes = make_f32_bytes(&w_vals);
        let m_bytes = make_f32_bytes(&m_vals);
        let mut blob = Vec::new();
        blob.extend_from_slice(&[0xAA; 17]); // arbitrary header offset
        let w_off = blob.len() as u64;
        blob.extend_from_slice(&w_bytes);
        let m_off = blob.len() as u64;
        blob.extend_from_slice(&m_bytes);
        fs::write(&bin_path, &blob).unwrap();

        let specs = vec![
            FileRangeSpec {
                meta: TensorBatchMeta {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![128],
                    expected_bytes: w_bytes.len(),
                },
                file_offset: w_off,
            },
            FileRangeSpec {
                meta: TensorBatchMeta {
                    name: "w".to_string(),
                    tensor_class: TensorClass::M,
                    dtype: DType::F32,
                    shape: vec![128],
                    expected_bytes: m_bytes.len(),
                },
                file_offset: m_off,
            },
        ];

        let store = SeriesStore::create(
            &dir.join("store"),
            SeriesConfig {
                direct_segment_threshold_bytes: 1,
                ..SeriesConfig::default()
            },
        )
        .unwrap();
        store
            .ingest_step_from_file_ranges(0, &bin_path, specs.clone(), &[])
            .unwrap();
        let step = store.read_step(0).unwrap();
        assert_eq!(step.tensors[0].data, w_bytes);
        assert_eq!(step.tensors[1].data, m_bytes);
        store.verify().unwrap();

        // Truncated file returns clean Io/UnexpectedEof error (never panics or SIGBUS)
        fs::write(&bin_path, &blob[..blob.len() - 8]).unwrap();
        let err = store
            .ingest_step_from_file_ranges(1, &bin_path, specs, &[])
            .unwrap_err();
        assert!(matches!(err, ChronosError::Io(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn staging_pool_oom_risk_warning_emits_when_exceeding_half_per_rank_ram() {
        let dir = temp_dir("staging_oom_warn");
        let avail = crate::sysmem::available_ram_per_rank_bytes().unwrap_or(1024 * 1024 * 1024);
        let huge_pool = usize::try_from((avail / 2).saturating_add(1024 * 1024)).unwrap_or(usize::MAX);
        let cfg = SeriesConfig {
            async_staging_pool_bytes: huge_pool,
            exact_cache_budget: CacheBudget::Bytes(1024),
            ..SeriesConfig::default()
        };
        let store = SeriesStore::create(&dir, cfg).unwrap();
        let diags = store.diagnostics();
        assert!(
            diags.iter().any(|w| w.code == "staging_pool_oom_risk" && w.severity == WarningSeverity::Resource),
            "expected staging_pool_oom_risk in diagnostics, got: {diags:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase0_read_small_list_selective_nd_slice_and_multi_file_ranges() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let dir = temp_dir("phase0_primitives");
        let store_dir = dir.join("store");
        let store = SeriesStore::create(&store_dir, SeriesConfig::default()).unwrap();

        // Multi-chunk 2D/3D/4D tensors + Derived RNE + SmallRecords
        let rows = 300usize;
        let cols = 256usize; // 76,800 elems > 65,536 -> 2 chunks
        let mut w0_f32 = Vec::with_capacity(rows * cols * 4);
        let mut w0_bf16 = Vec::with_capacity(rows * cols * 2);
        for i in 0..(rows * cols) {
            let val = ((i % 97) as f32 - 48.0) * 0.03125;
            w0_f32.extend_from_slice(&val.to_le_bytes());
            let bf = crate::derived::rne_f32_to_bf16(val.to_bits());
            w0_bf16.extend_from_slice(&bf.to_le_bytes());
        }
        let t3d: Vec<u8> = (0..(4 * 6 * 8)).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let t4d: Vec<u8> = (0..(2 * 3 * 4 * 5))
            .flat_map(|i| ((i as i16) * 3).to_le_bytes())
            .collect();

        store
            .ingest_step(
                0,
                &[
                    TensorInput {
                        name: "mat".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![rows as u64, cols as u64],
                        data: w0_f32.clone(),
                    },
                    TensorInput {
                        name: "mat".to_string(),
                        tensor_class: TensorClass::Derived,
                        dtype: DType::BF16,
                        shape: vec![rows as u64, cols as u64],
                        data: w0_bf16.clone(),
                    },
                    TensorInput {
                        name: "t3d".to_string(),
                        tensor_class: TensorClass::Master,
                        dtype: DType::F32,
                        shape: vec![4, 6, 8],
                        data: t3d.clone(),
                    },
                    TensorInput {
                        name: "t4d".to_string(),
                        tensor_class: TensorClass::Buffer,
                        dtype: DType::I16,
                        shape: vec![2, 3, 4, 5],
                        data: t4d.clone(),
                    },
                ],
                &[SmallRecord {
                    step_id: 0,
                    name: "meta".to_string(),
                    data: b"{\"step\":0}".to_vec(),
                }],
            )
            .unwrap();
        store.flush().unwrap();

        // 1. read_small_records & list_step_tensors
        let smalls = store.read_small_records(0).unwrap();
        assert_eq!(smalls.len(), 1);
        assert_eq!(smalls[0].name, "meta");
        assert_eq!(smalls[0].data, b"{\"step\":0}");

        let schemas = store.list_step_tensors(0).unwrap();
        assert_eq!(schemas.len(), 4);

        // 2. read_tensors selecting ONLY Derived without Master (verifies fallback fix)
        let sel = store
            .read_tensors(
                0,
                &[
                    ("t4d".to_string(), TensorClass::Buffer),
                    ("mat".to_string(), TensorClass::Derived),
                ],
            )
            .unwrap();
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].name, "t4d");
        assert_eq!(sel[0].data, t4d);
        assert_eq!(sel[1].name, "mat");
        assert_eq!(sel[1].tensor_class, TensorClass::Derived);
        assert_eq!(sel[1].data, w0_bf16);

        // 3. read_tensor_nd_slice across chunk boundary on Derived BF16 (2D column slice)
        let (dt, sl_shape, sl_bytes) = store
            .read_tensor_nd_slice(0, "mat", TensorClass::Derived, &[240, 100], &[30, 50])
            .unwrap();
        assert_eq!(dt, DType::BF16);
        assert_eq!(sl_shape, vec![30, 50]);
        let mut expected_2d = Vec::with_capacity(30 * 50 * 2);
        for r in 240..270 {
            let row_off = (r * cols + 100) * 2;
            expected_2d.extend_from_slice(&w0_bf16[row_off..row_off + 50 * 2]);
        }
        assert_eq!(sl_bytes, expected_2d);

        // 4. 3D & 4D slices
        let (_, s3, b3) = store
            .read_tensor_nd_slice(0, "t3d", TensorClass::Master, &[1, 2, 3], &[2, 3, 4])
            .unwrap();
        assert_eq!(s3, vec![2, 3, 4]);
        let mut exp3 = Vec::new();
        for i0 in 1..3 {
            for i1 in 2..5 {
                for i2 in 3..7 {
                    let off = ((i0 * 6 + i1) * 8 + i2) * 4;
                    exp3.extend_from_slice(&t3d[off..off + 4]);
                }
            }
        }
        assert_eq!(b3, exp3);

        let (_, s4, b4) = store
            .read_tensor_nd_slice(0, "t4d", TensorClass::Buffer, &[0, 1, 2, 1], &[2, 1, 2, 3])
            .unwrap();
        assert_eq!(s4, vec![2, 1, 2, 3]);
        let mut exp4 = Vec::new();
        for i0 in 0..2 {
            for i1 in 1..2 {
                for i2 in 2..4 {
                    for i3 in 1..4 {
                        let off = (((i0 * 3 + i1) * 4 + i2) * 5 + i3) * 2;
                        exp4.extend_from_slice(&t4d[off..off + 2]);
                    }
                }
            }
        }
        assert_eq!(b4, exp4);

        // 5. MultiFileRangeBatchProvider
        let f0 = dir.join("shard0.bin");
        let f1 = dir.join("shard1.bin");
        let mut b_f0 = vec![0xAAu8; 32];
        b_f0.extend_from_slice(&t3d);
        let mut b_f1 = vec![0xBBu8; 16];
        b_f1.extend_from_slice(&t4d);
        fs::write(&f0, &b_f0).unwrap();
        fs::write(&f1, &b_f1).unwrap();

        let multi_specs = vec![
            MultiFileRangeSpec {
                meta: TensorBatchMeta {
                    name: "t3d".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![4, 6, 8],
                    expected_bytes: t3d.len(),
                },
                file_idx: 0,
                file_offset: 32,
            },
            MultiFileRangeSpec {
                meta: TensorBatchMeta {
                    name: "t4d".to_string(),
                    tensor_class: TensorClass::Buffer,
                    dtype: DType::I16,
                    shape: vec![2, 3, 4, 5],
                    expected_bytes: t4d.len(),
                },
                file_idx: 1,
                file_offset: 16,
            },
        ];
        store
            .ingest_step_from_multi_file_ranges(1, &[f0, f1], multi_specs, &[])
            .unwrap();
        let got1 = store
            .read_tensors(
                1,
                &[
                    ("t3d".to_string(), TensorClass::Master),
                    ("t4d".to_string(), TensorClass::Buffer),
                ],
            )
            .unwrap();
        assert_eq!(got1[0].data, t3d);
        assert_eq!(got1[1].data, t4d);

        // 6. PinnedExternal drops promptly without leaking into exact_prev_cache
        struct DropTracker {
            data: Vec<u8>,
            dropped: Arc<AtomicBool>,
        }
        impl AsRef<[u8]> for DropTracker {
            fn as_ref(&self) -> &[u8] {
                &self.data
            }
        }
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let pinned_tb = TensorBytes::from_pinned_external(DropTracker {
            data: t3d.clone(),
            dropped: Arc::clone(&dropped),
        });
        store
            .ingest_step_async_shared(
                2,
                vec![SharedTensorInput {
                    name: "t3d".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![4, 6, 8],
                    data: pinned_tb,
                }],
                Vec::new(),
            )
            .unwrap();
        store.wait_async().unwrap();
        assert!(dropped.load(Ordering::SeqCst), "PinnedExternal was retained in cache or leaked");
        let got2 = store
            .read_tensors(2, &[("t3d".to_string(), TensorClass::Master)])
            .unwrap();
        assert_eq!(got2[0].data, t3d);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multihop_subkeyframe_skiptree_batch_span_trajectory_slice_and_average() {
        use crate::block::{default_transform_mode, encode_block, EncodeConfig};
        use crate::segment::CompactedSegmentWriter;
        use crate::types::{Codec, DerivedRule, SegmentTierState, TransformMode, DEFAULT_CHUNK_ELEMS};

        let dir = temp_dir("multihop_skiptree_batch_span");
        // 40 chunks (39 * 65_536 + 1024 = 2_556_928 elems -> [4, 4994, 128] 3D shape;
        // outer stride = 4994 * 128 = 639,232 elems >> 65,536 so N-D slicing across dim 0
        // creates non-adjacent `contig_runs` separated by unselected gap chunks).
        let blocks_3d = 4usize;
        let rows = 4_994usize;
        let cols = 128usize;
        let n_elems = blocks_3d * rows * cols;
        assert_eq!(n_elems.div_ceil(DEFAULT_CHUNK_ELEMS as usize), 40);

        let mut cfg = SeriesConfig::default();
        cfg.view.enabled = false;
        cfg.max_chain_depth = 8;
        let store = SeriesStore::create_with_schema(
            &dir,
            cfg,
            &[
                (
                    "w".to_string(),
                    TensorClass::Master,
                    DType::F32,
                    vec![blocks_3d as u64, rows as u64, cols as u64],
                ),
                (
                    "w".to_string(),
                    TensorClass::Derived,
                    DType::BF16,
                    vec![blocks_3d as u64, rows as u64, cols as u64],
                ),
            ],
        )
        .unwrap();
        let mut manifest = store.manifest_snapshot();
        drop(store);

        // Build 6 steps forming a multi-hop branching Skip-Tree:
        //   0: None (d=0)
        //   2: SubKeyframe(ref=0, d=1)
        //   3: SubPrev(ref=2, d=2)
        //   4: SubKeyframe(ref=0, d=1)
        //   6: SubKeyframe(ref=4, d=2)  <-- multi-hop SubKeyframe -> SubKeyframe!
        //   7: SubPrev(ref=6, d=3)
        let topo: &[(u64, PredMode, u8, u64)] = &[
            (0, PredMode::None, 0, 0),
            (2, PredMode::SubKeyframe, 1, 0),
            (3, PredMode::SubPrev, 2, 2),
            (4, PredMode::SubKeyframe, 1, 0),
            (6, PredMode::SubKeyframe, 2, 4),
            (7, PredMode::SubPrev, 3, 6),
        ];

        // Use pseudo-random mantissa bits so the 6 compressed blocks exceed `2 MiB` total,
        // exercising the `nodes.len() >= 4 && est_bytes >= 2 MiB` parallel prefetch branch.
        let mut base_f32 = Vec::with_capacity(n_elems);
        let mut rng_state = 0xCAFE_BABE_1234_5678u64;
        for i in 0..n_elems {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = ((rng_state >> 63) as u32) << 31;
            let exp = (121u32 + ((i + (rng_state >> 48) as usize) % 6) as u32) << 23;
            let mant = ((rng_state >> 16) as u32) & 0x007F_FFFF;
            base_f32.push(f32::from_bits(sign | exp | mant));
        }

        let mut raw_master: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let mut raw_derived: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        for &(sid, _, _, _) in topo {
            let mut m = Vec::with_capacity(n_elems * 4);
            let mut d = Vec::with_capacity(n_elems * 2);
            let mut step_rng = 0x9E37_79B9_7F4A_7C15u64 ^ sid;
            for (i, &bval) in base_f32.iter().enumerate() {
                step_rng = step_rng
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                let jitter = (((step_rng >> 40) as i32 - 8_388_608) as f32) * 1e-10;
                let v = bval + (sid as f32) * 2.5e-4 + jitter;
                let bits = v.to_bits();
                m.extend_from_slice(&bits.to_le_bytes());
                let mut bf = rne_f32_to_bf16(bits);
                // Inject deterministic sparse RNE exception every 50,000 elements
                if i % 50_000 == (sid as usize) {
                    bf ^= 0x0001;
                }
                d.extend_from_slice(&bf.to_le_bytes());
            }
            raw_master.insert(sid, m);
            raw_derived.insert(sid, d);
        }

        let mut seg_writer = CompactedSegmentWriter::create(&dir, 0).unwrap();
        for &(sid, pmode, depth, ref_sid) in topo {
            let mut ecfg = EncodeConfig::baseline(0, sid, TensorClass::Master, DType::F32, 3);
            ecfg.pred_mode = pmode;
            ecfg.chain_depth = depth;
            ecfg.ref_step_id = ref_sid;
            ecfg.transform_mode = default_transform_mode(DType::F32, pmode);
            let ref_slice = if pmode == PredMode::None {
                None
            } else {
                Some(raw_master[&ref_sid].as_slice())
            };
            let m_blk = encode_block(&raw_master[&sid], ref_slice, &ecfg, None).unwrap();
            seg_writer
                .write_block_bytes(sid, 0, TensorClass::Master, pmode, depth, ref_sid, &m_blk)
                .unwrap();

            let dcfg = EncodeConfig {
                tensor_id: 1,
                step_id: sid,
                ref_step_id: 0,
                block_version: 1,
                tensor_class: TensorClass::Derived,
                dtype: DType::BF16,
                pred_mode: PredMode::None,
                transform_mode: TransformMode::DerivedExceptions,
                derived_rule: DerivedRule::RneBf16,
                codec: Codec::None,
                chain_depth: 0,
                zstd_level: 0,
                chunk_elems: DEFAULT_CHUNK_ELEMS,
            };
            let d_blk = encode_block(
                &raw_derived[&sid],
                Some(raw_master[&sid].as_slice()),
                &dcfg,
                None,
            )
            .unwrap();
            seg_writer
                .write_block_bytes(sid, 1, TensorClass::Derived, PredMode::None, 0, 0, &d_blk)
                .unwrap();
        }
        let (meta, _) = seg_writer
            .finish(0, 7, topo.len() as u32, crate::types::BATCH_ID_UNPARTITIONED, SegmentTierState::Full)
            .unwrap();
        manifest.segments.push(meta);
        manifest.save_atomic(&dir).unwrap();

        let reopened = SeriesStore::open(&dir, None).unwrap();
        let rep = reopened.verify().unwrap();
        assert_eq!(rep.n_steps, 6);
        assert_eq!(rep.verified_blocks, 12);

        // 1) Trajectory across both Master and Derived (exercises prefetch_batch_spans + direct in-place slice writes)
        let sids: Vec<u64> = topo.iter().map(|t| t.0).collect();
        let traj_m = reopened
            .read_tensor_trajectory("w", TensorClass::Master, Some(&sids))
            .unwrap();
        let traj_d = reopened
            .read_tensor_trajectory("w", TensorClass::Derived, Some(&sids))
            .unwrap();
        for ((sid_m, _, _, bytes_m), (sid_d, _, _, bytes_d)) in traj_m.iter().zip(traj_d.iter()) {
            assert_eq!(&raw_master[sid_m], bytes_m);
            assert_eq!(&raw_derived[sid_d], bytes_d);
        }

        // 2) 1D slice crossing chunks 1..=3 on leaf step 7
        let (_, _, sl_m) = reopened
            .read_tensor_slice(7, "w", TensorClass::Master, 70_000, 210_000)
            .unwrap();
        assert_eq!(&sl_m, &raw_master[&7][70_000 * 4..210_000 * 4]);
        let (_, _, sl_d) = reopened
            .read_tensor_slice(7, "w", TensorClass::Derived, 70_000, 210_000)
            .unwrap();
        assert_eq!(&sl_d, &raw_derived[&7][70_000 * 2..210_000 * 2]);

        // 3) Sparse non-adjacent multi-run 3D N-D slice on leaf step 7:
        //    `blocks [0..4) x rows [10..20) x cols [16..48)` selects 4 disjoint non-adjacent chunks
        //    separated by ~9.75 unselected gap chunks (`contig_runs.len() == 4`).
        let (_, nd_shape, nd_d) = reopened
            .read_tensor_nd_slice(7, "w", TensorClass::Derived, &[0, 10, 16], &[4, 10, 32])
            .unwrap();
        assert_eq!(nd_shape, vec![4, 10, 32]);
        let mut expected_nd = Vec::with_capacity(4 * 10 * 32 * 2);
        for blk in 0..4 {
            for r in 10..20 {
                let base_elem = (blk * rows + r) * cols;
                let b0 = (base_elem + 16) * 2;
                let b1 = (base_elem + 48) * 2;
                expected_nd.extend_from_slice(&raw_derived[&7][b0..b1]);
            }
        }
        assert_eq!(nd_d, expected_nd);

        // 4) Streaming average across leaves `[3, 7]` decodes each active ancestor strictly once per chunk (`6` nodes * `40` chunks = `240` chunk decodes)
        let decode_counter = AtomicUsize::new(0);
        let avg_out = dir.join("skiptree_avg.safetensors");
        let avg_rep = reopened
            .average_steps_to_safetensors_impl(
                &[3, 7],
                None,
                TensorClass::Derived,
                &avg_out,
                Some(&decode_counter),
            )
            .unwrap();
        assert_eq!(avg_rep.n_steps, 2);
        assert_eq!(decode_counter.load(Ordering::Relaxed), 6 * 40);

        let _ = fs::remove_dir_all(&dir);
    }
