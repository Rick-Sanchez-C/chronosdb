//! Acceptance Test T3: v2 WAL Crash Recovery Across 50 Random Truncation Offsets & Mid-Flush Crash States (`US-02`, `US-06`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use chronosdb_core::{
    scan_wal, segment_filename, DType, SeriesConfig, SeriesStore, SmallRecord, TensorClass,
    TensorInput, WAL_FILENAME,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "chronosdb_t3_v2_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn make_step(step: u64) -> (Vec<TensorInput>, Vec<SmallRecord>) {
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| ((i as f32) * 0.25 + step as f32).to_bits().to_le_bytes())
        .collect();
    let tensors = vec![TensorInput {
        name: "w".to_string(),
        tensor_class: TensorClass::Master,
        dtype: DType::F32,
        shape: vec![1024],
        data,
    }];
    let smalls = vec![SmallRecord {
        step_id: step,
        name: "meta".to_string(),
        data: format!("step={step}").into_bytes(),
    }];
    (tensors, smalls)
}

#[test]
fn t3_wal_crash_recovery_across_50_random_truncation_offsets() {
    let dir = temp_dir("wal_trunc50");
    let cfg = SeriesConfig {
        segment_steps: 32, // Keep all 8 steps inside wal.log
        ..Default::default()
    };
    let series = SeriesStore::create(&dir, cfg).unwrap();

    let mut originals = Vec::new();
    for step in 0u64..8 {
        let (tensors, smalls) = make_step(step);
        series.ingest_step(step, &tensors, &smalls).unwrap();
        originals.push((tensors, smalls));
    }

    let wal_path = dir.join(WAL_FILENAME);
    let full_bytes = fs::read(&wal_path).unwrap();
    let file_len = full_bytes.len();
    assert!(file_len > 200);

    // Un-truncated WAL must scan cleanly with 0 truncated tail bytes
    let (steps_full, _, trunc_full) = scan_wal(&wal_path, true).unwrap();
    assert_eq!(trunc_full, 0);
    assert_eq!(steps_full.len(), 8);

    // Deterministic pseudo-random selection of 50 cut offsets spanning CKBK, CKSM, CKVW, CKSU, and CKCM.
    let mut seed = 0xdead_beef_cafe_1234u64;
    let mut cuts = vec![0usize, 3, 40, file_len - 1, file_len - 17];
    while cuts.len() < 50 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let off = ((seed >> 16) as usize) % file_len;
        if !cuts.contains(&off) {
            cuts.push(off);
        }
    }

    let mut nonempty_recoveries = 0usize;
    let mut verified_tail_truncate = false;

    for (i, &cut) in cuts.iter().enumerate() {
        let trunc_dir = temp_dir(&format!("cut_{i}"));
        fs::copy(dir.join("manifest.bin"), trunc_dir.join("manifest.bin")).unwrap();
        fs::write(trunc_dir.join(WAL_FILENAME), &full_bytes[..cut]).unwrap();

        if cut > 0 && cut < file_len {
            assert!(
                SeriesStore::open(&trunc_dir, None).is_err(),
                "strict open() must fail on non-empty truncated WAL cut={cut}"
            );
        }

        let (recovered_store, report) = SeriesStore::open_recover(&trunc_dir, None).unwrap();
        let recovered_steps = recovered_store.step_ids();

        let expected_steps: Vec<u64> = (0..recovered_steps.len() as u64).collect();
        assert_eq!(recovered_steps, expected_steps);

        if !recovered_steps.is_empty() {
            nonempty_recoveries += 1;
            let rep = recovered_store.verify().unwrap();
            assert_eq!(rep.n_steps, recovered_steps.len());
            for &sid in &recovered_steps {
                let sdata = recovered_store.read_step(sid).unwrap();
                assert_eq!(sdata.tensors, originals[sid as usize].0);
                assert_eq!(sdata.small_records, originals[sid as usize].1);
            }
            let views = recovered_store.read_view(None, None).unwrap();
            assert_eq!(views.len(), recovered_steps.len());
            let sums = recovered_store.read_summary(None, None).unwrap();
            assert_eq!(sums.len(), recovered_steps.len());
        }

        if report.truncated_wal_tail_bytes > 0 {
            verified_tail_truncate = true;
            // Subsequent strict open must succeed after open_recover truncated the torn tail
            drop(recovered_store);
            let strict_reopened = SeriesStore::open(&trunc_dir, None).unwrap();
            assert_eq!(strict_reopened.step_ids(), expected_steps);
        }

        let _ = fs::remove_dir_all(&trunc_dir);
    }

    assert!(nonempty_recoveries > 0);
    assert!(verified_tail_truncate);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t3_mid_flush_crash_recovery_orphan_tmp_unregistered_seg_and_wal_dedup() {
    let dir = temp_dir("mid_flush");
    let cfg = SeriesConfig {
        segment_steps: 4,
        ..Default::default()
    };

    // 1) Simulate crash AFTER s000000.seg + manifest commit, BEFORE wal.log truncation
    let saved_wal_bytes;
    {
        let mut cfg_no_auto = cfg.clone();
        cfg_no_auto.segment_steps = 100;
        let store = SeriesStore::create(&dir, cfg_no_auto).unwrap();
        for step in 0u64..4 {
            let (t, s) = make_step(step);
            store.ingest_step(step, &t, &s).unwrap();
        }
        saved_wal_bytes = fs::read(dir.join(WAL_FILENAME)).unwrap();
        store.flush().unwrap();
        assert_eq!(store.segment_ids(), vec![0]);
    }
    // Restore WAL to simulate crash right before wal truncation, plus leave orphan .tmp & unregistered s000001.seg
    fs::write(dir.join(WAL_FILENAME), &saved_wal_bytes).unwrap();
    fs::write(dir.join("manifest.bin.tmp"), b"PARTIAL_TMP").unwrap();
    fs::write(dir.join("s000001.seg.tmp"), b"PARTIAL_SEG_TMP").unwrap();
    fs::write(dir.join(segment_filename(1)), b"ORPHAN_UNREGISTERED_SEG").unwrap();

    // Strict open must reject duplicate WAL steps
    assert!(SeriesStore::open(&dir, None).is_err());

    // open_recover cleans temp/orphan files, deduplicates WAL against s000000.seg, truncates WAL to 0
    let (recovered, report) = SeriesStore::open_recover(&dir, None).unwrap();
    assert_eq!(report.deduplicated_wal_steps, 4);
    assert_eq!(report.recovered_wal_steps, 0);
    assert_eq!(report.cleaned_temp_files, 3);
    assert_eq!(recovered.step_ids(), vec![0, 1, 2, 3]);
    assert_eq!(fs::metadata(dir.join(WAL_FILENAME)).unwrap().len(), 0);

    // Can continue appending step 4 seamlessly
    let (t4, s4) = make_step(4);
    recovered.ingest_step(4, &t4, &s4).unwrap();
    drop(recovered);

    let strict = SeriesStore::open(&dir, None).unwrap();
    assert_eq!(strict.step_ids(), vec![0, 1, 2, 3, 4]);
    assert_eq!(strict.verify().unwrap().n_steps, 5);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t3_direct_to_segment_crash_recovery_purges_orphan_seg_tmp_and_unregistered_seg() {
    let dir = temp_dir("direct_seg_crash");
    let cfg = SeriesConfig {
        direct_segment_threshold_bytes: 512, // Force Direct-to-Segment for 4 KiB steps
        ..Default::default()
    };

    let (t0, s0) = make_step(0);
    {
        let store = SeriesStore::create(&dir, cfg).unwrap();
        store.ingest_step(0, &t0, &s0).unwrap();
        assert_eq!(store.segment_ids(), vec![0]);
        assert_eq!(fs::metadata(dir.join(WAL_FILENAME)).unwrap().len(), 0);
    }

    // Simulate crash during step 1 Direct-to-Segment write before manifest.save_atomic()
    fs::write(dir.join("s000001.seg.tmp"), b"PARTIAL_DIRECT_SEG").unwrap();
    fs::write(dir.join(segment_filename(1)), b"UNREGISTERED_DIRECT_SEG").unwrap();

    let (recovered, report) = SeriesStore::open_recover(&dir, None).unwrap();
    assert_eq!(report.cleaned_temp_files, 2);
    assert_eq!(recovered.step_ids(), vec![0]);
    assert_eq!(recovered.read_step(0).unwrap().tensors, t0);
    assert_eq!(recovered.verify().unwrap().n_steps, 1);

    let _ = fs::remove_dir_all(&dir);
}
