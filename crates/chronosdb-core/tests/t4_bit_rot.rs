//! Acceptance Test T4: Bit-Rot Detection Across `manifest.bin`, `wal.log`, `CKSU`, `CKVW` (`xxh3`), `CKBK` (`xxh3`), and `CKSG` (`US-07`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crc32c::crc32c;

use chronosdb_core::{
    decode_block, decode_view_unit, segment_filename, ChronosError, DType, SegmentFooter,
    SeriesConfig, SeriesManifest, SeriesStore, SmallRecord, TensorClass, TensorInput,
    SEG_FOOTER_LEN_V2, VIEW_HEADER_LEN_V2, WAL_FILENAME,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "chronosdb_t4_v2_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn setup_flushed_and_wal(name: &str) -> (PathBuf, SeriesStore) {
    let dir = temp_dir(name);
    let mut cfg = SeriesConfig {
        segment_steps: 2,
        ..Default::default()
    };
    cfg.view.block_elems = 256;
    let store = SeriesStore::create(&dir, cfg).unwrap();

    for step in 0u64..3 {
        let data: Vec<u8> = (0..1024u32)
            .flat_map(|i| ((i as f32) * 0.125 + step as f32 * 0.01).to_bits().to_le_bytes())
            .collect();
        store
            .ingest_step(
                step,
                &[TensorInput {
                    name: "w".to_string(),
                    tensor_class: TensorClass::Master,
                    dtype: DType::F32,
                    shape: vec![1024],
                    data,
                }],
                &[SmallRecord {
                    step_id: step,
                    name: "rng".to_string(),
                    data: vec![0x77; 128],
                }],
            )
            .unwrap();
    }
    // Steps 0..=1 in s000000.seg; step 2 in wal.log
    (dir, store)
}

#[test]
fn t4a_bit_rot_in_manifest_bin_and_prev_fallback() {
    let (dir, _store) = setup_flushed_and_wal("manifest");
    let manifest_path = SeriesManifest::manifest_path(&dir);
    let orig = fs::read(&manifest_path).unwrap();

    for &offset in &[16usize, orig.len() - 5] {
        let mut flipped = orig.clone();
        flipped[offset] ^= 0x04;
        fs::write(&manifest_path, &flipped).unwrap();

        assert!(matches!(
            SeriesManifest::load_strict(&dir).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));
        assert!(matches!(
            SeriesStore::open(&dir, None).err().unwrap(),
            ChronosError::CrcMismatch { .. }
        ));
    }

    // open_recover falls back to valid manifest.bin.prev
    let (recovered, report) = SeriesStore::open_recover(&dir, None).unwrap();
    assert!(report.used_prev_manifest);
    assert!(!recovered.step_ids().is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t4b_bit_rot_in_wal_and_segment_footer_and_index() {
    let (dir, store) = setup_flushed_and_wal("seg_wal");
    drop(store);

    // 1) Flip 1 bit in CKSG footer
    let seg_path = dir.join(segment_filename(0));
    let orig_seg = fs::read(&seg_path).unwrap();
    let mut bad_footer = orig_seg.clone();
    let footer_off = bad_footer.len() - 10;
    bad_footer[footer_off] ^= 0x08;
    fs::write(&seg_path, &bad_footer).unwrap();
    assert!(matches!(
        SeriesStore::open(&dir, None).err().unwrap(),
        ChronosError::CrcMismatch { context: "SegmentFooter", .. }
    ));

    // 2) Flip 1 bit inside compressed SegmentIndexTable
    let footer = SegmentFooter::decode(&orig_seg[orig_seg.len() - SEG_FOOTER_LEN_V2..]).unwrap();
    let mut bad_idx = orig_seg.clone();
    bad_idx[footer.index_offset as usize + 2] ^= 0x01;
    fs::write(&seg_path, &bad_idx).unwrap();
    assert!(matches!(
        SeriesStore::open(&dir, None).err().unwrap(),
        ChronosError::CrcMismatch { context: "SegmentIndexTable", .. }
    ));

    // Restore valid segment, flip 1 bit in wal.log CKCM trailer
    fs::write(&seg_path, &orig_seg).unwrap();
    let wal_path = dir.join(WAL_FILENAME);
    let orig_wal = fs::read(&wal_path).unwrap();
    let mut bad_wal = orig_wal.clone();
    let wlen = bad_wal.len();
    bad_wal[wlen - 8] ^= 0x01;
    fs::write(&wal_path, &bad_wal).unwrap();
    assert!(matches!(
        SeriesStore::open(&dir, None).err().unwrap(),
        ChronosError::CrcMismatch { .. }
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t4c_bit_rot_in_view_xxh3_and_summary_and_exact_value_hash() {
    let (dir, store) = setup_flushed_and_wal("hashes");
    drop(store);

    let seg_path = dir.join(segment_filename(0));
    let orig_seg = fs::read(&seg_path).unwrap();
    let reader = chronosdb_core::SegmentReader::open(&seg_path, 0).unwrap();

    // 1) Corrupt Summary (CKSU) in Section 0
    let sum_e = reader.find_summary(0, 0).unwrap();
    let mut bad_sum = orig_seg.clone();
    bad_sum[sum_e.file_offset as usize + 24] ^= 0x01;
    fs::write(&seg_path, &bad_sum).unwrap();
    let reopened = SeriesStore::open(&dir, None).unwrap();
    assert!(matches!(
        reopened.read_summary(Some(&[0]), None).unwrap_err(),
        ChronosError::CrcMismatch { context: "TensorSummary", .. }
    ));
    assert!(matches!(
        reopened.verify().unwrap_err(),
        ChronosError::CrcMismatch { context: "TensorSummary", .. }
    ));

    // 2) Corrupt ViewUnit (CKVW) payload in Section 1 -> CrcMismatch
    fs::write(&seg_path, &orig_seg).unwrap();
    let view_e = reader.find_view(0, 0).unwrap();
    let mut bad_view = orig_seg.clone();
    bad_view[view_e.file_offset as usize + VIEW_HEADER_LEN_V2 as usize + 2] ^= 0x01;
    fs::write(&seg_path, &bad_view).unwrap();
    let reopened = SeriesStore::open(&dir, None).unwrap();
    assert!(matches!(
        reopened.read_view(Some(&[0]), None).unwrap_err(),
        ChronosError::CrcMismatch { context: "ViewPayload", .. }
    ));

    // 3) Re-sign CKVW payload CRC after flipping xxh3_64 -> HashMismatch
    fs::write(&seg_path, &orig_seg).unwrap();
    let mut view_bytes = reader.read_slice(view_e.file_offset, view_e.total_len).unwrap();
    let vlen = view_bytes.len();
    view_bytes[VIEW_HEADER_LEN_V2 as usize + 8] ^= 0x01;
    let new_pcrc = crc32c(&view_bytes[VIEW_HEADER_LEN_V2 as usize..vlen - 4]);
    view_bytes[vlen - 4..vlen].copy_from_slice(&new_pcrc.to_le_bytes());
    assert!(matches!(
        decode_view_unit(&view_bytes, None).unwrap_err(),
        ChronosError::HashMismatch { .. }
    ));

    // 4) Re-sign exact CKBK payload CRC after corrupting value_hash -> HashMismatch
    let blk_e = reader.find_block(0, 0, TensorClass::Master).unwrap();
    let mut blk_bytes = reader.read_slice(blk_e.file_offset, blk_e.total_len).unwrap();
    let mut patched_hdr = blk_bytes[..80].to_vec();
    patched_hdr[70] ^= 0x01; // inside value_hash
    let new_hcrc = crc32c(&patched_hdr[..76]);
    patched_hdr[76..80].copy_from_slice(&new_hcrc.to_le_bytes());
    blk_bytes[..80].copy_from_slice(&patched_hdr);
    assert!(matches!(
        decode_block(&blk_bytes, None, None).unwrap_err(),
        ChronosError::HashMismatch { .. }
    ));

    let _ = fs::remove_dir_all(&dir);
}
