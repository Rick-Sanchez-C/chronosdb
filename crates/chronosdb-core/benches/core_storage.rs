use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::hint::black_box;

const DEFAULT_BENCH_SAMPLES: usize = 30;

use chronosdb_core::derived::rne_f32_to_bf16;
use chronosdb_core::segment::{
    SegBlockEntry, SegSmallEntry, SegSummaryEntry, SegViewEntry, SegmentIndexTable, SegmentReader,
    SEC_OPTIMIZER, SEC_SMALL, SEC_SUMMARY, SEC_VIEW, SEC_WEIGHTS,
};
use chronosdb_core::series::{CacheBudget, SeriesConfig, SeriesStore, TensorInput};
use chronosdb_core::types::{Codec, DType, PlaneCodec, PredMode, TensorClass};
use chronosdb_core::view::ViewConfig;
use chronosdb_core::wire::{
    encode_standard_payload, parse_standard_payload, BlockHeader, PlaneDesc, SmallRecord,
    BLOCK_HEADER_LEN_V2, WIRE_VERSION_V2,
};

fn bench_wire(c: &mut Criterion) {
    let mut group = c.benchmark_group("wire");
    let n_chunks = 8u32;
    let n_planes = 4usize;
    let chunk_elems = vec![65_536u32; n_chunks as usize];
    let chunk_hashes = vec![0x1122_3344_5566_7788u64; n_chunks as usize];
    let plane_chunk_bytes = 32 * 1024usize;
    let plane_data = vec![0xABu8; (n_chunks as usize) * n_planes * plane_chunk_bytes];
    let mut descs = Vec::with_capacity((n_chunks as usize) * n_planes);
    for i in 0..((n_chunks as usize) * n_planes) {
        descs.push(PlaneDesc {
            codec: PlaneCodec::Zstd,
            payload_offset: (i * plane_chunk_bytes) as u64,
            compressed_len: plane_chunk_bytes as u32,
        });
    }
    let header = BlockHeader {
        version: WIRE_VERSION_V2,
        flags: 0,
        header_len: BLOCK_HEADER_LEN_V2,
        tensor_id: 0,
        step_id: 1,
        ref_step_id: 0,
        block_version: 1,
        tensor_class: TensorClass::Master,
        dtype: DType::F32,
        pred_mode: PredMode::SubPrev,
        transform_mode: chronosdb_core::TransformMode::BytePlanes,
        derived_rule: chronosdb_core::DerivedRule::None,
        codec: Codec::Zstd,
        chain_depth: 1,
        zstd_level: 3,
        chunk_elems: 65_536,
        n_chunks,
        n_elems: u64::from(n_chunks) * 65_536,
        payload_len: (chunk_elems.len() * 4 + chunk_hashes.len() * 8 + descs.len() * 4 + plane_data.len()) as u64,
        value_hash: 0x1234_5678_9ABC_DEF0,
        header_crc: 0,
    };

    let payload = encode_standard_payload(&chunk_elems, &chunk_hashes, &descs, &plane_data).unwrap();
    group.throughput(Throughput::Bytes(payload.len() as u64));
    group.bench_function("encode_standard_payload_1mib", |b| {
        b.iter(|| encode_standard_payload(black_box(&chunk_elems), black_box(&chunk_hashes), black_box(&descs), black_box(&plane_data)).unwrap());
    });
    group.bench_function("parse_standard_payload_1mib", |b| {
        b.iter(|| parse_standard_payload(black_box(&payload), black_box(&header)).unwrap());
    });

    let sr = SmallRecord {
        step_id: 42,
        name: "trainer_state".to_string(),
        data: vec![0x5Au8; 64 * 1024],
    };
    group.throughput(Throughput::Bytes(sr.data.len() as u64));
    group.bench_function("small_record_encode_zstd_64kib", |b| {
        b.iter(|| black_box(&sr).encode(Codec::Zstd, 3).unwrap());
    });
    let sr_encoded = sr.encode(Codec::Zstd, 3).unwrap();
    group.bench_function("small_record_decode_zstd_64kib", |b| {
        b.iter(|| SmallRecord::decode(black_box(&sr_encoded)).unwrap());
    });

    group.finish();
}

fn bench_segment_index_and_open(c: &mut Criterion) {
    let mut group = c.benchmark_group("segment");
    let n_tensors = 512u32;
    let n_steps = 16u64;

    let mut table = SegmentIndexTable::default();
    let mut off = 0u64;
    let sum_start = off;
    for sid in 0..n_steps {
        for tid in 0..n_tensors {
            table.summaries.push(SegSummaryEntry {
                step_id: sid,
                tensor_id: tid,
                file_offset: off,
                total_len: 356,
            });
            off += 356;
        }
    }
    table.section_spans[SEC_SUMMARY] = (sum_start, off - sum_start);

    let view_start = off;
    for sid in 0..n_steps {
        for tid in 0..n_tensors {
            table.views.push(SegViewEntry {
                step_id: sid,
                tensor_id: tid,
                ref_step_id: if sid == 0 { u64::MAX } else { sid - 1 },
                file_offset: off,
                total_len: 512,
            });
            off += 512;
        }
    }
    table.section_spans[SEC_VIEW] = (view_start, off - view_start);

    let wts_start = off;
    for sid in 0..n_steps {
        for tid in 0..n_tensors {
            table.blocks.push(SegBlockEntry {
                step_id: sid,
                tensor_id: tid,
                tensor_class: TensorClass::Master,
                pred_mode: if sid == 0 { PredMode::None } else { PredMode::SubPrev },
                chain_depth: if sid == 0 { 0 } else { 1 },
                ref_step_id: if sid == 0 { u64::MAX } else { sid - 1 },
                file_offset: off,
                total_len: 1024,
            });
            off += 1024;
        }
    }
    table.section_spans[SEC_WEIGHTS] = (wts_start, off - wts_start);

    let opt_start = off;
    for sid in 0..n_steps {
        for tid in 0..n_tensors {
            table.blocks.push(SegBlockEntry {
                step_id: sid,
                tensor_id: tid,
                tensor_class: TensorClass::M,
                pred_mode: PredMode::None,
                chain_depth: 0,
                ref_step_id: u64::MAX,
                file_offset: off,
                total_len: 1024,
            });
            off += 1024;
        }
    }
    table.section_spans[SEC_OPTIMIZER] = (opt_start, off - opt_start);

    let sml_start = off;
    for sid in 0..n_steps {
        table.smalls.push(SegSmallEntry {
            step_id: sid,
            name: "cfg".to_string(),
            file_offset: off,
            total_len: 128,
        });
        off += 128;
    }
    table.section_spans[SEC_SMALL] = (sml_start, off - sml_start);

    let raw_idx = table.encode_raw().unwrap();
    group.throughput(Throughput::Bytes(raw_idx.len() as u64));
    group.bench_function("segment_index_encode_512x16", |b| {
        b.iter(|| black_box(&table).encode_raw().unwrap());
    });
    group.bench_function("segment_index_decode_512x16", |b| {
        b.iter(|| SegmentIndexTable::decode_raw(black_box(&raw_idx)).unwrap());
    });

    // Real SegmentReader::open on a 512-tensor flushed segment
    let dir = std::env::temp_dir().join(format!("chronosdb_bench_seg_open_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut cfg = SeriesConfig::default();
    cfg.view.enabled = false;
    let store = SeriesStore::create(&dir, cfg).unwrap();
    let payload: Vec<u8> = (0..64).flat_map(|i| (i as f32).to_bits().to_le_bytes()).collect();
    let inputs: Vec<TensorInput> = (0..512)
        .map(|tid| TensorInput {
            name: format!("layer.{tid}.weight"),
            tensor_class: TensorClass::Master,
            dtype: DType::F32,
            shape: vec![64],
            data: payload.clone(),
        })
        .collect();
    store.ingest_step_owned(0, inputs, vec![]).unwrap();
    store.flush().unwrap();
    drop(store);

    let seg_path = dir.join("s000000.seg");
    group.bench_function("segment_reader_open_512_tensors", |b| {
        b.iter(|| SegmentReader::open(black_box(&seg_path), 0).unwrap());
    });
    let _ = std::fs::remove_dir_all(&dir);

    group.finish();
}

fn bench_average_steps(c: &mut Criterion) {
    let mut group = c.benchmark_group("average_steps");
    group.sample_size(DEFAULT_BENCH_SAMPLES);

    let n_elems = 4 * 1024 * 1024usize; // 16 MiB F32 Master + 8 MiB BF16 Derived
    let n_steps = 10u64;
    let base_dir = std::env::temp_dir().join(format!("chronosdb_bench_avg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).unwrap();

    let step_inputs: Vec<(Vec<u8>, Vec<u8>)> = (0..n_steps)
        .map(|sid| {
            let mut m_bytes = Vec::with_capacity(n_elems * 4);
            let mut d_bytes = Vec::with_capacity(n_elems * 2);
            for i in 0..n_elems {
                let v = (((i % 1024) as f32) - 512.0) * 1e-3 + (sid as f32) * 1e-4;
                m_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                d_bytes.extend_from_slice(&rne_f32_to_bf16(v.to_bits()).to_le_bytes());
            }
            (m_bytes, d_bytes)
        })
        .collect();

    let populate_store = |dir: &std::path::Path, budget: CacheBudget| -> SeriesStore {
        let cfg = SeriesConfig {
            segment_steps: 16,
            max_chain_depth: 8,
            min_delta_savings_pct: 0,
            exact_cache_budget: budget,
            view: ViewConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let store = SeriesStore::create(dir, cfg).unwrap();
        for (sid, (m_bytes, d_bytes)) in step_inputs.iter().enumerate() {
            store
                .ingest_step_owned(
                    sid as u64,
                    vec![
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Master,
                            dtype: DType::F32,
                            shape: vec![n_elems as u64],
                            data: m_bytes.clone(),
                        },
                        TensorInput {
                            name: "w".to_string(),
                            tensor_class: TensorClass::Derived,
                            dtype: DType::BF16,
                            shape: vec![n_elems as u64],
                            data: d_bytes.clone(),
                        },
                    ],
                    vec![],
                )
                .unwrap();
        }
        store.flush().unwrap();
        drop(store);
        SeriesStore::open(dir, None).unwrap()
    };

    let dir_sub_prev = base_dir.join("sub_prev_d8");
    let dir_sub_kf = base_dir.join("sub_kf_star");
    let store_sub_prev = populate_store(&dir_sub_prev, CacheBudget::Bytes(256 * 1024 * 1024));
    let store_sub_kf = populate_store(&dir_sub_kf, CacheBudget::Bytes(0));
    let step_ids: Vec<u64> = (0..n_steps).collect();
    let out_prev = base_dir.join("avg_prev.safetensors");
    let out_kf = base_dir.join("avg_kf.safetensors");

    group.throughput(Throughput::Bytes((n_elems * 2 * (n_steps as usize)) as u64));
    group.bench_function("average_steps_derived_sub_prev_10x16mib", |b| {
        b.iter(|| {
            store_sub_prev
                .average_steps_to_safetensors(
                    black_box(&step_ids),
                    None,
                    TensorClass::Derived,
                    black_box(&out_prev),
                )
                .unwrap()
        });
    });
    group.bench_function("average_steps_derived_sub_keyframe_10x16mib", |b| {
        b.iter(|| {
            store_sub_kf
                .average_steps_to_safetensors(
                    black_box(&step_ids),
                    None,
                    TensorClass::Derived,
                    black_box(&out_kf),
                )
                .unwrap()
        });
    });

    drop(store_sub_prev);
    drop(store_sub_kf);
    let _ = std::fs::remove_dir_all(&base_dir);
    group.finish();
}

criterion_group!(benches, bench_wire, bench_segment_index_and_open, bench_average_steps);
criterion_main!(benches);
