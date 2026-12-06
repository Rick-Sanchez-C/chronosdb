use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

const DEFAULT_BENCH_SAMPLES: usize = 30;

use chronosdb_core::block::{
    decode_block, decode_block_in_place, encode_block, EncodeConfig, ParsedDiskBlock,
};
use chronosdb_core::derived::rne_f32_to_bf16;
use chronosdb_core::planes::{
    delta_split_planes, merge_planes, merge_planes_and_delta_decode_in_place,
    merge_planes_and_delta_decode_into, split_planes,
};
use chronosdb_core::series::{SeriesConfig, SeriesStore, TensorInput};
use chronosdb_core::summary::{SummaryAccumulator, TensorSummary};
use chronosdb_core::types::{
    Codec, DType, DerivedRule, PredMode, TensorClass, TransformMode, DEFAULT_CHUNK_ELEMS,
};
use chronosdb_core::view::{decode_view_unit, encode_view_unit, ViewConfig};

fn gen_f32_pair(n_elems: usize) -> (Vec<u8>, Vec<u8>) {
    let mut prev = Vec::with_capacity(n_elems * 4);
    let mut curr = Vec::with_capacity(n_elems * 4);
    for i in 0..n_elems {
        let base = ((i % 2048) as f32 - 1024.0) * 1e-3;
        let step_delta = (((i * 17) % 11) as f32 - 5.0) * 1e-5;
        prev.extend_from_slice(&base.to_bits().to_le_bytes());
        curr.extend_from_slice(&(base + step_delta).to_bits().to_le_bytes());
    }
    (prev, curr)
}

fn gen_bf16_pair_from_f32(prev_f32: &[u8], curr_f32: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let to_bf16 = |src: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() / 2);
        for c in src.chunks_exact(4) {
            let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            out.extend_from_slice(&rne_f32_to_bf16(bits).to_le_bytes());
        }
        out
    };
    (to_bf16(prev_f32), to_bf16(curr_f32))
}

fn bench_planes(c: &mut Criterion) {
    let mut group = c.benchmark_group("planes");
    for &byte_size in &[256 * 1024usize, 4 * 1024 * 1024usize] {
        let n_f32 = byte_size / 4;
        let (prev_f32, curr_f32) = gen_f32_pair(n_f32);
        let (prev_bf16, curr_bf16) = gen_bf16_pair_from_f32(&prev_f32, &curr_f32);
        let prev_i8: Vec<u8> = (0..byte_size).map(|i| (i % 127) as u8).collect();
        let curr_i8: Vec<u8> = prev_i8.iter().map(|&b| b.wrapping_add(1)).collect();

        group.throughput(Throughput::Bytes(byte_size as u64));

        group.bench_with_input(BenchmarkId::new("split_rotl1_f32", byte_size), &curr_f32, |b, data| {
            b.iter(|| split_planes(black_box(data), DType::F32, TransformMode::Rotl1BytePlanes).unwrap());
        });

        let planes_f32 = split_planes(&curr_f32, DType::F32, TransformMode::Rotl1BytePlanes).unwrap();
        let plane_refs_f32: Vec<&[u8]> = planes_f32.iter().map(Vec::as_slice).collect();
        group.bench_with_input(BenchmarkId::new("merge_rotl1_f32", byte_size), &plane_refs_f32, |b, refs| {
            b.iter(|| merge_planes(black_box(refs), n_f32, DType::F32, TransformMode::Rotl1BytePlanes).unwrap());
        });

        group.bench_with_input(
            BenchmarkId::new("delta_split_sub_prev_f32", byte_size),
            &(&curr_f32, &prev_f32),
            |b, (curr, prev)| {
                b.iter(|| {
                    delta_split_planes(
                        black_box(curr),
                        Some(black_box(prev)),
                        DType::F32,
                        TransformMode::BytePlanes,
                    )
                    .unwrap()
                });
            },
        );

        let delta_planes_f32 =
            delta_split_planes(&curr_f32, Some(&prev_f32), DType::F32, TransformMode::BytePlanes).unwrap();
        let delta_refs_f32: Vec<&[u8]> = delta_planes_f32.iter().map(Vec::as_slice).collect();
        let mut out_f32 = vec![0u8; byte_size];
        group.bench_with_input(
            BenchmarkId::new("merge_delta_into_f32", byte_size),
            &delta_refs_f32,
            |b, refs| {
                b.iter(|| {
                    merge_planes_and_delta_decode_into(
                        black_box(refs),
                        n_f32,
                        DType::F32,
                        TransformMode::BytePlanes,
                        Some(black_box(&prev_f32)),
                        &mut out_f32,
                    )
                    .unwrap();
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("merge_delta_in_place_f32", byte_size),
            &delta_refs_f32,
            |b, refs| {
                b.iter_batched(
                    || prev_f32.clone(),
                    |mut buf| {
                        merge_planes_and_delta_decode_in_place(
                            black_box(refs),
                            n_f32,
                            DType::F32,
                            TransformMode::BytePlanes,
                            &mut buf,
                        )
                        .unwrap();
                        black_box(buf);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        // BF16 & I8 variants at 256 KiB / 4 MiB byte budget
        let n_bf16 = curr_bf16.len() / 2;
        group.throughput(Throughput::Bytes(curr_bf16.len() as u64));
        group.bench_with_input(
            BenchmarkId::new("delta_split_sub_prev_bf16", curr_bf16.len()),
            &(&curr_bf16, &prev_bf16),
            |b, (curr, prev)| {
                b.iter(|| {
                    delta_split_planes(
                        black_box(curr),
                        Some(black_box(prev)),
                        DType::BF16,
                        TransformMode::BytePlanes,
                    )
                    .unwrap()
                });
            },
        );
        let delta_planes_bf16 =
            delta_split_planes(&curr_bf16, Some(&prev_bf16), DType::BF16, TransformMode::BytePlanes)
                .unwrap();
        let delta_refs_bf16: Vec<&[u8]> = delta_planes_bf16.iter().map(Vec::as_slice).collect();
        let mut out_bf16 = vec![0u8; curr_bf16.len()];
        group.bench_with_input(
            BenchmarkId::new("merge_delta_into_bf16", curr_bf16.len()),
            &delta_refs_bf16,
            |b, refs| {
                b.iter(|| {
                    merge_planes_and_delta_decode_into(
                        black_box(refs),
                        n_bf16,
                        DType::BF16,
                        TransformMode::BytePlanes,
                        Some(black_box(&prev_bf16)),
                        &mut out_bf16,
                    )
                    .unwrap();
                });
            },
        );

        group.throughput(Throughput::Bytes(byte_size as u64));
        group.bench_with_input(
            BenchmarkId::new("delta_split_identity_i8", byte_size),
            &(&curr_i8, &prev_i8),
            |b, (curr, prev)| {
                b.iter(|| {
                    delta_split_planes(
                        black_box(curr),
                        Some(black_box(prev)),
                        DType::I8,
                        TransformMode::Identity,
                    )
                    .unwrap()
                });
            },
        );
    }
    group.finish();
}

fn bench_block(c: &mut Criterion) {
    let mut group = c.benchmark_group("block");
    let n_elems = 512 * 1024usize; // 2 MiB f32 (8 chunks of 64K)
    let raw_bytes = (n_elems * 4) as u64;
    let (prev_f32, curr_f32) = gen_f32_pair(n_elems);
    let (_, mut curr_bf16) = gen_bf16_pair_from_f32(&prev_f32, &curr_f32);
    // Inject a few exceptions so DerivedRule::RneBf16 exercises exception encoding
    for idx in (0..n_elems).step_by(4096) {
        let off = idx * 2;
        curr_bf16[off] ^= 0x01;
    }

    let cfg_none_zstd = EncodeConfig::baseline(0, 0, TensorClass::Master, DType::F32, 3);
    let mut cfg_none_raw = EncodeConfig::baseline(0, 0, TensorClass::Master, DType::F32, 0);
    cfg_none_raw.codec = Codec::None;

    let cfg_sub_prev = EncodeConfig {
        tensor_id: 0,
        step_id: 1,
        ref_step_id: 0,
        block_version: 1,
        tensor_class: TensorClass::Master,
        dtype: DType::F32,
        pred_mode: PredMode::SubPrev,
        transform_mode: TransformMode::BytePlanes,
        derived_rule: DerivedRule::None,
        codec: Codec::Zstd,
        chain_depth: 1,
        zstd_level: 3,
        chunk_elems: DEFAULT_CHUNK_ELEMS,
    };

    let cfg_derived_rne = EncodeConfig {
        tensor_id: 0,
        step_id: 1,
        ref_step_id: 1,
        block_version: 1,
        tensor_class: TensorClass::Derived,
        dtype: DType::BF16,
        pred_mode: PredMode::None,
        transform_mode: TransformMode::DerivedExceptions,
        derived_rule: DerivedRule::RneBf16,
        codec: Codec::Zstd,
        chain_depth: 0,
        zstd_level: 3,
        chunk_elems: DEFAULT_CHUNK_ELEMS,
    };

    group.throughput(Throughput::Bytes(raw_bytes));
    group.bench_function("encode_none_zstd3_2mib", |b| {
        b.iter(|| encode_block(black_box(&curr_f32), None, &cfg_none_zstd, None).unwrap());
    });
    group.bench_function("encode_none_raw_2mib", |b| {
        b.iter(|| encode_block(black_box(&curr_f32), None, &cfg_none_raw, None).unwrap());
    });
    group.bench_function("encode_sub_prev_zstd3_2mib", |b| {
        b.iter(|| encode_block(black_box(&curr_f32), Some(black_box(&prev_f32)), &cfg_sub_prev, None).unwrap());
    });

    group.throughput(Throughput::Bytes(curr_bf16.len() as u64));
    group.bench_function("encode_derived_rne_bf16_1mib", |b| {
        b.iter(|| encode_block(black_box(&curr_bf16), Some(black_box(&curr_f32)), &cfg_derived_rne, None).unwrap());
    });

    let enc_none = encode_block(&curr_f32, None, &cfg_none_zstd, None).unwrap();
    let enc_sub_prev = encode_block(&curr_f32, Some(&prev_f32), &cfg_sub_prev, None).unwrap();
    let enc_derived = encode_block(&curr_bf16, Some(&curr_f32), &cfg_derived_rne, None).unwrap();

    group.throughput(Throughput::Bytes(raw_bytes));
    group.bench_function("decode_none_zstd3_2mib", |b| {
        b.iter(|| decode_block(black_box(&enc_none), None, None).unwrap());
    });
    group.bench_function("decode_sub_prev_in_place_2mib", |b| {
        b.iter_batched(
            || prev_f32.clone(),
            |mut buf| {
                decode_block_in_place(black_box(&enc_sub_prev), &mut buf, None).unwrap();
                black_box(buf);
            },
            BatchSize::LargeInput,
        );
    });
    group.throughput(Throughput::Bytes(curr_bf16.len() as u64));
    group.bench_function("decode_derived_rne_bf16_1mib", |b| {
        b.iter(|| decode_block(black_box(&enc_derived), Some(black_box(&curr_f32)), None).unwrap());
    });

    // Sparse delta (RleZero/ConstByte) and incompressible (Raw zero-copy) CKBK v2 benchmarks
    let mut sparse_curr = prev_f32.clone();
    for idx in (0..n_elems).step_by(100) {
        let off = idx * 4;
        let bits = u32::from_le_bytes([
            sparse_curr[off],
            sparse_curr[off + 1],
            sparse_curr[off + 2],
            sparse_curr[off + 3],
        ])
        .wrapping_add(1);
        sparse_curr[off..off + 4].copy_from_slice(&bits.to_le_bytes());
    }
    let enc_sparse = encode_block(&sparse_curr, Some(&prev_f32), &cfg_sub_prev, None).unwrap();
    group.throughput(Throughput::Bytes(raw_bytes));
    group.bench_function("encode_sub_prev_sparse_rle_2mib", |b| {
        b.iter(|| encode_block(black_box(&sparse_curr), Some(black_box(&prev_f32)), &cfg_sub_prev, None).unwrap());
    });
    group.bench_function("decode_sub_prev_sparse_rle_in_place_2mib", |b| {
        b.iter_batched(
            || prev_f32.clone(),
            |mut buf| {
                decode_block_in_place(black_box(&enc_sparse), &mut buf, None).unwrap();
                black_box(buf);
            },
            BatchSize::LargeInput,
        );
    });

    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let mut incomp_u8 = Vec::with_capacity(raw_bytes as usize);
    for _ in 0..(raw_bytes / 8) {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        incomp_u8.extend_from_slice(&rng_state.to_le_bytes());
    }
    let cfg_incomp = EncodeConfig::baseline(0, 0, TensorClass::Buffer, DType::U8, 3);
    let enc_incomp = encode_block(&incomp_u8, None, &cfg_incomp, None).unwrap();
    group.bench_function("encode_incomp_raw_2mib", |b| {
        b.iter(|| encode_block(black_box(&incomp_u8), None, &cfg_incomp, None).unwrap());
    });
    group.bench_function("decode_incomp_raw_2mib", |b| {
        b.iter(|| decode_block(black_box(&enc_incomp), None, None).unwrap());
    });

    // ParsedDiskBlock::decode_chunk on a flushed segment (64K chunk = 256 KiB)
    let dir = std::env::temp_dir().join(format!("chronosdb_bench_chunk_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut scfg = SeriesConfig::default();
    scfg.view.enabled = false;
    let store = SeriesStore::create(&dir, scfg).unwrap();
    store
        .ingest_step_owned(
            0,
            vec![TensorInput {
                name: "w".to_string(),
                tensor_class: TensorClass::Master,
                dtype: DType::F32,
                shape: vec![n_elems as u64],
                data: curr_f32.clone(),
            }],
            vec![],
        )
        .unwrap();
    store.flush().unwrap();
    drop(store);
    let seg_path = dir.join("s000000.seg");
    let reader = chronosdb_core::SegmentReader::open(&seg_path, 0).unwrap();
    let blk_e = reader.find_block(0, 0, TensorClass::Master).unwrap();
    let file = std::fs::File::open(&seg_path).unwrap();
    let parsed = ParsedDiskBlock::open(&file, blk_e.file_offset, blk_e.total_len).unwrap();
    group.throughput(Throughput::Bytes((DEFAULT_CHUNK_ELEMS as u64) * 4));
    group.bench_function("parsed_disk_block_decode_chunk_256kib", |b| {
        b.iter(|| parsed.decode_chunk(black_box(0)).unwrap());
    });
    drop(parsed);
    drop(file);
    drop(reader);
    let _ = std::fs::remove_dir_all(&dir);

    group.finish();

    // 16 MiB and 64 MiB master + bf16 derived benchmarks for parallel DERIVED_RNE
    let mut big_group = c.benchmark_group("derived_rne_large");
    big_group.sample_size(DEFAULT_BENCH_SAMPLES);
    for (label, n_elems_big) in [("16mib", 4 * 1024 * 1024usize), ("64mib", 16 * 1024 * 1024usize)] {
        let (prev_big, curr_big) = gen_f32_pair(n_elems_big);
        let (_, mut derived_big) = gen_bf16_pair_from_f32(&prev_big, &curr_big);
        drop(prev_big);
        for idx in (0..n_elems_big).step_by(65_536) {
            let off = idx * 2;
            derived_big[off] ^= 0x01;
        }
        let enc_derived_big = encode_block(&derived_big, Some(&curr_big), &cfg_derived_rne, None).unwrap();
        big_group.throughput(Throughput::Bytes(derived_big.len() as u64));
        big_group.bench_function(format!("encode_derived_rne_bf16_{label}"), |b| {
            b.iter(|| encode_block(black_box(&derived_big), Some(black_box(&curr_big)), &cfg_derived_rne, None).unwrap());
        });
        big_group.bench_function(format!("decode_derived_rne_bf16_{label}"), |b| {
            b.iter(|| decode_block(black_box(&enc_derived_big), Some(black_box(&curr_big)), None).unwrap());
        });
    }
    big_group.finish();
}

fn bench_view_and_summary(c: &mut Criterion) {
    let mut group = c.benchmark_group("view_and_summary");
    let n_elems = 256 * 1024usize; // 1 MiB f32
    let (prev_f32, curr_f32) = gen_f32_pair(n_elems);
    let vcfg = ViewConfig::default();

    group.throughput(Throughput::Bytes(curr_f32.len() as u64));
    group.bench_function("encode_view_keyframe_1mib", |b| {
        b.iter(|| encode_view_unit(0, 0, None, black_box(&curr_f32), DType::F32, None, &vcfg).unwrap());
    });
    let (unit0, wh0) = encode_view_unit(0, 0, None, &curr_f32, DType::F32, None, &vcfg).unwrap();
    group.bench_function("decode_view_keyframe_1mib", |b| {
        b.iter(|| decode_view_unit(black_box(&unit0), None).unwrap());
    });

    let (unit1, _) =
        encode_view_unit(0, 1, Some(0), &curr_f32, DType::F32, Some(&wh0), &vcfg).unwrap();
    group.bench_function("decode_view_delta_1mib", |b| {
        b.iter(|| decode_view_unit(black_box(&unit1), Some(black_box(&wh0))).unwrap());
    });

    group.bench_function("summary_compute_1mib", |b| {
        b.iter(|| {
            TensorSummary::compute(
                1,
                0,
                black_box(&curr_f32),
                DType::F32,
                Some((black_box(&prev_f32), DType::F32)),
                Some((black_box(&prev_f32), DType::F32)),
                Some((0, black_box(&prev_f32), DType::F32)),
            )
            .unwrap()
        });
    });

    let sum = TensorSummary::compute(
        1,
        0,
        &curr_f32,
        DType::F32,
        Some((&prev_f32, DType::F32)),
        Some((&prev_f32, DType::F32)),
        Some((0, &prev_f32, DType::F32)),
    )
    .unwrap();
    let sum_bytes = sum.encode().unwrap();
    group.throughput(Throughput::Bytes(sum_bytes.len() as u64));
    group.bench_function("summary_wire_encode_356b", |b| {
        b.iter(|| black_box(&sum).encode().unwrap());
    });
    group.bench_function("summary_wire_decode_356b", |b| {
        b.iter(|| TensorSummary::decode(black_box(&sum_bytes)).unwrap());
    });

    group.finish();

    // 16 MiB and 64 MiB SummaryAccumulator benchmarks
    let mut sum_group = c.benchmark_group("summary_large");
    sum_group.sample_size(DEFAULT_BENCH_SAMPLES);
    for (label, n_elems_big) in [("16mib", 4 * 1024 * 1024usize), ("64mib", 16 * 1024 * 1024usize)] {
        let (prev_big, curr_big) = gen_f32_pair(n_elems_big);
        sum_group.throughput(Throughput::Bytes(curr_big.len() as u64));
        sum_group.bench_function(format!("summary_accumulator_from_master_{label}"), |b| {
            b.iter(|| {
                SummaryAccumulator::from_master(
                    1,
                    0,
                    black_box(&curr_big),
                    DType::F32,
                    Some((0, black_box(&prev_big), DType::F32)),
                )
                .unwrap()
            });
        });
        sum_group.bench_function(format!("summary_accumulator_full_{label}"), |b| {
            b.iter(|| {
                let mut acc = SummaryAccumulator::from_master(
                    1,
                    0,
                    black_box(&curr_big),
                    DType::F32,
                    Some((0, black_box(&prev_big), DType::F32)),
                )
                .unwrap();
                acc.add_m(black_box(&prev_big), DType::F32).unwrap();
                acc.add_v(black_box(&prev_big), DType::F32).unwrap();
                acc.finish()
            });
        });
    }
    sum_group.finish();
}

criterion_group!(benches, bench_planes, bench_block, bench_view_and_summary);
criterion_main!(benches);
