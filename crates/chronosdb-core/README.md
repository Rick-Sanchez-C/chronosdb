# chronosdb-core

Core Rust storage engine for **ChronosDB** (`CKMF` / `CKSG` / `CKCM` / `CKBK` / `CKVW` / `CKSU` / `CKSM`, Wire Format v3) — a lossless checkpoint time-series and controlled-lossy weight view binary storage engine for ML training.

[![crates.io](https://img.shields.io/crates/v/chronosdb-core.svg)](https://crates.io/crates/chronosdb-core)
[![docs.rs](https://docs.rs/chronosdb-core/badge.svg)](https://docs.rs/chronosdb-core)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE)

Looking for the Python package with PyTorch, DCP, FSDP2, Megatron-Core, and Hugging Face integrations? See [`chronosdb` on PyPI](https://pypi.org/project/chronosdb/) and the [ChronosDB GitHub repository](https://github.com/Rick-Sanchez-C/chronosdb).

## Installation

```bash
cargo add chronosdb-core
```

## Features

- **Wire Format v3 & 4-stream SIMD/BMI2 `Huff0` plane codec (`SeriesStore`):** Temporal delta encoding (`PredMode::SubPrev` / `PredMode::SubKeyframe`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + canonical 4-stream `PlaneCodec::Huffman` / `Zstd` / `RleZero` / `ConstByte`, and exact `DERIVED_RNE` representation (`fp32 -> bf16`/`fp16` with sparse exceptions).
- **Post-training variable-length Skip-Tree optimizer:** `SeriesStore::optimize_chains` and `SeriesStore::ingest_offline_series` solve optimal non-crossing Skip-Tree delta topologies via 3D-Pareto interval DP + Kneedle selection with bounded-RAM Tensor-Major Bélády materialization and `64 MiB` chunk-striping.
- **Synchronized delta batches & O(1) zero-rebase auto-prune:** Configurable `delta_batch_steps`, `CKSU`-guided early batch reset, and O(1) `auto_prune_keep_steps` tiering expired batches into `AnalyticsOnly` segments without block rebasing.
- **WAL & single-pass `C3` segments:** Append-only `wal.log`, single-pass `sNNNNNN.seg` segments, schema registry (`manifest.bin`), CRC32C + `xxh3_64` checksums, and crash recovery via `SeriesStore::open_recover`.
- **Two-phase async ingestion & batched-syscall reads:** `ingest_step_async` / `ingest_step_async_shared`, single-`pread64` `64 KiB` metadata probes, and contiguous per-node batch `pread64` prefetching across `read_step`, `read_weights`, `read_tensor_slice`, `read_tensor_trajectory`, `average_steps`, and `prune_steps`.
- **Controlled-lossy weight views & O(1) summaries:** Optional quantized weight views (`ViewConfig` / `read_view`) and per-tensor exact `f64` statistics + `v_hist` histograms (`TensorSummary` / `read_summary`).

## Quickstart

```rust
use chronosdb_core::{DType, SeriesConfig, SeriesStore, TensorClass, TensorInput};

fn main() -> chronosdb_core::Result<()> {
    let dir = std::env::temp_dir().join("chronosdb_core_example");
    let _ = std::fs::remove_dir_all(&dir);

    let store = SeriesStore::create(&dir, SeriesConfig::default())?;

    let weights: Vec<u8> = [1.0_f32, -2.0, 3.5, 0.25]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let tensors = vec![TensorInput {
        name: "layer1.weight".to_string(),
        tensor_class: TensorClass::Master,
        dtype: DType::F32,
        shape: vec![2, 2],
        data: weights.clone(),
    }];

    store.ingest_step(1, &tensors, &[])?;
    store.flush()?;

    let restored = store.read_step(1)?;
    assert_eq!(restored.tensors[0].data, weights);

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
```

## Documentation

- **API docs:** [docs.rs/chronosdb-core](https://docs.rs/chronosdb-core)
- **Architecture, binary format, and benchmarks:** [ChronosDB GitHub Wiki](https://github.com/Rick-Sanchez-C/chronosdb/wiki)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE) and [NOTICE](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/NOTICE) for details.
