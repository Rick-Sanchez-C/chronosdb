# chronosdb-core

Core Rust storage engine for **ChronosDB** (`CKMF` / `CKSG` / `CKCM` / `CKBK` / `CKVW` / `CKSU` / `CKSM`) — a lossless checkpoint time-series and controlled-lossy weight view binary storage engine for ML training.

[![crates.io](https://img.shields.io/crates/v/chronosdb-core.svg)](https://crates.io/crates/chronosdb-core)
[![docs.rs](https://docs.rs/chronosdb-core/badge.svg)](https://docs.rs/chronosdb-core)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE)

Looking for the Python package with PyTorch, DCP, FSDP2, Megatron-Core, and Hugging Face integrations? See [`chronosdb` on PyPI](https://pypi.org/project/chronosdb/) and the [ChronosDB GitHub repository](https://github.com/Rick-Sanchez-C/chronosdb).

## Installation

```bash
cargo add chronosdb-core
```

## Features

- **Bit-exact checkpoint series (`SeriesStore`):** Temporal delta encoding (`PredMode::SubPrev` / `PredMode::SubKeyframe`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and exact `DERIVED_RNE` representation (`fp32 -> bf16`/`fp16` with sparse exceptions).
- **WAL & unified segments:** Append-only `wal.log`, multi-section segment files (`sNNNNNN.seg`), schema registry (`manifest.bin`), CRC32C + `xxh3_64` checksums, and crash recovery via `SeriesStore::open_recover`.
- **Two-phase async ingestion:** `ingest_step_async` / `ingest_step_async_shared` and `wait_async` / `flush` to overlap training compute with compression and disk writes.
- **Selective & streaming reads:** Full restore (`read_step`), weight-only reads (`read_weights`), element-range slicing (`read_tensor_slice`), longitudinal trajectories (`read_tensor_trajectory`), streaming averaging (`average_steps`), and retention pruning (`prune_steps`).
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
