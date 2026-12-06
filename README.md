# ChronosDB

Lossless checkpoint & controlled-lossy weight view binary storage engine (`CKMF`/`CKSG`/`CKCM`/`CKBK`/`CKVW`/`CKSU`/`CKSM`) for ML training, implemented in Rust with Python bindings via PyO3/Maturin.

## Features

- **Bit-exact checkpoint series (`SeriesStore`):** Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and exact `DERIVED_RNE` representation (`fp32 -> bf16`/`fp16` with sparse exceptions).
- **Unified segment storage & WAL recovery:** Append-only WAL (`wal.log`), multi-section segment files (`sNNNNNN.seg`), schema registry (`manifest.bin`), CRC32C + xxh3_64 integrity checks, and crash recovery via `SeriesStore.open_recover(...)`.
- **Two-phase async snapshot ingestion:** `ingest_step_async(...)` / `wait_async()` and `flush()` to overlap training compute with checkpoint serialization and disk writes.
- **Selective & streaming reads:**
  - Full checkpoint restore (`read_step`)
  - Weight-only reads (`read_weights`) and element-range slicing (`read_tensor_slice`)
  - Single-tensor longitudinal trajectories (`read_tensor_trajectory`)
  - Streaming checkpoint averaging / EMA (`average_steps`) and retention pruning (`prune_steps`)
- **Controlled-lossy weight views & O(1) summaries:** Optional quantized weight views (`ViewConfig` / `read_view`) and per-tensor exact `f64` statistics + `v_hist` histograms (`TensorSummary` / `read_summary`).
- **Python & ML ecosystem integration:** NumPy arrays, PyTorch tensors including bit-exact `bfloat16` (`chronosdb.adapters`), and `safetensors` (`chronosdb.io_safetensors`).

## Repository Layout

```text
chronosdb/
├── Cargo.toml                  # Rust workspace manifest
├── pyproject.toml              # Python / maturin / pytest configuration
├── crates/
│   ├── chronosdb-core/         # Pure Rust storage engine, codecs, tests, Criterion benches
│   └── chronosdb-py/           # PyO3 extension module (`chronosdb._core`)
├── python/
│   └── chronosdb/              # Python package (SeriesStore, types, adapters, safetensors IO)
└── tests/                      # Python integration tests & pytest-benchmark suite
```

## Build & Test

### Prerequisites

- Rust toolchain (`edition = 2021`)
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `maturin`

### Rust core

```bash
cargo test --workspace
cargo bench -p chronosdb-core

# Optional local coverage (limited to chronosdb-core; requires llvm-tools-preview + cargo-llvm-cov)
cargo llvm-cov -p chronosdb-core --summary-only
```

### Python extension & tests

```bash
uv sync --extra dev --extra ml
uv run maturin develop --release
uv run pytest
```

To run the low-level Python micro-benchmarks (`tests/benchmarks/test_low_level_benchmarks.py`):

```bash
uv run pytest -m benchmark
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
