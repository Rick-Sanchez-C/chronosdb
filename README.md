# ChronosDB

[![PyPI](https://img.shields.io/pypi/v/chronosdb.svg)](https://pypi.org/project/chronosdb/)
[![crates.io](https://img.shields.io/crates/v/chronosdb-core.svg)](https://crates.io/crates/chronosdb-core)
[![Python >=3.12](https://img.shields.io/pypi/pyversions/chronosdb.svg)](https://pypi.org/project/chronosdb/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE)
[![Rust CI](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/rust.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/rust.yml)
[![Python CI](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/python.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/python.yml)
[![Security](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/security.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/security.yml)

Lossless checkpoint & controlled-lossy weight view binary storage engine (`CKMF`/`CKSG`/`CKCM`/`CKBK`/`CKVW`/`CKSU`/`CKSM`, Wire Format v3) for ML training, implemented in Rust with Python bindings via PyO3/Maturin.

**[Documentation (Wiki)](https://github.com/Rick-Sanchez-C/chronosdb/wiki)** · **[Quickstart](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Quickstart)** · **[Integrations](#ecosystem-integrations)** · **[Python API](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Python-API-Reference)** · **[Benchmarks](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Benchmarks)** · **[PyPI](https://pypi.org/project/chronosdb/)** · **[crates.io](https://crates.io/crates/chronosdb-core)**

---

## Installation

### Python (`chronosdb`)

ChronosDB requires **Python >= 3.12** and ships pre-built `abi3` wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`). The only base runtime dependency is `numpy>=1.26`.

```bash
# Core storage engine (NumPy arrays)
pip install chronosdb

# With PyTorch & safetensors support (adapters, DCP, FSDP2, Megatron-Core)
pip install "chronosdb[ml]"

# With Hugging Face ecosystem (transformers, accelerate, huggingface_hub)
pip install "chronosdb[hf]"

# With LoRA / PEFT checkpointing
pip install "chronosdb[peft]"

# Or install all ML / Hugging Face extras together
pip install "chronosdb[ml,hf,peft]"
```

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv add chronosdb
# or with extras:
uv add "chronosdb[ml,hf]"
```

### Rust (`chronosdb-core`)

```bash
cargo add chronosdb-core
```

For building from source and environment verification, see the [Installation and Setup](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Installation-and-Setup) guide in the Wiki.

---

## Quickstart

```python
import tempfile
import numpy as np
from chronosdb import SeriesStore, TensorInput

with tempfile.TemporaryDirectory() as tmpdir:
    with SeriesStore.create(f"{tmpdir}/run.cdb") as store:
        w = np.linspace(-1.0, 1.0, 1024, dtype=np.float32).reshape(32, 32)
        store.ingest_step(
            step_id=10,
            tensors=[TensorInput("layer1.weight", w, tensor_class="master")],
            small_records={"lr": b"3e-4"},
        )
        store.flush()

        restored = store.read_step(10)
        assert np.array_equal(restored.get("layer1.weight", "master").array, w)
        assert restored.small_records["lr"] == b"3e-4"

        report = store.verify()
        print(f"Verified {report.n_steps} step(s), {report.verified_blocks} block(s)")
```

See the [Wiki Quickstart](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Quickstart) for PyTorch `bfloat16`, async checkpointing, post-training Skip-Tree optimization, slicing, longitudinal trajectories, and crash recovery examples.

---

## Features

- **Wire Format v3 & 4-stream SIMD/BMI2 `Huff0` plane codec (`SeriesStore`):** Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + canonical 4-stream `Huff0` / `zstd` / `RleZero` / `ConstByte` plane compression, and exact `DERIVED_RNE` representation (`fp32 -> bf16`/`fp16` with sparse exceptions).
- **Post-training variable-length Skip-Tree optimizer (`optimize_chains` & `ingest_offline_series`):** Exact 3D-Pareto interval DP + Kneedle selection (`auto_knee | min_storage | fast_restore`) with `SEC_SUMMARY` candidate pruning, adaptive stratified sampling, raw block reuse, and bounded-RAM Tensor-Major Bélády materialization (`64 MiB` chunk-striping for `> 256 MiB` tensors).
- **Synchronized delta batches & O(1) zero-rebase auto-prune (`delta_batch_steps`, `auto_prune_keep_steps`):** Optional online package isolation with `CKSU`-guided early batch reset and instant O(1) `unlink` tiering of expired batches to lightweight `AnalyticsOnly` segments while preserving `SEC_SUMMARY` forensics.
- **Unified segment storage & WAL recovery:** Single-pass `C3` segments (`sNNNNNN.seg`), append-only WAL (`wal.log`), schema registry (`manifest.bin`), CRC32C + `xxh3_64` integrity checks, and crash recovery via `SeriesStore.open_recover(...)`.
- **Two-phase async snapshot ingestion:** `ingest_step_async(...)` / `wait_async()` and `flush()` to overlap training compute with checkpoint serialization and disk writes.
- **Selective & batched-syscall reads:** Single-`pread64` `64 KiB` metadata probes and contiguous per-node batch `pread64` prefetching across `read_step`, `read_weights`, `read_tensor_slice`, `read_tensor_trajectory`, streaming `average_steps`, and `prune_steps`.
- **Controlled-lossy weight views & O(1) summaries:** Optional quantized weight views (`ViewConfig` / `read_view`) and per-tensor exact `f64` statistics + `v_hist` histograms (`TensorSummary` / `read_summary`), plus lock-free `store.metrics()` (`StoreMetrics`).

---

## Headline Benchmarks (GCP Suite B1–B8, v0.2.0 Wire v3)

Evaluated across `31` full `Qwen2.5-3B` WSD training snapshots (`1.359 TB` raw) plus `OLMoE-1B-7B` and `AdamW8bit` workloads on GCP (`g2-standard-32` L4 GPU & `c2d-standard-32` 8× NVMe RAID 0), comparing online **`ChronosDB`** and post-training **`ChronosDB_SkipTree_PostTraining`** (`optimize_chains(preset="auto_knee")`) against `ZipNN`, `ZipNN_Delta` (`arXiv:2411.05239`), `TensorStore (Zarr v3)`, `PyTorch DCP`, `Safetensors`, `Mergekit`, and `Lance` (`80 / 80` trials `PASS`):

| Benchmark | Workload | ChronosDB v0.2.0 Result | Head-to-Head Comparison |
| :--- | :--- | :--- | :--- |
| **B3 (Live GPU Ingest)** | `43.20 GB` snapshot during active training | **`1.61 s`** GPU stall, `0.00%` tok/s drop, **`39.25 s`** `fdatasync`, **`10.42 GB`** NVMe write | `1.41×` lower stall & `2.78×` faster `fdatasync` than `PyTorch_DCP_Async` (`1.83%` drop); `4.15×` less NVMe write |
| **B4 (Lossless Compression)** | `31` WSD steps (`1.359 TB` raw) | **`901.18 GB`** (`1.508×`) online in `24.7 min`; **`906.81 GB`** (`1.498×`) Skip-Tree | `79.8 GB` smaller & `2.41×` faster encode than `ZipNN_Delta` (`980.99 GB`, `59.5 min`); `190 GB` smaller than `ZipNN` |
| **B1-CPU (Cold Restore)** | `43.83 GB` full state (`step_300` cold RAM) | **`11.31 s`** (`3.874 GB/s`, `0.711×` read amp) with `SkipTree_PostTraining` (`22.56 s` online) | **`2.00×` faster** than online chain; faster than `TensorStore_Zarr3` (`13.82 s`), `2.44×` faster than `PyTorch_DCP` (`27.63 s`), **`40.8×` faster than `ZipNN_Delta`** (`461.46 s`) |
| **B5 (Forensic Query)** | `31`-step $L_2$-norm trajectory (`8.39 GB`) | **`56.0 ms`** (`CKSU` index) · **`5.58 s`** (`1.504 GB/s` full Skip-Tree trajectory) | Full decode beats `Safetensors_Iterative` (`5.76 s`), `TensorStore_Zarr3_4D` (`7.30 s`), and `Lance` (`25.64 s`) |
| **B7 (Checkpoint Averaging)** | `10`-step cooldown EMA (`67.94 GB`) | **`39.61 s`** (`1.715 GB/s`, bit-exact `fp64` RNE) with `SkipTree_PostTraining` | #1 fastest engine, beating `Mergekit_Linear_Lazy` (`43.72 s`), `Custom_SafeOpen_FP32` (`50.04 s`), and `torch.load` mmap (`53.50 s`) |
| **B8 (Quantized + Crash)** | `AdamW8bit` (`65.32 GB`) + `SIGKILL` recovery | **`38.54 GB`** (`1.695×`) online, SHA-256 bit-exact, `open_recover` pass | Tighter compression than both `ZipNN_Delta` (`39.99 GB`, `1.633×`) and `ZipNN` (`49.59 GB`, `1.317×`) |

See the full [Benchmarks Report](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Benchmarks) and [When to Use ChronosDB](https://github.com/Rick-Sanchez-C/chronosdb/wiki/When-to-Use-ChronosDB) for complete tables and architectural trade-offs.

---

## Ecosystem Integrations

ChronosDB provides native integrations across PyTorch, distributed training frameworks, and the Hugging Face ecosystem:

| Integration | Module | Extra | Guide |
| :--- | :--- | :--- | :--- |
| **PyTorch & Safetensors** | `chronosdb.adapters`, `chronosdb.io_safetensors` | `[ml]` | [PyTorch & Safetensors](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Integration-PyTorch-and-Safetensors) |
| **PyTorch DCP** | `chronosdb.integrations.dcp` | `[ml]` | [PyTorch DCP](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Integration-PyTorch-DCP) |
| **PyTorch FSDP2** | `chronosdb.integrations.fsdp2` | `[ml]` | [PyTorch FSDP2](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Integration-FSDP2) |
| **Megatron-Core** | `chronosdb.integrations.megatron` | `[ml]` | [Megatron-Core](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Integration-Megatron-Core) |
| **Hugging Face** (`Trainer`, `Accelerate`, `PEFT`, Hub, sharded `safetensors`) | `chronosdb.integrations.hf` | `[hf]` / `[peft]` | [Hugging Face](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Integration-Hugging-Face) |

---

## Documentation (Wiki)

Full documentation lives in the **[ChronosDB GitHub Wiki](https://github.com/Rick-Sanchez-C/chronosdb/wiki)**:

- **Getting Started:** [Home](https://github.com/Rick-Sanchez-C/chronosdb/wiki) · [When to Use ChronosDB](https://github.com/Rick-Sanchez-C/chronosdb/wiki/When-to-Use-ChronosDB) · [Installation and Setup](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Installation-and-Setup) · [Quickstart](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Quickstart)
- **Architecture & Durability:** [Architecture Overview](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Architecture-Overview) · [Compression and Encoding](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Compression-and-Encoding) · [Storage Engine and Durability](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Storage-Engine-and-Durability)
- **Workflows & Performance:** [Async Checkpointing & Tuning](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Async-Checkpointing-and-Performance-Tuning) · [Forensics, Summaries & Views](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Forensics-Summaries-and-Weight-Views) · [Lifecycle: Pruning & Averaging](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Lifecycle-Pruning-and-Checkpoint-Averaging)
- **Reference & Benchmarks:** [Python API Reference](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Python-API-Reference) · [Binary Format Specification](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Binary-Format-Specification) · [Benchmarks (GCP B1–B8)](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Benchmarks) · [Troubleshooting & FAQ](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Troubleshooting-and-FAQ)

---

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
│       └── integrations/       # PyTorch DCP, FSDP2, Megatron-Core, and Hugging Face integrations
├── docs/wiki/                  # Source Markdown for the GitHub Wiki
└── tests/                      # Python integration tests & pytest-benchmark suite
```

---

## Building from Source & Testing

### Prerequisites

- Rust toolchain (`edition = 2021`)
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `maturin`

### Rust core

```bash
cargo nextest run --workspace
cargo bench -p chronosdb-core

# Optional local coverage (limited to chronosdb-core; requires llvm-tools-preview + cargo-llvm-cov)
cargo llvm-cov nextest -p chronosdb-core --summary-only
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

See [Contributing](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/CONTRIBUTING.md) and [Contributing & Development](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Contributing-and-Development) for full development guidelines.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE) and [NOTICE](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/NOTICE) for details.
