# ChronosDB

[![PyPI](https://img.shields.io/pypi/v/chronosdb.svg)](https://pypi.org/project/chronosdb/)
[![crates.io](https://img.shields.io/crates/v/chronosdb-core.svg)](https://crates.io/crates/chronosdb-core)
[![Python >=3.12](https://img.shields.io/pypi/pyversions/chronosdb.svg)](https://pypi.org/project/chronosdb/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/LICENSE)
[![Rust CI](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/rust.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/rust.yml)
[![Python CI](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/python.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/python.yml)
[![Security](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/security.yml/badge.svg)](https://github.com/Rick-Sanchez-C/chronosdb/actions/workflows/security.yml)

Lossless checkpoint & controlled-lossy weight view binary storage engine (`CKMF`/`CKSG`/`CKCM`/`CKBK`/`CKVW`/`CKSU`/`CKSM`) for ML training, implemented in Rust with Python bindings via PyO3/Maturin.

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

See the [Wiki Quickstart](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Quickstart) for PyTorch `bfloat16`, async checkpointing, slicing, longitudinal trajectories, and crash recovery examples.

---

## Features

- **Bit-exact checkpoint series (`SeriesStore`):** Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and exact `DERIVED_RNE` representation (`fp32 -> bf16`/`fp16` with sparse exceptions).
- **Unified segment storage & WAL recovery:** Append-only WAL (`wal.log`), multi-section segment files (`sNNNNNN.seg`), schema registry (`manifest.bin`), CRC32C + `xxh3_64` integrity checks, and crash recovery via `SeriesStore.open_recover(...)`.
- **Two-phase async snapshot ingestion:** `ingest_step_async(...)` / `wait_async()` and `flush()` to overlap training compute with checkpoint serialization and disk writes.
- **Selective & streaming reads:**
  - Full checkpoint restore (`read_step`)
  - Weight-only reads (`read_weights`) and element-range slicing (`read_tensor_slice`)
  - Single-tensor longitudinal trajectories (`read_tensor_trajectory`)
  - Streaming checkpoint averaging / EMA (`average_steps`) and retention pruning (`prune_steps`)
- **Controlled-lossy weight views & O(1) summaries:** Optional quantized weight views (`ViewConfig` / `read_view`) and per-tensor exact `f64` statistics + `v_hist` histograms (`TensorSummary` / `read_summary`).
- **Lightweight observability:** Lock-free atomic store metrics exposed via `store.metrics()` (`StoreMetrics`) for logging to W&B, TensorBoard, Prometheus, or OpenTelemetry.

---

## Headline Benchmarks (GCP Suite B1–B8)

Evaluated across `31` full `Qwen2.5-3B` WSD training snapshots (`1.359 TB` raw) plus `OLMoE-1B-7B` and `AdamW8bit` workloads on GCP (`g2-standard-32` L4 GPU & `c2d-standard-32` 8× NVMe RAID 0), with `59/59` runs verified bit-exact / SHA-256 / crash-safe:

| Benchmark | Workload | ChronosDB Result | Comparison |
| :--- | :--- | :--- | :--- |
| **B3 (Live GPU Ingest)** | `43.20 GB` snapshot during active training | **`1.53 s`** GPU stall, `0.00%` tok/s drop, **`40.60 s`** `fdatasync`, **`10.57 GB`** NVMe write | `1.53×` lower stall & `2.69×` faster `fdatasync` than `PyTorch_DCP_Async`; `4.09×` less NVMe write |
| **B4 (Lossless Compression)** | `31` WSD steps (`1.359 TB` raw) | **`906.86 GB`** (`1.498×` ratio) in `25.9 min` | `1.40×` faster & smaller than `ZipNN`; `1.76×` faster than `Zarr v3` |
| **B5 (Forensic Query)** | `31`-step $L_2$-norm trajectory (`CKSU`) | **`56.1 ms`** P50 (`17.1 MB` read, `0.002×` read amp) | Avoids scanning `7–10 GB` of tensor blocks across steps |
| **B7 (Checkpoint Averaging)** | `10`-step cooldown EMA (`67.94 GB`) | **`40.45 s`** (`1.679 GB/s`, bit-exact `fp64` RNE) | Faster than `Mergekit_Linear_Lazy` (`45.07 s`) & `torch.load` mmap (`54.94 s`) |
| **B8 (Quantized + Crash)** | `AdamW8bit` (`65.32 GB`) + `SIGKILL` recovery | **`1.661×`** compression, SHA-256 bit-exact, `open_recover` pass | `1.26×` smaller on-disk than `ZipNN` (`39.32 GB` vs `49.60 GB`) |

See the full [Benchmarks Report](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Benchmarks) and [When to Use ChronosDB](https://github.com/Rick-Sanchez-C/chronosdb/wiki/When-to-Use-ChronosDB) for trade-offs (including cold-read latency vs. uncompressed `safetensors` `mmap`).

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
