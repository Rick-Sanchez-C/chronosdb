# ChronosDB Wiki

**ChronosDB** is a lossless checkpoint series and controlled-lossy weight-view storage engine (`CKMF`/`CKSG`/`CKCM`/`CKBK`/`CKSM`/`CKVW`/`CKSU`) for machine learning training, written in **Rust** (`chronosdb-core`) with zero-overhead **Python** bindings via PyO3/Maturin (`chronosdb._core` `abi3`).

Unlike single-snapshot checkpoint formats that store every training save as an independent blob, ChronosDB treats checkpoints as an **indexed, crash-safe, temporal tensor series**: exploiting cross-step correlation, `fp32 -> bf16/fp16` round-to-nearest-even (`DERIVED_RNE`) derivation, and byte-plane transforms while preserving **bit-exact IEEE-754 fidelity** (including `-0.0`, subnormals, and NaN payloads).

---

## Core Capabilities

- **Bit-exact temporal checkpoint series (`SeriesStore`):** Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and `DERIVED_RNE` (`fp32 -> bf16`/`fp16` with sparse bit-exact exception tables).
- **Two-phase async GPU checkpointing:** `ingest_step_async(...)` + `PinnedBufferPool` + `zero_copy_pinned=True` overlap D2H staging and background Rust compression/disk sync with active GPU training (`1.53 s` GPU stall with `0.00%` `tokens/s` throughput drop on a `43.20 GB` `Qwen2.5-3B` snapshot).
- **Crash-safe unified storage & integrity verification:** Append-only WAL (`wal.log`), multi-section segment files (`sNNNNNN.seg`), atomic schema registry (`manifest.bin`), CRC32C + `xxh3_64` checks, and automatic `SIGKILL` recovery via `SeriesStore.open_recover(...)`.
- **O(1) training forensics & controlled-lossy weight views:** Precomputed exact `f64` per-tensor statistics and exponent histograms (`TensorSummary` / `CKSU`) answer 31-step longitudinal queries in **`56.1 ms`**, alongside optional quantized weight views (`ViewConfig` / `CKVW`).
- **Selective reads, EMA averaging & retention pruning:** Read full checkpoints (`read_step`), weight-only tensors (`read_weights`), 1D/N-D slices (`read_tensor_slice`, `read_tensor_nd_slice`), longitudinal trajectories (`read_tensor_trajectory`), streaming `fp64` RNE checkpoint averaging (`average_steps`), and lossless delta-rebased pruning (`prune_steps`).
- **Native ML ecosystem integrations:** Direct adapters for NumPy, PyTorch (`bfloat16`-safe), `safetensors`, PyTorch DCP, PyTorch FSDP2 (`DTensor`), Megatron-Core (`torch_dist` + 4D sharded strategies), and Hugging Face (`transformers`, `accelerate`, `peft`, sharded safetensors, Hub).

---

## Architecture at a Glance

```mermaid
flowchart LR
    subgraph Ecosystem["ML Frameworks & Python API"]
        PT["PyTorch / NumPy / Safetensors"]
        DIST["DCP / FSDP2 / Megatron-Core"]
        HF["HF Trainer / Accelerate / PEFT / Hub"]
        PY["chronosdb.SeriesStore"]
    end

    subgraph Bridge["PyO3 abi3 Extension (chronosdb-py)"]
        GIL["GIL-Free Worker & Staging Pool"]
        PIN["PinnedBufferPool / Zero-Copy Buffers"]
    end

    subgraph Core["Rust Engine (chronosdb-core)"]
        ENC["Delta + DERIVED_RNE + BytePlanes + Zstd"]
        FOR["CKSU Summaries & CKVW Weight Views"]
        STO["WAL (wal.log) + Segments (sNNNNNN.seg) + Manifest"]
    end

    PT --> PY
    DIST --> PY
    HF --> PY
    PY --> GIL
    PT --> PIN --> GIL
    GIL --> ENC --> STO
    GIL --> FOR --> STO
```

---

## How ChronosDB Compares

| Capability | ChronosDB | Safetensors | PyTorch DCP | TensorStore / Zarr v3 | ZipNN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bit-exact IEEE-754 (NaN payloads, `-0.0`, subnormals)** | Yes | Yes | Yes | Yes | Yes |
| **Cross-step temporal delta compression** | **Yes** (`SUB_PREV` / `SUB_KEYFRAME`) | No | No | No (per-step arrays) | No |
| **Master-to-BF16/FP16 `DERIVED_RNE` deduplication** | **Yes** | No | No | No | No |
| **Async GPU stall minimization (`B3`, `43.2 GB`)** | **`1.53 s`** (`40.6 s` `fdatasync`) | `202.6 s` (sync + zstd3) | `2.35 s` (`109.1 s` `fdatasync`) | N/A | N/A |
| **1.36 TB WSD lossless archive size (`B4`)** | **`906.86 GB` (`1.498×`)** | `1,358.59 GB` (`1.00×` raw) | `~1,358 GB` (`1.00×` raw) | `1,114.01 GB` (`1.220×`) | `1,091.04 GB` (`1.245×`) |
| **O(1) precomputed forensic summaries (`B5`, 31 steps)** | **`56.1 ms`** (`17.1 MB` read) | `4.20 s` (iterative) | Manual load | `6.47 s` | Manual decompress |
| **Direct zero-copy inference `mmap` (`B1-GPU`, `6.79 GB`)** | `16.1–34.7 s` (export to Safetensors) | **`2.12 s`** | `10.0 s` | `7.35 s` | Decompress first |

> [!TIP]
> Evaluating ChronosDB for your stack? Start with [When to Use ChronosDB](When-to-Use-ChronosDB) for an honest, benchmark-driven decision matrix and recommended hybrid workflows.

---

## Documentation Map

| Section | Pages |
| :--- | :--- |
| **Getting Started** | [When to Use ChronosDB](When-to-Use-ChronosDB) · [Installation and Setup](Installation-and-Setup) · [Quickstart](Quickstart) |
| **Core Concepts & Architecture** | [Architecture Overview](Architecture-Overview) · [Compression and Encoding](Compression-and-Encoding) · [Storage Engine and Durability](Storage-Engine-and-Durability) |
| **Core Workflows & Performance** | [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning) · [Forensics, Summaries & Views](Forensics-Summaries-and-Weight-Views) · [Lifecycle: Pruning & Averaging](Lifecycle-Pruning-and-Checkpoint-Averaging) |
| **Ecosystem Integrations** | [PyTorch & Safetensors](Integration-PyTorch-and-Safetensors) · [PyTorch DCP](Integration-PyTorch-DCP) · [PyTorch FSDP2](Integration-FSDP2) · [Megatron-Core](Integration-Megatron-Core) · [Hugging Face](Integration-Hugging-Face) |
| **Technical Reference** | [Python API Reference](Python-API-Reference) · [Binary Format Specification](Binary-Format-Specification) |
| **Benchmarks & Verification** | [Benchmarks (GCP B1–B8)](Benchmarks) |
| **Development & Support** | [Contributing & Development](Contributing-and-Development) · [Troubleshooting & FAQ](Troubleshooting-and-FAQ) |
