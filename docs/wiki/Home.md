# ChronosDB Wiki

**ChronosDB** is a lossless checkpoint series and controlled-lossy weight-view storage engine (`CKMF`/`CKSG`/`CKCM`/`CKBK`/`CKSM`/`CKVW`/`CKSU`, Wire Format v3) for machine learning training, written in **Rust** (`chronosdb-core`) with zero-overhead **Python** bindings via PyO3/Maturin (`chronosdb._core` `abi3`).

Unlike single-snapshot checkpoint formats that store every training save as an independent blob, ChronosDB treats checkpoints as an **indexed, crash-safe, temporal tensor series**: exploiting cross-step correlation, `fp32 -> bf16/fp16` round-to-nearest-even (`DERIVED_RNE`) derivation, byte-plane transforms, and 4-stream SIMD/BMI2 canonical `Huff0` coding while preserving **bit-exact IEEE-754 fidelity** (including `-0.0`, subnormals, and NaN payloads).

---

## Core Capabilities

- **Wire Format v3 & 4-stream `Huff0` plane codec (`SeriesStore`):** Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `Huff0` / `zstd` / `RleZero` / `ConstByte` plane compression, and `DERIVED_RNE` (`fp32 -> bf16`/`fp16` with sparse bit-exact exception tables).
- **Post-training variable-length Skip-Tree optimizer:** `store.optimize_chains(preset="auto_knee")` and `SeriesStore.ingest_offline_series(...)` reorganize delta chains post-training via 3D-Pareto interval DP + Kneedle selection, cutting cold mid-chain restore latency by **`2.00×`** (`22.56 s -> 11.31 s` on `43.83 GB` in `B1-CPU`) and accelerating 10-step EMA averaging to **`39.61 s` (`1.715 GB/s`)**.
- **Synchronized delta batches & O(1) zero-rebase auto-prune:** Optional `delta_batch_steps` package isolation + `auto_prune_keep_steps` retires old checkpoint batches in O(1) via direct `unlink` while preserving `AnalyticsOnly` `SEC_SUMMARY` history.
- **Two-phase async GPU checkpointing:** `ingest_step_async(...)` + `PinnedBufferPool` + `zero_copy_pinned=True` overlap D2H staging and background Rust compression/disk sync with active GPU training (**`1.61 s`** GPU stall with **`0.00%`** `tokens/s` throughput drop and **`39.25 s`** `fdatasync` on a `43.20 GB` `Qwen2.5-3B` snapshot).
- **O(1) training forensics & batched-syscall reads:** Precomputed exact `f64` per-tensor statistics and exponent histograms (`TensorSummary` / `CKSU`) answer 31-step longitudinal queries in **`56.0 ms`**, while contiguous `prefetch_batch_spans` `pread64` batching decodes all 31 full tensor+optimizer steps in **`5.58 s` (`1.504 GB/s`)**.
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

    subgraph Core["Rust Engine (chronosdb-core v0.2 Wire v3)"]
        ENC["Delta / Skip-Tree DP + DERIVED_RNE + BytePlanes + Huff0 / Zstd"]
        FOR["CKSU Summaries, O(1) Batch Auto-Prune & CKVW Weight Views"]
        STO["WAL (wal.log) + Single-Pass C3 Segments (sNNNNNN.seg) + Manifest"]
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

## How ChronosDB v0.2.0 Compares

| Capability | ChronosDB (Online / SkipTree) | Safetensors | PyTorch DCP | TensorStore / Zarr v3 | ZipNN / `ZipNN_Delta` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bit-exact IEEE-754 (NaN payloads, `-0.0`, subnormals)** | Yes | Yes | Yes | Yes | Yes |
| **Cross-step temporal delta compression** | **Yes** (Class-aware + Skip-Tree DP) | No | No | No (per-step arrays) | `ZipNN_Delta` (byte-XOR chain) |
| **Master-to-BF16/FP16 `DERIVED_RNE` deduplication** | **Yes** | No | No | No | No |
| **Async GPU stall minimization (`B3`, `43.2 GB`)** | **`1.61 s`** (`39.25 s` `fdatasync`) | `202.5 s` (sync + zstd3) | `2.28 s` (`109.1 s` `fdatasync`) | N/A | N/A |
| **1.36 TB WSD lossless archive size (`B4`)** | **`901.18 GB` (`1.508×`)** / `906.81 GB` | `1,358.59 GB` (`1.00×` raw) | `~1,358 GB` (`1.00×` raw) | `1,114.10 GB` (`1.219×`) | `1,091.23 GB` / `980.99 GB` (`1.385×`) |
| **Cold mid-chain `43.8 GB` restore (`B1-CPU`, `step_300`)** | **`11.31 s` (SkipTree)** / `22.56 s` | **`2.78 s`** (`mmap`) | `27.63 s` | `13.82 s` | `461.46 s` (`ZipNN_Delta` depth 6) |
| **O(1) / Full 31-step forensics (`B5`, `8.39 GB`)** | **`56.0 ms` (`CKSU`)** / **`5.58 s` (full)** | `5.76 s` (iterative) | Manual load | `7.30 s` | Manual decompress |
| **Direct zero-copy inference `mmap` (`B1-GPU`, `6.79 GB`)** | `15.7–29.2 s` (export to Safetensors) | **`2.10–2.19 s`** | `9.85 s` | `7.35–7.40 s` | `6.93–30.21 s` (`ZipNN_Delta`) |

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
