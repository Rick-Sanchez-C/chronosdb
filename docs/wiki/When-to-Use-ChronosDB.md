# When to Use (and Not Use) ChronosDB

ChronosDB is purpose-built for **multi-step ML training series**—where you repeatedly save large model + optimizer checkpoints, need minimal GPU training stalls, want strong lossless compression, and inspect, prune, or average checkpoints over time.

It is **not** designed to replace uncompressed `mmap` formats like `safetensors` for **cold-start inference serving** or **isolated single-shot saves**. This guide uses measured v0.2.0 Wire v3 results from the **GCP B1–B8 Benchmark Suite** (**`80 / 80` `PASS` runs** on `Qwen/Qwen2.5-3B`, `allenai/OLMoE-1B-7B-0924`, and `AdamW8bit`; see [Benchmarks](Benchmarks)) to help you decide cleanly.

---

## Quick Decision Matrix

| Workload / Requirement | Use ChronosDB? | Benchmark Evidence (v0.2.0 Wire v3) | Recommended Approach |
| :--- | :--- | :--- | :--- |
| **Live GPU training with frequent checkpoints** | **Yes (Best-in-class)** | **B3:** `1.61 s` GPU stall, `0.00%` `tok/s` drop, `39.25 s` `fdatasync`, `4.15×` fewer NVMe bytes written than DCP | Use `ingest_step_async` with `PinnedBufferPool` (`ChronosStorageWriter`, `ChronosFSDP2Checkpointer`, `ChronosTrainerCallback`) |
| **Multi-step training archive (storage/bandwidth constrained)** | **Yes (Best-in-class)** | **B4 & B8:** `1.508×` on `1.359 TB` WSD trace (`901.18 GB`, `79.8 GB` smaller & `2.41×` faster than `ZipNN_Delta`); `1.695×` on `AdamW8bit` | Keep persistent `SeriesStore` open across steps; tighter step intervals (`Δstep=1`) compress even better (`-8.4%` vs `Δstep=20`) |
| **Fast random cold full-state restore & archive read speed** | **Yes (With Skip-Tree)** | **B1-CPU (`step_300`):** `ChronosDB_SkipTree_PostTraining` restores `43.83 GB` in **`11.31 s` (`3.87 GB/s`, `0.711×` read amp)** — beating `TensorStore_Zarr3` (`13.82 s`), `PyTorch_DCP` (`27.63 s`), and `ZipNN_Delta` (`461.46 s`) | Run `store.optimize_chains(preset="auto_knee")` post-training or `SeriesStore.ingest_offline_series(...)` |
| **Training forensics, health monitoring & MoE inspection** | **Yes (Best-in-class)** | **B5 & B6-MoE:** `56.0 ms` for 31-step L2 norms via `CKSU` (`18.6 MB` read), and `5.58 s` full trajectory (beating `Safetensors` `5.76 s`); `3.4 ms` / `8` IOs for `OLMoE` (`537` tensors) | Query `read_summary()` / `read_distributed_summary()` for O(1) analytics, or `read_tensor_trajectory()` for exact tensor curves |
| **Cooldown checkpoint averaging / EMA** | **Yes (Best-in-class)** | **B7:** `39.61 s` (`1.715 GB/s` post-SkipTree; `48.44 s` online) across 10 steps (`67.94 GB`) — fastest engine and only bit-exact `fp64` RNE to `bf16` | Use `average_steps()`, `average_distributed_steps()`, or `average_steps_to_hf()` |
| **Concurrent multi-worker re-sharding / slicing** | **Yes** | **B2:** `5.27 s` (16 ranks) / `7.44 s` (32 ranks), matching `Safetensors`/`Zarr3` and `1.27×` faster than `PyTorch_DCP_DTensor` | Use `read_tensor_slice()`, `read_tensor_nd_slice()`, or `ChronosStorageReader` |
| **Rolling retention during live training (O(1) deletion)** | **Yes (With Batch Tiering)** | Online `delta_batch_steps` + `auto_prune_keep_steps` drops closed batches in **O(1) with `rebased_blocks = 0`** while retaining `CKSU` analytics; post-hoc arbitrary `prune_steps` (**B6-GC**) reclaims `689.2 GB` in `215.9 s` | Configure `delta_batch_steps >= 8` + `auto_prune_keep_steps` for live rolling windows; use `prune_steps()` for arbitrary offline subsetting |
| **Bit-exact reproducibility & `SIGKILL` crash safety** | **Yes** | **B8:** SHA-256 bit-exact on IEEE-754 edge cases + clean WAL & batch recovery after `SIGKILL` | Reopen with `SeriesStore.open_recover()` and audit with `verify_series()` |
| **Cold-start inference weight loading to VRAM** | **No (Export first)** | **B1-GPU:** `15.7–29.2 s` (`1.58×–3.00×` read amp from `Master FP32`) vs `2.10 s` for `Safetensors` `mmap` | Train in ChronosDB, then export weights via `export_step_to_safetensors` / `consolidate_to_safetensors` / `export_hf_checkpoint` |
| **Single isolated checkpoint (1 step, no forensics/EMA)** | **No** | No temporal history for delta compression; single-file overhead unnecessary | Use plain `safetensors` |

---

## When to Use ChronosDB

### 1. Live GPU Training Where Checkpoint Stalls Hurt Throughput (B3)
In **B3** (`43.20 GB` `Qwen2.5-3B` model + AdamW snapshot captured during active L4 GPU training):
- **`ChronosDB_Async`** blocks the GPU training loop for only **`1,614.3 ms`** (`1.61 s`), which is **`1.41×` lower** than `PyTorch_DCP_Async` (`2,276.3 ms`), **`66.3×` lower** than `PyTorch_DCP_Sync` (`106.96 s`), and **`125.4×` lower** than `Safetensors_Zstd3` (`202.50 s`).
- **`0.00%` throughput degradation** (`352.32 -> 365.05 tok/s`, vs `1.83%` drop in `PyTorch_DCP_Async`) while background compression and disk flush run concurrently.
- Durable persistence (`fdatasync`) completes in **`39.25 s`** vs **`109.13 s`** for `PyTorch_DCP_Async` (`2.78×` faster), while writing **`4.15×` less physical NVMe data** (`10.42 GB` vs `43.21 GB`).

Use ChronosDB whenever frequent checkpointing is needed for fault tolerance, spot-instance preemption, or RL/post-training evaluation without burning GPU hours.

### 2. Long Training Runs & High-Entropy Quantized Optimizer States (B4, B8)
- **Full-parameter LLM WSD trace (B4):** Across `31` checkpoints (`1,358.59 GB` logical), Wire v3 `ChronosDB` (`PlaneCodec::Huffman` + `Rotl1BytePlanes` + `DERIVED_RNE`) achieves the smallest on-disk footprint at **`901.18 GB` (`1.508×`)** in **`1,481.83 s` (`0.917 GB/s`)** — saving **`79.8 GB` over `ZipNN_Delta`** (`980.99 GB`, `1.385×`) while encoding **`2.41×` faster** (`1,481.8 s` vs `3,569.7 s`), and beating standalone `ZipNN` (`1,091.23 GB`, `1.245×`), `Zarr_v3_Shuffle_Zstd3` (`1,114.10 GB`, `1.219×`), and `Safetensors_Zstd3` (`1,222.63 GB`, `1.111×`).
- **Consecutive-step sensitivity (B4):** Saving consecutive steps (`step_301`, `Δstep = 1`) reduces compressed size from `29.20 GB` (`step_300`, `Δstep = 20`) to **`26.76 GB` (`-8.4%`)**.
- **8-bit optimizers (B8):** On `5` snapshots (`65.32 GB`) using `bitsandbytes.optim.AdamW8bit` (`uint8` quantized states + `absmax` scales + `bf16` weights), ChronosDB compresses to **`38.54 GB` (`1.695×`)**, beating `ZipNN_Delta` (`39.99 GB`, `1.633×`) and standalone `ZipNN` (`49.59 GB`, `1.317×`).

### 3. Post-Training Archive Optimization for Fast Random Restores, Trajectories & EMA (B1-CPU, B5, B7)
Running `store.optimize_chains(preset="auto_knee")` (`ChronosDB_SkipTree_PostTraining`) solves a 3D Pareto Skip-Tree dynamic program per tensor and selects the Kneedle knee (`selected_max_depth = 2`, reusing `39,279` raw blocks directly without decompression):
- **B1-CPU (`step_300` cold restore of `43.83 GB`):** Cuts restore latency in half (`22.56 s -> 11.31 s`, **`3.874 GB/s`**, **`0.711×` read amp**), beating `TensorStore_Zarr3` (`13.82 s`), `PyTorch_DCP` (`27.63 s`), and `ZipNN_Delta` (`461.46 s`, **`40.8×` faster**).
- **B5 (31-step full tensor trajectory):** Reconstructs `8.39 GB` across `31` steps in **`5.58 s` (`1.504 GB/s`)**, beating even uncompressed `Safetensors_Iterative` (`5.76 s`) while reading `-30.7%` less NVMe data.
- **B7 (10-step `67.94 GB` cooldown EMA):** Completes in **`39.61 s` (`1.715 GB/s`)**, outperforming `Mergekit_Linear_Lazy` (`43.72 s`), `Custom_SafeOpen_FP32` (`50.04 s`), and `PyTorch_Load_Mmap` (`53.50 s`) while remaining the **only** tested engine with bit-exact `fp64` RNE directly to `bfloat16`.

### 4. Instant Training Forensics & MoE Schema Inspection (B5, B6-MoE)
- **O(1) longitudinal diagnostics (B5):** Querying the 31-step $L_2$-norm curve via `ChronosDB_Summary` (`CKSU`) takes **`56.0 ms`** (`18.6 MB` NVMe read, `0.002×` read amp) — **`102.8×` faster** than iterating `.safetensors` (`5.76 s`) and **`130.4×` faster** than `TensorStore_Zarr3_4D` (`7.30 s`).
- **Fragmented MoE schemas (B6-MoE):** Inspecting `allenai/OLMoE-1B-7B-0924` (`537` tensors) cold after `drop_caches` takes **`3.4 ms`** with **`8` read IOs** (`0.3 MB` read), compared to **`31.0 ms`** / `237` IOs for multi-shard `Safetensors` (`9.1×` slower) and **`124.0 ms`** / `236` IOs for `TensorStore_Zarr3_Sharding` (`36.5×` slower).

---

## When *Not* to Use ChronosDB (and How to Mitigate Trade-offs)

### 1. Direct Inference Serving / Cold VRAM Weight Loading (B1-GPU)
In **B1-GPU** (cold load of `6.79 GB` `bf16` inference weights into an NVIDIA L4 over a single NVMe):
- Uncompressed `Safetensors` (`mmap`) completes in **`2.10–2.19 s`**.
- `ChronosDB` takes **`15.72 s` (`step_40`) to `28.36 s` (`step_580`)** (`25.73 s` at `step_300` with `SkipTree`) because `derived` `bfloat16` weights inside a full `91.2 GB` training store reconstruct from `Master FP32` delta chains.

**How to handle it:** Keep ChronosDB as the **training store**, then export inference/deployment artifacts to `.safetensors` using `export_step_to_safetensors()`, `consolidate_to_safetensors()`, `consolidate_megatron_step_to_safetensors()`, or `export_hf_checkpoint()`.

### 2. Single-Shot Standalone Checkpoints
If your workflow saves a single static model snapshot once (e.g., publishing final weights) with no optimizer history, no longitudinal `TensorSummary` queries, and no multi-step EMA, ChronosDB's delta engine and WAL/segment lifecycle add complexity without temporal savings. Use `safetensors` directly.

### 3. Rolling Online Retention vs. Arbitrary Post-Hoc Intermediate Deletion (B6-GC)
- **During live training (Solved in O(1) in v0.2.0):** Enable synchronized `delta_batch_steps` (recommended `>= 8`; values `< 4` emit `ChronosConfigWarning` due to high keyframe & `fsync` overhead) together with `auto_prune_keep_steps`. Closed batches never share delta edges with newer batches (`rebased_blocks = 0`), so ChronosDB consolidates their `CKSU` summaries into a tiny `AnalyticsOnly` `.seg` and unlinks heavy `.seg` files in **O(1)**.
- **Arbitrary post-hoc subsetting (B6-GC):** Calling `prune_steps()` to delete `24` arbitrary intermediate steps out of an unpruned `31`-step series safely reclaims **`685.66–689.22 GB`**, but requires rebasing delta blocks (`215.9 s` on `SkipTree`, `240.8 s` online) vs `21 ms` `unlink` on uncompressed files. Run `prune_steps()` offline between training stages when arbitrary non-rolling cherry-picking is required.

---

## Recommended Production Pattern: Hybrid Training + Skip-Tree / Export

Most production teams get the best of every regime by pairing ChronosDB during training with optional post-training Skip-Tree optimization and Safetensors export for serving:

```mermaid
flowchart LR
    TRAIN["GPU Training Loop (FSDP2 / DCP / Megatron / HF)"] -->|"ingest_step_async (1.61 s stall, O(1) auto-prune)"| CDB["ChronosDB SeriesStore (Wire v3)"]
    CDB -->|"read_summary / read_distributed_summary (56 ms)"| MON["Live Forensics & Early Batch Reset"]
    CDB -->|"optimize_chains (Skip-Tree DP + Kneedle)"| OPT["Fast Archive (3.87 GB/s restore, 1.72 GB/s EMA)"]
    OPT -->|"average_steps / consolidate_to_safetensors"| SERVE["Sharded Safetensors / HF Hub"]
    SERVE -->|"mmap zero-copy (2.1 s)"| INF["vLLM / SGLang / TensorRT-LLM Inference"]
```

---

**Next:** [Installation and Setup](Installation-and-Setup) · [Quickstart](Quickstart) · [Full Benchmarks (GCP B1–B8)](Benchmarks)
