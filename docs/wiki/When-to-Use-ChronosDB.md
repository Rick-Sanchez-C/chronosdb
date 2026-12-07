# When to Use (and Not Use) ChronosDB

ChronosDB is purpose-built for **multi-step ML training series**—where you repeatedly save large model + optimizer checkpoints, need minimal GPU training stalls, want strong lossless compression, and inspect or average checkpoints over time.

It is **not** designed to replace uncompressed `mmap` formats like `safetensors` for **cold-start inference serving** or **isolated single-shot saves**. This guide uses measured results from the **GCP B1–B8 Benchmark Suite** (59/59 `PASS` runs on `Qwen/Qwen2.5-3B`, `allenai/OLMoE-1B-7B-0924`, and `AdamW8bit`; see [Benchmarks](Benchmarks)) to help you decide cleanly.

---

## Quick Decision Matrix

| Workload / Requirement | Use ChronosDB? | Benchmark Evidence | Recommended Approach |
| :--- | :--- | :--- | :--- |
| **Live GPU training with frequent checkpoints** | **Yes (Best-in-class)** | **B3:** `1.53 s` GPU stall, `0.00%` `tok/s` drop, `40.60 s` `fdatasync`, `4.09×` fewer NVMe bytes written than DCP | Use `ingest_step_async` with `PinnedBufferPool` (`ChronosStorageWriter`, `ChronosFSDP2Checkpointer`, `ChronosTrainerCallback`) |
| **Multi-step training archive (storage/bandwidth constrained)** | **Yes (Best-in-class)** | **B4 & B8:** `1.498×` on `1.359 TB` WSD trace (`906.86 GB`); `1.661×` on `AdamW8bit` (`1.27×–1.40×` faster than ZipNN) | Keep persistent `SeriesStore` open across steps; tighter step intervals (`Δstep=1`) compress even better (`-8.4%` vs `Δstep=20`) |
| **Training forensics, health monitoring & MoE inspection** | **Yes (Best-in-class)** | **B5 & B6-MoE:** `56.1 ms` for 31-step L2 norms (`17.1 MB` read); `3.8 ms` / `10` IOs for `OLMoE` (`537` tensors) | Query `read_summary()` / `read_distributed_summary()` instead of loading checkpoints |
| **Cooldown checkpoint averaging / EMA** | **Yes (Best-in-class)** | **B7:** `40.45 s` (`1.679 GB/s`) across 10 steps (`67.94 GB`) — fastest engine and only bit-exact `fp64` RNE to `bf16` | Use `average_steps()`, `average_distributed_steps()`, or `average_steps_to_hf()` |
| **Concurrent multi-worker re-sharding / slicing** | **Yes** | **B2:** `5.30 s` (16 ranks) / `7.47 s` (32 ranks), matching `Safetensors`/`Zarr3` and `1.26×` faster than `PyTorch_DCP_DTensor` | Use `read_tensor_slice()`, `read_tensor_nd_slice()`, or `ChronosStorageReader` |
| **Bit-exact reproducibility & `SIGKILL` crash safety** | **Yes** | **B8:** SHA-256 bit-exact on IEEE-754 edge cases + clean WAL recovery after `SIGKILL` | Reopen with `SeriesStore.open_recover()` and audit with `verify_series()` |
| **Cold-start inference weight loading to VRAM** | **No (Export first)** | **B1-GPU:** `16.1–34.7 s` (`1.61×–3.57×` read amp) vs `2.12 s` for `Safetensors` `mmap` | Train in ChronosDB, then export weights via `export_step_to_safetensors` / `consolidate_to_safetensors` / `export_hf_checkpoint` |
| **Single isolated checkpoint (1 step, no forensics/EMA)** | **No** | No temporal history for delta compression; single-file overhead unnecessary | Use plain `safetensors` |
| **Instant `O(1)` deletion of intermediate checkpoints** | **Caution** | **B6-GC:** `prune_steps` reclaims `687.76 GB` across 24 pruned steps, but rewrites `187.49 GB` (`256.5 s`) vs `5 ms` `unlink` | Run `prune_steps()` offline/between stages or lower `max_chain_depth` / `segment_steps` |
| **Latency-first cold full-state restore on deep delta chains** | **Trade-off** | **B1-CPU:** `14.5–22.8 s` (`1.23×–1.92×` faster than `PyTorch_DCP`, slower than `2.8 s` `Safetensors` `mmap`) | Lower `max_chain_depth` / `max_keyframe_span` (e.g. `4` instead of `8`) if cold restore speed beats compression |

---

## When to Use ChronosDB

### 1. Live GPU Training Where Checkpoint Stalls Hurt Throughput (B3)
In **B3** (`43.20 GB` `Qwen2.5-3B` model + AdamW snapshot captured during active L4 GPU training):
- **`ChronosDB_Async`** blocks the GPU training loop for only **`1,530.6 ms`** (`1.53 s`), which is **`1.53×` lower** than `PyTorch_DCP_Async` (`2,346.5 ms`), **`69.9×` lower** than `PyTorch_DCP_Sync` (`106.97 s`), and **`132.4×` lower** than `Safetensors_Zstd3` (`202.63 s`).
- **`0.00%` throughput degradation** (`352.35 -> 353.35 tok/s`) while background compression and disk flush run concurrently.
- Durable persistence (`fdatasync`) completes in **`40.60 s`** vs **`109.07 s`** for `PyTorch_DCP_Async` (`2.69×` faster), while writing **`4.09×` less physical NVMe data** (`10.57 GB` vs `43.21 GB`).

Use ChronosDB whenever frequent checkpointing is needed for fault tolerance, spot-instance preemption, or RL/post-training evaluation without burning GPU hours.

### 2. Long Training Runs & High-Entropy Quantized Optimizer States (B4, B8)
- **Full-parameter LLM WSD trace (B4):** Across `31` checkpoints (`1,358.59 GB` logical), ChronosDB achieves the smallest on-disk footprint at **`906.86 GB` (`1.498×`)**, beating `ZipNN` (`1,091.04 GB`, `1.245×`), `Zarr_v3_Shuffle_Zstd3` (`1,114.01 GB`, `1.220×`), and `Safetensors_Zstd3` (`1,222.53 GB`, `1.111×`), while ingesting **`1.40×` faster than `ZipNN`** and **`1.76×` faster than `Zarr_v3_Shuffle_Zstd3`**.
- **Consecutive-step sensitivity (B4):** Saving consecutive steps (`step_301`, `Δstep = 1`) reduces compressed size from `29.32 GB` (`step_300`, `Δstep = 20`) to **`26.87 GB` (`-8.4%`)** because temporal delta prediction captures smooth optimizer and weight trajectories.
- **8-bit optimizers (B8):** On `5` snapshots (`65.32 GB`) using `bitsandbytes.optim.AdamW8bit` (`uint8` quantized states + `absmax` scales + `bf16` weights), ChronosDB compresses to **`39.32 GB` (`1.661×`)** vs `49.60 GB` (`1.317×`) for `ZipNN` while running **`1.27×` faster**.

### 3. Training Forensics, Divergence Triage & MoE Inspection (B5, B6-MoE)
- **Longitudinal diagnostics (B5):** Computing the $L_2$-norm curve of `model.layers.15.self_attn.q_proj.weight` + optimizer moments across `31` steps (`8.39 GB` logical) via `ChronosDB_Summary` takes **`56.1 ms`** (`17.1 MB` NVMe read, `0.002×` read amp) — **`74.9×` faster** than iterating `.safetensors` (`4.20 s`) and **`115.4×` faster** than `TensorStore_Zarr3_4D` (`6.47 s`).
- **Fragmented MoE schemas (B6-MoE):** Inspecting `allenai/OLMoE-1B-7B-0924` (`537` tensors) cold after `drop_caches` takes **`3.8 ms`** with **`10` read IOs** (`112.0 KiB` read), compared to **`30.3 ms`** / `223` IOs for multi-shard `Safetensors` (`8.0×` slower) and **`124.2 ms`** / `241` IOs for `TensorStore_Zarr3_Sharding` (`32.7×` slower).

### 4. Cooldown Model Merging & Checkpoint EMA (B7)
Averaging `10` cooldown `bf16` checkpoints (`67.94 GB` logical) in **B7**:
- **`ChronosDB_Streaming`** finishes in **`40.45 s` (`1.679 GB/s`)**, outperforming `Mergekit_Linear_Lazy` (`45.07 s`), `Custom_SafeOpen_FP32` (`51.73 s`), and `PyTorch_Load_Mmap` (`54.94 s`).
- It is the **only** tested engine that performs direct `float64` accumulation with strict IEEE-754 round-to-nearest-even (`RNE`) directly to `bfloat16` (avoiding double-rounding bias from intermediate `float32`), passing bit-exact verification against an independent `fp64` RNE reference.

### 5. Strict Reproducibility & Crash Integrity (B8)
ChronosDB verifies every record with `CRC32C` and every reconstructed tensor with `xxh3_64`, preserves bit-exact IEEE-754 corner cases (`-0.0`, subnormals, quiet/signaling NaN payloads, infinities) verified by SHA-256, and recovers cleanly from `SIGKILL` mid-write via `SeriesStore.open_recover(...)` (`cleaned_temp_files`, WAL deduplication, and tail truncation).

---

## When *Not* to Use ChronosDB

### 1. Direct Inference Serving / Cold VRAM Weight Loading (B1-GPU)
In **B1-GPU** (cold load of `6.79 GB` `bf16` inference weights into an NVIDIA L4 over a single NVMe):
- Uncompressed `Safetensors` (`mmap`) completes in **`2.12 s`**.
- `ChronosDB` takes **`16.12 s` (`step_40`) to `34.74 s` (`step_580`)** with **`1.61×` to `3.57×` read amplification**.

**Why:** Inside a full training checkpoint, `derived` `bfloat16` weights are encoded relative to `master` `float32` weights (`DERIVED_RNE`), and `master` weights sit on temporal delta chains. Reconstructing `derived` weights from cold disk therefore touches `master` delta chains on the same NVMe, whereas standalone `Safetensors` maps contiguous `bf16` pages directly.

**How to handle it:** Keep ChronosDB as the **training store**, then export inference/deployment artifacts to `.safetensors` using `export_step_to_safetensors()`, `consolidate_to_safetensors()`, `consolidate_megatron_step_to_safetensors()`, or `export_hf_checkpoint()`.

### 2. Single-Shot Standalone Checkpoints
If your workflow saves a single static model snapshot once (e.g., publishing final weights) with no optimizer history, no longitudinal `TensorSummary` queries, and no multi-step EMA, ChronosDB's delta engine and WAL/segment lifecycle add complexity without temporal savings. Use `safetensors` directly.

### 3. Workloads Requiring Instant `O(1)` Deletion of Arbitrary Intermediate Steps (B6-GC)
In **B6-GC** (`prune_steps` removing `24` of `31` checkpoints from a `906.86 GB` series):
- ChronosDB safely reclaims **`687.76 GB`** and keeps all `7` anchor checkpoints bit-exact, but doing so requires rebasing **`3,133` delta blocks** (`187.49 GB` rewritten, `284.3 GB` read) over **`256.5 s`**.
- Independent files (`Safetensors_DirectUnlink`) delete in **`5 ms`** with zero rewrite.

**Mitigation:** Schedule `prune_steps()` as an offline/end-of-stage maintenance job rather than inside the critical training loop, or use smaller `max_chain_depth` / `segment_steps` to bound rebase work.

### 4. Cold Full-State Restores Where Latency Beats Storage (B1-CPU)
In **B1-CPU** (cold restore of a full `43.83 GB` training state to RAM after `drop_caches`):
- ChronosDB (**`14.54 s`** at `step_40`, **`22.75 s`** at `step_300`, **`16.34 s`** at `step_580`) is **`1.23×–1.92×` faster than `PyTorch_DCP`** (`~28.0 s`),
- **However**, at deep delta chains (`step_300`), read amplification (`1.344×`) makes ChronosDB slower than `TensorStore_Zarr3` (`13.82 s`) and uncompressed `Safetensors` `mmap` (`~2.8 s` OS demand-paged).

**Mitigation:** If fast cold restart from any arbitrary historical step matters more than maximum compression, lower `max_chain_depth` and `max_keyframe_span` (for example `4` instead of `8`) at `SeriesStore.create(...)` time.

---

## Recommended Production Pattern: Hybrid Training + Export

Most production teams get the best of both worlds by pairing ChronosDB during training with Safetensors export for serving:

```mermaid
flowchart LR
    TRAIN["GPU Training Loop (FSDP2 / DCP / Megatron / HF)"] -->|"ingest_step_async (1.53 s stall)"| CDB["ChronosDB SeriesStore (per-rank)"]
    CDB -->|"read_summary / read_distributed_summary (56 ms)"| MON["Live Forensics & Anomaly Alerts"]
    CDB -->|"average_steps / average_distributed_steps (1.68 GB/s)"| EMA["Bit-Exact Cooldown EMA"]
    CDB -->|"consolidate_to_safetensors / export_hf_checkpoint"| SERVE["Sharded Safetensors / HF Hub"]
    SERVE -->|"mmap zero-copy (2.1 s)"| INF["vLLM / SGLang / TensorRT-LLM Inference"]
```

---

**Next:** [Installation and Setup](Installation-and-Setup) · [Quickstart](Quickstart) · [Full Benchmarks (GCP B1–B8)](Benchmarks)
