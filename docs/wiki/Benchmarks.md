# Benchmarks (GCP Suite B1–B8 & Local Suites)

This page presents the complete empirical evaluation of **ChronosDB v0.2.0 (`WIRE_VERSION_V3 = 3`, `PlaneCodec::Huffman = 4`)** across the **GCP B1–B8 Benchmark Suite** (**`80 / 80` runs `PASS`** with active bit-exact / SHA-256 / crash-integrity verification), comparing both online ingestion (**`ChronosDB`**) and post-training variable-length Skip-Tree reorganization (**`ChronosDB_SkipTree_PostTraining`**, `store.optimize_chains(preset="auto_knee")`) against **`ZipNN`**, **`ZipNN_Delta`** (`arXiv:2411.05239` §4.4 byte-XOR delta), `Safetensors`, `PyTorch DCP`, `TensorStore (Zarr v3)`, `Mergekit`, `PyTorch mmap`, and `Lance`, along with instructions for running the local Rust and Python benchmark suites.

> [!TIP]
> Looking for practical decision guidance based on these numbers? See [When to Use ChronosDB](When-to-Use-ChronosDB).

---

## 1. Execution Environment, Workloads & Methodology

### Hardware Infrastructure (Google Cloud `europe-west4`)
- **Phase 1 (GPU — B3 & B1-GPU):** VM `g2-standard-32` (`32` vCPUs, `128 GiB` RAM, **1× NVIDIA L4 24 GB VRAM**, **1× Local SSD NVMe** `375 GB` on XFS).
- **Phase 2 (POSIX RAID 0 — B4, B1-CPU, B2, B5, B7, B8, B6-MoE & B6-GC):** VM `c2d-standard-32` (`32` vCPUs AMD EPYC, `128 GiB` RAM, **8× Local SSD NVMe** in RAID 0 `/dev/md0` on XFS `3.0 TiB`).
- **Global verification status:** **`80 / 80` trials `PASS`** (`auto_prune_keep_steps = None` disabled across all benchmark runs).

### Real Training Workloads
1. **Primary WSD Trace (Full-Parameter Continued Pre-Training):** `Qwen/Qwen2.5-3B` on `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `seq_len = 2048`), `600` steps using a **WSD (*Warmup-Stable-Decay*)** learning-rate schedule:
   - *Warmup* (`1..100`, every 20 steps), *Stable* (`101..400`, every 20 steps **+ consecutive step `301` after `300`**), *Decay* (`401..600`, every 20 steps).
   - **`31` full snapshots**, **`1,358,589,616,376` bytes (`1,358.59 GB` / `1,265.28 GiB`)** logical: `bfloat16` weights + `float32` master weights + AdamW `exp_avg` ($m_t$) and `exp_avg_sq` ($v_t$) in `float32`.
2. **MoE Aux Workload (B6-MoE):** `allenai/OLMoE-1B-7B-0924` (fragmented expert architecture, `537` tensors measured in metadata).
3. **Quantized Optimizer Aux Workload (B8):** `5` snapshots of `Qwen/Qwen2.5-3B` with `bitsandbytes.optim.AdamW8bit` and scaling tensors (`65,322,421,200` bytes / `65.32 GB` logical total).

### Measurement Protocol
- Iterative benchmarks (`B1-CPU`, `B1-GPU`, `B2`, `B5`, `B6-MoE`): **2 warmup runs + 10 measured iterations**, running `sync && echo 3 > /proc/sys/vm/drop_caches` before every cold read.
- Physical block-device I/O (`Phys Read` / `Phys Write` / `IOs`) captured directly from `/sys/block/<dev>/stat`.

---

## 2. Results by Benchmark

### B1-CPU — Cold Full-State Hydration (`43.83 GB`) to Host RAM
Measures cold reconstruction from 8× NVMe RAID 0 to host RAM (with OS page cache dropped) for a `43,825,471,496`-byte (`43.83 GB`) full checkpoint (`bf16` weights + `fp32` master + AdamW $m_t, v_t$) at early (`step_40`), mid-chain (`step_300`), and decay (`step_580`), verifying bit-for-bit equality. `ZipNN_Delta` uses the same `keyframe_interval = 8` chain budget as online `ChronosDB` (`max_chain_depth = 8`).

| Step | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Peak RSS (MB) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `step_40` | **ChronosDB** | 14.2820 | 14.3318 | 3.069 | 39,011.7 | 0.890× | 50,299.1 | `PASS` |
| `step_40` | **ChronosDB_SkipTree_PostTraining** | 14.3247 | 14.4322 | 3.059 | 39,624.3 | 0.904× | 71,131.3 | `PASS` |
| `step_40` | `Safetensors` | 2.8401 | 2.8887 | 15.431 | 0.0 | 0.000× | 53,085.2 | `PASS` |
| `step_40` | `TensorStore_Zarr3` | 13.8430 | 13.9201 | 3.166 | 39,626.7 | 0.904× | 60,173.6 | `PASS` |
| `step_40` | `PyTorch_DCP` | 27.2933 | 27.6775 | 1.606 | 43,828.8 | 1.000× | 57,440.8 | `PASS` |
| `step_40` | `ZipNN_Delta` *(depth 1)* | 109.7364 | 110.1960 | 0.399 | 66,492.5 | 1.517× | 57,815.7 | `PASS` |
| `step_300` | **ChronosDB_SkipTree_PostTraining** | **11.3128** | **11.4424** | **3.874** | **31,152.6** | **0.711×** | 71,145.8 | `PASS` |
| `step_300` | **ChronosDB** | 22.5589 | 22.9183 | 1.943 | 58,518.5 | 1.335× | 83,047.2 | `PASS` |
| `step_300` | `Safetensors` | 2.7790 | 3.0307 | 15.770 | 0.0 | 0.000× | 83,385.2 | `PASS` |
| `step_300` | `TensorStore_Zarr3` | 13.8216 | 13.8623 | 3.171 | 39,568.1 | 0.903× | 60,913.7 | `PASS` |
| `step_300` | `PyTorch_DCP` | 27.6341 | 27.9114 | 1.586 | 43,828.8 | 1.000× | 58,403.5 | `PASS` |
| `step_300` | `ZipNN_Delta` *(depth 6)* | 461.4598 | 464.5926 | 0.095 | 225,637.6 | 5.149× | 58,543.5 | `PASS` |
| `step_580` | **ChronosDB_SkipTree_PostTraining** | **14.6212** | **14.7058** | **2.997** | **40,554.4** | **0.925×** | 71,488.3 | `PASS` |
| `step_580` | **ChronosDB** | 19.6692 | 19.8069 | 2.228 | 51,620.5 | 1.178× | 82,646.8 | `PASS` |
| `step_580` | `Safetensors` | 2.7064 | 2.7910 | 16.193 | 0.0 | 0.000× | 82,647.0 | `PASS` |
| `step_580` | `TensorStore_Zarr3` | 13.7894 | 13.8415 | 3.178 | 39,570.5 | 0.903× | 61,523.1 | `PASS` |
| `step_580` | `PyTorch_DCP` | 27.7803 | 27.9292 | 1.578 | 43,828.8 | 1.000× | 67,873.8 | `PASS` |
| `step_580` | `ZipNN_Delta` *(depth 5)* | 382.5497 | 384.0095 | 0.115 | 186,168.1 | 4.248× | 59,122.9 | `PASS` |

> [!TIP]
> **`ChronosDB_SkipTree_PostTraining` impact in `B1-CPU`:** Variable-length Skip-Tree dynamic programming (`selected_max_depth = 2`) cuts mid-chain `step_300` restore latency by **`-49.9%` (`2.00×` faster, `22.56 s -> 11.31 s`)** and physical NVMe reads by **`-46.8%` (`58.52 GB -> 31.15 GB`, `0.711×` read amp)** — outperforming `TensorStore_Zarr3` (`13.82 s`), **`2.44×` faster than `PyTorch_DCP` (`27.63 s`)**, and **`40.8×` faster than `ZipNN_Delta` (`461.46 s`)**. (`Safetensors` reports `0.0 MB` physical read during `load_file` because it uses lazy kernel `mmap` on uncompressed files and faults pages in later during verification.)

---

### B1-GPU — Cold Weight Hydration (`6.79 GB`) to VRAM (NVIDIA L4)
Measures cold loading of `bfloat16` model weights (`6,794,207,232` bytes = `6.79 GB`) from single-NVMe storage to `cuda:0` via pinned memory + `non_blocking=True` + `torch.cuda.synchronize()`.

| Step | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Peak RSS (MB) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `step_40` | **ChronosDB** | 15.7207 | 15.7359 | 0.432 | 10,715.6 | 1.577× | 50,387.2 | `PASS` |
| `step_40` | **ChronosDB_SkipTree_PostTraining** | 15.7301 | 15.7610 | 0.432 | 10,715.7 | 1.577× | 53,357.3 | `PASS` |
| `step_40` | `ZipNN_Delta` *(depth 0)* | 6.9332 | 6.9378 | 0.980 | 4,543.9 | 0.669× | 51,062.5 | `PASS` |
| `step_40` | `TensorStore_Zarr3` | 7.3497 | 7.4072 | 0.924 | 5,356.2 | 0.788× | 51,051.5 | `PASS` |
| `step_40` | `PyTorch_DCP` | 9.8492 | 9.8528 | 0.690 | 6,795.1 | 1.000× | 50,387.4 | `PASS` |
| `step_40` | `Safetensors` | 2.1635 | 2.1770 | 3.140 | 0.0 | 0.000× | 50,387.2 | `PASS` |
| `step_300` | **ChronosDB_SkipTree_PostTraining** | **25.7287** | **25.7979** | **0.264** | **18,063.8** | **2.659×** | 53,490.7 | `PASS` |
| `step_300` | **ChronosDB** | 25.9608 | 26.0132 | 0.262 | 18,256.7 | 2.687× | 51,350.8 | `PASS` |
| `step_300` | `ZipNN_Delta` *(depth 1)* | 19.2712 | 19.3628 | 0.353 | 8,121.6 | 1.195× | 51,526.5 | `PASS` |
| `step_300` | `TensorStore_Zarr3` | 7.3716 | 7.4363 | 0.922 | 5,355.2 | 0.788× | 51,516.6 | `PASS` |
| `step_300` | `PyTorch_DCP` | 9.8554 | 9.8578 | 0.689 | 6,795.0 | 1.000× | 51,350.8 | `PASS` |
| `step_300` | `Safetensors` | 2.0972 | 2.1181 | 3.240 | 0.0 | 0.000× | 51,350.8 | `PASS` |
| `step_580` | **ChronosDB** | **28.3611** | **28.4947** | **0.240** | **19,781.1** | **2.911×** | 51,608.3 | `PASS` |
| `step_580` | **ChronosDB_SkipTree_PostTraining** | 29.2157 | 29.2986 | 0.233 | 20,401.2 | 3.003× | 53,699.9 | `PASS` |
| `step_580` | `ZipNN_Delta` *(depth 2)* | 30.2084 | 30.3768 | 0.225 | 11,606.4 | 1.708× | 51,716.1 | `PASS` |
| `step_580` | `TensorStore_Zarr3` | 7.4019 | 7.4364 | 0.918 | 5,354.8 | 0.788× | 51,715.9 | `PASS` |
| `step_580` | `PyTorch_DCP` | 9.8601 | 9.8873 | 0.689 | 6,795.1 | 1.000× | 51,608.3 | `PASS` |
| `step_580` | `Safetensors` | 2.1903 | 2.2022 | 3.102 | 0.0 | 0.000× | 51,608.3 | `PASS` |

> [!NOTE]
> In `B1-GPU`, ChronosDB's `bfloat16` (`derived`) weights live inside a full multi-step training store (`91.2 GB`) and reconstruct from `Master FP32` delta chains on a single NVMe (`1.58×–3.00×` read amp), whereas `Safetensors`/`DCP`/`TensorStore`/`ZipNN_Delta` read a weights-only container (`6.79 GB`). Even storing weights alone, `ZipNN_Delta` scales linearly with chain depth (`6.93 s -> 19.27 s -> 30.21 s`), exceeding ChronosDB's latency by depth `2` (`30.21 s` vs `28.36 s`). For cold-start inference serving, export deployment weights to `.safetensors` (see [When to Use ChronosDB](When-to-Use-ChronosDB)).

---

### B2 — Multi-Process Partial Tensor Slicing (Concurrent Re-sharding)
Simulates topology rescaling where `16` or `32` independent worker processes concurrently open a cold checkpoint (`step_300`) and read only their contiguous row slice of `model.layers.18.mlp.down_proj.weight` (`90,177,536` bytes logical total across ranks) without loading the `43.8 GB` checkpoint.

| Concurrency | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read IOs | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `16` processes | **ChronosDB_SkipTree_PostTraining** | **5.2679** | **5.3128** | **0.017** | **547.7** | **22,704** | `PASS` |
| `16` processes | **ChronosDB** | 5.3704 | 5.4279 | 0.017 | 853.0 | 24,153 | `PASS` |
| `16` processes | `Safetensors` | 5.1962 | 5.2474 | 0.017 | 470.8 | 22,385 | `PASS` |
| `16` processes | `TensorStore_Zarr3` | 5.2333 | 5.2683 | 0.017 | 550.9 | 22,981 | `PASS` |
| `16` processes | `PyTorch_DCP_DTensor` | 6.6508 | 7.3654 | 0.014 | 592.0 | 23,506 | `PASS` |
| `32` processes | **ChronosDB_SkipTree_PostTraining** | **7.4386** | **7.5003** | **0.012** | **541.9** | **23,419** | `PASS` |
| `32` processes | **ChronosDB** | 7.4395 | 7.5290 | 0.012 | 856.5 | 24,492 | `PASS` |
| `32` processes | `Safetensors` | 7.2817 | 7.3362 | 0.012 | 470.4 | 24,330 | `PASS` |
| `32` processes | `TensorStore_Zarr3` | 7.3146 | 7.4396 | 0.012 | 550.6 | 23,349 | `PASS` |
| `32` processes | `PyTorch_DCP_DTensor` | 9.4651 | 9.9315 | 0.010 | 593.8 | 24,101 | `PASS` |

---

### B3 — Live GPU Training Ingestion (`43.20 GB` Snapshot During Active Training)
Captures a `43.20 GB` (`43,203,141,632`-byte) model + AdamW checkpoint **in parallel with active `Qwen2.5-3B` training steps on NVIDIA L4**, measuring **GPU Stall Time** (`gpu_stall_ms`), **Time to `fdatasync`**, physical NVMe write volume, and training throughput impact (`tokens/s`).

| Engine | GPU Stall (ms) | Time to `fdatasync` (s) | Logical Throughput (GB/s) | `tokens/s` Drop (%) | Baseline / During (`tok/s`) | Physical NVMe Write (MB) | Write IOs | Status |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **ChronosDB_Async** | **1,614.3** | **39.2518** | **1.101** | **0.00%** | `352.32 -> 365.05` | **10,418.5** | **5,005** | `PASS` |
| `PyTorch_DCP_Async` | 2,276.3 | 109.1316 | 0.396 | 1.83% | `352.32 -> 345.86` | 43,206.6 | 20,677 | `PASS` |
| `PyTorch_DCP_Sync` | 106,959.6 | 106.9596 | 0.404 | 0.00% | `352.32 -> 389.52` | 43,206.8 | 20,686 | `PASS` |
| `Safetensors_Zstd3` | 202,498.7 | 202.4987 | 0.213 | 0.00% | `352.32 -> 394.22` | 82,159.8 | 43,864 | `PASS` |

> [!TIP]
> **ChronosDB_Async** leads every B3 metric: **`1.61 s`** GPU stall (`1.41×` lower than `PyTorch_DCP_Async`, `66.3×` lower than `PyTorch_DCP_Sync`, `125.4×` lower than `Safetensors_Zstd3`), **`0.00%` `tokens/s` drop** (vs `1.83%` drop in `PyTorch_DCP_Async`), **`4.15×` less NVMe write volume** (`10.42 GB` vs `43.21 GB`), and **`2.78×` faster durable `fdatasync`** (`39.25 s` vs `109.13 s`).

---

### B4 — Lossless Time-Series Compression (`31` Snapshots = `1.359 TB`)
Ingests and compresses the entire `31`-step WSD trace (`1,358,589,616,376` bytes raw) onto 8× NVMe RAID 0.

| Engine | Total Time (s) | Logical Throughput (GB/s) | Compressed Size (GB) | Total Ratio | Physical Read (MB) | Physical Write (MB) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB** *(Online Wire v3)* | **1,481.83** (`24.7 min`) | **0.917** | **901.18** | **1.508×** | 1,434,132.3 | 920,602.3 | `PASS` |
| **ChronosDB_SkipTree_PostTraining** | 2,195.49 *(post-opt)* | 0.619 | **906.81** | **1.498×** | 1,823,576.2 | 1,813,628.6 | `PASS` |
| `ZipNN_Delta` *(`keyframe_interval=8`)* | 3,569.74 (`59.5 min`) | 0.381 | 980.99 | 1.385× | 1,366,854.6 | 932,799.7 | `PASS` |
| `ZipNN` *(standalone)* | 2,237.32 (`37.3 min`) | 0.607 | 1,091.23 | 1.245× | 1,358,747.3 | 1,014,940.6 | `PASS` |
| `Zarr_v3_Shuffle_Zstd3` | 2,729.89 (`45.5 min`) | 0.498 | 1,114.10 | 1.219× | 1,359,603.4 | 904,150.4 | `PASS` |
| `Safetensors_Zstd3` | 860.11 (`14.3 min`) | 1.580 | 1,222.63 | 1.111× | 1,253,783.8 | 34,418.0 | `PASS` |
| `Safetensors_LZ4` | 1,195.45 (`19.9 min`) | 1.136 | 1,358.10 | 1.000× | 1,253,541.9 | 23,392.8 | `PASS` |

**Internal ChronosDB & `ZipNN_Delta` Breakdown in B4:**
- **By section (`ChronosDB` online):** `SEC_WEIGHTS` = `271.79 GB` | `SEC_OPTIMIZER` = `629.38 GB`.
- **By WSD phase (`ChronosDB` online):** *Warmup* = `146.01 GB` | *Stable* = `467.00 GB` | *Decay* = `288.18 GB`.
- **Step-cadence sensitivity:** `step_300` ($\Delta=20$) takes **`29.20 GB`** in `ChronosDB` (vs `31.71 GB` in `ZipNN_Delta`), whereas consecutive `step_301` ($\Delta=1$) drops to **`26.76 GB` (`-8.4%`)** (vs `27.83 GB` in `ZipNN_Delta`).
- **Why `ChronosDB` (`901.18 GB`, `1.508×`) saves `79.8 GB` over `ZipNN_Delta` (`980.99 GB`, `1.385×`) while encoding `2.41×` faster (`1,481.8 s` vs `3,569.7 s`):**
  1. `ChronosDB` deduplicates `bfloat16` weights against `Master FP32` via `DERIVED_RNE`, whereas `ZipNN_Delta` separately delta-compresses `bf16` (`2.466×`).
  2. Unconditional byte-XOR on high-entropy first moments ($m_t$) *hurts* compression in `ZipNN_Delta` (`1.171×` vs `1.185×` in standalone `ZipNN`), whereas `ChronosDB` uses class-aware delta gating (`m_max_chain_depth = 0`, `min_delta_savings_pct = 10`) + `Rotl1BytePlanes` + 4-stream SIMD/BMI2 `PlaneCodec::Huffman`.
- **Skip-Tree Kneedle efficiency:** `ChronosDB_SkipTree_PostTraining` (`preset="auto_knee"`) reuses **`39,279` raw blocks directly without decompression**, patches `3,472` headers, and only re-encodes `14,599` blocks into `selected_max_depth = 2` trees (`+0.62%` storage trade-off to double random cold restore speed in `B1-CPU` and lead `B5` & `B7`).

---

### B5 — Longitudinal Forensic Queries ($L_2$-Norm Curve Across `31` Steps)
Computes the step-by-step $L_2$-norm curve of `model.layers.18.mlp.down_proj.weight` + optimizer states (`8,386,510,848` bytes logical across 31 steps), comparing `ChronosDB_Summary` (`CKSU`), `ChronosDB_SkipTree_PostTraining`, `ChronosDB_Trajectory`, and baseline engines (with `strace -f -c` syscall counts).

| Engine | P50 (s) | P95 (s) | Equiv. Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Syscalls (`strace`) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB_Summary** *(`CKSU` O(1))* | **0.0560** (`56.0 ms`) | **0.0572** | **149.767** | **18.6** | **0.002×** | 7,421 | `PASS` |
| **ChronosDB_SkipTree_PostTraining** | **5.5756** | **5.6163** | **1.504** | **7,051.0** | **0.841×** | 124,654 | `PASS` |
| `Safetensors_Iterative` | 5.7592 | 5.8251 | 1.456 | 10,179.9 | 1.214× | 29,029 | `PASS` |
| **ChronosDB_Trajectory** *(Online Wire v3)* | 5.9390 | 6.0742 | 1.412 | 6,948.8 | 0.829× | 125,078 | `PASS` |
| `TensorStore_Zarr3_4D` | 7.3022 | 7.4535 | 1.148 | 7,648.8 | 0.912× | 5,977 | `PASS` |
| `Lance` | 25.6358 | 25.9865 | 0.327 | 7,647.6 | 0.912× | — | `PASS` |

> [!TIP]
> With Wire v3 contiguous `prefetch_batch_spans` reads and `64 KiB` header/footer `pread64` probes, `ChronosDB_Trajectory` finishes in `5.94 s` (`1.23×` faster than `TensorStore_Zarr3_4D`), and **`ChronosDB_SkipTree_PostTraining` reaches `5.58 s` (`1.504 GB/s`) — beating even uncompressed `Safetensors_Iterative` (`5.76 s`) while reading `-30.7%` less NVMe data (`7.05 GB` vs `10.18 GB`)**.

---

### B6 — MoE Metadata Fragmentation (`OLMoE`) & Retention Pruning (`GC`)

#### B6-MoE: Cold Metadata Inspection (`allenai/OLMoE-1B-7B-0924`)

| Engine | Workload | P50 (s) | P95 (s) | Physical NVMe Read (MB) | Read IOs | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB** | `metadata_parse_olmoe` (`537` tensors) | **0.0034** (`3.4 ms`) | **0.0035** | **0.3** | **8** | `PASS` |
| `Safetensors_MultiShard` | `metadata_parse_olmoe` (`537` tensors) | 0.0310 (`31.0 ms`) | 0.0314 | 50.2 | 237 | `PASS` |
| `TensorStore_Zarr3_Sharding` | `metadata_parse_olmoe_500` (`500` tensors) | 0.1240 (`124.0 ms`) | 0.1253 | 1.6 | 236 | `PASS` |

#### B6-GC: Lossless Retention Pruning (`prune_steps` removing `24` of `31` steps)

| Engine | Total Time (s) | Physical Read (MB) | Physical Write (MB) | Verified Details | Status |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB_SkipTree_PostTraining** | **215.8874** | **262,986.9** | 186,383.0 | `kept_steps=7`, `removed_steps=24`, `rebased_blocks=3,551`, `bytes_rewritten=186.38 GB`, **`bytes_reclaimed=689.22 GB`** | `PASS` |
| **ChronosDB_Prune** *(Online Wire v3)* | 240.8248 | 289,300.4 | 184,322.3 | `kept_steps=7`, `removed_steps=24`, `rebased_blocks=2,468`, `bytes_rewritten=184.32 GB`, **`bytes_reclaimed=685.66 GB`** | `PASS` |
| `Safetensors_DirectUnlink` | 0.0213 | 0.0 | 0.5 | `bytes_rewritten=0` (direct POSIX unlink of independent files) | `PASS` |

*(Note: For continuous online rolling retention in **O(1) with zero rebase (`rebased_blocks = 0`)** while preserving `SEC_SUMMARY` analytics, ChronosDB v0.2.0 provides synchronized `delta_batch_steps` + `auto_prune_keep_steps`, which is disabled by default in benchmark runs.)*

---

### B7 — Cooldown Checkpoint Averaging / EMA (`10` Steps = `67.94 GB`)
Computes the uniform average of the `10` cooldown `bfloat16` checkpoints (`steps 420..600`, `67,942,072,320` bytes read -> `1` averaged `.safetensors` output).

| Engine | Total Time (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Physical NVMe Write (MB) | Read Amp | Numerical Accuracy | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB_SkipTree_PostTraining** | **39.6084** | **1.715** | **95,877.5** | 6,794.4 | **1.411×** | **Bit-exact `fp64` RNE verified** | `PASS` |
| `Mergekit_Linear_Lazy` | 43.7173 | 1.554 | 61,684.6 | 9.5 | 0.908× | Multi-shard linear (`fp32` internal) | `PASS` |
| **ChronosDB_Streaming** *(Online Wire v3)* | 48.4430 | 1.403 | 112,849.7 | 6,794.3 | 1.661× | **Bit-exact `fp64` RNE verified** | `PASS` |
| `Custom_SafeOpen_FP32` | 50.0382 | 1.358 | 61,478.6 | 0.0 | 0.905× | `allclose` (`fp32` sum) | `PASS` |
| `PyTorch_Load_Mmap` | 53.4974 | 1.270 | 68,169.8 | 0.0 | 1.003× | `.pt` checkpoint (`fp32` accumulation) | `PASS` |

---

### B8 — Quantized Optimizer (`AdamW8bit`), IEEE-754 Edge SHA-256 & `SIGKILL` Recovery
Evaluates `5` snapshots (`65.32 GB` logical) with `bitsandbytes.optim.AdamW8bit` (`uint8` states + `absmax` scales + `bf16` weights), extreme IEEE-754 edge values (subnormals, `-0.0`, quiet/payload NaNs, infinities), and mid-write `SIGKILL` crash recovery.

| Engine | Total Time (s) | Logical Throughput (GB/s) | On-Disk Size (GB) | Total Ratio | Physical Read (MB) | Physical Write (MB) | Integrity (`SHA-256` / Crash) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB** *(Online Wire v3)* | 70.9601 | 0.921 | **38.54** | **1.695×** | 65,324.4 | 44,518.8 | `bit_exact=PASS`, `sha256_edge_exact=True`, `sigkill_recovery_ok=True`, `cleaned_temp_files=1` | `PASS` |
| `ZipNN_Delta` | 67.1853 | 0.972 | 39.99 | 1.633× | 7.3 | 39,073.7 | `bit_exact=PASS` | `PASS` |
| **ChronosDB_SkipTree_PostTraining** | 119.7620 *(post-opt)* | 0.545 | 41.20 | 1.586× | 67,915.6 | 82,393.7 | `bit_exact=PASS` (`selected_max_depth=2`, `reused_raw_blocks=10,219`) | `PASS` |
| `ZipNN` *(standalone)* | 100.3647 | 0.651 | 49.59 | 1.317× | 3.1 | 39,834.6 | `PASS` | `PASS` |
| `Safetensors_Atomic` | 31.4237 | 2.079 | 65.32 | 1.000× | 178.4 | 48,842.3 | `PASS` | `PASS` |
| `PyTorch_DCP_Transactional` | 46.7750 | 1.397 | 65.35 | 1.000× | 88.2 | 65,348.9 | `PASS` | `PASS` |

---

## 3. Running Local Benchmarks

### Rust Criterion Micro-Benchmarks (`chronosdb-core`)

```bash
cargo bench -p chronosdb-core
```

Runs `crates/chronosdb-core/benches/core_codecs.rs` and `core_storage.rs`.

### Python Micro-Benchmarks (`pytest-benchmark`)

```bash
uv run maturin develop --release
uv run pytest -m benchmark
```

Runs `tests/benchmarks/test_low_level_benchmarks.py` (deselected in default `pytest` runs via `pyproject.toml`).

---

**Next:** [When to Use ChronosDB](When-to-Use-ChronosDB) · [Contributing & Development](Contributing-and-Development)
