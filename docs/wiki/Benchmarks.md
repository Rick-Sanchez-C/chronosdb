# Benchmarks (GCP Suite B1–B8 & Local Suites)

This page presents the complete empirical evaluation of ChronosDB across the **GCP B1–B8 Benchmark Suite** (`59 / 59` runs `PASS` with active bit-exact / SHA-256 / crash-integrity verification), along with instructions for running the local Rust and Python benchmark suites.

> [!TIP]
> Looking for practical decision guidance based on these numbers? See [When to Use ChronosDB](When-to-Use-ChronosDB).

---

## 1. Execution Environment, Workloads & Methodology

### Hardware Infrastructure (Google Cloud `europe-west4`)
- **Phase 1 (GPU — B3 & B1-GPU):** VM `g2-standard-32` (`32` vCPUs, `128 GiB` RAM, **1× NVIDIA L4 24 GB VRAM**, **1× Local SSD NVMe** `375 GB` on XFS).
- **Phase 2 (POSIX RAID 0 — B4, B1-CPU, B2, B5, B7, B8, B6-MoE & B6-GC):** VM `c2d-standard-32` (`32` vCPUs AMD EPYC, `128 GiB` RAM, **8× Local SSD NVMe** in RAID 0 `/dev/md0` on XFS `3.0 TiB`).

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
Measures cold reconstruction from 8× NVMe RAID 0 to host RAM (with OS page cache dropped) for a `43,825,471,496`-byte (`43.83 GB`) full checkpoint (`bf16` weights + `fp32` master + AdamW $m_t, v_t$) at early (`step_40`), mid-chain (`step_300`), and decay (`step_580`), verifying bit-for-bit equality.

| Step | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Peak RSS (MB) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `step_40` | **ChronosDB** | 14.5364 | 14.6307 | 3.015 | 39,546.0 | 0.902× | 48,385.8 | `PASS` |
| `step_40` | `Safetensors` | 2.8144 | 2.8442 | 15.572 | 0.0 | 0.000× | 51,628.5 | `PASS` |
| `step_40` | `TensorStore_Zarr3` | 13.8053 | 13.8630 | 3.175 | 39,620.1 | 0.904× | 60,406.1 | `PASS` |
| `step_40` | `PyTorch_DCP` | 27.8449 | 28.2918 | 1.574 | 43,828.8 | 1.000× | 56,176.3 | `PASS` |
| `step_300` | **ChronosDB** | 22.7516 | 23.2340 | 1.926 | 58,879.6 | 1.344× | 83,451.7 | `PASS` |
| `step_300` | `Safetensors` | 2.8117 | 2.9198 | 15.587 | 0.0 | 0.000× | 85,183.3 | `PASS` |
| `step_300` | `TensorStore_Zarr3` | 13.8200 | 13.8493 | 3.171 | 39,562.1 | 0.903× | 61,678.9 | `PASS` |
| `step_300` | `PyTorch_DCP` | 28.0749 | 28.4542 | 1.561 | 43,828.8 | 1.000× | 58,694.4 | `PASS` |
| `step_580` | **ChronosDB** | 16.3379 | 16.6020 | 2.682 | 43,861.9 | 1.001× | 74,149.2 | `PASS` |
| `step_580` | `Safetensors` | 2.7331 | 2.7999 | 16.035 | 0.0 | 0.000× | 74,149.3 | `PASS` |
| `step_580` | `TensorStore_Zarr3` | 13.7881 | 13.8648 | 3.179 | 39,566.2 | 0.903× | 62,258.7 | `PASS` |
| `step_580` | `PyTorch_DCP` | 28.0796 | 28.3338 | 1.561 | 43,828.8 | 1.000× | 62,777.8 | `PASS` |

> [!NOTE]
> `Safetensors` reports `0.0 MB` physical read during the timed `load_file` call because it uses lazy kernel `mmap` on uncompressed files and faults pages in later during verification. Among engines performing full reconstruction/compression, **ChronosDB** beats `PyTorch_DCP` across all 3 steps (`1.23×`–`1.92×` faster) with a smaller on-disk footprint.

---

### B1-GPU — Cold Weight Hydration (`6.79 GB`) to VRAM (NVIDIA L4)
Measures cold loading of `bfloat16` model weights (`6,794,207,232` bytes = `6.79 GB`) from single-NVMe storage to `cuda:0` via pinned memory + `non_blocking=True` + `torch.cuda.synchronize()`.

| Step | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Peak RSS (MB) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `step_40` | **ChronosDB** | 16.1241 | 16.1451 | 0.421 | 10,937.8 | 1.610× | 14,047.2 | `PASS` |
| `step_40` | `Safetensors` | 2.1238 | 2.1330 | 3.199 | 0.0 | 0.000× | 14,047.3 | `PASS` |
| `step_40` | `TensorStore_Zarr3` | 7.3602 | 7.3927 | 0.923 | 5,356.2 | 0.788× | 18,541.8 | `PASS` |
| `step_40` | `PyTorch_DCP` | 9.9972 | 10.0179 | 0.680 | 6,795.1 | 1.000× | 17,704.3 | `PASS` |
| `step_300` | **ChronosDB** | 28.3348 | 28.4471 | 0.240 | 19,731.9 | 2.904× | 25,918.7 | `PASS` |
| `step_300` | `Safetensors` | 2.1046 | 2.1176 | 3.228 | 0.0 | 0.000× | 25,833.6 | `PASS` |
| `step_300` | `TensorStore_Zarr3` | 7.3471 | 7.4180 | 0.925 | 5,355.4 | 0.788× | 25,918.9 | `PASS` |
| `step_300` | `PyTorch_DCP` | 9.9818 | 10.0212 | 0.681 | 6,795.1 | 1.000× | 25,834.3 | `PASS` |
| `step_580` | **ChronosDB** | 34.7356 | 34.9102 | 0.196 | 24,219.8 | 3.565× | 32,776.9 | `PASS` |
| `step_580` | `Safetensors` | 2.1403 | 2.1562 | 3.174 | 0.0 | 0.000× | 32,776.9 | `PASS` |
| `step_580` | `TensorStore_Zarr3` | 7.3434 | 7.3902 | 0.925 | 5,354.7 | 0.788× | 32,803.4 | `PASS` |
| `step_580` | `PyTorch_DCP` | 10.0117 | 10.0179 | 0.679 | 6,795.1 | 1.000× | 32,777.1 | `PASS` |

> [!NOTE]
> In `B1-GPU`, ChronosDB's `bfloat16` (`derived`) weights are stored inside a full multi-step training store and reconstruct from `Master FP32` delta chains on a single NVMe (`1.61×–3.57×` read amp), whereas `Safetensors`/`DCP`/`TensorStore` read an isolated directory containing only the `6.79 GB` weights. For cold-start inference serving, export deployment weights to `.safetensors` (see [When to Use ChronosDB](When-to-Use-ChronosDB)).

---

### B2 — Multi-Process Partial Tensor Slicing (Concurrent Re-sharding)
Simulates topology rescaling where `16` or `32` independent worker processes concurrently open a cold checkpoint and read only their contiguous row slice of `model.layers.18.mlp.down_proj.weight` (`90,177,536` bytes logical total across ranks) without loading the `43.8 GB` checkpoint.

| Concurrency | Engine | P50 (s) | P95 (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read IOs | Peak RSS (MB) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `16` processes | **ChronosDB** | 5.3014 | 5.3895 | 0.017 | 847.1 | 25,422 | 17,691.5 | `PASS` |
| `16` processes | `Safetensors` | 5.1481 | 5.1754 | 0.018 | 454.0 | 22,261 | 17,247.0 | `PASS` |
| `16` processes | `TensorStore_Zarr3` | 5.1928 | 5.2368 | 0.017 | 534.8 | 22,113 | 17,247.0 | `PASS` |
| `16` processes | `PyTorch_DCP_DTensor` | 6.6641 | 6.7618 | 0.014 | 574.5 | 23,143 | 17,247.0 | `PASS` |
| `32` processes | **ChronosDB** | 7.4730 | 7.5478 | 0.012 | 853.7 | 22,900 | 17,185.7 | `PASS` |
| `32` processes | `Safetensors` | 7.2999 | 7.3920 | 0.012 | 454.1 | 21,402 | 17,185.7 | `PASS` |
| `32` processes | `TensorStore_Zarr3` | 7.3151 | 7.4444 | 0.012 | 534.8 | 22,787 | 17,185.7 | `PASS` |
| `32` processes | `PyTorch_DCP_DTensor` | 9.4604 | 9.5870 | 0.010 | 574.7 | 22,283 | 17,185.7 | `PASS` |

---

### B3 — Live GPU Training Ingestion (`43.20 GB` Snapshot During Active Training)
Captures a `43.20 GB` (`43,203,141,632`-byte) model + AdamW checkpoint **in parallel with active `Qwen2.5-3B` training steps on NVIDIA L4**, measuring **GPU Stall Time** (`gpu_stall_ms`), **Time to `fdatasync`**, physical NVMe write volume, and training throughput impact (`tokens/s`).

| Engine | GPU Stall (ms) | Time to `fdatasync` (s) | Logical Throughput (GB/s) | `tokens/s` Drop (%) | Baseline / During (`tok/s`) | Physical NVMe Write (MB) | Write IOs | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB_Async** | **1,530.6** | **40.6037** | **1.064** | **0.00%** | `352.35 -> 353.35` | **10,565.7** | **5,057** | `PASS` |
| `PyTorch_DCP_Async` | 2,346.5 | 109.0701 | 0.396 | 0.00% | `352.35 -> 354.63` | 43,206.6 | 20,658 | `PASS` |
| `PyTorch_DCP_Sync` | 106,969.7 | 106.9697 | 0.404 | 0.00% | `352.35 -> 384.77` | 43,206.8 | 20,719 | `PASS` |
| `Safetensors_Zstd3` | 202,634.5 | 202.6345 | 0.213 | 0.00% | `352.35 -> 391.59` | 82,158.6 | 43,826 | `PASS` |

> [!TIP]
> **ChronosDB_Async** leads every B3 metric: `1.53 s` GPU stall (`1.53×` lower than `PyTorch_DCP_Async`, `69.9×` lower than `PyTorch_DCP_Sync`, `132.4×` lower than `Safetensors_Zstd3`), `0.00%` `tokens/s` drop, `4.09×` less NVMe write volume (`10.57 GB` vs `43.21 GB`), and `2.69×` faster durable `fdatasync` (`40.60 s` vs `109.07 s`).

---

### B4 — Lossless Time-Series Compression (`31` Snapshots = `1.359 TB`)
Ingests and compresses the entire `31`-step WSD trace (`1,358,589,616,376` bytes raw) onto 8× NVMe RAID 0.

| Engine | Total Time (s) | Logical Throughput (GB/s) | Compressed Size (GB) | Total Ratio | Physical Read (MB) | Physical Write (MB) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB** | **1,551.24** (`25.9 min`) | 0.876 | **906.86** | **1.498×** | 1,437,303.3 | 922,681.0 | `PASS` |
| `ZipNN` | 2,168.82 (`36.1 min`) | 0.626 | 1,091.04 | 1.245× | 1,359,152.3 | 992,360.9 | `PASS` |
| `Zarr_v3_Shuffle_Zstd3` | 2,729.62 (`45.5 min`) | 0.498 | 1,114.01 | 1.220× | 1,358,680.8 | 892,589.5 | `PASS` |
| `Safetensors_Zstd3` | 857.78 (`14.3 min`) | 1.584 | 1,222.53 | 1.111× | 1,355,408.0 | 14,104.6 | `PASS` |
| `Safetensors_LZ4` | 1,195.12 (`19.9 min`) | 1.137 | 1,358.10 | 1.000× | 1,354,684.0 | 16,090.5 | `PASS` |

**Internal ChronosDB Breakdown in B4:**
- **By section:** `SEC_WEIGHTS` = `273.56 GB` | `SEC_OPTIMIZER` = `633.29 GB`.
- **By WSD phase:** *Warmup* = `147.22 GB` | *Stable* = `469.72 GB` | *Decay* = `289.92 GB`.
- **Step-cadence sensitivity:** `step_300` ($\Delta=20$) takes **`29.32 GB`**, whereas consecutive `step_301` ($\Delta=1$) takes **`26.87 GB` (`-8.4%`)**.
- Compared to `ZipNN` and `Zarr_v3_Shuffle_Zstd3`, ChronosDB achieves both the **best compression ratio (`1.498×`)** and **fastest execution** (`1.40×` faster than `ZipNN`, `1.76×` faster than `Zarr_v3`).

---

### B5 — Longitudinal Forensic Queries ($L_2$-Norm Curve Across `31` Steps)
Computes the step-by-step $L_2$-norm curve of `model.layers.15.self_attn.q_proj.weight` + optimizer states (`8,386,510,848` bytes logical across 31 steps), comparing `ChronosDB_Summary` (`CKSU`), `ChronosDB_Trajectory`, and baseline engines (with `strace` syscall counts).

| Engine | P50 (s) | P95 (s) | Equiv. Logical Throughput (GB/s) | Physical NVMe Read (MB) | Read Amp | Syscalls (`strace`) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB_Summary** | **0.0561** (`56.1 ms`) | **0.0576** | **149.436** | **17.1** | **0.002×** | 6,726 | `PASS` |
| **ChronosDB_Trajectory** | **8.0993** | **8.2279** | 1.035 | **7,031.2** | **0.838×** | 123,154 | `PASS` |
| `Safetensors_Iterative` | 4.2010 | 4.2326 | 1.996 | 9,995.6 | 1.192× | 29,033 | `PASS` |
| `TensorStore_Zarr3_4D` | 6.4740 | 6.7877 | 1.295 | 7,647.7 | 0.912× | 5,921 | `PASS` |
| `Lance` | 17.4385 | 17.8314 | 0.481 | 7,646.2 | 0.912× | — | `PASS` |

---

### B6 — MoE Metadata Fragmentation (`OLMoE`) & Retention Pruning (`GC`)

#### B6-MoE: Cold Metadata Inspection (`allenai/OLMoE-1B-7B-0924`)

| Engine | Workload | P50 (s) | P95 (s) | Physical NVMe Read (MB) | Read IOs | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **ChronosDB** | `metadata_parse_olmoe` (`537` tensors) | **0.0038** (`3.8 ms`) | **0.0041** | **0.1** (`112.0 KiB`) | **10** | `PASS` |
| `Safetensors_MultiShard` | `metadata_parse_olmoe` (`537` tensors) | 0.0303 (`30.3 ms`) | 0.0307 | 49.8 | 223 | `PASS` |
| `TensorStore_Zarr3_Sharding` | `metadata_parse_olmoe_500` (`500` tensors) | 0.1242 (`124.2 ms`) | 0.1259 | 1.7 | 241 | `PASS` |

#### B6-GC: Lossless Retention Pruning (`prune_steps` removing `24` of `31` steps)

| Engine | Total Time (s) | Physical Read (MB) | Physical Write (MB) | Verified Details | Status |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB_Prune** | 256.5197 | 284,328.0 | 187,495.9 | `kept_steps=7`, `removed_steps=24`, `rebased_blocks=3,133`, `bytes_rewritten=187.49 GB`, **`bytes_reclaimed=687.76 GB`** | `PASS` |
| `Safetensors_DirectUnlink` | 0.0050 | 0.0 | 0.1 | `bytes_rewritten=0` (direct POSIX unlink of independent files) | `PASS` |

---

### B7 — Cooldown Checkpoint Averaging / EMA (`10` Steps = `67.94 GB`)
Computes the uniform average of the `10` cooldown `bfloat16` checkpoints (`steps 420..600`, `67,942,072,320` bytes read -> `1` averaged `.safetensors` output).

| Engine | Total Time (s) | Logical Throughput (GB/s) | Physical NVMe Read (MB) | Physical NVMe Write (MB) | Read Amp | Numerical Accuracy | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB_Streaming** | **40.4547** | **1.679** | 105,064.6 | 6,794.3 | 1.546× | **Bit-exact `fp64` RNE verified** | `PASS` |
| `Mergekit_Linear_Lazy` | 45.0710 | 1.507 | 66,814.1 | 9.4 | 0.983× | Multi-shard linear (`fp32` internal) | `PASS` |
| `Custom_SafeOpen_FP32` | 51.7281 | 1.313 | 66,611.3 | 0.0 | 0.980× | `allclose` (`fp32` sum) | `PASS` |
| `PyTorch_Load_Mmap` | 54.9447 | 1.237 | 68,173.9 | 0.0 | 1.003× | `.pt` checkpoint (`fp32` accumulation) | `PASS` |

---

### B8 — Quantized Optimizer (`AdamW8bit`), IEEE-754 Edge SHA-256 & `SIGKILL` Recovery
Evaluates `5` snapshots (`65.32 GB` logical) with `bitsandbytes.optim.AdamW8bit` (`uint8` states + `absmax` scales + `bf16` weights), extreme IEEE-754 edge values (subnormals, `-0.0`, quiet/payload NaNs, infinities), and mid-write `SIGKILL` crash recovery.

| Engine | Total Time (s) | Logical Throughput (GB/s) | On-Disk Size (GB) | Total Ratio | Physical Read (MB) | Physical Write (MB) | Integrity (`SHA-256` / Crash) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ChronosDB** | 71.3036 | 0.916 | **39.32** | **1.661×** | 65,324.2 | **39,325.0** | `bit_exact=PASS`, `sha256_edge_exact=True`, `sigkill_recovery_ok=True`, `cleaned_temp_files=1` | `PASS` |
| `Safetensors_Atomic` | 31.6470 | 2.064 | 65.32 | 1.000× | 0.8 | 49,399.3 | `PASS` | `PASS` |
| `PyTorch_DCP_Transactional` | 50.1002 | 1.304 | 65.35 | 1.000× | 0.3 | 73,943.9 | `PASS` | `PASS` |
| `ZipNN` | 90.4758 | 0.722 | 49.60 | 1.317× | 0.8 | 56,919.2 | `PASS` | `PASS` |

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
