# Lifecycle: Pruning, Auto-Prune, Skip-Tree Optimization & Checkpoint Averaging

ChronosDB manages the entire checkpoint lifecycle—from **O(1) online auto-pruning (`AnalyticsOnly` tiering)** and **arbitrary milestone rebasing (`prune_steps`)**, to **post-training Skip-Tree delta reorganization (`optimize_chains` / `ingest_offline_series`)**, **streaming checkpoint averaging (EMA)**, and **lossless `.safetensors` import/export**.

---

## 1. Retention Pruning with Lossless Rebasing (`prune_steps`)

Because ChronosDB uses temporal delta chains (`SUB_PREV` / `SUB_KEYFRAME`), deleting an intermediate parent step cannot simply unlink bytes without breaking downstream deltas.

`SeriesStore.prune_steps(keep_step_ids)` solves this atomically and losslessly:
1. Flushes any buffered WAL steps into segments (`flush()`).
2. Identifies all segments containing deleted steps or kept steps whose `ref_step_id` is not in `keep_step_ids`.
3. **Rebases** any kept delta block or view whose parent is being removed into a standalone keyframe (`PredMode::None`), preserving **bit-exact** data for every kept step.
4. Atomically writes compacted segments, updates `manifest.bin`, and unlinks obsolete segment files.

```python
from chronosdb import SeriesStore

with SeriesStore.open("/nvme/run.cdb") as store:
    # Retain only milestone checkpoints (e.g., every 100 steps)
    keep = [100, 200, 300, 400, 500, 600]
    report = store.prune_steps(keep)
    print(
        f"Kept {report.kept_steps} steps, removed {report.removed_steps}, "
        f"rebased {report.rebased_blocks} blocks, reclaimed {report.bytes_reclaimed / 1e9:.2f} GB"
    )
```

> [!NOTE]
> In benchmark **B6-GC** (Wire v3), pruning `24` of `31` steps reclaimed **`689.22 GB`** in **`215.9 s`** on `ChronosDB_SkipTree_PostTraining` (`rebased_blocks = 3,551`, `186.38 GB` rewritten) and **`685.66 GB`** in **`240.8 s`** on online `ChronosDB_Prune` (`rebased_blocks = 2,468`, `184.32 GB` rewritten), passing full bit-exact verification on all `7` kept checkpoints. Schedule `prune_steps` between training stages or offline rather than inside latency-critical training steps—or use `auto_prune_keep_steps` below for O(1) online rolling retention.

---

## 1.5 Online O(1) Zero-Rebase Auto-Prune (`auto_prune_keep_steps`)

For long training runs where you only need to restore from the most recent $K$ checkpoints—while **retaining lightweight `CKSU` (`TensorSummary`) and optional `CKVW` (`ViewUnit`) analytics across the entire training history**—enable `auto_prune_keep_steps` (disabled by default; never enabled in storage benchmarks):

```python
from chronosdb import SeriesStore

with SeriesStore.create(
    "/nvme/train.cdb",
    delta_batch_steps=16,          # Synchronized batch isolation (default 16)
    early_batch_reset=True,        # CKSU-guided regime-break reset (default True)
    auto_prune_keep_steps=32,      # Keep >= 32 most recent Full restorable steps
    auto_prune_keep_views=False,   # False = keep CKSU summaries (~KB); True = keep CKSU + CKVW views
) as store:
    ...
    print("Restorable Full steps:", store.step_ids)
    print("Full + historical AnalyticsOnly steps:", store.analytics_step_ids)
    all_summaries = store.read_summary()  # Queries full run history in milliseconds!
```

### Why Auto-Prune Is O(1) (`rebased_blocks == 0`)
Because every batch of `delta_batch_steps` opens with a **100% Keyframe barrier** and never references earlier batches, once at least `auto_prune_keep_steps` newer `Full` steps exist after a closed batch `b_old`, ChronosDB consolidates `b_old`'s `SEC_SUMMARY` (and `SEC_VIEW` when `auto_prune_keep_views=True`) into a tiny `AnalyticsOnly` segment, garbage-collects orphaned `TensorSchema` entries, atomically rotates `manifest.bin`, and `unlink`s the multi-GB `Full` `.seg` files with **zero tensor decompression or delta rebasing**.

> [!WARNING]
> **Choosing `delta_batch_steps` with `auto_prune_keep_steps`:** Auto-prune reclaims disk space at whole-batch granularity (`delta_batch_steps = B`), meaning up to `auto_prune_keep_steps + B - 1` `Full` steps may reside on disk before a batch closes and unlinks. Avoid setting `delta_batch_steps < 4` to force finer deletion granularity: values `< 4` trigger `ChronosConfigWarning` (`delta_batch_steps_too_small`), force `33%–100%` keyframes on every tensor, and multiply NVMe writes and `fsync` stalls. Use `delta_batch_steps = 8..32`.

> [!TIP]
> In distributed training (`DCP`, `FSDP2`, `Megatron-Core`), either pass `store_kwargs={"early_batch_reset": False, ...}` for strict rank lockstep, or leave `early_batch_reset=True`—`list_dcp_steps`, `ChronosFSDP2Checkpointer.steps()`, `list_megatron_steps`, and `resolve_step_id(..., "latest")` automatically compute the **intersection** of restorable `step_ids` across all rank stores (`include_analytics_only=True` lists historical analytics steps).

---

## 1.6 Post-Training Variable-Length Skip-Tree Optimization (`optimize_chains` & `ingest_offline_series`)

Online training uses fixed-bound `delta_batch_steps` packages for predictable RAM and zero-rebase pruning. Once training finishes—or when archiving already-exported `.safetensors` checkpoints—ChronosDB can reorganize delta topologies into **per-tensor variable-length dyadic Skip-Trees** (`PredMode::SubPrev` `j-1` + `PredMode::SubKeyframe` jumps `{j-2, j-4, j-8, j-16}`):

1. **O(1) `SEC_SUMMARY` Jump Pruning & Adaptive Stratified Sampling (`8 -> 16` stripes):** Prunes jumps across gradient/regime spikes, samples deterministic `splitmix64` chunks across tensor stripes (handling fused GQA `qkv_proj` / `gate_up_proj` layouts without bias), and calibrates separate `beta_KF` and `beta_Delta` factors against on-disk blocks.
2. **Exact 3D-Pareto Interval DP + Kneedle Selection:** Solves non-crossing ordered tree intervals (`W_max <= 64`, `D_max <= 16`) with a 3D Pareto frontier `(cost, MaxAllowedR, height)` enforcing hard per-step read amplification (`R_u <= max_read_amplification * K_u`) and depth caps with Bellman optimality, selecting the knee on the normalized convex hull (`preset="auto_knee" | "min_storage" | "fast_restore"`).
3. **Bounded-RAM Tensor-Major Bélády Materialization:** Holds only active ancestors (`rem_uses > 0`) of **one tensor at a time**, horizontally stripes giant tensors (`> 256 MiB` in `64 MiB` stripes), reuses raw on-disk blocks via 80-byte `BlockHeader` patching when parents match, and writes 100% step-contiguous segments through an LRU-bounded (`<= 32` FDs) bucket writer pool.

```python
from chronosdb import SeriesStore

# A) Optimize an existing SeriesStore in place (preserves AnalyticsOnly history, views & summaries)
with SeriesStore.open("/nvme/train.cdb") as store:
    opt_rep = store.optimize_chains(
        preset="auto_knee",            # "auto_knee" | "min_storage" | "fast_restore"
        max_epoch_steps=32,
        max_depth=16,
        max_read_amplification=3.0,
    )
    print(f"Optimized {opt_rep.optimized_steps} steps: {opt_rep.bytes_before} -> {opt_rep.bytes_after} B")

# B) Batch-ingest a directory of .safetensors files (or sharded HF checkpoint-* dirs) via Rust pread
offline_store, rep = SeriesStore.ingest_offline_series(
    "/nvme/archived_run.cdb",
    "/nvme/exported_safetensors_dir/",
    preset="auto_knee",
)
offline_store.close()
```

---

## 2. Streaming Checkpoint Averaging / EMA (`average_steps`)

Post-training cooldown recipes frequently average the last $N$ checkpoints (uniformly or with exponential moving average weights). Loading $N$ full checkpoints simultaneously in Python wastes RAM and risks double-rounding error in `bfloat16`.

`SeriesStore.average_steps(step_ids, out_path, *, weights=None, tensor_class="derived")` executes in **Rust with streaming O(1) RAM**:
- Walks the delta-forest plan chunk-by-chunk (`65,536` elements at a time).
- Accumulates weighted sums directly in **`float64`**.
- Applies strict IEEE-754 Round-to-Nearest-Even **directly from `f64` to `bf16` / `f16`** (`rne_f64_to_bf16` / `rne_f64_to_fp16`), avoiding intermediate `f32` double-rounding bias.
- Streams the averaged weights straight into a standard `.safetensors` file.

```python
from chronosdb import SeriesStore

with SeriesStore.open("/nvme/run.cdb") as store:
    # Uniform average over cooldown steps
    rep = store.average_steps(
        step_ids=[420, 440, 460, 480, 500, 520, 540, 560, 580, 600],
        out_path="/nvme/cooldown_avg.safetensors",
        tensor_class="derived",
    )
    print(f"Averaged {rep.n_tensors} tensors -> {rep.output_bytes / 1e9:.2f} GB")

    # Or weighted EMA (weights do not need to be pre-normalized)
    rep_ema = store.average_steps(
        step_ids=[560, 580, 600],
        weights=[0.2, 0.3, 0.5],
        out_path="/nvme/cooldown_ema.safetensors",
        tensor_class="derived",
    )
```

> [!TIP]
> In benchmark **B7** (averaging 10 `Qwen2.5-3B` cooldown checkpoints = `67.94 GB` logical), `ChronosDB_SkipTree_PostTraining` finished in **`39.61 s` (`1.715 GB/s`)** (`48.44 s` on unoptimized online `ChronosDB_Streaming`)—faster than `Mergekit_Linear_Lazy` (`43.72 s`), `Custom_SafeOpen_FP32` (`50.04 s`), and `PyTorch_Load_Mmap` (`53.50 s`), while achieving bit-exact `fp64` RNE accuracy.

For distributed multi-rank runs, use [`ChronosFSDP2Checkpointer.average_distributed_steps`](Integration-FSDP2) or [`average_steps_to_hf`](Integration-Hugging-Face) for sharded Hugging Face exports.

---

## 3. Safetensors Import & Export (`chronosdb.io_safetensors`)

`chronosdb.io_safetensors` reads and writes `.safetensors` raw bytes verbatim (preserving `BF16` and extended `F8_E4M3` / `F8_E5M2` dtypes without lossy casts):

```python
from chronosdb import SeriesStore
from chronosdb.io_safetensors import (
    export_step_to_safetensors,
    ingest_safetensors_dir,
    ingest_safetensors_file,
)

with SeriesStore.create("/tmp/from_st.cdb") as store:
    # Ingest a single .safetensors file or a directory of per-step .safetensors files
    ingest_safetensors_file(store, step_id=1, path="/models/model.safetensors")
    ingest_safetensors_dir(store, "/models/per_step_ckpts/")

    # Export weights (master/derived/buffer) back to a standalone .safetensors file
    export_step_to_safetensors(store, step_id=2, out_path="/tmp/exported_step2.safetensors")
```

### Zero-Copy File-Range Ingestion
Under the hood, `PySeriesStore.ingest_file_ranges(...)` and `ingest_multi_file_ranges(...)` allow Rust to read byte slices directly from `.safetensors` files on disk without copying tensor payloads through Python heap buffers—minimizing peak RSS during bulk checkpoint ingestion.

---

**Next:** [PyTorch & Safetensors Integration](Integration-PyTorch-and-Safetensors) · [PyTorch FSDP2](Integration-FSDP2) · [Hugging Face](Integration-Hugging-Face)
