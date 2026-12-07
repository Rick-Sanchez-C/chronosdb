# Lifecycle: Pruning, Checkpoint Averaging & Safetensors I/O

ChronosDB manages the entire checkpoint lifecycle—from **reclaiming disk space safely**, to **streaming checkpoint averaging (EMA)**, to **lossless `.safetensors` import/export**.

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
> In benchmark **B6-GC**, pruning `24` of `31` steps (`906.86 GB` total) reclaimed **`687.76 GB`** while rebasing `3,133` delta blocks (`187.49 GB` rewritten in `256.5 s`), passing full bit-exact verification on all `7` kept checkpoints. Schedule `prune_steps` between training stages or offline rather than inside latency-critical training steps.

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
> In benchmark **B7** (averaging 10 `Qwen2.5-3B` cooldown checkpoints = `67.94 GB` logical), `ChronosDB_Streaming` finished in **`40.45 s` (`1.679 GB/s`)**—faster than `Mergekit_Linear_Lazy` (`45.07 s`), `Custom_SafeOpen_FP32` (`51.73 s`), and `PyTorch_Load_Mmap` (`54.94 s`), while achieving bit-exact `fp64` RNE accuracy.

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
    # Ingest a single .safetensors file or an entire sharded directory
    ingest_safetensors_file(store, step_id=1, path="/models/model.safetensors")
    ingest_safetensors_dir(store, step_id=2, directory="/models/sharded_ckpt/")

    # Export weights (master/derived/buffer) back to a standalone .safetensors file
    export_step_to_safetensors(store, step_id=2, out_path="/tmp/exported_step2.safetensors")
```

### Zero-Copy File-Range Ingestion
Under the hood, `PySeriesStore.ingest_file_ranges(...)` and `ingest_multi_file_ranges(...)` allow Rust to read byte slices directly from `.safetensors` files on disk without copying tensor payloads through Python heap buffers—minimizing peak RSS during bulk checkpoint ingestion.

---

**Next:** [PyTorch & Safetensors Integration](Integration-PyTorch-and-Safetensors) · [PyTorch FSDP2](Integration-FSDP2) · [Hugging Face](Integration-Hugging-Face)
