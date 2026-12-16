# Troubleshooting & FAQ

---

## 1. Troubleshooting Common Issues

### `ChronosConfigWarning` or High Host RAM Usage in Multi-GPU Jobs
**Symptom:** Warnings such as `cache_undersized_for_model`, `cache_oom_risk`, `staging_pool_oom_risk`, or `view_cache_undersized` in `store.diagnostics()` or Python warnings.

**Cause & Fix:**
- ChronosDB divides available host/cgroup RAM by `LOCAL_WORLD_SIZE` when `max_exact_prev_cache_bytes="auto"`. If `LOCAL_WORLD_SIZE` is unset in a custom multi-process launcher, each rank assumes it owns 100% of host RAM.
- Set `LOCAL_WORLD_SIZE` explicitly (or let `torchrun` / `chronosdb.integrations._distributed.ensure_local_world_size_env` set it).
- If `ViewUnit` (`CKVW`) views are not needed, pass `view=ViewConfig(enabled=False)` to eliminate `View` encoding CPU/RAM and silence `view_enabled_for_low_precision` / `view_cache_undersized`.
- Keep `async_staging_pressure_relief=True` (default) when using `async_staging_pool_bytes > 0` so idle staging buffers are shed automatically if available RAM drops below `2 GiB` or `15%`.

> [!WARNING]
> **`delta_batch_steps_too_small` (`delta_batch_steps < 4`):** If you see `[delta_batch_steps_too_small]` in warnings or `store.diagnostics()`, increase `delta_batch_steps` to at least `8`–`32` (default `16`). Values `< 4` force a `1/B` (`33%–100%`) keyframe floor across all tensors and views and flush `wal.log` to a new `.seg` file at every batch boundary, causing severe NVMe write amplification and `fsync` stalls.

---

### Recovering After `SIGKILL`, Node Preemption, or OOM Kill
**Symptom:** `SeriesStore.open(...)` raises `ChronosCorruptionError` due to a truncated `wal.log` tail or orphaned `.tmp` files after a crash.

**Fix:** Always open production stores with `SeriesStore.open_recover(...)` (or pass `open_recover=True` to `ChronosStorageReader`, `load_dcp`, `ChronosFSDP2Checkpointer.load`, or `ChronosLoadShardedStrategy`):

```python
from chronosdb import SeriesStore

store, recovery = SeriesStore.open_recover("/nvme/run.cdb")
print(recovery)
```

`open_recover` cleans temporary `.tmp` files, truncates any incomplete trailing WAL bytes, deduplicates steps already flushed to segments, and falls back to `manifest.bin.prev` if needed.

---

### Diagnosing `ChronosCorruptionError`, `ChronosFormatError`, or `ChronosStateError`

| Exception | Likely Cause | Action |
| :--- | :--- | :--- |
| `ChronosCorruptionError` | Disk bit-rot, manual file truncation, or partial unrecovered write | Try `SeriesStore.open_recover(...)`; run `verify_series(path)` to isolate the damaged segment/step |
| `ChronosFormatError` | Opening a non-ChronosDB file, legacy v1/v2 artifact (`version != 3`), or corrupted codec stream | Verify path points to a Wire v3 `SeriesStore` directory (`manifest.bin` starts with `CKMF`, `version = 3`) |
| `ChronosStateError` | Operating on a closed store, reading exact weights from an `AnalyticsOnly` auto-pruned step, duplicate `step_id`, or shape/dtype mismatch | Inspect `store.step_ids` (restorable `Full` steps) vs `store.analytics_step_ids` (`AnalyticsOnly` + `Full`) and `store.schema` |

---

### Cold Weight Reads Are Slower Than Expected on Single NVMe (`B1-GPU`)
**Symptom:** Loading `derived` (`bfloat16`) weights directly from a cold full-training `SeriesStore` takes longer than loading standalone `.safetensors`.

**Why:** Inside a full training store, `derived` weights reconstruct from `Master FP32` delta chains (`DERIVED_RNE`). On a single NVMe drive with deep delta chains, cold reads walk those chains (`1.61×–3.57×` read amp in **B1-GPU**).

**Fix:**
1. For **inference serving**, export deployment weights once with `export_step_to_safetensors`, `consolidate_to_safetensors`, or `export_hf_checkpoint`.
2. For **faster cold training restarts**, reduce `max_chain_depth` and `max_keyframe_span` (e.g., `4` instead of `8`) at `SeriesStore.create(...)`.

---

### Multi-Process Concurrency Rules
- **Writers:** A single `SeriesStore` directory supports **one writer process** at a time. For distributed training (DDP, FSDP2, Megatron-Core), use per-rank stores (`ranks/rank_<R>/`)—handled automatically by `chronosdb.integrations.{dcp,fsdp2,megatron}`.
- **Readers:** Multiple worker processes can concurrently open the same committed `SeriesStore` read-only (`B2` tests 16 and 32 concurrent workers slicing the same store).

---

## 2. Frequently Asked Questions (FAQ)

### How does ChronosDB achieve smaller sizes and faster speeds than ZipNN and Zarr v3?
ZipNN and Zarr compress each checkpoint independently. ChronosDB combines **`ROTL1_BYTEPLANES`** (exponent-aligned byte planes) + **4-stream SIMD/BMI2 `PlaneCodec::Huffman` (`Huff0`, inspired by ZipNN `arXiv:2411.05239`)** on skewed exponent/delta planes with **cross-step temporal deltas** (`SUB_PREV` / `SUB_KEYFRAME`), **`DERIVED_RNE`** (`fp32 -> bf16/fp16` deduplication with sparse exceptions), **`ConstByte` / `RleZero`** zero-payload plane codecs, and post-training **variable-length Skip-Tree DP (`optimize_chains`)**.

### Does ChronosDB change floating-point values (e.g., `-0.0`, subnormals, or `NaN` payloads)?
**No.** Exact reads (`read_step`, `read_weights`, `read_tensors`, `read_tensor_slice`, `read_tensor_nd_slice`, `read_tensor_trajectory`) are **100% bit-exact (`memcmp == 0` / `SHA-256`)** across all 13 dtypes, including `torch.bfloat16`, subnormals, `-0.0`, infinities, and custom `NaN` bit payloads. Only explicit `read_view()` (`CKVW`) returns controlled-lossy `f32` approximations.

### What happens if my model weights or optimizer tensors are on CUDA?
`SeriesStore` itself accepts CPU NumPy arrays / byte buffers. Use `chronosdb.adapters.ingest_torch_checkpoint_async(..., non_blocking=True, pinned_pool=pool, zero_copy_pinned=True)`—or the distributed wrappers (`ChronosStorageWriter`, `ChronosFSDP2Checkpointer`, `ChronosSaveShardedStrategy`, `ChronosTrainerCallback`)—to stage CUDA tensors over DMA into pinned host memory and release the GPU immediately.

### Can I disable controlled-lossy weight views (`CKVW`)?
Yes. Pass `view=ViewConfig(enabled=False)` to `SeriesStore.create(...)`. Your series will still compute exact `CKSU` summaries (`TensorSummary`) and lossless `CKBK` blocks.

### Is ChronosDB compatible with `torch.bfloat16` even though NumPy lacks `bfloat16`?
Yes. `chronosdb.adapters` and `io_safetensors` pass `torch.bfloat16` tensors through zero-copy `uint16` views tagged with ChronosDB's native `"bf16"` dtype, preserving all 16 bits identically.

---

**Next:** [Home](Home) · [When to Use ChronosDB](When-to-Use-ChronosDB) · [Python API Reference](Python-API-Reference)
