# Async Checkpointing & Performance Tuning

ChronosDB minimizes GPU training stalls by decoupling **consistent snapshot capture** from **parallel Rust encoding, compression, and durable disk flushing**.

---

## 1. Two-Phase Async Ingestion (`ingest_step_async`)

`SeriesStore.ingest_step_async(...)` implements a two-phase pipeline (`max_inflight = 1`):

```mermaid
sequenceDiagram
    participant GPU as "GPU Training Loop"
    participant PY as "Python / PyTorch Adapters"
    participant STG as "Staging / PinnedBufferPool"
    participant BG as "Rust Background Worker (GIL Free)"
    participant NVME as "NVMe (wal.log / sNNNNNN.seg)"

    GPU->>PY: End training step
    PY->>STG: Non-blocking D2H copy / capture immutable snapshot
    STG-->>GPU: Return immediately -> resume next training step
    STG->>BG: Release Python GIL & hand off owned buffers
    BG->>BG: Delta predict + DERIVED_RNE + BytePlanes + Zstd (rayon)
    BG->>NVME: Append wal.log (CKCM) or stream sNNNNNN.seg.tmp + fsync
    GPU->>PY: Next checkpoint arrives -> wait_async() if prior still in flight
```

### Key Behavioral Guarantees
- **Safe immediate mutation:** `ingest_step_async(...)` captures a consistent snapshot of all mutable input buffers (`numpy.ndarray`, `torch.Tensor`, `bytearray`) before returning, while retaining immutable `bytes` zero-copy. You can resume forward/backward optimizer steps immediately.
- **No duplicate RAM spikes:** Concurrent calls serialize before snapshot allocation (`max_inflight = 1`), and `wait_async()` blocks only until the active background encode+write completes.
- **Sync `ingest_step(...)` contrast:** Synchronous `ingest_step()` processes inputs in bounded `<= 96 MiB` batches (`INGEST_BATCH_TARGET_BYTES`), avoiding full-step staging RAM—but callers **must not mutate** input buffers until `ingest_step()` returns.

---

## 2. `PinnedBufferPool` and `zero_copy_pinned`

When checkpointing GPU tensors via `chronosdb.adapters.ingest_torch_checkpoint_async(...)`:
- **`non_blocking=True` + `PinnedBufferPool`:** Stages GPU tensors into reusable page-locked host memory using batched non-blocking D2H copies and one `torch.cuda.synchronize()` before handing off to Rust.
- **`zero_copy_pinned=True`:** Wraps each pinned staging buffer in `_SealedPinnedBuffer`, transferring ownership directly to the Rust worker without an intermediate CPU `memcpy`, then returning the buffer to the pool once encoding finishes.

```python
from chronosdb import SeriesStore
from chronosdb.adapters import PinnedBufferPool, ingest_torch_checkpoint_async

pool = PinnedBufferPool(max_bytes=2 * 1024 * 1024 * 1024)  # 2 GiB reusable pinned pool
store = SeriesStore.create("/nvme/ckpt.cdb", fast_ingest=True)

for step in range(1, 1000):
    # ... train step ...
    if step % 50 == 0:
        ingest_torch_checkpoint_async(
            store,
            step_id=step,
            tensors=model_and_opt_dict,
            non_blocking=True,
            pinned_pool=pool,
            zero_copy_pinned=True,
        )

store.wait_async()
store.close()
```

---

## 3. Staging Pool & Memory Pressure Relief

For sustained CPU-side async pipelines, `SeriesStore.create(...)` / `open(...)` exposes an opt-in Rust staging pool (using `mmap` hugepage-aligned blocks on Linux for allocations `>= 2 MiB`):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `async_staging_pool_bytes` | `0` (disabled) | Max byte capacity of recycled staging buffers (`0` allocates per-step and frees immediately) |
| `async_staging_pressure_relief` | `True` | Automatically sheds idle recycled staging buffers when host/cgroup available RAM drops below safety thresholds |
| `async_staging_min_avail_bytes` | `2 GiB` (`2_147_483_648`) | Per-rank available RAM floor before shedding |
| `async_staging_min_avail_pct` | `15` | Per-rank available RAM percentage floor before shedding |

Inspect pool hits, misses, and sheds at runtime with `store.async_staging_pool_stats()`.

---

## 4. Rank-Aware Auto Cache Sizing (`max_exact_prev_cache_bytes="auto"`)

Temporal delta encoding (`SUB_PREV`) is fastest when the previous step's tensors remain hot in `exact_prev_cache`.
- When `max_exact_prev_cache_bytes="auto"` (the default), `chronosdb-core` probes available host/cgroup RAM (`available_host_ram_bytes()`), divides by `LOCAL_WORLD_SIZE` (`local_world_size()`, minimum `1`), and sets the budget to **`5%` of per-rank available RAM**:
  - Capped at **`2 GiB`** on standard hosts (`<= 64 GiB` per-rank available RAM).
  - Capped at **`16 GiB`** on high-RAM nodes (`> 64 GiB` per-rank available RAM).
  - Falls back to **`512 MiB`** if host RAM cannot be probed.
- In distributed multi-GPU jobs, ensure `LOCAL_WORLD_SIZE` is set (automatically handled by `torchrun` and by `chronosdb.integrations._distributed.ensure_local_world_size_env`).

---

## 5. Performance Tuning Knobs

| Parameter | Default | Effect & When to Tune |
| :--- | :--- | :--- |
| `fast_ingest` | `False` | Skips `PredMode::None` dual-encoding checks on `Master` and `V` once `chain_depth >= 1`. Recommended for live GPU training (`B3`). |
| `exact_zstd_level` | `3` | Zstd level for `CKBK` planes. Lower (`1`–`2`) for maximum ingest speed; raise (`5`–`6`) for archival compression. |
| `max_chain_depth` | `8` (max `16`) | Maximum delta hops before forcing a keyframe. Lower (`3`–`4`) for faster cold random-step restores (`B1`); keep `8` for best compression (`B4`). |
| `m_max_chain_depth` | `0` | Delta chain depth for 1st-moment `m` tensors (`0` keeps `m` as keyframes since Adam `m` changes direction rapidly). |
| `max_keyframe_span` | `8` | Step interval before refreshing an on-disk `SUB_KEYFRAME` anchor. |
| `min_delta_savings_pct` | `10` | Minimum percentage savings required to choose `SUB_PREV`/`SUB_KEYFRAME` over `NONE`. |
| `segment_steps` | `16` | Number of WAL steps accumulated before auto-flushing into `sNNNNNN.seg`. |
| `delta_batch_steps` | `16` | Synchronized delta-batch package length (`100%` Keyframe barrier at step `0` of each batch; bounds recovery and enables O(1) `auto_prune_keep_steps`). |
| `early_batch_reset` | `True` | Uses in-RAM `CKSU` summaries to open a fresh batch early on `nonfinite` or `>= 4×` `upd_ratio` / `v_hist` regime breaks (`False` enforces strict multi-rank lockstep). |
| `auto_prune_keep_steps` | `None` | Optional O(1) online retention window (`None` = disabled). Consolidates closed older batches into `AnalyticsOnly` segments with zero delta rebasing. |
| `auto_prune_keep_views` | `False` | When `auto_prune_keep_steps` is set, `False` retains only `CKSU` summaries (`~KB`), whereas `True` retains both `CKSU` summaries and `CKVW` views. |
| `segment_max_bytes` | `4 GiB` | Max WAL byte threshold before auto-flush. |
| `direct_segment_threshold_bytes` | `256 MiB` | Steps larger than this stream straight to `sNNNNNN.seg.tmp` in single-pass `C3` section order, avoiding double writes through `wal.log`. |
| `max_view_cache_bytes` | `512 MiB` | LRU budget for quantized `ViewUnit` (`CKVW`) reference frames (or pass `view=ViewConfig(enabled=False)` if views are unused). |

> [!WARNING]
> **Never set `delta_batch_steps < 4` in performance-sensitive training.** Values `< 4` emit `ChronosConfigWarning` (`delta_batch_steps_too_small`) because every batch boundary flushes `wal.log` to a new `.seg` file (`fsync`) and forces **100% of tensors and views to emit Keyframes** (`33%–100%` keyframe rate), multiplying NVMe write volume and degrading training throughput. Recommended range: `8`–`32` (default `16`).

---

## 5.5 Read-Path Syscall (`pread64`) & Rayon `futex` Optimizations

ChronosDB's Rust read engine minimizes kernel crossings and thread-pool synchronization on multi-core hosts:
- **Single-`pread64` Header Probes (`64 KiB`):** `SegmentReader::open` fetches `SegmentFooter` + compressed `SegmentIndexTable` in 1 tail `pread64`, and `ParsedDiskBlock::open_any` fetches `BlockHeader` + `[ChunkDir + ChunkHashes + PlaneDescs]` (up to ~500 chunks) in 1 initial `pread64`.
- **Contiguous Per-Node Batch `pread64` Outside Rayon Workers:** Trajectory reads (`read_tensor_trajectory`), full-step restores, and streaming checkpoint averaging (`average_steps`) coalesce contiguous chunk spans per delta-forest node into a single `pread64` (`prefetch_batch_spans`, issuing concurrent I/O at `QD = nodes.len()` for multi-MB chains) *before* entering Rayon parallel chunk decode—eliminating per-chunk `pread64` storms (~30× fewer `pread64` syscalls) and adaptive `128 MiB`-capped chunk batches cut Rayon `futex` wake/sleep barriers by an order of magnitude.

---

## 6. Runtime Observability & Diagnostics

ChronosDB provides zero-lock atomic counters and structural inspectors on every `SeriesStore`:

```python
metrics = store.metrics()          # StoreMetrics: steps_ingested, disk_bytes_written, ingest_time_ns,
                                   #   blocks_keyframe, blocks_sub_prev, blocks_derived_rne, exact_cache_hits, ...
breakdown = store.storage_breakdown()  # Bytes by section (weights, optimizer, summary, view, small)
warnings = store.diagnostics()     # Configuration warnings (e.g., cache_undersized_for_model, cache_oom_risk)
blocks = store.inspect_blocks()    # Per-block pred_mode, chain_depth, codec, and byte sizes
views = store.inspect_views()      # Per-view block modes, q, and sizes
```

> [!TIP]
> Check `store.diagnostics()` after ingesting your first real checkpoint. ChronosDB surfaces actionable `ChronosConfigWarning` diagnostics if your `exact_prev_cache` is undersized for your model or risks host OOM across ranks.

---

**Next:** [Forensics, Summaries & Views](Forensics-Summaries-and-Weight-Views) · [Lifecycle: Pruning & Averaging](Lifecycle-Pruning-and-Checkpoint-Averaging)
