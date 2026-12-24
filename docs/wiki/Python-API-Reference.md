# Python API Reference

This page summarizes the public Python API exported by `chronosdb` (`python/chronosdb/__init__.py`) and `chronosdb._core`.

---

## 1. `SeriesStore` (`chronosdb.SeriesStore`)

### Lifecycle & Inspection

| Method / Property | Signature & Defaults | Description |
| :--- | :--- | :--- |
| `SeriesStore.create` | `(path, schema=None, *, segment_steps=16, max_chain_depth=8, exact_zstd_level=3, fast_ingest=False, view=None, max_view_cache_bytes=512*1024*1024, max_exact_prev_cache_bytes="auto", segment_max_bytes=4*1024**3, direct_segment_threshold_bytes=256*1024*1024, min_delta_savings_pct=10, m_max_chain_depth=0, max_keyframe_span=8, async_staging_pool_bytes=0, async_staging_pressure_relief=True, async_staging_min_avail_bytes=2*1024**3, async_staging_min_avail_pct=15, delta_batch_steps=16, early_batch_reset=True, auto_prune_keep_steps=None, auto_prune_keep_views=False) -> SeriesStore` | Creates a new Wire v3 series directory (`manifest.bin`, `wal.log`) |
| `SeriesStore.open` | `(path, *, fast_ingest=None, max_view_cache_bytes=None, max_exact_prev_cache_bytes=None, segment_max_bytes=None, direct_segment_threshold_bytes=None, min_delta_savings_pct=None, m_max_chain_depth=None, max_keyframe_span=None, async_staging_pool_bytes=None, async_staging_pressure_relief=None, async_staging_min_avail_bytes=None, async_staging_min_avail_pct=None, early_batch_reset=None, auto_prune_keep_steps=None, disable_auto_prune=False, auto_prune_keep_views=None) -> SeriesStore` | Strictly opens an existing v3 series; fails on corrupt/truncated WAL tails |
| `SeriesStore.open_recover` | `(path, *, ...) -> tuple[SeriesStore, RecoveryReport]` | Opens an existing v3 series, repairing orphaned `.tmp`/`.optimize_tmp_*` files, `.prev` manifest fallback, truncated WAL tails, and live batch state |
| `SeriesStore.ingest_offline_series` | `(path, steps, *, preset="auto_knee", max_epoch_steps=32, max_depth=16, max_read_amplification=3.0, stripe_threshold_bytes=256*1024**2, stripe_chunk_bytes=64*1024**2, max_open_bucket_fds=32, class_resolver=None, pattern="*.safetensors", ...) -> tuple[SeriesStore, OptimizeReport]` | Batch-ingests an offline `.safetensors` directory, sharded HF checkpoint subdirs, or `(step_id, source[, small_records])` sequence using Skip-Tree DP |
| `path`, `closed`, `close()`, `__enter__`/`__exit__` | Properties & context manager | Resource management (`close()` waits for async work and releases handles) |
| `step_ids`, `analytics_step_ids`, `segment_ids`, `wal_step_ids` | `list[int]` properties | Restorable `Full` step IDs, all `AnalyticsOnly` + `Full` step IDs, flushed segment IDs, and un-flushed WAL step IDs |
| `batch_policy()`, `configure_batch_policy(...)` | `() -> dict[str, Any]`, `(*, early_batch_reset=None, auto_prune_keep_steps=None, disable_auto_prune=False, auto_prune_keep_views=None) -> None` | Inspects or dynamically updates online batch reset and O(1) auto-prune retention policies |
| `schema`, `view_config` | `list[TensorSpec]`, `ViewConfig` | Registered tensor schemas and active `ViewConfig` |

> [!WARNING]
> **Avoid `delta_batch_steps < 4`:** Setting `delta_batch_steps` below `4` emits `ChronosConfigWarning` (`code = "delta_batch_steps_too_small"`) because every batch boundary flushes `wal.log` to a new `.seg` file (`fsync`) and enforces a `1/B` (`33%–100%`) keyframe floor across all tensors and views—significantly degrading compression ratio and checkpoint throughput. Keep `delta_batch_steps >= 8` (`16` default) in production training.

### Ingestion & Async Control

| Method | Signature | Description |
| :--- | :--- | :--- |
| `ingest_step` | `(step_id, tensors, small_records=None) -> int` | Synchronously ingests one step in bounded `<= 96 MiB` batches; returns raw bytes ingested. Callers must not mutate inputs until return |
| `ingest_step_async` | `(step_id, tensors, small_records=None) -> None` | Captures consistent snapshot before returning (`max_inflight=1`), then encodes & persists off-GIL |
| `wait_async` | `() -> None` | Blocks until any in-flight `ingest_step_async` completes |
| `flush` | `() -> dict[str, Any] \| None` | Flushes buffered WAL steps into an immutable `sNNNNNN.seg` segment |
| `async_staging_pool_stats` | `() -> dict[str, int]` | Returns staging pool capacity, usage, hits, misses, recycled, and shed counts |

### Reads & Queries

| Method | Signature | Returns |
| :--- | :--- | :--- |
| `read_step` | `(step_id) -> StepData` | Full checkpoint tensors + `small_records` |
| `read_weights` | `(step_ids, *, tensor_class=None) -> dict[int, dict[str, TensorOutput]]` | Dict keyed by `name` (if `tensor_class` set or unique) or `"class:name"` (if `None` with duplicate names across classes) |
| `read_weights_items` | `(step_ids, *, tensor_class=None) -> dict[int, list[TensorOutput]]` | List-form variant preserving duplicate names across classes |
| `read_tensors` | `(step_id, keys: Sequence[tuple[str, str]]) -> list[TensorOutput]` | Selectively decodes `(name, tensor_class)` entries sharing `Master` blocks |
| `read_tensor_trajectory` | `(tensor_name, step_ids=None, *, tensor_class="master") -> dict[int, TensorOutput]` | Longitudinal exact series for one tensor across steps |
| `read_tensor_slice` | `(step_id, tensor_name, elem_start, elem_end, *, tensor_class="master") -> TensorOutput` | Chunk-selective 1D element slice `[elem_start, elem_end)` |
| `read_tensor_nd_slice` | `(step_id, tensor_name, offsets, lengths, *, tensor_class="master") -> TensorOutput` | Chunk-selective N-D sub-box `[offsets[d] .. offsets[d] + lengths[d])` |
| `read_small_records` | `(step_id) -> dict[str, bytes]` | Reads `CKSM` metadata blobs without decoding tensors |
| `list_step_tensors` | `(step_id) -> list[TensorSpec]` | Lists tensor schemas present at `step_id` without decoding payloads |
| `read_summary` | `(step_ids=None, *, tensors=None) -> dict[int, dict[str, TensorSummary]]` | O(1) precomputed exact `f64` statistics & `v_hist` histograms |
| `read_view` | `(step_ids=None, *, tensors=None) -> dict[int, dict[str, np.ndarray]]` | Reconstructs controlled-lossy `f32` weight views (`CKVW`) |

### Maintenance, Verification & Telemetry

| Method | Signature | Description |
| :--- | :--- | :--- |
| `prune_steps` | `(keep_step_ids) -> PruneReport` | Retains `keep_step_ids`, rebases broken delta chains to keyframes, reclaims disk space |
| `optimize_chains` | `(*, preset="auto_knee", max_epoch_steps=32, max_depth=16, max_read_amplification=3.0, stripe_threshold_bytes=256*1024**2, stripe_chunk_bytes=64*1024**2, max_open_bucket_fds=32) -> OptimizeReport` | Post-training variable-length Skip-Tree DP reorganization (leaves `AnalyticsOnly` segments intact, reuses matching raw blocks) |
| `average_steps` | `(step_ids, out_path, *, weights=None, tensor_class="derived") -> AverageReport` | Streaming `f64` RNE weighted average exported directly to `.safetensors` |
| `verify` | `() -> VerifyReport` | Audits all `CRC32C` and `xxh3_64` hashes across WAL and segments |
| `storage_breakdown` | `() -> dict[str, Any]` | Byte breakdown by segment section and WAL |
| `inspect_blocks` | `() -> list[dict[str, Any]]` | Per-block `pred_mode`, `chain_depth`, codec, and byte metrics |
| `inspect_views` | `() -> list[dict[str, Any]]` | Per-view unit metadata and block modes |
| `diagnostics` | `() -> list[dict[str, Any]]` | Active configuration/resource diagnostic entries |
| `metrics` | `() -> StoreMetrics` | Lock-free `AtomicU64` operational counters |

---

## 2. Core Data Types (`chronosdb.types`)

- **`TensorSpec(name, tensor_class="master", dtype="f32", shape=())`:** Schema descriptor (`.as_tuple()`).
- **`TensorInput(name, data, tensor_class="master", dtype=None, shape=None)`:** Validated ingestion payload supporting little-endian C-contiguous NumPy arrays, raw byte buffers (`bytes`, `bytearray`, `memoryview`), `_SealedPinnedBuffer`, and PyTorch tensors (via `adapters`).
- **`TensorOutput(name, tensor_class, dtype, shape, array)`:** Decoded read payload with `.raw_bytes() -> bytes` and `.to_torch()`.
- **`StepData(step_id, tensors, small_records)`:** Helpers `.get(name, tensor_class="master")`, `.by_class(tensor_class)`, `.as_dict(tensor_class=None)`.
- **`ViewConfig(enabled=True, block_elems=65536, view_keyframe=16, zstd_level=1, tau_f32=1e-3, tau_bf16=5e-3, tau_f16=1e-3, dtypes=("f32",), tau=None)`:** Controls `CKVW` generation (`.dtype_mask()`).
- **`TensorSummary`:** Fields `step_id`, `tensor_name`, `tensor_id`, `w_norm`, `m_norm`, `m_absmax`, `v_min`, `v_max`, `v_hist`, `v_zeros`, `upd_norm`, `upd_ref_step`, `upd_ratio`, `nonfinite`, `has_neg_v`, `has_m`, `has_v`, `has_upd_ref`; methods `.quantile(p)`, `.p1`, `.p50`, `.p99`.
- **Reports:**
  - `VerifyReport`: `n_segments`, `n_wal_steps`, `n_steps`, `verified_summaries`, `verified_views`, `verified_blocks`, `verified_smalls`, `.verified_records` (property).
  - `RecoveryReport`: `used_prev_manifest`, `recovered_wal_steps`, `deduplicated_wal_steps`, `truncated_wal_tail_bytes`, `cleaned_temp_files`.
  - `PruneReport`: `kept_steps`, `removed_steps`, `rebased_blocks`, `rebased_views`, `rewritten_segments`, `removed_segments`, `bytes_rewritten`, `bytes_reclaimed`.
  - `OptimizeReport`: `optimized_steps`, `preserved_analytics_steps`, `optimized_tensors`, `reused_raw_blocks`, `patched_header_blocks`, `reencoded_blocks`, `striped_tensors`, `peak_open_bucket_fds`, `selected_max_depth`, `bytes_before`, `bytes_after`.
  - `AverageReport`: `n_steps`, `n_tensors`, `output_bytes`.
  - `StoreMetrics`: `steps_ingested`, `raw_bytes_ingested`, `disk_bytes_written`, `ingest_time_ns`, `async_wait_time_ns`, `flushes`, `flush_time_ns`, `blocks_keyframe`, `blocks_sub_prev`, `blocks_sub_keyframe`, `blocks_derived_rne`, `exact_cache_hits`, `exact_cache_misses`, `exact_cache_evictions`, `exact_cache_used_bytes`, `view_cache_used_bytes`, `steps_read`, `blocks_decoded`, `slices_read`.

---

## 3. Low-Level Codecs & System Memory (`chronosdb._core`)

- `zstd_compress(data, level=3) -> bytes` / `zstd_decompress(data, max_raw_bytes=512 MiB) -> bytes`
- `zipnn_compress_tensor(data, dtype, level=22) -> bytes` / `zipnn_decompress_tensor(data, dtype) -> bytes`
- `available_host_ram_bytes() -> int | None`, `available_ram_per_rank_bytes() -> int | None`, `local_world_size() -> int`

---

## 4. Exceptions & Warnings

All ChronosDB exceptions inherit from `chronosdb.ChronosError(Exception)`:

| Python Exception | Rust `ChronosError` Variants Mapped | Trigger Condition |
| :--- | :--- | :--- |
| `ChronosCorruptionError` | `CrcMismatch`, `HashMismatch`, `CorruptBlock`, `TruncatedInput` | CRC32C failure, `xxh3_64` mismatch, bounds violation, or truncated input |
| `ChronosFormatError` | `InvalidMagic`, `UnsupportedVersion`, `InvalidEnum`, `CodecError` | Bad magic bytes, non-v3 (`version != 3`) wire version, unknown enum byte, `zstd`/`Huff0` error |
| `ChronosStateError` | `InvalidState`, `SchemaMismatch` | Closed store, missing or `AnalyticsOnly`-pruned step, invalid arguments, schema conflict |
| `ChronosIoError` | `Io` | Underlying OS filesystem error |
| `ChronosConfigWarning` (`UserWarning`) | `ConfigWarning` | Cache/view misconfiguration, `delta_batch_steps_too_small` (`< 4`), or OOM risk warnings |

---

**Next:** [Binary Format Specification](Binary-Format-Specification) · [Troubleshooting & FAQ](Troubleshooting-and-FAQ)
