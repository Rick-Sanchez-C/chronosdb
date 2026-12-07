# Storage Engine and Durability

ChronosDB combines an **append-only write-ahead log (`wal.log`)**, **immutable 5-section segment files (`sNNNNNN.seg`)**, and an **atomic manifest (`manifest.bin`)** to provide fast incremental checkpoints, crash safety across `SIGKILL`, and full bit-rot detection.

---

## 1. Write Lifecycle: WAL vs. Direct-to-Segment Streaming

Depending on checkpoint size and step cadence, ChronosDB writes steps via two complementary paths:

```mermaid
flowchart TD
    ING["Step Payload (CKBK + CKSM + CKSU + CKVW)"] --> CHK{"step_bytes >= direct_segment_threshold_bytes (256 MiB)?"}
    CHK -->|"No (< 256 MiB)"| WAL["Append records + CKCM commit to wal.log"]
    WAL --> ROLL{"WAL steps >= segment_steps (16) OR WAL bytes >= segment_max_bytes (4 GiB)?"}
    ROLL -->|"No"| DONE["Step committed & readable"]
    ROLL -->|"Yes"| FLUSH["Flush WAL into sNNNNNN.seg (CKSG) + update manifest.bin + reset wal.log"]
    CHK -->|"Yes (>= 256 MiB)"| DIRECT["Stream directly into sNNNNNN.seg.tmp via 2 MiB BufWriter"]
    DIRECT --> ATOMIC["Write SegmentIndexTable + CKSG Footer -> fsync -> rename to sNNNNNN.seg -> update manifest.bin"]
```

### Key Defaults (`SeriesConfig`)
- `segment_steps`: `16` steps per segment before automatic WAL flush.
- `segment_max_bytes`: `4 GiB` (`4 * 1024 * 1024 * 1024`) WAL size threshold before automatic flush.
- `direct_segment_threshold_bytes`: `256 MiB` (`256 * 1024 * 1024`). Large checkpoints (such as multi-gigabyte LLM states) stream straight into `sNNNNNN.seg.tmp` rather than writing twice (first to WAL, then copying during flush).

You can also flush buffered WAL steps manually at any time with `store.flush()`.

---

## 2. Unified 5-Section Segment Layout (`sNNNNNN.seg`)

Each segment file (`s000000.seg`, `s000001.seg`, ...) groups records by access pattern into five contiguous sections, followed by a `zstd`-compressed `SegmentIndexTable` and a fixed 64-byte `CKSG` EOF footer:

| Section Index | Constant | Contents | Why It Is Separated |
| :---: | :--- | :--- | :--- |
| `0` | `SEC_SUMMARY` | `CKSU` (`TensorSummary`) records | Enables O(1) forensic reads (`56.1 ms` in B5) without touching weight/optimizer blocks |
| `1` | `SEC_VIEW` | `CKVW` (`ViewUnit`) records | Keeps controlled-lossy weight previews contiguous |
| `2` | `SEC_WEIGHTS` | `CKBK` blocks for `master`, `derived`, `buffer` | Allows `read_weights()` to skip optimizer states |
| `3` | `SEC_OPTIMIZER` | `CKBK` blocks for `m` and `v` | Isolates bulky AdamW momentum/variance tensors |
| `4` | `SEC_SMALL` | `CKSM` (`SmallRecord`) blobs | Enables `read_small_records()` in O(1) without decoding tensors |

The `SegmentIndexTable` stores fixed-width entries (`SegSummaryEntry`, `SegViewEntry`, `SegBlockEntry`, `SegSmallEntry`) mapping `(step_id, tensor_id, tensor_class)` directly to `(file_offset, byte_len)` for lock-free positional reads (`pread` on Unix).

---

## 3. Atomic Manifest & Schema Evolution (`manifest.bin`)

`manifest.bin` (`CKMF` v2) records:
- `series_epoch` (incremented on mutations such as segment flushes or pruning)
- Store configuration (`segment_steps`, `max_chain_depth`, `exact_zstd_level`, `ViewConfig`)
- Registered `TensorSchema` table (`tensor_id`, `tensor_class`, `dtype`, `shape`, `name`)
- Committed `SegmentMeta` list (`segment_id`, `first_step`, `last_step`, `step_count`, `n_records`, `file_len`)

Every manifest update writes to a temporary file, calls `sync_all()`, rotates the prior manifest to `manifest.bin.prev`, renames the new file to `manifest.bin`, and calls `sync_dir()`.

---

## 4. Two-Layer Integrity: `CRC32C` + `xxh3_64`

ChronosDB protects every layer against silent bit-rot and partial writes:
1. **`CRC32C` (Hardware-accelerated):** Protects headers, chunk directories, compressed payloads, `SmallRecord`s, `CKSU` summaries, `CKVW` views, `CKCM` WAL commits, `SegmentIndexTable`, `CKSG` footers, and `manifest.bin`.
2. **`xxh3_64` Value Hash:** Computed over the raw little-endian bytes of every tensor before compression and re-verified after decompression/delta reconstruction—catching any logic, memory, or silent corruption bug end-to-end.

Run a full offline verification scan at any time:

```python
from chronosdb.verify import verify_series

report = verify_series("/path/to/store.cdb")
print(report)
# VerifyReport(n_segments=..., n_wal_steps=..., n_steps=..., verified_summaries=..., verified_views=..., verified_blocks=..., verified_smalls=...)
```

---

## 5. Crash Recovery (`SeriesStore.open_recover`)

If a training job is killed mid-checkpoint (`SIGKILL`, node preemption, or power loss):

```python
from chronosdb import SeriesStore

store, report = SeriesStore.open_recover("/path/to/store.cdb")
print(report)
# RecoveryReport(
#     used_prev_manifest=False,
#     recovered_wal_steps=2,
#     deduplicated_wal_steps=0,
#     truncated_wal_tail_bytes=4096,
#     cleaned_temp_files=1,
# )
```

`open_recover` performs four deterministic repairs automatically:
1. **Manifest fallback:** Falls back to `manifest.bin.prev` if the primary `manifest.bin` is missing or fails CRC validation (`used_prev_manifest`).
2. **Orphan temp cleanup:** Deletes stale `*.tmp` files (e.g., an incomplete `sNNNNNN.seg.tmp` from direct-segment streaming) (`cleaned_temp_files`).
3. **WAL tail truncation:** Scans `wal.log` forward and truncates any partially written trailing record beyond the last valid `CKCM` commit (`truncated_wal_tail_bytes`).
4. **Deduplication:** Ignores any WAL step already committed to a flushed segment (`deduplicated_wal_steps`), returning a clean `SeriesStore` ready for continued training.

> [!IMPORTANT]
> `SeriesStore.open(...)` opens strictly and fails fast on truncated WAL tails or corrupt manifests, whereas `SeriesStore.open_recover(...)` repairs uncommitted tails and orphaned `.tmp` files. Use `open_recover` whenever resuming training after a crash or preemption.

---

**Next:** [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning) · [Binary Format Specification](Binary-Format-Specification)
