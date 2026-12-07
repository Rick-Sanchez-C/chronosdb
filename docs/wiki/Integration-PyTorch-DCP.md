# PyTorch Distributed Checkpointing (`torch.distributed.checkpoint`)

`chronosdb.integrations.dcp` provides drop-in `StorageWriter` and `StorageReader` implementations for PyTorch Distributed Checkpointing (`torch.distributed.checkpoint` / DCP).

---

## 1. Architecture: Persistent Per-Rank Series + Step Metadata

Rather than opening a brand-new directory for every checkpoint save, `ChronosStorageWriter` keeps a **persistent per-rank `SeriesStore`** open across training steps via `GLOBAL_RANK_STORE_CACHE` (`RankStoreCache`):

```text
<root_path>/
├── ranks/
│   ├── rank_0/          # Persistent SeriesStore for rank 0 (hot exact_prev_cache)
│   ├── rank_1/          # Persistent SeriesStore for rank 1
│   └── ...
└── steps/
    ├── step_00000010/
    │   └── .metadata    # DCP Metadata (tensor shapes, offsets, rank mappings)
    └── step_00000020/
        └── .metadata
```

Why this matters:
- Cross-step temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `DERIVED_RNE`, and `CKSU` summaries work seamlessly across DCP checkpoints without cross-rank lock contention.
- If a prior crash left uncommitted orphan steps inside a rank store (no matching `.metadata`), `ChronosStorageWriter` automatically prunes/resets the uncommitted step before re-ingesting.

---

## 2. Quick Helper API

For most workflows, use the convenience wrappers:

```python
from chronosdb.integrations.dcp import (
    async_save_dcp,
    list_dcp_steps,
    load_dcp,
    save_dcp,
)

# Synchronous save
save_dcp(state_dict, root_path="/nvme/dcp_series", step_id=100)

# Asynchronous save (returns torch.distributed.checkpoint async handle/Future)
fut = async_save_dcp(state_dict, root_path="/nvme/dcp_series", step_id=200)
fut.result()

# List committed DCP steps
print("Committed steps:", list_dcp_steps("/nvme/dcp_series"))

# Load latest (automatically handles world-size / topology resharding!)
load_dcp(state_dict, root_path="/nvme/dcp_series", step_id="latest", open_recover=True)
```

---

## 3. Reusing `ChronosStorageWriter` & `ChronosStorageReader` Directly

When integrating into custom training loops with `torch.distributed.checkpoint.save` / `async_save` / `load`, reuse a `PinnedBufferPool` and update `writer.set_step_id(...)`:

```python
import torch.distributed.checkpoint as dcp
from chronosdb.adapters import PinnedBufferPool
from chronosdb.integrations.dcp import ChronosStorageReader, ChronosStorageWriter

pool = PinnedBufferPool(max_bytes=512 * 1024 * 1024)

writer = ChronosStorageWriter(
    "/nvme/dcp_series",
    step_id=10,
    async_write=True,
    pinned_pool=pool,
    non_blocking=True,
    store_kwargs={"fast_ingest": True},
)

dcp.save(state_dict, storage_writer=writer)

# Advance step on the same writer
writer.set_step_id(20)
fut = dcp.async_save(state_dict, storage_writer=writer)
fut.result()

# Restore (including across different rank counts via N-D slice reads)
reader = ChronosStorageReader("/nvme/dcp_series", step_id="latest", open_recover=True)
dcp.load(state_dict, storage_reader=reader)
```

### Automatic Resharding on Load
During `read_data(...)`, `ChronosStorageReader` inspects each `ReadItem`:
- Full local shard matches call `store.read_tensors(...)` in batched reads.
- Resharded sub-regions (when loading on a different rank count or parallelism layout) call `store.read_tensor_nd_slice(...)` to decode only the intersecting chunks.
- `BYTE_IO` items (such as pickled Python objects or RNG bytes) are restored from `CKSM` small records via `store.read_small_records(...)`.

---

## 4. Constructor Reference

| Class | Key Options |
| :--- | :--- |
| `ChronosStorageWriter` | `path`, `step_id`, `store_kwargs=None`, `classifier=None`, `async_write=False`, `pinned_pool=None`, `non_blocking=True`, `flush_on_finish=False`, `buffer_names=None`, `process_group=None` |
| `ChronosStorageReader` | `path`, `step_id="latest"`, `open_recover=False`, `process_group=None` |

---

**Next:** [PyTorch FSDP2](Integration-FSDP2) · [Megatron-Core](Integration-Megatron-Core) · [PyTorch & Safetensors](Integration-PyTorch-and-Safetensors)
