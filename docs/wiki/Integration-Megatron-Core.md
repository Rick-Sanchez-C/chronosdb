# Megatron-Core Integration

`chronosdb.integrations.megatron` supports Megatron-Core distributed training through two complementary paths:
1. **PyTorch DCP `torch_dist` bridge** (`make_megatron_torch_dist_backend`)
2. **Native 4D sharded strategies** (`ChronosSaveShardedStrategy` / `ChronosLoadShardedStrategy`) supporting `ShardedTensor`, `ShardedObject`, `TP × PP × DP × EP` N-D slice resharding, and replica deduplication.

---

## 1. Option A: `torch_dist` DCP Bridge

Drop ChronosDB directly into Megatron-Core's `torch_dist` backend:

```python
from chronosdb.integrations.megatron import make_megatron_torch_dist_backend

writer, reader = make_megatron_torch_dist_backend(
    series_root="/nvme/megatron_series",
    step_id=1000,
    async_write=True,
    open_recover=True,
    store_kwargs={"fast_ingest": True},
)
```

This creates a `(ChronosStorageWriter, ChronosStorageReader)` pair configured with `MegatronTensorClassifier` (which pairs `fp32_from_fp16` / `fp32_from_bf16` / `main_params` `fp32` master weights with `bf16` / `fp16` compute weights for `DERIVED_RNE`).

---

## 2. Option B: Native 4D Sharded Save & Load Strategies

`ChronosSaveShardedStrategy` and `ChronosLoadShardedStrategy` implement Megatron-Core's `SaveShardedStrategy` / `LoadShardedStrategy` protocol natively:

- **Replica Deduplication (`is_main_replica`):** Only shards where `replica_id == 0` (or all-zeros tuple) are persisted, avoiding redundant storage across Data Parallel replicas.
- **`ShardedTensor` & `ShardedObject`:** Stores tensor shards in per-rank `SeriesStore`s and pickled `ShardedObject`s / plain metadata in `CKSM` small records, committing a global `megatron_meta.json` under `steps/step_<N>/`.
- **4D Topology Resharding on Load:** `ChronosLoadShardedStrategy.load(...)` intersects requested `(global_offset, local_shape)` boxes against stored shards and invokes `store.read_tensor_nd_slice(...)` whenever partial sub-boxes are needed—allowing seamless checkpoint reloads across different `TP × PP × DP × EP` configurations.
- **Async Compatibility:** `async_save(...)` returns a Megatron `AsyncRequest` (or `ChronosAsyncRequest` fallback when `megatron.core` is not installed).

```python
from chronosdb.adapters import PinnedBufferPool
from chronosdb.integrations.megatron import (
    ChronosLoadShardedStrategy,
    ChronosSaveShardedStrategy,
    list_megatron_steps,
)

pool = PinnedBufferPool(max_bytes=512 * 1024 * 1024)

save_strategy = ChronosSaveShardedStrategy(
    series_root="/nvme/megatron_4d",
    step_id=500,
    pinned_pool=pool,
    non_blocking=True,
    store_kwargs={"fast_ingest": True},
)
async_req = save_strategy.async_save(sharded_state_dict, checkpoint_dir="/tmp/iter_0000500")
# Execute async work (or hand `async_req` to Megatron AsyncCallsQueue)
async_req.execute_sync()

print("Committed Megatron steps:", list_megatron_steps("/nvme/megatron_4d"))

# Load with automatic 4D resharding
load_strategy = ChronosLoadShardedStrategy(
    series_root="/nvme/megatron_4d",
    step_id="latest",
    open_recover=True,
)
restored = load_strategy.load(target_sharded_state_dict, checkpoint_dir="/tmp/iter_0000500")
```

> [!NOTE]
> `ShardedTensor.flattened_range` (used by Megatron `DistributedOptimizer` flat parameter buffers) is currently rejected explicitly with `NotImplementedError`. Standard 4D `ShardedTensor`s and `ShardedObject`s are fully supported.

---

## 3. Offline 4D Consolidation to Safetensors

Reassemble 4D-sharded Megatron checkpoints into unsharded / size-sharded `.safetensors` on CPU with bounded RAM:

```python
from chronosdb.integrations.megatron import consolidate_megatron_step_to_safetensors

consolidate_megatron_step_to_safetensors(
    series_root="/nvme/megatron_4d",
    step_id="latest",
    out_dir="/nvme/megatron_hf_export",
    max_shard_size="5GB",
    include_classes=("derived", "master", "buffer"),
    skip_optimizer=True,
)
```

---

**Next:** [Hugging Face](Integration-Hugging-Face) · [PyTorch FSDP2](Integration-FSDP2) · [Python API Reference](Python-API-Reference)
