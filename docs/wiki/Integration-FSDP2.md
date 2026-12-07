# PyTorch FSDP2 (`fully_shard` + `DTensor`) Integration

`chronosdb.integrations.fsdp2` provides native distributed checkpointing, RNG state capture/restore, cross-rank O(1) forensics, offline shard-free `.safetensors` consolidation, and distributed checkpoint averaging for PyTorch **FSDP2** (`fully_shard` / `DTensor`).

---

## 1. Training Loop with `ChronosFSDP2Checkpointer`

`ChronosFSDP2Checkpointer` wraps `ChronosFSDP2State` (a `torch.distributed.checkpoint.stateful.Stateful` adapter using `get_state_dict` / `set_state_dict`), keeps per-rank `SeriesStore`s and a `PinnedBufferPool` warm across steps, and handles `DTensor` shards automatically:

```python
from torch.distributed.checkpoint.state_dict import StateDictOptions
from chronosdb.integrations.fsdp2 import ChronosFSDP2Checkpointer

with ChronosFSDP2Checkpointer(
    "/nvme/fsdp2_run",
    pinned_pool_bytes=512 * 1024 * 1024,
    non_blocking=True,
    store_kwargs={"fast_ingest": True},
    options=StateDictOptions(full_state_dict=False, cpu_offload=False),
) as ckpt:
    for step in range(1, 1001):
        # ... FSDP2 forward / backward / optimizer.step() ...
        if step % 100 == 0:
            ckpt.save(
                step_id=step,
                model=model,
                optimizers=optimizer,
                extra_state={"epoch": epoch, "tokens_seen": tokens_seen},
                save_rng=True,
                async_save=True,
            )

    ckpt.wait()
```

### Restoring Training State

```python
with ChronosFSDP2Checkpointer("/nvme/fsdp2_run") as ckpt:
    extra = ckpt.load(
        model,
        optimizer,
        step_id="latest",
        extra_state={},
        restore_rng=True,
        open_recover=True,
    )
    print("Resumed extra state:", extra)
    print("Available steps:", ckpt.steps())
```

---

## 2. O(1) Distributed Forensics (`read_distributed_summary`)

`read_distributed_summary` reads `CKSU` records from `SEC_SUMMARY` across all rank stores **without decoding any model weights or optimizer blocks**, mathematically aggregating shards into `DistributedTensorSummary`:

- Global `w_norm`, `m_norm`, `upd_norm`: root-sum-of-squares (`math.hypot`) across shards.
- Global `m_absmax`, `v_max`: global maximum across shards; `v_min`: global minimum.
- Global `v_hist` & `v_zeros`: elementwise summed 64-bucket exponent histograms supporting `.quantile(p)`, `.p1`, `.p50`, `.p99`.
- Global `nonfinite` count and `has_neg_v` flag.

```python
from chronosdb.integrations.fsdp2 import read_distributed_summary

# Can be called on rank 0 or offline after training
sums = read_distributed_summary(
    "/nvme/fsdp2_run",
    step_ids=[100, 200, 300],
    tensors=["layers.15.attention.wq.weight"],
)
for sid, by_name in sums.items():
    s = by_name["layers.15.attention.wq.weight"]
    print(f"step={sid} shards={s.num_shards} w_norm={s.w_norm:.4f} v_p50={s.p50:.3e}")
```

Or directly via `ckpt.read_distributed_summary(...)` on an active `ChronosFSDP2Checkpointer`.

---

## 3. Offline Consolidation & Distributed Cooldown Averaging

Once training finishes, convert distributed FSDP2 shards into standard sharded `.safetensors` (`model.safetensors` or `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`) on CPU with bounded host RAM:

```python
from chronosdb.integrations.fsdp2 import (
    average_distributed_steps,
    consolidate_to_safetensors,
)

# 1. Consolidate a single checkpoint step (e.g., latest) to sharded safetensors
consolidate_to_safetensors(
    "/nvme/fsdp2_run",
    step_id="latest",
    out_dir="/nvme/consolidated_latest",
    max_shard_size="5GB",
    include_prefixes=("app.model.", "model."),
    strip_prefix=True,
)

# 2. Compute a bounded-RAM float64 weighted average (EMA) across cooldown steps
average_distributed_steps(
    "/nvme/fsdp2_run",
    step_ids=[800, 900, 1000],
    weights=[0.2, 0.3, 0.5],
    out_dir="/nvme/averaged_model",
    max_shard_size="5GB",
)
```

Both functions are also exposed as methods on `ChronosFSDP2Checkpointer` (`ckpt.consolidate_to_safetensors(...)` and `ckpt.average_distributed_steps(...)`).

---

**Next:** [Megatron-Core](Integration-Megatron-Core) · [Hugging Face](Integration-Hugging-Face) · [PyTorch DCP](Integration-PyTorch-DCP)
