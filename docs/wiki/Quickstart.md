# Quickstart

This guide walks through creating a `SeriesStore`, ingesting multiple checkpoint steps (NumPy and PyTorch), running selective and longitudinal reads, inspecting O(1) `TensorSummary` telemetry, recovering after a simulated restart, and verifying bit-exact integrity.

---

## 1. Create a Store and Ingest Checkpoints (NumPy)

You can create a `SeriesStore` with an explicit schema (`TensorSpec`) or let ChronosDB register tensors dynamically on the first ingested step (`schema=None`):

```python
import numpy as np
from chronosdb import SeriesStore, TensorInput, TensorSpec

store_path = "/tmp/my_training_run.cdb"

# Optional explicit schema; or pass schema=None to infer on first step
schema = [
    TensorSpec("layer1.weight", tensor_class="master", dtype="f32", shape=(1024, 1024)),
    TensorSpec("layer1.weight", tensor_class="derived", dtype="bf16", shape=(1024, 1024)),
    TensorSpec("layer1.weight", tensor_class="m", dtype="f32", shape=(1024, 1024)),
    TensorSpec("layer1.weight", tensor_class="v", dtype="f32", shape=(1024, 1024)),
]

with SeriesStore.create(store_path, schema=None) as store:
    rng = np.random.default_rng(42)
    w_master = rng.normal(0.0, 0.02, size=(1024, 1024)).astype(np.float32)
    m = np.zeros_like(w_master)
    v = np.full_like(w_master, 1e-6)

    for step in (10, 20, 30):
        # Simulate an optimizer update
        w_master = (w_master - 1e-3 * rng.normal(size=w_master.shape)).astype(np.float32)
        m = (0.9 * m + 0.1 * rng.normal(size=w_master.shape)).astype(np.float32)
        v = (0.999 * v + 0.001 * np.square(rng.normal(size=w_master.shape))).astype(np.float32)

        tensors = [
            TensorInput("layer1.weight", w_master, tensor_class="master"),
            TensorInput("layer1.weight", m, tensor_class="m"),
            TensorInput("layer1.weight", v, tensor_class="v"),
        ]
        small_records = {
            "lr": b"3e-4",
            "epoch": str(step // 10).encode("utf-8"),
        }
        bytes_written = store.ingest_step(step, tensors, small_records=small_records)
        print(f"Step {step}: ingested {bytes_written} raw bytes")

    # Persist buffered WAL steps into an immutable segment file (s000000.seg)
    store.flush()
    print("Committed steps:", store.step_ids)
```

> [!NOTE]
> `SeriesStore.ingest_step(...)` enforces a non-mutation contract while running in bounded `<= 96 MiB` batches. If you want to resume training immediately without waiting for compression/disk I/O, use `ingest_step_async(...)` (see [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning)).

---

## 2. Ingest PyTorch Tensors (Including Bit-Exact `bfloat16`)

NumPy does not have a native `bfloat16` scalar dtype. `chronosdb.adapters` bridges `torch.bfloat16` via bit-exact `uint16` views so zero bits are altered:

```python
import torch
from chronosdb import SeriesStore
from chronosdb.adapters import (
    PinnedBufferPool,
    ingest_torch_checkpoint_async,
    read_torch_checkpoint,
)

pool = PinnedBufferPool(max_bytes=512 * 1024 * 1024)

with SeriesStore.create("/tmp/torch_run.cdb") as store:
    model_w = torch.randn(512, 512, dtype=torch.bfloat16)
    master_w = model_w.float()

    # Pass (name, tensor_class) keys to classify master vs derived weights
    payload = {
        ("proj.weight", "master"): master_w,
        ("proj.weight", "derived"): model_w,
    }
    ingest_torch_checkpoint_async(
        store,
        step_id=100,
        tensors=payload,
        small_records={"scheduler": b"cosine"},
        non_blocking=True,
        pinned_pool=pool,
    )
    store.wait_async()

    restored, meta = read_torch_checkpoint(store, step_id=100)
    assert torch.equal(restored[("proj.weight", "derived")], model_w)
    assert meta["scheduler"] == b"cosine"
```

---

## 3. Selective Reads, Slicing, and Longitudinal Queries

You never have to load a full checkpoint to inspect a single tensor, slice, or summary:

```python
from chronosdb import SeriesStore

with SeriesStore.open("/tmp/my_training_run.cdb") as store:
    # 1. Full step restore
    step_data = store.read_step(30)
    w30 = step_data.get("layer1.weight", tensor_class="master").array

    # 2. Weight-only read across steps
    weights_by_step = store.read_weights([10, 30], tensor_class="master")

    # 3. 1D element range slice or N-D sub-box slice
    slice_1d = store.read_tensor_slice(30, "layer1.weight", 0, 1024, tensor_class="master")
    slice_nd = store.read_tensor_nd_slice(
        30, "layer1.weight", offsets=[0, 0], lengths=[64, 128], tensor_class="master"
    )

    # 4. Longitudinal trajectory of one tensor across steps
    traj = store.read_tensor_trajectory("layer1.weight", step_ids=[10, 20, 30], tensor_class="master")

    # 5. O(1) precomputed exact f64 summaries (without decoding tensor blocks)
    summaries = store.read_summary(step_ids=[10, 20, 30], tensors=["layer1.weight"])
    for sid, by_name in summaries.items():
        s = by_name["layer1.weight"]
        print(f"step={sid} w_norm={s.w_norm:.4f} upd_ratio={s.upd_ratio:.6f} v_p50={s.p50():.3e}")

    # 6. Controlled-lossy weight view (when ViewConfig.enabled=True)
    views = store.read_view(step_ids=[30], tensors=["layer1.weight"])
```

---

## 4. Crash Recovery and Bit-Exact Verification

In production, reopen stores with `SeriesStore.open_recover(...)` so any orphaned temporary files or truncated WAL tail bytes from an abrupt termination are safely cleaned up:

```python
from chronosdb import SeriesStore
from chronosdb.verify import verify_series

store, recovery = SeriesStore.open_recover("/tmp/my_training_run.cdb")
print("Recovery report:", recovery)
store.close()

# Independently verify every CRC32C and xxh3_64 payload hash on disk
report = verify_series("/tmp/my_training_run.cdb")
print(f"Verified {report.verified_records()} records across {report.n_steps} steps")
```

---

**Next:** [Architecture Overview](Architecture-Overview) · [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning) · [Python API Reference](Python-API-Reference)
