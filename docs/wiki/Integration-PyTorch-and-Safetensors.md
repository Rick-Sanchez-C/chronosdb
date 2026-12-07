# PyTorch & Safetensors Integration

`chronosdb.adapters` and `chronosdb.io_safetensors` bridge PyTorch tensors (including `torch.bfloat16` and extended FP8 dtypes) and `.safetensors` files with ChronosDB without lossy type conversions.

---

## 1. PyTorch Adapters (`chronosdb.adapters`)

### Bit-Exact `bfloat16` Bridging
NumPy has no native `bfloat16` scalar dtype. `chronosdb.adapters` avoids `bfloat16 -> float32` upcasting by viewing `torch.bfloat16` as raw `uint16` words (`tensor.view(torch.uint16).numpy()`) tagged with ChronosDB's native `"bf16"` dtype, and reconstructing `torch.bfloat16` identically (`torch.from_numpy(...).view(torch.bfloat16)`).

### Supported PyTorch Dtypes
`float32`, `bfloat16`, `float16`, `float64`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, and `bool`.  
*(Extended 8-bit floating-point dtypes `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, and `float8_e5m2fnuz` are also supported bit-exactly via `torch_tensor_to_chronos_view` / `chronos_output_to_torch` in `chronosdb.integrations._classifier`.)*

### Key Functions

| Function / Class | Purpose |
| :--- | :--- |
| `from_torch_tensor(name, tensor, tensor_class="master")` | Converts a PyTorch tensor to a `TensorInput` (moves CUDA tensors to CPU) |
| `to_torch_tensor(out)` | Converts a `TensorOutput` back to a PyTorch tensor (restoring `torch.bfloat16` bit-exactly) |
| `PinnedBufferPool(max_bytes=None, *, pin_memory=None)` | Thread-safe reusable host staging pool (page-locked when CUDA is available) |
| `ingest_torch_checkpoint(store, step_id, tensors, *, default_tensor_class="master", small_records=None, non_blocking=False, pinned_pool=None)` | Synchronous batched GPU/CPU checkpoint ingestion |
| `ingest_torch_checkpoint_async(store, step_id, tensors, *, default_tensor_class="master", small_records=None, non_blocking=False, pinned_pool=None, zero_copy_pinned=False)` | Non-blocking D2H staging + async Rust ingest (`_SealedPinnedBuffer` when `zero_copy_pinned=True`) |
| `read_torch_checkpoint(store, step_id, *, tensor_class=None)` | Reads a step back into `(dict[name \| (name, class), Tensor], small_records)` |
| `read_torch_slice(store, step_id, tensor_name, elem_start, elem_end, *, tensor_class="master")` | Reads a 1D element range as a PyTorch tensor |

### Async GPU Example

```python
import torch
from chronosdb import SeriesStore
from chronosdb.adapters import (
    PinnedBufferPool,
    ingest_torch_checkpoint_async,
    read_torch_checkpoint,
)

with SeriesStore.create("/nvme/pt_ckpt.cdb", fast_ingest=True) as store, PinnedBufferPool(
    max_bytes=1024 * 1024 * 1024
) as pool:
    tensors = {
        ("layer.weight", "master"): torch.randn(4096, 4096, device="cuda", dtype=torch.float32),
        ("layer.weight", "derived"): torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16),
        ("layer.weight", "m"): torch.zeros(4096, 4096, device="cuda", dtype=torch.float32),
        ("layer.weight", "v"): torch.zeros(4096, 4096, device="cuda", dtype=torch.float32),
    }

    ingest_torch_checkpoint_async(
        store,
        step_id=10,
        tensors=tensors,
        small_records={"lr": b"1e-4"},
        non_blocking=True,
        pinned_pool=pool,
        zero_copy_pinned=True,
    )
    # GPU can immediately resume training here
    store.wait_async()

    restored, meta = read_torch_checkpoint(store, step_id=10)
```

---

## 2. Safetensors Integration (`chronosdb.io_safetensors`)

`chronosdb.io_safetensors` preserves exact byte payloads (including `BF16`, `F8_E4M3`, and `F8_E5M2`) and rejects overlapping or malformed `.safetensors` headers:

| Function | Description |
| :--- | :--- |
| `default_class_resolver(name)` | Infers `TensorClass` from prefixes/suffixes (`derived:*` / `*.bf16`, `m:*` / `*.exp_avg`, `v:*` / `*.exp_avg_sq`, `buffer:*` / `*.buffer`, else `master`) |
| `read_safetensors_raw(path, *, class_resolver=None, ext_dtypes_out=None)` | Reads `.safetensors` bytes verbatim into `(list[TensorInput], metadata)` |
| `write_safetensors_raw(out_path, tensors, *, metadata=None, ext_dtypes=None)` | Atomically writes a `.safetensors` file from `TensorOutput`, `TensorInput`, or NumPy arrays |
| `ingest_safetensors_file(store, step_id, path, *, class_resolver=None, extra_small_records=None)` | Ingests a `.safetensors` file into `store` (using zero-copy `ingest_file_ranges` when available) |
| `ingest_safetensors_dir(store, step_id, directory, *, class_resolver=None, extra_small_records=None)` | Ingests all `.safetensors` files in a directory into a single ChronosDB step |
| `export_step_to_safetensors(store, step_id, out_path, *, tensor_class=None)` | Exports a step's weights (`master`/`derived`/`buffer`) to `.safetensors` |

---

## 3. Framework Tensor Classification (`DefaultFrameworkClassifier`)

Distributed integrations (`dcp`, `fsdp2`, `megatron`, `hf`) use `DefaultFrameworkClassifier` (implementing the `TensorClassifier` protocol) to map framework FQNs into canonical `(canonical_name, tensor_class)` pairs and record reversible mappings in `__chronos_fqn_map__`:
- Pairs `fp32` master weights (`master`) with `bf16`/`fp16` compute weights (`derived`) under the same `canonical_name` so `DERIVED_RNE` and `CKSU` summaries activate automatically.
- Routes optimizer `.exp_avg` -> `m`, `.exp_avg_sq` / `.square_avg` -> `v`, and `.momentum_buffer` / `.step` -> `buffer`.
- Preserves FP8 dtypes (`float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`) via `uint8` storage views + `__chronos_ext_dtypes__`.

---

**Next:** [PyTorch DCP](Integration-PyTorch-DCP) · [PyTorch FSDP2](Integration-FSDP2) · [Lifecycle: Pruning & Averaging](Lifecycle-Pruning-and-Checkpoint-Averaging)
