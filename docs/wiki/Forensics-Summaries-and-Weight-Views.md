# Forensics, Summaries & Controlled-Lossy Weight Views

ChronosDB turns archived checkpoints into a **queryable training observability database**. You can inspect numerical stability across hundreds of steps in milliseconds without loading gigabytes of weights or optimizer states into RAM.

---

## 1. O(1) `TensorSummary` (`CKSU`)

During ingestion, ChronosDB computes exact `f64` summary statistics for every eligible floating-point (`f32`, `bf16`, `f16`) `master` tensor and stores a fixed **356-byte** `CKSU` record inside `SEC_SUMMARY` (or `wal.log`).

In benchmark **B5** (`31` steps of `Qwen2.5-3B`), querying the $L_2$-norm trajectory via `read_summary()` completed in **`56.1 ms`** reading only **`17.1 MB`** (`74.9×` faster than iterating `.safetensors` files).

### `TensorSummary` Fields & Methods

| Attribute / Method | Type | Description |
| :--- | :--- | :--- |
| `step_id`, `tensor_name`, `tensor_id` | `int`, `str`, `int` | Step and tensor identity |
| `w_norm` | `float` | Exact `f64` $L_2$ norm of `master` weights |
| `m_norm`, `m_absmax` | `float` | Exact `f64` $L_2$ norm and max absolute value of 1st moment `m` (when `has_m` is `True`) |
| `v_min`, `v_max`, `v_zeros` | `float`, `float`, `int` | Min/max finite value and exact zero count in 2nd moment `v` (when `has_v` is `True`) |
| `v_hist` | `np.ndarray` (`uint32[64]`) | 64-bucket binary-exponent histogram where bucket `i` covers $[2^{i - 56}, 2^{i - 55})$ |
| `upd_norm`, `upd_ratio`, `upd_ref_step` | `float`, `float`, `int \| None` | Exact `f64` weight delta $\|w_t - w_{\text{ref}}\|_2$ and relative update ratio $\|w_t - w_{\text{ref}}\|_2 / \|w_{\text{ref}}\|_2$ |
| `nonfinite` | `int` | Total count of `NaN` / `±Inf` elements across checked tensors |
| `has_neg_v` | `bool` | `True` if any finite negative value (`v < 0.0`) appeared in second moment `v` |
| `quantile(p)` / `p1`, `p50`, `p99` | `float` | Approximate quantile from `v_hist` returning bucket lower bound $2^{i - 56}$ (or `0.0` if inside `v_zeros`) |

### Example: Detecting Training Instabilities in Milliseconds

```python
from chronosdb import SeriesStore

with SeriesStore.open("/nvme/run.cdb") as store:
    summaries = store.read_summary(tensors=["model.layers.15.self_attn.q_proj.weight"])
    for step_id, by_name in sorted(summaries.items()):
        s = by_name["model.layers.15.self_attn.q_proj.weight"]
        if s.nonfinite > 0 or s.has_neg_v:
            print(f"[ALERT] step={step_id}: nonfinite={s.nonfinite}, has_neg_v={s.has_neg_v}")
        print(
            f"step={step_id:4d} | w_norm={s.w_norm:.4f} | upd_ratio={s.upd_ratio:.6f} "
            f"| m_absmax={s.m_absmax:.3e} | v_p50={s.p50:.3e} | v_p99={s.p99:.3e}"
        )
```

> [!NOTE]
> For distributed FSDP2 runs, `ChronosFSDP2Checkpointer.read_distributed_summary(...)` merges per-rank `CKSU` records into a unified `DistributedTensorSummary` (computing global $L_2$ norms across shards via root-sum-of-squares, exact global min/max, and summed `v_hist` quantiles).

---

## 2. Selective & Longitudinal Exact Reads

When summary metrics pinpoint an interesting step or layer, drill down without restoring the full checkpoint:

| Method | What It Reads | Use Case |
| :--- | :--- | :--- |
| `store.list_step_tensors(step_id)` | Metadata only (`TensorSpec`) | Inspect schema and shapes for a step |
| `store.read_small_records(step_id)` | `CKSM` metadata blobs only | Read RNG state, LR scheduler state, or custom JSON |
| `store.read_tensors(step_id, keys)` | Selected `(name, tensor_class)` pairs | Load one layer + its optimizer moments (shares `Master` decode) |
| `store.read_tensor_trajectory(name, step_ids=..., tensor_class="master")` | One tensor across multiple steps | Track exact weight or moment evolution over training |
| `store.read_tensor_slice(step_id, name, elem_start, elem_end, tensor_class="master")` | Flat 1D element range `[start, end)` | Chunk-selective partial reads (only intersecting 64K-elem chunks decode) |
| `store.read_tensor_nd_slice(step_id, name, offsets, lengths, tensor_class="master")` | Arbitrary N-D sub-box | TP/PP re-sharding or inspecting a slice of a 2D/3D weight matrix |

---

## 3. Controlled-Lossy Weight Views (`CKVW` / `ViewConfig`)

For fast approximate weight diffs, SVD/spectral analysis, or visualization across many steps, ChronosDB optionally emits quantized **Weight Views (`CKVW`)** alongside lossless `CKBK` blocks for `master` tensors.

### How `ViewConfig` Works
- **Quantization step:** For each tensor, ChronosDB computes $q_t = \max(\tau \cdot \text{rms}_{\text{finite}}(w_t),\ \text{f32::MIN\_POSITIVE})$ in `f64` (`compute_q`).
- **Closed-loop delta quantization:** Quantizes either from zero (`Intra` keyframe every `view_keyframe` emissions, default `16`) or relative to the previously reconstructed view $\hat{w}_{t-1}$ (`Delta`), encoding integer steps $k$ via ZigZag + active byte-plane `zstd`.
- **Supported dtypes:** Controlled by `ViewConfig.dtypes` (`"f32"`, `"bf16"`, `"f16"`). Default is `("f32",)` with tolerances `tau_f32=1e-3`, `tau_bf16=5e-3`, `tau_f16=1e-3`.

```python
from chronosdb import SeriesStore, ViewConfig

# Custom view config (or disable views completely to save CPU/disk when unused)
vcfg = ViewConfig(enabled=True, dtypes=("f32", "bf16"), tau_f32=1e-3, tau_bf16=5e-3, view_keyframe=16)
store = SeriesStore.create("/tmp/with_views.cdb", view=vcfg)

# Later: read approximate f32 views across steps
views = store.read_view(step_ids=[10, 20, 30], tensors=["layer1.weight"])
```

> [!TIP]
> If your training workload only uses lossless restores and `CKSU` summaries (such as `bfloat16`-only training with `bf16` master weights or storage-first archiving), pass `view=ViewConfig(enabled=False)` to skip `CKVW` encoding and eliminate `max_view_cache_bytes` overhead.

---

**Next:** [Lifecycle: Pruning & Averaging](Lifecycle-Pruning-and-Checkpoint-Averaging) · [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning)
