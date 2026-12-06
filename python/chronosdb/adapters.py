"""PyTorch adapter helpers preserving bit-exact `torch.bfloat16` via `uint16` views (`PB-03`)."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

from .types import StepData, TensorInput, TensorOutput, normalize_tensor_class

_TORCH_MODULE: Any = None
_TORCH_DTYPE_MAP: dict[Any, str] | None = None
_NATIVE_BYTEORDERS = ("=", "|", "<" if sys.byteorder == "little" else ">")


def _require_torch():
    global _TORCH_MODULE
    if _TORCH_MODULE is not None:
        return _TORCH_MODULE
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional ml extra
        raise ImportError(
            "PyTorch is required for chronosdb.adapters (install the `ml` extra)"
        ) from exc
    _TORCH_MODULE = torch
    return torch


def _get_torch_dtype_map() -> dict[Any, str]:
    global _TORCH_DTYPE_MAP
    if _TORCH_DTYPE_MAP is not None:
        return _TORCH_DTYPE_MAP
    torch = _require_torch()
    dtype_map: dict[Any, str] = {
        torch.float32: "f32",
        torch.float16: "f16",
        torch.float64: "f64",
        torch.int8: "i8",
        torch.uint8: "u8",
        torch.int16: "i16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.bool: "bool",
    }
    for attr_name, chronos_name in (("uint16", "u16"), ("uint32", "u32"), ("uint64", "u64")):
        tdt = getattr(torch, attr_name, None)
        if tdt is not None:
            dtype_map[tdt] = chronos_name
    _TORCH_DTYPE_MAP = dtype_map
    return dtype_map


def from_torch_tensor(
    name: str,
    tensor: Any,
    tensor_class: str = "master",
) -> TensorInput:
    """Converts a `torch.Tensor` into a `TensorInput` without any `bfloat16 -> float32` cast (`PB-03`)."""
    torch = _require_torch()
    tc = normalize_tensor_class(tensor_class)
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        arr = t.view(torch.uint16).numpy()
        return TensorInput(name, arr, tensor_class=tc, dtype="bf16", shape=tuple(t.shape))

    chronos_dt = _get_torch_dtype_map().get(t.dtype)
    if chronos_dt is None:
        raise ValueError(f"unsupported torch.dtype {t.dtype!r} for tensor {name!r}")
    return TensorInput(name, t.numpy(), tensor_class=tc, dtype=chronos_dt, shape=tuple(t.shape))


def to_torch_tensor(out: TensorOutput):
    """Converts a `TensorOutput` back into a PyTorch tensor preserving exact `bfloat16` bit patterns (`PB-03`)."""
    torch = _require_torch()
    arr = out.array
    if arr.dtype.byteorder not in _NATIVE_BYTEORDERS:
        arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("=")))
    elif not arr.flags.writeable or not arr.flags.c_contiguous:
        arr = np.array(arr, copy=True, order="C")
    if out.dtype == "bf16":
        if arr.dtype != np.uint16:
            if arr.dtype.itemsize != 2 and arr.dtype != np.uint8:
                raise ValueError(
                    f"cannot view bf16 array with dtype {arr.dtype} as uint16"
                )
            arr = arr.view(np.uint16)
        return torch.from_numpy(arr).view(torch.bfloat16)
    return torch.from_numpy(arr)


def ingest_torch_checkpoint(
    store,
    step_id: int,
    tensors: Mapping[str, Any] | Mapping[tuple[str, str], Any] | Mapping[str | tuple[str, str], Any],
    *,
    default_tensor_class: str = "master",
    small_records: Mapping[str, bytes] | None = None,
) -> int:
    """Ingests a mapping of `{name | (name, tensor_class): torch.Tensor}` into `store`."""
    inputs: list[TensorInput] = []
    for key, tensor in tensors.items():
        if isinstance(key, tuple):
            name, tc = key
        else:
            name, tc = key, default_tensor_class
        inputs.append(from_torch_tensor(name, tensor, tensor_class=tc))
    return store.ingest_step(step_id, inputs, small_records=small_records)


def ingest_torch_checkpoint_async(
    store,
    step_id: int,
    tensors: Mapping[str, Any] | Mapping[tuple[str, str], Any] | Mapping[str | tuple[str, str], Any],
    *,
    default_tensor_class: str = "master",
    small_records: Mapping[str, bytes] | None = None,
) -> None:
    """Two-phase async snapshot ingest of PyTorch tensors (`PB-v2-07`), safe to overwrite inputs after return."""
    inputs: list[TensorInput] = []
    for key, tensor in tensors.items():
        if isinstance(key, tuple):
            name, tc = key
        else:
            name, tc = key, default_tensor_class
        inputs.append(from_torch_tensor(name, tensor, tensor_class=tc))
    store.ingest_step_async(step_id, inputs, small_records=small_records)


def read_torch_checkpoint(
    store,
    step_id: int,
    *,
    tensor_class: str | None = None,
) -> tuple[dict[str | tuple[str, str], Any], dict[str, bytes]]:
    """Reads a step from `store` and returns PyTorch tensors preserving `bfloat16` bits (`PB-03`)."""
    step: StepData = store.read_step(step_id)
    if tensor_class is not None:
        tc = normalize_tensor_class(tensor_class)
        out = {t.name: to_torch_tensor(t) for t in step.tensors if t.tensor_class == tc}
        return out, dict(step.small_records)

    counts: dict[str, int] = {}
    for t in step.tensors:
        counts[t.name] = counts.get(t.name, 0) + 1
    out_mixed: dict[str | tuple[str, str], Any] = {}
    for t in step.tensors:
        key: str | tuple[str, str] = (
            t.name if counts[t.name] == 1 else (t.name, t.tensor_class)
        )
        out_mixed[key] = to_torch_tensor(t)
    return out_mixed, dict(step.small_records)


def read_torch_slice(
    store,
    step_id: int,
    tensor_name: str,
    elem_start: int,
    elem_end: int,
    *,
    tensor_class: str = "master",
):
    """Reads a chunk-selective element slice `[elem_start, elem_end)` into a PyTorch tensor (`PB-03`)."""
    out = store.read_tensor_slice(
        step_id,
        tensor_name,
        elem_start,
        elem_end,
        tensor_class=tensor_class,
    )
    return to_torch_tensor(out)
