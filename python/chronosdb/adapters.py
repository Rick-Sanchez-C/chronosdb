"""PyTorch adapter helpers preserving bit-exact `torch.bfloat16` via `uint16` views (`PB-03`)."""

from __future__ import annotations

import math
import sys
import threading
import warnings
from collections.abc import Mapping
from types import TracebackType
from typing import Any, Self

import numpy as np

from ._core import available_ram_per_rank_bytes, local_world_size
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


def _fmt_bytes_human(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GiB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MiB"
    return f"{num_bytes} B"


def _torch_dtype_to_chronos(tdtype: Any, name: str) -> str:
    torch = _require_torch()
    if tdtype == torch.bfloat16:
        return "bf16"
    chronos_dt = _get_torch_dtype_map().get(tdtype)
    if chronos_dt is None:
        raise ValueError(f"unsupported torch.dtype {tdtype!r} for tensor {name!r}")
    return chronos_dt


class _FrozenPinnedTensor:
    """Sealed read-only handle transferring ownership of a `PinnedBufferPool` slot to Rust `TensorBytes`."""

    __slots__ = ("_pool", "_handle", "_raw_u8", "_mv", "_released", "_chronos_pinned_sealed")

    def __init__(
        self,
        pool: PinnedBufferPool,
        handle: tuple[int, int, Any] | None,
        raw_u8: Any,
        nbytes: int,
    ) -> None:
        self._pool = pool
        self._handle = handle
        self._raw_u8 = raw_u8
        if nbytes == 0:
            self._mv = memoryview(b"")
        else:
            # Slice raw uint8 staging storage to exact byte length and seal read-only.
            self._mv = memoryview(raw_u8[:nbytes].numpy()).toreadonly()
        self._released = handle is None
        self._chronos_pinned_sealed = True

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._mv.release()
            self._raw_u8 = None
            handle = self._handle
            self._handle = None
            if handle is not None:
                self._pool.release(handle)

    def __del__(self) -> None:
        self.release()


def _cpu_tensor_to_input(
    name: str,
    cpu_contig_tensor: Any,
    tc: str,
) -> TensorInput:
    torch = _require_torch()
    if cpu_contig_tensor.dtype == torch.bfloat16:
        arr = cpu_contig_tensor.view(torch.uint16).numpy()
        return TensorInput(
            name, arr, tensor_class=tc, dtype="bf16", shape=tuple(cpu_contig_tensor.shape)
        )

    chronos_dt = _torch_dtype_to_chronos(cpu_contig_tensor.dtype, name)
    return TensorInput(
        name,
        cpu_contig_tensor.numpy(),
        tensor_class=tc,
        dtype=chronos_dt,
        shape=tuple(cpu_contig_tensor.shape),
    )


class PinnedBufferPool:
    """Reusable CPU staging pool for batched ``non_blocking=True`` GPU->CPU checkpoint D2H copies.

    Notes:
        * Pair with ``non_blocking=True`` in :func:`ingest_torch_checkpoint` or
          :func:`ingest_torch_checkpoint_async` so CUDA DMA writes directly into pre-allocated
          (and on CUDA hosts, page-locked) buffers without repeated ``cudaHostAlloc`` overhead.
        * Use as a context manager (``with PinnedBufferPool(...) as pool:``) or call :meth:`clear`
          when training finishes to release ``mlock``/pinned host memory promptly.
        * Emits a ``ResourceWarning`` if pool usage exceeds 50% of per-rank available host RAM
          (respecting ``LOCAL_WORLD_SIZE``).
    """

    def __init__(
        self,
        max_bytes: int | None = None,
        *,
        pin_memory: bool | None = None,
    ) -> None:
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0 or None, got {max_bytes}")
        torch = _require_torch()
        self._torch = torch
        self._max_bytes = max_bytes
        self._pin_memory = bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        self._lock = threading.Lock()
        self._freelist: dict[int, list[Any]] = {}
        self._allocated_bytes = 0
        self._idle_bytes = 0
        self._hits = 0
        self._misses = 0
        self._generation = 0
        self._warned_oom = False
        if max_bytes is not None and max_bytes > 0:
            self._check_per_rank_ram(max_bytes, stacklevel=3)

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    @property
    def pin_memory(self) -> bool:
        return self._pin_memory

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._allocated_bytes

    @property
    def idle_bytes(self) -> int:
        with self._lock:
            return self._idle_bytes

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def _check_per_rank_ram(self, requested_bytes: int, *, stacklevel: int) -> None:
        if self._warned_oom or requested_bytes <= 0:
            return
        per_rank_avail = available_ram_per_rank_bytes()
        if per_rank_avail is None:
            return
        if requested_bytes > per_rank_avail // 2:
            self._warned_oom = True
            lws = local_world_size()
            rank_note = f" (LOCAL_WORLD_SIZE={lws})" if lws > 1 else ""
            warnings.warn(
                f"[pinned_pool_oom_risk] PinnedBufferPool budget/usage ({_fmt_bytes_human(requested_bytes)}) "
                f"exceeds 50% of per-rank available host RAM ({_fmt_bytes_human(per_rank_avail)}){rank_note}. "
                f"Call pool.clear() or lower max_bytes to avoid host OOM/mlock pressure.",
                ResourceWarning,
                stacklevel=stacklevel,
            )

    def _evict_idle_for_budget(self, needed: int) -> None:
        assert self._max_bytes is not None
        while self._allocated_bytes + needed > self._max_bytes and self._freelist:
            largest_size = max(self._freelist)
            bucket = self._freelist[largest_size]
            bucket.pop()
            self._allocated_bytes -= largest_size
            self._idle_bytes -= largest_size
            if not bucket:
                del self._freelist[largest_size]

    def acquire_raw(
        self, shape: tuple[int, ...], dtype: Any
    ) -> tuple[Any, tuple[int, int, Any] | None, Any, int]:
        """Acquires a buffer view along with its underlying raw uint8 buffer and exact byte size."""
        torch = self._torch
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        nbytes = int(math.prod(shape)) * elem_size
        if nbytes == 0:
            t = torch.empty(shape, dtype=dtype, device="cpu")
            return t, None, None, 0

        warn_bytes: int | None = None
        with self._lock:
            bucket = self._freelist.get(nbytes)
            if bucket:
                raw_u8 = bucket.pop()
                if not bucket:
                    del self._freelist[nbytes]
                self._idle_bytes -= nbytes
                self._hits += 1
                gen = self._generation
                return raw_u8.view(dtype).reshape(shape), (gen, nbytes, raw_u8), raw_u8, nbytes

            self._misses += 1
            if self._max_bytes is not None:
                if nbytes > self._max_bytes:
                    t = torch.empty(shape, dtype=dtype, device="cpu")
                    return t, None, None, nbytes
                self._evict_idle_for_budget(nbytes)
                if self._allocated_bytes + nbytes > self._max_bytes:
                    t = torch.empty(shape, dtype=dtype, device="cpu")
                    return t, None, None, nbytes

            raw_u8 = torch.empty((nbytes,), dtype=torch.uint8, device="cpu", pin_memory=self._pin_memory)
            self._allocated_bytes += nbytes
            gen = self._generation
            if self._max_bytes is None and not self._warned_oom:
                warn_bytes = self._allocated_bytes

        if warn_bytes is not None:
            self._check_per_rank_ram(warn_bytes, stacklevel=4)
        return raw_u8.view(dtype).reshape(shape), (gen, nbytes, raw_u8), raw_u8, nbytes

    def acquire(self, shape: tuple[int, ...], dtype: Any) -> tuple[Any, tuple[int, int, Any] | None]:
        view, handle, _raw_u8, _nbytes = self.acquire_raw(shape, dtype)
        return view, handle

    def release(self, handle: tuple[int, int, Any] | None) -> None:
        if handle is None:
            return
        gen, nbytes, raw_u8 = handle
        with self._lock:
            if gen != self._generation:
                return
            if self._max_bytes is not None and self._allocated_bytes > self._max_bytes:
                self._allocated_bytes = max(0, self._allocated_bytes - nbytes)
                return
            self._freelist.setdefault(nbytes, []).append(raw_u8)
            self._idle_bytes += nbytes

    def clear(self) -> None:
        """Drops all cached buffers to release pinned/``mlock`` host RAM immediately."""
        with self._lock:
            self._generation += 1
            self._freelist.clear()
            self._idle_bytes = 0
            self._allocated_bytes = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.clear()


def from_torch_tensor(
    name: str,
    tensor: Any,
    tensor_class: str = "master",
) -> TensorInput:
    """Converts a `torch.Tensor` into a `TensorInput` without any `bfloat16 -> float32` cast (`PB-03`)."""
    tc = normalize_tensor_class(tensor_class)
    t = tensor.detach().cpu().contiguous()
    return _cpu_tensor_to_input(name, t, tc)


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


def _prepare_torch_checkpoint_inputs(
    tensors: Mapping[str, Any] | Mapping[tuple[str, str], Any] | Mapping[str | tuple[str, str], Any],
    *,
    default_tensor_class: str,
    non_blocking: bool,
    pinned_pool: PinnedBufferPool | None,
    transfer_pinned_for_async: bool = False,
) -> tuple[list[TensorInput], list[tuple[int, int, Any]]]:
    if not non_blocking and pinned_pool is None:
        inputs: list[TensorInput] = []
        for key, tensor in tensors.items():
            name, tc = key if isinstance(key, tuple) else (key, default_tensor_class)
            inputs.append(from_torch_tensor(name, tensor, tensor_class=tc))
        return inputs, []

    torch = _require_torch()
    inputs = []
    cuda_devices: list[Any] = []
    seen_device_keys: set[str] = set()
    pending_d2h: list[tuple[int, str, str, Any, tuple[int, int, Any] | None, Any, int]] = []
    borrowed_slots: list[tuple[int, int, Any]] = []
    frozen_owners: list[_FrozenPinnedTensor] = []

    try:
        for key, tensor in tensors.items():
            name, tc_raw = key if isinstance(key, tuple) else (key, default_tensor_class)
            tc = normalize_tensor_class(tc_raw)
            if bool(getattr(tensor, "is_cuda", False)):
                src = tensor.detach().contiguous()
                slot: tuple[int, int, Any] | None = None
                raw_u8: Any = None
                nbytes = 0
                if pinned_pool is not None:
                    dst, slot, raw_u8, nbytes = pinned_pool.acquire_raw(tuple(src.shape), src.dtype)
                    if slot is not None:
                        borrowed_slots.append(slot)
                else:
                    dst = torch.empty(src.shape, dtype=src.dtype, device="cpu")
                dst.copy_(src, non_blocking=non_blocking)
                dev = src.device
                dev_key = str(dev)
                if dev_key not in seen_device_keys:
                    seen_device_keys.add(dev_key)
                    cuda_devices.append(dev)
                slot_idx = len(inputs)
                inputs.append(None)  # type: ignore[arg-type]
                pending_d2h.append((slot_idx, name, tc, dst, slot, raw_u8, nbytes))
            elif transfer_pinned_for_async and pinned_pool is not None:
                src_cpu = tensor.detach().cpu().contiguous()
                dst, slot, raw_u8, nbytes = pinned_pool.acquire_raw(tuple(src_cpu.shape), src_cpu.dtype)
                if slot is not None and raw_u8 is not None:
                    dst.copy_(src_cpu)
                    chronos_dt = _torch_dtype_to_chronos(src_cpu.dtype, name)
                    frozen = _FrozenPinnedTensor(pinned_pool, slot, raw_u8, nbytes)
                    frozen_owners.append(frozen)
                    inputs.append(
                        TensorInput(
                            name,
                            frozen,
                            tensor_class=tc,
                            dtype=chronos_dt,
                            shape=tuple(src_cpu.shape),
                        )
                    )
                else:
                    inputs.append(_cpu_tensor_to_input(name, src_cpu, tc))
            else:
                inputs.append(from_torch_tensor(name, tensor, tensor_class=tc))

        for dev in cuda_devices:
            torch.cuda.synchronize(dev)

        for slot_idx, name, tc, dst, slot, raw_u8, nbytes in pending_d2h:
            if (
                transfer_pinned_for_async
                and pinned_pool is not None
                and slot is not None
                and raw_u8 is not None
            ):
                chronos_dt = _torch_dtype_to_chronos(dst.dtype, name)
                frozen = _FrozenPinnedTensor(pinned_pool, slot, raw_u8, nbytes)
                frozen_owners.append(frozen)
                if slot in borrowed_slots:
                    borrowed_slots.remove(slot)
                inputs[slot_idx] = TensorInput(
                    name,
                    frozen,
                    tensor_class=tc,
                    dtype=chronos_dt,
                    shape=tuple(dst.shape),
                )
            else:
                inputs[slot_idx] = _cpu_tensor_to_input(name, dst, tc)
    except BaseException:
        for f in frozen_owners:
            f.release()
        if pinned_pool is not None:
            for slot in borrowed_slots:
                pinned_pool.release(slot)
        raise

    if transfer_pinned_for_async and pinned_pool is not None:
        # Ownership of pooled slots has moved into `_FrozenPinnedTensor` handles;
        # return empty `borrowed_slots` so caller only releases on pre-submit failure.
        return inputs, []
    return inputs, borrowed_slots


def ingest_torch_checkpoint(
    store,
    step_id: int,
    tensors: Mapping[str, Any] | Mapping[tuple[str, str], Any] | Mapping[str | tuple[str, str], Any],
    *,
    default_tensor_class: str = "master",
    small_records: Mapping[str, bytes] | None = None,
    non_blocking: bool = False,
    pinned_pool: PinnedBufferPool | None = None,
) -> int:
    """Ingests a mapping of `{name | (name, tensor_class): torch.Tensor}` into `store`.

    When ``non_blocking=True``, CUDA tensors are queued with ``copy_(..., non_blocking=True)``
    (best paired with :class:`PinnedBufferPool` on CUDA hosts) and synchronized per input CUDA
    device via ``torch.cuda.synchronize(dev)`` before passing buffers to Rust.
    """
    inputs, borrowed_slots = _prepare_torch_checkpoint_inputs(
        tensors,
        default_tensor_class=default_tensor_class,
        non_blocking=non_blocking,
        pinned_pool=pinned_pool,
    )
    try:
        return store.ingest_step(step_id, inputs, small_records=small_records)
    finally:
        if pinned_pool is not None:
            for slot in borrowed_slots:
                pinned_pool.release(slot)


def ingest_torch_checkpoint_async(
    store,
    step_id: int,
    tensors: Mapping[str, Any] | Mapping[tuple[str, str], Any] | Mapping[str | tuple[str, str], Any],
    *,
    default_tensor_class: str = "master",
    small_records: Mapping[str, bytes] | None = None,
    non_blocking: bool = False,
    pinned_pool: PinnedBufferPool | None = None,
    zero_copy_pinned: bool = False,
) -> None:
    """Two-phase async snapshot ingest of PyTorch tensors (`PB-v2-07`), safe to overwrite inputs after return.

    When ``non_blocking=True``, CUDA tensors are queued with ``copy_(..., non_blocking=True)``
    (recommended with :class:`PinnedBufferPool`) and synchronized per input CUDA device via
    ``torch.cuda.synchronize(dev)`` before calling ``store.ingest_step_async``.

    When ``zero_copy_pinned=True`` (with ``pinned_pool``), sealed pinned host buffer ownership
    is transferred zero-copy directly into Rust ``TensorBytes::PinnedExternal`` and recycled back
    to ``pinned_pool`` automatically when the background Rust encoder completes each batch.
    """
    use_zero_copy = bool(zero_copy_pinned and pinned_pool is not None)
    inputs, borrowed_slots = _prepare_torch_checkpoint_inputs(
        tensors,
        default_tensor_class=default_tensor_class,
        non_blocking=non_blocking,
        pinned_pool=pinned_pool,
        transfer_pinned_for_async=use_zero_copy,
    )
    try:
        store.ingest_step_async(step_id, inputs, small_records=small_records)
    except BaseException:
        for item in inputs:
            if isinstance(item.data, _FrozenPinnedTensor):
                item.data.release()
        raise
    finally:
        if not use_zero_copy and pinned_pool is not None:
            for slot in borrowed_slots:
                pinned_pool.release(slot)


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
        out: dict[str | tuple[str, str], Any] = {
            t.name: to_torch_tensor(t) for t in step.tensors if t.tensor_class == tc
        }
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


__all__ = [
    "PinnedBufferPool",
    "from_torch_tensor",
    "ingest_torch_checkpoint",
    "ingest_torch_checkpoint_async",
    "read_torch_checkpoint",
    "read_torch_slice",
    "to_torch_tensor",
]

