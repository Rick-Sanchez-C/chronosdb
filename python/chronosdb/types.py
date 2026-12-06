"""Typed Python containers for ChronosDB v2 tensors, views, summaries, and reports."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

TensorBuffer = bytes | bytearray | memoryview | np.ndarray

_NUMPY_DTYPE_TO_CHRONOS: dict[str, str] = {
    "float32": "f32",
    "float16": "f16",
    "float64": "f64",
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "uint32": "u32",
    "int64": "i64",
    "uint64": "u64",
    "bool": "bool",
}

_VALID_TENSOR_CLASSES = frozenset({"master", "derived", "m", "v", "buffer"})

_VIEW_DTYPE_BITS: dict[str, int] = {
    "f32": 1 << 0,
    "float32": 1 << 0,
    "bf16": 1 << 1,
    "bfloat16": 1 << 1,
    "f16": 1 << 2,
    "float16": 1 << 2,
}


def normalize_tensor_class(tensor_class: str) -> str:
    tc = tensor_class.strip().lower()
    if tc not in _VALID_TENSOR_CLASSES:
        raise ValueError(
            f"unknown tensor_class {tensor_class!r}; expected one of {sorted(_VALID_TENSOR_CLASSES)}"
        )
    return tc


@dataclass(slots=True)
class ViewConfig:
    """Configuration for controlled-lossy `float32` weight views (`PB-v2-02`)."""

    enabled: bool = True
    block_elems: int = 65_536
    view_keyframe: int = 16
    zstd_level: int = 1
    tau_f32: float = 1e-3
    tau_bf16: float = 5e-3
    tau_f16: float = 1e-3
    dtypes: tuple[str, ...] = ("f32",)
    tau: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.tau is not None:
            t = float(self.tau)
            self.tau_f32 = t
            self.tau_bf16 = t
            self.tau_f16 = t
        normalized: list[str] = []
        for dt in self.dtypes:
            key = dt.strip().lower()
            if key not in _VIEW_DTYPE_BITS:
                raise ValueError(
                    f"unsupported ViewConfig dtype {dt!r}; expected f32, bf16, or f16"
                )
            canonical = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}.get(key, key)
            if canonical not in normalized:
                normalized.append(canonical)
        self.dtypes = tuple(normalized)

    def dtype_mask(self) -> int:
        mask = 0
        for dt in self.dtypes:
            mask |= _VIEW_DTYPE_BITS[dt.strip().lower()]
        return mask

    @classmethod
    def from_raw_dict(cls, d: dict[str, Any]) -> ViewConfig:
        mask = int(d["dtype_mask"])
        dtypes = tuple(
            dt
            for dt, bit in (("f32", 1 << 0), ("bf16", 1 << 1), ("f16", 1 << 2))
            if (mask & bit) != 0
        )
        return cls(
            enabled=bool(d["enabled"]),
            block_elems=int(d["block_elems"]),
            view_keyframe=int(d["view_keyframe"]),
            zstd_level=int(d["zstd_level"]),
            tau_f32=float(d["tau_f32"]),
            tau_bf16=float(d["tau_bf16"]),
            tau_f16=float(d["tau_f16"]),
            dtypes=dtypes,
        )


def _float_eq_nan_aware(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


@dataclass(slots=True)
class TensorSummary:
    """Exact `f64` per-tensor per-step summary (`SU-01`..`SU-04`, `PB-v2-02`)."""

    step_id: int
    tensor_name: str
    tensor_id: int
    w_norm: float
    m_norm: float
    m_absmax: float
    v_min: float
    v_max: float
    v_hist: np.ndarray
    v_zeros: int
    upd_norm: float
    upd_ref_step: int | None
    upd_ratio: float
    nonfinite: int
    has_neg_v: bool
    has_m: bool = True
    has_v: bool = True
    has_upd_ref: bool = True

    def quantile(self, p: float) -> float:
        """Computes approximate `v` quantile `p in [0.0, 1.0]` returning bucket lower bound `2^(i - 56)`."""
        if not self.has_v or not math.isfinite(p) or p < 0.0 or p > 1.0:
            return float("nan")
        total = int(self.v_zeros) + int(np.sum(self.v_hist, dtype=np.uint64))
        if total == 0:
            return float("nan")
        rank = min(int(math.floor(p * (total - 1))), total - 1)
        acc = int(self.v_zeros)
        if rank < acc:
            return 0.0
        for i in range(64):
            acc += int(self.v_hist[i])
            if acc > rank:
                return float(2.0 ** (i - 56))
        return float(2.0 ** (63 - 56))

    @property
    def p1(self) -> float:
        return self.quantile(0.01)

    @property
    def p50(self) -> float:
        return self.quantile(0.50)

    @property
    def p99(self) -> float:
        return self.quantile(0.99)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TensorSummary):
            return NotImplemented
        return (
            self.step_id == other.step_id
            and self.tensor_name == other.tensor_name
            and self.tensor_id == other.tensor_id
            and _float_eq_nan_aware(self.w_norm, other.w_norm)
            and _float_eq_nan_aware(self.m_norm, other.m_norm)
            and _float_eq_nan_aware(self.m_absmax, other.m_absmax)
            and _float_eq_nan_aware(self.v_min, other.v_min)
            and _float_eq_nan_aware(self.v_max, other.v_max)
            and self.v_zeros == other.v_zeros
            and _float_eq_nan_aware(self.upd_norm, other.upd_norm)
            and self.upd_ref_step == other.upd_ref_step
            and _float_eq_nan_aware(self.upd_ratio, other.upd_ratio)
            and self.nonfinite == other.nonfinite
            and self.has_neg_v == other.has_neg_v
            and self.has_m == other.has_m
            and self.has_v == other.has_v
            and self.has_upd_ref == other.has_upd_ref
            and np.array_equal(self.v_hist, other.v_hist)
        )

    @classmethod
    def from_raw_dict(cls, tensor_name: str, d: dict[str, Any]) -> TensorSummary:
        return cls(
            step_id=int(d["step_id"]),
            tensor_name=tensor_name,
            tensor_id=int(d["tensor_id"]),
            w_norm=float(d["w_norm"]),
            m_norm=float(d["m_norm"]),
            m_absmax=float(d["m_absmax"]),
            v_min=float(d["v_min"]),
            v_max=float(d["v_max"]),
            v_hist=np.asarray(d["v_hist"], dtype=np.uint32),
            v_zeros=int(d["v_zeros"]),
            upd_norm=float(d["upd_norm"]),
            upd_ref_step=None if d["upd_ref_step"] is None else int(d["upd_ref_step"]),
            upd_ratio=float(d["upd_ratio"]),
            nonfinite=int(d["nonfinite"]),
            has_neg_v=bool(d["has_neg_v"]),
            has_m=bool(d["has_m"]),
            has_v=bool(d["has_v"]),
            has_upd_ref=bool(d["has_upd_ref"]),
        )


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Registered schema entry for a tensor in a ChronosDB series."""

    name: str
    tensor_class: str = "master"
    dtype: str = "f32"
    shape: tuple[int, ...] = ()

    def as_tuple(self) -> tuple[str, str, str, list[int]]:
        return (
            self.name,
            normalize_tensor_class(self.tensor_class),
            self.dtype,
            [int(d) for d in self.shape],
        )


class TensorInput:
    """Validated tensor payload ready for ingestion into ChronosDB.

    Supports NumPy arrays, raw byte buffers (`bytes`, `bytearray`, `memoryview`),
    and PyTorch tensors without lossy `bfloat16 -> float32` conversion (`PB-v2-03`).
    """

    __slots__ = ("name", "tensor_class", "dtype", "shape", "data")

    def __init__(
        self,
        name: str,
        data: Any,
        tensor_class: str = "master",
        dtype: str | None = None,
        shape: Sequence[int] | None = None,
    ) -> None:
        if not name:
            raise ValueError("tensor name cannot be empty")
        self.name = name
        self.tensor_class = normalize_tensor_class(tensor_class)

        if isinstance(data, np.ndarray):
            if data.dtype.byteorder == ">":
                raise ValueError(
                    "big-endian NumPy arrays ('>') are unsupported; convert to little-endian first"
                )
            if not data.flags.c_contiguous:
                raise ValueError(
                    f"NumPy array for {name!r} must be C-contiguous (call np.ascontiguousarray first)"
                )
            inferred_dt = _NUMPY_DTYPE_TO_CHRONOS.get(data.dtype.name)
            if inferred_dt is None and dtype is None:
                raise ValueError(f"unsupported NumPy dtype {data.dtype!r} for {name!r}")
            if dtype is None:
                self.dtype = inferred_dt  # type: ignore[assignment]
            else:
                dt_norm = dtype.strip().lower()
                dt_alias = {
                    "float32": "f32",
                    "bfloat16": "bf16",
                    "float16": "f16",
                    "float64": "f64",
                    "int8": "i8",
                    "uint8": "u8",
                    "int16": "i16",
                    "uint16": "u16",
                    "int32": "i32",
                    "uint32": "u32",
                    "int64": "i64",
                    "uint64": "u64",
                    "bool_": "bool",
                }.get(dt_norm, dt_norm)
                if dt_alias == "bf16":
                    if data.dtype != np.uint16:
                        raise ValueError(
                            f"bf16 NumPy input for {name!r} must use uint16 storage, got {data.dtype}"
                        )
                    self.dtype = "bf16"
                elif inferred_dt != dt_alias:
                    raise ValueError(
                        f"dtype override {dtype!r} incompatible with NumPy dtype {data.dtype} for {name!r}"
                    )
                else:
                    self.dtype = dt_alias
            self.shape = tuple(int(d) for d in (data.shape if shape is None else shape))
            self.data = data
            return

        if hasattr(data, "detach") and hasattr(data, "cpu") and hasattr(data, "contiguous"):
            from .adapters import from_torch_tensor

            converted = from_torch_tensor(name, data, tensor_class=self.tensor_class)
            if dtype is not None:
                dt_norm = dtype.strip().lower()
                dt_alias = {
                    "float32": "f32",
                    "bfloat16": "bf16",
                    "float16": "f16",
                    "float64": "f64",
                    "int8": "i8",
                    "uint8": "u8",
                    "int16": "i16",
                    "uint16": "u16",
                    "int32": "i32",
                    "uint32": "u32",
                    "int64": "i64",
                    "uint64": "u64",
                    "bool_": "bool",
                }.get(dt_norm, dt_norm)
                if dt_alias != converted.dtype:
                    raise ValueError(
                        f"dtype override {dtype!r} incompatible with torch dtype {data.dtype!r} for {name!r}"
                    )
            self.dtype = converted.dtype
            self.shape = converted.shape if shape is None else tuple(int(d) for d in shape)
            self.data = converted.data
            return

        if isinstance(data, (bytes, bytearray, memoryview)):
            if dtype is None or shape is None:
                raise ValueError(
                    f"raw byte buffer for {name!r} requires explicit dtype and shape"
                )
            self.dtype = dtype.strip().lower()
            self.shape = tuple(int(d) for d in shape)
            self.data = data
            return

        raise TypeError(
            f"unsupported tensor data type {type(data)!r}; expected numpy.ndarray, torch.Tensor, bytes, bytearray, or memoryview"
        )

    def as_raw_tuple(self) -> tuple[str, str, str, list[int], Any]:
        return (self.name, self.tensor_class, self.dtype, list(self.shape), self.data)


@dataclass(slots=True)
class TensorOutput:
    """Decoded tensor returned by `SeriesStore` exact reads (`PB-v2-03`)."""

    name: str
    tensor_class: str
    dtype: str
    shape: tuple[int, ...]
    array: np.ndarray

    def raw_bytes(self) -> bytes:
        return self.array.tobytes(order="C")

    def to_torch(self):
        from .adapters import to_torch_tensor

        return to_torch_tensor(self)


@dataclass(slots=True)
class StepData:
    """Complete reconstructed checkpoint step (`tensors` + `small_records`)."""

    step_id: int
    tensors: list[TensorOutput]
    small_records: dict[str, bytes]

    def get(self, name: str, tensor_class: str = "master") -> TensorOutput:
        tc = normalize_tensor_class(tensor_class)
        for t in self.tensors:
            if t.name == name and t.tensor_class == tc:
                return t
        raise KeyError((name, tc))

    def by_class(self, tensor_class: str) -> dict[str, TensorOutput]:
        tc = normalize_tensor_class(tensor_class)
        return {t.name: t for t in self.tensors if t.tensor_class == tc}

    def as_dict(self, *, tensor_class: str | None = None) -> dict[str, TensorOutput]:
        items = self.tensors
        if tensor_class is not None:
            tc = normalize_tensor_class(tensor_class)
            items = [t for t in items if t.tensor_class == tc]
            return {t.name: t for t in items}
        return _keyed_tensor_dict(items)


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """Result of full `CRC32C` + `xxh3_64` integrity verification across a v2 store."""

    n_segments: int
    n_wal_steps: int
    n_steps: int
    verified_summaries: int
    verified_views: int
    verified_blocks: int
    verified_smalls: int

    @property
    def verified_records(self) -> int:
        return (
            self.verified_summaries
            + self.verified_views
            + self.verified_blocks
            + self.verified_smalls
        )


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Crash recovery diagnostics emitted by `SeriesStore.open_recover`."""

    used_prev_manifest: bool
    recovered_wal_steps: int
    deduplicated_wal_steps: int
    truncated_wal_tail_bytes: int
    cleaned_temp_files: int


@dataclass(frozen=True, slots=True)
class PruneReport:
    """Summary returned by `SeriesStore.prune_steps` after step rotation and delta rebasing."""

    kept_steps: int
    removed_steps: int
    rebased_blocks: int
    rebased_views: int
    rewritten_segments: int
    removed_segments: int
    bytes_rewritten: int
    bytes_reclaimed: int


@dataclass(frozen=True, slots=True)
class AverageReport:
    """Summary returned by `SeriesStore.average_steps` after streaming merge."""

    n_steps: int
    n_tensors: int
    output_bytes: int


def _keyed_tensor_dict(tensors: Sequence[TensorOutput]) -> dict[str, TensorOutput]:
    counts: dict[str, int] = {}
    for t in tensors:
        counts[t.name] = counts.get(t.name, 0) + 1
    out: dict[str, TensorOutput] = {}
    for t in tensors:
        base_key = t.name if counts[t.name] == 1 else f"{t.tensor_class}:{t.name}"
        key = base_key
        suffix = 1
        while key in out:
            key = f"{base_key}#{suffix}"
            suffix += 1
        out[key] = t
    return out
