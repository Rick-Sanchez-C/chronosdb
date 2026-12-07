"""Canonical tensor classification (`master`/`derived`/`m`/`v`/`buffer`) & reversible FQN mapping."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from ..types import TensorOutput, normalize_tensor_class

FQN_MAP_RECORD_KEY = "__chronos_fqn_map__"
EXT_DTYPES_RECORD_KEY = "__chronos_ext_dtypes__"

_EXT_FP8_ATTRS = (
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
)

_MEGATRON_MAIN_PARAM_RE = re.compile(
    r"^(?:app\.)?(?:optimizer\.|optim\.)?(?:fp32_from_fp16_params|fp32_from_bf16_params|main_params?)\.(.+)$"
)
_OPTIM_EXP_AVG_RE = re.compile(
    r"^(?:app\.)?(?:optim(?:izer)?\.)(?:state\.)?(.+?)\.exp_avg$"
)
_OPTIM_EXP_AVG_SQ_RE = re.compile(
    r"^(?:app\.)?(?:optim(?:izer)?\.)(?:state\.)?(.+?)\.(?:exp_avg_sq|square_avg)$"
)
_OPTIM_MOMENTUM_BUF_RE = re.compile(
    r"^(?:app\.)?(?:optim(?:izer)?\.)(?:state\.)?(.+?)\.momentum_buffer$"
)
_OPTIM_STEP_RE = re.compile(
    r"^(?:app\.)?(?:optim(?:izer)?\.)(?:state\.)?(.+?)\.step$"
)


@dataclass(frozen=True, slots=True)
class TensorClassification:
    """Mapping between an ecosystem FQN and a ChronosDB `(name, tensor_class)` pair."""

    canonical_name: str
    tensor_class: str
    original_fqn: str
    ext_dtype: str | None = None


class TensorClassifier(Protocol):
    """Protocol for framework-specific `(fqn, tensor)` -> `(canonical_name, tensor_class)` classification."""

    def classify_batch(
        self,
        items: Iterable[tuple[str, Any]],
        *,
        buffer_names: set[str] | None = None,
    ) -> dict[str, TensorClassification]: ...


def detect_ext_dtype_name(tensor: Any) -> str | None:
    """Returns a canonical torch FP8 dtype attribute name if `tensor` uses an extended 8-bit float dtype."""
    import torch

    dt = getattr(tensor, "dtype", None)
    if dt is None:
        return None
    for attr in _EXT_FP8_ATTRS:
        tdt = getattr(torch, attr, None)
        if tdt is not None and dt == tdt:
            return attr
    return None


def torch_tensor_to_chronos_view(tensor: Any) -> tuple[Any, str | None]:
    """Returns `(storage_tensor, ext_dtype_name)` preserving FP8 bit patterns via `uint8` views."""
    import torch

    ext_dt = detect_ext_dtype_name(tensor)
    if ext_dt is not None:
        return tensor.detach().contiguous().view(torch.uint8), ext_dt
    return tensor, None


def chronos_output_to_torch(out: TensorOutput, ext_dtype: str | None = None) -> Any:
    """Converts a `TensorOutput` back to `torch.Tensor`, restoring any FP8 `ext_dtype` bit-exactly."""
    t = out.to_torch()
    if ext_dtype is not None:
        import torch

        target_dt = getattr(torch, ext_dtype, None)
        if target_dt is None:
            raise ValueError(f"current PyTorch build does not support extended dtype {ext_dtype!r}")
        return t.view(target_dt)
    return t


def _strip_model_prefix(fqn: str) -> str:
    cur = fqn
    while True:
        changed = False
        for prefix in ("app.model.", "model.", "module."):
            if cur.startswith(prefix):
                cur = cur[len(prefix) :]
                changed = True
                break
        if not changed:
            return cur


def _is_fp32_tensor(tensor: Any) -> bool:
    import torch

    return getattr(tensor, "dtype", None) == torch.float32


def _is_low_prec_float(tensor: Any) -> bool:
    import torch

    return getattr(tensor, "dtype", None) in (torch.bfloat16, torch.float16)


def _tensor_shape(tensor: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in getattr(tensor, "shape", ()))


class DefaultFrameworkClassifier:
    """Classifies DCP, FSDP2, Megatron-Core, and Hugging Face tensors into ChronosDB semantic classes.

    Ensures matching `fp32` master weights and `bf16`/`fp16` compute weights share the same
    `canonical_name` so ChronosDB's `DERIVED_RNE` and `TensorSummary` (`CKSU`) activate cleanly.
    """

    def __init__(
        self,
        *,
        buffer_names: set[str] | None = None,
        prefer_derived_for_low_prec: bool = False,
    ) -> None:
        self._default_buffers: set[str] = set()
        if buffer_names:
            for b in buffer_names:
                self._default_buffers.add(b)
                self._default_buffers.add(_strip_model_prefix(b))
        self._prefer_derived = prefer_derived_for_low_prec

    def _classify_single(
        self,
        fqn: str,
        tensor: Any,
        *,
        buffer_set: set[str],
        fp32_master_shapes: Mapping[str, tuple[int, ...]],
    ) -> tuple[str, str]:
        stripped = _strip_model_prefix(fqn)

        if fqn in buffer_set or stripped in buffer_set or fqn.startswith("buffer:"):
            clean = _strip_model_prefix(fqn[len("buffer:") :]) if fqn.startswith("buffer:") else stripped
            return clean, "buffer"
        if fqn.startswith("master:"):
            return _strip_model_prefix(fqn[len("master:") :]), "master"
        if fqn.startswith("derived:"):
            return _strip_model_prefix(fqn[len("derived:") :]), "derived"
        if fqn.startswith("m:"):
            return _strip_model_prefix(fqn[len("m:") :]), "m"
        if fqn.startswith("v:"):
            return _strip_model_prefix(fqn[len("v:") :]), "v"

        m_main = _MEGATRON_MAIN_PARAM_RE.match(fqn)
        if m_main is not None:
            return _strip_model_prefix(m_main.group(1)), "master"

        m_exp = _OPTIM_EXP_AVG_RE.match(fqn)
        if m_exp is not None:
            return _strip_model_prefix(m_exp.group(1)), "m"

        m_mom = _OPTIM_MOMENTUM_BUF_RE.match(fqn)
        if m_mom is not None:
            return _strip_model_prefix(m_mom.group(1)), "m"

        m_exp_sq = _OPTIM_EXP_AVG_SQ_RE.match(fqn)
        if m_exp_sq is not None:
            return _strip_model_prefix(m_exp_sq.group(1)), "v"

        m_step = _OPTIM_STEP_RE.match(fqn)
        if m_step is not None:
            return f"{_strip_model_prefix(m_step.group(1))}.__optim_step", "buffer"

        shape = _tensor_shape(tensor)
        if _is_low_prec_float(tensor):
            if stripped in fp32_master_shapes and fp32_master_shapes[stripped] == shape:
                return stripped, "derived"
            if self._prefer_derived:
                return stripped, "derived"

        return stripped, "master"

    def classify_batch(
        self,
        items: Iterable[tuple[str, Any]],
        *,
        buffer_names: set[str] | None = None,
    ) -> dict[str, TensorClassification]:
        materialized = list(items)
        buffer_set = set(self._default_buffers)
        if buffer_names:
            for b in buffer_names:
                buffer_set.add(b)
                buffer_set.add(_strip_model_prefix(b))

        # Pass 1: discover explicit fp32 master parameters (e.g. Megatron fp32_from_fp16_params or master:*)
        fp32_master_shapes: dict[str, tuple[int, ...]] = {}
        for fqn, tensor in materialized:
            if not _is_fp32_tensor(tensor):
                continue
            m_main = _MEGATRON_MAIN_PARAM_RE.match(fqn)
            if m_main is not None:
                fp32_master_shapes[_strip_model_prefix(m_main.group(1))] = _tensor_shape(tensor)
            elif fqn.startswith("master:"):
                fp32_master_shapes[_strip_model_prefix(fqn[len("master:") :])] = _tensor_shape(tensor)

        # Pass 2: assign (canonical_name, tensor_class) while guaranteeing uniqueness
        used_keys: set[tuple[str, str]] = set()
        result: dict[str, TensorClassification] = {}
        for fqn, tensor in materialized:
            base_name, tc = self._classify_single(
                fqn,
                tensor,
                buffer_set=buffer_set,
                fp32_master_shapes=fp32_master_shapes,
            )
            tc = normalize_tensor_class(tc)
            cand = base_name
            if not cand:
                cand = f"__unnamed_{len(used_keys)}"
            suffix = 1
            while (cand, tc) in used_keys:
                cand = f"{base_name}__dup{suffix}"
                suffix += 1
            used_keys.add((cand, tc))
            ext_dt = detect_ext_dtype_name(tensor)
            result[fqn] = TensorClassification(
                canonical_name=cand,
                tensor_class=tc,
                original_fqn=fqn,
                ext_dtype=ext_dt,
            )
        return result


def encode_fqn_map_records(
    classifications: Mapping[str, TensorClassification],
) -> dict[str, bytes]:
    """Serializes FQN <-> `(canonical_name, tensor_class)` and extended dtype tables to JSON bytes."""
    fqn_map = {
        fqn: [cls.canonical_name, cls.tensor_class]
        for fqn, cls in classifications.items()
    }
    records: dict[str, bytes] = {
        FQN_MAP_RECORD_KEY: json.dumps(fqn_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    }
    ext_map = {
        f"{cls.tensor_class}:{cls.canonical_name}": cls.ext_dtype
        for cls in classifications.values()
        if cls.ext_dtype is not None
    }
    if ext_map:
        records[EXT_DTYPES_RECORD_KEY] = json.dumps(
            ext_map, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    return records


def decode_fqn_map_records(
    small_records: Mapping[str, bytes],
) -> tuple[dict[str, tuple[str, str]], dict[tuple[str, str], str]]:
    """Decodes FQN map and extended dtype metadata from `small_records`."""
    fqn_map: dict[str, tuple[str, str]] = {}
    if FQN_MAP_RECORD_KEY in small_records:
        raw = json.loads(small_records[FQN_MAP_RECORD_KEY].decode("utf-8"))
        for fqn, pair in raw.items():
            fqn_map[str(fqn)] = (str(pair[0]), normalize_tensor_class(str(pair[1])))

    ext_dtypes: dict[tuple[str, str], str] = {}
    if EXT_DTYPES_RECORD_KEY in small_records:
        raw_ext = json.loads(small_records[EXT_DTYPES_RECORD_KEY].decode("utf-8"))
        for key, dt_name in raw_ext.items():
            tc, canonical_name = str(key).split(":", 1)
            ext_dtypes[(canonical_name, normalize_tensor_class(tc))] = str(dt_name)
    return fqn_map, ext_dtypes
