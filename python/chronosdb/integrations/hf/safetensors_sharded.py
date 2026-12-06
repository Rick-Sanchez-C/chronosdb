"""Multi-shard Hugging Face `.safetensors` ingestion, export, and bounded-RAM averaging."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from ...io_safetensors import (
    _ST_TO_CHRONOS_DTYPE,
    _parse_safetensors_header_from_file,
    read_safetensors_raw,
    write_safetensors_raw,
)
from ...store import SeriesStore
from ...types import TensorInput, TensorOutput, TensorSpec, normalize_tensor_class
from .._distributed import atomic_write_bytes, atomic_write_json

HF_FILE_RECORD_PREFIX = "__hf_file__:"
HF_METADATA_RECORD_KEY = "__hf_safetensors_metadata__"
HF_INDEX_METADATA_KEY = "__hf_index_metadata__"
SAFETENSORS_METADATA_KEY = "__safetensors_metadata__"

_CHRONOS_DTYPE_BYTES: dict[str, int] = {
    chronos_dt: byte_size for chronos_dt, byte_size in _ST_TO_CHRONOS_DTYPE.values()
}
_SHARD_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTPE]?I?B?)\s*$", re.IGNORECASE)
_SHARD_SIZE_MULT: dict[str, int] = {
    "": 1,
    "B": 1,
    "KB": 1000,
    "KIB": 1024,
    "K": 1024,
    "MB": 1000**2,
    "MIB": 1024**2,
    "M": 1024**2,
    "GB": 1000**3,
    "GIB": 1024**3,
    "G": 1024**3,
    "TB": 1000**4,
    "TIB": 1024**4,
    "T": 1024**4,
}
_IGNORED_AUX_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
_WEIGHT_CLASS_PRIORITY: dict[str, int] = {"derived": 0, "master": 1, "buffer": 2}
_FLOAT_DTYPES = frozenset({"f64", "f32", "f16", "bf16"})


def parse_max_shard_size(size: int | str) -> int:
    """Parses Hugging Face `max_shard_size` specs such as `'5GB'`, `'500MB'`, `'2GiB'`, or ints."""
    if isinstance(size, bool):
        raise ValueError(f"invalid max_shard_size {size!r}")
    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"max_shard_size must be > 0, got {size}")
        return size
    match = _SHARD_SIZE_RE.match(size)
    if match is None:
        raise ValueError(f"invalid max_shard_size {size!r}")
    val = float(match.group(1))
    unit = (match.group(2) or "").upper()
    mult = _SHARD_SIZE_MULT.get(unit)
    if mult is None:
        raise ValueError(f"unsupported size unit {unit!r} in {size!r}")
    out = int(val * mult)
    if out <= 0:
        raise ValueError(f"max_shard_size must be > 0, got {size!r}")
    return out


def _safe_relpath_under(root: Path, rel: str) -> Path:
    """Resolves `rel` strictly inside `root`, rejecting absolute paths and `..` traversals."""
    if not rel or "\x00" in rel:
        raise ValueError(f"invalid relative path {rel!r}")
    norm = rel.replace("\\", "/")
    p = Path(norm)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"path traversal rejected for relative path {rel!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / p).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise ValueError(f"resolved path escapes target directory: {rel!r}")
    return candidate


def _discover_hf_shards(
    root: Path,
    *,
    index_filename: str,
) -> tuple[list[Path], dict[str, Any] | None]:
    idx_path = root / index_filename
    if idx_path.is_file():
        index_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = index_obj.get("weight_map")
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise ValueError(f"{idx_path} does not contain a valid non-empty 'weight_map'")
        ordered_files: list[str] = []
        seen: set[str] = set()
        for rel_fname in weight_map.values():
            fname = str(rel_fname)
            if fname not in seen:
                seen.add(fname)
                ordered_files.append(fname)
        shard_paths: list[Path] = []
        for fname in ordered_files:
            spath = _safe_relpath_under(root, fname)
            if not spath.is_file():
                raise FileNotFoundError(f"missing safetensors shard referenced by index: {spath}")
            shard_paths.append(spath)
        meta = index_obj.get("metadata")
        return shard_paths, dict(meta) if isinstance(meta, Mapping) else None

    for single_name in ("model.safetensors", "adapter_model.safetensors"):
        single = root / single_name
        if single.is_file():
            return [single], None

    shards = sorted(p for p in root.glob("*.safetensors") if p.is_file())
    if not shards:
        raise FileNotFoundError(
            f"no {index_filename!r} or '*.safetensors' files found in {root}"
        )
    return shards, None


def _collect_aux_hf_files(
    root: Path,
    *,
    index_filename: str,
    max_aux_file_bytes: int,
) -> dict[str, bytes]:
    records: dict[str, bytes] = {}
    root_resolved = root.resolve()
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.is_symlink() and not candidate.resolve().is_relative_to(root_resolved):
            continue
        rel = candidate.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        lower = rel_posix.lower()
        if rel_posix == index_filename or lower.endswith(".safetensors.index.json"):
            continue
        if lower.endswith(_IGNORED_AUX_SUFFIXES):
            continue
        if candidate.stat().st_size > max_aux_file_bytes:
            continue
        records[f"{HF_FILE_RECORD_PREFIX}{rel_posix}"] = candidate.read_bytes()
    return records


def ingest_hf_checkpoint_dir(
    store: SeriesStore,
    step_id: int,
    dir_path: str | PathLike[str],
    *,
    index_filename: str = "model.safetensors.index.json",
    class_resolver: Callable[[str], str] | None = None,
    extra_small_records: Mapping[str, bytes] | None = None,
    include_aux_files: bool = True,
    max_aux_file_bytes: int = 16 * 1024 * 1024,
) -> int:
    """Streams a single-file or multi-shard Hugging Face checkpoint directory into `SeriesStore`.

    Uses native Rust ``pread`` streaming (``ingest_multi_file_ranges``) so multi-shard models are
    ingested atomically into a single ChronosDB step in ``O(96 MiB)`` RAM while preserving configs,
    tokenizers, and ``model.safetensors`` headers bit-exactly.
    """
    root = Path(dir_path)
    if not root.is_dir():
        raise FileNotFoundError(f"HF checkpoint directory does not exist: {root}")

    shard_paths, index_meta = _discover_hf_shards(root, index_filename=index_filename)

    small_records: dict[str, bytes] = {}
    if include_aux_files:
        small_records.update(
            _collect_aux_hf_files(
                root,
                index_filename=index_filename,
                max_aux_file_bytes=max_aux_file_bytes,
            )
        )
    if index_meta:
        small_records[HF_INDEX_METADATA_KEY] = json.dumps(
            index_meta, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    if extra_small_records:
        small_records.update(extra_small_records)

    merged_st_meta: dict[str, str] = {}
    core: Any = getattr(store, "_core", None)
    if core is not None and callable(getattr(core, "ingest_multi_file_ranges", None)):
        entries: list[tuple[str, str, str, list[int], int, int, int]] = []
        seen_keys: set[tuple[str, str]] = set()
        for file_idx, spath in enumerate(shard_paths):
            file_size = spath.stat().st_size
            with spath.open("rb") as f:
                resolved, shard_meta = _parse_safetensors_header_from_file(
                    f, spath, file_size, class_resolver=class_resolver
                )
            merged_st_meta.update(shard_meta)
            for file_offset, byte_len, canonical_name, tc, chronos_dt, shape in resolved:
                key = (canonical_name, tc)
                if key in seen_keys:
                    raise ValueError(
                        f"duplicate tensor {key!r} across HF shards in {root} ({spath.name})"
                    )
                seen_keys.add(key)
                entries.append(
                    (canonical_name, tc, chronos_dt, shape, file_idx, file_offset, byte_len)
                )
        if merged_st_meta:
            meta_bytes = json.dumps(merged_st_meta, sort_keys=True).encode("utf-8")
            small_records.setdefault(SAFETENSORS_METADATA_KEY, meta_bytes)
            small_records.setdefault(HF_METADATA_RECORD_KEY, meta_bytes)
        small_items = list(small_records.items()) if small_records else None
        return int(core.ingest_multi_file_ranges(int(step_id), shard_paths, entries, small_items))

    all_inputs: list[TensorInput] = []
    for spath in shard_paths:
        inputs, shard_meta = read_safetensors_raw(spath, class_resolver=class_resolver)
        merged_st_meta.update(shard_meta)
        all_inputs.extend(inputs)
    if merged_st_meta:
        meta_bytes = json.dumps(merged_st_meta, sort_keys=True).encode("utf-8")
        small_records.setdefault(SAFETENSORS_METADATA_KEY, meta_bytes)
        small_records.setdefault(HF_METADATA_RECORD_KEY, meta_bytes)
    return store.ingest_step(int(step_id), all_inputs, small_records=small_records or None)


def _select_export_specs(
    specs: Sequence[TensorSpec],
    *,
    tensor_class: str | None,
) -> list[TensorSpec]:
    if tensor_class is not None:
        tc = normalize_tensor_class(tensor_class)
        selected = [s for s in specs if s.tensor_class == tc]
        return sorted(selected, key=lambda s: s.name)

    by_name: dict[str, TensorSpec] = {}
    for spec in specs:
        if spec.tensor_class not in _WEIGHT_CLASS_PRIORITY:
            continue
        cur = by_name.get(spec.name)
        if cur is None or _WEIGHT_CLASS_PRIORITY[spec.tensor_class] < _WEIGHT_CLASS_PRIORITY[cur.tensor_class]:
            by_name[spec.name] = spec
    if not by_name:
        for spec in specs:
            if spec.name not in by_name:
                by_name[spec.name] = spec
    return sorted(by_name.values(), key=lambda s: s.name)


def _spec_byte_len(spec: TensorSpec) -> int:
    elem_bytes = _CHRONOS_DTYPE_BYTES.get(spec.dtype)
    if elem_bytes is None:
        raise ValueError(f"unsupported dtype {spec.dtype!r} for tensor {spec.name!r}")
    return math.prod(spec.shape) * elem_bytes


def _pack_specs_into_shards(
    specs: Sequence[TensorSpec],
    max_shard_bytes: int,
) -> list[list[TensorSpec]]:
    shards: list[list[TensorSpec]] = []
    cur: list[TensorSpec] = []
    cur_bytes = 0
    for spec in specs:
        t_bytes = _spec_byte_len(spec)
        if cur and cur_bytes + t_bytes > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(spec)
        cur_bytes += t_bytes
    if cur or not shards:
        shards.append(cur)
    return shards


def _extract_safetensors_meta(smalls: Mapping[str, bytes], step_id: int) -> dict[str, str]:
    st_meta: dict[str, str] = {"chronosdb_step_id": str(int(step_id)), "format": "pt"}
    raw = smalls.get(HF_METADATA_RECORD_KEY) or smalls.get(SAFETENSORS_METADATA_KEY)
    if raw is not None:
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, Mapping):
            for k, v in parsed.items():
                st_meta[str(k)] = str(v)
    return st_meta


def _restore_aux_hf_files(out_dir: Path, smalls: Mapping[str, bytes]) -> list[Path]:
    written: list[Path] = []
    for key, payload in smalls.items():
        if not key.startswith(HF_FILE_RECORD_PREFIX):
            continue
        rel = key[len(HF_FILE_RECORD_PREFIX) :]
        if rel == "model.safetensors.index.json" or rel.lower().endswith(".safetensors.index.json"):
            continue
        dest_file = _safe_relpath_under(out_dir, rel)
        atomic_write_bytes(dest_file, payload)
        written.append(dest_file)
    return written


def export_hf_checkpoint(
    store: SeriesStore,
    step_id: int,
    out_dir: str | PathLike[str],
    *,
    max_shard_size: int | str = "5GB",
    tensor_class: str | None = None,
    restore_hf_files: bool = True,
) -> Path:
    """Exports `step_id` from `store` as single or sharded Hugging Face `.safetensors` files.

    Reads one shard at a time via ``store.list_step_tensors`` + ``store.read_tensors`` so peak
    host memory stays proportional to ``max_shard_size`` rather than the entire model size.
    """
    sid = int(step_id)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    max_bytes = parse_max_shard_size(max_shard_size)
    specs = _select_export_specs(store.list_step_tensors(sid), tensor_class=tensor_class)
    if not specs:
        raise ValueError(f"no tensors selected for HF export at step {sid}")
    shards = _pack_specs_into_shards(specs, max_bytes)
    smalls = store.read_small_records(sid)
    st_meta = _extract_safetensors_meta(smalls, sid)

    result_path: Path
    if len(shards) == 1:
        keys = [(s.name, s.tensor_class) for s in shards[0]]
        outputs = store.read_tensors(sid, keys)
        result_path = write_safetensors_raw(
            dest / "model.safetensors",
            {o.name: o for o in outputs},
            metadata=st_meta,
        )
    else:
        total_size = sum(_spec_byte_len(s) for s in specs)
        weight_map: dict[str, str] = {}
        n_shards = len(shards)
        for idx, shard_specs in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            outputs = store.read_tensors(sid, [(s.name, s.tensor_class) for s in shard_specs])
            write_safetensors_raw(
                dest / fname,
                {o.name: o for o in outputs},
                metadata=st_meta,
            )
            for s in shard_specs:
                weight_map[s.name] = fname

        index_meta: dict[str, Any] = {"total_size": total_size}
        raw_idx_meta = smalls.get(HF_INDEX_METADATA_KEY)
        if raw_idx_meta is not None:
            parsed_idx = json.loads(raw_idx_meta.decode("utf-8"))
            if isinstance(parsed_idx, Mapping):
                index_meta.update(parsed_idx)
                index_meta["total_size"] = total_size
        index_obj = {"metadata": index_meta, "weight_map": weight_map}
        result_path = atomic_write_json(dest / "model.safetensors.index.json", index_obj)

    if restore_hf_files:
        _restore_aux_hf_files(dest, smalls)
    return result_path


def _output_to_f64_numpy(out: TensorOutput) -> np.ndarray:
    if out.dtype == "bf16":
        u32 = out.array.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).astype(np.float64)
    return out.array.astype(np.float64)


def _f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def _f64_to_tensor_input(
    name: str,
    arr_f64: np.ndarray,
    *,
    dtype: str,
    tensor_class: str,
) -> TensorInput:
    if dtype == "bf16":
        u16 = _f32_to_bf16_u16_rne(arr_f64.astype(np.float32))
        return TensorInput(name, u16, tensor_class=tensor_class, dtype="bf16", shape=u16.shape)
    np_dt_map = {"f64": np.float64, "f32": np.float32, "f16": np.float16}
    np_dt = np_dt_map.get(dtype)
    if np_dt is None:
        raise ValueError(f"unsupported floating dtype {dtype!r} for averaging")
    arr = np.ascontiguousarray(arr_f64.astype(np_dt))
    return TensorInput(name, arr, tensor_class=tensor_class, dtype=dtype, shape=arr.shape)


def average_steps_to_hf(
    store: SeriesStore,
    step_ids: Sequence[int],
    out_dir: str | PathLike[str],
    *,
    weights: Sequence[float] | None = None,
    max_shard_size: int | str = "5GB",
    tensor_class: str | None = None,
    restore_hf_files: bool = True,
    config_step_id: int | None = None,
) -> Path:
    """Computes an exact `f64` weighted checkpoint average directly to sharded HF `.safetensors`.

    Streams one shard at a time and one tensor key across `step_ids` per accumulator, bounding RAM
    to ``O(max_shard_size + len(step_ids) * largest_tensor)`` regardless of model size.
    """
    if not step_ids:
        raise ValueError("step_ids must not be empty")
    sids = [int(s) for s in step_ids]
    if weights is None:
        norm_w = [1.0 / len(sids)] * len(sids)
    else:
        if len(weights) != len(sids):
            raise ValueError(f"weights len {len(weights)} != step_ids len {len(sids)}")
        w_sum = float(sum(float(w) for w in weights))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError(f"weights sum must be positive finite, got {w_sum}")
        norm_w = [float(w) / w_sum for w in weights]

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    max_bytes = parse_max_shard_size(max_shard_size)

    specs = _select_export_specs(store.list_step_tensors(sids[0]), tensor_class=tensor_class)
    if not specs:
        raise ValueError(f"no tensors selected for HF averaging at step {sids[0]}")
    shards = _pack_specs_into_shards(specs, max_bytes)

    meta_sid = sids[-1] if config_step_id is None else int(config_step_id)
    smalls = store.read_small_records(meta_sid)
    st_meta = _extract_safetensors_meta(smalls, sids[-1])
    st_meta["chronosdb_averaged_steps"] = json.dumps(sids)

    def _compute_shard_inputs(shard_specs: Sequence[TensorSpec]) -> dict[str, TensorInput]:
        out_map: dict[str, TensorInput] = {}
        for spec in shard_specs:
            key = [(spec.name, spec.tensor_class)]
            if spec.dtype not in _FLOAT_DTYPES:
                last_out = store.read_tensors(sids[-1], key)[0]
                out_map[spec.name] = TensorInput(
                    spec.name,
                    np.ascontiguousarray(last_out.array),
                    tensor_class=spec.tensor_class,
                    dtype=last_out.dtype,
                    shape=last_out.shape,
                )
                continue

            acc: np.ndarray | None = None
            for sid, w in zip(sids, norm_w, strict=True):
                t_out = store.read_tensors(sid, key)[0]
                term = _output_to_f64_numpy(t_out) * w
                acc = term if acc is None else (acc + term)
            assert acc is not None
            out_map[spec.name] = _f64_to_tensor_input(
                spec.name,
                acc,
                dtype=spec.dtype,
                tensor_class=spec.tensor_class,
            )
        return out_map

    result_path: Path
    if len(shards) == 1:
        shard_inputs = _compute_shard_inputs(shards[0])
        result_path = write_safetensors_raw(
            dest / "model.safetensors",
            shard_inputs,
            metadata=st_meta,
        )
    else:
        total_size = sum(_spec_byte_len(s) for s in specs)
        weight_map: dict[str, str] = {}
        n_shards = len(shards)
        for idx, shard_specs in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            shard_inputs = _compute_shard_inputs(shard_specs)
            write_safetensors_raw(dest / fname, shard_inputs, metadata=st_meta)
            for s in shard_specs:
                weight_map[s.name] = fname
        index_obj = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        result_path = atomic_write_json(dest / "model.safetensors.index.json", index_obj)

    if restore_hf_files:
        _restore_aux_hf_files(dest, smalls)
    return result_path


__all__ = [
    "HF_FILE_RECORD_PREFIX",
    "HF_INDEX_METADATA_KEY",
    "HF_METADATA_RECORD_KEY",
    "average_steps_to_hf",
    "export_hf_checkpoint",
    "ingest_hf_checkpoint_dir",
    "parse_max_shard_size",
]
