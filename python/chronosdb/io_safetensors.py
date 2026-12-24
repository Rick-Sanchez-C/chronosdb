"""Bit-exact `.safetensors` ingestion and export helpers (`PB-03`).

Reads and writes raw `.safetensors` byte slices directly without casting
`BF16` through `float32`, preserving every bit pattern (`memcmp == 0`).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import struct
import sys
import threading
from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .types import StepData, TensorInput, TensorOutput, normalize_tensor_class

_WEIGHT_TENSOR_CLASSES = frozenset({"master", "derived", "buffer"})
_EXT_DTYPES_RECORD_KEY = "__chronos_ext_dtypes__"

_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

_ST_TO_CHRONOS_DTYPE: dict[str, tuple[str, int]] = {
    "F32": ("f32", 4),
    "BF16": ("bf16", 2),
    "F16": ("f16", 2),
    "F64": ("f64", 8),
    "I8": ("i8", 1),
    "U8": ("u8", 1),
    "I16": ("i16", 2),
    "U16": ("u16", 2),
    "I32": ("i32", 4),
    "U32": ("u32", 4),
    "I64": ("i64", 8),
    "U64": ("u64", 8),
    "BOOL": ("bool", 1),
}

_EXT_ST_TO_TORCH_DTYPE: dict[str, str] = {
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}

_TORCH_EXT_TO_ST_DTYPE: dict[str, str] = {
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
    "F8_E4M3": "F8_E4M3",
    "F8_E5M2": "F8_E5M2",
}

_CHRONOS_TO_ST_DTYPE: dict[str, str] = {
    chronos_dt: st_dt for st_dt, (chronos_dt, _) in _ST_TO_CHRONOS_DTYPE.items()
}


def default_class_resolver(name: str) -> str:
    """Default class inference from tensor naming conventions (`master`, `derived`, `m`, `v`, `buffer`)."""
    if name.startswith("derived:") or name.startswith("derived.") or name.endswith(".bf16"):
        return "derived"
    if name.startswith("m:") or name.startswith("m.") or ".exp_avg." in name or name.endswith(".exp_avg"):
        return "m"
    if name.startswith("v:") or name.startswith("v.") or ".exp_avg_sq." in name or name.endswith(".exp_avg_sq"):
        return "v"
    if name.startswith("buffer:") or name.startswith("buffer.") or name.endswith(".buffer"):
        return "buffer"
    return "master"


def _strip_class_prefix(name: str) -> str:
    for prefix in ("master:", "derived:", "m:", "v:", "buffer:"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _parse_safetensors_header_from_file(
    f: Any,
    file_path: Path,
    file_size: int,
    *,
    class_resolver: Callable[[str], str] | None = None,
    ext_dtypes_out: dict[tuple[str, str], str] | None = None,
) -> tuple[list[tuple[int, int, str, str, str, list[int]]], dict[str, str]]:
    if file_size < 8:
        raise ValueError(f"truncated safetensors file {file_path} ({file_size} bytes)")
    resolver = class_resolver or default_class_resolver
    header_len = struct.unpack("<Q", f.read(8))[0]
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"invalid safetensors header length {header_len}")
    if 8 + header_len > file_size:
        raise ValueError(f"safetensors header overflows file size ({file_path})")
    try:
        header = json.loads(f.read(header_len).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid safetensors UTF-8/JSON header in {file_path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header root must be a JSON object in {file_path}")
    data_base = 8 + header_len

    metadata: dict[str, str] = {}
    parsed_entries: list[tuple[int, int, str, str, str | None, list[int]]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            if isinstance(meta, dict):
                metadata = {str(k): str(v) for k, v in meta.items()}
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"safetensors entry for {name!r} must be a dict")
        if "dtype" not in meta or "shape" not in meta or "data_offsets" not in meta:
            raise ValueError(f"safetensors entry for {name!r} missing required keys")
        st_dt = meta["dtype"]
        if not isinstance(st_dt, str):
            raise ValueError(f"safetensors dtype for {name!r} must be a string")
        ext_torch_dt = _EXT_ST_TO_TORCH_DTYPE.get(st_dt)
        if ext_torch_dt is not None:
            chronos_dt, elem_size = "u8", 1
        else:
            dt_info = _ST_TO_CHRONOS_DTYPE.get(st_dt)
            if dt_info is None:
                raise ValueError(f"unsupported safetensors dtype {st_dt!r} for {name!r}")
            chronos_dt, elem_size = dt_info

        raw_shape = meta["shape"]
        if not isinstance(raw_shape, list) or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in raw_shape
        ):
            raise ValueError(f"invalid safetensors shape {raw_shape!r} for {name!r}")
        shape = [int(d) for d in raw_shape]

        raw_offsets = meta["data_offsets"]
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or any(not isinstance(x, int) or isinstance(x, bool) for x in raw_offsets)
        ):
            raise ValueError(f"invalid safetensors data_offsets {raw_offsets!r} for {name!r}")
        start, end = int(raw_offsets[0]), int(raw_offsets[1])
        if start < 0 or end < start or data_base + end > file_size:
            raise ValueError(
                f"invalid safetensors data_offsets [{start}, {end}] for {name!r}"
            )
        n_elems = 1
        for d in shape:
            n_elems *= d
        if end - start != n_elems * elem_size:
            raise ValueError(
                f"safetensors byte length {end - start} != shape {shape} * {elem_size} for {name!r}"
            )
        parsed_entries.append((start, end, str(name), chronos_dt, ext_torch_dt, shape))

    # Reject overlapping tensor spans in data section (`M3`)
    spans = sorted((s, e, nm) for s, e, nm, _, _, _ in parsed_entries)
    for idx in range(1, len(spans)):
        prev_s, prev_e, prev_nm = spans[idx - 1]
        cur_s, _, cur_nm = spans[idx]
        if prev_e > cur_s:
            raise ValueError(
                f"overlapping safetensors data_offsets between {prev_nm!r} ([{prev_s},{prev_e}]) and {cur_nm!r} (starts at {cur_s})"
            )

    resolved: list[tuple[int, int, str, str, str, list[int]]] = []
    for start, end, raw_name, chronos_dt, ext_torch_dt, shape in parsed_entries:
        tc = normalize_tensor_class(resolver(raw_name))
        canonical_name = _strip_class_prefix(raw_name) if class_resolver is None else raw_name
        if ext_torch_dt is not None and ext_dtypes_out is not None:
            ext_dtypes_out[(canonical_name, tc)] = ext_torch_dt
        resolved.append((data_base + start, end - start, canonical_name, tc, chronos_dt, shape))
    return resolved, metadata


def read_safetensors_raw(
    path: str | PathLike[str],
    *,
    class_resolver: Callable[[str], str] | None = None,
    ext_dtypes_out: dict[tuple[str, str], str] | None = None,
) -> tuple[list[TensorInput], dict[str, str]]:
    """Reads all tensors in a `.safetensors` file verbatim into `TensorInput` entries."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as f:
        resolved, metadata = _parse_safetensors_header_from_file(
            f,
            file_path,
            file_size,
            class_resolver=class_resolver,
            ext_dtypes_out=ext_dtypes_out,
        )
        inputs: list[TensorInput] = []
        for file_offset, byte_len, canonical_name, tc, chronos_dt, shape in resolved:
            f.seek(file_offset)
            raw_bytes = f.read(byte_len)
            if len(raw_bytes) != byte_len:
                raise ValueError(f"unexpected EOF reading tensor {canonical_name!r} from {file_path}")
            inputs.append(
                TensorInput(
                    name=canonical_name,
                    data=raw_bytes,
                    tensor_class=tc,
                    dtype=chronos_dt,
                    shape=shape,
                )
            )
    return inputs, metadata


def _is_little_endian_or_1byte(arr: np.ndarray[Any, Any]) -> bool:
    bo = arr.dtype.byteorder
    return bo in ("<", "|") or (bo == "=" and sys.byteorder == "little")


def _payload_byte_len(data: Any) -> int:
    if isinstance(data, np.ndarray):
        return int(data.nbytes)
    if isinstance(data, (bytes, bytearray)):
        return len(data)
    if isinstance(data, memoryview):
        return int(data.nbytes)
    raise TypeError(f"unsupported tensor payload {type(data)!r}")


def _write_payload(f: Any, data: Any) -> None:
    if isinstance(data, np.ndarray):
        if data.nbytes == 0:
            return
        if data.flags.c_contiguous and _is_little_endian_or_1byte(data):
            try:
                with memoryview(data) as raw_mv, raw_mv.cast("B") as byte_mv:
                    f.write(byte_mv)
                return
            except TypeError:
                pass
        if not _is_little_endian_or_1byte(data):
            f.write(data.astype(data.dtype.newbyteorder("<"), order="C").tobytes(order="C"))
        else:
            f.write(data.tobytes(order="C"))
        return
    if isinstance(data, (bytes, bytearray)):
        if data:
            f.write(data)
        return
    if isinstance(data, memoryview):
        if data.nbytes == 0:
            return
        if data.c_contiguous:
            try:
                with data.cast("B") as byte_mv:
                    f.write(byte_mv)
                return
            except TypeError:
                pass
        f.write(data.tobytes(order="C"))
        return
    f.write(data.tobytes(order="C"))


def write_safetensors_raw(
    out_path: str | PathLike[str],
    tensors: Mapping[str, TensorInput | TensorOutput] | list[TensorOutput],
    *,
    metadata: Mapping[str, str] | None = None,
    ext_dtypes: Mapping[str, str] | None = None,
) -> Path:
    """Writes raw tensors cleanly into canonical `.safetensors` format without `bf16` conversion."""
    items: list[tuple[str, str, tuple[int, ...], Any]] = []
    if isinstance(tensors, Mapping):
        for key, val in tensors.items():
            if isinstance(val, TensorOutput):
                items.append((str(key), val.dtype, val.shape, val.array))
            elif isinstance(val, TensorInput):
                items.append((str(key), val.dtype, tuple(val.shape), val.data))
            else:
                raise TypeError(f"unsupported tensor object {type(val)!r}")
    else:
        counts: dict[str, int] = {}
        for t in tensors:
            counts[t.name] = counts.get(t.name, 0) + 1
        used_keys: set[str] = set()
        for t in tensors:
            base_key = t.name if counts[t.name] == 1 else f"{t.tensor_class}:{t.name}"
            key = base_key
            suffix = 1
            while key in used_keys:
                key = f"{base_key}#{suffix}"
                suffix += 1
            used_keys.add(key)
            items.append((key, t.dtype, t.shape, t.array))

    items.sort(key=lambda row: row[0])
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    for key, chronos_dt, shape, payload in items:
        ext_name = ext_dtypes.get(key) if ext_dtypes is not None else None
        if ext_name is not None:
            st_dt = _TORCH_EXT_TO_ST_DTYPE.get(ext_name)
            if st_dt is None:
                raise ValueError(f"unsupported extended dtype {ext_name!r} for safetensors export")
            if chronos_dt != "u8":
                raise ValueError(
                    f"extended FP8 dtype {ext_name!r} requires 'u8' storage, got {chronos_dt!r}"
                )
        else:
            st_dt = _CHRONOS_TO_ST_DTYPE.get(chronos_dt)
            if st_dt is None:
                raise ValueError(f"unsupported dtype {chronos_dt!r} for safetensors export")
        end = offset + _payload_byte_len(payload)
        header[key] = {
            "dtype": st_dt,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, end],
        }
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_padded = header_bytes + (b" " * pad)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(
        f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    )
    try:
        with tmp.open("wb") as f:
            f.write(struct.pack("<Q", len(header_padded)))
            f.write(header_padded)
            for _key, _chronos_dt, _shape, payload in items:
                _write_payload(f, payload)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(dest)
        try:
            fd = os.open(dest.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def _merge_ext_dtypes_record(
    merged_smalls: dict[str, bytes],
    fp8_ext: Mapping[tuple[str, str], str],
) -> None:
    if not fp8_ext:
        return
    ext_map: dict[str, str] = {}
    existing = merged_smalls.get(_EXT_DTYPES_RECORD_KEY)
    if existing is not None:
        ext_map.update(json.loads(existing.decode("utf-8")))
    for (canonical_name, tc), dt_name in fp8_ext.items():
        ext_map[f"{tc}:{canonical_name}"] = dt_name
    merged_smalls[_EXT_DTYPES_RECORD_KEY] = json.dumps(
        ext_map, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _decode_ext_dtypes_record(
    smalls: Mapping[str, bytes],
) -> dict[tuple[str, str], str]:
    raw = smalls.get(_EXT_DTYPES_RECORD_KEY)
    if raw is None:
        return {}
    parsed = json.loads(raw.decode("utf-8"))
    out: dict[tuple[str, str], str] = {}
    for key, dt_name in parsed.items():
        tc, canonical_name = str(key).split(":", 1)
        out[(canonical_name, normalize_tensor_class(tc))] = str(dt_name)
    return out


def ingest_safetensors_file(
    store,
    step_id: int,
    path: str | PathLike[str],
    *,
    class_resolver: Callable[[str], str] | None = None,
    small_records: Mapping[str, bytes] | None = None,
) -> int:
    """Ingests one `.safetensors` checkpoint file as `step_id` into an open `SeriesStore`.

    Uses native Rust `pread` range streaming (`O(96 MiB)` RAM, zero Python heap copies, zero `SIGBUS`)
    when `store` exposes `_core.ingest_file_ranges`.
    """
    core: Any = getattr(store, "_core", None)
    fp8_ext: dict[tuple[str, str], str] = {}
    if core is not None and callable(getattr(core, "ingest_file_ranges", None)):
        file_path = Path(path)
        file_size = file_path.stat().st_size
        with file_path.open("rb") as f:
            resolved, metadata = _parse_safetensors_header_from_file(
                f,
                file_path,
                file_size,
                class_resolver=class_resolver,
                ext_dtypes_out=fp8_ext,
            )
        merged_smalls = dict(small_records or {})
        if metadata and "__safetensors_metadata__" not in merged_smalls:
            merged_smalls["__safetensors_metadata__"] = json.dumps(
                metadata, sort_keys=True
            ).encode("utf-8")
        _merge_ext_dtypes_record(merged_smalls, fp8_ext)
        entries = [
            (canonical_name, tc, chronos_dt, shape, file_offset, byte_len)
            for file_offset, byte_len, canonical_name, tc, chronos_dt, shape in resolved
        ]
        small_items = list(merged_smalls.items()) if merged_smalls else None
        return int(core.ingest_file_ranges(step_id, file_path, entries, small_items))

    inputs, metadata = read_safetensors_raw(
        path, class_resolver=class_resolver, ext_dtypes_out=fp8_ext
    )
    merged_smalls = dict(small_records or {})
    if metadata and "__safetensors_metadata__" not in merged_smalls:
        merged_smalls["__safetensors_metadata__"] = json.dumps(
            metadata, sort_keys=True
        ).encode("utf-8")
    _merge_ext_dtypes_record(merged_smalls, fp8_ext)
    return store.ingest_step(step_id, inputs, small_records=merged_smalls or None)


def _extract_step_id_from_name(path: Path, fallback_idx: int) -> int:
    if path.is_dir():
        target = path.name
    elif path.name.lower().endswith(".safetensors"):
        target = path.name[: -len(".safetensors")]
    else:
        target = path.stem
    nums = re.findall(r"\d+", target)
    if nums:
        return int(nums[-1])
    return fallback_idx


def ingest_safetensors_dir(
    store,
    dir_path: str | PathLike[str],
    *,
    pattern: str = "*.safetensors",
    class_resolver: Callable[[str], str] | None = None,
) -> list[int]:
    """Ingests sorted `.safetensors` files from `dir_path` into `store`, returning ingested `step_id`s."""
    files = sorted(Path(dir_path).glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"no files matching {pattern!r} in {Path(dir_path)}"
        )
    step_ids: list[int] = []
    for idx, fpath in enumerate(files):
        sid = _extract_step_id_from_name(fpath, idx)
        ingest_safetensors_file(store, sid, fpath, class_resolver=class_resolver)
        step_ids.append(sid)
    return step_ids


def export_step_to_safetensors(
    store,
    step_id: int,
    out_path: str | PathLike[str],
    *,
    tensor_class: str | None = None,
) -> Path:
    """Exports reconstructed tensors from `store` at `step_id` into a bit-exact `.safetensors` file."""
    sid = int(step_id)
    if tensor_class is not None:
        tc = normalize_tensor_class(tensor_class)
        if tc in _WEIGHT_TENSOR_CLASSES:
            smalls = store.read_small_records(sid)
            ext_map = _decode_ext_dtypes_record(smalls)
            tensors = store.read_weights([sid], tensor_class=tc)[sid]
            export_ext = {
                t.name: ext_map[(t.name, normalize_tensor_class(t.tensor_class))]
                for t in tensors.values()
                if (t.name, normalize_tensor_class(t.tensor_class)) in ext_map
            }
            return write_safetensors_raw(
                out_path, tensors, ext_dtypes=export_ext or None
            )
        step: StepData = store.read_step(sid)
        ext_map = _decode_ext_dtypes_record(step.small_records)
        tensors_map = {t.name: t for t in step.tensors if t.tensor_class == tc}
        export_ext = {
            t.name: ext_map[(t.name, normalize_tensor_class(t.tensor_class))]
            for t in tensors_map.values()
            if (t.name, normalize_tensor_class(t.tensor_class)) in ext_map
        }
        return write_safetensors_raw(
            out_path, tensors_map, ext_dtypes=export_ext or None
        )
    step = store.read_step(sid)
    ext_map = _decode_ext_dtypes_record(step.small_records)
    counts: dict[str, int] = {}
    for t in step.tensors:
        counts[t.name] = counts.get(t.name, 0) + 1
    used_keys: set[str] = set()
    export_ext = {}
    for t in step.tensors:
        base_key = t.name if counts[t.name] == 1 else f"{t.tensor_class}:{t.name}"
        key = base_key
        suffix = 1
        while key in used_keys:
            key = f"{base_key}#{suffix}"
            suffix += 1
        used_keys.add(key)
        ext_dt = ext_map.get((t.name, normalize_tensor_class(t.tensor_class)))
        if ext_dt is not None:
            export_ext[key] = ext_dt
    return write_safetensors_raw(out_path, step.tensors, ext_dtypes=export_ext or None)
