"""Bit-exact `.safetensors` ingestion and export helpers (`PB-03`).

Reads and writes raw `.safetensors` byte slices directly without casting
`BF16` through `float32`, preserving every bit pattern (`memcmp == 0`).
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path

from .types import StepData, TensorInput, TensorOutput, normalize_tensor_class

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


def read_safetensors_raw(
    path: str | PathLike[str],
    *,
    class_resolver: Callable[[str], str] | None = None,
) -> tuple[list[TensorInput], dict[str, str]]:
    """Reads all tensors in a `.safetensors` file verbatim into `TensorInput` entries."""
    resolver = class_resolver or default_class_resolver
    file_path = Path(path)
    file_size = file_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"truncated safetensors file {file_path} ({file_size} bytes)")

    with file_path.open("rb") as f:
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
        parsed_entries: list[tuple[int, int, str, str, list[int]]] = []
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
            parsed_entries.append((start, end, str(name), chronos_dt, shape))

        # Reject overlapping tensor spans in data section (`M3`)
        spans = sorted((s, e, nm) for s, e, nm, _, _ in parsed_entries)
        for idx in range(1, len(spans)):
            prev_s, prev_e, prev_nm = spans[idx - 1]
            cur_s, _, cur_nm = spans[idx]
            if prev_e > cur_s:
                raise ValueError(
                    f"overlapping safetensors data_offsets between {prev_nm!r} ([{prev_s},{prev_e}]) and {cur_nm!r} (starts at {cur_s})"
                )

        inputs: list[TensorInput] = []
        for start, end, raw_name, chronos_dt, shape in parsed_entries:
            f.seek(data_base + start)
            raw_bytes = f.read(end - start)
            if len(raw_bytes) != end - start:
                raise ValueError(f"unexpected EOF reading tensor {raw_name!r} from {file_path}")
            tc = normalize_tensor_class(resolver(raw_name))
            canonical_name = _strip_class_prefix(raw_name) if class_resolver is None else raw_name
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


def write_safetensors_raw(
    out_path: str | PathLike[str],
    tensors: Mapping[str, TensorInput | TensorOutput] | list[TensorOutput],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Writes raw tensors cleanly into canonical `.safetensors` format without `bf16` conversion."""
    items: list[tuple[str, str, tuple[int, ...], bytes]] = []
    if isinstance(tensors, Mapping):
        for key, val in tensors.items():
            if isinstance(val, TensorOutput):
                items.append((str(key), val.dtype, val.shape, val.raw_bytes()))
            elif isinstance(val, TensorInput):
                if isinstance(val.data, (bytes, bytearray)):
                    raw = bytes(val.data)
                else:
                    raw = val.data.tobytes(order="C")
                items.append((str(key), val.dtype, tuple(val.shape), raw))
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
            items.append((key, t.dtype, t.shape, t.raw_bytes()))

    items.sort(key=lambda row: row[0])
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    payload_chunks: list[bytes] = []
    for key, chronos_dt, shape, raw in items:
        st_dt = _CHRONOS_TO_ST_DTYPE.get(chronos_dt)
        if st_dt is None:
            raise ValueError(f"unsupported dtype {chronos_dt!r} for safetensors export")
        end = offset + len(raw)
        header[key] = {
            "dtype": st_dt,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, end],
        }
        payload_chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_padded = header_bytes + (b" " * pad)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(struct.pack("<Q", len(header_padded)))
            f.write(header_padded)
            for chunk in payload_chunks:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def ingest_safetensors_file(
    store,
    step_id: int,
    path: str | PathLike[str],
    *,
    class_resolver: Callable[[str], str] | None = None,
    small_records: Mapping[str, bytes] | None = None,
) -> int:
    """Ingests one `.safetensors` checkpoint file as `step_id` into an `Open` `SeriesStore`."""
    inputs, metadata = read_safetensors_raw(path, class_resolver=class_resolver)
    merged_smalls = dict(small_records or {})
    if metadata and "__safetensors_metadata__" not in merged_smalls:
        merged_smalls["__safetensors_metadata__"] = json.dumps(
            metadata, sort_keys=True
        ).encode("utf-8")
    return store.ingest_step(step_id, inputs, small_records=merged_smalls or None)


def _extract_step_id_from_name(path: Path, fallback_idx: int) -> int:
    nums = re.findall(r"\d+", path.stem)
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
    """Exports reconstructed tensors from `store.read_step(step_id)` into a bit-exact `.safetensors` file."""
    step: StepData = store.read_step(step_id)
    if tensor_class is not None:
        tc = normalize_tensor_class(tensor_class)
        tensors = {t.name: t for t in step.tensors if t.tensor_class == tc}
        return write_safetensors_raw(out_path, tensors)
    return write_safetensors_raw(out_path, step.tensors)
