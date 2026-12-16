"""Native PyTorch FSDP2 (`fully_shard` + `DTensor`) checkpointing, distributed forensics, and offline consolidation."""

from __future__ import annotations

import io
import json
import math
import pickle
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self, cast

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful

from ..adapters import PinnedBufferPool
from ..io_safetensors import write_safetensors_raw
from ..store import SeriesStore
from ..types import TensorInput, TensorSummary
from ._classifier import chronos_output_to_torch, torch_tensor_to_chronos_view
from ._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    STEP_META_FILENAME,
    atomic_write_json,
    capture_rng_bytes,
    ensure_local_world_size_env,
    get_dist_rank_and_world,
    open_rank_store_readonly,
    rank_store_dir,
    resolve_step_id,
    restore_rng_bytes,
    step_dir,
)
from .dcp import (
    DCP_METADATA_FILENAME,
    ChronosStorageReader,
    ChronosStorageWriter,
    _ChronosStorageItem,
    list_dcp_steps,
)

_CHUNK_SUFFIX_RE = re.compile(r"__chunk\d+$")

_SHARD_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB|KIB|MIB|GIB|TIB)?\s*$", re.IGNORECASE)
_SHARD_SIZE_MULT: dict[str, int] = {
    "": 1,
    "B": 1,
    "KB": 1000,
    "MB": 1000**2,
    "GB": 1000**3,
    "TB": 1000**4,
    "KIB": 1024,
    "MIB": 1024**2,
    "GIB": 1024**3,
    "TIB": 1024**4,
}


def _parse_shard_size(size: int | str) -> int:
    if isinstance(size, bool):
        raise ValueError(f"max_shard_size must be int or str, not bool ({size!r})")
    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"max_shard_size must be > 0, got {size}")
        return size
    m = _SHARD_SIZE_RE.match(size)
    if m is None:
        raise ValueError(f"invalid max_shard_size {size!r}")
    val = float(m.group(1))
    unit = (m.group(2) or "").upper()
    out = int(val * _SHARD_SIZE_MULT[unit])
    if out <= 0:
        raise ValueError(f"max_shard_size must be > 0, got {size!r}")
    return out


def _torch_to_chronos_dtype_name(dt: torch.dtype) -> str:
    mapping: dict[torch.dtype, str] = {
        torch.float32: "f32",
        torch.bfloat16: "bf16",
        torch.float16: "f16",
        torch.float64: "f64",
        torch.int8: "i8",
        torch.uint8: "u8",
        torch.int16: "i16",
        torch.uint16: "u16",
        torch.int32: "i32",
        torch.uint32: "u32",
        torch.int64: "i64",
        torch.uint64: "u64",
        torch.bool: "bool",
    }
    res = mapping.get(dt)
    if res is None:
        raise ValueError(f"unsupported torch dtype {dt!r} for safetensors export")
    return res


def _torch_tensor_to_tensor_input_with_ext(
    name: str,
    tensor: torch.Tensor,
) -> tuple[TensorInput, str | None]:
    storage_t, ext = torch_tensor_to_chronos_view(tensor.detach().cpu().contiguous())
    if storage_t.dtype == torch.bfloat16:
        arr = storage_t.view(torch.uint16).numpy()
        return (
            TensorInput(name, arr, tensor_class="master", dtype="bf16", shape=tuple(tensor.shape)),
            ext,
        )
    dt_name = _torch_to_chronos_dtype_name(storage_t.dtype)
    return (
        TensorInput(
            name, storage_t.numpy(), tensor_class="master", dtype=dt_name, shape=tuple(tensor.shape)
        ),
        ext,
    )


def _write_sharded_safetensors(
    tensors: Mapping[str, torch.Tensor],
    out_dir: str | PathLike[str],
    *,
    max_shard_size: int | str = "5GB",
    metadata: Mapping[str, str] | None = None,
) -> Path:
    max_bytes = _parse_shard_size(max_shard_size)
    ordered_keys = sorted(tensors.keys())
    sizes = {k: int(tensors[k].numel()) * int(tensors[k].element_size()) for k in ordered_keys}
    shards = _pack_keys_by_bytes(ordered_keys, sizes, max_bytes)
    return _write_sharded_safetensors_streaming(
        shards,
        sum(sizes.values()),
        lambda k: tensors[k],
        out_dir,
        metadata=metadata,
    )


def _pack_keys_by_bytes(
    ordered_keys: Sequence[str],
    byte_sizes: Mapping[str, int],
    max_bytes: int,
) -> list[list[str]]:
    shards: list[list[str]] = []
    cur_shard: list[str] = []
    cur_bytes = 0
    for k in ordered_keys:
        t_bytes = int(byte_sizes[k])
        if cur_shard and cur_bytes + t_bytes > max_bytes:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(k)
        cur_bytes += t_bytes
    if cur_shard or not shards:
        shards.append(cur_shard)
    return shards


def _write_sharded_safetensors_streaming(
    shards: Sequence[Sequence[str]],
    total_size: int,
    load_tensor_fn: Callable[[str], torch.Tensor],
    out_dir: str | PathLike[str],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Writes pre-planned shards one shard at a time so host RAM stays bounded to `O(max_shard_size)`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    if len(shards) == 1:
        inputs: dict[str, TensorInput] = {}
        ext_dtypes: dict[str, str] = {}
        for k in shards[0]:
            ti, ext = _torch_tensor_to_tensor_input_with_ext(k, load_tensor_fn(k))
            inputs[k] = ti
            if ext is not None:
                ext_dtypes[k] = ext
        return write_safetensors_raw(
            dest / "model.safetensors",
            inputs,
            metadata=metadata,
            ext_dtypes=ext_dtypes or None,
        )

    weight_map: dict[str, str] = {}
    n_shards = len(shards)
    for idx, keys in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        inputs = {}
        ext_dtypes = {}
        for k in keys:
            ti, ext = _torch_tensor_to_tensor_input_with_ext(k, load_tensor_fn(k))
            inputs[k] = ti
            if ext is not None:
                ext_dtypes[k] = ext
            weight_map[k] = fname
        write_safetensors_raw(
            dest / fname,
            inputs,
            metadata=metadata,
            ext_dtypes=ext_dtypes or None,
        )

    index_obj = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": weight_map,
    }
    atomic_write_json(dest / "model.safetensors.index.json", index_obj)
    return dest / "model.safetensors.index.json"


@dataclass(slots=True)
class DistributedTensorSummary:
    """Mathematically aggregated exact `f64` summary across all FSDP2/DCP shards."""

    step_id: int
    tensor_name: str
    w_norm: float
    m_norm: float
    m_absmax: float
    v_min: float
    v_max: float
    v_hist: np.ndarray
    v_zeros: int
    upd_norm: float
    upd_ratio: float
    nonfinite: int
    has_neg_v: bool
    has_m: bool
    has_v: bool
    has_upd_ref: bool
    num_shards: int

    def quantile(self, p: float) -> float:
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


def _normalize_optimizers(
    optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None,
) -> list[torch.optim.Optimizer]:
    if optimizers is None:
        return []
    if isinstance(optimizers, torch.optim.Optimizer):
        return [optimizers]
    return list(optimizers)


class ChronosFSDP2State(Stateful):
    """DCP ``Stateful`` wrapper for PyTorch FSDP2 models, optimizers, buffers, RNG, and extra state."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        *,
        extra_state: dict[str, Any] | None = None,
        options: StateDictOptions | None = None,
        save_rng: bool = False,
        load_rng_key: str | None = None,
        rank: int = 0,
    ) -> None:
        self.model = model
        self.optimizers = _normalize_optimizers(optimizers)
        self._has_extra = extra_state is not None
        self.extra_state: dict[str, Any] = dict(extra_state) if extra_state is not None else {}
        self.options = options or StateDictOptions(full_state_dict=False, cpu_offload=False)
        self._save_rng = bool(save_rng)
        self._load_rng_key = load_rng_key
        self._rank = int(rank)

    def buffer_names(self) -> set[str]:
        names: set[str] = set()
        for bname, _ in self.model.named_buffers():
            names.add(bname)
            names.add(f"model.{bname}")
            names.add(f"app.model.{bname}")
        return names

    def state_dict(self) -> dict[str, Any]:
        model_sd, optim_sd = get_state_dict(
            self.model,
            self.optimizers,
            options=self.options,
        )
        out: dict[str, Any] = {"model": model_sd}
        if self.optimizers:
            out["optim"] = optim_sd
        if self._has_extra:
            out["extra"] = io.BytesIO(pickle.dumps(self.extra_state))
        if self._save_rng:
            out[f"rng_rank_{self._rank}"] = io.BytesIO(capture_rng_bytes())
        elif self._load_rng_key is not None:
            out[self._load_rng_key] = io.BytesIO()
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        model_sd = state_dict.get("model", {})
        optim_sd = state_dict.get("optim", {})
        set_state_dict(
            self.model,
            self.optimizers,
            model_state_dict=model_sd,
            optim_state_dict=optim_sd,
            options=self.options,
        )
        if "extra" in state_dict:
            raw_extra = state_dict["extra"]
            if isinstance(raw_extra, io.BytesIO):
                val = raw_extra.getvalue()
                if val:
                    loaded = pickle.loads(val)
                    if isinstance(loaded, Mapping):
                        self.extra_state = dict(loaded)
            elif isinstance(raw_extra, Mapping):
                self.extra_state = dict(raw_extra)
        if self._load_rng_key is not None and self._load_rng_key in state_dict:
            raw_rng = state_dict[self._load_rng_key]
            rng_bytes = raw_rng.getvalue() if isinstance(raw_rng, io.BytesIO) else bytes(raw_rng)
            if rng_bytes:
                restore_rng_bytes(rng_bytes)


class ChronosFSDP2Checkpointer:
    """High-level FSDP2 checkpoint manager keeping rank stores & pinned D2H pools warm across steps."""

    def __init__(
        self,
        root_path: str | PathLike[str],
        *,
        store_kwargs: Mapping[str, Any] | None = None,
        pinned_pool: PinnedBufferPool | None = None,
        pinned_pool_bytes: int | None = None,
        non_blocking: bool = True,
        flush_on_finish: bool = False,
        options: StateDictOptions | None = None,
    ) -> None:
        self.root_path = Path(root_path)
        self._store_kwargs = dict(store_kwargs or {})
        self._owns_pool = pinned_pool is None and pinned_pool_bytes is not None
        if pinned_pool is not None:
            self._pinned_pool: PinnedBufferPool | None = pinned_pool
        elif pinned_pool_bytes is not None:
            self._pinned_pool = PinnedBufferPool(max_bytes=pinned_pool_bytes)
        else:
            self._pinned_pool = None
        self._non_blocking = bool(non_blocking)
        self._flush_on_finish = bool(flush_on_finish)
        self._options = options
        self._inflight_future: Any = None
        self._closed = False
        ensure_local_world_size_env()

    def wait(self) -> None:
        """Waits for any in-flight async FSDP2 checkpoint write to reach disk durability."""
        fut = self._inflight_future
        if fut is not None:
            self._inflight_future = None
            if hasattr(fut, "result"):
                fut.result()
            elif hasattr(fut, "wait"):
                fut.wait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.wait()
        finally:
            GLOBAL_RANK_STORE_CACHE.close_root(self.root_path)
            if self._owns_pool and self._pinned_pool is not None:
                self._pinned_pool.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def steps(self, *, include_analytics_only: bool = False) -> list[int]:
        return list_dcp_steps(
            self.root_path, include_analytics_only=include_analytics_only
        )

    def save(
        self,
        step_id: int,
        model: torch.nn.Module,
        optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        *,
        extra_state: dict[str, Any] | None = None,
        save_rng: bool = False,
        async_save: bool = True,
        process_group: Any = None,
        no_dist: bool = False,
        options: StateDictOptions | None = None,
    ) -> Any:
        self.wait()
        rank, _ = get_dist_rank_and_world(process_group)
        state = ChronosFSDP2State(
            model,
            optimizers,
            extra_state=extra_state,
            options=options or self._options,
            save_rng=save_rng,
            rank=rank,
        )
        writer = ChronosStorageWriter(
            self.root_path,
            step_id=step_id,
            store_kwargs=self._store_kwargs,
            async_write=async_save,
            pinned_pool=self._pinned_pool,
            non_blocking=self._non_blocking,
            flush_on_finish=self._flush_on_finish,
            buffer_names=state.buffer_names(),
            process_group=process_group,
        )
        payload = {"app": state}
        if async_save:
            fut = cast(Any, dcp).async_save(
                payload,
                storage_writer=writer,
                process_group=process_group,
                no_dist=no_dist,
            )
            self._inflight_future = fut
            return fut
        return cast(Any, dcp).save(
            payload,
            storage_writer=writer,
            process_group=process_group,
            no_dist=no_dist,
        )

    def load(
        self,
        model: torch.nn.Module,
        optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        *,
        step_id: int | Literal["latest"] = "latest",
        extra_state: dict[str, Any] | None = None,
        restore_rng: bool = True,
        process_group: Any = None,
        no_dist: bool = False,
        open_recover: bool = False,
        options: StateDictOptions | None = None,
    ) -> dict[str, Any]:
        self.wait()
        reader = ChronosStorageReader(
            self.root_path,
            step_id=step_id,
            open_recover=open_recover,
            process_group=process_group,
        )
        md = reader.read_metadata()
        sd_meta = md.state_dict_metadata or {}
        has_saved_extra = "app.extra" in sd_meta
        resolved_extra = (
            dict(extra_state) if extra_state is not None else {}
        ) if has_saved_extra else None

        rank, _ = get_dist_rank_and_world(process_group)
        load_rng_key: str | None = None
        if restore_rng:
            if f"app.rng_rank_{rank}" in sd_meta:
                load_rng_key = f"rng_rank_{rank}"
            elif "app.rng_rank_0" in sd_meta:
                load_rng_key = "rng_rank_0"

        state = ChronosFSDP2State(
            model,
            optimizers,
            extra_state=resolved_extra,
            options=options or self._options,
            load_rng_key=load_rng_key,
            rank=rank,
        )
        cast(Any, dcp).load(
            {"app": state},
            storage_reader=reader,
            process_group=process_group,
            no_dist=no_dist,
        )
        return state.extra_state

    def read_distributed_summary(
        self,
        step_ids: Sequence[int] | None = None,
        *,
        tensors: Sequence[str] | None = None,
    ) -> dict[int, dict[str, DistributedTensorSummary]]:
        self.wait()
        return read_distributed_summary(self.root_path, step_ids=step_ids, tensors=tensors)

    def consolidate_to_safetensors(
        self,
        step_id: int | Literal["latest"],
        out_dir: str | PathLike[str],
        *,
        max_shard_size: int | str = "5GB",
        strip_prefix: bool = True,
    ) -> Path:
        self.wait()
        return consolidate_to_safetensors(
            self.root_path,
            step_id,
            out_dir,
            max_shard_size=max_shard_size,
            strip_prefix=strip_prefix,
        )

    def average_distributed_steps(
        self,
        step_ids: Sequence[int],
        out_dir: str | PathLike[str],
        *,
        weights: Sequence[float] | None = None,
        max_shard_size: int | str = "5GB",
        strip_prefix: bool = True,
    ) -> Path:
        self.wait()
        return average_distributed_steps(
            self.root_path,
            step_ids,
            out_dir,
            weights=weights,
            max_shard_size=max_shard_size,
            strip_prefix=strip_prefix,
        )


def _discover_ranks_for_steps(root: Path, target_steps: Sequence[int]) -> list[int]:
    ranks: set[int] = set()
    for sid in target_steps:
        meta_file = step_dir(root, sid) / STEP_META_FILENAME
        if meta_file.is_file():
            info = json.loads(meta_file.read_text(encoding="utf-8"))
            for r in info.get("ranks", []):
                ranks.add(int(r))
    if ranks:
        return sorted(ranks)
    ranks_dir = root / "ranks"
    if not ranks_dir.is_dir():
        return []
    for entry in ranks_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("rank_") and entry.name[5:].isdigit():
            ranks.add(int(entry.name[5:]))
    return sorted(ranks)


def _borrow_store(
    root: Path,
    rank: int,
    *,
    open_recover: bool = False,
) -> tuple[SeriesStore, bool]:
    cached = GLOBAL_RANK_STORE_CACHE.get_if_open(root, rank)
    if cached is not None:
        return cached, False
    r_dir = rank_store_dir(root, rank)
    if open_recover:
        store, _rep = SeriesStore.open_recover(r_dir)
        return store, True
    return open_rank_store_readonly(r_dir), True


def _nan_hypot(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    if any(math.isnan(v) for v in vals):
        return float("nan")
    return math.hypot(*vals)


def _nan_min(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    if any(math.isnan(v) for v in vals):
        return float("nan")
    return min(vals)


def _nan_max(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    if any(math.isnan(v) for v in vals):
        return float("nan")
    return max(vals)


def read_distributed_summary(
    root_path: str | PathLike[str],
    *,
    step_ids: Sequence[int] | None = None,
    tensors: Sequence[str] | None = None,
    open_recover: bool = False,
) -> dict[int, dict[str, DistributedTensorSummary]]:
    """O(1) cross-rank aggregation of exact `CKSU` Section 0 telemetry without reading weights."""
    root = Path(root_path)
    target_steps = (
        list_dcp_steps(
            root,
            include_analytics_only=True,
            open_recover=open_recover,
        )
        if step_ids is None
        else [int(s) for s in step_ids]
    )
    if not target_steps:
        return {}
    tensor_filter = set(tensors) if tensors is not None else None
    ranks = _discover_ranks_for_steps(root, target_steps)
    per_step_per_tensor: dict[int, dict[str, list[TensorSummary]]] = {sid: {} for sid in target_steps}

    for rank in ranks:
        r_dir = rank_store_dir(root, rank)
        has_manifest = (r_dir / "manifest.bin").exists() or (
            open_recover and (r_dir / "manifest.bin.prev").exists()
        )
        if not has_manifest:
            continue
        store, should_close = _borrow_store(root, rank, open_recover=open_recover)
        try:
            avail = set(store.analytics_step_ids)
            query_steps = [s for s in target_steps if s in avail]
            if not query_steps:
                continue
            rank_sums = store.read_summary(query_steps, tensors=None)
            for sid, items in rank_sums.items():
                bucket = per_step_per_tensor[sid]
                for t_name, t_sum in items.items():
                    base_name = _CHUNK_SUFFIX_RE.sub("", t_name)
                    if tensor_filter is not None and base_name not in tensor_filter and t_name not in tensor_filter:
                        continue
                    bucket.setdefault(base_name, []).append(t_sum)
        finally:
            if should_close:
                store.close()

    out: dict[int, dict[str, DistributedTensorSummary]] = {}
    for sid in target_steps:
        step_map: dict[str, DistributedTensorSummary] = {}
        for t_name, shards in per_step_per_tensor[sid].items():
            w_norm = _nan_hypot(s.w_norm for s in shards)
            has_m = any(s.has_m for s in shards)
            m_shards = [s for s in shards if s.has_m]
            m_norm = _nan_hypot(s.m_norm for s in m_shards) if has_m else float("nan")
            m_absmax = _nan_max(s.m_absmax for s in m_shards) if has_m else float("nan")

            has_v = any(s.has_v for s in shards)
            v_shards = [s for s in shards if s.has_v]
            v_min = _nan_min(s.v_min for s in v_shards) if has_v else float("nan")
            v_max = _nan_max(s.v_max for s in v_shards) if has_v else float("nan")
            v_zeros = sum(s.v_zeros for s in v_shards)
            v_hist = np.zeros(64, dtype=np.uint64)
            for s in v_shards:
                v_hist += s.v_hist.astype(np.uint64)

            upd_ref_steps = {s.upd_ref_step for s in shards}
            has_upd = bool(shards) and all(s.has_upd_ref for s in shards) and len(upd_ref_steps) == 1
            upd_norm = _nan_hypot(s.upd_norm for s in shards) if has_upd else float("nan")
            if has_upd:
                if math.isnan(w_norm) or math.isnan(upd_norm):
                    upd_ratio = float("nan")
                elif w_norm > 0.0:
                    upd_ratio = upd_norm / w_norm
                else:
                    upd_ratio = 0.0
            else:
                upd_ratio = float("nan")

            step_map[t_name] = DistributedTensorSummary(
                step_id=sid,
                tensor_name=t_name,
                w_norm=w_norm,
                m_norm=m_norm,
                m_absmax=m_absmax,
                v_min=v_min,
                v_max=v_max,
                v_hist=v_hist.astype(np.uint32) if np.max(v_hist) <= 0xFFFFFFFF else v_hist,
                v_zeros=v_zeros,
                upd_norm=upd_norm,
                upd_ratio=upd_ratio,
                nonfinite=sum(s.nonfinite for s in shards),
                has_neg_v=any(s.has_neg_v for s in shards),
                has_m=has_m,
                has_v=has_v,
                has_upd_ref=has_upd,
                num_shards=len(shards),
            )
        out[sid] = step_map
    return out


def _select_model_fqns(
    metadata: Metadata,
    *,
    include_prefixes: tuple[str, ...],
) -> list[str]:
    selected: list[str] = []
    for fqn, md_entry in metadata.state_dict_metadata.items():
        if not isinstance(md_entry, TensorStorageMetadata):
            continue
        if include_prefixes and any(fqn.startswith(p) for p in include_prefixes):
            selected.append(fqn)
    if selected:
        return sorted(selected)
    # Fallback when user saved bare model state dict without prefix
    for fqn, md_entry in metadata.state_dict_metadata.items():
        if not isinstance(md_entry, TensorStorageMetadata):
            continue
        if ".optim." in fqn or fqn.startswith("optim.") or ".exp_avg" in fqn:
            continue
        selected.append(fqn)
    return sorted(selected)


def _strip_export_prefix(fqn: str, prefixes: tuple[str, ...]) -> str:
    for p in sorted(prefixes, key=len, reverse=True):
        if fqn.startswith(p):
            return fqn[len(p) :]
    return fqn


def _load_metadata_for_step(root: Path, step_id: int) -> Metadata:
    md_path = step_dir(root, step_id) / DCP_METADATA_FILENAME
    return cast(Metadata, pickle.loads(md_path.read_bytes()))


def _gather_global_tensor_from_step(
    root: Path,
    step_id: int,
    metadata: Metadata,
    fqn: str,
    store_cache: dict[int, tuple[SeriesStore, bool]],
) -> torch.Tensor:
    t_meta = metadata.state_dict_metadata[fqn]
    if not isinstance(t_meta, TensorStorageMetadata):
        raise TypeError(f"{fqn!r} is not a TensorStorageMetadata entry")
    storage_data: dict[MetadataIndex, _ChronosStorageItem] = metadata.storage_data or {}
    global_t = torch.empty(tuple(t_meta.size), dtype=t_meta.properties.dtype, device="cpu")

    for chunk in t_meta.chunks:
        idx = MetadataIndex(fqn=fqn, offset=chunk.offsets)
        item_md = storage_data[idx]
        if item_md.rank not in store_cache:
            store_cache[item_md.rank] = _borrow_store(root, item_md.rank)
        store = store_cache[item_md.rank][0]
        out = store.read_tensors(step_id, [(item_md.chronos_name, item_md.tensor_class)])[0]
        chunk_t = chronos_output_to_torch(out, ext_dtype=item_md.ext_dtype)
        view = global_t
        for dim, (off, sz) in enumerate(zip(chunk.offsets, chunk.sizes, strict=True)):
            view = view.narrow(dim, int(off), int(sz))
        view.copy_(chunk_t)
    return global_t


def consolidate_to_safetensors(
    root_path: str | PathLike[str],
    step_id: int | Literal["latest"],
    out_dir: str | PathLike[str],
    *,
    max_shard_size: int | str = "5GB",
    include_prefixes: tuple[str, ...] = ("app.model.", "model."),
    strip_prefix: bool = True,
) -> Path:
    """Offline pure-CPU bounded-RAM consolidation of a sharded FSDP2/DCP step into `.safetensors`."""
    root = Path(root_path)
    sid = resolve_step_id(root, step_id, marker_filename=DCP_METADATA_FILENAME)
    metadata = _load_metadata_for_step(root, sid)
    fqns = _select_model_fqns(metadata, include_prefixes=include_prefixes)

    max_bytes = _parse_shard_size(max_shard_size)
    out_to_fqn: dict[str, str] = {}
    byte_sizes: dict[str, int] = {}
    for fqn in fqns:
        out_name = _strip_export_prefix(fqn, include_prefixes) if strip_prefix else fqn
        t_meta = metadata.state_dict_metadata[fqn]
        assert isinstance(t_meta, TensorStorageMetadata)
        out_to_fqn[out_name] = fqn
        byte_sizes[out_name] = int(math.prod(int(d) for d in t_meta.size)) * int(
            t_meta.properties.dtype.itemsize
        )

    ordered_outs = sorted(out_to_fqn.keys())
    shards = _pack_keys_by_bytes(ordered_outs, byte_sizes, max_bytes)
    total_size = sum(byte_sizes.values())

    store_cache: dict[int, tuple[SeriesStore, bool]] = {}
    try:
        return _write_sharded_safetensors_streaming(
            shards,
            total_size,
            lambda out_name: _gather_global_tensor_from_step(
                root, sid, metadata, out_to_fqn[out_name], store_cache
            ),
            out_dir,
            metadata={"chronosdb_step_id": str(sid), "format": "pt"},
        )
    finally:
        for store, should_close in store_cache.values():
            if should_close:
                store.close()


def average_distributed_steps(
    root_path: str | PathLike[str],
    step_ids: Sequence[int],
    out_dir: str | PathLike[str],
    *,
    weights: Sequence[float] | None = None,
    max_shard_size: int | str = "5GB",
    include_prefixes: tuple[str, ...] = ("app.model.", "model."),
    strip_prefix: bool = True,
) -> Path:
    """Offline bounded-RAM `f64` weighted average across distributed FSDP2/DCP steps into `.safetensors`."""
    if not step_ids:
        raise ValueError("step_ids must not be empty")
    root = Path(root_path)
    sids = [resolve_step_id(root, int(s), marker_filename=DCP_METADATA_FILENAME) for s in step_ids]
    if weights is None:
        norm_w = [1.0 / len(sids)] * len(sids)
    else:
        if len(weights) != len(sids):
            raise ValueError(f"weights len {len(weights)} != step_ids len {len(sids)}")
        w_sum = float(sum(float(w) for w in weights))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError(f"weights sum must be positive finite, got {w_sum}")
        norm_w = [float(w) / w_sum for w in weights]

    step_metas = {sid: _load_metadata_for_step(root, sid) for sid in sids}
    fqns = _select_model_fqns(step_metas[sids[0]], include_prefixes=include_prefixes)

    max_bytes = _parse_shard_size(max_shard_size)
    out_to_fqn: dict[str, str] = {}
    byte_sizes: dict[str, int] = {}
    for fqn in fqns:
        out_name = _strip_export_prefix(fqn, include_prefixes) if strip_prefix else fqn
        first_meta = step_metas[sids[0]].state_dict_metadata[fqn]
        assert isinstance(first_meta, TensorStorageMetadata)
        out_to_fqn[out_name] = fqn
        byte_sizes[out_name] = int(math.prod(int(d) for d in first_meta.size)) * int(
            first_meta.properties.dtype.itemsize
        )

    ordered_outs = sorted(out_to_fqn.keys())
    shards = _pack_keys_by_bytes(ordered_outs, byte_sizes, max_bytes)
    total_size = sum(byte_sizes.values())

    store_cache: dict[int, tuple[SeriesStore, bool]] = {}

    def _compute_avg_tensor(out_name: str) -> torch.Tensor:
        fqn = out_to_fqn[out_name]
        first_meta = step_metas[sids[0]].state_dict_metadata[fqn]
        assert isinstance(first_meta, TensorStorageMetadata)
        target_dt = first_meta.properties.dtype
        if not target_dt.is_floating_point:
            return _gather_global_tensor_from_step(
                root, sids[-1], step_metas[sids[-1]], fqn, store_cache
            )
        acc_f64: torch.Tensor | None = None
        for sid, w in zip(sids, norm_w, strict=True):
            t = _gather_global_tensor_from_step(root, sid, step_metas[sid], fqn, store_cache)
            t_f64 = t.to(torch.float64) * w
            acc_f64 = t_f64 if acc_f64 is None else (acc_f64 + t_f64)
        assert acc_f64 is not None
        return acc_f64.to(target_dt)

    try:
        return _write_sharded_safetensors_streaming(
            shards,
            total_size,
            _compute_avg_tensor,
            out_dir,
            metadata={
                "chronosdb_averaged_steps": json.dumps(sids),
                "format": "pt",
            },
        )
    finally:
        for store, should_close in store_cache.values():
            if should_close:
                store.close()


__all__ = [
    "ChronosFSDP2Checkpointer",
    "ChronosFSDP2State",
    "DistributedTensorSummary",
    "average_distributed_steps",
    "consolidate_to_safetensors",
    "read_distributed_summary",
]
