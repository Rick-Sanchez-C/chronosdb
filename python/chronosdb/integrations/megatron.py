"""Native Megatron-Core distributed checkpointing (`torch_dist` bridge + native 4D sharded strategy)."""

from __future__ import annotations

import json
import math
import pickle
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist

from .. import adapters
from ..adapters import PinnedBufferPool
from ..store import SeriesStore
from ._classifier import (
    DefaultFrameworkClassifier,
    TensorClassification,
    chronos_output_to_torch,
    encode_fqn_map_records,
    torch_tensor_to_chronos_view,
)
from ._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    STEP_META_FILENAME,
    atomic_write_json,
    ensure_local_world_size_env,
    get_dist_rank_and_world,
    list_committed_steps,
    open_rank_store_readonly,
    rank_store_dir,
    resolve_step_id,
    step_dir,
)
from .dcp import ChronosStorageReader, ChronosStorageWriter
from .fsdp2 import (
    _pack_keys_by_bytes,
    _parse_shard_size,
    _write_sharded_safetensors_streaming,
)

MEGATRON_META_FILENAME = "megatron_meta.json"
_MEGATRON_SHARD_META_RECORD_KEY = "__chronos_megatron_shards__"
_MEGATRON_OBJ_RECORD_PREFIX = "__megatron_obj__:"

_STEP_DIGITS_RE = re.compile(r"(\d+)")


def is_main_replica(replica_id: int | Sequence[int]) -> bool:
    """Returns True if `replica_id` designates the primary replica (0 or all-zeros tuple)."""
    if isinstance(replica_id, int):
        return replica_id == 0
    return all(int(r) == 0 for r in replica_id)


def _infer_step_id_from_dir(checkpoint_dir: str | PathLike[str]) -> int:
    name = Path(checkpoint_dir).name
    nums = _STEP_DIGITS_RE.findall(name)
    if nums:
        return int(nums[-1])
    return 0


def _is_sharded_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "key")
        and hasattr(obj, "data")
        and hasattr(obj, "global_shape")
        and hasattr(obj, "global_offset")
        and isinstance(getattr(obj, "data", None), torch.Tensor)
    )


def _is_sharded_object(obj: Any) -> bool:
    return (
        hasattr(obj, "key")
        and hasattr(obj, "data")
        and hasattr(obj, "global_shape")
        and hasattr(obj, "global_offset")
        and not isinstance(getattr(obj, "data", None), torch.Tensor)
    )


def _iter_sharded_state_dict(
    obj: Any,
    prefix: str = "",
) -> Iterable[tuple[str, Any]]:
    if _is_sharded_tensor(obj) or _is_sharded_object(obj) or isinstance(obj, torch.Tensor):
        yield prefix, obj
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_sharded_state_dict(v, nxt)
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            nxt = f"{prefix}.{idx}" if prefix else str(idx)
            yield from _iter_sharded_state_dict(v, nxt)
        return
    if prefix:
        yield prefix, obj


class MegatronTensorClassifier(DefaultFrameworkClassifier):
    """Classifier pairing Megatron-Core `fp32_from_fp16` main params with `bf16`/`fp16` model params."""

    def __init__(self, *, buffer_names: set[str] | None = None) -> None:
        super().__init__(buffer_names=buffer_names, prefer_derived_for_low_prec=False)

    def classify_batch(
        self,
        items: Iterable[tuple[str, Any]],
        *,
        buffer_names: set[str] | None = None,
    ) -> dict[str, TensorClassification]:
        return super().classify_batch(items, buffer_names=buffer_names)


def make_megatron_torch_dist_backend(
    series_root: str | PathLike[str],
    step_id: int,
    *,
    store_kwargs: Mapping[str, Any] | None = None,
    async_write: bool = True,
    pinned_pool: PinnedBufferPool | None = None,
    open_recover: bool = False,
    process_group: Any = None,
) -> tuple[ChronosStorageWriter, ChronosStorageReader]:
    """Creates a `(ChronosStorageWriter, ChronosStorageReader)` pair tuned for Megatron-Core `torch_dist`."""
    classifier = MegatronTensorClassifier()
    writer = ChronosStorageWriter(
        series_root,
        step_id=step_id,
        store_kwargs=store_kwargs,
        classifier=classifier,
        async_write=async_write,
        pinned_pool=pinned_pool,
        process_group=process_group,
    )
    reader = ChronosStorageReader(
        series_root,
        step_id=step_id,
        open_recover=open_recover,
        process_group=process_group,
    )
    return writer, reader


@dataclass
class ChronosAsyncRequest:
    """Async checkpoint handle compatible with Megatron-Core `AsyncRequest` / `AsyncCallsQueue`."""

    async_fn: Callable[..., Any] | None
    async_fn_args: tuple[Any, ...] = ()
    async_fn_kwargs: dict[str, Any] = field(default_factory=dict)
    finalize_fns: list[Callable[[], None]] = field(default_factory=list)
    preload_fn: Callable[[], Any] | None = None
    is_frozen: bool = False

    def execute_sync(self) -> Any:
        res = None
        if self.async_fn is not None:
            res = self.async_fn(*self.async_fn_args, **self.async_fn_kwargs)
        for fn in self.finalize_fns:
            fn()
        return res


def _wrap_megatron_async_request(
    async_fn: Callable[..., Any],
    finalize_fns: list[Callable[[], None]],
) -> Any:
    try:
        from megatron.core.dist_checkpointing.strategies.async_utils import (  # type: ignore[import-not-found]
            AsyncRequest,
        )

        return AsyncRequest(async_fn=async_fn, async_fn_args=(), finalize_fns=finalize_fns)
    except ImportError:
        return ChronosAsyncRequest(async_fn=async_fn, finalize_fns=finalize_fns)


def _pad_left_shape(shape: Sequence[int], target_ndim: int) -> tuple[int, ...]:
    s = tuple(int(d) for d in shape)
    if len(s) >= target_ndim:
        return s
    return (1,) * (target_ndim - len(s)) + s


def _intersect_nd_boxes(
    a_off: Sequence[int],
    a_len: Sequence[int],
    b_off: Sequence[int],
    b_len: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    if len(a_off) != len(b_off) or len(a_len) != len(b_len):
        return None
    out_off: list[int] = []
    out_len: list[int] = []
    for ao, al, bo, bl in zip(a_off, a_len, b_off, b_len, strict=True):
        s = max(int(ao), int(bo))
        e = min(int(ao) + int(al), int(bo) + int(bl))
        if e <= s:
            return None
        out_off.append(s)
        out_len.append(e - s)
    return tuple(out_off), tuple(out_len)


def _rank_slice_box_for_stored_shard(
    stored_shape: Sequence[int],
    stored_global_off: Sequence[int],
    overlap_global_off: Sequence[int],
    overlap_global_len: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Maps a global overlap box into `(offsets, lengths)` relative to a stored shard's raw shape."""
    g_ndim = len(overlap_global_off)
    padded_stored = _pad_left_shape(stored_shape, g_ndim)
    pad_diff = g_ndim - len(stored_shape)
    rel_off = [int(overlap_global_off[d]) - int(stored_global_off[d]) for d in range(g_ndim)]
    rel_len = [int(overlap_global_len[d]) for d in range(g_ndim)]
    for d in range(pad_diff):
        if padded_stored[d] != 1 or rel_off[d] != 0 or rel_len[d] != 1:
            raise ValueError(
                f"incompatible prepend axis overlap: stored_shape={stored_shape}, rel_off={rel_off}, rel_len={rel_len}"
            )
    return rel_off[pad_diff:], rel_len[pad_diff:]


def _write_into_local_shard(
    dst_tensor: torch.Tensor,
    dst_global_off: Sequence[int],
    overlap_global_off: Sequence[int],
    overlap_global_len: Sequence[int],
    src_piece: torch.Tensor,
) -> None:
    g_ndim = len(overlap_global_off)
    pad_diff = g_ndim - dst_tensor.ndim
    dst_view = dst_tensor
    for d in range(pad_diff, g_ndim):
        local_dim = d - pad_diff
        off = int(overlap_global_off[d]) - int(dst_global_off[d])
        ln = int(overlap_global_len[d])
        dst_view = dst_view.narrow(local_dim, off, ln)
    dst_view.copy_(src_piece.reshape(dst_view.shape))


def _resolve_megatron_step_id(
    series_root: Path,
    checkpoint_dir: str | PathLike[str],
    explicit_step_id: int | Literal["latest"] | None,
    *,
    open_recover: bool = False,
) -> int:
    if explicit_step_id is not None:
        return resolve_step_id(
            series_root,
            explicit_step_id,
            marker_filename=MEGATRON_META_FILENAME,
            open_recover=open_recover,
        )
    inferred = _infer_step_id_from_dir(checkpoint_dir)
    if (step_dir(series_root, inferred) / MEGATRON_META_FILENAME).is_file():
        return resolve_step_id(
            series_root,
            inferred,
            marker_filename=MEGATRON_META_FILENAME,
            open_recover=open_recover,
        )
    return resolve_step_id(
        series_root,
        "latest",
        marker_filename=MEGATRON_META_FILENAME,
        open_recover=open_recover,
    )


class ChronosSaveShardedStrategy:
    """Native Megatron-Core ``AsyncSaveShardedStrategy`` storing 4D shards in per-rank ChronosDB series."""

    def __init__(
        self,
        series_root: str | PathLike[str],
        *,
        step_id: int | None = None,
        store_kwargs: Mapping[str, Any] | None = None,
        classifier: MegatronTensorClassifier | None = None,
        pinned_pool: PinnedBufferPool | None = None,
        non_blocking: bool = True,
        flush_on_finish: bool = False,
        rank: int | None = None,
        world_size: int | None = None,
        process_group: Any = None,
    ) -> None:
        self.backend = "chronosdb"
        self.version = 1
        self.can_handle_sharded_objects = True
        self.series_root = Path(series_root)
        self._explicit_step_id = step_id
        self._store_kwargs = dict(store_kwargs or {})
        self._classifier = classifier or MegatronTensorClassifier()
        self._pinned_pool = pinned_pool
        self._non_blocking = bool(non_blocking)
        self._flush_on_finish = bool(flush_on_finish)
        self._override_rank = rank
        self._override_world_size = world_size
        self._process_group = process_group
        _, resolved_ws = self._rank_and_world()
        ensure_local_world_size_env(resolved_ws)

    def _rank_and_world(self) -> tuple[int, int]:
        dr, dws = get_dist_rank_and_world(self._process_group)
        r = self._override_rank if self._override_rank is not None else dr
        ws = self._override_world_size if self._override_world_size is not None else dws
        return int(r), int(ws)

    def _collect_local_payload(
        self,
        sharded_state_dict: Mapping[str, Any],
        rank: int,
    ) -> tuple[dict[tuple[str, str], Any], dict[str, bytes], list[dict[str, Any]], dict[str, Any]]:
        tensor_items: list[tuple[str, Any, torch.Tensor, tuple[int, ...], tuple[int, ...]]] = []
        sharded_objs: list[tuple[str, Any]] = []
        plain_items: dict[str, Any] = {}

        for path_key, val in _iter_sharded_state_dict(sharded_state_dict):
            if _is_sharded_tensor(val):
                if getattr(val, "flattened_range", None) is not None:
                    raise NotImplementedError(
                        f"ShardedTensor.flattened_range (DistributedOptimizer) is not yet supported for {val.key!r}"
                    )
                rep_id = getattr(val, "replica_id", 0)
                if not is_main_replica(rep_id):
                    continue
                g_shape = tuple(int(d) for d in val.global_shape)
                g_off = tuple(int(d) for d in val.global_offset)
                tensor_items.append((str(val.key), val, val.data, g_shape, g_off))
            elif _is_sharded_object(val):
                rep_id = getattr(val, "replica_id", 0)
                if not is_main_replica(rep_id):
                    continue
                sharded_objs.append((str(val.key), val))
            elif isinstance(val, torch.Tensor):
                if rank == 0:
                    g_shape = tuple(int(d) for d in val.shape)
                    g_off = (0,) * len(g_shape)
                    tensor_items.append((path_key, None, val, g_shape, g_off))
            else:
                if rank == 0:
                    plain_items[path_key] = val

        key_counts: dict[str, int] = {}
        for m_key, *_ in tensor_items:
            key_counts[m_key] = key_counts.get(m_key, 0) + 1

        classify_inputs: list[tuple[str, torch.Tensor]] = []
        classify_keys: list[str] = []
        seen_counts: dict[str, int] = {}
        for m_key, _st_obj, data_t, _gs, _go in tensor_items:
            if key_counts[m_key] == 1:
                c_key = m_key
            else:
                idx = seen_counts.get(m_key, 0)
                seen_counts[m_key] = idx + 1
                c_key = f"{m_key}__shard{idx}"
            classify_keys.append(c_key)
            classify_inputs.append((c_key, data_t))

        classified = self._classifier.classify_batch(classify_inputs)
        tensors_for_store: dict[tuple[str, str], Any] = {}
        shard_records: list[dict[str, Any]] = []

        for (m_key, _st_obj, data_t, g_shape, g_off), c_key in zip(
            tensor_items, classify_keys, strict=True
        ):
            cls = classified[c_key]
            storage_t, ext_dt = torch_tensor_to_chronos_view(data_t)
            tensors_for_store[(cls.canonical_name, cls.tensor_class)] = storage_t
            shard_records.append(
                {
                    "key": m_key,
                    "rank": rank,
                    "chronos_name": cls.canonical_name,
                    "tensor_class": cls.tensor_class,
                    "global_shape": list(g_shape),
                    "global_offset": list(g_off),
                    "local_shape": [int(d) for d in data_t.shape],
                    "dtype": str(data_t.dtype),
                    "ext_dtype": ext_dt,
                }
            )

        small_records = encode_fqn_map_records(classified)
        obj_records: list[dict[str, Any]] = []
        for idx, (o_key, s_obj) in enumerate(sharded_objs):
            skey = f"{_MEGATRON_OBJ_RECORD_PREFIX}{idx}:{o_key}"
            small_records[skey] = pickle.dumps(s_obj.data)
            obj_records.append(
                {
                    "key": o_key,
                    "rank": rank,
                    "small_key": skey,
                    "global_shape": [int(d) for d in getattr(s_obj, "global_shape", ())],
                    "global_offset": [int(d) for d in getattr(s_obj, "global_offset", ())],
                }
            )
        if plain_items:
            small_records["__megatron_plain__"] = pickle.dumps(plain_items)

        rank_meta = {
            "rank": rank,
            "shards": shard_records,
            "objects": obj_records,
            "has_plain": bool(plain_items),
        }
        small_records[_MEGATRON_SHARD_META_RECORD_KEY] = json.dumps(
            rank_meta, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        return tensors_for_store, small_records, shard_records, rank_meta

    def _commit_step_metadata(
        self,
        sid: int,
        rank: int,
        world_size: int,
        rank_meta: Mapping[str, Any],
    ) -> None:
        all_rank_metas: list[dict[str, Any]] = []
        use_dist_collectives = (
            dist.is_available()
            and dist.is_initialized()
            and self._override_rank is None
            and self._override_world_size is None
            and world_size > 1
        )
        if use_dist_collectives:
            dist.barrier(group=self._process_group)
            gathered: list[Any] | None = [None] * world_size if rank == 0 else None
            dst0 = (
                0
                if self._process_group is None
                else dist.get_global_rank(self._process_group, 0)
            )
            dist.gather_object(
                dict(rank_meta), gathered, dst=dst0, group=self._process_group
            )
            if rank != 0:
                return
            all_rank_metas = [dict(rm) for rm in (gathered or []) if isinstance(rm, Mapping)]
        else:
            if rank != 0:
                return
            ranks_dir = self.series_root / "ranks"
            if ranks_dir.is_dir():
                for entry in sorted(ranks_dir.iterdir()):
                    if not (
                        entry.is_dir()
                        and entry.name.startswith("rank_")
                        and entry.name[5:].isdigit()
                    ):
                        continue
                    r_idx = int(entry.name[5:])
                    cached = GLOBAL_RANK_STORE_CACHE.get_if_open(self.series_root, r_idx)
                    if cached is not None:
                        store, should_close = cached, False
                    elif (entry / "manifest.bin").exists():
                        store, should_close = open_rank_store_readonly(entry), True
                    else:
                        continue
                    try:
                        if sid not in store.step_ids:
                            continue
                        smalls = store.read_small_records(sid)
                        raw_meta = smalls.get(_MEGATRON_SHARD_META_RECORD_KEY)
                        if raw_meta is not None:
                            all_rank_metas.append(json.loads(raw_meta.decode("utf-8")))
                    finally:
                        if should_close:
                            store.close()
        if not all_rank_metas:
            all_rank_metas = [dict(rank_meta)]

        all_shards: list[dict[str, Any]] = []
        all_objects: list[dict[str, Any]] = []
        ranks_present: list[int] = []
        has_plain = False
        for rm in all_rank_metas:
            ranks_present.append(int(rm["rank"]))
            all_shards.extend(rm.get("shards", []))
            all_objects.extend(rm.get("objects", []))
            if rm.get("has_plain"):
                has_plain = True

        sdir = step_dir(self.series_root, sid)
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            sdir / STEP_META_FILENAME,
            {
                "format": "chronosdb-megatron-v1",
                "step_id": sid,
                "world_size": world_size,
                "ranks": sorted(ranks_present),
            },
        )
        atomic_write_json(
            sdir / MEGATRON_META_FILENAME,
            {
                "format": "chronosdb-megatron-v1",
                "step_id": sid,
                "world_size": world_size,
                "ranks": sorted(ranks_present),
                "shards": all_shards,
                "objects": all_objects,
                "has_plain": has_plain,
                "timestamp_unix": time.time(),
            },
        )

    def async_save(
        self,
        sharded_state_dict: Mapping[str, Any],
        checkpoint_dir: str | PathLike[str],
    ) -> Any:
        sid = (
            int(self._explicit_step_id)
            if self._explicit_step_id is not None
            else _infer_step_id_from_dir(checkpoint_dir)
        )
        rank, world_size = self._rank_and_world()
        self.series_root.mkdir(parents=True, exist_ok=True)
        (self.series_root / "ranks").mkdir(parents=True, exist_ok=True)
        (self.series_root / "steps").mkdir(parents=True, exist_ok=True)

        tensors_for_store, small_records, _shards, rank_meta = self._collect_local_payload(
            sharded_state_dict, rank
        )
        store = GLOBAL_RANK_STORE_CACHE.get_or_open(
            self.series_root,
            rank,
            store_kwargs=self._store_kwargs,
            recover=True,
        )
        adapters.ingest_torch_checkpoint_async(
            store,
            sid,
            tensors_for_store,
            small_records=small_records,
            non_blocking=self._non_blocking,
            pinned_pool=self._pinned_pool,
            zero_copy_pinned=self._pinned_pool is not None,
        )

        def _await_worker() -> None:
            store.wait_async()
            if self._flush_on_finish:
                store.flush()

        def _finalize() -> None:
            self._commit_step_metadata(sid, rank, world_size, rank_meta)

        return _wrap_megatron_async_request(_await_worker, [_finalize])

    def save(
        self,
        sharded_state_dict: Mapping[str, Any],
        checkpoint_dir: str | PathLike[str],
    ) -> None:
        sid = (
            int(self._explicit_step_id)
            if self._explicit_step_id is not None
            else _infer_step_id_from_dir(checkpoint_dir)
        )
        rank, world_size = self._rank_and_world()
        self.series_root.mkdir(parents=True, exist_ok=True)
        (self.series_root / "ranks").mkdir(parents=True, exist_ok=True)
        (self.series_root / "steps").mkdir(parents=True, exist_ok=True)

        tensors_for_store, small_records, _shards, rank_meta = self._collect_local_payload(
            sharded_state_dict, rank
        )
        store = GLOBAL_RANK_STORE_CACHE.get_or_open(
            self.series_root,
            rank,
            store_kwargs=self._store_kwargs,
            recover=True,
        )
        adapters.ingest_torch_checkpoint(
            store,
            sid,
            tensors_for_store,
            small_records=small_records,
            non_blocking=self._non_blocking,
            pinned_pool=self._pinned_pool,
        )
        if self._flush_on_finish:
            store.flush()
        self._commit_step_metadata(sid, rank, world_size, rank_meta)


def _set_nested_value(container: Any, dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    cur = container
    for part in parts[:-1]:
        if isinstance(cur, Mapping):
            cur = cur[part]
        elif isinstance(cur, (list, tuple)) and part.isdigit():
            cur = cur[int(part)]
        else:
            return
    leaf = parts[-1]
    if isinstance(cur, dict):
        cur[leaf] = value
    elif isinstance(cur, list) and leaf.isdigit():
        cur[int(leaf)] = value


def _verify_full_shard_coverage(
    req_key: str,
    local_shape: tuple[int, ...],
    req_g_off: tuple[int, ...],
    ov_boxes: list[tuple[tuple[int, ...], tuple[int, ...]]],
) -> None:
    expected_elems = int(math.prod(local_shape))
    if expected_elems == 0:
        return
    disjoint = True
    for i in range(len(ov_boxes)):
        off_i, len_i = ov_boxes[i]
        for j in range(i + 1, len(ov_boxes)):
            off_j, len_j = ov_boxes[j]
            if _intersect_nd_boxes(off_i, len_i, off_j, len_j) is not None:
                disjoint = False
                break
        if not disjoint:
            break

    if disjoint:
        covered_elems = sum(int(math.prod(ol)) for _, ol in ov_boxes)
        if covered_elems != expected_elems:
            raise ValueError(
                f"incomplete shard coverage for Megatron ShardedTensor {req_key!r}: "
                f"covered {covered_elems}/{expected_elems} elements"
            )
        return

    g_ndim = len(req_g_off)
    pad_diff = g_ndim - len(local_shape)
    mask = torch.zeros(local_shape, dtype=torch.bool)
    for ov_off, ov_len in ov_boxes:
        view = mask
        for d in range(pad_diff, g_ndim):
            view = view.narrow(d - pad_diff, int(ov_off[d]) - int(req_g_off[d]), int(ov_len[d]))
        view.fill_(True)
    if not bool(mask.all()):
        covered_elems = int(mask.sum().item())
        raise ValueError(
            f"incomplete shard coverage for Megatron ShardedTensor {req_key!r}: "
            f"covered {covered_elems}/{expected_elems} elements"
        )


class ChronosLoadShardedStrategy:
    """Native Megatron-Core ``LoadShardedStrategy`` with 4D TP×PP×DP×EP N-D slice resharding."""

    def __init__(
        self,
        series_root: str | PathLike[str],
        *,
        step_id: int | Literal["latest"] | None = "latest",
        open_recover: bool = False,
    ) -> None:
        self.backend = "chronosdb"
        self.version = 1
        self.can_handle_sharded_objects = True
        self.series_root = Path(series_root)
        self._requested_step_id: int | Literal["latest"] | None = step_id
        self._open_recover = bool(open_recover)

    def _read_megatron_meta(self, checkpoint_dir: str | PathLike[str]) -> tuple[int, dict[str, Any]]:
        sid = _resolve_megatron_step_id(
            self.series_root,
            checkpoint_dir,
            self._requested_step_id,
            open_recover=self._open_recover,
        )
        meta_path = step_dir(self.series_root, sid) / MEGATRON_META_FILENAME
        return sid, json.loads(meta_path.read_text(encoding="utf-8"))

    def load_tensors_metadata(self, checkpoint_dir: str | PathLike[str]) -> dict[str, dict[str, Any]]:
        _sid, meta = self._read_megatron_meta(checkpoint_dir)
        by_key: dict[str, dict[str, Any]] = {}
        for sh in meta.get("shards", []):
            k = str(sh["key"])
            if k not in by_key:
                by_key[k] = {
                    "key": k,
                    "global_shape": tuple(int(d) for d in sh["global_shape"]),
                    "dtype": sh["dtype"],
                }
        return by_key

    def load_sharded_metadata(self, checkpoint_dir: str | PathLike[str]) -> dict[str, Any]:
        return self.load_tensors_metadata(checkpoint_dir)

    def _borrow_store(self, rank: int, cache: dict[int, tuple[SeriesStore, bool]]) -> SeriesStore:
        if rank not in cache:
            cached = GLOBAL_RANK_STORE_CACHE.get_if_open(self.series_root, rank)
            if cached is not None:
                cache[rank] = (cached, False)
            else:
                r_dir = rank_store_dir(self.series_root, rank)
                if not self._open_recover:
                    cache[rank] = (open_rank_store_readonly(r_dir), True)
                else:
                    if not (
                        (r_dir / "manifest.bin").exists()
                        or (r_dir / "manifest.bin.prev").exists()
                    ):
                        raise FileNotFoundError(f"ChronosDB rank store not found at {r_dir}")
                    store, _rep = SeriesStore.open_recover(r_dir)
                    cache[rank] = (store, True)
        return cache[rank][0]

    def load(
        self,
        sharded_state_dict: dict[str, Any],
        checkpoint_dir: str | PathLike[str],
    ) -> dict[str, Any]:
        sid, meta = self._read_megatron_meta(checkpoint_dir)
        shards_by_key: dict[str, list[dict[str, Any]]] = {}
        for sh in meta.get("shards", []):
            shards_by_key.setdefault(str(sh["key"]), []).append(sh)
        objs_by_key: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}
        for ob in meta.get("objects", []):
            objs_by_key[(str(ob["key"]), tuple(int(d) for d in ob["global_offset"]))] = ob

        store_cache: dict[int, tuple[SeriesStore, bool]] = {}
        small_cache: dict[int, dict[str, bytes]] = {}
        try:
            for path_key, val in _iter_sharded_state_dict(sharded_state_dict):
                if _is_sharded_tensor(val):
                    if getattr(val, "flattened_range", None) is not None:
                        raise NotImplementedError(
                            f"ShardedTensor.flattened_range (DistributedOptimizer) is not yet supported for {val.key!r}"
                        )
                    req_key = str(val.key)
                    candidates = shards_by_key.get(req_key, [])
                    if not candidates:
                        raise KeyError(f"missing Megatron ShardedTensor {req_key!r} at step {sid}")
                    req_g_shape = tuple(int(d) for d in val.global_shape)
                    req_g_off = tuple(int(d) for d in val.global_offset)
                    local_shape = tuple(int(d) for d in val.data.shape)
                    req_local_len = _pad_left_shape(local_shape, len(req_g_shape))

                    matched_any = False
                    ov_boxes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                    for sh in candidates:
                        st_off = tuple(int(d) for d in sh["global_offset"])
                        st_local_padded = _pad_left_shape(sh["local_shape"], len(req_g_shape))
                        overlap = _intersect_nd_boxes(req_g_off, req_local_len, st_off, st_local_padded)
                        if overlap is None:
                            continue
                        matched_any = True
                        ov_off, ov_len = overlap
                        ov_boxes.append((ov_off, ov_len))
                        src_rank = int(sh["rank"])
                        store = self._borrow_store(src_rank, store_cache)
                        src_off, src_len = _rank_slice_box_for_stored_shard(
                            sh["local_shape"], st_off, ov_off, ov_len
                        )
                        is_full = all(o == 0 for o in src_off) and tuple(src_len) == tuple(
                            int(d) for d in sh["local_shape"]
                        )
                        if is_full:
                            out = store.read_tensors(sid, [(str(sh["chronos_name"]), str(sh["tensor_class"]))])[0]
                        else:
                            out = store.read_tensor_nd_slice(
                                sid,
                                str(sh["chronos_name"]),
                                src_off,
                                src_len,
                                tensor_class=str(sh["tensor_class"]),
                            )
                        piece_t = chronos_output_to_torch(out, ext_dtype=sh.get("ext_dtype"))
                        _write_into_local_shard(val.data, req_g_off, ov_off, ov_len, piece_t)
                    if not matched_any:
                        raise KeyError(
                            f"no stored shard overlaps requested box off={req_g_off}, len={req_local_len} for {req_key!r}"
                        )
                    _verify_full_shard_coverage(req_key, local_shape, req_g_off, ov_boxes)
                elif _is_sharded_object(val):
                    o_key = str(val.key)
                    o_off = tuple(int(d) for d in getattr(val, "global_offset", ()))
                    ob_meta = objs_by_key.get((o_key, o_off))
                    if ob_meta is None:
                        # Fallback match by key alone if topology changed
                        matching = [v for (k, _), v in objs_by_key.items() if k == o_key]
                        if not matching:
                            raise KeyError(f"missing Megatron ShardedObject {(o_key, o_off)!r} at step {sid}")
                        ob_meta = matching[0]
                    src_rank = int(ob_meta["rank"])
                    if src_rank not in small_cache:
                        small_cache[src_rank] = self._borrow_store(src_rank, store_cache).read_small_records(sid)
                    val.data = pickle.loads(small_cache[src_rank][str(ob_meta["small_key"])])
                elif isinstance(val, torch.Tensor):
                    candidates = shards_by_key.get(path_key, [])
                    if candidates:
                        sh = candidates[0]
                        store = self._borrow_store(int(sh["rank"]), store_cache)
                        out = store.read_tensors(sid, [(str(sh["chronos_name"]), str(sh["tensor_class"]))])[0]
                        val.copy_(chronos_output_to_torch(out, ext_dtype=sh.get("ext_dtype")))

            if meta.get("has_plain", False) or (rank_store_dir(self.series_root, 0) / "manifest.bin").exists():
                if 0 not in small_cache and (rank_store_dir(self.series_root, 0) / "manifest.bin").exists():
                    small_cache[0] = self._borrow_store(0, store_cache).read_small_records(sid)
                raw_plain = small_cache.get(0, {}).get("__megatron_plain__")
                if raw_plain is not None:
                    plain_items = pickle.loads(raw_plain)
                    if isinstance(plain_items, Mapping):
                        for p_key, p_val in plain_items.items():
                            _set_nested_value(sharded_state_dict, str(p_key), p_val)

            return sharded_state_dict
        finally:
            for store, should_close in store_cache.values():
                if should_close:
                    store.close()


def list_megatron_steps(
    series_root: str | PathLike[str],
    *,
    include_analytics_only: bool = False,
    open_recover: bool = False,
) -> list[int]:
    return list_committed_steps(
        series_root,
        marker_filename=MEGATRON_META_FILENAME,
        include_analytics_only=include_analytics_only,
        open_recover=open_recover,
    )


def _dtype_itemsize_from_str(dt_str: str) -> int:
    name = dt_str.removeprefix("torch.")
    dt = getattr(torch, name, None)
    if isinstance(dt, torch.dtype):
        return int(dt.itemsize)
    return 4


def consolidate_megatron_step_to_safetensors(
    series_root: str | PathLike[str],
    step_id: int | Literal["latest"],
    out_dir: str | PathLike[str],
    *,
    max_shard_size: int | str = "5GB",
    include_classes: tuple[str, ...] = ("derived", "master", "buffer"),
    skip_optimizer: bool = True,
) -> Path:
    """Offline pure-CPU bounded-RAM consolidation of a 4D-sharded Megatron checkpoint into `.safetensors`."""
    root = Path(series_root)
    sid = resolve_step_id(root, step_id, marker_filename=MEGATRON_META_FILENAME)
    meta = json.loads((step_dir(root, sid) / MEGATRON_META_FILENAME).read_text(encoding="utf-8"))

    # Group shards by (key, tensor_class) and select the preferred class per key
    by_key_class: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sh in meta.get("shards", []):
        k = str(sh["key"])
        if skip_optimizer and (
            k.startswith("optimizer.")
            or k.startswith("optim.")
            or "fp32_from_fp16" in k
            or "fp32_from_bf16" in k
            or "main_param" in k
        ):
            continue
        tc = str(sh["tensor_class"])
        if tc not in include_classes:
            continue
        by_key_class.setdefault((k, tc), []).append(sh)

    # Prefer earlier class in `include_classes` when multiple exist (e.g., bf16 'derived' compute weights)
    chosen_by_key: dict[str, list[dict[str, Any]]] = {}
    for tc in include_classes:
        for (k, c), shard_list in by_key_class.items():
            if c == tc and k not in chosen_by_key:
                chosen_by_key[k] = shard_list

    max_bytes = _parse_shard_size(max_shard_size)
    byte_sizes: dict[str, int] = {}
    for key, shard_list in chosen_by_key.items():
        g_shape = tuple(int(d) for d in shard_list[0]["global_shape"])
        elem_size = _dtype_itemsize_from_str(str(shard_list[0].get("dtype", "torch.float32")))
        byte_sizes[key] = int(math.prod(g_shape)) * elem_size

    ordered_keys = sorted(chosen_by_key.keys())
    shards = _pack_keys_by_bytes(ordered_keys, byte_sizes, max_bytes)
    total_size = sum(byte_sizes.values())

    store_cache: dict[int, tuple[SeriesStore, bool]] = {}

    def _borrow_ro(r: int) -> SeriesStore:
        if r not in store_cache:
            cached = GLOBAL_RANK_STORE_CACHE.get_if_open(root, r)
            store_cache[r] = (
                (cached, False)
                if cached is not None
                else (open_rank_store_readonly(rank_store_dir(root, r)), True)
            )
        return store_cache[r][0]

    def _gather_key(key: str) -> torch.Tensor:
        shard_list = chosen_by_key[key]
        g_shape = tuple(int(d) for d in shard_list[0]["global_shape"])
        first_sh = shard_list[0]
        first_out = _borrow_ro(int(first_sh["rank"])).read_tensors(
            sid, [(str(first_sh["chronos_name"]), str(first_sh["tensor_class"]))]
        )[0]
        first_t = chronos_output_to_torch(first_out, ext_dtype=first_sh.get("ext_dtype"))
        global_t = torch.empty(g_shape, dtype=first_t.dtype, device="cpu")
        _write_into_local_shard(
            global_t,
            (0,) * len(g_shape),
            tuple(int(d) for d in first_sh["global_offset"]),
            _pad_left_shape(first_sh["local_shape"], len(g_shape)),
            first_t,
        )
        for sh in shard_list[1:]:
            out = _borrow_ro(int(sh["rank"])).read_tensors(
                sid, [(str(sh["chronos_name"]), str(sh["tensor_class"]))]
            )[0]
            part_t = chronos_output_to_torch(out, ext_dtype=sh.get("ext_dtype"))
            _write_into_local_shard(
                global_t,
                (0,) * len(g_shape),
                tuple(int(d) for d in sh["global_offset"]),
                _pad_left_shape(sh["local_shape"], len(g_shape)),
                part_t,
            )
        return global_t

    try:
        return _write_sharded_safetensors_streaming(
            shards,
            total_size,
            _gather_key,
            out_dir,
            metadata={"chronosdb_megatron_step_id": str(sid), "format": "pt"},
        )
    finally:
        for store, should_close in store_cache.values():
            if should_close:
                store.close()


__all__ = [
    "ChronosAsyncRequest",
    "ChronosLoadShardedStrategy",
    "ChronosSaveShardedStrategy",
    "MegatronTensorClassifier",
    "consolidate_megatron_step_to_safetensors",
    "is_main_replica",
    "list_megatron_steps",
    "make_megatron_torch_dist_backend",
]
