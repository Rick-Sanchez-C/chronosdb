"""Native PyTorch Distributed Checkpointing (`torch.distributed.checkpoint`) StorageWriter & StorageReader."""

from __future__ import annotations

import dataclasses
import io
import pickle
import shutil
import threading
import time
import uuid
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystem
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, StorageMeta
from torch.distributed.checkpoint.planner import (
    LoadItemType,
    LoadPlan,
    LoadPlanner,
    ReadItem,
    SavePlan,
    SavePlanner,
    WriteItem,
    WriteItemType,
)
from torch.distributed.checkpoint.storage import StorageReader, StorageWriter, WriteResult
from torch.futures import Future

from .. import adapters
from ..adapters import PinnedBufferPool
from ..store import SeriesStore
from ._classifier import (
    DefaultFrameworkClassifier,
    TensorClassifier,
    chronos_output_to_torch,
    encode_fqn_map_records,
    torch_tensor_to_chronos_view,
)
from ._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    SERIES_META_FILENAME,
    STEP_META_FILENAME,
    atomic_write_bytes,
    atomic_write_json,
    ensure_local_world_size_env,
    get_dist_rank_and_world,
    list_committed_steps,
    open_rank_store_readonly,
    rank_store_dir,
    resolve_step_id,
    step_dir,
)

DCP_METADATA_FILENAME = ".metadata"
_CURRENT_DCP_VERSION = "1.0.0"


@dataclasses.dataclass
class _ChronosStorageItem:
    """Picklable per-item storage descriptor stored inside DCP `Metadata.storage_data`."""

    rank: int
    chronos_name: str
    tensor_class: str
    shape: tuple[int, ...]
    ext_dtype: str | None = None
    is_bytes: bool = False
    small_key: str | None = None


def _read_write_item_bytes(payload: Any) -> bytes:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if isinstance(payload, io.BytesIO):
        return payload.getvalue()
    if hasattr(payload, "seek") and hasattr(payload, "read"):
        payload.seek(0)
        return bytes(payload.read())
    raise TypeError(f"unsupported DCP BYTE_IO payload type {type(payload)!r}")


def _write_item_size_bytes(item: WriteItem, tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


class ChronosStorageWriter(StorageWriter):
    """PyTorch DCP ``StorageWriter`` backed by persistent per-rank ChronosDB ``SeriesStore``s.

    Each rank writes continuously to ``<path>/ranks/rank_<R>/`` across steps so ChronosDB
    maintains hot ``exact_prev_cache`` temporal deltas (``SUB_PREV``/``SUB_KEYFRAME``),
    ``DERIVED_RNE`` compression, and ``CKSU`` summaries across training checkpoints.
    """

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        step_id: int,
        store_kwargs: Mapping[str, Any] | None = None,
        classifier: TensorClassifier | None = None,
        async_write: bool = False,
        pinned_pool: PinnedBufferPool | None = None,
        non_blocking: bool = True,
        flush_on_finish: bool = False,
        buffer_names: set[str] | None = None,
        process_group: Any = None,
    ) -> None:
        super().__init__()
        self.root_path = Path(path)
        self._step_id = int(step_id)
        self._store_kwargs = dict(store_kwargs or {})
        self._classifier: TensorClassifier = classifier or DefaultFrameworkClassifier(
            buffer_names=buffer_names
        )
        self._buffer_names = set(buffer_names) if buffer_names else None
        self._async_write = bool(async_write)
        self._pinned_pool = pinned_pool
        self._non_blocking = bool(non_blocking)
        self._flush_on_finish = bool(flush_on_finish)
        self._process_group = process_group
        self._save_id = str(uuid.uuid4())
        self._is_coordinator = True
        self._rank: int | None = None
        self._use_collectives = True
        self._last_fqn_map: dict[str, list[str]] = {}

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | PathLike[str]) -> bool:
        return FileSystem.validate_checkpoint_id(checkpoint_id)

    def set_step_id(self, step_id: int) -> None:
        """Updates the target `step_id` when reusing this writer across training steps."""
        self._step_id = int(step_id)

    def reset(self, checkpoint_id: str | PathLike[str] | None = None) -> None:
        if checkpoint_id is not None:
            self.root_path = Path(checkpoint_id)
        self._save_id = str(uuid.uuid4())

    def set_up_storage_writer(self, is_coordinator: bool, *args: Any, **kwargs: Any) -> None:
        self._is_coordinator = bool(is_coordinator)
        if self._process_group is None and "process_group" in kwargs:
            self._process_group = kwargs["process_group"]
        rank_kw = kwargs.get("rank")
        if rank_kw is not None:
            self._rank = int(rank_kw)
        else:
            rank, _ = get_dist_rank_and_world(self._process_group)
            self._rank = rank
        self._use_collectives = bool(kwargs.get("use_collectives", True))
        _, world_size = get_dist_rank_and_world(self._process_group)
        ensure_local_world_size_env(world_size)
        self.root_path.mkdir(parents=True, exist_ok=True)
        (self.root_path / "ranks").mkdir(parents=True, exist_ok=True)
        (self.root_path / "steps").mkdir(parents=True, exist_ok=True)

    def storage_meta(self) -> StorageMeta | None:
        return StorageMeta(checkpoint_id=self.root_path, save_id=self._save_id)

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:
        rank = (
            self._rank
            if self._rank is not None
            else get_dist_rank_and_world(self._process_group)[0]
        )
        if plan.storage_data is None:
            return dataclasses.replace(plan, storage_data={"rank": rank})
        return plan

    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:
        out: list[SavePlan] = []
        for idx, plan in enumerate(plans):
            if plan.storage_data is None:
                out.append(dataclasses.replace(plan, storage_data={"rank": idx}))
            else:
                out.append(plan)
        return out

    def _active_rank(self, plan: SavePlan) -> int:
        if isinstance(plan.storage_data, Mapping) and "rank" in plan.storage_data:
            return int(plan.storage_data["rank"])
        if self._rank is not None:
            return self._rank
        return get_dist_rank_and_world(self._process_group)[0]

    def _prune_uncommitted_orphan_steps(self, store: SeriesStore, rank: int) -> SeriesStore:
        """Removes uncommitted crash-orphan steps from `store` before re-ingesting `self._step_id`."""
        if self._step_id not in store.step_ids:
            return store
        committed = set(
            list_committed_steps(
                self.root_path,
                marker_filename=DCP_METADATA_FILENAME,
                intersect_ranks=False,
            )
        )
        if self._step_id in committed:
            return store
        keep = [sid for sid in store.step_ids if sid in committed]
        if keep:
            store.prune_steps(keep)
            return store
        # Every step in this rank store was uncommitted (e.g., crash on first step): reset cleanly.
        GLOBAL_RANK_STORE_CACHE.evict_rank(self.root_path, rank)
        shutil.rmtree(rank_store_dir(self.root_path, rank), ignore_errors=True)
        return GLOBAL_RANK_STORE_CACHE.get_or_open(
            self.root_path,
            rank,
            store_kwargs=self._store_kwargs,
            recover=True,
        )

    def write_data(self, plan: SavePlan, planner: SavePlanner) -> Future[list[WriteResult]]:
        rank = self._active_rank(plan)
        tensor_items: list[tuple[int, WriteItem, torch.Tensor]] = []
        byte_items: list[tuple[int, WriteItem, bytes]] = []
        fqn_counts: dict[str, int] = {}

        for idx, item in enumerate(plan.items):
            payload = planner.resolve_data(item)
            if item.type == WriteItemType.BYTE_IO:
                byte_items.append((idx, item, _read_write_item_bytes(payload)))
            else:
                if not isinstance(payload, torch.Tensor):
                    raise TypeError(
                        f"expected torch.Tensor for DCP item {item.index}, got {type(payload)!r}"
                    )
                fqn = item.index.fqn
                fqn_counts[fqn] = fqn_counts.get(fqn, 0) + 1
                tensor_items.append((idx, item, payload))

        # Build classification keys: keep plain FQN when 1 chunk exists on this rank so
        # `Master`/`Derived`/`M`/`V` align on `schema.name`, disambiguating multi-chunk FQNs.
        classify_pairs: list[tuple[str, torch.Tensor]] = []
        item_classify_keys: list[str] = []
        fqn_seen: dict[str, int] = {}
        for _idx, item, tensor in tensor_items:
            fqn = item.index.fqn
            if fqn_counts[fqn] == 1:
                c_key = fqn
            else:
                chunk_i = fqn_seen.get(fqn, 0)
                fqn_seen[fqn] = chunk_i + 1
                c_key = f"{fqn}__chunk{chunk_i}"
            item_classify_keys.append(c_key)
            classify_pairs.append((c_key, tensor))

        classified = self._classifier.classify_batch(classify_pairs, buffer_names=self._buffer_names)
        self._last_fqn_map = {
            c_key: [cls.canonical_name, cls.tensor_class]
            for c_key, cls in classified.items()
        }

        tensors_for_store: dict[tuple[str, str], Any] = {}
        write_results: list[WriteResult | None] = [None] * len(plan.items)

        for (idx, item, tensor), c_key in zip(tensor_items, item_classify_keys, strict=True):
            cls = classified[c_key]
            storage_tensor, ext_dt = torch_tensor_to_chronos_view(tensor)
            tensors_for_store[(cls.canonical_name, cls.tensor_class)] = storage_tensor
            shape = tuple(int(d) for d in tensor.shape)
            write_results[idx] = WriteResult(
                index=item.index,
                size_in_bytes=_write_item_size_bytes(item, tensor),
                storage_data=_ChronosStorageItem(
                    rank=rank,
                    chronos_name=cls.canonical_name,
                    tensor_class=cls.tensor_class,
                    shape=shape,
                    ext_dtype=ext_dt,
                    is_bytes=False,
                    small_key=None,
                ),
            )

        small_records = encode_fqn_map_records(classified)
        for idx, item, raw_bytes in byte_items:
            small_key = f"__dcp_bytes__:{idx}:{item.index.fqn}"
            small_records[small_key] = raw_bytes
            write_results[idx] = WriteResult(
                index=item.index,
                size_in_bytes=len(raw_bytes),
                storage_data=_ChronosStorageItem(
                    rank=rank,
                    chronos_name=item.index.fqn,
                    tensor_class="buffer",
                    shape=(),
                    ext_dtype=None,
                    is_bytes=True,
                    small_key=small_key,
                ),
            )

        finalized_results: list[WriteResult] = []
        for wr in write_results:
            assert wr is not None
            finalized_results.append(wr)

        store = GLOBAL_RANK_STORE_CACHE.get_or_open(
            self.root_path,
            rank,
            store_kwargs=self._store_kwargs,
            recover=True,
        )
        store = self._prune_uncommitted_orphan_steps(store, rank)

        fut: Future[list[WriteResult]] = Future()
        if self._async_write:
            adapters.ingest_torch_checkpoint_async(
                store,
                self._step_id,
                tensors_for_store,
                small_records=small_records,
                non_blocking=self._non_blocking,
                pinned_pool=self._pinned_pool,
                zero_copy_pinned=self._pinned_pool is not None,
            )

            def _await_and_complete() -> None:
                try:
                    store.wait_async()
                    if self._flush_on_finish:
                        store.flush()
                    fut.set_result(finalized_results)
                except BaseException as exc:
                    fut.set_exception(cast(Any, exc))

            t = threading.Thread(
                target=_await_and_complete,
                name=f"chronos-dcp-wait-r{rank}",
                daemon=True,
            )
            t.start()
            return fut

        adapters.ingest_torch_checkpoint(
            store,
            self._step_id,
            tensors_for_store,
            small_records=small_records,
            non_blocking=self._non_blocking,
            pinned_pool=self._pinned_pool,
        )
        if self._flush_on_finish:
            store.flush()
        fut.set_result(finalized_results)
        return fut

    def finish(self, metadata: Metadata, results: list[list[WriteResult]]) -> None:
        metadata.version = _CURRENT_DCP_VERSION
        storage_md: dict[MetadataIndex, _ChronosStorageItem] = {}
        ranks_seen: set[int] = set()
        for wr_list in results:
            for wr in wr_list:
                storage_md[wr.index] = wr.storage_data
                if isinstance(wr.storage_data, _ChronosStorageItem):
                    ranks_seen.add(wr.storage_data.rank)
        metadata.storage_data = storage_md
        metadata.storage_meta = self.storage_meta()

        if self._is_coordinator:
            sdir = step_dir(self.root_path, self._step_id)
            sdir.mkdir(parents=True, exist_ok=True)
            _, world_size = get_dist_rank_and_world(self._process_group)
            atomic_write_json(
                sdir / STEP_META_FILENAME,
                {
                    "format": "chronosdb-dcp-v1",
                    "step_id": self._step_id,
                    "world_size": world_size,
                    "ranks": sorted(ranks_seen),
                    "timestamp_unix": time.time(),
                    "dcp_version": _CURRENT_DCP_VERSION,
                },
            )
            atomic_write_json(
                self.root_path / SERIES_META_FILENAME,
                {
                    "format": "chronosdb-dcp-v1",
                    "latest_step_id": self._step_id,
                    "world_size": world_size,
                    "ranks": sorted(ranks_seen),
                },
            )
            # Write `.metadata` commit marker LAST so `list_committed_steps` never sees a partially committed step.
            atomic_write_bytes(sdir / DCP_METADATA_FILENAME, pickle.dumps(metadata))


class ChronosStorageReader(StorageReader):
    """PyTorch DCP ``StorageReader`` with selective batch reads and N-D resharding slices."""

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        step_id: int | Literal["latest"] = "latest",
        open_recover: bool = False,
        process_group: Any = None,
    ) -> None:
        super().__init__()
        self.root_path = Path(path)
        self._requested_step_id: int | Literal["latest"] = step_id
        self._resolved_step_id: int | None = None
        self._open_recover = bool(open_recover)
        self._process_group = process_group
        self._load_id = str(uuid.uuid4())
        self.storage_data: dict[MetadataIndex, _ChronosStorageItem] = {}
        self._rank: int | None = None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | PathLike[str]) -> bool:
        return FileSystem.validate_checkpoint_id(checkpoint_id)

    def reset(self, checkpoint_id: str | PathLike[str] | None = None) -> None:
        if checkpoint_id is not None:
            self.root_path = Path(checkpoint_id)
        self.storage_data = {}
        self._resolved_step_id = None
        self._load_id = str(uuid.uuid4())

    def _ensure_step_id(self) -> int:
        if self._resolved_step_id is None:
            self._resolved_step_id = resolve_step_id(
                self.root_path,
                self._requested_step_id,
                marker_filename=DCP_METADATA_FILENAME,
                open_recover=self._open_recover,
            )
        return self._resolved_step_id

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        sid = self._ensure_step_id()
        md_path = step_dir(self.root_path, sid) / DCP_METADATA_FILENAME
        metadata: Metadata = pickle.loads(md_path.read_bytes())
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = StorageMeta()
        assert metadata.storage_meta is not None
        metadata.storage_meta.load_id = self._load_id
        return metadata

    def set_up_storage_reader(
        self,
        metadata: Metadata,
        is_coordinator: bool,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        _ = is_coordinator
        if self._process_group is None and "process_group" in kwargs:
            self._process_group = kwargs["process_group"]
        if metadata.storage_data is None:
            raise AssertionError("storage_data must not be None in DCP metadata")
        self.storage_data = metadata.storage_data
        rank_kw = kwargs.get("rank")
        self._rank = (
            int(rank_kw)
            if rank_kw is not None
            else get_dist_rank_and_world(self._process_group)[0]
        )

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        return plans

    def _borrow_rank_store(self, rank: int) -> tuple[SeriesStore, bool]:
        cached = GLOBAL_RANK_STORE_CACHE.get_if_open(self.root_path, rank)
        if cached is not None:
            return cached, False
        r_dir = rank_store_dir(self.root_path, rank)
        if not self._open_recover:
            return open_rank_store_readonly(r_dir), True
        if not ((r_dir / "manifest.bin").exists() or (r_dir / "manifest.bin.prev").exists()):
            raise FileNotFoundError(f"ChronosDB rank store not found at {r_dir}")
        store, _rep = SeriesStore.open_recover(r_dir)
        return store, True

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        sid = self._ensure_step_id()
        per_rank: dict[int, list[ReadItem]] = {}
        for req in plan.items:
            item_md = self.storage_data[req.storage_index]
            per_rank.setdefault(item_md.rank, []).append(req)

        for src_rank, reqs in per_rank.items():
            store, should_close = self._borrow_rank_store(src_rank)
            try:
                byte_reqs = [r for r in reqs if r.type == LoadItemType.BYTE_IO]
                tensor_reqs = [r for r in reqs if r.type != LoadItemType.BYTE_IO]

                if byte_reqs:
                    smalls = store.read_small_records(sid)
                    for req in byte_reqs:
                        item_md = self.storage_data[req.storage_index]
                        if item_md.small_key is None or item_md.small_key not in smalls:
                            raise KeyError(
                                f"missing DCP BYTE_IO record {item_md.small_key!r} at step {sid}"
                            )
                        bio = io.BytesIO(smalls[item_md.small_key])
                        bio.seek(0)
                        planner.load_bytes(req, bio)

                full_reqs: list[tuple[ReadItem, _ChronosStorageItem]] = []
                slice_reqs: list[tuple[ReadItem, _ChronosStorageItem]] = []
                for req in tensor_reqs:
                    item_md = self.storage_data[req.storage_index]
                    offsets = tuple(int(o) for o in req.storage_offsets)
                    lengths = tuple(int(ln) for ln in req.lengths)
                    stored_shape = tuple(int(d) for d in item_md.shape)
                    if (
                        len(offsets) == len(stored_shape)
                        and all(o == 0 for o in offsets)
                        and lengths == stored_shape
                    ):
                        full_reqs.append((req, item_md))
                    else:
                        slice_reqs.append((req, item_md))

                if full_reqs:
                    keys = [(md.chronos_name, md.tensor_class) for _, md in full_reqs]
                    decoded_list = store.read_tensors(sid, keys)
                    for (req, md), out in zip(full_reqs, decoded_list, strict=True):
                        src_t = chronos_output_to_torch(out, ext_dtype=md.ext_dtype)
                        target_t = planner.resolve_tensor(req).detach()
                        if target_t.size() != src_t.size():
                            raise AssertionError(
                                f"req {req.storage_index} size mismatch {tuple(target_t.size())} vs {tuple(src_t.size())}"
                            )
                        target_t.copy_(src_t)
                        planner.commit_tensor(req, target_t)

                for req, md in slice_reqs:
                    offsets_l = [int(o) for o in req.storage_offsets]
                    lengths_l = [int(ln) for ln in req.lengths]
                    out = store.read_tensor_nd_slice(
                        sid,
                        md.chronos_name,
                        offsets_l,
                        lengths_l,
                        tensor_class=md.tensor_class,
                    )
                    src_t = chronos_output_to_torch(out, ext_dtype=md.ext_dtype)
                    target_t = planner.resolve_tensor(req).detach()
                    if target_t.size() != src_t.size():
                        raise AssertionError(
                            f"req {req.storage_index} slice size mismatch {tuple(target_t.size())} vs {tuple(src_t.size())}"
                        )
                    target_t.copy_(src_t)
                    planner.commit_tensor(req, target_t)
            finally:
                if should_close:
                    store.close()

        fut: Future[None] = Future()
        fut.set_result(None)
        return fut


def list_dcp_steps(
    root_path: str | PathLike[str],
    *,
    include_analytics_only: bool = False,
    open_recover: bool = False,
) -> list[int]:
    """Lists committed DCP `step_id`s restorable across all ranks under `root_path`."""
    return list_committed_steps(
        root_path,
        marker_filename=DCP_METADATA_FILENAME,
        include_analytics_only=include_analytics_only,
        open_recover=open_recover,
    )


def save_dcp(
    state_dict: dict[str, Any],
    root_path: str | PathLike[str],
    step_id: int,
    *,
    process_group: Any = None,
    no_dist: bool = False,
    **writer_kwargs: Any,
) -> Metadata:
    """Saves `state_dict` synchronously into a ChronosDB DCP series at `step_id`."""
    writer = ChronosStorageWriter(
        root_path, step_id=step_id, process_group=process_group, **writer_kwargs
    )
    return cast(Any, dcp).save(
        state_dict,
        storage_writer=writer,
        process_group=process_group,
        no_dist=no_dist,
    )


def async_save_dcp(
    state_dict: dict[str, Any],
    root_path: str | PathLike[str],
    step_id: int,
    *,
    process_group: Any = None,
    no_dist: bool = False,
    **writer_kwargs: Any,
) -> Any:
    """Asynchronously saves `state_dict` into a ChronosDB DCP series at `step_id`."""
    writer = ChronosStorageWriter(
        root_path,
        step_id=step_id,
        async_write=True,
        process_group=process_group,
        **writer_kwargs,
    )
    return cast(Any, dcp).async_save(
        state_dict,
        storage_writer=writer,
        process_group=process_group,
        no_dist=no_dist,
    )


def load_dcp(
    state_dict: dict[str, Any],
    root_path: str | PathLike[str],
    *,
    step_id: int | Literal["latest"] = "latest",
    process_group: Any = None,
    no_dist: bool = False,
    open_recover: bool = False,
) -> None:
    """Loads `state_dict` (including automatic resharding) from a ChronosDB DCP series."""
    reader = ChronosStorageReader(
        root_path,
        step_id=step_id,
        open_recover=open_recover,
        process_group=process_group,
    )
    cast(Any, dcp).load(
        state_dict,
        storage_reader=reader,
        process_group=process_group,
        no_dist=no_dist,
    )


__all__ = [
    "ChronosStorageReader",
    "ChronosStorageWriter",
    "async_save_dcp",
    "list_dcp_steps",
    "load_dcp",
    "save_dcp",
]
