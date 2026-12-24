"""Shared distributed layout, atomic metadata persistence, and rank store lifecycle helpers."""

from __future__ import annotations

import atexit
import json
import os
import pickle
import random
import secrets
import threading
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .._core import ChronosStateError
from ..store import SeriesStore

SERIES_META_FILENAME = "series_meta.json"
STEP_META_FILENAME = "chronos_step.json"

_READONLY_OPEN_STORE_KEYS = frozenset(
    {
        "fast_ingest",
        "max_view_cache_bytes",
        "max_exact_prev_cache_bytes",
        "segment_max_bytes",
        "direct_segment_threshold_bytes",
        "min_delta_savings_pct",
        "m_max_chain_depth",
        "max_keyframe_span",
        "async_staging_pool_bytes",
        "async_staging_pressure_relief",
        "async_staging_min_avail_bytes",
        "async_staging_min_avail_pct",
    }
)

_OPEN_STORE_KEYS = _READONLY_OPEN_STORE_KEYS | frozenset(
    {
        "early_batch_reset",
        "auto_prune_keep_steps",
        "disable_auto_prune",
        "auto_prune_keep_views",
    }
)


def get_dist_rank_and_world(process_group: Any = None) -> tuple[int, int]:
    """Returns `(rank, world_size)` using `torch.distributed` when initialized, else `(0, 1)`."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            if process_group is not None:
                return int(dist.get_rank(process_group)), int(dist.get_world_size(process_group))
            return int(dist.get_rank()), int(dist.get_world_size())
    except ImportError:
        pass
    return 0, 1


def ensure_local_world_size_env(world_size: int | None = None) -> None:
    """Sets `LOCAL_WORLD_SIZE` if unset so ChronosDB `'auto'` RAM budgets scale cleanly across ranks."""
    if "LOCAL_WORLD_SIZE" in os.environ:
        return
    ws: int | None = int(world_size) if world_size is not None else None
    if ws is None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                ws = int(dist.get_world_size())
        except ImportError:
            ws = None
    if ws is not None and ws > 1:
        local_ws = ws
        try:
            import torch

            if torch.cuda.is_available():
                n_dev = int(torch.cuda.device_count())
                if n_dev > 0:
                    local_ws = min(ws, n_dev)
        except Exception:
            local_ws = ws
        os.environ["LOCAL_WORLD_SIZE"] = str(local_ws)


def rank_store_dir(root: str | PathLike[str], rank: int) -> Path:
    return Path(root) / "ranks" / f"rank_{int(rank):05d}"


def step_dir(root: str | PathLike[str], step_id: int) -> Path:
    return Path(root) / "steps" / f"step_{int(step_id):09d}"


def _fsync_dir(dir_path: Path) -> None:
    flags = os.O_RDONLY
    try:
        fd = os.open(dir_path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | PathLike[str], payload: bytes) -> Path:
    """Atomically writes `payload` to `path` using unique `.tmp` + `flush` + `os.fsync` + `os.replace` + dir `fsync`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(
        f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    )
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        _fsync_dir(dest.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_json(path: str | PathLike[str], obj: Any) -> Path:
    data = json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")
    return atomic_write_bytes(path, data)


def capture_rng_bytes() -> bytes:
    """Captures Python, NumPy, PyTorch CPU, and CUDA RNG states as pickled bytes."""
    import torch

    payload: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def restore_rng_bytes(raw: bytes) -> None:
    """Restores Python, NumPy, PyTorch CPU, and CUDA RNG states from pickled bytes."""
    import torch

    payload = pickle.loads(raw)
    if "python" in payload:
        random.setstate(payload["python"])
    if "numpy" in payload:
        np.random.set_state(payload["numpy"])
    if "torch_cpu" in payload:
        torch.set_rng_state(payload["torch_cpu"])
    if "torch_cuda_all" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["torch_cuda_all"])


def open_or_create_rank_store(
    store_path: str | PathLike[str],
    *,
    store_kwargs: Mapping[str, Any] | None = None,
    recover: bool = True,
) -> SeriesStore:
    """Opens an existing rank `SeriesStore` (including `.prev` manifest recovery) or creates a new one."""
    p = Path(store_path)
    kwargs = dict(store_kwargs or {})
    has_existing = (p / "manifest.bin").exists() or (
        recover and (p / "manifest.bin.prev").exists()
    )
    if has_existing:
        open_kwargs = {k: v for k, v in kwargs.items() if k in _OPEN_STORE_KEYS}
        if recover:
            store, _rep = SeriesStore.open_recover(p, **open_kwargs)
            return store
        return SeriesStore.open(p, **open_kwargs)
    p.mkdir(parents=True, exist_ok=True)
    create_kwargs = {k: v for k, v in kwargs.items() if k != "disable_auto_prune"}
    return SeriesStore.create(p, **create_kwargs)


def open_rank_store_readonly(
    store_path: str | PathLike[str],
    *,
    store_kwargs: Mapping[str, Any] | None = None,
) -> SeriesStore:
    """Strictly opens an existing `SeriesStore` without creating or mutating WAL/temp files."""
    p = Path(store_path)
    if not (p / "manifest.bin").exists():
        raise FileNotFoundError(f"ChronosDB store not found at {p}")
    open_kwargs = {
        k: v for k, v in (store_kwargs or {}).items() if k in _READONLY_OPEN_STORE_KEYS
    }
    return SeriesStore.open(p, **open_kwargs)


def _intersect_rank_step_ids(
    root: Path,
    *,
    include_analytics_only: bool = False,
    open_recover: bool = False,
) -> set[int] | None:
    ranks_dir = root / "ranks"
    if not ranks_dir.is_dir():
        return None
    rank_entries: list[tuple[int, Path]] = []
    for entry in sorted(ranks_dir.iterdir()):
        if (
            entry.is_dir()
            and entry.name.startswith("rank_")
            and entry.name[5:].isdigit()
            and (
                (entry / "manifest.bin").is_file()
                or (entry / "manifest.bin.prev").is_file()
            )
        ):
            rank_entries.append((int(entry.name[5:]), entry))
    if not rank_entries:
        return None
    intersection: set[int] | None = None
    for rank_id, rdir in rank_entries:
        cached = GLOBAL_RANK_STORE_CACHE.get_if_open(root, rank_id)
        if cached is not None:
            sids = set(
                cached.analytics_step_ids if include_analytics_only else cached.step_ids
            )
        else:
            if open_recover:
                store, _rep = SeriesStore.open_recover(rdir)
            else:
                store = open_rank_store_readonly(rdir)
            try:
                sids = set(
                    store.analytics_step_ids
                    if include_analytics_only
                    else store.step_ids
                )
            finally:
                store.close()
        intersection = sids if intersection is None else (intersection & sids)
    return intersection


def list_committed_steps(
    root: str | PathLike[str],
    *,
    marker_filename: str = STEP_META_FILENAME,
    include_analytics_only: bool = False,
    open_recover: bool = False,
    intersect_ranks: bool = True,
) -> list[int]:
    """Lists committed distributed `step_id`s restorable across all rank stores under `root`."""
    root_path = Path(root)
    steps_root = root_path / "steps"
    if not steps_root.exists():
        return []
    found: list[int] = []
    for entry in steps_root.iterdir():
        if not entry.is_dir() or not entry.name.startswith("step_"):
            continue
        suffix = entry.name[len("step_") :]
        if not suffix.isdigit():
            continue
        if (entry / marker_filename).is_file():
            found.append(int(suffix))
    if not found:
        return []
    found.sort()
    if intersect_ranks:
        rank_intersection = _intersect_rank_step_ids(
            root_path,
            include_analytics_only=include_analytics_only,
            open_recover=open_recover,
        )
        if rank_intersection is not None:
            found = [sid for sid in found if sid in rank_intersection]
    return found


def resolve_step_id(
    root: str | PathLike[str],
    step_id: int | Literal["latest"] = "latest",
    *,
    marker_filename: str = STEP_META_FILENAME,
    open_recover: bool = False,
) -> int:
    root_path = Path(root)
    if isinstance(step_id, str):
        if step_id != "latest":
            raise ValueError(f"unsupported step_id selector {step_id!r}; expected int or 'latest'")
        steps = list_committed_steps(
            root_path,
            marker_filename=marker_filename,
            open_recover=open_recover,
        )
        if not steps:
            raise FileNotFoundError(
                f"no restorable committed ChronosDB steps (marker {marker_filename}) in {root_path}"
            )
        return steps[-1]
    sid = int(step_id)
    sdir = step_dir(root_path, sid)
    if not (sdir / marker_filename).is_file():
        raise FileNotFoundError(
            f"step {sid} not committed (missing {sdir / marker_filename})"
        )
    rank_intersection = _intersect_rank_step_ids(
        root_path,
        include_analytics_only=False,
        open_recover=open_recover,
    )
    if rank_intersection is not None and sid not in rank_intersection:
        raise ChronosStateError(
            f"step {sid} was pruned to AnalyticsOnly on one or more ranks and cannot be restored"
        )
    return sid


class RankStoreCache:
    """Process-local cache keeping per-rank `SeriesStore` handles open across training steps.

    Keeping the handle open preserves `exact_prev_cache` and `view_prev_cache` in RAM across
    successive checkpoint steps so `SUB_PREV` delta compression stays hot.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stores: dict[tuple[Path, int], SeriesStore] = {}

    def get_or_open(
        self,
        root: str | PathLike[str],
        rank: int,
        *,
        store_path: str | PathLike[str] | None = None,
        store_kwargs: Mapping[str, Any] | None = None,
        recover: bool = True,
    ) -> SeriesStore:
        key = (Path(root).resolve(), int(rank))
        target_path = Path(store_path) if store_path is not None else rank_store_dir(key[0], rank)
        with self._lock:
            existing = self._stores.get(key)
            if existing is not None and not existing.closed:
                return existing
            store = open_or_create_rank_store(
                target_path,
                store_kwargs=store_kwargs,
                recover=recover,
            )
            self._stores[key] = store
            return store

    def get_if_open(self, root: str | PathLike[str], rank: int) -> SeriesStore | None:
        key = (Path(root).resolve(), int(rank))
        with self._lock:
            existing = self._stores.get(key)
            if existing is not None and not existing.closed:
                return existing
            return None

    def evict_rank(self, root: str | PathLike[str], rank: int) -> None:
        key = (Path(root).resolve(), int(rank))
        with self._lock:
            store = self._stores.pop(key, None)
        if store is not None and not store.closed:
            store.close()

    def close_root(self, root: str | PathLike[str]) -> None:
        target = Path(root).resolve()
        with self._lock:
            keys = [k for k in self._stores if k[0] == target]
            stores = [self._stores.pop(k) for k in keys]
        for s in stores:
            if not s.closed:
                s.close()

    def close_all(self) -> None:
        with self._lock:
            stores = list(self._stores.values())
            self._stores.clear()
        for s in stores:
            if not s.closed:
                try:
                    s.close()
                except Exception:
                    pass


GLOBAL_RANK_STORE_CACHE = RankStoreCache()
atexit.register(GLOBAL_RANK_STORE_CACHE.close_all)
