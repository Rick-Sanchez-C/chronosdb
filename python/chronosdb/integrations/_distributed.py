"""Shared distributed layout, atomic metadata persistence, and rank store lifecycle helpers."""

from __future__ import annotations

import atexit
import json
import os
import threading
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Literal

from ..store import SeriesStore

SERIES_META_FILENAME = "series_meta.json"
STEP_META_FILENAME = "chronos_step.json"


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
    if world_size is not None and world_size > 1:
        os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
        return
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            ws = int(dist.get_world_size())
            if ws > 1:
                # Best-effort single-node default when LOCAL_WORLD_SIZE wasn't exported by torchrun.
                try:
                    import torch

                    n_dev = torch.cuda.device_count() if torch.cuda.is_available() else ws
                    local_ws = min(ws, max(1, n_dev))
                except Exception:
                    local_ws = ws
                os.environ["LOCAL_WORLD_SIZE"] = str(local_ws)
    except ImportError:
        pass


def rank_store_dir(root: str | PathLike[str], rank: int) -> Path:
    return Path(root) / "ranks" / f"rank_{int(rank):05d}"


def step_dir(root: str | PathLike[str], step_id: int) -> Path:
    return Path(root) / "steps" / f"step_{int(step_id):09d}"


def atomic_write_bytes(path: str | PathLike[str], payload: bytes) -> Path:
    """Atomically writes `payload` to `path` using `.tmp` + `flush` + `os.fsync` + `os.replace`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_json(path: str | PathLike[str], obj: Any) -> Path:
    data = json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")
    return atomic_write_bytes(path, data)


def open_or_create_rank_store(
    store_path: str | PathLike[str],
    *,
    store_kwargs: Mapping[str, Any] | None = None,
    recover: bool = True,
) -> SeriesStore:
    """Opens an existing rank `SeriesStore` (with crash recovery by default) or creates a new one."""
    p = Path(store_path)
    kwargs = dict(store_kwargs or {})
    if (p / "manifest.bin").exists():
        open_keys = {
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
        open_kwargs = {k: v for k, v in kwargs.items() if k in open_keys}
        if recover:
            store, _rep = SeriesStore.open_recover(p, **open_kwargs)
            return store
        return SeriesStore.open(p, **open_kwargs)
    p.mkdir(parents=True, exist_ok=True)
    return SeriesStore.create(p, **kwargs)


def list_committed_steps(
    root: str | PathLike[str],
    *,
    marker_filename: str = STEP_META_FILENAME,
) -> list[int]:
    """Lists committed distributed `step_id`s that contain `marker_filename` in `<root>/steps/`."""
    steps_root = Path(root) / "steps"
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
    found.sort()
    return found


def resolve_step_id(
    root: str | PathLike[str],
    step_id: int | Literal["latest"] = "latest",
    *,
    marker_filename: str = STEP_META_FILENAME,
) -> int:
    if isinstance(step_id, str):
        if step_id != "latest":
            raise ValueError(f"unsupported step_id selector {step_id!r}; expected int or 'latest'")
        steps = list_committed_steps(root, marker_filename=marker_filename)
        if not steps:
            raise FileNotFoundError(
                f"no committed ChronosDB steps (missing {marker_filename}) in {Path(root)}"
            )
        return steps[-1]
    sid = int(step_id)
    sdir = step_dir(root, sid)
    if not (sdir / marker_filename).is_file():
        raise FileNotFoundError(
            f"step {sid} not committed (missing {sdir / marker_filename})"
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
        store_kwargs: Mapping[str, Any] | None = None,
        recover: bool = True,
    ) -> SeriesStore:
        key = (Path(root).resolve(), int(rank))
        with self._lock:
            existing = self._stores.get(key)
            if existing is not None and not existing.closed:
                return existing
            store = open_or_create_rank_store(
                rank_store_dir(key[0], rank),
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
