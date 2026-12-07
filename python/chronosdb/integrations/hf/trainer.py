"""Native Hugging Face `transformers.TrainerCallback` and resume helpers backed by ChronosDB."""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ... import adapters
from ...adapters import PinnedBufferPool
from .._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    atomic_write_bytes,
    get_dist_rank_and_world,
    list_committed_steps,
)
from ..dcp import DCP_METADATA_FILENAME
from ..fsdp2 import ChronosFSDP2Checkpointer, read_distributed_summary
from ._train_state import (
    collect_training_payload,
    has_dtensors,
    open_or_get_hf_store,
    resolve_hf_step_id,
    resolve_hf_store_for_read,
    restore_training_payload,
)
from .safetensors_sharded import HF_FILE_RECORD_PREFIX, export_hf_checkpoint

TRAINER_STATE_RECORD_KEY = "__chronos_trainer_state__"
_LOGGER = logging.getLogger(__name__)


def _resolve_trainer_callback_base() -> type[Any]:
    try:
        mod = importlib.import_module("transformers")
        cb_cls = getattr(mod, "TrainerCallback", None)
        if isinstance(cb_cls, type):
            return cb_cls
    except ImportError:
        pass
    return object


if TYPE_CHECKING:
    _TrainerCallbackBase = object
else:
    _TrainerCallbackBase = _resolve_trainer_callback_base()


def _extract_hf_config_bytes(model: Any) -> bytes | None:
    unwrapped = getattr(model, "module", model)
    cfg = getattr(unwrapped, "config", None)
    if cfg is None:
        return None
    if hasattr(cfg, "to_json_string") and callable(cfg.to_json_string):
        return str(cfg.to_json_string()).encode("utf-8")
    if hasattr(cfg, "to_dict") and callable(cfg.to_dict):
        return json.dumps(cfg.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    if isinstance(cfg, Mapping):
        return json.dumps(dict(cfg), indent=2, sort_keys=True).encode("utf-8")
    return None


def _serialize_trainer_state(state: Any) -> dict[str, Any]:
    if state is None:
        return {}
    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        raw = dataclasses.asdict(state)
    elif isinstance(state, Mapping):
        raw = dict(state)
    else:
        raw = {
            k: v
            for k, v in vars(state).items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool, list, dict, type(None)))
        }
    return raw


class ChronosTrainerCallback(_TrainerCallbackBase):
    """Drop-in Hugging Face `TrainerCallback` streaming checkpoints through ChronosDB v2.

    Supports single-GPU/CPU, DDP (rank-0 capture), and FSDP2 (`DTensor` routed automatically
    through :class:`chronosdb.integrations.fsdp2.ChronosFSDP2Checkpointer`). Reuses warm rank
    ``SeriesStore`` handles and pinned host staging pools across steps for ``SUB_PREV`` deltas,
    ``DERIVED_RNE``, and zero-copy async handoff.
    """

    def __init__(
        self,
        checkpoint_dir: str | PathLike[str],
        *,
        async_save: bool = True,
        pinned_pool_bytes: int | None = 256 * 1024 * 1024,
        store_kwargs: Mapping[str, Any] | None = None,
        non_blocking: bool = True,
        log_forensics: bool = False,
        save_rng: bool = True,
        export_final_hf_dir: str | PathLike[str] | None = None,
        max_shard_size: int | str = "5GB",
        on_forensics: Any = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.async_save = bool(async_save)
        self.store_kwargs = dict(store_kwargs or {})
        self.non_blocking = bool(non_blocking)
        self.log_forensics = bool(log_forensics)
        self.save_rng = bool(save_rng)
        self.export_final_hf_dir = Path(export_final_hf_dir) if export_final_hf_dir is not None else None
        self.max_shard_size = max_shard_size
        self.on_forensics = on_forensics

        self._pinned_pool: PinnedBufferPool | None = (
            PinnedBufferPool(max_bytes=pinned_pool_bytes)
            if pinned_pool_bytes is not None
            else None
        )
        self._fsdp2: ChronosFSDP2Checkpointer | None = None
        self._last_saved_step: int | None = None
        self._used_fsdp2 = False
        self._saved_hf_config_bytes: bytes | None = None
        self._forensics_history: list[dict[str, Any]] = []

    @property
    def forensics_history(self) -> list[dict[str, Any]]:
        return list(self._forensics_history)

    def _get_fsdp2(self) -> ChronosFSDP2Checkpointer:
        if self._fsdp2 is None:
            self._fsdp2 = ChronosFSDP2Checkpointer(
                self.checkpoint_dir,
                store_kwargs=self.store_kwargs,
                pinned_pool=self._pinned_pool,
                non_blocking=self.non_blocking,
            )
        return self._fsdp2

    def _record_forensics(self, step_id: int, *, used_fsdp2: bool) -> dict[str, Any] | None:
        sums: Mapping[str, Any]
        try:
            if used_fsdp2:
                sums = read_distributed_summary(self.checkpoint_dir, step_ids=[step_id]).get(step_id, {})
            else:
                rank, _ws = get_dist_rank_and_world()
                if rank != 0:
                    return None
                store = GLOBAL_RANK_STORE_CACHE.get_if_open(self.checkpoint_dir, 0)
                if store is None:
                    return None
                sums = store.read_summary([step_id]).get(step_id, {})
        except Exception as exc:
            _LOGGER.debug("ChronosTrainerCallback forensics unavailable for step %s: %s", step_id, exc)
            return None

        if not sums:
            return None
        total_nonfinite = sum(int(s.nonfinite) for s in sums.values())
        max_w_norm = max((float(s.w_norm) for s in sums.values()), default=0.0)
        finite_ratios = [
            float(s.upd_ratio)
            for s in sums.values()
            if getattr(s, "has_upd_ref", False) and float(s.upd_ratio) == float(s.upd_ratio)
        ]
        record = {
            "step_id": int(step_id),
            "num_tensors": len(sums),
            "nonfinite": total_nonfinite,
            "max_w_norm": max_w_norm,
            "max_upd_ratio": max(finite_ratios, default=0.0),
        }
        self._forensics_history.append(record)
        if callable(self.on_forensics):
            self.on_forensics(record)
        return record

    def wait(self) -> None:
        if self._fsdp2 is not None:
            self._fsdp2.wait()
        store = GLOBAL_RANK_STORE_CACHE.get_if_open(self.checkpoint_dir, 0)
        if store is not None:
            store.wait_async()

    def close(self) -> None:
        self.wait()
        if self._fsdp2 is not None:
            self._fsdp2.close()
            self._fsdp2 = None
        else:
            GLOBAL_RANK_STORE_CACHE.close_root(self.checkpoint_dir)
        if self._pinned_pool is not None:
            self._pinned_pool.clear()

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is None:
            return control
        optimizer = kwargs.get("optimizer")
        lr_scheduler = kwargs.get("lr_scheduler")
        step_id = int(getattr(state, "global_step", 0))
        trainer_state_dict = _serialize_trainer_state(state)
        cfg_bytes = _extract_hf_config_bytes(model)
        if cfg_bytes is not None:
            self._saved_hf_config_bytes = cfg_bytes
        rank, _ws = get_dist_rank_and_world()

        if has_dtensors(model, optimizer):
            self._used_fsdp2 = True
            prev_step = self._last_saved_step
            fsdp2 = self._get_fsdp2()
            fsdp2.wait()
            if self.log_forensics and prev_step is not None and self.async_save and rank == 0:
                self._record_forensics(prev_step, used_fsdp2=True)
            extra: dict[str, Any] = {"trainer_state": trainer_state_dict}
            if lr_scheduler is not None:
                extra["lr_scheduler"] = lr_scheduler.state_dict()
            if cfg_bytes is not None:
                extra["hf_config_json"] = cfg_bytes
            fsdp2.save(
                step_id,
                model,
                optimizer,
                extra_state=extra,
                save_rng=self.save_rng,
                async_save=self.async_save,
            )
            self._last_saved_step = step_id
            if self.log_forensics and not self.async_save and rank == 0:
                self._record_forensics(step_id, used_fsdp2=True)
            return control

        if rank != 0:
            return control

        store = open_or_get_hf_store(
            self.checkpoint_dir,
            rank=0,
            store_kwargs=self.store_kwargs,
            recover=True,
        )
        prev_step = self._last_saved_step
        store.wait_async()
        if self.log_forensics and prev_step is not None and self.async_save:
            self._record_forensics(prev_step, used_fsdp2=False)

        extra_records = {
            TRAINER_STATE_RECORD_KEY: json.dumps(trainer_state_dict, sort_keys=True).encode("utf-8")
        }
        if cfg_bytes is not None:
            extra_records[f"{HF_FILE_RECORD_PREFIX}config.json"] = cfg_bytes
        tensors, small_records = collect_training_payload(
            model,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            save_rng=self.save_rng,
            extra_records=extra_records,
        )
        if self.async_save:
            adapters.ingest_torch_checkpoint_async(
                store,
                step_id,
                tensors,
                small_records=small_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
                zero_copy_pinned=self._pinned_pool is not None,
            )
        else:
            adapters.ingest_torch_checkpoint(
                store,
                step_id,
                tensors,
                small_records=small_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
            )
            if self.log_forensics:
                self._record_forensics(step_id, used_fsdp2=False)

        self._last_saved_step = step_id
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self.wait()
        rank, _ws = get_dist_rank_and_world()

        if self._used_fsdp2:
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
            except ImportError:
                pass
            if rank == 0:
                if self.log_forensics and self._last_saved_step is not None and self.async_save:
                    self._record_forensics(self._last_saved_step, used_fsdp2=True)
                fsdp2 = self._get_fsdp2()
                if self.export_final_hf_dir is not None and fsdp2.steps():
                    fsdp2.consolidate_to_safetensors(
                        "latest",
                        self.export_final_hf_dir,
                        max_shard_size=self.max_shard_size,
                    )
                    if self._saved_hf_config_bytes is not None:
                        atomic_write_bytes(
                            self.export_final_hf_dir / "config.json",
                            self._saved_hf_config_bytes,
                        )
        elif rank == 0:
            store = GLOBAL_RANK_STORE_CACHE.get_if_open(self.checkpoint_dir, 0)
            if store is not None:
                store.flush()
                if self.log_forensics and self._last_saved_step is not None and self.async_save:
                    self._record_forensics(self._last_saved_step, used_fsdp2=False)
                if self.export_final_hf_dir is not None and store.step_ids:
                    export_hf_checkpoint(
                        store,
                        store.step_ids[-1],
                        self.export_final_hf_dir,
                        max_shard_size=self.max_shard_size,
                    )

        self.close()
        return control


def resume_trainer_from_chronos(
    checkpoint_dir: str | PathLike[str],
    model: Any,
    *,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    step_id: int | Literal["latest"] = "latest",
    strict: bool = True,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restores model, optimizer, LR scheduler, RNG, and `TrainerState` metadata from ChronosDB."""
    root = Path(checkpoint_dir)
    dcp_steps = list_committed_steps(root, marker_filename=DCP_METADATA_FILENAME)
    if dcp_steps:
        with ChronosFSDP2Checkpointer(root) as ckpt:
            extra = ckpt.load(
                model,
                optimizer,
                step_id=step_id,
                extra_state={},
                restore_rng=restore_rng,
            )
        if lr_scheduler is not None and isinstance(extra.get("lr_scheduler"), Mapping):
            lr_scheduler.load_state_dict(dict(extra["lr_scheduler"]))
        ts = extra.get("trainer_state")
        return dict(ts) if isinstance(ts, Mapping) else {}

    store, should_close = resolve_hf_store_for_read(root, rank=0)
    try:
        sid = resolve_hf_step_id(store, step_id)
        smalls = restore_training_payload(
            store,
            sid,
            model=model,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            strict=strict,
            restore_rng=restore_rng,
        )
        raw_ts = smalls.get(TRAINER_STATE_RECORD_KEY)
        if raw_ts is not None:
            parsed = json.loads(raw_ts.decode("utf-8"))
            if isinstance(parsed, Mapping):
                return dict(parsed)
        return {}
    finally:
        if should_close:
            store.close()


__all__ = [
    "ChronosTrainerCallback",
    "TRAINER_STATE_RECORD_KEY",
    "resume_trainer_from_chronos",
]
