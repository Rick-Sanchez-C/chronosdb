"""Hugging Face `accelerate` checkpointing integration backed by ChronosDB v2."""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from ... import adapters
from ...adapters import PinnedBufferPool
from ...types import normalize_tensor_class
from .._classifier import (
    EXT_DTYPES_RECORD_KEY,
    FQN_MAP_RECORD_KEY,
    chronos_output_to_torch,
    decode_fqn_map_records,
)
from .._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    capture_rng_bytes,
    get_dist_rank_and_world,
    list_committed_steps,
    restore_rng_bytes,
)
from ..dcp import DCP_METADATA_FILENAME
from ..fsdp2 import ChronosFSDP2Checkpointer
from ._train_state import (
    RNG_STATE_RECORD_KEY,
    collect_training_payload,
    has_dtensors,
    open_or_get_hf_store,
    resolve_hf_step_id,
    resolve_hf_store_for_read,
    restore_training_payload,
)

CUSTOM_OBJECTS_RECORD_KEY = "__chronos_accelerate_custom_objects__"


def _extract_attr_seq(obj: Any, *names: str) -> list[Any]:
    for attr in names:
        val = getattr(obj, attr, None)
        if val is not None:
            return list(val)
    return []


def _serialize_custom_objects(custom_objects: Sequence[Any]) -> bytes:
    payload = []
    for idx, obj in enumerate(custom_objects):
        if hasattr(obj, "state_dict"):
            payload.append((idx, obj.state_dict()))
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def _restore_custom_objects(custom_objects: Sequence[Any], raw: bytes | None) -> None:
    if not raw or not custom_objects:
        return
    saved = pickle.loads(raw)
    for idx, sd in saved:
        if 0 <= idx < len(custom_objects) and hasattr(custom_objects[idx], "load_state_dict"):
            custom_objects[idx].load_state_dict(sd)


class ChronosAccelerateCheckpointer:
    """Drop-in replacement for `Accelerator.save_state` / `load_state` using ChronosDB v2."""

    def __init__(
        self,
        root_path: str | PathLike[str],
        *,
        async_save: bool = True,
        pinned_pool_bytes: int | None = 256 * 1024 * 1024,
        store_kwargs: Mapping[str, Any] | None = None,
        non_blocking: bool = True,
        save_rng: bool = True,
    ) -> None:
        self.root_path = Path(root_path)
        self.async_save = bool(async_save)
        self.store_kwargs = dict(store_kwargs or {})
        self.non_blocking = bool(non_blocking)
        self.save_rng = bool(save_rng)
        self._pinned_pool: PinnedBufferPool | None = (
            PinnedBufferPool(max_bytes=pinned_pool_bytes)
            if pinned_pool_bytes is not None
            else None
        )
        self._fsdp2: ChronosFSDP2Checkpointer | None = None
        self._closed = False

    def _get_fsdp2(self) -> ChronosFSDP2Checkpointer:
        if self._fsdp2 is None:
            self._fsdp2 = ChronosFSDP2Checkpointer(
                self.root_path,
                store_kwargs=self.store_kwargs,
                pinned_pool=self._pinned_pool,
                non_blocking=self.non_blocking,
            )
        return self._fsdp2

    def wait(self) -> None:
        if self._fsdp2 is not None:
            self._fsdp2.wait()
        store = GLOBAL_RANK_STORE_CACHE.get_if_open(self.root_path, 0)
        if store is not None:
            store.wait_async()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.wait()
        finally:
            if self._fsdp2 is not None:
                self._fsdp2.close()
                self._fsdp2 = None
            else:
                GLOBAL_RANK_STORE_CACHE.close_root(self.root_path)
            if self._pinned_pool is not None:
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

    def save_state(
        self,
        accelerator: Any,
        step_id: int,
        *,
        custom_objects: Sequence[Any] | None = None,
        async_save: bool | None = None,
    ) -> int:
        """Saves all models, optimizers, LR schedulers, custom stateful objects, and RNG states."""
        models = _extract_attr_seq(accelerator, "_models", "models")
        optimizers = _extract_attr_seq(accelerator, "_optimizers", "optimizers")
        schedulers = _extract_attr_seq(accelerator, "_schedulers", "schedulers")
        customs = (
            list(custom_objects)
            if custom_objects is not None
            else _extract_attr_seq(accelerator, "_custom_objects", "custom_objects")
        )
        use_async = self.async_save if async_save is None else bool(async_save)
        sid = int(step_id)

        if any(has_dtensors(m) for m in models) or any(has_dtensors(None, o) for o in optimizers):
            if len(models) != 1:
                raise ValueError(
                    "FSDP2 DTensor path expects exactly 1 model managed by ChronosAccelerateCheckpointer"
                )
            fsdp2 = self._get_fsdp2()
            fsdp2.wait()
            extra: dict[str, Any] = {
                "schedulers": [s.state_dict() for s in schedulers],
                "custom_objects": _serialize_custom_objects(customs) if customs else None,
            }
            fsdp2.save(
                sid,
                models[0],
                optimizers or None,
                extra_state=extra,
                save_rng=self.save_rng,
                async_save=use_async,
            )
            return sid

        is_main = getattr(accelerator, "is_main_process", None)
        if is_main is None:
            rank, _ = get_dist_rank_and_world()
            is_main = rank == 0
        if not is_main:
            return sid

        store = open_or_get_hf_store(
            self.root_path,
            rank=0,
            store_kwargs=self.store_kwargs,
            recover=True,
        )
        store.wait_async()

        merged_tensors: dict[tuple[str, str], Any] = {}
        merged_records: dict[str, bytes] = {}
        if customs:
            merged_records[CUSTOM_OBJECTS_RECORD_KEY] = _serialize_custom_objects(customs)

        if len(models) == 1:
            primary_opt = optimizers[0] if len(optimizers) == 1 else None
            primary_sched = schedulers[0] if len(schedulers) == 1 else None
            tensors, records = collect_training_payload(
                models[0],
                optimizer=primary_opt,
                scheduler=primary_sched,
                save_rng=self.save_rng,
                extra_records=merged_records,
            )
            merged_tensors.update(tensors)
            merged_records.update(records)
            if len(optimizers) > 1 or len(schedulers) > 1:
                merged_records["__chronos_accelerate_extra_opt_sched__"] = pickle.dumps(
                    {
                        "optimizers": [o.state_dict() for o in optimizers],
                        "schedulers": [s.state_dict() for s in schedulers],
                    },
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        else:
            if self.save_rng:
                merged_records[RNG_STATE_RECORD_KEY] = capture_rng_bytes()
            for idx, m in enumerate(models):
                t_i, r_i = collect_training_payload(m, save_rng=False)
                for (cname, tc), tv in t_i.items():
                    merged_tensors[(f"model_{idx}.{cname}", tc)] = tv
                model_meta: dict[str, str] = {}
                if FQN_MAP_RECORD_KEY in r_i:
                    model_meta[FQN_MAP_RECORD_KEY] = r_i[FQN_MAP_RECORD_KEY].decode("utf-8")
                if EXT_DTYPES_RECORD_KEY in r_i:
                    model_meta[EXT_DTYPES_RECORD_KEY] = r_i[EXT_DTYPES_RECORD_KEY].decode("utf-8")
                merged_records[f"__chronos_accelerate_model_{idx}_meta__"] = json.dumps(
                    model_meta, sort_keys=True
                ).encode("utf-8")
            merged_records["__chronos_accelerate_multi__"] = pickle.dumps(
                {
                    "optimizers": [o.state_dict() for o in optimizers],
                    "schedulers": [s.state_dict() for s in schedulers],
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        if use_async:
            adapters.ingest_torch_checkpoint_async(
                store,
                sid,
                merged_tensors,
                small_records=merged_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
                zero_copy_pinned=self._pinned_pool is not None,
            )
        else:
            adapters.ingest_torch_checkpoint(
                store,
                sid,
                merged_tensors,
                small_records=merged_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
            )
        return sid

    def load_state(
        self,
        accelerator: Any,
        step_id: int | Literal["latest"] = "latest",
        *,
        custom_objects: Sequence[Any] | None = None,
        strict: bool = True,
        restore_rng: bool = True,
    ) -> int:
        """Loads models, optimizers, LR schedulers, custom objects, and RNG from ChronosDB."""
        self.wait()
        models = _extract_attr_seq(accelerator, "_models", "models")
        optimizers = _extract_attr_seq(accelerator, "_optimizers", "optimizers")
        schedulers = _extract_attr_seq(accelerator, "_schedulers", "schedulers")
        customs = (
            list(custom_objects)
            if custom_objects is not None
            else _extract_attr_seq(accelerator, "_custom_objects", "custom_objects")
        )

        dcp_steps = list_committed_steps(self.root_path, marker_filename=DCP_METADATA_FILENAME)
        if dcp_steps:
            sid = dcp_steps[-1] if step_id == "latest" else int(step_id)
            extra = self._get_fsdp2().load(
                models[0],
                optimizers or None,
                step_id=sid,
                extra_state={},
                restore_rng=restore_rng,
            )
            saved_scheds = extra.get("schedulers", [])
            for sched, sd in zip(schedulers, saved_scheds, strict=True):
                sched.load_state_dict(sd)
            _restore_custom_objects(customs, extra.get("custom_objects"))
            return sid

        store, should_close = resolve_hf_store_for_read(self.root_path, rank=0)
        try:
            sid = resolve_hf_step_id(store, step_id)
            if len(models) == 1:
                primary_opt = optimizers[0] if len(optimizers) == 1 else None
                primary_sched = schedulers[0] if len(schedulers) == 1 else None
                smalls = restore_training_payload(
                    store,
                    sid,
                    model=models[0],
                    optimizer=primary_opt,
                    scheduler=primary_sched,
                    strict=strict,
                    restore_rng=restore_rng,
                )
                extra_raw = smalls.get("__chronos_accelerate_extra_opt_sched__")
                if extra_raw is not None:
                    extra_obj = pickle.loads(extra_raw)
                    for opt, sd in zip(optimizers, extra_obj.get("optimizers", []), strict=True):
                        opt.load_state_dict(sd)
                    for sched, sd in zip(schedulers, extra_obj.get("schedulers", []), strict=True):
                        sched.load_state_dict(sd)
                _restore_custom_objects(customs, smalls.get(CUSTOM_OBJECTS_RECORD_KEY))
                return sid

            step = store.read_step(sid)
            smalls = step.small_records
            model_reverse_fqns: dict[int, dict[tuple[str, str], str]] = {}
            model_ext_dtypes: dict[int, dict[tuple[str, str], str]] = {}
            for idx in range(len(models)):
                raw_m_meta = smalls.get(f"__chronos_accelerate_model_{idx}_meta__")
                if raw_m_meta is not None:
                    parsed_m_meta = json.loads(raw_m_meta.decode("utf-8"))
                    sub_smalls = {
                        k: str(v).encode("utf-8") for k, v in parsed_m_meta.items()
                    }
                    fmap, ext_map = decode_fqn_map_records(sub_smalls)
                    model_reverse_fqns[idx] = {pair: fqn for fqn, pair in fmap.items()}
                    model_ext_dtypes[idx] = ext_map

            by_prefix: dict[int, dict[str, Any]] = {}
            for out in step.tensors:
                if out.name.startswith("model_") and "." in out.name:
                    prefix, rel = out.name.split(".", 1)
                    if prefix[6:].isdigit():
                        m_idx = int(prefix[6:])
                        tc = normalize_tensor_class(out.tensor_class)
                        ext_dt = model_ext_dtypes.get(m_idx, {}).get((rel, tc))
                        orig_fqn = model_reverse_fqns.get(m_idx, {}).get((rel, tc), rel)
                        by_prefix.setdefault(m_idx, {})[orig_fqn] = chronos_output_to_torch(
                            out, ext_dtype=ext_dt
                        )
            for idx, m in enumerate(models):
                unwrapped = getattr(m, "module", m)
                current_sd = unwrapped.state_dict()
                aligned_sd: dict[str, Any] = {}
                for k, v in by_prefix.get(idx, {}).items():
                    if k in current_sd:
                        tgt = current_sd[k]
                        aligned_sd[k] = v.to(device=tgt.device, dtype=tgt.dtype)
                    elif not strict:
                        continue
                    else:
                        aligned_sd[k] = v
                unwrapped.load_state_dict(aligned_sd, strict=strict)
            multi_raw = smalls.get("__chronos_accelerate_multi__")
            if multi_raw is not None:
                multi_obj = pickle.loads(multi_raw)
                for opt, sd in zip(optimizers, multi_obj.get("optimizers", []), strict=True):
                    opt.load_state_dict(sd)
                for sched, sd in zip(schedulers, multi_obj.get("schedulers", []), strict=True):
                    sched.load_state_dict(sd)
            if restore_rng and RNG_STATE_RECORD_KEY in smalls:
                restore_rng_bytes(smalls[RNG_STATE_RECORD_KEY])
            _restore_custom_objects(customs, smalls.get(CUSTOM_OBJECTS_RECORD_KEY))
            return sid
        finally:
            if should_close:
                store.close()


__all__ = ["CUSTOM_OBJECTS_RECORD_KEY", "ChronosAccelerateCheckpointer"]
