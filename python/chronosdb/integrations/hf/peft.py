"""PEFT / LoRA / QLoRA delta-only adapter checkpointing backed by ChronosDB v2."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from ... import adapters
from ...adapters import PinnedBufferPool
from .._distributed import GLOBAL_RANK_STORE_CACHE
from ._train_state import (
    collect_training_payload,
    open_or_get_hf_store,
    resolve_hf_step_id,
    resolve_hf_store_for_read,
    restore_training_payload,
)
from .safetensors_sharded import HF_FILE_RECORD_PREFIX, write_safetensors_raw

ADAPTER_META_RECORD_KEY = "__chronos_peft_meta__"
ADAPTER_CONFIG_FILE_KEY = f"{HF_FILE_RECORD_PREFIX}adapter_config.json"

_ADAPTER_NAME_TOKENS = ("lora_", "ia3_", "adalora_", "vera_", "boft_", "modules_to_save")


def _select_adapter_param_names(model: Any) -> set[str]:
    unwrapped = getattr(model, "module", model)
    adapter_named: set[str] = set()
    trainable: set[str] = set()
    all_params: set[str] = set()
    for name, p in unwrapped.named_parameters():
        all_params.add(name)
        if any(tok in name for tok in _ADAPTER_NAME_TOKENS):
            adapter_named.add(name)
        if getattr(p, "requires_grad", False):
            trainable.add(name)

    selected = adapter_named | trainable
    if not selected:
        return all_params
    return selected


def _serialize_peft_config(model: Any, adapter_name: str) -> bytes | None:
    unwrapped = getattr(model, "module", model)
    peft_cfg = getattr(unwrapped, "peft_config", None)
    if peft_cfg is None:
        return None
    if isinstance(peft_cfg, Mapping):
        cfg_obj = peft_cfg.get(adapter_name) or next(iter(peft_cfg.values()), None)
    else:
        cfg_obj = peft_cfg
    if cfg_obj is None:
        return None
    if hasattr(cfg_obj, "to_dict"):
        data = cfg_obj.to_dict()
    elif dataclasses.is_dataclass(cfg_obj) and not isinstance(cfg_obj, type):
        data = dataclasses.asdict(cfg_obj)
    elif isinstance(cfg_obj, Mapping):
        data = dict(cfg_obj)
    else:
        data = {
            k: v
            for k, v in vars(cfg_obj).items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool, list, dict, type(None)))
        }
    return json.dumps(data, indent=2, sort_keys=True).encode("utf-8")


class ChronosPeftCheckpointer:
    """Stores only trainable LoRA/QLoRA adapter tensors + matching optimizer `m`/`v` states."""

    def __init__(
        self,
        root_path: str | PathLike[str],
        *,
        async_save: bool = True,
        pinned_pool_bytes: int | None = 64 * 1024 * 1024,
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
        self._closed = False

    def wait(self) -> None:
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

    def save(
        self,
        step_id: int,
        model: Any,
        optimizer: Any = None,
        scheduler: Any = None,
        *,
        adapter_name: str = "default",
        async_save: bool | None = None,
        extra_config: Mapping[str, Any] | None = None,
    ) -> int:
        """Persists only trainable/adapter parameters and their corresponding optimizer moments."""
        sid = int(step_id)
        use_async = self.async_save if async_save is None else bool(async_save)
        adapter_params = _select_adapter_param_names(model)

        store = open_or_get_hf_store(
            self.root_path,
            rank=0,
            store_kwargs=self.store_kwargs,
            recover=True,
        )
        store.wait_async()

        extra_records: dict[str, bytes] = {
            ADAPTER_META_RECORD_KEY: json.dumps(
                {
                    "adapter_name": adapter_name,
                    "adapter_param_names": sorted(adapter_params),
                },
                sort_keys=True,
            ).encode("utf-8")
        }
        if extra_config is not None:
            extra_records[ADAPTER_CONFIG_FILE_KEY] = json.dumps(
                dict(extra_config), indent=2, sort_keys=True
            ).encode("utf-8")
        else:
            cfg_bytes = _serialize_peft_config(model, adapter_name)
            if cfg_bytes is not None:
                extra_records[ADAPTER_CONFIG_FILE_KEY] = cfg_bytes

        tensors, small_records = collect_training_payload(
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            param_names_filter=adapter_params,
            include_buffers=False,
            save_rng=self.save_rng,
            extra_records=extra_records,
        )

        if use_async:
            adapters.ingest_torch_checkpoint_async(
                store,
                sid,
                tensors,
                small_records=small_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
                zero_copy_pinned=self._pinned_pool is not None,
            )
        else:
            adapters.ingest_torch_checkpoint(
                store,
                sid,
                tensors,
                small_records=small_records,
                non_blocking=self.non_blocking,
                pinned_pool=self._pinned_pool,
            )
        return sid

    def load(
        self,
        model: Any,
        optimizer: Any = None,
        scheduler: Any = None,
        *,
        step_id: int | Literal["latest"] = "latest",
        strict: bool = False,
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Restores adapter parameters (leaving frozen base weights untouched) and optimizer states."""
        self.wait()
        store, should_close = resolve_hf_store_for_read(self.root_path, rank=0)
        try:
            sid = resolve_hf_step_id(store, step_id)
            smalls = restore_training_payload(
                store,
                sid,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                strict=strict,
                restore_rng=restore_rng,
            )
            raw_meta = smalls.get(ADAPTER_META_RECORD_KEY)
            return dict(json.loads(raw_meta.decode("utf-8"))) if raw_meta is not None else {}
        finally:
            if should_close:
                store.close()

    def export_peft_adapter(
        self,
        step_id: int | Literal["latest"],
        out_dir: str | PathLike[str],
    ) -> Path:
        """Exports `adapter_model.safetensors` and `adapter_config.json` to `out_dir`."""
        self.wait()
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        store, should_close = resolve_hf_store_for_read(self.root_path, rank=0)
        try:
            sid = resolve_hf_step_id(store, step_id)
            specs = store.list_step_tensors(sid)
            smalls = store.read_small_records(sid)
            weight_specs = [
                s for s in specs if s.tensor_class in ("derived", "master")
            ]
            by_name: dict[str, Any] = {}
            for s in weight_specs:
                if s.name not in by_name or s.tensor_class == "derived":
                    by_name[s.name] = s
            outputs = store.read_tensors(
                sid, [(s.name, s.tensor_class) for s in by_name.values()]
            )
            out_path = write_safetensors_raw(
                dest / "adapter_model.safetensors",
                {o.name: o for o in outputs},
                metadata={"chronosdb_step_id": str(sid), "format": "pt"},
            )
            if ADAPTER_CONFIG_FILE_KEY in smalls:
                (dest / "adapter_config.json").write_bytes(smalls[ADAPTER_CONFIG_FILE_KEY])
            return out_path
        finally:
            if should_close:
                store.close()


__all__ = [
    "ADAPTER_CONFIG_FILE_KEY",
    "ADAPTER_META_RECORD_KEY",
    "ChronosPeftCheckpointer",
]
