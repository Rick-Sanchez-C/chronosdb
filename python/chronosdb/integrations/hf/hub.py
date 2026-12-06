"""Direct Hugging Face model materialization and Hub upload helpers from ChronosDB v2."""

from __future__ import annotations

import contextlib
import importlib
import json
import tempfile
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Literal

from ...store import SeriesStore
from ...types import TensorSpec
from .._classifier import chronos_output_to_torch, decode_fqn_map_records
from .._distributed import list_committed_steps
from ..dcp import DCP_METADATA_FILENAME
from ..fsdp2 import consolidate_to_safetensors
from ._train_state import resolve_hf_step_id, resolve_hf_store_for_read
from .safetensors_sharded import (
    HF_FILE_RECORD_PREFIX,
    _select_export_specs,
    export_hf_checkpoint,
)


def _open_store_or_borrow(store_or_path: SeriesStore | str | PathLike[str]) -> tuple[SeriesStore, bool]:
    if isinstance(store_or_path, SeriesStore):
        return store_or_path, False
    return resolve_hf_store_for_read(store_or_path, rank=0)


def _resolve_empty_weights_ctx(use_empty_weights: bool) -> Any:
    if use_empty_weights:
        try:
            acc = importlib.import_module("accelerate")
            ctx_fn = getattr(acc, "init_empty_weights", None)
            if callable(ctx_fn):
                return ctx_fn()
        except ImportError:
            pass
    try:
        import torch

        return torch.device("meta")
    except Exception:
        return contextlib.nullcontext()


def _build_model_from_config(
    config_json: dict[str, Any],
    *,
    model_cls: Any = None,
    config_cls: Any = None,
    model_factory: Callable[[Any], Any] | None = None,
    use_empty_weights: bool = True,
    **from_config_kwargs: Any,
) -> Any:
    cfg_obj: Any = config_json
    if config_cls is not None:
        if hasattr(config_cls, "from_dict"):
            cfg_obj = config_cls.from_dict(config_json)
        else:
            cfg_obj = config_cls(**config_json)
    elif model_factory is None and model_cls is not None:
        cfg_cls = getattr(model_cls, "config_class", None)
        if cfg_cls is not None and hasattr(cfg_cls, "from_dict"):
            cfg_obj = cfg_cls.from_dict(config_json)

    with _resolve_empty_weights_ctx(use_empty_weights):
        if model_factory is not None:
            return model_factory(cfg_obj)
        if model_cls is not None:
            if hasattr(model_cls, "_from_config"):
                return model_cls._from_config(cfg_obj, **from_config_kwargs)
            return model_cls(cfg_obj, **from_config_kwargs)
        transformers = importlib.import_module("transformers")
        with tempfile.TemporaryDirectory(prefix="chronos_hf_cfg_") as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "config.json").write_text(json.dumps(config_json), encoding="utf-8")
            auto_cfg = transformers.AutoConfig.from_pretrained(str(tmp_dir))
            return transformers.AutoModel.from_config(auto_cfg, **from_config_kwargs)


def load_hf_model_from_chronos(
    store_or_path: SeriesStore | str | PathLike[str],
    step_id: int | Literal["latest"] = "latest",
    model_cls: Any = None,
    *,
    config_cls: Any = None,
    model_factory: Callable[[Any], Any] | None = None,
    use_empty_weights: bool = True,
    chunk_tensors: int = 32,
    tensor_class: str | None = None,
    device: str = "cpu",
    dtype: Any = None,
    strict: bool = False,
    **from_config_kwargs: Any,
) -> Any:
    """Instantiates an empty/meta HF model from stored `config.json` and streams weights from ChronosDB."""
    import torch

    store, should_close = _open_store_or_borrow(store_or_path)
    try:
        sid = resolve_hf_step_id(store, step_id)
        smalls = store.read_small_records(sid)
        cfg_key = f"{HF_FILE_RECORD_PREFIX}config.json"
        if cfg_key not in smalls:
            raise FileNotFoundError(
                f"stored step {sid} does not contain {cfg_key!r} required to instantiate HF model"
            )
        config_json = json.loads(smalls[cfg_key].decode("utf-8"))
        model = _build_model_from_config(
            config_json,
            model_cls=model_cls,
            config_cls=config_cls,
            model_factory=model_factory,
            use_empty_weights=use_empty_weights,
            **from_config_kwargs,
        )

        _, ext_dtypes = decode_fqn_map_records(smalls)
        specs: Sequence[TensorSpec] = _select_export_specs(
            store.list_step_tensors(sid),
            tensor_class=tensor_class,
        )
        batch_sz = max(1, int(chunk_tensors))
        loaded_keys: set[str] = set()
        for start in range(0, len(specs), batch_sz):
            batch = specs[start : start + batch_sz]
            outputs = store.read_tensors(sid, [(s.name, s.tensor_class) for s in batch])
            chunk_sd: dict[str, torch.Tensor] = {}
            for out in outputs:
                t = chronos_output_to_torch(
                    out,
                    ext_dtype=ext_dtypes.get((out.name, out.tensor_class)),
                )
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype=dtype)
                if device != "cpu":
                    t = t.to(device=device)
                chunk_sd[out.name] = t
                loaded_keys.add(out.name)
            model.load_state_dict(chunk_sd, strict=False, assign=True)

        if strict:
            expected = set(model.state_dict().keys())
            missing = expected - loaded_keys
            if missing:
                raise RuntimeError(
                    f"missing {len(missing)} parameters when strictly loading HF model: {sorted(missing)[:5]}"
                )
        return model
    finally:
        if should_close:
            store.close()


def push_step_to_hub(
    store_or_path: SeriesStore | str | PathLike[str],
    step_id: int | Literal["latest"],
    repo_id: str,
    *,
    token: str | None = None,
    max_shard_size: int | str = "5GB",
    commit_message: str | None = None,
    private: bool = False,
    revision: str | None = None,
    create_repo: bool = True,
    hf_api: Any = None,
) -> Any:
    """Exports a ChronosDB checkpoint step to sharded `.safetensors` in a scratch dir and uploads to HF Hub."""
    with tempfile.TemporaryDirectory(prefix="chronos_hub_export_") as tmp:
        export_dir = Path(tmp)
        resolved_sid: int
        if not isinstance(store_or_path, SeriesStore) and list_committed_steps(
            store_or_path, marker_filename=DCP_METADATA_FILENAME
        ):
            root = Path(store_or_path)
            dcp_steps = list_committed_steps(root, marker_filename=DCP_METADATA_FILENAME)
            resolved_sid = dcp_steps[-1] if step_id == "latest" else int(step_id)
            consolidate_to_safetensors(
                root,
                resolved_sid,
                export_dir,
                max_shard_size=max_shard_size,
            )
        else:
            store, should_close = _open_store_or_borrow(store_or_path)
            try:
                resolved_sid = resolve_hf_step_id(store, step_id)
                export_hf_checkpoint(
                    store,
                    resolved_sid,
                    export_dir,
                    max_shard_size=max_shard_size,
                )
            finally:
                if should_close:
                    store.close()

        api = hf_api
        if api is None:
            hub_mod = importlib.import_module("huggingface_hub")
            api = hub_mod.HfApi(token=token)

        if create_repo and hasattr(api, "create_repo"):
            api.create_repo(repo_id=repo_id, private=private, exist_ok=True)

        msg = commit_message or f"Upload ChronosDB checkpoint step {resolved_sid}"
        return api.upload_folder(
            folder_path=str(export_dir),
            repo_id=repo_id,
            commit_message=msg,
            revision=revision,
        )


__all__ = [
    "load_hf_model_from_chronos",
    "push_step_to_hub",
]
