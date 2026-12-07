"""Shared PyTorch model, optimizer, scheduler, RNG, and DTensor routing helpers for HF integrations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Literal

from ...store import SeriesStore
from ...types import TensorOutput, normalize_tensor_class
from .._classifier import (
    DefaultFrameworkClassifier,
    chronos_output_to_torch,
    decode_fqn_map_records,
    encode_fqn_map_records,
    torch_tensor_to_chronos_view,
)
from .._distributed import (
    GLOBAL_RANK_STORE_CACHE,
    capture_rng_bytes,
    open_rank_store_readonly,
    rank_store_dir,
    restore_rng_bytes,
)

OPTIM_META_RECORD_KEY = "__chronos_optim_meta__"
SCHEDULER_STATE_RECORD_KEY = "__chronos_scheduler_state__"
RNG_STATE_RECORD_KEY = "__chronos_rng_state__"


def open_or_get_hf_store(
    root_path: str | PathLike[str],
    *,
    rank: int = 0,
    store_kwargs: Mapping[str, Any] | None = None,
    recover: bool = True,
) -> SeriesStore:
    """Opens or retrieves a warm cached `SeriesStore` for single-node or per-rank HF training."""
    root = Path(root_path)
    has_direct = (
        (root / "manifest.bin").exists()
        or (recover and (root / "manifest.bin.prev").exists())
    ) and rank == 0
    if has_direct:
        return GLOBAL_RANK_STORE_CACHE.get_or_open(
            root,
            0,
            store_path=root,
            store_kwargs=store_kwargs,
            recover=recover,
        )
    return GLOBAL_RANK_STORE_CACHE.get_or_open(
        root,
        rank,
        store_kwargs=store_kwargs,
        recover=recover,
    )


def resolve_hf_store_for_read(root_path: str | PathLike[str], *, rank: int = 0) -> tuple[SeriesStore, bool]:
    """Returns `(store, should_close)` checking cached rank stores and direct store roots."""
    root = Path(root_path)
    cached = GLOBAL_RANK_STORE_CACHE.get_if_open(root, rank)
    if cached is not None:
        return cached, False
    if (root / "manifest.bin").exists() and rank == 0:
        return open_rank_store_readonly(root), True
    return open_rank_store_readonly(rank_store_dir(root, rank)), True


def resolve_hf_step_id(
    store: SeriesStore,
    step_id: int | Literal["latest"],
) -> int:
    if isinstance(step_id, str):
        if step_id != "latest":
            raise ValueError(f"unsupported step_id {step_id!r}; expected int or 'latest'")
        steps = store.step_ids
        if not steps:
            raise FileNotFoundError("no committed steps found in ChronosDB HF store")
        return int(steps[-1])
    return int(step_id)


def has_dtensors(model: Any, optimizer: Any = None) -> bool:
    """Detects whether `model` or `optimizer` holds `torch.distributed.tensor.DTensor` objects."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False

    if model is not None:
        for p in model.parameters():
            if isinstance(p, DTensor) or isinstance(getattr(p, "data", None), DTensor):
                return True
        for b in model.buffers():
            if isinstance(b, DTensor):
                return True
    if optimizer is not None:
        for sdict in getattr(optimizer, "state", {}).values():
            if isinstance(sdict, Mapping):
                for val in sdict.values():
                    if isinstance(val, DTensor):
                        return True
    return False


def _unwrap_model(model: Any) -> Any:
    return getattr(model, "module", model)


def _to_json_safe(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return {
            "__chronos_tensor__": True,
            "data": obj.detach().cpu().tolist(),
            "dtype": str(obj.dtype).removeprefix("torch."),
        }
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__chronos_tuple__": [_to_json_safe(v) for v in obj]}
    if isinstance(obj, list):
        return [_to_json_safe(v) for v in obj]
    return obj


def _from_json_safe(obj: Any) -> Any:
    import torch

    if isinstance(obj, Mapping):
        if obj.get("__chronos_tensor__") is True:
            dt = getattr(torch, str(obj["dtype"]), None)
            return torch.tensor(obj["data"], dtype=dt)
        if "__chronos_tuple__" in obj and len(obj) == 1:
            return tuple(_from_json_safe(v) for v in obj["__chronos_tuple__"])
        return {k: _from_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_json_safe(v) for v in obj]
    return obj


def collect_training_payload(
    model: Any,
    *,
    optimizer: Any = None,
    scheduler: Any = None,
    param_names_filter: set[str] | None = None,
    include_buffers: bool = True,
    save_rng: bool = True,
    extra_records: Mapping[str, bytes] | None = None,
    classifier: DefaultFrameworkClassifier | None = None,
) -> tuple[dict[tuple[str, str], Any], dict[str, bytes]]:
    """Collects model weights, buffers, optimizer states, scheduler, and RNG into ChronosDB inputs."""
    import torch

    unwrapped = _unwrap_model(model)
    clf = classifier or DefaultFrameworkClassifier()

    param_id_to_name: dict[int, str] = {}
    model_tensors: dict[str, Any] = {}
    buffer_names: set[str] = set()

    for pname, param in unwrapped.named_parameters():
        param_id_to_name[id(param)] = pname
        if param_names_filter is not None and pname not in param_names_filter:
            continue
        model_tensors[pname] = param.detach()

    if include_buffers:
        for bname, buf in unwrapped.named_buffers():
            if param_names_filter is not None and bname not in param_names_filter:
                continue
            model_tensors[bname] = buf.detach()
            buffer_names.add(bname)

    raw_items: dict[str, Any] = dict(model_tensors)
    small_records: dict[str, bytes] = dict(extra_records or {})

    if optimizer is not None:
        opt_sd = optimizer.state_dict()
        state_id_to_pname: dict[Any, str] = {}
        for live_pg, sd_pg in zip(optimizer.param_groups, opt_sd["param_groups"], strict=True):
            for live_p, sd_id in zip(live_pg["params"], sd_pg["params"], strict=True):
                pname = param_id_to_name.get(id(live_p))
                if pname is not None:
                    state_id_to_pname[sd_id] = pname

        scalar_state: dict[str, dict[str, Any]] = {}
        for sd_id, sdict in opt_sd["state"].items():
            pname = state_id_to_pname.get(sd_id)
            if pname is None:
                continue
            if param_names_filter is not None and pname not in param_names_filter:
                continue
            non_tensor_fields: dict[str, Any] = {}
            for field_name, val in sdict.items():
                if isinstance(val, torch.Tensor):
                    fqn = f"optim.state.{pname}.{field_name}"
                    raw_items[fqn] = val.detach()
                else:
                    non_tensor_fields[field_name] = val
            if non_tensor_fields:
                scalar_state[pname] = non_tensor_fields

        optim_meta = {
            "param_groups": [
                {
                    **{k: _to_json_safe(v) for k, v in sd_pg.items() if k != "params"},
                    "param_names": [
                        state_id_to_pname.get(pid, f"__unknown_{pid}")
                        for pid in sd_pg["params"]
                    ],
                }
                for sd_pg in opt_sd["param_groups"]
            ],
            "scalar_state": _to_json_safe(scalar_state),
        }
        small_records[OPTIM_META_RECORD_KEY] = json.dumps(optim_meta, sort_keys=True).encode("utf-8")

    if scheduler is not None:
        small_records[SCHEDULER_STATE_RECORD_KEY] = json.dumps(
            _to_json_safe(scheduler.state_dict()), sort_keys=True
        ).encode("utf-8")

    if save_rng:
        small_records[RNG_STATE_RECORD_KEY] = capture_rng_bytes()

    classifications = clf.classify_batch(raw_items.items(), buffer_names=buffer_names)
    small_records.update(encode_fqn_map_records(classifications))

    chronos_tensors: dict[tuple[str, str], Any] = {}
    for fqn, tensor in raw_items.items():
        cls = classifications[fqn]
        view_t, _ext = torch_tensor_to_chronos_view(tensor)
        chronos_tensors[(cls.canonical_name, cls.tensor_class)] = view_t

    return chronos_tensors, small_records


def restore_training_payload(
    store: SeriesStore,
    step_id: int | Literal["latest"],
    *,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    strict: bool = True,
    restore_rng: bool = True,
    keys_filter: Iterable[tuple[str, str]] | None = None,
) -> dict[str, bytes]:
    """Restores model weights/buffers, optimizer state, scheduler state, and RNG from `store`."""
    import torch

    sid = resolve_hf_step_id(store, step_id)
    unwrapped = _unwrap_model(model)

    if keys_filter is not None:
        small_records = store.read_small_records(sid)
        outputs: list[TensorOutput] = store.read_tensors(sid, list(keys_filter))
    else:
        step = store.read_step(sid)
        small_records = dict(step.small_records)
        outputs = step.tensors

    fqn_map, ext_dtypes = decode_fqn_map_records(small_records)
    by_key: dict[tuple[str, str], TensorOutput] = {
        (t.name, normalize_tensor_class(t.tensor_class)): t for t in outputs
    }

    reverse_fqn: dict[tuple[str, str], str] = {pair: fqn for fqn, pair in fqn_map.items()}
    model_sd: dict[str, torch.Tensor] = {}
    optim_state_tensors: dict[str, dict[str, torch.Tensor]] = {}

    for (cname, tc), out in by_key.items():
        ext_dt = ext_dtypes.get((cname, tc))
        tensor = chronos_output_to_torch(out, ext_dtype=ext_dt)
        fqn = reverse_fqn.get((cname, tc), cname)
        if fqn.startswith("optim.state."):
            rest = fqn[len("optim.state.") :]
            pname, field_name = rest.rsplit(".", 1)
            optim_state_tensors.setdefault(pname, {})[field_name] = tensor
        elif tc in ("master", "derived", "buffer") and not cname.endswith(".__optim_step"):
            model_sd[fqn] = tensor

    if model_sd:
        # Match device & dtype of existing parameters/buffers cleanly where strict allows.
        current_sd = unwrapped.state_dict()
        aligned_sd: dict[str, torch.Tensor] = {}
        for k, v in model_sd.items():
            if k in current_sd:
                target = current_sd[k]
                aligned_sd[k] = v.to(device=target.device, dtype=target.dtype)
            elif not strict:
                continue
            else:
                aligned_sd[k] = v
        unwrapped.load_state_dict(aligned_sd, strict=strict)

    if optimizer is not None and OPTIM_META_RECORD_KEY in small_records:
        optim_meta = json.loads(small_records[OPTIM_META_RECORD_KEY].decode("utf-8"))
        scalar_state: dict[str, dict[str, Any]] = _from_json_safe(
            optim_meta.get("scalar_state", {})
        )
        cur_opt_sd = optimizer.state_dict()

        param_id_to_name = {id(p): pname for pname, p in unwrapped.named_parameters()}
        rebuilt_state: dict[Any, dict[str, Any]] = {}
        rebuilt_groups: list[dict[str, Any]] = []

        meta_groups = optim_meta.get("param_groups", [])
        for idx, (live_pg, cur_sd_pg) in enumerate(
            zip(optimizer.param_groups, cur_opt_sd["param_groups"], strict=True)
        ):
            saved_pg = _from_json_safe(dict(meta_groups[idx])) if idx < len(meta_groups) else {}
            saved_pg.pop("param_names", None)
            merged_pg = {**cur_sd_pg, **saved_pg, "params": list(cur_sd_pg["params"])}
            rebuilt_groups.append(merged_pg)

            use_device_step = (
                bool(merged_pg.get("fused", False))
                or bool(merged_pg.get("capturable", False))
            )
            for live_p, sd_id in zip(live_pg["params"], cur_sd_pg["params"], strict=True):
                opt_pname = param_id_to_name.get(id(live_p))
                if opt_pname is None:
                    continue
                entry: dict[str, Any] = {}
                if opt_pname in scalar_state:
                    entry.update(scalar_state[opt_pname])
                if opt_pname in optim_state_tensors:
                    for field_name, t in optim_state_tensors[opt_pname].items():
                        # Standard CUDA AdamW expects 0-D `step` on CPU unless `fused` or `capturable`.
                        if field_name == "step" and t.ndim == 0 and live_p.is_cuda and not use_device_step:
                            entry[field_name] = t.cpu()
                        else:
                            entry[field_name] = t.to(device=live_p.device)
                if entry:
                    rebuilt_state[sd_id] = entry

        optimizer.load_state_dict({"state": rebuilt_state, "param_groups": rebuilt_groups})

    if scheduler is not None and SCHEDULER_STATE_RECORD_KEY in small_records:
        scheduler.load_state_dict(
            _from_json_safe(json.loads(small_records[SCHEDULER_STATE_RECORD_KEY].decode("utf-8")))
        )

    if restore_rng and RNG_STATE_RECORD_KEY in small_records:
        restore_rng_bytes(small_records[RNG_STATE_RECORD_KEY])

    return small_records
