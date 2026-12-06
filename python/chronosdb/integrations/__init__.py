"""Native distributed training & ML ecosystem integrations for ChronosDB."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import dcp, fsdp2, hf, megatron  # type: ignore[attr-defined]

_LAZY_SUBMODULES = {
    "dcp": "chronosdb.integrations.dcp",
    "fsdp2": "chronosdb.integrations.fsdp2",
    "megatron": "chronosdb.integrations.megatron",
    "hf": "chronosdb.integrations.hf",
}


def __getattr__(name: str) -> Any:
    mod_path = _LAZY_SUBMODULES.get(name)
    if mod_path is not None:
        return import_module(mod_path)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["dcp", "fsdp2", "hf", "megatron"]
