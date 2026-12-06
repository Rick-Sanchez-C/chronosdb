"""High-level integrity and bit-exactness verification helpers (`PB-02`, `PB-03`)."""

from __future__ import annotations

from os import PathLike

from .store import SeriesStore
from .types import StepData, VerifyReport


def verify_series(path: str | PathLike[str]) -> VerifyReport:
    """Opens a series strictly from disk and verifies every `CRC32C` and `xxh3_64` hash."""
    store = SeriesStore.open(path)
    return store.verify()


def assert_steps_bit_exact(step_a: StepData, step_b: StepData) -> None:
    """Asserts two `StepData` snapshots match bit-for-bit across all tensors and small records."""
    assert step_a.step_id == step_b.step_id, (
        f"step_id mismatch: {step_a.step_id} != {step_b.step_id}"
    )
    assert step_a.small_records == step_b.small_records, (
        f"small_records mismatch at step {step_a.step_id}"
    )

    map_a = {(t.name, t.tensor_class): t for t in step_a.tensors}
    map_b = {(t.name, t.tensor_class): t for t in step_b.tensors}
    assert set(map_a.keys()) == set(map_b.keys()), (
        f"tensor key mismatch at step {step_a.step_id}: {set(map_a) ^ set(map_b)}"
    )
    for key, ta in map_a.items():
        tb = map_b[key]
        assert ta.dtype == tb.dtype, f"{key} dtype {ta.dtype} != {tb.dtype}"
        assert ta.shape == tb.shape, f"{key} shape {ta.shape} != {tb.shape}"
        assert ta.raw_bytes() == tb.raw_bytes(), f"{key} raw bytes differ at step {step_a.step_id}"
