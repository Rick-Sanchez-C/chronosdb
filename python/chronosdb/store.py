"""High-level v2 `SeriesStore` API wrapping `chronosdb._core.PySeriesStore` (`PB-v2-01`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np

from ._core import PySeriesStore
from .types import (
    AverageReport,
    PruneReport,
    RecoveryReport,
    StepData,
    StoreMetrics,
    TensorInput,
    TensorOutput,
    TensorSpec,
    TensorSummary,
    VerifyReport,
    ViewConfig,
    _keyed_tensor_dict,
    normalize_tensor_class,
)

type _TensorSequence = Sequence[
    TensorInput | tuple[str, str, str, Sequence[int], Any]
]
type _TensorMapping = (
    Mapping[str, TensorInput | np.ndarray[Any, Any] | Any]
    | Mapping[tuple[str, str], TensorInput | np.ndarray[Any, Any] | Any]
    | Mapping[str | tuple[str, str], TensorInput | np.ndarray[Any, Any] | Any]
)


def _coerce_tensors(
    tensors: _TensorSequence | _TensorMapping,
) -> list[tuple[str, str, str, list[int], Any]]:
    out: list[tuple[str, str, str, list[int], Any]] = []
    if isinstance(tensors, Mapping):
        for key, val in tensors.items():
            if isinstance(val, TensorInput):
                out.append(val.as_raw_tuple())
            elif isinstance(key, tuple):
                if len(key) != 2:
                    raise ValueError(
                        f"mapping tuple key must be (name, tensor_class), got {key!r}"
                    )
                t_name, t_class = key
                out.append(TensorInput(t_name, val, tensor_class=t_class).as_raw_tuple())
            elif isinstance(key, str):
                out.append(TensorInput(key, val, tensor_class="master").as_raw_tuple())
            else:
                raise TypeError(f"invalid tensor mapping key {key!r}")
        return out

    for item in tensors:
        if isinstance(item, TensorInput):
            out.append(item.as_raw_tuple())
        elif isinstance(item, tuple) and len(item) == 5:
            t_name, t_class, t_dtype, t_shape, t_data = item
            out.append(
                TensorInput(
                    t_name,
                    t_data,
                    tensor_class=t_class,
                    dtype=t_dtype,
                    shape=t_shape,
                ).as_raw_tuple()
            )
        else:
            raise TypeError(
                f"expected TensorInput sequence or mapping, got item of type {type(item)!r}"
            )
    return out


def _coerce_small_records(
    small_records: Mapping[str, bytes | bytearray | memoryview]
    | Sequence[tuple[str, bytes | bytearray | memoryview]]
    | None,
) -> list[tuple[str, Any]] | None:
    if small_records is None:
        return None
    if isinstance(small_records, Mapping):
        return [(str(k), v) for k, v in small_records.items()]
    return [(str(k), v) for k, v in small_records]


def _tuple_to_output(raw: tuple[str, str, str, list[int], np.ndarray]) -> TensorOutput:
    name, tc, dt, shape, arr = raw
    return TensorOutput(
        name=name,
        tensor_class=tc,
        dtype=dt,
        shape=tuple(shape),
        array=arr,
    )


class SeriesStore:
    """Unified ChronosDB v2 storage handle (`manifest.bin` + `wal.log` + `sNNNNNN.seg`)."""

    __slots__ = ("_core",)

    def __init__(self, core: PySeriesStore) -> None:
        self._core = core

    @classmethod
    def create(
        cls,
        path: str | PathLike[str],
        schema: Sequence[TensorSpec | tuple[str, str, str, Sequence[int]]] | None = None,
        *,
        segment_steps: int = 16,
        max_chain_depth: int = 8,
        exact_zstd_level: int = 3,
        fast_ingest: bool = False,
        view: ViewConfig | None = None,
        max_view_cache_bytes: int = 512 * 1024 * 1024,
        max_exact_prev_cache_bytes: int | Literal["auto"] = "auto",
        segment_max_bytes: int = 4 * 1024 * 1024 * 1024,
        direct_segment_threshold_bytes: int = 256 * 1024 * 1024,
        min_delta_savings_pct: int = 10,
        m_max_chain_depth: int = 0,
        max_keyframe_span: int = 8,
        async_staging_pool_bytes: int = 0,
        async_staging_pressure_relief: bool = True,
        async_staging_min_avail_bytes: int = 2 * 1024 * 1024 * 1024,
        async_staging_min_avail_pct: int = 15,
    ) -> SeriesStore:
        raw_schema = None
        if schema is not None:
            raw_schema = []
            for item in schema:
                if isinstance(item, TensorSpec):
                    raw_schema.append(item.as_tuple())
                else:
                    n, tc, dt, sh = item
                    raw_schema.append(
                        (n, normalize_tensor_class(tc), dt, [int(d) for d in sh])
                    )
        vcfg = view if view is not None else ViewConfig()
        core = PySeriesStore.create(
            path,
            schema=raw_schema,
            segment_steps=segment_steps,
            max_chain_depth=max_chain_depth,
            exact_zstd_level=exact_zstd_level,
            fast_ingest=fast_ingest,
            view_enabled=vcfg.enabled,
            view_block_elems=vcfg.block_elems,
            view_keyframe=vcfg.view_keyframe,
            view_zstd_level=vcfg.zstd_level,
            tau_f32=vcfg.tau_f32,
            tau_bf16=vcfg.tau_bf16,
            tau_f16=vcfg.tau_f16,
            view_dtype_mask=vcfg.dtype_mask(),
            max_view_cache_bytes=max_view_cache_bytes,
            max_exact_prev_cache_bytes=max_exact_prev_cache_bytes,
            segment_max_bytes=segment_max_bytes,
            direct_segment_threshold_bytes=direct_segment_threshold_bytes,
            min_delta_savings_pct=min_delta_savings_pct,
            m_max_chain_depth=m_max_chain_depth,
            max_keyframe_span=max_keyframe_span,
            async_staging_pool_bytes=async_staging_pool_bytes,
            async_staging_pressure_relief=async_staging_pressure_relief,
            async_staging_min_avail_bytes=async_staging_min_avail_bytes,
            async_staging_min_avail_pct=async_staging_min_avail_pct,
        )
        return cls(core)

    @classmethod
    def open(
        cls,
        path: str | PathLike[str],
        *,
        fast_ingest: bool | None = None,
        max_view_cache_bytes: int | None = None,
        max_exact_prev_cache_bytes: int | Literal["auto"] | None = None,
        segment_max_bytes: int | None = None,
        direct_segment_threshold_bytes: int | None = None,
        min_delta_savings_pct: int | None = None,
        m_max_chain_depth: int | None = None,
        max_keyframe_span: int | None = None,
        async_staging_pool_bytes: int | None = None,
        async_staging_pressure_relief: bool | None = None,
        async_staging_min_avail_bytes: int | None = None,
        async_staging_min_avail_pct: int | None = None,
    ) -> SeriesStore:
        return cls(
            PySeriesStore.open(
                path,
                fast_ingest=fast_ingest,
                max_view_cache_bytes=max_view_cache_bytes,
                max_exact_prev_cache_bytes=max_exact_prev_cache_bytes,
                segment_max_bytes=segment_max_bytes,
                direct_segment_threshold_bytes=direct_segment_threshold_bytes,
                min_delta_savings_pct=min_delta_savings_pct,
                m_max_chain_depth=m_max_chain_depth,
                max_keyframe_span=max_keyframe_span,
                async_staging_pool_bytes=async_staging_pool_bytes,
                async_staging_pressure_relief=async_staging_pressure_relief,
                async_staging_min_avail_bytes=async_staging_min_avail_bytes,
                async_staging_min_avail_pct=async_staging_min_avail_pct,
            )
        )

    @classmethod
    def open_recover(
        cls,
        path: str | PathLike[str],
        *,
        fast_ingest: bool | None = None,
        max_view_cache_bytes: int | None = None,
        max_exact_prev_cache_bytes: int | Literal["auto"] | None = None,
        segment_max_bytes: int | None = None,
        direct_segment_threshold_bytes: int | None = None,
        min_delta_savings_pct: int | None = None,
        m_max_chain_depth: int | None = None,
        max_keyframe_span: int | None = None,
        async_staging_pool_bytes: int | None = None,
        async_staging_pressure_relief: bool | None = None,
        async_staging_min_avail_bytes: int | None = None,
        async_staging_min_avail_pct: int | None = None,
    ) -> tuple[SeriesStore, RecoveryReport]:
        core, rep = PySeriesStore.open_recover(
            path,
            fast_ingest=fast_ingest,
            max_view_cache_bytes=max_view_cache_bytes,
            max_exact_prev_cache_bytes=max_exact_prev_cache_bytes,
            segment_max_bytes=segment_max_bytes,
            direct_segment_threshold_bytes=direct_segment_threshold_bytes,
            min_delta_savings_pct=min_delta_savings_pct,
            m_max_chain_depth=m_max_chain_depth,
            max_keyframe_span=max_keyframe_span,
            async_staging_pool_bytes=async_staging_pool_bytes,
            async_staging_pressure_relief=async_staging_pressure_relief,
            async_staging_min_avail_bytes=async_staging_min_avail_bytes,
            async_staging_min_avail_pct=async_staging_min_avail_pct,
        )
        return cls(core), RecoveryReport(
            used_prev_manifest=bool(rep["used_prev_manifest"]),
            recovered_wal_steps=int(rep["recovered_wal_steps"]),
            deduplicated_wal_steps=int(rep["deduplicated_wal_steps"]),
            truncated_wal_tail_bytes=int(rep["truncated_wal_tail_bytes"]),
            cleaned_temp_files=int(rep["cleaned_temp_files"]),
        )

    @property
    def path(self) -> Path:
        return Path(self._core.path)

    @property
    def closed(self) -> bool:
        return self._core.closed

    def close(self) -> None:
        self._core.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def step_ids(self) -> list[int]:
        return self._core.step_ids()

    @property
    def segment_ids(self) -> list[int]:
        return self._core.segment_ids()

    @property
    def wal_step_ids(self) -> list[int]:
        return self._core.wal_step_ids()

    @property
    def schema(self) -> list[TensorSpec]:
        return [
            TensorSpec(
                name=entry["name"],
                tensor_class=entry["tensor_class"],
                dtype=entry["dtype"],
                shape=tuple(entry["shape"]),
            )
            for entry in self._core.schema()
        ]

    @property
    def view_config(self) -> ViewConfig:
        return ViewConfig.from_raw_dict(self._core.view_config())

    def ingest_step(
        self,
        step_id: int,
        tensors: _TensorSequence | _TensorMapping,
        small_records: Mapping[str, bytes | bytearray | memoryview]
        | Sequence[tuple[str, bytes | bytearray | memoryview]]
        | None = None,
    ) -> int:
        """Synchronously ingests one checkpoint step in bounded ``<= 96 MiB`` batches.

        Non-mutation contract (torn-snapshot prevention):
            To preserve an ``O(96 MiB)`` memory budget, ``ingest_step()`` does not copy the
            entire step upfront. Callers **must not mutate** any input array/buffer until
            ``ingest_step()`` returns; mutating buffers from another thread (or overwriting
            in-place) mid-call can produce torn snapshots across batches or between ``SEC_VIEW``
            and ``SEC_WEIGHTS``. If you need to resume training/mutating buffers immediately,
            use :meth:`ingest_step_async` instead.

        CKSG v2 trade-off note:
            When ``view_enabled=True``, ``step_bytes >= direct_segment_threshold_bytes``, and
            mutable buffers (``numpy.ndarray`` / ``torch.Tensor`` / ``bytearray``) are passed,
            ``Master`` tensors are extracted once for ``SEC_VIEW`` and once for ``SEC_WEIGHTS``.
            Immutable ``bytes`` inputs are retained zero-copy in both passes.
        """
        return self._core.ingest_step(
            step_id,
            _coerce_tensors(tensors),
            _coerce_small_records(small_records),
        )

    def ingest_step_async(
        self,
        step_id: int,
        tensors: _TensorSequence | _TensorMapping,
        small_records: Mapping[str, bytes | bytearray | memoryview]
        | Sequence[tuple[str, bytes | bytearray | memoryview]]
        | None = None,
    ) -> None:
        """Two-phase async snapshot ingest (``max_inflight=1``).

        Captures a consistent snapshot of all mutable input buffers before returning (retaining
        immutable ``bytes`` zero-copy), so callers may safely mutate or overwrite input tensors
        immediately after this method returns. Concurrent callers are serialized before snapshot
        allocation to prevent duplicate RAM spikes.
        """
        self._core.ingest_step_async(
            step_id,
            _coerce_tensors(tensors),
            _coerce_small_records(small_records),
        )

    def async_staging_pool_stats(self) -> dict[str, int]:
        """Returns runtime counters and byte usage for the opt-in async staging pool."""
        return self._core.async_staging_pool_stats()

    def wait_async(self) -> None:
        self._core.wait_async()

    def flush(self) -> dict[str, Any] | None:
        return self._core.flush()

    def read_step(self, step_id: int) -> StepData:
        raw_tensors, raw_smalls = self._core.read_step(step_id)
        tensors = [_tuple_to_output(t) for t in raw_tensors]
        smalls = dict(raw_smalls)
        return StepData(step_id=step_id, tensors=tensors, small_records=smalls)

    def read_weights_items(
        self,
        step_ids: Sequence[int],
        *,
        tensor_class: str | None = None,
    ) -> dict[int, list[TensorOutput]]:
        tc = None if tensor_class is None else normalize_tensor_class(tensor_class)
        rows = self._core.read_weights([int(s) for s in step_ids], tensor_class=tc)
        return {
            sid: [_tuple_to_output(t) for t in tensors]
            for sid, tensors in rows
        }

    def read_weights(
        self,
        step_ids: Sequence[int],
        *,
        tensor_class: str | None = None,
    ) -> dict[int, dict[str, TensorOutput]]:
        tc = None if tensor_class is None else normalize_tensor_class(tensor_class)
        rows = self.read_weights_items(step_ids, tensor_class=tc)
        if tc is None:
            return {sid: _keyed_tensor_dict(items) for sid, items in rows.items()}
        return {
            sid: {t.name: t for t in items}
            for sid, items in rows.items()
        }

    def read_view(
        self,
        step_ids: Sequence[int] | None = None,
        *,
        tensors: Sequence[str] | None = None,
    ) -> dict[int, dict[str, np.ndarray]]:
        sids = None if step_ids is None else [int(s) for s in step_ids]
        tnames = None if tensors is None else [str(t) for t in tensors]
        rows = self._core.read_view(step_ids=sids, tensors=tnames)
        return {
            sid: {name: arr for name, _tid, _shape, arr in items}
            for sid, items in rows
        }

    def read_summary(
        self,
        step_ids: Sequence[int] | None = None,
        *,
        tensors: Sequence[str] | None = None,
    ) -> dict[int, dict[str, TensorSummary]]:
        sids = None if step_ids is None else [int(s) for s in step_ids]
        tnames = None if tensors is None else [str(t) for t in tensors]
        rows = self._core.read_summary(step_ids=sids, tensors=tnames)
        return {
            sid: {
                name: TensorSummary.from_raw_dict(name, raw_dict)
                for name, raw_dict in items
            }
            for sid, items in rows
        }

    def read_tensor_trajectory(
        self,
        tensor_name: str,
        step_ids: Sequence[int] | None = None,
        *,
        tensor_class: str = "master",
    ) -> dict[int, TensorOutput]:
        tc = normalize_tensor_class(tensor_class)
        sids = None if step_ids is None else [int(s) for s in step_ids]
        rows = self._core.read_tensor_trajectory(
            tensor_name,
            tensor_class=tc,
            step_ids=sids,
        )
        return {
            sid: TensorOutput(
                name=tensor_name,
                tensor_class=tc,
                dtype=dt,
                shape=tuple(shape),
                array=arr,
            )
            for sid, dt, shape, arr in rows
        }

    def read_tensor_slice(
        self,
        step_id: int,
        tensor_name: str,
        elem_start: int,
        elem_end: int,
        *,
        tensor_class: str = "master",
    ) -> TensorOutput:
        tc = normalize_tensor_class(tensor_class)
        dt, _full_shape, arr = self._core.read_tensor_slice(
            int(step_id),
            tensor_name,
            int(elem_start),
            int(elem_end),
            tensor_class=tc,
        )
        return TensorOutput(
            name=tensor_name,
            tensor_class=tc,
            dtype=dt,
            shape=arr.shape,
            array=arr,
        )

    def read_small_records(self, step_id: int) -> dict[str, bytes]:
        """Reads only `SmallRecord` (`CKSM`) entries for `step_id` without decoding tensor blocks."""
        return dict(self._core.read_small_records(int(step_id)))

    def list_step_tensors(self, step_id: int) -> list[TensorSpec]:
        """Returns schema entries for all tensors present at `step_id` without decoding payloads."""
        return [
            TensorSpec(
                name=entry["name"],
                tensor_class=entry["tensor_class"],
                dtype=entry["dtype"],
                shape=tuple(entry["shape"]),
            )
            for entry in self._core.list_step_tensors(int(step_id))
        ]

    def read_tensors(
        self,
        step_id: int,
        keys: Sequence[tuple[str, str]],
    ) -> list[TensorOutput]:
        """Selectively decodes `(name, tensor_class)` entries at `step_id` sharing `Master` blocks."""
        norm_keys = [(str(name), normalize_tensor_class(tc)) for name, tc in keys]
        raw_items = self._core.read_tensors(int(step_id), norm_keys)
        return [_tuple_to_output(t) for t in raw_items]

    def read_tensor_nd_slice(
        self,
        step_id: int,
        tensor_name: str,
        offsets: Sequence[int],
        lengths: Sequence[int],
        *,
        tensor_class: str = "master",
    ) -> TensorOutput:
        """Reads an arbitrary N-D sub-box `[offsets[d] .. offsets[d] + lengths[d])` via chunk-selective decoding."""
        tc = normalize_tensor_class(tensor_class)
        dt, sl_shape, arr = self._core.read_tensor_nd_slice(
            int(step_id),
            tensor_name,
            [int(o) for o in offsets],
            [int(ln) for ln in lengths],
            tensor_class=tc,
        )
        return TensorOutput(
            name=tensor_name,
            tensor_class=tc,
            dtype=dt,
            shape=tuple(sl_shape),
            array=arr,
        )

    def prune_steps(self, keep_step_ids: Sequence[int]) -> PruneReport:
        rep = self._core.prune_steps([int(s) for s in keep_step_ids])
        return PruneReport(
            kept_steps=int(rep["kept_steps"]),
            removed_steps=int(rep["removed_steps"]),
            rebased_blocks=int(rep["rebased_blocks"]),
            rebased_views=int(rep["rebased_views"]),
            rewritten_segments=int(rep["rewritten_segments"]),
            removed_segments=int(rep["removed_segments"]),
            bytes_rewritten=int(rep["bytes_rewritten"]),
            bytes_reclaimed=int(rep["bytes_reclaimed"]),
        )

    def average_steps(
        self,
        step_ids: Sequence[int],
        out_path: str | PathLike[str],
        *,
        weights: Sequence[float] | None = None,
        tensor_class: str = "derived",
    ) -> AverageReport:
        tc = normalize_tensor_class(tensor_class)
        w_arg = None if weights is None else [float(w) for w in weights]
        rep = self._core.average_steps(
            [int(s) for s in step_ids],
            out_path,
            weights=w_arg,
            tensor_class=tc,
        )
        return AverageReport(
            n_steps=int(rep["n_steps"]),
            n_tensors=int(rep["n_tensors"]),
            output_bytes=int(rep["output_bytes"]),
        )

    def verify(self) -> VerifyReport:
        rep = self._core.verify()
        return VerifyReport(
            n_segments=int(rep["n_segments"]),
            n_wal_steps=int(rep["n_wal_steps"]),
            n_steps=int(rep["n_steps"]),
            verified_summaries=int(rep["verified_summaries"]),
            verified_views=int(rep["verified_views"]),
            verified_blocks=int(rep["verified_blocks"]),
            verified_smalls=int(rep["verified_smalls"]),
        )

    def storage_breakdown(self) -> dict[str, Any]:
        return self._core.storage_breakdown()

    def inspect_blocks(self) -> list[dict[str, Any]]:
        return self._core.inspect_blocks()

    def inspect_views(self) -> list[dict[str, Any]]:
        return self._core.inspect_views()

    def diagnostics(self) -> list[dict[str, Any]]:
        return self._core.diagnostics()

    def metrics(self) -> StoreMetrics:
        return StoreMetrics.from_raw_dict(self._core.metrics())
