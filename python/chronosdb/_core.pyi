"""Type stubs for the compiled `chronosdb._core` PyO3 extension module."""

from collections.abc import Sequence
from os import PathLike
from typing import Any, Self, final

import numpy as np

__all__ = [
    "ChronosConfigWarning",
    "ChronosCorruptionError",
    "ChronosError",
    "ChronosFormatError",
    "ChronosIoError",
    "ChronosStateError",
    "PySeriesStore",
    "_SealedPinnedBuffer",
    "available_host_ram_bytes",
    "available_ram_per_rank_bytes",
    "local_world_size",
    "zipnn_compress_tensor",
    "zipnn_decompress_tensor",
    "zstd_compress",
    "zstd_decompress",
]

class ChronosError(Exception): ...
class ChronosCorruptionError(ChronosError): ...
class ChronosFormatError(ChronosError): ...
class ChronosStateError(ChronosError): ...
class ChronosIoError(ChronosError): ...
class ChronosConfigWarning(UserWarning): ...

def zstd_compress(data: Any, level: int = 3) -> bytes: ...
def zstd_decompress(data: Any, max_raw_bytes: int = ...) -> bytes: ...
def zipnn_compress_tensor(data: Any, dtype: str, level: int = 22) -> bytes: ...
def zipnn_decompress_tensor(data: Any, dtype: str) -> bytes: ...
def available_host_ram_bytes() -> int | None: ...
def available_ram_per_rank_bytes() -> int | None: ...
def local_world_size() -> int: ...

type _RawTensorTuple = tuple[str, str, str, list[int], np.ndarray[Any, Any]]
type _RawTensorArg = tuple[str, str, str, list[int], Any]
type _MultiFileRangeArg = tuple[str, str, str, list[int], int, int, int]
type _OfflineStepArg = tuple[
    int,
    list[_RawTensorArg],
    list[_MultiFileRangeArg],
    list[tuple[str, Any]] | None,
]

@final
class _SealedPinnedBuffer:
    def __new__(cls, buffer: Any, pool: Any = None, handle: Any = None) -> Self: ...
    def release(self) -> None: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def consumed(self) -> bool: ...

@final
class PySeriesStore:
    @staticmethod
    def create(
        path: str | PathLike[str],
        schema: list[tuple[str, str, str, list[int]]] | None = None,
        segment_steps: int = 16,
        max_chain_depth: int = ...,
        exact_zstd_level: int = 3,
        fast_ingest: bool = False,
        view_enabled: bool = True,
        view_block_elems: int = 65536,
        view_keyframe: int = 16,
        view_zstd_level: int = 1,
        tau_f32: float = 0.001,
        tau_bf16: float = 0.005,
        tau_f16: float = 0.001,
        view_dtype_mask: int = ...,
        max_view_cache_bytes: int = ...,
        max_exact_prev_cache_bytes: int | str | None = None,
        segment_max_bytes: int = ...,
        direct_segment_threshold_bytes: int = ...,
        min_delta_savings_pct: int = ...,
        m_max_chain_depth: int = 0,
        max_keyframe_span: int = ...,
        async_staging_pool_bytes: int = ...,
        async_staging_pressure_relief: bool = ...,
        async_staging_min_avail_bytes: int = ...,
        async_staging_min_avail_pct: int = ...,
        delta_batch_steps: int = ...,
        early_batch_reset: bool = True,
        auto_prune_keep_steps: int | None = None,
        auto_prune_keep_views: bool = False,
    ) -> PySeriesStore: ...
    @staticmethod
    def open(
        path: str | PathLike[str],
        fast_ingest: bool | None = None,
        max_view_cache_bytes: int | None = None,
        max_exact_prev_cache_bytes: int | str | None = None,
        segment_max_bytes: int | None = None,
        direct_segment_threshold_bytes: int | None = None,
        min_delta_savings_pct: int | None = None,
        m_max_chain_depth: int | None = None,
        max_keyframe_span: int | None = None,
        async_staging_pool_bytes: int | None = None,
        async_staging_pressure_relief: bool | None = None,
        async_staging_min_avail_bytes: int | None = None,
        async_staging_min_avail_pct: int | None = None,
        early_batch_reset: bool | None = None,
        auto_prune_keep_steps: int | None = None,
        disable_auto_prune: bool = False,
        auto_prune_keep_views: bool | None = None,
    ) -> PySeriesStore: ...
    @staticmethod
    def open_recover(
        path: str | PathLike[str],
        fast_ingest: bool | None = None,
        max_view_cache_bytes: int | None = None,
        max_exact_prev_cache_bytes: int | str | None = None,
        segment_max_bytes: int | None = None,
        direct_segment_threshold_bytes: int | None = None,
        min_delta_savings_pct: int | None = None,
        m_max_chain_depth: int | None = None,
        max_keyframe_span: int | None = None,
        async_staging_pool_bytes: int | None = None,
        async_staging_pressure_relief: bool | None = None,
        async_staging_min_avail_bytes: int | None = None,
        async_staging_min_avail_pct: int | None = None,
        early_batch_reset: bool | None = None,
        auto_prune_keep_steps: int | None = None,
        disable_auto_prune: bool = False,
        auto_prune_keep_views: bool | None = None,
    ) -> tuple[PySeriesStore, dict[str, Any]]: ...
    @property
    def path(self) -> str: ...
    @property
    def closed(self) -> bool: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: Any = None,
        exc_value: Any = None,
        traceback: Any = None,
    ) -> bool: ...
    def step_ids(self) -> list[int]: ...
    def analytics_step_ids(self) -> list[int]: ...
    def batch_policy(self) -> dict[str, Any]: ...
    def configure_batch_policy(
        self,
        early_batch_reset: bool | None = None,
        auto_prune_keep_steps: int | None = None,
        disable_auto_prune: bool = False,
        auto_prune_keep_views: bool | None = None,
    ) -> None: ...
    def segment_ids(self) -> list[int]: ...
    def wal_step_ids(self) -> list[int]: ...
    def schema(self) -> list[dict[str, Any]]: ...
    def view_config(self) -> dict[str, Any]: ...
    def ingest_step(
        self,
        step_id: int,
        tensors: list[_RawTensorArg],
        small_records: list[tuple[str, Any]] | None = None,
    ) -> int: ...
    def ingest_step_async(
        self,
        step_id: int,
        tensors: list[_RawTensorArg],
        small_records: list[tuple[str, Any]] | None = None,
    ) -> None: ...
    def ingest_file_ranges(
        self,
        step_id: int,
        path: str | PathLike[str],
        entries: list[tuple[str, str, str, list[int], int, int]],
        small_records: list[tuple[str, Any]] | None = None,
    ) -> int: ...
    def ingest_multi_file_ranges(
        self,
        step_id: int,
        paths: list[str | PathLike[str]],
        entries: list[tuple[str, str, str, list[int], int, int, int]],
        small_records: list[tuple[str, Any]] | None = None,
    ) -> int: ...
    def async_staging_pool_stats(self) -> dict[str, int]: ...
    def wait_async(self) -> None: ...
    def diagnostics(self) -> list[dict[str, Any]]: ...
    def metrics(self) -> dict[str, int]: ...
    def flush(self) -> dict[str, Any] | None: ...
    def read_step(
        self, step_id: int
    ) -> tuple[list[_RawTensorTuple], list[tuple[str, bytes]]]: ...
    def read_weights(
        self,
        step_ids: list[int],
        tensor_class: str | None = None,
    ) -> list[tuple[int, list[_RawTensorTuple]]]: ...
    def read_view(
        self,
        step_ids: list[int] | None = None,
        tensors: list[str] | None = None,
    ) -> list[tuple[int, list[tuple[str, int, list[int], np.ndarray[Any, Any]]]]]: ...
    def read_summary(
        self,
        step_ids: list[int] | None = None,
        tensors: list[str] | None = None,
    ) -> list[tuple[int, list[tuple[str, dict[str, Any]]]]]: ...
    def read_tensor_trajectory(
        self,
        tensor_name: str,
        tensor_class: str = "master",
        step_ids: list[int] | None = None,
    ) -> list[tuple[int, str, list[int], np.ndarray[Any, Any]]]: ...
    def read_tensor_slice(
        self,
        step_id: int,
        tensor_name: str,
        elem_start: int,
        elem_end: int,
        tensor_class: str = "master",
    ) -> tuple[str, list[int], np.ndarray[Any, Any]]: ...
    def read_small_records(self, step_id: int) -> list[tuple[str, bytes]]: ...
    def list_step_tensors(self, step_id: int) -> list[dict[str, Any]]: ...
    def read_tensors(
        self,
        step_id: int,
        keys: list[tuple[str, str]],
    ) -> list[_RawTensorTuple]: ...
    def read_tensor_nd_slice(
        self,
        step_id: int,
        tensor_name: str,
        offsets: list[int],
        lengths: list[int],
        tensor_class: str = "master",
    ) -> tuple[str, list[int], np.ndarray[Any, Any]]: ...
    def prune_steps(self, keep_step_ids: list[int]) -> dict[str, Any]: ...
    def average_steps(
        self,
        step_ids: list[int],
        out_path: str | PathLike[str],
        weights: list[float] | None = None,
        tensor_class: str = "derived",
    ) -> dict[str, Any]: ...
    def verify(self) -> dict[str, Any]: ...
    def storage_breakdown(self) -> dict[str, Any]: ...
    def inspect_blocks(self) -> list[dict[str, Any]]: ...
    def inspect_views(self) -> list[dict[str, Any]]: ...
    def optimize_chains(
        self,
        preset: str = "auto_knee",
        max_epoch_steps: int = ...,
        max_depth: int = ...,
        max_read_amplification: float = ...,
        stripe_threshold_bytes: int = ...,
        stripe_chunk_bytes: int = ...,
        max_open_bucket_fds: int = ...,
    ) -> dict[str, Any]: ...
    @staticmethod
    def ingest_offline_series(
        path: str | PathLike[str],
        steps: Sequence[_OfflineStepArg],
        file_paths: Sequence[str | PathLike[str]] | None = None,
        preset: str = "auto_knee",
        max_epoch_steps: int = ...,
        max_depth: int = ...,
        max_read_amplification: float = ...,
        stripe_threshold_bytes: int = ...,
        stripe_chunk_bytes: int = ...,
        max_open_bucket_fds: int = ...,
        segment_steps: int = 16,
        max_chain_depth: int = ...,
        exact_zstd_level: int = 3,
        fast_ingest: bool = False,
        view_enabled: bool = True,
        view_block_elems: int = 65536,
        view_keyframe: int = 16,
        view_zstd_level: int = 1,
        tau_f32: float = 0.001,
        tau_bf16: float = 0.005,
        tau_f16: float = 0.001,
        view_dtype_mask: int = ...,
        max_view_cache_bytes: int = ...,
        max_exact_prev_cache_bytes: int | str | None = None,
        segment_max_bytes: int = ...,
        direct_segment_threshold_bytes: int = ...,
        min_delta_savings_pct: int = ...,
        m_max_chain_depth: int = 0,
        max_keyframe_span: int = ...,
        async_staging_pool_bytes: int = ...,
        async_staging_pressure_relief: bool = ...,
        async_staging_min_avail_bytes: int = ...,
        async_staging_min_avail_pct: int = ...,
        delta_batch_steps: int = ...,
        early_batch_reset: bool = True,
        auto_prune_keep_steps: int | None = None,
        auto_prune_keep_views: bool = False,
    ) -> tuple[PySeriesStore, dict[str, Any]]: ...
