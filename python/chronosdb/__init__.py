"""ChronosDB for ML (`chronosdb`) Python package."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from . import adapters, integrations, io_safetensors, verify
from ._core import (
    ChronosConfigWarning,
    ChronosCorruptionError,
    ChronosError,
    ChronosFormatError,
    ChronosIoError,
    ChronosStateError,
    PySeriesStore,
    zipnn_compress_tensor,
    zipnn_decompress_tensor,
    zstd_compress,
    zstd_decompress,
)
from .store import SeriesStore
from .types import (
    AverageReport,
    OptimizeReport,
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
)

try:
    __version__ = _pkg_version("chronosdb")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "ChronosConfigWarning",
    "ChronosError",
    "ChronosCorruptionError",
    "ChronosFormatError",
    "ChronosStateError",
    "ChronosIoError",
    "PySeriesStore",
    "SeriesStore",
    "ViewConfig",
    "TensorSummary",
    "TensorSpec",
    "TensorInput",
    "TensorOutput",
    "StepData",
    "VerifyReport",
    "AverageReport",
    "OptimizeReport",
    "PruneReport",
    "RecoveryReport",
    "StoreMetrics",
    "adapters",
    "integrations",
    "io_safetensors",
    "verify",
    "zstd_compress",
    "zstd_decompress",
    "zipnn_compress_tensor",
    "zipnn_decompress_tensor",
]
