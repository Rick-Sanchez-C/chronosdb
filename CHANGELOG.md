# Changelog

All notable changes to **ChronosDB** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-10

### Added
- Prepared `chronosdb-core` for `crates.io` publishing with crate metadata, `README.md`, `LICENSE`/`NOTICE` packaging, and crate-level rustdoc doctests.
- Added open-source community documentation (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`), GitHub Issue/PR templates, and Dependabot configuration.
- Added `chronosdb.__version__`, expanded PyPI metadata in `pyproject.toml`, and automated GitHub Releases + `crates.io` Trusted Publishing in `.github/workflows/release.yml`.
- Polished `README.md` with badges, Rust/Python quickstart snippets, and headline GCP B1–B8 benchmark summaries.

### Changed
- Upgraded `zstd` dependency from `0.13` to `0.14` (`0.14.5`) across `chronosdb-core` and `chronosdb-py`.
- Upgraded `actions/setup-python` from `v6` to `v7` in `.github/workflows/release.yml`.

## [0.1.0] - 2026-12-07

### Added
- **Rust core storage engine (`chronosdb-core`):**
  - Bit-exact checkpoint time-series storage (`SeriesStore`) with WAL (`wal.log`), multi-section segment files (`sNNNNNN.seg`), schema registry (`manifest.bin`), CRC32C + `xxh3_64` integrity checks, and crash recovery (`open_recover`).
  - Temporal delta encoding (`SUB_PREV` / `SUB_KEYFRAME`), `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and exact `DERIVED_RNE` (`f32 -> bf16`/`fp16` with sparse exceptions).
  - Two-phase async ingestion (`ingest_step_async` / `ingest_step_async_shared`), selective/streaming reads (`read_step`, `read_weights`, `read_tensor_slice`, `read_tensor_trajectory`), streaming checkpoint averaging (`average_steps`), and retention pruning (`prune_steps`).
  - Controlled-lossy weight views (`ViewConfig` / `read_view`), O(1) exact `f64` summaries + `v_hist` histograms (`TensorSummary` / `read_summary`), and lock-free `StoreMetrics`.
- **Python `abi3` extension & package (`chronosdb`):**
  - PyO3/Maturin `cp312-abi3` bindings (`chronosdb._core`) with typed `.pyi` stubs and GIL-released FFI.
  - PyTorch & Safetensors adapters (`chronosdb.adapters`, `chronosdb.io_safetensors`) and native integrations for PyTorch DCP, FSDP2, Megatron-Core, and Hugging Face (`Trainer`, `Accelerate`, `PEFT`, Hub, sharded `safetensors`).
- **Documentation & CI/CD:**
  - Full GitHub Wiki (`docs/wiki/`) with automated sync workflow.
  - Multi-platform PyPI `abi3` wheel builds (Linux `x86_64`/`aarch64`, macOS `arm64`/`x86_64`, Windows `x64`) + sdist via OIDC Trusted Publishing.
