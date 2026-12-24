# Changelog

All notable changes to **ChronosDB** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-24

### Added
- **Wire Format v3 (`WIRE_VERSION_V3 = 3`) & `PlaneCodec::Huffman = 4` (`arXiv:2411.05239`):**
  - Added 4-stream SIMD/BMI2 canonical `Huff0` (`HUF_*`) plane compression (`PlaneCodec::Huffman = 4`) for skewed floating-point `Rotl1BytePlanes` and `< 50%`-zero delta `BytePlanes` with O(1) histogram entropy bail-out.
  - Upgraded `CKMF` (`112 B` header, `56 B` `SegmentMeta` with `SegmentTierState` and `batch_id`, monotonic `next_tensor_id`, `empty_analytics_steps`), `CKCM` (`68 B` header persisting live batch state in WAL commits), and `CKSG` (`C3` single-pass section order `[SEC_SUMMARY, SEC_WEIGHTS, SEC_OPTIMIZER, SEC_VIEW, SEC_SMALL]`), cleanly rejecting `version != 3` with `ChronosError::UnsupportedVersion` (`ChronosFormatError`).
- **Synchronized Online Delta Batches (`delta_batch_steps`) & O(1) Zero-Rebase Auto-Prune (`auto_prune_keep_steps`):**
  - Added structural `delta_batch_steps` isolation (100% Keyframe barrier at batch start, `1` `.seg` per `batch_id`, `delta_batch_steps_too_small` warning when `< 4`), `CKSU`-guided early batch reset (`early_batch_reset`), and O(1) zero-rebase `AnalyticsOnly` auto-pruning (`auto_prune_keep_steps`, `auto_prune_keep_views`, `analytics_step_ids`, `batch_policy()`, `configure_batch_policy()`).
  - Added global restorable `step_ids` rank intersection across distributed `DCP`, `FSDP2`, and `Megatron-Core` integrations (`include_analytics_only` option for historical analytics discovery).
- **Post-Training Variable-Length Skip-Tree Optimizer (`optimize_chains` & `ingest_offline_series`):**
  - Added dyadic Skip-Tree candidate pruning via `SEC_SUMMARY`, adaptive `8 -> 16` stratified chunk sampling with `beta_KF` / `beta_Delta` calibration, exact 3D-Pareto interval DP + convex-hull Kneedle selection (`auto_knee | min_storage | fast_restore`), and bounded-RAM Tensor-Major Bélády materialization with horizontal `64 MiB` chunk-striping (`> 256 MiB`), raw block reuse, and LRU-bounded (`<= 32` FDs) bucket writers (`OptimizeReport`).

### Changed
- **Read-Path `pread64` & Rayon `futex` Reductions:**
  - Coalesced segment footer+index and block header+directory opens into single `64 KiB` `pread64` probes, moved contiguous per-node batch `pread64` reads (`prefetch_batch_spans`) outside Rayon chunk loops, added adaptive `128 MiB`-capped chunk batching, and eliminated intermediate trajectory read allocations.
- **GCP B1–B8 Performance Validation (`80/80` `PASS`):**
  - Validated Wire v3, `ChronosDB_SkipTree_PostTraining` (`optimize_chains(preset="auto_knee")`), and `ZipNN_Delta` (`arXiv:2411.05239` §4.4) across `1.359 TB` of `Qwen2.5-3B` WSD checkpoints, `OLMoE-1B-7B`, and `AdamW8bit`: `901.18 GB` (`1.508×`) online compression vs `980.99 GB` (`1.385×`) `ZipNN_Delta` (`2.41×` faster encode), `11.31 s` (`3.874 GB/s`, `-49.9%`) cold restore at `step_300` (`40.8×` faster than `ZipNN_Delta`), `39.61 s` (`1.715 GB/s`) 10-step `fp64` RNE checkpoint averaging, and `5.58 s` (`1.504 GB/s`) 31-step full trajectory decode (`56.0 ms` via `CKSU`).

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
