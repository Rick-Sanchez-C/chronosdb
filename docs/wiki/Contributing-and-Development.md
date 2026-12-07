# Contributing & Development

Welcome to ChronosDB development! This guide covers repository layout, local Rust/Python quality gates mirroring CI, core test suites, and how this GitHub Wiki is maintained.

---

## 1. Repository Layout

```text
chronosdb/
├── Cargo.toml                  # Rust workspace (crates/chronosdb-core, crates/chronosdb-py)
├── pyproject.toml              # Python / Maturin / pytest / ruff / pyright configuration
├── deny.toml                   # cargo-deny dependency, license & advisory policy
├── crates/
│   ├── chronosdb-core/         # Pure Rust engine, codecs, WAL, segments, tests, Criterion benches
│   └── chronosdb-py/           # PyO3 native extension (`chronosdb._core` abi3)
├── python/
│   └── chronosdb/              # Python API (`SeriesStore`, types, adapters, integrations)
├── tests/                      # Python integration tests & pytest-benchmark suite
├── docs/wiki/                  # Source Markdown for the GitHub Wiki (synced via CI)
└── .github/workflows/          # CI: rust.yml, python.yml, coverage.yml, security.yml, sync-wiki.yml
```

---

## 2. Local Quality Gates (CI Parity)

All PRs targeting `main` must pass the Rust, Python, and Security checks configured in `.github/workflows/`.

### Rust Core (`rust.yml` & `security.yml`)

```bash
# Lint (warnings treated as errors)
cargo clippy --workspace --all-targets -- -D warnings

# Run Rust workspace tests (via cargo-nextest) + doctests
cargo nextest run --workspace
cargo test --doc --workspace

# Or standard cargo test
cargo test --workspace

# Dependency advisory, license, and source audit (deny.toml)
cargo deny check

# Optional local coverage for chronosdb-core (requires llvm-tools-preview + cargo-llvm-cov)
cargo llvm-cov nextest -p chronosdb-core --no-report
cargo llvm-cov report --summary-only
```

### Python Extension & Type Checks (`python.yml`)

```bash
# Lint & formatting checks
uvx ruff check python tests

# Build release abi3 native extension
uv sync --extra dev --extra ml
uv run --no-sync maturin develop --release

# Verify abi3 shared library output
uv run --no-sync python -c "import chronosdb._core as c; assert c.__file__.endswith('.abi3.so'), c.__file__"

# Static type checking & PyO3 stub parity
uv run --no-sync pyright
uv run --no-sync stubtest chronosdb._core

# Integration test suite
uv run --no-sync pytest
```

> [!IMPORTANT]
> If you add or change any signature on `PySeriesStore` or top-level `_core` functions in `crates/chronosdb-py`, update `python/chronosdb/_core.pyi` and verify with `uv run --no-sync stubtest chronosdb._core`.

---

## 3. Core Integrity Test Suites

### Rust Acceptance & Fuzz Suites (`crates/chronosdb-core/tests/`)

| Suite | Coverage |
| :--- | :--- |
| `t1_ieee754_fuzz.rs` | Bit-exact (`memcmp == 0`) reconstruction across `fp32`, `bf16`, `fp16` with `±0.0`, subnormals, `±inf`, custom NaN payloads, `NONE`, `SUB_PREV`, and `DERIVED_RNE` |
| `t2_reopt_invariance.rs` | Online chain-depth capping, `fast_ingest`, keyframe triggers, reopen/append, and sparse `TensorSummary` invariants |
| `t3_crash_recovery.rs` | WAL crash recovery across 50 random truncation offsets and mid-flush crash states |
| `t4_bit_rot.rs` | Bit-rot detection across `manifest.bin`, `wal.log`, `CKSU`, `CKVW` (`xxh3`), `CKBK` (`xxh3`), and `CKSG` |
| `t5_lifecycle_integrity.rs` | 116-step multi-segment integrity, `View` sliding-window fidelity, `Summary`, and section isolation |

### Python Test Suites (`tests/`)

Covers primitives (`test_phase0_primitives.py`, `test_v2_2_primitives.py`), GIL release & exception mapping (`test_gil_and_exceptions.py`), lifecycle & NumPy (`test_lifecycle_and_numpy.py`), PyTorch & Safetensors (`test_torch_and_safetensors.py`), API edge cases (`test_api_coverage_and_edge_cases.py`), and distributed integrations (`test_dcp_integration.py`, `test_fsdp2_integration.py`, `test_megatron_integration.py`, `test_hf_integration.py`, `test_distributed_multiprocess.py`).

---

## 4. Wiki Documentation Workflow

This wiki is version-controlled inside the main repository under `docs/wiki/` and automatically published to the GitHub Wiki (`chronosdb.wiki.git`) by `.github/workflows/sync-wiki.yml` whenever changes land on `main` (or via manual `workflow_dispatch`).

**Authoring Rules:**
1. Edit or add Markdown files in `docs/wiki/` using bare GitHub Wiki slugs for internal links (e.g., `[Quickstart](Quickstart)` — never `(Quickstart.md)`).
2. Keep `_Sidebar.md` updated whenever adding or renaming pages.
3. Submit documentation changes via normal Pull Requests so code and docs stay in sync.

---

**Next:** [Troubleshooting & FAQ](Troubleshooting-and-FAQ) · [Home](Home)
