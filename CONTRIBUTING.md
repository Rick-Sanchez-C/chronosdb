# Contributing to ChronosDB

Thank you for your interest in contributing to **ChronosDB**! Whether you are reporting a bug, improving documentation, or submitting a Rust or Python pull request, this guide helps get you started.

For full repository layout, test-suite details, and Wiki authoring rules, see [Contributing & Development](https://github.com/Rick-Sanchez-C/chronosdb/wiki/Contributing-and-Development).

---

## Ways to Contribute

- **Bug reports & feature requests:** Use the [GitHub Issue templates](https://github.com/Rick-Sanchez-C/chronosdb/issues/new/choose).
- **Questions & design discussions:** Start a thread in [GitHub Discussions](https://github.com/Rick-Sanchez-C/chronosdb/discussions).
- **Code & documentation PRs:** Fork the repository, create a topic branch off `main`, and open a Pull Request.

---

## Development Setup

### Prerequisites

- **Rust** toolchain (`edition = 2021`, `clippy`)
- **Python** `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `maturin`
- Optional Rust tools matching CI: `cargo-nextest`, `cargo-deny`

### Local Quality Gates (CI Parity)

Every pull request targeting `main` must pass the Rust, Python, and Security workflows configured in `.github/workflows/`.

#### Rust Core (`chronosdb-core` & `chronosdb-py`)

```bash
# Lint (warnings treated as errors)
cargo clippy --workspace --all-targets -- -D warnings

# Run Rust tests and doctests
cargo nextest run --workspace
cargo test --doc --workspace

# Dependency advisory, license, and source audit (deny.toml)
cargo deny check
```

#### Python Extension & Integrations

```bash
# Lint
uvx ruff check python tests

# Build release abi3 extension
uv sync --extra dev --extra ml
uv run --no-sync maturin develop --release

# Type check & PyO3 stub parity
uv run --no-sync pyright
uv run --no-sync stubtest chronosdb._core

# Run test suite
uv run --no-sync pytest
```

> [!IMPORTANT]
> Any change to `PySeriesStore` or top-level `_core` bindings in `crates/chronosdb-py` must be reflected in `python/chronosdb/_core.pyi` and pass `stubtest chronosdb._core`.

---

## Pull Request Guidelines

- Keep PRs focused and well-scoped; include tests covering new behavior or bug fixes.
- Preserve existing bit-exactness, crash-recovery, and integrity invariants (`t1`–`t5` Rust suites and Python tests).
- Update `docs/wiki/` in the same PR when changing public APIs or behavior (the Wiki automatically syncs on merge to `main`).
- Follow conventional commit messages where practical (e.g., `feat(...)`, `fix(...)`, `docs(...)`, `perf(...)`, `ci(...)`).

---

## Code of Conduct

All participants are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).
