## Summary

<!-- Describe what this PR changes and why. -->

Fixes #(issue)

## Verification Checklist

- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo nextest run --workspace` and `cargo test --doc --workspace`
- [ ] `cargo deny check`
- [ ] `uvx ruff check python tests`
- [ ] `uv run --no-sync pyright` and `uv run --no-sync stubtest chronosdb._core`
- [ ] `uv run --no-sync pytest`
- [ ] Updated `python/chronosdb/_core.pyi` (if `_core` Rust/PyO3 bindings changed)
- [ ] Updated `docs/wiki/` and `CHANGELOG.md` (if public APIs or user-facing behavior changed)
