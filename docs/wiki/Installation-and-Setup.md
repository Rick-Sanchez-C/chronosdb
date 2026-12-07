# Installation and Setup

ChronosDB is a hybrid **Rust + Python** package (`chronosdb`). The core storage engine (`chronosdb-core`) is compiled into a Python `abi3` native extension (`chronosdb._core`) using PyO3 and Maturin.

---

## System Requirements

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Python** | `>= 3.12` | Targets Python 3.12+ with `abi3` stable ABI extension (`_core.abi3.so`) |
| **NumPy** | `>= 1.26` | Installed automatically as the only required runtime dependency |
| **Rust Toolchain** | `edition = 2021` (stable) | Required only when building from source or running Rust tests/benchmarks |
| **Build Tool** | [`uv`](https://docs.astral.sh/uv/) (recommended) or `maturin >= 1.7,<2.0` | Used to build `chronosdb._core` from `crates/chronosdb-py` |
| **OS** | Linux / macOS | Full POSIX NVMe/RAID and `mmap`/`pread` positional I/O support |

---

## Optional Dependency Extras

Defined in [`pyproject.toml`](https://github.com/Rick-Sanchez-C/chronosdb/blob/main/pyproject.toml):

| Extra | Packages Installed | When You Need It |
| :--- | :--- | :--- |
| *(base)* | `numpy>=1.26` | Core `SeriesStore` API with NumPy arrays |
| `ml` | `torch>=2.3`, `safetensors>=0.4` | PyTorch adapters (`bfloat16`-safe), `PinnedBufferPool`, `safetensors` I/O, DCP, FSDP2, Megatron-Core |
| `hf` | `torch>=2.3`, `safetensors>=0.4`, `transformers>=4.40`, `accelerate>=0.30`, `huggingface_hub>=0.23` | Hugging Face `Trainer`, `Accelerate`, sharded `safetensors`, and Hub utilities |
| `peft` | `peft>=0.11`, `transformers>=4.40` | LoRA / PEFT adapter checkpointing (`ChronosPeftCheckpointer`) |
| `dev` | `pytest>=8.0`, `pytest-benchmark>=4.0`, `maturin>=1.7`, `safetensors>=0.4`, `ruff>=0.8`, `pyright>=1.1.390`, `mypy>=1.14` | Building from source, linting, type-checking, stub verification, and running tests |

---

## Building from Source (Recommended with `uv`)

Clone the repository and build the release `abi3` extension:

```bash
git clone https://github.com/Rick-Sanchez-C/chronosdb.git
cd chronosdb

# Sync Python environment with dev + ML extras
uv sync --extra dev --extra ml

# Compile crates/chronosdb-py in release mode (LTO = thin)
uv run maturin develop --release
```

To also include Hugging Face and PEFT integrations:

```bash
uv sync --extra dev --extra ml --extra hf --extra peft
uv run maturin develop --release
```

### Alternative: Standard `pip` / `venv` + `maturin`

```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install "maturin>=1.7,<2.0" numpy torch safetensors
maturin develop --release
```

---

## Verifying Your Installation

### 1. Confirm the `abi3` Native Extension Loads

```bash
uv run --no-sync python -c "import chronosdb, chronosdb._core as c; print(c.__file__); assert c.__file__.endswith('.abi3.so')"
```

### 2. Run the Test Suites

```bash
# Rust core workspace tests (chronosdb-core + chronosdb-py)
cargo test --workspace

# Python integration test suite (excludes micro-benchmarks by default)
uv run --no-sync pytest
```

> [!TIP]
> Always build with `maturin develop --release` when measuring throughput or running training workloads. Debug builds omit Rust optimizations and `lto = "thin"`, which significantly slows down `zstd`, `BYTEPLANES`, and CRC32C/xxh3 pipelines.

---

**Next:** [Quickstart](Quickstart) · [When to Use ChronosDB](When-to-Use-ChronosDB) · [Contributing and Development](Contributing-and-Development)
