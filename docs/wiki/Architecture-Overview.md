# Architecture Overview

ChronosDB separates **high-throughput ML ecosystem ergonomics (Python)** from **zero-overhead, deterministic binary storage (Rust)** across three cleanly layered components:

1. **`chronosdb-core` (Rust):** Pure storage engine, IEEE-754 bit-exact codecs, temporal delta forest, `CKSU` summary engine, `CKVW` quantized weight views, append-only WAL (`wal.log`), unified 5-section segments (`sNNNNNN.seg`), atomic manifest (`manifest.bin`), crash recovery, pruning/rebasing, and streaming EMA.
2. **`chronosdb-py` (PyO3 `abi3`):** Native extension (`chronosdb._core`) handling zero-copy buffer extraction, NumPy/PyTorch tensor interoperability, GIL release (`py.detach`), async background worker orchestration, and bounded staging pools.
3. **`chronosdb` (Python Package):** High-level `SeriesStore` API, typed containers, PyTorch/Safetensors adapters, and native distributed training integrations (PyTorch DCP, FSDP2, Megatron-Core, and Hugging Face).

---

## Layered Component Diagram

```mermaid
flowchart TB
    subgraph L1["1. Ecosystem Integrations (Python)"]
        DCP["integrations.dcp (ChronosStorageWriter / Reader)"]
        FSDP["integrations.fsdp2 (ChronosFSDP2Checkpointer)"]
        MEG["integrations.megatron (4D Sharded / torch_dist)"]
        HF["integrations.hf (Trainer / Accelerate / PEFT / Hub)"]
        ADP["adapters & io_safetensors"]
    end

    subgraph L2["2. High-Level Python API"]
        SS["SeriesStore & Typed Reports (types.py)"]
        VER["verify.py (verify_series / assert_steps_bit_exact)"]
    end

    subgraph L3["3. PyO3 Extension (chronosdb-py / _core.abi3.so)"]
        PYS["PySeriesStore + GIL Release"]
        STG["Async Staging Pool & _SealedPinnedBuffer"]
        MEM["sysmem (Rank-Aware Host RAM Discovery)"]
    end

    subgraph L4["4. Rust Storage Engine (chronosdb-core)"]
        CODEC["block / planes / derived (DERIVED_RNE, BYTEPLANES, Zstd)"]
        DELTA["forest / cache (SUB_PREV, SUB_KEYFRAME, Priority LRU)"]
        ANALYTIC["summary (CKSU) & view (CKVW)"]
        PERSIST["wal (CKCM) + segment (CKSG) + manifest (CKMF)"]
        MAINT["prune (Lossless Rebase) & average (Streaming fp64 RNE)"]
    end

    L1 --> SS
    SS --> PYS
    VER --> SS
    ADP --> PYS
    PYS --> STG
    PYS --> MEM
    PYS --> CODEC
    CODEC --> DELTA --> PERSIST
    ANALYTIC --> PERSIST
    MAINT --> DELTA
```

---

## On-Disk Directory Layout

### Single-Store Layout (`SeriesStore`)

Every `SeriesStore` manages a single directory on disk:

```text
my_run.cdb/
├── manifest.bin          # Authoritative series schema, view config, and segment registry (CKMF)
├── manifest.bin.prev     # Previous atomic manifest snapshot for crash fallback
├── wal.log               # Append-only step commit log (CKCM) + un-flushed step records
├── s000000.seg           # Immutable unified 5-section segment (CKSG)
├── s000001.seg           # Subsequent segment after segment_steps / segment_max_bytes rollover
└── ...
```

During active writes or pruning, temporary staging files (`*.tmp`, e.g., `s000001.seg.tmp` or `manifest.bin.tmp`) are written atomically and renamed via POSIX rename + directory `fsync`. Any leftover `.tmp` files from an ungraceful `SIGKILL` are automatically removed by `SeriesStore.open_recover(...)`.

### Distributed Multi-Rank Layout (DCP / FSDP2 / Megatron-Core)

Distributed integrations avoid cross-rank write lock contention by giving each rank its own persistent `SeriesStore` while writing lightweight coordinator metadata atomically:

```text
distributed_ckpt/
├── ranks/
│   ├── rank_0/           # Independent SeriesStore (hot exact_prev_cache across steps)
│   │   ├── manifest.bin
│   │   ├── wal.log
│   │   └── s000000.seg
│   ├── rank_1/
│   └── ...
└── steps/
    └── step_00000100/
        ├── .metadata     # DCP Metadata (when using DCP / FSDP2)
        └── step_meta.json
```

Keeping a persistent per-rank `SeriesStore` open across steps (via `RankStoreCache`) preserves the in-memory `exact_prev_cache` so cross-step temporal delta encoding (`SUB_PREV`) operates continuously without re-reading prior steps from disk.

---

## Data Flow: Ingest Path vs. Read Path

### Ingest Path

```mermaid
flowchart LR
    IN["Input Tensors + small_records"] --> STG{"Sync or Async?"}
    STG -->|"ingest_step"| BATCH["Bounded <= 96 MiB Batches"]
    STG -->|"ingest_step_async"| SNAP["Capture Snapshot + Release GIL"]
    SNAP --> BATCH
    BATCH --> CLASS{"TensorClass"}
    CLASS -->|"master / m / v / buffer"| PRED["Select NONE / SUB_PREV / SUB_KEYFRAME"]
    CLASS -->|"derived"| RNE["DERIVED_RNE vs Master + Exceptions"]
    PRED --> PLANE["BytePlanes / Rotl1BytePlanes + Zstd"]
    RNE --> PLANE
    BATCH --> SUM["Compute CKSU Summary (exact f64)"]
    BATCH --> VW["Optional CKVW Quantized View (Master)"]
    PLANE --> DEST{"step_bytes >= direct_segment_threshold_bytes?"}
    SUM --> DEST
    VW --> DEST
    DEST -->|"No (< 256 MiB)"| WAL["Append to wal.log (CKCM)"]
    DEST -->|"Yes (>= 256 MiB)"| SEG["Stream Direct to sNNNNNN.seg (CKSG)"]
```

### Read & Reconstruction Path

- **Full / Selective Exact Reads (`read_step`, `read_weights`, `read_tensors`):** Locate the step's block descriptors in WAL or `SegmentIndexTable`, resolve any `SUB_PREV` / `SUB_KEYFRAME` dependency chain (checking `exact_prev_cache` first), decode chunks in parallel via `rayon`, verify `xxh3_64` value hashes, and return NumPy/PyTorch buffers.
- **Chunk-Selective Slicing (`read_tensor_slice`, `read_tensor_nd_slice`):** Decompress only the 65,536-element chunks intersecting the requested element range or N-D sub-box, avoiding decoding the entire tensor.
- **O(1) Summaries (`read_summary`):** Read the fixed-size `CKSU` record directly from `SEC_SUMMARY` or `wal.log` without touching `SEC_WEIGHTS` or `SEC_OPTIMIZER`.

---

**Next:** [Compression and Encoding](Compression-and-Encoding) · [Storage Engine and Durability](Storage-Engine-and-Durability)
