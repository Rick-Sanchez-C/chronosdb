//! Core Rust engine for ChronosDB for ML v2 (`CKMF` / `CKBK` / `CKSM` / `CKVW` / `CKSU` / `CKCM` / `CKSG`).
//!
//! `chronosdb-core` provides [`SeriesStore`], a bit-exact checkpoint time-series and
//! controlled-lossy weight-view storage engine designed for ML training workloads:
//!
//! - **Bit-exact codecs & temporal deltas:** `SUB_PREV` / `SUB_KEYFRAME` prediction,
//!   `ROTL1_BYTEPLANES` / `BYTEPLANES` + `zstd` compression, and exact `DERIVED_RNE`
//!   encoding (`f32 -> bf16`/`f16` with sparse exception patches).
//! - **WAL + unified segments:** Append-only `wal.log` commits, multi-section segment
//!   files (`sNNNNNN.seg`), schema registry (`manifest.bin`), CRC32C / `xxh3_64`
//!   integrity verification, and crash recovery via [`SeriesStore::open_recover`].
//! - **Selective & analytical access:** Weight-only reads, element-range slicing,
//!   longitudinal trajectories, O(1) [`TensorSummary`] records, controlled-lossy
//!   [`ViewConfig`] weight views, streaming averaging, and retention pruning.
//!
//! # Quickstart
//!
//! ```rust
//! use chronosdb_core::{DType, SeriesConfig, SeriesStore, TensorClass, TensorInput};
//!
//! # fn main() -> chronosdb_core::Result<()> {
//! let dir = std::env::temp_dir().join(format!(
//!     "chronosdb_core_doctest_{}",
//!     std::process::id()
//! ));
//! let _ = std::fs::remove_dir_all(&dir);
//!
//! let store = SeriesStore::create(&dir, SeriesConfig::default())?;
//! let raw: Vec<u8> = [1.0_f32, -2.0, 3.5, 0.25]
//!     .into_iter()
//!     .flat_map(f32::to_le_bytes)
//!     .collect();
//!
//! let tensors = vec![TensorInput {
//!     name: "layer1.weight".to_string(),
//!     tensor_class: TensorClass::Master,
//!     dtype: DType::F32,
//!     shape: vec![2, 2],
//!     data: raw.clone(),
//! }];
//!
//! store.ingest_step(1, &tensors, &[])?;
//! store.flush()?;
//!
//! let restored = store.read_step(1)?;
//! assert_eq!(restored.tensors[0].data, raw);
//!
//! std::fs::remove_dir_all(&dir)?;
//! # Ok(())
//! # }
//! ```

pub mod block;
pub mod derived;
pub mod error;
pub mod huffman;
pub mod manifest;
pub mod math;
pub mod planes;
pub mod segment;
pub mod series;
pub mod summary;
pub mod sysmem;
pub mod types;
pub mod view;
pub mod wal;
pub mod wire;

pub use block::{
    decode_block, default_transform_mode, encode_block, encode_block_streaming_keyframe,
    sample_prefers_delta, sample_prefers_disk_keyframe, EncodeConfig, ParsedDiskBlock,
    PredictorPolicy,
};
pub use error::{ChronosError, Result};
pub use manifest::{
    SegmentMeta, SeriesManifest, TensorSchema, DEFAULT_DELTA_BATCH_STEPS,
    DEFAULT_EXACT_ZSTD_LEVEL, DEFAULT_SEGMENT_STEPS, MANIFEST_HEADER_LEN_V2,
    MANIFEST_HEADER_LEN_V3, MANIFEST_VIEW_FLAG_ENABLED, SEGMENT_META_LEN_V2, SEGMENT_META_LEN_V3,
};
pub use segment::{
    segment_filename, SegBlockEntry, SegSmallEntry, SegSummaryEntry, SegViewEntry, SegmentFooter,
    SegmentIndexTable, SegmentReader, SegmentWriter, StreamingSegmentWriter,
    DEFAULT_SEG_INDEX_ZSTD_LEVEL, MAX_SEG_INDEX_COMP_BYTES, MAX_SEG_INDEX_RAW_BYTES,
    MAX_SMALL_NAME_BYTES, SEC_OPTIMIZER, SEC_SMALL, SEC_SUMMARY, SEC_VIEW, SEC_WEIGHTS,
    SEG_BLOCK_ENTRY_LEN, SEG_FOOTER_LEN_V2, SEG_SUMMARY_ENTRY_LEN, SEG_VIEW_ENTRY_LEN,
};
pub use series::{
    AverageReport, BatchPolicySnapshot, BatchTensorProvider, CacheBudget, ConfigWarning,
    ConfigWarningKind, FileRangeSpec, MultiFileRangeSpec, OfflineStepInput, OfflineTensorEntry,
    OfflineTensorSource, OptimizeConfig, OptimizePreset, OptimizeReport, PruneReport,
    RecoveryReport, SeriesConfig, SeriesStore, SharedTensorInput, StepData, StorageBreakdown,
    StoreMetrics, TensorBatchMeta, TensorBytes, TensorInput, VerifyReport, ViewOutput,
    WarningSeverity,
    DEFAULT_ASYNC_STAGING_MIN_AVAIL_BYTES, DEFAULT_ASYNC_STAGING_MIN_AVAIL_PCT,
    DEFAULT_ASYNC_STAGING_POOL_BYTES, DEFAULT_ASYNC_STAGING_PRESSURE_RELIEF,
    DEFAULT_DIRECT_SEGMENT_THRESHOLD_BYTES, DEFAULT_MAX_EXACT_PREV_CACHE_BYTES,
    DEFAULT_MAX_KEYFRAME_SPAN, DEFAULT_MAX_VIEW_CACHE_BYTES, DEFAULT_MIN_DELTA_SAVINGS_PCT,
    DEFAULT_OPTIMIZE_MAX_DEPTH, DEFAULT_OPTIMIZE_MAX_EPOCH_STEPS, DEFAULT_OPTIMIZE_MAX_OPEN_FDS,
    DEFAULT_OPTIMIZE_MAX_READ_AMP, DEFAULT_OPTIMIZE_STRIPE_BYTES,
    DEFAULT_OPTIMIZE_STRIPE_THRESHOLD_BYTES, DEFAULT_SEGMENT_MAX_BYTES,
};
pub use sysmem::{
    auto_exact_cache_budget, available_host_ram_bytes, available_ram_per_rank_bytes,
    local_world_size, total_host_ram_bytes, total_ram_per_rank_bytes,
};
pub use summary::{
    is_summary_eligible_dtype, MStats, SummaryAccumulator, TensorSummary, VStats,
    SUMMARY_FLAGS_KNOWN_MASK, SUMMARY_FLAG_HAS_M, SUMMARY_FLAG_HAS_NEG_V,
    SUMMARY_FLAG_HAS_UPD_REF, SUMMARY_FLAG_HAS_V, SUMMARY_RECORD_LEN_V2, V_HIST_BUCKETS,
    V_HIST_EXP_OFFSET,
};
pub use types::{
    Codec, DType, DerivedRule, PlaneCodec, PredMode, SegmentTierState, TensorClass, TransformMode,
    ViewBlockMode, ViewResidualCodec, BATCH_ID_UNPARTITIONED, DEFAULT_CHUNK_ELEMS,
    DEFAULT_MAX_CHAIN_DEPTH, MAGIC_BLOCK, MAGIC_COMMIT, MAGIC_MANIFEST, MAGIC_SEGMENT, MAGIC_SMALL,
    MAGIC_SUMMARY, MAGIC_VIEW, MAX_CHAIN_DEPTH,
};
pub use view::{
    compute_q, decode_view_unit, encode_view_unit, reconstruct, ViewBlockEntry, ViewConfig,
    ViewHeader, DEFAULT_TAU_BF16, DEFAULT_TAU_F16, DEFAULT_TAU_F32, DEFAULT_VIEW_BLOCK_ELEMS,
    DEFAULT_VIEW_KEYFRAME, DEFAULT_VIEW_ZSTD_LEVEL, MAX_VIEW_BLOCKS, MAX_VIEW_BLOCK_RAW_BYTES,
    VIEW_BLOCK_ENTRY_LEN, VIEW_CONFIG_BODY_LEN_V2, VIEW_DTYPE_MASK_ALL, VIEW_DTYPE_MASK_BF16,
    VIEW_DTYPE_MASK_F16, VIEW_DTYPE_MASK_F32, VIEW_FLAG_IS_KEYFRAME, VIEW_HEADER_LEN_V2,
    VIEW_MAX_K_ABS,
};
pub use wal::{
    scan_wal, WalCommitBatchMeta, WalCommitRecord, WalCommittedStep, WalRecordEntry, WalRecordKind,
    COMMIT_HEADER_LEN_V2, COMMIT_HEADER_LEN_V3, MAX_COMMIT_PAYLOAD_BYTES, WAL_FILENAME,
    WAL_RECORD_ENTRY_LEN,
};
pub use wire::{
    BlockHeader, ByteCursor, PlaneDesc, SmallRecord, WIRE_VERSION_V1, WIRE_VERSION_V2,
    WIRE_VERSION_V3,
};
