//! Wire format magic constants and core enumerations.

use crate::error::{ChronosError, Result};

/// Magic bytes for `manifest.bin`.
pub const MAGIC_MANIFEST: [u8; 4] = *b"CKMF";
/// Magic bytes for tensor data blocks.
pub const MAGIC_BLOCK: [u8; 4] = *b"CKBK";
/// Magic bytes for `SmallRecord` payloads.
pub const MAGIC_SMALL: [u8; 4] = *b"CKSM";
/// Magic bytes for v2 `TensorSummary` records (`CKSU`).
pub const MAGIC_SUMMARY: [u8; 4] = *b"CKSU";
/// Magic bytes for v2 controlled-lossy `ViewUnit` records (`CKVW`).
pub const MAGIC_VIEW: [u8; 4] = *b"CKVW";
/// Magic bytes for v2 `wal.log` step commit records (`CKCM`).
pub const MAGIC_COMMIT: [u8; 4] = *b"CKCM";
/// Magic bytes for v2 unified segment EOF footers (`CKSG`).
pub const MAGIC_SEGMENT: [u8; 4] = *b"CKSG";

/// Default nominal element count per chunk inside standard blocks.
pub const DEFAULT_CHUNK_ELEMS: u32 = 65_536;
/// Default maximum reference chain depth for new v2 stores (`US-07`).
pub const DEFAULT_MAX_CHAIN_DEPTH: u8 = 8;
/// Maximum allowed wire reference chain depth (`spec.md` §2.4).
pub const MAX_CHAIN_DEPTH: u8 = 16;
/// Sentinel `batch_id` marking unpartitioned post-training optimized segments (`optimize_chains`).
pub const BATCH_ID_UNPARTITIONED: u64 = u64::MAX;

/// Storage tier of a flushed unified segment (`CKMF` v3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum SegmentTierState {
    /// Complete checkpoint segment (`SUMMARY` + `WEIGHTS` + `OPTIMIZER` + optional `VIEW`/`SMALL`).
    #[default]
    Full = 0,
    /// Compacted analytics-only segment (`SUMMARY` + optional `VIEW`; heavy blocks removed).
    AnalyticsOnly = 1,
}

impl TryFrom<u8> for SegmentTierState {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Full),
            1 => Ok(Self::AnalyticsOnly),
            _ => Err(ChronosError::InvalidEnum {
                field: "SegmentTierState",
                value,
            }),
        }
    }
}

/// Semantic tensor role within a training checkpoint.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorClass {
    Master = 0,
    Derived = 1,
    M = 2,
    V = 3,
    Buffer = 4,
}

impl TryFrom<u8> for TensorClass {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Master),
            1 => Ok(Self::Derived),
            2 => Ok(Self::M),
            3 => Ok(Self::V),
            4 => Ok(Self::Buffer),
            _ => Err(ChronosError::InvalidEnum {
                field: "TensorClass",
                value,
            }),
        }
    }
}

/// Element data type stored in a tensor block.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    F64 = 3,
    I8 = 4,
    U8 = 5,
    I16 = 6,
    U16 = 7,
    I32 = 8,
    U32 = 9,
    I64 = 10,
    U64 = 11,
    Bool = 12,
}

impl DType {
    /// Returns the exact storage width in bytes for a single element of this dtype.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::BF16 | Self::F16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Returns `true` if this dtype represents IEEE-754 / bfloat16 floating point data.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16 | Self::F64)
    }
}

impl TryFrom<u8> for DType {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::BF16),
            2 => Ok(Self::F16),
            3 => Ok(Self::F64),
            4 => Ok(Self::I8),
            5 => Ok(Self::U8),
            6 => Ok(Self::I16),
            7 => Ok(Self::U16),
            8 => Ok(Self::I32),
            9 => Ok(Self::U32),
            10 => Ok(Self::I64),
            11 => Ok(Self::U64),
            12 => Ok(Self::Bool),
            _ => Err(ChronosError::InvalidEnum {
                field: "DType",
                value,
            }),
        }
    }
}

/// Temporal prediction mode used by a block.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PredMode {
    None = 0,
    SubPrev = 1,
    SubKeyframe = 2,
}

impl TryFrom<u8> for PredMode {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::SubPrev),
            2 => Ok(Self::SubKeyframe),
            _ => Err(ChronosError::InvalidEnum {
                field: "PredMode",
                value,
            }),
        }
    }
}

/// Byte-plane layout transform applied per chunk.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TransformMode {
    Identity = 0,
    BytePlanes = 1,
    Rotl1BytePlanes = 2,
    DerivedExceptions = 3,
}

impl TransformMode {
    /// Returns the number of byte planes emitted per chunk for a given dtype.
    #[must_use]
    pub const fn plane_count(self, dtype: DType) -> usize {
        match self {
            Self::Identity => 1,
            Self::BytePlanes | Self::Rotl1BytePlanes => dtype.byte_size(),
            Self::DerivedExceptions => 0,
        }
    }
}

impl TryFrom<u8> for TransformMode {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Identity),
            1 => Ok(Self::BytePlanes),
            2 => Ok(Self::Rotl1BytePlanes),
            3 => Ok(Self::DerivedExceptions),
            _ => Err(ChronosError::InvalidEnum {
                field: "TransformMode",
                value,
            }),
        }
    }
}

/// Derivation rule for `TensorClass::Derived` blocks.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DerivedRule {
    None = 0,
    RneBf16 = 1,
    RneFp16 = 2,
}

impl TryFrom<u8> for DerivedRule {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::RneBf16),
            2 => Ok(Self::RneFp16),
            _ => Err(ChronosError::InvalidEnum {
                field: "DerivedRule",
                value,
            }),
        }
    }
}

/// Compression codec used on plane buffers or small records.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Codec {
    None = 0,
    Zstd = 1,
}

impl TryFrom<u8> for Codec {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Zstd),
            _ => Err(ChronosError::InvalidEnum {
                field: "Codec",
                value,
            }),
        }
    }
}

/// Per-plane compression codec packed in the top 3 bits of each 4-byte `CKBK` v3 `PlaneDesc`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PlaneCodec {
    /// Raw uncompressed plane bytes (zero-copy on decode).
    Raw = 0,
    /// Zstandard compressed plane bytes.
    Zstd = 1,
    /// Constant-byte plane (`compressed_len == 0` => all `0x00`; `compressed_len == 1` => `[byte]`).
    ConstByte = 2,
    /// Escape-0 run-length encoding for sparse planes (`98% <= zeros < 100%`).
    RleZero = 3,
    /// Canonical 4-stream SIMD/BMI2 `Huff0` entropy coding for skewed exponent/mantissa planes (`arXiv:2411.05239`).
    Huffman = 4,
}

impl TryFrom<u8> for PlaneCodec {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Zstd),
            2 => Ok(Self::ConstByte),
            3 => Ok(Self::RleZero),
            4 => Ok(Self::Huffman),
            _ => Err(ChronosError::InvalidEnum {
                field: "PlaneCodec",
                value,
            }),
        }
    }
}

/// Block encoding mode inside a v2 `ViewUnit` (`CKVW`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ViewBlockMode {
    Intra = 0,
    Delta = 1,
    Raw = 2,
}

impl TryFrom<u8> for ViewBlockMode {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Intra),
            1 => Ok(Self::Delta),
            2 => Ok(Self::Raw),
            _ => Err(ChronosError::InvalidEnum {
                field: "ViewBlockMode",
                value,
            }),
        }
    }
}

/// Residual entropy coding strategy inside a v2 `ViewUnit` (`CKVW`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ViewResidualCodec {
    ZstdBytePlanes = 0,
}

impl TryFrom<u8> for ViewResidualCodec {
    type Error = ChronosError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::ZstdBytePlanes),
            _ => Err(ChronosError::InvalidEnum {
                field: "ViewResidualCodec",
                value,
            }),
        }
    }
}
