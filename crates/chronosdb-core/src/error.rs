//! Typed error definitions for `chronosdb-core`.

use thiserror::Error;

/// Unified error type returned by all `chronosdb-core` operations without panicking.
#[derive(Debug, Error)]
pub enum ChronosError {
    /// Header or container magic bytes did not match expected constant.
    #[error("invalid magic bytes")]
    InvalidMagic,

    /// Binary format version is unsupported by this reader.
    #[error("unsupported format version: {0}")]
    UnsupportedVersion(u16),

    /// Enum discriminant byte was not recognized.
    #[error("invalid enum value {value} for {field}")]
    InvalidEnum { field: &'static str, value: u8 },

    /// Input buffer ended before the expected structure was complete.
    #[error("truncated input buffer")]
    TruncatedInput,

    /// Structural or bounds inconsistency detected inside a block or record.
    #[error("corrupt block: {0}")]
    CorruptBlock(String),

    /// CRC32C validation failed.
    #[error("CRC32C mismatch in {context}: expected 0x{expected:08x}, actual 0x{actual:08x}")]
    CrcMismatch {
        context: &'static str,
        expected: u32,
        actual: u32,
    },

    /// `xxh3_64` payload value hash did not match reconstructed bytes.
    #[error("value hash mismatch: expected 0x{expected:016x}, actual 0x{actual:016x}")]
    HashMismatch { expected: u64, actual: u64 },

    /// Compression/decompression codec failure.
    #[error("codec error: {0}")]
    CodecError(String),

    /// Operation is invalid for the current series state.
    #[error("invalid series state: {0}")]
    InvalidState(String),

    /// Tensor schema mismatch during append or transition.
    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),

    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `chronosdb-core`.
pub type Result<T> = std::result::Result<T, ChronosError>;
