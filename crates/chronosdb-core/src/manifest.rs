//! Atomic `manifest.bin` (`CKMF` v2) persistence, dynamic schema registry, and `.prev` fallback (`US-01`).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crc32c::crc32c;

use crate::error::{ChronosError, Result};
use crate::types::{DType, TensorClass, DEFAULT_CHUNK_ELEMS, MAGIC_MANIFEST, MAX_CHAIN_DEPTH};
use crate::view::ViewConfig;
use crate::wire::{ByteCursor, WIRE_VERSION_V2};

/// Fixed v2 header byte length for `manifest.bin` (`CKMF`).
pub const MANIFEST_HEADER_LEN_V2: u32 = 44;
/// Fixed v2 serialized byte length for each `SegmentMeta` entry in `manifest.bin`.
pub const SEGMENT_META_LEN_V2: usize = 44;
/// Default number of steps per unified segment.
pub const DEFAULT_SEGMENT_STEPS: u32 = 16;
/// Default zstd compression level for exact `CKBK` blocks.
pub const DEFAULT_EXACT_ZSTD_LEVEL: u8 = 3;
/// `manifest.view_flags` bit indicating `ViewUnit` emission is enabled.
pub const MANIFEST_VIEW_FLAG_ENABLED: u8 = 1 << 0;

/// Registered tensor metadata entry in `manifest.bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSchema {
    pub tensor_id: u32,
    pub tensor_class: TensorClass,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub name: String,
}

impl TensorSchema {
    /// Returns the total number of elements (`prod(shape)`), using checked multiplication.
    pub fn n_elems(&self) -> Result<u64> {
        let mut total: u64 = 1;
        for &dim in &self.shape {
            total = total.checked_mul(dim).ok_or_else(|| {
                ChronosError::CorruptBlock(format!("tensor '{}' shape product overflow", self.name))
            })?;
        }
        Ok(total)
    }

    /// Returns the exact expected raw byte length for this tensor.
    pub fn byte_len(&self) -> Result<usize> {
        let n = usize::try_from(self.n_elems()?).map_err(|_| {
            ChronosError::CorruptBlock(format!(
                "tensor '{}' element count overflows usize",
                self.name
            ))
        })?;
        n.checked_mul(self.dtype.byte_size()).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("tensor '{}' byte length overflow", self.name))
        })
    }
}

/// Flushed segment metadata stored in `manifest.bin` v2 (`US-01`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentMeta {
    pub segment_id: u32,
    pub first_step: u64,
    pub last_step: u64,
    pub step_count: u32,
    pub n_records: u64,
    pub file_len: u64,
}

/// Authoritative v2 series manifest (`manifest.bin` / `CKMF`).
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesManifest {
    pub version: u16,
    pub series_epoch: u64,
    pub segment_steps: u32,
    pub max_chain_depth: u8,
    pub exact_zstd_level: u8,
    pub view_config: ViewConfig,
    pub tensors: Vec<TensorSchema>,
    pub segments: Vec<SegmentMeta>,
}

impl SeriesManifest {
    /// Creates a new empty v2 series manifest.
    pub fn new(
        segment_steps: u32,
        max_chain_depth: u8,
        exact_zstd_level: u8,
        view_config: ViewConfig,
    ) -> Result<Self> {
        if segment_steps == 0 {
            return Err(ChronosError::InvalidState(
                "segment_steps must be > 0".to_string(),
            ));
        }
        if max_chain_depth == 0 || max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "max_chain_depth must be in 1..={MAX_CHAIN_DEPTH}, got {max_chain_depth}"
            )));
        }
        view_config.validate()?;
        Ok(Self {
            version: WIRE_VERSION_V2,
            series_epoch: 0,
            segment_steps,
            max_chain_depth,
            exact_zstd_level,
            view_config,
            tensors: Vec::new(),
            segments: Vec::new(),
        })
    }

    /// Resolves an existing canonical `(name, tensor_class, dtype, shape)` or assigns a new monotonic `tensor_id`.
    ///
    /// Returns `(tensor_id, newly_registered)`.
    pub fn register_or_resolve_tensor(
        &mut self,
        name: &str,
        tensor_class: TensorClass,
        dtype: DType,
        shape: &[u64],
    ) -> Result<(u32, bool)> {
        if let Some(existing) = self.tensors.iter().find(|t| {
            t.name == name
                && t.tensor_class == tensor_class
                && t.dtype == dtype
                && t.shape.as_slice() == shape
        }) {
            return Ok((existing.tensor_id, false));
        }

        let next_id = match self.tensors.iter().map(|t| t.tensor_id).max() {
            None => 0,
            Some(m) => m.checked_add(1).ok_or_else(|| {
                ChronosError::InvalidState("tensor_id space exhausted (u32::MAX)".to_string())
            })?,
        };
        let schema = TensorSchema {
            tensor_id: next_id,
            tensor_class,
            dtype,
            shape: shape.to_vec(),
            name: name.to_string(),
        };
        let _ = schema.byte_len()?;
        self.tensors.push(schema);
        Ok((next_id, true))
    }

    /// Returns the most recently registered `TensorSchema` for `(name, tensor_class)`.
    #[must_use]
    pub fn active_tensor(&self, name: &str, tensor_class: TensorClass) -> Option<&TensorSchema> {
        self.tensors
            .iter()
            .rfind(|t| t.name == name && t.tensor_class == tensor_class)
    }

    /// Finds a `TensorSchema` by `tensor_id`.
    #[must_use]
    pub fn tensor_by_id(&self, tensor_id: u32) -> Option<&TensorSchema> {
        self.tensors.iter().find(|t| t.tensor_id == tensor_id)
    }

    /// Finds a `SegmentMeta` entry by `segment_id`.
    #[must_use]
    pub fn find_segment(&self, segment_id: u32) -> Option<&SegmentMeta> {
        self.segments.iter().find(|s| s.segment_id == segment_id)
    }

    /// Returns the next monotonic `segment_id` (`0` if no segments have been flushed).
    #[must_use]
    pub fn next_segment_id(&self) -> u32 {
        self.segments
            .iter()
            .map(|s| s.segment_id)
            .max()
            .map_or(0, |m| m.saturating_add(1))
    }

    /// Encodes this v2 manifest into little-endian `CKMF` bytes (`US-01`).
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.view_config.validate()?;
        let n_tensors = u32::try_from(self.tensors.len())
            .map_err(|_| ChronosError::CorruptBlock("n_tensors overflows u32".to_string()))?;
        let n_segments = u32::try_from(self.segments.len())
            .map_err(|_| ChronosError::CorruptBlock("n_segments overflows u32".to_string()))?;

        let mut body = Vec::new();
        body.extend_from_slice(&self.view_config.encode_body());

        for t in &self.tensors {
            let ndim = u16::try_from(t.shape.len())
                .map_err(|_| ChronosError::CorruptBlock("tensor ndim overflows u16".to_string()))?;
            let name_bytes = t.name.as_bytes();
            let name_len = u32::try_from(name_bytes.len())
                .map_err(|_| ChronosError::CorruptBlock("tensor name_len overflows u32".to_string()))?;

            body.extend_from_slice(&t.tensor_id.to_le_bytes());
            body.push(t.tensor_class as u8);
            body.push(t.dtype as u8);
            body.extend_from_slice(&ndim.to_le_bytes());
            for &dim in &t.shape {
                body.extend_from_slice(&dim.to_le_bytes());
            }
            body.extend_from_slice(&name_len.to_le_bytes());
            body.extend_from_slice(name_bytes);
        }

        for s in &self.segments {
            body.extend_from_slice(&s.segment_id.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes()); // reserved
            body.extend_from_slice(&s.first_step.to_le_bytes());
            body.extend_from_slice(&s.last_step.to_le_bytes());
            body.extend_from_slice(&s.step_count.to_le_bytes());
            body.extend_from_slice(&s.n_records.to_le_bytes());
            body.extend_from_slice(&s.file_len.to_le_bytes());
        }

        let body_crc = crc32c(&body);
        let view_flags = u8::from(self.view_config.enabled);

        let mut out = Vec::with_capacity(MANIFEST_HEADER_LEN_V2 as usize + body.len());
        out.extend_from_slice(&MAGIC_MANIFEST);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&MANIFEST_HEADER_LEN_V2.to_le_bytes());
        out.extend_from_slice(&self.series_epoch.to_le_bytes());
        out.extend_from_slice(&self.segment_steps.to_le_bytes());
        out.push(self.max_chain_depth);
        out.push(self.exact_zstd_level);
        out.push(view_flags);
        out.push(self.view_config.zstd_level);
        out.extend_from_slice(&n_tensors.to_le_bytes());
        out.extend_from_slice(&n_segments.to_le_bytes());
        out.extend_from_slice(&body_crc.to_le_bytes());
        let header_crc = crc32c(&out);
        out.extend_from_slice(&header_crc.to_le_bytes());
        debug_assert_eq!(out.len(), MANIFEST_HEADER_LEN_V2 as usize);

        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decodes and validates a v2 `CKMF` manifest buffer (`US-01`).
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_MANIFEST {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < MANIFEST_HEADER_LEN_V2 as usize {
            return Err(ChronosError::TruncatedInput);
        }

        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V2 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < MANIFEST_HEADER_LEN_V2 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest header_len {header_len_u32} < {MANIFEST_HEADER_LEN_V2}"
            )));
        }
        let header_len = usize::try_from(header_len_u32).map_err(|_| {
            ChronosError::CorruptBlock("manifest header_len overflows usize".to_string())
        })?;
        if buf.len() < header_len {
            return Err(ChronosError::TruncatedInput);
        }

        let crc_off = header_len - 4;
        let expected_hcrc = ByteCursor::new(&buf[crc_off..header_len]).read_u32()?;
        let header_prefix = buf.get(..crc_off).ok_or(ChronosError::TruncatedInput)?;
        let actual_hcrc = crc32c(header_prefix);
        if expected_hcrc != actual_hcrc {
            return Err(ChronosError::CrcMismatch {
                context: "manifest header",
                expected: expected_hcrc,
                actual: actual_hcrc,
            });
        }
        if flags != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest non-zero reserved flags: 0x{flags:04x}"
            )));
        }

        let series_epoch = cur.read_u64()?;
        let segment_steps = cur.read_u32()?;
        if segment_steps == 0 {
            return Err(ChronosError::CorruptBlock(
                "manifest segment_steps cannot be 0".to_string(),
            ));
        }
        let max_chain_depth = cur.read_u8()?;
        if max_chain_depth == 0 || max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest max_chain_depth {max_chain_depth} outside 1..={MAX_CHAIN_DEPTH}"
            )));
        }
        let exact_zstd_level = cur.read_u8()?;
        let view_flags = cur.read_u8()?;
        if (view_flags & !MANIFEST_VIEW_FLAG_ENABLED) != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest non-zero reserved view_flags: 0x{view_flags:02x}"
            )));
        }
        let view_enabled = (view_flags & MANIFEST_VIEW_FLAG_ENABLED) != 0;
        let view_zstd_level = cur.read_u8()?;
        let n_tensors = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_tensors overflows usize".to_string()))?;
        let n_segments = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_segments overflows usize".to_string()))?;
        let expected_bcrc = cur.read_u32()?;
        debug_assert_eq!(cur.pos(), MANIFEST_HEADER_LEN_V2 as usize - 4);

        let body = buf.get(header_len..).ok_or(ChronosError::TruncatedInput)?;
        let actual_bcrc = crc32c(body);
        if expected_bcrc != actual_bcrc {
            return Err(ChronosError::CrcMismatch {
                context: "manifest body",
                expected: expected_bcrc,
                actual: actual_bcrc,
            });
        }

        let mut body_cur = ByteCursor::new(body);
        let view_config = ViewConfig::decode_body(&mut body_cur, view_enabled, view_zstd_level)?;

        let mut tensors = Vec::with_capacity(n_tensors.min(4096));
        let mut seen_ids = HashSet::new();
        let mut seen_keys = HashSet::new();

        for _ in 0..n_tensors {
            let tensor_id = body_cur.read_u32()?;
            let tensor_class = TensorClass::try_from(body_cur.read_u8()?)?;
            let dtype = DType::try_from(body_cur.read_u8()?)?;
            let ndim = usize::from(body_cur.read_u16()?);

            let mut shape = Vec::with_capacity(ndim.min(64));
            for _ in 0..ndim {
                shape.push(body_cur.read_u64()?);
            }

            let name_len = usize::try_from(body_cur.read_u32()?)
                .map_err(|_| ChronosError::CorruptBlock("name_len overflows usize".to_string()))?;
            let name_bytes = body_cur.read_slice(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| ChronosError::CorruptBlock(format!("invalid UTF-8 tensor name: {e}")))?
                .to_string();

            if !seen_ids.insert(tensor_id) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate tensor_id {tensor_id} in manifest"
                )));
            }
            if !seen_keys.insert((name.clone(), tensor_class, dtype, shape.clone())) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate canonical tensor ({name}, {tensor_class:?}, {dtype:?}, {shape:?}) in manifest"
                )));
            }
            let schema = TensorSchema {
                tensor_id,
                tensor_class,
                dtype,
                shape,
                name,
            };
            let _ = schema.byte_len()?;
            tensors.push(schema);
        }

        let mut segments = Vec::with_capacity(n_segments.min(4096));
        let mut seen_segments = HashSet::new();
        for _ in 0..n_segments {
            let segment_id = body_cur.read_u32()?;
            let reserved = body_cur.read_u32()?;
            if reserved != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest SegmentMeta non-zero reserved field: 0x{reserved:08x}"
                )));
            }
            let first_step = body_cur.read_u64()?;
            let last_step = body_cur.read_u64()?;
            let step_count = body_cur.read_u32()?;
            let n_records = body_cur.read_u64()?;
            let file_len = body_cur.read_u64()?;
            if !seen_segments.insert(segment_id) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate segment_id {segment_id} in manifest"
                )));
            }
            segments.push(SegmentMeta {
                segment_id,
                first_step,
                last_step,
                step_count,
                n_records,
                file_len,
            });
        }

        body_cur.ensure_eof("manifest")?;

        Ok(Self {
            version,
            series_epoch,
            segment_steps,
            max_chain_depth,
            exact_zstd_level,
            view_config,
            tensors,
            segments,
        })
    }

    /// Returns path to `manifest.bin` inside `dir`.
    #[must_use]
    pub fn manifest_path(dir: &Path) -> PathBuf {
        dir.join("manifest.bin")
    }

    /// Returns path to `manifest.bin.prev` inside `dir`.
    #[must_use]
    pub fn prev_path(dir: &Path) -> PathBuf {
        dir.join("manifest.bin.prev")
    }

    /// Atomically persists `manifest.bin` (`tmp -> fsync -> .prev backup -> rename -> dir sync`, `US-01`).
    pub fn save_atomic(&mut self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let prev_epoch = self.series_epoch;
        self.series_epoch = self.series_epoch.saturating_add(1);
        let encoded = match self.encode() {
            Ok(bytes) => bytes,
            Err(e) => {
                self.series_epoch = prev_epoch;
                return Err(e);
            }
        };

        let main_path = Self::manifest_path(dir);
        let tmp_path = dir.join("manifest.bin.tmp");
        let write_res: Result<()> = (|| {
            {
                let mut f = File::create(&tmp_path)?;
                f.write_all(&encoded)?;
                f.flush()?;
                f.sync_all()?;
            }

            if main_path.exists() {
                if let Ok(existing_bytes) = fs::read(&main_path) {
                    if Self::decode(&existing_bytes).is_ok() {
                        let prev_tmp = dir.join("manifest.bin.prev.tmp");
                        {
                            let mut pf = File::create(&prev_tmp)?;
                            pf.write_all(&existing_bytes)?;
                            pf.flush()?;
                            pf.sync_all()?;
                        }
                        fs::rename(&prev_tmp, Self::prev_path(dir))?;
                    }
                }
            }

            fs::rename(&tmp_path, &main_path)?;
            if let Ok(dir_file) = File::open(dir) {
                let _ = dir_file.sync_all();
            }
            Ok(())
        })();

        if write_res.is_err() {
            self.series_epoch = prev_epoch;
        }
        write_res
    }

    /// Strictly loads and validates `manifest.bin` without `.prev` fallback (`US-06`).
    pub fn load_strict(dir: &Path) -> Result<Self> {
        let bytes = fs::read(Self::manifest_path(dir))?;
        Self::decode(&bytes)
    }

    /// Loads `manifest.bin`, falling back to `manifest.bin.prev` only if `manifest.bin` fails validation (`US-06`).
    pub fn load_with_prev_fallback(dir: &Path) -> Result<(Self, bool)> {
        match Self::load_strict(dir) {
            Ok(m) => Ok((m, false)),
            Err(primary_err) => {
                let prev = Self::prev_path(dir);
                if prev.exists() {
                    if let Ok(prev_bytes) = fs::read(prev) {
                        if let Ok(m) = Self::decode(&prev_bytes) {
                            return Ok((m, true));
                        }
                    }
                }
                Err(primary_err)
            }
        }
    }
}

/// Helper returning default chunk element count used across the workspace.
#[must_use]
pub const fn default_chunk_elems() -> u32 {
    DEFAULT_CHUNK_ELEMS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::VIEW_DTYPE_MASK_F32;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "chronosdb_manifest_v2_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn manifest_v2_roundtrip_and_dynamic_schema_evolution() {
        let mut m = SeriesManifest::new(16, 16, 3, ViewConfig::default()).unwrap();
        let (id0, new0) = m
            .register_or_resolve_tensor("w0", TensorClass::Master, DType::F32, &[64, 64])
            .unwrap();
        assert_eq!(id0, 0);
        assert!(new0);

        let (id0_again, new0_again) = m
            .register_or_resolve_tensor("w0", TensorClass::Master, DType::F32, &[64, 64])
            .unwrap();
        assert_eq!(id0_again, 0);
        assert!(!new0_again);

        let (id1, new1) = m
            .register_or_resolve_tensor("w0", TensorClass::M, DType::F32, &[64, 64])
            .unwrap();
        assert_eq!(id1, 1);
        assert!(new1);

        let (id2, new2) = m
            .register_or_resolve_tensor("w0", TensorClass::Master, DType::F32, &[128, 64])
            .unwrap();
        assert_eq!(id2, 2);
        assert!(new2);
        assert_eq!(m.active_tensor("w0", TensorClass::Master).unwrap().tensor_id, 2);
        assert_eq!(m.tensor_by_id(0).unwrap().shape, vec![64, 64]);

        let (id3, new3) = m
            .register_or_resolve_tensor("w0", TensorClass::Master, DType::BF16, &[128, 64])
            .unwrap();
        assert_eq!(id3, 3);
        assert!(new3);

        m.segments.push(SegmentMeta {
            segment_id: 0,
            first_step: 0,
            last_step: 15,
            step_count: 16,
            n_records: 64,
            file_len: 1_048_576,
        });

        let encoded = m.encode().unwrap();
        let decoded = SeriesManifest::decode(&encoded).unwrap();
        assert_eq!(decoded, m);
    }

    #[test]
    fn manifest_v2_roundtrip_all_nonzero_fields_and_negative_checks() {
        let vc = ViewConfig {
            enabled: true,
            block_elems: 16_384,
            view_keyframe: 8,
            zstd_level: 2,
            tau_f32: 2e-3,
            tau_bf16: 6e-3,
            tau_f16: 1.5e-3,
            dtype_mask: VIEW_DTYPE_MASK_F32,
        };
        let m = SeriesManifest {
            version: WIRE_VERSION_V2,
            series_epoch: 0x0102_0304_0506_0708,
            segment_steps: 32,
            max_chain_depth: 12,
            exact_zstd_level: 5,
            view_config: vc,
            tensors: vec![
                TensorSchema {
                    tensor_id: 7,
                    tensor_class: TensorClass::Derived,
                    dtype: DType::BF16,
                    shape: vec![16, 64, 8],
                    name: "model.layer.0.weight".to_string(),
                },
                TensorSchema {
                    tensor_id: 11,
                    tensor_class: TensorClass::V,
                    dtype: DType::F32,
                    shape: vec![32, 32],
                    name: "model.layer.0.exp_avg_sq".to_string(),
                },
            ],
            segments: vec![
                SegmentMeta {
                    segment_id: 3,
                    first_step: 96,
                    last_step: 127,
                    step_count: 32,
                    n_records: 512,
                    file_len: 1_048_576,
                },
                SegmentMeta {
                    segment_id: 5,
                    first_step: 160,
                    last_step: 175,
                    step_count: 16,
                    n_records: 256,
                    file_len: 524_288,
                },
            ],
        };

        let encoded = m.encode().unwrap();
        let decoded = SeriesManifest::decode(&encoded).unwrap();
        assert_eq!(decoded, m);

        let mut bad_ver = encoded.clone();
        bad_ver[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            SeriesManifest::decode(&bad_ver).unwrap_err(),
            ChronosError::UnsupportedVersion(1)
        ));

        let mut flipped = encoded;
        flipped[14] ^= 0x01;
        assert!(matches!(
            SeriesManifest::decode(&flipped).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));
    }

    #[test]
    fn atomic_save_orphan_tmp_and_prev_fallback() {
        let dir = temp_dir("atomic");
        let mut m = SeriesManifest::new(16, 16, 3, ViewConfig::default()).unwrap();
        m.register_or_resolve_tensor("t0", TensorClass::Master, DType::F32, &[8])
            .unwrap();
        m.save_atomic(&dir).unwrap();
        assert_eq!(m.series_epoch, 1);

        m.register_or_resolve_tensor("t1", TensorClass::V, DType::F32, &[8])
            .unwrap();
        m.save_atomic(&dir).unwrap();
        assert_eq!(m.series_epoch, 2);

        fs::write(dir.join("manifest.bin.tmp"), b"CORRUPT_PARTIAL").unwrap();
        let loaded = SeriesManifest::load_strict(&dir).unwrap();
        assert_eq!(loaded.series_epoch, 2);

        let mut bytes = fs::read(SeriesManifest::manifest_path(&dir)).unwrap();
        bytes[14] ^= 0x01;
        fs::write(SeriesManifest::manifest_path(&dir), &bytes).unwrap();

        assert!(matches!(
            SeriesManifest::load_strict(&dir).unwrap_err(),
            ChronosError::CrcMismatch { .. }
        ));
        let (fallback, used_prev) = SeriesManifest::load_with_prev_fallback(&dir).unwrap();
        assert!(used_prev);
        assert_eq!(fallback.series_epoch, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
