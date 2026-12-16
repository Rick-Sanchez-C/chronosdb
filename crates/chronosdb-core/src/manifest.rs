//! Atomic `manifest.bin` (`CKMF` v3) persistence, dynamic schema registry, batch state, and `.prev` fallback (`US-01`).

use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crc32c::crc32c;

use crate::error::{ChronosError, Result};
use crate::types::{
    DType, SegmentTierState, TensorClass, BATCH_ID_UNPARTITIONED, DEFAULT_CHUNK_ELEMS,
    MAGIC_MANIFEST, MAX_CHAIN_DEPTH,
};
use crate::view::ViewConfig;
use crate::wire::{ByteCursor, WIRE_VERSION_V3};

/// Fixed v3 header byte length for `manifest.bin` (`CKMF`).
pub const MANIFEST_HEADER_LEN_V3: u32 = 112;
/// Backwards-named alias kept for crate re-export ergonomics.
pub const MANIFEST_HEADER_LEN_V2: u32 = MANIFEST_HEADER_LEN_V3;
/// Fixed v3 serialized byte length for each `SegmentMeta` entry in `manifest.bin`.
pub const SEGMENT_META_LEN_V3: usize = 56;
/// Backwards-named alias kept for crate re-export ergonomics.
pub const SEGMENT_META_LEN_V2: usize = SEGMENT_META_LEN_V3;

/// Default number of steps per unified segment.
pub const DEFAULT_SEGMENT_STEPS: u32 = 16;
/// Default structural delta-batch step span (`B = 16`).
pub const DEFAULT_DELTA_BATCH_STEPS: u32 = 16;
/// Default zstd compression level for exact `CKBK` blocks.
pub const DEFAULT_EXACT_ZSTD_LEVEL: u8 = 3;
/// `manifest.view_flags` bit indicating `ViewUnit` emission is enabled.
pub const MANIFEST_VIEW_FLAG_ENABLED: u8 = 1 << 0;

/// `CKMF` v3 header flag bits.
pub const MANIFEST_FLAG_EARLY_BATCH_RESET: u16 = 1 << 0;
pub const MANIFEST_FLAG_FORCE_NEXT_BATCH_RESET: u16 = 1 << 1;
pub const MANIFEST_FLAG_EMA_NEEDS_RESEED: u16 = 1 << 2;
pub const MANIFEST_FLAG_HAS_EMA_UPD_RATIO: u16 = 1 << 3;
pub const MANIFEST_FLAG_AUTO_PRUNE_KEEP_VIEWS: u16 = 1 << 4;
const MANIFEST_FLAGS_KNOWN_MASK: u16 = MANIFEST_FLAG_EARLY_BATCH_RESET
    | MANIFEST_FLAG_FORCE_NEXT_BATCH_RESET
    | MANIFEST_FLAG_EMA_NEEDS_RESEED
    | MANIFEST_FLAG_HAS_EMA_UPD_RATIO
    | MANIFEST_FLAG_AUTO_PRUNE_KEEP_VIEWS;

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

/// Flushed segment metadata stored in `manifest.bin` v3 (`US-01`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentMeta {
    pub segment_id: u32,
    pub tier_state: SegmentTierState,
    pub batch_id: u64,
    pub first_step: u64,
    pub last_step: u64,
    pub step_count: u32,
    pub n_records: u64,
    pub file_len: u64,
}

impl SegmentMeta {
    /// Returns `true` when this segment belongs to an isolated online `delta_batch_steps` package.
    #[must_use]
    pub const fn is_partitioned(&self) -> bool {
        self.batch_id != BATCH_ID_UNPARTITIONED
    }
}

/// Authoritative v3 series manifest (`manifest.bin` / `CKMF`).
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesManifest {
    pub version: u16,
    pub series_epoch: u64,
    pub segment_steps: u32,
    pub delta_batch_steps: u32,
    pub early_batch_reset: bool,
    pub max_chain_depth: u8,
    pub m_max_chain_depth: u8,
    pub min_delta_savings_pct: u8,
    pub exact_zstd_level: u8,
    pub max_keyframe_span: u32,
    pub segment_max_bytes: u64,
    pub direct_segment_threshold_bytes: u64,
    pub auto_prune_keep_steps: Option<u32>,
    pub auto_prune_keep_views: bool,
    pub current_batch_id: u64,
    pub steps_in_batch: u32,
    pub batch_anchor_step_id: u64,
    pub force_next_batch_reset: bool,
    pub ema_needs_reseed: bool,
    pub ema_median_upd_ratio: Option<f64>,
    pub next_tensor_id: u32,
    pub view_config: ViewConfig,
    pub tensors: Vec<TensorSchema>,
    pub segments: Vec<SegmentMeta>,
    /// Sorted `step_id`s from auto-pruned batches that had zero `CKSU`/`CKVW` records.
    pub empty_analytics_steps: Vec<u64>,
}

impl SeriesManifest {
    /// Creates a new empty v3 series manifest with default batch/policy settings.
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
            version: WIRE_VERSION_V3,
            series_epoch: 0,
            segment_steps,
            delta_batch_steps: DEFAULT_DELTA_BATCH_STEPS,
            early_batch_reset: true,
            max_chain_depth,
            m_max_chain_depth: 0,
            min_delta_savings_pct: 10,
            exact_zstd_level,
            max_keyframe_span: 8,
            segment_max_bytes: 4 * 1024 * 1024 * 1024,
            direct_segment_threshold_bytes: 256 * 1024 * 1024,
            auto_prune_keep_steps: None,
            auto_prune_keep_views: false,
            current_batch_id: 0,
            steps_in_batch: 0,
            batch_anchor_step_id: u64::MAX,
            force_next_batch_reset: false,
            ema_needs_reseed: false,
            ema_median_upd_ratio: None,
            next_tensor_id: 0,
            view_config,
            tensors: Vec::new(),
            segments: Vec::new(),
            empty_analytics_steps: Vec::new(),
        })
    }

    /// Resolves an existing canonical `(name, tensor_class, dtype, shape)` or assigns a new monotonic `tensor_id`.
    ///
    /// Returns `(tensor_id, newly_registered)`. Never reuses garbage-collected `tensor_id`s.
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

        let min_next = match self.tensors.iter().map(|t| t.tensor_id).max() {
            None => 0,
            Some(m) => m.checked_add(1).ok_or_else(|| {
                ChronosError::InvalidState("tensor_id space exhausted (u32::MAX)".to_string())
            })?,
        };
        let assigned_id = self.next_tensor_id.max(min_next);
        let bumped = assigned_id.checked_add(1).ok_or_else(|| {
            ChronosError::InvalidState("tensor_id space exhausted (u32::MAX)".to_string())
        })?;

        let schema = TensorSchema {
            tensor_id: assigned_id,
            tensor_class,
            dtype,
            shape: shape.to_vec(),
            name: name.to_string(),
        };
        let _ = schema.byte_len()?;
        self.next_tensor_id = bumped;
        self.tensors.push(schema);
        Ok((assigned_id, true))
    }

    /// Garbage-collects unreferenced `TensorSchema` entries while keeping `next_tensor_id` strictly monotonic.
    /// Returns the number of removed schemas.
    pub fn gc_orphan_schemas(&mut self, referenced_ids: &HashSet<u32>) -> usize {
        if let Some(max_existing) = self.tensors.iter().map(|t| t.tensor_id).max() {
            self.next_tensor_id = self.next_tensor_id.max(max_existing.saturating_add(1));
        }
        let before = self.tensors.len();
        self.tensors
            .retain(|t| referenced_ids.contains(&t.tensor_id));
        before - self.tensors.len()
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

    /// Encodes this v3 manifest into little-endian `CKMF` bytes (`US-01`).
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.view_config.validate()?;
        if self.segment_steps == 0 {
            return Err(ChronosError::InvalidState(
                "segment_steps must be > 0".to_string(),
            ));
        }
        if self.delta_batch_steps == 0 {
            return Err(ChronosError::InvalidState(
                "delta_batch_steps must be > 0".to_string(),
            ));
        }
        if self.max_chain_depth == 0 || self.max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "max_chain_depth must be in 1..={MAX_CHAIN_DEPTH}, got {}",
                self.max_chain_depth
            )));
        }
        if self.m_max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::InvalidState(format!(
                "m_max_chain_depth {} exceeds {MAX_CHAIN_DEPTH}",
                self.m_max_chain_depth
            )));
        }
        if self.min_delta_savings_pct > 100 {
            return Err(ChronosError::InvalidState(format!(
                "min_delta_savings_pct {} > 100",
                self.min_delta_savings_pct
            )));
        }
        if let Some(ema) = self.ema_median_upd_ratio {
            if !ema.is_finite() || ema < 0.0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest ema_median_upd_ratio must be finite and >= 0, got {ema}"
                )));
            }
        }
        let min_next_tid = self
            .tensors
            .iter()
            .map(|t| t.tensor_id)
            .max()
            .map_or(0, |m| m.saturating_add(1));
        let effective_next_tid = self.next_tensor_id.max(min_next_tid);

        let n_tensors = u32::try_from(self.tensors.len())
            .map_err(|_| ChronosError::CorruptBlock("n_tensors overflows u32".to_string()))?;
        let n_segments = u32::try_from(self.segments.len())
            .map_err(|_| ChronosError::CorruptBlock("n_segments overflows u32".to_string()))?;

        let mut dedup_empty: BTreeSet<u64> = BTreeSet::new();
        for &sid in &self.empty_analytics_steps {
            dedup_empty.insert(sid);
        }
        let n_empty_analytics = u32::try_from(dedup_empty.len()).map_err(|_| {
            ChronosError::CorruptBlock("n_empty_analytics_steps overflows u32".to_string())
        })?;

        let mut body = Vec::new();
        body.extend_from_slice(&self.view_config.encode_body());

        for t in &self.tensors {
            let ndim = u16::try_from(t.shape.len())
                .map_err(|_| ChronosError::CorruptBlock("tensor ndim overflows u16".to_string()))?;
            let name_bytes = t.name.as_bytes();
            let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                ChronosError::CorruptBlock("tensor name_len overflows u32".to_string())
            })?;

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
            let start = body.len();
            body.extend_from_slice(&s.segment_id.to_le_bytes());
            body.push(s.tier_state as u8);
            body.extend_from_slice(&[0u8; 3]); // reserved
            body.extend_from_slice(&s.batch_id.to_le_bytes());
            body.extend_from_slice(&s.first_step.to_le_bytes());
            body.extend_from_slice(&s.last_step.to_le_bytes());
            body.extend_from_slice(&s.step_count.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes()); // reserved2
            body.extend_from_slice(&s.n_records.to_le_bytes());
            body.extend_from_slice(&s.file_len.to_le_bytes());
            debug_assert_eq!(body.len() - start, SEGMENT_META_LEN_V3);
        }

        for sid in dedup_empty {
            body.extend_from_slice(&sid.to_le_bytes());
        }

        let body_crc = crc32c(&body);
        let view_flags = u8::from(self.view_config.enabled);
        let mut flags = 0u16;
        if self.early_batch_reset {
            flags |= MANIFEST_FLAG_EARLY_BATCH_RESET;
        }
        if self.force_next_batch_reset {
            flags |= MANIFEST_FLAG_FORCE_NEXT_BATCH_RESET;
        }
        if self.ema_needs_reseed {
            flags |= MANIFEST_FLAG_EMA_NEEDS_RESEED;
        }
        let ema_bits = match self.ema_median_upd_ratio {
            Some(v) => {
                flags |= MANIFEST_FLAG_HAS_EMA_UPD_RATIO;
                v.to_bits()
            }
            None => 0u64,
        };
        if self.auto_prune_keep_views {
            flags |= MANIFEST_FLAG_AUTO_PRUNE_KEEP_VIEWS;
        }
        let auto_keep_raw = self.auto_prune_keep_steps.unwrap_or(0);

        let mut out = Vec::with_capacity(MANIFEST_HEADER_LEN_V3 as usize + body.len());
        out.extend_from_slice(&MAGIC_MANIFEST);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&MANIFEST_HEADER_LEN_V3.to_le_bytes());
        out.extend_from_slice(&self.series_epoch.to_le_bytes());
        out.extend_from_slice(&self.segment_steps.to_le_bytes());
        out.extend_from_slice(&self.delta_batch_steps.to_le_bytes());
        out.push(self.max_chain_depth);
        out.push(self.m_max_chain_depth);
        out.push(self.min_delta_savings_pct);
        out.push(self.exact_zstd_level);
        out.push(view_flags);
        out.push(self.view_config.zstd_level);
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved0
        out.extend_from_slice(&self.max_keyframe_span.to_le_bytes());
        out.extend_from_slice(&auto_keep_raw.to_le_bytes());
        out.extend_from_slice(&effective_next_tid.to_le_bytes());
        out.extend_from_slice(&self.segment_max_bytes.to_le_bytes());
        out.extend_from_slice(&self.direct_segment_threshold_bytes.to_le_bytes());
        out.extend_from_slice(&self.current_batch_id.to_le_bytes());
        out.extend_from_slice(&self.steps_in_batch.to_le_bytes());
        out.extend_from_slice(&self.batch_anchor_step_id.to_le_bytes());
        out.extend_from_slice(&ema_bits.to_le_bytes());
        out.extend_from_slice(&n_tensors.to_le_bytes());
        out.extend_from_slice(&n_segments.to_le_bytes());
        out.extend_from_slice(&n_empty_analytics.to_le_bytes());
        out.extend_from_slice(&body_crc.to_le_bytes());
        let header_crc = crc32c(&out);
        out.extend_from_slice(&header_crc.to_le_bytes());
        debug_assert_eq!(out.len(), MANIFEST_HEADER_LEN_V3 as usize);

        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decodes and validates a v3 `CKMF` manifest buffer (`US-01`).
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut cur = ByteCursor::new(buf);
        let magic = cur.read_array::<4>()?;
        if magic != MAGIC_MANIFEST {
            return Err(ChronosError::InvalidMagic);
        }
        if buf.len() < 6 {
            return Err(ChronosError::TruncatedInput);
        }

        let version = cur.read_u16()?;
        if version != WIRE_VERSION_V3 {
            return Err(ChronosError::UnsupportedVersion(version));
        }
        if buf.len() < MANIFEST_HEADER_LEN_V3 as usize {
            return Err(ChronosError::TruncatedInput);
        }

        let flags = cur.read_u16()?;
        let header_len_u32 = cur.read_u32()?;
        if header_len_u32 < MANIFEST_HEADER_LEN_V3 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest header_len {header_len_u32} < {MANIFEST_HEADER_LEN_V3}"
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
        if (flags & !MANIFEST_FLAGS_KNOWN_MASK) != 0 {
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
        let delta_batch_steps = cur.read_u32()?;
        if delta_batch_steps == 0 {
            return Err(ChronosError::CorruptBlock(
                "manifest delta_batch_steps cannot be 0".to_string(),
            ));
        }
        let max_chain_depth = cur.read_u8()?;
        if max_chain_depth == 0 || max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest max_chain_depth {max_chain_depth} outside 1..={MAX_CHAIN_DEPTH}"
            )));
        }
        let m_max_chain_depth = cur.read_u8()?;
        if m_max_chain_depth > MAX_CHAIN_DEPTH {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest m_max_chain_depth {m_max_chain_depth} > {MAX_CHAIN_DEPTH}"
            )));
        }
        let min_delta_savings_pct = cur.read_u8()?;
        if min_delta_savings_pct > 100 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest min_delta_savings_pct {min_delta_savings_pct} > 100"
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
        let reserved0 = cur.read_u16()?;
        if reserved0 != 0 {
            return Err(ChronosError::CorruptBlock(format!(
                "manifest non-zero reserved0: 0x{reserved0:04x}"
            )));
        }
        let max_keyframe_span = cur.read_u32()?;
        let auto_keep_raw = cur.read_u32()?;
        let auto_prune_keep_steps = if auto_keep_raw == 0 {
            None
        } else {
            Some(auto_keep_raw)
        };
        let next_tensor_id = cur.read_u32()?;
        let segment_max_bytes = cur.read_u64()?;
        let direct_segment_threshold_bytes = cur.read_u64()?;
        let current_batch_id = cur.read_u64()?;
        let steps_in_batch = cur.read_u32()?;
        let batch_anchor_step_id = cur.read_u64()?;
        let ema_bits = cur.read_u64()?;
        let ema_median_upd_ratio = if (flags & MANIFEST_FLAG_HAS_EMA_UPD_RATIO) != 0 {
            let v = f64::from_bits(ema_bits);
            if !v.is_finite() || v < 0.0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest invalid ema_median_upd_ratio: {v}"
                )));
            }
            Some(v)
        } else {
            if ema_bits != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest non-zero ema_bits without HAS_EMA_UPD_RATIO flag: 0x{ema_bits:016x}"
                )));
            }
            None
        };

        let n_tensors = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_tensors overflows usize".to_string()))?;
        let n_segments = usize::try_from(cur.read_u32()?)
            .map_err(|_| ChronosError::CorruptBlock("n_segments overflows usize".to_string()))?;
        let n_empty_analytics = usize::try_from(cur.read_u32()?).map_err(|_| {
            ChronosError::CorruptBlock("n_empty_analytics_steps overflows usize".to_string())
        })?;
        let expected_bcrc = cur.read_u32()?;
        debug_assert_eq!(cur.pos(), MANIFEST_HEADER_LEN_V3 as usize - 4);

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
        let mut max_tid: Option<u32> = None;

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
            max_tid = Some(max_tid.map_or(tensor_id, |m| m.max(tensor_id)));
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
        if let Some(m) = max_tid {
            if next_tensor_id <= m {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest next_tensor_id {next_tensor_id} <= max registered tensor_id {m}"
                )));
            }
        }

        let mut segments = Vec::with_capacity(n_segments.min(4096));
        let mut seen_segments = HashSet::new();
        for _ in 0..n_segments {
            let segment_id = body_cur.read_u32()?;
            let tier_state = SegmentTierState::try_from(body_cur.read_u8()?)?;
            let reserved = body_cur.read_array::<3>()?;
            if reserved != [0u8; 3] {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest SegmentMeta non-zero reserved bytes: {reserved:02x?}"
                )));
            }
            let batch_id = body_cur.read_u64()?;
            let first_step = body_cur.read_u64()?;
            let last_step = body_cur.read_u64()?;
            let step_count = body_cur.read_u32()?;
            let reserved2 = body_cur.read_u32()?;
            if reserved2 != 0 {
                return Err(ChronosError::CorruptBlock(format!(
                    "manifest SegmentMeta non-zero reserved2 field: 0x{reserved2:08x}"
                )));
            }
            let n_records = body_cur.read_u64()?;
            let file_len = body_cur.read_u64()?;
            if !seen_segments.insert(segment_id) {
                return Err(ChronosError::CorruptBlock(format!(
                    "duplicate segment_id {segment_id} in manifest"
                )));
            }
            segments.push(SegmentMeta {
                segment_id,
                tier_state,
                batch_id,
                first_step,
                last_step,
                step_count,
                n_records,
                file_len,
            });
        }

        let mut empty_analytics_steps = Vec::with_capacity(n_empty_analytics.min(4096));
        let mut prev_empty: Option<u64> = None;
        for _ in 0..n_empty_analytics {
            let sid = body_cur.read_u64()?;
            if let Some(p) = prev_empty {
                if sid <= p {
                    return Err(ChronosError::CorruptBlock(format!(
                        "manifest empty_analytics_steps not strictly sorted: {sid} after {p}"
                    )));
                }
            }
            prev_empty = Some(sid);
            empty_analytics_steps.push(sid);
        }

        body_cur.ensure_eof("manifest")?;

        Ok(Self {
            version,
            series_epoch,
            segment_steps,
            delta_batch_steps,
            early_batch_reset: (flags & MANIFEST_FLAG_EARLY_BATCH_RESET) != 0,
            max_chain_depth,
            m_max_chain_depth,
            min_delta_savings_pct,
            exact_zstd_level,
            max_keyframe_span,
            segment_max_bytes,
            direct_segment_threshold_bytes,
            auto_prune_keep_steps,
            auto_prune_keep_views: (flags & MANIFEST_FLAG_AUTO_PRUNE_KEEP_VIEWS) != 0,
            current_batch_id,
            steps_in_batch,
            batch_anchor_step_id,
            force_next_batch_reset: (flags & MANIFEST_FLAG_FORCE_NEXT_BATCH_RESET) != 0,
            ema_needs_reseed: (flags & MANIFEST_FLAG_EMA_NEEDS_RESEED) != 0,
            ema_median_upd_ratio,
            next_tensor_id,
            view_config,
            tensors,
            segments,
            empty_analytics_steps,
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
            "chronosdb_manifest_v3_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn manifest_v3_roundtrip_dynamic_schema_and_gc_monotonic_id() {
        let mut m = SeriesManifest::new(16, 16, 3, ViewConfig::default()).unwrap();
        let (id0, new0) = m
            .register_or_resolve_tensor("w0", TensorClass::Master, DType::F32, &[64, 64])
            .unwrap();
        assert_eq!(id0, 0);
        assert!(new0);

        let (id1, new1) = m
            .register_or_resolve_tensor("w0", TensorClass::M, DType::F32, &[64, 64])
            .unwrap();
        assert_eq!(id1, 1);
        assert!(new1);
        assert_eq!(m.next_tensor_id, 2);

        // GC id1, keeping only id0: next registered tensor MUST get id 2, never reusing 1!
        let mut keep = HashSet::new();
        keep.insert(0);
        assert_eq!(m.gc_orphan_schemas(&keep), 1);
        assert_eq!(m.tensors.len(), 1);
        let (id2, new2) = m
            .register_or_resolve_tensor("w_new", TensorClass::V, DType::F32, &[32])
            .unwrap();
        assert_eq!(id2, 2);
        assert!(new2);

        m.segments.push(SegmentMeta {
            segment_id: 0,
            tier_state: SegmentTierState::Full,
            batch_id: 0,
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
    fn manifest_v3_roundtrip_all_nonzero_fields_and_rejects_v1_v2() {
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
            version: WIRE_VERSION_V3,
            series_epoch: 0x0102_0304_0506_0708,
            segment_steps: 32,
            delta_batch_steps: 8,
            early_batch_reset: true,
            max_chain_depth: 12,
            m_max_chain_depth: 2,
            min_delta_savings_pct: 15,
            exact_zstd_level: 5,
            max_keyframe_span: 6,
            segment_max_bytes: 2 * 1024 * 1024 * 1024,
            direct_segment_threshold_bytes: 128 * 1024 * 1024,
            auto_prune_keep_steps: Some(16),
            auto_prune_keep_views: true,
            current_batch_id: 4,
            steps_in_batch: 3,
            batch_anchor_step_id: 64,
            force_next_batch_reset: true,
            ema_needs_reseed: true,
            ema_median_upd_ratio: Some(0.0125),
            next_tensor_id: 20,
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
                    tier_state: SegmentTierState::AnalyticsOnly,
                    batch_id: 1,
                    first_step: 96,
                    last_step: 127,
                    step_count: 32,
                    n_records: 512,
                    file_len: 1_048_576,
                },
                SegmentMeta {
                    segment_id: 5,
                    tier_state: SegmentTierState::Full,
                    batch_id: BATCH_ID_UNPARTITIONED,
                    first_step: 160,
                    last_step: 175,
                    step_count: 16,
                    n_records: 256,
                    file_len: 524_288,
                },
            ],
            empty_analytics_steps: vec![10, 20, 30],
        };

        let encoded = m.encode().unwrap();
        let decoded = SeriesManifest::decode(&encoded).unwrap();
        assert_eq!(decoded, m);

        for legacy_ver in [1u16, 2u16] {
            let mut bad_ver = encoded.clone();
            bad_ver[4..6].copy_from_slice(&legacy_ver.to_le_bytes());
            assert!(matches!(
                SeriesManifest::decode(&bad_ver).unwrap_err(),
                ChronosError::UnsupportedVersion(v) if v == legacy_ver
            ));
        }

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
