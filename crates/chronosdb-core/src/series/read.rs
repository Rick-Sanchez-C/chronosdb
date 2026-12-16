//! Step, weight, view, summary, slice, trajectory, and verification read paths.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;

use rayon::prelude::*;

use crate::block::{decode_block, decode_block_in_place};
use crate::error::{ChronosError, Result};
use crate::manifest::{SeriesManifest, TensorSchema};
use crate::segment::{
    is_weights_section_class, SegBlockEntry, SegSmallEntry, SegSummaryEntry, SegViewEntry,
    SegmentReader, SEC_OPTIMIZER, SEC_SMALL, SEC_SUMMARY, SEC_VIEW, SEC_WEIGHTS,
};
use crate::summary::TensorSummary;
use crate::types::{DType, DerivedRule, PredMode, SegmentTierState, TensorClass};
use crate::view::decode_view_unit;
use crate::wal::{scan_wal, WAL_FILENAME};
use crate::wire::SmallRecord;

use super::forest::{
    materialize_derived_chunk_into, materialize_derived_slice_bytes, NodeBatchSpan, TargetBinding,
    TensorForestPlan, FOREST_BATCH_PREFETCH_BUDGET_BYTES,
};
use super::{
    SeriesState, SeriesStore, StepData, StepLoc, StorageBreakdown, TensorInput, VerifyReport,
    ViewOutput,
};

impl SeriesState {
    pub(super) fn read_wal_slice(&self, offset: u64, total_len: u64) -> Result<Vec<u8>> {
        let file = self.wal_file_ro.as_ref().ok_or_else(|| {
            ChronosError::InvalidState("WAL file handle not initialized".to_string())
        })?;
        let len_usize = usize::try_from(total_len)
            .map_err(|_| ChronosError::CorruptBlock("WAL slice len overflows usize".to_string()))?;
        crate::segment::read_exact_at(file, offset, len_usize)
    }

    pub(super) fn missing_restorable_step_err(&self, step_id: u64) -> ChronosError {
        if self.analytics_only_locs.contains_key(&step_id) {
            ChronosError::InvalidState(format!(
                "step {step_id} has been auto-pruned to analytics-only tier (exact weights and optimizer blocks removed)"
            ))
        } else {
            ChronosError::InvalidState(format!("step {step_id} not found in series"))
        }
    }

    pub(super) fn get_block_entry(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
    ) -> Result<(&SegBlockEntry, StepLoc)> {
        let loc = *self
            .step_to_loc
            .get(&step_id)
            .ok_or_else(|| self.missing_restorable_step_err(step_id))?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                let entry = seg
                    .find_block(step_id, tensor_id, tensor_class)
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "block (step={step_id}, tensor_id={tensor_id}, {tensor_class:?}) not found in segment {seg_id}"
                        ))
                    })?;
                Ok((entry, loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                let entry = wstep
                    .blocks
                    .iter()
                    .find(|b| {
                        b.step_id == step_id
                            && b.tensor_id == tensor_id
                            && b.tensor_class == tensor_class
                    })
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "block (step={step_id}, tensor_id={tensor_id}, {tensor_class:?}) not found in WAL"
                        ))
                    })?;
                Ok((entry, loc))
            }
        }
    }

    pub(super) fn read_entry_bytes(&self, loc: StepLoc, offset: u64, total_len: u64) -> Result<Vec<u8>> {
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                seg.read_slice(offset, total_len)
            }
            StepLoc::Wal => self.read_wal_slice(offset, total_len),
        }
    }

    pub(super) fn step_blocks(&self, step_id: u64) -> Result<(Vec<SegBlockEntry>, StepLoc)> {
        let loc = *self
            .step_to_loc
            .get(&step_id)
            .ok_or_else(|| self.missing_restorable_step_err(step_id))?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_blocks(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.blocks.clone(), loc))
            }
        }
    }

    pub(super) fn step_smalls(&self, step_id: u64) -> Result<(Vec<SegSmallEntry>, StepLoc)> {
        let loc = *self
            .step_to_loc
            .get(&step_id)
            .ok_or_else(|| self.missing_restorable_step_err(step_id))?;
        match loc {
            StepLoc::Segment(seg_id) => {
                let seg = self.segments.get(&seg_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                })?;
                Ok((seg.step_smalls(step_id).into_iter().cloned().collect(), loc))
            }
            StepLoc::Wal => {
                let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                    ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                })?;
                Ok((wstep.smalls.clone(), loc))
            }
        }
    }

    /// Resolves `CKSU` summary entries across both restorable `Full`/WAL steps and tiered `AnalyticsOnly` batches.
    pub(super) fn step_summaries_any(
        &self,
        step_id: u64,
    ) -> Result<(Vec<SegSummaryEntry>, StepLoc)> {
        if let Some(&loc) = self.step_to_loc.get(&step_id) {
            return match loc {
                StepLoc::Segment(seg_id) => {
                    let seg = self.segments.get(&seg_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                    })?;
                    Ok((seg.step_summaries(step_id).into_iter().cloned().collect(), loc))
                }
                StepLoc::Wal => {
                    let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                    })?;
                    Ok((wstep.summaries.clone(), loc))
                }
            };
        }
        if let Some(&seg_opt) = self.analytics_only_locs.get(&step_id) {
            return match seg_opt {
                Some(seg_id) => {
                    let seg = self.segments.get(&seg_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                    })?;
                    Ok((
                        seg.step_summaries(step_id).into_iter().cloned().collect(),
                        StepLoc::Segment(seg_id),
                    ))
                }
                None => Ok((Vec::new(), StepLoc::Wal)),
            };
        }
        Err(ChronosError::InvalidState(format!(
            "step {step_id} not found in series"
        )))
    }

    /// Resolves `CKVW` view entries across both restorable `Full`/WAL steps and tiered `AnalyticsOnly` batches.
    pub(super) fn step_views_any(&self, step_id: u64) -> Result<(Vec<SegViewEntry>, StepLoc)> {
        if let Some(&loc) = self.step_to_loc.get(&step_id) {
            return match loc {
                StepLoc::Segment(seg_id) => {
                    let seg = self.segments.get(&seg_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                    })?;
                    Ok((seg.step_views(step_id).into_iter().cloned().collect(), loc))
                }
                StepLoc::Wal => {
                    let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                    })?;
                    Ok((wstep.views.clone(), loc))
                }
            };
        }
        if let Some(&seg_opt) = self.analytics_only_locs.get(&step_id) {
            if self.analytics_step_had_stripped_views(step_id) {
                return Err(ChronosError::InvalidState(format!(
                    "step {step_id} views were removed during auto-prune (auto_prune_keep_views=false)"
                )));
            }
            return match seg_opt {
                Some(seg_id) => {
                    let seg = self.segments.get(&seg_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                    })?;
                    let entries: Vec<SegViewEntry> =
                        seg.step_views(step_id).into_iter().cloned().collect();
                    Ok((entries, StepLoc::Segment(seg_id)))
                }
                None => Ok((Vec::new(), StepLoc::Wal)),
            };
        }
        Err(ChronosError::InvalidState(format!(
            "step {step_id} not found in series"
        )))
    }

    pub(super) fn get_view_entry(&self, step_id: u64, tensor_id: u32) -> Result<(&SegViewEntry, StepLoc)> {
        if let Some(&loc) = self.step_to_loc.get(&step_id) {
            return match loc {
                StepLoc::Segment(seg_id) => {
                    let seg = self.segments.get(&seg_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
                    })?;
                    let entry = seg.find_view(step_id, tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!(
                            "ViewUnit (step={step_id}, tensor_id={tensor_id}) missing in segment {seg_id}"
                        ))
                    })?;
                    Ok((entry, loc))
                }
                StepLoc::Wal => {
                    let wstep = self.wal_steps.get(&step_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!("step {step_id} missing from WAL index"))
                    })?;
                    let entry = wstep
                        .views
                        .iter()
                        .find(|v| v.step_id == step_id && v.tensor_id == tensor_id)
                        .ok_or_else(|| {
                            ChronosError::CorruptBlock(format!(
                                "ViewUnit (step={step_id}, tensor_id={tensor_id}) missing in WAL"
                            ))
                        })?;
                    Ok((entry, loc))
                }
            };
        }
        if let Some(&Some(seg_id)) = self.analytics_only_locs.get(&step_id) {
            let seg = self.segments.get(&seg_id).ok_or_else(|| {
                ChronosError::InvalidState(format!("missing SegmentReader {seg_id}"))
            })?;
            let entry = seg.find_view(step_id, tensor_id).ok_or_else(|| {
                ChronosError::CorruptBlock(format!(
                    "ViewUnit (step={step_id}, tensor_id={tensor_id}) missing in AnalyticsOnly segment {seg_id}"
                ))
            })?;
            return Ok((entry, StepLoc::Segment(seg_id)));
        }
        Err(ChronosError::InvalidState(format!(
            "step {step_id} not found in series"
        )))
    }

    pub(super) fn read_and_validate_block(
        &self,
        cur_step: u64,
        cur_tid: u32,
        cur_class: TensorClass,
    ) -> Result<(SegBlockEntry, Vec<u8>, crate::wire::BlockHeader, usize)> {
        let (entry_ref, loc) = self.get_block_entry(cur_step, cur_tid, cur_class)?;
        let entry = entry_ref.clone();
        let raw_block = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;

        let (hdr, _) = crate::wire::BlockHeader::decode(&raw_block)?;
        if hdr.step_id != cur_step || hdr.tensor_id != cur_tid || hdr.tensor_class != cur_class {
            return Err(ChronosError::CorruptBlock(
                "BlockHeader identity mismatch vs index entry".to_string(),
            ));
        }
        let cur_schema = self.manifest.tensor_by_id(cur_tid).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {cur_tid}"))
        })?;
        let expected_cur_elems = cur_schema.n_elems()?;
        if hdr.dtype != cur_schema.dtype || hdr.n_elems != expected_cur_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "BlockHeader schema mismatch for tensor_id {cur_tid}: hdr=({:?}, {}) vs manifest=({:?}, {})",
                hdr.dtype, hdr.n_elems, cur_schema.dtype, expected_cur_elems
            )));
        }
        let expected_cur_bytes = cur_schema.byte_len()?;
        Ok((entry, raw_block, hdr, expected_cur_bytes))
    }

    pub(super) fn find_derived_master_entry(
        &self,
        step_id: u64,
        derived_schema_name: &str,
    ) -> Result<u32> {
        let (step_blks, _) = self.step_blocks(step_id)?;
        step_blks
            .into_iter()
            .find(|b| {
                b.tensor_class == TensorClass::Master
                    && self
                        .manifest
                        .tensor_by_id(b.tensor_id)
                        .is_some_and(|s| s.name == derived_schema_name)
            })
            .map(|b| b.tensor_id)
            .ok_or_else(|| {
                ChronosError::CorruptBlock(format!(
                    "DERIVED_RNE block '{derived_schema_name}' at step {step_id} missing matching Master",
                ))
            })
    }

    /// Decodes a single exact tensor block (`SUB_PREV`/`SUB_KEYFRAME`/`DERIVED_RNE`) strictly
    /// in place along its chain (`0 -> ... -> k`) using a single allocation (no intermediate memo clones).
    pub(super) fn decode_tensor_chain(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
    ) -> Result<Vec<u8>> {
        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {tensor_id} in manifest"))
        })?;
        let expected_bytes = schema.byte_len()?;

        let mut chain: Vec<(u64, u32, usize, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32, TensorClass)> = HashSet::new();
        let mut cur_step = step_id;
        let cur_tid = tensor_id;
        let cur_class = tensor_class;

        let mut acc_buf: Option<Vec<u8>> = loop {
            if !visited.insert((cur_step, cur_tid, cur_class)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in exact block dependency chain at step={cur_step}, tensor_id={cur_tid}"
                )));
            }
            if chain.len() > (self.manifest.max_chain_depth as usize) + 2 {
                return Err(ChronosError::CorruptBlock(format!(
                    "exact block chain exceeded max_chain_depth {}",
                    self.manifest.max_chain_depth
                )));
            }

            let (entry, raw_block, hdr, expected_cur_bytes) =
                self.read_and_validate_block(cur_step, cur_tid, cur_class)?;

            if hdr.derived_rule != DerivedRule::None {
                let cur_name = self
                    .manifest
                    .tensor_by_id(cur_tid)
                    .map(|s| s.name.as_str())
                    .unwrap_or("");
                let master_tid = self.find_derived_master_entry(cur_step, cur_name)?;
                let master_bytes =
                    self.decode_tensor_chain(cur_step, master_tid, TensorClass::Master)?;
                let (_, decoded) = decode_block(&raw_block, Some(&master_bytes), None)?;
                self.metrics.add_blocks_decoded(1);
                if decoded.len() != expected_cur_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded derived block len {} != expected {expected_cur_bytes}",
                        decoded.len()
                    )));
                }
                break Some(decoded);
            }

            match entry.pred_mode {
                PredMode::None => {
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    break None;
                }
                PredMode::SubPrev | PredMode::SubKeyframe => {
                    let ref_step = entry.ref_step_id;
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    cur_step = ref_step;
                }
            }
        };

        let mut iter = chain.into_iter().rev();
        if acc_buf.is_none() {
            if let Some((s_id, t_id, exp_bytes, raw0)) = iter.next() {
                let (hdr, decoded) = decode_block(&raw0, None, None)?;
                self.metrics.add_blocks_decoded(1);
                if decoded.len() != exp_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded block len {} != manifest schema len {exp_bytes}",
                        decoded.len()
                    )));
                }
                if hdr.step_id != s_id || hdr.tensor_id != t_id {
                    return Err(ChronosError::CorruptBlock(
                        "decoded BlockHeader identity mismatch".to_string(),
                    ));
                }
                acc_buf = Some(decoded);
            }
        }

        let mut buf = acc_buf.ok_or_else(|| {
            ChronosError::CorruptBlock("empty decode chain".to_string())
        })?;
        for (s_id, t_id, exp_bytes, raw_link) in iter {
            let hdr = decode_block_in_place(&raw_link, &mut buf, None)?;
            self.metrics.add_blocks_decoded(1);
            if buf.len() != exp_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "decoded block len {} != manifest schema len {exp_bytes}",
                    buf.len()
                )));
            }
            if hdr.step_id != s_id || hdr.tensor_id != t_id {
                return Err(ChronosError::CorruptBlock(
                    "decoded BlockHeader identity mismatch".to_string(),
                ));
            }
        }

        if buf.len() != expected_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decoded byte len {} != expected {expected_bytes}",
                buf.len()
            )));
        }
        Ok(buf)
    }

    /// Decodes a single exact tensor block (resolving `SUB_PREV`/`SUB_KEYFRAME` or `DERIVED_RNE`)
    /// using iterative chain walking and caller `memo` without retaining intermediate ancestor steps (`US-10`).
    pub(super) fn decode_block_cached(
        &self,
        step_id: u64,
        tensor_id: u32,
        tensor_class: TensorClass,
        memo: &mut HashMap<(u64, u32, TensorClass), Vec<u8>>,
    ) -> Result<Vec<u8>> {
        if let Some(cached) = memo.get(&(step_id, tensor_id, tensor_class)) {
            return Ok(cached.clone());
        }

        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown tensor_id {tensor_id} in manifest"))
        })?;
        let expected_bytes = schema.byte_len()?;

        // Walk dependency chain iteratively to prevent deep-recursion stack overflow
        let mut chain: Vec<(u64, u32, usize, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32, TensorClass)> = HashSet::new();
        let mut cur_step = step_id;
        let cur_tid = tensor_id;
        let cur_class = tensor_class;

        let mut acc_buf: Option<Vec<u8>> = loop {
            if let Some(hit) = memo.get(&(cur_step, cur_tid, cur_class)) {
                break Some(hit.clone());
            }
            if !visited.insert((cur_step, cur_tid, cur_class)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in exact block dependency chain at step={cur_step}, tensor_id={cur_tid}"
                )));
            }
            if chain.len() > (self.manifest.max_chain_depth as usize) + 2 {
                return Err(ChronosError::CorruptBlock(format!(
                    "exact block chain exceeded max_chain_depth {}",
                    self.manifest.max_chain_depth
                )));
            }

            let (entry, raw_block, hdr, expected_cur_bytes) =
                self.read_and_validate_block(cur_step, cur_tid, cur_class)?;

            if hdr.derived_rule != DerivedRule::None {
                let cur_name = self
                    .manifest
                    .tensor_by_id(cur_tid)
                    .map(|s| s.name.as_str())
                    .unwrap_or("");
                let master_tid = self.find_derived_master_entry(cur_step, cur_name)?;
                let master_bytes =
                    self.decode_block_cached(cur_step, master_tid, TensorClass::Master, memo)?;
                let (_, decoded) = decode_block(&raw_block, Some(&master_bytes), None)?;
                self.metrics.add_blocks_decoded(1);
                if decoded.len() != expected_cur_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded derived block len {} != expected {expected_cur_bytes}",
                        decoded.len()
                    )));
                }
                memo.insert((cur_step, cur_tid, cur_class), decoded.clone());
                break Some(decoded);
            }

            match entry.pred_mode {
                PredMode::None => {
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    break None;
                }
                PredMode::SubPrev | PredMode::SubKeyframe => {
                    let ref_step = entry.ref_step_id;
                    chain.push((cur_step, cur_tid, expected_cur_bytes, raw_block));
                    cur_step = ref_step;
                }
            }
        };

        let mut iter = chain.into_iter().rev();
        if acc_buf.is_none() {
            if let Some((s_id, t_id, exp_bytes, raw0)) = iter.next() {
                let (hdr, decoded) = decode_block(&raw0, None, None)?;
                self.metrics.add_blocks_decoded(1);
                if decoded.len() != exp_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "decoded block len {} != manifest schema len {exp_bytes}",
                        decoded.len()
                    )));
                }
                if hdr.step_id != s_id || hdr.tensor_id != t_id {
                    return Err(ChronosError::CorruptBlock(
                        "decoded BlockHeader identity mismatch".to_string(),
                    ));
                }
                acc_buf = Some(decoded);
            }
        }

        let mut buf = acc_buf.ok_or_else(|| {
            ChronosError::CorruptBlock("empty decode chain".to_string())
        })?;
        for (s_id, t_id, exp_bytes, raw_link) in iter {
            let hdr = decode_block_in_place(&raw_link, &mut buf, None)?;
            self.metrics.add_blocks_decoded(1);
            if buf.len() != exp_bytes {
                return Err(ChronosError::CorruptBlock(format!(
                    "decoded block len {} != manifest schema len {exp_bytes}",
                    buf.len()
                )));
            }
            if hdr.step_id != s_id || hdr.tensor_id != t_id {
                return Err(ChronosError::CorruptBlock(
                    "decoded BlockHeader identity mismatch".to_string(),
                ));
            }
        }

        if buf.len() != expected_bytes {
            return Err(ChronosError::CorruptBlock(format!(
                "decoded byte len {} != expected {expected_bytes}",
                buf.len()
            )));
        }
        memo.insert((step_id, tensor_id, tensor_class), buf.clone());
        Ok(buf)
    }

    /// Decodes a single `ViewUnit` (`CKVW`) resolving its `ref_step_id` keyframe chain iteratively.
    pub(super) fn decode_view_cached(
        &self,
        step_id: u64,
        tensor_id: u32,
        memo: &mut HashMap<(u64, u32), Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if let Some(cached) = memo.get(&(step_id, tensor_id)) {
            return Ok(cached.clone());
        }

        let max_chain = (self.manifest.view_config.view_keyframe as usize).max(1024);
        let mut chain: Vec<(u64, u32, SegViewEntry, Vec<u8>)> = Vec::new();
        let mut visited: HashSet<(u64, u32)> = HashSet::new();
        let mut cur_step = step_id;

        let base_w_hat: Option<Vec<f32>> = loop {
            if let Some(hit) = memo.get(&(cur_step, tensor_id)) {
                break Some(hit.clone());
            }
            if !visited.insert((cur_step, tensor_id)) {
                return Err(ChronosError::CorruptBlock(format!(
                    "cycle in ViewUnit chain at step={cur_step}, tensor_id={tensor_id}"
                )));
            }
            if chain.len() > max_chain {
                return Err(ChronosError::CorruptBlock(format!(
                    "ViewUnit chain exceeded safety limit {max_chain}"
                )));
            }
            let (entry_ref, loc) = self.get_view_entry(cur_step, tensor_id)?;
            let entry = entry_ref.clone();
            let raw_unit = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
            let next_ref = entry.ref_step_id;
            chain.push((cur_step, tensor_id, entry, raw_unit));
            if next_ref == u64::MAX {
                break None;
            }
            cur_step = next_ref;
        };

        let schema = self.manifest.tensor_by_id(tensor_id).ok_or_else(|| {
            ChronosError::CorruptBlock(format!("unknown view tensor_id {tensor_id}"))
        })?;
        let expected_elems = usize::try_from(schema.n_elems()?)
            .map_err(|_| ChronosError::CorruptBlock("view n_elems overflows usize".to_string()))?;

        let mut acc_prev = base_w_hat;
        for (s_id, t_id, entry, raw_unit) in chain.into_iter().rev() {
            let (vhdr, w_hat) = decode_view_unit(&raw_unit, acc_prev.as_deref())?;
            if vhdr.step_id != s_id
                || vhdr.tensor_id != t_id
                || vhdr.ref_step_id != entry.ref_step_id
            {
                return Err(ChronosError::CorruptBlock(
                    "ViewHeader does not match segment/WAL view index entry".to_string(),
                ));
            }
            if w_hat.len() != expected_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "ViewUnit decoded {} elems != schema {expected_elems}",
                    w_hat.len()
                )));
            }
            memo.insert((s_id, t_id), w_hat.clone());
            acc_prev = Some(w_hat);
        }

        acc_prev.ok_or_else(|| ChronosError::CorruptBlock("empty view decode chain".to_string()))
    }

    pub(super) fn decode_tensor_slice_state(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        elem_start: u64,
        elem_end: u64,
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        let (blocks, _loc) = self.step_blocks(step_id)?;
        let mut target_entry: Option<SegBlockEntry> = None;
        let mut master_entry: Option<SegBlockEntry> = None;
        for b in blocks {
            if self
                .manifest
                .tensor_by_id(b.tensor_id)
                .is_some_and(|s| s.name == tensor_name)
            {
                if b.tensor_class == tensor_class && target_entry.is_none() {
                    target_entry = Some(b.clone());
                }
                if b.tensor_class == TensorClass::Master && master_entry.is_none() {
                    master_entry = Some(b);
                }
            }
        }
        let target_entry = target_entry.ok_or_else(|| {
            ChronosError::InvalidState(format!(
                "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {step_id}"
            ))
        })?;
        let schema = self
            .manifest
            .tensor_by_id(target_entry.tensor_id)
            .ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", target_entry.tensor_id))
            })?;
        let total_elems = schema.n_elems()?;
        if elem_start > elem_end || elem_end > total_elems {
            return Err(ChronosError::InvalidState(format!(
                "slice [{elem_start}..{elem_end}) out of bounds for tensor '{tensor_name}' ({total_elems} elems)"
            )));
        }
        let elem_size = schema.dtype.byte_size();
        let slice_elems = usize::try_from(elem_end - elem_start)
            .map_err(|_| ChronosError::CorruptBlock("slice element count overflows usize".to_string()))?;
        let slice_bytes = slice_elems
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("slice byte len overflows usize".to_string()))?;
        if slice_elems == 0 {
            return Ok((schema.dtype, schema.shape.clone(), Vec::new()));
        }

        let mut single_hint: HashMap<u64, HashMap<(&str, TensorClass), SegBlockEntry>> =
            HashMap::with_capacity(1);
        let mut step_map: HashMap<(&str, TensorClass), SegBlockEntry> = HashMap::with_capacity(2);
        step_map.insert((schema.name.as_str(), tensor_class), target_entry.clone());
        if let Some(m_entry) = master_entry {
            step_map.insert((schema.name.as_str(), TensorClass::Master), m_entry);
        }
        single_hint.insert(step_id, step_map);

        let plan = self.build_tensor_forest_plan(
            tensor_name,
            tensor_class,
            &[step_id],
            Some(&single_hint),
        )?;
        match plan {
            TensorForestPlan::Empty { dtype, shape } => Ok((dtype, shape, Vec::new())),
            TensorForestPlan::Fallback { dtype, shape, .. } => {
                let full = self.decode_tensor_chain(step_id, target_entry.tensor_id, tensor_class)?;
                let byte_start = usize::try_from(elem_start)
                    .ok()
                    .and_then(|e| e.checked_mul(elem_size))
                    .ok_or_else(|| ChronosError::CorruptBlock("slice start overflow".to_string()))?;
                let byte_end = byte_start
                    .checked_add(slice_bytes)
                    .ok_or_else(|| ChronosError::CorruptBlock("slice end overflow".to_string()))?;
                let sliced = full
                    .get(byte_start..byte_end)
                    .ok_or_else(|| ChronosError::CorruptBlock("slice out of bounds".to_string()))?
                    .to_vec();
                Ok((dtype, shape, sliced))
            }
            chunked @ TensorForestPlan::Chunked { .. } => {
                let TensorForestPlan::Chunked {
                    dtype,
                    ref shape,
                    ref chunk_elem_counts,
                    ref chunk_elem_starts,
                    ref nodes,
                    ..
                } = chunked
                else {
                    unreachable!();
                };
                let mut selected_chunks: Vec<(usize, u64, u64)> = Vec::new();
                for (c_idx, (&cnt, &c_start)) in chunk_elem_counts
                    .iter()
                    .zip(chunk_elem_starts.iter())
                    .enumerate()
                {
                    let c_end = c_start + u64::from(cnt);
                    if c_end > elem_start && c_start < elem_end {
                        selected_chunks.push((c_idx, c_start, c_end));
                    }
                    if c_start >= elem_end {
                        break;
                    }
                }

                let batch_chunks = chunked.adaptive_batch_chunks(FOREST_BATCH_PREFETCH_BUDGET_BYTES);
                let mut out = Vec::with_capacity(slice_bytes);
                for sel_batch in selected_chunks.chunks(batch_chunks) {
                    let b_first_c = sel_batch.first().unwrap().0;
                    let b_end_c = sel_batch.last().unwrap().0 + 1;
                    let node_spans = chunked.prefetch_batch_spans(b_first_c, b_end_c)?;
                    let decode_one = |&(c_idx, c_start, c_end): &(usize, u64, u64)| -> Result<Vec<u8>> {
                        let slice_start = elem_start.max(c_start);
                        let slice_end = elem_end.min(c_end);
                        let mut piece: Option<Vec<u8>> = None;
                        chunked.decode_chunk_forest_from_spans(c_idx, &node_spans, None, |tb, raw_buf| {
                            let part = match tb {
                                TargetBinding::Direct { .. } => {
                                    let local_start =
                                        usize::try_from(slice_start - c_start).unwrap() * elem_size;
                                    let local_end =
                                        usize::try_from(slice_end - c_start).unwrap() * elem_size;
                                    raw_buf[local_start..local_end].to_vec()
                                }
                                TargetBinding::DerivedRne { parsed, .. } => {
                                    materialize_derived_slice_bytes(
                                        raw_buf,
                                        c_start,
                                        slice_start,
                                        slice_end,
                                        parsed,
                                    )
                                }
                            };
                            piece = Some(part);
                            Ok(())
                        })?;
                        piece.ok_or_else(|| {
                            ChronosError::CorruptBlock(
                                "missing target binding in forest slice".to_string(),
                            )
                        })
                    };

                    let pieces: Vec<Vec<u8>> = if sel_batch.len() > 1 {
                        sel_batch
                            .par_iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        sel_batch
                            .iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>>>()?
                    };
                    for part in pieces {
                        out.extend_from_slice(&part);
                    }
                }
                self.metrics.add_blocks_decoded(nodes.len() as u64);
                Ok((dtype, shape.clone(), out))
            }
        }
    }

    pub(super) fn decode_tensor_nd_slice_state(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        offsets: &[u64],
        lengths: &[u64],
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        let (blocks, _loc) = self.step_blocks(step_id)?;
        let mut target_entry: Option<SegBlockEntry> = None;
        let mut master_entry: Option<SegBlockEntry> = None;
        for b in blocks {
            if self
                .manifest
                .tensor_by_id(b.tensor_id)
                .is_some_and(|s| s.name == tensor_name)
            {
                if b.tensor_class == tensor_class && target_entry.is_none() {
                    target_entry = Some(b.clone());
                }
                if b.tensor_class == TensorClass::Master && master_entry.is_none() {
                    master_entry = Some(b);
                }
            }
        }
        let target_entry = target_entry.ok_or_else(|| {
            ChronosError::InvalidState(format!(
                "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {step_id}"
            ))
        })?;
        let schema = self
            .manifest
            .tensor_by_id(target_entry.tensor_id)
            .ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", target_entry.tensor_id))
            })?;
        let ndim = schema.shape.len();
        if offsets.len() != ndim || lengths.len() != ndim {
            return Err(ChronosError::InvalidState(format!(
                "N-D slice rank mismatch for tensor '{tensor_name}': shape={:?}, offsets={offsets:?}, lengths={lengths:?}",
                schema.shape
            )));
        }
        let mut out_elems_u64: u64 = 1;
        for d in 0..ndim {
            let end = offsets[d].checked_add(lengths[d]).ok_or_else(|| {
                ChronosError::InvalidState(format!(
                    "N-D slice overflow on dim {d} for tensor '{tensor_name}'"
                ))
            })?;
            if end > schema.shape[d] {
                return Err(ChronosError::InvalidState(format!(
                    "N-D slice [{}, {}) out of bounds for tensor '{tensor_name}' dim {d} (size {})",
                    offsets[d], end, schema.shape[d]
                )));
            }
            out_elems_u64 = out_elems_u64.checked_mul(lengths[d]).ok_or_else(|| {
                ChronosError::CorruptBlock("N-D slice element count overflow".to_string())
            })?;
        }
        if out_elems_u64 == 0 {
            return Ok((schema.dtype, lengths.to_vec(), Vec::new()));
        }
        let elem_size = schema.dtype.byte_size();
        let out_elems = usize::try_from(out_elems_u64).map_err(|_| {
            ChronosError::CorruptBlock("N-D slice element count overflows usize".to_string())
        })?;
        let out_bytes = out_elems
            .checked_mul(elem_size)
            .ok_or_else(|| ChronosError::CorruptBlock("N-D slice byte len overflows usize".to_string()))?;

        // Fast-path: full tensor slice
        if offsets.iter().all(|&o| o == 0) && lengths == schema.shape.as_slice() {
            let full = self.decode_tensor_chain(step_id, target_entry.tensor_id, tensor_class)?;
            return Ok((schema.dtype, lengths.to_vec(), full));
        }

        let intervals = compute_nd_flat_intervals(&schema.shape, offsets, lengths)?;

        let mut single_hint: HashMap<u64, HashMap<(&str, TensorClass), SegBlockEntry>> =
            HashMap::with_capacity(1);
        let mut step_map: HashMap<(&str, TensorClass), SegBlockEntry> = HashMap::with_capacity(2);
        step_map.insert((schema.name.as_str(), tensor_class), target_entry.clone());
        if let Some(m_entry) = master_entry {
            step_map.insert((schema.name.as_str(), TensorClass::Master), m_entry);
        }
        single_hint.insert(step_id, step_map);

        let plan = self.build_tensor_forest_plan(
            tensor_name,
            tensor_class,
            &[step_id],
            Some(&single_hint),
        )?;
        match plan {
            TensorForestPlan::Empty { .. } => Err(ChronosError::CorruptBlock(format!(
                "empty forest plan for non-empty N-D slice of tensor '{tensor_name}' at step {step_id}"
            ))),
            TensorForestPlan::Fallback { dtype, .. } => {
                let full = self.decode_tensor_chain(step_id, target_entry.tensor_id, tensor_class)?;
                let mut out = Vec::with_capacity(out_bytes);
                for (iv_start, iv_end) in intervals {
                    let b0 = usize::try_from(iv_start)
                        .ok()
                        .and_then(|e| e.checked_mul(elem_size))
                        .ok_or_else(|| ChronosError::CorruptBlock("N-D slice offset overflow".to_string()))?;
                    let b1 = usize::try_from(iv_end)
                        .ok()
                        .and_then(|e| e.checked_mul(elem_size))
                        .ok_or_else(|| ChronosError::CorruptBlock("N-D slice end overflow".to_string()))?;
                    let slice = full.get(b0..b1).ok_or_else(|| {
                        ChronosError::CorruptBlock("N-D slice out of bounds".to_string())
                    })?;
                    out.extend_from_slice(slice);
                }
                Ok((dtype, lengths.to_vec(), out))
            }
            chunked @ TensorForestPlan::Chunked { .. } => {
                let TensorForestPlan::Chunked {
                    dtype,
                    ref chunk_elem_counts,
                    ref chunk_elem_starts,
                    ref nodes,
                    ..
                } = chunked
                else {
                    unreachable!();
                };
                // Precompute destination byte offset for each flat interval.
                let mut iv_out_offsets: Vec<usize> = Vec::with_capacity(intervals.len());
                let mut cur_out_byte = 0usize;
                for &(s, e) in &intervals {
                    iv_out_offsets.push(cur_out_byte);
                    let cnt = usize::try_from(e - s).map_err(|_| {
                        ChronosError::CorruptBlock("N-D interval overflows usize".to_string())
                    })?;
                    cur_out_byte = cur_out_byte
                        .checked_add(cnt * elem_size)
                        .ok_or_else(|| ChronosError::CorruptBlock("N-D output overflow".to_string()))?;
                }

                // Walk chunks and intervals simultaneously in O(n_chunks + n_intervals)
                // to determine which chunks intersect at least one interval and which intervals overlap each.
                let mut selected_chunks: Vec<(usize, u64, u64, usize, usize)> = Vec::new();
                let mut iv_cursor = 0usize;
                for (c_idx, (&cnt, &c_start)) in chunk_elem_counts
                    .iter()
                    .zip(chunk_elem_starts.iter())
                    .enumerate()
                {
                    let c_end = c_start + u64::from(cnt);
                    while iv_cursor < intervals.len() && intervals[iv_cursor].1 <= c_start {
                        iv_cursor += 1;
                    }
                    if iv_cursor >= intervals.len() {
                        break;
                    }
                    let first_iv = iv_cursor;
                    let mut end_iv = first_iv;
                    while end_iv < intervals.len() && intervals[end_iv].0 < c_end {
                        end_iv += 1;
                    }
                    if end_iv > first_iv {
                        selected_chunks.push((c_idx, c_start, c_end, first_iv, end_iv));
                        // Advance iv_cursor only past intervals completely contained before c_end
                        while iv_cursor < end_iv && intervals[iv_cursor].1 <= c_end {
                            iv_cursor += 1;
                        }
                    }
                }

                type SelectedChunkSpec = (usize, u64, u64, usize, usize);
                type ChunkSliceParts = (Vec<u8>, Vec<(usize, usize)>);

                // Group selected chunks into contiguous chunk runs (each capped to `batch_chunks`)
                // so contiguous spans execute 1 `pread64` per node while sparse N-D selections
                // skip unselected gaps on disk.
                let batch_chunks = chunked.adaptive_batch_chunks(FOREST_BATCH_PREFETCH_BUDGET_BYTES);
                let mut contig_runs: Vec<&[SelectedChunkSpec]> = Vec::new();
                let mut r_start = 0usize;
                while r_start < selected_chunks.len() {
                    let mut r_end = r_start + 1;
                    while r_end < selected_chunks.len()
                        && (r_end - r_start) < batch_chunks
                        && selected_chunks[r_end].0 == selected_chunks[r_end - 1].0 + 1
                    {
                        r_end += 1;
                    }
                    contig_runs.push(&selected_chunks[r_start..r_end]);
                    r_start = r_end;
                }

                let mut out = vec![0u8; out_bytes];
                let mut total_copied = 0usize;
                let mut run_cursor = 0usize;
                while run_cursor < contig_runs.len() {
                    let mut sb_end = run_cursor;
                    let mut sb_chunks = 0usize;
                    while sb_end < contig_runs.len()
                        && (sb_chunks == 0 || sb_chunks + contig_runs[sb_end].len() <= batch_chunks)
                    {
                        sb_chunks += contig_runs[sb_end].len();
                        sb_end += 1;
                    }
                    let sb_runs = &contig_runs[run_cursor..sb_end];
                    let mut sb_spans: Vec<Vec<NodeBatchSpan>> = Vec::with_capacity(sb_runs.len());
                    let mut sb_items: Vec<(usize, &SelectedChunkSpec)> =
                        Vec::with_capacity(sb_chunks);
                    for (local_run_idx, run) in sb_runs.iter().enumerate() {
                        let first_c = run.first().unwrap().0;
                        let end_c = run.last().unwrap().0 + 1;
                        sb_spans.push(chunked.prefetch_batch_spans(first_c, end_c)?);
                        for item in *run {
                            sb_items.push((local_run_idx, item));
                        }
                    }

                    let decode_chunk =
                        |&(local_run_idx, &(c_idx, c_start, c_end, first_iv, end_iv)): &(
                            usize,
                            &SelectedChunkSpec,
                        )|
                         -> Result<ChunkSliceParts> {
                            let node_spans = &sb_spans[local_run_idx];
                            let mut total_chunk_bytes = 0usize;
                            let mut spans: Vec<(usize, usize)> =
                                Vec::with_capacity(end_iv - first_iv);
                            for (iv_idx, &(iv_s, iv_e)) in intervals[first_iv..end_iv]
                                .iter()
                                .enumerate()
                                .map(|(rel, iv)| (first_iv + rel, iv))
                            {
                                let s0 = iv_s.max(c_start);
                                let s1 = iv_e.min(c_end);
                                if s0 >= s1 {
                                    continue;
                                }
                                let span_bytes = usize::try_from(s1 - s0)
                                    .ok()
                                    .and_then(|e| e.checked_mul(elem_size))
                                    .ok_or_else(|| {
                                        ChronosError::CorruptBlock(
                                            "N-D chunk span overflow".to_string(),
                                        )
                                    })?;
                                let dst_byte_off = iv_out_offsets[iv_idx]
                                    + usize::try_from(s0 - iv_s).map_err(|_| {
                                        ChronosError::CorruptBlock(
                                            "N-D interval offset overflow".to_string(),
                                        )
                                    })? * elem_size;
                                spans.push((dst_byte_off, span_bytes));
                                total_chunk_bytes =
                                    total_chunk_bytes.checked_add(span_bytes).ok_or_else(|| {
                                        ChronosError::CorruptBlock(
                                            "N-D chunk byte sum overflow".to_string(),
                                        )
                                    })?;
                            }
                            let mut chunk_buf = Vec::with_capacity(total_chunk_bytes);
                            let mut hit_target = false;
                            chunked.decode_chunk_forest_from_spans(
                                c_idx,
                                node_spans,
                                None,
                                |tb, raw_buf| {
                                    hit_target = true;
                                    for &(iv_s, iv_e) in &intervals[first_iv..end_iv] {
                                        let s0 = iv_s.max(c_start);
                                        let s1 = iv_e.min(c_end);
                                        if s0 >= s1 {
                                            continue;
                                        }
                                        match tb {
                                            TargetBinding::Direct { .. } => {
                                                let local_start =
                                                    usize::try_from(s0 - c_start).unwrap()
                                                        * elem_size;
                                                let local_end =
                                                    usize::try_from(s1 - c_start).unwrap()
                                                        * elem_size;
                                                chunk_buf.extend_from_slice(
                                                    &raw_buf[local_start..local_end],
                                                );
                                            }
                                            TargetBinding::DerivedRne { parsed, .. } => {
                                                let part = materialize_derived_slice_bytes(
                                                    raw_buf, c_start, s0, s1, parsed,
                                                );
                                                chunk_buf.extend_from_slice(&part);
                                            }
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                            if !hit_target {
                                return Err(ChronosError::CorruptBlock(
                                    "missing target binding in forest N-D slice".to_string(),
                                ));
                            }
                            if chunk_buf.len() != total_chunk_bytes {
                                return Err(ChronosError::CorruptBlock(format!(
                                    "N-D chunk slice decoded {} bytes != expected {total_chunk_bytes}",
                                    chunk_buf.len()
                                )));
                            }
                            Ok((chunk_buf, spans))
                        };

                    let batch_parts: Vec<ChunkSliceParts> = if sb_items.len() > 1 {
                        sb_items
                            .par_iter()
                            .map(decode_chunk)
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        sb_items
                            .iter()
                            .map(decode_chunk)
                            .collect::<Result<Vec<_>>>()?
                    };

                    for (chunk_buf, spans) in batch_parts {
                        let mut pos = 0usize;
                        for (dst_off, span_len) in spans {
                            out[dst_off..dst_off + span_len]
                                .copy_from_slice(&chunk_buf[pos..pos + span_len]);
                            pos += span_len;
                            total_copied += span_len;
                        }
                    }
                    run_cursor = sb_end;
                }
                if total_copied != out_bytes {
                    return Err(ChronosError::CorruptBlock(format!(
                        "N-D slice populated {total_copied} bytes != expected {out_bytes}"
                    )));
                }
                self.metrics.add_blocks_decoded(nodes.len() as u64);
                Ok((dtype, lengths.to_vec(), out))
            }
        }
    }

    pub(super) fn decode_blocks_sharing_masters(
        &self,
        step_id: u64,
        blocks: &[SegBlockEntry],
    ) -> Result<Vec<TensorInput>> {
        let has_derived = blocks.iter().any(|b| b.tensor_class == TensorClass::Derived);
        if !has_derived {
            return blocks
                .par_iter()
                .map(|b| {
                    let schema = self.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                    })?;
                    let data = self.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?;
                    Ok(TensorInput {
                        name: schema.name.clone(),
                        tensor_class: schema.tensor_class,
                        dtype: schema.dtype,
                        shape: schema.shape.clone(),
                        data,
                    })
                })
                .collect::<Result<Vec<TensorInput>>>();
        }

        let non_derived: Vec<(usize, &SegBlockEntry)> = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tensor_class != TensorClass::Derived)
            .collect();
        let decoded_non = non_derived
            .par_iter()
            .map(|&(idx, b)| {
                let schema = self.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                })?;
                let data = self.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?;
                Ok((
                    idx,
                    TensorInput {
                        name: schema.name.clone(),
                        tensor_class: schema.tensor_class,
                        dtype: schema.dtype,
                        shape: schema.shape.clone(),
                        data,
                    },
                ))
            })
            .collect::<Result<Vec<(usize, TensorInput)>>>()?;

        let mut slots: Vec<Option<TensorInput>> = (0..blocks.len()).map(|_| None).collect();
        for (idx, ti) in decoded_non {
            slots[idx] = Some(ti);
        }
        let master_refs: HashMap<&str, &[u8]> = slots
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|t| t.tensor_class == TensorClass::Master)
            .map(|t| (t.name.as_str(), t.data.as_slice()))
            .collect();

        let derived_list: Vec<(usize, &SegBlockEntry)> = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tensor_class == TensorClass::Derived)
            .collect();
        let decoded_der = derived_list
            .par_iter()
            .map(|&(idx, b)| {
                let schema = self.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
                })?;
                let (_entry, raw_block, hdr, exp_bytes) =
                    self.read_and_validate_block(step_id, b.tensor_id, b.tensor_class)?;
                let data = if hdr.derived_rule != DerivedRule::None {
                    if let Some(master_bytes) = master_refs.get(schema.name.as_str()) {
                        let (_, dec) = decode_block(&raw_block, Some(master_bytes), None)?;
                        self.metrics.add_blocks_decoded(1);
                        if dec.len() != exp_bytes {
                            return Err(ChronosError::CorruptBlock(format!(
                                "decoded derived block len {} != expected {exp_bytes}",
                                dec.len()
                            )));
                        }
                        dec
                    } else {
                        self.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?
                    }
                } else {
                    self.decode_tensor_chain(step_id, b.tensor_id, b.tensor_class)?
                };
                Ok((
                    idx,
                    TensorInput {
                        name: schema.name.clone(),
                        tensor_class: schema.tensor_class,
                        dtype: schema.dtype,
                        shape: schema.shape.clone(),
                        data,
                    },
                ))
            })
            .collect::<Result<Vec<(usize, TensorInput)>>>()?;
        for (idx, ti) in decoded_der {
            slots[idx] = Some(ti);
        }
        slots
            .into_iter()
            .map(|s| {
                s.ok_or_else(|| {
                    ChronosError::InvalidState("missing decoded tensor slot".to_string())
                })
            })
            .collect::<Result<Vec<TensorInput>>>()
    }
}


impl SeriesStore {
    /// Reads and bit-exactly reconstructs a complete checkpoint step (`Master`, `Derived`, `M`, `V`, `Buffer`, `SmallRecord`s).
    pub fn read_step(&self, step_id: u64) -> Result<StepData> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let (blocks, _) = st.step_blocks(step_id)?;
        let (small_entries, small_loc) = st.step_smalls(step_id)?;
        let tensors = st.decode_blocks_sharing_masters(step_id, &blocks)?;

        let mut small_records = Vec::with_capacity(small_entries.len());
        for se in small_entries {
            let raw_small = st.read_entry_bytes(small_loc, se.file_offset, se.total_len)?;
            let (rec, _) = SmallRecord::decode(&raw_small)?;
            if rec.step_id != step_id || rec.name != se.name {
                return Err(ChronosError::CorruptBlock(
                    "SmallRecord metadata mismatch vs index".to_string(),
                ));
            }
            small_records.push(rec);
        }

        self.metrics.inc_steps_read();
        Ok(StepData {
            step_id,
            tensors,
            small_records,
        })
    }

    /// Reads ONLY weight-section tensors (`Master`, `Derived`, `Buffer`) across `step_ids` without touching `M` or `V` (`US-04`).
    pub fn read_weights(&self, step_ids: &[u64]) -> Result<Vec<(u64, Vec<TensorInput>)>> {
        self.read_weights_filtered(step_ids, None)
    }

    /// Reads weight-section tensors (`Master`, `Derived`, `Buffer`) across `step_ids`, optionally filtered by `tensor_class`.
    pub fn read_weights_filtered(
        &self,
        step_ids: &[u64],
        tensor_class: Option<TensorClass>,
    ) -> Result<Vec<(u64, Vec<TensorInput>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        if let Some(tc) = tensor_class {
            if !is_weights_section_class(tc) {
                let mut out = Vec::with_capacity(step_ids.len());
                for &sid in step_ids {
                    if !st.step_to_loc.contains_key(&sid) {
                        return Err(st.missing_restorable_step_err(sid));
                    }
                    out.push((sid, Vec::new()));
                }
                return Ok(out);
            }
        }
        if step_ids.len() <= 1 {
            let mut out = Vec::with_capacity(step_ids.len());
            for &sid in step_ids {
                let (blocks, _) = st.step_blocks(sid)?;
                let weight_blocks: Vec<SegBlockEntry> = blocks
                    .into_iter()
                    .filter(|b| {
                        is_weights_section_class(b.tensor_class)
                            && tensor_class.is_none_or(|tc| b.tensor_class == tc)
                    })
                    .collect();
                let items = if tensor_class.is_none() {
                    st.decode_blocks_sharing_masters(sid, &weight_blocks)?
                } else {
                    // When filtering to a single class (e.g., `Derived`), resolve any matching
                    // `Master` on demand and drop it immediately instead of holding all `Master`s in RAM.
                    weight_blocks
                        .par_iter()
                        .map(|b| {
                            let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                                ChronosError::CorruptBlock(format!(
                                    "unknown tensor_id {}",
                                    b.tensor_id
                                ))
                            })?;
                            let data = st.decode_tensor_chain(sid, b.tensor_id, b.tensor_class)?;
                            Ok(TensorInput {
                                name: schema.name.clone(),
                                tensor_class: schema.tensor_class,
                                dtype: schema.dtype,
                                shape: schema.shape.clone(),
                                data,
                            })
                        })
                        .collect::<Result<Vec<TensorInput>>>()?
                };
                out.push((sid, items));
            }
            return Ok(out);
        }

        type WeightTarget = (usize, u64, usize);
        type WeightGroup = ((u32, TensorClass), Vec<WeightTarget>);
        type DecodedWeightItem = (usize, usize, TensorInput);

        let mut step_skeletons: Vec<(u64, Vec<Option<TensorInput>>)> =
            Vec::with_capacity(step_ids.len());
        let mut by_tensor: BTreeMap<(u32, TensorClass), Vec<WeightTarget>> = BTreeMap::new();
        for (step_idx, &sid) in step_ids.iter().enumerate() {
            let (blocks, _) = st.step_blocks(sid)?;
            let mut w_count = 0usize;
            for b in blocks {
                if !is_weights_section_class(b.tensor_class)
                    || tensor_class.is_some_and(|tc| b.tensor_class != tc)
                {
                    continue;
                }
                let blk_idx = w_count;
                w_count += 1;
                by_tensor
                    .entry((b.tensor_id, b.tensor_class))
                    .or_default()
                    .push((step_idx, sid, blk_idx));
            }
            step_skeletons.push((sid, (0..w_count).map(|_| None).collect()));
        }

        let groups: Vec<WeightGroup> = by_tensor.into_iter().collect();
        let decoded_groups = groups
            .into_par_iter()
            .map(|((tid, tclass), mut targets)| {
                let schema = st.manifest.tensor_by_id(tid).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown tensor_id {tid}"))
                })?;
                targets.sort_by_key(|&(_, sid, _)| sid);
                let mut local_memo: HashMap<(u64, u32, TensorClass), Vec<u8>> = HashMap::new();
                let mut out_items = Vec::with_capacity(targets.len());
                for (step_idx, sid, blk_idx) in targets {
                    let data = st.decode_block_cached(sid, tid, tclass, &mut local_memo)?;
                    local_memo.retain(|&(cached_sid, _, _), _| cached_sid == sid);
                    out_items.push((
                        step_idx,
                        blk_idx,
                        TensorInput {
                            name: schema.name.clone(),
                            tensor_class: schema.tensor_class,
                            dtype: schema.dtype,
                            shape: schema.shape.clone(),
                            data,
                        },
                    ));
                }
                Ok(out_items)
            })
            .collect::<Result<Vec<Vec<DecodedWeightItem>>>>()?;

        for grp in decoded_groups {
            for (step_idx, blk_idx, item) in grp {
                step_skeletons[step_idx].1[blk_idx] = Some(item);
            }
        }

        let mut out = Vec::with_capacity(step_skeletons.len());
        for (sid, slots) in step_skeletons {
            let items = slots
                .into_iter()
                .map(|s| {
                    s.ok_or_else(|| {
                        ChronosError::InvalidState("missing decoded weight tensor slot".to_string())
                    })
                })
                .collect::<Result<Vec<TensorInput>>>()?;
            out.push((sid, items));
        }
        Ok(out)
    }

    /// Reads ONLY `ViewUnit` (`CKVW`) Section 1 data as `f32` arrays without touching `M`, `V`, or exact chains (`US-04`).
    pub fn read_view(
        &self,
        step_ids: Option<&[u64]>,
        tensor_names: Option<&[String]>,
    ) -> Result<Vec<(u64, Vec<ViewOutput>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.view_step_ids(),
        };
        let filter_set: Option<HashSet<&str>> =
            tensor_names.map(|names| names.iter().map(String::as_str).collect());

        let mut memo: HashMap<(u64, u32), Vec<f32>> = HashMap::new();
        let mut out = Vec::with_capacity(target_steps.len());

        for sid in target_steps {
            let (views, _) = st.step_views_any(sid)?;
            let mut step_out = Vec::new();
            for v in views {
                let schema = st.manifest.tensor_by_id(v.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown view tensor_id {}", v.tensor_id))
                })?;
                if let Some(ref fset) = filter_set {
                    if !fset.contains(schema.name.as_str()) {
                        continue;
                    }
                }
                let data = st.decode_view_cached(sid, v.tensor_id, &mut memo)?;
                step_out.push(ViewOutput {
                    name: schema.name.clone(),
                    tensor_id: v.tensor_id,
                    shape: schema.shape.clone(),
                    data,
                });
            }
            out.push((sid, step_out));
        }
        Ok(out)
    }

    /// Reads ONLY `TensorSummary` (`CKSU`) Section 0 records without decompressing any tensor weights or optimizer states (`US-04`).
    #[allow(clippy::type_complexity)]
    pub fn read_summary(
        &self,
        step_ids: Option<&[u64]>,
        tensor_names: Option<&[String]>,
    ) -> Result<Vec<(u64, Vec<(String, TensorSummary)>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.analytics_step_ids(),
        };
        let filter_set: Option<HashSet<&str>> =
            tensor_names.map(|names| names.iter().map(String::as_str).collect());

        let mut seg_summary_cache: HashMap<u32, (u64, Vec<u8>)> = HashMap::new();
        let mut out = Vec::with_capacity(target_steps.len());
        for sid in target_steps {
            let (entries, loc) = st.step_summaries_any(sid)?;
            let mut step_out = Vec::new();
            for se in entries {
                let schema = st.manifest.tensor_by_id(se.tensor_id).ok_or_else(|| {
                    ChronosError::CorruptBlock(format!("unknown summary tensor_id {}", se.tensor_id))
                })?;
                if let Some(ref fset) = filter_set {
                    if !fset.contains(schema.name.as_str()) {
                        continue;
                    }
                }
                let sum = match loc {
                    StepLoc::Segment(seg_id) => {
                        let (sec_off, sec_bytes) = match seg_summary_cache.entry(seg_id) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let seg = st.segments.get(&seg_id).ok_or_else(|| {
                                    ChronosError::InvalidState(format!(
                                        "missing SegmentReader {seg_id}"
                                    ))
                                })?;
                                e.insert(seg.read_summary_section()?)
                            }
                        };
                        let rel_off_u64 = se.file_offset.checked_sub(*sec_off).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary offset precedes Section 0".to_string())
                        })?;
                        let rel_off = usize::try_from(rel_off_u64)
                            .map_err(|_| ChronosError::CorruptBlock("summary offset overflow".to_string()))?;
                        let len = usize::try_from(se.total_len)
                            .map_err(|_| ChronosError::CorruptBlock("summary len overflow".to_string()))?;
                        let end = rel_off.checked_add(len).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary slice end overflow".to_string())
                        })?;
                        let slice = sec_bytes.get(rel_off..end).ok_or_else(|| {
                            ChronosError::CorruptBlock("summary entry outside Section 0".to_string())
                        })?;
                        TensorSummary::decode(slice)?
                    }
                    StepLoc::Wal => {
                        let raw = st.read_entry_bytes(loc, se.file_offset, se.total_len)?;
                        TensorSummary::decode(&raw)?
                    }
                };
                if sum.step_id != sid || sum.tensor_id != se.tensor_id {
                    return Err(ChronosError::CorruptBlock(
                        "TensorSummary identity mismatch vs index".to_string(),
                    ));
                }
                step_out.push((schema.name.clone(), sum));
            }
            out.push((sid, step_out));
        }
        Ok(out)
    }

    /// Reads exact tensor bytes for `(step_id, tensor_name, tensor_class)` over element span `[elem_start, elem_end)`.
    pub fn read_tensor_slice(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        elem_start: u64,
        elem_end: u64,
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let res = st.decode_tensor_slice_state(step_id, tensor_name, tensor_class, elem_start, elem_end)?;
        self.metrics.inc_slices_read();
        Ok(res)
    }

    /// Reads ONLY `SmallRecord` (`CKSM`) entries for `step_id` without decoding tensor blocks.
    pub fn read_small_records(&self, step_id: u64) -> Result<Vec<SmallRecord>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let (small_entries, small_loc) = st.step_smalls(step_id)?;
        let mut small_records = Vec::with_capacity(small_entries.len());
        for se in small_entries {
            let raw_small = st.read_entry_bytes(small_loc, se.file_offset, se.total_len)?;
            let (rec, _) = SmallRecord::decode(&raw_small)?;
            if rec.step_id != step_id || rec.name != se.name {
                return Err(ChronosError::CorruptBlock(
                    "SmallRecord metadata mismatch vs index".to_string(),
                ));
            }
            small_records.push(rec);
        }
        Ok(small_records)
    }

    /// Lists schema metadata for all tensors stored at `step_id` without decoding any payloads.
    pub fn list_step_tensors(&self, step_id: u64) -> Result<Vec<TensorSchema>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let (blocks, _) = st.step_blocks(step_id)?;
        let mut out = Vec::with_capacity(blocks.len());
        for b in blocks {
            let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
            })?;
            out.push(schema.clone());
        }
        Ok(out)
    }

    /// Selectively decodes a specific list of `(tensor_name, tensor_class)` entries at `step_id`
    /// while sharing decoded `Master` blocks across any requested `Derived` entries.
    pub fn read_tensors(
        &self,
        step_id: u64,
        keys: &[(String, TensorClass)],
    ) -> Result<Vec<TensorInput>> {
        self.wait_async()?;
        if keys.is_empty() {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            if !st.step_to_loc.contains_key(&step_id) {
                return Err(st.missing_restorable_step_err(step_id));
            }
            return Ok(Vec::new());
        }
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let (blocks, _) = st.step_blocks(step_id)?;
        let mut by_key: HashMap<(&str, TensorClass), &SegBlockEntry> =
            HashMap::with_capacity(blocks.len());
        for b in &blocks {
            let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", b.tensor_id))
            })?;
            by_key.insert((schema.name.as_str(), b.tensor_class), b);
        }

        let mut unique_blocks: Vec<SegBlockEntry> = Vec::with_capacity(keys.len());
        let mut unique_pos: HashMap<(&str, TensorClass), usize> = HashMap::with_capacity(keys.len());
        let mut order_indices: Vec<usize> = Vec::with_capacity(keys.len());

        for (name, tc) in keys {
            let key = (name.as_str(), *tc);
            if let Some(&pos) = unique_pos.get(&key) {
                order_indices.push(pos);
            } else {
                let entry = by_key.get(&key).ok_or_else(|| {
                    ChronosError::InvalidState(format!(
                        "tensor ({name:?}, {tc:?}) not found at step {step_id}"
                    ))
                })?;
                let pos = unique_blocks.len();
                unique_blocks.push((*entry).clone());
                unique_pos.insert(key, pos);
                order_indices.push(pos);
            }
        }

        let decoded = st.decode_blocks_sharing_masters(step_id, &unique_blocks)?;
        let mut out = Vec::with_capacity(keys.len());
        for pos in order_indices {
            out.push(decoded[pos].clone());
        }
        Ok(out)
    }

    /// Reads an arbitrary N-D row-major sub-box `[offsets[d] .. offsets[d] + lengths[d])` for
    /// `(step_id, tensor_name, tensor_class)` in a single chunk-selective forest pass.
    pub fn read_tensor_nd_slice(
        &self,
        step_id: u64,
        tensor_name: &str,
        tensor_class: TensorClass,
        offsets: &[u64],
        lengths: &[u64],
    ) -> Result<(DType, Vec<u64>, Vec<u8>)> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let res = st.decode_tensor_nd_slice_state(
            step_id,
            tensor_name,
            tensor_class,
            offsets,
            lengths,
        )?;
        self.metrics.inc_slices_read();
        Ok(res)
    }

    /// Reads exact bit-identical trajectory of a single `(tensor_name, tensor_class)` across `step_ids`.
    #[allow(clippy::type_complexity)]
    pub fn read_tensor_trajectory(
        &self,
        tensor_name: &str,
        tensor_class: TensorClass,
        step_ids: Option<&[u64]>,
    ) -> Result<Vec<(u64, DType, Vec<u64>, Vec<u8>)>> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let target_steps: Vec<u64> = match step_ids {
            Some(s) => s.to_vec(),
            None => st.step_ids(),
        };

        let mut present: Vec<(u64, u32, DType, Vec<u64>)> = Vec::new();
        for sid in target_steps {
            let (blocks, _) = st.step_blocks(sid)?;
            for b in blocks {
                if b.tensor_class != tensor_class {
                    continue;
                }
                let Some(schema) = st.manifest.tensor_by_id(b.tensor_id) else {
                    continue;
                };
                if schema.name != tensor_name {
                    continue;
                }
                present.push((sid, b.tensor_id, schema.dtype, schema.shape.clone()));
                break;
            }
        }
        if present.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::with_capacity(present.len());
        let mut idx = 0usize;
        while idx < present.len() {
            let dt = present[idx].2;
            let sh = &present[idx].3;
            let mut end = idx + 1;
            while end < present.len() && present[end].2 == dt && &present[end].3 == sh {
                end += 1;
            }
            let run = &present[idx..end];
            let run_sids: Vec<u64> = run.iter().map(|r| r.0).collect();
            let plan = st.build_tensor_forest_plan(tensor_name, tensor_class, &run_sids, None)?;
            match plan {
                TensorForestPlan::Empty { dtype, shape } => {
                    for (sid, _, _, _) in run {
                        out.push((*sid, dtype, shape.clone(), Vec::new()));
                    }
                }
                TensorForestPlan::Fallback { dtype, shape, targets } => {
                    let mut memo = HashMap::new();
                    for ((sid, _, _, _), &(_, tid, tc)) in run.iter().zip(targets.iter()) {
                        let bytes = st.decode_block_cached(*sid, tid, tc, &mut memo)?;
                        out.push((*sid, dtype, shape.clone(), bytes));
                    }
                }
                chunked @ TensorForestPlan::Chunked { .. } => {
                    let TensorForestPlan::Chunked {
                        dtype,
                        ref shape,
                        ref chunk_elem_counts,
                        ref chunk_elem_starts,
                        ref nodes,
                        n_targets,
                        ..
                    } = chunked
                    else {
                        unreachable!();
                    };
                    let elem_size = dtype.byte_size();
                    let n_chunks = chunk_elem_counts.len();
                    let mut chunk_byte_starts = Vec::with_capacity(n_chunks + 1);
                    let mut total_bytes = 0usize;
                    for &c in chunk_elem_counts {
                        chunk_byte_starts.push(total_bytes);
                        total_bytes = total_bytes
                            .checked_add((c as usize).saturating_mul(elem_size))
                            .ok_or_else(|| {
                                ChronosError::CorruptBlock(
                                    "trajectory byte length overflow".to_string(),
                                )
                            })?;
                    }
                    chunk_byte_starts.push(total_bytes);

                    let mut run_bufs: Vec<Vec<u8>> =
                        (0..n_targets).map(|_| vec![0u8; total_bytes]).collect();
                    let batch_chunks =
                        chunked.adaptive_batch_chunks(FOREST_BATCH_PREFETCH_BUDGET_BYTES);

                    for batch_start in (0..n_chunks).step_by(batch_chunks) {
                        let batch_end = (batch_start + batch_chunks).min(n_chunks);
                        // 1) Prefetch 1 contiguous `pread64` per node on the calling thread (`0` syscalls inside Rayon).
                        let node_spans = chunked.prefetch_batch_spans(batch_start, batch_end)?;

                        // 2) Partition each target's pre-allocated output slice into disjoint per-chunk `&mut [u8]`
                        //    slices in 100% safe Rust so Rayon threads write directly in place with zero per-chunk Vec mallocs.
                        let batch_byte_start = chunk_byte_starts[batch_start];
                        let batch_byte_end = chunk_byte_starts[batch_end];
                        let mut target_tails: Vec<&mut [u8]> = run_bufs
                            .iter_mut()
                            .map(|buf| &mut buf[batch_byte_start..batch_byte_end])
                            .collect();
                        let mut per_chunk_dsts: Vec<Vec<&mut [u8]>> =
                            Vec::with_capacity(batch_end - batch_start);
                        for c_idx in batch_start..batch_end {
                            let c_bytes =
                                chunk_byte_starts[c_idx + 1] - chunk_byte_starts[c_idx];
                            let mut dsts = Vec::with_capacity(n_targets);
                            for tail in &mut target_tails {
                                let (head, rest) = std::mem::take(tail).split_at_mut(c_bytes);
                                dsts.push(head);
                                *tail = rest;
                            }
                            per_chunk_dsts.push(dsts);
                        }

                        let decode_chunk_into =
                            |(c_idx, mut dsts): (usize, Vec<&mut [u8]>)| -> Result<()> {
                                let c_start = chunk_elem_starts[c_idx];
                                let mut seen = vec![false; n_targets];
                                let mut hits = 0usize;
                                chunked.decode_chunk_forest_from_spans(
                                    c_idx,
                                    &node_spans,
                                    None,
                                    |tb, raw_buf| {
                                        let t_idx = tb.target_idx();
                                        let dst = &mut *dsts[t_idx];
                                        match tb {
                                            TargetBinding::Direct { .. } => {
                                                dst.copy_from_slice(raw_buf);
                                            }
                                            TargetBinding::DerivedRne { parsed, .. } => {
                                                materialize_derived_chunk_into(
                                                    raw_buf, c_start, parsed, dst,
                                                );
                                            }
                                        }
                                        if !std::mem::replace(&mut seen[t_idx], true) {
                                            hits += 1;
                                        }
                                        Ok(())
                                    },
                                )?;
                                if hits != n_targets {
                                    return Err(ChronosError::CorruptBlock(
                                        "missing target piece in forest trajectory".to_string(),
                                    ));
                                }
                                Ok(())
                            };

                        if batch_end - batch_start > 1 {
                            (batch_start..batch_end)
                                .into_par_iter()
                                .zip(per_chunk_dsts.into_par_iter())
                                .try_for_each(decode_chunk_into)?;
                        } else {
                            for pair in (batch_start..batch_end).zip(per_chunk_dsts) {
                                decode_chunk_into(pair)?;
                            }
                        }
                    }

                    st.metrics.add_blocks_decoded(nodes.len() as u64);
                    for ((sid, _, _, _), buf) in run.iter().zip(run_bufs) {
                        out.push((*sid, dtype, shape.clone(), buf));
                    }
                }
            }
            idx = end;
        }
        Ok(out)
    }

    /// Runs full end-to-end cryptographic/checksum integrity verification (`CRC32C` + `xxh3_64`) across all segments, manifest, and WAL (`US-07`).
    pub fn verify(&self) -> Result<VerifyReport> {
        self.wait_async()?;
        let _ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;

        // Re-validate manifest.bin and WAL strictly on disk
        let _disk_manifest = SeriesManifest::load_strict(&self.dir)?;
        let wal_path = self.dir.join(WAL_FILENAME);
        let _ = scan_wal(&wal_path, false)?;

        let mut verified_summaries = 0usize;
        let mut verified_views = 0usize;
        let mut verified_blocks = 0usize;
        let mut verified_smalls = 0usize;
        let mut block_memo = HashMap::new();
        let mut view_memo = HashMap::new();

        // Re-validate segment footers/indices and tier invariants across all segments
        let tier_by_seg: HashMap<u32, SegmentTierState> = st
            .manifest
            .segments
            .iter()
            .map(|m| (m.segment_id, m.tier_state))
            .collect();
        for (&seg_id, seg) in &st.segments {
            let reopened = SegmentReader::open(seg.path(), seg_id)?;
            if tier_by_seg.get(&seg_id) == Some(&SegmentTierState::AnalyticsOnly)
                && (!reopened.index().blocks.is_empty() || !reopened.index().smalls.is_empty())
            {
                return Err(ChronosError::CorruptBlock(format!(
                    "AnalyticsOnly segment {seg_id} contains exact blocks or small records"
                )));
            }
        }

        let all_analytics_steps = st.analytics_step_ids();
        for &sid in &all_analytics_steps {
            let (sums, sum_loc) = st.step_summaries_any(sid)?;
            for su in sums {
                let raw = st.read_entry_bytes(sum_loc, su.file_offset, su.total_len)?;
                let decoded = TensorSummary::decode(&raw)?;
                if decoded.step_id != sid || decoded.tensor_id != su.tensor_id {
                    return Err(ChronosError::CorruptBlock(
                        "TensorSummary verification mismatch".to_string(),
                    ));
                }
                verified_summaries += 1;
            }

            if let Ok((views, _)) = st.step_views_any(sid) {
                for v in views {
                    let _ = st.decode_view_cached(sid, v.tensor_id, &mut view_memo)?;
                    verified_views += 1;
                }
            }

            if st.step_to_loc.contains_key(&sid) {
                let (blocks, _) = st.step_blocks(sid)?;
                block_memo.clear();
                for b in blocks {
                    let _ =
                        st.decode_block_cached(sid, b.tensor_id, b.tensor_class, &mut block_memo)?;
                    verified_blocks += 1;
                }
                block_memo.clear();

                let (smalls, small_loc) = st.step_smalls(sid)?;
                for sm in smalls {
                    let raw = st.read_entry_bytes(small_loc, sm.file_offset, sm.total_len)?;
                    let (rec, _) = SmallRecord::decode(&raw)?;
                    if rec.step_id != sid || rec.name != sm.name {
                        return Err(ChronosError::CorruptBlock(
                            "SmallRecord verification mismatch".to_string(),
                        ));
                    }
                    verified_smalls += 1;
                }
            }
        }

        Ok(VerifyReport {
            n_segments: st.segments.len(),
            n_wal_steps: st.wal_steps.len(),
            n_steps: all_analytics_steps.len(),
            verified_summaries,
            verified_views,
            verified_blocks,
            verified_smalls,
        })
    }

    /// Returns exact byte accounting per section (`SUMMARY`, `VIEW`, `WEIGHTS`, `OPTIMIZER`, `SMALL`), WAL, indices, and manifest.
    pub fn storage_breakdown(&self) -> Result<StorageBreakdown> {
        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;
        let mut summary_bytes = 0u64;
        let mut view_bytes = 0u64;
        let mut weights_bytes = 0u64;
        let mut optimizer_bytes = 0u64;
        let mut small_bytes = 0u64;
        let mut index_and_footer_bytes = 0u64;

        for seg in st.segments.values() {
            let spans = seg.index().section_spans;
            summary_bytes += spans[SEC_SUMMARY].1;
            view_bytes += spans[SEC_VIEW].1;
            weights_bytes += spans[SEC_WEIGHTS].1;
            optimizer_bytes += spans[SEC_OPTIMIZER].1;
            small_bytes += spans[SEC_SMALL].1;
            let data_total: u64 = spans.iter().map(|s| s.1).sum();
            index_and_footer_bytes += seg.file_len().saturating_sub(data_total);
        }

        let wal_path = self.dir.join(WAL_FILENAME);
        let wal_bytes = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
        let manifest_bytes = fs::metadata(SeriesManifest::manifest_path(&self.dir))
            .map(|m| m.len())
            .unwrap_or(0);
        let total_bytes = summary_bytes
            + view_bytes
            + weights_bytes
            + optimizer_bytes
            + small_bytes
            + index_and_footer_bytes
            + wal_bytes
            + manifest_bytes;

        Ok(StorageBreakdown {
            summary_bytes,
            view_bytes,
            weights_bytes,
            optimizer_bytes,
            small_bytes,
            wal_bytes,
            index_and_footer_bytes,
            manifest_bytes,
            total_bytes,
        })
    }

    /// Inspects exact block metadata across all segments and WAL (helpful for tests and telemetry).
    pub fn inspect_blocks(&self) -> Vec<(u64, u32, TensorClass, PredMode, u8, u64)> {
        let _ = self.wait_until_idle();
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for &sid in &st.step_ids() {
            if let Ok((blocks, _)) = st.step_blocks(sid) {
                for b in blocks {
                    out.push((
                        b.step_id,
                        b.tensor_id,
                        b.tensor_class,
                        b.pred_mode,
                        b.chain_depth,
                        b.ref_step_id,
                    ));
                }
            }
        }
        out
    }

    /// Inspects `ViewUnit` metadata `(step_id, tensor_id, ref_step_id)` across all segments and WAL.
    pub fn inspect_views(&self) -> Vec<(u64, u32, u64)> {
        let _ = self.wait_until_idle();
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for &sid in &st.view_step_ids() {
            if let Ok((views, _)) = st.step_views_any(sid) {
                for v in views {
                    out.push((v.step_id, v.tensor_id, v.ref_step_id));
                }
            }
        }
        out
    }

    /// Lists distinct `step_id`s currently residing in uncommitted-to-segment `wal.log`.
    #[must_use]
    pub fn wal_step_ids(&self) -> Vec<u64> {
        let _ = self.wait_until_idle();
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .wal_steps
            .keys()
            .copied()
            .collect()
    }
}

/// Converts a non-empty row-major N-D sub-box `[offsets[d]..offsets[d]+lengths[d])` into
/// sorted, coalesced 1D flat element intervals `[start, end)`.
fn compute_nd_flat_intervals(
    shape: &[u64],
    offsets: &[u64],
    lengths: &[u64],
) -> Result<Vec<(u64, u64)>> {
    let nd = shape.len();
    let mut inner_run: u64 = 1;
    let mut stride_dim = nd;
    while stride_dim > 0
        && offsets[stride_dim - 1] == 0
        && lengths[stride_dim - 1] == shape[stride_dim - 1]
    {
        inner_run = inner_run
            .checked_mul(shape[stride_dim - 1])
            .ok_or_else(|| ChronosError::CorruptBlock("N-D stride overflow".to_string()))?;
        stride_dim -= 1;
    }

    if stride_dim == 0 {
        return Ok(vec![(0, inner_run)]);
    }

    let last_partial_dim = stride_dim - 1;
    let run_elems = lengths[last_partial_dim]
        .checked_mul(inner_run)
        .ok_or_else(|| ChronosError::CorruptBlock("N-D run_elems overflow".to_string()))?;

    // Compute row-major strides for dimensions 0..=last_partial_dim.
    let mut dim_strides = vec![0u64; stride_dim];
    dim_strides[last_partial_dim] = inner_run;
    for d in (0..last_partial_dim).rev() {
        dim_strides[d] = dim_strides[d + 1]
            .checked_mul(shape[d + 1])
            .ok_or_else(|| ChronosError::CorruptBlock("N-D dim stride overflow".to_string()))?;
    }

    let outer_dims = last_partial_dim;
    let mut n_intervals: usize = 1;
    for &len in lengths.iter().take(outer_dims) {
        let len_u = usize::try_from(len).map_err(|_| {
            ChronosError::CorruptBlock("N-D outer dim length overflows usize".to_string())
        })?;
        n_intervals = n_intervals.checked_mul(len_u).ok_or_else(|| {
            ChronosError::CorruptBlock("N-D interval count overflows usize".to_string())
        })?;
    }

    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(n_intervals);
    let mut outer_idx = vec![0u64; outer_dims];
    let last_off_bytes = offsets[last_partial_dim]
        .checked_mul(inner_run)
        .ok_or_else(|| ChronosError::CorruptBlock("N-D offset overflow".to_string()))?;

    for _ in 0..n_intervals {
        let mut flat_start = last_off_bytes;
        for d in 0..outer_dims {
            let coord = offsets[d] + outer_idx[d];
            flat_start = flat_start
                .checked_add(coord * dim_strides[d])
                .ok_or_else(|| ChronosError::CorruptBlock("N-D flat_start overflow".to_string()))?;
        }
        let flat_end = flat_start
            .checked_add(run_elems)
            .ok_or_else(|| ChronosError::CorruptBlock("N-D flat_end overflow".to_string()))?;
        if let Some(prev) = intervals.last_mut() {
            if prev.1 == flat_start {
                prev.1 = flat_end;
            } else {
                intervals.push((flat_start, flat_end));
            }
        } else {
            intervals.push((flat_start, flat_end));
        }

        for d in (0..outer_dims).rev() {
            outer_idx[d] += 1;
            if outer_idx[d] < lengths[d] {
                break;
            }
            outer_idx[d] = 0;
        }
    }

    Ok(intervals)
}
