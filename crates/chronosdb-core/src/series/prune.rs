//! Checkpoint rotation / pruning, O(1) zero-rebase online batch tiering, and segment compaction.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::sync::Arc;

use crate::block::{encode_block, EncodeConfig};
use crate::error::{ChronosError, Result};
use crate::manifest::SegmentMeta;
use crate::segment::{
    is_weights_section_class, sync_dir, CompactedSegmentWriter, SegBlockEntry, SegSummaryEntry,
    SegViewEntry, SegmentReader,
};
use crate::types::{PredMode, SegmentTierState, BATCH_ID_UNPARTITIONED};
use crate::view::encode_view_unit;

use super::{PruneReport, SeriesStore, StepLoc, WriteState};

impl SeriesStore {
    /// Rotates/prunes checkpoints keeping only `keep_step_ids`, rebasing any broken delta chains
    /// into standalone keyframes (`PredMode::None`), rewriting affected segments atomically, and
    /// unlinking obsolete segment files to reclaim NVMe space (`B6` GC/Rotation).
    pub fn prune_steps(&self, keep_step_ids: &[u64]) -> Result<PruneReport> {
        if keep_step_ids.is_empty() {
            return Err(ChronosError::InvalidState(
                "prune_steps requires at least one step_id to keep".to_string(),
            ));
        }
        self.wait_async()?;
        let mut ws = self.write_state.lock().map_err(|_| {
            ChronosError::InvalidState("write_state mutex poisoned".to_string())
        })?;
        // Flush any uncommitted WAL steps so every step resides in an immutable segment.
        self.flush_with_write_state(&mut ws)?;

        let keep_set: BTreeSet<u64> = keep_step_ids.iter().copied().collect();
        let (
            untouched_metas,
            affected_seg_ids,
            affected_old_bytes,
            affected_kept_steps,
            total_steps_before,
            segment_steps,
            mut next_manifest,
            old_paths,
        ) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for &sid in &keep_set {
                if !st.step_to_loc.contains_key(&sid) {
                    if st.analytics_only_locs.contains_key(&sid) {
                        return Err(st.missing_restorable_step_err(sid));
                    }
                    return Err(ChronosError::InvalidState(format!(
                        "prune_steps: step_id {sid} does not exist in series"
                    )));
                }
            }
            if keep_set.len() == st.step_to_loc.len() {
                return Ok(PruneReport {
                    kept_steps: keep_set.len(),
                    removed_steps: 0,
                    rebased_blocks: 0,
                    rebased_views: 0,
                    rewritten_segments: 0,
                    removed_segments: 0,
                    bytes_rewritten: 0,
                    bytes_reclaimed: 0,
                });
            }

            let mut seg_has_steps: HashMap<u32, Vec<u64>> = HashMap::new();
            for (&sid, &loc) in &st.step_to_loc {
                if let StepLoc::Segment(seg_id) = loc {
                    seg_has_steps.entry(seg_id).or_default().push(sid);
                }
            }

            let mut affected_seg_set: BTreeSet<u32> = BTreeSet::new();
            for (&seg_id, seg) in &st.segments {
                let steps_in_seg = seg_has_steps.get(&seg_id).map(Vec::as_slice).unwrap_or(&[]);
                let has_deleted = steps_in_seg.iter().any(|sid| !keep_set.contains(sid));
                let has_broken_block = seg.index().blocks.iter().any(|b| {
                    keep_set.contains(&b.step_id)
                        && b.pred_mode != PredMode::None
                        && !keep_set.contains(&b.ref_step_id)
                });
                let has_broken_view = seg.index().views.iter().any(|v| {
                    keep_set.contains(&v.step_id)
                        && v.ref_step_id != u64::MAX
                        && !keep_set.contains(&v.ref_step_id)
                });
                if has_deleted || has_broken_block || has_broken_view {
                    affected_seg_set.insert(seg_id);
                }
            }

            let mut untouched = Vec::new();
            let mut old_affected_bytes = 0u64;
            let mut old_paths = Vec::new();
            for meta in &st.manifest.segments {
                if affected_seg_set.contains(&meta.segment_id) {
                    old_affected_bytes += meta.file_len;
                    if let Some(seg) = st.segments.get(&meta.segment_id) {
                        old_paths.push(seg.path().to_path_buf());
                    }
                } else {
                    untouched.push(meta.clone());
                }
            }

            let mut kept_in_affected: Vec<u64> = Vec::new();
            for &sid in &keep_set {
                if let Some(StepLoc::Segment(seg_id)) = st.step_to_loc.get(&sid) {
                    if affected_seg_set.contains(seg_id) {
                        kept_in_affected.push(sid);
                    }
                }
            }

            (
                untouched,
                affected_seg_set,
                old_affected_bytes,
                kept_in_affected,
                st.step_to_loc.len(),
                st.manifest.segment_steps.max(1) as usize,
                st.manifest.clone(),
                old_paths,
            )
        };

        let mut new_metas: Vec<SegmentMeta> = Vec::new();
        let mut new_readers: Vec<(u32, Arc<SegmentReader>)> = Vec::new();
        let mut rebased_blocks = 0usize;
        let mut rebased_views = 0usize;
        let mut bytes_rewritten = 0u64;
        let mut next_seg_id = next_manifest.next_segment_id();

        if !affected_kept_steps.is_empty() {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            let seg_batch_by_id: HashMap<u32, u64> = st
                .manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.batch_id))
                .collect();
            for chunk in affected_kept_steps.chunks(segment_steps) {
                let seg_id = next_seg_id;
                next_seg_id = next_seg_id.checked_add(1).ok_or_else(|| {
                    ChronosError::InvalidState("segment_id space exhausted".to_string())
                })?;
                let mut writer = CompactedSegmentWriter::create(&self.dir, seg_id)?;

                // Section 0: SUMMARY
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut sums = src_seg.step_summaries(sid);
                    sums.sort_by_key(|s| s.tensor_id);
                    for s in sums {
                        writer.copy_summary(src_seg.file(), s)?;
                    }
                }

                // Section 1: WEIGHTS (`Master`, `Derived`, `Buffer`) & Section 2: OPTIMIZER (`M`, `V`)
                for want_weights in [true, false] {
                    for &sid in chunk {
                        let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                            unreachable!();
                        };
                        let src_seg = &st.segments[&src_seg_id];
                        let mut blocks: Vec<&SegBlockEntry> = src_seg
                            .step_blocks(sid)
                            .into_iter()
                            .filter(|b| is_weights_section_class(b.tensor_class) == want_weights)
                            .collect();
                        blocks.sort_by_key(|b| (b.tensor_id, b.tensor_class));
                        for b in blocks {
                            if b.pred_mode == PredMode::None || keep_set.contains(&b.ref_step_id) {
                                writer.copy_block(src_seg.file(), b)?;
                            } else {
                                let schema = st.manifest.tensor_by_id(b.tensor_id).ok_or_else(|| {
                                    ChronosError::CorruptBlock(format!(
                                        "unknown tensor_id {}",
                                        b.tensor_id
                                    ))
                                })?;
                                let raw =
                                    st.decode_tensor_chain(sid, b.tensor_id, b.tensor_class)?;
                                let cfg = EncodeConfig::baseline(
                                    b.tensor_id,
                                    sid,
                                    b.tensor_class,
                                    schema.dtype,
                                    i32::from(st.manifest.exact_zstd_level),
                                );
                                let kf_bytes = encode_block(&raw, None, &cfg, None)?;
                                writer.write_block_bytes(
                                    sid,
                                    b.tensor_id,
                                    b.tensor_class,
                                    PredMode::None,
                                    0,
                                    0,
                                    &kf_bytes,
                                )?;
                                rebased_blocks += 1;
                            }
                        }
                    }
                }

                // Section 3: VIEW (rebase broken views into standalone keyframes)
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut views = src_seg.step_views(sid);
                    views.sort_by_key(|v| v.tensor_id);
                    for v in views {
                        if v.ref_step_id == u64::MAX || keep_set.contains(&v.ref_step_id) {
                            writer.copy_view(src_seg.file(), v)?;
                        } else {
                            let schema = st.manifest.tensor_by_id(v.tensor_id).ok_or_else(|| {
                                ChronosError::CorruptBlock(format!("unknown tensor_id {}", v.tensor_id))
                            })?;
                            let raw = st.decode_tensor_chain(sid, v.tensor_id, schema.tensor_class)?;
                            let (unit_bytes, _) = encode_view_unit(
                                v.tensor_id,
                                sid,
                                None,
                                &raw,
                                schema.dtype,
                                None,
                                &st.manifest.view_config,
                            )?;
                            writer.write_view_bytes(sid, v.tensor_id, u64::MAX, &unit_bytes)?;
                            rebased_views += 1;
                        }
                    }
                }

                // Section 4: SMALL
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let src_seg = &st.segments[&src_seg_id];
                    let mut smalls = src_seg.step_smalls(sid);
                    smalls.sort_by(|a, b| a.name.cmp(&b.name));
                    for s in smalls {
                        writer.copy_small(src_seg.file(), s)?;
                    }
                }

                let mut common_batch_id: Option<u64> = None;
                for &sid in chunk {
                    let StepLoc::Segment(src_seg_id) = st.step_to_loc[&sid] else {
                        unreachable!();
                    };
                    let bid = seg_batch_by_id
                        .get(&src_seg_id)
                        .copied()
                        .unwrap_or(BATCH_ID_UNPARTITIONED);
                    common_batch_id = match common_batch_id {
                        None => Some(bid),
                        Some(prev) if prev == bid => Some(prev),
                        Some(_) => Some(BATCH_ID_UNPARTITIONED),
                    };
                }
                let out_batch_id = common_batch_id.unwrap_or(BATCH_ID_UNPARTITIONED);

                let first_step = *chunk.first().unwrap();
                let last_step = *chunk.last().unwrap();
                let (meta, reader) = writer.finish(
                    first_step,
                    last_step,
                    chunk.len() as u32,
                    out_batch_id,
                    SegmentTierState::Full,
                )?;
                bytes_rewritten += meta.file_len;
                new_readers.push((meta.segment_id, Arc::new(reader)));
                new_metas.push(meta);
            }
        }

        let prev_batch_len = ws.batch_step_set.len();
        ws.batch_step_set.retain(|sid| keep_set.contains(sid));
        if ws.steps_in_batch > 0
            && (ws.batch_step_set.len() != prev_batch_len
                || !keep_set.contains(&ws.batch_anchor_step_id))
        {
            ws.force_next_batch_reset = true;
            ws.ema_needs_reseed = true;
        }
        let mut combined_metas = untouched_metas;
        combined_metas.extend(new_metas.iter().cloned());
        combined_metas.sort_by_key(|m| (m.first_step, m.segment_id));
        next_manifest.segments = combined_metas;
        ws.sync_batch_state_to_manifest(&mut next_manifest);
        next_manifest.save_atomic(&self.dir)?;

        let mut retired_readers = Vec::new();
        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            for seg_id in &affected_seg_ids {
                if let Some(old_r) = st.segments.remove(seg_id) {
                    retired_readers.push(old_r);
                }
            }
            for (seg_id, reader) in new_readers {
                st.segments.insert(seg_id, reader);
            }
            st.rebuild_step_maps()?;
            ws.prev_v_hist.clear();
            ws.prev_nonfinite.clear();
            ws.pending_summary_rehydrate_step = st.analytics_step_ids().last().copied();
            ws.reset_volatile_caches(&st);
            self.metrics.set_cache_used_bytes(
                ws.exact_prev_cache.used_bytes() as u64,
                ws.view_prev_cache.used_bytes() as u64,
            );
        }
        drop(retired_readers);

        for old_path in old_paths {
            let _ = fs::remove_file(&old_path);
        }
        sync_dir(&self.dir);

        Ok(PruneReport {
            kept_steps: keep_set.len(),
            removed_steps: total_steps_before.saturating_sub(keep_set.len()),
            rebased_blocks,
            rebased_views,
            rewritten_segments: new_metas.len(),
            removed_segments: affected_seg_ids.len(),
            bytes_rewritten,
            bytes_reclaimed: affected_old_bytes.saturating_sub(bytes_rewritten),
        })
    }

    /// Consolidates closed, partitioned online batches (`b_old < current_batch_id`, `b_old != u64::MAX`)
    /// into single `AnalyticsOnly` segments in `O(1)` with **zero block/view rebasing** once strictly
    /// newer `Full` steps cover `>= auto_prune_keep_steps`.
    pub(super) fn auto_prune_closed_batches(&self, ws: &mut WriteState) -> Result<PruneReport> {
        let Some(keep_steps_u32) = ws.config.auto_prune_keep_steps else {
            return Ok(PruneReport {
                kept_steps: 0,
                removed_steps: 0,
                rebased_blocks: 0,
                rebased_views: 0,
                rewritten_segments: 0,
                removed_segments: 0,
                bytes_rewritten: 0,
                bytes_reclaimed: 0,
            });
        };
        let keep_steps = keep_steps_u32.max(1) as usize;
        let keep_views = ws.config.auto_prune_keep_views;
        let active_batch_id = ws.current_batch_id;

        type BatchPlan = (u64, Vec<SegmentMeta>, BTreeSet<u64>);

        let (
            batches_to_tier,
            untouched_metas,
            old_affected_seg_ids,
            old_affected_bytes,
            old_paths,
            mut next_manifest,
            total_full_before,
        ) = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;

            // Group flushed `Full` partitioned segments for closed batches (`batch_id < active_batch_id`).
            let mut closed_batches: BTreeMap<u64, Vec<SegmentMeta>> = BTreeMap::new();
            let mut full_steps_by_batch: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
            let mut unpartitioned_full_steps: BTreeSet<u64> = BTreeSet::new();

            for meta in &st.manifest.segments {
                if meta.tier_state != SegmentTierState::Full {
                    continue;
                }
                let Some(seg) = st.segments.get(&meta.segment_id) else {
                    continue;
                };
                let seg_sids = seg.index().step_ids();
                if meta.batch_id == BATCH_ID_UNPARTITIONED {
                    unpartitioned_full_steps.extend(seg_sids);
                } else {
                    full_steps_by_batch
                        .entry(meta.batch_id)
                        .or_default()
                        .extend(seg_sids);
                    if meta.batch_id < active_batch_id {
                        closed_batches
                            .entry(meta.batch_id)
                            .or_default()
                            .push(meta.clone());
                    }
                }
            }
            for wstep in st.wal_steps.values() {
                if wstep.batch_meta.batch_id == BATCH_ID_UNPARTITIONED {
                    unpartitioned_full_steps.insert(wstep.step_id);
                } else {
                    full_steps_by_batch
                        .entry(wstep.batch_meta.batch_id)
                        .or_default()
                        .insert(wstep.step_id);
                    // Defensive invariant: if WAL still contains steps of `b_old`, it is not closed.
                    closed_batches.remove(&wstep.batch_meta.batch_id);
                }
            }

            if closed_batches.is_empty() {
                return Ok(PruneReport {
                    kept_steps: st.step_to_loc.len(),
                    removed_steps: 0,
                    rebased_blocks: 0,
                    rebased_views: 0,
                    rewritten_segments: 0,
                    removed_segments: 0,
                    bytes_rewritten: 0,
                    bytes_reclaimed: 0,
                });
            }

            let mut selected: Vec<BatchPlan> = Vec::new();
            let mut selected_seg_ids: BTreeSet<u32> = BTreeSet::new();
            let mut selected_steps: HashSet<u64> = HashSet::new();

            for (b_old, seg_metas) in closed_batches {
                let b_steps = full_steps_by_batch
                    .get(&b_old)
                    .cloned()
                    .unwrap_or_default();
                let max_b_step = b_steps.iter().next_back().copied().unwrap_or(0);

                // Count strictly newer `Full` steps across all batches `> b_old` (plus any unpartitioned steps `> max_b_step`).
                let mut newer_full_count: usize = full_steps_by_batch
                    .range((std::ops::Bound::Excluded(b_old), std::ops::Bound::Unbounded))
                    .map(|(_, sids)| sids.len())
                    .sum();
                newer_full_count += unpartitioned_full_steps
                    .range((std::ops::Bound::Excluded(max_b_step), std::ops::Bound::Unbounded))
                    .count();

                if newer_full_count < keep_steps {
                    break;
                }

                // Defense-in-depth verification: confirm zero incoming delta/view references from outside `b_old`
                // and earlier selected batches so `rebased_blocks == 0` is strictly upheld.
                let mut has_incoming_ref = false;
                for (&other_seg_id, other_seg) in &st.segments {
                    if selected_seg_ids.contains(&other_seg_id)
                        || seg_metas.iter().any(|m| m.segment_id == other_seg_id)
                    {
                        continue;
                    }
                    if other_seg.index().blocks.iter().any(|b| {
                        b.pred_mode != PredMode::None
                            && (b_steps.contains(&b.ref_step_id)
                                || selected_steps.contains(&b.ref_step_id))
                    }) || other_seg.index().views.iter().any(|v| {
                        v.ref_step_id != u64::MAX
                            && (b_steps.contains(&v.ref_step_id)
                                || selected_steps.contains(&v.ref_step_id))
                    }) {
                        has_incoming_ref = true;
                        break;
                    }
                }
                if !has_incoming_ref {
                    for wstep in st.wal_steps.values() {
                        if wstep.blocks.iter().any(|b| {
                            b.pred_mode != PredMode::None
                                && (b_steps.contains(&b.ref_step_id)
                                    || selected_steps.contains(&b.ref_step_id))
                        }) || wstep.views.iter().any(|v| {
                            v.ref_step_id != u64::MAX
                                && (b_steps.contains(&v.ref_step_id)
                                    || selected_steps.contains(&v.ref_step_id))
                        }) {
                            has_incoming_ref = true;
                            break;
                        }
                    }
                }
                if has_incoming_ref {
                    continue;
                }

                for m in &seg_metas {
                    selected_seg_ids.insert(m.segment_id);
                }
                selected_steps.extend(b_steps.iter().copied());
                selected.push((b_old, seg_metas, b_steps));
            }

            if selected.is_empty() {
                return Ok(PruneReport {
                    kept_steps: st.step_to_loc.len(),
                    removed_steps: 0,
                    rebased_blocks: 0,
                    rebased_views: 0,
                    rewritten_segments: 0,
                    removed_segments: 0,
                    bytes_rewritten: 0,
                    bytes_reclaimed: 0,
                });
            }

            let mut untouched = Vec::new();
            let mut old_bytes = 0u64;
            let mut paths = Vec::new();
            for meta in &st.manifest.segments {
                if selected_seg_ids.contains(&meta.segment_id) {
                    old_bytes += meta.file_len;
                    if let Some(seg) = st.segments.get(&meta.segment_id) {
                        paths.push(seg.path().to_path_buf());
                    }
                } else {
                    untouched.push(meta.clone());
                }
            }

            (
                selected,
                untouched,
                selected_seg_ids,
                old_bytes,
                paths,
                st.manifest.clone(),
                st.step_to_loc.len(),
            )
        };

        let mut new_metas: Vec<SegmentMeta> = Vec::new();
        let mut new_readers: Vec<(u32, Arc<SegmentReader>)> = Vec::new();
        let mut empty_analytics_added: Vec<u64> = Vec::new();
        let mut removed_steps = 0usize;
        let mut bytes_rewritten = 0u64;
        let mut next_seg_id = next_manifest.next_segment_id();

        {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            for (b_old, seg_metas, b_steps) in &batches_to_tier {
                removed_steps += b_steps.len();
                let mut sums_to_copy: Vec<(u32, SegSummaryEntry)> = Vec::new();
                let mut views_to_copy: Vec<(u32, SegViewEntry)> = Vec::new();
                for m in seg_metas {
                    let src_seg = st.segments.get(&m.segment_id).ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "missing SegmentReader {}",
                            m.segment_id
                        ))
                    })?;
                    for s in &src_seg.index().summaries {
                        sums_to_copy.push((m.segment_id, s.clone()));
                    }
                    if keep_views {
                        for v in &src_seg.index().views {
                            views_to_copy.push((m.segment_id, v.clone()));
                        }
                    }
                }

                let mut covered_steps: BTreeSet<u64> = BTreeSet::new();
                for (_, s) in &sums_to_copy {
                    covered_steps.insert(s.step_id);
                }
                for (_, v) in &views_to_copy {
                    covered_steps.insert(v.step_id);
                }
                for &sid in b_steps {
                    if !covered_steps.contains(&sid) {
                        empty_analytics_added.push(sid);
                    }
                }

                if covered_steps.is_empty() {
                    continue;
                }

                sums_to_copy.sort_by_key(|(_, s)| (s.step_id, s.tensor_id));
                views_to_copy.sort_by_key(|(_, v)| (v.step_id, v.tensor_id));

                let seg_id = next_seg_id;
                next_seg_id = next_seg_id.checked_add(1).ok_or_else(|| {
                    ChronosError::InvalidState("segment_id space exhausted".to_string())
                })?;
                let mut writer = CompactedSegmentWriter::create(&self.dir, seg_id)?;
                for (src_seg_id, s) in &sums_to_copy {
                    let src_seg = &st.segments[src_seg_id];
                    writer.copy_summary(src_seg.file(), s)?;
                }
                for (src_seg_id, v) in &views_to_copy {
                    let src_seg = &st.segments[src_seg_id];
                    writer.copy_view(src_seg.file(), v)?;
                }
                let first_step = *covered_steps.first().expect("non-empty covered_steps");
                let last_step = *covered_steps.last().expect("non-empty covered_steps");
                let step_count = covered_steps.len() as u32;
                let (meta, reader) = writer.finish(
                    first_step,
                    last_step,
                    step_count,
                    *b_old,
                    SegmentTierState::AnalyticsOnly,
                )?;
                bytes_rewritten += meta.file_len;
                new_readers.push((meta.segment_id, Arc::new(reader)));
                new_metas.push(meta);
            }
        }

        if !empty_analytics_added.is_empty() {
            next_manifest
                .empty_analytics_steps
                .extend(empty_analytics_added);
            next_manifest.empty_analytics_steps.sort_unstable();
            next_manifest.empty_analytics_steps.dedup();
        }

        let mut combined_metas = untouched_metas;
        combined_metas.extend(new_metas.iter().cloned());
        combined_metas.sort_by_key(|m| (m.first_step, m.segment_id));
        next_manifest.segments = combined_metas;

        // Garbage-collect orphan `TensorSchema` entries while keeping `next_tensor_id` strictly monotonic.
        let live_tids: HashSet<u32> = {
            let st = self.state.read().map_err(|_| {
                ChronosError::InvalidState("state lock poisoned".to_string())
            })?;
            let mut tids = HashSet::new();
            for (&seg_id, seg) in &st.segments {
                if old_affected_seg_ids.contains(&seg_id) {
                    continue;
                }
                for b in &seg.index().blocks {
                    tids.insert(b.tensor_id);
                }
                for s in &seg.index().summaries {
                    tids.insert(s.tensor_id);
                }
                for v in &seg.index().views {
                    tids.insert(v.tensor_id);
                }
            }
            for (_, reader) in &new_readers {
                for s in &reader.index().summaries {
                    tids.insert(s.tensor_id);
                }
                for v in &reader.index().views {
                    tids.insert(v.tensor_id);
                }
            }
            for wstep in st.wal_steps.values() {
                for b in &wstep.blocks {
                    tids.insert(b.tensor_id);
                }
                for s in &wstep.summaries {
                    tids.insert(s.tensor_id);
                }
                for v in &wstep.views {
                    tids.insert(v.tensor_id);
                }
            }
            tids
        };
        let gc_count = next_manifest.gc_orphan_schemas(&live_tids);
        if gc_count > 0 {
            ws.exact_prev_cache.retain_keys(&live_tids);
            ws.view_prev_cache.retain_keys(&live_tids);
            ws.last_keyframe.retain(|tid, _| live_tids.contains(tid));
            ws.prev_v_hist.retain(|tid, _| live_tids.contains(tid));
            ws.prev_nonfinite.retain(|tid, _| live_tids.contains(tid));
            ws.last_saved
                .retain(|_, &mut (_, tid)| live_tids.contains(&tid));
        }

        ws.sync_batch_state_to_manifest(&mut next_manifest);
        next_manifest.save_atomic(&self.dir)?;

        // Drop all `Arc<SegmentReader>` file handles BEFORE unlinking old `.seg` files (Windows/POSIX safe).
        let mut retired_readers = Vec::new();
        {
            let mut st = self.state.write().map_err(|_| {
                ChronosError::InvalidState("state write lock poisoned".to_string())
            })?;
            st.manifest = next_manifest;
            for seg_id in &old_affected_seg_ids {
                if let Some(old_r) = st.segments.remove(seg_id) {
                    retired_readers.push(old_r);
                }
            }
            for (seg_id, reader) in new_readers {
                st.segments.insert(seg_id, reader);
            }
            st.rebuild_step_maps()?;
            self.metrics.set_cache_used_bytes(
                ws.exact_prev_cache.used_bytes() as u64,
                ws.view_prev_cache.used_bytes() as u64,
            );
        }
        drop(retired_readers);

        for old_path in old_paths {
            let _ = fs::remove_file(&old_path);
        }
        sync_dir(&self.dir);

        Ok(PruneReport {
            kept_steps: total_full_before.saturating_sub(removed_steps),
            removed_steps,
            rebased_blocks: 0,
            rebased_views: 0,
            rewritten_segments: new_metas.len(),
            removed_segments: old_affected_seg_ids.len(),
            bytes_rewritten,
            bytes_reclaimed: old_affected_bytes.saturating_sub(bytes_rewritten),
        })
    }
}
