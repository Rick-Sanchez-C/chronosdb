//! Checkpoint rotation / pruning and segment compaction.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::sync::Arc;

use crate::block::{encode_block, EncodeConfig};
use crate::error::{ChronosError, Result};
use crate::manifest::SegmentMeta;
use crate::segment::{
    is_weights_section_class, sync_dir, CompactedSegmentWriter, SegBlockEntry, SegmentReader,
};
use crate::types::{PredMode, SegmentTierState, BATCH_ID_UNPARTITIONED};
use crate::view::encode_view_unit;

use super::{PruneReport, SeriesStore, StepLoc};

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

        let mut combined_metas = untouched_metas;
        combined_metas.extend(new_metas.iter().cloned());
        combined_metas.sort_by_key(|m| (m.first_step, m.segment_id));
        next_manifest.segments = combined_metas;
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
            st.step_to_loc.clear();
            let seg_steps: Vec<(u32, Vec<u64>)> = st
                .segments
                .iter()
                .map(|(&seg_id, seg)| {
                    let mut sids: BTreeSet<u64> = BTreeSet::new();
                    for b in &seg.index().blocks {
                        sids.insert(b.step_id);
                    }
                    for s in &seg.index().summaries {
                        sids.insert(s.step_id);
                    }
                    for v in &seg.index().views {
                        sids.insert(v.step_id);
                    }
                    for sm in &seg.index().smalls {
                        sids.insert(sm.step_id);
                    }
                    (seg_id, sids.into_iter().collect())
                })
                .collect();
            for (seg_id, sids) in seg_steps {
                for sid in sids {
                    st.step_to_loc.insert(sid, StepLoc::Segment(seg_id));
                }
            }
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
}
