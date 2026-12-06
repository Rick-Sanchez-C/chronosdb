//! Shared delta-forest decode planner and `DERIVED_RNE` materialization helpers.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crc32c::crc32c;

use crate::block::ParsedDiskBlock;
use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16};
use crate::error::{ChronosError, Result};
use crate::segment::SegBlockEntry;
use crate::types::{DType, DerivedRule, PredMode, TensorClass};
use crate::wire::{BlockHeader, ByteCursor};

use super::{SeriesState, StepLoc};

type StepEntryHintMap<'a> = HashMap<u64, HashMap<(&'a str, TensorClass), SegBlockEntry>>;
type DerivedParsedCacheEntry = Option<(u32, Arc<DerivedRneParsed>)>;

impl SeriesState {
    pub(super) fn parse_derived_rne_block(
        &self,
        loc: StepLoc,
        entry: &SegBlockEntry,
        step_id: u64,
        expected_elems: u64,
        expected_dtype: DType,
    ) -> Result<Option<DerivedRneParsed>> {
        let (raw_derived, hdr, hdr_len) = if entry.total_len <= 65_536 {
            if entry.total_len < u64::from(crate::wire::BLOCK_HEADER_LEN_V2) + 4 {
                return Err(ChronosError::TruncatedInput);
            }
            let raw = self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?;
            let (hdr, hdr_len) = BlockHeader::decode(&raw)?;
            (Some(raw), hdr, hdr_len)
        } else {
            let (hdr, hdr_len) = self.read_header_probe(loc, entry.file_offset, entry.total_len)?;
            (None, hdr, hdr_len)
        };
        if hdr.step_id != step_id || hdr.tensor_id != entry.tensor_id || hdr.tensor_class != entry.tensor_class {
            return Err(ChronosError::CorruptBlock(
                "BlockHeader identity mismatch vs index entry".to_string(),
            ));
        }
        if hdr.dtype != expected_dtype || hdr.n_elems != expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "BlockHeader schema mismatch for tensor_id {}: hdr=({:?}, {}) vs manifest=({:?}, {})",
                entry.tensor_id, hdr.dtype, hdr.n_elems, expected_dtype, expected_elems
            )));
        }
        if hdr.derived_rule == DerivedRule::None {
            return Ok(None);
        }
        let raw_derived = match raw_derived {
            Some(r) => r,
            None => self.read_entry_bytes(loc, entry.file_offset, entry.total_len)?,
        };
        let payload_start = hdr_len;
        let payload_len = usize::try_from(hdr.payload_len).map_err(|_| {
            ChronosError::CorruptBlock("derived payload_len overflows usize".to_string())
        })?;
        let payload_end = payload_start
            .checked_add(payload_len)
            .ok_or_else(|| ChronosError::CorruptBlock("derived payload end overflow".to_string()))?;
        if payload_end + 4 != raw_derived.len() {
            return Err(ChronosError::TruncatedInput);
        }
        let payload = &raw_derived[payload_start..payload_end];
        let expected_pcrc = ByteCursor::new(&raw_derived[payload_end..payload_end + 4]).read_u32()?;
        let actual_pcrc = crc32c(payload);
        if expected_pcrc != actual_pcrc {
            return Err(ChronosError::CrcMismatch {
                context: "BlockPayload",
                expected: expected_pcrc,
                actual: actual_pcrc,
            });
        }
        let mut cur = ByteCursor::new(payload);
        let n_exc_u64 = cur.read_u64()?;
        if n_exc_u64 > expected_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "n_exceptions {n_exc_u64} > n_elems {expected_elems}"
            )));
        }
        let n_exc = usize::try_from(n_exc_u64)
            .map_err(|_| ChronosError::CorruptBlock("n_exceptions overflows usize".to_string()))?;
        let expected_payload_len = n_exc
            .checked_mul(10)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| ChronosError::CorruptBlock("derived payload size overflow".to_string()))?;
        if payload.len() != expected_payload_len {
            return Err(ChronosError::CorruptBlock(format!(
                "derived payload len {} != expected {}",
                payload.len(),
                expected_payload_len
            )));
        }
        let mut exceptions = Vec::with_capacity(n_exc.min(4096));
        let mut prev_idx: Option<u64> = None;
        for _ in 0..n_exc {
            let elem_idx = cur.read_u64()?;
            if elem_idx >= expected_elems {
                return Err(ChronosError::CorruptBlock(format!(
                    "derived exception index {elem_idx} >= n_elems {expected_elems}"
                )));
            }
            if let Some(prev) = prev_idx {
                if elem_idx <= prev {
                    return Err(ChronosError::CorruptBlock(format!(
                        "derived exception indices not strictly increasing: {elem_idx} after {prev}"
                    )));
                }
            }
            prev_idx = Some(elem_idx);
            let raw_bits = cur.read_u16()?;
            exceptions.push((elem_idx, raw_bits));
        }
        cur.ensure_eof("derived RNE payload")?;
        Ok(Some(DerivedRneParsed {
            rule: hdr.derived_rule,
            exceptions,
        }))
    }

    pub(super) fn build_tensor_forest_plan<'a>(
        &'a self,
        tensor_name: &str,
        tensor_class: TensorClass,
        step_ids: &[u64],
        step_entry_hint: Option<&StepEntryHintMap<'a>>,
    ) -> Result<TensorForestPlan<'a>> {
        let mut target_dtype: Option<DType> = None;
        let mut target_shape: Option<Vec<u64>> = None;
        let mut target_elems: u64 = 0;

        let mut resolved_targets: Vec<(u64, SegBlockEntry, StepLoc)> =
            Vec::with_capacity(step_ids.len());
        for &sid in step_ids {
            let entry = if let Some(hint) = step_entry_hint {
                hint.get(&sid)
                    .and_then(|m| m.get(&(tensor_name, tensor_class)))
                    .cloned()
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {sid}"
                        ))
                    })?
            } else {
                let (blocks, _) = self.step_blocks(sid)?;
                blocks
                    .into_iter()
                    .find(|b| {
                        b.tensor_class == tensor_class
                            && self
                                .manifest
                                .tensor_by_id(b.tensor_id)
                                .is_some_and(|s| s.name == tensor_name)
                    })
                    .ok_or_else(|| {
                        ChronosError::InvalidState(format!(
                            "tensor ({tensor_name:?}, {tensor_class:?}) not found at step {sid}"
                        ))
                    })?
            };
            let loc = *self.step_to_loc.get(&sid).ok_or_else(|| {
                ChronosError::InvalidState(format!("step {sid} not found in series"))
            })?;
            let schema = self.manifest.tensor_by_id(entry.tensor_id).ok_or_else(|| {
                ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id))
            })?;
            let elems = schema.n_elems()?;
            match (&target_dtype, &target_shape) {
                (None, None) => {
                    target_dtype = Some(schema.dtype);
                    target_shape = Some(schema.shape.clone());
                    target_elems = elems;
                }
                (Some(dt), Some(sh)) if *dt == schema.dtype && *sh == schema.shape => {}
                _ => {
                    return Err(ChronosError::SchemaMismatch(format!(
                        "step {sid} mismatched tensor '{tensor_name}' ({:?}, {:?})",
                        schema.dtype, schema.shape
                    )));
                }
            }
            resolved_targets.push((sid, entry, loc));
        }

        let dtype = target_dtype.ok_or_else(|| {
            ChronosError::InvalidState("tensor forest plan requires at least one step_id".to_string())
        })?;
        let shape = target_shape.unwrap_or_default();
        if target_elems == 0 {
            return Ok(TensorForestPlan::Empty { dtype, shape });
        }

        let mut derived_cache: HashMap<(u64, u32), DerivedParsedCacheEntry> = HashMap::new();
        let mut fallback_targets: Vec<(u64, u32, TensorClass)> =
            Vec::with_capacity(resolved_targets.len());
        let mut anchor_bindings: Vec<(ForestNodeKey, TargetBinding)> =
            Vec::with_capacity(resolved_targets.len());

        for (target_idx, (sid, entry, loc)) in resolved_targets.iter().enumerate() {
            fallback_targets.push((*sid, entry.tensor_id, tensor_class));
            if tensor_class == TensorClass::Derived {
                let parsed_opt = if let Some(cached) = derived_cache.get(&(*sid, entry.tensor_id)) {
                    cached.clone()
                } else {
                    let parsed = self.parse_derived_rne_block(
                        *loc,
                        entry,
                        *sid,
                        target_elems,
                        dtype,
                    )?;
                    let val = match parsed {
                        Some(p) => {
                            let master_tid = if let Some(hint) = step_entry_hint {
                                hint.get(sid)
                                    .and_then(|m| m.get(&(tensor_name, TensorClass::Master)))
                                    .map(|e| e.tensor_id)
                                    .ok_or_else(|| {
                                        ChronosError::CorruptBlock(format!(
                                            "DERIVED_RNE block '{tensor_name}' at step {sid} missing matching Master",
                                        ))
                                    })?
                            } else {
                                self.find_derived_master_entry(*sid, tensor_name)?
                            };
                            Some((master_tid, Arc::new(p)))
                        }
                        None => None,
                    };
                    derived_cache.insert((*sid, entry.tensor_id), val.clone());
                    val
                };

                if let Some((master_tid, parsed_arc)) = parsed_opt {
                    anchor_bindings.push((
                        ForestNodeKey {
                            step_id: *sid,
                            tensor_id: master_tid,
                            tensor_class: TensorClass::Master,
                        },
                        TargetBinding::DerivedRne {
                            target_idx,
                            parsed: parsed_arc,
                        },
                    ));
                    continue;
                }
            }
            anchor_bindings.push((
                ForestNodeKey {
                    step_id: *sid,
                    tensor_id: entry.tensor_id,
                    tensor_class,
                },
                TargetBinding::Direct { target_idx },
            ));
        }

        let mut nodes: Vec<ForestNode<'a>> = Vec::new();
        let mut node_map: HashMap<ForestNodeKey, usize> = HashMap::new();
        let mut roots: Vec<usize> = Vec::new();

        for (anchor_key, binding) in anchor_bindings {
            let anchor_idx = if let Some(&existing_idx) = node_map.get(&anchor_key) {
                existing_idx
            } else {
                let mut chain_nodes: Vec<(ForestNodeKey, Option<ForestNodeKey>, ParsedDiskBlock<'a>)> =
                    Vec::new();
                let mut visited: HashSet<ForestNodeKey> = HashSet::new();
                let mut cur_key = anchor_key;
                let mut attach_to_existing: Option<usize> = None;

                loop {
                    if let Some(&existing_idx) = node_map.get(&cur_key) {
                        attach_to_existing = Some(existing_idx);
                        break;
                    }
                    if !visited.insert(cur_key) {
                        return Err(ChronosError::CorruptBlock(format!(
                            "cycle in exact block dependency chain at step={}, tensor_id={}",
                            cur_key.step_id, cur_key.tensor_id
                        )));
                    }
                    if chain_nodes.len() > (self.manifest.max_chain_depth as usize) + 2 {
                        return Err(ChronosError::CorruptBlock(format!(
                            "exact block chain exceeded max_chain_depth {}",
                            self.manifest.max_chain_depth
                        )));
                    }
                    let (entry, loc) = self.get_block_entry(
                        cur_key.step_id,
                        cur_key.tensor_id,
                        cur_key.tensor_class,
                    )?;
                    let file = self.file_for_loc(loc)?;
                    let parsed = match ParsedDiskBlock::open_any(file, entry.file_offset, entry.total_len) {
                        Ok(p) => p,
                        Err(ChronosError::InvalidState(_)) => {
                            return Ok(TensorForestPlan::Fallback {
                                dtype,
                                shape,
                                targets: fallback_targets,
                            });
                        }
                        Err(e) => return Err(e),
                    };
                    let node_schema = self.manifest.tensor_by_id(cur_key.tensor_id).ok_or_else(|| {
                        ChronosError::CorruptBlock(format!("unknown tensor_id {}", cur_key.tensor_id))
                    })?;
                    let expected_node_elems = node_schema.n_elems()?;
                    if parsed.header.step_id != cur_key.step_id
                        || parsed.header.tensor_id != cur_key.tensor_id
                        || parsed.header.tensor_class != cur_key.tensor_class
                        || parsed.header.pred_mode != entry.pred_mode
                        || parsed.header.ref_step_id != entry.ref_step_id
                        || parsed.header.dtype != node_schema.dtype
                        || parsed.header.n_elems != expected_node_elems
                    {
                        return Err(ChronosError::CorruptBlock(
                            "BlockHeader identity/schema mismatch vs index/manifest".to_string(),
                        ));
                    }
                    let parent_key = if entry.pred_mode == PredMode::None {
                        None
                    } else {
                        Some(ForestNodeKey {
                            step_id: entry.ref_step_id,
                            tensor_id: cur_key.tensor_id,
                            tensor_class: cur_key.tensor_class,
                        })
                    };
                    chain_nodes.push((cur_key, parent_key, parsed));
                    match parent_key {
                        None => break,
                        Some(pk) => cur_key = pk,
                    }
                }

                let mut prev_idx = attach_to_existing;
                for (key, _parent_key, block) in chain_nodes.into_iter().rev() {
                    let idx = nodes.len();
                    nodes.push(ForestNode {
                        key,
                        block,
                        children: Vec::new(),
                        targets: Vec::new(),
                        min_target_idx: usize::MAX,
                    });
                    node_map.insert(key, idx);
                    if let Some(p_idx) = prev_idx {
                        nodes[p_idx].children.push(idx);
                    } else {
                        roots.push(idx);
                    }
                    prev_idx = Some(idx);
                }
                prev_idx.expect("non-empty chain_nodes when anchor not in node_map")
            };
            nodes[anchor_idx].targets.push(binding);
        }

        if nodes.is_empty() {
            return Ok(TensorForestPlan::Empty { dtype, shape });
        }

        let chunk_elem_counts = nodes[0].block.chunk_elem_counts.clone();
        for node in &nodes[1..] {
            if node.block.chunk_elem_counts != chunk_elem_counts {
                return Ok(TensorForestPlan::Fallback {
                    dtype,
                    shape,
                    targets: fallback_targets,
                });
            }
        }
        let mut chunk_elem_starts = Vec::with_capacity(chunk_elem_counts.len());
        let mut cursor = 0u64;
        for &cnt in &chunk_elem_counts {
            chunk_elem_starts.push(cursor);
            cursor = cursor
                .checked_add(u64::from(cnt))
                .ok_or_else(|| ChronosError::CorruptBlock("chunk start elem overflow".to_string()))?;
        }
        if cursor != target_elems {
            return Err(ChronosError::CorruptBlock(format!(
                "forest chunk total elems {cursor} != expected {target_elems}"
            )));
        }

        for node in &mut nodes {
            node.targets.sort_by_key(|tb| tb.target_idx());
        }
        for &r in &roots {
            compute_forest_order(r, &mut nodes);
        }
        roots.sort_by_key(|&r| (nodes[r].min_target_idx, nodes[r].key.step_id));

        let mut emitted = Vec::with_capacity(resolved_targets.len());
        for &r in &roots {
            collect_dfs_target_order(r, &nodes, &mut emitted);
        }
        let dfs_matches_target_order = emitted.iter().copied().eq(0..resolved_targets.len());

        Ok(TensorForestPlan::Chunked {
            dtype,
            shape,
            chunk_elem_counts,
            chunk_elem_starts,
            nodes,
            roots,
            n_targets: resolved_targets.len(),
            dfs_matches_target_order,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ForestNodeKey {
    pub(super) step_id: u64,
    pub(super) tensor_id: u32,
    pub(super) tensor_class: TensorClass,
}

#[derive(Debug)]
pub(super) struct DerivedRneParsed {
    pub(super) rule: DerivedRule,
    pub(super) exceptions: Vec<(u64, u16)>,
}

#[derive(Debug)]
pub(super) enum TargetBinding {
    Direct {
        target_idx: usize,
    },
    DerivedRne {
        target_idx: usize,
        parsed: Arc<DerivedRneParsed>,
    },
}

impl TargetBinding {
    pub(super) fn target_idx(&self) -> usize {
        match self {
            TargetBinding::Direct { target_idx } | TargetBinding::DerivedRne { target_idx, .. } => {
                *target_idx
            }
        }
    }
}

pub(super) struct ForestNode<'a> {
    key: ForestNodeKey,
    block: ParsedDiskBlock<'a>,
    children: Vec<usize>,
    targets: Vec<TargetBinding>,
    min_target_idx: usize,
}

fn compute_forest_order(node_idx: usize, nodes: &mut [ForestNode<'_>]) -> usize {
    let mut min_idx = nodes[node_idx]
        .targets
        .first()
        .map_or(usize::MAX, TargetBinding::target_idx);
    let mut children = std::mem::take(&mut nodes[node_idx].children);
    for &c_idx in &children {
        let child_min = compute_forest_order(c_idx, nodes);
        if child_min < min_idx {
            min_idx = child_min;
        }
    }
    children.sort_by_key(|&c| (nodes[c].min_target_idx, nodes[c].key.step_id));
    nodes[node_idx].children = children;
    nodes[node_idx].min_target_idx = min_idx;
    min_idx
}

fn collect_dfs_target_order(node_idx: usize, nodes: &[ForestNode<'_>], out: &mut Vec<usize>) {
    for tb in &nodes[node_idx].targets {
        out.push(tb.target_idx());
    }
    for &c_idx in &nodes[node_idx].children {
        collect_dfs_target_order(c_idx, nodes, out);
    }
}

pub(super) enum TensorForestPlan<'a> {
    Empty {
        dtype: DType,
        shape: Vec<u64>,
    },
    Chunked {
        dtype: DType,
        shape: Vec<u64>,
        chunk_elem_counts: Vec<u32>,
        chunk_elem_starts: Vec<u64>,
        nodes: Vec<ForestNode<'a>>,
        roots: Vec<usize>,
        n_targets: usize,
        dfs_matches_target_order: bool,
    },
    Fallback {
        dtype: DType,
        shape: Vec<u64>,
        targets: Vec<(u64, u32, TensorClass)>,
    },
}

impl TensorForestPlan<'_> {
    pub(super) fn decode_chunk_forest<F>(
        &self,
        c_idx: usize,
        decode_counter: Option<&AtomicUsize>,
        mut on_target: F,
    ) -> Result<()>
    where
        F: FnMut(&TargetBinding, &[u8]) -> Result<()>,
    {
        let TensorForestPlan::Chunked { nodes, roots, .. } = self else {
            return Err(ChronosError::InvalidState(
                "decode_chunk_forest called on non-chunked plan".to_string(),
            ));
        };
        for &root_idx in roots {
            let buf = nodes[root_idx].block.decode_chunk(c_idx)?;
            if let Some(c) = decode_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            visit_forest_node(root_idx, buf, nodes, c_idx, decode_counter, &mut on_target)?;
        }
        Ok(())
    }
}

fn visit_forest_node<F>(
    node_idx: usize,
    mut buf: Vec<u8>,
    nodes: &[ForestNode<'_>],
    c_idx: usize,
    decode_counter: Option<&AtomicUsize>,
    on_target: &mut F,
) -> Result<()>
where
    F: FnMut(&TargetBinding, &[u8]) -> Result<()>,
{
    let node = &nodes[node_idx];
    for tb in &node.targets {
        on_target(tb, &buf)?;
    }
    let n_children = node.children.len();
    if n_children == 0 {
        return Ok(());
    }
    for &child_idx in &node.children[..n_children - 1] {
        let mut child_buf = buf.clone();
        nodes[child_idx].block.decode_chunk_in_place(c_idx, &mut child_buf)?;
        if let Some(c) = decode_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        visit_forest_node(child_idx, child_buf, nodes, c_idx, decode_counter, on_target)?;
    }
    let last_child = node.children[n_children - 1];
    nodes[last_child].block.decode_chunk_in_place(c_idx, &mut buf)?;
    if let Some(c) = decode_counter {
        c.fetch_add(1, Ordering::Relaxed);
    }
    visit_forest_node(last_child, buf, nodes, c_idx, decode_counter, on_target)
}

pub(super) fn materialize_derived_slice_bytes(
    master_chunk: &[u8],
    c_start: u64,
    slice_start: u64,
    slice_end: u64,
    parsed: &DerivedRneParsed,
) -> Vec<u8> {
    let local_start = (slice_start - c_start) as usize;
    let local_end = (slice_end - c_start) as usize;
    let n_elems = local_end - local_start;
    let master_slice = &master_chunk[local_start * 4..local_end * 4];
    let mut out = Vec::with_capacity(n_elems * 2);
    match parsed.rule {
        DerivedRule::RneBf16 => {
            for m in master_slice.chunks_exact(4) {
                let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                out.extend_from_slice(&rne_f32_to_bf16(m_bits).to_le_bytes());
            }
        }
        DerivedRule::RneFp16 => {
            for m in master_slice.chunks_exact(4) {
                let m_bits = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
                out.extend_from_slice(&rne_f32_to_fp16(m_bits).to_le_bytes());
            }
        }
        DerivedRule::None => unreachable!("validated in parse_derived_rne_block"),
    }
    let mut exc_pos = parsed.exceptions.partition_point(|&(idx, _)| idx < slice_start);
    while exc_pos < parsed.exceptions.len() && parsed.exceptions[exc_pos].0 < slice_end {
        let (e_idx, e_bits) = parsed.exceptions[exc_pos];
        let rel = (e_idx - slice_start) as usize * 2;
        out[rel..rel + 2].copy_from_slice(&e_bits.to_le_bytes());
        exc_pos += 1;
    }
    out
}

pub(super) fn materialize_derived_chunk_bytes(
    master_chunk: &[u8],
    c_start: u64,
    parsed: &DerivedRneParsed,
) -> Vec<u8> {
    let c_end = c_start + (master_chunk.len() / 4) as u64;
    materialize_derived_slice_bytes(master_chunk, c_start, c_start, c_end, parsed)
}
