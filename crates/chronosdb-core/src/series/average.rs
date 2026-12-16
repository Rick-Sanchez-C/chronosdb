//! Streaming O(1)-RAM checkpoint averaging (EMA / uniform) to Safetensors.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::AtomicUsize;

use rayon::prelude::*;

use crate::derived::{rne_f32_to_bf16, rne_f32_to_fp16, rne_f64_to_bf16, rne_f64_to_fp16};
use crate::error::{ChronosError, Result};
use crate::manifest::TensorSchema;
use crate::math::{bf16_to_f32, f16_to_f32};
use crate::segment::{sync_dir, SegBlockEntry};
use crate::types::{DType, DerivedRule, TensorClass};

use super::forest::{
    materialize_derived_chunk_bytes, DerivedRneParsed, TargetBinding, TensorForestPlan,
    FOREST_BATCH_PREFETCH_BUDGET_BYTES,
};
use super::{AverageReport, SeriesStore};

fn accumulate_direct_bytes_into_f64(
    bytes: &[u8],
    dtype: DType,
    w: f64,
    is_uniform: bool,
    acc: &mut [f64],
) {
    match dtype {
        DType::F32 => {
            for (dst, &c) in acc.iter_mut().zip(bytes.as_chunks::<4>().0) {
                let v = f32::from_le_bytes(c) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::BF16 => {
            for (dst, &c) in acc.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let v = bf16_to_f32(u16::from_le_bytes(c)) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::F16 => {
            for (dst, &c) in acc.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let v = f16_to_f32(u16::from_le_bytes(c)) as f64;
                *dst += if is_uniform { v } else { w * v };
            }
        }
        DType::F64 => {
            for (dst, &c) in acc.iter_mut().zip(bytes.as_chunks::<8>().0) {
                let v = f64::from_le_bytes(c);
                *dst += if is_uniform { v } else { w * v };
            }
        }
        _ => unreachable!("non-float dtype filtered before accumulation"),
    }
}

fn accumulate_derived_master_into_f64(
    master_chunk: &[u8],
    c_start: u64,
    parsed: &DerivedRneParsed,
    w: f64,
    is_uniform: bool,
    acc: &mut [f64],
) {
    let c_end = c_start + acc.len() as u64;
    let mut exc_pos = parsed.exceptions.partition_point(|&(idx, _)| idx < c_start);
    let has_exc = exc_pos < parsed.exceptions.len() && parsed.exceptions[exc_pos].0 < c_end;

    if !has_exc {
        match parsed.rule {
            DerivedRule::RneBf16 => {
                for (dst, &m) in acc.iter_mut().zip(master_chunk.as_chunks::<4>().0) {
                    let m_bits = u32::from_le_bytes(m);
                    let v = bf16_to_f32(rne_f32_to_bf16(m_bits)) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::RneFp16 => {
                for (dst, &m) in acc.iter_mut().zip(master_chunk.as_chunks::<4>().0) {
                    let m_bits = u32::from_le_bytes(m);
                    let v = f16_to_f32(rne_f32_to_fp16(m_bits)) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::None => unreachable!(),
        }
    } else {
        match parsed.rule {
            DerivedRule::RneBf16 => {
                for (i, (dst, &m)) in acc.iter_mut().zip(master_chunk.as_chunks::<4>().0).enumerate()
                {
                    let g_idx = c_start + i as u64;
                    let bits = if exc_pos < parsed.exceptions.len()
                        && parsed.exceptions[exc_pos].0 == g_idx
                    {
                        let b = parsed.exceptions[exc_pos].1;
                        exc_pos += 1;
                        b
                    } else {
                        rne_f32_to_bf16(u32::from_le_bytes(m))
                    };
                    let v = bf16_to_f32(bits) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::RneFp16 => {
                for (i, (dst, &m)) in acc.iter_mut().zip(master_chunk.as_chunks::<4>().0).enumerate()
                {
                    let g_idx = c_start + i as u64;
                    let bits = if exc_pos < parsed.exceptions.len()
                        && parsed.exceptions[exc_pos].0 == g_idx
                    {
                        let b = parsed.exceptions[exc_pos].1;
                        exc_pos += 1;
                        b
                    } else {
                        rne_f32_to_fp16(u32::from_le_bytes(m))
                    };
                    let v = f16_to_f32(bits) as f64;
                    *dst += if is_uniform { v } else { w * v };
                }
            }
            DerivedRule::None => unreachable!(),
        }
    }
}

fn finalize_acc_to_dtype_bytes(acc: &[f64], dtype: DType, weight_sum: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(acc.len() * dtype.byte_size());
    match dtype {
        DType::F32 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&(v as f32).to_bits().to_le_bytes());
            }
        }
        DType::BF16 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&rne_f64_to_bf16(v.to_bits()).to_le_bytes());
            }
        }
        DType::F16 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&rne_f64_to_fp16(v.to_bits()).to_le_bytes());
            }
        }
        DType::F64 => {
            for &raw_v in acc {
                let v = raw_v / weight_sum;
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        _ => unreachable!("non-float dtype filtered before finalization"),
    }
    out
}

impl SeriesStore {
    /// Computes a streaming O(1)-RAM weighted/uniform checkpoint average across `step_ids`
    /// and writes a bit-exact Safetensors file atomically to `out_path` (`B7` Checkpoint Averaging / EMA).
    pub fn average_steps_to_safetensors(
        &self,
        step_ids: &[u64],
        weights: Option<&[f64]>,
        tensor_class: TensorClass,
        out_path: &Path,
    ) -> Result<AverageReport> {
        self.average_steps_to_safetensors_impl(step_ids, weights, tensor_class, out_path, None)
    }

    pub(super) fn average_steps_to_safetensors_impl(
        &self,
        step_ids: &[u64],
        weights: Option<&[f64]>,
        tensor_class: TensorClass,
        out_path: &Path,
        decode_counter: Option<&AtomicUsize>,
    ) -> Result<AverageReport> {
        if step_ids.is_empty() {
            return Err(ChronosError::InvalidState(
                "average_steps requires at least one step_id".to_string(),
            ));
        }
        let (raw_weights, weight_sum, is_uniform): (Vec<f64>, f64, bool) = match weights {
            None => (vec![1.0; step_ids.len()], step_ids.len() as f64, true),
            Some(ws_in) => {
                if ws_in.len() != step_ids.len() {
                    return Err(ChronosError::InvalidState(format!(
                        "weights len {} != step_ids len {}",
                        ws_in.len(),
                        step_ids.len()
                    )));
                }
                if ws_in.iter().any(|w| !w.is_finite()) {
                    return Err(ChronosError::InvalidState(
                        "weights must be finite".to_string(),
                    ));
                }
                let sum: f64 = ws_in.iter().sum();
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(ChronosError::InvalidState(format!(
                        "weights sum must be positive and finite, got {sum}"
                    )));
                }
                (ws_in.to_vec(), sum, false)
            }
        };

        self.wait_async()?;
        let st = self.state.read().map_err(|_| {
            ChronosError::InvalidState("state lock poisoned".to_string())
        })?;

        // Build per-unique-step block lookup hint and collect target tensor schemas from step_ids[0].
        let mut step_entry_hint: HashMap<u64, HashMap<(&str, TensorClass), SegBlockEntry>> =
            HashMap::new();
        for &sid in step_ids {
            if step_entry_hint.contains_key(&sid) {
                continue;
            }
            let (blocks, _) = st.step_blocks(sid)?;
            let mut by_key: HashMap<(&str, TensorClass), SegBlockEntry> = HashMap::new();
            for b in blocks {
                if let Some(s) = st.manifest.tensor_by_id(b.tensor_id) {
                    by_key.insert((s.name.as_str(), b.tensor_class), b);
                }
            }
            step_entry_hint.insert(sid, by_key);
        }

        let first_map = &step_entry_hint[&step_ids[0]];
        let mut target_schemas: Vec<TensorSchema> = Vec::new();
        for (&(_, tc), entry) in first_map {
            if tc != tensor_class {
                continue;
            }
            let schema = st
                .manifest
                .tensor_by_id(entry.tensor_id)
                .ok_or_else(|| ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id)))?;
            target_schemas.push(schema.clone());
        }
        target_schemas.sort_by(|a, b| a.name.cmp(&b.name));

        // Verify all steps contain matching tensor schemas.
        for &sid in &step_ids[1..] {
            let map = &step_entry_hint[&sid];
            for ts in &target_schemas {
                match map.get(&(ts.name.as_str(), tensor_class)) {
                    Some(entry) => {
                        let s = st.manifest.tensor_by_id(entry.tensor_id).ok_or_else(|| {
                            ChronosError::CorruptBlock(format!("unknown tensor_id {}", entry.tensor_id))
                        })?;
                        if s.dtype != ts.dtype || s.shape != ts.shape {
                            return Err(ChronosError::SchemaMismatch(format!(
                                "step {sid} missing or mismatched tensor '{}' ({:?}, {:?})",
                                ts.name, ts.dtype, ts.shape
                            )));
                        }
                    }
                    None => {
                        return Err(ChronosError::SchemaMismatch(format!(
                            "step {sid} missing or mismatched tensor '{}' ({:?}, {:?})",
                            ts.name, ts.dtype, ts.shape
                        )));
                    }
                }
            }
        }

        // Build Safetensors JSON header.
        let mut header_json = String::from("{");
        let mut data_offset: u64 = 0;
        for (idx, ts) in target_schemas.iter().enumerate() {
            if idx > 0 {
                header_json.push(',');
            }
            let st_dt = safetensors_dtype_str(ts.dtype);
            let byte_len = ts.byte_len()? as u64;
            let end_off = data_offset + byte_len;
            header_json.push('"');
            for ch in ts.name.chars() {
                match ch {
                    '"' => header_json.push_str("\\\""),
                    '\\' => header_json.push_str("\\\\"),
                    c => header_json.push(c),
                }
            }
            header_json.push_str("\":{\"dtype\":\"");
            header_json.push_str(st_dt);
            header_json.push_str("\",\"shape\":[");
            for (di, dim) in ts.shape.iter().enumerate() {
                if di > 0 {
                    header_json.push(',');
                }
                header_json.push_str(&dim.to_string());
            }
            header_json.push_str(&format!("],\"data_offsets\":[{data_offset},{end_off}]}}"));
            data_offset = end_off;
        }
        header_json.push('}');
        let mut header_bytes = header_json.into_bytes();
        let pad = (8 - (header_bytes.len() % 8)) % 8;
        header_bytes.resize(header_bytes.len() + pad, b' ');

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            "{}.tmp",
            out_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("averaged.safetensors")
        );
        let tmp_path = out_path.with_file_name(tmp_name);

        const AVG_FALLBACK_CHUNK_ELEMS: usize = 65_536;

        let write_result = (|| -> Result<u64> {
            let f = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, f);
            let hlen_u64 = header_bytes.len() as u64;
            writer.write_all(&hlen_u64.to_le_bytes())?;
            writer.write_all(&header_bytes)?;
            let mut total_written = 8u64 + hlen_u64;

            for ts in &target_schemas {
                let n_elems = ts.n_elems()?;
                if n_elems == 0 {
                    continue;
                }
                if ts.dtype.is_float() {
                    let plan = st.build_tensor_forest_plan(
                        &ts.name,
                        tensor_class,
                        step_ids,
                        Some(&step_entry_hint),
                    )?;
                    match plan {
                        TensorForestPlan::Empty { .. } => {}
                        chunked @ TensorForestPlan::Chunked { .. } => {
                            let TensorForestPlan::Chunked {
                                dtype,
                                ref chunk_elem_counts,
                                ref chunk_elem_starts,
                                ref nodes,
                                n_targets,
                                dfs_matches_target_order,
                                ..
                            } = chunked
                            else {
                                unreachable!();
                            };
                            let n_chunks = chunk_elem_counts.len();
                            let batch_chunks = chunked
                                .adaptive_batch_chunks(FOREST_BATCH_PREFETCH_BUDGET_BYTES);
                            for batch_start in (0..n_chunks).step_by(batch_chunks) {
                                let batch_end = (batch_start + batch_chunks).min(n_chunks);
                                let node_spans =
                                    chunked.prefetch_batch_spans(batch_start, batch_end)?;
                                let process_chunk = |c_idx: usize| -> Result<Vec<u8>> {
                                    let chunk_len = chunk_elem_counts[c_idx] as usize;
                                    let c_start = chunk_elem_starts[c_idx];
                                    let mut acc = vec![0.0_f64; chunk_len];
                                    if dfs_matches_target_order {
                                        chunked.decode_chunk_forest_from_spans(
                                            c_idx,
                                            &node_spans,
                                            decode_counter,
                                            |tb, raw_buf| {
                                                let t_idx = tb.target_idx();
                                                let w = raw_weights[t_idx];
                                                match tb {
                                                    TargetBinding::Direct { .. } => {
                                                        accumulate_direct_bytes_into_f64(
                                                            raw_buf,
                                                            dtype,
                                                            w,
                                                            is_uniform,
                                                            &mut acc,
                                                        );
                                                    }
                                                    TargetBinding::DerivedRne { parsed, .. } => {
                                                        accumulate_derived_master_into_f64(
                                                            raw_buf,
                                                            c_start,
                                                            parsed,
                                                            w,
                                                            is_uniform,
                                                            &mut acc,
                                                        );
                                                    }
                                                }
                                                Ok(())
                                            },
                                        )?;
                                    } else {
                                        let mut target_chunks: Vec<Option<Vec<u8>>> =
                                            vec![None; n_targets];
                                        chunked.decode_chunk_forest_from_spans(
                                            c_idx,
                                            &node_spans,
                                            decode_counter,
                                            |tb, raw_buf| {
                                                let piece = match tb {
                                                    TargetBinding::Direct { .. } => raw_buf.to_vec(),
                                                    TargetBinding::DerivedRne { parsed, .. } => {
                                                        materialize_derived_chunk_bytes(
                                                            raw_buf, c_start, parsed,
                                                        )
                                                    }
                                                };
                                                target_chunks[tb.target_idx()] = Some(piece);
                                                Ok(())
                                            },
                                        )?;
                                        for (t_idx, piece_opt) in
                                            target_chunks.into_iter().enumerate()
                                        {
                                            let bytes = piece_opt.ok_or_else(|| {
                                                ChronosError::CorruptBlock(
                                                    "missing target piece in average_steps"
                                                        .to_string(),
                                                )
                                            })?;
                                            accumulate_direct_bytes_into_f64(
                                                &bytes,
                                                dtype,
                                                raw_weights[t_idx],
                                                is_uniform,
                                                &mut acc,
                                            );
                                        }
                                    }
                                    Ok(finalize_acc_to_dtype_bytes(&acc, dtype, weight_sum))
                                };

                                let out_chunks: Vec<Vec<u8>> = if batch_end - batch_start > 1 {
                                    (batch_start..batch_end)
                                        .into_par_iter()
                                        .map(process_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                } else {
                                    (batch_start..batch_end)
                                        .map(process_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                };
                                for out_bytes in out_chunks {
                                    writer.write_all(&out_bytes)?;
                                    total_written += out_bytes.len() as u64;
                                }
                            }
                            st.metrics.add_blocks_decoded(nodes.len() as u64);
                        }
                        TensorForestPlan::Fallback { targets, .. } => {
                            let mut decoded_by_step: HashMap<u64, Vec<u8>> = HashMap::new();
                            for &(sid, tid, tc) in &targets {
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    decoded_by_step.entry(sid)
                                {
                                    e.insert(st.decode_tensor_chain(sid, tid, tc)?);
                                }
                            }
                            let elem_size = ts.dtype.byte_size();
                            let total_elems_usize = usize::try_from(n_elems).map_err(|_| {
                                ChronosError::CorruptBlock("n_elems overflows usize".to_string())
                            })?;
                            let mut acc = Vec::new();
                            for elem_off in (0..total_elems_usize).step_by(AVG_FALLBACK_CHUNK_ELEMS)
                            {
                                let elem_end =
                                    (elem_off + AVG_FALLBACK_CHUNK_ELEMS).min(total_elems_usize);
                                let chunk_len = elem_end - elem_off;
                                acc.resize(chunk_len, 0.0);
                                acc.fill(0.0);
                                let b_start = elem_off * elem_size;
                                let b_end = elem_end * elem_size;
                                for (&sid, &w) in step_ids.iter().zip(raw_weights.iter()) {
                                    let bytes = &decoded_by_step[&sid][b_start..b_end];
                                    accumulate_direct_bytes_into_f64(
                                        bytes,
                                        ts.dtype,
                                        w,
                                        is_uniform,
                                        &mut acc,
                                    );
                                }
                                let out_bytes =
                                    finalize_acc_to_dtype_bytes(&acc, ts.dtype, weight_sum);
                                writer.write_all(&out_bytes)?;
                                total_written += out_bytes.len() as u64;
                            }
                        }
                    }
                } else {
                    let last_sid = *step_ids.last().unwrap();
                    let plan = st.build_tensor_forest_plan(
                        &ts.name,
                        tensor_class,
                        &[last_sid],
                        Some(&step_entry_hint),
                    )?;
                    match plan {
                        TensorForestPlan::Empty { .. } => {}
                        chunked @ TensorForestPlan::Chunked { .. } => {
                            let TensorForestPlan::Chunked {
                                ref chunk_elem_counts,
                                ref chunk_elem_starts,
                                ref nodes,
                                ..
                            } = chunked
                            else {
                                unreachable!();
                            };
                            let n_chunks = chunk_elem_counts.len();
                            let batch_chunks = chunked
                                .adaptive_batch_chunks(FOREST_BATCH_PREFETCH_BUDGET_BYTES);
                            for batch_start in (0..n_chunks).step_by(batch_chunks) {
                                let batch_end = (batch_start + batch_chunks).min(n_chunks);
                                let node_spans =
                                    chunked.prefetch_batch_spans(batch_start, batch_end)?;
                                let decode_chunk = |c_idx: usize| -> Result<Vec<u8>> {
                                    let c_start = chunk_elem_starts[c_idx];
                                    let mut piece: Option<Vec<u8>> = None;
                                    chunked.decode_chunk_forest_from_spans(
                                        c_idx,
                                        &node_spans,
                                        decode_counter,
                                        |tb, raw_buf| {
                                            piece = Some(match tb {
                                                TargetBinding::Direct { .. } => raw_buf.to_vec(),
                                                TargetBinding::DerivedRne { parsed, .. } => {
                                                    materialize_derived_chunk_bytes(
                                                        raw_buf, c_start, parsed,
                                                    )
                                                }
                                            });
                                            Ok(())
                                        },
                                    )?;
                                    piece.ok_or_else(|| {
                                        ChronosError::CorruptBlock(
                                            "missing non-float chunk in average_steps".to_string(),
                                        )
                                    })
                                };
                                let chunks: Vec<Vec<u8>> = if batch_end - batch_start > 1 {
                                    (batch_start..batch_end)
                                        .into_par_iter()
                                        .map(decode_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                } else {
                                    (batch_start..batch_end)
                                        .map(decode_chunk)
                                        .collect::<Result<Vec<_>>>()?
                                };
                                for bytes in chunks {
                                    writer.write_all(&bytes)?;
                                    total_written += bytes.len() as u64;
                                }
                            }
                            st.metrics.add_blocks_decoded(nodes.len() as u64);
                        }
                        TensorForestPlan::Fallback { targets, .. } => {
                            let (sid, tid, tc) = targets[0];
                            let bytes = st.decode_tensor_chain(sid, tid, tc)?;
                            writer.write_all(&bytes)?;
                            total_written += bytes.len() as u64;
                        }
                    }
                }
            }

            writer.flush()?;
            let inner = writer
                .into_inner()
                .map_err(|e| ChronosError::Io(e.into_error()))?;
            inner.sync_all()?;
            Ok(total_written)
        })();

        let output_bytes = match write_result {
            Ok(n) => {
                fs::rename(&tmp_path, out_path)?;
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        sync_dir(parent);
                    }
                }
                n
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };

        Ok(AverageReport {
            n_steps: step_ids.len(),
            n_tensors: target_schemas.len(),
            output_bytes,
        })
    }
}

fn safetensors_dtype_str(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::F16 => "F16",
        DType::F64 => "F64",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::I16 => "I16",
        DType::U16 => "U16",
        DType::I32 => "I32",
        DType::U32 => "U32",
        DType::I64 => "I64",
        DType::U64 => "U64",
        DType::Bool => "BOOL",
    }
}
