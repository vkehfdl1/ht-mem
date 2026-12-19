use crate::config::{
    BatchLaw, HtMemConfig, PartitionerMode, RootOverlapMode, SparseProtoMode, SparseScalpelMode,
};
use crate::error::{HtMemError, Result};
use crate::index::{LevelData, PackedHtMemIndex};
use crate::neural::{
    CrossAttnModelWeights, ModalityGateWeights, PolyTreeModelWeights, ResidualMlpWeights,
    TextTreeModelWeights, TokenCrossAttnWeights,
};
use crate::sparse::CsrMatrix;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"HTMM";
const FORMAT_VERSION_V1: u32 = 1;
const FORMAT_VERSION_V2: u32 = 2;

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    let b = s.as_bytes();
    write_u32(w, b.len() as u32)?;
    w.write_all(b)?;
    Ok(())
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<()> {
    write_u64(w, data.len() as u64)?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_i32_slice<W: Write>(w: &mut W, data: &[i32]) -> Result<()> {
    write_u64(w, data.len() as u64)?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_u32_slice<W: Write>(w: &mut W, data: &[u32]) -> Result<()> {
    write_u64(w, data.len() as u64)?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_u64_slice_from_usize<W: Write>(w: &mut W, data: &[usize]) -> Result<()> {
    write_u64(w, data.len() as u64)?;
    for &v in data {
        w.write_all(&(v as u64).to_le_bytes())?;
    }
    Ok(())
}

fn write_bool_slice<W: Write>(w: &mut W, data: &[bool]) -> Result<()> {
    write_u64(w, data.len() as u64)?;
    for &v in data {
        write_u8(w, if v { 1 } else { 0 })?;
    }
    Ok(())
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_str<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u32(r)? as usize;
    let mut b = vec![0u8; len];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| HtMemError::Format(e.to_string()))
}

fn read_f32_vec<R: Read>(r: &mut R) -> Result<Vec<f32>> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn read_i32_vec<R: Read>(r: &mut R) -> Result<Vec<i32>> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) {
        out.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn read_u32_vec<R: Read>(r: &mut R) -> Result<Vec<u32>> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) {
        out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn read_usize_vec_from_u64<R: Read>(r: &mut R) -> Result<Vec<usize>> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 8];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(8) {
        let v = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        out.push(v as usize);
    }
    Ok(out)
}

fn read_bool_vec<R: Read>(r: &mut R) -> Result<Vec<bool>> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len];
    r.read_exact(&mut raw)?;
    Ok(raw.into_iter().map(|b| b != 0).collect())
}

fn write_csr<W: Write>(w: &mut W, csr: &CsrMatrix) -> Result<()> {
    write_u64(w, csr.n_rows as u64)?;
    write_u64(w, csr.n_cols as u64)?;
    write_u64_slice_from_usize(w, &csr.indptr)?;
    write_u32_slice(w, &csr.indices)?;
    write_f32_slice(w, &csr.data)?;
    Ok(())
}

fn read_csr<R: Read>(r: &mut R) -> Result<CsrMatrix> {
    let n_rows = read_u64(r)? as usize;
    let n_cols = read_u64(r)? as usize;
    let indptr = read_usize_vec_from_u64(r)?;
    let indices = read_u32_vec(r)?;
    let data = read_f32_vec(r)?;
    CsrMatrix::from_parts(n_rows, n_cols, indptr, indices, data)
}

fn write_modality_gate<W: Write>(w: &mut W, mg: Option<&ModalityGateWeights>) -> Result<()> {
    match mg {
        Some(g) => {
            write_u8(w, 1)?;
            write_u32(w, g.gate_hidden as u32)?;
            write_u8(w, if g.use_adaptive { 1 } else { 0 })?;
            write_f32(w, g.base_logits[0])?;
            write_f32(w, g.base_logits[1])?;
            write_f32_slice(w, &g.fc_dn_w)?;
            write_f32_slice(w, &g.fc_dn_b)?;
            write_f32_slice(w, &g.fc_stats_w)?;
            write_f32_slice(w, &g.fc_stats_b)?;
            write_f32_slice(w, &g.ln_w)?;
            write_f32_slice(w, &g.ln_b)?;
            write_f32_slice(w, &g.fc_out_w)?;
        }
        None => write_u8(w, 0)?,
    }
    Ok(())
}

fn read_modality_gate<R: Read>(r: &mut R, dim: usize) -> Result<Option<ModalityGateWeights>> {
    if read_u8(r)? == 0 {
        return Ok(None);
    }
    let gate_hidden = read_u32(r)? as usize;
    let use_adaptive = read_u8(r)? != 0;
    let b0 = read_f32(r)?;
    let b1 = read_f32(r)?;
    Ok(Some(ModalityGateWeights {
        dim,
        gate_hidden,
        use_adaptive,
        base_logits: [b0, b1],
        fc_dn_w: read_f32_vec(r)?,
        fc_dn_b: read_f32_vec(r)?,
        fc_stats_w: read_f32_vec(r)?,
        fc_stats_b: read_f32_vec(r)?,
        ln_w: read_f32_vec(r)?,
        ln_b: read_f32_vec(r)?,
        fc_out_w: read_f32_vec(r)?,
    }))
}

pub fn save_snapshot<P: AsRef<Path>>(
    path: P,
    index: &PackedHtMemIndex,
    text_model: Option<&TextTreeModelWeights>,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC)?;
    let fmt_ver = match text_model {
        Some(TextTreeModelWeights::PolyTree(_)) => FORMAT_VERSION_V2,
        _ => FORMAT_VERSION_V1,
    };
    write_u32(&mut w, fmt_ver)?;

    write_u32(&mut w, index.cfg.depth as u32)?;
    write_u32(&mut w, index.cfg.n_branches as u32)?;
    write_u32(&mut w, index.cfg.max_leaf_docs as u32)?;
    write_u8(&mut w, if index.cfg.balanced { 1 } else { 0 })?;
    write_str(&mut w, index.cfg.partitioner.as_str())?;
    write_u32(&mut w, index.cfg.emeans_min_n as u32)?;
    write_f32(&mut w, index.cfg.emeans_nepochs)?;
    write_str(&mut w, index.cfg.emeans_batch_law.as_str())?;
    write_f32(&mut w, index.cfg.emeans_u)?;
    write_f32(&mut w, index.cfg.emeans_lower_factor)?;
    write_f32(&mut w, index.cfg.emeans_upper_factor)?;
    write_f32(&mut w, index.cfg.target_fill)?;
    write_f32(&mut w, index.cfg.min_fill)?;
    write_f32(&mut w, index.cfg.bias_margin_scale)?;
    write_str(&mut w, index.cfg.root_overlap_mode.as_str())?;
    write_f32(&mut w, index.cfg.target_root_overlap)?;
    write_f32(&mut w, index.cfg.root_overlap_ratio)?;
    write_u8(&mut w, if index.cfg.free_slot_leaf_fill { 1 } else { 0 })?;
    match index.cfg.free_slot_tau_leaf {
        Some(v) => {
            write_u8(&mut w, 1)?;
            write_f32(&mut w, v)?;
        }
        None => write_u8(&mut w, 0)?,
    }
    write_f32(&mut w, index.cfg.cold_branch_center_alpha)?;
    write_u32(&mut w, index.cfg.n_prototypes as u32)?;
    write_u8(&mut w, if index.cfg.enable_dynamic_branches { 1 } else { 0 })?;
    write_f32(&mut w, index.cfg.dynamic_novel_quantile)?;
    write_u32(&mut w, index.cfg.dynamic_min_branch_docs as u32)?;
    write_u32(&mut w, index.cfg.dynamic_target_branch_size as u32)?;
    write_u64(&mut w, index.cfg.seed)?;
    write_f32(&mut w, index.cfg.cold_alpha_route)?;
    write_f32(&mut w, index.cfg.cold_alpha_score)?;
    write_u8(&mut w, if index.cfg.use_sparse_branch_rescue { 1 } else { 0 })?;
    write_u8(&mut w, if index.cfg.use_sparse_leaf_rescue { 1 } else { 0 })?;

    write_str(&mut w, &index.root_partitioner_used)?;
    write_u32(&mut w, index.n_docs as u32)?;
    write_u32(&mut w, index.dim as u32)?;
    write_u32(&mut w, index.n_branches_actual as u32)?;
    write_u32(&mut w, index.n_leaves_total as u32)?;
    write_u32(&mut w, index.total_leaf_entries as u32)?;
    write_u32(&mut w, index.max_slot as u32)?;
    write_u32(&mut w, index.max_leaves_per_branch as u32)?;
    write_f32(&mut w, index.novel_sim_threshold)?;
    write_f32(&mut w, index.dynamic_min_coherence)?;

    write_f32_slice(&mut w, &index.doc_keys)?;
    write_u32(&mut w, index.leaf_doc_lists.len() as u32)?;
    for l in &index.leaf_doc_lists {
        write_i32_slice(&mut w, l)?;
    }
    write_i32_slice(&mut w, &index.leaf_branch_ids)?;
    write_f32_slice(&mut w, &index.root_protos)?;
    write_bool_slice(&mut w, &index.root_proto_mask)?;
    write_f32_slice(&mut w, &index.branch_summary)?;
    write_f32_slice(&mut w, &index.branch_leaf_centroids)?;
    write_bool_slice(&mut w, &index.branch_leaf_valid)?;
    write_i32_slice(&mut w, &index.branch_leaf_global)?;

    write_u32(&mut w, index.levels.len() as u32)?;
    for lvl in &index.levels {
        write_u32(&mut w, lvl.n_parents as u32)?;
        write_u32(&mut w, lvl.max_children as u32)?;
        write_u32(&mut w, lvl.n_protos_per_child as u32)?;
        write_u32(&mut w, lvl.dim as u32)?;
        write_f32_slice(&mut w, &lvl.protos)?;
        write_bool_slice(&mut w, &lvl.proto_mask)?;
        write_i32_slice(&mut w, &lvl.child_ids)?;
        write_bool_slice(&mut w, &lvl.child_mask)?;
    }

    write_f32_slice(&mut w, &index.leaf_keys)?;
    write_i32_slice(&mut w, &index.leaf_doc_ids)?;
    write_bool_slice(&mut w, &index.leaf_slot_mask)?;
    write_f32_slice(&mut w, &index.leaf_centroids_flat)?;

    if index.has_sparse && index.doc_sparse_csr.is_some() {
        write_u8(&mut w, 1)?;
        write_str(&mut w, index.sparse_scalpel_mode.as_str())?;
        write_f32(&mut w, index.sparse_local_idf_gamma)?;
        write_str(&mut w, index.sparse_branch_proto_mode.as_str())?;
        write_u32(&mut w, index.sparse_branch_topk as u32)?;
        write_u32(&mut w, index.sparse_leaf_topk as u32)?;
        write_u8(&mut w, if index.sparse_build_leaf_protos { 1 } else { 0 })?;
        write_csr(&mut w, index.doc_sparse_csr.as_ref().unwrap())?;
    } else {
        write_u8(&mut w, 0)?;
    }

    match text_model {
        Some(TextTreeModelWeights::CrossAttn(tm)) => {
            write_u8(&mut w, 1)?;
            write_u32(&mut w, tm.dim as u32)?;
            write_u8(&mut w, if tm.use_leaf_token_routing { 1 } else { 0 })?;
            write_u8(&mut w, 0)?;
            write_u8(&mut w, if tm.use_sparse_branch_rescue { 1 } else { 0 })?;
            write_u8(&mut w, if tm.use_sparse_leaf_rescue { 1 } else { 0 })?;
            write_u32(&mut w, tm.prefix_tokens as u32)?;
            write_f32(&mut w, tm.log_temp)?;
            write_f32(&mut w, tm.path_weight)?;
            write_f32(&mut w, tm.qb_proto_route_w)?;
            write_f32(&mut w, tm.log_temp_route)?;
            write_f32(&mut w, tm.log_temp_joint)?;

            write_u32(&mut w, tm.root_expert.hidden as u32)?;
            write_f32(&mut w, tm.root_expert.max_norm)?;
            write_f32_slice(&mut w, &tm.root_expert.fc1_w)?;
            write_f32_slice(&mut w, &tm.root_expert.fc2_w)?;

            match &tm.token_cross_attn {
                Some(tca) => {
                    write_u8(&mut w, 1)?;
                    write_u32(&mut w, tca.attn_dim as u32)?;
                    write_u32(&mut w, tca.n_heads as u32)?;
                    write_u32(&mut w, tca.tok_proj_rank as u32)?;
                    write_u32(&mut w, tca.sal_hidden as u32)?;
                    write_f32(&mut w, tca.max_norm)?;
                    write_u8(&mut w, if tca.use_dynamic_proto { 1 } else { 0 })?;
                    write_f32_slice(&mut w, &tca.tok_norm_w)?;
                    write_f32_slice(&mut w, &tca.tok_norm_b)?;
                    write_f32_slice(&mut w, &tca.proto_norm_w)?;
                    write_f32_slice(&mut w, &tca.proto_norm_b)?;
                    write_f32_slice(&mut w, &tca.w_q)?;
                    write_f32_slice(&mut w, &tca.w_k)?;
                    write_f32_slice(&mut w, &tca.w_v)?;
                    write_f32_slice(&mut w, &tca.w_o)?;
                    write_f32_slice(&mut w, &tca.sal_fc1_w)?;
                    write_f32_slice(&mut w, &tca.sal_fc1_b)?;
                    write_f32_slice(&mut w, &tca.sal_fc2_w)?;
                    write_f32_slice(&mut w, &tca.sal_fc2_b)?;
                    write_f32_slice(&mut w, &tca.tok_proj_down_w)?;
                    write_f32_slice(&mut w, &tca.tok_proj_up_w)?;
                    write_f32(&mut w, tca.geo_beta)?;
                    write_f32(&mut w, tca.geo_val_gate)?;
                    write_f32(&mut w, tca.proj_val_gate)?;
                    write_f32(&mut w, tca.tok_route_scale)?;
                    write_f32(&mut w, tca.tok_maxsim_weight)?;
                    write_f32(&mut w, tca.leaf_tok_route_w)?;
                    write_f32(&mut w, tca.out_max_norm)?;
                }
                None => write_u8(&mut w, 0)?,
            }

            write_modality_gate(&mut w, tm.modality_gate.as_ref())?;
        }
        Some(TextTreeModelWeights::PolyTree(pt)) => {
            write_u8(&mut w, 2)?;
            write_u32(&mut w, pt.dim as u32)?;
            write_u32(&mut w, pt.n_views as u32)?;
            write_u32(&mut w, pt.attn_dim as u32)?;
            write_u32(&mut w, pt.n_heads as u32)?;
            write_u32(&mut w, pt.prefix_tokens as u32)?;
            write_u8(&mut w, if pt.use_sparse_branch_rescue { 1 } else { 0 })?;
            write_u8(&mut w, if pt.use_sparse_leaf_rescue { 1 } else { 0 })?;
            write_f32(&mut w, pt.out_max_norm)?;
            write_f32(&mut w, pt.delta_max_norm)?;
            write_f32(&mut w, pt.route_bonus)?;
            write_f32(&mut w, pt.code_scale)?;
            write_f32(&mut w, pt.log_poly_beta)?;
            write_f32(&mut w, pt.log_temp)?;
            write_f32(&mut w, pt.route_cls_alpha)?;
            write_f32(&mut w, pt.log_temp_route)?;
            write_f32(&mut w, pt.log_temp_joint)?;
            write_f32_slice(&mut w, &pt.codes)?;
            write_f32_slice(&mut w, &pt.code_norm_w)?;
            write_f32_slice(&mut w, &pt.code_norm_b)?;
            write_f32_slice(&mut w, &pt.tok_norm_w)?;
            write_f32_slice(&mut w, &pt.tok_norm_b)?;
            write_f32_slice(&mut w, &pt.w_q)?;
            write_f32_slice(&mut w, &pt.w_k)?;
            write_f32_slice(&mut w, &pt.w_v)?;
            write_f32_slice(&mut w, &pt.w_o)?;
            write_modality_gate(&mut w, pt.modality_gate.as_ref())?;
        }
        None => write_u8(&mut w, 0)?,
    }
    w.flush()?;
    Ok(())
}

pub fn load_snapshot<P: AsRef<Path>>(
    path: P,
) -> Result<(PackedHtMemIndex, Option<TextTreeModelWeights>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(HtMemError::Format("invalid HTMM magic header".to_string()));
    }
    let version = read_u32(&mut r)?;
    if version != FORMAT_VERSION_V1 && version != FORMAT_VERSION_V2 {
        return Err(HtMemError::Format(format!(
            "unsupported HTMM format version {version}"
        )));
    }

    let mut cfg = HtMemConfig::default();
    cfg.depth = read_u32(&mut r)? as usize;
    cfg.n_branches = read_u32(&mut r)? as usize;
    cfg.max_leaf_docs = read_u32(&mut r)? as usize;
    cfg.balanced = read_u8(&mut r)? != 0;
    let part_s = read_str(&mut r)?;
    cfg.partitioner = PartitionerMode::from_name(&part_s)
        .ok_or_else(|| HtMemError::Format(format!("unknown partitioner {part_s}")))?;
    cfg.emeans_min_n = read_u32(&mut r)? as usize;
    cfg.emeans_nepochs = read_f32(&mut r)?;
    let law_s = read_str(&mut r)?;
    cfg.emeans_batch_law = BatchLaw::from_name(&law_s)
        .ok_or_else(|| HtMemError::Format(format!("unknown batch law {law_s}")))?;
    cfg.emeans_u = read_f32(&mut r)?;
    cfg.emeans_lower_factor = read_f32(&mut r)?;
    cfg.emeans_upper_factor = read_f32(&mut r)?;
    cfg.target_fill = read_f32(&mut r)?;
    cfg.min_fill = read_f32(&mut r)?;
    cfg.bias_margin_scale = read_f32(&mut r)?;
    let rov_s = read_str(&mut r)?;
    cfg.root_overlap_mode = RootOverlapMode::from_name(&rov_s)
        .ok_or_else(|| HtMemError::Format(format!("unknown root overlap mode {rov_s}")))?;
    cfg.target_root_overlap = read_f32(&mut r)?;
    cfg.root_overlap_ratio = read_f32(&mut r)?;
    cfg.free_slot_leaf_fill = read_u8(&mut r)? != 0;
    cfg.free_slot_tau_leaf = if read_u8(&mut r)? != 0 {
        Some(read_f32(&mut r)?)
    } else {
        None
    };
    cfg.cold_branch_center_alpha = read_f32(&mut r)?;
    cfg.n_prototypes = read_u32(&mut r)? as usize;
    cfg.enable_dynamic_branches = read_u8(&mut r)? != 0;
    cfg.dynamic_novel_quantile = read_f32(&mut r)?;
    cfg.dynamic_min_branch_docs = read_u32(&mut r)? as usize;
    cfg.dynamic_target_branch_size = read_u32(&mut r)? as usize;
    cfg.seed = read_u64(&mut r)?;
    cfg.cold_alpha_route = read_f32(&mut r)?;
    cfg.cold_alpha_score = read_f32(&mut r)?;
    cfg.use_sparse_branch_rescue = read_u8(&mut r)? != 0;
    cfg.use_sparse_leaf_rescue = read_u8(&mut r)? != 0;

    let mut idx = PackedHtMemIndex::new(cfg);
    idx.root_partitioner_used = read_str(&mut r)?;
    idx.n_docs = read_u32(&mut r)? as usize;
    idx.dim = read_u32(&mut r)? as usize;
    idx.n_branches_actual = read_u32(&mut r)? as usize;
    idx.n_leaves_total = read_u32(&mut r)? as usize;
    idx.total_leaf_entries = read_u32(&mut r)? as usize;
    idx.max_slot = read_u32(&mut r)? as usize;
    idx.max_leaves_per_branch = read_u32(&mut r)? as usize;
    idx.novel_sim_threshold = read_f32(&mut r)?;
    idx.dynamic_min_coherence = read_f32(&mut r)?;

    idx.doc_keys = read_f32_vec(&mut r)?;
    let n_lists = read_u32(&mut r)? as usize;
    idx.leaf_doc_lists = Vec::with_capacity(n_lists);
    for _ in 0..n_lists {
        idx.leaf_doc_lists.push(read_i32_vec(&mut r)?);
    }
    idx.leaf_branch_ids = read_i32_vec(&mut r)?;
    idx.root_protos = read_f32_vec(&mut r)?;
    idx.root_proto_mask = read_bool_vec(&mut r)?;
    idx.branch_summary = read_f32_vec(&mut r)?;
    idx.branch_leaf_centroids = read_f32_vec(&mut r)?;
    idx.branch_leaf_valid = read_bool_vec(&mut r)?;
    idx.branch_leaf_global = read_i32_vec(&mut r)?;

    let n_lvls = read_u32(&mut r)? as usize;
    idx.levels = Vec::with_capacity(n_lvls);
    for _ in 0..n_lvls {
        let n_parents = read_u32(&mut r)? as usize;
        let max_children = read_u32(&mut r)? as usize;
        let n_protos_per_child = read_u32(&mut r)? as usize;
        let dim = read_u32(&mut r)? as usize;
        let protos = read_f32_vec(&mut r)?;
        let proto_mask = read_bool_vec(&mut r)?;
        let child_ids = read_i32_vec(&mut r)?;
        let child_mask = read_bool_vec(&mut r)?;
        idx.levels.push(LevelData {
            n_parents,
            max_children,
            n_protos_per_child,
            dim,
            protos,
            proto_mask,
            child_ids,
            child_mask,
        });
    }

    idx.leaf_keys = read_f32_vec(&mut r)?;
    idx.leaf_doc_ids = read_i32_vec(&mut r)?;
    idx.leaf_slot_mask = read_bool_vec(&mut r)?;
    idx.leaf_centroids_flat = read_f32_vec(&mut r)?;

    idx.doc_to_leaves = vec![Vec::new(); idx.n_docs];
    if idx.cfg.depth == 2 && !idx.branch_leaf_valid.is_empty() {
        let ml = idx.max_leaves_per_branch;
        for b_idx in 0..idx.n_branches_actual {
            for loc_l in 0..ml {
                if idx.branch_leaf_valid[b_idx * ml + loc_l] {
                    let g_id = idx.branch_leaf_global[b_idx * ml + loc_l] as usize;
                    for &di in &idx.leaf_doc_lists[g_id] {
                        idx.doc_to_leaves[di as usize].push((b_idx, loc_l, g_id));
                    }
                }
            }
        }
    } else {
        for (g_id, d_arr) in idx.leaf_doc_lists.iter().enumerate() {
            let ob = idx.leaf_branch_ids[g_id] as usize;
            for &di in d_arr {
                idx.doc_to_leaves[di as usize].push((ob, g_id, g_id));
            }
        }
    }

    if read_u8(&mut r)? != 0 {
        let sm_s = read_str(&mut r)?;
        let sm = SparseScalpelMode::from_name(&sm_s)
            .ok_or_else(|| HtMemError::Format(format!("unknown scalpel mode {sm_s}")))?;
        let gam = read_f32(&mut r)?;
        let bpm_s = read_str(&mut r)?;
        let bpm = SparseProtoMode::from_name(&bpm_s)
            .ok_or_else(|| HtMemError::Format(format!("unknown proto mode {bpm_s}")))?;
        let btk = read_u32(&mut r)? as usize;
        let ltk = read_u32(&mut r)? as usize;
        let blp = read_u8(&mut r)? != 0;
        let sp = read_csr(&mut r)?;
        idx.attach_sparse_keys(sp, Some(sm), Some(gam), Some(bpm), Some(btk), Some(ltk), Some(blp))?;
    }

    let model_tag = read_u8(&mut r)?;
    let text_model = match model_tag {
        0 => None,
        1 => {
            let dim = read_u32(&mut r)? as usize;
            let use_leaf_token_routing = read_u8(&mut r)? != 0;
            let _reserved_leaf_attn = read_u8(&mut r)?;
            let use_sparse_branch_rescue = read_u8(&mut r)? != 0;
            let use_sparse_leaf_rescue = read_u8(&mut r)? != 0;
            let prefix_tokens = read_u32(&mut r)? as usize;
            let log_temp = read_f32(&mut r)?;
            let path_weight = read_f32(&mut r)?;
            let qb_proto_route_w = read_f32(&mut r)?;
            let log_temp_route = read_f32(&mut r)?;
            let log_temp_joint = read_f32(&mut r)?;

            let root_hidden = read_u32(&mut r)? as usize;
            let root_max_norm = read_f32(&mut r)?;
            let fc1_w = read_f32_vec(&mut r)?;
            let fc2_w = read_f32_vec(&mut r)?;
            let root_expert = ResidualMlpWeights {
                dim,
                hidden: root_hidden,
                max_norm: root_max_norm,
                fc1_w,
                fc2_w,
            };

            let token_cross_attn = if read_u8(&mut r)? != 0 {
                let attn_dim = read_u32(&mut r)? as usize;
                let n_heads = read_u32(&mut r)? as usize;
                let tok_proj_rank = read_u32(&mut r)? as usize;
                let sal_hidden = read_u32(&mut r)? as usize;
                let max_norm = read_f32(&mut r)?;
                let use_dynamic_proto = read_u8(&mut r)? != 0;
                Some(TokenCrossAttnWeights {
                    dim,
                    attn_dim,
                    n_heads,
                    tok_proj_rank,
                    sal_hidden,
                    max_norm,
                    use_dynamic_proto,
                    tok_norm_w: read_f32_vec(&mut r)?,
                    tok_norm_b: read_f32_vec(&mut r)?,
                    proto_norm_w: read_f32_vec(&mut r)?,
                    proto_norm_b: read_f32_vec(&mut r)?,
                    w_q: read_f32_vec(&mut r)?,
                    w_k: read_f32_vec(&mut r)?,
                    w_v: read_f32_vec(&mut r)?,
                    w_o: read_f32_vec(&mut r)?,
                    sal_fc1_w: read_f32_vec(&mut r)?,
                    sal_fc1_b: read_f32_vec(&mut r)?,
                    sal_fc2_w: read_f32_vec(&mut r)?,
                    sal_fc2_b: read_f32_vec(&mut r)?,
                    tok_proj_down_w: read_f32_vec(&mut r)?,
                    tok_proj_up_w: read_f32_vec(&mut r)?,
                    geo_beta: read_f32(&mut r)?,
                    geo_val_gate: read_f32(&mut r)?,
                    proj_val_gate: read_f32(&mut r)?,
                    tok_route_scale: read_f32(&mut r)?,
                    tok_maxsim_weight: read_f32(&mut r)?,
                    leaf_tok_route_w: read_f32(&mut r)?,
                    out_max_norm: {
                        let v = read_f32(&mut r)?;
                        if v > 0.0 && v <= 1.0 { v } else { 0.85 }
                    },
                })
            } else {
                None
            };

            let modality_gate = read_modality_gate(&mut r, dim)?;
            Some(TextTreeModelWeights::CrossAttn(CrossAttnModelWeights {
                dim,
                use_leaf_token_routing,
                use_sparse_branch_rescue,
                use_sparse_leaf_rescue,
                prefix_tokens,
                root_expert,
                token_cross_attn,
                modality_gate,
                log_temp,
                path_weight,
                qb_proto_route_w,
                log_temp_route,
                log_temp_joint,
            }))
        }
        2 if version >= FORMAT_VERSION_V2 => {
            let dim = read_u32(&mut r)? as usize;
            let n_views = read_u32(&mut r)? as usize;
            let attn_dim = read_u32(&mut r)? as usize;
            let n_heads = read_u32(&mut r)? as usize;
            let prefix_tokens = read_u32(&mut r)? as usize;
            let use_sparse_branch_rescue = read_u8(&mut r)? != 0;
            let use_sparse_leaf_rescue = read_u8(&mut r)? != 0;
            let out_max_norm = read_f32(&mut r)?;
            let delta_max_norm = read_f32(&mut r)?;
            let route_bonus = read_f32(&mut r)?;
            let code_scale = read_f32(&mut r)?;
            let log_poly_beta = read_f32(&mut r)?;
            let log_temp = read_f32(&mut r)?;
            let route_cls_alpha = read_f32(&mut r)?;
            let log_temp_route = read_f32(&mut r)?;
            let log_temp_joint = read_f32(&mut r)?;
            let codes = read_f32_vec(&mut r)?;
            let code_norm_w = read_f32_vec(&mut r)?;
            let code_norm_b = read_f32_vec(&mut r)?;
            let tok_norm_w = read_f32_vec(&mut r)?;
            let tok_norm_b = read_f32_vec(&mut r)?;
            let w_q = read_f32_vec(&mut r)?;
            let w_k = read_f32_vec(&mut r)?;
            let w_v = read_f32_vec(&mut r)?;
            let w_o = read_f32_vec(&mut r)?;
            let modality_gate = read_modality_gate(&mut r, dim)?;
            Some(TextTreeModelWeights::PolyTree(PolyTreeModelWeights {
                dim,
                n_views,
                attn_dim,
                n_heads,
                prefix_tokens,
                use_sparse_branch_rescue,
                use_sparse_leaf_rescue,
                out_max_norm,
                delta_max_norm,
                route_bonus,
                code_scale,
                log_poly_beta,
                log_temp,
                route_cls_alpha,
                log_temp_route,
                log_temp_joint,
                codes,
                code_norm_w,
                code_norm_b,
                tok_norm_w,
                tok_norm_b,
                w_q,
                w_k,
                w_v,
                w_o,
                modality_gate,
            }))
        }
        other => {
            return Err(HtMemError::Format(format!(
                "unsupported HTMM neural model tag {other} for version {version}"
            )));
        }
    };

    Ok((idx, text_model))
}

pub fn read_f32_matrix_bin<P: AsRef<Path>>(path: P) -> Result<(Vec<f32>, usize, usize)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let n_rows = read_u64(&mut r)? as usize;
    let n_cols = read_u64(&mut r)? as usize;
    let total = n_rows * n_cols;
    let mut raw = vec![0u8; total * 4];
    r.read_exact(&mut raw)?;
    let mut data = Vec::with_capacity(total);
    for ch in raw.chunks_exact(4) {
        data.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok((data, n_rows, n_cols))
}

pub fn read_csr_bin<P: AsRef<Path>>(path: P) -> Result<CsrMatrix> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    read_csr(&mut r)
}

pub fn read_encoded_queries_bin<P: AsRef<Path>>(
    path: P,
) -> Result<(usize, usize, usize, Vec<f32>, Vec<f32>, Vec<bool>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let n_q = read_u64(&mut r)? as usize;
    let seq_len = read_u64(&mut r)? as usize;
    let dim = read_u64(&mut r)? as usize;
    let cls_norm = read_f32_vec(&mut r)?;
    let h_tok = read_f32_vec(&mut r)?;
    let raw_mask = read_bool_vec(&mut r)?;
    Ok((n_q, seq_len, dim, cls_norm, h_tok, raw_mask))
}

pub fn write_search_results_bin<P: AsRef<Path>>(
    path: P,
    results: &[crate::index::SearchResult],
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    write_u64(&mut w, results.len() as u64)?;
    for res in results {
        write_f32(&mut w, res.active_pct)?;
        write_i32_slice(&mut w, &res.doc_ids)?;
        write_f32_slice(&mut w, &res.scores)?;
    }
    w.flush()?;
    Ok(())
}
