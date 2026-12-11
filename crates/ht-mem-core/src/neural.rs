use crate::error::{HtMemError, Result};
use crate::index::{PackedHtMemIndex, SearchResult};
use crate::math::{
    dedup_topk_desc, dot_f32, l2_norm_f32, l2_normalize_vec, l2_normalize_vec_in_place,
    layer_norm_into, linear_forward, logsumexp_scaled_masked, sgemm_nt, sigmoid, silu,
    softmax_in_place, topk_desc_indices, zscore,
};
use crate::sparse::{compute_sparse_query_stats, CsrMatrix};

#[derive(Debug, Clone)]
pub struct ResidualMlpWeights {
    pub dim: usize,
    pub hidden: usize,
    pub max_norm: f32,
    pub fc1_w: Vec<f32>,
    pub fc2_w: Vec<f32>,
}

impl ResidualMlpWeights {
    pub fn forward(&self, q: &[f32]) -> Vec<f32> {
        let mut h = linear_forward(q, &self.fc1_w, None, self.hidden, self.dim);
        for v in h.iter_mut() {
            *v = silu(*v);
        }
        let raw = linear_forward(&h, &self.fc2_w, None, self.dim, self.hidden);
        let nrm = l2_norm_f32(&raw).max(1e-8);
        let scale = (self.max_norm / nrm).min(1.0);
        let mut out = vec![0.0f32; self.dim];
        for d in 0..self.dim {
            out[d] = q[d] + raw[d] * scale;
        }
        l2_normalize_vec_in_place(&mut out, 1e-12);
        out
    }
}

#[derive(Debug, Clone)]
pub struct ModalityGateWeights {
    pub dim: usize,
    pub gate_hidden: usize,
    pub use_adaptive: bool,
    pub base_logits: [f32; 2],
    pub fc_dn_w: Vec<f32>,
    pub fc_dn_b: Vec<f32>,
    pub fc_stats_w: Vec<f32>,
    pub fc_stats_b: Vec<f32>,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub fc_out_w: Vec<f32>,
}

impl ModalityGateWeights {
    pub fn forward(
        &self,
        q_dn: &[f32],
        sparse_stats: &[f32; 5],
        dn_branch_margin: f32,
        sp_branch_margin: f32,
    ) -> (f32, f32) {
        let b0 = 2.5 * (self.base_logits[0] / 2.5).tanh();
        let b1 = 2.5 * (self.base_logits[1] / 2.5).tanh();
        if !self.use_adaptive || self.fc_out_w.is_empty() {
            return (sigmoid(b0), sigmoid(b1));
        }
        let stats7 = [
            sparse_stats[0],
            sparse_stats[1],
            sparse_stats[2],
            sparse_stats[3],
            sparse_stats[4],
            dn_branch_margin.clamp(0.0, 5.0) / 5.0,
            sp_branch_margin.clamp(0.0, 5.0) / 5.0,
        ];
        let h_dn = linear_forward(
            q_dn,
            &self.fc_dn_w,
            Some(&self.fc_dn_b),
            self.gate_hidden,
            self.dim,
        );
        let h_st = linear_forward(&stats7, &self.fc_stats_w, Some(&self.fc_stats_b), 16, 7);
        let mut cat = Vec::with_capacity(self.gate_hidden + 16);
        cat.extend_from_slice(&h_dn);
        cat.extend_from_slice(&h_st);
        let mut h = vec![0.0f32; cat.len()];
        layer_norm_into(&cat, &self.ln_w, &self.ln_b, 1e-5, &mut h);
        for v in h.iter_mut() {
            *v = silu(*v);
        }
        let out2 = linear_forward(&h, &self.fc_out_w, None, 2, self.gate_hidden + 16);
        let d0 = 1.6 * (out2[0] / 1.6).tanh();
        let d1 = 1.6 * (out2[1] / 1.6).tanh();
        (sigmoid(b0 + d0), sigmoid(b1 + d1))
    }
}

#[derive(Debug, Clone)]
pub struct TokenCrossAttnWeights {
    pub dim: usize,
    pub attn_dim: usize,
    pub n_heads: usize,
    pub tok_proj_rank: usize,
    pub sal_hidden: usize,
    pub max_norm: f32,
    pub use_dynamic_proto: bool,
    pub tok_norm_w: Vec<f32>,
    pub tok_norm_b: Vec<f32>,
    pub proto_norm_w: Vec<f32>,
    pub proto_norm_b: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub sal_fc1_w: Vec<f32>,
    pub sal_fc1_b: Vec<f32>,
    pub sal_fc2_w: Vec<f32>,
    pub sal_fc2_b: Vec<f32>,
    pub tok_proj_down_w: Vec<f32>,
    pub tok_proj_up_w: Vec<f32>,
    pub geo_beta: f32,
    pub geo_val_gate: f32,
    pub proj_val_gate: f32,
    pub tok_route_scale: f32,
    pub tok_maxsim_weight: f32,
    pub leaf_tok_route_w: f32,
    pub leaf_ctx_gate: f32,
}

struct EncodedTokens {
    seq_len: usize,
    h_space: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    sal_bias: Vec<f32>,
    sal_w_content: Vec<f32>,
    content_mask: Vec<bool>,
    content_only: Vec<bool>,
}

impl TokenCrossAttnWeights {
    fn encode_tokens(&self, h_tok: &[f32], seq_len: usize, content_mask: &[bool]) -> EncodedTokens {
        let dim = self.dim;
        let head_dim = self.attn_dim / self.n_heads;

        let mut h_norm = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            layer_norm_into(
                &h_tok[t * dim..(t + 1) * dim],
                &self.tok_norm_w,
                &self.tok_norm_b,
                1e-5,
                &mut h_norm[t * dim..(t + 1) * dim],
            );
        }

        let mut down = vec![0.0f32; seq_len * self.tok_proj_rank];
        sgemm_nt(&h_norm, &self.tok_proj_down_w, &mut down, seq_len, self.tok_proj_rank, dim);
        for x in down.iter_mut() {
            *x = silu(*x);
        }
        let mut h_space = vec![0.0f32; seq_len * dim];
        sgemm_nt(&down, &self.tok_proj_up_w, &mut h_space, seq_len, dim, self.tok_proj_rank);
        for t in 0..seq_len {
            let hs = &mut h_space[t * dim..(t + 1) * dim];
            let ht = &h_tok[t * dim..(t + 1) * dim];
            for d in 0..dim {
                hs[d] = ht[d] + 0.30 * hs[d];
            }
            l2_normalize_vec_in_place(hs, 1e-12);
        }

        let mut k_flat = vec![0.0f32; seq_len * self.attn_dim];
        let mut v_flat = vec![0.0f32; seq_len * self.attn_dim];
        sgemm_nt(&h_norm, &self.w_k, &mut k_flat, seq_len, self.attn_dim, dim);
        sgemm_nt(&h_norm, &self.w_v, &mut v_flat, seq_len, self.attn_dim, dim);

        let mut k = vec![0.0f32; self.n_heads * seq_len * head_dim];
        let mut v = vec![0.0f32; self.n_heads * seq_len * head_dim];
        for t in 0..seq_len {
            for h in 0..self.n_heads {
                let s_off = t * self.attn_dim + h * head_dim;
                let d_off = (h * seq_len + t) * head_dim;
                k[d_off..d_off + head_dim].copy_from_slice(&k_flat[s_off..s_off + head_dim]);
                v[d_off..d_off + head_dim].copy_from_slice(&v_flat[s_off..s_off + head_dim]);
            }
        }

        let mut sal_h = vec![0.0f32; seq_len * self.sal_hidden];
        sgemm_nt(&h_norm, &self.sal_fc1_w, &mut sal_h, seq_len, self.sal_hidden, dim);
        for t in 0..seq_len {
            let row = &mut sal_h[t * self.sal_hidden..(t + 1) * self.sal_hidden];
            for j in 0..self.sal_hidden {
                row[j] = silu(row[j] + self.sal_fc1_b[j]);
            }
        }
        let mut sal_bias = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            let row = &sal_h[t * self.sal_hidden..(t + 1) * self.sal_hidden];
            sal_bias[t] = dot_f32(row, &self.sal_fc2_w) + self.sal_fc2_b[0];
        }

        let mut content_only = content_mask.to_vec();
        if seq_len > 1 && content_only[1..].iter().any(|&m| m) {
            content_only[0] = false;
        }
        let mut sal_w_content = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            sal_w_content[t] = if content_only[t] { sal_bias[t] } else { -1e4 };
        }
        softmax_in_place(&mut sal_w_content);

        EncodedTokens {
            seq_len,
            h_space,
            k,
            v,
            sal_bias,
            sal_w_content,
            content_mask: content_mask.to_vec(),
            content_only,
        }
    }

    fn attend_node_vectors(
        &self,
        node_vecs: &[f32],
        n_nodes: usize,
        geo_aff: &[f32],
        enc: &EncodedTokens,
    ) -> Vec<f32> {
        let dim = self.dim;
        let seq_len = enc.seq_len;
        let head_dim = self.attn_dim / self.n_heads;
        let inv_sqrt = 1.0 / (head_dim as f32).sqrt();
        let beta = self.geo_beta.clamp(1.0, 24.0);
        let geo_g = self.geo_val_gate.clamp(0.0, 0.85);
        let proj_g = self.proj_val_gate.clamp(0.0, 1.5);

        let mut p_norm = vec![0.0f32; n_nodes * dim];
        for ni in 0..n_nodes {
            layer_norm_into(
                &node_vecs[ni * dim..(ni + 1) * dim],
                &self.proto_norm_w,
                &self.proto_norm_b,
                1e-5,
                &mut p_norm[ni * dim..(ni + 1) * dim],
            );
        }
        let mut q_all = vec![0.0f32; n_nodes * self.attn_dim];
        sgemm_nt(&p_norm, &self.w_q, &mut q_all, n_nodes, self.attn_dim, dim);

        let mut ctx_all = vec![0.0f32; n_nodes * self.attn_dim];
        let mut mean_attn_all = vec![0.0f32; n_nodes * seq_len];
        let mut head_scores = vec![0.0f32; seq_len];
        let inv_h = 1.0 / (self.n_heads as f32);

        for ni in 0..n_nodes {
            let aff_row = &geo_aff[ni * seq_len..(ni + 1) * seq_len];
            let ma_row = &mut mean_attn_all[ni * seq_len..(ni + 1) * seq_len];
            let ctx_row = &mut ctx_all[ni * self.attn_dim..(ni + 1) * self.attn_dim];
            for h in 0..self.n_heads {
                let qh = &q_all[ni * self.attn_dim + h * head_dim..ni * self.attn_dim + (h + 1) * head_dim];
                for t in 0..seq_len {
                    if !enc.content_mask[t] {
                        head_scores[t] = -1e4;
                    } else {
                        let k_off = (h * seq_len + t) * head_dim;
                        head_scores[t] = dot_f32(qh, &enc.k[k_off..k_off + head_dim]) * inv_sqrt
                            + beta * aff_row[t]
                            + enc.sal_bias[t];
                    }
                }
                softmax_in_place(&mut head_scores);
                let c_dst = &mut ctx_row[h * head_dim..(h + 1) * head_dim];
                for t in 0..seq_len {
                    let w = head_scores[t];
                    ma_row[t] += w * inv_h;
                    let v_off = (h * seq_len + t) * head_dim;
                    let vh = &enc.v[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        c_dst[d] += w * vh[d];
                    }
                }
            }
        }

        let mut delta_all = vec![0.0f32; n_nodes * dim];
        sgemm_nt(&ctx_all, &self.w_o, &mut delta_all, n_nodes, dim, self.attn_dim);

        let mut out = vec![0.0f32; n_nodes * dim];
        let mut geo_ctx = vec![0.0f32; dim];
        for ni in 0..n_nodes {
            geo_ctx.fill(0.0);
            let ma_row = &mean_attn_all[ni * seq_len..(ni + 1) * seq_len];
            for t in 0..seq_len {
                let w = ma_row[t];
                let hs = &enc.h_space[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    geo_ctx[d] += w * hs[d];
                }
            }
            l2_normalize_vec_in_place(&mut geo_ctx, 1e-12);

            let delta = &delta_all[ni * dim..(ni + 1) * dim];
            let d_nrm = l2_norm_f32(delta).max(1e-8);
            let d_scale = (self.max_norm / d_nrm).min(1.0);
            let dst = &mut out[ni * dim..(ni + 1) * dim];
            for d in 0..dim {
                dst[d] = geo_g * geo_ctx[d] + proj_g * (delta[d] * d_scale);
            }
            let out_nrm = l2_norm_f32(dst).max(1e-8);
            let out_scale = (0.85f32 / out_nrm).min(1.0);
            if out_scale < 1.0 {
                for v in dst.iter_mut() {
                    *v *= out_scale;
                }
            }
        }
        out
    }

    fn forward_branches(
        &self,
        q0: &[f32],
        enc: &EncodedTokens,
        index: &PackedHtMemIndex,
    ) -> (Vec<f32>, Vec<f32>) {
        let dim = self.dim;
        let seq_len = enc.seq_len;
        let n_b = index.n_branches_actual;
        let n_p = index.cfg.n_prototypes;
        let tot_p = n_b * n_p;

        let mut tok_proto_sims = vec![0.0f32; seq_len * tot_p];
        sgemm_nt(
            &enc.h_space,
            &index.root_protos,
            &mut tok_proto_sims,
            seq_len,
            tot_p,
            dim,
        );

        let mut geo_aff = vec![0.0f32; n_b * seq_len];
        for t in 0..seq_len {
            let row = &tok_proto_sims[t * tot_p..(t + 1) * tot_p];
            for b in 0..n_b {
                let mut mx = -1e4f32;
                let base = b * n_p;
                for p in 0..n_p {
                    if index.root_proto_mask[base + p] {
                        let s = row[base + p];
                        if s > mx {
                            mx = s;
                        }
                    }
                }
                geo_aff[b * seq_len + t] = mx;
            }
        }

        let mut node_vecs = vec![0.0f32; n_b * dim];
        if self.use_dynamic_proto {
            let mut p_logits = vec![0.0f32; n_p];
            let mut dyn_p = vec![0.0f32; dim];
            for b in 0..n_b {
                for p in 0..n_p {
                    if index.root_proto_mask[b * n_p + p] {
                        let off = (b * n_p + p) * dim;
                        p_logits[p] = 10.0 * dot_f32(q0, &index.root_protos[off..off + dim]);
                    } else {
                        p_logits[p] = -1e4;
                    }
                }
                softmax_in_place(&mut p_logits);
                dyn_p.fill(0.0);
                for p in 0..n_p {
                    let w = p_logits[p];
                    let off = (b * n_p + p) * dim;
                    for d in 0..dim {
                        dyn_p[d] += w * index.root_protos[off + d];
                    }
                }
                let bs = &index.branch_summary[b * dim..(b + 1) * dim];
                let dst = &mut node_vecs[b * dim..(b + 1) * dim];
                for d in 0..dim {
                    dst[d] = 0.5 * bs[d] + 0.5 * dyn_p[d];
                }
                l2_normalize_vec_in_place(dst, 1e-12);
            }
        } else {
            node_vecs.copy_from_slice(&index.branch_summary);
        }

        let branch_delta = self.attend_node_vectors(&node_vecs, n_b, &geo_aff, enc);

        let maxsim_w = self.tok_maxsim_weight.clamp(0.0, 1.0);
        let route_s = self.tok_route_scale.clamp(0.0, 1.0);
        let mut tok_bonus = vec![0.0f32; n_b];
        for b in 0..n_b {
            let aff_row = &geo_aff[b * seq_len..(b + 1) * seq_len];
            let sal_sim = dot_f32(&enc.sal_w_content, aff_row);
            let lse_sim = logsumexp_scaled_masked(aff_row, &enc.content_only, 10.0);
            tok_bonus[b] = maxsim_w * lse_sim + route_s * sal_sim;
        }
        (branch_delta, tok_bonus)
    }

    fn leaf_token_route_bonus_selected(
        &self,
        enc: &EncodedTokens,
        top_b: &[usize],
        index: &PackedHtMemIndex,
    ) -> Vec<f32> {
        let dim = self.dim;
        let seq_len = enc.seq_len;
        let max_l = index.max_leaves_per_branch;
        let k_b = top_b.len();

        let mut valid_cents = Vec::with_capacity(k_b * max_l * dim);
        let mut valid_pos = Vec::with_capacity(k_b * max_l);
        for (bi, &bid) in top_b.iter().enumerate() {
            for li in 0..max_l {
                if index.branch_leaf_valid[bid * max_l + li] {
                    let off = (bid * max_l + li) * dim;
                    valid_cents.extend_from_slice(&index.branch_leaf_centroids[off..off + dim]);
                    valid_pos.push(bi * max_l + li);
                }
            }
        }
        let n_val = valid_pos.len();
        let mut out = vec![-1e4f32; k_b * max_l];
        if n_val == 0 {
            return out;
        }
        let mut sims = vec![0.0f32; n_val * seq_len];
        sgemm_nt(&valid_cents, &enc.h_space, &mut sims, n_val, seq_len, dim);
        let w = self.leaf_tok_route_w.clamp(0.0, 0.8);
        for (vi, &pos) in valid_pos.iter().enumerate() {
            let row = &sims[vi * seq_len..(vi + 1) * seq_len];
            let sal_sim = dot_f32(&enc.sal_w_content, row);
            let lse_sim = logsumexp_scaled_masked(row, &enc.content_only, 10.0);
            out[pos] = w * (0.5 * lse_sim + 0.5 * sal_sim);
        }
        out
    }

    fn refine_leaf_queries(
        &self,
        base_qs: &[f32],
        leaf_cents: &[f32],
        n_leaves: usize,
        enc: &EncodedTokens,
    ) -> Vec<f32> {
        let dim = self.dim;
        let seq_len = enc.seq_len;
        let mut geo_aff = vec![0.0f32; n_leaves * seq_len];
        sgemm_nt(leaf_cents, &enc.h_space, &mut geo_aff, n_leaves, seq_len, dim);
        let delta = self.attend_node_vectors(leaf_cents, n_leaves, &geo_aff, enc);
        let gate = self.leaf_ctx_gate.clamp(0.0, 1.0);
        let mut out = vec![0.0f32; n_leaves * dim];
        for li in 0..n_leaves {
            let dst = &mut out[li * dim..(li + 1) * dim];
            let bq = &base_qs[li * dim..(li + 1) * dim];
            let dl = &delta[li * dim..(li + 1) * dim];
            for d in 0..dim {
                dst[d] = bq[d] + gate * dl[d];
            }
            l2_normalize_vec_in_place(dst, 1e-12);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct CrossAttnModelWeights {
    pub dim: usize,
    pub use_leaf_token_routing: bool,
    pub use_leaf_token_attn: bool,
    pub use_sparse_branch_rescue: bool,
    pub use_sparse_leaf_rescue: bool,
    pub prefix_tokens: usize,
    pub root_expert: ResidualMlpWeights,
    pub token_cross_attn: Option<TokenCrossAttnWeights>,
    pub modality_gate: Option<ModalityGateWeights>,
    pub log_temp: f32,
    pub path_weight: f32,
    pub qb_proto_route_w: f32,
    pub log_temp_route: f32,
    pub log_temp_joint: f32,
}

#[derive(Debug, Clone)]
pub struct PolyTreeModelWeights {
    pub dim: usize,
    pub n_views: usize,
    pub attn_dim: usize,
    pub n_heads: usize,
    pub prefix_tokens: usize,
    pub use_sparse_branch_rescue: bool,
    pub use_sparse_leaf_rescue: bool,
    pub out_max_norm: f32,
    pub delta_max_norm: f32,
    pub route_bonus: f32,
    pub code_scale: f32,
    pub log_poly_beta: f32,
    pub log_temp: f32,
    pub route_cls_alpha: f32,
    pub log_temp_route: f32,
    pub log_temp_joint: f32,
    pub codes: Vec<f32>,
    pub code_norm_w: Vec<f32>,
    pub code_norm_b: Vec<f32>,
    pub tok_norm_w: Vec<f32>,
    pub tok_norm_b: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub modality_gate: Option<ModalityGateWeights>,
}

#[derive(Debug, Clone)]
pub enum TextTreeModelWeights {
    CrossAttn(CrossAttnModelWeights),
    PolyTree(PolyTreeModelWeights),
}

impl TextTreeModelWeights {
    pub fn head_type(&self) -> &'static str {
        match self {
            TextTreeModelWeights::CrossAttn(_) => "cross_attn",
            TextTreeModelWeights::PolyTree(_) => "polytree",
        }
    }

    pub fn score_encoded_single(
        &self,
        index: &PackedHtMemIndex,
        cls_norm: &[f32],
        h_tok: Option<(&[f32], usize)>,
        raw_mask: Option<&[bool]>,
        q_sparse_row: Option<(&[u32], &[f32])>,
        beam_branches: usize,
        beam_leaves: usize,
        top_k: usize,
    ) -> Result<SearchResult> {
        match self {
            TextTreeModelWeights::CrossAttn(m) => m.score_encoded_single(
                index,
                cls_norm,
                h_tok,
                raw_mask,
                q_sparse_row,
                beam_branches,
                beam_leaves,
                top_k,
            ),
            TextTreeModelWeights::PolyTree(m) => m.score_encoded_single(
                index,
                cls_norm,
                h_tok,
                raw_mask,
                q_sparse_row,
                beam_branches,
                beam_leaves,
                top_k,
            ),
        }
    }
}

pub fn build_content_mask(raw_mask: &[bool], prefix_tokens: usize) -> Vec<bool> {
    let seq_len = raw_mask.len();
    let length = raw_mask.iter().filter(|&&m| m).count();
    let mut out = vec![false; seq_len];
    for pos in 0..seq_len {
        if raw_mask[pos] && pos >= 1 + prefix_tokens && pos + 1 < length {
            out[pos] = true;
        }
    }
    if seq_len > 0 {
        out[0] = true;
    }
    out
}

fn log_softmax(logits: &[f32], scale: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut scaled: Vec<f32> = logits.iter().map(|&v| v * scale).collect();
    let mx = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = scaled.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    let lse = mx + (sum.ln() as f32);
    for v in scaled.iter_mut() {
        *v -= lse;
    }
    scaled
}

impl CrossAttnModelWeights {
    pub fn score_encoded_single(
        &self,
        index: &PackedHtMemIndex,
        cls_norm: &[f32],
        h_tok: Option<(&[f32], usize)>,
        raw_mask: Option<&[bool]>,
        q_sparse_row: Option<(&[u32], &[f32])>,
        beam_branches: usize,
        beam_leaves: usize,
        top_k: usize,
    ) -> Result<SearchResult> {
        if index.cfg.depth != 2 {
            return Err(HtMemError::InvalidState(
                "TextTreeModelWeights requires a depth=2 index".to_string(),
            ));
        }
        let dim = self.dim;
        if cls_norm.len() != dim {
            return Err(HtMemError::InvalidArgument(
                "cls_norm dim mismatch".to_string(),
            ));
        }
        let q0 = self.root_expert.forward(&l2_normalize_vec(cls_norm, 1e-12));
        let n_b = index.n_branches_actual;
        let n_p = index.cfg.n_prototypes;
        let mut root_hop = vec![0.0f32; n_b];
        let mut p_buf = vec![0.0f32; n_p];
        for b in 0..n_b {
            let mask_s = &index.root_proto_mask[b * n_p..(b + 1) * n_p];
            for p in 0..n_p {
                if mask_s[p] {
                    let off = (b * n_p + p) * dim;
                    p_buf[p] = dot_f32(&q0, &index.root_protos[off..off + dim]);
                } else {
                    p_buf[p] = 0.0;
                }
            }
            root_hop[b] = logsumexp_scaled_masked(&p_buf, mask_s, 16.0);
        }

        let mut enc_opt: Option<EncodedTokens> = None;
        let (qb_all, r_logits_dn) = match (&self.token_cross_attn, h_tok, raw_mask) {
            (Some(tca), Some((ht, seq_len)), Some(rm)) => {
                let cmask = build_content_mask(rm, self.prefix_tokens);
                let enc = tca.encode_tokens(ht, seq_len, &cmask);
                let (tok_delta, tok_bonus) = tca.forward_branches(&q0, &enc, index);
                let mut qb = vec![0.0f32; n_b * dim];
                let mut r_logits = vec![0.0f32; n_b];
                let w_qb = self.qb_proto_route_w.clamp(0.0, 1.0);
                for b in 0..n_b {
                    let dst = &mut qb[b * dim..(b + 1) * dim];
                    let td = &tok_delta[b * dim..(b + 1) * dim];
                    for d in 0..dim {
                        dst[d] = q0[d] + td[d];
                    }
                    l2_normalize_vec_in_place(dst, 1e-12);
                    let mask_s = &index.root_proto_mask[b * n_p..(b + 1) * n_p];
                    for p in 0..n_p {
                        if mask_s[p] {
                            let off = (b * n_p + p) * dim;
                            p_buf[p] = dot_f32(dst, &index.root_protos[off..off + dim]);
                        } else {
                            p_buf[p] = 0.0;
                        }
                    }
                    let qb_hop = logsumexp_scaled_masked(&p_buf, mask_s, 16.0);
                    r_logits[b] = (1.0 - w_qb) * root_hop[b] + w_qb * qb_hop + tok_bonus[b];
                }
                enc_opt = Some(enc);
                (qb, r_logits)
            }
            _ => {
                let mut qb = vec![0.0f32; n_b * dim];
                for b in 0..n_b {
                    qb[b * dim..(b + 1) * dim].copy_from_slice(&q0);
                }
                (qb, root_hop)
            }
        };

        let use_dual = index.has_sparse
            && self.modality_gate.is_some()
            && q_sparse_row.is_some()
            && !q_sparse_row.unwrap().0.is_empty();

        let kb = beam_branches.min(n_b).max(1);
        let pw = (self.path_weight * 0.12).clamp(0.0, 0.08);
        let temp_r = if use_dual {
            self.log_temp_route.exp().clamp(1.0, 12.0)
        } else {
            3.5
        };

        let mut q_buf = if use_dual {
            vec![0.0f32; index.sparse_vocab_dim]
        } else {
            Vec::new()
        };
        let mut a_r = 0.0f32;
        let mut a_s = 0.0f32;

        let (r_comb, r_lp, top_b) = if use_dual {
            let (q_cols, q_vals) = q_sparse_row.unwrap();
            for (&c, &v) in q_cols.iter().zip(q_vals.iter()) {
                let ci = c as usize;
                if ci < q_buf.len() {
                    q_buf[ci] = v;
                }
            }
            let single_csr = CsrMatrix {
                n_rows: 1,
                n_cols: index.sparse_vocab_dim,
                indptr: vec![0, q_cols.len()],
                indices: q_cols.to_vec(),
                data: q_vals.to_vec(),
            };
            let sp_stats = compute_sparse_query_stats(&single_csr)[0];
            let sp_b = index
                .branch_sparse_protos_csr
                .as_ref()
                .map(|m| m.dot_dense(&q_buf))
                .unwrap_or_else(|| vec![0.0f32; n_b]);
            let dn_z = zscore(&r_logits_dn, 0.02);
            let sp_z = zscore(&sp_b, 0.02);
            let margin_of = |xs: &[f32]| -> f32 {
                if xs.len() < 2 {
                    return 0.0;
                }
                let t2 = topk_desc_indices(xs, 2);
                xs[t2[0]] - xs[t2[1]]
            };
            let (ar, a_sc) = self.modality_gate.as_ref().unwrap().forward(
                &q0,
                &sp_stats,
                margin_of(&dn_z),
                margin_of(&sp_z),
            );
            a_r = ar;
            a_s = a_sc;
            if self.use_sparse_branch_rescue {
                let rc: Vec<f32> = dn_z
                    .iter()
                    .zip(sp_z.iter())
                    .map(|(&d, &s)| (1.0 - a_r) * d + a_r * s)
                    .collect();
                let rlp = log_softmax(&rc, temp_r);
                let tb = topk_desc_indices(&rc, kb);
                (rc, rlp, tb)
            } else {
                let rlp = log_softmax(&r_logits_dn, 12.0);
                let tb = topk_desc_indices(&r_logits_dn, kb);
                (dn_z, rlp, tb)
            }
        } else {
            let rlp = log_softmax(&r_logits_dn, 12.0);
            let tb = topk_desc_indices(&r_logits_dn, kb);
            (r_logits_dn.clone(), rlp, tb)
        };

        let max_l = index.max_leaves_per_branch;
        let k_b = top_b.len();
        let bonus_all = if self.use_leaf_token_routing {
            if let (Some(ref tca), Some(ref enc)) = (&self.token_cross_attn, &enc_opt) {
                Some(tca.leaf_token_route_bonus_selected(enc, &top_b, index))
            } else {
                None
            }
        } else {
            None
        };

        let mut l_logits_dn = vec![-1e4f32; k_b * max_l];
        for (bi, &bid) in top_b.iter().enumerate() {
            let qb = &qb_all[bid * dim..(bid + 1) * dim];
            let cents_b = &index.branch_leaf_centroids[bid * max_l * dim..(bid + 1) * max_l * dim];
            let valid_b = &index.branch_leaf_valid[bid * max_l..(bid + 1) * max_l];
            for li in 0..max_l {
                if !valid_b[li] {
                    continue;
                }
                let mut sc = dot_f32(qb, &cents_b[li * dim..(li + 1) * dim]);
                if let Some(ref bn) = bonus_all {
                    sc += bn[bi * max_l + li];
                }
                l_logits_dn[bi * max_l + li] = sc;
            }
        }

        let do_leaf_rescue =
            use_dual && self.use_sparse_leaf_rescue && !index.branch_leaf_sp_csrs.is_empty();
        let mut comb_route = vec![-1e9f32; k_b * max_l];
        let mut comb_lp = vec![-1e9f32; k_b * max_l];

        if do_leaf_rescue {
            let mut valid_positions = Vec::new();
            let mut dn_v = Vec::new();
            let mut sp_v = Vec::new();
            for (bi, &bid) in top_b.iter().enumerate() {
                let sp_b = index.branch_leaf_sp_csrs[bid].dot_dense(&q_buf);
                let mut ord = 0usize;
                for li in 0..max_l {
                    if !index.branch_leaf_valid[bid * max_l + li] {
                        continue;
                    }
                    valid_positions.push((bi, li));
                    dn_v.push(l_logits_dn[bi * max_l + li]);
                    sp_v.push(sp_b.get(ord).copied().unwrap_or(0.0));
                    ord += 1;
                }
            }
            let dn_z = zscore(&dn_v, 0.02);
            let sp_z = zscore(&sp_v, 0.02);
            let mut l_comb = vec![-1e4f32; k_b * max_l];
            for (idx, &(bi, li)) in valid_positions.iter().enumerate() {
                l_comb[bi * max_l + li] = (1.0 - a_r) * dn_z[idx] + a_r * sp_z[idx];
            }
            for (bi, &bid) in top_b.iter().enumerate() {
                let row = &l_comb[bi * max_l..(bi + 1) * max_l];
                let l_lp = log_softmax(row, temp_r);
                for li in 0..max_l {
                    if index.branch_leaf_valid[bid * max_l + li] {
                        comb_route[bi * max_l + li] = 0.35 * r_comb[bid] + l_comb[bi * max_l + li];
                        comb_lp[bi * max_l + li] = r_lp[bid] + l_lp[li];
                    }
                }
            }
        } else {
            for (bi, &bid) in top_b.iter().enumerate() {
                let row = &l_logits_dn[bi * max_l..(bi + 1) * max_l];
                let l_lp = log_softmax(row, 12.0);
                for li in 0..max_l {
                    if index.branch_leaf_valid[bid * max_l + li] {
                        comb_route[bi * max_l + li] = 0.35 * r_logits_dn[bid] + row[li];
                        comb_lp[bi * max_l + li] = r_lp[bid] + l_lp[li];
                    }
                }
            }
        }

        let n_valid: usize = top_b
            .iter()
            .map(|&bid| {
                index.branch_leaf_valid[bid * max_l..(bid + 1) * max_l]
                    .iter()
                    .filter(|&&v| v)
                    .count()
            })
            .sum();
        let kl = beam_leaves.min(n_valid).max(1);
        let top_pos = topk_desc_indices(&comb_route, kl);

        let mut sel_g_ids = Vec::with_capacity(kl);
        let mut sel_lp = Vec::with_capacity(kl);
        let mut base_q_leaves = vec![0.0f32; kl * dim];
        let mut sel_cents = vec![0.0f32; kl * dim];
        for (i, &pos) in top_pos.iter().enumerate() {
            let bi = pos / max_l;
            let loc_l = pos % max_l;
            let bid = top_b[bi];
            let g_id = index.branch_leaf_global[bid * max_l + loc_l] as usize;
            sel_g_ids.push(g_id);
            sel_lp.push(comb_lp[pos]);
            base_q_leaves[i * dim..(i + 1) * dim]
                .copy_from_slice(&qb_all[bid * dim..(bid + 1) * dim]);
            let c_off = (bid * max_l + loc_l) * dim;
            sel_cents[i * dim..(i + 1) * dim]
                .copy_from_slice(&index.branch_leaf_centroids[c_off..c_off + dim]);
        }

        let q_leaves = if self.use_leaf_token_attn {
            if let (Some(ref tca), Some(ref enc)) = (&self.token_cross_attn, &enc_opt) {
                tca.refine_leaf_queries(&base_q_leaves, &sel_cents, kl, enc)
            } else {
                base_q_leaves
            }
        } else {
            base_q_leaves
        };

        let max_slot = index.max_slot;
        let mut cand_docs = Vec::with_capacity(kl * max_slot);
        let mut dn_v = Vec::with_capacity(kl * max_slot);
        let mut sp_v = Vec::with_capacity(kl * max_slot);

        for (i, &g_id) in sel_g_ids.iter().enumerate() {
            let ql = &q_leaves[i * dim..(i + 1) * dim];
            let lp_bonus = pw * sel_lp[i];
            let base = g_id * max_slot;
            for si in 0..max_slot {
                if !index.leaf_slot_mask[base + si] {
                    continue;
                }
                let di = index.leaf_doc_ids[base + si];
                let k_off = (base + si) * dim;
                let sc = dot_f32(ql, &index.leaf_keys[k_off..k_off + dim]) + lp_bonus;
                cand_docs.push(di);
                dn_v.push(sc);
                if use_dual {
                    let leaf_csr = &index.leaf_sparse_csrs[g_id];
                    let sp_s = if si < leaf_csr.n_rows {
                        leaf_csr.row_dot_dense(si, &q_buf)
                    } else {
                        0.0
                    };
                    sp_v.push(sp_s);
                }
            }
        }

        let visited = cand_docs.len();
        let fused = if use_dual {
            let dn_z = zscore(&dn_v, 0.02);
            let sp_z = zscore(&sp_v, 0.02);
            dn_z.iter()
                .zip(sp_z.iter())
                .map(|(&d, &s)| (1.0 - a_s) * d + a_s * s)
                .collect::<Vec<f32>>()
        } else {
            dn_v
        };

        let mut cand_pairs: Vec<(f32, i32)> = Vec::with_capacity(visited);
        for (&di, &fv) in cand_docs.iter().zip(fused.iter()) {
            if di >= 0 {
                cand_pairs.push((fv, di));
            }
        }
        let (doc_ids, scores) = dedup_topk_desc(&mut cand_pairs, top_k);

        Ok(SearchResult {
            doc_ids,
            scores,
            active_pct: (100.0 * (visited as f32) / (index.n_docs.max(1) as f32)).min(100.0),
        })
    }
}

impl PolyTreeModelWeights {
    pub fn encode_views(
        &self,
        cls_u: &[f32],
        h_tok: Option<(&[f32], usize)>,
        raw_mask: Option<&[bool]>,
    ) -> Vec<f32> {
        let dim = self.dim;
        let n_views = self.n_views;
        let (ht, seq_len, rm) = match (h_tok, raw_mask) {
            (Some((h, sl)), Some(m)) if sl > 0 && m.len() == sl => (h, sl, m),
            _ => {
                let mut out = vec![0.0f32; n_views * dim];
                for vi in 0..n_views {
                    out[vi * dim..(vi + 1) * dim].copy_from_slice(cls_u);
                }
                return out;
            }
        };

        let cmask = build_content_mask(rm, self.prefix_tokens);
        let head_dim = self.attn_dim / self.n_heads;
        let inv_sqrt = 1.0 / (head_dim as f32).sqrt();

        let mut h_n = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            layer_norm_into(
                &ht[t * dim..(t + 1) * dim],
                &self.tok_norm_w,
                &self.tok_norm_b,
                1e-5,
                &mut h_n[t * dim..(t + 1) * dim],
            );
        }

        let mut c_n = vec![0.0f32; n_views * dim];
        for m in 0..n_views {
            layer_norm_into(
                &self.codes[m * dim..(m + 1) * dim],
                &self.code_norm_w,
                &self.code_norm_b,
                1e-5,
                &mut c_n[m * dim..(m + 1) * dim],
            );
        }

        let mut q_flat = vec![0.0f32; n_views * self.attn_dim];
        let mut k_flat = vec![0.0f32; seq_len * self.attn_dim];
        let mut v_flat = vec![0.0f32; seq_len * self.attn_dim];
        sgemm_nt(&c_n, &self.w_q, &mut q_flat, n_views, self.attn_dim, dim);
        sgemm_nt(&h_n, &self.w_k, &mut k_flat, seq_len, self.attn_dim, dim);
        sgemm_nt(&h_n, &self.w_v, &mut v_flat, seq_len, self.attn_dim, dim);

        let mut k = vec![0.0f32; self.n_heads * seq_len * head_dim];
        let mut v = vec![0.0f32; self.n_heads * seq_len * head_dim];
        for t in 0..seq_len {
            for h in 0..self.n_heads {
                let s_off = t * self.attn_dim + h * head_dim;
                let d_off = (h * seq_len + t) * head_dim;
                k[d_off..d_off + head_dim].copy_from_slice(&k_flat[s_off..s_off + head_dim]);
                v[d_off..d_off + head_dim].copy_from_slice(&v_flat[s_off..s_off + head_dim]);
            }
        }

        let mut ctx_all = vec![0.0f32; n_views * self.attn_dim];
        let mut head_scores = vec![0.0f32; seq_len];
        for m in 0..n_views {
            let ctx_row = &mut ctx_all[m * self.attn_dim..(m + 1) * self.attn_dim];
            for h in 0..self.n_heads {
                let qh = &q_flat
                    [m * self.attn_dim + h * head_dim..m * self.attn_dim + (h + 1) * head_dim];
                for t in 0..seq_len {
                    if !cmask[t] {
                        head_scores[t] = -1e4;
                    } else {
                        let k_off = (h * seq_len + t) * head_dim;
                        head_scores[t] = dot_f32(qh, &k[k_off..k_off + head_dim]) * inv_sqrt;
                    }
                }
                softmax_in_place(&mut head_scores);
                let c_dst = &mut ctx_row[h * head_dim..(h + 1) * head_dim];
                for t in 0..seq_len {
                    let w = head_scores[t];
                    let v_off = (h * seq_len + t) * head_dim;
                    let vh = &v[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        c_dst[d] += w * vh[d];
                    }
                }
            }
        }

        let mut delta_all = vec![0.0f32; n_views * dim];
        sgemm_nt(&ctx_all, &self.w_o, &mut delta_all, n_views, dim, self.attn_dim);

        let c_scale = self.code_scale.clamp(0.0, 2.0);
        let mut out = vec![0.0f32; n_views * dim];
        let mut raw_out = vec![0.0f32; dim];
        for m in 0..n_views {
            let delta = &delta_all[m * dim..(m + 1) * dim];
            let d_nrm = l2_norm_f32(delta).max(1e-8);
            let d_scale = (self.delta_max_norm / d_nrm).min(1.0);
            for d in 0..dim {
                raw_out[d] = c_scale * (delta[d] * d_scale);
            }
            let o_nrm = l2_norm_f32(&raw_out).max(1e-8);
            let o_scale = (self.out_max_norm / o_nrm).min(1.0);
            let dst = &mut out[m * dim..(m + 1) * dim];
            for d in 0..dim {
                dst[d] = cls_u[d] + raw_out[d] * o_scale;
            }
            l2_normalize_vec_in_place(dst, 1e-12);
        }
        out
    }

    pub fn score_candidates(&self, y_q: &[f32], cands: &[f32], n_cands: usize) -> Vec<f32> {
        if n_cands == 0 {
            return Vec::new();
        }
        let m = self.n_views;
        let beta = self.log_poly_beta.exp().clamp(1.0, 32.0);
        let mut sims = vec![0.0f32; n_cands * m];
        sgemm_nt(cands, y_q, &mut sims, n_cands, m, self.dim);

        let mut out = vec![0.0f32; n_cands];
        let mut w = vec![0.0f32; m];
        for i in 0..n_cands {
            let row = &sims[i * m..(i + 1) * m];
            for j in 0..m {
                w[j] = beta * row[j];
            }
            softmax_in_place(&mut w);
            out[i] = dot_f32(&w, row);
        }
        out
    }

    pub fn score_encoded_single(
        &self,
        index: &PackedHtMemIndex,
        cls_norm: &[f32],
        h_tok: Option<(&[f32], usize)>,
        raw_mask: Option<&[bool]>,
        q_sparse_row: Option<(&[u32], &[f32])>,
        beam_branches: usize,
        beam_leaves: usize,
        top_k: usize,
    ) -> Result<SearchResult> {
        if index.cfg.depth != 2 {
            return Err(HtMemError::InvalidState(
                "PolyTreeModelWeights requires a depth=2 index".to_string(),
            ));
        }
        let dim = self.dim;
        if cls_norm.len() != dim {
            return Err(HtMemError::InvalidArgument(
                "cls_norm dim mismatch".to_string(),
            ));
        }
        if self.n_heads == 0 || self.attn_dim % self.n_heads != 0 {
            return Err(HtMemError::InvalidState(
                "invalid PolyTreeModelWeights head configuration".to_string(),
            ));
        }

        let cls_u = l2_normalize_vec(cls_norm, 1e-12);
        let y_q = self.encode_views(&cls_u, h_tok, raw_mask);
        let n_b = index.n_branches_actual;
        let n_p = index.cfg.n_prototypes;
        let tot_p = n_b * n_p;
        let p_sims = self.score_candidates(&y_q, &index.root_protos, tot_p);
        let a_cls = sigmoid(self.route_cls_alpha) * 0.5;
        let use_cls_blend = a_cls > 1e-6;

        let mut r_logits_dn = vec![0.0f32; n_b];
        let mut c_buf = if use_cls_blend {
            vec![0.0f32; n_p]
        } else {
            Vec::new()
        };
        for b in 0..n_b {
            let mask_s = &index.root_proto_mask[b * n_p..(b + 1) * n_p];
            let poly_hop = logsumexp_scaled_masked(&p_sims[b * n_p..(b + 1) * n_p], mask_s, 16.0);
            if use_cls_blend {
                for p in 0..n_p {
                    if mask_s[p] {
                        let off = (b * n_p + p) * dim;
                        c_buf[p] = dot_f32(&cls_u, &index.root_protos[off..off + dim]);
                    } else {
                        c_buf[p] = 0.0;
                    }
                }
                let cls_hop = logsumexp_scaled_masked(&c_buf, mask_s, 16.0);
                r_logits_dn[b] = (1.0 - a_cls) * poly_hop + a_cls * cls_hop;
            } else {
                r_logits_dn[b] = poly_hop;
            }
        }

        let use_dual = index.has_sparse
            && self.modality_gate.is_some()
            && q_sparse_row.is_some()
            && !q_sparse_row.unwrap().0.is_empty();

        let kb = beam_branches.min(n_b).max(1);
        let mut q_buf = if use_dual {
            vec![0.0f32; index.sparse_vocab_dim]
        } else {
            Vec::new()
        };
        let mut a_r = 0.0f32;
        let mut a_s = 0.0f32;

        let (r_comb, top_b) = if use_dual {
            let (q_cols, q_vals) = q_sparse_row.unwrap();
            for (&c, &v) in q_cols.iter().zip(q_vals.iter()) {
                let ci = c as usize;
                if ci < q_buf.len() {
                    q_buf[ci] = v;
                }
            }
            let single_csr = CsrMatrix {
                n_rows: 1,
                n_cols: index.sparse_vocab_dim,
                indptr: vec![0, q_cols.len()],
                indices: q_cols.to_vec(),
                data: q_vals.to_vec(),
            };
            let sp_stats = compute_sparse_query_stats(&single_csr)[0];
            let sp_b = index
                .branch_sparse_protos_csr
                .as_ref()
                .map(|m| m.dot_dense(&q_buf))
                .unwrap_or_else(|| vec![0.0f32; n_b]);
            let dn_z = zscore(&r_logits_dn, 0.02);
            let sp_z = zscore(&sp_b, 0.02);
            let margin_of = |xs: &[f32]| -> f32 {
                if xs.len() < 2 {
                    return 0.0;
                }
                let t2 = topk_desc_indices(xs, 2);
                xs[t2[0]] - xs[t2[1]]
            };
            let (ar, a_sc) = self.modality_gate.as_ref().unwrap().forward(
                &cls_u,
                &sp_stats,
                margin_of(&dn_z),
                margin_of(&sp_z),
            );
            a_r = ar;
            a_s = a_sc;
            if self.use_sparse_branch_rescue {
                let rc: Vec<f32> = dn_z
                    .iter()
                    .zip(sp_z.iter())
                    .map(|(&d, &s)| (1.0 - a_r) * d + a_r * s)
                    .collect();
                let tb = topk_desc_indices(&rc, kb);
                (rc, tb)
            } else {
                let tb = topk_desc_indices(&r_logits_dn, kb);
                (dn_z, tb)
            }
        } else {
            let tb = topk_desc_indices(&r_logits_dn, kb);
            (r_logits_dn.clone(), tb)
        };

        let max_l = index.max_leaves_per_branch;
        let k_b = top_b.len();
        let mut valid_cents = Vec::with_capacity(k_b * max_l * dim);
        let mut valid_positions = Vec::with_capacity(k_b * max_l);
        for (bi, &bid) in top_b.iter().enumerate() {
            for li in 0..max_l {
                if index.branch_leaf_valid[bid * max_l + li] {
                    let off = (bid * max_l + li) * dim;
                    valid_cents.extend_from_slice(&index.branch_leaf_centroids[off..off + dim]);
                    valid_positions.push((bi, li));
                }
            }
        }
        let n_valid = valid_positions.len();
        if n_valid == 0 {
            return Ok(SearchResult {
                doc_ids: Vec::new(),
                scores: Vec::new(),
                active_pct: 0.0,
            });
        }

        let poly_l_scores = self.score_candidates(&y_q, &valid_cents, n_valid);
        let mut l_logits_dn = vec![-1e4f32; k_b * max_l];
        for (vi, &(bi, li)) in valid_positions.iter().enumerate() {
            let mut sc = poly_l_scores[vi];
            if use_cls_blend {
                let c_sc = dot_f32(&valid_cents[vi * dim..(vi + 1) * dim], &cls_u);
                sc = (1.0 - a_cls) * sc + a_cls * c_sc;
            }
            l_logits_dn[bi * max_l + li] = sc;
        }

        let do_leaf_rescue =
            use_dual && self.use_sparse_leaf_rescue && !index.branch_leaf_sp_csrs.is_empty();
        let mut comb_route = vec![-1e9f32; k_b * max_l];
        let r_bonus = self.route_bonus;

        if do_leaf_rescue {
            let mut dn_v = Vec::with_capacity(n_valid);
            let mut sp_v = Vec::with_capacity(n_valid);
            let mut res_positions = Vec::with_capacity(n_valid);
            for (bi, &bid) in top_b.iter().enumerate() {
                let sp_b = index.branch_leaf_sp_csrs[bid].dot_dense(&q_buf);
                let mut ord = 0usize;
                for li in 0..max_l {
                    if !index.branch_leaf_valid[bid * max_l + li] {
                        continue;
                    }
                    res_positions.push((bi, li, bid));
                    dn_v.push(l_logits_dn[bi * max_l + li]);
                    sp_v.push(sp_b.get(ord).copied().unwrap_or(0.0));
                    ord += 1;
                }
            }
            let dn_z = zscore(&dn_v, 0.02);
            let sp_z = zscore(&sp_v, 0.02);
            for (idx, &(bi, li, bid)) in res_positions.iter().enumerate() {
                let lc = (1.0 - a_r) * dn_z[idx] + a_r * sp_z[idx];
                comb_route[bi * max_l + li] = if r_bonus > 0.0 {
                    r_bonus * r_comb[bid] + lc
                } else {
                    lc
                };
            }
        } else {
            for &(bi, li) in &valid_positions {
                let bid = top_b[bi];
                let lc = l_logits_dn[bi * max_l + li];
                comb_route[bi * max_l + li] = if r_bonus > 0.0 {
                    r_bonus * r_logits_dn[bid] + lc
                } else {
                    lc
                };
            }
        }

        let kl = if beam_leaves > 0 {
            beam_leaves.min(n_valid).max(1)
        } else {
            n_valid
        };
        let top_pos = topk_desc_indices(&comb_route, kl);

        let max_slot = index.max_slot;
        let cap_est = kl * max_slot + index.novel_doc_ids.len();
        let mut cand_docs = Vec::with_capacity(cap_est);
        let mut cand_vecs = Vec::with_capacity(cap_est * dim);
        let mut sp_v = if use_dual {
            Vec::with_capacity(cap_est)
        } else {
            Vec::new()
        };

        for &pos in &top_pos {
            let bi = pos / max_l;
            let loc_l = pos % max_l;
            let bid = top_b[bi];
            let g_id = index.branch_leaf_global[bid * max_l + loc_l] as usize;
            let base = g_id * max_slot;
            for si in 0..max_slot {
                if !index.leaf_slot_mask[base + si] {
                    continue;
                }
                let di = index.leaf_doc_ids[base + si];
                let k_off = (base + si) * dim;
                cand_docs.push(di);
                cand_vecs.extend_from_slice(&index.leaf_keys[k_off..k_off + dim]);
                if use_dual {
                    let leaf_csr = &index.leaf_sparse_csrs[g_id];
                    let sp_s = if si < leaf_csr.n_rows {
                        leaf_csr.row_dot_dense(si, &q_buf)
                    } else {
                        0.0
                    };
                    sp_v.push(sp_s);
                }
            }
        }

        for &di in &index.novel_doc_ids {
            if di >= 0 && (di as usize) < index.n_docs {
                let di_u = di as usize;
                cand_docs.push(di);
                cand_vecs.extend_from_slice(&index.doc_keys[di_u * dim..(di_u + 1) * dim]);
                if use_dual {
                    let sp_s = index
                        .doc_sparse_csr
                        .as_ref()
                        .map(|m| m.row_dot_dense(di_u, &q_buf))
                        .unwrap_or(0.0);
                    sp_v.push(sp_s);
                }
            }
        }

        let visited = cand_docs.len();
        if visited == 0 {
            return Ok(SearchResult {
                doc_ids: Vec::new(),
                scores: Vec::new(),
                active_pct: 0.0,
            });
        }

        let dn_v = self.score_candidates(&y_q, &cand_vecs, visited);
        let fused = if use_dual {
            let dn_z = zscore(&dn_v, 0.02);
            let sp_z = zscore(&sp_v, 0.02);
            dn_z.iter()
                .zip(sp_z.iter())
                .map(|(&d, &s)| (1.0 - a_s) * d + a_s * s)
                .collect::<Vec<f32>>()
        } else {
            dn_v
        };

        let mut cand_pairs: Vec<(f32, i32)> = Vec::with_capacity(visited);
        for (&di, &fv) in cand_docs.iter().zip(fused.iter()) {
            if di >= 0 {
                cand_pairs.push((fv, di));
            }
        }
        let (doc_ids, scores) = dedup_topk_desc(&mut cand_pairs, top_k);

        Ok(SearchResult {
            doc_ids,
            scores,
            active_pct: (100.0 * (visited as f32) / (index.n_docs.max(1) as f32)).min(100.0),
        })
    }
}
