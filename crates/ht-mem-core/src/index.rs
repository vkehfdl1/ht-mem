use crate::config::{HtMemConfig, RootOverlapMode, SparseProtoMode, SparseScalpelMode};
use crate::error::{HtMemError, Result};
use crate::kmeans::{
    add_leaf_margin_overlap_in_branch, assign_root_by_cosine_margin, assign_with_overlap,
    balanced_spherical_kmeans, fast_spherical_kmeans, fit_prototypes, gather_doc_keys,
    group_indices_by_label, normalize_mean_of_rows, partition_vectors, split_to_bounded_leaves,
    tiered_bounded_leaves, PartitionParams,
};
use crate::math::{
    dedup_topk_desc, dot_f32, gini_coefficient, l2_normalize_rows, l2_normalize_vec,
    l2_normalize_vec_in_place, logsumexp_scaled_masked, median_f32, quantile_linear,
    topk_desc_indices, zscore,
};
use crate::sparse::{
    build_leaf_sparse_csr, build_sparse_group_prototypes, CsrMatrix,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct LevelData {
    pub n_parents: usize,
    pub max_children: usize,
    pub n_protos_per_child: usize,
    pub dim: usize,
    pub protos: Vec<f32>,
    pub proto_mask: Vec<bool>,
    pub child_ids: Vec<i32>,
    pub child_mask: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralStats {
    pub n_docs: usize,
    pub n_branches_actual: usize,
    pub n_leaves_total: usize,
    pub max_slot: usize,
    pub mean_leaf_size: f32,
    pub fill_ratio_pct: f32,
    pub overlap_factor: f32,
    pub branch_gini: f32,
    pub dense_ram_mb: f32,
    pub sparse_ram_mb: f32,
    pub total_ram_mb: f32,
    pub root_partitioner_used: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub doc_ids: Vec<i32>,
    pub scores: Vec<f32>,
    pub active_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddDocumentsReport {
    pub n_added: usize,
    pub n_routed_existing: usize,
    pub n_flagged_novel: usize,
    pub branches_before: usize,
    pub branches_after: usize,
    pub branches_spawned: usize,
}

#[derive(Debug, Clone)]
pub struct PackedHtMemIndex {
    pub cfg: HtMemConfig,
    pub root_partitioner_used: String,
    pub n_docs: usize,
    pub dim: usize,
    pub n_branches_actual: usize,
    pub n_leaves_total: usize,
    pub total_leaf_entries: usize,
    pub max_slot: usize,
    pub max_leaves_per_branch: usize,
    pub doc_keys: Vec<f32>,
    pub doc_to_leaves: Vec<Vec<(usize, usize, usize)>>,
    pub leaf_doc_lists: Vec<Vec<i32>>,
    pub leaf_branch_ids: Vec<i32>,
    pub root_protos: Vec<f32>,
    pub root_proto_mask: Vec<bool>,
    pub branch_summary: Vec<f32>,
    pub branch_leaf_centroids: Vec<f32>,
    pub branch_leaf_valid: Vec<bool>,
    pub branch_leaf_global: Vec<i32>,
    pub levels: Vec<LevelData>,
    pub leaf_keys: Vec<f32>,
    pub leaf_doc_ids: Vec<i32>,
    pub leaf_slot_mask: Vec<bool>,
    pub leaf_centroids_flat: Vec<f32>,
    pub novel_sim_threshold: f32,
    pub dynamic_min_coherence: f32,
    pub novel_doc_ids: Vec<i32>,
    pub novel_spawn_events: usize,
    pub has_sparse: bool,
    pub sparse_vocab_dim: usize,
    pub sparse_scalpel_mode: SparseScalpelMode,
    pub sparse_local_idf_gamma: f32,
    pub sparse_branch_proto_mode: SparseProtoMode,
    pub sparse_branch_topk: usize,
    pub sparse_leaf_topk: usize,
    pub sparse_build_leaf_protos: bool,
    pub doc_sparse_csr: Option<CsrMatrix>,
    pub leaf_sparse_csrs: Vec<CsrMatrix>,
    pub branch_sparse_protos_csr: Option<CsrMatrix>,
    pub leaf_sparse_protos_csr: Option<CsrMatrix>,
    pub branch_leaf_sp_csrs: Vec<CsrMatrix>,
}

impl PackedHtMemIndex {
    pub fn new(cfg: HtMemConfig) -> Self {
        let mut c = cfg;
        c.depth = c.depth.max(2);
        Self {
            sparse_scalpel_mode: c.sparse_scalpel_mode,
            sparse_local_idf_gamma: c.sparse_local_idf_gamma,
            sparse_branch_proto_mode: c.sparse_branch_proto_mode,
            sparse_branch_topk: c.sparse_branch_topk,
            sparse_leaf_topk: c.sparse_leaf_topk,
            sparse_build_leaf_protos: c.use_sparse_leaf_rescue,
            cfg: c,
            root_partitioner_used: String::new(),
            n_docs: 0,
            dim: 0,
            n_branches_actual: 0,
            n_leaves_total: 0,
            total_leaf_entries: 0,
            max_slot: 0,
            max_leaves_per_branch: 0,
            doc_keys: Vec::new(),
            doc_to_leaves: Vec::new(),
            leaf_doc_lists: Vec::new(),
            leaf_branch_ids: Vec::new(),
            root_protos: Vec::new(),
            root_proto_mask: Vec::new(),
            branch_summary: Vec::new(),
            branch_leaf_centroids: Vec::new(),
            branch_leaf_valid: Vec::new(),
            branch_leaf_global: Vec::new(),
            levels: Vec::new(),
            leaf_keys: Vec::new(),
            leaf_doc_ids: Vec::new(),
            leaf_slot_mask: Vec::new(),
            leaf_centroids_flat: Vec::new(),
            novel_sim_threshold: -1.0,
            dynamic_min_coherence: 0.0,
            novel_doc_ids: Vec::new(),
            novel_spawn_events: 0,
            has_sparse: false,
            sparse_vocab_dim: 0,
            doc_sparse_csr: None,
            leaf_sparse_csrs: Vec::new(),
            branch_sparse_protos_csr: None,
            leaf_sparse_protos_csr: None,
            branch_leaf_sp_csrs: Vec::new(),
        }
    }

    fn resolve_n_branches(&self, n_docs: usize) -> usize {
        if self.cfg.n_branches > 0 {
            return self.cfg.n_branches.min((n_docs / 2).max(1)).max(1);
        }
        let ov = if self.cfg.root_overlap_mode == RootOverlapMode::Margin
            && self.cfg.target_root_overlap > 1.0
        {
            self.cfg.target_root_overlap
        } else {
            1.0
        };
        let eff_fill = if self.cfg.balanced {
            self.cfg.target_fill
        } else {
            0.55
        };
        let est_m = ((ov * n_docs as f32) / (eff_fill * self.cfg.max_leaf_docs as f32).max(1.0))
            .max(2.0);
        let auto_b = ((1.15 * est_m.sqrt()).round() as usize).clamp(8, 64);
        auto_b.min((n_docs / 4).max(1)).max(1)
    }

    fn effective_min_branch_docs(&self) -> usize {
        if self.cfg.dynamic_min_branch_docs > 0 {
            return self.cfg.dynamic_min_branch_docs;
        }
        (self.cfg.max_leaf_docs * 2).max((self.n_docs / 40).max(32).min(450))
    }

    fn partition_params(&self, n_iters: usize, seed: u64) -> PartitionParams {
        PartitionParams {
            partitioner: self.cfg.partitioner,
            balanced: self.cfg.balanced,
            n_iters,
            bias_margin_scale: self.cfg.bias_margin_scale,
            emeans_min_n: self.cfg.emeans_min_n,
            emeans_nepochs: self.cfg.emeans_nepochs,
            emeans_batch_law: self.cfg.emeans_batch_law,
            emeans_u: self.cfg.emeans_u,
            emeans_lower_factor: self.cfg.emeans_lower_factor,
            emeans_upper_factor: self.cfg.emeans_upper_factor,
            seed,
        }
    }

    fn assign_root_buckets(
        &self,
        keys: &[f32],
        n: usize,
        dim: usize,
        c0: &[f32],
        k: usize,
        lbl0: &[i32],
    ) -> Vec<Vec<i32>> {
        match self.cfg.root_overlap_mode {
            RootOverlapMode::Margin => {
                assign_root_by_cosine_margin(keys, n, dim, c0, k, lbl0, self.cfg.target_root_overlap).0
            }
            RootOverlapMode::Ratio => {
                assign_with_overlap(keys, n, dim, c0, k, lbl0, self.cfg.root_overlap_ratio)
            }
            RootOverlapMode::None => assign_with_overlap(keys, n, dim, c0, k, lbl0, 1.0),
        }
    }

    pub fn build(&mut self, doc_embs: &[f32], n_docs: usize, dim: usize) -> Result<()> {
        if n_docs == 0 || dim == 0 {
            return Err(HtMemError::InvalidArgument(
                "doc_embs must have non-zero rows and dim".to_string(),
            ));
        }
        if doc_embs.len() != n_docs * dim {
            return Err(HtMemError::InvalidArgument(format!(
                "doc_embs length {} != n_docs * dim ({})",
                doc_embs.len(),
                n_docs * dim
            )));
        }
        self.clear_sparse_state();
        self.doc_keys = l2_normalize_rows(doc_embs, n_docs, dim, 1e-12);
        self.n_docs = n_docs;
        self.dim = dim;

        if self.cfg.depth == 2 {
            self.build_depth2();
            self.calibrate_dynamic_thresholds();
        } else {
            self.build_recursive_depth();
        }
        Ok(())
    }

    fn clear_sparse_state(&mut self) {
        self.has_sparse = false;
        self.sparse_vocab_dim = 0;
        self.doc_sparse_csr = None;
        self.leaf_sparse_csrs.clear();
        self.branch_sparse_protos_csr = None;
        self.leaf_sparse_protos_csr = None;
        self.branch_leaf_sp_csrs.clear();
    }

    fn pack_leaves(&mut self, leaf_doc_lists: Vec<Vec<i32>>, leaf_branch_ids: Vec<i32>) {
        let n_leaves = leaf_doc_lists.len();
        let max_len = leaf_doc_lists.iter().map(|a| a.len()).max().unwrap_or(1);
        let max_slot = max_len
            .max(if self.cfg.balanced {
                self.cfg.max_leaf_docs
            } else {
                1
            })
            .max(1);
        self.n_leaves_total = n_leaves;
        self.max_slot = max_slot;
        self.total_leaf_entries = leaf_doc_lists.iter().map(|a| a.len()).sum();
        self.leaf_doc_lists = leaf_doc_lists;
        self.leaf_branch_ids = leaf_branch_ids;

        let dim = self.dim;
        self.leaf_keys = vec![0.0f32; n_leaves * max_slot * dim];
        self.leaf_doc_ids = vec![-1i32; n_leaves * max_slot];
        self.leaf_slot_mask = vec![false; n_leaves * max_slot];
        self.leaf_centroids_flat = vec![0.0f32; n_leaves * dim];

        for li in 0..n_leaves {
            let d_arr = &self.leaf_doc_lists[li];
            let cnt = d_arr.len();
            if cnt == 0 {
                continue;
            }
            let cent = &mut self.leaf_centroids_flat[li * dim..(li + 1) * dim];
            for (si, &di) in d_arr.iter().enumerate() {
                let src = &self.doc_keys[(di as usize) * dim..(di as usize + 1) * dim];
                let dst_off = (li * max_slot + si) * dim;
                self.leaf_keys[dst_off..dst_off + dim].copy_from_slice(src);
                self.leaf_doc_ids[li * max_slot + si] = di;
                self.leaf_slot_mask[li * max_slot + si] = true;
                for d in 0..dim {
                    cent[d] += src[d];
                }
            }
            let inv = 1.0 / (cnt as f32);
            for x in cent.iter_mut() {
                *x *= inv;
            }
            l2_normalize_vec_in_place(cent, 1e-12);
        }
    }

    fn build_depth2(&mut self) {
        let nb = self.resolve_n_branches(self.n_docs);
        let root_params = self.partition_params(16, self.cfg.seed);
        let (lbl0, c0, used_part) =
            partition_vectors(&self.doc_keys, self.n_docs, self.dim, nb, &root_params);
        self.root_partitioner_used = used_part;

        let k_actual = c0.len() / self.dim;
        let raw_buckets =
            self.assign_root_buckets(&self.doc_keys, self.n_docs, self.dim, &c0, k_actual, &lbl0);
        let valid_buckets: Vec<Vec<i32>> =
            raw_buckets.into_iter().filter(|b| !b.is_empty()).collect();
        let actual_nb = valid_buckets.len();
        self.n_branches_actual = actual_nb;

        let dim = self.dim;
        let n_p = self.cfg.n_prototypes;
        let doc_keys = &self.doc_keys;
        let cfg = &self.cfg;

        let branch_builds: Vec<(Vec<f32>, usize, Vec<f32>, Vec<Vec<i32>>)> = valid_buckets
            .par_iter()
            .enumerate()
            .map(|(b_idx, b_arr)| {
                let b_keys = gather_doc_keys(doc_keys, dim, b_arr);
                let (bp, p_cnt) =
                    fit_prototypes(&b_keys, b_arr.len(), dim, n_p, cfg.seed + (b_idx as u64) * 13 + 7);
                let b_sum = normalize_mean_of_rows(&bp, p_cnt, dim);
                let mut chunks = if cfg.balanced {
                    let leaf_params = PartitionParams {
                        partitioner: cfg.partitioner,
                        balanced: true,
                        n_iters: 14,
                        bias_margin_scale: cfg.bias_margin_scale,
                        emeans_min_n: cfg.emeans_min_n,
                        emeans_nepochs: cfg.emeans_nepochs,
                        emeans_batch_law: cfg.emeans_batch_law,
                        emeans_u: cfg.emeans_u,
                        emeans_lower_factor: cfg.emeans_lower_factor,
                        emeans_upper_factor: cfg.emeans_upper_factor,
                        seed: cfg.seed + 1000 + b_idx as u64,
                    };
                    tiered_bounded_leaves(
                        b_arr,
                        &b_keys,
                        dim,
                        cfg.max_leaf_docs,
                        cfg.target_fill,
                        cfg.min_fill,
                        &leaf_params,
                    )
                } else {
                    split_to_bounded_leaves(
                        b_arr,
                        &b_keys,
                        dim,
                        cfg.max_leaf_docs,
                        cfg.seed + 1000 + b_idx as u64,
                    )
                };
                if cfg.free_slot_leaf_fill && chunks.len() > 1 {
                    chunks = add_leaf_margin_overlap_in_branch(
                        chunks,
                        doc_keys,
                        dim,
                        cfg.max_leaf_docs,
                        cfg.free_slot_tau_leaf,
                    );
                }
                (bp, p_cnt, b_sum, chunks)
            })
            .collect();

        let mut root_protos = vec![0.0f32; actual_nb * n_p * dim];
        let mut root_proto_mask = vec![false; actual_nb * n_p];
        let mut branch_summary = vec![0.0f32; actual_nb * dim];
        let mut leaf_doc_lists = Vec::new();
        let mut leaf_branch_ids = Vec::new();
        let mut branch_leaf_globals: Vec<Vec<usize>> = Vec::with_capacity(actual_nb);
        self.doc_to_leaves = vec![Vec::new(); self.n_docs];

        for (b_idx, (bp, p_cnt, b_sum, chunks)) in branch_builds.into_iter().enumerate() {
            for pi in 0..p_cnt {
                let dst = (b_idx * n_p + pi) * dim;
                root_protos[dst..dst + dim].copy_from_slice(&bp[pi * dim..(pi + 1) * dim]);
                root_proto_mask[b_idx * n_p + pi] = true;
            }
            branch_summary[b_idx * dim..(b_idx + 1) * dim].copy_from_slice(&b_sum);

            let mut g_ids = Vec::with_capacity(chunks.len());
            for (local_li, l_docs) in chunks.into_iter().enumerate() {
                let g_id = leaf_doc_lists.len();
                for &di in &l_docs {
                    self.doc_to_leaves[di as usize].push((b_idx, local_li, g_id));
                }
                leaf_doc_lists.push(l_docs);
                leaf_branch_ids.push(b_idx as i32);
                g_ids.push(g_id);
            }
            branch_leaf_globals.push(g_ids);
        }

        self.pack_leaves(leaf_doc_lists, leaf_branch_ids);

        let max_l = branch_leaf_globals
            .iter()
            .map(|g| g.len())
            .max()
            .unwrap_or(1)
            .max(1);
        self.max_leaves_per_branch = max_l;
        let mut b_leaf_cents = vec![0.0f32; actual_nb * max_l * dim];
        let mut b_leaf_valid = vec![false; actual_nb * max_l];
        let mut b_leaf_global = vec![0i32; actual_nb * max_l];

        for (b_idx, g_ids) in branch_leaf_globals.iter().enumerate() {
            for (li, &g_id) in g_ids.iter().enumerate() {
                let dst = (b_idx * max_l + li) * dim;
                b_leaf_cents[dst..dst + dim]
                    .copy_from_slice(&self.leaf_centroids_flat[g_id * dim..(g_id + 1) * dim]);
                b_leaf_valid[b_idx * max_l + li] = true;
                b_leaf_global[b_idx * max_l + li] = g_id as i32;
            }
        }

        self.root_protos = root_protos;
        self.root_proto_mask = root_proto_mask;
        self.branch_summary = branch_summary;
        self.branch_leaf_centroids = b_leaf_cents.clone();
        self.branch_leaf_valid = b_leaf_valid.clone();
        self.branch_leaf_global = b_leaf_global.clone();

        self.levels = vec![LevelData {
            n_parents: actual_nb,
            max_children: max_l,
            n_protos_per_child: 1,
            dim,
            protos: b_leaf_cents,
            proto_mask: b_leaf_valid.clone(),
            child_ids: b_leaf_global,
            child_mask: b_leaf_valid,
        }];
    }

    fn build_recursive_depth(&mut self) {
        let eff_fill = if self.cfg.balanced {
            self.cfg.target_fill
        } else {
            0.65
        };
        let est_leaves = ((self.n_docs as f32)
            / ((self.cfg.max_leaf_docs as f32 * eff_fill) as usize).max(1) as f32)
            .ceil()
            .max(2.0);
        let fanout = (est_leaves.powf(1.0 / self.cfg.depth as f32).round() as usize).max(4);
        let nb0 = fanout.max(4).min(self.n_docs);

        let root_params = self.partition_params(14, self.cfg.seed);
        let (lbl0, c0, used_part) =
            partition_vectors(&self.doc_keys, self.n_docs, self.dim, nb0, &root_params);
        self.root_partitioner_used = used_part;

        let k_actual = c0.len() / self.dim;
        let raw_buckets =
            self.assign_root_buckets(&self.doc_keys, self.n_docs, self.dim, &c0, k_actual, &lbl0);
        let mut curr_nodes: Vec<Vec<i32>> =
            raw_buckets.into_iter().filter(|b| !b.is_empty()).collect();
        let actual_nb = curr_nodes.len();
        self.n_branches_actual = actual_nb;

        let dim = self.dim;
        let n_p = self.cfg.n_prototypes;
        let mut root_protos = vec![0.0f32; actual_nb * n_p * dim];
        let mut root_proto_mask = vec![false; actual_nb * n_p];
        let mut branch_summary = vec![0.0f32; actual_nb * dim];
        for (b_idx, b_arr) in curr_nodes.iter().enumerate() {
            let b_keys = gather_doc_keys(&self.doc_keys, dim, b_arr);
            let (bp, p_cnt) =
                fit_prototypes(&b_keys, b_arr.len(), dim, n_p, self.cfg.seed + (b_idx as u64) * 13 + 7);
            for pi in 0..p_cnt {
                let dst = (b_idx * n_p + pi) * dim;
                root_protos[dst..dst + dim].copy_from_slice(&bp[pi * dim..(pi + 1) * dim]);
                root_proto_mask[b_idx * n_p + pi] = true;
            }
            let b_sum = normalize_mean_of_rows(&bp, p_cnt, dim);
            branch_summary[b_idx * dim..(b_idx + 1) * dim].copy_from_slice(&b_sum);
        }
        self.root_protos = root_protos;
        self.root_proto_mask = root_proto_mask;
        self.branch_summary = branch_summary;

        let mut node_branch_origin: Vec<i32> = (0..actual_nb as i32).collect();
        self.levels.clear();
        let doc_keys = &self.doc_keys;
        let cfg = &self.cfg;

        for lvl in 1..cfg.depth {
            let is_last = lvl == cfg.depth - 1;
            let p_per_child = if is_last { 1 } else { 4.min(cfg.n_prototypes) };
            let n_parents = curr_nodes.len();

            let parent_sub_chunks: Vec<Vec<Vec<i32>>> = curr_nodes
                .par_iter()
                .enumerate()
                .map(|(p_idx, p_docs)| {
                    let p_keys = gather_doc_keys(doc_keys, dim, p_docs);
                    if is_last {
                        let mut sub_chunks = if cfg.balanced {
                            let lp = PartitionParams {
                                partitioner: cfg.partitioner,
                                balanced: true,
                                n_iters: 14,
                                bias_margin_scale: cfg.bias_margin_scale,
                                emeans_min_n: cfg.emeans_min_n,
                                emeans_nepochs: cfg.emeans_nepochs,
                                emeans_batch_law: cfg.emeans_batch_law,
                                emeans_u: cfg.emeans_u,
                                emeans_lower_factor: cfg.emeans_lower_factor,
                                emeans_upper_factor: cfg.emeans_upper_factor,
                                seed: cfg.seed + (lvl as u64) * 10_000 + p_idx as u64,
                            };
                            tiered_bounded_leaves(
                                p_docs,
                                &p_keys,
                                dim,
                                cfg.max_leaf_docs,
                                cfg.target_fill,
                                cfg.min_fill,
                                &lp,
                            )
                        } else {
                            split_to_bounded_leaves(
                                p_docs,
                                &p_keys,
                                dim,
                                cfg.max_leaf_docs,
                                cfg.seed + (lvl as u64) * 10_000 + p_idx as u64,
                            )
                        };
                        if cfg.free_slot_leaf_fill && sub_chunks.len() > 1 {
                            sub_chunks = add_leaf_margin_overlap_in_branch(
                                sub_chunks,
                                doc_keys,
                                dim,
                                cfg.max_leaf_docs,
                                cfg.free_slot_tau_leaf,
                            );
                        }
                        sub_chunks
                    } else if p_docs.len() <= cfg.max_leaf_docs {
                        vec![p_docs.clone()]
                    } else {
                        let rem_levels = (cfg.depth - lvl) as f32;
                        let ratio = (p_docs.len() as f32) / (cfg.max_leaf_docs.max(1) as f32);
                        let k_sub = (ratio.powf(1.0 / rem_levels).ceil() as usize)
                            .min(fanout)
                            .max(2);
                        let lp = PartitionParams {
                            partitioner: cfg.partitioner,
                            balanced: cfg.balanced,
                            n_iters: 10,
                            bias_margin_scale: cfg.bias_margin_scale,
                            emeans_min_n: cfg.emeans_min_n,
                            emeans_nepochs: cfg.emeans_nepochs,
                            emeans_batch_law: cfg.emeans_batch_law,
                            emeans_u: cfg.emeans_u,
                            emeans_lower_factor: cfg.emeans_lower_factor,
                            emeans_upper_factor: cfg.emeans_upper_factor,
                            seed: cfg.seed + (lvl as u64) * 10_000 + p_idx as u64,
                        };
                        let (sub_lbl, _, _) =
                            partition_vectors(&p_keys, p_docs.len(), dim, k_sub, &lp);
                        group_indices_by_label(&sub_lbl, k_sub)
                            .into_iter()
                            .filter(|g| !g.is_empty())
                            .map(|g| g.into_iter().map(|i| p_docs[i]).collect())
                            .collect()
                    }
                })
                .collect();

            let mut next_nodes: Vec<Vec<i32>> = Vec::new();
            let mut next_origins: Vec<i32> = Vec::new();
            let mut per_parent_ids: Vec<Vec<usize>> = Vec::with_capacity(n_parents);
            let mut per_parent_protos: Vec<Vec<(Vec<f32>, usize)>> = Vec::with_capacity(n_parents);

            for (p_idx, sub_chunks) in parent_sub_chunks.into_iter().enumerate() {
                let origin_b = node_branch_origin[p_idx];
                let mut c_ids = Vec::with_capacity(sub_chunks.len());
                let mut c_protos = Vec::with_capacity(sub_chunks.len());
                for (c_off, c_docs) in sub_chunks.into_iter().enumerate() {
                    let cid = next_nodes.len();
                    let c_keys = gather_doc_keys(doc_keys, dim, &c_docs);
                    let proto_pair = if is_last {
                        (normalize_mean_of_rows(&c_keys, c_docs.len(), dim), 1)
                    } else {
                        fit_prototypes(
                            &c_keys,
                            c_docs.len(),
                            dim,
                            p_per_child,
                            cfg.seed + (lvl as u64) * 50_000 + (cid as u64) * 7 + c_off as u64,
                        )
                    };
                    next_nodes.push(c_docs);
                    next_origins.push(origin_b);
                    c_ids.push(cid);
                    c_protos.push(proto_pair);
                }
                per_parent_ids.push(c_ids);
                per_parent_protos.push(c_protos);
            }

            let max_c = per_parent_ids.iter().map(|c| c.len()).max().unwrap_or(1).max(1);
            let mut lvl_protos = vec![0.0f32; n_parents * max_c * p_per_child * dim];
            let mut lvl_pmask = vec![false; n_parents * max_c * p_per_child];
            let mut lvl_cids = vec![0i32; n_parents * max_c];
            let mut lvl_cmask = vec![false; n_parents * max_c];

            for p_idx in 0..n_parents {
                for (ci, (&cid, (pr, pr_cnt))) in per_parent_ids[p_idx]
                    .iter()
                    .zip(per_parent_protos[p_idx].iter())
                    .enumerate()
                {
                    lvl_cids[p_idx * max_c + ci] = cid as i32;
                    lvl_cmask[p_idx * max_c + ci] = true;
                    for pi in 0..*pr_cnt {
                        let dst = ((p_idx * max_c + ci) * p_per_child + pi) * dim;
                        lvl_protos[dst..dst + dim]
                            .copy_from_slice(&pr[pi * dim..(pi + 1) * dim]);
                        lvl_pmask[(p_idx * max_c + ci) * p_per_child + pi] = true;
                    }
                }
            }

            self.levels.push(LevelData {
                n_parents,
                max_children: max_c,
                n_protos_per_child: p_per_child,
                dim,
                protos: lvl_protos,
                proto_mask: lvl_pmask,
                child_ids: lvl_cids,
                child_mask: lvl_cmask,
            });
            curr_nodes = next_nodes;
            node_branch_origin = next_origins;
        }

        self.pack_leaves(curr_nodes, node_branch_origin);
        self.doc_to_leaves = vec![Vec::new(); self.n_docs];
        for g_id in 0..self.n_leaves_total {
            let ob = self.leaf_branch_ids[g_id] as usize;
            for &di in &self.leaf_doc_lists[g_id] {
                self.doc_to_leaves[di as usize].push((ob, g_id, g_id));
            }
        }
    }

    fn max_root_proto_similarity_vec(&self, vec: &[f32]) -> f32 {
        let n_b = self.n_branches_actual;
        let n_p = self.cfg.n_prototypes;
        let dim = self.dim;
        let mut best = f32::NEG_INFINITY;
        for b in 0..n_b {
            for p in 0..n_p {
                if self.root_proto_mask[b * n_p + p] {
                    let off = (b * n_p + p) * dim;
                    let s = dot_f32(vec, &self.root_protos[off..off + dim]);
                    if s > best {
                        best = s;
                    }
                }
            }
        }
        best
    }

    fn calibrate_dynamic_thresholds(&mut self) {
        if self.n_docs == 0 || self.root_protos.is_empty() {
            return;
        }
        let sample_idxs: Vec<usize> = if self.n_docs > 8192 {
            let mut rng = ChaCha8Rng::seed_from_u64(self.cfg.seed + 17);
            let mut idxs: Vec<usize> = (0..self.n_docs).collect();
            for i in 0..8192 {
                let j = rng.gen_range(i..self.n_docs);
                idxs.swap(i, j);
            }
            idxs.truncate(8192);
            idxs
        } else {
            (0..self.n_docs).collect()
        };

        let mut proto_sims = Vec::with_capacity(sample_idxs.len());
        let mut bsum_sims = Vec::with_capacity(sample_idxs.len());
        let dim = self.dim;
        for &idx in &sample_idxs {
            let v = &self.doc_keys[idx * dim..(idx + 1) * dim];
            proto_sims.push(self.max_root_proto_similarity_vec(v));
            let mut best_bs = f32::NEG_INFINITY;
            for b in 0..self.n_branches_actual {
                let s = dot_f32(v, &self.branch_summary[b * dim..(b + 1) * dim]);
                if s > best_bs {
                    best_bs = s;
                }
            }
            bsum_sims.push(best_bs);
        }
        self.novel_sim_threshold =
            quantile_linear(&proto_sims, self.cfg.dynamic_novel_quantile.clamp(0.01, 0.50));
        self.dynamic_min_coherence = median_f32(&bsum_sims);
        self.novel_doc_ids.clear();
        self.novel_spawn_events = 0;
    }

    pub fn attach_sparse_keys(
        &mut self,
        doc_sparse: CsrMatrix,
        scalpel_mode: Option<SparseScalpelMode>,
        local_idf_gamma: Option<f32>,
        branch_proto_mode: Option<SparseProtoMode>,
        branch_topk: Option<usize>,
        leaf_topk: Option<usize>,
        build_leaf_protos: Option<bool>,
    ) -> Result<()> {
        if self.n_docs == 0 || self.cfg.depth != 2 {
            return Err(HtMemError::InvalidState(
                "attach_sparse_keys requires a built depth=2 index".to_string(),
            ));
        }
        if doc_sparse.n_rows != self.n_docs {
            return Err(HtMemError::InvalidArgument(format!(
                "sparse rows {} != n_docs {}",
                doc_sparse.n_rows, self.n_docs
            )));
        }
        self.sparse_vocab_dim = doc_sparse.n_cols;
        self.sparse_scalpel_mode = scalpel_mode.unwrap_or(self.cfg.sparse_scalpel_mode);
        self.sparse_local_idf_gamma = local_idf_gamma.unwrap_or(self.cfg.sparse_local_idf_gamma);
        self.sparse_branch_proto_mode =
            branch_proto_mode.unwrap_or(self.cfg.sparse_branch_proto_mode);
        self.sparse_branch_topk = branch_topk.unwrap_or(self.cfg.sparse_branch_topk);
        self.sparse_leaf_topk = leaf_topk.unwrap_or(self.cfg.sparse_leaf_topk);
        self.sparse_build_leaf_protos =
            build_leaf_protos.unwrap_or(self.cfg.use_sparse_leaf_rescue);
        self.doc_sparse_csr = Some(doc_sparse);
        self.has_sparse = true;
        self.rebuild_all_sparse_structures();
        Ok(())
    }

    pub fn rebuild_all_sparse_structures(&mut self) {
        let Some(ref doc_sp) = self.doc_sparse_csr else {
            return;
        };
        let mode = self.sparse_scalpel_mode;
        let gamma = self.sparse_local_idf_gamma;
        self.leaf_sparse_csrs = self
            .leaf_doc_lists
            .par_iter()
            .map(|d_arr| build_leaf_sparse_csr(doc_sp, d_arr, mode, gamma))
            .collect();

        let mut branch_groups: Vec<Vec<i32>> = Vec::with_capacity(self.n_branches_actual);
        let max_l = self.max_leaves_per_branch;
        for b_idx in 0..self.n_branches_actual {
            let mut uniq: HashSet<i32> = HashSet::new();
            for li in 0..max_l {
                if self.branch_leaf_valid[b_idx * max_l + li] {
                    let g_id = self.branch_leaf_global[b_idx * max_l + li] as usize;
                    for &di in &self.leaf_doc_lists[g_id] {
                        uniq.insert(di);
                    }
                }
            }
            let mut arr: Vec<i32> = uniq.into_iter().collect();
            arr.sort_unstable();
            branch_groups.push(arr);
        }

        self.branch_sparse_protos_csr = Some(build_sparse_group_prototypes(
            doc_sp,
            &branch_groups,
            self.sparse_branch_topk,
            self.sparse_branch_proto_mode,
        ));

        if self.sparse_build_leaf_protos {
            let lp = build_sparse_group_prototypes(
                doc_sp,
                &self.leaf_doc_lists,
                self.sparse_leaf_topk,
                SparseProtoMode::Mean,
            );
            let mut bl_csrs = Vec::with_capacity(self.n_branches_actual);
            for b_idx in 0..self.n_branches_actual {
                let mut g_ids = Vec::new();
                for li in 0..max_l {
                    if self.branch_leaf_valid[b_idx * max_l + li] {
                        g_ids.push(self.branch_leaf_global[b_idx * max_l + li] as usize);
                    }
                }
                bl_csrs.push(lp.select_rows(&g_ids));
            }
            self.leaf_sparse_protos_csr = Some(lp);
            self.branch_leaf_sp_csrs = bl_csrs;
        } else {
            self.leaf_sparse_protos_csr = None;
            self.branch_leaf_sp_csrs.clear();
        }
    }

    pub fn apply_focal_span_keys(&mut self, span_mean_embs: &[f32], beta: f32) -> Result<()> {
        if self.n_docs == 0 {
            return Err(HtMemError::InvalidState(
                "index must be built before applying focal span keys".to_string(),
            ));
        }
        if span_mean_embs.len() != self.n_docs * self.dim {
            return Err(HtMemError::InvalidArgument(
                "span_mean_embs shape mismatch".to_string(),
            ));
        }
        let span_norm = l2_normalize_rows(span_mean_embs, self.n_docs, self.dim, 1e-12);
        let mut blended = vec![0.0f32; self.n_docs * self.dim];
        let one_minus = 1.0 - beta;
        for i in 0..blended.len() {
            blended[i] = one_minus * self.doc_keys[i] + beta * span_norm[i];
        }
        self.doc_keys = l2_normalize_rows(&blended, self.n_docs, self.dim, 1e-12);
        let lists = self.leaf_doc_lists.clone();
        let bids = self.leaf_branch_ids.clone();
        self.pack_leaves(lists, bids);
        if self.cfg.depth == 2 && !self.branch_leaf_global.is_empty() {
            let max_l = self.max_leaves_per_branch;
            let dim = self.dim;
            for b_idx in 0..self.n_branches_actual {
                for li in 0..max_l {
                    if self.branch_leaf_valid[b_idx * max_l + li] {
                        let g_id = self.branch_leaf_global[b_idx * max_l + li] as usize;
                        let dst = (b_idx * max_l + li) * dim;
                        self.branch_leaf_centroids[dst..dst + dim].copy_from_slice(
                            &self.leaf_centroids_flat[g_id * dim..(g_id + 1) * dim],
                        );
                    }
                }
            }
            if let Some(lvl0) = self.levels.first_mut() {
                lvl0.protos = self.branch_leaf_centroids.clone();
            }
        }
        Ok(())
    }

    pub fn default_beams(&self) -> Vec<usize> {
        if self.cfg.depth == 2 {
            vec![8.min(self.n_branches_actual), 32.min(self.n_leaves_total)]
        } else if self.cfg.depth == 3 {
            vec![
                8.min(self.n_branches_actual),
                24,
                44.min(self.n_leaves_total),
            ]
        } else {
            let mut b = vec![8.min(self.n_branches_actual)];
            for _ in 0..(self.cfg.depth - 2) {
                b.push(24);
            }
            b.push(48.min(self.n_leaves_total));
            b
        }
    }

    pub fn search_packed_cold_single(
        &self,
        q_emb: &[f32],
        beams: Option<&[usize]>,
        top_k: usize,
        branch_center_alpha: Option<f32>,
    ) -> Result<SearchResult> {
        if self.n_docs == 0 {
            return Err(HtMemError::InvalidState("index is empty".to_string()));
        }
        if q_emb.len() != self.dim {
            return Err(HtMemError::InvalidArgument(format!(
                "query dim {} != index dim {}",
                q_emb.len(),
                self.dim
            )));
        }
        let qv = l2_normalize_vec(q_emb, 1e-12);
        let default_b = self.default_beams();
        let beams_slice = beams.unwrap_or(&default_b);
        let dim = self.dim;
        let n_b = self.n_branches_actual;
        let n_p = self.cfg.n_prototypes;

        let mut root_scores = vec![0.0f32; n_b];
        let mut p_buf = vec![0.0f32; n_p];
        for b in 0..n_b {
            let mask_slice = &self.root_proto_mask[b * n_p..(b + 1) * n_p];
            for p in 0..n_p {
                if mask_slice[p] {
                    let off = (b * n_p + p) * dim;
                    p_buf[p] = dot_f32(&qv, &self.root_protos[off..off + dim]);
                } else {
                    p_buf[p] = 0.0;
                }
            }
            root_scores[b] = logsumexp_scaled_masked(&p_buf, mask_slice, 16.0);
        }
        let kb = beams_slice[0].min(n_b).max(1);
        let mut curr_ids = topk_desc_indices(&root_scores, kb);

        for (li, lvl) in self.levels.iter().enumerate() {
            let max_c = lvl.max_children;
            let p_cnt = lvl.n_protos_per_child;
            let mut c_scores = Vec::with_capacity(curr_ids.len() * max_c);
            let mut c_ids = Vec::with_capacity(curr_ids.len() * max_c);
            let mut sub_p = vec![0.0f32; p_cnt];

            for &pid in &curr_ids {
                for ci in 0..max_c {
                    let cm_idx = pid * max_c + ci;
                    if !lvl.child_mask[cm_idx] {
                        continue;
                    }
                    let cid = lvl.child_ids[cm_idx] as usize;
                    let score = if p_cnt == 1 {
                        let off = cm_idx * dim;
                        dot_f32(&qv, &lvl.protos[off..off + dim])
                    } else {
                        let m_base = cm_idx * p_cnt;
                        let mask_s = &lvl.proto_mask[m_base..m_base + p_cnt];
                        for pi in 0..p_cnt {
                            if mask_s[pi] {
                                let off = (m_base + pi) * dim;
                                sub_p[pi] = dot_f32(&qv, &lvl.protos[off..off + dim]);
                            } else {
                                sub_p[pi] = 0.0;
                            }
                        }
                        logsumexp_scaled_masked(&sub_p, mask_s, 16.0)
                    };
                    c_scores.push(score);
                    c_ids.push(cid);
                }
            }
            let k_next = beams_slice
                .get(li + 1)
                .copied()
                .unwrap_or(32)
                .min(c_ids.len())
                .max(1);
            let picked = topk_desc_indices(&c_scores, k_next);
            curr_ids = picked.into_iter().map(|pos| c_ids[pos]).collect();
        }

        let eff_alpha = branch_center_alpha.unwrap_or(self.cfg.cold_branch_center_alpha);
        let max_slot = self.max_slot;
        let mut visited_slots = 0usize;
        let mut cand_pairs: Vec<(f32, i32)> = Vec::with_capacity(curr_ids.len() * max_slot);
        let mut q_c_buf = if eff_alpha > 0.0 {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };
        let mut k_c_buf = if eff_alpha > 0.0 {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        for &g_id in &curr_ids {
            let b_mu_slice = if eff_alpha > 0.0 {
                let bid = self.leaf_branch_ids[g_id] as usize;
                let mu = &self.branch_summary[bid * dim..(bid + 1) * dim];
                for d in 0..dim {
                    q_c_buf[d] = qv[d] - eff_alpha * mu[d];
                }
                l2_normalize_vec_in_place(&mut q_c_buf, 1e-12);
                Some(mu)
            } else {
                None
            };

            let base_slot = g_id * max_slot;
            for si in 0..max_slot {
                if !self.leaf_slot_mask[base_slot + si] {
                    continue;
                }
                visited_slots += 1;
                let di = self.leaf_doc_ids[base_slot + si];
                if di < 0 {
                    continue;
                }
                let k_off = (base_slot + si) * dim;
                let k_vec = &self.leaf_keys[k_off..k_off + dim];
                let raw_sc = dot_f32(&qv, k_vec);
                let final_sc = if let Some(mu) = b_mu_slice {
                    for d in 0..dim {
                        k_c_buf[d] = k_vec[d] - eff_alpha * mu[d];
                    }
                    l2_normalize_vec_in_place(&mut k_c_buf, 1e-12);
                    0.5 * raw_sc + 0.5 * dot_f32(&q_c_buf, &k_c_buf)
                } else {
                    raw_sc
                };
                cand_pairs.push((final_sc, di));
            }
        }

        let (doc_ids, scores) = dedup_topk_desc(&mut cand_pairs, top_k);
        let active_pct = (100.0 * (visited_slots as f32) / (self.n_docs.max(1) as f32)).min(100.0);
        Ok(SearchResult {
            doc_ids,
            scores,
            active_pct,
        })
    }

    pub fn search_packed_cold_batch(
        &self,
        q_embs: &[f32],
        n_queries: usize,
        beams: Option<&[usize]>,
        top_k: usize,
        branch_center_alpha: Option<f32>,
    ) -> Result<Vec<SearchResult>> {
        if q_embs.len() != n_queries * self.dim {
            return Err(HtMemError::InvalidArgument(
                "q_embs shape mismatch".to_string(),
            ));
        }
        let dim = self.dim;
        if n_queries >= 16 {
            (0..n_queries)
                .into_par_iter()
                .map(|qi| {
                    self.search_packed_cold_single(
                        &q_embs[qi * dim..(qi + 1) * dim],
                        beams,
                        top_k,
                        branch_center_alpha,
                    )
                })
                .collect()
        } else {
            (0..n_queries)
                .map(|qi| {
                    self.search_packed_cold_single(
                        &q_embs[qi * dim..(qi + 1) * dim],
                        beams,
                        top_k,
                        branch_center_alpha,
                    )
                })
                .collect()
        }
    }

    pub fn search_packed_cold_dual_single(
        &self,
        q_emb: &[f32],
        q_cols: &[u32],
        q_vals: &[f32],
        alpha_route: f32,
        alpha_score: f32,
        use_branch_rescue: bool,
        use_leaf_rescue: bool,
        beams: Option<(usize, usize)>,
        top_k: usize,
        branch_center_alpha: Option<f32>,
        q_buf_scratch: Option<&mut Vec<f32>>,
    ) -> Result<SearchResult> {
        if !self.has_sparse || self.cfg.depth != 2 {
            let b_vec = beams.map(|(b, l)| vec![b, l]);
            return self.search_packed_cold_single(
                q_emb,
                b_vec.as_deref(),
                top_k,
                branch_center_alpha,
            );
        }
        if q_emb.len() != self.dim {
            return Err(HtMemError::InvalidArgument(
                "query dim mismatch".to_string(),
            ));
        }
        let qv = l2_normalize_vec(q_emb, 1e-12);
        let (kb, kl_cap) = match beams {
            Some((b, l)) => (b.min(self.n_branches_actual).max(1), l.min(self.n_leaves_total).max(1)),
            None => (8.min(self.n_branches_actual).max(1), 32.min(self.n_leaves_total).max(1)),
        };

        let mut local_buf: Vec<f32>;
        let q_buf: &mut Vec<f32> = match q_buf_scratch {
            Some(buf) => {
                if buf.len() != self.sparse_vocab_dim {
                    buf.resize(self.sparse_vocab_dim, 0.0);
                }
                buf
            }
            None => {
                local_buf = vec![0.0f32; self.sparse_vocab_dim];
                &mut local_buf
            }
        };
        for (&c, &v) in q_cols.iter().zip(q_vals.iter()) {
            let ci = c as usize;
            if ci < q_buf.len() {
                q_buf[ci] = v;
            }
        }

        let dim = self.dim;
        let n_b = self.n_branches_actual;
        let n_p = self.cfg.n_prototypes;
        let mut dn_root = vec![0.0f32; n_b];
        let mut p_buf = vec![0.0f32; n_p];
        for b in 0..n_b {
            let mask_s = &self.root_proto_mask[b * n_p..(b + 1) * n_p];
            for p in 0..n_p {
                if mask_s[p] {
                    let off = (b * n_p + p) * dim;
                    p_buf[p] = dot_f32(&qv, &self.root_protos[off..off + dim]);
                } else {
                    p_buf[p] = 0.0;
                }
            }
            dn_root[b] = logsumexp_scaled_masked(&p_buf, mask_s, 16.0);
        }

        let dn_root_z = zscore(&dn_root, 0.02);
        let root_comb = if use_branch_rescue && alpha_route > 0.0 && !q_cols.is_empty() {
            if let Some(ref bsp) = self.branch_sparse_protos_csr {
                let sp_root = bsp.dot_dense(q_buf);
                let sp_root_z = zscore(&sp_root, 0.02);
                dn_root_z
                    .iter()
                    .zip(sp_root_z.iter())
                    .map(|(&d, &s)| (1.0 - alpha_route) * d + alpha_route * s)
                    .collect::<Vec<f32>>()
            } else {
                dn_root_z
            }
        } else {
            dn_root_z
        };
        let top_b = topk_desc_indices(&root_comb, kb);

        let max_l = self.max_leaves_per_branch;
        let mut dn_leaf_v = Vec::with_capacity(top_b.len() * max_l);
        let mut sp_leaf_v = Vec::new();
        let mut b_bonus = Vec::with_capacity(top_b.len() * max_l);
        let mut glob_v = Vec::with_capacity(top_b.len() * max_l);
        let do_leaf_sp = use_leaf_rescue
            && alpha_route > 0.0
            && !q_cols.is_empty()
            && !self.branch_leaf_sp_csrs.is_empty();

        for &bid in &top_b {
            let sp_scores_b = if do_leaf_sp {
                Some(self.branch_leaf_sp_csrs[bid].dot_dense(q_buf))
            } else {
                None
            };
            let mut valid_ord = 0usize;
            for li in 0..max_l {
                if !self.branch_leaf_valid[bid * max_l + li] {
                    continue;
                }
                let off = (bid * max_l + li) * dim;
                dn_leaf_v.push(dot_f32(&qv, &self.branch_leaf_centroids[off..off + dim]));
                if let Some(ref sp_b) = sp_scores_b {
                    sp_leaf_v.push(sp_b.get(valid_ord).copied().unwrap_or(0.0));
                }
                valid_ord += 1;
                b_bonus.push(root_comb[bid]);
                glob_v.push(self.branch_leaf_global[bid * max_l + li] as usize);
            }
        }

        let dn_leaf_z = zscore(&dn_leaf_v, 0.02);
        let leaf_z = if do_leaf_sp && sp_leaf_v.len() == dn_leaf_z.len() {
            let sp_z = zscore(&sp_leaf_v, 0.02);
            dn_leaf_z
                .iter()
                .zip(sp_z.iter())
                .map(|(&d, &s)| (1.0 - alpha_route) * d + alpha_route * s)
                .collect::<Vec<f32>>()
        } else {
            dn_leaf_z
        };
        let comb_leaf: Vec<f32> = b_bonus
            .iter()
            .zip(leaf_z.iter())
            .map(|(&bb, &lz)| 0.25 * bb + lz)
            .collect();
        let kl = kl_cap.min(glob_v.len()).max(1);
        let pick_l = topk_desc_indices(&comb_leaf, kl);
        let sel_g_ids: Vec<usize> = pick_l.into_iter().map(|p| glob_v[p]).collect();

        let eff_alpha = branch_center_alpha.unwrap_or(self.cfg.cold_branch_center_alpha);
        let max_slot = self.max_slot;
        let mut cand_docs = Vec::with_capacity(sel_g_ids.len() * max_slot);
        let mut dn_v = Vec::with_capacity(sel_g_ids.len() * max_slot);
        let mut sp_v = Vec::with_capacity(sel_g_ids.len() * max_slot);
        let use_sp_score = alpha_score > 0.0 && !q_cols.is_empty();
        let mut q_c_buf = if eff_alpha > 0.0 {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };
        let mut k_c_buf = if eff_alpha > 0.0 {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        for &g_id in &sel_g_ids {
            let b_mu_slice = if eff_alpha > 0.0 {
                let bid = self.leaf_branch_ids[g_id] as usize;
                let mu = &self.branch_summary[bid * dim..(bid + 1) * dim];
                for d in 0..dim {
                    q_c_buf[d] = qv[d] - eff_alpha * mu[d];
                }
                l2_normalize_vec_in_place(&mut q_c_buf, 1e-12);
                Some(mu)
            } else {
                None
            };

            let base_slot = g_id * max_slot;
            let leaf_sp_csr = &self.leaf_sparse_csrs[g_id];
            for si in 0..max_slot {
                if !self.leaf_slot_mask[base_slot + si] {
                    continue;
                }
                let di = self.leaf_doc_ids[base_slot + si];
                let k_off = (base_slot + si) * dim;
                let k_vec = &self.leaf_keys[k_off..k_off + dim];
                let raw_sc = dot_f32(&qv, k_vec);
                let final_dn = if let Some(mu) = b_mu_slice {
                    for d in 0..dim {
                        k_c_buf[d] = k_vec[d] - eff_alpha * mu[d];
                    }
                    l2_normalize_vec_in_place(&mut k_c_buf, 1e-12);
                    0.5 * raw_sc + 0.5 * dot_f32(&q_c_buf, &k_c_buf)
                } else {
                    raw_sc
                };
                cand_docs.push(di);
                dn_v.push(final_dn);
                if use_sp_score {
                    let s_val = if si < leaf_sp_csr.n_rows {
                        leaf_sp_csr.row_dot_dense(si, q_buf)
                    } else {
                        0.0
                    };
                    sp_v.push(s_val);
                }
            }
        }

        for &c in q_cols {
            let ci = c as usize;
            if ci < q_buf.len() {
                q_buf[ci] = 0.0;
            }
        }

        let visited_slots = cand_docs.len();
        let fused = if use_sp_score {
            let dn_z = zscore(&dn_v, 0.02);
            let sp_z = zscore(&sp_v, 0.02);
            dn_z.iter()
                .zip(sp_z.iter())
                .map(|(&d, &s)| (1.0 - alpha_score) * d + alpha_score * s)
                .collect::<Vec<f32>>()
        } else {
            dn_v
        };

        let mut cand_pairs: Vec<(f32, i32)> = Vec::with_capacity(visited_slots);
        for (&di, &fv) in cand_docs.iter().zip(fused.iter()) {
            if di >= 0 {
                cand_pairs.push((fv, di));
            }
        }
        let (doc_ids, scores) = dedup_topk_desc(&mut cand_pairs, top_k);
        let active_pct = (100.0 * (visited_slots as f32) / (self.n_docs.max(1) as f32)).min(100.0);
        Ok(SearchResult {
            doc_ids,
            scores,
            active_pct,
        })
    }

    pub fn search_packed_cold_dual_batch(
        &self,
        q_embs: &[f32],
        q_sparse: &CsrMatrix,
        alpha_route: f32,
        alpha_score: f32,
        use_branch_rescue: bool,
        use_leaf_rescue: bool,
        beams: Option<(usize, usize)>,
        top_k: usize,
        branch_center_alpha: Option<f32>,
    ) -> Result<Vec<SearchResult>> {
        let n_q = q_sparse.n_rows;
        if q_embs.len() != n_q * self.dim {
            return Err(HtMemError::InvalidArgument(
                "q_embs shape mismatch".to_string(),
            ));
        }
        let dim = self.dim;
        if n_q >= 16 {
            (0..n_q)
                .into_par_iter()
                .map_init(
                    || vec![0.0f32; self.sparse_vocab_dim],
                    |buf, qi| {
                        let (qc, qv) = q_sparse.row_slice(qi);
                        self.search_packed_cold_dual_single(
                            &q_embs[qi * dim..(qi + 1) * dim],
                            qc,
                            qv,
                            alpha_route,
                            alpha_score,
                            use_branch_rescue,
                            use_leaf_rescue,
                            beams,
                            top_k,
                            branch_center_alpha,
                            Some(buf),
                        )
                    },
                )
                .collect()
        } else {
            let mut buf = vec![0.0f32; self.sparse_vocab_dim];
            (0..n_q)
                .map(|qi| {
                    let (qc, qv) = q_sparse.row_slice(qi);
                    self.search_packed_cold_dual_single(
                        &q_embs[qi * dim..(qi + 1) * dim],
                        qc,
                        qv,
                        alpha_route,
                        alpha_score,
                        use_branch_rescue,
                        use_leaf_rescue,
                        beams,
                        top_k,
                        branch_center_alpha,
                        Some(&mut buf),
                    )
                })
                .collect()
        }
    }

    fn update_single_leaf(&mut self, global_li: usize, b_idx: usize, local_li: usize) {
        let dim = self.dim;
        let max_slot = self.max_slot;
        let base_slot = global_li * max_slot;
        for si in 0..max_slot {
            let k_off = (base_slot + si) * dim;
            self.leaf_keys[k_off..k_off + dim].fill(0.0);
            self.leaf_doc_ids[base_slot + si] = -1;
            self.leaf_slot_mask[base_slot + si] = false;
        }
        let d_arr = &self.leaf_doc_lists[global_li];
        let cnt = d_arr.len();
        let mut cent = vec![0.0f32; dim];
        for (si, &di) in d_arr.iter().enumerate() {
            let src = &self.doc_keys[(di as usize) * dim..(di as usize + 1) * dim];
            let k_off = (base_slot + si) * dim;
            self.leaf_keys[k_off..k_off + dim].copy_from_slice(src);
            self.leaf_doc_ids[base_slot + si] = di;
            self.leaf_slot_mask[base_slot + si] = true;
            for d in 0..dim {
                cent[d] += src[d];
            }
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            for x in cent.iter_mut() {
                *x *= inv;
            }
            l2_normalize_vec_in_place(&mut cent, 1e-12);
        }
        self.leaf_centroids_flat[global_li * dim..(global_li + 1) * dim].copy_from_slice(&cent);
        let blc_off = (b_idx * self.max_leaves_per_branch + local_li) * dim;
        self.branch_leaf_centroids[blc_off..blc_off + dim].copy_from_slice(&cent);
    }

    fn grow_branch_leaf_capacity(&mut self, min_needed: usize) {
        let nb = self.n_branches_actual;
        let old_l = self.max_leaves_per_branch;
        let new_l = (old_l * 2).max(old_l + 4).max(min_needed);
        let dim = self.dim;
        let mut new_c = vec![0.0f32; nb * new_l * dim];
        let mut new_v = vec![false; nb * new_l];
        let mut new_g = vec![0i32; nb * new_l];
        for b in 0..nb {
            for li in 0..old_l {
                let s_off = (b * old_l + li) * dim;
                let d_off = (b * new_l + li) * dim;
                new_c[d_off..d_off + dim].copy_from_slice(&self.branch_leaf_centroids[s_off..s_off + dim]);
                new_v[b * new_l + li] = self.branch_leaf_valid[b * old_l + li];
                new_g[b * new_l + li] = self.branch_leaf_global[b * old_l + li];
            }
        }
        self.branch_leaf_centroids = new_c;
        self.branch_leaf_valid = new_v;
        self.branch_leaf_global = new_g;
        self.max_leaves_per_branch = new_l;
    }

    fn sync_depth2_level0(&mut self) {
        self.levels = vec![LevelData {
            n_parents: self.n_branches_actual,
            max_children: self.max_leaves_per_branch,
            n_protos_per_child: 1,
            dim: self.dim,
            protos: self.branch_leaf_centroids.clone(),
            proto_mask: self.branch_leaf_valid.clone(),
            child_ids: self.branch_leaf_global.clone(),
            child_mask: self.branch_leaf_valid.clone(),
        }];
    }

    fn insert_doc_into_existing_branch(&mut self, new_id: i32, vec: &[f32]) -> (usize, usize, usize) {
        let dim = self.dim;
        let n_b = self.n_branches_actual;
        let n_p = self.cfg.n_prototypes;
        let mut best_b = 0usize;
        let mut best_b_sc = f32::NEG_INFINITY;
        let mut p_buf = vec![0.0f32; n_p];
        for b in 0..n_b {
            let mask_s = &self.root_proto_mask[b * n_p..(b + 1) * n_p];
            for p in 0..n_p {
                if mask_s[p] {
                    let off = (b * n_p + p) * dim;
                    p_buf[p] = dot_f32(vec, &self.root_protos[off..off + dim]);
                } else {
                    p_buf[p] = 0.0;
                }
            }
            let sc = logsumexp_scaled_masked(&p_buf, mask_s, 16.0);
            if sc > best_b_sc {
                best_b_sc = sc;
                best_b = b;
            }
        }

        let max_l = self.max_leaves_per_branch;
        let mut best_local = 0usize;
        let mut best_l_sc = f32::NEG_INFINITY;
        for li in 0..max_l {
            if !self.branch_leaf_valid[best_b * max_l + li] {
                continue;
            }
            let off = (best_b * max_l + li) * dim;
            let sc = dot_f32(vec, &self.branch_leaf_centroids[off..off + dim]);
            if sc > best_l_sc {
                best_l_sc = sc;
                best_local = li;
            }
        }
        let global_li = self.branch_leaf_global[best_b * max_l + best_local] as usize;
        let mut cur_docs = self.leaf_doc_lists[global_li].clone();
        cur_docs.push(new_id);

        if cur_docs.len() <= self.max_slot {
            self.leaf_doc_lists[global_li] = cur_docs;
            self.doc_to_leaves[new_id as usize] = vec![(best_b, best_local, global_li)];
            self.update_single_leaf(global_li, best_b, best_local);
            self.total_leaf_entries += 1;
            self.sync_depth2_level0();
            return (best_b, best_local, global_li);
        }

        let lk = gather_doc_keys(&self.doc_keys, dim, &cur_docs);
        let (sub_lbl, _) =
            fast_spherical_kmeans(&lk, cur_docs.len(), dim, 2, 6, self.cfg.seed + new_id as u64);
        let mut grp0 = Vec::new();
        let mut grp1 = Vec::new();
        for (&di, &c) in cur_docs.iter().zip(sub_lbl.iter()) {
            if c == 0 {
                grp0.push(di);
            } else {
                grp1.push(di);
            }
        }
        if grp0.is_empty() || grp1.is_empty() {
            let mid = cur_docs.len() / 2;
            grp0 = cur_docs[..mid].to_vec();
            grp1 = cur_docs[mid..].to_vec();
        }

        let new_global_li = self.n_leaves_total;
        self.leaf_doc_lists[global_li] = grp0.clone();
        self.leaf_doc_lists.push(grp1.clone());
        self.leaf_branch_ids.push(best_b as i32);
        self.leaf_keys.resize((new_global_li + 1) * self.max_slot * dim, 0.0);
        self.leaf_doc_ids.resize((new_global_li + 1) * self.max_slot, -1);
        self.leaf_slot_mask.resize((new_global_li + 1) * self.max_slot, false);
        self.leaf_centroids_flat.resize((new_global_li + 1) * dim, 0.0);
        self.n_leaves_total += 1;
        self.total_leaf_entries += 1;

        let new_local_li = (0..self.max_leaves_per_branch)
            .filter(|&li| self.branch_leaf_valid[best_b * self.max_leaves_per_branch + li])
            .count();
        if new_local_li >= self.max_leaves_per_branch {
            self.grow_branch_leaf_capacity(new_local_li + 1);
        }
        let ml = self.max_leaves_per_branch;
        self.branch_leaf_valid[best_b * ml + new_local_li] = true;
        self.branch_leaf_global[best_b * ml + new_local_li] = new_global_li as i32;
        self.update_single_leaf(global_li, best_b, best_local);
        self.update_single_leaf(new_global_li, best_b, new_local_li);

        for &di in &grp1 {
            let entries = &mut self.doc_to_leaves[di as usize];
            entries.retain(|e| e.2 != global_li);
            entries.push((best_b, new_local_li, new_global_li));
        }
        let ret = if grp0.contains(&new_id) {
            self.doc_to_leaves[new_id as usize] = vec![(best_b, best_local, global_li)];
            (best_b, best_local, global_li)
        } else {
            (best_b, new_local_li, new_global_li)
        };
        self.sync_depth2_level0();
        ret
    }

    fn detach_docs_from_existing_leaves(&mut self, doc_ids_set: &HashSet<i32>) {
        let mut touched: HashSet<(usize, usize, usize)> = HashSet::new();
        for &di in doc_ids_set {
            for &entry in &self.doc_to_leaves[di as usize] {
                touched.insert(entry);
            }
            self.doc_to_leaves[di as usize].clear();
        }
        let dim = self.dim;
        let max_slot = self.max_slot;
        let ml = self.max_leaves_per_branch;
        for (b_idx, loc_l, g_id) in touched {
            let old_len = self.leaf_doc_lists[g_id].len();
            let kept: Vec<i32> = self.leaf_doc_lists[g_id]
                .iter()
                .copied()
                .filter(|x| !doc_ids_set.contains(x))
                .collect();
            let removed = old_len.saturating_sub(kept.len());
            if removed == 0 {
                continue;
            }
            self.leaf_doc_lists[g_id] = kept;
            self.total_leaf_entries = self.total_leaf_entries.saturating_sub(removed);
            if !self.leaf_doc_lists[g_id].is_empty() {
                self.update_single_leaf(g_id, b_idx, loc_l);
            } else {
                let base = g_id * max_slot;
                for si in 0..max_slot {
                    let k_off = (base + si) * dim;
                    self.leaf_keys[k_off..k_off + dim].fill(0.0);
                    self.leaf_doc_ids[base + si] = -1;
                    self.leaf_slot_mask[base + si] = false;
                }
                self.leaf_centroids_flat[g_id * dim..(g_id + 1) * dim].fill(0.0);
                let blc_off = (b_idx * ml + loc_l) * dim;
                self.branch_leaf_centroids[blc_off..blc_off + dim].fill(0.0);
                self.branch_leaf_valid[b_idx * ml + loc_l] = false;
            }
        }
    }

    pub fn spawn_new_branches_from_docs(&mut self, new_doc_ids: &[i32], k_new: usize) -> usize {
        if new_doc_ids.is_empty() {
            return 0;
        }
        let dim = self.dim;
        let sub_keys = gather_doc_keys(&self.doc_keys, dim, new_doc_ids);
        let k_eff = k_new
            .max(1)
            .min((new_doc_ids.len() / (self.cfg.max_leaf_docs / 2).max(4)).max(1));
        let buckets: Vec<Vec<i32>> = if k_eff == 1 {
            vec![new_doc_ids.to_vec()]
        } else {
            let (lbls, _) = if self.cfg.balanced {
                balanced_spherical_kmeans(
                    &sub_keys,
                    new_doc_ids.len(),
                    dim,
                    k_eff,
                    12,
                    self.cfg.bias_margin_scale,
                    self.cfg.seed + (self.novel_spawn_events as u64) * 97,
                )
            } else {
                fast_spherical_kmeans(
                    &sub_keys,
                    new_doc_ids.len(),
                    dim,
                    k_eff,
                    12,
                    self.cfg.seed + (self.novel_spawn_events as u64) * 97,
                )
            };
            group_indices_by_label(&lbls, k_eff)
                .into_iter()
                .filter(|g| !g.is_empty())
                .map(|g| g.into_iter().map(|i| new_doc_ids[i]).collect())
                .collect()
        };

        let old_nb = self.n_branches_actual;
        let add_nb = buckets.len();
        let new_nb = old_nb + add_nb;
        let n_p = self.cfg.n_prototypes;

        let mut new_rp = vec![0.0f32; new_nb * n_p * dim];
        let mut new_rpm = vec![false; new_nb * n_p];
        let mut new_bs = vec![0.0f32; new_nb * dim];
        new_rp[..self.root_protos.len()].copy_from_slice(&self.root_protos);
        new_rpm[..self.root_proto_mask.len()].copy_from_slice(&self.root_proto_mask);
        new_bs[..self.branch_summary.len()].copy_from_slice(&self.branch_summary);

        let mut added_branch_globals: Vec<Vec<usize>> = Vec::with_capacity(add_nb);
        let mut added_leaf_docs: Vec<Vec<i32>> = Vec::new();
        let mut added_leaf_bids: Vec<i32> = Vec::new();

        for (off, b_arr) in buckets.into_iter().enumerate() {
            let b_idx = old_nb + off;
            let b_keys = gather_doc_keys(&self.doc_keys, dim, &b_arr);
            let (bp, p_cnt) =
                fit_prototypes(&b_keys, b_arr.len(), dim, n_p, self.cfg.seed + (b_idx as u64) * 13 + 7);
            for pi in 0..p_cnt {
                let dst = (b_idx * n_p + pi) * dim;
                new_rp[dst..dst + dim].copy_from_slice(&bp[pi * dim..(pi + 1) * dim]);
                new_rpm[b_idx * n_p + pi] = true;
            }
            let b_sum = normalize_mean_of_rows(&bp, p_cnt, dim);
            new_bs[b_idx * dim..(b_idx + 1) * dim].copy_from_slice(&b_sum);

            let mut chunks = if self.cfg.balanced {
                let lp = self.partition_params(14, self.cfg.seed + 2000 + b_idx as u64);
                tiered_bounded_leaves(
                    &b_arr,
                    &b_keys,
                    dim,
                    self.max_slot,
                    self.cfg.target_fill,
                    self.cfg.min_fill,
                    &lp,
                )
            } else {
                split_to_bounded_leaves(
                    &b_arr,
                    &b_keys,
                    dim,
                    self.max_slot,
                    self.cfg.seed + 2000 + b_idx as u64,
                )
            };
            if self.cfg.free_slot_leaf_fill && chunks.len() > 1 {
                chunks = add_leaf_margin_overlap_in_branch(
                    chunks,
                    &self.doc_keys,
                    dim,
                    self.max_slot,
                    self.cfg.free_slot_tau_leaf,
                );
            }

            let mut g_ids = Vec::with_capacity(chunks.len());
            for (local_li, l_docs) in chunks.into_iter().enumerate() {
                let g_id = self.n_leaves_total + added_leaf_docs.len();
                for &di in &l_docs {
                    self.doc_to_leaves[di as usize].push((b_idx, local_li, g_id));
                }
                added_leaf_docs.push(l_docs);
                added_leaf_bids.push(b_idx as i32);
                g_ids.push(g_id);
            }
            added_branch_globals.push(g_ids);
        }

        let n_add_leaves = added_leaf_docs.len();
        let old_n_leaves = self.n_leaves_total;
        let new_n_leaves = old_n_leaves + n_add_leaves;
        let max_slot = self.max_slot;
        self.leaf_keys.resize(new_n_leaves * max_slot * dim, 0.0);
        self.leaf_doc_ids.resize(new_n_leaves * max_slot, -1);
        self.leaf_slot_mask.resize(new_n_leaves * max_slot, false);
        self.leaf_centroids_flat.resize(new_n_leaves * dim, 0.0);
        self.leaf_branch_ids.extend_from_slice(&added_leaf_bids);

        for (li_off, d_arr) in added_leaf_docs.iter().enumerate() {
            let g_id = old_n_leaves + li_off;
            let base = g_id * max_slot;
            let mut cent = vec![0.0f32; dim];
            for (si, &di) in d_arr.iter().enumerate() {
                let src = &self.doc_keys[(di as usize) * dim..(di as usize + 1) * dim];
                let k_off = (base + si) * dim;
                self.leaf_keys[k_off..k_off + dim].copy_from_slice(src);
                self.leaf_doc_ids[base + si] = di;
                self.leaf_slot_mask[base + si] = true;
                for d in 0..dim {
                    cent[d] += src[d];
                }
            }
            if !d_arr.is_empty() {
                let inv = 1.0 / (d_arr.len() as f32);
                for x in cent.iter_mut() {
                    *x *= inv;
                }
                l2_normalize_vec_in_place(&mut cent, 1e-12);
            }
            self.leaf_centroids_flat[g_id * dim..(g_id + 1) * dim].copy_from_slice(&cent);
            self.total_leaf_entries += d_arr.len();
        }
        self.leaf_doc_lists.extend(added_leaf_docs);
        self.n_leaves_total = new_n_leaves;

        let new_max_l = self
            .max_leaves_per_branch
            .max(added_branch_globals.iter().map(|g| g.len()).max().unwrap_or(0));
        let old_ml = self.max_leaves_per_branch;
        let mut new_blc = vec![0.0f32; new_nb * new_max_l * dim];
        let mut new_blv = vec![false; new_nb * new_max_l];
        let mut new_blg = vec![0i32; new_nb * new_max_l];
        for b in 0..old_nb {
            for li in 0..old_ml {
                let s_off = (b * old_ml + li) * dim;
                let d_off = (b * new_max_l + li) * dim;
                new_blc[d_off..d_off + dim]
                    .copy_from_slice(&self.branch_leaf_centroids[s_off..s_off + dim]);
                new_blv[b * new_max_l + li] = self.branch_leaf_valid[b * old_ml + li];
                new_blg[b * new_max_l + li] = self.branch_leaf_global[b * old_ml + li];
            }
        }
        for (off, g_ids) in added_branch_globals.iter().enumerate() {
            let b_idx = old_nb + off;
            for (li, &g_id) in g_ids.iter().enumerate() {
                let d_off = (b_idx * new_max_l + li) * dim;
                new_blc[d_off..d_off + dim]
                    .copy_from_slice(&self.leaf_centroids_flat[g_id * dim..(g_id + 1) * dim]);
                new_blv[b_idx * new_max_l + li] = true;
                new_blg[b_idx * new_max_l + li] = g_id as i32;
            }
        }

        self.n_branches_actual = new_nb;
        self.max_leaves_per_branch = new_max_l;
        self.root_protos = new_rp;
        self.root_proto_mask = new_rpm;
        self.branch_summary = new_bs;
        self.branch_leaf_centroids = new_blc;
        self.branch_leaf_valid = new_blv;
        self.branch_leaf_global = new_blg;
        self.novel_spawn_events += 1;
        self.sync_depth2_level0();
        add_nb
    }

    pub fn flush_novel_branches(&mut self, force: bool) -> usize {
        if self.novel_doc_ids.is_empty() {
            return 0;
        }
        let min_docs = self.effective_min_branch_docs();
        let arr = self.novel_doc_ids.clone();
        if arr.len() < min_docs && !force {
            return 0;
        }
        let dim = self.dim;
        let sub = gather_doc_keys(&self.doc_keys, dim, &arr);
        let denom = (min_docs.max(self.cfg.dynamic_target_branch_size) as f32).max(1.0);
        let k_try = ((arr.len() as f32) / denom).round().max(1.0) as usize;
        let (lbls, cents) = if k_try == 1 {
            (vec![0i32; arr.len()], normalize_mean_of_rows(&sub, arr.len(), dim))
        } else {
            fast_spherical_kmeans(
                &sub,
                arr.len(),
                dim,
                k_try,
                12,
                self.cfg.seed + (self.novel_spawn_events as u64) * 71,
            )
        };

        let mut to_promote: Vec<Vec<i32>> = Vec::new();
        let mut keep_pool: Vec<i32> = Vec::new();
        for ci in 0..k_try {
            let mut grp_idxs = Vec::new();
            let mut grp_docs = Vec::new();
            for (pos, &l) in lbls.iter().enumerate() {
                if l as usize == ci {
                    grp_idxs.push(pos);
                    grp_docs.push(arr[pos]);
                }
            }
            if grp_docs.is_empty() {
                continue;
            }
            let c_vec = &cents[ci * dim..(ci + 1) * dim];
            let coh: f32 = grp_idxs
                .iter()
                .map(|&p| dot_f32(&sub[p * dim..(p + 1) * dim], c_vec))
                .sum::<f32>()
                / (grp_idxs.len() as f32);
            if force || (grp_docs.len() >= min_docs && coh >= self.dynamic_min_coherence) {
                to_promote.push(grp_docs);
            } else {
                keep_pool.extend(grp_docs);
            }
        }

        let mut spawned = 0usize;
        if !to_promote.is_empty() {
            let promoted_all: HashSet<i32> = to_promote.iter().flatten().copied().collect();
            self.detach_docs_from_existing_leaves(&promoted_all);
            for grp in &to_promote {
                spawned += self.spawn_new_branches_from_docs(grp, 1);
            }
            self.novel_doc_ids = keep_pool;
            if self.has_sparse {
                self.rebuild_all_sparse_structures();
            }
        }
        spawned
    }

    pub fn add_document(&mut self, doc_emb: &[f32], doc_sparse: Option<&CsrMatrix>) -> Result<i32> {
        if self.cfg.depth != 2 || self.n_docs == 0 {
            return Err(HtMemError::InvalidState(
                "add_document requires a built depth=2 index".to_string(),
            ));
        }
        if doc_emb.len() != self.dim {
            return Err(HtMemError::InvalidArgument(
                "doc_emb dim mismatch".to_string(),
            ));
        }
        let vec = l2_normalize_vec(doc_emb, 1e-12);
        let new_id = self.n_docs as i32;
        self.doc_keys.extend_from_slice(&vec);
        self.doc_to_leaves.push(Vec::new());
        self.n_docs += 1;

        if self.has_sparse {
            let add_sp = match doc_sparse {
                Some(sp) => {
                    if sp.n_rows != 1 {
                        return Err(HtMemError::InvalidArgument(
                            "doc_sparse must have exactly 1 row".to_string(),
                        ));
                    }
                    sp.clone()
                }
                None => CsrMatrix::empty(1, self.sparse_vocab_dim),
            };
            let stacked = self.doc_sparse_csr.as_ref().unwrap().vstack(&add_sp)?;
            self.doc_sparse_csr = Some(stacked);
        }

        let max_sim = self.max_root_proto_similarity_vec(&vec);
        self.insert_doc_into_existing_branch(new_id, &vec);

        let mut spawned = 0usize;
        if self.cfg.enable_dynamic_branches && max_sim < self.novel_sim_threshold {
            self.novel_doc_ids.push(new_id);
            if self.novel_doc_ids.len() >= self.effective_min_branch_docs() {
                spawned = self.flush_novel_branches(false);
            }
        }
        if self.has_sparse && spawned == 0 {
            self.rebuild_all_sparse_structures();
        }
        Ok(new_id)
    }

    pub fn add_documents(
        &mut self,
        doc_embs: &[f32],
        n_stream: usize,
        doc_sparse: Option<&CsrMatrix>,
        flush_remaining: bool,
    ) -> Result<AddDocumentsReport> {
        if self.cfg.depth != 2 || self.n_docs == 0 {
            return Err(HtMemError::InvalidState(
                "add_documents requires a built depth=2 index".to_string(),
            ));
        }
        if n_stream == 0 {
            return Ok(AddDocumentsReport {
                n_added: 0,
                n_routed_existing: 0,
                n_flagged_novel: 0,
                branches_before: self.n_branches_actual,
                branches_after: self.n_branches_actual,
                branches_spawned: 0,
            });
        }
        if doc_embs.len() != n_stream * self.dim {
            return Err(HtMemError::InvalidArgument(
                "doc_embs shape mismatch".to_string(),
            ));
        }
        let embs = l2_normalize_rows(doc_embs, n_stream, self.dim, 1e-12);
        let start_id = self.n_docs;
        self.doc_keys.extend_from_slice(&embs);
        self.doc_to_leaves.resize(start_id + n_stream, Vec::new());
        self.n_docs += n_stream;

        if self.has_sparse {
            let add_sp = match doc_sparse {
                Some(sp) => {
                    if sp.n_rows != n_stream {
                        return Err(HtMemError::InvalidArgument(
                            "doc_sparse row count must match n_stream".to_string(),
                        ));
                    }
                    sp.clone()
                }
                None => CsrMatrix::empty(n_stream, self.sparse_vocab_dim),
            };
            let stacked = self.doc_sparse_csr.as_ref().unwrap().vstack(&add_sp)?;
            self.doc_sparse_csr = Some(stacked);
        }

        let branches_before = self.n_branches_actual;
        let mut n_flagged = 0usize;
        let mut n_routed_old = 0usize;
        let min_docs = self.effective_min_branch_docs();
        let dim = self.dim;

        for start in (0..n_stream).step_by(256) {
            let end = (start + 256).min(n_stream);
            for i in start..end {
                let new_id = (start_id + i) as i32;
                let vec = &embs[i * dim..(i + 1) * dim];
                let max_sim = self.max_root_proto_similarity_vec(vec);
                self.insert_doc_into_existing_branch(new_id, vec);
                if self.cfg.enable_dynamic_branches && max_sim < self.novel_sim_threshold {
                    self.novel_doc_ids.push(new_id);
                    n_flagged += 1;
                } else {
                    n_routed_old += 1;
                }
            }
            if self.cfg.enable_dynamic_branches && self.novel_doc_ids.len() >= min_docs {
                self.flush_novel_branches(false);
            }
        }
        if flush_remaining && self.cfg.enable_dynamic_branches && !self.novel_doc_ids.is_empty() {
            self.flush_novel_branches(true);
        }
        if self.has_sparse {
            self.rebuild_all_sparse_structures();
        }
        Ok(AddDocumentsReport {
            n_added: n_stream,
            n_routed_existing: n_routed_old,
            n_flagged_novel: n_flagged,
            branches_before,
            branches_after: self.n_branches_actual,
            branches_spawned: self.n_branches_actual.saturating_sub(branches_before),
        })
    }

    pub fn structural_stats(&self) -> StructuralStats {
        let mean_leaf_size = if self.leaf_doc_lists.is_empty() {
            0.0
        } else {
            (self.total_leaf_entries as f32) / (self.leaf_doc_lists.len() as f32)
        };
        let fill_ratio_pct = 100.0 * (self.total_leaf_entries as f32)
            / ((self.n_leaves_total * self.max_slot).max(1) as f32);
        let overlap_factor = (self.total_leaf_entries as f32) / (self.n_docs.max(1) as f32);

        let mut b_counts = vec![0usize; self.n_branches_actual];
        for (g_id, &bid) in self.leaf_branch_ids.iter().enumerate() {
            if (bid as usize) < b_counts.len() {
                b_counts[bid as usize] += self.leaf_doc_lists[g_id].len();
            }
        }
        let branch_gini = gini_coefficient(&b_counts);

        let dense_bytes = self.leaf_keys.len() * std::mem::size_of::<f32>()
            + self.leaf_doc_ids.len() * std::mem::size_of::<i32>()
            + self.leaf_slot_mask.len()
            + self.root_protos.len() * std::mem::size_of::<f32>()
            + self.branch_leaf_centroids.len() * std::mem::size_of::<f32>();
        let mut sparse_bytes = 0usize;
        if self.has_sparse {
            if let Some(ref sp) = self.doc_sparse_csr {
                sparse_bytes += sp.nbytes();
            }
            if let Some(ref bsp) = self.branch_sparse_protos_csr {
                sparse_bytes += bsp.nbytes();
            }
            if let Some(ref lsp) = self.leaf_sparse_protos_csr {
                sparse_bytes += lsp.nbytes();
            }
        }
        let mb = 1024.0 * 1024.0;
        let dense_ram_mb = (dense_bytes as f32) / mb;
        let sparse_ram_mb = (sparse_bytes as f32) / mb;
        StructuralStats {
            n_docs: self.n_docs,
            n_branches_actual: self.n_branches_actual,
            n_leaves_total: self.n_leaves_total,
            max_slot: self.max_slot,
            mean_leaf_size,
            fill_ratio_pct,
            overlap_factor,
            branch_gini,
            dense_ram_mb,
            sparse_ram_mb,
            total_ram_mb: dense_ram_mb + sparse_ram_mb,
            root_partitioner_used: self.root_partitioner_used.clone(),
        }
    }
}
