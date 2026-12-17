import copy
from dataclasses import fields
import math
import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F
from .config import HTMemConfig
from .hnsw_backend import HNSWMultiViewIndex
from .lora_encoder import TopKLoRAEncoder
from .math_ops import (
    cleanup_torch_cache,
    compute_sparse_query_stats,
    l2_normalize_np,
    resolve_device,
    zscore_t,
)
from .metrics import evaluate_full_metrics
from .neural_modules import ContentAddressedTextTreeModule, MultiViewTreeHead, build_content_mask
from .packed_index import PackedHTMemIndex
from .rust_interop import export_bundle_from_engine


def _mine_frozen_hard_negatives(
    q_embs: np.ndarray,
    doc_embs: np.ndarray,
    pos_lists: list[list[int]],
    top_k: int = 64,
) -> list[list[int]]:
    n_q = len(q_embs)
    n_d = len(doc_embs)
    k_fetch = min(n_d, top_k + 24)
    hard_negs: list[list[int]] = []
    for start in range(0, n_q, 128):
        end = min(n_q, start + 128)
        sims = q_embs[start:end] @ doc_embs.T
        for li in range(end - start):
            qi = start + li
            pos_set = set(pos_lists[qi])
            row = sims[li]
            cand = np.argpartition(-row, k_fetch - 1)[:k_fetch] if k_fetch < n_d else np.arange(n_d)
            cand = cand[np.argsort(-row[cand])]
            hard_negs.append([int(d) for d in cand if int(d) not in pos_set][:top_k])
    return hard_negs


def _mine_sparse_hard_negatives(
    q_sp_csr: sparse.csr_matrix,
    doc_sp_csr: sparse.csr_matrix,
    pos_lists: list[list[int]],
    top_k: int = 48,
) -> list[list[int]]:
    n_q = int(q_sp_csr.shape[0])
    n_d = int(doc_sp_csr.shape[0])
    k_fetch = min(n_d, top_k + 24)
    doc_t = doc_sp_csr.T.tocsr()
    hard_negs: list[list[int]] = []
    for start in range(0, n_q, 64):
        end = min(n_q, start + 64)
        sims = (q_sp_csr[start:end] @ doc_t).toarray().astype(np.float32, copy=False)
        for li in range(end - start):
            qi = start + li
            pos_set = set(pos_lists[qi])
            row = sims[li]
            cand = np.argpartition(-row, k_fetch - 1)[:k_fetch] if k_fetch < n_d else np.arange(n_d)
            cand = cand[np.argsort(-row[cand])]
            hard_negs.append([int(d) for d in cand if int(d) not in pos_set and row[d] > 0.0][:top_k])
    return hard_negs


def _compute_nce_loss(pos_s: torch.Tensor, neg_s: torch.Tensor, mode: str) -> torch.Tensor:
    lse_neg = torch.logsumexp(neg_s, dim=0)
    loss_decoupled = (torch.logaddexp(pos_s, lse_neg.expand_as(pos_s)) - pos_s).mean()
    loss_lse = torch.logsumexp(torch.cat([pos_s, neg_s], dim=0), dim=0) - torch.logsumexp(pos_s, dim=0)
    if mode == "decoupled":
        return loss_decoupled
    if mode == "lse":
        return loss_lse
    return 0.5 * loss_decoupled + 0.5 * loss_lse


class HTMemEngine:
    def __init__(self, config: HTMemConfig | None = None):
        self.cfg = config or HTMemConfig()
        self.device = resolve_device(self.cfg.device)
        self.tree_device = self.device
        self.mode = "uninitialized"
        self.fit_info: dict = {}

        self.index = PackedHTMemIndex(
            depth=self.cfg.depth,
            n_branches=self.cfg.n_branches,
            max_leaf_docs=self.cfg.max_leaf_docs,
            balanced=self.cfg.balanced,
            partitioner=self.cfg.partitioner,
            emeans_min_n=self.cfg.emeans_min_n,
            emeans_strict_min_n=self.cfg.emeans_strict_min_n,
            emeans_nepochs=self.cfg.emeans_nepochs,
            emeans_batch_law=self.cfg.emeans_batch_law,
            emeans_u=self.cfg.emeans_u,
            emeans_lower_factor=self.cfg.emeans_lower_factor,
            emeans_upper_factor=self.cfg.emeans_upper_factor,
            emeans_backend=self.cfg.emeans_backend,
            emeans_cuda_graphs=self.cfg.emeans_cuda_graphs,
            target_fill=self.cfg.target_fill,
            min_fill=self.cfg.min_fill,
            bias_margin_scale=self.cfg.bias_margin_scale,
            root_overlap_mode=self.cfg.root_overlap_mode,
            target_root_overlap=self.cfg.target_root_overlap,
            root_overlap_ratio=self.cfg.root_overlap_ratio,
            free_slot_leaf_fill=self.cfg.free_slot_leaf_fill,
            free_slot_tau_leaf=self.cfg.free_slot_tau_leaf,
            cold_branch_center_alpha=self.cfg.cold_branch_center_alpha,
            n_prototypes=self.cfg.n_prototypes,
            enable_dynamic_branches=self.cfg.enable_dynamic_branches,
            stage_novel_docs=self.cfg.stage_novel_docs,
            dynamic_novel_quantile=self.cfg.dynamic_novel_quantile,
            dynamic_min_branch_docs=self.cfg.dynamic_min_branch_docs,
            dynamic_target_branch_size=self.cfg.dynamic_target_branch_size,
            seed=self.cfg.seed,
        )

        self.lora_encoder: TopKLoRAEncoder | None = None
        self.text_model: ContentAddressedTextTreeModule | MultiViewTreeHead | None = None

    def build_hnsw_companion(
        self,
        m: int = 32,
        ef_construction: int = 128,
        ef_search: int = 128,
        use_faiss: bool = True,
    ) -> HNSWMultiViewIndex:
        return HNSWMultiViewIndex.from_engine(
            self,
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            use_faiss=use_faiss,
        )

    def set_tree_device(self, device: str | torch.device) -> "HTMemEngine":
        self.tree_device = torch.device(device) if isinstance(device, str) else device
        if self.text_model is not None:
            self.text_model.to(self.tree_device)
        return self

    def fit_index(
        self,
        doc_embs: np.ndarray,
        doc_sparse_csr: sparse.csr_matrix | None = None,
    ) -> "HTMemEngine":
        self.index.build(doc_embs)
        self.mode = "cold"
        if doc_sparse_csr is not None:
            self.attach_sparse_keys(doc_sparse_csr)
        return self

    def attach_sparse_keys(
        self,
        doc_sparse_csr: sparse.csr_matrix,
        scalpel_mode: str | None = None,
        local_idf_gamma: float | None = None,
        branch_proto_mode: str | None = None,
        branch_topk: int | None = None,
        leaf_topk: int | None = None,
    ) -> "HTMemEngine":
        self.index.attach_sparse_keys(
            doc_sparse_csr,
            scalpel_mode=self.cfg.sparse_scalpel_mode if scalpel_mode is None else scalpel_mode,
            local_idf_gamma=self.cfg.sparse_local_idf_gamma if local_idf_gamma is None else local_idf_gamma,
            branch_proto_mode=self.cfg.sparse_branch_proto_mode if branch_proto_mode is None else branch_proto_mode,
            branch_topk=self.cfg.sparse_branch_topk if branch_topk is None else branch_topk,
            leaf_topk=self.cfg.sparse_leaf_topk if leaf_topk is None else leaf_topk,
            build_leaf_protos=self.cfg.use_sparse_leaf_rescue,
        )
        if self.mode == "cold":
            self.mode = "dual_cold"
        return self

    def fit_zero_label(self, span_mean_embs: np.ndarray, focal_beta: float = 0.25) -> "HTMemEngine":
        if self.index.doc_keys_np is None:
            raise RuntimeError("fit_zero_label requires a built index")
        if focal_beta > 0.0:
            self.index.apply_focal_span_keys(span_mean_embs, beta=focal_beta)
        self.mode = "zero_label"
        return self

    def _sync_text_model_buffers(self):
        if self.text_model is not None and self.index.branch_leaf_centroids_np is not None:
            self.text_model.sync_index_buffers(
                self.index.root_protos_np,
                self.index.root_proto_mask_np,
                self.index.branch_summary_np,
                self.index.branch_leaf_centroids_np,
                self.index.branch_leaf_valid_np,
            )

    def add_document(
        self,
        doc_emb: np.ndarray,
        doc_sparse: sparse.csr_matrix | None = None,
    ) -> int:
        doc_id = self.index.add_document(doc_emb, doc_sparse=doc_sparse)
        self._sync_text_model_buffers()
        return doc_id

    def add_documents(
        self,
        doc_embs: np.ndarray,
        doc_sparse_csr: sparse.csr_matrix | None = None,
        flush_remaining: bool = False,
    ) -> dict:
        info = self.index.add_documents(doc_embs, doc_sparse_csr=doc_sparse_csr, flush_remaining=flush_remaining)
        self._sync_text_model_buffers()
        return info

    def parameter_count(self) -> int:
        total = 0
        if self.lora_encoder is not None:
            total += self.lora_encoder.count_trainable_params()
        if self.text_model is not None:
            total += sum(p.numel() for p in self.text_model.parameters() if p.requires_grad)
        return total

    def parameter_breakdown(self) -> dict[str, int]:
        lora_p = self.lora_encoder.count_trainable_params() if self.lora_encoder is not None else 0
        gate_p = 0
        tree_p = 0
        if self.text_model is not None:
            gate_ids: set[int] = set()
            if self.text_model.modality_gate is not None:
                for p in self.text_model.modality_gate.parameters():
                    if p.requires_grad:
                        gate_p += p.numel()
                        gate_ids.add(id(p))
            for p in self.text_model.parameters():
                if p.requires_grad and id(p) not in gate_ids:
                    tree_p += p.numel()
        return {"lora": lora_p, "tree": tree_p, "gate": gate_p, "total": lora_p + tree_p + gate_p}

    def calibrate_cold_dual(
        self,
        val_dense_q: np.ndarray,
        val_sparse_q: sparse.csr_matrix,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int = 8,
        beam_leaves: int = 28,
    ) -> dict[str, float]:
        if not self.index.has_sparse:
            raise RuntimeError("calibrate_cold_dual requires attached sparse keys")
        best_ndcg = -1.0
        best_ar = self.cfg.cold_alpha_route
        best_as = self.cfg.cold_alpha_score
        ar_grid = (0.0, 0.20, 0.35, 0.50) if (self.cfg.use_sparse_branch_rescue or self.cfg.use_sparse_leaf_rescue) else (0.0,)
        as_grid = (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80)
        for ar in ar_grid:
            for a_s in as_grid:
                ids, _, _ = self.index.search_packed_cold_dual(
                    val_dense_q,
                    val_sparse_q,
                    alpha_route=ar,
                    alpha_score=a_s,
                    use_branch_rescue=self.cfg.use_sparse_branch_rescue,
                    use_leaf_rescue=self.cfg.use_sparse_leaf_rescue,
                    beams=(beam_branches, beam_leaves),
                    top_k=50,
                )
                rk = {val_qids[i]: [doc_ids[int(di)] for di in ids[i] if int(di) >= 0] for i in range(len(val_qids))}
                ndcg = evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"]
                if ndcg > best_ndcg:
                    best_ndcg = ndcg
                    best_ar = float(ar)
                    best_as = float(a_s)
        self.cfg.cold_alpha_route = best_ar
        self.cfg.cold_alpha_score = best_as
        return {"alpha_route": best_ar, "alpha_score": best_as, "val_ndcg10": float(best_ndcg)}

    def _compute_branch_leaf_targets(
        self,
        pos_list: list[int],
        n_branches: int,
        max_l: int,
        count_gamma: float = 1.5,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        b_counts = np.zeros(n_branches, dtype=np.float32)
        l_counts: dict[int, np.ndarray] = {}
        for di in pos_list:
            entries = self.index.doc_to_leaves.get(int(di), [])
            if not entries:
                continue
            w = 1.0 / float(len(entries))
            for b_id, loc_l, _ in entries:
                b_counts[b_id] += w
                if b_id not in l_counts:
                    l_counts[b_id] = np.zeros(max_l, dtype=np.float32)
                l_counts[b_id][loc_l] += w
        if b_counts.sum() > 1e-8:
            bw = np.power(b_counts, count_gamma)
            bw = bw / max(1e-8, float(bw.sum()))
        else:
            bw = np.ones(n_branches, dtype=np.float32) / max(1, n_branches)
        lw_map: dict[int, np.ndarray] = {}
        for b_id, vec in l_counts.items():
            if vec.sum() > 1e-8:
                pw = np.power(vec, count_gamma)
                lw_map[b_id] = (pw / max(1e-8, float(pw.sum()))).astype(np.float32)
        return bw.astype(np.float32), lw_map

    def _sample_intra_leaf_negs(
        self,
        pos_set: set[int],
        gold_global_leaves: list[int],
        n_negs: int,
        rng: np.random.Generator,
    ) -> list[int]:
        if n_negs <= 0 or not gold_global_leaves:
            return []
        pool = []
        for g_id in gold_global_leaves[:2]:
            for di in self.index.leaf_doc_lists[g_id]:
                di_int = int(di)
                if di_int not in pos_set:
                    pool.append(di_int)
        if not pool:
            return []
        pool = list(dict.fromkeys(pool))
        if len(pool) <= n_negs:
            return pool
        pick = rng.choice(len(pool), size=n_negs, replace=False)
        return [pool[int(i)] for i in pick]

    def _sample_intra_leaf_negs_for_pos(
        self,
        pos_list: list[int],
        pos_set: set[int],
        n_negs: int,
        rng: np.random.Generator,
        max_leaves: int = 4,
    ) -> list[int]:
        if n_negs <= 0 or not pos_list:
            return []
        g_leaves = list(
            dict.fromkeys(
                g for d in pos_list for _, _, g in self.index.doc_to_leaves.get(int(d), [])
            )
        )
        if not g_leaves:
            return []
        pool = []
        for g_id in g_leaves[:max_leaves]:
            for di in self.index.leaf_doc_lists[int(g_id)]:
                di_int = int(di)
                if di_int not in pos_set:
                    pool.append(di_int)
        if not pool:
            return []
        pool = list(dict.fromkeys(pool))
        if len(pool) <= n_negs:
            return pool
        pick = rng.choice(len(pool), size=n_negs, replace=False)
        return [pool[int(i)] for i in pick]

    def _poly_negatives(
        self,
        query_index: int,
        positives: set[int],
        siblings: list[int],
        background: list[int],
        hard_pool: list[int],
    ) -> list[int]:
        return list(dict.fromkeys(siblings + background))

    def _fit_text_polytree(
        self,
        train_q_texts: list[str],
        train_pos_lists: list[list[int]],
        h_pre_tr: torch.Tensor,
        ids_tr: torch.Tensor,
        mask_tr: torch.Tensor,
        cls_tr_frozen: torch.Tensor,
        h_pre_val: torch.Tensor | None,
        ids_val: torch.Tensor | None,
        mask_val: torch.Tensor | None,
        val_qids: list[str] | None,
        doc_ids: list[str] | None,
        val_qrels: dict[str, dict[str, int]] | None,
        train_q_sparse: sparse.csr_matrix | None,
        val_q_sparse: sparse.csr_matrix | None,
        use_dual: bool,
        frozen_val_ndcg: float | None,
        beam_branches: int,
        beam_leaves: int,
        epochs: int,
        batch_size: int,
        lr_lora: float,
        lr_tree: float,
        weight_decay: float,
        anchor_weight: float,
        specialization_weight: float,
        rng: np.random.Generator,
    ) -> "HTMemEngine":
        self.tree_device = self.device
        self.text_model = MultiViewTreeHead(
            dim=self.index.dim,
            root_protos=self.index.root_protos_np,
            root_proto_mask=self.index.root_proto_mask_np,
            branch_summary=self.index.branch_summary_np,
            leaf_centroids=self.index.branch_leaf_centroids_np,
            leaf_valid_mask=self.index.branch_leaf_valid_np,
            n_views=self.cfg.n_poly_views,
            attn_dim=self.cfg.poly_attn_dim,
            n_heads=self.cfg.poly_attn_heads,
            dropout=self.cfg.lora_dropout,
            out_max_norm=self.cfg.poly_out_max_norm,
            delta_max_norm=self.cfg.poly_delta_max_norm,
            use_route_cls_blend=self.cfg.poly_use_route_cls_blend,
            use_modality_gate=use_dual,
            use_adaptive_gate=self.cfg.use_adaptive_modality_gate,
            gate_hidden=self.cfg.gate_hidden,
            gate_dropout=self.cfg.gate_dropout,
        ).to(self.device)

        hard_negs_dn = _mine_frozen_hard_negatives(
            cls_tr_frozen.numpy(), self.index.doc_keys_np, train_pos_lists, top_k=64
        )
        hard_negs_sp: list[list[int]] | None = None
        tr_q_sp: sparse.csr_matrix | None = None
        tr_sp_stats_t: torch.Tensor | None = None
        tr_sp_branch_t: torch.Tensor | None = None
        tr_sp_leaf_np: np.ndarray | None = None

        if use_dual:
            tr_q_sp = train_q_sparse.tocsr().astype(np.float32, copy=False)
            hard_negs_sp = _mine_sparse_hard_negatives(tr_q_sp, self.index.doc_sparse_csr, train_pos_lists, top_k=48)
            tr_sp_stats_t = torch.from_numpy(compute_sparse_query_stats(tr_q_sp))
            tr_sp_branch_t = torch.from_numpy(
                (tr_q_sp @ self.index.branch_sparse_protos_csr.T.tocsr()).toarray().astype(np.float32)
            )
            if (
                self.cfg.use_sparse_leaf_rescue
                and self.index.leaf_sparse_protos_csr is not None
                and len(train_q_texts) * self.index.n_leaves_total <= 20_000_000
            ):
                tr_sp_leaf_np = (tr_q_sp @ self.index.leaf_sparse_protos_csr.T.tocsr()).toarray().astype(np.float32)

        n_tr = len(train_q_texts)
        n_d = self.index.n_docs
        nb = self.index.n_branches_actual
        max_l = self.index.max_leaves_per_branch
        pos_sets = [set(p) for p in train_pos_lists]

        need_route_targets = bool(use_dual or not self.cfg.poly_pure_nce)
        b_targets_np: np.ndarray | None = None
        b_targets_t: torch.Tensor | None = None
        l_targets_all: list[dict[int, np.ndarray]] = []
        if need_route_targets:
            b_targets_np = np.zeros((n_tr, nb), dtype=np.float32)
            for qi in range(n_tr):
                bw, lw_map = self._compute_branch_leaf_targets(train_pos_lists[qi], nb, max_l)
                b_targets_np[qi] = bw
                l_targets_all.append(lw_map)
            b_targets_t = torch.from_numpy(b_targets_np).to(self.device)

        k_t = torch.from_numpy(self.index.doc_keys_np).to(self.device)

        gate_param_ids: set[int] = set()
        gate_params = []
        if use_dual and self.text_model.modality_gate is not None:
            for p in self.text_model.modality_gate.parameters():
                if p.requires_grad:
                    gate_params.append(p)
                    gate_param_ids.add(id(p))
            for extra_p in (self.text_model.log_temp_route, self.text_model.log_temp_joint):
                if extra_p is not None and extra_p.requires_grad:
                    gate_params.append(extra_p)
                    gate_param_ids.add(id(extra_p))
        head_params = [p for p in self.text_model.parameters() if p.requires_grad and id(p) not in gate_param_ids]

        param_groups = [
            {"params": self.lora_encoder.trainable_parameters(), "lr": lr_lora},
            {"params": head_params, "lr": lr_tree},
        ]
        if gate_params:
            param_groups.append({"params": gate_params, "lr": lr_tree * 1.5})

        opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        best_val = None
        checkpoint = None
        if h_pre_val is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
            best_val = self._eval_text_val(
                h_pre_val,
                ids_val,
                mask_val,
                val_qids,
                doc_ids,
                val_qrels,
                beam_branches,
                beam_leaves,
                val_q_sparse=val_q_sparse if use_dual else None,
            )
            checkpoint = self.lora_encoder.lora_state_dict(), copy.deepcopy(self.text_model.state_dict())

        n_hard_cfg = max(self.cfg.n_hard_neg, 10)
        for ep in range(epochs):
            self.lora_encoder.set_lora_train_mode(True)
            self.text_model.train()
            freeze_delta = bool(use_dual and ep < self.cfg.gate_warmup_epochs)
            perm = rng.permutation(n_tr)

            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                h_pre_b = h_pre_tr[b_idx].to(self.device)
                ids_b = ids_tr[b_idx].to(self.device) if self.lora_encoder.needs_input_ids else None
                mask_b = mask_tr[b_idx].to(self.device)
                cls_f_b = cls_tr_frozen[b_idx].to(self.device)

                opt.zero_grad(set_to_none=True)
                h_tok, cls_norm = self.lora_encoder.forward_from_prefix(h_pre_b, mask_b, input_ids=ids_b)
                cmask = build_content_mask(mask_b, prefix_tokens=self.lora_encoder.prefix_tokens)
                y_q = self.text_model.encode_views(cls_norm, h_tok, cmask)
                temp = torch.exp(self.text_model.log_temp).clamp(4.0, 48.0)
                loss_anchor = (1.0 - (cls_norm * cls_f_b).sum(dim=-1)).mean()

                a_route = None
                a_score = None
                temp_r = None
                temp_j = None
                loss_root_dn = torch.zeros((), device=self.device)
                loss_root_gate = torch.zeros((), device=self.device)
                loss_gate_reg = torch.zeros((), device=self.device)

                if need_route_targets:
                    bt = b_targets_t[b_idx]
                    r_logits_dn = self.text_model.compute_root_logits(cls_norm, y_q)
                    if not self.cfg.poly_pure_nce:
                        loss_root_dn = -(bt * F.log_softmax(r_logits_dn * 12.0, dim=-1)).sum(dim=-1).mean()
                    if use_dual:
                        sp_b_b = tr_sp_branch_t[b_idx].to(self.device)
                        sp_st_b = tr_sp_stats_t[b_idx].to(self.device)
                        a_route, a_score, gate_delta = self.text_model.compute_modality_alphas(
                            cls_norm, sp_st_b, r_logits_dn, sp_b_b, freeze_delta=freeze_delta
                        )
                        temp_r = torch.exp(self.text_model.log_temp_route).clamp(1.0, 12.0)
                        temp_j = torch.exp(self.text_model.log_temp_joint).clamp(1.0, 12.0)
                        if self.cfg.use_sparse_branch_rescue:
                            r_dn_for_gate = r_logits_dn.detach() if self.cfg.poly_pure_nce else r_logits_dn
                            r_joint = (1.0 - a_route.unsqueeze(1)) * zscore_t(r_dn_for_gate, dim=-1) + a_route.unsqueeze(
                                1
                            ) * zscore_t(sp_b_b, dim=-1)
                            loss_root_gate = -(bt * F.log_softmax(r_joint * temp_r, dim=-1)).sum(dim=-1).mean()
                        loss_gate_reg = (
                            0.05 * (gate_delta.mean(dim=0) ** 2).sum()
                            + 0.01 * (gate_delta ** 2).mean()
                            + 0.05 * F.relu(self.text_model.modality_gate.base_logits.abs() - 2.2).pow(2).mean()
                        )

                loss_nce = torch.zeros((), device=self.device)
                loss_leaf = torch.zeros((), device=self.device)
                valid_count = 0
                valid_leaf_count = 0

                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    pos_list = train_pos_lists[qi_raw]
                    if not pos_list:
                        continue
                    pos_set = pos_sets[qi_raw]
                    if len(pos_list) > 8:
                        pick_p = rng.choice(len(pos_list), size=8, replace=False)
                        pos_sub = [pos_list[int(i)] for i in pick_p]
                    else:
                        pos_sub = list(pos_list)

                    intra_negs = self._sample_intra_leaf_negs_for_pos(
                        pos_sub, pos_set, self.cfg.poly_intra_leaf_negs, rng, max_leaves=4
                    )

                    h_pool_dn = hard_negs_dn[qi_raw]
                    if use_dual and hard_negs_sp is not None:
                        n_h_dn = max(1, n_hard_cfg // 2)
                        n_h_sp = max(1, n_hard_cfg - n_h_dn)
                        h_dn = (
                            [h_pool_dn[int(x)] for x in rng.choice(len(h_pool_dn), size=n_h_dn, replace=False)]
                            if len(h_pool_dn) > n_h_dn
                            else list(h_pool_dn)
                        )
                        h_pool_sp = hard_negs_sp[qi_raw]
                        h_sp = (
                            [h_pool_sp[int(x)] for x in rng.choice(len(h_pool_sp), size=n_h_sp, replace=False)]
                            if len(h_pool_sp) > n_h_sp
                            else list(h_pool_sp)
                        )
                        h_negs = h_dn + h_sp
                    else:
                        h_negs = (
                            [h_pool_dn[int(x)] for x in rng.choice(len(h_pool_dn), size=n_hard_cfg, replace=False)]
                            if len(h_pool_dn) > n_hard_cfg
                            else list(h_pool_dn)
                        )

                    n_rand_eff = max(16, self.cfg.n_rand_neg - len(intra_negs))
                    if n_d <= len(pos_set) + n_rand_eff:
                        r_negs = [di for di in range(n_d) if di not in pos_set]
                    else:
                        r_negs = [
                            int(x) for x in rng.integers(0, n_d, size=n_rand_eff) if int(x) not in pos_set
                        ]
                    neg_ids = self._poly_negatives(qi_raw, pos_set, intra_negs, h_negs + r_negs, h_pool_dn)
                    if not neg_ids:
                        continue

                    q_cols = np.empty(0, dtype=np.int32)
                    q_buf = None
                    if use_dual:
                        sq, eq = int(tr_q_sp.indptr[qi_raw]), int(tr_q_sp.indptr[qi_raw + 1])
                        q_cols = tr_q_sp.indices[sq:eq]
                        q_vals = tr_q_sp.data[sq:eq]
                        q_buf = self.index._fill_q_buf(q_cols, q_vals)

                    try:
                        pos_dn_raw = self.text_model.score_single_cands(y_q[bi], k_t[pos_sub])
                        neg_dn_raw = self.text_model.score_single_cands(y_q[bi], k_t[neg_ids])
                        nce_dn = _compute_nce_loss(pos_dn_raw * temp, neg_dn_raw * temp, self.cfg.pos_loss_mode)
                        if use_dual and len(q_cols) > 0:
                            all_cands = pos_sub + neg_ids
                            sp_sc_np = self.index.score_sparse_doc_ids_from_buf(all_cands, q_buf)
                            sp_all = torch.from_numpy(sp_sc_np).to(self.device)
                            dn_all = torch.cat([pos_dn_raw, neg_dn_raw], dim=0)
                            joint_all = (
                                (1.0 - a_score[bi]) * zscore_t(dn_all, dim=0)
                                + a_score[bi] * zscore_t(sp_all, dim=0)
                            ) * temp_j
                            n_p_d = len(pos_sub)
                            nce_joint = _compute_nce_loss(
                                joint_all[:n_p_d], joint_all[n_p_d:], self.cfg.pos_loss_mode
                            )
                            loss_nce = loss_nce + (0.40 * nce_dn + 0.60 * nce_joint)
                        else:
                            loss_nce = loss_nce + nce_dn
                        valid_count += 1

                        if not self.cfg.poly_pure_nce:
                            b_map = l_targets_all[qi_raw]
                            if b_map:
                                top_b_list = sorted(b_map.keys(), key=lambda x: -b_targets_np[qi_raw, x])[:4]
                                tot_bw = sum(float(b_targets_np[qi_raw, bb]) for bb in top_b_list)
                                q_ll = torch.zeros((), device=self.device)
                                for bid in top_b_list:
                                    qw = float(b_targets_np[qi_raw, bid]) / max(1e-8, tot_bw)
                                    ll_dn = self.text_model.compute_leaf_logits_branch(bid, y_q[bi], cls_norm[bi])
                                    lt = torch.from_numpy(b_map[bid]).to(self.device)
                                    loss_l_dn = -(lt * F.log_softmax(ll_dn * 12.0, dim=-1)).sum()
                                    if (
                                        use_dual
                                        and self.cfg.use_sparse_leaf_rescue
                                        and self.index.leaf_sparse_protos_csr is not None
                                        and len(q_cols) > 0
                                    ):
                                        valid_l_np = self.index.branch_leaf_valid_np[bid]
                                        n_vl = int(valid_l_np.sum())
                                        if n_vl >= 2:
                                            if tr_sp_leaf_np is not None:
                                                g_ids = self.index.branch_leaf_global_np[bid, valid_l_np]
                                                sp_ll_np = tr_sp_leaf_np[qi_raw, g_ids]
                                            else:
                                                sp_ll_np = self.index.score_sparse_branch_leaves_from_buf(
                                                    np.asarray([bid], dtype=np.int32), q_buf
                                                )[0, :n_vl]
                                            valid_l_t = self.text_model.leaf_valid_mask[bid]
                                            sp_ll_v = torch.from_numpy(sp_ll_np).to(self.device)
                                            ll_joint_v = (1.0 - a_route[bi]) * zscore_t(
                                                ll_dn[valid_l_t], dim=0
                                            ) + a_route[bi] * zscore_t(sp_ll_v, dim=0)
                                            loss_l_joint = -(
                                                lt[valid_l_t] * F.log_softmax(ll_joint_v * temp_r, dim=-1)
                                            ).sum()
                                            q_ll = q_ll + qw * (0.35 * loss_l_dn + 0.65 * loss_l_joint)
                                        else:
                                            q_ll = q_ll + qw * loss_l_dn
                                    else:
                                        q_ll = q_ll + qw * loss_l_dn
                                loss_leaf = loss_leaf + q_ll
                                valid_leaf_count += 1
                    finally:
                        if use_dual:
                            self.index._clear_q_buf(q_cols)

                if valid_count == 0:
                    continue

                loss = (loss_nce / valid_count) + anchor_weight * loss_anchor + loss_gate_reg
                if specialization_weight:
                    loss = loss + specialization_weight * self.text_model.specialization_loss(cls_norm, h_tok, cmask)
                if use_dual and self.cfg.use_sparse_branch_rescue:
                    loss = loss + 0.25 * loss_root_gate
                if not self.cfg.poly_pure_nce:
                    loss = loss + 0.20 * loss_root_dn
                    if valid_leaf_count > 0:
                        loss = loss + 0.20 * (loss_leaf / valid_leaf_count)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.lora_encoder.trainable_parameters())
                    + [p for p in self.text_model.parameters() if p.requires_grad],
                    1.5,
                )
                opt.step()
            sched.step()

            if h_pre_val is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
                v_ndcg = self._eval_text_val(
                    h_pre_val,
                    ids_val,
                    mask_val,
                    val_qids,
                    doc_ids,
                    val_qrels,
                    beam_branches,
                    beam_leaves,
                    val_q_sparse=val_q_sparse if use_dual else None,
                )
                if best_val is not None and v_ndcg > best_val:
                    best_val = v_ndcg
                    checkpoint = self.lora_encoder.lora_state_dict(), copy.deepcopy(self.text_model.state_dict())

        if checkpoint is not None:
            self.lora_encoder.load_lora_state_dict(checkpoint[0])
            self.text_model.load_state_dict(checkpoint[1])
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        self.mode = "dual_text_e2e" if use_dual else "text_e2e"
        self.fit_info = {
            "skipped_saturated": False,
            "frozen_val_ndcg": frozen_val_ndcg,
            "best_val_ndcg": best_val,
            "use_dual": use_dual,
            "head_type": "polytree",
        }
        cleanup_torch_cache()
        return self

    def fit_text_e2e(
        self,
        train_q_texts: list[str],
        train_pos_lists: list[list[int]],
        val_q_texts: list[str] | None = None,
        val_pos_lists: list[list[int]] | None = None,
        val_qids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        val_qrels: dict[str, dict[str, int]] | None = None,
        train_q_sparse: sparse.csr_matrix | None = None,
        val_q_sparse: sparse.csr_matrix | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        epochs: int = 12,
        batch_size: int = 24,
        lr_lora: float = 3e-4,
        lr_tree: float = 2e-3,
        weight_decay: float = 1.5e-2,
        anchor_weight: float = 0.20,
        saturation_val_threshold: float | None = None,
        specialization_weight: float = 0.0,
    ) -> "HTMemEngine":
        if self.index.doc_keys_np is None or self.index.depth != 2:
            raise RuntimeError("fit_text_e2e requires a built depth=2 index")
        if self.cfg.head_type not in ("polytree", "cross_attn"):
            raise ValueError(f"Unknown head_type: {self.cfg.head_type}")
        if not math.isfinite(specialization_weight) or specialization_weight < 0:
            raise ValueError("specialization_weight must be finite and nonnegative")
        if specialization_weight and (self.cfg.head_type != "polytree" or self.cfg.n_poly_views < 2):
            raise ValueError("View specialization requires a multi-view PolyTree head")
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        use_dual = bool(self.index.has_sparse and train_q_sparse is not None)
        sat_thresh = (
            self.cfg.saturation_val_threshold
            if saturation_val_threshold is None
            else float(saturation_val_threshold)
        )

        self.lora_encoder = TopKLoRAEncoder(
            model_name=self.cfg.backbone_name,
            query_prefix=self.cfg.query_prefix,
            top_k_layers=self.cfg.top_k_layers,
            rank=self.cfg.lora_rank,
            alpha=self.cfg.lora_alpha,
            dropout=self.cfg.lora_dropout,
            include_ffn=self.cfg.include_ffn_lora,
            backbone_dtype=self.cfg.backbone_dtype,
            text_only=self.cfg.text_only,
            device=self.device,
        )

        h_pre_tr, ids_tr, mask_tr, cls_tr_frozen = self.lora_encoder.precompute_prefix_states(
            train_q_texts, max_len=self.cfg.max_query_len, batch_size=32, return_input_ids=True
        )

        h_pre_val = None
        ids_val = None
        mask_val = None
        cls_val_frozen = None
        if val_q_texts is not None:
            h_pre_val, ids_val, mask_val, cls_val_frozen = self.lora_encoder.precompute_prefix_states(
                val_q_texts, max_len=self.cfg.max_query_len, batch_size=32, return_input_ids=True
            )

        frozen_val_ndcg = None
        if (
            cls_val_frozen is not None
            and val_qids is not None
            and doc_ids is not None
            and val_qrels is not None
            and sat_thresh < 1.0
        ):
            if use_dual and val_q_sparse is not None:
                v_ids, _, _ = self.index.search_packed_cold_dual(
                    cls_val_frozen.numpy(),
                    val_q_sparse,
                    alpha_route=self.cfg.cold_alpha_route,
                    alpha_score=self.cfg.cold_alpha_score,
                    use_branch_rescue=self.cfg.use_sparse_branch_rescue,
                    use_leaf_rescue=self.cfg.use_sparse_leaf_rescue,
                    beams=(beam_branches, beam_leaves),
                    top_k=50,
                )
            else:
                v_ids, _, _ = self.index.search_packed_cold(
                    cls_val_frozen.numpy(),
                    beams=(beam_branches, beam_leaves),
                    top_k=50,
                    device=torch.device("cpu"),
                )
            rk_f = {val_qids[i]: [doc_ids[int(di)] for di in v_ids[i] if int(di) >= 0] for i in range(len(val_qids))}
            frozen_val_ndcg = float(evaluate_full_metrics(rk_f, val_qrels, ks=(10,))["nDCG@10"])
            if frozen_val_ndcg >= sat_thresh:
                self.lora_encoder.freeze_all_lora()
                self.text_model = None
                self.mode = "cold_saturated"
                self.fit_info = {
                    "skipped_saturated": True,
                    "frozen_val_ndcg": frozen_val_ndcg,
                    "saturation_val_threshold": sat_thresh,
                }
                cleanup_torch_cache()
                return self

        if self.cfg.head_type == "polytree":
            return self._fit_text_polytree(
                train_q_texts=train_q_texts,
                train_pos_lists=train_pos_lists,
                h_pre_tr=h_pre_tr,
                ids_tr=ids_tr,
                mask_tr=mask_tr,
                cls_tr_frozen=cls_tr_frozen,
                h_pre_val=h_pre_val,
                ids_val=ids_val,
                mask_val=mask_val,
                val_qids=val_qids,
                doc_ids=doc_ids,
                val_qrels=val_qrels,
                train_q_sparse=train_q_sparse,
                val_q_sparse=val_q_sparse,
                use_dual=use_dual,
                frozen_val_ndcg=frozen_val_ndcg,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                epochs=epochs,
                batch_size=batch_size,
                lr_lora=lr_lora,
                lr_tree=lr_tree,
                weight_decay=weight_decay,
                anchor_weight=anchor_weight,
                specialization_weight=specialization_weight,
                rng=rng,
            )

        self.tree_device = self.device
        self.text_model = ContentAddressedTextTreeModule(
            dim=self.index.dim,
            root_protos=self.index.root_protos_np,
            root_proto_mask=self.index.root_proto_mask_np,
            branch_summary=self.index.branch_summary_np,
            leaf_centroids=self.index.branch_leaf_centroids_np,
            leaf_valid_mask=self.index.branch_leaf_valid_np,
            root_hidden=self.cfg.root_hidden,
            attn_dim=self.cfg.attn_dim,
            attn_heads=self.cfg.attn_heads,
            tok_proj_rank=self.cfg.tok_proj_rank,
            use_token_attn=self.cfg.use_token_attn,
            use_leaf_token_routing=self.cfg.use_leaf_token_routing,
            use_leaf_token_attn=self.cfg.use_leaf_token_attn,
            use_dynamic_proto=self.cfg.use_dynamic_proto,
            zero_gate_init=self.cfg.zero_gate_init,
            dropout=self.cfg.lora_dropout,
            use_modality_gate=use_dual,
            use_adaptive_gate=self.cfg.use_adaptive_modality_gate,
            gate_hidden=self.cfg.gate_hidden,
            gate_dropout=self.cfg.gate_dropout,
        ).to(self.device)

        hard_negs_dn = _mine_frozen_hard_negatives(
            cls_tr_frozen.numpy(), self.index.doc_keys_np, train_pos_lists, top_k=64
        )
        hard_negs_sp: list[list[int]] | None = None
        tr_q_sp: sparse.csr_matrix | None = None
        tr_sp_stats_t: torch.Tensor | None = None
        tr_sp_branch_t: torch.Tensor | None = None
        tr_sp_leaf_np: np.ndarray | None = None

        if use_dual:
            tr_q_sp = train_q_sparse.tocsr().astype(np.float32, copy=False)
            hard_negs_sp = _mine_sparse_hard_negatives(tr_q_sp, self.index.doc_sparse_csr, train_pos_lists, top_k=48)
            tr_sp_stats_t = torch.from_numpy(compute_sparse_query_stats(tr_q_sp))
            tr_sp_branch_t = torch.from_numpy(
                (tr_q_sp @ self.index.branch_sparse_protos_csr.T.tocsr()).toarray().astype(np.float32)
            )
            if (
                self.cfg.use_sparse_leaf_rescue
                and self.index.leaf_sparse_protos_csr is not None
                and len(train_q_texts) * self.index.n_leaves_total <= 20_000_000
            ):
                tr_sp_leaf_np = (tr_q_sp @ self.index.leaf_sparse_protos_csr.T.tocsr()).toarray().astype(np.float32)

        nb = self.index.n_branches_actual
        max_l = self.index.max_leaves_per_branch
        n_tr = len(train_q_texts)
        b_targets_np = np.zeros((n_tr, nb), dtype=np.float32)
        l_targets_all: list[dict[int, np.ndarray]] = []
        pos_sets = [set(p) for p in train_pos_lists]
        for qi in range(n_tr):
            bw, lw_map = self._compute_branch_leaf_targets(train_pos_lists[qi], nb, max_l)
            b_targets_np[qi] = bw
            l_targets_all.append(lw_map)

        k_t = torch.from_numpy(self.index.doc_keys_np).to(self.device)
        leaf_cents_flat_t = torch.from_numpy(self.index.leaf_centroids_flat_np).to(self.device)
        b_targets_t = torch.from_numpy(b_targets_np).to(self.device)

        gate_param_ids: set[int] = set()
        gate_params = []
        if use_dual and self.text_model.modality_gate is not None:
            for p in self.text_model.modality_gate.parameters():
                if p.requires_grad:
                    gate_params.append(p)
                    gate_param_ids.add(id(p))
            for extra_p in (self.text_model.log_temp_route, self.text_model.log_temp_joint):
                if extra_p is not None and extra_p.requires_grad:
                    gate_params.append(extra_p)
                    gate_param_ids.add(id(extra_p))
        tree_params = [p for p in self.text_model.parameters() if p.requires_grad and id(p) not in gate_param_ids]

        param_groups = [
            {"params": self.lora_encoder.trainable_parameters(), "lr": lr_lora},
            {"params": tree_params, "lr": lr_tree},
        ]
        if gate_params:
            param_groups.append({"params": gate_params, "lr": lr_tree * 1.5})

        opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        best_val = None
        checkpoint = None
        if h_pre_val is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
            best_val = self._eval_text_val(
                h_pre_val,
                ids_val,
                mask_val,
                val_qids,
                doc_ids,
                val_qrels,
                beam_branches,
                beam_leaves,
                val_q_sparse=val_q_sparse if use_dual else None,
            )
            checkpoint = self.lora_encoder.lora_state_dict(), copy.deepcopy(self.text_model.state_dict())

        for ep in range(epochs):
            self.lora_encoder.set_lora_train_mode(True)
            self.text_model.train()
            freeze_delta = bool(use_dual and ep < self.cfg.gate_warmup_epochs)
            perm = rng.permutation(n_tr)

            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                h_pre_b = h_pre_tr[b_idx].to(self.device)
                ids_b = ids_tr[b_idx].to(self.device) if self.lora_encoder.needs_input_ids else None
                mask_b = mask_tr[b_idx].to(self.device)
                cls_f_b = cls_tr_frozen[b_idx].to(self.device)
                bt = b_targets_t[b_idx]

                opt.zero_grad(set_to_none=True)
                h_tok, cls_norm = self.lora_encoder.forward_from_prefix(h_pre_b, mask_b, input_ids=ids_b)
                cmask = build_content_mask(mask_b, prefix_tokens=self.lora_encoder.prefix_tokens)
                q0, qb_all, r_logits_dn, tok_cache = self.text_model.compute_branch_queries_and_root_logits(
                    cls_norm, h_tok=h_tok, content_mask=cmask
                )
                temp = torch.exp(self.text_model.log_temp).clamp(4.0, 48.0)

                loss_root_dn = -(bt * F.log_softmax(r_logits_dn * temp, dim=-1)).sum(dim=-1).mean()
                loss_anchor = (1.0 - (cls_norm * cls_f_b).sum(dim=-1)).mean() + 0.35 * (
                    1.0 - (q0 * cls_f_b).sum(dim=-1)
                ).mean()

                a_route = None
                a_score = None
                temp_r = None
                temp_j = None
                loss_gate_reg = torch.zeros((), device=self.device)
                if use_dual:
                    sp_b_b = tr_sp_branch_t[b_idx].to(self.device)
                    sp_st_b = tr_sp_stats_t[b_idx].to(self.device)
                    a_route, a_score, gate_delta = self.text_model.compute_modality_alphas(
                        q0, sp_st_b, r_logits_dn, sp_b_b, freeze_delta=freeze_delta
                    )
                    temp_r = torch.exp(self.text_model.log_temp_route).clamp(1.0, 12.0)
                    temp_j = torch.exp(self.text_model.log_temp_joint).clamp(1.0, 12.0)
                    if self.cfg.use_sparse_branch_rescue:
                        r_joint = (1.0 - a_route.unsqueeze(1)) * zscore_t(r_logits_dn, dim=-1) + a_route.unsqueeze(
                            1
                        ) * zscore_t(sp_b_b, dim=-1)
                        loss_root_joint = -(bt * F.log_softmax(r_joint * temp_r, dim=-1)).sum(dim=-1).mean()
                        loss_root = 0.55 * loss_root_dn + 0.45 * loss_root_joint
                    else:
                        loss_root = loss_root_dn
                    loss_gate_reg = (
                        0.05 * (gate_delta.mean(dim=0) ** 2).sum()
                        + 0.01 * (gate_delta ** 2).mean()
                        + 0.05 * F.relu(self.text_model.modality_gate.base_logits.abs() - 2.2).pow(2).mean()
                    )
                else:
                    loss_root = loss_root_dn

                loss_leaf = torch.zeros((), device=self.device)
                loss_nce = torch.zeros((), device=self.device)
                valid_count = 0

                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    pos_list = train_pos_lists[qi_raw]
                    if not pos_list:
                        continue
                    pos_set = pos_sets[qi_raw]
                    b_map = l_targets_all[qi_raw]
                    if not b_map:
                        continue
                    if len(pos_list) > 8:
                        pick_p = rng.choice(len(pos_list), size=8, replace=False)
                        pos_sub = [pos_list[int(i)] for i in pick_p]
                    else:
                        pos_sub = list(pos_list)

                    tok_item = tuple(x[bi] for x in tok_cache) if tok_cache is not None else None
                    top_b_list = sorted(b_map.keys(), key=lambda x: -b_targets_np[qi_raw, x])[:4]
                    tot_bw = sum(float(b_targets_np[qi_raw, bb]) for bb in top_b_list)

                    h_pool_dn = hard_negs_dn[qi_raw]
                    if use_dual and hard_negs_sp is not None:
                        n_h_dn = max(1, self.cfg.n_hard_neg // 2)
                        n_h_sp = max(1, self.cfg.n_hard_neg - n_h_dn)
                        h_dn = (
                            [h_pool_dn[int(x)] for x in rng.choice(len(h_pool_dn), size=n_h_dn, replace=False)]
                            if len(h_pool_dn) > n_h_dn
                            else list(h_pool_dn)
                        )
                        h_pool_sp = hard_negs_sp[qi_raw]
                        h_sp = (
                            [h_pool_sp[int(x)] for x in rng.choice(len(h_pool_sp), size=n_h_sp, replace=False)]
                            if len(h_pool_sp) > n_h_sp
                            else list(h_pool_sp)
                        )
                        h_negs = h_dn + h_sp
                    else:
                        h_negs = (
                            [h_pool_dn[int(x)] for x in rng.choice(len(h_pool_dn), size=self.cfg.n_hard_neg, replace=False)]
                            if len(h_pool_dn) > self.cfg.n_hard_neg
                            else list(h_pool_dn)
                        )

                    r_negs = [
                        int(x)
                        for x in rng.integers(0, self.index.n_docs, size=self.cfg.n_rand_neg)
                        if int(x) not in pos_set
                    ]
                    base_negs = list(dict.fromkeys(h_negs + r_negs))
                    if not base_negs:
                        continue

                    q_cols = np.empty(0, dtype=np.int32)
                    q_buf = None
                    if use_dual:
                        sq, eq = int(tr_q_sp.indptr[qi_raw]), int(tr_q_sp.indptr[qi_raw + 1])
                        q_cols = tr_q_sp.indices[sq:eq]
                        q_vals = tr_q_sp.data[sq:eq]
                        q_buf = self.index._fill_q_buf(q_cols, q_vals)

                    try:
                        for bid in top_b_list:
                            qw = float(b_targets_np[qi_raw, bid]) / max(1e-8, tot_bw)
                            qb = qb_all[bi : bi + 1, bid, :]
                            ll_dn = self.text_model.leaf_logits_for_branch(bid, qb, tok_cache_item=tok_item).squeeze(0)
                            lt = torch.from_numpy(b_map[bid]).to(self.device)
                            loss_leaf_dn = -(lt * F.log_softmax(ll_dn * temp, dim=-1)).sum()

                            if (
                                use_dual
                                and self.cfg.use_sparse_leaf_rescue
                                and self.index.leaf_sparse_protos_csr is not None
                                and len(q_cols) > 0
                            ):
                                valid_l_np = self.index.branch_leaf_valid_np[bid]
                                n_vl = int(valid_l_np.sum())
                                if n_vl >= 2:
                                    if tr_sp_leaf_np is not None:
                                        g_ids = self.index.branch_leaf_global_np[bid, valid_l_np]
                                        sp_ll_np = tr_sp_leaf_np[qi_raw, g_ids]
                                    else:
                                        sp_ll_np = self.index.score_sparse_branch_leaves_from_buf(
                                            np.asarray([bid], dtype=np.int32), q_buf
                                        )[0, :n_vl]
                                    valid_l_t = self.text_model.leaf_valid_mask[bid]
                                    dn_ll_v = ll_dn[valid_l_t]
                                    sp_ll_v = torch.from_numpy(sp_ll_np).to(self.device)
                                    ll_joint_v = (1.0 - a_route[bi]) * zscore_t(dn_ll_v, dim=0) + a_route[
                                        bi
                                    ] * zscore_t(sp_ll_v, dim=0)
                                    lt_v = lt[valid_l_t]
                                    loss_leaf_joint = -(lt_v * F.log_softmax(ll_joint_v * temp_r, dim=-1)).sum()
                                    loss_leaf = loss_leaf + qw * (0.35 * loss_leaf_dn + 0.65 * loss_leaf_joint)
                                else:
                                    loss_leaf = loss_leaf + qw * loss_leaf_dn
                            else:
                                loss_leaf = loss_leaf + qw * loss_leaf_dn

                            b_pos = [
                                d
                                for d in pos_sub
                                if any(bb == bid for bb, _, _ in self.index.doc_to_leaves.get(int(d), []))
                            ]
                            if not b_pos:
                                b_pos = pos_sub[:4]
                            b_gleaves = list(
                                dict.fromkeys(
                                    g
                                    for d in b_pos
                                    for bb, _, g in self.index.doc_to_leaves.get(int(d), [])
                                    if bb == bid
                                )
                            )[:2]
                            intra_negs = self._sample_intra_leaf_negs(pos_set, b_gleaves, self.cfg.n_intra_leaf_negs, rng)
                            neg_ids = list(dict.fromkeys(intra_negs + base_negs))
                            pos_k = k_t[b_pos]
                            neg_k = k_t[neg_ids]

                            if (
                                self.cfg.use_leaf_token_attn
                                and self.text_model.token_cross_attn is not None
                                and tok_item is not None
                            ):
                                if self.cfg.own_leaf_neg_scoring:
                                    pos_gids = []
                                    for d in b_pos:
                                        matched_g = [
                                            g for bb_i, _, g in self.index.doc_to_leaves.get(int(d), []) if bb_i == bid
                                        ]
                                        pos_gids.append(
                                            matched_g[0]
                                            if matched_g
                                            else int(self.index.branch_leaf_global_np[bid, int(np.argmax(b_map[bid]))])
                                        )
                                    neg_gids = []
                                    for d in neg_ids:
                                        ents = self.index.doc_to_leaves.get(int(d), [])
                                        neg_gids.append(ents[0][2] if ents else pos_gids[0])
                                    all_gids = list(dict.fromkeys(pos_gids + neg_gids))
                                    g_to_slot = {g: j for j, g in enumerate(all_gids)}
                                    g_cents = leaf_cents_flat_t[all_gids]
                                    g_bids = [int(self.index.leaf_branch_ids[g]) for g in all_gids]
                                    base_qs = qb_all[bi, g_bids, :]
                                    h_sp, kt_i, vt_i, sal_i, cm_i, _ = tok_item
                                    q_all_l = self.text_model.token_cross_attn.refine_leaf_queries(
                                        base_qs, g_cents, h_sp, kt_i, vt_i, sal_i, cm_i
                                    )
                                    p_slots = torch.tensor(
                                        [g_to_slot[g] for g in pos_gids], dtype=torch.long, device=self.device
                                    )
                                    n_slots = torch.tensor(
                                        [g_to_slot[g] for g in neg_gids], dtype=torch.long, device=self.device
                                    )
                                    pos_dn_raw = (q_all_l[p_slots] * pos_k).sum(dim=-1)
                                    neg_dn_raw = (q_all_l[n_slots] * neg_k).sum(dim=-1)
                                    pos_s = pos_dn_raw * temp
                                    neg_s = neg_dn_raw * temp
                                else:
                                    doc_leaf_ids = []
                                    for d in b_pos:
                                        matched_l = [
                                            ll_i
                                            for bb, ll_i, _ in self.index.doc_to_leaves.get(int(d), [])
                                            if bb == bid
                                        ]
                                        doc_leaf_ids.append(matched_l[0] if matched_l else int(np.argmax(b_map[bid])))
                                    uniq_ls = sorted(set(doc_leaf_ids))
                                    l_to_pos = {ll_i: idx for idx, ll_i in enumerate(uniq_ls)}
                                    g_cents = self.text_model.leaf_centroids[bid, uniq_ls]
                                    h_sp, kt_i, vt_i, sal_i, cm_i, _ = tok_item
                                    q_leaves = self.text_model.token_cross_attn.refine_leaf_queries(
                                        qb.expand(len(uniq_ls), -1), g_cents, h_sp, kt_i, vt_i, sal_i, cm_i
                                    )
                                    doc_slots = torch.tensor(
                                        [l_to_pos[ll_i] for ll_i in doc_leaf_ids], dtype=torch.long, device=self.device
                                    )
                                    pos_dn_raw = (q_leaves[doc_slots] * pos_k).sum(dim=-1)
                                    neg_s_mat = torch.mm(q_leaves, neg_k.T) * temp
                                    neg_s = torch.logsumexp(neg_s_mat, dim=0) - math.log(len(uniq_ls))
                                    pos_s = pos_dn_raw * temp
                                    neg_dn_raw = neg_s / temp
                            else:
                                pos_dn_raw = torch.mm(qb, pos_k.T).squeeze(0)
                                neg_dn_raw = torch.mm(qb, neg_k.T).squeeze(0)
                                pos_s = pos_dn_raw * temp
                                neg_s = neg_dn_raw * temp

                            nce_dn = _compute_nce_loss(pos_s, neg_s, self.cfg.pos_loss_mode)
                            if use_dual and len(q_cols) > 0:
                                all_cands = b_pos + neg_ids
                                sp_sc_np = self.index.score_sparse_doc_ids_from_buf(all_cands, q_buf)
                                sp_all = torch.from_numpy(sp_sc_np).to(self.device)
                                dn_all = torch.cat([pos_dn_raw, neg_dn_raw], dim=0)
                                joint_all = (
                                    (1.0 - a_score[bi]) * zscore_t(dn_all, dim=0)
                                    + a_score[bi] * zscore_t(sp_all, dim=0)
                                ) * temp_j
                                n_p_d = len(b_pos)
                                nce_joint = _compute_nce_loss(
                                    joint_all[:n_p_d], joint_all[n_p_d:], self.cfg.pos_loss_mode
                                )
                                loss_nce = loss_nce + qw * (0.40 * nce_dn + 0.60 * nce_joint)
                            else:
                                loss_nce = loss_nce + qw * nce_dn
                        valid_count += 1
                    finally:
                        if use_dual:
                            self.index._clear_q_buf(q_cols)

                if valid_count == 0:
                    continue

                loss = (
                    0.65 * loss_root
                    + 0.50 * (loss_leaf / valid_count)
                    + (loss_nce / valid_count)
                    + anchor_weight * loss_anchor
                    + loss_gate_reg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.lora_encoder.trainable_parameters()) + list(self.text_model.parameters()), 1.5
                )
                opt.step()
            sched.step()

            if h_pre_val is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
                v_ndcg = self._eval_text_val(
                    h_pre_val,
                    ids_val,
                    mask_val,
                    val_qids,
                    doc_ids,
                    val_qrels,
                    beam_branches,
                    beam_leaves,
                    val_q_sparse=val_q_sparse if use_dual else None,
                )
                if best_val is not None and v_ndcg > best_val:
                    best_val = v_ndcg
                    checkpoint = self.lora_encoder.lora_state_dict(), copy.deepcopy(self.text_model.state_dict())

        if checkpoint is not None:
            self.lora_encoder.load_lora_state_dict(checkpoint[0])
            self.text_model.load_state_dict(checkpoint[1])
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        self.mode = "dual_text_e2e" if use_dual else "text_e2e"
        self.fit_info = {
            "skipped_saturated": False,
            "frozen_val_ndcg": frozen_val_ndcg,
            "best_val_ndcg": best_val,
            "use_dual": use_dual,
            "head_type": "cross_attn",
        }
        cleanup_torch_cache()
        return self

    @torch.no_grad()
    def _score_polytree_encoded(
        self,
        h_tok: torch.Tensor,
        cls_norm: torch.Tensor,
        raw_mask: torch.Tensor,
        beam_branches: int,
        beam_leaves: int,
        top_k: int = 100,
        q_sparse_csr: sparse.csr_matrix | None = None,
        gate_trace: list[dict[str, float]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        tdev = self.tree_device
        if self.text_model.root_protos.device != tdev:
            self.text_model.to(tdev)
        self.text_model.eval()
        h_tok_t = h_tok.to(tdev)
        cls_t = F.normalize(cls_norm.to(tdev), p=2, dim=-1)
        mask_t = raw_mask.to(tdev)
        t_idx = self.index.get_device_tensors(tdev)
        eff_prefix = self.lora_encoder.prefix_tokens if self.lora_encoder is not None else 0
        cmask = build_content_mask(mask_t, prefix_tokens=eff_prefix)
        y_q = self.text_model.encode_views(cls_t, h_tok_t, cmask)
        r_logits_dn = self.text_model.compute_root_logits(cls_t, y_q)

        bsz = int(cls_t.shape[0])
        kb = min(beam_branches, self.index.n_branches_actual)
        max_l = self.index.max_leaves_per_branch
        b_leaf_glob = torch.from_numpy(self.index.branch_leaf_global_np.astype(np.int64)).to(tdev)
        r_bonus = float(self.cfg.poly_route_bonus)

        use_dual = bool(
            self.index.has_sparse
            and self.text_model.modality_gate is not None
            and q_sparse_csr is not None
        )
        q_sp = q_sparse_csr.tocsr() if use_dual else None
        sp_stats_t = torch.from_numpy(compute_sparse_query_stats(q_sp)).to(tdev) if use_dual else None

        staged_ids = self.index.get_staged_doc_ids()
        st_keys = torch.from_numpy(self.index.doc_keys_np[staged_ids]).to(tdev) if len(staged_ids) > 0 else None

        out_ids_list: list[np.ndarray] = []
        out_sc_list: list[np.ndarray] = []
        vis_sum = 0.0

        for bi in range(bsz):
            r_b = r_logits_dn[bi]
            q_cols = np.empty(0, dtype=np.int32)
            q_buf = None
            a_r_val = 0.0
            a_s_val = 0.0

            if use_dual:
                sq, eq = int(q_sp.indptr[bi]), int(q_sp.indptr[bi + 1])
                q_cols = q_sp.indices[sq:eq]
                q_vals = q_sp.data[sq:eq].astype(np.float32, copy=False)
                q_buf = self.index._fill_q_buf(q_cols, q_vals)

            try:
                if use_dual and len(q_cols) > 0:
                    sp_b_np = self.index.score_sparse_branches_from_buf(q_buf)
                    sp_b_t = torch.from_numpy(sp_b_np).to(tdev)
                    ar_t, as_t, _ = self.text_model.compute_modality_alphas(
                        cls_t[bi : bi + 1],
                        sp_stats_t[bi : bi + 1],
                        r_b.unsqueeze(0),
                        sp_b_t.unsqueeze(0),
                        freeze_delta=False,
                    )
                    a_r_val = float(ar_t[0].item())
                    a_s_val = float(as_t[0].item())
                    if gate_trace is not None:
                        gate_trace.append({"alpha_route": a_r_val, "alpha_score": a_s_val})
                    if self.cfg.use_sparse_branch_rescue:
                        r_comb = (1.0 - a_r_val) * zscore_t(r_b, dim=0) + a_r_val * zscore_t(sp_b_t, dim=0)
                        top_b = torch.topk(r_comb, k=kb).indices
                    else:
                        r_comb = zscore_t(r_b, dim=0)
                        top_b = torch.topk(r_b, k=kb).indices
                else:
                    if gate_trace is not None:
                        gate_trace.append({"alpha_route": 0.0, "alpha_score": 0.0})
                    r_comb = r_b
                    top_b = torch.topk(r_b, k=kb).indices

                l_logits_dn = self.text_model.compute_leaf_logits_selected(top_b, y_q[bi], cls_t[bi])
                valid_sel = self.text_model.leaf_valid_mask[top_b]

                if (
                    use_dual
                    and self.cfg.use_sparse_leaf_rescue
                    and self.index.leaf_sparse_protos_csr is not None
                    and len(q_cols) > 0
                ):
                    sp_l_np = self.index.score_sparse_branch_leaves_from_buf(top_b.detach().cpu().numpy(), q_buf)
                    sp_l_t = torch.from_numpy(sp_l_np).to(tdev)
                    l_comb_v = (1.0 - a_r_val) * zscore_t(l_logits_dn[valid_sel], dim=0) + a_r_val * zscore_t(
                        sp_l_t[valid_sel], dim=0
                    )
                    l_comb = torch.full_like(l_logits_dn, -1e9)
                    l_comb[valid_sel] = l_comb_v
                    comb_route = (r_bonus * r_comb[top_b].unsqueeze(1) + l_comb) if r_bonus > 0.0 else l_comb
                else:
                    comb_route = (
                        (r_bonus * r_b[top_b].unsqueeze(1) + l_logits_dn) if r_bonus > 0.0 else l_logits_dn
                    )
                comb_route = comb_route.masked_fill(~valid_sel, -1e9)

                n_vl = int(valid_sel.sum().item())
                kl = min(beam_leaves, n_vl) if beam_leaves > 0 else n_vl
                top_pos = torch.topk(comb_route.reshape(-1), k=kl).indices
                sel_b_pos = top_pos // max_l
                sel_loc_l = top_pos % max_l
                sel_b_ids = top_b[sel_b_pos]
                sel_g_ids = b_leaf_glob[sel_b_ids, sel_loc_l]

                lk = t_idx["leaf_keys"].index_select(0, sel_g_ids)
                ld = t_idx["leaf_doc_ids"].index_select(0, sel_g_ids)
                lm = t_idx["leaf_slot_mask"].index_select(0, sel_g_ids)
                dn_sc = self.text_model.score_single_cands(y_q[bi], lk.reshape(-1, self.text_model.dim)).view(kl, -1)
                vis_sum += float(lm.sum().item())

                if st_keys is not None:
                    st_dn = self.text_model.score_single_cands(y_q[bi], st_keys)
                    vis_sum += float(len(staged_ids))
                else:
                    st_dn = None

                if use_dual and len(q_cols) > 0:
                    sp_sc_np = self.index.score_sparse_leaves_from_buf(sel_g_ids.detach().cpu().numpy(), q_buf)
                    sp_sc_t = torch.from_numpy(sp_sc_np).to(tdev)
                    if st_dn is not None:
                        st_sp_np = self.index.score_sparse_doc_ids_from_buf(staged_ids.tolist(), q_buf)
                        st_sp = torch.from_numpy(st_sp_np).to(tdev)
                        all_dn = torch.cat([dn_sc[lm], st_dn], dim=0)
                        all_sp = torch.cat([sp_sc_t[lm], st_sp], dim=0)
                        flat_sc = (1.0 - a_s_val) * zscore_t(all_dn, dim=0) + a_s_val * zscore_t(all_sp, dim=0)
                        flat_id = torch.cat([ld[lm], torch.from_numpy(staged_ids).to(tdev)], dim=0)
                    else:
                        flat_sc = (1.0 - a_s_val) * zscore_t(dn_sc[lm], dim=0) + a_s_val * zscore_t(sp_sc_t[lm], dim=0)
                        flat_id = ld[lm]
                else:
                    if st_dn is not None:
                        flat_sc = torch.cat([dn_sc.masked_fill(~lm, -1e9).reshape(-1), st_dn], dim=0)
                        flat_id = torch.cat([ld.reshape(-1), torch.from_numpy(staged_ids).to(tdev)], dim=0)
                    else:
                        flat_sc = dn_sc.masked_fill(~lm, -1e9).reshape(-1)
                        flat_id = ld.reshape(-1)

                k_fetch = min(len(flat_sc), max(top_k * 3, 128))
                tv, tp = torch.topk(flat_sc, k=k_fetch)
                cand_ids = flat_id[tp].cpu().numpy()
                cand_vals = tv.cpu().numpy()

                seen: set[int] = set()
                u_ids = []
                u_sc = []
                for di, sv in zip(cand_ids, cand_vals):
                    di_int = int(di)
                    if di_int < 0 or di_int in seen:
                        continue
                    seen.add(di_int)
                    u_ids.append(di_int)
                    u_sc.append(float(sv))
                    if len(u_ids) >= top_k:
                        break
                out_ids_list.append(np.asarray(u_ids, dtype=np.int32))
                out_sc_list.append(np.asarray(u_sc, dtype=np.float32))
            finally:
                if use_dual:
                    self.index._clear_q_buf(q_cols)

        active_pct = 100.0 * (vis_sum / max(1, bsz)) / max(1, self.index.n_docs)
        return out_ids_list, out_sc_list, active_pct

    @torch.no_grad()
    def _score_text_encoded(
        self,
        h_tok: torch.Tensor,
        cls_norm: torch.Tensor,
        raw_mask: torch.Tensor,
        beam_branches: int,
        beam_leaves: int,
        top_k: int = 100,
        q_sparse_csr: sparse.csr_matrix | None = None,
        gate_trace: list[dict[str, float]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        if isinstance(self.text_model, MultiViewTreeHead):
            return self._score_polytree_encoded(
                h_tok=h_tok,
                cls_norm=cls_norm,
                raw_mask=raw_mask,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                top_k=top_k,
                q_sparse_csr=q_sparse_csr,
                gate_trace=gate_trace,
            )
        tdev = self.tree_device
        if self.text_model.root_protos.device != tdev:
            self.text_model.to(tdev)
        self.text_model.eval()
        h_tok_t = h_tok.to(tdev)
        cls_t = cls_norm.to(tdev)
        mask_t = raw_mask.to(tdev)
        t_idx = self.index.get_device_tensors(tdev)
        cmask = build_content_mask(mask_t, prefix_tokens=self.lora_encoder.prefix_tokens)
        q0, qb_all, r_logits_dn, tok_cache = self.text_model.compute_branch_queries_and_root_logits(
            cls_t, h_tok=h_tok_t, content_mask=cmask
        )
        bsz = cls_t.shape[0]
        kb = min(beam_branches, self.index.n_branches_actual)
        pw = max(0.0, min(0.08, float(self.text_model.path_weight.item()) * 0.12))
        b_leaf_glob = torch.from_numpy(self.index.branch_leaf_global_np.astype(np.int64)).to(tdev)

        use_dual = bool(
            self.index.has_sparse
            and self.text_model.modality_gate is not None
            and q_sparse_csr is not None
        )
        q_sp = q_sparse_csr.tocsr() if use_dual else None
        sp_stats_t = torch.from_numpy(compute_sparse_query_stats(q_sp)).to(tdev) if use_dual else None
        temp_r = (
            float(torch.exp(self.text_model.log_temp_route).clamp(1.0, 12.0).item())
            if use_dual and self.text_model.log_temp_route is not None
            else 3.5
        )

        out_ids_list: list[np.ndarray] = []
        out_sc_list: list[np.ndarray] = []
        vis_sum = 0.0

        for bi in range(bsz):
            r_b = r_logits_dn[bi]
            tok_item = tuple(x[bi] for x in tok_cache) if tok_cache is not None else None

            q_cols = np.empty(0, dtype=np.int32)
            q_buf = None
            a_r_val = 0.0
            a_s_val = 0.0

            if use_dual:
                sq, eq = int(q_sp.indptr[bi]), int(q_sp.indptr[bi + 1])
                q_cols = q_sp.indices[sq:eq]
                q_vals = q_sp.data[sq:eq].astype(np.float32, copy=False)
                q_buf = self.index._fill_q_buf(q_cols, q_vals)

            try:
                if use_dual and len(q_cols) > 0:
                    sp_b_np = self.index.score_sparse_branches_from_buf(q_buf)
                    sp_b_t = torch.from_numpy(sp_b_np).to(tdev)
                    ar_t, as_t, _ = self.text_model.compute_modality_alphas(
                        q0[bi : bi + 1],
                        sp_stats_t[bi : bi + 1],
                        r_b.unsqueeze(0),
                        sp_b_t.unsqueeze(0),
                        freeze_delta=False,
                    )
                    a_r_val = float(ar_t[0].item())
                    a_s_val = float(as_t[0].item())
                    if gate_trace is not None:
                        gate_trace.append({"alpha_route": a_r_val, "alpha_score": a_s_val})
                    if self.cfg.use_sparse_branch_rescue:
                        r_comb = (1.0 - a_r_val) * zscore_t(r_b, dim=0) + a_r_val * zscore_t(sp_b_t, dim=0)
                        r_lp = F.log_softmax(r_comb * temp_r, dim=-1)
                        top_b = torch.topk(r_comb, k=kb).indices
                    else:
                        r_comb = zscore_t(r_b, dim=0)
                        r_lp = F.log_softmax(r_b * 12.0, dim=-1)
                        top_b = torch.topk(r_b, k=kb).indices
                else:
                    if gate_trace is not None:
                        gate_trace.append({"alpha_route": 0.0, "alpha_score": 0.0})
                    r_comb = r_b
                    r_lp = F.log_softmax(r_b * 12.0, dim=-1)
                    top_b = torch.topk(r_b, k=kb).indices

                qb_sel = qb_all[bi, top_b, :]
                l_logits_dn = self.text_model.leaf_logits_selected(top_b, qb_sel, tok_cache_item=tok_item)
                valid_sel = self.text_model.leaf_valid_mask[top_b]

                if (
                    use_dual
                    and self.cfg.use_sparse_leaf_rescue
                    and self.index.leaf_sparse_protos_csr is not None
                    and len(q_cols) > 0
                ):
                    sp_l_np = self.index.score_sparse_branch_leaves_from_buf(top_b.detach().cpu().numpy(), q_buf)
                    sp_l_t = torch.from_numpy(sp_l_np).to(tdev)
                    dn_l_v = l_logits_dn[valid_sel]
                    sp_l_v = sp_l_t[valid_sel]
                    l_comb_v = (1.0 - a_r_val) * zscore_t(dn_l_v, dim=0) + a_r_val * zscore_t(sp_l_v, dim=0)
                    l_comb = torch.full_like(l_logits_dn, -1e9)
                    l_comb[valid_sel] = l_comb_v
                    l_lp = F.log_softmax(l_comb.masked_fill(~valid_sel, -1e4) * temp_r, dim=-1)
                    comb_route = 0.35 * r_comb[top_b].unsqueeze(1) + l_comb
                else:
                    l_lp = F.log_softmax(l_logits_dn * 12.0, dim=-1)
                    comb_route = 0.35 * r_b[top_b].unsqueeze(1) + l_logits_dn

                comb_lp = r_lp[top_b].unsqueeze(1) + l_lp
                comb_route = comb_route.masked_fill(~valid_sel, -1e9)

                flat_route = comb_route.reshape(-1)
                kl = min(beam_leaves, int(valid_sel.sum().item()))
                top_pos = torch.topk(flat_route, k=kl).indices
                max_l = self.index.max_leaves_per_branch
                sel_b_pos = top_pos // max_l
                sel_loc_l = top_pos % max_l
                sel_b_ids = top_b[sel_b_pos]
                sel_g_ids = b_leaf_glob[sel_b_ids, sel_loc_l]
                sel_lp = comb_lp.reshape(-1)[top_pos]

                q_leaf = qb_sel[sel_b_pos]
                if self.cfg.use_leaf_token_attn and self.text_model.token_cross_attn is not None and tok_item is not None:
                    sel_cents = self.text_model.leaf_centroids[sel_b_ids, sel_loc_l]
                    h_sp, kt_i, vt_i, sal_i, cm_i, _ = tok_item
                    q_leaf = self.text_model.token_cross_attn.refine_leaf_queries(
                        q_leaf, sel_cents, h_sp, kt_i, vt_i, sal_i, cm_i
                    )

                lk = t_idx["leaf_keys"].index_select(0, sel_g_ids)
                ld = t_idx["leaf_doc_ids"].index_select(0, sel_g_ids)
                lm = t_idx["leaf_slot_mask"].index_select(0, sel_g_ids)

                dn_sc = torch.bmm(lk, q_leaf.unsqueeze(-1)).squeeze(-1) + pw * sel_lp.unsqueeze(1)
                vis_sum += float(lm.sum().item())

                if use_dual and len(q_cols) > 0:
                    sp_sc_np = self.index.score_sparse_leaves_from_buf(sel_g_ids.detach().cpu().numpy(), q_buf)
                    sp_sc_t = torch.from_numpy(sp_sc_np).to(tdev)
                    dn_v = dn_sc[lm]
                    sp_v = sp_sc_t[lm]
                    fused_v = (1.0 - a_s_val) * zscore_t(dn_v, dim=0) + a_s_val * zscore_t(sp_v, dim=0)
                    sc = torch.full_like(dn_sc, -1e9)
                    sc[lm] = fused_v
                else:
                    sc = dn_sc.masked_fill(~lm, -1e9)

                staged_ids = self.index.get_staged_doc_ids()
                if len(staged_ids) > 0:
                    st_keys = torch.from_numpy(self.index.doc_keys_np[staged_ids]).to(tdev)
                    st_dn = torch.mv(st_keys, q0[bi])
                    vis_sum += float(len(staged_ids))
                    if use_dual and len(q_cols) > 0:
                        st_sp_np = self.index.score_sparse_doc_ids_from_buf(staged_ids.tolist(), q_buf)
                        st_sp = torch.from_numpy(st_sp_np).to(tdev)
                        all_dn = torch.cat([dn_sc[lm], st_dn], dim=0)
                        all_sp = torch.cat([sp_sc_t[lm], st_sp], dim=0)
                        all_fused = (1.0 - a_s_val) * zscore_t(all_dn, dim=0) + a_s_val * zscore_t(all_sp, dim=0)
                        flat_sc = all_fused
                        flat_id = torch.cat([ld[lm], torch.from_numpy(staged_ids).to(tdev)], dim=0)
                    else:
                        flat_sc = torch.cat([sc.reshape(-1), st_dn], dim=0)
                        flat_id = torch.cat([ld.reshape(-1), torch.from_numpy(staged_ids).to(tdev)], dim=0)
                else:
                    flat_sc = sc.reshape(-1)
                    flat_id = ld.reshape(-1)
                k_fetch = min(len(flat_sc), max(top_k * 3, 128))
                tv, tp = torch.topk(flat_sc, k=k_fetch)
                cand_ids = flat_id[tp].cpu().numpy()
                cand_vals = tv.cpu().numpy()

                seen: set[int] = set()
                u_ids = []
                u_sc = []
                for di, sv in zip(cand_ids, cand_vals):
                    di_int = int(di)
                    if di_int < 0 or di_int in seen:
                        continue
                    seen.add(di_int)
                    u_ids.append(di_int)
                    u_sc.append(float(sv))
                    if len(u_ids) >= top_k:
                        break
                out_ids_list.append(np.asarray(u_ids, dtype=np.int32))
                out_sc_list.append(np.asarray(u_sc, dtype=np.float32))
            finally:
                if use_dual:
                    self.index._clear_q_buf(q_cols)

        active_pct = 100.0 * (vis_sum / max(1, bsz)) / max(1, self.index.n_docs)
        return out_ids_list, out_sc_list, active_pct

    @torch.no_grad()
    def _eval_text_val(
        self,
        h_pre_val: torch.Tensor,
        ids_val: torch.Tensor,
        mask_val: torch.Tensor,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int,
        beam_leaves: int,
        val_q_sparse: sparse.csr_matrix | None = None,
    ) -> float:
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        rankings = {}
        for start in range(0, len(val_qids), 32):
            end = min(len(val_qids), start + 32)
            ids_b = ids_val[start:end].to(self.device) if self.lora_encoder.needs_input_ids else None
            h_tok, cls_n = self.lora_encoder.forward_from_prefix(
                h_pre_val[start:end].to(self.device), mask_val[start:end].to(self.device), input_ids=ids_b
            )
            sp_b = val_q_sparse[start:end] if val_q_sparse is not None else None
            ids_l, _, _ = self._score_text_encoded(
                h_tok,
                cls_n,
                mask_val[start:end].to(self.device),
                beam_branches,
                beam_leaves,
                top_k=50,
                q_sparse_csr=sp_b,
            )
            for off, arr in enumerate(ids_l):
                rankings[val_qids[start + off]] = [doc_ids[int(di)] for di in arr]
        return evaluate_full_metrics(rankings, val_qrels, ks=(10,))["nDCG@10"]

    def search_text_batch(
        self,
        queries: list[str],
        sparse_queries: sparse.csr_matrix | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        top_k: int = 100,
        batch_size: int = 32,
        gate_trace: list[dict[str, float]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        if self.lora_encoder is None:
            raise RuntimeError("search_text_batch requires fit_text_e2e")
        self.lora_encoder.set_lora_train_mode(False)
        all_ids: list[np.ndarray] = []
        all_sc: list[np.ndarray] = []
        act_accum = 0.0
        n_total = len(queries)

        if self.text_model is None:
            with torch.no_grad():
                for start in range(0, n_total, batch_size):
                    end = min(n_total, start + batch_size)
                    _, cls_n, _ = self.lora_encoder.forward_texts(
                        queries[start:end], max_len=self.cfg.max_query_len
                    )
                    q_np = cls_n.cpu().numpy()
                    if self.index.has_sparse and sparse_queries is not None:
                        ids, scs, act_p = self.index.search_packed_cold_dual(
                            q_np,
                            sparse_queries[start:end],
                            alpha_route=self.cfg.cold_alpha_route,
                            alpha_score=self.cfg.cold_alpha_score,
                            use_branch_rescue=self.cfg.use_sparse_branch_rescue,
                            use_leaf_rescue=self.cfg.use_sparse_leaf_rescue,
                            beams=(beam_branches, beam_leaves),
                            top_k=top_k,
                        )
                    else:
                        ids, scs, act_p = self.index.search_packed_cold(
                            q_np,
                            beams=(beam_branches, beam_leaves),
                            top_k=top_k,
                            device=torch.device("cpu"),
                        )
                    for ri in range(end - start):
                        valid = ids[ri] >= 0
                        all_ids.append(ids[ri][valid])
                        all_sc.append(scs[ri][valid])
                    act_accum += act_p * (end - start)
            return all_ids, all_sc, act_accum / max(1, n_total)

        self.text_model.eval()
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                h_tok, cls_n, mask_b = self.lora_encoder.forward_texts(
                    queries[start:end], max_len=self.cfg.max_query_len
                )
                sp_b = sparse_queries[start:end] if sparse_queries is not None else None
                ids_l, sc_l, act_p = self._score_text_encoded(
                    h_tok,
                    cls_n,
                    mask_b,
                    beam_branches,
                    beam_leaves,
                    top_k=top_k,
                    q_sparse_csr=sp_b,
                    gate_trace=gate_trace,
                )
                all_ids.extend(ids_l)
                all_sc.extend(sc_l)
                act_accum += act_p * (end - start)
        return all_ids, all_sc, act_accum / max(1, n_total)

    def search(
        self,
        query: np.ndarray | str,
        sparse_query: sparse.csr_matrix | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        beams: tuple[int, ...] | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if isinstance(query, str) and self.lora_encoder is not None:
            ids_l, sc_l, act_p = self.search_text_batch(
                [query],
                sparse_queries=sparse_query,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                top_k=top_k,
            )
            return ids_l[0], sc_l[0], act_p
        eff_beams = beams if beams is not None else ((beam_branches, beam_leaves) if self.index.depth == 2 else None)
        if self.index.has_sparse and sparse_query is not None and self.index.depth == 2:
            ids, sc, act_p = self.index.search_packed_cold_dual(
                np.asarray(query, dtype=np.float32),
                sparse_query,
                alpha_route=self.cfg.cold_alpha_route,
                alpha_score=self.cfg.cold_alpha_score,
                use_branch_rescue=self.cfg.use_sparse_branch_rescue,
                use_leaf_rescue=self.cfg.use_sparse_leaf_rescue,
                beams=eff_beams,
                top_k=top_k,
            )
            return ids[0], sc[0], act_p
        ids, sc, act_p = self.index.search_packed_cold(
            np.asarray(query, dtype=np.float32),
            beams=eff_beams,
            top_k=top_k,
            device=torch.device("cpu"),
        )
        return ids[0], sc[0], act_p

    def save(self, path: str):
        if isinstance(self.text_model, MultiViewTreeHead):
            head_type_saved = "polytree"
        elif self.text_model is not None:
            head_type_saved = "cross_attn"
        else:
            head_type_saved = self.cfg.head_type
        payload = {
            "config": self.cfg.__dict__,
            "mode": self.mode,
            "fit_info": self.fit_info,
            "index": self.index.state_dict(),
            "text_model": self.text_model.state_dict() if self.text_model is not None else None,
            "head_type": head_type_saved,
            "lora_state": self.lora_encoder.lora_state_dict() if self.lora_encoder is not None else None,
            "has_modality_gate": bool(self.text_model is not None and self.text_model.modality_gate is not None),
        }
        torch.save(payload, path)

    def export_bundle(
        self,
        out_dir: str,
        doc_ids: list[str] | None = None,
        export_encoder: bool = True,
        default_beams: tuple[int, ...] | list[int] | None = None,
        sparse_encoder_meta: dict | None = None,
    ) -> dict:
        return export_bundle_from_engine(
            self,
            out_dir=out_dir,
            doc_ids=doc_ids,
            export_encoder=export_encoder,
            default_beams=default_beams,
            sparse_encoder_meta=sparse_encoder_meta,
        )

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "HTMemEngine":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        valid_keys = {f.name for f in fields(HTMemConfig)}
        cfg_kwargs = {k: v for k, v in payload["config"].items() if k in valid_keys}
        cfg = HTMemConfig(**cfg_kwargs)
        cfg.device = device
        engine = cls(cfg)
        engine.mode = payload["mode"]
        engine.fit_info = payload.get("fit_info", {})
        engine.index = PackedHTMemIndex.from_state_dict(payload["index"])

        if payload["lora_state"] is not None:
            engine.lora_encoder = TopKLoRAEncoder(
                model_name=cfg.backbone_name,
                query_prefix=cfg.query_prefix,
                top_k_layers=cfg.top_k_layers,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
                include_ffn=cfg.include_ffn_lora,
                backbone_dtype=cfg.backbone_dtype,
                text_only=cfg.text_only,
                device=engine.device,
            )
            engine.lora_encoder.load_lora_state_dict(payload["lora_state"])
            engine.lora_encoder.set_lora_train_mode(False)

        if payload["text_model"] is not None:
            has_gate = bool(payload.get("has_modality_gate", False))
            tm_sd = payload["text_model"]
            saved_head_type = payload.get(
                "head_type",
                "polytree" if "codes" in tm_sd else "cross_attn",
            )
            if saved_head_type == "polytree":
                n_views_saved = int(tm_sd["codes"].shape[0]) if "codes" in tm_sd else cfg.n_poly_views
                attn_dim_saved = int(tm_sd["w_q.weight"].shape[0]) if "w_q.weight" in tm_sd else cfg.poly_attn_dim
                engine.text_model = MultiViewTreeHead(
                    dim=engine.index.dim,
                    root_protos=engine.index.root_protos_np,
                    root_proto_mask=engine.index.root_proto_mask_np,
                    branch_summary=engine.index.branch_summary_np,
                    leaf_centroids=engine.index.branch_leaf_centroids_np,
                    leaf_valid_mask=engine.index.branch_leaf_valid_np,
                    n_views=n_views_saved,
                    attn_dim=attn_dim_saved,
                    n_heads=cfg.poly_attn_heads,
                    dropout=cfg.lora_dropout,
                    out_max_norm=cfg.poly_out_max_norm,
                    delta_max_norm=cfg.poly_delta_max_norm,
                    use_route_cls_blend=cfg.poly_use_route_cls_blend,
                    use_modality_gate=has_gate,
                    use_adaptive_gate=cfg.use_adaptive_modality_gate,
                    gate_hidden=cfg.gate_hidden,
                    gate_dropout=cfg.gate_dropout,
                ).to(engine.device)
            else:
                engine.text_model = ContentAddressedTextTreeModule(
                    dim=engine.index.dim,
                    root_protos=engine.index.root_protos_np,
                    root_proto_mask=engine.index.root_proto_mask_np,
                    branch_summary=engine.index.branch_summary_np,
                    leaf_centroids=engine.index.branch_leaf_centroids_np,
                    leaf_valid_mask=engine.index.branch_leaf_valid_np,
                    root_hidden=cfg.root_hidden,
                    attn_dim=cfg.attn_dim,
                    attn_heads=cfg.attn_heads,
                    tok_proj_rank=cfg.tok_proj_rank,
                    use_token_attn=cfg.use_token_attn,
                    use_leaf_token_routing=cfg.use_leaf_token_routing,
                    use_leaf_token_attn=cfg.use_leaf_token_attn,
                    use_dynamic_proto=cfg.use_dynamic_proto,
                    dropout=cfg.lora_dropout,
                    use_modality_gate=has_gate,
                    use_adaptive_gate=cfg.use_adaptive_modality_gate,
                    gate_hidden=cfg.gate_hidden,
                    gate_dropout=cfg.gate_dropout,
                ).to(engine.device)
            engine.text_model.load_state_dict(tm_sd)
            engine.text_model.eval()
        elif engine.lora_encoder is not None and engine.mode == "cold_saturated":
            engine.lora_encoder.freeze_all_lora()

        return engine
