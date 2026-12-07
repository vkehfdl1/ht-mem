import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import HTMemConfig
from .lora_encoder import TopKLoRAEncoder
from .math_ops import cleanup_torch_cache, l2_normalize_np, resolve_device
from .metrics import evaluate_full_metrics
from .neural_modules import (
    ContentAddressedTextTreeModule,
    Hop2BridgeMLP,
    VectorE2ETreeModule,
    build_content_mask,
)
from .packed_index import PackedHTMemIndex
from .soft_tree import AnchoredSoftBinaryTree, SparseSoftLeafIndex, build_bisecting_tree_init


def _mine_frozen_hard_negatives(
    q_embs: np.ndarray,
    doc_embs: np.ndarray,
    pos_lists: list[list[int]],
    top_k: int = 32,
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


class HTMemEngine:
    def __init__(self, config: HTMemConfig | None = None):
        self.cfg = config or HTMemConfig()
        self.device = resolve_device(self.cfg.device)
        self.mode = "uninitialized"

        self.index = PackedHTMemIndex(
            depth=self.cfg.depth,
            n_branches=self.cfg.n_branches,
            max_leaf_docs=self.cfg.max_leaf_docs,
            root_overlap_ratio=self.cfg.root_overlap_ratio,
            n_prototypes=self.cfg.n_prototypes,
            exact_reg=self.cfg.exact_reg,
            use_lexical=self.cfg.use_lexical,
            seed=self.cfg.seed,
        )

        self.vec_model: VectorE2ETreeModule | None = None
        self.soft_tree: AnchoredSoftBinaryTree | None = None
        self.soft_index: SparseSoftLeafIndex | None = None
        self.hop2_bridge: Hop2BridgeMLP | None = None
        self.repel_anchor = True

        self.lora_encoder: TopKLoRAEncoder | None = None
        self.text_model: ContentAddressedTextTreeModule | None = None

        self.val_cal = {
            "use_soft_rescue": 0.0,
            "w_soft": 0.0,
            "w_hop2": 0.0,
            "hop2_delta": 0.0,
            "w_lex": 0.0,
        }
        self._vec_cpu_ready = False

    def fit_index(
        self,
        doc_embs: np.ndarray,
        doc_texts: list[str] | None = None,
        compute_exact: bool | None = None,
        compute_relax: bool | None = None,
    ) -> "HTMemEngine":
        use_ex = self.cfg.compute_exact if compute_exact is None else compute_exact
        use_rel = self.cfg.use_hopfield_relax if compute_relax is None else compute_relax
        self.index.build(doc_embs, doc_texts=doc_texts, compute_exact=use_ex, compute_relax=use_rel)
        self.mode = "cold"
        self._vec_cpu_ready = False
        return self

    def add_document(self, doc_emb: np.ndarray, doc_text: str | None = None) -> int:
        doc_id = self.index.add_document(doc_emb, doc_text=doc_text)
        if self.text_model is not None and self.index.branch_leaf_centroids_np is not None:
            self.text_model.leaf_centroids = torch.tensor(
                self.index.branch_leaf_centroids_np, dtype=torch.float32, device=self.device
            )
            self.text_model.leaf_valid_mask = torch.tensor(
                self.index.branch_leaf_valid_np, dtype=torch.bool, device=self.device
            )
        self._vec_cpu_ready = False
        return doc_id

    def exact_pointing_r1(
        self,
        probe_indices: np.ndarray,
        beams: tuple[int, ...] | None = None,
    ) -> tuple[float, float]:
        return self.index.exact_pointing_r1(probe_indices, beams=beams, device=torch.device("cpu"))

    def parameter_count(self) -> int:
        total = 0
        if self.vec_model is not None:
            total += sum(p.numel() for p in self.vec_model.parameters() if p.requires_grad)
        if self.soft_tree is not None:
            total += sum(p.numel() for p in self.soft_tree.parameters() if p.requires_grad)
        if self.hop2_bridge is not None:
            total += sum(p.numel() for p in self.hop2_bridge.parameters() if p.requires_grad)
        if self.lora_encoder is not None:
            total += self.lora_encoder.count_trainable_params()
        if self.text_model is not None:
            total += sum(p.numel() for p in self.text_model.parameters() if p.requires_grad)
        return total

    def fit_zero_label(
        self,
        pseudo_q_embs: np.ndarray,
        span_mean_embs: np.ndarray | None = None,
        focal_beta: float = 0.25,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 4e-3,
        teacher_top_k: int = 16,
    ) -> "HTMemEngine":
        if self.index.doc_keys_np is None or self.index.depth != 2:
            raise RuntimeError("fit_zero_label requires a built depth=2 index")
        if span_mean_embs is not None and focal_beta > 0.0:
            self.index.apply_focal_span_keys(
                span_mean_embs, beta=focal_beta, compute_exact=(self.index.leaf_exact_m_np is not None)
            )

        q_arr = l2_normalize_np(pseudo_q_embs)
        k_np = self.index.doc_keys_np
        nb = self.index.n_branches_actual
        max_l = self.index.max_leaves_per_branch

        self.vec_model = VectorE2ETreeModule(
            dim=self.index.dim,
            n_branches=nb,
            max_leaves_per_branch=max_l,
            root_protos=self.index.root_protos_np,
            root_proto_mask=self.index.root_proto_mask_np,
            leaf_centroids=self.index.branch_leaf_centroids_np,
            leaf_valid_mask=self.index.branch_leaf_valid_np,
            n_facets=1,
            root_hidden=32,
            aux_hidden=16,
            branch_hidden=16,
            content_addressed=False,
        ).to(self.device)

        for p in self.vec_model.parameters():
            p.requires_grad = False
        for p in [
            self.vec_model.root_router_bias.weight,
            self.vec_model.leaf_delta_w,
            self.vec_model.router_gate,
            self.vec_model.leaf_delta_gate,
        ]:
            p.requires_grad = True

        n_q = len(q_arr)
        branch_targets = np.zeros((n_q, nb), dtype=np.float32)
        leaf_targets_list: list[dict[int, np.ndarray]] = []
        tk = min(teacher_top_k, self.index.n_docs)
        for start in range(0, n_q, 128):
            end = min(n_q, start + 128)
            sims = q_arr[start:end] @ k_np.T
            for li in range(end - start):
                qi = start + li
                row = sims[li]
                top_d = np.argpartition(-row, tk - 1)[:tk]
                w = np.exp(12.0 * (row[top_d] - row[top_d].max()))
                w /= w.sum() + 1e-12
                l_map: dict[int, np.ndarray] = {}
                for di, wi in zip(top_d, w):
                    for b_id, loc_l, _ in self.index.doc_to_leaves.get(int(di), []):
                        branch_targets[qi, b_id] += float(wi)
                        if b_id not in l_map:
                            l_map[b_id] = np.zeros(max_l, dtype=np.float32)
                        l_map[b_id][loc_l] += float(wi)
                b_sum = branch_targets[qi].sum()
                if b_sum > 1e-8:
                    branch_targets[qi] /= b_sum
                for b_id, vec in l_map.items():
                    s = vec.sum()
                    if s > 1e-8:
                        vec /= s
                leaf_targets_list.append(l_map)

        opt = torch.optim.AdamW([p for p in self.vec_model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
        q_t_all = torch.from_numpy(q_arr).to(self.device)
        b_t_all = torch.from_numpy(branch_targets).to(self.device)
        rng = np.random.default_rng(self.cfg.seed)

        self.vec_model.train()
        for _ in range(epochs):
            perm = rng.permutation(n_q)
            for start in range(0, n_q, batch_size):
                idx = perm[start : start + batch_size]
                qb = q_t_all[idx]
                bt = b_t_all[idx]
                opt.zero_grad(set_to_none=True)
                r_logits = self.vec_model.root_route_logits_single(qb, use_bias=True) * 16.0
                loss_r = -(bt * F.log_softmax(r_logits, dim=-1)).sum(dim=-1).mean()
                loss_l = torch.zeros((), device=self.device)
                n_l_terms = 0
                for bi_local, qi_raw in enumerate(idx):
                    qi_int = int(qi_raw)
                    q_one = qb[bi_local : bi_local + 1].unsqueeze(1)
                    for b_id, lt_np in leaf_targets_list[qi_int].items():
                        lt = torch.from_numpy(lt_np).to(self.device)
                        ll = self.vec_model.leaf_route_logits_facets(b_id, q_one, use_delta=True).squeeze(0) * 16.0
                        loss_l = loss_l - (lt * F.log_softmax(ll, dim=-1)).sum()
                        n_l_terms += 1
                loss = loss_r + (0.6 * loss_l / max(1, n_l_terms))
                loss.backward()
                opt.step()

        self.vec_model.eval()
        self.mode = "zero_label"
        self.val_cal = {"use_soft_rescue": 0.0, "w_soft": 0.0, "w_hop2": 0.0, "hop2_delta": 0.0, "w_lex": 0.0}
        self._prepare_vector_cpu()
        return self

    def _compute_branch_leaf_targets(
        self,
        pos_list: list[int],
        n_branches: int,
        max_l: int,
    ) -> tuple[np.ndarray, dict[int, np.ndarray], list[int]]:
        b_counts = np.zeros(n_branches, dtype=np.float32)
        l_counts: dict[int, np.ndarray] = {}
        gold_global_leaves: list[int] = []
        for di in pos_list:
            for b_id, loc_l, g_id in self.index.doc_to_leaves.get(int(di), []):
                b_counts[b_id] += 1.0
                if b_id not in l_counts:
                    l_counts[b_id] = np.zeros(max_l, dtype=np.float32)
                l_counts[b_id][loc_l] += 1.0
                gold_global_leaves.append(g_id)
        gamma = self.cfg.count_gamma
        b_w = np.power(b_counts, gamma)
        b_s = b_w.sum()
        if b_s > 1e-8:
            b_w /= b_s
        l_w_map: dict[int, np.ndarray] = {}
        for b_id, vec in l_counts.items():
            vw = np.power(vec, gamma)
            vs = vw.sum()
            if vs > 1e-8:
                vw /= vs
            l_w_map[b_id] = vw
        return b_w, l_w_map, list(dict.fromkeys(gold_global_leaves))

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
        for g_id in gold_global_leaves[:6]:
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

    def fit_vector_e2e(
        self,
        train_q_embs: np.ndarray,
        train_pos_lists: list[list[int]],
        val_q_embs: np.ndarray | None = None,
        val_pos_lists: list[list[int]] | None = None,
        val_q_texts: list[str] | None = None,
        val_qids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        val_qrels: dict[str, dict[str, int]] | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        extra_metric: str = "AllGold@10",
        epochs: int = 16,
        soft_epochs: int = 24,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        content_addressed_vector: bool = False,
        allow_lex_cal: bool = True,
    ) -> "HTMemEngine":
        if self.index.doc_keys_np is None or self.index.depth != 2:
            raise RuntimeError("fit_vector_e2e requires a built depth=2 index")
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        nb = self.index.n_branches_actual
        max_l = self.index.max_leaves_per_branch
        dim = self.index.dim
        k_t = torch.from_numpy(self.index.doc_keys_np).to(self.device)

        self.vec_model = VectorE2ETreeModule(
            dim=dim,
            n_branches=nb,
            max_leaves_per_branch=max_l,
            root_protos=self.index.root_protos_np,
            root_proto_mask=self.index.root_proto_mask_np,
            leaf_centroids=self.index.branch_leaf_centroids_np,
            leaf_valid_mask=self.index.branch_leaf_valid_np,
            n_facets=self.cfg.n_facets,
            root_hidden=self.cfg.root_hidden,
            aux_hidden=self.cfg.aux_hidden,
            branch_hidden=self.cfg.branch_hidden,
            content_addressed=content_addressed_vector,
        ).to(self.device)

        tr_q = l2_normalize_np(train_q_embs)
        tr_q_t = torch.from_numpy(tr_q).to(self.device)
        n_tr = len(tr_q)

        b_targets_np = np.zeros((n_tr, nb), dtype=np.float32)
        l_targets_all: list[dict[int, np.ndarray]] = []
        gold_leaves_all: list[list[int]] = []
        pos_sets = [set(p) for p in train_pos_lists]
        for qi in range(n_tr):
            bw, lw_map, g_ls = self._compute_branch_leaf_targets(train_pos_lists[qi], nb, max_l)
            b_targets_np[qi] = bw
            l_targets_all.append(lw_map)
            gold_leaves_all.append(g_ls)
        b_targets_t = torch.from_numpy(b_targets_np).to(self.device)

        val_q_t = torch.from_numpy(l2_normalize_np(val_q_embs)).to(self.device) if val_q_embs is not None else None
        opt = torch.optim.AdamW(self.vec_model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        use_real_val = (
            val_q_embs is not None
            and val_qids is not None
            and doc_ids is not None
            and val_qrels is not None
            and len(val_qids) > 0
        )
        best_val = -1.0
        best_state = copy.deepcopy(self.vec_model.state_dict())
        gamma = self.cfg.count_gamma

        for ep in range(epochs):
            self.vec_model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                qb = tr_q_t[b_idx]
                bt = b_targets_t[b_idx]
                opt.zero_grad(set_to_none=True)

                q_fac, q_deltas = self.vec_model.root_expert(qb)
                r_logits = self.vec_model.root_route_logits_facets(q_fac)
                temp = torch.exp(self.vec_model.log_temp).clamp(4.0, 40.0)
                loss_root = -(bt * F.log_softmax(r_logits * temp, dim=-1)).sum(dim=-1).mean()

                batch_reps = []
                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    ps = train_pos_lists[qi_raw]
                    if ps:
                        batch_reps.append((bi, qi_raw, int(ps[int(rng.integers(0, len(ps)))])))

                branch_items: dict[int, list[tuple[int, list[int], np.ndarray, list[int], float]]] = {}
                multi_idx = []
                valid_count = 0

                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    pos_list = train_pos_lists[qi_raw]
                    if not pos_list:
                        continue
                    if len(pos_list) >= 2:
                        multi_idx.append(bi)
                    pos_set = pos_sets[qi_raw]
                    b_map = l_targets_all[qi_raw]
                    if not b_map:
                        continue

                    inbatch_negs = [
                        dj
                        for bj, qj, dj in batch_reps
                        if bj != bi and dj not in pos_set and pos_set.isdisjoint(pos_sets[qj])
                    ][:16]
                    rand_negs = [int(x) for x in rng.integers(0, self.index.n_docs, size=64) if int(x) not in pos_set][:48]
                    base_negs = inbatch_negs + rand_negs
                    if not base_negs:
                        continue

                    b_doc_map: dict[int, list[tuple[int, int]]] = {}
                    for di in pos_list:
                        for b_id, loc_l, g_id in self.index.doc_to_leaves.get(int(di), []):
                            b_doc_map.setdefault(b_id, []).append((g_id, int(di)))

                    top_b_list = sorted(b_map.keys(), key=lambda x: -b_targets_np[qi_raw, x])[:6]
                    tot_bw = sum(float(b_targets_np[qi_raw, bb]) for bb in top_b_list)
                    for bid in top_b_list:
                        qw = float(b_targets_np[qi_raw, bid]) / max(1e-8, tot_bw)
                        b_pairs = b_doc_map.get(bid, [])
                        b_docs = list(dict.fromkeys([d for _, d in b_pairs]))
                        if not b_docs:
                            continue
                        if len(b_docs) > 8:
                            pick_p = rng.choice(len(b_docs), size=8, replace=False)
                            b_docs = [b_docs[int(i)] for i in pick_p]
                        b_gleaves = list(dict.fromkeys([g for g, _ in b_pairs]))[:2]
                        intra_negs = self._sample_intra_leaf_negs(pos_set, b_gleaves, self.cfg.n_intra_leaf_negs, rng)
                        negs = (intra_negs + base_negs)[:80]
                        branch_items.setdefault(bid, []).append((bi, b_docs, b_map[bid], negs, qw))
                    valid_count += 1

                if valid_count == 0 or not branch_items:
                    continue

                loss_leaf = torch.zeros((), device=self.device)
                loss_nce = torch.zeros((), device=self.device)
                for bid, items in branch_items.items():
                    bis = [it[0] for it in items]
                    qb_fac = self.vec_model.branch_transform(q_fac[bis], bid)
                    l_logp_all = F.log_softmax(self.vec_model.leaf_route_logits_facets(bid, qb_fac, use_delta=True) * temp, dim=-1)
                    for idx_loc, (_, b_pos, lt_np, negs, qw) in enumerate(items):
                        lt = torch.from_numpy(lt_np).to(self.device)
                        loss_leaf = loss_leaf - qw * (lt * l_logp_all[idx_loc]).sum()

                        qb_i = qb_fac[idx_loc]
                        pos_mat = torch.mm(qb_i, k_t[b_pos].T)
                        neg_mat = torch.mm(qb_i, k_t[negs].T)
                        if self.cfg.n_facets > 1:
                            pos_s = torch.logsumexp(pos_mat * 12.0, dim=0) / 12.0
                            neg_s = torch.logsumexp(neg_mat * 12.0, dim=0) / 12.0
                        else:
                            pos_s = pos_mat[0]
                            neg_s = neg_mat[0]

                        lse_neg = torch.logsumexp(neg_s * temp, dim=0)
                        nce_multi = (torch.logaddexp(pos_s * temp, lse_neg.expand_as(pos_s)) - pos_s * temp).mean()
                        if self.cfg.n_facets > 1 and self.cfg.lse_p0_weight > 0.0:
                            p0t = pos_mat[0] * temp
                            n0t = neg_mat[0] * temp
                            lse_p0 = torch.logsumexp(torch.cat([p0t, n0t], dim=0), dim=0) - torch.logsumexp(p0t, dim=0) + math.log(len(b_pos))
                            nce_val = (1.0 - self.cfg.lse_p0_weight) * nce_multi + self.cfg.lse_p0_weight * lse_p0
                        else:
                            nce_val = nce_multi
                        loss_nce = loss_nce + qw * nce_val

                loss_div = torch.zeros((), device=self.device)
                if self.cfg.n_facets > 1 and multi_idx:
                    dn = F.normalize(q_deltas[multi_idx], p=2, dim=-1)
                    gram_d = torch.bmm(dn, dn.transpose(1, 2))
                    eye_d = torch.eye(self.cfg.n_facets, device=self.device).unsqueeze(0)
                    off = (gram_d * (1.0 - eye_d)).pow(2)
                    loss_div = off.sum(dim=(1, 2)).mean() / max(1, self.cfg.n_facets * (self.cfg.n_facets - 1))

                loss = (
                    (loss_nce / valid_count)
                    + 0.65 * loss_root
                    + 0.45 * (loss_leaf / valid_count)
                    + 0.03 * loss_div
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vec_model.parameters(), 1.5)
                opt.step()
            sched.step()

            if use_real_val and (ep % 2 == 1 or ep == epochs - 1):
                v_score = self._eval_vector_val_real(
                    val_q_embs, val_qids, doc_ids, val_qrels, beam_branches, beam_leaves, extra_metric
                )
                if v_score > best_val:
                    best_val = v_score
                    best_state = copy.deepcopy(self.vec_model.state_dict())
            elif (not use_real_val) and val_q_t is not None and val_pos_lists is not None:
                v_score = self._eval_vector_val_fast(val_q_t, val_pos_lists, k_t)
                if v_score > best_val:
                    best_val = v_score
                    best_state = copy.deepcopy(self.vec_model.state_dict())

        self.vec_model.load_state_dict(best_state)
        self.vec_model.eval()

        if self.cfg.use_soft_tree:
            self._fit_soft_tree(tr_q, train_pos_lists, val_q_embs, val_pos_lists, epochs=soft_epochs, batch_size=batch_size)
        if self.cfg.use_hop2_bridge:
            self._fit_hop2_bridge(tr_q, train_pos_lists, epochs=min(14, epochs), batch_size=batch_size)

        self.mode = "vector_e2e"
        self._prepare_vector_cpu()

        if val_q_embs is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
            self.calibrate_vector_on_val(
                val_q_embs=val_q_embs,
                val_q_texts=val_q_texts,
                val_qids=val_qids,
                doc_ids=doc_ids,
                val_qrels=val_qrels,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                allow_lex=allow_lex_cal and (val_q_texts is not None) and self.cfg.use_lexical,
                extra_metric=extra_metric,
            )
        return self

    @torch.no_grad()
    def _eval_vector_val_real(
        self,
        val_q_embs: np.ndarray,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int,
        beam_leaves: int,
        extra_metric: str,
    ) -> float:
        self.vec_model.eval()
        dev = next(self.vec_model.parameters()).device
        q_v = torch.from_numpy(l2_normalize_np(val_q_embs)).to(dev)
        relax_a = float(torch.sigmoid(self.vec_model.relax_logit).item()) * 0.20
        path_w = max(0.0, min(0.08, float(self.vec_model.path_weight.item()) * 0.12))
        q_fac_all, _ = self.vec_model.root_expert(q_v)
        r_logits_all = self.vec_model.root_route_logits_facets(q_fac_all)
        r_logp_all = F.log_softmax(r_logits_all * 12.0, dim=-1)
        kb = min(beam_branches, self.index.n_branches_actual)
        top_b_np = torch.topk(r_logits_all, k=kb, dim=-1).indices.cpu().numpy()
        r_logits_np = r_logits_all.cpu().numpy()
        r_logp_np = r_logp_all.cpu().numpy()

        b_to_qs: dict[int, list[int]] = {}
        for qi in range(len(val_qids)):
            for bid in top_b_np[qi]:
                b_to_qs.setdefault(int(bid), []).append(qi)

        qb_by_b_q: dict[tuple[int, int], np.ndarray] = {}
        ll_by_b_q: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for bid, q_list in b_to_qs.items():
            qb_b = self.vec_model.branch_transform(q_fac_all[q_list], bid)
            ll_b = self.vec_model.leaf_route_logits_facets(bid, qb_b, use_delta=True)
            llp_b = F.log_softmax(ll_b * 12.0, dim=-1)
            qb_np = qb_b.cpu().numpy()
            ll_np = ll_b.cpu().numpy()
            llp_np = llp_b.cpu().numpy()
            for loc_i, qi in enumerate(q_list):
                qb_by_b_q[(bid, qi)] = qb_np[loc_i]
                ll_by_b_q[(bid, qi)] = (ll_np[loc_i], llp_np[loc_i])

        rk = {}
        for qi, qid in enumerate(val_qids):
            cands = []
            for bid_raw in top_b_np[qi]:
                bid = int(bid_raw)
                ll_row, llp_row = ll_by_b_q[(bid, qi)]
                n_valid = int(self.index.branch_leaf_valid_np[bid].sum())
                rb = float(r_logits_np[qi, bid])
                rlp = float(r_logp_np[qi, bid])
                for loc_l in range(n_valid):
                    g_id = int(self.index.branch_leaf_global_np[bid, loc_l])
                    cands.append((float(ll_row[loc_l]) + 0.35 * rb, bid, g_id, rlp + float(llp_row[loc_l])))
            cands.sort(key=lambda x: -x[0])
            hm: dict[int, float] = {}
            for _, bid, g_id, lp_tot in cands[:beam_leaves]:
                d_ids = self.index.leaf_doc_lists[g_id]
                cnt = len(d_ids)
                lk = self.index.leaf_keys_np[g_id, :cnt]
                qb_m = qb_by_b_q[(bid, qi)]
                sims = lk @ qb_m.T
                if sims.shape[1] > 1:
                    mat = sims * 12.0
                    mx = mat.max(axis=1, keepdims=True)
                    sc = ((mx[:, 0] + np.log(np.exp(mat - mx).sum(axis=1) + 1e-12)) / 12.0).astype(np.float32)
                else:
                    sc = sims[:, 0].astype(np.float32)
                if self.cfg.use_hopfield_relax and self.index.leaf_relax_np is not None and relax_a > 1e-4 and cnt > 1:
                    sc = (1.0 - relax_a) * sc + relax_a * (self.index.leaf_relax_np[g_id, :cnt, :cnt] @ sc)
                pb = path_w * lp_tot
                for di, v in zip(d_ids, sc):
                    di_i = int(di)
                    fv = float(v) + pb
                    if di_i not in hm or fv > hm[di_i]:
                        hm[di_i] = fv
            rk[qid] = [doc_ids[di] for di, _ in sorted(hm.items(), key=lambda kv: -kv[1])[:100]]
        m = evaluate_full_metrics(rk, val_qrels, ks=(10, 20))
        return 0.45 * m["nDCG@10"] + 0.15 * m["MRR@10"] + 0.25 * m["Recall@10"] + 0.15 * m.get(extra_metric, m["Recall@10"])

    @torch.no_grad()
    def _eval_vector_val_fast(self, val_q_t: torch.Tensor, val_pos_lists: list[list[int]], k_t: torch.Tensor) -> float:
        self.vec_model.eval()
        q_fac, _ = self.vec_model.root_expert(val_q_t)
        n_v = len(val_pos_lists)
        hits = []
        for i in range(n_v):
            qf = q_fac[i]
            sims_f = torch.mm(qf, k_t.T)
            s = torch.logsumexp(sims_f * 10.0, dim=0) / 10.0 if self.cfg.n_facets > 1 else sims_f[0]
            top10 = set(torch.topk(s, k=min(10, k_t.shape[0])).indices.cpu().tolist())
            pos = set(val_pos_lists[i])
            hits.append(len(pos & top10) / float(min(10, len(pos))))
        return float(np.mean(hits)) if hits else 0.0

    def _fit_soft_tree(
        self,
        tr_q: np.ndarray,
        train_pos_lists: list[list[int]],
        val_q_embs: np.ndarray | None,
        val_pos_lists: list[list[int]] | None,
        epochs: int = 24,
        batch_size: int = 32,
    ):
        k_np = self.index.doc_keys_np
        depth = min(self.cfg.soft_depth, max(6, int(math.ceil(math.log2(max(64, self.index.n_docs))))))
        init_w, init_b = build_bisecting_tree_init(k_np, depth=depth, seed=self.cfg.seed)
        self.soft_tree = AnchoredSoftBinaryTree(
            dim=self.index.dim,
            depth=depth,
            init_w=init_w,
            init_b=init_b,
            asym_rank=self.cfg.soft_asym_rank,
        ).to(self.device)

        with torch.no_grad():
            tr_fac = self.vec_model.root_expert(torch.from_numpy(tr_q).to(self.device))[0].detach()
            val_fac = (
                self.vec_model.root_expert(torch.from_numpy(l2_normalize_np(val_q_embs)).to(self.device))[0].detach()
                if val_q_embs is not None
                else None
            )

        k_t = torch.from_numpy(k_np).to(self.device)
        opt = torch.optim.AdamW(self.soft_tree.parameters(), lr=4e-3, weight_decay=1e-2)
        rng = np.random.default_rng(self.cfg.seed + 77)
        best_val = -1.0
        best_st = copy.deepcopy(self.soft_tree.state_dict())

        for _ in range(epochs):
            self.soft_tree.train()
            perm = rng.permutation(len(tr_q))
            for start in range(0, len(tr_q), batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                qf = tr_fac[b_idx]
                pos_pick = []
                co_a = []
                co_b = []
                for bi in b_idx:
                    ps = train_pos_lists[int(bi)]
                    p0 = ps[int(rng.integers(0, len(ps)))]
                    pos_pick.append(p0)
                    if len(ps) > 1:
                        p1 = ps[int(rng.integers(0, len(ps)))]
                        if p1 != p0:
                            co_a.append(p0)
                            co_b.append(p1)

                neg_pick = rng.integers(0, self.index.n_docs, size=max(32, bsz * 2))
                doc_pool = np.unique(np.concatenate([np.asarray(pos_pick), neg_pick]))
                pos_map = {int(d): i for i, d in enumerate(doc_pool)}
                target_idx = torch.tensor([pos_map[int(d)] for d in pos_pick], dtype=torch.long, device=self.device)

                d_lvl = int(rng.integers(max(3, depth - 3), depth + 1)) if rng.random() < 0.45 else depth
                opt.zero_grad(set_to_none=True)
                pq = F.normalize(self.soft_tree.facet_leaf_probs(qf, is_query=True, target_depth=d_lvl), p=2, dim=-1)
                pd = F.normalize(self.soft_tree.level_probs(k_t[doc_pool], is_query=False, target_depth=d_lvl), p=2, dim=-1)
                scale = torch.exp(self.soft_tree.log_scale).clamp(4.0, 40.0)
                loss = F.cross_entropy(torch.mm(pq, pd.T) * scale, target_idx)

                if co_a:
                    pa = F.normalize(self.soft_tree.level_probs(k_t[co_a], is_query=False, target_depth=depth), p=2, dim=-1)
                    pb = F.normalize(self.soft_tree.level_probs(k_t[co_b], is_query=False, target_depth=depth), p=2, dim=-1)
                    loss = loss + 0.20 * (1.0 - (pa * pb).sum(dim=-1)).mean()

                pd_mean = pd.mean(dim=0)
                loss = loss + 0.025 * (pd_mean * pd_mean).sum() * pd.shape[1]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.soft_tree.parameters(), 2.0)
                opt.step()

            if val_fac is not None and val_pos_lists is not None:
                self.soft_tree.eval()
                with torch.no_grad():
                    pq_v = F.normalize(self.soft_tree.facet_leaf_probs(val_fac, is_query=True), p=2, dim=-1)
                    pd_all = []
                    for s0 in range(0, self.index.n_docs, 1024):
                        pd_all.append(F.normalize(self.soft_tree.level_probs(k_t[s0 : s0 + 1024], is_query=False), p=2, dim=-1))
                    pd_v = torch.cat(pd_all, dim=0)
                    sc = torch.mm(pq_v, pd_v.T)
                    hits = []
                    for i, ps in enumerate(val_pos_lists):
                        t10 = set(torch.topk(sc[i], k=min(10, self.index.n_docs)).indices.cpu().tolist())
                        hits.append(len(set(ps) & t10) / float(min(10, len(ps))))
                    vs = float(np.mean(hits))
                    if vs > best_val:
                        best_val = vs
                        best_st = copy.deepcopy(self.soft_tree.state_dict())

        self.soft_tree.load_state_dict(best_st)
        self.soft_tree.eval()

        doc_probs = []
        with torch.no_grad():
            for s0 in range(0, self.index.n_docs, 1024):
                p_b = self.soft_tree.level_probs(k_t[s0 : s0 + 1024], is_query=False).cpu().numpy()
                doc_probs.append(p_b)
        top_kd = 4 if self.index.n_docs >= 10000 else 6
        self.soft_index = SparseSoftLeafIndex.build(np.vstack(doc_probs), top_kd=top_kd, cap_mult=2.6)

    def _fit_hop2_bridge(
        self,
        tr_q: np.ndarray,
        train_pos_lists: list[list[int]],
        epochs: int = 12,
        batch_size: int = 32,
    ):
        k_np = self.index.doc_keys_np
        pairs_q = []
        pairs_a = []
        pairs_t = []
        pair_cos_list = []

        with torch.no_grad():
            q0_all = self.vec_model.root_expert(torch.from_numpy(tr_q).to(self.device))[0][:, 0, :].cpu().numpy()

        for qi, ps in enumerate(train_pos_lists):
            if len(ps) < 2:
                continue
            sub = ps[:8]
            for i in range(len(sub)):
                for j in range(len(sub)):
                    if i == j:
                        continue
                    pairs_q.append(q0_all[qi])
                    pairs_a.append(sub[i])
                    pairs_t.append(sub[j])
                    pair_cos_list.append(float(np.dot(k_np[sub[i]], k_np[sub[j]])))

        if len(pairs_q) < 8:
            self.hop2_bridge = None
            return

        self.repel_anchor = float(np.mean(pair_cos_list)) < 0.82
        self.hop2_bridge = Hop2BridgeMLP(self.index.dim, hidden=128).to(self.device)
        k_t = torch.from_numpy(k_np).to(self.device)
        pq_t = torch.from_numpy(np.asarray(pairs_q, dtype=np.float32)).to(self.device)
        pa_t = torch.tensor(pairs_a, dtype=torch.long, device=self.device)
        pt_t = torch.tensor(pairs_t, dtype=torch.long, device=self.device)

        opt = torch.optim.AdamW(self.hop2_bridge.parameters(), lr=3e-3, weight_decay=1e-2)
        rng = np.random.default_rng(self.cfg.seed + 131)
        self.hop2_bridge.train()
        for _ in range(epochs):
            perm = rng.permutation(len(pairs_q))
            for start in range(0, len(pairs_q), batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad(set_to_none=True)
                q2 = self.hop2_bridge(pq_t[idx], k_t[pa_t[idx]], repel_anchor=self.repel_anchor)
                neg_ids = torch.from_numpy(rng.integers(0, self.index.n_docs, size=64)).to(self.device)
                pos_k = k_t[pt_t[idx]]
                neg_k = k_t[neg_ids]
                pos_s = (q2 * pos_k).sum(dim=-1, keepdim=True) * 16.0
                neg_s = torch.mm(q2, neg_k.T) * 16.0
                logits = torch.cat([pos_s, neg_s], dim=1)
                loss = F.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long, device=self.device))
                loss.backward()
                opt.step()
        self.hop2_bridge.eval()

    def _prepare_vector_cpu(self):
        if self.vec_model is not None:
            self.vec_model.cpu().eval()
        if self.soft_tree is not None:
            self.soft_tree.cpu().eval()
        if self.hop2_bridge is not None:
            self.hop2_bridge.cpu().eval()
        self._vec_cpu_ready = True

    @torch.no_grad()
    def _query_vector_single(
        self,
        q_emb: np.ndarray,
        q_text: str | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        top_k: int = 100,
        use_soft_rescue: bool | None = None,
        w_soft: float | None = None,
        w_hop2: float | None = None,
        hop2_delta: float | None = None,
        w_lex: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if not self._vec_cpu_ready:
            self._prepare_vector_cpu()
        use_soft = bool(self.val_cal["use_soft_rescue"] > 0.5) if use_soft_rescue is None else use_soft_rescue
        ws = float(self.val_cal["w_soft"]) if w_soft is None else w_soft
        wh = float(self.val_cal["w_hop2"]) if w_hop2 is None else w_hop2
        hd = float(self.val_cal["hop2_delta"]) if hop2_delta is None else hop2_delta
        wl = float(self.val_cal["w_lex"]) if w_lex is None else w_lex

        q_vec = l2_normalize_np(q_emb.reshape(1, -1))
        q_t = torch.from_numpy(q_vec)
        q_fac, _ = self.vec_model.root_expert(q_t)

        r_logits = self.vec_model.root_route_logits_facets(q_fac).squeeze(0)
        r_probs = F.softmax(r_logits * 12.0, dim=-1)
        nb = self.index.n_branches_actual
        if self.cfg.use_adaptive_beam and nb > 1:
            ent = float(-(r_probs * torch.log(r_probs.clamp(min=1e-12))).sum().item())
            h_norm = ent / math.log(nb)
            eff_leaves = max(4, int(round(beam_leaves * (0.78 + 0.65 * h_norm))))
        else:
            eff_leaves = beam_leaves

        kb = min(beam_branches, nb)
        top_b = torch.topk(r_logits, k=kb).indices.tolist()
        pw = max(0.0, min(0.08, float(self.vec_model.path_weight.item()) * 0.12))
        relax_a = float(torch.sigmoid(self.vec_model.relax_logit).item()) * 0.20
        r_logp = F.log_softmax(r_logits * 12.0, dim=-1)

        leaf_cands: list[tuple[float, int, int, float]] = []
        qb_cache: dict[int, torch.Tensor] = {}
        for bid in top_b:
            qb_f = self.vec_model.branch_transform(q_fac, bid)
            qb_cache[bid] = qb_f.squeeze(0)
            ll = self.vec_model.leaf_route_logits_facets(bid, qb_f, use_delta=True).squeeze(0)
            valid = self.index.branch_leaf_valid_np[bid]
            l_logp = F.log_softmax(ll * 12.0, dim=-1)
            n_valid = int(valid.sum())
            for loc_l in range(n_valid):
                g_id = int(self.index.branch_leaf_global_np[bid, loc_l])
                path_sc = float(ll[loc_l].item()) + 0.35 * float(r_logits[bid].item())
                lp_tot = float(r_logp[bid].item() + l_logp[loc_l].item())
                leaf_cands.append((path_sc, bid, g_id, lp_tot))

        leaf_cands.sort(key=lambda x: -x[0])
        chosen = leaf_cands[: min(eff_leaves, len(leaf_cands))]

        doc_scores: dict[int, float] = {}
        touched: set[int] = set()
        for _, bid, g_id, lp_tot in chosen:
            qb_m = qb_cache[bid].numpy()
            d_ids = self.index.leaf_doc_lists[g_id]
            cnt = len(d_ids)
            lk = self.index.leaf_keys_np[g_id, :cnt]
            sims = lk @ qb_m.T
            if sims.shape[1] > 1:
                mat = sims * 12.0
                m_s = mat.max(axis=1, keepdims=True)
                sc = ((m_s[:, 0] + np.log(np.exp(mat - m_s).sum(axis=1) + 1e-12)) / 12.0).astype(np.float32)
            else:
                sc = sims[:, 0].astype(np.float32)
            if self.cfg.use_hopfield_relax and self.index.leaf_relax_np is not None and relax_a > 1e-4 and cnt > 1:
                sc = (1.0 - relax_a) * sc + relax_a * (self.index.leaf_relax_np[g_id, :cnt, :cnt] @ sc)
            sc = sc + pw * lp_tot
            for di, val in zip(d_ids, sc):
                di_int = int(di)
                touched.add(di_int)
                v = float(val)
                if di_int not in doc_scores or v > doc_scores[di_int]:
                    doc_scores[di_int] = v

        if use_soft and ws > 0.0 and self.soft_tree is not None and self.soft_index is not None:
            qp = self.soft_tree.facet_leaf_probs(q_fac, is_query=True).squeeze(0).numpy()
            kq = 10 if self.index.n_docs >= 10000 else 16
            soft_map, soft_touched = self.soft_index.query(qp, top_kq=kq, cum_mass=0.88)
            for di in soft_touched:
                touched.add(di)
            q0_np = q_fac[0].numpy()
            for di, s_soft in soft_map.items():
                if di not in doc_scores:
                    leaves_d = self.index.doc_to_leaves.get(di, [])
                    bid_d = leaves_d[0][0] if leaves_d else top_b[0]
                    qb_d = qb_cache.get(bid_d)
                    if qb_d is None:
                        qb_d = self.vec_model.branch_transform(q_fac, bid_d).squeeze(0)
                        qb_cache[bid_d] = qb_d
                    k_d = self.index.doc_keys_np[di]
                    s_f = qb_d.numpy() @ k_d
                    if len(s_f) > 1:
                        m_s = float(s_f.max())
                        base_s = m_s + math.log(float(np.exp(10.0 * (s_f - m_s)).sum()) + 1e-12) / 10.0
                    else:
                        base_s = float(s_f[0])
                    doc_scores[di] = base_s + ws * s_soft
                else:
                    doc_scores[di] += ws * s_soft

        if wh > 0.0 and self.hop2_bridge is not None and doc_scores:
            top1_doc = max(doc_scores.items(), key=lambda kv: kv[1])[0]
            q0_single = q_fac[:, 0, :]
            d1_t = torch.from_numpy(self.index.doc_keys_np[top1_doc : top1_doc + 1])
            q2_t = self.hop2_bridge(q0_single, d1_t, repel_anchor=self.repel_anchor)
            r2 = self.vec_model.root_route_logits_single(q2_t, use_bias=False).squeeze(0)
            b2_list = torch.topk(r2, k=min(max(3, kb // 2), nb)).indices.tolist()
            h2_leaves = []
            for bid in b2_list:
                valid = self.index.branch_leaf_valid_np[bid]
                cents = self.index.branch_leaf_centroids_np[bid, valid]
                ls2 = cents @ q2_t.squeeze(0).numpy()
                for loc_l, val_l in enumerate(ls2):
                    h2_leaves.append((float(r2[bid].item()) + float(val_l), int(self.index.branch_leaf_global_np[bid, loc_l])))
            h2_leaves.sort(key=lambda x: -x[0])
            q2_np = q2_t.squeeze(0).numpy()
            for _, g_id in h2_leaves[: max(6, beam_leaves // 2)]:
                d_ids = self.index.leaf_doc_lists[g_id]
                cnt = len(d_ids)
                s2 = self.index.leaf_keys_np[g_id, :cnt] @ q2_np
                for di, v2 in zip(d_ids, s2):
                    di_int = int(di)
                    touched.add(di_int)
                    fv2 = float(v2)
                    if di_int in doc_scores:
                        base_v = doc_scores[di_int]
                        doc_scores[di_int] = max(base_v, (1.0 - wh) * base_v + wh * fv2 - hd)
                    else:
                        doc_scores[di_int] = fv2 - hd

        if wl > 0.0 and q_text and self.cfg.use_lexical and doc_scores:
            cand_arr = np.fromiter(doc_scores.keys(), dtype=np.int64)
            bm_sc = self.index.bm25.score_subset(q_text, cand_arr)
            max_bm = float(bm_sc.max()) if len(bm_sc) > 0 else 0.0
            if max_bm > 1e-8:
                bm_norm = bm_sc / max_bm
                for di, bn in zip(cand_arr, bm_norm):
                    doc_scores[int(di)] += wl * float(bn)

        items = sorted(doc_scores.items(), key=lambda kv: -kv[1])[:top_k]
        out_ids = np.asarray([k for k, _ in items], dtype=np.int32)
        out_sc = np.asarray([v for _, v in items], dtype=np.float32)
        return out_ids, out_sc, len(touched)

    def calibrate_vector_on_val(
        self,
        val_q_embs: np.ndarray,
        val_q_texts: list[str] | None,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int = 8,
        beam_leaves: int = 28,
        allow_lex: bool = True,
        extra_metric: str = "AllGold@10",
    ) -> dict[str, float]:
        def eval_cfg(use_soft: bool, ws: float, wh: float, hd: float, wl: float) -> float:
            rk = {}
            for qi, qid in enumerate(val_qids):
                ids, _, _ = self._query_vector_single(
                    val_q_embs[qi],
                    q_text=val_q_texts[qi] if val_q_texts else None,
                    beam_branches=beam_branches,
                    beam_leaves=beam_leaves,
                    top_k=50,
                    use_soft_rescue=use_soft,
                    w_soft=ws,
                    w_hop2=wh,
                    hop2_delta=hd,
                    w_lex=wl,
                )
                rk[qid] = [doc_ids[int(di)] for di in ids]
            m = evaluate_full_metrics(rk, val_qrels, ks=(10, 20))
            return 0.70 * m["nDCG@10"] + 0.30 * m.get(extra_metric, m["Recall@10"])

        best_obj = eval_cfg(False, 0.0, 0.0, 0.0, 0.0)
        best = {"use_soft_rescue": 0.0, "w_soft": 0.0, "w_hop2": 0.0, "hop2_delta": 0.0, "w_lex": 0.0}

        if self.soft_tree is not None and self.soft_index is not None:
            for ws in (0.04, 0.08, 0.14, 0.22):
                obj = eval_cfg(True, ws, 0.0, 0.0, 0.0)
                if obj > best_obj + 1e-4:
                    best_obj = obj
                    best["use_soft_rescue"] = 1.0
                    best["w_soft"] = ws

        if self.hop2_bridge is not None:
            us = bool(best["use_soft_rescue"] > 0.5)
            ws = best["w_soft"]
            for wh in (0.35, 0.50, 0.65, 0.80):
                for hd in (0.0, 0.02):
                    obj = eval_cfg(us, ws, wh, hd, 0.0)
                    if obj > best_obj + 1e-4:
                        best_obj = obj
                        best["w_hop2"] = wh
                        best["hop2_delta"] = hd

        if allow_lex and val_q_texts is not None:
            us = bool(best["use_soft_rescue"] > 0.5)
            ws = best["w_soft"]
            wh = best["w_hop2"]
            hd = best["hop2_delta"]
            for wl in (0.04, 0.08, 0.14):
                obj = eval_cfg(us, ws, wh, hd, wl)
                if obj > best_obj + 1e-4:
                    best_obj = obj
                    best["w_lex"] = wl

        self.val_cal = best
        return dict(best)

    def fit_text_e2e(
        self,
        train_q_texts: list[str],
        train_pos_lists: list[list[int]],
        val_q_texts: list[str] | None = None,
        val_pos_lists: list[list[int]] | None = None,
        val_qids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        val_qrels: dict[str, dict[str, int]] | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        epochs: int = 12,
        batch_size: int = 24,
        lr_lora: float = 3e-4,
        lr_tree: float = 2e-3,
        weight_decay: float = 1.5e-2,
        anchor_weight: float = 0.20,
    ) -> "HTMemEngine":
        if self.index.doc_keys_np is None or self.index.depth != 2:
            raise RuntimeError("fit_text_e2e requires a built depth=2 index")
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        self.lora_encoder = TopKLoRAEncoder(
            model_name=self.cfg.backbone_name,
            query_prefix=self.cfg.query_prefix,
            top_k_layers=self.cfg.top_k_layers,
            rank=self.cfg.lora_rank,
            alpha=self.cfg.lora_alpha,
            dropout=self.cfg.lora_dropout,
            include_ffn=self.cfg.include_ffn_lora,
            device=self.device,
        )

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
            dropout=self.cfg.lora_dropout,
        ).to(self.device)

        h_pre_tr, mask_tr, cls_tr_frozen = self.lora_encoder.precompute_prefix_states(
            train_q_texts, max_len=self.cfg.max_query_len, batch_size=32
        )
        hard_negs_tr = _mine_frozen_hard_negatives(
            cls_tr_frozen.numpy(), self.index.doc_keys_np, train_pos_lists, top_k=64
        )

        h_pre_val = None
        mask_val = None
        if val_q_texts is not None:
            h_pre_val, mask_val, _ = self.lora_encoder.precompute_prefix_states(
                val_q_texts, max_len=self.cfg.max_query_len, batch_size=32
            )

        nb = self.index.n_branches_actual
        max_l = self.index.max_leaves_per_branch
        n_tr = len(train_q_texts)
        b_targets_np = np.zeros((n_tr, nb), dtype=np.float32)
        l_targets_all: list[dict[int, np.ndarray]] = []
        gold_leaves_all: list[list[int]] = []
        pos_sets = [set(p) for p in train_pos_lists]
        for qi in range(n_tr):
            bw, lw_map, g_ls = self._compute_branch_leaf_targets(train_pos_lists[qi], nb, max_l)
            b_targets_np[qi] = bw
            l_targets_all.append(lw_map)
            gold_leaves_all.append(g_ls)

        k_t = torch.from_numpy(self.index.doc_keys_np).to(self.device)
        b_targets_t = torch.from_numpy(b_targets_np).to(self.device)

        opt = torch.optim.AdamW(
            [
                {"params": self.lora_encoder.trainable_parameters(), "lr": lr_lora},
                {"params": self.text_model.parameters(), "lr": lr_tree},
            ],
            weight_decay=weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        best_val = -1.0
        best_lora = self.lora_encoder.lora_state_dict()
        best_tree = copy.deepcopy(self.text_model.state_dict())

        for _ in range(epochs):
            self.lora_encoder.set_lora_train_mode(True)
            self.text_model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                h_pre_b = h_pre_tr[b_idx].to(self.device)
                mask_b = mask_tr[b_idx].to(self.device)
                cls_f_b = cls_tr_frozen[b_idx].to(self.device)
                bt = b_targets_t[b_idx]

                opt.zero_grad(set_to_none=True)
                h_tok, cls_norm = self.lora_encoder.forward_from_prefix(h_pre_b, mask_b)
                cmask = build_content_mask(mask_b, prefix_tokens=self.lora_encoder.prefix_tokens)
                q0, qb_all, r_logits, tok_cache = self.text_model.compute_branch_queries_and_root_logits(
                    cls_norm, h_tok=h_tok, content_mask=cmask
                )
                temp = torch.exp(self.text_model.log_temp).clamp(4.0, 48.0)

                loss_root = -(bt * F.log_softmax(r_logits * temp, dim=-1)).sum(dim=-1).mean()
                loss_anchor = (1.0 - (cls_norm * cls_f_b).sum(dim=-1)).mean() + 0.35 * (
                    1.0 - (q0 * cls_f_b).sum(dim=-1)
                ).mean()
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

                    h_pool = hard_negs_tr[qi_raw]
                    if len(h_pool) > self.cfg.n_hard_neg_text:
                        h_negs = [h_pool[int(x)] for x in rng.choice(len(h_pool), size=self.cfg.n_hard_neg_text, replace=False)]
                    else:
                        h_negs = list(h_pool)
                    r_negs = [
                        int(x) for x in rng.integers(0, self.index.n_docs, size=self.cfg.n_rand_neg_text) if int(x) not in pos_set
                    ]
                    base_negs = list(dict.fromkeys(h_negs + r_negs))
                    if not base_negs:
                        continue

                    for bid in top_b_list:
                        qw = float(b_targets_np[qi_raw, bid]) / max(1e-8, tot_bw)
                        qb = qb_all[bi : bi + 1, bid, :]
                        ll = self.text_model.leaf_logits_for_branch(bid, qb, tok_cache_item=tok_item).squeeze(0)
                        lt = torch.from_numpy(b_map[bid]).to(self.device)
                        loss_leaf = loss_leaf - qw * (lt * F.log_softmax(ll * temp, dim=-1)).sum()

                        b_pos = [
                            d for d in pos_sub if any(bb == bid for bb, _, _ in self.index.doc_to_leaves.get(int(d), []))
                        ]
                        if not b_pos:
                            b_pos = pos_sub[:4]
                        b_gleaves = list(
                            dict.fromkeys(
                                g for d in b_pos for bb, _, g in self.index.doc_to_leaves.get(int(d), []) if bb == bid
                            )
                        )[:2]
                        intra_negs = self._sample_intra_leaf_negs(pos_set, b_gleaves, self.cfg.n_intra_leaf_negs_text, rng)
                        neg_ids = list(dict.fromkeys(intra_negs + base_negs))
                        pos_k = k_t[b_pos]
                        neg_k = k_t[neg_ids]

                        if self.cfg.use_leaf_token_attn and self.text_model.token_cross_attn is not None and tok_item is not None:
                            doc_leaf_ids = []
                            for d in b_pos:
                                matched_l = [ll_i for bb, ll_i, _ in self.index.doc_to_leaves.get(int(d), []) if bb == bid]
                                doc_leaf_ids.append(matched_l[0] if matched_l else int(np.argmax(b_map[bid])))
                            uniq_ls = sorted(set(doc_leaf_ids))
                            l_to_pos = {ll_i: idx for idx, ll_i in enumerate(uniq_ls)}
                            g_cents = self.text_model.leaf_centroids[bid, uniq_ls]
                            h_sp, kt_i, vt_i, sal_i, cm_i, _ = tok_item
                            q_leaves = self.text_model.token_cross_attn.refine_leaf_queries(
                                qb.expand(len(uniq_ls), -1), g_cents, h_sp, kt_i, vt_i, sal_i, cm_i
                            )
                            doc_slots = torch.tensor([l_to_pos[ll_i] for ll_i in doc_leaf_ids], dtype=torch.long, device=self.device)
                            pos_s = (q_leaves[doc_slots] * pos_k).sum(dim=-1) * temp
                            neg_s_mat = torch.mm(q_leaves, neg_k.T) * temp
                            neg_s = torch.logsumexp(neg_s_mat, dim=0) - math.log(len(uniq_ls))
                        else:
                            pos_s = torch.mm(qb, pos_k.T).squeeze(0) * temp
                            neg_s = torch.mm(qb, neg_k.T).squeeze(0) * temp

                        lse_neg = torch.logsumexp(neg_s, dim=0)
                        loss_decoupled = (torch.logaddexp(pos_s, lse_neg.expand_as(pos_s)) - pos_s).mean()
                        loss_lse = torch.logsumexp(torch.cat([pos_s, neg_s], dim=0), dim=0) - torch.logsumexp(pos_s, dim=0)
                        if self.cfg.pos_loss_mode == "decoupled":
                            nce_val = loss_decoupled
                        elif self.cfg.pos_loss_mode == "lse":
                            nce_val = loss_lse
                        else:
                            nce_val = 0.5 * loss_decoupled + 0.5 * loss_lse
                        loss_nce = loss_nce + qw * nce_val
                    valid_count += 1

                if valid_count == 0:
                    continue

                loss = (
                    0.65 * loss_root
                    + 0.50 * (loss_leaf / valid_count)
                    + (loss_nce / valid_count)
                    + anchor_weight * loss_anchor
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.lora_encoder.trainable_parameters()) + list(self.text_model.parameters()), 1.5
                )
                opt.step()
            sched.step()

            if h_pre_val is not None and val_qids is not None and doc_ids is not None and val_qrels is not None:
                v_ndcg = self._eval_text_val(h_pre_val, mask_val, val_qids, doc_ids, val_qrels, beam_branches, beam_leaves)
                if v_ndcg > best_val:
                    best_val = v_ndcg
                    best_lora = self.lora_encoder.lora_state_dict()
                    best_tree = copy.deepcopy(self.text_model.state_dict())

        self.lora_encoder.load_lora_state_dict(best_lora)
        self.text_model.load_state_dict(best_tree)
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        self.mode = "text_e2e"
        cleanup_torch_cache()
        return self

    @torch.no_grad()
    def _score_text_encoded(
        self,
        h_tok: torch.Tensor,
        cls_norm: torch.Tensor,
        raw_mask: torch.Tensor,
        beam_branches: int,
        beam_leaves: int,
        top_k: int = 100,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        self.text_model.eval()
        t_idx = self.index.get_device_tensors(self.device)
        cmask = build_content_mask(raw_mask, prefix_tokens=self.lora_encoder.prefix_tokens)
        _, qb_all, r_logits, tok_cache = self.text_model.compute_branch_queries_and_root_logits(
            cls_norm, h_tok=h_tok, content_mask=cmask
        )
        bsz = cls_norm.shape[0]
        kb = min(beam_branches, self.index.n_branches_actual)
        pw = max(0.0, min(0.08, float(self.text_model.path_weight.item()) * 0.12))
        relax_a = float(torch.sigmoid(self.text_model.relax_logit).item()) * 0.20
        b_leaf_glob = torch.from_numpy(self.index.branch_leaf_global_np.astype(np.int64)).to(self.device)

        out_ids_list: list[np.ndarray] = []
        out_sc_list: list[np.ndarray] = []
        vis_sum = 0.0

        for bi in range(bsz):
            r_b = r_logits[bi]
            r_lp = F.log_softmax(r_b * 12.0, dim=-1)
            top_b = torch.topk(r_b, k=kb).indices
            tok_item = tuple(x[bi] for x in tok_cache) if tok_cache is not None else None
            qb_sel = qb_all[bi, top_b, :]

            l_logits = self.text_model.leaf_logits_selected(top_b, qb_sel, tok_cache_item=tok_item)
            l_lp = F.log_softmax(l_logits * 12.0, dim=-1)
            comb_route = 0.35 * r_b[top_b].unsqueeze(1) + l_logits
            comb_lp = r_lp[top_b].unsqueeze(1) + l_lp
            valid_sel = self.text_model.leaf_valid_mask[top_b]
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

            sc = torch.bmm(lk, q_leaf.unsqueeze(-1)).squeeze(-1)
            if self.cfg.use_hopfield_relax and "leaf_relax" in t_idx and relax_a > 1e-4:
                lr = t_idx["leaf_relax"].index_select(0, sel_g_ids)
                sc = (1.0 - relax_a) * sc + relax_a * torch.bmm(lr, sc.masked_fill(~lm, 0.0).unsqueeze(-1)).squeeze(-1)
            sc = (sc + pw * sel_lp.unsqueeze(1)).masked_fill(~lm, -1e9)

            vis_sum += float(lm.sum().item())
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

        active_pct = 100.0 * (vis_sum / max(1, bsz)) / max(1, self.index.n_docs)
        return out_ids_list, out_sc_list, active_pct

    @torch.no_grad()
    def _eval_text_val(
        self,
        h_pre_val: torch.Tensor,
        mask_val: torch.Tensor,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int,
        beam_leaves: int,
    ) -> float:
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        rankings = {}
        for start in range(0, len(val_qids), 32):
            end = min(len(val_qids), start + 32)
            h_tok, cls_n = self.lora_encoder.forward_from_prefix(
                h_pre_val[start:end].to(self.device), mask_val[start:end].to(self.device)
            )
            ids_l, _, _ = self._score_text_encoded(
                h_tok, cls_n, mask_val[start:end].to(self.device), beam_branches, beam_leaves, top_k=50
            )
            for off, arr in enumerate(ids_l):
                rankings[val_qids[start + off]] = [doc_ids[int(di)] for di in arr]
        return evaluate_full_metrics(rankings, val_qrels, ks=(10,))["nDCG@10"]

    def search_text_batch(
        self,
        queries: list[str],
        beam_branches: int = 8,
        beam_leaves: int = 28,
        top_k: int = 100,
        batch_size: int = 32,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        if self.lora_encoder is None or self.text_model is None:
            raise RuntimeError("search_text_batch requires fit_text_e2e")
        self.lora_encoder.set_lora_train_mode(False)
        self.text_model.eval()
        all_ids: list[np.ndarray] = []
        all_sc: list[np.ndarray] = []
        act_accum = 0.0
        n_total = len(queries)
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                h_tok, cls_n, mask_b = self.lora_encoder.forward_texts(
                    queries[start:end], max_len=self.cfg.max_query_len
                )
                ids_l, sc_l, act_p = self._score_text_encoded(h_tok, cls_n, mask_b, beam_branches, beam_leaves, top_k=top_k)
                all_ids.extend(ids_l)
                all_sc.extend(sc_l)
                act_accum += act_p * (end - start)
        return all_ids, all_sc, act_accum / max(1, n_total)

    def search(
        self,
        query: np.ndarray | str,
        q_text: str | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        beams: tuple[int, ...] | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if self.mode == "text_e2e" and isinstance(query, str):
            ids_l, sc_l, act_p = self.search_text_batch([query], beam_branches=beam_branches, beam_leaves=beam_leaves, top_k=top_k)
            return ids_l[0], sc_l[0], act_p
        if self.mode in ("vector_e2e", "zero_label") and self.vec_model is not None:
            ids, sc, vis = self._query_vector_single(
                np.asarray(query, dtype=np.float32),
                q_text=q_text,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                top_k=top_k,
            )
            return ids, sc, 100.0 * vis / max(1, self.index.n_docs)
        eff_beams = beams if beams is not None else ((beam_branches, beam_leaves) if self.index.depth == 2 else None)
        ids, sc, act_p = self.index.search_packed_cold(
            np.asarray(query, dtype=np.float32),
            beams=eff_beams,
            top_k=top_k,
            device=torch.device("cpu"),
        )
        return ids[0], sc[0], act_p

    def save(self, path: str):
        payload = {
            "config": self.cfg.__dict__,
            "mode": self.mode,
            "val_cal": self.val_cal,
            "repel_anchor": self.repel_anchor,
            "index": self.index.state_dict(),
            "vec_model": self.vec_model.state_dict() if self.vec_model is not None else None,
            "vec_content_addressed": self.vec_model.content_addressed if self.vec_model is not None else False,
            "soft_tree": self.soft_tree.state_dict() if self.soft_tree is not None else None,
            "soft_depth": self.soft_tree.depth if self.soft_tree is not None else None,
            "hop2_bridge": self.hop2_bridge.state_dict() if self.hop2_bridge is not None else None,
            "text_model": self.text_model.state_dict() if self.text_model is not None else None,
            "lora_state": self.lora_encoder.lora_state_dict() if self.lora_encoder is not None else None,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "HTMemEngine":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = HTMemConfig(**payload["config"])
        cfg.device = device
        engine = cls(cfg)
        engine.mode = payload["mode"]
        engine.val_cal = payload["val_cal"]
        engine.repel_anchor = payload["repel_anchor"]
        engine.index = PackedHTMemIndex.from_state_dict(payload["index"])

        if payload["vec_model"] is not None:
            engine.vec_model = VectorE2ETreeModule(
                dim=engine.index.dim,
                n_branches=engine.index.n_branches_actual,
                max_leaves_per_branch=engine.index.max_leaves_per_branch,
                root_protos=engine.index.root_protos_np,
                root_proto_mask=engine.index.root_proto_mask_np,
                leaf_centroids=engine.index.branch_leaf_centroids_np,
                leaf_valid_mask=engine.index.branch_leaf_valid_np,
                n_facets=1 if engine.mode == "zero_label" else cfg.n_facets,
                root_hidden=32 if engine.mode == "zero_label" else cfg.root_hidden,
                aux_hidden=16 if engine.mode == "zero_label" else cfg.aux_hidden,
                branch_hidden=16 if engine.mode == "zero_label" else cfg.branch_hidden,
                content_addressed=payload["vec_content_addressed"],
            )
            engine.vec_model.load_state_dict(payload["vec_model"])
            engine.vec_model.eval()
            engine._vec_cpu_ready = True

        if payload["soft_tree"] is not None:
            d_s = payload["soft_depth"]
            n_int = (1 << d_s) - 1
            engine.soft_tree = AnchoredSoftBinaryTree(
                dim=engine.index.dim,
                depth=d_s,
                init_w=np.zeros((n_int, engine.index.dim), dtype=np.float32),
                init_b=np.zeros(n_int, dtype=np.float32),
                asym_rank=cfg.soft_asym_rank,
            )
            engine.soft_tree.load_state_dict(payload["soft_tree"])
            engine.soft_tree.eval()
            with torch.no_grad():
                k_t = torch.from_numpy(engine.index.doc_keys_np)
                probs = [engine.soft_tree.level_probs(k_t[s : s + 1024], is_query=False).numpy() for s in range(0, engine.index.n_docs, 1024)]
            top_kd = 4 if engine.index.n_docs >= 10000 else 6
            engine.soft_index = SparseSoftLeafIndex.build(np.vstack(probs), top_kd=top_kd, cap_mult=2.6)

        if payload["hop2_bridge"] is not None:
            engine.hop2_bridge = Hop2BridgeMLP(engine.index.dim, hidden=128)
            engine.hop2_bridge.load_state_dict(payload["hop2_bridge"])
            engine.hop2_bridge.eval()

        if payload["text_model"] is not None and payload["lora_state"] is not None:
            engine.lora_encoder = TopKLoRAEncoder(
                model_name=cfg.backbone_name,
                query_prefix=cfg.query_prefix,
                top_k_layers=cfg.top_k_layers,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
                include_ffn=cfg.include_ffn_lora,
                device=engine.device,
            )
            engine.lora_encoder.load_lora_state_dict(payload["lora_state"])
            engine.lora_encoder.set_lora_train_mode(False)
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
            ).to(engine.device)
            engine.text_model.load_state_dict(payload["text_model"])
            engine.text_model.eval()

        return engine
