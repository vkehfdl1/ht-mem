import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from .config import HTMemConfig
from .lora_encoder import TopKLoRAEncoder
from .math_ops import cleanup_torch_cache, resolve_device
from .metrics import evaluate_full_metrics
from .neural_modules import ContentAddressedTextTreeModule, build_content_mask
from .packed_index import PackedHTMemIndex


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
            seed=self.cfg.seed,
        )

        self.lora_encoder: TopKLoRAEncoder | None = None
        self.text_model: ContentAddressedTextTreeModule | None = None

    def fit_index(self, doc_embs: np.ndarray) -> "HTMemEngine":
        self.index.build(doc_embs)
        self.mode = "cold"
        return self

    def fit_zero_label(self, span_mean_embs: np.ndarray, focal_beta: float = 0.25) -> "HTMemEngine":
        if self.index.doc_keys_np is None:
            raise RuntimeError("fit_zero_label requires a built index")
        if focal_beta > 0.0:
            self.index.apply_focal_span_keys(span_mean_embs, beta=focal_beta)
        self.mode = "zero_label"
        return self

    def add_document(self, doc_emb: np.ndarray) -> int:
        doc_id = self.index.add_document(doc_emb)
        if self.text_model is not None and self.index.branch_leaf_centroids_np is not None:
            self.text_model.leaf_centroids = torch.tensor(
                self.index.branch_leaf_centroids_np, dtype=torch.float32, device=self.device
            )
            self.text_model.leaf_valid_mask = torch.tensor(
                self.index.branch_leaf_valid_np, dtype=torch.bool, device=self.device
            )
        return doc_id

    def parameter_count(self) -> int:
        total = 0
        if self.lora_encoder is not None:
            total += self.lora_encoder.count_trainable_params()
        if self.text_model is not None:
            total += sum(p.numel() for p in self.text_model.parameters() if p.requires_grad)
        return total

    def _compute_branch_leaf_targets(
        self,
        pos_list: list[int],
        n_branches: int,
        max_l: int,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        b_counts = np.zeros(n_branches, dtype=np.float32)
        l_counts: dict[int, np.ndarray] = {}
        for di in pos_list[:24]:
            for b_id, loc_l, _ in self.index.doc_to_leaves.get(int(di), []):
                b_counts[b_id] = 1.0
                if b_id not in l_counts:
                    l_counts[b_id] = np.zeros(max_l, dtype=np.float32)
                l_counts[b_id][loc_l] = 1.0
        b_s = b_counts.sum()
        if b_s > 1e-8:
            b_counts /= b_s
        for b_id, vec in l_counts.items():
            vs = vec.sum()
            if vs > 1e-8:
                vec /= vs
        return b_counts, l_counts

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
        pos_sets = [set(p) for p in train_pos_lists]
        for qi in range(n_tr):
            bw, lw_map = self._compute_branch_leaf_targets(train_pos_lists[qi], nb, max_l)
            b_targets_np[qi] = bw
            l_targets_all.append(lw_map)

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
                    top_b_list = list(b_map.keys())
                    n_pos_b = len(top_b_list)

                    h_pool = hard_negs_tr[qi_raw]
                    if len(h_pool) > self.cfg.n_hard_neg:
                        h_negs = [h_pool[int(x)] for x in rng.choice(len(h_pool), size=self.cfg.n_hard_neg, replace=False)]
                    else:
                        h_negs = list(h_pool)
                    r_negs = [
                        int(x) for x in rng.integers(0, self.index.n_docs, size=self.cfg.n_rand_neg) if int(x) not in pos_set
                    ]
                    base_negs = list(dict.fromkeys(h_negs + r_negs))
                    if not base_negs:
                        continue

                    for bid in top_b_list:
                        qb = qb_all[bi : bi + 1, bid, :]
                        ll = self.text_model.leaf_logits_for_branch(bid, qb, tok_cache_item=tok_item).squeeze(0)
                        lt = torch.from_numpy(b_map[bid]).to(self.device)
                        loss_leaf = loss_leaf - (lt * F.log_softmax(ll * temp, dim=-1)).sum() / n_pos_b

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
                        intra_negs = self._sample_intra_leaf_negs(pos_set, b_gleaves, self.cfg.n_intra_leaf_negs, rng)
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
                        loss_nce = loss_nce + nce_val / n_pos_b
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
        beam_branches: int = 8,
        beam_leaves: int = 28,
        beams: tuple[int, ...] | None = None,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if self.mode == "text_e2e" and isinstance(query, str):
            ids_l, sc_l, act_p = self.search_text_batch(
                [query], beam_branches=beam_branches, beam_leaves=beam_leaves, top_k=top_k
            )
            return ids_l[0], sc_l[0], act_p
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
            "index": self.index.state_dict(),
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
        engine.index = PackedHTMemIndex.from_state_dict(payload["index"])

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
