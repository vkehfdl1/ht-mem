import argparse
import copy
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from ht_mem import (
    HTMemConfig,
    HTMemEngine,
    assert_zero_leakage,
    evaluate_full_metrics,
    filter_leak_free,
    l2_normalize_np,
    scores_to_rankings,
)
from ht_mem.engine import _compute_nce_loss, _mine_frozen_hard_negatives
from ht_mem.lora_encoder import TopKLoRAEncoder
from ht_mem.math_ops import balanced_bounded_leaves, balanced_spherical_kmeans
from ht_mem.neural_modules import PrototypeTokenCrossAttention, ResidualMLPExpert, build_content_mask


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_texts_cached(cache_path: str, texts: list[str], model_name: str, batch_size: int = 128) -> np.ndarray:
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            return arr.astype(np.float32, copy=False)
    dev = str(pick_device())
    model = SentenceTransformer(model_name, device=dev)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, embs)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return embs


def load_multihop_local(cache_dir: str, model_name: str, data_dir: str):
    base = data_dir
    if not base or not os.path.isdir(base):
        raise RuntimeError("Provide --multihop-dir or set MULTIHOP_DATA_DIR to the MultiHop-RAG data directory.")
    corpus = json.load(open(os.path.join(base, "corpus.json")))
    tr_raw = json.load(open(os.path.join(base, "train_1000.json")))
    te_raw = json.load(open(os.path.join(base, "test_300.json")))

    doc_ids = [f"doc_{i:04d}" for i in range(len(corpus))]
    doc_texts = [f"{d.get('title', '')}\n{d.get('body', '')}".strip() for d in corpus]
    doc_set = set(doc_ids)

    tr_qids, tr_qs, tr_qrels = [], [], {}
    for row in tr_raw:
        qid = str(row["qid"])
        golds = [g for g in row.get("gold_doc_ids", []) if g in doc_set]
        if not golds:
            continue
        tr_qids.append(qid)
        tr_qs.append(str(row["query"]))
        tr_qrels[qid] = {g: 1 for g in golds}

    te_qids, te_qs, te_qrels = [], [], {}
    for row in te_raw:
        qid = str(row["qid"])
        golds = [g for g in row.get("gold_doc_ids", []) if g in doc_set]
        if not golds:
            continue
        te_qids.append(qid)
        te_qs.append(str(row["query"]))
        te_qrels[qid] = {g: 1 for g in golds}

    prefix = "Represent this sentence for searching relevant passages: "
    doc_embs = encode_texts_cached(os.path.join(cache_dir, "mh_docs.npy"), doc_texts, model_name)
    tr_embs = encode_texts_cached(
        os.path.join(cache_dir, "mh_tr.npy"), [prefix + q for q in tr_qs], model_name
    )
    te_embs = encode_texts_cached(
        os.path.join(cache_dir, "mh_te.npy"), [prefix + q for q in te_qs], model_name
    )
    return doc_ids, doc_embs, tr_qids, tr_qs, tr_qrels, tr_embs, te_qids, te_qs, te_qrels, te_embs


def load_beir_hf(name: str, short: str, cache_dir: str, model_name: str, max_train_queries: int = 2500):
    c_ds = load_dataset(name, "corpus", split="corpus")
    q_ds = load_dataset(name, "queries", split="queries")
    qr_ds = load_dataset(name + "-qrels")

    doc_ids = [str(r["_id"]) for r in c_ds]
    doc_texts = [f"{r.get('title', '')}\n{r.get('text', '')}".strip() for r in c_ds]
    doc_set = set(doc_ids)
    q_map = {str(r["_id"]): str(r["text"]) for r in q_ds}

    def build_split(split_name: str):
        qrels = {}
        for r in qr_ds[split_name]:
            score = int(r["score"])
            if score <= 0:
                continue
            qid = str(r["query-id"])
            did = str(r["corpus-id"])
            if qid not in q_map or did not in doc_set:
                continue
            qrels.setdefault(qid, {})[did] = score
        qids = sorted(qrels.keys())
        qs = [q_map[q] for q in qids]
        return qids, qs, qrels

    tr_qids, tr_qs, tr_qrels = build_split("train")
    if "validation" in qr_ds:
        va_qids, va_qs, va_qrels = build_split("validation")
        tr_qids = tr_qids + va_qids
        tr_qs = tr_qs + va_qs
        tr_qrels.update(va_qrels)
    te_qids, te_qs, te_qrels = build_split("test")

    if len(tr_qids) > max_train_queries:
        rng = np.random.default_rng(42)
        pick = np.sort(rng.choice(len(tr_qids), size=max_train_queries, replace=False))
        tr_qids = [tr_qids[int(i)] for i in pick]
        tr_qs = [tr_qs[int(i)] for i in pick]
        tr_qrels = {q: tr_qrels[q] for q in tr_qids}

    prefix = "Represent this sentence for searching relevant passages: "
    doc_embs = encode_texts_cached(os.path.join(cache_dir, f"{short}_docs.npy"), doc_texts, model_name, batch_size=256)
    tr_embs = encode_texts_cached(
        os.path.join(cache_dir, f"{short}_tr.npy"), [prefix + q for q in tr_qs], model_name, batch_size=256
    )
    te_embs = encode_texts_cached(
        os.path.join(cache_dir, f"{short}_te.npy"), [prefix + q for q in te_qs], model_name, batch_size=256
    )
    return doc_ids, doc_embs, tr_qids, tr_qs, tr_qrels, tr_embs, te_qids, te_qs, te_qrels, te_embs


def split_train_val(c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(c_qids))
    val_n = max(25, min(200, int(0.15 * len(c_qids))))
    val_idx, fit_idx = perm[:val_n], perm[val_n:]
    fit_qids = [c_qids[int(i)] for i in fit_idx]
    fit_qs = [c_qs[int(i)] for i in fit_idx]
    fit_embs = c_embs[fit_idx]
    fit_pos = [c_pos[int(i)] for i in fit_idx]
    val_qids = [c_qids[int(i)] for i in val_idx]
    val_qs = [c_qs[int(i)] for i in val_idx]
    val_embs = c_embs[val_idx]
    val_pos = [c_pos[int(i)] for i in val_idx]
    val_qrels = {qid: tr_qrels[qid] for qid in val_qids}
    assert_zero_leakage(fit_qids, fit_qs, te_qids, te_qs, val_qids=val_qids, val_texts=val_qs)
    return fit_qids, fit_qs, fit_embs, fit_pos, val_qids, val_qs, val_embs, val_pos, val_qrels


class PrototypeGraphSoftCellIndex:
    def __init__(self, doc_embs: np.ndarray, max_leaf_docs: int = 32, k_graph: int = 16, soft_tau: float = 0.08, seed: int = 42):
        self.doc_keys = l2_normalize_np(doc_embs.astype(np.float32, copy=False))
        self.n_docs, self.dim = self.doc_keys.shape
        self.max_leaf_docs = int(max_leaf_docs)
        self.soft_tau = float(soft_tau)

        if self.n_docs <= 12000:
            non_empty = balanced_bounded_leaves(
                np.arange(self.n_docs, dtype=np.int32),
                self.doc_keys,
                max_leaf_docs=max_leaf_docs,
                seed=seed,
            )
        else:
            n_coarse = max(16, int(round(math.sqrt(self.n_docs / float(max_leaf_docs)))))
            c_labels, _ = balanced_spherical_kmeans(self.doc_keys, n_clusters=n_coarse, n_iters=12, seed=seed)
            non_empty = []
            for ci in range(n_coarse):
                idx = np.where(c_labels == ci)[0].astype(np.int32)
                if len(idx) == 0:
                    continue
                if len(idx) <= max_leaf_docs:
                    non_empty.append(idx)
                else:
                    sub_leaves = balanced_bounded_leaves(
                        idx,
                        self.doc_keys[idx],
                        max_leaf_docs=max_leaf_docs,
                        seed=seed + ci + 1,
                    )
                    non_empty.extend(sub_leaves)
        non_empty = [idx for idx in non_empty if len(idx) > 0]
        self.n_cells = len(non_empty)
        self.cell_centroids = np.stack(
            [l2_normalize_np(self.doc_keys[idx].mean(axis=0, keepdims=True))[0] for idx in non_empty],
            axis=0,
        ).astype(np.float32)

        self.max_cap = max(max_leaf_docs, max(len(idx) for idx in non_empty))
        self.cell_doc_ids = np.full((self.n_cells, self.max_cap), -1, dtype=np.int32)
        self.cell_keys = np.zeros((self.n_cells, self.max_cap, self.dim), dtype=np.float32)
        self.cell_mask = np.zeros((self.n_cells, self.max_cap), dtype=np.bool_)
        self.doc_primary_cell = np.empty(self.n_docs, dtype=np.int32)

        for ci, idx in enumerate(non_empty):
            m = len(idx)
            self.cell_doc_ids[ci, :m] = idx.astype(np.int32)
            self.cell_keys[ci, :m] = self.doc_keys[idx]
            self.cell_mask[ci, :m] = True
            self.doc_primary_cell[idx] = ci

        doc_c_sims = self.doc_keys @ self.cell_centroids.T
        rows = np.arange(self.n_docs)
        s1 = doc_c_sims[rows, self.doc_primary_cell].copy()
        doc_c_sims[rows, self.doc_primary_cell] = -1e9
        self.doc_secondary_cell = np.argmax(doc_c_sims, axis=1).astype(np.int32)
        s2 = doc_c_sims[rows, self.doc_secondary_cell]
        logits = np.stack([s1, s2], axis=1) / self.soft_tau
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        w = ex / np.maximum(1e-8, ex.sum(axis=1, keepdims=True))
        self.doc_soft_w1 = w[:, 0].astype(np.float32)
        self.doc_soft_w2 = w[:, 1].astype(np.float32)

        self.cell_sec_ids = np.zeros((self.n_cells, self.max_cap), dtype=np.int32)
        self.cell_w1 = np.ones((self.n_cells, self.max_cap), dtype=np.float32)
        self.cell_w2 = np.zeros((self.n_cells, self.max_cap), dtype=np.float32)
        for ci, idx in enumerate(non_empty):
            m = len(idx)
            self.cell_sec_ids[ci, :m] = self.doc_secondary_cell[idx]
            self.cell_w1[ci, :m] = self.doc_soft_w1[idx]
            self.cell_w2[ci, :m] = self.doc_soft_w2[idx]

        k_deg = min(int(k_graph), self.n_cells - 1)
        c_sim = self.cell_centroids @ self.cell_centroids.T
        np.fill_diagonal(c_sim, -1e9)
        part = np.argpartition(-c_sim, kth=k_deg - 1, axis=1)[:, :k_deg]
        self.neighbors = np.empty((self.n_cells, k_deg), dtype=np.int32)
        for ci in range(self.n_cells):
            nb = part[ci]
            order = np.argsort(-c_sim[ci, nb])
            self.neighbors[ci] = nb[order]

        self._dev_cache = {}

    def get_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        if key not in self._dev_cache:
            self._dev_cache[key] = {
                "centroids": torch.from_numpy(self.cell_centroids).to(device),
                "cell_keys": torch.from_numpy(self.cell_keys).to(device),
                "cell_doc_ids": torch.from_numpy(self.cell_doc_ids.astype(np.int64)).to(device),
                "cell_mask": torch.from_numpy(self.cell_mask).to(device),
                "cell_sec_ids": torch.from_numpy(self.cell_sec_ids.astype(np.int64)).to(device),
                "cell_w1": torch.from_numpy(self.cell_w1).to(device),
                "cell_w2": torch.from_numpy(self.cell_w2).to(device),
                "neighbors": torch.from_numpy(self.neighbors.astype(np.int64)).to(device),
                "doc_keys": torch.from_numpy(self.doc_keys).to(device),
            }
        return self._dev_cache[key]


class QSPGSoftCellModule(nn.Module):
    def __init__(self, dim: int, root_hidden: int = 64, attn_dim: int = 96, attn_heads: int = 4, tok_proj_rank: int = 48):
        super().__init__()
        self.root_expert = ResidualMLPExpert(dim=dim, hidden=root_hidden, max_norm=0.45, dropout=0.05)
        self.token_cross_attn = PrototypeTokenCrossAttention(
            dim=dim,
            attn_dim=attn_dim,
            n_heads=attn_heads,
            tok_proj_rank=tok_proj_rank,
            max_norm=0.55,
            dropout=0.08,
            use_dynamic_proto=True,
            zero_gate_init=False,
            out_max_norm=0.85,
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32))
        self.steer_alpha_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.soft_blend_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))

    def prepare_query(self, cls_norm: torch.Tensor, h_tok: torch.Tensor, cmask: torch.Tensor):
        q0 = self.root_expert(cls_norm)
        tok_cache = self.token_cross_attn.encode_tokens(h_tok, cmask)
        return q0, tok_cache

    def steer_cells(
        self,
        q0_item: torch.Tensor,
        cell_cents: torch.Tensor,
        nb_cents: torch.Tensor,
        tok_item: tuple,
    ) -> torch.Tensor:
        h_s, kt, vt, sal, cm, _ = tok_item
        n_c = cell_cents.shape[0]
        k_nb = nb_cents.shape[1]
        protos_flat = nb_cents.reshape(n_c * k_nb, -1)
        tok_proto_sims = torch.matmul(h_s, protos_flat.T).view(h_s.shape[0], n_c, k_nb)
        geo_aff = tok_proto_sims.max(dim=-1).values.T.unsqueeze(0)
        q0_psims = torch.matmul(q0_item, protos_flat.T).view(n_c, k_nb)
        p_wts = F.softmax(10.0 * q0_psims, dim=-1)
        dyn_proto = F.normalize(torch.bmm(p_wts.unsqueeze(1), nb_cents).squeeze(1), p=2, dim=-1)
        delta_nb = self.token_cross_attn.attend_node_vectors(
            dyn_proto.unsqueeze(0),
            geo_aff,
            h_s.unsqueeze(0),
            kt.unsqueeze(0),
            vt.unsqueeze(0),
            sal.unsqueeze(0),
            cm.unsqueeze(0),
        ).squeeze(0)
        q_mid = F.normalize(q0_item.unsqueeze(0) + delta_nb, p=2, dim=-1)
        return self.token_cross_attn.refine_leaf_queries(q_mid, cell_cents, h_s, kt, vt, sal, cm)


def train_query_lora_fullscan(
    doc_ids: list[str],
    doc_embs: np.ndarray,
    fit_qs: list[str],
    fit_pos: list[list[int]],
    val_qids: list[str],
    val_qs: list[str],
    val_qrels: dict,
    model_name: str,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 24,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    enc = TopKLoRAEncoder(
        model_name=model_name,
        query_prefix="Represent this sentence for searching relevant passages: ",
        top_k_layers=3,
        rank=12,
        alpha=24.0,
        dropout=0.05,
        device=device,
    )
    h_pre_tr, ids_tr, mask_tr, cls_tr_f = enc.precompute_prefix_states(fit_qs, max_len=96, batch_size=32, return_input_ids=True)
    h_pre_va, ids_va, mask_va, _ = enc.precompute_prefix_states(val_qs, max_len=96, batch_size=32, return_input_ids=True)
    hard_negs = _mine_frozen_hard_negatives(cls_tr_f.numpy(), doc_embs, fit_pos, top_k=64)
    doc_t = torch.from_numpy(doc_embs).to(device)
    log_temp = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(
        [{"params": enc.trainable_parameters(), "lr": 3e-4}, {"params": [log_temp], "lr": 2e-3}],
        weight_decay=1.5e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def eval_val():
        enc.set_lora_train_mode(False)
        q_list = []
        with torch.no_grad():
            for s in range(0, len(val_qs), 32):
                _, cn = enc.forward_from_prefix(
                    h_pre_va[s : s + 32].to(device),
                    mask_va[s : s + 32].to(device),
                    input_ids=ids_va[s : s + 32].to(device) if enc.needs_input_ids else None,
                )
                q_list.append(cn.cpu().numpy())
        qv = np.concatenate(q_list, axis=0)
        sc = qv @ doc_embs.T
        rk = scores_to_rankings(sc, val_qids, doc_ids, top_k=100)
        return float(evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"])

    best_val = eval_val()
    best_state = enc.lora_state_dict()
    pos_sets = [set(p) for p in fit_pos]

    for _ in range(epochs):
        enc.set_lora_train_mode(True)
        perm = rng.permutation(len(fit_qs))
        for start in range(0, len(fit_qs), batch_size):
            b_idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            _, cn = enc.forward_from_prefix(
                h_pre_tr[b_idx].to(device),
                mask_tr[b_idx].to(device),
                input_ids=ids_tr[b_idx].to(device) if enc.needs_input_ids else None,
            )
            cls_f_b = cls_tr_f[b_idx].to(device)
            temp = torch.exp(log_temp).clamp(4.0, 48.0)
            loss_nce = torch.zeros((), device=device)
            cnt = 0
            for bi, qi in enumerate(b_idx):
                pl = fit_pos[int(qi)]
                if not pl:
                    continue
                p_sub = pl if len(pl) <= 8 else [pl[int(x)] for x in rng.choice(len(pl), size=8, replace=False)]
                hp = hard_negs[int(qi)]
                negs = [hp[int(x)] for x in rng.choice(len(hp), size=min(24, len(hp)), replace=False)] if hp else []
                rands = rng.integers(0, len(doc_embs), size=24)
                ps = pos_sets[int(qi)]
                negs.extend([int(r) for r in rands if int(r) not in ps])
                if not negs:
                    continue
                pos_k = doc_t[p_sub]
                neg_k = doc_t[negs]
                q_i = cn[bi]
                p_sc = (pos_k @ q_i) * temp
                n_sc = (neg_k @ q_i) * temp
                lse_neg = torch.logsumexp(n_sc, dim=0)
                loss_nce = loss_nce + F.softplus(lse_neg - p_sc).mean()
                cnt += 1
            if cnt == 0:
                continue
            loss_anchor = (1.0 - (cn * cls_f_b).sum(dim=-1)).mean()
            loss = loss_nce / cnt + 0.20 * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.trainable_parameters(), 1.0)
            opt.step()
        sched.step()
        v = eval_val()
        if v > best_val:
            best_val = v
            best_state = enc.lora_state_dict()

    enc.load_lora_state_dict(best_state)
    enc.set_lora_train_mode(False)
    return enc


def _get_nb_protos(centroids: torch.Tensor, neighbors: torch.Tensor, cell_ids: torch.Tensor, k_proto: int = 6) -> torch.Tensor:
    k_use = min(k_proto - 1, neighbors.shape[1])
    nb_ids = neighbors.index_select(0, cell_ids)[:, :k_use]
    all_ids = torch.cat([cell_ids.unsqueeze(1), nb_ids], dim=1)
    return centroids.index_select(0, all_ids.reshape(-1)).view(cell_ids.shape[0], all_ids.shape[1], -1)


def search_qspg_from_prefix(
    idx: PrototypeGraphSoftCellIndex,
    model: QSPGSoftCellModule,
    enc: TopKLoRAEncoder,
    h_pre: torch.Tensor,
    ids_all: torch.Tensor,
    mask_all: torch.Tensor,
    beam_leaves: int,
    n_seeds: int,
    use_soft_cell: bool,
    device: torch.device,
    top_k: int = 100,
    batch_size: int = 32,
):
    model.to(device).eval()
    enc.set_lora_train_mode(False)
    t = idx.get_tensors(device)
    centroids = t["centroids"]
    neighbors = t["neighbors"]
    cell_keys = t["cell_keys"]
    cell_doc_ids = t["cell_doc_ids"]
    cell_mask = t["cell_mask"]
    cell_sec_ids = t["cell_sec_ids"]
    cell_w1 = t["cell_w1"]
    cell_w2 = t["cell_w2"]

    alpha_steer = float(torch.sigmoid(model.steer_alpha_logit).item())
    soft_blend = float(torch.sigmoid(model.soft_blend_logit).item()) if use_soft_cell else 0.0

    out_ids, out_frontier_sets = [], []
    vis_sum = 0.0
    k_sel = min(beam_leaves, idx.n_cells)
    k_seed = min(n_seeds, idx.n_cells)
    n_q = h_pre.shape[0]

    with torch.no_grad():
        for start in range(0, n_q, batch_size):
            h_tok, cls_norm = enc.forward_from_prefix(
                h_pre[start : start + batch_size].to(device),
                mask_all[start : start + batch_size].to(device),
                input_ids=ids_all[start : start + batch_size].to(device) if enc.needs_input_ids else None,
            )
            cmask = build_content_mask(mask_all[start : start + batch_size].to(device), prefix_tokens=enc.prefix_tokens)
            q0_b, tok_b = model.prepare_query(cls_norm, h_tok, cmask)
            base_c_scores = q0_b @ centroids.T

            for bi in range(q0_b.shape[0]):
                tok_item = tuple(x[bi] for x in tok_b)
                s0 = base_c_scores[bi]
                seed_ids = torch.topk(s0, k=k_seed).indices
                seed_nb_p = _get_nb_protos(centroids, neighbors, seed_ids)
                q_seeds = model.steer_cells(q0_b[bi], centroids.index_select(0, seed_ids), seed_nb_p, tok_item)

                nb_ids = neighbors.index_select(0, seed_ids)
                nb_cents = centroids.index_select(0, nb_ids.reshape(-1)).view(k_seed, nb_ids.shape[1], -1)
                nb_steered = torch.bmm(nb_cents, q_seeds.unsqueeze(-1)).squeeze(-1)

                frontier_steered = torch.full((idx.n_cells,), -1e9, device=device, dtype=s0.dtype)
                frontier_steered.scatter_reduce_(0, nb_ids.reshape(-1), nb_steered.reshape(-1), reduce="amax", include_self=True)
                seed_self = (centroids.index_select(0, seed_ids) * q_seeds).sum(dim=-1)
                frontier_steered.scatter_reduce_(0, seed_ids, seed_self, reduce="amax", include_self=True)

                has_steered = frontier_steered > -1e8
                comb = torch.where(has_steered, (1.0 - alpha_steer) * s0 + alpha_steer * frontier_steered, s0)
                sel_cells = torch.topk(comb, k=k_sel).indices

                sel_nb_p = _get_nb_protos(centroids, neighbors, sel_cells)
                q_sel = model.steer_cells(q0_b[bi], centroids.index_select(0, sel_cells), sel_nb_p, tok_item)

                lk = cell_keys.index_select(0, sel_cells)
                ld = cell_doc_ids.index_select(0, sel_cells)
                lm = cell_mask.index_select(0, sel_cells)
                sc_primary = torch.bmm(lk, q_sel.unsqueeze(-1)).squeeze(-1)

                if use_soft_cell:
                    q_lookup = torch.full((idx.n_cells,), -1, device=device, dtype=torch.long)
                    all_steered_ids = torch.cat([seed_ids, sel_cells], dim=0)
                    all_steered_q = torch.cat([q_seeds, q_sel], dim=0)
                    q_lookup[all_steered_ids] = torch.arange(all_steered_ids.shape[0], device=device)

                    sec_ids = cell_sec_ids.index_select(0, sel_cells)
                    sec_pos = q_lookup[sec_ids]
                    has_sec = (sec_pos >= 0) & lm
                    safe_pos = sec_pos.clamp(min=0)
                    q_sec = all_steered_q.index_select(0, safe_pos.reshape(-1)).view_as(lk)
                    sc_sec = (lk * q_sec).sum(dim=-1)

                    w1 = cell_w1.index_select(0, sel_cells)
                    w2 = cell_w2.index_select(0, sel_cells)
                    soft_sc = w1 * sc_primary + w2 * sc_sec
                    blended = (1.0 - soft_blend) * sc_primary + soft_blend * soft_sc
                    sc = torch.where(has_sec, blended, sc_primary)
                else:
                    sc = sc_primary

                sc = sc.masked_fill(~lm, -1e9)
                vis_sum += float(lm.sum().item())
                flat_sc = sc.reshape(-1)
                flat_ids = ld.reshape(-1)
                tk = min(top_k, int(lm.sum().item()))
                top_idx = torch.topk(flat_sc, k=tk).indices
                out_ids.append(flat_ids.index_select(0, top_idx).cpu().numpy())
                out_frontier_sets.append(set(flat_ids[lm.reshape(-1)].cpu().numpy().tolist()))

    act_pct = 100.0 * (vis_sum / max(1, n_q)) / float(idx.n_docs)
    return out_ids, out_frontier_sets, act_pct


def search_qspg_batch(
    idx: PrototypeGraphSoftCellIndex,
    model: QSPGSoftCellModule,
    enc: TopKLoRAEncoder,
    q_texts: list[str],
    beam_leaves: int,
    n_seeds: int,
    use_soft_cell: bool,
    device: torch.device,
    top_k: int = 100,
    batch_size: int = 32,
):
    h_pre, ids_all, mask_all, _ = enc.precompute_prefix_states(q_texts, max_len=96, batch_size=batch_size, return_input_ids=True)
    return search_qspg_from_prefix(idx, model, enc, h_pre, ids_all, mask_all, beam_leaves, n_seeds, use_soft_cell, device, top_k=top_k, batch_size=batch_size)


def time_qspg_cpu_1q(
    idx: PrototypeGraphSoftCellIndex,
    model: QSPGSoftCellModule,
    enc: TopKLoRAEncoder,
    q_texts: list[str],
    beam_leaves: int,
    n_seeds: int,
    use_soft_cell: bool,
    n_queries: int = 50,
) -> float:
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    model_cpu = copy.deepcopy(model).to(cpu).eval()
    enc_dev = enc.device
    h_pre, ids_all, mask_all, _ = enc.precompute_prefix_states(q_texts[:n_queries], max_len=96, batch_size=32, return_input_ids=True)
    with torch.no_grad():
        h_tok, cls_norm = enc.forward_from_prefix(
            h_pre.to(enc_dev),
            mask_all.to(enc_dev),
            input_ids=ids_all.to(enc_dev) if enc.needs_input_ids else None,
        )
    h_tok = h_tok.to(cpu)
    cls_norm = cls_norm.to(cpu)
    mask_cpu = mask_all.to(cpu)
    t = idx.get_tensors(cpu)
    centroids = t["centroids"]
    neighbors = t["neighbors"]
    cell_keys = t["cell_keys"]
    cell_doc_ids = t["cell_doc_ids"]
    cell_mask = t["cell_mask"]
    cell_sec_ids = t["cell_sec_ids"]
    cell_w1 = t["cell_w1"]
    cell_w2 = t["cell_w2"]
    alpha_steer = float(torch.sigmoid(model_cpu.steer_alpha_logit).item())
    soft_blend = float(torch.sigmoid(model_cpu.soft_blend_logit).item()) if use_soft_cell else 0.0
    k_sel = min(beam_leaves, idx.n_cells)
    k_seed = min(n_seeds, idx.n_cells)

    def run_one(bi: int):
        cm = build_content_mask(mask_cpu[bi : bi + 1], prefix_tokens=enc.prefix_tokens)
        q0_b, tok_b = model_cpu.prepare_query(cls_norm[bi : bi + 1], h_tok[bi : bi + 1], cm)
        tok_item = tuple(x[0] for x in tok_b)
        s0 = (q0_b @ centroids.T)[0]
        seed_ids = torch.topk(s0, k=k_seed).indices
        q_seeds = model_cpu.steer_cells(q0_b[0], centroids.index_select(0, seed_ids), _get_nb_protos(centroids, neighbors, seed_ids), tok_item)
        nb_ids = neighbors.index_select(0, seed_ids)
        nb_cents = centroids.index_select(0, nb_ids.reshape(-1)).view(k_seed, nb_ids.shape[1], -1)
        nb_steered = torch.bmm(nb_cents, q_seeds.unsqueeze(-1)).squeeze(-1)
        frontier_steered = torch.full((idx.n_cells,), -1e9, dtype=s0.dtype)
        frontier_steered.scatter_reduce_(0, nb_ids.reshape(-1), nb_steered.reshape(-1), reduce="amax", include_self=True)
        seed_self = (centroids.index_select(0, seed_ids) * q_seeds).sum(dim=-1)
        frontier_steered.scatter_reduce_(0, seed_ids, seed_self, reduce="amax", include_self=True)
        has_steered = frontier_steered > -1e8
        comb = torch.where(has_steered, (1.0 - alpha_steer) * s0 + alpha_steer * frontier_steered, s0)
        sel_cells = torch.topk(comb, k=k_sel).indices
        q_sel = model_cpu.steer_cells(q0_b[0], centroids.index_select(0, sel_cells), _get_nb_protos(centroids, neighbors, sel_cells), tok_item)
        lk = cell_keys.index_select(0, sel_cells)
        lm = cell_mask.index_select(0, sel_cells)
        sc_primary = torch.bmm(lk, q_sel.unsqueeze(-1)).squeeze(-1)
        if use_soft_cell:
            q_lookup = torch.full((idx.n_cells,), -1, dtype=torch.long)
            all_ids = torch.cat([seed_ids, sel_cells], dim=0)
            all_q = torch.cat([q_seeds, q_sel], dim=0)
            q_lookup[all_ids] = torch.arange(all_ids.shape[0])
            sec_ids = cell_sec_ids.index_select(0, sel_cells)
            sec_pos = q_lookup[sec_ids]
            has_sec = (sec_pos >= 0) & lm
            q_sec = all_q.index_select(0, sec_pos.clamp(min=0).reshape(-1)).view_as(lk)
            sc_sec = (lk * q_sec).sum(dim=-1)
            w1 = cell_w1.index_select(0, sel_cells)
            w2 = cell_w2.index_select(0, sel_cells)
            sc = torch.where(has_sec, (1.0 - soft_blend) * sc_primary + soft_blend * (w1 * sc_primary + w2 * sc_sec), sc_primary)
        else:
            sc = sc_primary
        sc = sc.masked_fill(~lm, -1e9).reshape(-1)
        _ = torch.topk(sc, k=min(100, sc.shape[0]))

    with torch.no_grad():
        for i in range(min(5, len(h_tok))):
            run_one(i)
        t0 = time.perf_counter()
        n_run = min(n_queries, len(h_tok))
        for i in range(n_run):
            run_one(i)
        dt = (time.perf_counter() - t0) * 1000.0 / max(1, n_run)
    return dt


def time_htmem_tree_cpu_1q(eng: HTMemEngine, q_texts: list[str], beam_b: int, beam_l: int, n_queries: int = 50) -> float:
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    enc_dev = eng.device
    h_pre, ids_all, mask_all, _ = eng.lora_encoder.precompute_prefix_states(
        q_texts[:n_queries], max_len=eng.cfg.max_query_len, batch_size=32, return_input_ids=True
    )
    with torch.no_grad():
        h_tok, cls_norm = eng.lora_encoder.forward_from_prefix(
            h_pre.to(enc_dev),
            mask_all.to(enc_dev),
            input_ids=ids_all.to(enc_dev) if eng.lora_encoder.needs_input_ids else None,
        )
    old_tdev = eng.tree_device
    eng.tree_device = cpu
    eng.text_model.to(cpu).eval()
    h_tok_c = h_tok.to(cpu)
    cls_c = cls_norm.to(cpu)
    mask_c = mask_all.to(cpu)
    with torch.no_grad():
        for i in range(min(5, len(h_tok_c))):
            eng._score_text_encoded(h_tok_c[i : i + 1], cls_c[i : i + 1], mask_c[i : i + 1], beam_b, beam_l, top_k=100)
        t0 = time.perf_counter()
        n_run = min(n_queries, len(h_tok_c))
        for i in range(n_run):
            eng._score_text_encoded(h_tok_c[i : i + 1], cls_c[i : i + 1], mask_c[i : i + 1], beam_b, beam_l, top_k=100)
        dt = (time.perf_counter() - t0) * 1000.0 / max(1, n_run)
    eng.tree_device = old_tdev
    eng.text_model.to(old_tdev)
    return dt


def train_qspg(
    idx: PrototypeGraphSoftCellIndex,
    doc_ids: list[str],
    fit_qs: list[str],
    fit_pos: list[list[int]],
    val_qids: list[str],
    val_qs: list[str],
    val_qrels: dict,
    model_name: str,
    beam_leaves: int,
    n_seeds: int,
    use_soft_cell: bool,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 24,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    enc = TopKLoRAEncoder(
        model_name=model_name,
        query_prefix="Represent this sentence for searching relevant passages: ",
        top_k_layers=3,
        rank=12,
        alpha=24.0,
        dropout=0.05,
        device=device,
    )
    h_pre_tr, ids_tr, mask_tr, cls_tr_f = enc.precompute_prefix_states(fit_qs, max_len=96, batch_size=32, return_input_ids=True)
    h_pre_va, ids_va, mask_va, _ = enc.precompute_prefix_states(val_qs, max_len=96, batch_size=32, return_input_ids=True)
    hard_negs = _mine_frozen_hard_negatives(cls_tr_f.numpy(), idx.doc_keys, fit_pos, top_k=64)

    model = QSPGSoftCellModule(dim=idx.dim).to(device)
    t = idx.get_tensors(device)
    centroids = t["centroids"]
    neighbors = t["neighbors"]
    doc_keys_t = t["doc_keys"]

    opt = torch.optim.AdamW(
        [{"params": enc.trainable_parameters(), "lr": 3e-4}, {"params": model.parameters(), "lr": 2e-3}],
        weight_decay=1.5e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def eval_val():
        v_ids, _, _ = search_qspg_from_prefix(idx, model, enc, h_pre_va, ids_va, mask_va, beam_leaves, n_seeds, use_soft_cell, device, top_k=100)
        rk = {val_qids[i]: [doc_ids[int(di)] for di in v_ids[i] if int(di) >= 0] for i in range(len(val_qids))}
        return float(evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"])

    best_val = eval_val()
    best_lora = enc.lora_state_dict()
    best_model = copy.deepcopy(model.state_dict())
    pos_sets = [set(p) for p in fit_pos]

    for _ in range(epochs):
        enc.set_lora_train_mode(True)
        model.train()
        perm = rng.permutation(len(fit_qs))
        for start in range(0, len(fit_qs), batch_size):
            b_idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            h_tok, cls_norm = enc.forward_from_prefix(
                h_pre_tr[b_idx].to(device),
                mask_tr[b_idx].to(device),
                input_ids=ids_tr[b_idx].to(device) if enc.needs_input_ids else None,
            )
            cls_f_b = cls_tr_f[b_idx].to(device)
            cmask = build_content_mask(mask_tr[b_idx].to(device), prefix_tokens=enc.prefix_tokens)
            q0_b, tok_b = model.prepare_query(cls_norm, h_tok, cmask)
            temp = torch.exp(model.log_temp).clamp(4.0, 48.0)
            soft_blend = torch.sigmoid(model.soft_blend_logit) if use_soft_cell else None

            base_c_logits = (q0_b @ centroids.T) * temp
            loss_route = torch.zeros((), device=device)
            loss_nce = torch.zeros((), device=device)
            cnt = 0

            for bi, qi_raw in enumerate(b_idx):
                qi = int(qi_raw)
                pl = fit_pos[qi]
                if not pl:
                    continue
                p_sub = pl if len(pl) <= 8 else [pl[int(x)] for x in rng.choice(len(pl), size=8, replace=False)]
                p_c1 = [int(idx.doc_primary_cell[d]) for d in p_sub]
                p_c2 = [int(idx.doc_secondary_cell[d]) for d in p_sub]

                uniq_c1 = sorted(set(p_c1))
                pos_cells_u = sorted(set(p_c1 + (p_c2 if use_soft_cell else [])))
                c_target = torch.zeros(idx.n_cells, device=device)
                for c in p_c1:
                    c_target[c] += 1.0
                c_target = c_target / c_target.sum().clamp(min=1e-8)
                loss_route = loss_route - (c_target * F.log_softmax(base_c_logits[bi], dim=-1)).sum()

                tok_item = tuple(x[bi] for x in tok_b)
                hp = hard_negs[qi]
                negs = [hp[int(x)] for x in rng.choice(len(hp), size=min(24, len(hp)), replace=False)] if hp else []
                ps = pos_sets[qi]
                rands = rng.integers(0, idx.n_docs, size=24)
                negs.extend([int(r) for r in rands if int(r) not in ps])
                if not negs:
                    continue

                neg_k = doc_keys_t[negs]
                c_tensor = torch.tensor(pos_cells_u, device=device, dtype=torch.long)
                nb_p = _get_nb_protos(centroids, neighbors, c_tensor)
                q_cells = model.steer_cells(q0_b[bi], centroids.index_select(0, c_tensor), nb_p, tok_item)
                c_to_pos = {c: i for i, c in enumerate(pos_cells_u)}

                p_scores = []
                for di, c1, c2 in zip(p_sub, p_c1, p_c2):
                    dk = doc_keys_t[di]
                    q1 = q_cells[c_to_pos[c1]]
                    s1 = (dk * q1).sum()
                    if use_soft_cell and soft_blend is not None:
                        q2 = q_cells[c_to_pos[c2]]
                        s2 = (dk * q2).sum()
                        w1 = float(idx.doc_soft_w1[di])
                        w2 = float(idx.doc_soft_w2[di])
                        s = (1.0 - soft_blend) * s1 + soft_blend * (w1 * s1 + w2 * s2)
                    else:
                        s = s1
                    p_scores.append(s)

                pos_s = torch.stack(p_scores) * temp
                c1_slots = torch.tensor([c_to_pos[c] for c in uniq_c1], device=device, dtype=torch.long)
                q_c1 = q_cells.index_select(0, c1_slots)
                neg_s_mat = torch.mm(q_c1, neg_k.T) * temp
                neg_s = torch.logsumexp(neg_s_mat, dim=0) - math.log(len(uniq_c1))
                loss_nce = loss_nce + _compute_nce_loss(pos_s, neg_s, "hybrid")
                cnt += 1

            if cnt == 0:
                continue
            loss_anchor = (1.0 - (cls_norm * cls_f_b).sum(dim=-1)).mean() + 0.35 * (
                1.0 - (q0_b * cls_f_b).sum(dim=-1)
            ).mean()
            loss = (loss_nce / cnt) + 0.35 * (loss_route / cnt) + 0.20 * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.trainable_parameters()) + list(model.parameters()), 1.0)
            opt.step()
        sched.step()
        v = eval_val()
        if v > best_val:
            best_val = v
            best_lora = enc.lora_state_dict()
            best_model = copy.deepcopy(model.state_dict())

    enc.load_lora_state_dict(best_lora)
    model.load_state_dict(best_model)
    enc.set_lora_train_mode(False)
    model.eval()
    return enc, model


def compute_gold_in_beam(frontier_sets: list[set[int]], te_qids: list[str], te_qrels: dict, doc_map: dict[str, int]) -> float:
    hits, total = 0, 0
    for i, qid in enumerate(te_qids):
        fset = frontier_sets[i]
        for did in te_qrels[qid]:
            if did in doc_map:
                total += 1
                if doc_map[did] in fset:
                    hits += 1
    return 100.0 * hits / max(1, total)


def run_suite(
    title: str,
    doc_ids: list[str],
    doc_embs: np.ndarray,
    tr_qids: list[str],
    tr_qs: list[str],
    tr_qrels: dict,
    tr_embs: np.ndarray,
    te_qids: list[str],
    te_qs: list[str],
    te_qrels: dict,
    te_embs: np.ndarray,
    n_branches: int,
    beam_b: int,
    beam_l: int,
    n_seeds: int,
    model_name: str,
    epochs: int = 12,
):
    device = pick_device()
    doc_map = {d: i for i, d in enumerate(doc_ids)}
    c_qids, c_qs, c_embs, c_pos, _ = filter_leak_free(tr_qids, tr_qs, tr_embs, tr_qrels, te_qids, te_qs, doc_map)
    _, fit_qs, _, fit_pos, val_qids, val_qs, _, val_pos, val_qrels = split_train_val(
        c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs, seed=42
    )
    print(f"\n================ {title} (N={len(doc_ids)}, fit={len(fit_qs)}, val={len(val_qs)}, test={len(te_qids)}, beam_l={beam_l}) ================")

    m_frozen = evaluate_full_metrics(scores_to_rankings(te_embs @ doc_embs.T, te_qids, doc_ids, top_k=100), te_qrels)
    torch.set_num_threads(4)
    dt_full = torch.from_numpy(doc_embs)
    qt_full = torch.from_numpy(te_embs[:50])
    t0 = time.perf_counter()
    for i in range(len(qt_full)):
        _ = torch.topk(dt_full @ qt_full[i], k=min(100, len(doc_ids)))
    full_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(qt_full))

    ql_enc = train_query_lora_fullscan(
        doc_ids, doc_embs, fit_qs, fit_pos, val_qids, val_qs, val_qrels, model_name, device, epochs=epochs
    )
    h_te, ids_te, mask_te, _ = ql_enc.precompute_prefix_states(te_qs, max_len=96, batch_size=32, return_input_ids=True)
    ql_q = []
    with torch.no_grad():
        for s in range(0, len(te_qs), 32):
            _, cn = ql_enc.forward_from_prefix(
                h_te[s : s + 32].to(device),
                mask_te[s : s + 32].to(device),
                input_ids=ids_te[s : s + 32].to(device) if ql_enc.needs_input_ids else None,
            )
            ql_q.append(cn.cpu().numpy())
    ql_q = np.concatenate(ql_q, axis=0)
    m_ql = evaluate_full_metrics(scores_to_rankings(ql_q @ doc_embs.T, te_qids, doc_ids, top_k=100), te_qrels)
    ql_params = sum(p.numel() for p in ql_enc.trainable_parameters())

    cfg = HTMemConfig(
        backbone_name=model_name,
        depth=2,
        n_branches=n_branches,
        max_leaf_docs=32,
        top_k_layers=3,
        lora_rank=12,
        lora_alpha=24.0,
        own_leaf_neg_scoring=False,
        saturation_val_threshold=1.0,
        seed=42,
    )
    eng = HTMemEngine(cfg).fit_index(doc_embs)
    eng.fit_text_e2e(
        fit_qs,
        fit_pos,
        val_q_texts=val_qs,
        val_pos_lists=val_pos,
        val_qids=val_qids,
        doc_ids=doc_ids,
        val_qrels=val_qrels,
        beam_branches=beam_b,
        beam_leaves=beam_l,
        epochs=epochs,
        batch_size=24,
        saturation_val_threshold=1.0,
    )
    tree_ids, _, tree_act = eng.search_text_batch(te_qs, beam_branches=beam_b, beam_leaves=beam_l, top_k=100, batch_size=32)
    rk_tree = {te_qids[i]: [doc_ids[int(di)] for di in tree_ids[i] if int(di) >= 0] for i in range(len(te_qids))}
    m_tree = evaluate_full_metrics(rk_tree, te_qrels)
    tree_ms = time_htmem_tree_cpu_1q(eng, te_qs, beam_b, beam_l, n_queries=50)
    tree_params = eng.parameter_count()

    g_idx = PrototypeGraphSoftCellIndex(doc_embs, max_leaf_docs=32, k_graph=16, soft_tau=0.08, seed=42)
    qspg_h_enc, qspg_h_mod = train_qspg(
        g_idx, doc_ids, fit_qs, fit_pos, val_qids, val_qs, val_qrels, model_name, beam_l, n_seeds, False, device, epochs=epochs
    )
    gh_ids, gh_front, gh_act = search_qspg_batch(g_idx, qspg_h_mod, qspg_h_enc, te_qs, beam_l, n_seeds, False, device, top_k=100)
    rk_gh = {te_qids[i]: [doc_ids[int(di)] for di in gh_ids[i] if int(di) >= 0] for i in range(len(te_qids))}
    m_gh = evaluate_full_metrics(rk_gh, te_qrels)
    gh_gib = compute_gold_in_beam(gh_front, te_qids, te_qrels, doc_map)
    gh_ms = time_qspg_cpu_1q(g_idx, qspg_h_mod, qspg_h_enc, te_qs, beam_l, n_seeds, False, n_queries=50)
    gh_params = sum(p.numel() for p in qspg_h_enc.trainable_parameters()) + sum(p.numel() for p in qspg_h_mod.parameters())

    qspg_s_enc, qspg_s_mod = train_qspg(
        g_idx, doc_ids, fit_qs, fit_pos, val_qids, val_qs, val_qrels, model_name, beam_l, n_seeds, True, device, epochs=epochs
    )
    gs_ids, gs_front, gs_act = search_qspg_batch(g_idx, qspg_s_mod, qspg_s_enc, te_qs, beam_l, n_seeds, True, device, top_k=100)
    rk_gs = {te_qids[i]: [doc_ids[int(di)] for di in gs_ids[i] if int(di) >= 0] for i in range(len(te_qids))}
    m_gs = evaluate_full_metrics(rk_gs, te_qrels)
    gs_gib = compute_gold_in_beam(gs_front, te_qids, te_qrels, doc_map)
    gs_ms = time_qspg_cpu_1q(g_idx, qspg_s_mod, qspg_s_enc, te_qs, beam_l, n_seeds, True, n_queries=50)
    gs_params = sum(p.numel() for p in qspg_s_enc.trainable_parameters()) + sum(p.numel() for p in qspg_s_mod.parameters())

    rows = [
        ("Frozen Dense 100%", 0, 100.0, m_frozen, 100.0, full_ms),
        ("Query-LoRA 100%", ql_params, 100.0, m_ql, 100.0, full_ms),
        ("HT-MEM v4.2.1 Tree", tree_params, tree_act, m_tree, float("nan"), tree_ms),
        ("QSPG Hard-Cell (r=1)", gh_params, gh_act, m_gh, gh_gib, gh_ms),
        ("QSPG + Soft-Cell (r=2)", gs_params, gs_act, m_gs, gs_gib, gs_ms),
    ]
    print(f"{'Method':24s} | {'Params':>7s} | {'Act%':>6s} | {'nDCG@10':>8s} | {'MRR@10':>8s} | {'R@10':>8s} | {'R@20':>8s} | {'GiB%':>6s} | {'idx1q':>7s}")
    print("-" * 104)
    for name, prm, act, m, gib, ms in rows:
        gib_s = f"{gib:5.1f}%" if not math.isnan(gib) else "   -  "
        print(
            f"{name:24s} | {prm/1e3:6.1f}K | {act:5.1f}% | {m['nDCG@10']:8.4f} | {m['MRR@10']:8.4f} | "
            f"{m['Recall@10']:8.4f} | {m['Recall@20']:8.4f} | {gib_s} | {ms:5.2f}ms"
        )
    return {
        "suite": title,
        "n_docs": len(doc_ids),
        "n_cells": g_idx.n_cells,
        "results": {
            name: {
                "params": int(prm),
                "act_pct": round(float(act), 2),
                "nDCG@10": round(float(m["nDCG@10"]), 4),
                "MRR@10": round(float(m["MRR@10"]), 4),
                "Recall@10": round(float(m["Recall@10"]), 4),
                "Recall@20": round(float(m["Recall@20"]), 4),
                "gold_in_beam_pct": None if math.isnan(gib) else round(float(gib), 2),
                "idx_1q_ms": round(float(ms), 2),
            }
            for name, prm, act, m, gib, ms in rows
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", nargs="+", default=["multihop", "nfcorpus", "fiqa"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--multihop-dir", type=str, default=os.environ.get("MULTIHOP_DATA_DIR", ""))
    parser.add_argument("--cache-dir", type=str, default="emb_cache")
    parser.add_argument("--out", type=str, default="qspg_results.json")
    args = parser.parse_args()

    model_name = "BAAI/bge-small-en-v1.5"
    cache_dir = args.cache_dir
    all_out = []

    if "multihop" in args.suites:
        data = load_multihop_local(cache_dir, model_name, args.multihop_dir)
        all_out.append(run_suite("MultiHop-RAG (609d)", *data, n_branches=4, beam_b=3, beam_l=6, n_seeds=4, model_name=model_name, epochs=args.epochs))

    if "nfcorpus" in args.suites:
        data = load_beir_hf("BeIR/nfcorpus", "nfcorpus", cache_dir, model_name)
        all_out.append(run_suite("BeIR/NFCorpus (3.6k)", *data, n_branches=8, beam_b=4, beam_l=20, n_seeds=10, model_name=model_name, epochs=args.epochs))

    if "fiqa" in args.suites:
        data = load_beir_hf("BeIR/fiqa", "fiqa", cache_dir, model_name, max_train_queries=2000)
        all_out.append(run_suite("BeIR/FiQA (57.6k)", *data, n_branches=24, beam_b=6, beam_l=40, n_seeds=16, model_name=model_name, epochs=args.epochs))

    with open(args.out, "w") as f:
        json.dump(all_out, f, indent=2)
    print("\nSaved results to", args.out)


if __name__ == "__main__":
    main()
