from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .lora_encoder import TopKLoRAEncoder
from .math_ops import l2_normalize_np


@dataclass
class QueryTunerConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "auto"
    top_k_layers: int = 9
    rank: int = 12
    alpha: float = 24.0
    dropout: float = 0.08
    negative_strategy: str = "mix_4qhard_4kmeans"
    n_mined_negatives: int = 8
    n_random_negatives: int = 56
    target_cluster_size: int = 32
    kmeans_iters: int = 20
    nv_margin_ratio: float = 0.95
    query_hard_pool_size: int = 64
    nv_pool_size: int = 256
    epochs: int = 8
    batch_size: int = 24
    lr: float = 3e-4
    weight_decay: float = 0.01
    temperature: float = 0.05
    max_query_len: int = 128
    val_gate_min_gain: float = 0.002
    saturation_val_threshold: float = 0.95
    val_split_ratio: float = 0.15
    seed: int = 42
    device: str | None = None


def normalize_backbone_id(model_id: str) -> str:
    raw = str(model_id or "").strip()
    for prefix in ("native-multimodal:", "native:"):
        if raw.startswith(prefix):
            return raw[len(prefix) :].strip()
    return raw


def resolve_torch_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    raw = str(device or "auto").strip().lower()
    if raw in ("", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if raw in ("metal", "mps"):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(raw)


@dataclass
class TuneResult:
    accepted: bool
    frozen_val_ndcg10: float | None
    tuned_val_ndcg10: float | None
    val_gain: float | None
    best_epoch: int
    trainable_params: int
    elapsed_seconds: float
    negative_strategy: str
    n_clusters: int


def spherical_kmeans_clusters(
    doc_embeddings: np.ndarray,
    target_cluster_size: int = 32,
    iters: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    vecs = l2_normalize_np(np.asarray(doc_embeddings, dtype=np.float32))
    n_docs = vecs.shape[0]
    if n_docs == 0:
        return np.empty(0, dtype=np.int32), []
    k = max(1, min(n_docs, int(round(n_docs / max(1, target_cluster_size)))))
    if k <= 1:
        labels = np.zeros(n_docs, dtype=np.int32)
        return labels, [np.arange(n_docs, dtype=np.int32)]

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n_docs, size=k, replace=False)
    centroids = vecs[init_idx].copy()
    labels = np.zeros(n_docs, dtype=np.int32)
    chunk = 4096

    for _ in range(max(1, iters)):
        new_labels = np.empty(n_docs, dtype=np.int32)
        for start in range(0, n_docs, chunk):
            end = min(n_docs, start + chunk)
            sims = vecs[start:end] @ centroids.T
            new_labels[start:end] = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, vecs)
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        empty = (norms[:, 0] < 1e-8)
        if np.any(empty):
            reseed = rng.choice(n_docs, size=int(np.sum(empty)), replace=False)
            sums[empty] = vecs[reseed]
            norms[empty] = 1.0
        centroids = sums / np.maximum(norms, 1e-8)

    clusters: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(k)]
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    boundaries = np.flatnonzero(np.diff(sorted_labels)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_docs]))
    for s, e in zip(starts, ends):
        cid = int(sorted_labels[s])
        clusters[cid] = order[s:e].astype(np.int32)
    return labels, clusters


def _sample_without_replacement(
    pool: np.ndarray,
    k: int,
    rng: np.random.Generator,
    exclude: set[int],
) -> list[int]:
    if k <= 0 or pool.size == 0:
        return []
    filtered = [int(idx) for idx in pool if int(idx) not in exclude]
    if not filtered:
        return []
    if len(filtered) <= k:
        return filtered
    chosen = rng.choice(len(filtered), size=k, replace=False)
    return [filtered[int(i)] for i in chosen]


def _query_hard_candidates(
    q_vec: np.ndarray,
    doc_embeddings: np.ndarray,
    positives: set[int],
    pool_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    scores = doc_embeddings @ q_vec
    k = min(doc_embeddings.shape[0], pool_size + len(positives) + 8)
    if k < doc_embeddings.shape[0]:
        part = np.argpartition(scores, -k)[-k:]
        order = part[np.argsort(scores[part])[::-1]]
    else:
        order = np.argsort(scores)[::-1]
    cand_ids = [int(i) for i in order if int(i) not in positives][:pool_size]
    arr_ids = np.asarray(cand_ids, dtype=np.int32)
    arr_scores = scores[arr_ids] if arr_ids.size > 0 else np.empty(0, dtype=np.float32)
    return arr_ids, arr_scores


def _nv_margin_candidates(
    q_vec: np.ndarray,
    doc_embeddings: np.ndarray,
    positives: set[int],
    pool_size: int,
    top_take: int,
    margin_ratio: float,
) -> np.ndarray:
    cand_ids, cand_scores = _query_hard_candidates(q_vec, doc_embeddings, positives, pool_size)
    if cand_ids.size == 0:
        return cand_ids
    pos_idx = np.asarray(sorted(positives), dtype=np.int32)
    pos_scores = doc_embeddings[pos_idx] @ q_vec
    mean_thresh = margin_ratio * float(np.mean(pos_scores))
    keep = cand_ids[cand_scores <= mean_thresh]
    if keep.size < top_take:
        max_thresh = margin_ratio * float(np.max(pos_scores))
        keep = cand_ids[cand_scores <= max_thresh]
    if keep.size == 0:
        keep = cand_ids[-min(top_take, cand_ids.size):]
    return keep[:max(top_take, 64)]


def precompute_negative_pools(
    frozen_query_vecs: np.ndarray,
    doc_embeddings: np.ndarray,
    train_positives: Sequence[Sequence[int]],
    cfg: QueryTunerConfig,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None, list[np.ndarray] | None]:
    strategy = cfg.negative_strategy
    needs_qh = strategy in ("query_hard", "mix_4qhard_4kmeans")
    needs_nv = strategy in ("nv_margin", "mix_4nv_4kmeans")
    needs_km = strategy in ("doc_kmeans", "mix_4qhard_4kmeans", "mix_4nv_4kmeans")

    doc_labels: np.ndarray | None = None
    doc_clusters: list[np.ndarray] | None = None
    if needs_km:
        doc_labels, doc_clusters = spherical_kmeans_clusters(
            doc_embeddings,
            target_cluster_size=cfg.target_cluster_size,
            iters=cfg.kmeans_iters,
            seed=cfg.seed,
        )

    qh_pools: list[np.ndarray] = []
    nv_pools: list[np.ndarray] = []
    for qi, pos_list in enumerate(train_positives):
        pos_set = {int(p) for p in pos_list}
        q_vec = frozen_query_vecs[qi]
        if needs_qh:
            ids, _ = _query_hard_candidates(q_vec, doc_embeddings, pos_set, cfg.query_hard_pool_size)
            qh_pools.append(ids)
        else:
            qh_pools.append(np.empty(0, dtype=np.int32))
        if needs_nv:
            ids = _nv_margin_candidates(
                q_vec,
                doc_embeddings,
                pos_set,
                pool_size=cfg.nv_pool_size,
                top_take=cfg.n_mined_negatives,
                margin_ratio=cfg.nv_margin_ratio,
            )
            nv_pools.append(ids)
        else:
            nv_pools.append(np.empty(0, dtype=np.int32))

    return qh_pools, nv_pools, doc_labels, doc_clusters


def sample_negatives_for_query(
    qi: int,
    pos_id: int,
    pos_set: set[int],
    n_docs: int,
    qh_pool: np.ndarray,
    nv_pool: np.ndarray,
    doc_labels: np.ndarray | None,
    doc_clusters: list[np.ndarray] | None,
    cfg: QueryTunerConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    strategy = cfg.negative_strategy
    total_mined = cfg.n_mined_negatives
    exclude = set(pos_set)
    mined: list[int] = []

    if strategy == "query_hard":
        mined = _sample_without_replacement(qh_pool, total_mined, rng, exclude)
    elif strategy == "nv_margin":
        mined = _sample_without_replacement(nv_pool, total_mined, rng, exclude)
    elif strategy == "doc_kmeans" and doc_labels is not None and doc_clusters is not None:
        cid = int(doc_labels[pos_id])
        mined = _sample_without_replacement(doc_clusters[cid], total_mined, rng, exclude)
    elif strategy == "mix_4qhard_4kmeans" and doc_labels is not None and doc_clusters is not None:
        half_q = total_mined // 2
        half_d = total_mined - half_q
        q_part = _sample_without_replacement(qh_pool, half_q, rng, exclude)
        exclude.update(q_part)
        cid = int(doc_labels[pos_id])
        d_part = _sample_without_replacement(doc_clusters[cid], half_d, rng, exclude)
        mined = q_part + d_part
    elif strategy == "mix_4nv_4kmeans" and doc_labels is not None and doc_clusters is not None:
        half_q = total_mined // 2
        half_d = total_mined - half_q
        q_part = _sample_without_replacement(nv_pool, half_q, rng, exclude)
        exclude.update(q_part)
        cid = int(doc_labels[pos_id])
        d_part = _sample_without_replacement(doc_clusters[cid], half_d, rng, exclude)
        mined = q_part + d_part

    exclude.update(mined)
    target_total = min(n_docs - len(pos_set), total_mined + cfg.n_random_negatives)
    need_rand = max(0, target_total - len(mined))
    rand_negs: list[int] = []
    if need_rand > 0:
        attempts = 0
        while len(rand_negs) < need_rand and attempts < 8:
            draw = rng.integers(0, n_docs, size=max(need_rand * 2, 16))
            for idx in draw:
                ii = int(idx)
                if ii not in exclude:
                    exclude.add(ii)
                    rand_negs.append(ii)
                    if len(rand_negs) >= need_rand:
                        break
            attempts += 1
        if len(rand_negs) < need_rand:
            remaining = [i for i in range(n_docs) if i not in exclude]
            if remaining:
                take = min(need_rand - len(rand_negs), len(remaining))
                chosen = rng.choice(len(remaining), size=take, replace=False)
                rand_negs.extend(remaining[int(i)] for i in chosen)

    return np.asarray(mined + rand_negs, dtype=np.int32)


def _eval_ndcg10(
    query_vecs: np.ndarray,
    doc_embeddings: np.ndarray,
    positives: Sequence[Sequence[int]],
) -> float:
    scores = query_vecs @ doc_embeddings.T
    k = min(10, doc_embeddings.shape[0])
    if k == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs = []
    for qi, plist in enumerate(positives):
        pos_set = {int(p) for p in plist}
        if not pos_set:
            continue
        row = scores[qi]
        if k < row.shape[0]:
            part = np.argpartition(row, -k)[-k:]
            top_idx = part[np.argsort(row[part])[::-1]]
        else:
            top_idx = np.argsort(row)[::-1]
        dcg = float(sum(discounts[r] for r, idx in enumerate(top_idx) if int(idx) in pos_set))
        ideal_hits = min(k, len(pos_set))
        idcg = float(np.sum(discounts[:ideal_hits]))
        ndcgs.append(dcg / idcg if idcg > 0.0 else 0.0)
    return float(np.mean(ndcgs)) if ndcgs else 0.0


class ZeroReembedQueryTuner:
    def __init__(self, cfg: QueryTunerConfig | None = None, encoder: TopKLoRAEncoder | None = None):
        self.cfg = cfg or QueryTunerConfig()
        self.encoder = encoder
        self.last_result: TuneResult | None = None

    def _ensure_encoder(self) -> TopKLoRAEncoder:
        if self.encoder is None:
            dev = resolve_torch_device(self.cfg.device)
            self.encoder = TopKLoRAEncoder(
                model_name=normalize_backbone_id(self.cfg.model_name),
                query_prefix=self.cfg.query_prefix,
                top_k_layers=self.cfg.top_k_layers,
                rank=self.cfg.rank,
                alpha=self.cfg.alpha,
                dropout=self.cfg.dropout,
                device=dev,
            )
        return self.encoder

    def fit(
        self,
        doc_embeddings: np.ndarray,
        train_queries: Sequence[str],
        train_positives: Sequence[Sequence[int]],
        val_queries: Sequence[str] | None = None,
        val_positives: Sequence[Sequence[int]] | None = None,
    ) -> TuneResult:
        t0 = time.perf_counter()
        if len(train_queries) != len(train_positives):
            raise ValueError("train_queries and train_positives must have equal length")
        if len(train_queries) == 0:
            raise ValueError("train_queries cannot be empty")

        docs = l2_normalize_np(np.asarray(doc_embeddings, dtype=np.float32))
        n_docs = docs.shape[0]
        rng = np.random.default_rng(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        tr_q = list(train_queries)
        tr_p = [list(p) for p in train_positives]
        va_q = list(val_queries) if val_queries is not None else None
        va_p = [list(p) for p in val_positives] if val_positives is not None else None

        if va_q is None and self.cfg.val_split_ratio > 0.0 and len(tr_q) >= 20:
            n_val = max(4, int(round(len(tr_q) * self.cfg.val_split_ratio)))
            perm = rng.permutation(len(tr_q))
            val_idx = set(int(i) for i in perm[:n_val])
            va_q = [tr_q[i] for i in range(len(tr_q)) if i in val_idx]
            va_p = [tr_p[i] for i in range(len(tr_p)) if i in val_idx]
            tr_q = [tr_q[i] for i in range(len(tr_q)) if i not in val_idx]
            tr_p = [tr_p[i] for i in range(len(tr_p)) if i not in val_idx]

        enc = self._ensure_encoder()
        initial_state = {k: v.detach().cpu().clone() for k, v in enc.lora_state_dict().items()}

        pre_tr = enc.precompute_prefix_states(
            tr_q,
            max_len=self.cfg.max_query_len,
            batch_size=self.cfg.batch_size,
            return_input_ids=getattr(enc, "needs_input_ids", False),
        )
        if getattr(enc, "needs_input_ids", False):
            h_pre_tr, ids_tr, mask_tr, frozen_tr_t = pre_tr
        else:
            h_pre_tr, mask_tr, frozen_tr_t = pre_tr
            ids_tr = None
        frozen_tr = l2_normalize_np(frozen_tr_t.detach().cpu().numpy().astype(np.float32))

        frozen_val_ndcg: float | None = None
        h_pre_va = mask_va = ids_va = None
        if va_q is not None and va_p is not None and len(va_q) > 0:
            pre_va = enc.precompute_prefix_states(
                va_q,
                max_len=self.cfg.max_query_len,
                batch_size=self.cfg.batch_size,
                return_input_ids=getattr(enc, "needs_input_ids", False),
            )
            if getattr(enc, "needs_input_ids", False):
                h_pre_va, ids_va, mask_va, frozen_va_t = pre_va
            else:
                h_pre_va, mask_va, frozen_va_t = pre_va
                ids_va = None
            frozen_va = l2_normalize_np(frozen_va_t.detach().cpu().numpy().astype(np.float32))
            frozen_val_ndcg = _eval_ndcg10(frozen_va, docs, va_p)

        sat_thresh = float(self.cfg.saturation_val_threshold)
        if frozen_val_ndcg is not None and 0.0 < sat_thresh < 1.0 and frozen_val_ndcg >= sat_thresh:
            enc.set_lora_train_mode(False)
            enc.load_lora_state_dict(initial_state)
            result = TuneResult(
                accepted=False,
                frozen_val_ndcg10=frozen_val_ndcg,
                tuned_val_ndcg10=frozen_val_ndcg,
                val_gain=0.0,
                best_epoch=0,
                trainable_params=enc.count_trainable_params(),
                elapsed_seconds=time.perf_counter() - t0,
                negative_strategy=self.cfg.negative_strategy,
                n_clusters=0,
            )
            self.last_result = result
            return result

        qh_pools, nv_pools, doc_labels, doc_clusters = precompute_negative_pools(
            frozen_tr,
            docs,
            tr_p,
            self.cfg,
        )
        n_clusters = len(doc_clusters) if doc_clusters is not None else 0

        docs_t = torch.from_numpy(docs).to(device=enc.device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(
            enc.trainable_parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        inv_temp = 1.0 / max(1e-4, float(self.cfg.temperature))

        best_val_ndcg = frozen_val_ndcg if frozen_val_ndcg is not None else -1.0
        best_state = {k: v.clone() for k, v in initial_state.items()}
        best_epoch = 0
        n_tr = len(tr_q)
        cand_width = 1 + self.cfg.n_mined_negatives + self.cfg.n_random_negatives

        for epoch in range(1, self.cfg.epochs + 1):
            enc.set_lora_train_mode(True)
            order = rng.permutation(n_tr)
            for start in range(0, n_tr, self.cfg.batch_size):
                batch_idx = order[start : start + self.cfg.batch_size]
                if len(batch_idx) == 0:
                    continue
                idx_t = torch.as_tensor(batch_idx, dtype=torch.long)
                h_b = h_pre_tr[idx_t].to(enc.device)
                m_b = mask_tr[idx_t].to(enc.device)
                ids_b = ids_tr[idx_t].to(enc.device) if ids_tr is not None else None

                cand_rows = []
                valid_pos = []
                for bi, qi_np in enumerate(batch_idx):
                    qi = int(qi_np)
                    pos_list = tr_p[qi]
                    if not pos_list:
                        continue
                    pos_id = int(pos_list[int(rng.integers(0, len(pos_list)))])
                    pos_set = {int(p) for p in pos_list}
                    neg_ids = sample_negatives_for_query(
                        qi=qi,
                        pos_id=pos_id,
                        pos_set=pos_set,
                        n_docs=n_docs,
                        qh_pool=qh_pools[qi],
                        nv_pool=nv_pools[qi],
                        doc_labels=doc_labels,
                        doc_clusters=doc_clusters,
                        cfg=self.cfg,
                        rng=rng,
                    )
                    if neg_ids.size == 0:
                        continue
                    row = np.concatenate(([pos_id], neg_ids))
                    if row.shape[0] < cand_width:
                        pad = np.repeat(row[-1], cand_width - row.shape[0])
                        row = np.concatenate((row, pad))
                    cand_rows.append(row[:cand_width])
                    valid_pos.append(bi)

                if not cand_rows:
                    continue

                optimizer.zero_grad(set_to_none=True)
                _, q_out = enc.forward_from_prefix(h_b, m_b, input_ids=ids_b)
                q_out = F.normalize(q_out.float(), p=2, dim=-1)
                q_sel = q_out[torch.as_tensor(valid_pos, dtype=torch.long, device=enc.device)]
                cand_mat = torch.from_numpy(np.stack(cand_rows, axis=0)).to(device=enc.device, dtype=torch.long)
                cand_vecs = docs_t[cand_mat]
                logits = torch.einsum("bkd,bd->bk", cand_vecs, q_sel) * inv_temp
                targets = torch.zeros(logits.shape[0], dtype=torch.long, device=enc.device)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.trainable_parameters(), 1.0)
                optimizer.step()

            if va_q is not None and va_p is not None and h_pre_va is not None and mask_va is not None:
                enc.set_lora_train_mode(False)
                val_vecs = []
                with torch.no_grad():
                    for start in range(0, len(va_q), self.cfg.batch_size):
                        end = min(len(va_q), start + self.cfg.batch_size)
                        hb = h_pre_va[start:end].to(enc.device)
                        mb = mask_va[start:end].to(enc.device)
                        ib = ids_va[start:end].to(enc.device) if ids_va is not None else None
                        _, qv = enc.forward_from_prefix(hb, mb, input_ids=ib)
                        val_vecs.append(F.normalize(qv.float(), p=2, dim=-1).cpu().numpy())
                val_mat = l2_normalize_np(np.vstack(val_vecs).astype(np.float32))
                cur_val = _eval_ndcg10(val_mat, docs, va_p)
                if cur_val > best_val_ndcg:
                    best_val_ndcg = cur_val
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in enc.lora_state_dict().items()}

        enc.set_lora_train_mode(False)
        if frozen_val_ndcg is not None:
            val_gain = best_val_ndcg - frozen_val_ndcg
            if val_gain >= self.cfg.val_gate_min_gain and best_epoch > 0:
                enc.load_lora_state_dict(best_state)
                accepted = True
                tuned_val = best_val_ndcg
            else:
                enc.load_lora_state_dict(initial_state)
                accepted = False
                tuned_val = frozen_val_ndcg
                best_epoch = 0
        else:
            accepted = True
            tuned_val = None
            val_gain = None
            best_epoch = self.cfg.epochs

        result = TuneResult(
            accepted=accepted,
            frozen_val_ndcg10=frozen_val_ndcg,
            tuned_val_ndcg10=tuned_val,
            val_gain=val_gain,
            best_epoch=best_epoch,
            trainable_params=enc.count_trainable_params(),
            elapsed_seconds=time.perf_counter() - t0,
            negative_strategy=self.cfg.negative_strategy,
            n_clusters=n_clusters,
        )
        self.last_result = result
        return result

    @torch.no_grad()
    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        enc = self._ensure_encoder()
        enc.set_lora_train_mode(False)
        chunks = []
        q_list = list(queries)
        for start in range(0, len(q_list), batch_size):
            batch = q_list[start : start + batch_size]
            _, pooled, _ = enc.forward_texts(batch, max_len=self.cfg.max_query_len)
            chunks.append(F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy())
        return l2_normalize_np(np.vstack(chunks).astype(np.float32))

    def search(
        self,
        queries: Sequence[str],
        doc_embeddings: np.ndarray,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_vecs = self.encode_queries(queries)
        docs = l2_normalize_np(np.asarray(doc_embeddings, dtype=np.float32))
        scores = q_vecs @ docs.T
        k = min(top_k, docs.shape[0])
        if k < docs.shape[0]:
            part = np.argpartition(scores, -k, axis=1)[:, -k:]
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(part_scores, axis=1)[:, ::-1]
            top_ids = np.take_along_axis(part, order, axis=1)
            top_scores = np.take_along_axis(part_scores, order, axis=1)
        else:
            top_ids = np.argsort(scores, axis=1)[:, ::-1]
            top_scores = np.take_along_axis(scores, top_ids, axis=1)
        return top_ids.astype(np.int32), top_scores.astype(np.float32)

    def save_merged(self, out_dir: str) -> dict:
        enc = self._ensure_encoder()
        return enc.export_merged_safetensors(out_dir)
