import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse


def build_bisecting_tree_init(
    doc_embs: np.ndarray,
    depth: int,
    seed: int = 42,
    init_scale: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    n_docs, dim = doc_embs.shape
    n_internal = (1 << depth) - 1
    weights = np.zeros((n_internal, dim), dtype=np.float32)
    biases = np.zeros(n_internal, dtype=np.float32)
    rng = np.random.default_rng(seed)

    node_docs: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * n_internal
    node_docs[0] = np.arange(n_docs, dtype=np.int32)

    for u in range(n_internal):
        idx = node_docs[u]
        if len(idx) < 4:
            v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            weights[u] = v * (init_scale * 0.25)
            biases[u] = 0.0
            left_idx = idx[: len(idx) // 2]
            right_idx = idx[len(idx) // 2 :]
        else:
            samp = idx[rng.choice(len(idx), size=512, replace=False)] if len(idx) > 512 else idx
            sub = doc_embs[samp]
            mean_v = sub.mean(axis=0, keepdims=True)
            centered = sub - mean_v
            v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            for _ in range(4):
                v_next = centered.T @ (centered @ v)
                nrm = float(np.linalg.norm(v_next))
                if nrm > 1e-8:
                    v = v_next / nrm
            proj = centered @ v
            mask_l = proj >= float(np.median(proj))
            if mask_l.all() or (~mask_l).all():
                order = np.argsort(proj)
                mask_l = np.zeros(len(sub), dtype=bool)
                mask_l[order[len(sub) // 2 :]] = True

            c_l = sub[mask_l].mean(axis=0)
            c_r = sub[~mask_l].mean(axis=0)
            c_l /= max(1e-8, float(np.linalg.norm(c_l)))
            c_r /= max(1e-8, float(np.linalg.norm(c_r)))
            for _ in range(2):
                new_l = (sub @ c_l) >= (sub @ c_r)
                frac = float(new_l.mean())
                if 0.15 <= frac <= 0.85:
                    mask_l = new_l
                    c_l = sub[mask_l].mean(axis=0)
                    c_r = sub[~mask_l].mean(axis=0)
                    c_l /= max(1e-8, float(np.linalg.norm(c_l)))
                    c_r /= max(1e-8, float(np.linalg.norm(c_r)))

            diff = c_l - c_r
            diff_nrm = float(np.linalg.norm(diff))
            if diff_nrm < 1e-6:
                dir_u = v
                mid_u = mean_v[0]
            else:
                dir_u = diff / diff_nrm
                mid_u = 0.5 * (c_l + c_r)

            weights[u] = (dir_u * init_scale).astype(np.float32)
            biases[u] = float(-(mid_u @ dir_u) * init_scale)

            full_scores = doc_embs[idx] @ weights[u] + biases[u]
            go_left = full_scores >= 0.0
            if go_left.all() or (~go_left).all():
                order_f = np.argsort(full_scores)
                half_f = len(idx) // 2
                right_idx = idx[order_f[:half_f]]
                left_idx = idx[order_f[half_f:]]
            else:
                left_idx = idx[go_left]
                right_idx = idx[~go_left]

        lc = 2 * u + 1
        rc = 2 * u + 2
        if lc < n_internal:
            node_docs[lc] = left_idx
            node_docs[rc] = right_idx

    return weights, biases


class AnchoredSoftBinaryTree(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        init_w: np.ndarray,
        init_b: np.ndarray,
        asym_rank: int = 32,
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.n_internal = (1 << depth) - 1
        self.n_leaves = 1 << depth

        self.base_w = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        self.base_b = nn.Parameter(torch.tensor(init_b, dtype=torch.float32))

        self.q_u = nn.Parameter(torch.empty(self.n_internal, asym_rank, dtype=torch.float32))
        self.q_v = nn.Parameter(torch.zeros(asym_rank, dim, dtype=torch.float32))
        self.q_b = nn.Parameter(torch.zeros(self.n_internal, dtype=torch.float32))
        nn.init.normal_(self.q_u, std=0.05)

        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32))

    def split_logits(self, x: torch.Tensor, is_query: bool) -> torch.Tensor:
        out = F.linear(x, self.base_w, self.base_b)
        if is_query:
            low = F.linear(x, self.q_v)
            out = out + F.linear(low, self.q_u, self.q_b)
        return out

    def level_probs(self, x: torch.Tensor, is_query: bool, target_depth: int | None = None) -> torch.Tensor:
        d_lim = self.depth if target_depth is None else min(target_depth, self.depth)
        logits = self.split_logits(x, is_query=is_query)
        log_p_left = F.logsigmoid(logits)
        log_p_right = F.logsigmoid(-logits)

        log_cur = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        for lvl in range(d_lim):
            start = (1 << lvl) - 1
            end = (1 << (lvl + 1)) - 1
            left = log_cur + log_p_left[:, start:end]
            right = log_cur + log_p_right[:, start:end]
            log_cur = torch.stack([left, right], dim=2).reshape(x.shape[0], -1)
        return torch.exp(log_cur)

    def facet_leaf_probs(self, x_facets: torch.Tensor, is_query: bool, target_depth: int | None = None) -> torch.Tensor:
        bsz, n_f, dim = x_facets.shape
        probs = self.level_probs(x_facets.reshape(bsz * n_f, dim), is_query=is_query, target_depth=target_depth)
        return probs.reshape(bsz, n_f, -1).mean(dim=1)


class SparseSoftLeafIndex:
    def __init__(self, doc_csr: sparse.csr_matrix, leaf_doc_ids: list[np.ndarray], leaf_doc_vals: list[np.ndarray]):
        self.doc_csr = doc_csr
        self.leaf_doc_ids = leaf_doc_ids
        self.leaf_doc_vals = leaf_doc_vals
        self.n_leaves = len(leaf_doc_ids)

    @classmethod
    def build(
        cls,
        doc_leaf_probs: np.ndarray,
        top_kd: int = 6,
        cap_mult: float = 2.6,
    ) -> "SparseSoftLeafIndex":
        n_docs, n_leaves = doc_leaf_probs.shape
        kd = min(top_kd, n_leaves)
        norms = np.linalg.norm(doc_leaf_probs, axis=1, keepdims=True)
        normed = doc_leaf_probs / np.maximum(norms, 1e-8)

        rows = []
        cols = []
        vals = []
        for di in range(n_docs):
            row = normed[di]
            if kd < n_leaves:
                top_l = np.argpartition(-row, kd - 1)[:kd]
            else:
                top_l = np.arange(n_leaves)
            sub_v = row[top_l]
            sub_nrm = float(np.linalg.norm(sub_v))
            if sub_nrm > 1e-8:
                sub_v = sub_v / sub_nrm
            for li, v in zip(top_l, sub_v):
                if v > 1e-4:
                    rows.append(di)
                    cols.append(int(li))
                    vals.append(float(v))

        doc_csr = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_docs, n_leaves),
        )
        doc_csc = doc_csr.tocsc()
        avg_post = max(16.0, float(len(vals)) / max(1, n_leaves))
        max_post = int(math.ceil(avg_post * cap_mult))

        leaf_doc_ids: list[np.ndarray] = []
        leaf_doc_vals: list[np.ndarray] = []
        for li in range(n_leaves):
            s = doc_csc.indptr[li]
            e = doc_csc.indptr[li + 1]
            d_ids = doc_csc.indices[s:e]
            d_vs = doc_csc.data[s:e]
            if len(d_ids) > max_post:
                keep = np.argpartition(-d_vs, max_post - 1)[:max_post]
                d_ids = d_ids[keep]
                d_vs = d_vs[keep]
            leaf_doc_ids.append(d_ids.astype(np.int32, copy=True))
            leaf_doc_vals.append(d_vs.astype(np.float32, copy=True))

        return cls(doc_csr=doc_csr, leaf_doc_ids=leaf_doc_ids, leaf_doc_vals=leaf_doc_vals)

    def query(
        self,
        q_probs: np.ndarray,
        top_kq: int = 16,
        cum_mass: float = 0.88,
    ) -> tuple[dict[int, float], set[int]]:
        p = np.asarray(q_probs, dtype=np.float32).reshape(-1)
        nrm = float(np.linalg.norm(p))
        if nrm > 1e-8:
            p = p / nrm
        kq = min(top_kq, self.n_leaves)
        top_l = np.argpartition(-p, kq - 1)[:kq] if kq < self.n_leaves else np.arange(self.n_leaves)
        top_l = top_l[np.argsort(-p[top_l])]

        scores: dict[int, float] = {}
        touched: set[int] = set()
        mass = 0.0
        total_sq = float(np.sum(p[top_l] ** 2)) + 1e-12
        for li in top_l:
            qv = float(p[li])
            if qv <= 1e-4:
                continue
            d_ids = self.leaf_doc_ids[int(li)]
            d_vs = self.leaf_doc_vals[int(li)]
            for di, dv in zip(d_ids, d_vs):
                di_int = int(di)
                touched.add(di_int)
                scores[di_int] = scores.get(di_int, 0.0) + qv * float(dv)
            mass += (qv * qv) / total_sq
            if mass >= cum_mass:
                break
        return scores, touched
