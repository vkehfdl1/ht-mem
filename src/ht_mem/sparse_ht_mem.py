import copy
import math
import time
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def csr_row_norms(mat: sparse.csr_matrix) -> np.ndarray:
    sq = np.asarray(mat.multiply(mat).sum(axis=1), dtype=np.float64).ravel()
    return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)


def csr_l2_normalize(mat: sparse.csr_matrix, eps: float = 1e-12) -> tuple[sparse.csr_matrix, np.ndarray]:
    norms = csr_row_norms(mat)
    inv = np.where(norms > eps, 1.0 / np.maximum(norms, eps), 0.0).astype(np.float32)
    out = (sparse.diags(inv) @ mat).tocsr()
    out.sort_indices()
    return out, norms


def csr_prune_topk(mat: sparse.csr_matrix, top_k: int) -> sparse.csr_matrix:
    if top_k <= 0 or top_k >= mat.shape[1]:
        return mat.tocsr()
    n = mat.shape[0]
    indptr = np.zeros(n + 1, dtype=np.int64)
    col_chunks = []
    val_chunks = []
    for i in range(n):
        s = mat.indptr[i]
        e = mat.indptr[i + 1]
        c = mat.indices[s:e]
        v = mat.data[s:e]
        if len(v) > top_k:
            pick = np.argpartition(-v, top_k - 1)[:top_k]
            pick = pick[np.argsort(c[pick])]
            c = c[pick]
            v = v[pick]
        col_chunks.append(c)
        val_chunks.append(v)
        indptr[i + 1] = indptr[i] + len(c)
    total = int(indptr[-1])
    indices = np.concatenate(col_chunks).astype(np.int32) if total > 0 else np.empty(0, dtype=np.int32)
    data = np.concatenate(val_chunks).astype(np.float32) if total > 0 else np.empty(0, dtype=np.float32)
    out = sparse.csr_matrix((data, indices, indptr), shape=mat.shape, dtype=np.float32)
    out.sort_indices()
    return out


def csr_group_max_rows(mat: sparse.csr_matrix, groups: list[np.ndarray], top_k: int = 512, norm_power: float = 0.5) -> sparse.csr_matrix:
    n_g = len(groups)
    v_dim = mat.shape[1]
    indptr = np.zeros(n_g + 1, dtype=np.int64)
    col_chunks = []
    val_chunks = []
    for gi, doc_ids in enumerate(groups):
        sub = mat[doc_ids]
        if sub.nnz == 0:
            indptr[gi + 1] = indptr[gi]
            continue
        coo = sub.tocoo()
        order = np.argsort(coo.col)
        cols_s = coo.col[order]
        vals_s = coo.data[order]
        uniq_mask = np.empty(len(cols_s), dtype=bool)
        uniq_mask[0] = True
        if len(cols_s) > 1:
            uniq_mask[1:] = cols_s[1:] != cols_s[:-1]
        starts = np.flatnonzero(uniq_mask)
        u_cols = cols_s[starts].astype(np.int32)
        u_vals = np.maximum.reduceat(vals_s, starts).astype(np.float32)
        if len(u_vals) > top_k:
            pick = np.argpartition(-u_vals, top_k - 1)[:top_k]
            pick = pick[np.argsort(u_cols[pick])]
            u_cols = u_cols[pick]
            u_vals = u_vals[pick]
        if norm_power > 0.0:
            nrm = float(np.linalg.norm(u_vals))
            if nrm > 1e-12:
                u_vals = (u_vals / (nrm**norm_power)).astype(np.float32)
        col_chunks.append(u_cols)
        val_chunks.append(u_vals)
        indptr[gi + 1] = indptr[gi] + len(u_cols)
    total = int(indptr[-1])
    indices = np.concatenate(col_chunks).astype(np.int32) if total > 0 else np.empty(0, dtype=np.int32)
    data = np.concatenate(val_chunks).astype(np.float32) if total > 0 else np.empty(0, dtype=np.float32)
    out = sparse.csr_matrix((data, indices, indptr), shape=(n_g, v_dim), dtype=np.float32)
    out.sort_indices()
    return out


def csr_group_mean_rows(mat: sparse.csr_matrix, groups: list[np.ndarray], top_k: int = 512) -> sparse.csr_matrix:
    n_g = len(groups)
    n_d = mat.shape[0]
    rows = []
    cols = []
    vals = []
    for gi, doc_ids in enumerate(groups):
        if len(doc_ids) == 0:
            continue
        w = 1.0 / float(len(doc_ids))
        rows.append(np.full(len(doc_ids), gi, dtype=np.int32))
        cols.append(np.asarray(doc_ids, dtype=np.int32))
        vals.append(np.full(len(doc_ids), w, dtype=np.float32))
    if not rows:
        return sparse.csr_matrix((n_g, mat.shape[1]), dtype=np.float32)
    agg = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_g, n_d),
        dtype=np.float32,
    )
    means = (agg @ mat).tocsr()
    means = csr_prune_topk(means, top_k=top_k)
    means, _ = csr_l2_normalize(means)
    return means


def extract_overlap_dense(
    mat_csr: sparse.csr_matrix,
    row_ids: np.ndarray | list[int],
    q_cols: np.ndarray,
    pos_map: np.ndarray,
) -> np.ndarray:
    n_r = len(row_ids)
    n_k = len(q_cols)
    out = np.zeros((n_r, n_k), dtype=np.float32)
    if n_r == 0 or n_k == 0:
        return out
    pos_map[q_cols] = np.arange(n_k, dtype=np.int32)
    indptr = mat_csr.indptr
    indices = mat_csr.indices
    data = mat_csr.data
    for ri, r in enumerate(row_ids):
        r_i = int(r)
        s = indptr[r_i]
        e = indptr[r_i + 1]
        if s < e:
            slots = pos_map[indices[s:e]]
            mask = slots >= 0
            if mask.any():
                out[ri, slots[mask]] = data[s:e][mask]
    pos_map[q_cols] = -1
    return out


def fast_spherical_kmeans(
    x: np.ndarray,
    n_clusters: int,
    n_iters: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    k = max(1, min(int(n_clusters), n))
    if k == 1:
        c = l2_normalize_np(x.mean(axis=0, keepdims=True))
        return np.zeros(n, dtype=np.int32), c
    if k == n:
        return np.arange(n, dtype=np.int32), x.copy()
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))
    cent_idx = [first]
    max_sim = x @ x[first]
    for _ in range(1, k):
        probs = np.maximum(1.0 - max_sim, 0.0) ** 2
        s = float(probs.sum())
        if s <= 1e-12:
            nxt = int(rng.integers(0, n))
        else:
            nxt = int(rng.choice(n, p=probs / s))
        cent_idx.append(nxt)
        max_sim = np.maximum(max_sim, x @ x[nxt])
    cents = x[cent_idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iters):
        sims = x @ cents.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if mask.any():
                cents[ci] = l2_normalize_np(x[mask].mean(axis=0, keepdims=True))[0]
            else:
                cents[ci] = x[int(rng.integers(0, n))]
    return labels, cents


def fit_prototypes_np(x: np.ndarray, n_protos: int, seed: int = 42) -> np.ndarray:
    n = len(x)
    k = max(1, min(n_protos, n))
    if k == 1:
        return l2_normalize_np(x.mean(axis=0, keepdims=True))
    _, cents = fast_spherical_kmeans(x, n_clusters=k, n_iters=10, seed=seed)
    return cents


def split_to_bounded_leaves(
    doc_indices: np.ndarray,
    keys: np.ndarray,
    max_leaf_docs: int,
    seed: int = 42,
) -> list[np.ndarray]:
    queue = [(doc_indices, keys, 0)]
    leaves = []
    step = 0
    while queue:
        d_arr, k_arr, depth = queue.pop(0)
        if len(d_arr) <= max_leaf_docs or depth >= 12:
            if len(d_arr) > max_leaf_docs:
                for s0 in range(0, len(d_arr), max_leaf_docs):
                    leaves.append(d_arr[s0 : s0 + max_leaf_docs])
            else:
                leaves.append(d_arr)
            continue
        k_sub = max(2, min(8, int(math.ceil(len(d_arr) / float(max_leaf_docs)))))
        lbl, _ = fast_spherical_kmeans(k_arr, n_clusters=k_sub, n_iters=8, seed=seed + step * 17)
        step += 1
        groups = [np.flatnonzero(lbl == c) for c in range(k_sub)]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) <= 1:
            mid = len(d_arr) // 2
            queue.append((d_arr[:mid], k_arr[:mid], depth + 1))
            queue.append((d_arr[mid:], k_arr[mid:], depth + 1))
        else:
            for g in groups:
                queue.append((d_arr[g], k_arr[g], depth + 1))
    return leaves


def compute_leaf_relax_from_gram(gram: np.ndarray, beta: float = 12.0) -> np.ndarray:
    n = gram.shape[0]
    if n <= 1:
        return np.ones((n, n), dtype=np.float32)
    z = (gram * beta).astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def build_bisecting_tree_init(keys: np.ndarray, depth: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    n, d = keys.shape
    n_internal = (1 << depth) - 1
    w = np.zeros((n_internal, d), dtype=np.float32)
    b = np.zeros(n_internal, dtype=np.float32)
    rng = np.random.default_rng(seed)
    nodes: dict[int, np.ndarray] = {0: np.arange(n, dtype=np.int32)}
    for nid in range(n_internal):
        idx = nodes.get(nid)
        if idx is None or len(idx) < 2:
            rv = rng.normal(size=d).astype(np.float32)
            w[nid] = rv / (np.linalg.norm(rv) + 1e-12)
            b[nid] = 0.0
            continue
        sub = keys[idx]
        lbl, cents = fast_spherical_kmeans(sub, n_clusters=2, n_iters=8, seed=seed + nid * 13)
        diff = cents[1] - cents[0]
        nrm = float(np.linalg.norm(diff))
        if nrm < 1e-6:
            rv = rng.normal(size=d).astype(np.float32)
            diff = rv / (np.linalg.norm(rv) + 1e-12)
            bias = 0.0
        else:
            diff = diff / nrm
            proj = sub @ diff
            bias = -float(np.median(proj))
        w[nid] = diff.astype(np.float32)
        b[nid] = bias
        left = 2 * nid + 1
        right = 2 * nid + 2
        if left < n_internal:
            proj = sub @ diff + bias
            l_idx = idx[proj < 0.0]
            r_idx = idx[proj >= 0.0]
            if len(l_idx) == 0 or len(r_idx) == 0:
                mid = len(idx) // 2
                l_idx, r_idx = idx[:mid], idx[mid:]
            nodes[left] = l_idx
            nodes[right] = r_idx
    return w, b


class AnchoredSoftBinaryTree(nn.Module):
    def __init__(self, dim: int, depth: int, init_w: np.ndarray, init_b: np.ndarray, asym_rank: int = 32):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.n_internal = (1 << depth) - 1
        self.n_leaves = 1 << depth
        self.w = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(init_b, dtype=torch.float32))
        self.q_down = nn.Linear(dim, asym_rank, bias=False)
        self.q_up = nn.Linear(asym_rank, dim, bias=False)
        nn.init.normal_(self.q_down.weight, std=0.04)
        nn.init.zeros_(self.q_up.weight)
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def _transform_query(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.q_up(F.silu(self.q_down(x)))
        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(0.45 / norms, max=1.0)
        return F.normalize(x + delta * scale, p=2, dim=-1)

    def level_probs(self, x: torch.Tensor, is_query: bool = False, target_depth: int | None = None) -> torch.Tensor:
        td = self.depth if target_depth is None else min(target_depth, self.depth)
        z = self._transform_query(x) if is_query else x
        temp = torch.exp(self.log_temp).clamp(1.5, 24.0)
        w_n = F.normalize(self.w, p=2, dim=-1)
        probs = torch.ones((z.shape[0], 1), dtype=z.dtype, device=z.device)
        for lvl in range(td):
            start = (1 << lvl) - 1
            end = (1 << (lvl + 1)) - 1
            logits = (torch.mm(z, w_n[start:end].T) + self.b[start:end].unsqueeze(0)) * temp
            p_right = torch.sigmoid(logits)
            p_left = 1.0 - p_right
            probs = torch.stack([probs * p_left, probs * p_right], dim=-1).reshape(z.shape[0], -1)
        return probs

    def facet_leaf_probs(self, q_facets: torch.Tensor, is_query: bool = True, target_depth: int | None = None) -> torch.Tensor:
        bsz, n_f, dim = q_facets.shape
        p = self.level_probs(q_facets.reshape(bsz * n_f, dim), is_query=is_query, target_depth=target_depth)
        p = p.view(bsz, n_f, -1)
        if n_f == 1:
            return p[:, 0, :]
        return p.mean(dim=1)


class SparseSoftLeafIndex:
    def __init__(self, leaf_docs: list[np.ndarray], leaf_weights: list[np.ndarray], n_leaves: int):
        self.leaf_docs = leaf_docs
        self.leaf_weights = leaf_weights
        self.n_leaves = n_leaves

    @classmethod
    def build(cls, doc_probs: np.ndarray, top_kd: int = 6, cap_mult: float = 2.6) -> "SparseSoftLeafIndex":
        n_docs, n_leaves = doc_probs.shape
        kd = min(top_kd, n_leaves)
        norms = np.linalg.norm(doc_probs, axis=1, keepdims=True) + 1e-12
        pn = doc_probs / norms
        buckets: list[list[tuple[int, float]]] = [[] for _ in range(n_leaves)]
        for di in range(n_docs):
            row = pn[di]
            top_l = np.argpartition(-row, kd - 1)[:kd] if kd < n_leaves else np.arange(n_leaves)
            for li in top_l:
                w = float(row[int(li)])
                if w > 1e-4:
                    buckets[int(li)].append((di, w))
        max_cap = max(24, int(math.ceil(cap_mult * n_docs * kd / max(1, n_leaves))))
        leaf_docs = []
        leaf_weights = []
        for b in buckets:
            if len(b) > max_cap:
                b.sort(key=lambda kv: -kv[1])
                b = b[:max_cap]
            leaf_docs.append(np.array([x[0] for x in b], dtype=np.int32))
            leaf_weights.append(np.array([x[1] for x in b], dtype=np.float32))
        return cls(leaf_docs, leaf_weights, n_leaves)

    def query(self, q_probs: np.ndarray, top_kq: int = 16, cum_mass: float = 0.88) -> tuple[dict[int, float], set[int]]:
        nrm = float(np.linalg.norm(q_probs)) + 1e-12
        qn = q_probs / nrm
        kq = min(top_kq, self.n_leaves)
        order = np.argpartition(-qn, kq - 1)[:kq] if kq < self.n_leaves else np.arange(self.n_leaves)
        order = order[np.argsort(-qn[order])]
        scores: dict[int, float] = {}
        touched: set[int] = set()
        mass = 0.0
        for li in order:
            li_i = int(li)
            qw = float(qn[li_i])
            if qw <= 1e-4:
                break
            d_arr = self.leaf_docs[li_i]
            w_arr = self.leaf_weights[li_i]
            for di, dw in zip(d_arr, w_arr):
                di_i = int(di)
                touched.add(di_i)
                scores[di_i] = scores.get(di_i, 0.0) + qw * float(dw)
            mass += float(q_probs[li_i])
            if mass >= cum_mass and len(touched) >= 16:
                break
        return scores, touched


class ResidualMLPExpert(nn.Module):
    def __init__(self, dim: int, hidden: int, max_norm: float = 0.50, init_fc2_std: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.max_norm = max_norm
        nn.init.normal_(self.fc1.weight, std=0.04)
        if init_fc2_std > 0.0:
            nn.init.normal_(self.fc2.weight, std=init_fc2_std)
        else:
            nn.init.zeros_(self.fc2.weight)

    def delta(self, q: torch.Tensor) -> torch.Tensor:
        raw = self.fc2(F.silu(self.fc1(q)))
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return raw * scale

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return F.normalize(q + self.delta(q), p=2, dim=-1)


class MultiFacetLatentRootExpert(nn.Module):
    def __init__(self, dim: int, n_facets: int = 3, primary_hidden: int = 96, aux_hidden: int = 48):
        super().__init__()
        self.dim = dim
        self.n_facets = n_facets
        heads = [ResidualMLPExpert(dim, primary_hidden, max_norm=0.50, init_fc2_std=0.0)]
        for _ in range(max(0, n_facets - 1)):
            heads.append(ResidualMLPExpert(dim, aux_hidden, max_norm=0.55, init_fc2_std=2e-3))
        self.heads = nn.ModuleList(heads)

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        deltas = [h.delta(q) for h in self.heads]
        facets = [F.normalize(q + d, p=2, dim=-1) for d in deltas]
        return torch.stack(facets, dim=1), torch.stack(deltas, dim=1)


class PackedLatentBranchBank(nn.Module):
    def __init__(self, n_branches: int, dim: int, hidden: int = 32, max_norm: float = 0.40):
        super().__init__()
        self.n_branches = n_branches
        self.dim = dim
        self.hidden = hidden
        self.max_norm = max_norm
        self.w1 = nn.Parameter(torch.empty(n_branches, hidden, dim))
        self.w2 = nn.Parameter(torch.zeros(n_branches, dim, hidden))
        nn.init.normal_(self.w1, std=0.04)

    def forward_single_branch(self, q: torch.Tensor, branch_id: int) -> torch.Tensor:
        h = F.silu(F.linear(q, self.w1[branch_id]))
        delta = F.linear(h, self.w2[branch_id])
        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return F.normalize(q + delta * scale, p=2, dim=-1)


class Hop2LatentBridgeMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, max_norm: float = 0.85):
        super().__init__()
        self.fc1 = nn.Linear(dim * 3, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.gate_proj = nn.Linear(dim * 3, 1, bias=True)
        self.max_norm = max_norm
        nn.init.normal_(self.fc1.weight, std=0.03)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -0.5)

    def forward(self, q0: torch.Tensor, d_anchor: torch.Tensor, repel_anchor: bool = True) -> torch.Tensor:
        proj = (q0 * d_anchor).sum(dim=-1, keepdim=True) * d_anchor
        orth = F.normalize(q0 - 0.65 * proj, p=2, dim=-1) if repel_anchor else q0
        feat = torch.cat([q0, d_anchor, q0 - d_anchor], dim=-1)
        raw = self.fc2(F.silu(self.fc1(feat)))
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        delta = raw * torch.clamp(self.max_norm / norms, max=1.0)
        gate = torch.sigmoid(self.gate_proj(feat))
        return F.normalize(orth + gate * delta, p=2, dim=-1)


class SparseHTMemModule(nn.Module):
    def __init__(
        self,
        active_vocab_size: int,
        latent_dim: int,
        n_branches: int,
        max_leaves_per_branch: int,
        branch_vocab_k: int,
        branch_vocab_slot_table: np.ndarray,
        root_lat_protos: np.ndarray,
        root_lat_proto_mask: np.ndarray,
        leaf_lat_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
        n_facets: int = 3,
        root_hidden: int = 96,
        aux_hidden: int = 48,
        branch_hidden: int = 32,
        term_mod_rank: int = 8,
        use_term_reweight: bool = True,
        use_branch_qmod: bool = True,
        use_branch_expansion: bool = True,
        use_latent_experts: bool = True,
    ):
        super().__init__()
        self.active_vocab_size = active_vocab_size
        self.latent_dim = latent_dim
        self.n_branches = n_branches
        self.max_leaves_per_branch = max_leaves_per_branch
        self.branch_vocab_k = branch_vocab_k
        self.n_facets = n_facets
        self.use_term_reweight = use_term_reweight
        self.use_branch_qmod = use_branch_qmod
        self.use_branch_expansion = use_branch_expansion
        self.use_latent_experts = use_latent_experts

        self.register_buffer("branch_slot_table", torch.tensor(branch_vocab_slot_table, dtype=torch.long))
        self.register_buffer("root_lat_protos", torch.tensor(root_lat_protos, dtype=torch.float32))
        self.register_buffer("root_lat_proto_mask", torch.tensor(root_lat_proto_mask, dtype=torch.bool))
        self.register_buffer("leaf_lat_centroids", torch.tensor(leaf_lat_centroids, dtype=torch.float32))
        self.register_buffer("leaf_valid_mask", torch.tensor(leaf_valid_mask, dtype=torch.bool))

        if use_term_reweight:
            self.global_term_logits = nn.Parameter(torch.zeros(active_vocab_size, dtype=torch.float32))
            self.branch_term_logits = nn.Parameter(torch.zeros(n_branches, branch_vocab_k, dtype=torch.float32))
        else:
            self.global_term_logits = None
            self.branch_term_logits = None

        if use_term_reweight and use_branch_qmod:
            self.qmod_down = nn.Parameter(torch.empty(n_branches, term_mod_rank, latent_dim))
            self.qmod_up = nn.Parameter(torch.zeros(n_branches, branch_vocab_k, term_mod_rank))
            nn.init.normal_(self.qmod_down, std=0.04)
            self.qmod_drop = nn.Dropout(0.15)
        else:
            self.qmod_down = None
            self.qmod_up = None
            self.qmod_drop = None

        if use_branch_expansion:
            self.exp_down = nn.Parameter(torch.empty(n_branches, term_mod_rank, latent_dim))
            self.exp_up = nn.Parameter(torch.zeros(n_branches, branch_vocab_k, term_mod_rank))
            nn.init.normal_(self.exp_down, std=0.04)
            self.exp_scale = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
            self.exp_drop = nn.Dropout(0.15)
        else:
            self.exp_down = None
            self.exp_up = None
            self.exp_scale = None
            self.exp_drop = None

        if use_latent_experts:
            self.root_expert = MultiFacetLatentRootExpert(
                latent_dim, n_facets=n_facets, primary_hidden=root_hidden, aux_hidden=aux_hidden
            )
            self.branch_experts = PackedLatentBranchBank(n_branches, latent_dim, hidden=branch_hidden, max_norm=0.40)
            self.root_router_bias = nn.Linear(latent_dim, n_branches, bias=False)
            nn.init.zeros_(self.root_router_bias.weight)
            self.leaf_delta_w = nn.Parameter(torch.zeros(n_branches, max_leaves_per_branch, latent_dim))
        else:
            self.root_expert = None
            self.branch_experts = None
            self.root_router_bias = None
            self.leaf_delta_w = None

        self.log_temp = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))
        self.length_power_logit = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))
        self.alpha_sp = nn.Parameter(torch.tensor(0.75, dtype=torch.float32))
        self.alpha_lat = nn.Parameter(torch.tensor(0.55 if use_latent_experts else 0.0, dtype=torch.float32))
        self.route_sp_w = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        self.route_lat_w = nn.Parameter(torch.tensor(0.55 if use_latent_experts else 0.0, dtype=torch.float32))
        self.router_bias_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.leaf_delta_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.leaf_sp_mean_w = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        self.leaf_sp_max_w = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.leaf_lat_w = nn.Parameter(torch.tensor(0.50 if use_latent_experts else 0.0, dtype=torch.float32))
        self.path_weight = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.relax_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def get_root_facets(self, z_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.root_expert is None:
            return z_q.unsqueeze(1), None
        return self.root_expert(z_q)

    def get_branch_facets(self, z_fac: torch.Tensor, branch_id: int) -> torch.Tensor:
        if self.branch_experts is None:
            return z_fac
        bsz, nf, d = z_fac.shape
        out = self.branch_experts.forward_single_branch(z_fac.reshape(bsz * nf, d), branch_id)
        return out.view(bsz, nf, d)

    def global_term_weights(self, q_idx: torch.Tensor) -> torch.Tensor:
        if self.global_term_logits is None:
            return torch.ones(q_idx.shape, dtype=torch.float32, device=q_idx.device)
        raw = self.global_term_logits.index_select(0, q_idx)
        if self.training:
            raw = F.dropout(raw, p=0.15, training=True)
        return 1.0 + 0.55 * torch.tanh(raw)

    def branch_term_weights(self, branch_id: int, q_idx: torch.Tensor, zb_primary: torch.Tensor) -> torch.Tensor:
        if self.global_term_logits is None or self.branch_term_logits is None:
            return torch.ones(q_idx.shape, dtype=torch.float32, device=q_idx.device)
        g_raw = self.global_term_logits.index_select(0, q_idx)
        slots = self.branch_slot_table[branch_id].index_select(0, q_idx)
        in_b = slots < self.branch_vocab_k
        safe_slots = slots.clamp(max=self.branch_vocab_k - 1)
        b_raw = self.branch_term_logits[branch_id].index_select(0, safe_slots)
        if self.qmod_down is not None and self.qmod_up is not None:
            h = F.silu(F.linear(zb_primary, self.qmod_down[branch_id]))
            if self.qmod_drop is not None:
                h = self.qmod_drop(h)
            qmod_vec = F.linear(h, self.qmod_up[branch_id])
            b_raw = b_raw + 0.50 * torch.tanh(qmod_vec.index_select(0, safe_slots))
        b_raw = torch.where(in_b, b_raw, torch.zeros_like(b_raw))
        comb = g_raw + 0.65 * b_raw
        if self.training:
            comb = F.dropout(comb, p=0.15, training=True)
        return 1.0 + 0.55 * torch.tanh(comb)

    def branch_expansion_vec(self, branch_id: int, zb_primary: torch.Tensor) -> torch.Tensor | None:
        if self.exp_down is None or self.exp_up is None or self.exp_scale is None:
            return None
        h = F.silu(F.linear(zb_primary, self.exp_down[branch_id]))
        if self.exp_drop is not None:
            h = self.exp_drop(h)
        raw = F.linear(h, self.exp_up[branch_id])
        nrm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        bounded = raw * torch.clamp(0.55 / nrm, max=1.0)
        return torch.clamp(self.exp_scale, 0.0, 0.65) * bounded

    def root_lat_logits_facets(self, z_fac: torch.Tensor) -> torch.Tensor:
        bsz, nf, d = z_fac.shape
        flat = z_fac.reshape(bsz * nf, d)
        nb, np_k, _ = self.root_lat_protos.shape
        sims = torch.mm(flat, self.root_lat_protos.reshape(nb * np_k, d).T).view(bsz * nf, nb, np_k)
        scaled = (sims * 16.0).masked_fill(~self.root_lat_proto_mask.unsqueeze(0), -1e4)
        hop = torch.logsumexp(scaled, dim=-1) / 16.0
        if self.root_router_bias is not None:
            hop = hop + torch.clamp(self.router_bias_gate, 0.0, 0.65) * self.root_router_bias(flat)
        hop = hop.view(bsz, nf, nb)
        if nf == 1:
            return hop[:, 0, :]
        return torch.logsumexp(hop * 10.0, dim=1) / 10.0

    def leaf_lat_logits_facets(self, branch_id: int, zb_fac: torch.Tensor) -> torch.Tensor:
        bsz, nf, d = zb_fac.shape
        flat = zb_fac.reshape(bsz * nf, d)
        cents = self.leaf_lat_centroids[branch_id]
        valid = self.leaf_valid_mask[branch_id]
        base = torch.mm(flat, cents.T)
        if self.leaf_delta_w is not None:
            delta = torch.mm(flat, self.leaf_delta_w[branch_id].T)
            base = base + torch.clamp(self.leaf_delta_gate, 0.0, 0.65) * delta
        base = base.masked_fill(~valid.unsqueeze(0), -1e4).view(bsz, nf, -1)
        if nf == 1:
            return base[:, 0, :]
        return torch.logsumexp(base * 10.0, dim=1) / 10.0


@dataclass
class SparseHTMemConfig:
    n_branches: int = 16
    max_leaf_docs: int = 40
    root_overlap_ratio: float = 0.93
    n_lat_prototypes: int = 6
    n_sp_prototypes: int = 4
    latent_dim: int = 384
    branch_vocab_k: int = 512
    n_facets: int = 3
    root_hidden: int = 96
    aux_hidden: int = 48
    branch_hidden: int = 32
    term_mod_rank: int = 8
    exact_reg: float = 1e-3
    count_gamma: float = 1.5
    n_intra_leaf_negs: int = 8
    lse_p0_weight: float = 0.25
    soft_depth: int = 10
    soft_asym_rank: int = 32
    use_term_reweight: bool = True
    use_branch_qmod: bool = True
    use_branch_expansion: bool = True
    use_latent_experts: bool = True
    use_soft_tree: bool = True
    use_hop2_bridge: bool = True
    use_adaptive_beam: bool = True
    cold_length_power: float = 0.0
    train_device: str = "cpu"
    seed: int = 42


class SparseHTMemEngine:
    def __init__(self, cfg: SparseHTMemConfig | None = None):
        self.cfg = cfg or SparseHTMemConfig()
        if self.cfg.train_device == "mps" and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.n_docs = 0
        self.raw_vocab_dim = 0
        self.active_vocab_size = 0
        self.latent_dim = 0
        self.n_branches_actual = 0
        self.n_leaves_total = 0
        self.max_leaves_per_branch = 0

        self.active_vocab_ids: np.ndarray | None = None
        self.vocab_to_active: np.ndarray | None = None
        self.doc_raw_a: sparse.csr_matrix | None = None
        self.doc_hat_a: sparse.csr_matrix | None = None
        self.doc_norms: np.ndarray | None = None
        self.doc_norm_ratio: np.ndarray | None = None
        self.med_doc_norm: float = 1.0
        self.svd_u: np.ndarray | None = None
        self.doc_lat: np.ndarray | None = None

        self.root_lat_protos: np.ndarray | None = None
        self.root_lat_proto_mask: np.ndarray | None = None
        self.root_sp_protos_csr: sparse.csr_matrix | None = None
        self.root_sp_proto_mask: np.ndarray | None = None

        self.branch_leaf_lat_cents: np.ndarray | None = None
        self.branch_leaf_valid: np.ndarray | None = None
        self.branch_leaf_global: np.ndarray | None = None
        self.branch_leaf_sp_mean_csr: list[sparse.csr_matrix] = []
        self.branch_leaf_sp_max_csr: list[sparse.csr_matrix] = []

        self.branch_vocab_ids: list[np.ndarray] = []
        self.branch_slot_table: np.ndarray | None = None
        self.branch_doc_bvocab_csr: list[sparse.csr_matrix] = []

        self.leaf_doc_lists: list[np.ndarray] = []
        self.leaf_branch_ids: np.ndarray | None = None
        self.leaf_hat_csr: list[sparse.csr_matrix] = []
        self.leaf_lat_keys: list[np.ndarray] = []
        self.leaf_doc_norm_ratio: list[np.ndarray] = []
        self.leaf_bvocab_csr: list[sparse.csr_matrix] = []
        self.leaf_exact_ginv: list[np.ndarray] = []
        self.leaf_relax: list[np.ndarray] = []
        self.doc_to_leaves: dict[int, list[tuple[int, int, int]]] = {}

        self.model: SparseHTMemModule | None = None
        self.soft_tree: AnchoredSoftBinaryTree | None = None
        self.soft_index: SparseSoftLeafIndex | None = None
        self.hop2_bridge: Hop2LatentBridgeMLP | None = None
        self.repel_anchor: bool = True

        self.val_cal = {
            "use_soft_rescue": 0.0,
            "w_soft": 0.0,
            "w_hop2": 0.0,
            "prf_beta": 0.0,
            "hop2_lat_w": 0.0,
        }
        self._cpu_ready = False
        self._pos_map: np.ndarray | None = None
        self._q_dense_buf: np.ndarray | None = None

    def _project_csr_to_active(self, mat: sparse.csr_matrix) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
        n = mat.shape[0]
        indptr = np.zeros(n + 1, dtype=np.int64)
        col_chunks = []
        val_chunks = []
        v2a = self.vocab_to_active
        for i in range(n):
            s = mat.indptr[i]
            e = mat.indptr[i + 1]
            c = mat.indices[s:e]
            v = mat.data[s:e]
            mapped = v2a[c]
            keep = mapped >= 0
            mc = mapped[keep].astype(np.int32)
            mv = v[keep].astype(np.float32)
            if len(mc) > 1:
                ord_c = np.argsort(mc)
                mc = mc[ord_c]
                mv = mv[ord_c]
            col_chunks.append(mc)
            val_chunks.append(mv)
            indptr[i + 1] = indptr[i] + len(mc)
        total = int(indptr[-1])
        indices = np.concatenate(col_chunks) if total > 0 else np.empty(0, dtype=np.int32)
        data = np.concatenate(val_chunks) if total > 0 else np.empty(0, dtype=np.float32)
        raw_a = sparse.csr_matrix((data, indices, indptr), shape=(n, self.active_vocab_size), dtype=np.float32)
        raw_a.sort_indices()
        hat_a, norms = csr_l2_normalize(raw_a)
        return raw_a, hat_a, norms

    def project_queries(self, q_csr: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
        _, q_hat_a, _ = self._project_csr_to_active(q_csr)
        z_q = l2_normalize_np((q_hat_a @ self.svd_u).astype(np.float32))
        return q_hat_a, z_q

    def project_single_query_row(self, q_row: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = q_row.indices
        v = q_row.data
        mapped = self.vocab_to_active[c]
        keep = mapped >= 0
        q_idx = mapped[keep].astype(np.int32)
        q_val = v[keep].astype(np.float32)
        nrm = float(np.linalg.norm(q_val))
        q_hat = (q_val / nrm).astype(np.float32) if nrm > 1e-12 else q_val
        if len(q_idx) > 0:
            z_raw = q_hat @ self.svd_u[q_idx]
            zn = float(np.linalg.norm(z_raw))
            z_q = (z_raw / zn).astype(np.float32) if zn > 1e-12 else np.zeros(self.latent_dim, dtype=np.float32)
        else:
            z_q = np.zeros(self.latent_dim, dtype=np.float32)
        return q_idx, q_hat, z_q

    def fit_index(self, doc_csr: sparse.csr_matrix) -> "SparseHTMemEngine":
        self.n_docs, self.raw_vocab_dim = doc_csr.shape
        col_nnz = np.bincount(doc_csr.indices, minlength=self.raw_vocab_dim)
        self.active_vocab_ids = np.flatnonzero(col_nnz > 0).astype(np.int32)
        self.active_vocab_size = int(len(self.active_vocab_ids))
        self.vocab_to_active = np.full(self.raw_vocab_dim, -1, dtype=np.int32)
        self.vocab_to_active[self.active_vocab_ids] = np.arange(self.active_vocab_size, dtype=np.int32)

        self.doc_raw_a, self.doc_hat_a, self.doc_norms = self._project_csr_to_active(doc_csr)
        pos_norms = self.doc_norms[self.doc_norms > 1e-6]
        self.med_doc_norm = float(np.median(pos_norms)) if len(pos_norms) > 0 else 1.0
        self.doc_norm_ratio = np.clip(self.doc_norms / max(self.med_doc_norm, 1e-6), 0.05, 16.0).astype(np.float32)

        self._pos_map = np.full(self.active_vocab_size, -1, dtype=np.int32)
        self._q_dense_buf = np.zeros(self.active_vocab_size, dtype=np.float32)

        r = min(self.cfg.latent_dim, max(32, self.n_docs - 2), max(32, self.active_vocab_size - 2))
        n_iter = 5 if self.n_docs >= 10000 else 7
        svd = TruncatedSVD(n_components=r, n_iter=n_iter, random_state=self.cfg.seed)
        z_raw = svd.fit_transform(self.doc_hat_a).astype(np.float32)
        self.svd_u = svd.components_.T.astype(np.float32).copy()
        self.latent_dim = int(self.svd_u.shape[1])
        self.doc_lat = l2_normalize_np(z_raw)

        nb = min(
            self.cfg.n_branches,
            max(2, int(round(math.sqrt(self.n_docs / max(1, self.cfg.max_leaf_docs)) * 2.0))),
        )
        lbl0, c0_lat = fast_spherical_kmeans(self.doc_lat, n_clusters=nb, n_iters=12, seed=self.cfg.seed)
        for _ in range(2):
            grps = [np.flatnonzero(lbl0 == bi) for bi in range(nb)]
            non_empty = [g for g in grps if len(g) > 0]
            if len(non_empty) < 2:
                break
            sp_c = csr_group_mean_rows(self.doc_hat_a, non_empty, top_k=768)
            sp_sims = (self.doc_hat_a @ sp_c.T).toarray()
            lbl0 = np.argmax(sp_sims, axis=1).astype(np.int32)
            nb = len(non_empty)

        grps = [np.flatnonzero(lbl0 == bi) for bi in range(nb)]
        non_empty_ids = [bi for bi, g in enumerate(grps) if len(g) > 0]
        grps = [grps[bi] for bi in non_empty_ids]
        actual_nb = len(grps)

        sp_cents = csr_group_mean_rows(self.doc_hat_a, grps, top_k=768)
        lat_cents = np.vstack([l2_normalize_np(self.doc_lat[g].mean(axis=0, keepdims=True)) for g in grps])
        sp_s = (self.doc_hat_a @ sp_cents.T).toarray().astype(np.float32)
        lat_s = (self.doc_lat @ lat_cents.T).astype(np.float32)
        comb_s = 0.55 * sp_s + 0.45 * lat_s
        primary = np.argmax(comb_s, axis=1)
        best_v = comb_s[np.arange(self.n_docs), primary]
        buckets_list: list[list[int]] = [[] for _ in range(actual_nb)]
        for di in range(self.n_docs):
            p_b = int(primary[di])
            buckets_list[p_b].append(di)
            thresh = float(best_v[di]) * self.cfg.root_overlap_ratio
            row = comb_s[di]
            if actual_nb > 1:
                order = np.argsort(-row)
                sec = int(order[1]) if int(order[0]) == p_b else int(order[0])
                if float(row[sec]) >= thresh:
                    buckets_list[sec].append(di)

        valid_buckets = [np.asarray(b, dtype=np.int32) for b in buckets_list if len(b) > 0]
        actual_nb = len(valid_buckets)
        self.n_branches_actual = actual_nb

        n_lp = self.cfg.n_lat_prototypes
        n_sp = self.cfg.n_sp_prototypes
        root_lat_p = np.zeros((actual_nb, n_lp, self.latent_dim), dtype=np.float32)
        root_lat_m = np.zeros((actual_nb, n_lp), dtype=bool)
        root_sp_m = np.zeros((actual_nb, n_sp), dtype=bool)
        sp_proto_groups: list[np.ndarray] = []

        self.leaf_doc_lists = []
        leaf_branch_ids_list: list[int] = []
        branch_leaf_globals: list[list[int]] = []
        self.doc_to_leaves = {}

        kv = min(self.cfg.branch_vocab_k, self.active_vocab_size)
        self.branch_vocab_ids = []
        self.branch_slot_table = np.full((actual_nb, self.active_vocab_size), kv, dtype=np.int32)

        for b_idx, b_arr in enumerate(valid_buckets):
            b_lat = self.doc_lat[b_arr]
            lp = fit_prototypes_np(b_lat, n_lp, seed=self.cfg.seed + b_idx * 13 + 7)
            root_lat_p[b_idx, : len(lp)] = lp
            root_lat_m[b_idx, : len(lp)] = True

            k_sp_b = max(1, min(n_sp, len(b_arr)))
            sp_lbl, _ = fast_spherical_kmeans(b_lat, n_clusters=k_sp_b, n_iters=8, seed=self.cfg.seed + b_idx * 31 + 3)
            sp_sub = [b_arr[sp_lbl == c] for c in range(k_sp_b)]
            sp_sub = [g for g in sp_sub if len(g) > 0]
            for j in range(n_sp):
                if j < len(sp_sub):
                    sp_proto_groups.append(sp_sub[j])
                    root_sp_m[b_idx, j] = True
                else:
                    sp_proto_groups.append(np.empty(0, dtype=np.int32))

            b_mass = np.asarray(self.doc_hat_a[b_arr].sum(axis=0)).ravel()
            nz_cols = np.flatnonzero(b_mass > 0)
            if len(nz_cols) > kv:
                top_local = np.argpartition(-b_mass[nz_cols], kv - 1)[:kv]
                b_vids = nz_cols[top_local]
                b_vids = b_vids[np.argsort(-b_mass[b_vids])].astype(np.int32)
            else:
                b_vids = nz_cols[np.argsort(-b_mass[nz_cols])].astype(np.int32)
                if len(b_vids) < kv:
                    pad_c = np.setdiff1d(np.arange(self.active_vocab_size, dtype=np.int32), b_vids)[: kv - len(b_vids)]
                    b_vids = np.concatenate([b_vids, pad_c])
            self.branch_vocab_ids.append(b_vids)
            self.branch_slot_table[b_idx, b_vids] = np.arange(len(b_vids), dtype=np.int32)

            chunks = split_to_bounded_leaves(
                b_arr, b_lat, max_leaf_docs=self.cfg.max_leaf_docs, seed=self.cfg.seed + 1000 + b_idx
            )
            g_ids = []
            for loc_li, l_docs in enumerate(chunks):
                g_id = len(self.leaf_doc_lists)
                self.leaf_doc_lists.append(l_docs.astype(np.int32))
                leaf_branch_ids_list.append(b_idx)
                g_ids.append(g_id)
                for di in l_docs:
                    self.doc_to_leaves.setdefault(int(di), []).append((b_idx, loc_li, g_id))
            branch_leaf_globals.append(g_ids)

        self.root_lat_protos = root_lat_p
        self.root_lat_proto_mask = root_lat_m
        self.root_sp_proto_mask = root_sp_m
        self.root_sp_protos_csr = csr_group_mean_rows(self.doc_hat_a, sp_proto_groups, top_k=512)

        self.n_leaves_total = len(self.leaf_doc_lists)
        self.leaf_branch_ids = np.asarray(leaf_branch_ids_list, dtype=np.int32)
        self.max_leaves_per_branch = max(len(g) for g in branch_leaf_globals)

        leaf_mean_all = csr_group_mean_rows(self.doc_hat_a, self.leaf_doc_lists, top_k=384)
        doc_scaled_a = (sparse.diags(np.power(self.doc_norm_ratio, 0.55).astype(np.float32)) @ self.doc_hat_a).tocsr()
        leaf_max_all = csr_group_max_rows(doc_scaled_a, self.leaf_doc_lists, top_k=384, norm_power=0.35)

        self.leaf_hat_csr = []
        self.leaf_lat_keys = []
        self.leaf_doc_norm_ratio = []
        self.leaf_bvocab_csr = []
        self.leaf_exact_ginv = []
        self.leaf_relax = []
        leaf_lat_flat = np.zeros((self.n_leaves_total, self.latent_dim), dtype=np.float32)

        self.branch_doc_bvocab_csr = []
        doc_csc = self.doc_hat_a.tocsc()
        for b_idx in range(actual_nb):
            b_vids = self.branch_vocab_ids[b_idx]
            self.branch_doc_bvocab_csr.append(doc_csc[:, b_vids].tocsr())

        for g_id, d_arr in enumerate(self.leaf_doc_lists):
            b_idx = int(self.leaf_branch_ids[g_id])
            sub_hat = self.doc_hat_a[d_arr].tocsr()
            sub_hat.sort_indices()
            self.leaf_hat_csr.append(sub_hat)
            lk = self.doc_lat[d_arr]
            self.leaf_lat_keys.append(lk)
            self.leaf_doc_norm_ratio.append(self.doc_norm_ratio[d_arr])
            leaf_lat_flat[g_id] = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]
            self.leaf_bvocab_csr.append(self.branch_doc_bvocab_csr[b_idx][d_arr].tocsr())

            gram = (sub_hat @ sub_hat.T).toarray().astype(np.float32)
            cnt = len(d_arr)
            reg_gram = gram + self.cfg.exact_reg * np.eye(cnt, dtype=np.float32)
            self.leaf_exact_ginv.append(np.linalg.inv(reg_gram).astype(np.float32))
            self.leaf_relax.append(compute_leaf_relax_from_gram(gram, beta=12.0))

        b_leaf_lat = np.zeros((actual_nb, self.max_leaves_per_branch, self.latent_dim), dtype=np.float32)
        b_leaf_valid = np.zeros((actual_nb, self.max_leaves_per_branch), dtype=bool)
        b_leaf_global = np.zeros((actual_nb, self.max_leaves_per_branch), dtype=np.int32)
        self.branch_leaf_sp_mean_csr = []
        self.branch_leaf_sp_max_csr = []

        for b_idx, g_ids in enumerate(branch_leaf_globals):
            cnt = len(g_ids)
            b_leaf_lat[b_idx, :cnt] = leaf_lat_flat[g_ids]
            b_leaf_valid[b_idx, :cnt] = True
            b_leaf_global[b_idx, :cnt] = np.asarray(g_ids, dtype=np.int32)
            self.branch_leaf_sp_mean_csr.append(leaf_mean_all[g_ids].tocsr())
            self.branch_leaf_sp_max_csr.append(leaf_max_all[g_ids].tocsr())

        self.branch_leaf_lat_cents = b_leaf_lat
        self.branch_leaf_valid = b_leaf_valid
        self.branch_leaf_global = b_leaf_global
        return self

    def parameter_count(self) -> int:
        total = 0
        if self.model is not None:
            total += sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if self.soft_tree is not None:
            total += sum(p.numel() for p in self.soft_tree.parameters() if p.requires_grad)
        if self.hop2_bridge is not None:
            total += sum(p.numel() for p in self.hop2_bridge.parameters() if p.requires_grad)
        return total

    def search_cold_single(
        self,
        q_row: sparse.csr_matrix,
        beam_branches: int = 6,
        beam_leaves: int = 16,
        top_k: int = 100,
        length_power: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        lp = self.cfg.cold_length_power if length_power is None else length_power
        q_idx, q_hat, _ = self.project_single_query_row(q_row)
        if len(q_idx) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0

        qd = self._q_dense_buf
        qd[q_idx] = q_hat

        r_raw = self.root_sp_protos_csr.dot(qd).reshape(self.n_branches_actual, self.cfg.n_sp_prototypes)
        r_masked = np.where(self.root_sp_proto_mask, r_raw * 16.0, -1e4)
        rm = r_masked.max(axis=1, keepdims=True)
        r_logits = (rm[:, 0] + np.log(np.exp(r_masked - rm).sum(axis=1) + 1e-12)) / 16.0

        kb = min(beam_branches, self.n_branches_actual)
        top_b = np.argpartition(-r_logits, kb - 1)[:kb] if kb < self.n_branches_actual else np.arange(self.n_branches_actual)
        top_b = top_b[np.argsort(-r_logits[top_b])]

        leaf_cands: list[tuple[float, int]] = []
        for bid_raw in top_b:
            bid = int(bid_raw)
            l_mean = self.branch_leaf_sp_mean_csr[bid].dot(qd)
            l_max = self.branch_leaf_sp_max_csr[bid].dot(qd)
            l_sc = 0.50 * l_mean + 0.50 * l_max + 0.25 * float(r_logits[bid])
            n_val = len(l_mean)
            g_arr = self.branch_leaf_global[bid, :n_val]
            for loc_l in range(n_val):
                leaf_cands.append((float(l_sc[loc_l]), int(g_arr[loc_l])))

        leaf_cands.sort(key=lambda x: -x[0])
        chosen = leaf_cands[: min(beam_leaves, len(leaf_cands))]

        doc_scores: dict[int, float] = {}
        touched: set[int] = set()
        exp_pow = 1.0 - lp
        for _, g_id in chosen:
            sc = self.leaf_hat_csr[g_id].dot(qd)
            if abs(exp_pow) > 1e-4:
                sc = sc * np.power(self.leaf_doc_norm_ratio[g_id], exp_pow)
            d_ids = self.leaf_doc_lists[g_id]
            for di, val in zip(d_ids, sc):
                di_i = int(di)
                touched.add(di_i)
                fv = float(val)
                if di_i not in doc_scores or fv > doc_scores[di_i]:
                    doc_scores[di_i] = fv

        qd[q_idx] = 0.0
        if not doc_scores:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0
        items = sorted(doc_scores.items(), key=lambda kv: -kv[1])[:top_k]
        ids = np.array([x[0] for x in items], dtype=np.int32)
        scs = np.array([x[1] for x in items], dtype=np.float32)
        return ids, scs, len(touched)

    def exact_pointing_r1(
        self,
        probe_indices: np.ndarray,
        beam_branches: int = 6,
        beam_leaves: int = 16,
    ) -> tuple[float, float]:
        id_hits = 0
        vec_hits = 0
        qd = self._q_dense_buf
        for pi_raw in probe_indices:
            pi = int(pi_raw)
            s = self.doc_hat_a.indptr[pi]
            e = self.doc_hat_a.indptr[pi + 1]
            q_idx = self.doc_hat_a.indices[s:e]
            q_hat = self.doc_hat_a.data[s:e]
            if len(q_idx) == 0:
                continue
            qd[q_idx] = q_hat

            r_raw = self.root_sp_protos_csr.dot(qd).reshape(self.n_branches_actual, self.cfg.n_sp_prototypes)
            r_masked = np.where(self.root_sp_proto_mask, r_raw * 16.0, -1e4)
            rm = r_masked.max(axis=1, keepdims=True)
            r_logits = (rm[:, 0] + np.log(np.exp(r_masked - rm).sum(axis=1) + 1e-12)) / 16.0

            kb = min(beam_branches, self.n_branches_actual)
            top_b = np.argpartition(-r_logits, kb - 1)[:kb] if kb < self.n_branches_actual else np.arange(self.n_branches_actual)
            leaf_cands: list[tuple[float, int]] = []
            for bid_raw in top_b:
                bid = int(bid_raw)
                l_mean = self.branch_leaf_sp_mean_csr[bid].dot(qd)
                l_max = self.branch_leaf_sp_max_csr[bid].dot(qd)
                l_sc = 0.50 * l_mean + 0.50 * l_max + 0.25 * float(r_logits[bid])
                g_arr = self.branch_leaf_global[bid, : len(l_mean)]
                for loc_l in range(len(l_mean)):
                    leaf_cands.append((float(l_sc[loc_l]), int(g_arr[loc_l])))

            leaf_cands.sort(key=lambda x: -x[0])
            chosen = leaf_cands[: min(beam_leaves, len(leaf_cands))]

            best_energy = -1e9
            best_g = -1
            best_s = None
            for _, g_id in chosen:
                s_vec = self.leaf_hat_csr[g_id].dot(qd)
                e_max = float(s_vec.max()) if len(s_vec) > 0 else -1e9
                if e_max > best_energy:
                    best_energy = e_max
                    best_g = g_id
                    best_s = s_vec

            qd[q_idx] = 0.0
            if best_g < 0 or best_s is None:
                continue
            delta_out = self.leaf_exact_ginv[best_g] @ best_s
            slot = int(np.argmax(delta_out))
            pred = int(self.leaf_doc_lists[best_g][slot])
            if pred == pi:
                id_hits += 1
                vec_hits += 1
            else:
                cos_v = float(self.doc_hat_a[pred].multiply(self.doc_hat_a[pi]).sum())
                if cos_v >= 0.9999:
                    vec_hits += 1
        denom = max(1, len(probe_indices))
        return id_hits / denom, vec_hits / denom

    def _compute_branch_leaf_targets(self, pos_list: list[int]) -> tuple[np.ndarray, dict[int, np.ndarray], list[int]]:
        nb = self.n_branches_actual
        max_l = self.max_leaves_per_branch
        b_counts = np.zeros(nb, dtype=np.float32)
        l_counts: dict[int, np.ndarray] = {}
        gold_leaves: list[int] = []
        for di in pos_list:
            for b_id, loc_l, g_id in self.doc_to_leaves.get(int(di), []):
                b_counts[b_id] += 1.0
                if b_id not in l_counts:
                    l_counts[b_id] = np.zeros(max_l, dtype=np.float32)
                l_counts[b_id][loc_l] += 1.0
                gold_leaves.append(g_id)
        gamma = self.cfg.count_gamma
        b_w = np.power(b_counts, gamma)
        bs = float(b_w.sum())
        if bs > 1e-8:
            b_w /= bs
        l_map: dict[int, np.ndarray] = {}
        for b_id, vec in l_counts.items():
            vw = np.power(vec, gamma)
            vs = float(vw.sum())
            if vs > 1e-8:
                vw /= vs
            l_map[b_id] = vw
        return b_w, l_map, list(dict.fromkeys(gold_leaves))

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
            for di in self.leaf_doc_lists[g_id]:
                di_i = int(di)
                if di_i not in pos_set:
                    pool.append(di_i)
        if not pool:
            return []
        pool = list(dict.fromkeys(pool))
        if len(pool) <= n_negs:
            return pool
        pick = rng.choice(len(pool), size=n_negs, replace=False)
        return [pool[int(i)] for i in pick]

    def fit_e2e(
        self,
        train_q_csr: sparse.csr_matrix,
        train_pos_lists: list[list[int]],
        val_q_csr: sparse.csr_matrix | None = None,
        val_pos_lists: list[list[int]] | None = None,
        val_qids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        val_qrels: dict[str, dict[str, int]] | None = None,
        beam_branches: int = 6,
        beam_leaves: int = 16,
        extra_metric: str = "AllGold@10",
        epochs: int = 16,
        soft_epochs: int = 24,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        eval_fn=None,
    ) -> "SparseHTMemEngine":
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        tr_hat_a, tr_z = self.project_queries(train_q_csr)
        n_tr = tr_hat_a.shape[0]
        kv = len(self.branch_vocab_ids[0])

        self.model = SparseHTMemModule(
            active_vocab_size=self.active_vocab_size,
            latent_dim=self.latent_dim,
            n_branches=self.n_branches_actual,
            max_leaves_per_branch=self.max_leaves_per_branch,
            branch_vocab_k=kv,
            branch_vocab_slot_table=self.branch_slot_table,
            root_lat_protos=self.root_lat_protos,
            root_lat_proto_mask=self.root_lat_proto_mask,
            leaf_lat_centroids=self.branch_leaf_lat_cents,
            leaf_valid_mask=self.branch_leaf_valid,
            n_facets=self.cfg.n_facets,
            root_hidden=self.cfg.root_hidden,
            aux_hidden=self.cfg.aux_hidden,
            branch_hidden=self.cfg.branch_hidden,
            term_mod_rank=self.cfg.term_mod_rank,
            use_term_reweight=self.cfg.use_term_reweight,
            use_branch_qmod=self.cfg.use_branch_qmod,
            use_branch_expansion=self.cfg.use_branch_expansion,
            use_latent_experts=self.cfg.use_latent_experts,
        ).to(self.device)

        tr_q_idx: list[np.ndarray] = []
        tr_q_val: list[np.ndarray] = []
        tr_root_sp_ov: list[np.ndarray] = []
        n_rp_tot = self.n_branches_actual * self.cfg.n_sp_prototypes
        all_rp_rows = np.arange(n_rp_tot, dtype=np.int32)
        for qi in range(n_tr):
            s = tr_hat_a.indptr[qi]
            e = tr_hat_a.indptr[qi + 1]
            c = tr_hat_a.indices[s:e]
            v = tr_hat_a.data[s:e]
            tr_q_idx.append(c)
            tr_q_val.append(v)
            tr_root_sp_ov.append(extract_overlap_dense(self.root_sp_protos_csr, all_rp_rows, c, self._pos_map))

        b_targets_np = np.zeros((n_tr, self.n_branches_actual), dtype=np.float32)
        l_targets_all: list[dict[int, np.ndarray]] = []
        pos_sets = [set(p) for p in train_pos_lists]
        for qi in range(n_tr):
            bw, lw_map, _ = self._compute_branch_leaf_targets(train_pos_lists[qi])
            b_targets_np[qi] = bw
            l_targets_all.append(lw_map)

        tr_z_t = torch.from_numpy(tr_z).to(self.device)
        b_targets_t = torch.from_numpy(b_targets_np).to(self.device)
        doc_lat_t = torch.from_numpy(self.doc_lat).to(self.device)
        doc_norm_ratio_t = torch.from_numpy(self.doc_norm_ratio).to(self.device)
        root_sp_mask_t = torch.tensor(self.root_sp_proto_mask, dtype=torch.bool, device=self.device)

        term_params = []
        other_params = []
        for pname, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "term_logits" in pname:
                term_params.append(p)
            else:
                other_params.append(p)
        param_groups = [{"params": other_params, "lr": lr, "weight_decay": weight_decay}]
        if term_params:
            param_groups.append({"params": term_params, "lr": lr * 0.75, "weight_decay": 0.08})
        opt = torch.optim.AdamW(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        use_real_val = (
            val_q_csr is not None
            and val_qids is not None
            and doc_ids is not None
            and val_qrels is not None
            and eval_fn is not None
            and len(val_qids) > 0
        )
        best_val = -1.0
        best_state = copy.deepcopy(self.model.state_dict())

        for ep in range(epochs):
            self.model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                zb = tr_z_t[b_idx]
                bt = b_targets_t[b_idx]
                opt.zero_grad(set_to_none=True)

                z_fac, z_deltas = self.model.get_root_facets(zb)
                r_lat_logits = self.model.root_lat_logits_facets(z_fac)

                r_sp_list = []
                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    q_c = tr_q_idx[qi_raw]
                    if len(q_c) == 0:
                        r_sp_list.append(torch.zeros(self.n_branches_actual, device=self.device))
                        continue
                    q_c_t = torch.from_numpy(q_c).to(self.device, dtype=torch.long)
                    q_v_t = torch.from_numpy(tr_q_val[qi_raw]).to(self.device)
                    w_g = self.model.global_term_weights(q_c_t)
                    ov_t = torch.from_numpy(tr_root_sp_ov[qi_raw]).to(self.device)
                    sp_p = torch.mv(ov_t, q_v_t * w_g).view(self.n_branches_actual, self.cfg.n_sp_prototypes)
                    sp_p = (sp_p * 16.0).masked_fill(~root_sp_mask_t, -1e4)
                    r_sp_list.append(torch.logsumexp(sp_p, dim=-1) / 16.0)
                r_sp_logits = torch.stack(r_sp_list, dim=0)

                w_rsp = torch.clamp(self.model.route_sp_w, 0.05, 2.0)
                w_rlat = torch.clamp(self.model.route_lat_w, 0.0, 2.0) if self.cfg.use_latent_experts else 0.0
                r_logits = w_rsp * r_sp_logits + w_rlat * r_lat_logits
                temp = torch.exp(self.model.log_temp).clamp(4.0, 40.0)
                loss_root = -(bt * F.log_softmax(r_logits * temp, dim=-1)).sum(dim=-1).mean()

                batch_reps = []
                for bi in range(bsz):
                    qi_raw = int(b_idx[bi])
                    ps = train_pos_lists[qi_raw]
                    if ps:
                        batch_reps.append((bi, qi_raw, int(ps[int(rng.integers(0, len(ps)))])))

                branch_items: dict[int, list[tuple[int, int, list[int], np.ndarray, list[int], float]]] = {}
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
                    rand_negs = [int(x) for x in rng.integers(0, self.n_docs, size=64) if int(x) not in pos_set][:48]
                    base_negs = inbatch_negs + rand_negs
                    if not base_negs:
                        continue

                    b_doc_map: dict[int, list[tuple[int, int]]] = {}
                    for di in pos_list:
                        for b_id, _, g_id in self.doc_to_leaves.get(int(di), []):
                            b_doc_map.setdefault(b_id, []).append((g_id, int(di)))

                    top_b_list = sorted(b_map.keys(), key=lambda x: -b_targets_np[qi_raw, x])[:5]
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
                        negs = (intra_negs + base_negs)[:72]
                        branch_items.setdefault(bid, []).append((bi, qi_raw, b_docs, b_map[bid], negs, qw))
                    valid_count += 1

                if valid_count == 0 or not branch_items:
                    continue

                loss_leaf = torch.zeros((), device=self.device)
                loss_nce = torch.zeros((), device=self.device)
                exp_pow = 1.0 - torch.sigmoid(self.model.length_power_logit)
                a_sp = torch.clamp(self.model.alpha_sp, 0.05, 3.0)
                a_lat = torch.clamp(self.model.alpha_lat, 0.0, 2.5) if self.cfg.use_latent_experts else 0.0
                w_lmean = torch.clamp(self.model.leaf_sp_mean_w, 0.0, 2.0)
                w_lmax = torch.clamp(self.model.leaf_sp_max_w, 0.0, 2.0)
                w_llat = torch.clamp(self.model.leaf_lat_w, 0.0, 2.0) if self.cfg.use_latent_experts else 0.0

                for bid, items in branch_items.items():
                    bis = [it[0] for it in items]
                    zb_fac = self.model.get_branch_facets(z_fac[bis], bid)
                    l_lat_all = self.model.leaf_lat_logits_facets(bid, zb_fac)
                    n_val_l = int(self.branch_leaf_valid[bid].sum())
                    val_l_rows = np.arange(n_val_l, dtype=np.int32)
                    l_mean_csr = self.branch_leaf_sp_mean_csr[bid]
                    l_max_csr = self.branch_leaf_sp_max_csr[bid]
                    b_bv_csr = self.branch_doc_bvocab_csr[bid]

                    for loc_i, (_, qi_raw, b_pos, lt_np, negs, qw) in enumerate(items):
                        q_c = tr_q_idx[qi_raw]
                        zb_i = zb_fac[loc_i]
                        zb_0 = zb_i[0]
                        cand_ids = b_pos + negs
                        n_p = len(b_pos)

                        if len(q_c) > 0:
                            q_c_t = torch.from_numpy(q_c).to(self.device, dtype=torch.long)
                            q_v_t = torch.from_numpy(tr_q_val[qi_raw]).to(self.device)
                            w_b = self.model.branch_term_weights(bid, q_c_t, zb_0)
                            wq = q_v_t * w_b

                            lm_ov = torch.from_numpy(extract_overlap_dense(l_mean_csr, val_l_rows, q_c, self._pos_map)).to(self.device)
                            lx_ov = torch.from_numpy(extract_overlap_dense(l_max_csr, val_l_rows, q_c, self._pos_map)).to(self.device)
                            l_sp_sc = w_lmean * torch.mv(lm_ov, wq) + w_lmax * torch.mv(lx_ov, wq)
                            if n_val_l < self.max_leaves_per_branch:
                                pad = torch.full((self.max_leaves_per_branch - n_val_l,), -1e4, device=self.device)
                                l_sp_full = torch.cat([l_sp_sc, pad], dim=0)
                            else:
                                l_sp_full = l_sp_sc

                            cand_ov = torch.from_numpy(extract_overlap_dense(self.doc_hat_a, cand_ids, q_c, self._pos_map)).to(self.device)
                            cand_sp = torch.mv(cand_ov, wq) * torch.pow(doc_norm_ratio_t[cand_ids], exp_pow)
                        else:
                            l_sp_full = torch.zeros(self.max_leaves_per_branch, device=self.device)
                            cand_sp = torch.zeros(len(cand_ids), device=self.device)

                        exp_vec = self.model.branch_expansion_vec(bid, zb_0)
                        if exp_vec is not None:
                            bv_mat = torch.from_numpy(b_bv_csr[cand_ids].toarray().astype(np.float32)).to(self.device)
                            cand_sp = cand_sp + torch.mv(bv_mat, exp_vec)

                        l_tot_logits = l_sp_full + w_llat * l_lat_all[loc_i]
                        l_logp = F.log_softmax(l_tot_logits * temp, dim=-1)
                        lt = torch.from_numpy(lt_np).to(self.device)
                        loss_leaf = loss_leaf - qw * (lt * l_logp).sum()

                        if self.cfg.use_latent_experts:
                            lat_mat = torch.mm(zb_i, doc_lat_t[cand_ids].T)
                            if self.cfg.n_facets > 1:
                                lat_s = torch.logsumexp(lat_mat * 12.0, dim=0) / 12.0
                            else:
                                lat_s = lat_mat[0]
                            cand_tot = a_sp * cand_sp + a_lat * lat_s
                            pos_p0 = a_sp * cand_sp[:n_p] + a_lat * lat_mat[0, :n_p]
                            neg_p0 = a_sp * cand_sp[n_p:] + a_lat * lat_mat[0, n_p:]
                        else:
                            cand_tot = a_sp * cand_sp
                            pos_p0 = cand_tot[:n_p]
                            neg_p0 = cand_tot[n_p:]

                        pos_s = cand_tot[:n_p]
                        neg_s = cand_tot[n_p:]
                        lse_neg = torch.logsumexp(neg_s * temp, dim=0)
                        nce_multi = (torch.logaddexp(pos_s * temp, lse_neg.expand_as(pos_s)) - pos_s * temp).mean()
                        if self.cfg.use_latent_experts and self.cfg.n_facets > 1 and self.cfg.lse_p0_weight > 0.0:
                            p0t = pos_p0 * temp
                            n0t = neg_p0 * temp
                            lse_p0 = torch.logsumexp(torch.cat([p0t, n0t], dim=0), dim=0) - torch.logsumexp(p0t, dim=0) + math.log(n_p)
                            nce_val = (1.0 - self.cfg.lse_p0_weight) * nce_multi + self.cfg.lse_p0_weight * lse_p0
                        else:
                            nce_val = nce_multi
                        loss_nce = loss_nce + qw * nce_val

                loss_div = torch.zeros((), device=self.device)
                if self.cfg.use_latent_experts and z_deltas is not None and self.cfg.n_facets > 1 and multi_idx:
                    dn = F.normalize(z_deltas[multi_idx], p=2, dim=-1)
                    gram_d = torch.bmm(dn, dn.transpose(1, 2))
                    eye_d = torch.eye(self.cfg.n_facets, device=self.device).unsqueeze(0)
                    off = (gram_d * (1.0 - eye_d)).pow(2)
                    loss_div = off.sum(dim=(1, 2)).mean() / max(1, self.cfg.n_facets * (self.cfg.n_facets - 1))

                reg_term = torch.zeros((), device=self.device)
                if self.model.global_term_logits is not None:
                    reg_term = 2e-3 * self.model.global_term_logits.pow(2).mean()
                if self.model.branch_term_logits is not None:
                    reg_term = reg_term + 3e-3 * self.model.branch_term_logits.pow(2).mean()

                loss = (
                    (loss_nce / valid_count)
                    + 0.65 * loss_root
                    + 0.45 * (loss_leaf / valid_count)
                    + 0.03 * loss_div
                    + reg_term
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
                opt.step()
            sched.step()

            if use_real_val and (ep % 2 == 1 or ep == epochs - 1):
                self._prepare_cpu()
                rk_v = {}
                for vi, qid in enumerate(val_qids):
                    ids, _, _ = self.search_e2e_single(
                        val_q_csr[vi],
                        beam_branches=beam_branches,
                        beam_leaves=beam_leaves,
                        top_k=100,
                        use_soft_rescue=False,
                        w_soft=0.0,
                        w_hop2=0.0,
                    )
                    rk_v[qid] = [doc_ids[int(di)] for di in ids]
                m_v = eval_fn(rk_v, val_qrels)
                v_score = (
                    0.45 * m_v["nDCG@10"]
                    + 0.15 * m_v["MRR@10"]
                    + 0.25 * m_v["Recall@10"]
                    + 0.15 * m_v.get(extra_metric, m_v["Recall@10"])
                )
                if v_score > best_val:
                    best_val = v_score
                    best_state = copy.deepcopy(self.model.state_dict())
                self.model.to(self.device)
                self._cpu_ready = False

        self.model.load_state_dict(best_state)
        self.model.eval()

        if self.cfg.use_soft_tree and self.cfg.use_latent_experts:
            val_z = self.project_queries(val_q_csr)[1] if val_q_csr is not None else None
            self._fit_soft_tree(tr_z, train_pos_lists, val_z, val_pos_lists, epochs=soft_epochs, batch_size=batch_size)

        if self.cfg.use_hop2_bridge and self.cfg.use_latent_experts:
            self._fit_hop2_bridge(tr_z, train_pos_lists, epochs=min(14, epochs), batch_size=batch_size)

        self._prepare_cpu()

        if use_real_val:
            self.calibrate_on_val(
                val_q_csr,
                val_qids,
                doc_ids,
                val_qrels,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                extra_metric=extra_metric,
                eval_fn=eval_fn,
            )
        return self

    def _fit_soft_tree(
        self,
        tr_z: np.ndarray,
        train_pos_lists: list[list[int]],
        val_z: np.ndarray | None,
        val_pos_lists: list[list[int]] | None,
        epochs: int = 24,
        batch_size: int = 32,
    ):
        k_np = self.doc_lat
        depth = min(self.cfg.soft_depth, max(6, int(math.ceil(math.log2(max(64, self.n_docs))))))
        init_w, init_b = build_bisecting_tree_init(k_np, depth=depth, seed=self.cfg.seed)
        self.soft_tree = AnchoredSoftBinaryTree(
            dim=self.latent_dim,
            depth=depth,
            init_w=init_w,
            init_b=init_b,
            asym_rank=self.cfg.soft_asym_rank,
        ).to(self.device)

        self.model.to(self.device).eval()
        with torch.no_grad():
            tr_fac = self.model.get_root_facets(torch.from_numpy(tr_z).to(self.device))[0].detach()
            val_fac = (
                self.model.get_root_facets(torch.from_numpy(val_z).to(self.device))[0].detach()
                if val_z is not None
                else None
            )

        k_t = torch.from_numpy(k_np).to(self.device)
        opt = torch.optim.AdamW(self.soft_tree.parameters(), lr=4e-3, weight_decay=1e-2)
        rng = np.random.default_rng(self.cfg.seed + 77)
        best_val = -1.0
        best_st = copy.deepcopy(self.soft_tree.state_dict())

        for _ in range(epochs):
            self.soft_tree.train()
            perm = rng.permutation(len(tr_z))
            for start in range(0, len(tr_z), batch_size):
                b_idx = perm[start : start + batch_size]
                bsz = len(b_idx)
                qf = tr_fac[b_idx]
                pos_pick = []
                co_a = []
                co_b = []
                for bi in b_idx:
                    ps = train_pos_lists[int(bi)]
                    if not ps:
                        continue
                    p0 = ps[int(rng.integers(0, len(ps)))]
                    pos_pick.append(p0)
                    if len(ps) > 1:
                        p1 = ps[int(rng.integers(0, len(ps)))]
                        if p1 != p0:
                            co_a.append(p0)
                            co_b.append(p1)
                if len(pos_pick) != bsz:
                    continue
                neg_pick = rng.integers(0, self.n_docs, size=max(32, bsz * 2))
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
                    for s0 in range(0, self.n_docs, 1024):
                        pd_all.append(F.normalize(self.soft_tree.level_probs(k_t[s0 : s0 + 1024], is_query=False), p=2, dim=-1))
                    pd_v = torch.cat(pd_all, dim=0)
                    sc = torch.mm(pq_v, pd_v.T)
                    hits = []
                    for i, ps in enumerate(val_pos_lists):
                        t10 = set(torch.topk(sc[i], k=min(10, self.n_docs)).indices.cpu().tolist())
                        hits.append(len(set(ps) & t10) / float(min(10, len(ps))))
                    vs = float(np.mean(hits))
                    if vs > best_val:
                        best_val = vs
                        best_st = copy.deepcopy(self.soft_tree.state_dict())

        self.soft_tree.load_state_dict(best_st)
        self.soft_tree.eval()

        doc_probs = []
        with torch.no_grad():
            for s0 in range(0, self.n_docs, 1024):
                p_b = self.soft_tree.level_probs(k_t[s0 : s0 + 1024], is_query=False).cpu().numpy()
                doc_probs.append(p_b)
        top_kd = 4 if self.n_docs >= 10000 else 6
        self.soft_index = SparseSoftLeafIndex.build(np.vstack(doc_probs), top_kd=top_kd, cap_mult=2.6)

    def _fit_hop2_bridge(
        self,
        tr_z: np.ndarray,
        train_pos_lists: list[list[int]],
        epochs: int = 12,
        batch_size: int = 32,
    ):
        k_np = self.doc_lat
        pairs_q = []
        pairs_a = []
        pairs_t = []
        pair_cos_list = []

        self.model.to(self.device).eval()
        with torch.no_grad():
            q0_all = self.model.get_root_facets(torch.from_numpy(tr_z).to(self.device))[0][:, 0, :].cpu().numpy()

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
        self.hop2_bridge = Hop2LatentBridgeMLP(self.latent_dim, hidden=128).to(self.device)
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
                neg_ids = torch.from_numpy(rng.integers(0, self.n_docs, size=64)).to(self.device)
                pos_k = k_t[pt_t[idx]]
                neg_k = k_t[neg_ids]
                pos_s = (q2 * pos_k).sum(dim=-1, keepdim=True) * 16.0
                neg_s = torch.mm(q2, neg_k.T) * 16.0
                logits = torch.cat([pos_s, neg_s], dim=1)
                loss = F.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long, device=self.device))
                loss.backward()
                opt.step()
        self.hop2_bridge.eval()

    def _prepare_cpu(self):
        if self.model is not None:
            self.model.cpu().eval()
            with torch.no_grad():
                self._w_glob_np = (
                    (1.0 + 0.55 * torch.tanh(self.model.global_term_logits)).numpy().astype(np.float32)
                    if self.model.global_term_logits is not None
                    else np.ones(self.active_vocab_size, dtype=np.float32)
                )
                self._g_raw_np = (
                    self.model.global_term_logits.numpy().astype(np.float32)
                    if self.model.global_term_logits is not None
                    else None
                )
                self._b_raw_np = (
                    self.model.branch_term_logits.numpy().astype(np.float32)
                    if self.model.branch_term_logits is not None
                    else None
                )
                self._qmod_down_np = (
                    self.model.qmod_down.numpy().astype(np.float32) if self.model.qmod_down is not None else None
                )
                self._qmod_up_np = (
                    self.model.qmod_up.numpy().astype(np.float32) if self.model.qmod_up is not None else None
                )
                self._exp_down_np = (
                    self.model.exp_down.numpy().astype(np.float32) if self.model.exp_down is not None else None
                )
                self._exp_up_np = (
                    self.model.exp_up.numpy().astype(np.float32) if self.model.exp_up is not None else None
                )
                self._exp_scale_f = (
                    float(torch.clamp(self.model.exp_scale, 0.0, 0.65).item()) if self.model.exp_scale is not None else 0.0
                )
                self._exp_pow_f = float(1.0 - torch.sigmoid(self.model.length_power_logit).item())
                self._a_sp_f = float(torch.clamp(self.model.alpha_sp, 0.05, 3.0).item())
                self._a_lat_f = float(torch.clamp(self.model.alpha_lat, 0.0, 2.5).item()) if self.cfg.use_latent_experts else 0.0
                self._w_rsp_f = float(torch.clamp(self.model.route_sp_w, 0.05, 2.0).item())
                self._w_rlat_f = float(torch.clamp(self.model.route_lat_w, 0.0, 2.0).item()) if self.cfg.use_latent_experts else 0.0
                self._w_lmean_f = float(torch.clamp(self.model.leaf_sp_mean_w, 0.0, 2.0).item())
                self._w_lmax_f = float(torch.clamp(self.model.leaf_sp_max_w, 0.0, 2.0).item())
                self._w_llat_f = float(torch.clamp(self.model.leaf_lat_w, 0.0, 2.0).item()) if self.cfg.use_latent_experts else 0.0
                self._pw_f = max(0.0, min(0.08, float(self.model.path_weight.item()) * 0.12))
                self._relax_a_f = float(torch.sigmoid(self.model.relax_logit).item()) * 0.20
                self._leaf_norm_pow = [np.power(arr, self._exp_pow_f).astype(np.float32) for arr in self.leaf_doc_norm_ratio]
        if self.soft_tree is not None:
            self.soft_tree.cpu().eval()
        if self.hop2_bridge is not None:
            self.hop2_bridge.cpu().eval()
        self._cpu_ready = True

    def _branch_weights_np(self, bid: int, q_idx: np.ndarray, zb0: np.ndarray) -> np.ndarray:
        if self._g_raw_np is None or self._b_raw_np is None:
            return np.ones(len(q_idx), dtype=np.float32)
        g_raw = self._g_raw_np[q_idx]
        slots = self.branch_slot_table[bid, q_idx]
        kv = self._b_raw_np.shape[1]
        in_b = slots < kv
        safe = np.minimum(slots, kv - 1)
        b_raw = self._b_raw_np[bid, safe].copy()
        if self._qmod_down_np is not None and self._qmod_up_np is not None:
            h = self._qmod_down_np[bid] @ zb0
            h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
            qmod = self._qmod_up_np[bid] @ h
            b_raw = b_raw + 0.50 * np.tanh(qmod[safe])
        b_raw = np.where(in_b, b_raw, 0.0)
        return (1.0 + 0.55 * np.tanh(g_raw + 0.65 * b_raw)).astype(np.float32)

    def _branch_exp_np(self, bid: int, zb0: np.ndarray) -> np.ndarray | None:
        if self._exp_down_np is None or self._exp_up_np is None or self._exp_scale_f <= 1e-6:
            return None
        h = self._exp_down_np[bid] @ zb0
        h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
        raw = self._exp_up_np[bid] @ h
        nrm = float(np.linalg.norm(raw)) + 1e-8
        return (self._exp_scale_f * raw * min(1.0, 0.55 / nrm)).astype(np.float32)

    def _hop1_pass(
        self,
        q_idx: np.ndarray,
        q_hat: np.ndarray,
        z_q: np.ndarray,
        beam_branches: int,
        beam_leaves: int,
        use_soft: bool,
        w_soft: float,
    ) -> tuple[dict[int, float], set[int], torch.Tensor]:
        z_t = torch.from_numpy(z_q.reshape(1, -1))
        z_fac, _ = self.model.get_root_facets(z_t)
        r_lat = self.model.root_lat_logits_facets(z_fac).squeeze(0).numpy()

        qd = self._q_dense_buf
        if len(q_idx) > 0:
            qd[q_idx] = q_hat * self._w_glob_np[q_idx]
            r_raw = self.root_sp_protos_csr.dot(qd).reshape(self.n_branches_actual, self.cfg.n_sp_prototypes)
            r_masked = np.where(self.root_sp_proto_mask, r_raw * 16.0, -1e4)
            rm = r_masked.max(axis=1, keepdims=True)
            r_sp = ((rm[:, 0] + np.log(np.exp(r_masked - rm).sum(axis=1) + 1e-12)) / 16.0).astype(np.float32)
            qd[q_idx] = 0.0
        else:
            r_sp = np.zeros(self.n_branches_actual, dtype=np.float32)

        r_logits = self._w_rsp_f * r_sp + self._w_rlat_f * r_lat
        r_scaled = r_logits * 12.0
        r_m = float(r_scaled.max())
        r_exp = np.exp(r_scaled - r_m)
        r_sum = float(r_exp.sum()) + 1e-12
        r_probs = r_exp / r_sum
        r_logp = r_scaled - (r_m + math.log(r_sum))

        nb = self.n_branches_actual
        if self.cfg.use_adaptive_beam and nb > 1:
            ent = float(-(r_probs * np.log(np.maximum(r_probs, 1e-12))).sum())
            h_norm = ent / math.log(nb)
            eff_leaves = max(4, int(round(beam_leaves * (0.78 + 0.65 * h_norm))))
        else:
            eff_leaves = beam_leaves

        kb = min(beam_branches, nb)
        top_b = np.argpartition(-r_logits, kb - 1)[:kb] if kb < nb else np.arange(nb)
        top_b = top_b[np.argsort(-r_logits[top_b])]

        leaf_cands: list[tuple[float, int, int, float]] = []
        zb_cache: dict[int, np.ndarray] = {}
        wq_cache: dict[int, np.ndarray] = {}
        exp_cache: dict[int, np.ndarray | None] = {}

        for bid_raw in top_b:
            bid = int(bid_raw)
            zb_f = self.model.get_branch_facets(z_fac, bid)
            zb_np = zb_f.squeeze(0).numpy()
            zb_cache[bid] = zb_np
            exp_cache[bid] = self._branch_exp_np(bid, zb_np[0])

            l_lat = self.model.leaf_lat_logits_facets(bid, zb_f).squeeze(0).numpy()
            n_val = int(self.branch_leaf_valid[bid].sum())
            l_lat_v = l_lat[:n_val]
            if len(q_idx) > 0:
                wq_b = q_hat * self._branch_weights_np(bid, q_idx, zb_np[0])
                wq_cache[bid] = wq_b
                qd[q_idx] = wq_b
                l_mean = self.branch_leaf_sp_mean_csr[bid].dot(qd)
                l_max = self.branch_leaf_sp_max_csr[bid].dot(qd)
                qd[q_idx] = 0.0
                ll_v = self._w_lmean_f * l_mean + self._w_lmax_f * l_max + self._w_llat_f * l_lat_v
            else:
                wq_cache[bid] = np.empty(0, dtype=np.float32)
                ll_v = self._w_llat_f * l_lat_v

            ll_s = ll_v * 12.0
            lm = float(ll_s.max())
            l_lse = lm + math.log(float(np.exp(ll_s - lm).sum()) + 1e-12)
            l_logp = ll_s - l_lse
            g_arr = self.branch_leaf_global[bid, :n_val]
            rb = float(r_logits[bid])
            rlp = float(r_logp[bid])
            for loc_l in range(n_val):
                leaf_cands.append((float(ll_v[loc_l]) + 0.35 * rb, bid, int(g_arr[loc_l]), rlp + float(l_logp[loc_l])))

        leaf_cands.sort(key=lambda x: -x[0])
        chosen = leaf_cands[: min(eff_leaves, len(leaf_cands))]

        doc_scores: dict[int, float] = {}
        touched: set[int] = set()
        by_branch: dict[int, list[tuple[int, float]]] = {}
        for _, bid, g_id, lp_tot in chosen:
            by_branch.setdefault(bid, []).append((g_id, lp_tot))

        for bid, l_items in by_branch.items():
            zb_m = zb_cache[bid]
            exp_v = exp_cache[bid]
            wq_b = wq_cache[bid]
            if len(q_idx) > 0:
                qd[q_idx] = wq_b
            for g_id, lp_tot in l_items:
                d_ids = self.leaf_doc_lists[g_id]
                cnt = len(d_ids)
                if len(q_idx) > 0:
                    sp_sc = self.leaf_hat_csr[g_id].dot(qd) * self._leaf_norm_pow[g_id]
                else:
                    sp_sc = np.zeros(cnt, dtype=np.float32)
                if exp_v is not None:
                    sp_sc = sp_sc + self.leaf_bvocab_csr[g_id].dot(exp_v)
                if self.cfg.use_latent_experts and self._a_lat_f > 1e-6:
                    lk = self.leaf_lat_keys[g_id]
                    sims = lk @ zb_m.T
                    if sims.shape[1] > 1:
                        mat = sims * 12.0
                        ms = mat.max(axis=1, keepdims=True)
                        lat_sc = ((ms[:, 0] + np.log(np.exp(mat - ms).sum(axis=1) + 1e-12)) / 12.0).astype(np.float32)
                    else:
                        lat_sc = sims[:, 0].astype(np.float32)
                    sc = self._a_sp_f * sp_sc + self._a_lat_f * lat_sc
                else:
                    sc = self._a_sp_f * sp_sc
                if self._relax_a_f > 1e-4 and cnt > 1:
                    sc = (1.0 - self._relax_a_f) * sc + self._relax_a_f * (self.leaf_relax[g_id] @ sc)
                sc = sc + self._pw_f * lp_tot
                for di, val in zip(d_ids, sc):
                    di_i = int(di)
                    touched.add(di_i)
                    fv = float(val)
                    if di_i not in doc_scores or fv > doc_scores[di_i]:
                        doc_scores[di_i] = fv
            if len(q_idx) > 0:
                qd[q_idx] = 0.0

        if use_soft and w_soft > 0.0 and self.soft_tree is not None and self.soft_index is not None:
            qp = self.soft_tree.facet_leaf_probs(z_fac, is_query=True).squeeze(0).numpy()
            kq = 10 if self.n_docs >= 10000 else 16
            soft_map, soft_touched = self.soft_index.query(qp, top_kq=kq, cum_mass=0.88)
            for di in soft_touched:
                touched.add(di)
            if len(q_idx) > 0:
                qd[q_idx] = q_hat * self._w_glob_np[q_idx]
            z0_np = z_fac[0].numpy()
            for di, s_soft in soft_map.items():
                if di in doc_scores:
                    doc_scores[di] += w_soft * s_soft
                else:
                    sp_v = 0.0
                    if len(q_idx) > 0:
                        s0 = self.doc_hat_a.indptr[di]
                        e0 = self.doc_hat_a.indptr[di + 1]
                        if s0 < e0:
                            sp_v = float(np.dot(self.doc_hat_a.data[s0:e0], qd[self.doc_hat_a.indices[s0:e0]])) * float(
                                self.doc_norm_ratio[di] ** self._exp_pow_f
                            )
                    lat_v = 0.0
                    if self.cfg.use_latent_experts and self._a_lat_f > 1e-6:
                        sf = z0_np @ self.doc_lat[di]
                        if len(sf) > 1:
                            ms = float(sf.max())
                            lat_v = ms + math.log(float(np.exp(10.0 * (sf - ms)).sum()) + 1e-12) / 10.0
                        else:
                            lat_v = float(sf[0])
                    doc_scores[di] = self._a_sp_f * sp_v + self._a_lat_f * lat_v + w_soft * s_soft
            if len(q_idx) > 0:
                qd[q_idx] = 0.0

        return doc_scores, touched, z_fac

    @torch.no_grad()
    def search_e2e_single(
        self,
        q_row: sparse.csr_matrix,
        beam_branches: int = 6,
        beam_leaves: int = 16,
        top_k: int = 100,
        use_soft_rescue: bool | None = None,
        w_soft: float | None = None,
        w_hop2: float | None = None,
        prf_beta: float | None = None,
        hop2_lat_w: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if not self._cpu_ready:
            self._prepare_cpu()
        use_soft = bool(self.val_cal["use_soft_rescue"] > 0.5) if use_soft_rescue is None else use_soft_rescue
        ws = float(self.val_cal["w_soft"]) if w_soft is None else w_soft
        wh = float(self.val_cal["w_hop2"]) if w_hop2 is None else w_hop2
        pb = float(self.val_cal["prf_beta"]) if prf_beta is None else prf_beta
        hlw = float(self.val_cal["hop2_lat_w"]) if hop2_lat_w is None else hop2_lat_w

        q_idx, q_hat, z_q = self.project_single_query_row(q_row)
        doc_scores, touched, z_fac = self._hop1_pass(q_idx, q_hat, z_q, beam_branches, beam_leaves, use_soft, ws)

        if wh > 0.0 and doc_scores:
            top1_doc = max(doc_scores.items(), key=lambda kv: kv[1])[0]
            s_a = self.doc_hat_a.indptr[top1_doc]
            e_a = self.doc_hat_a.indptr[top1_doc + 1]
            a_cols = self.doc_hat_a.indices[s_a:e_a]
            a_vals = self.doc_hat_a.data[s_a:e_a]

            q2_idx = q_idx
            q2_hat = q_hat
            if pb > 0.0 and len(a_cols) > 0:
                k_prf = min(64, len(a_vals))
                if len(a_vals) > k_prf:
                    pick = np.argpartition(-a_vals, k_prf - 1)[:k_prf]
                    p_cols = a_cols[pick]
                    p_vals = a_vals[pick]
                else:
                    p_cols = a_cols
                    p_vals = a_vals
                merged: dict[int, float] = {}
                q_set = set(int(x) for x in q_idx)
                for c, v in zip(q_idx, q_hat):
                    merged[int(c)] = float(v)
                repel_mult = 0.35 if self.repel_anchor else 1.0
                for c, v in zip(p_cols, p_vals):
                    ci = int(c)
                    w_term = pb * float(v) * (repel_mult if ci in q_set else 1.0)
                    merged[ci] = merged.get(ci, 0.0) + w_term
                q2_idx = np.array(sorted(merged.keys()), dtype=np.int32)
                q2_raw = np.array([merged[int(c)] for c in q2_idx], dtype=np.float32)
                nrm2 = float(np.linalg.norm(q2_raw)) + 1e-12
                q2_hat = (q2_raw / nrm2).astype(np.float32)

            if self.hop2_bridge is not None and hlw > 0.0:
                z0_t = z_fac[:, 0, :]
                da_t = torch.from_numpy(self.doc_lat[top1_doc : top1_doc + 1])
                z_br = self.hop2_bridge(z0_t, da_t, repel_anchor=self.repel_anchor).squeeze(0).numpy()
                z_prf = q2_hat @ self.svd_u[q2_idx] if len(q2_idx) > 0 else z_q
                z_prf = l2_normalize_np(z_prf.reshape(1, -1))[0]
                z2 = l2_normalize_np(((1.0 - hlw) * z_prf + hlw * z_br).reshape(1, -1))[0]
            else:
                z_prf = q2_hat @ self.svd_u[q2_idx] if len(q2_idx) > 0 else z_q
                z2 = l2_normalize_np(z_prf.reshape(1, -1))[0]

            b2 = max(3, beam_branches // 2)
            l2 = max(6, beam_leaves // 2)
            sc2, t2, _ = self._hop1_pass(q2_idx, q2_hat, z2, b2, l2, use_soft=False, w_soft=0.0)
            for di in t2:
                touched.add(di)
            h1_vals = sorted(doc_scores.values(), reverse=True)
            h1_ref = h1_vals[0] if h1_vals else 1.0
            h2_non_anchor = [v for di, v in sc2.items() if di != top1_doc]
            h2_ref = max(h2_non_anchor) if h2_non_anchor else 1.0
            scale2 = (h1_ref / max(h2_ref, 1e-6)) if (h1_ref > 1e-6 and h2_ref > 1e-6) else 1.0
            scale2 = min(max(scale2, 0.4), 1.5)
            for di, v2 in sc2.items():
                if di == top1_doc:
                    continue
                fv2 = float(v2) * scale2
                if di in doc_scores:
                    base_v = doc_scores[di]
                    doc_scores[di] = max(base_v, (1.0 - wh) * base_v + wh * fv2)
                else:
                    doc_scores[di] = fv2 - (1.0 - wh) * 0.12

        if not doc_scores:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0
        items = sorted(doc_scores.items(), key=lambda kv: -kv[1])[:top_k]
        ids = np.array([x[0] for x in items], dtype=np.int32)
        scs = np.array([x[1] for x in items], dtype=np.float32)
        return ids, scs, len(touched)

    def calibrate_on_val(
        self,
        val_q_csr: sparse.csr_matrix,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int,
        beam_leaves: int,
        extra_metric: str,
        eval_fn,
    ) -> dict[str, float]:
        if not self._cpu_ready:
            self._prepare_cpu()

        def score_cfg(use_soft: bool, ws: float, wh: float, pb: float, hlw: float) -> float:
            rk = {}
            for vi, qid in enumerate(val_qids):
                ids, _, _ = self.search_e2e_single(
                    val_q_csr[vi],
                    beam_branches=beam_branches,
                    beam_leaves=beam_leaves,
                    top_k=100,
                    use_soft_rescue=use_soft,
                    w_soft=ws,
                    w_hop2=wh,
                    prf_beta=pb,
                    hop2_lat_w=hlw,
                )
                rk[qid] = [doc_ids[int(di)] for di in ids]
            m = eval_fn(rk, val_qrels)
            return (
                0.45 * m["nDCG@10"]
                + 0.15 * m["MRR@10"]
                + 0.25 * m["Recall@10"]
                + 0.15 * m.get(extra_metric, m["Recall@10"])
            )

        best_ws = 0.0
        best_use_soft = False
        best_obj = score_cfg(False, 0.0, 0.0, 0.0, 0.0)
        if self.soft_tree is not None and self.soft_index is not None:
            for ws in (0.04, 0.08, 0.15, 0.25):
                obj = score_cfg(True, ws, 0.0, 0.0, 0.0)
                if obj > best_obj + 1e-4:
                    best_obj = obj
                    best_ws = ws
                    best_use_soft = True

        best_wh = 0.0
        best_pb = 0.0
        best_hlw = 0.0
        if self.cfg.use_hop2_bridge:
            hop_grid = [(0.25, 0.45, 0.65), (0.45, 0.45, 0.65), (0.45, 0.70, 0.50), (0.65, 0.55, 0.75), (0.35, 0.60, 0.0)]
            for wh, pb, hlw in hop_grid:
                if hlw > 0.0 and self.hop2_bridge is None:
                    continue
                obj = score_cfg(best_use_soft, best_ws, wh, pb, hlw)
                if obj > best_obj + 5e-4:
                    best_obj = obj
                    best_wh = wh
                    best_pb = pb
                    best_hlw = hlw

        self.val_cal = {
            "use_soft_rescue": 1.0 if best_use_soft else 0.0,
            "w_soft": best_ws,
            "w_hop2": best_wh,
            "prf_beta": best_pb,
            "hop2_lat_w": best_hlw,
            "val_obj": round(best_obj, 5),
        }
        return self.val_cal
