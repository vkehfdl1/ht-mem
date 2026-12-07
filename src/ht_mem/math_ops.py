import math
import re
from collections import Counter, defaultdict
import numpy as np
import torch


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cleanup_torch_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def l2_normalize_np(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        nrm = float(np.linalg.norm(arr))
        return (arr / max(nrm, eps)).astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32, copy=False)


def tokenize_lexical(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class DynamicBM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tf: list[dict[str, int]] = []
        self.doc_len: list[int] = []
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.n_docs = 0
        self.total_len = 0

    def add_document(self, doc_idx: int, text: str):
        tokens = tokenize_lexical(text)
        tf = Counter(tokens)
        while len(self.doc_tf) <= doc_idx:
            self.doc_tf.append({})
            self.doc_len.append(0)
        self.doc_tf[doc_idx] = dict(tf)
        self.doc_len[doc_idx] = len(tokens)
        self.n_docs = max(self.n_docs, doc_idx + 1)
        self.total_len += len(tokens)
        for term, cnt in tf.items():
            self.df[term] += 1
            self.postings[term].append((doc_idx, cnt))

    def build(self, doc_texts: list[str]):
        self.doc_tf = []
        self.doc_len = []
        self.df = Counter()
        self.postings = defaultdict(list)
        self.n_docs = 0
        self.total_len = 0
        for idx, txt in enumerate(doc_texts):
            self.add_document(idx, txt)

    def score_subset(self, query_text: str, candidate_ids: np.ndarray | list[int]) -> np.ndarray:
        cands = np.asarray(candidate_ids, dtype=np.int64)
        out = np.zeros(len(cands), dtype=np.float32)
        if self.n_docs == 0 or len(cands) == 0:
            return out
        q_terms = set(tokenize_lexical(query_text))
        if not q_terms:
            return out
        avgdl = max(1.0, self.total_len / float(self.n_docs))
        idfs = {}
        for t in q_terms:
            df_t = self.df.get(t, 0)
            if df_t > 0:
                idfs[t] = math.log((self.n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
        if not idfs:
            return out
        for pos, di in enumerate(cands):
            di_int = int(di)
            if di_int < 0 or di_int >= self.n_docs:
                continue
            tf_map = self.doc_tf[di_int]
            dl = self.doc_len[di_int]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            s = 0.0
            for t, idf in idfs.items():
                f = tf_map.get(t, 0)
                if f > 0:
                    s += idf * (f * (self.k1 + 1.0)) / (f + denom_base)
            out[pos] = float(s)
        return out


def fast_spherical_kmeans(
    keys: np.ndarray,
    n_clusters: int,
    n_iters: int = 12,
    seed: int = 42,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = keys.shape
    k = min(n_clusters, n)
    if k <= 1:
        centroid = l2_normalize_np(keys.mean(axis=0, keepdims=True))
        return np.zeros(n, dtype=np.int32), centroid
    if k == n:
        return np.arange(n, dtype=np.int32), keys.copy()

    rng = np.random.default_rng(seed)
    sample_n = min(n, max(k * 16, 4096))
    sample = keys[rng.choice(n, size=sample_n, replace=False)] if sample_n < n else keys

    c_init = np.empty((k, d), dtype=np.float32)
    c_init[0] = sample[int(rng.integers(0, len(sample)))]
    min_dist = np.full(len(sample), 2.0, dtype=np.float32)
    for ci in range(1, k):
        sims = sample @ c_init[ci - 1]
        min_dist = np.minimum(min_dist, np.maximum(0.0, 1.0 - sims))
        total = float(min_dist.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, len(sample)))
        else:
            pick = int(rng.choice(len(sample), p=min_dist / total))
        c_init[ci] = sample[pick]

    centroids = l2_normalize_np(c_init)
    labels = np.empty(n, dtype=np.int32)

    if n <= chunk_size:
        x_t = torch.from_numpy(keys)
        c_t = torch.from_numpy(centroids)
        for _ in range(n_iters):
            lbl_t = torch.argmax(torch.mm(x_t, c_t.T), dim=1)
            new_c = torch.zeros((k, d), dtype=torch.float32)
            new_c.index_add_(0, lbl_t, x_t)
            counts = torch.bincount(lbl_t, minlength=k)
            empty = counts == 0
            if bool(empty.any()):
                n_empty = int(empty.sum().item())
                new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)])
            c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
        labels = torch.argmax(torch.mm(x_t, c_t.T), dim=1).numpy().astype(np.int32)
        return labels, c_t.numpy().astype(np.float32)

    c_t = torch.from_numpy(centroids)
    for it in range(n_iters):
        new_c = torch.zeros((k, d), dtype=torch.float32)
        counts = torch.zeros(k, dtype=torch.long)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            x_chunk = torch.from_numpy(keys[start:end])
            lbl = torch.argmax(torch.mm(x_chunk, c_t.T), dim=1)
            if it == n_iters - 1:
                labels[start:end] = lbl.numpy().astype(np.int32)
            new_c.index_add_(0, lbl, x_chunk)
            counts += torch.bincount(lbl, minlength=k)
        empty = counts == 0
        if bool(empty.any()):
            n_empty = int(empty.sum().item())
            new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)])
        c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_chunk = torch.from_numpy(keys[start:end])
        labels[start:end] = torch.argmax(torch.mm(x_chunk, c_t.T), dim=1).numpy().astype(np.int32)
    return labels, c_t.numpy().astype(np.float32)


def assign_with_overlap(
    keys: np.ndarray,
    centroids: np.ndarray,
    labels: np.ndarray,
    overlap_ratio: float,
    chunk_size: int = 32768,
) -> list[np.ndarray]:
    k = len(centroids)
    n = len(keys)
    if overlap_ratio >= 1.0 or k <= 1:
        order = np.argsort(labels, kind="mergesort")
        counts = np.bincount(labels[order], minlength=k)
        splits = np.cumsum(counts)[:-1]
        return [arr.astype(np.int32, copy=False) for arr in np.split(order, splits)]

    sec_labels = np.full(n, -1, dtype=np.int32)
    c_t = torch.from_numpy(centroids)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_chunk = torch.from_numpy(keys[start:end])
        top2_vals, top2_idx = torch.topk(torch.mm(x_chunk, c_t.T), k=2, dim=1)
        p_val = top2_vals[:, 0]
        s_val = top2_vals[:, 1]
        qual = (p_val > 0.0) & (s_val >= p_val * overlap_ratio)
        prim = torch.from_numpy(labels[start:end].astype(np.int64))
        alt = torch.where(top2_idx[:, 0] == prim, top2_idx[:, 1], top2_idx[:, 0])
        sec_labels[start:end] = torch.where(qual, alt, torch.full_like(alt, -1)).numpy().astype(np.int32)

    valid_sec = np.where(sec_labels >= 0)[0]
    all_docs = np.concatenate([np.arange(n, dtype=np.int32), valid_sec.astype(np.int32)])
    all_lbls = np.concatenate([labels, sec_labels[valid_sec]])
    order = np.argsort(all_lbls, kind="mergesort")
    counts = np.bincount(all_lbls[order], minlength=k)
    splits = np.cumsum(counts)[:-1]
    return [arr.astype(np.int32, copy=False) for arr in np.split(all_docs[order], splits)]


def fit_prototypes(keys: np.ndarray, n_protos: int, seed: int) -> np.ndarray:
    n = len(keys)
    if n_protos <= 1 or n == 1:
        return l2_normalize_np(keys.mean(axis=0, keepdims=True))
    p = min(n_protos, n)
    if n <= p:
        return keys.copy()
    _, bp = fast_spherical_kmeans(keys, n_clusters=p, n_iters=6, seed=seed)
    return bp


def split_to_bounded_leaves(
    doc_ids: np.ndarray,
    keys: np.ndarray,
    max_leaf_docs: int,
    seed: int,
) -> list[np.ndarray]:
    n = len(doc_ids)
    if n <= max_leaf_docs:
        return [doc_ids]

    target_k = min(n, max(2, int(math.ceil(n / max(1, int(max_leaf_docs * 0.80))))))
    lbls, _ = fast_spherical_kmeans(keys, n_clusters=target_k, n_iters=8, seed=seed)
    order = np.argsort(lbls, kind="mergesort")
    counts = np.bincount(lbls[order], minlength=target_k)
    splits = np.cumsum(counts)[:-1]
    groups = np.split(order, splits)

    out: list[np.ndarray] = []
    for gi, grp in enumerate(groups):
        if len(grp) == 0:
            continue
        if len(grp) <= max_leaf_docs:
            out.append(doc_ids[grp])
        elif len(grp) == n:
            for start in range(0, n, max_leaf_docs):
                out.append(doc_ids[grp[start : start + max_leaf_docs]])
        else:
            out.extend(split_to_bounded_leaves(doc_ids[grp], keys[grp], max_leaf_docs, seed + gi * 17 + 3))
    return out


def compute_leaf_delta_memory(leaf_keys: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    n = len(leaf_keys)
    if n == 0:
        return np.zeros((0, leaf_keys.shape[1]), dtype=np.float32)
    if n == 1:
        return leaf_keys.astype(np.float32, copy=True)
    kf = leaf_keys.astype(np.float64)
    gram = kf @ kf.T
    gram[np.diag_indices(n)] += reg
    return np.linalg.solve(gram, kf).astype(np.float32)


def compute_leaf_relax_matrix(leaf_keys: np.ndarray, beta: float = 12.0) -> np.ndarray:
    n = len(leaf_keys)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    g = (leaf_keys @ leaf_keys.T).astype(np.float64)
    np.fill_diagonal(g, -1e9)
    sc = beta * g
    sc -= sc.max(axis=1, keepdims=True)
    ex = np.exp(sc)
    np.fill_diagonal(ex, 0.0)
    return (ex / (ex.sum(axis=1, keepdims=True) + 1e-12)).astype(np.float32)
