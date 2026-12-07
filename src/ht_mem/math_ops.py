import gc
import math
import numpy as np
from scipy import sparse
import torch


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cleanup_torch_cache():
    gc.collect()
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


def zscore_np(x: np.ndarray, floor: float = 0.02) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    mu = float(arr.mean()) if arr.size > 0 else 0.0
    sd = max(float(arr.std()), floor) if arr.size > 0 else floor
    return ((arr - mu) / sd).astype(np.float32, copy=False)


def zscore_t(x: torch.Tensor, dim: int = -1, floor: float = 0.02) -> torch.Tensor:
    mu = x.mean(dim=dim, keepdim=True)
    sd = x.std(dim=dim, unbiased=False, keepdim=True).clamp(min=floor)
    return (x - mu) / sd


def _kmeans_pp_init(sample: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n_s, d = sample.shape
    c_init = np.empty((k, d), dtype=np.float32)
    c_init[0] = sample[int(rng.integers(0, n_s))]
    min_dist = np.full(n_s, 2.0, dtype=np.float32)
    for ci in range(1, k):
        sims = sample @ c_init[ci - 1]
        min_dist = np.minimum(min_dist, np.maximum(0.0, 1.0 - sims))
        total = float(min_dist.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, n_s))
        else:
            pick = int(rng.choice(n_s, p=min_dist / total))
        c_init[ci] = sample[pick]
    return l2_normalize_np(c_init)


def estimate_cluster_margin(
    keys: np.ndarray,
    centroids: np.ndarray,
    sample_n: int = 4096,
    seed: int = 42,
) -> float:
    n = len(keys)
    k = len(centroids)
    if n == 0 or k < 2:
        return 0.05
    if n > sample_n:
        rng = np.random.default_rng(seed)
        sub = keys[rng.choice(n, size=sample_n, replace=False)]
    else:
        sub = keys
    sims = torch.mm(
        torch.from_numpy(sub.astype(np.float32, copy=False)),
        torch.from_numpy(centroids.astype(np.float32, copy=False)).T,
    )
    top2 = torch.topk(sims, k=2, dim=1).values
    margins = (top2[:, 0] - top2[:, 1]).numpy()
    return float(np.median(margins))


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
    centroids = _kmeans_pp_init(sample, k, rng)
    labels = np.empty(n, dtype=np.int32)

    if n <= chunk_size:
        x_t = torch.from_numpy(keys.astype(np.float32, copy=False))
        c_t = torch.from_numpy(centroids)
        for _ in range(n_iters):
            lbl_t = torch.argmax(torch.mm(x_t, c_t.T), dim=1)
            new_c = torch.zeros((k, d), dtype=torch.float32)
            new_c.index_add_(0, lbl_t, x_t)
            counts = torch.bincount(lbl_t, minlength=k)
            empty = counts == 0
            if bool(empty.any()):
                n_empty = int(empty.sum().item())
                new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)].astype(np.float32, copy=False))
            c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
        labels = torch.argmax(torch.mm(x_t, c_t.T), dim=1).numpy().astype(np.int32)
        return labels, c_t.numpy().astype(np.float32)

    c_t = torch.from_numpy(centroids)
    for it in range(n_iters):
        new_c = torch.zeros((k, d), dtype=torch.float32)
        counts = torch.zeros(k, dtype=torch.long)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            x_chunk = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
            lbl = torch.argmax(torch.mm(x_chunk, c_t.T), dim=1)
            if it == n_iters - 1:
                labels[start:end] = lbl.numpy().astype(np.int32)
            new_c.index_add_(0, lbl, x_chunk)
            counts += torch.bincount(lbl, minlength=k)
        empty = counts == 0
        if bool(empty.any()):
            n_empty = int(empty.sum().item())
            new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)].astype(np.float32, copy=False))
        c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_chunk = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
        labels[start:end] = torch.argmax(torch.mm(x_chunk, c_t.T), dim=1).numpy().astype(np.int32)
    return labels, c_t.numpy().astype(np.float32)


def balanced_spherical_kmeans(
    keys: np.ndarray,
    n_clusters: int,
    n_iters: int = 16,
    dual_lr: float | None = None,
    max_bias: float | None = None,
    bias_margin_scale: float = 0.45,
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
    c_init = _kmeans_pp_init(sample, k, rng)
    c_t = torch.from_numpy(c_init)

    if max_bias is None:
        s_t = torch.from_numpy(sample.astype(np.float32, copy=False))
        for _ in range(3):
            lbl_w = torch.argmax(torch.mm(s_t, c_t.T), dim=1)
            nc_w = torch.zeros((k, d), dtype=torch.float32)
            nc_w.index_add_(0, lbl_w, s_t)
            cnt_w = torch.bincount(lbl_w, minlength=k)
            emp_w = cnt_w == 0
            if bool(emp_w.any()):
                nc_w[emp_w] = s_t[rng.integers(0, len(sample), size=int(emp_w.sum().item()))]
            c_t = nc_w / nc_w.norm(dim=1, keepdim=True).clamp(min=1e-12)
        med_margin = estimate_cluster_margin(sample, c_t.numpy(), sample_n=len(sample), seed=seed)
        eff_max_bias = float(np.clip(bias_margin_scale * med_margin, 0.004, 0.06))
    else:
        eff_max_bias = float(max_bias)

    eff_dual_lr = float(dual_lr) if dual_lr is not None else float(0.8 * eff_max_bias)
    bias = torch.zeros(k, dtype=torch.float32)
    cap_target = float(n) / float(k)
    labels = np.empty(n, dtype=np.int32)

    if n <= chunk_size:
        x_t = torch.from_numpy(keys.astype(np.float32, copy=False))
        for it in range(n_iters):
            adj = torch.mm(x_t, c_t.T) - bias.unsqueeze(0)
            lbl_t = torch.argmax(adj, dim=1)
            counts = torch.bincount(lbl_t, minlength=k)
            new_c = torch.zeros((k, d), dtype=torch.float32)
            new_c.index_add_(0, lbl_t, x_t)
            empty = counts == 0
            if bool(empty.any()):
                n_empty = int(empty.sum().item())
                new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)].astype(np.float32, copy=False))
            c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
            excess = (counts.float() - cap_target) / max(1.0, cap_target)
            step = eff_dual_lr / (1.0 + 0.06 * it)
            bias = (bias + step * excess).clamp(-eff_max_bias, eff_max_bias)
            bias = bias - bias.mean()
        final_lbl = torch.argmax(torch.mm(x_t, c_t.T) - bias.unsqueeze(0), dim=1)
        return final_lbl.numpy().astype(np.int32), c_t.numpy().astype(np.float32)

    for it in range(n_iters):
        new_c = torch.zeros((k, d), dtype=torch.float32)
        counts = torch.zeros(k, dtype=torch.long)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            x_chunk = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
            lbl = torch.argmax(torch.mm(x_chunk, c_t.T) - bias.unsqueeze(0), dim=1)
            new_c.index_add_(0, lbl, x_chunk)
            counts += torch.bincount(lbl, minlength=k)
        empty = counts == 0
        if bool(empty.any()):
            n_empty = int(empty.sum().item())
            new_c[empty] = torch.from_numpy(keys[rng.integers(0, n, size=n_empty)].astype(np.float32, copy=False))
        c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
        excess = (counts.float() - cap_target) / max(1.0, cap_target)
        step = eff_dual_lr / (1.0 + 0.06 * it)
        bias = (bias + step * excess).clamp(-eff_max_bias, eff_max_bias)
        bias = bias - bias.mean()

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_chunk = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
        labels[start:end] = (
            torch.argmax(torch.mm(x_chunk, c_t.T) - bias.unsqueeze(0), dim=1).numpy().astype(np.int32)
        )
    return labels, c_t.numpy().astype(np.float32)


def balanced_bounded_leaves(
    doc_ids: np.ndarray,
    keys: np.ndarray,
    max_leaf_docs: int,
    target_fill: float = 0.80,
    min_fill: float = 0.30,
    bias_margin_scale: float = 0.45,
    seed: int = 42,
) -> list[np.ndarray]:
    n = len(doc_ids)
    if n <= max_leaf_docs:
        return [doc_ids.astype(np.int32, copy=False)]

    eff_target = max(1.0, float(max_leaf_docs) * min(0.94, max(0.50, target_fill)))
    k = max(2, int(math.ceil(n / eff_target)))
    while k * max_leaf_docs < n:
        k += 1

    lbls, cents = balanced_spherical_kmeans(
        keys,
        n_clusters=k,
        n_iters=14,
        bias_margin_scale=bias_margin_scale,
        seed=seed,
    )
    sims = keys @ cents.T
    members: list[list[int]] = [[] for _ in range(k)]
    for i, c in enumerate(lbls):
        members[int(c)].append(i)

    min_leaf = max(2, int(round(min_fill * max_leaf_docs)))
    active = [c for c in range(k) if len(members[c]) > 0]
    active.sort(key=lambda c: len(members[c]))
    active_set = set(active)
    for c in list(active):
        if len(members[c]) < min_leaf and (len(active_set) - 1) * max_leaf_docs >= n:
            active_set.remove(c)
            rem = sorted(active_set)
            for idx in members[c]:
                best_u = rem[int(np.argmax(sims[idx, rem]))]
                members[best_u].append(idx)
            members[c] = []

    active_list = sorted(active_set)
    for _ in range(k * 3 + 4):
        overfull = [c for c in active_list if len(members[c]) > max_leaf_docs]
        if not overfull:
            break
        under = [u for u in active_list if len(members[u]) < max_leaf_docs]
        if not under:
            break
        for c in overfull:
            m_list = members[c]
            excess = len(m_list) - max_leaf_docs
            if excess <= 0:
                continue
            under = [u for u in active_list if len(members[u]) < max_leaf_docs]
            if not under:
                break
            under_arr = np.asarray(under, dtype=np.int32)
            m_arr = np.asarray(m_list, dtype=np.int32)
            s_cur = sims[m_arr, c]
            s_alt = sims[np.ix_(m_arr, under_arr)]
            best_pos = np.argmax(s_alt, axis=1)
            best_alt_s = s_alt[np.arange(len(m_arr)), best_pos]
            costs = s_cur - best_alt_s
            order = np.argsort(costs)

            keep = []
            moved = 0
            for pos_i in order:
                doc_local = int(m_arr[pos_i])
                if moved < excess:
                    pref_u = int(under_arr[best_pos[pos_i]])
                    if len(members[pref_u]) < max_leaf_docs:
                        members[pref_u].append(doc_local)
                        moved += 1
                    else:
                        avail = [u for u in active_list if len(members[u]) < max_leaf_docs]
                        if avail:
                            u_best = avail[int(np.argmax(sims[doc_local, avail]))]
                            members[u_best].append(doc_local)
                            moved += 1
                        else:
                            keep.append(doc_local)
                else:
                    keep.append(doc_local)
            members[c] = keep

    out: list[np.ndarray] = []
    for c in active_list:
        if len(members[c]) == 0:
            continue
        arr = doc_ids[np.asarray(members[c], dtype=np.int32)]
        if len(arr) <= max_leaf_docs:
            out.append(arr.astype(np.int32, copy=False))
        else:
            for start in range(0, len(arr), max_leaf_docs):
                out.append(arr[start : start + max_leaf_docs].astype(np.int32, copy=False))
    return out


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
    c_t = torch.from_numpy(centroids.astype(np.float32, copy=False))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_chunk = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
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


def assign_root_by_cosine_margin(
    keys: np.ndarray,
    centroids: np.ndarray,
    labels: np.ndarray,
    tau_root: float | None = None,
    target_overlap: float | None = 1.20,
    chunk_size: int = 32768,
) -> tuple[list[np.ndarray], float]:
    n = len(keys)
    k = len(centroids)
    if k <= 1 or ((tau_root is None or tau_root <= 0.0) and (target_overlap is None or target_overlap <= 1.0)):
        order = np.argsort(labels, kind="mergesort")
        counts = np.bincount(labels[order], minlength=k)
        splits = np.cumsum(counts)[:-1]
        return [arr.astype(np.int32, copy=False) for arr in np.split(order, splits)], 0.0

    margins = np.empty(n, dtype=np.float32)
    alt_labels = np.empty(n, dtype=np.int32)
    c_t = torch.from_numpy(centroids.astype(np.float32, copy=False))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_c = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
        sims = torch.mm(x_c, c_t.T)
        prim = torch.from_numpy(labels[start:end].astype(np.int64))
        row_idx = torch.arange(end - start, dtype=torch.long)
        s_prim = sims[row_idx, prim]
        sims_masked = sims.clone()
        sims_masked[row_idx, prim] = -1e9
        s_alt, idx_alt = torch.max(sims_masked, dim=1)
        margins[start:end] = (s_prim - s_alt).numpy()
        alt_labels[start:end] = idx_alt.numpy().astype(np.int32)

    if target_overlap is not None and target_overlap > 1.0:
        frac = min(1.0, max(0.0, target_overlap - 1.0))
        eff_tau = float(np.quantile(margins, frac))
    else:
        eff_tau = float(tau_root)

    qual = margins <= eff_tau
    valid_sec = np.where(qual)[0].astype(np.int32)
    all_docs = np.concatenate([np.arange(n, dtype=np.int32), valid_sec])
    all_lbls = np.concatenate([labels, alt_labels[valid_sec]])
    order = np.argsort(all_lbls, kind="mergesort")
    counts = np.bincount(all_lbls[order], minlength=k)
    splits = np.cumsum(counts)[:-1]
    return [arr.astype(np.int32, copy=False) for arr in np.split(all_docs[order], splits)], eff_tau


def add_leaf_margin_overlap_in_branch(
    chunks: list[np.ndarray],
    keys: np.ndarray,
    max_leaf_docs: int,
    tau_leaf: float | None = None,
    target_leaf_ov_frac: float = 0.0,
    free_slot_only: bool = True,
) -> list[np.ndarray]:
    n_l = len(chunks)
    if n_l <= 1 or (tau_leaf is None and target_leaf_ov_frac <= 0.0 and not free_slot_only):
        return chunks

    cents = np.vstack([l2_normalize_np(keys[arr].mean(axis=0, keepdims=True)) for arr in chunks])
    cand_triples: list[tuple[float, int, int]] = []
    all_margins: list[np.ndarray] = []
    leaf_sets = [set(int(x) for x in arr) for arr in chunks]
    for li, arr in enumerate(chunks):
        if len(arr) == 0:
            continue
        s_mat = keys[arr] @ cents.T
        s_prim = s_mat[:, li].copy()
        s_mat[:, li] = -1e9
        alt_l = np.argmax(s_mat, axis=1)
        s_alt = s_mat[np.arange(len(arr)), alt_l]
        m_arr = s_prim - s_alt
        all_margins.append(m_arr)
        for pos_i, di in enumerate(arr):
            di_int = int(di)
            al_int = int(alt_l[pos_i])
            if di_int not in leaf_sets[al_int]:
                cand_triples.append((float(m_arr[pos_i]), di_int, al_int))

    if not cand_triples:
        return chunks

    cand_triples.sort(key=lambda x: x[0])
    total_base = sum(len(a) for a in chunks)
    if free_slot_only:
        max_add = sum(max(0, max_leaf_docs - len(a)) for a in chunks)
        if tau_leaf is not None:
            eff_tau = float(tau_leaf)
        else:
            med_m = float(np.median(np.concatenate(all_margins))) if all_margins else 0.05
            eff_tau = float(np.clip(2.0 * med_m, 0.025, 0.14))
    elif target_leaf_ov_frac > 0.0:
        max_add = int(round(total_base * target_leaf_ov_frac))
        eff_tau = 10.0
    else:
        max_add = len(cand_triples)
        eff_tau = float(tau_leaf)

    out_lists = [list(int(x) for x in arr) for arr in chunks]
    added = 0
    for margin_v, di_int, al_int in cand_triples:
        if added >= max_add:
            break
        if margin_v > eff_tau:
            break
        if len(out_lists[al_int]) >= max_leaf_docs:
            continue
        if di_int in leaf_sets[al_int]:
            continue
        out_lists[al_int].append(di_int)
        leaf_sets[al_int].add(di_int)
        added += 1

    return [np.asarray(lst, dtype=np.int32) for lst in out_lists]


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


def csr_l2_normalize_rows(mat: sparse.csr_matrix, eps: float = 1e-12) -> sparse.csr_matrix:
    m = mat.tocsr().astype(np.float32, copy=True)
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel()).astype(np.float32)
    inv = np.where(norms > eps, 1.0 / np.maximum(norms, eps), 0.0).astype(np.float32)
    row_counts = np.diff(m.indptr)
    if len(m.data) > 0:
        m.data *= np.repeat(inv, row_counts)
    return m


def csr_prune_topk(mat: sparse.csr_matrix, top_k: int) -> sparse.csr_matrix:
    m = mat.tocsr()
    if top_k <= 0 or m.shape[1] <= top_k:
        return m.astype(np.float32, copy=False)
    n_rows, n_cols = m.shape
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    for ri in range(n_rows):
        s, e = int(m.indptr[ri]), int(m.indptr[ri + 1])
        cnt = e - s
        if cnt == 0:
            indptr[ri + 1] = indptr[ri]
            continue
        cols = m.indices[s:e]
        vals = m.data[s:e]
        if cnt > top_k:
            pick = np.argpartition(-vals, top_k - 1)[:top_k]
            pick = pick[np.argsort(cols[pick])]
            cols = cols[pick]
            vals = vals[pick]
        col_chunks.append(cols.astype(np.int32, copy=False))
        val_chunks.append(vals.astype(np.float32, copy=False))
        indptr[ri + 1] = indptr[ri] + len(cols)
    total = int(indptr[-1])
    indices = np.concatenate(col_chunks) if total > 0 else np.empty(0, dtype=np.int32)
    data = np.concatenate(val_chunks) if total > 0 else np.empty(0, dtype=np.float32)
    out = sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols), dtype=np.float32)
    out.sort_indices()
    return out


def _csr_group_mean(mat: sparse.csr_matrix, groups: list[np.ndarray], top_k: int) -> sparse.csr_matrix:
    n_g = len(groups)
    n_d, v_dim = mat.shape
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
        return sparse.csr_matrix((n_g, v_dim), dtype=np.float32)
    agg = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_g, n_d),
        dtype=np.float32,
    )
    means = (agg @ mat).tocsr()
    means = csr_prune_topk(means, top_k=top_k)
    return csr_l2_normalize_rows(means)


def _csr_group_max(mat: sparse.csr_matrix, groups: list[np.ndarray], top_k: int) -> sparse.csr_matrix:
    n_g = len(groups)
    v_dim = mat.shape[1]
    indptr = np.zeros(n_g + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    m_indptr = mat.indptr
    m_indices = mat.indices
    m_data = mat.data
    for gi, doc_ids in enumerate(groups):
        if len(doc_ids) == 0:
            indptr[gi + 1] = indptr[gi]
            continue
        c_parts = []
        v_parts = []
        for di in doc_ids:
            di_int = int(di)
            s, e = int(m_indptr[di_int]), int(m_indptr[di_int + 1])
            if s < e:
                c_parts.append(m_indices[s:e])
                v_parts.append(m_data[s:e])
        if not c_parts:
            indptr[gi + 1] = indptr[gi]
            continue
        all_c = np.concatenate(c_parts)
        all_v = np.concatenate(v_parts)
        order = np.argsort(all_c)
        cs = all_c[order]
        vs = all_v[order]
        starts = np.empty(len(cs), dtype=bool)
        starts[0] = True
        if len(cs) > 1:
            starts[1:] = cs[1:] != cs[:-1]
        st_idx = np.flatnonzero(starts)
        u_cols = cs[st_idx].astype(np.int32)
        u_vals = np.maximum.reduceat(vs, st_idx).astype(np.float32)
        if top_k > 0 and len(u_vals) > top_k:
            pick = np.argpartition(-u_vals, top_k - 1)[:top_k]
            pick = pick[np.argsort(u_cols[pick])]
            u_cols = u_cols[pick]
            u_vals = u_vals[pick]
        nrm = float(np.linalg.norm(u_vals))
        if nrm > 1e-12:
            u_vals = (u_vals / nrm).astype(np.float32)
        col_chunks.append(u_cols)
        val_chunks.append(u_vals)
        indptr[gi + 1] = indptr[gi] + len(u_cols)
    total = int(indptr[-1])
    indices = np.concatenate(col_chunks) if total > 0 else np.empty(0, dtype=np.int32)
    data = np.concatenate(val_chunks) if total > 0 else np.empty(0, dtype=np.float32)
    out = sparse.csr_matrix((data, indices, indptr), shape=(n_g, v_dim), dtype=np.float32)
    out.sort_indices()
    return out


def build_sparse_group_prototypes(
    mat_csr: sparse.csr_matrix,
    groups: list[np.ndarray],
    top_k: int = 512,
    mode: str = "blend",
) -> sparse.csr_matrix:
    m = mat_csr.tocsr().astype(np.float32, copy=False)
    if mode == "mean":
        return _csr_group_mean(m, groups, top_k=top_k)
    if mode == "max":
        return _csr_group_max(m, groups, top_k=top_k)
    if mode == "blend":
        p_mean = _csr_group_mean(m, groups, top_k=top_k)
        p_max = _csr_group_max(m, groups, top_k=top_k)
        blended = (0.55 * p_mean + 0.45 * p_max).tocsr()
        blended = csr_prune_topk(blended, top_k=top_k)
        return csr_l2_normalize_rows(blended)
    raise ValueError(f"Unknown sparse prototype mode: {mode}")


def csr_to_flat_coo(mat_csr: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    m = mat_csr.tocsr()
    n_rows = int(m.shape[0])
    counts = np.diff(m.indptr).astype(np.int64)
    if len(m.data) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            n_rows,
        )
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int32), counts)
    return (
        row_ids,
        m.indices.astype(np.int32, copy=False),
        m.data.astype(np.float32, copy=False),
        n_rows,
    )


def compute_sparse_query_stats(q_csr: sparse.csr_matrix) -> np.ndarray:
    m = q_csr.tocsr()
    n_q = int(m.shape[0])
    stats = np.zeros((n_q, 5), dtype=np.float32)
    indptr = m.indptr
    data = m.data
    for qi in range(n_q):
        s, e = int(indptr[qi]), int(indptr[qi + 1])
        nnz = e - s
        if nnz <= 0:
            continue
        vals = np.maximum(data[s:e].astype(np.float32, copy=False), 0.0)
        v_sum = float(vals.sum())
        if v_sum <= 1e-12:
            continue
        max_w = float(vals.max())
        l2 = float(np.linalg.norm(vals))
        probs = vals / v_sum
        ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        ent_norm = ent / math.log(max(2, nnz))
        stats[qi, 0] = math.log1p(nnz) / 5.0
        stats[qi, 1] = max_w / 3.0
        stats[qi, 2] = math.log1p(l2) / 3.0
        stats[qi, 3] = ent_norm
        stats[qi, 4] = max_w / v_sum
    return stats
