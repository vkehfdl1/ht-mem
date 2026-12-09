import math
import sys
import numpy as np
import torch
from .math_ops import (
    balanced_bounded_leaves,
    balanced_spherical_kmeans,
    estimate_cluster_margin,
    fast_spherical_kmeans,
    l2_normalize_np,
)


def emeans_available() -> bool:
    try:
        from faiss.contrib.e_means import Emeans, EmeansBalanced

        return Emeans is not None and EmeansBalanced is not None
    except Exception:
        return False


def resolve_emeans_backend(requested: str = "auto") -> str:
    req = str(requested).lower()
    if req == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        return "numpy" if sys.platform.startswith("linux") else "torch_cpu"
    if req in ("numpy", "torch_cpu"):
        return req
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform.startswith("linux"):
        return "numpy"
    return "torch_cpu"


def compute_informative_fraction(doc_texts: list[str], min_chars: int = 80) -> float:
    if not doc_texts:
        return 0.0
    n_inf = 0
    for txt in doc_texts:
        if txt is not None and len(str(txt).strip()) >= min_chars:
            n_inf += 1
    return float(n_inf) / float(len(doc_texts))


def _exact_spherical_assign(
    keys: np.ndarray,
    centroids: np.ndarray,
    backend: str = "torch_cpu",
    chunk_size: int = 65536,
) -> np.ndarray:
    n = len(keys)
    k = len(centroids)
    if k <= 1:
        return np.zeros(n, dtype=np.int32)
    if backend == "cuda" and torch.cuda.is_available():
        c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).cuda()
        out = np.empty(n, dtype=np.int32)
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            x_t = torch.from_numpy(np.ascontiguousarray(keys[s:e], dtype=np.float32)).cuda()
            out[s:e] = torch.argmax(torch.mm(x_t, c_t.T), dim=1).cpu().numpy().astype(np.int32)
        del c_t
        return out
    c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32))
    out = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        x_t = torch.from_numpy(np.ascontiguousarray(keys[s:e], dtype=np.float32))
        out[s:e] = torch.argmax(torch.mm(x_t, c_t.T), dim=1).numpy().astype(np.int32)
    return out


def _margin_adaptive_dual_refine(
    keys: np.ndarray,
    init_centroids: np.ndarray,
    n_iters: int = 6,
    bias_margin_scale: float = 0.45,
    seed: int = 42,
    backend: str = "torch_cpu",
    chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = keys.shape
    k = len(init_centroids)
    if k <= 1:
        return np.zeros(n, dtype=np.int32), l2_normalize_np(keys.mean(axis=0, keepdims=True))

    med_margin = estimate_cluster_margin(keys, init_centroids, sample_n=min(n, 4096), seed=seed)
    eff_max_bias = float(np.clip(bias_margin_scale * med_margin, 0.004, 0.06))
    eff_dual_lr = 0.8 * eff_max_bias
    cap_target = float(n) / float(k)
    rng = np.random.default_rng(seed)

    use_gpu = backend == "cuda" and torch.cuda.is_available() and n >= 4096
    dev = torch.device("cuda") if use_gpu else torch.device("cpu")
    c_t = torch.from_numpy(np.ascontiguousarray(init_centroids, dtype=np.float32)).to(dev)
    bias = torch.zeros(k, dtype=torch.float32, device=dev)

    if use_gpu:
        x_dev = torch.from_numpy(np.ascontiguousarray(keys, dtype=np.float32)).to(dev)
        for it in range(n_iters):
            new_c = torch.zeros((k, d), dtype=torch.float32, device=dev)
            counts = torch.zeros(k, dtype=torch.long, device=dev)
            for s in range(0, n, chunk_size):
                e = min(n, s + chunk_size)
                xb = x_dev[s:e]
                lbl = torch.argmax(torch.mm(xb, c_t.T) - bias.unsqueeze(0), dim=1)
                new_c.index_add_(0, lbl, xb)
                counts += torch.bincount(lbl, minlength=k)
            empty = counts == 0
            if bool(empty.any()):
                r_idx = torch.from_numpy(rng.integers(0, n, size=int(empty.sum().item()))).to(dev)
                new_c[empty] = x_dev[r_idx]
            c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
            excess = (counts.float() - cap_target) / max(1.0, cap_target)
            step = eff_dual_lr / (1.0 + 0.06 * it)
            bias = (bias + step * excess).clamp(-eff_max_bias, eff_max_bias)
            bias = bias - bias.mean()

        labels = np.empty(n, dtype=np.int32)
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            labels[s:e] = (
                torch.argmax(torch.mm(x_dev[s:e], c_t.T) - bias.unsqueeze(0), dim=1).cpu().numpy().astype(np.int32)
            )
        cents_np = c_t.cpu().numpy().astype(np.float32)
        del x_dev, c_t, bias
        return labels, cents_np

    for it in range(n_iters):
        new_c = torch.zeros((k, d), dtype=torch.float32)
        counts = torch.zeros(k, dtype=torch.long)
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            xb = torch.from_numpy(np.ascontiguousarray(keys[s:e], dtype=np.float32))
            lbl = torch.argmax(torch.mm(xb, c_t.T) - bias.unsqueeze(0), dim=1)
            new_c.index_add_(0, lbl, xb)
            counts += torch.bincount(lbl, minlength=k)
        empty = counts == 0
        if bool(empty.any()):
            new_c[empty] = torch.from_numpy(
                keys[rng.integers(0, n, size=int(empty.sum().item()))].astype(np.float32, copy=False)
            )
        c_t = new_c / new_c.norm(dim=1, keepdim=True).clamp(min=1e-12)
        excess = (counts.float() - cap_target) / max(1.0, cap_target)
        step = eff_dual_lr / (1.0 + 0.06 * it)
        bias = (bias + step * excess).clamp(-eff_max_bias, eff_max_bias)
        bias = bias - bias.mean()

    labels = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        xb = torch.from_numpy(np.ascontiguousarray(keys[s:e], dtype=np.float32))
        labels[s:e] = torch.argmax(torch.mm(xb, c_t.T) - bias.unsqueeze(0), dim=1).numpy().astype(np.int32)
    return labels, c_t.numpy().astype(np.float32)


def _run_emeans_spherical(
    keys: np.ndarray,
    k: int,
    nepochs: float,
    batch_law: str,
    backend: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from faiss.contrib.e_means import Emeans, NumpyEmeans

    d = int(keys.shape[1])
    if backend == "numpy":
        em = NumpyEmeans(
            d,
            k,
            nepochs=float(nepochs),
            batch_law=batch_law,
            spherical=True,
            seed=seed,
        )
        c_np, _ = em.train(np.ascontiguousarray(keys, dtype=np.float32))
        c_np = l2_normalize_np(c_np)
        lbls = _exact_spherical_assign(keys, c_np, backend="torch_cpu")
        return lbls, c_np

    x_t = torch.from_numpy(np.ascontiguousarray(keys, dtype=np.float32))
    if backend == "cuda":
        x_t = x_t.cuda()
    em = Emeans(
        d,
        k,
        nepochs=float(nepochs),
        batch_law=batch_law,
        spherical=True,
        seed=seed,
    )
    c_t, _ = em.train(x_t)
    c_np = l2_normalize_np(c_t.detach().cpu().numpy())
    lbls = _exact_spherical_assign(keys, c_np, backend=backend)
    del x_t, c_t
    return lbls, c_np


def _run_emeans_balanced(
    keys: np.ndarray,
    k: int,
    nepochs: float,
    batch_law: str,
    u: float,
    lower_factor: float,
    upper_factor: float,
    backend: str,
    cuda_graphs: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from faiss.contrib.e_means import EmeansBalanced, NumpyEmeansBalanced

    d = int(keys.shape[1])
    n_ep = max(1, int(round(nepochs)))
    bal_kwargs = dict(
        nepochs=n_ep,
        batch_law=batch_law,
        u=float(u),
        lower_factor=float(lower_factor),
        upper_factor=float(upper_factor),
        seed=seed,
    )
    if backend == "numpy":
        em = NumpyEmeansBalanced(d, k, **bal_kwargs)
        c_raw, lbl_raw = em.train(np.ascontiguousarray(keys, dtype=np.float32))
        return np.asarray(lbl_raw, dtype=np.int32), l2_normalize_np(c_raw)

    x_t = torch.from_numpy(np.ascontiguousarray(keys, dtype=np.float32))
    if backend == "cuda":
        x_t = x_t.cuda()
        bal_kwargs["cuda_graphs"] = bool(cuda_graphs)
    em = EmeansBalanced(d, k, **bal_kwargs)
    c_t, l_t = em.train(x_t)
    c_np = l2_normalize_np(c_t.detach().cpu().numpy())
    lbls = l_t.detach().cpu().numpy().astype(np.int32)
    del x_t, c_t, l_t
    return lbls, c_np


def partition_vectors(
    keys: np.ndarray,
    n_clusters: int,
    partitioner: str = "auto",
    balanced: bool = True,
    n_iters: int = 16,
    bias_margin_scale: float = 0.45,
    emeans_min_n: int = 4096,
    emeans_strict_min_n: int = 100000,
    emeans_nepochs: float = 5.0,
    emeans_batch_law: str = "throughput",
    emeans_u: float = 0.005,
    emeans_lower_factor: float = 0.70,
    emeans_upper_factor: float = 1.35,
    emeans_backend: str = "auto",
    emeans_cuda_graphs: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    n = int(len(keys))
    k = min(int(n_clusters), n)
    if k <= 1:
        return np.zeros(n, dtype=np.int32), l2_normalize_np(keys.mean(axis=0, keepdims=True)), "trivial"
    if k == n:
        return np.arange(n, dtype=np.int32), keys.copy(), "trivial"

    mode = str(partitioner).lower()
    if mode == "lloyd" or (mode == "auto" and not balanced):
        lbl, c = fast_spherical_kmeans(keys, n_clusters=k, n_iters=min(12, n_iters), seed=seed)
        return lbl, c, "lloyd"

    if mode == "balanced_kmeans":
        lbl, c = balanced_spherical_kmeans(
            keys, n_clusters=k, n_iters=n_iters, bias_margin_scale=bias_margin_scale, seed=seed
        )
        return lbl, c, "balanced_kmeans"

    min_safe = max(64, k * 4)
    has_em = emeans_available()
    use_em = has_em and n >= min_safe and (mode != "auto" or n >= int(emeans_min_n))

    if not use_em:
        if balanced:
            lbl, c = balanced_spherical_kmeans(
                keys, n_clusters=k, n_iters=n_iters, bias_margin_scale=bias_margin_scale, seed=seed
            )
            return lbl, c, "balanced_kmeans"
        lbl, c = fast_spherical_kmeans(keys, n_clusters=k, n_iters=min(12, n_iters), seed=seed)
        return lbl, c, "lloyd"

    eff_backend = resolve_emeans_backend(emeans_backend)
    if mode == "auto" and n >= int(emeans_strict_min_n):
        lbl, c = _run_emeans_balanced(
            keys,
            k=k,
            nepochs=emeans_nepochs,
            batch_law=emeans_batch_law,
            u=max(0.02, float(emeans_u)),
            lower_factor=1.0,
            upper_factor=1.0,
            backend=eff_backend,
            cuda_graphs=emeans_cuda_graphs,
            seed=seed,
        )
        return lbl, c, f"emeans_strict:{eff_backend}"

    if mode in ("auto", "emeans_softband"):
        lbl, c = _run_emeans_balanced(
            keys,
            k=k,
            nepochs=emeans_nepochs,
            batch_law=emeans_batch_law,
            u=emeans_u,
            lower_factor=emeans_lower_factor,
            upper_factor=emeans_upper_factor,
            backend=eff_backend,
            cuda_graphs=emeans_cuda_graphs,
            seed=seed,
        )
        return lbl, c, f"emeans_softband:{eff_backend}"

    if mode == "emeans_strict":
        lbl, c = _run_emeans_balanced(
            keys,
            k=k,
            nepochs=emeans_nepochs,
            batch_law=emeans_batch_law,
            u=max(0.02, float(emeans_u)),
            lower_factor=1.0,
            upper_factor=1.0,
            backend=eff_backend,
            cuda_graphs=emeans_cuda_graphs,
            seed=seed,
        )
        return lbl, c, f"emeans_strict:{eff_backend}"

    if mode == "emeans_spherical":
        eff_ep = float(emeans_nepochs) if emeans_nepochs <= 5.0 else 2.5
        lbl, c = _run_emeans_spherical(
            keys, k=k, nepochs=eff_ep, batch_law=emeans_batch_law, backend=eff_backend, seed=seed
        )
        return lbl, c, f"emeans_spherical:{eff_backend}"

    if mode == "hybrid_emeans":
        eff_ep = min(2.5, float(emeans_nepochs))
        _, c0 = _run_emeans_spherical(
            keys, k=k, nepochs=eff_ep, batch_law=emeans_batch_law, backend=eff_backend, seed=seed
        )
        lbl, c = _margin_adaptive_dual_refine(
            keys,
            c0,
            n_iters=6,
            bias_margin_scale=bias_margin_scale,
            seed=seed,
            backend=eff_backend,
        )
        return lbl, c, f"hybrid_emeans:{eff_backend}"

    raise ValueError(f"Unknown partitioner mode: {partitioner}")


def repair_bounded_leaves(
    doc_ids: np.ndarray,
    keys: np.ndarray,
    lbls: np.ndarray,
    cents: np.ndarray,
    max_leaf_docs: int,
    min_fill: float = 0.30,
) -> list[np.ndarray]:
    n = len(doc_ids)
    k = len(cents)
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


def tiered_bounded_leaves(
    doc_ids: np.ndarray,
    keys: np.ndarray,
    max_leaf_docs: int,
    partitioner: str = "auto",
    target_fill: float = 0.80,
    min_fill: float = 0.30,
    bias_margin_scale: float = 0.45,
    emeans_min_n: int = 4096,
    emeans_strict_min_n: int = 100000,
    emeans_nepochs: float = 5.0,
    emeans_batch_law: str = "throughput",
    emeans_u: float = 0.005,
    emeans_lower_factor: float = 0.70,
    emeans_upper_factor: float = 1.35,
    emeans_backend: str = "auto",
    emeans_cuda_graphs: bool = False,
    seed: int = 42,
) -> list[np.ndarray]:
    n = len(doc_ids)
    if n <= max_leaf_docs:
        return [doc_ids.astype(np.int32, copy=False)]

    mode = str(partitioner).lower()
    if mode in ("balanced_kmeans", "lloyd") or (mode == "auto" and n < int(emeans_min_n)):
        return balanced_bounded_leaves(
            doc_ids,
            keys,
            max_leaf_docs=max_leaf_docs,
            target_fill=target_fill,
            min_fill=min_fill,
            bias_margin_scale=bias_margin_scale,
            seed=seed,
        )

    eff_target = max(1.0, float(max_leaf_docs) * min(0.94, max(0.50, target_fill)))
    k = max(2, int(math.ceil(n / eff_target)))
    while k * max_leaf_docs < n:
        k += 1

    lbls, cents, _ = partition_vectors(
        keys,
        n_clusters=k,
        partitioner=mode,
        balanced=True,
        n_iters=14,
        bias_margin_scale=bias_margin_scale,
        emeans_min_n=emeans_min_n,
        emeans_strict_min_n=emeans_strict_min_n,
        emeans_nepochs=emeans_nepochs,
        emeans_batch_law=emeans_batch_law,
        emeans_u=emeans_u,
        emeans_lower_factor=emeans_lower_factor,
        emeans_upper_factor=emeans_upper_factor,
        emeans_backend=emeans_backend,
        emeans_cuda_graphs=emeans_cuda_graphs,
        seed=seed,
    )
    return repair_bounded_leaves(
        doc_ids, keys, lbls, cents, max_leaf_docs=max_leaf_docs, min_fill=min_fill
    )
