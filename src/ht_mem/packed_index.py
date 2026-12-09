import math
import numpy as np
from scipy import sparse
import torch
from .math_ops import (
    add_leaf_margin_overlap_in_branch,
    assign_root_by_cosine_margin,
    assign_with_overlap,
    balanced_bounded_leaves,
    balanced_spherical_kmeans,
    build_sparse_group_prototypes,
    fast_spherical_kmeans,
    fit_prototypes,
    l2_normalize_np,
    split_to_bounded_leaves,
    zscore_np,
)
from .partitioners import partition_vectors, tiered_bounded_leaves


def _build_leaf_sparse_csr(
    doc_sparse_csr: sparse.csr_matrix,
    doc_ids: np.ndarray,
    scalpel_mode: str = "none",
    local_idf_gamma: float = 0.0,
) -> sparse.csr_matrix:
    cnt = int(len(doc_ids))
    v_dim = int(doc_sparse_csr.shape[1])
    if cnt == 0:
        return sparse.csr_matrix((0, v_dim), dtype=np.float32)
    indptr = doc_sparse_csr.indptr
    indices = doc_sparse_csr.indices
    data = doc_sparse_csr.data

    out_indptr = np.zeros(cnt + 1, dtype=np.int64)
    col_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for slot_i, di in enumerate(doc_ids):
        di_int = int(di)
        s, e = int(indptr[di_int]), int(indptr[di_int + 1])
        out_indptr[slot_i + 1] = out_indptr[slot_i] + (e - s)
        if s < e:
            col_parts.append(indices[s:e].astype(np.int32, copy=False))
            val_parts.append(data[s:e].astype(np.float32, copy=False))

    tot = int(out_indptr[-1])
    if tot == 0:
        return sparse.csr_matrix((cnt, v_dim), dtype=np.float32)

    cols = np.concatenate(col_parts)
    vals = np.concatenate(val_parts)

    if scalpel_mode != "none" and local_idf_gamma > 0.0 and cnt > 1:
        vals = vals.copy()
        u_cols, inv = np.unique(cols, return_inverse=True)
        if scalpel_mode == "residual":
            sums = np.bincount(inv, weights=vals, minlength=len(u_cols)).astype(np.float32)
            means = sums / float(cnt)
            vals = vals - float(local_idf_gamma) * means[inv]
            keep = vals > 1e-6
            if not np.all(keep):
                row_ids = np.repeat(np.arange(cnt, dtype=np.int32), np.diff(out_indptr))
                row_ids = row_ids[keep]
                cols = cols[keep]
                vals = vals[keep].astype(np.float32, copy=False)
                out_indptr = np.zeros(cnt + 1, dtype=np.int64)
                if len(row_ids) > 0:
                    np.cumsum(np.bincount(row_ids, minlength=cnt), out=out_indptr[1:])
        elif scalpel_mode == "local_idf":
            df = np.bincount(inv, minlength=len(u_cols)).astype(np.float32)
            raw_idf = np.log1p(float(cnt) / (1.0 + df))
            max_idf = max(1e-6, math.log1p(float(cnt) / 2.0))
            mult = np.power(np.clip(raw_idf / max_idf, 1e-4, 2.0), float(local_idf_gamma)).astype(np.float32)
            vals = (vals * mult[inv]).astype(np.float32, copy=False)
        elif scalpel_mode == "local_idf_lift":
            df = np.bincount(inv, minlength=len(u_cols)).astype(np.float32)
            denom = math.log(max(2.0, float(cnt)))
            rarity = np.log(np.maximum(1.0, float(cnt) / np.maximum(1.0, df))) / denom
            mult = (1.0 + float(local_idf_gamma) * rarity).astype(np.float32)
            vals = (vals * mult[inv]).astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unknown sparse scalpel mode: {scalpel_mode}")

    return sparse.csr_matrix((vals, cols, out_indptr), shape=(cnt, v_dim), dtype=np.float32)


class PackedHTMemIndex:
    def __init__(
        self,
        depth: int = 2,
        n_branches: int = 0,
        max_leaf_docs: int = 32,
        balanced: bool = True,
        partitioner: str = "auto",
        emeans_min_n: int = 4096,
        emeans_strict_min_n: int = 100000,
        emeans_nepochs: float = 5.0,
        emeans_batch_law: str = "throughput",
        emeans_u: float = 0.005,
        emeans_lower_factor: float = 0.70,
        emeans_upper_factor: float = 1.35,
        emeans_backend: str = "auto",
        emeans_cuda_graphs: bool = False,
        target_fill: float = 0.80,
        min_fill: float = 0.30,
        bias_margin_scale: float = 0.45,
        root_overlap_mode: str = "margin",
        target_root_overlap: float = 1.20,
        root_overlap_ratio: float = 0.93,
        free_slot_leaf_fill: bool = True,
        free_slot_tau_leaf: float | None = None,
        cold_branch_center_alpha: float = 0.0,
        n_prototypes: int = 6,
        enable_dynamic_branches: bool = True,
        stage_novel_docs: bool = True,
        dynamic_novel_quantile: float = 0.20,
        dynamic_min_branch_docs: int = 0,
        dynamic_target_branch_size: int = 1100,
        seed: int = 42,
    ):
        self.depth = max(2, int(depth))
        self.n_branches = int(n_branches)
        self.max_leaf_docs = int(max_leaf_docs)
        self.balanced = bool(balanced)
        self.partitioner = str(partitioner)
        self.emeans_min_n = int(emeans_min_n)
        self.emeans_strict_min_n = int(emeans_strict_min_n)
        self.emeans_nepochs = float(emeans_nepochs)
        self.emeans_batch_law = str(emeans_batch_law)
        self.emeans_u = float(emeans_u)
        self.emeans_lower_factor = float(emeans_lower_factor)
        self.emeans_upper_factor = float(emeans_upper_factor)
        self.emeans_backend = str(emeans_backend)
        self.emeans_cuda_graphs = bool(emeans_cuda_graphs)
        self.target_fill = float(target_fill)
        self.min_fill = float(min_fill)
        self.bias_margin_scale = float(bias_margin_scale)
        self.root_overlap_mode = str(root_overlap_mode)
        self.target_root_overlap = float(target_root_overlap)
        self.root_overlap_ratio = float(root_overlap_ratio)
        self.free_slot_leaf_fill = bool(free_slot_leaf_fill)
        self.free_slot_tau_leaf = free_slot_tau_leaf
        self.cold_branch_center_alpha = float(cold_branch_center_alpha)
        self.n_prototypes = int(n_prototypes)
        self.enable_dynamic_branches = bool(enable_dynamic_branches)
        self.stage_novel_docs = bool(stage_novel_docs)
        self.dynamic_novel_quantile = float(dynamic_novel_quantile)
        self.dynamic_min_branch_docs = int(dynamic_min_branch_docs)
        self.dynamic_target_branch_size = int(dynamic_target_branch_size)
        self.seed = int(seed)
        self.root_partitioner_used: str = ""

        self.n_docs = 0
        self.dim = 0
        self.n_branches_actual = 0
        self.n_leaves_total = 0
        self.total_leaf_entries = 0
        self.max_slot = 0
        self.max_leaves_per_branch = 0

        self._doc_keys_buf: np.ndarray | None = None
        self.doc_keys_np: np.ndarray | None = None
        self.doc_to_leaves: dict[int, list[tuple[int, int, int]]] = {}
        self.leaf_doc_lists: list[np.ndarray] = []
        self._leaf_branch_ids_buf: np.ndarray | None = None
        self.leaf_branch_ids: np.ndarray | None = None

        self.root_protos_np: np.ndarray | None = None
        self.root_proto_mask_np: np.ndarray | None = None
        self.branch_summary_np: np.ndarray | None = None
        self.branch_leaf_centroids_np: np.ndarray | None = None
        self.branch_leaf_valid_np: np.ndarray | None = None
        self.branch_leaf_global_np: np.ndarray | None = None

        self.level_protos_np: list[np.ndarray] = []
        self.level_proto_mask_np: list[np.ndarray] = []
        self.level_child_ids_np: list[np.ndarray] = []
        self.level_child_mask_np: list[np.ndarray] = []

        self._leaf_keys_buf: np.ndarray | None = None
        self._leaf_doc_ids_buf: np.ndarray | None = None
        self._leaf_slot_mask_buf: np.ndarray | None = None
        self._leaf_centroids_buf: np.ndarray | None = None
        self.leaf_keys_np: np.ndarray | None = None
        self.leaf_doc_ids_np: np.ndarray | None = None
        self.leaf_slot_mask_np: np.ndarray | None = None
        self.leaf_centroids_flat_np: np.ndarray | None = None

        self.novel_sim_threshold: float = -1.0
        self.dynamic_min_coherence: float = 0.0
        self._novel_doc_ids: list[int] = []
        self._novel_spawn_events: int = 0

        self.has_sparse: bool = False
        self.sparse_vocab_dim: int = 0
        self.sparse_scalpel_mode: str = "none"
        self.sparse_local_idf_gamma: float = 0.0
        self.sparse_branch_proto_mode: str = "mean"
        self.sparse_branch_topk: int = 512
        self.sparse_leaf_topk: int = 192
        self.sparse_build_leaf_protos: bool = False
        self.doc_sparse_csr: sparse.csr_matrix | None = None
        self.doc_scalpel_csr: sparse.csr_matrix | None = None
        self.leaf_sparse_csrs: list[sparse.csr_matrix] = []
        self.branch_sparse_protos_csr: sparse.csr_matrix | None = None
        self.leaf_sparse_protos_csr: sparse.csr_matrix | None = None
        self._branch_leaf_sp_csrs: list[sparse.csr_matrix] = []
        self._q_sp_buf: np.ndarray | None = None

        self._device_cache: dict[str, dict[str, torch.Tensor | list[torch.Tensor]]] = {}

    def invalidate_device_cache(self):
        self._device_cache.clear()

    def _set_doc_keys(self, keys: np.ndarray):
        arr = np.ascontiguousarray(keys, dtype=np.float32)
        self._doc_keys_buf = arr
        self.n_docs, self.dim = arr.shape
        self.doc_keys_np = self._doc_keys_buf[: self.n_docs]

    def _ensure_doc_capacity(self, needed: int):
        if self._doc_keys_buf is None:
            raise RuntimeError("Index is not built")
        cur_cap = self._doc_keys_buf.shape[0]
        if needed <= cur_cap:
            return
        new_cap = max(64, cur_cap * 2, needed)
        new_buf = np.empty((new_cap, self.dim), dtype=np.float32)
        new_buf[: self.n_docs] = self._doc_keys_buf[: self.n_docs]
        self._doc_keys_buf = new_buf
        self.doc_keys_np = self._doc_keys_buf[: self.n_docs]

    def _sync_leaf_views(self):
        n_l = self.n_leaves_total
        self.leaf_keys_np = self._leaf_keys_buf[:n_l]
        self.leaf_doc_ids_np = self._leaf_doc_ids_buf[:n_l]
        self.leaf_slot_mask_np = self._leaf_slot_mask_buf[:n_l]
        self.leaf_centroids_flat_np = self._leaf_centroids_buf[:n_l]
        self.leaf_branch_ids = self._leaf_branch_ids_buf[:n_l]

    def _ensure_leaf_capacity(self, needed: int):
        cur_cap = self._leaf_keys_buf.shape[0]
        if needed <= cur_cap:
            return
        new_cap = max(16, cur_cap * 2, needed)
        new_k = np.zeros((new_cap, self.max_slot, self.dim), dtype=np.float32)
        new_d = np.full((new_cap, self.max_slot), -1, dtype=np.int32)
        new_m = np.zeros((new_cap, self.max_slot), dtype=bool)
        new_c = np.zeros((new_cap, self.dim), dtype=np.float32)
        new_b = np.zeros(new_cap, dtype=np.int32)
        n_l = self.n_leaves_total
        new_k[:n_l] = self._leaf_keys_buf[:n_l]
        new_d[:n_l] = self._leaf_doc_ids_buf[:n_l]
        new_m[:n_l] = self._leaf_slot_mask_buf[:n_l]
        new_c[:n_l] = self._leaf_centroids_buf[:n_l]
        new_b[:n_l] = self._leaf_branch_ids_buf[:n_l]
        self._leaf_keys_buf = new_k
        self._leaf_doc_ids_buf = new_d
        self._leaf_slot_mask_buf = new_m
        self._leaf_centroids_buf = new_c
        self._leaf_branch_ids_buf = new_b
        self._sync_leaf_views()

    def _resolve_n_branches(self, n_docs: int) -> int:
        if self.n_branches > 0:
            return max(1, min(self.n_branches, max(1, n_docs // 2)))
        ov = self.target_root_overlap if (self.root_overlap_mode == "margin" and self.target_root_overlap > 1.0) else 1.0
        eff_fill = self.target_fill if self.balanced else 0.55
        est_m = max(2.0, (ov * float(n_docs)) / max(1.0, eff_fill * float(self.max_leaf_docs)))
        auto_b = int(np.clip(round(1.15 * math.sqrt(est_m)), 8, 64))
        return max(1, min(auto_b, max(1, n_docs // 4)))

    def _effective_min_branch_docs(self) -> int:
        if self.dynamic_min_branch_docs > 0:
            return self.dynamic_min_branch_docs
        return max(self.max_leaf_docs * 2, min(450, max(32, self.n_docs // 40)))

    def _max_root_proto_similarity(self, keys: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        n = len(keys)
        n_b, n_p, dim = self.root_protos_np.shape
        rp = torch.from_numpy(self.root_protos_np.reshape(n_b * n_p, dim))
        rpm = torch.from_numpy(self.root_proto_mask_np.reshape(1, n_b * n_p))
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            x_c = torch.from_numpy(keys[start:end].astype(np.float32, copy=False))
            sims = torch.mm(x_c, rp.T).masked_fill(~rpm, -1e9)
            out[start:end] = sims.max(dim=1).values.numpy()
        return out

    def _calibrate_dynamic_thresholds(self, keys: np.ndarray):
        n = len(keys)
        if n == 0 or self.root_protos_np is None:
            return
        if n > 8192:
            rng = np.random.default_rng(self.seed + 17)
            sub = keys[rng.choice(n, size=8192, replace=False)]
        else:
            sub = keys
        proto_sims = self._max_root_proto_similarity(sub)
        self.novel_sim_threshold = float(np.quantile(proto_sims, np.clip(self.dynamic_novel_quantile, 0.01, 0.50)))
        bsum_sims = (sub @ self.branch_summary_np.T).max(axis=1)
        self.dynamic_min_coherence = float(np.median(bsum_sims))
        self._novel_doc_ids = []
        self._novel_spawn_events = 0

    def build(self, doc_embs: np.ndarray) -> "PackedHTMemIndex":
        self.invalidate_device_cache()
        self._clear_sparse_state()
        keys = l2_normalize_np(doc_embs)
        self._set_doc_keys(keys)
        if self.depth == 2:
            self._build_depth2(keys)
            self._calibrate_dynamic_thresholds(keys)
        else:
            self._build_recursive_depth(keys)
        return self

    def _clear_sparse_state(self):
        self.has_sparse = False
        self.sparse_vocab_dim = 0
        self.doc_sparse_csr = None
        self.doc_scalpel_csr = None
        self.leaf_sparse_csrs = []
        self.branch_sparse_protos_csr = None
        self.leaf_sparse_protos_csr = None
        self._branch_leaf_sp_csrs = []
        self._q_sp_buf = None

    def _pack_leaves(self, keys: np.ndarray, leaf_doc_lists: list[np.ndarray], leaf_branch_ids: list[int]):
        n_leaves = len(leaf_doc_lists)
        max_slot = max(1, self.max_leaf_docs if self.balanced else 1, max(len(arr) for arr in leaf_doc_lists))
        self.n_leaves_total = n_leaves
        self.max_slot = max_slot
        self.leaf_doc_lists = [arr.astype(np.int32, copy=False) for arr in leaf_doc_lists]
        self.total_leaf_entries = int(sum(len(arr) for arr in leaf_doc_lists))

        self._leaf_keys_buf = np.zeros((n_leaves, max_slot, self.dim), dtype=np.float32)
        self._leaf_doc_ids_buf = np.full((n_leaves, max_slot), -1, dtype=np.int32)
        self._leaf_slot_mask_buf = np.zeros((n_leaves, max_slot), dtype=bool)
        self._leaf_centroids_buf = np.zeros((n_leaves, self.dim), dtype=np.float32)
        self._leaf_branch_ids_buf = np.asarray(leaf_branch_ids, dtype=np.int32).copy()

        for li, d_arr in enumerate(self.leaf_doc_lists):
            cnt = len(d_arr)
            if cnt == 0:
                continue
            lk = keys[d_arr]
            self._leaf_keys_buf[li, :cnt] = lk
            self._leaf_doc_ids_buf[li, :cnt] = d_arr
            self._leaf_slot_mask_buf[li, :cnt] = True
            self._leaf_centroids_buf[li] = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]

        self._sync_leaf_views()

    def _assign_root_buckets(self, keys: np.ndarray, c0: np.ndarray, lbl0: np.ndarray) -> list[np.ndarray]:
        if self.root_overlap_mode == "margin":
            raw_buckets, _ = assign_root_by_cosine_margin(
                keys, c0, lbl0, target_overlap=self.target_root_overlap
            )
            return raw_buckets
        if self.root_overlap_mode == "ratio":
            return assign_with_overlap(keys, c0, lbl0, overlap_ratio=self.root_overlap_ratio)
        if self.root_overlap_mode == "none":
            return assign_with_overlap(keys, c0, lbl0, overlap_ratio=1.0)
        raise ValueError(f"Unknown root_overlap_mode: {self.root_overlap_mode}")

    def _partition_node(
        self,
        keys: np.ndarray,
        n_clusters: int,
        n_iters: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        return partition_vectors(
            keys,
            n_clusters=n_clusters,
            partitioner=self.partitioner,
            balanced=self.balanced,
            n_iters=n_iters,
            bias_margin_scale=self.bias_margin_scale,
            emeans_min_n=self.emeans_min_n,
            emeans_strict_min_n=self.emeans_strict_min_n,
            emeans_nepochs=self.emeans_nepochs,
            emeans_batch_law=self.emeans_batch_law,
            emeans_u=self.emeans_u,
            emeans_lower_factor=self.emeans_lower_factor,
            emeans_upper_factor=self.emeans_upper_factor,
            emeans_backend=self.emeans_backend,
            emeans_cuda_graphs=self.emeans_cuda_graphs,
            seed=seed,
        )

    def _build_depth2(self, keys: np.ndarray):
        nb = self._resolve_n_branches(self.n_docs)
        lbl0, c0, used_part = self._partition_node(keys, n_clusters=nb, n_iters=16, seed=self.seed)
        self.root_partitioner_used = used_part

        raw_buckets = self._assign_root_buckets(keys, c0, lbl0)
        valid_buckets = [b for b in raw_buckets if len(b) > 0]
        actual_nb = len(valid_buckets)
        self.n_branches_actual = actual_nb

        root_protos = np.zeros((actual_nb, self.n_prototypes, self.dim), dtype=np.float32)
        root_proto_mask = np.zeros((actual_nb, self.n_prototypes), dtype=bool)
        branch_summary = np.zeros((actual_nb, self.dim), dtype=np.float32)

        leaf_doc_lists: list[np.ndarray] = []
        leaf_branch_ids: list[int] = []
        branch_leaf_globals: list[list[int]] = []
        self.doc_to_leaves = {}

        for b_idx, b_arr in enumerate(valid_buckets):
            b_keys = keys[b_arr]
            bp = fit_prototypes(b_keys, self.n_prototypes, seed=self.seed + b_idx * 13 + 7)
            root_protos[b_idx, : len(bp)] = bp
            root_proto_mask[b_idx, : len(bp)] = True
            branch_summary[b_idx] = l2_normalize_np(bp.mean(axis=0, keepdims=True))[0]

            if self.balanced:
                chunks = tiered_bounded_leaves(
                    b_arr,
                    b_keys,
                    max_leaf_docs=self.max_leaf_docs,
                    partitioner=self.partitioner,
                    target_fill=self.target_fill,
                    min_fill=self.min_fill,
                    bias_margin_scale=self.bias_margin_scale,
                    emeans_min_n=self.emeans_min_n,
                    emeans_strict_min_n=self.emeans_strict_min_n,
                    emeans_nepochs=self.emeans_nepochs,
                    emeans_batch_law=self.emeans_batch_law,
                    emeans_u=self.emeans_u,
                    emeans_lower_factor=self.emeans_lower_factor,
                    emeans_upper_factor=self.emeans_upper_factor,
                    emeans_backend=self.emeans_backend,
                    emeans_cuda_graphs=self.emeans_cuda_graphs,
                    seed=self.seed + 1000 + b_idx,
                )
            else:
                chunks = split_to_bounded_leaves(
                    b_arr, b_keys, max_leaf_docs=self.max_leaf_docs, seed=self.seed + 1000 + b_idx
                )

            if self.free_slot_leaf_fill and len(chunks) > 1:
                chunks = add_leaf_margin_overlap_in_branch(
                    chunks,
                    keys,
                    max_leaf_docs=self.max_leaf_docs,
                    tau_leaf=self.free_slot_tau_leaf,
                    free_slot_only=True,
                )

            g_ids = []
            for local_li, l_docs in enumerate(chunks):
                g_id = len(leaf_doc_lists)
                leaf_doc_lists.append(l_docs)
                leaf_branch_ids.append(b_idx)
                g_ids.append(g_id)
                for di in l_docs:
                    self.doc_to_leaves.setdefault(int(di), []).append((b_idx, local_li, g_id))
            branch_leaf_globals.append(g_ids)

        self._pack_leaves(keys, leaf_doc_lists, leaf_branch_ids)

        max_l = max(len(g) for g in branch_leaf_globals)
        self.max_leaves_per_branch = max_l
        b_leaf_cents = np.zeros((actual_nb, max_l, self.dim), dtype=np.float32)
        b_leaf_valid = np.zeros((actual_nb, max_l), dtype=bool)
        b_leaf_global = np.zeros((actual_nb, max_l), dtype=np.int32)
        for b_idx, g_ids in enumerate(branch_leaf_globals):
            cnt = len(g_ids)
            b_leaf_cents[b_idx, :cnt] = self.leaf_centroids_flat_np[g_ids]
            b_leaf_valid[b_idx, :cnt] = True
            b_leaf_global[b_idx, :cnt] = np.asarray(g_ids, dtype=np.int32)

        self.root_protos_np = root_protos
        self.root_proto_mask_np = root_proto_mask
        self.branch_summary_np = branch_summary
        self.branch_leaf_centroids_np = b_leaf_cents
        self.branch_leaf_valid_np = b_leaf_valid
        self.branch_leaf_global_np = b_leaf_global

        self.level_protos_np = [b_leaf_cents[:, :, None, :]]
        self.level_proto_mask_np = [b_leaf_valid[:, :, None]]
        self.level_child_ids_np = [b_leaf_global]
        self.level_child_mask_np = [b_leaf_valid]

    def _build_recursive_depth(self, keys: np.ndarray):
        eff_fill = self.target_fill if self.balanced else 0.65
        est_leaves = max(2, int(math.ceil(self.n_docs / max(1, int(self.max_leaf_docs * eff_fill)))))
        fanout = max(4, int(round(est_leaves ** (1.0 / float(self.depth)))))
        nb0 = min(self.n_docs, max(4, fanout))

        lbl0, c0, used_part = self._partition_node(keys, n_clusters=nb0, n_iters=14, seed=self.seed)
        self.root_partitioner_used = used_part
        raw_buckets = self._assign_root_buckets(keys, c0, lbl0)
        curr_nodes = [b for b in raw_buckets if len(b) > 0]
        actual_nb = len(curr_nodes)
        self.n_branches_actual = actual_nb

        root_protos = np.zeros((actual_nb, self.n_prototypes, self.dim), dtype=np.float32)
        root_proto_mask = np.zeros((actual_nb, self.n_prototypes), dtype=bool)
        branch_summary = np.zeros((actual_nb, self.dim), dtype=np.float32)
        for b_idx, b_arr in enumerate(curr_nodes):
            bp = fit_prototypes(keys[b_arr], self.n_prototypes, seed=self.seed + b_idx * 13 + 7)
            root_protos[b_idx, : len(bp)] = bp
            root_proto_mask[b_idx, : len(bp)] = True
            branch_summary[b_idx] = l2_normalize_np(bp.mean(axis=0, keepdims=True))[0]

        self.root_protos_np = root_protos
        self.root_proto_mask_np = root_proto_mask
        self.branch_summary_np = branch_summary

        node_branch_origin = list(range(actual_nb))
        self.level_protos_np = []
        self.level_proto_mask_np = []
        self.level_child_ids_np = []
        self.level_child_mask_np = []

        for lvl in range(1, self.depth):
            is_last = lvl == self.depth - 1
            next_nodes: list[np.ndarray] = []
            next_origins: list[int] = []
            per_parent_ids: list[list[int]] = []
            per_parent_protos: list[list[np.ndarray]] = []
            p_per_child = 1 if is_last else min(4, self.n_prototypes)

            for p_idx, p_docs in enumerate(curr_nodes):
                p_keys = keys[p_docs]
                origin_b = node_branch_origin[p_idx]
                if is_last:
                    if self.balanced:
                        sub_chunks = tiered_bounded_leaves(
                            p_docs,
                            p_keys,
                            max_leaf_docs=self.max_leaf_docs,
                            partitioner=self.partitioner,
                            target_fill=self.target_fill,
                            min_fill=self.min_fill,
                            bias_margin_scale=self.bias_margin_scale,
                            emeans_min_n=self.emeans_min_n,
                            emeans_strict_min_n=self.emeans_strict_min_n,
                            emeans_nepochs=self.emeans_nepochs,
                            emeans_batch_law=self.emeans_batch_law,
                            emeans_u=self.emeans_u,
                            emeans_lower_factor=self.emeans_lower_factor,
                            emeans_upper_factor=self.emeans_upper_factor,
                            emeans_backend=self.emeans_backend,
                            emeans_cuda_graphs=self.emeans_cuda_graphs,
                            seed=self.seed + lvl * 10000 + p_idx,
                        )
                    else:
                        sub_chunks = split_to_bounded_leaves(
                            p_docs, p_keys, max_leaf_docs=self.max_leaf_docs, seed=self.seed + lvl * 10000 + p_idx
                        )
                    if self.free_slot_leaf_fill and len(sub_chunks) > 1:
                        sub_chunks = add_leaf_margin_overlap_in_branch(
                            sub_chunks,
                            keys,
                            max_leaf_docs=self.max_leaf_docs,
                            tau_leaf=self.free_slot_tau_leaf,
                            free_slot_only=True,
                        )
                else:
                    if len(p_docs) <= self.max_leaf_docs:
                        sub_chunks = [p_docs]
                    else:
                        rem_levels = self.depth - lvl
                        k_sub = max(
                            2,
                            min(
                                fanout,
                                int(math.ceil((len(p_docs) / max(1, self.max_leaf_docs)) ** (1.0 / rem_levels))),
                            ),
                        )
                        sub_lbl, _, _ = self._partition_node(
                            p_keys,
                            n_clusters=k_sub,
                            n_iters=10,
                            seed=self.seed + lvl * 10000 + p_idx,
                        )
                        order = np.argsort(sub_lbl, kind="mergesort")
                        counts = np.bincount(sub_lbl[order], minlength=k_sub)
                        splits = np.cumsum(counts)[:-1]
                        sub_chunks = [p_docs[g] for g in np.split(order, splits) if len(g) > 0]

                c_ids = []
                c_protos = []
                for c_off, c_docs in enumerate(sub_chunks):
                    cid = len(next_nodes)
                    next_nodes.append(c_docs)
                    next_origins.append(origin_b)
                    c_ids.append(cid)
                    if is_last:
                        c_protos.append(l2_normalize_np(keys[c_docs].mean(axis=0, keepdims=True)))
                    else:
                        c_protos.append(
                            fit_prototypes(keys[c_docs], p_per_child, seed=self.seed + lvl * 50000 + cid * 7 + c_off)
                        )
                per_parent_ids.append(c_ids)
                per_parent_protos.append(c_protos)

            n_parents = len(curr_nodes)
            max_c = max(len(c) for c in per_parent_ids)
            lvl_protos = np.zeros((n_parents, max_c, p_per_child, self.dim), dtype=np.float32)
            lvl_pmask = np.zeros((n_parents, max_c, p_per_child), dtype=bool)
            lvl_cids = np.zeros((n_parents, max_c), dtype=np.int32)
            lvl_cmask = np.zeros((n_parents, max_c), dtype=bool)

            for p_idx in range(n_parents):
                for ci, (cid, pr) in enumerate(zip(per_parent_ids[p_idx], per_parent_protos[p_idx])):
                    lvl_cids[p_idx, ci] = cid
                    lvl_cmask[p_idx, ci] = True
                    lvl_protos[p_idx, ci, : len(pr)] = pr
                    lvl_pmask[p_idx, ci, : len(pr)] = True

            self.level_protos_np.append(lvl_protos)
            self.level_proto_mask_np.append(lvl_pmask)
            self.level_child_ids_np.append(lvl_cids)
            self.level_child_mask_np.append(lvl_cmask)

            curr_nodes = next_nodes
            node_branch_origin = next_origins

        self._pack_leaves(keys, curr_nodes, node_branch_origin)
        self.doc_to_leaves = {}
        for g_id, l_docs in enumerate(self.leaf_doc_lists):
            ob = int(self.leaf_branch_ids[g_id])
            for di in l_docs:
                self.doc_to_leaves.setdefault(int(di), []).append((ob, g_id, g_id))

    def attach_sparse_keys(
        self,
        doc_sparse_csr: sparse.csr_matrix,
        scalpel_mode: str = "none",
        local_idf_gamma: float = 0.0,
        branch_proto_mode: str = "mean",
        branch_topk: int = 512,
        leaf_topk: int = 192,
        build_leaf_protos: bool = False,
    ) -> "PackedHTMemIndex":
        if self.doc_keys_np is None or self.depth != 2:
            raise RuntimeError("attach_sparse_keys requires a built depth=2 index")
        sp_mat = doc_sparse_csr.tocsr().astype(np.float32, copy=False)
        if sp_mat.shape[0] != self.n_docs:
            raise ValueError(f"Sparse matrix rows ({sp_mat.shape[0]}) != index n_docs ({self.n_docs})")
        self.doc_sparse_csr = sp_mat
        self.sparse_vocab_dim = int(sp_mat.shape[1])
        self.sparse_scalpel_mode = str(scalpel_mode)
        self.sparse_local_idf_gamma = float(local_idf_gamma)
        self.sparse_branch_proto_mode = str(branch_proto_mode)
        self.sparse_branch_topk = int(branch_topk)
        self.sparse_leaf_topk = int(leaf_topk)
        self.sparse_build_leaf_protos = bool(build_leaf_protos)
        self.has_sparse = True
        self._q_sp_buf = np.zeros(self.sparse_vocab_dim, dtype=np.float32)
        self._rebuild_all_sparse_structures()
        return self

    def _rebuild_all_sparse_structures(self):
        if not self.has_sparse or self.doc_sparse_csr is None:
            return
        self.leaf_sparse_csrs = [
            _build_leaf_sparse_csr(
                self.doc_sparse_csr,
                d_arr,
                scalpel_mode=self.sparse_scalpel_mode,
                local_idf_gamma=self.sparse_local_idf_gamma,
            )
            for d_arr in self.leaf_doc_lists
        ]

        if self.sparse_scalpel_mode != "none" and self.sparse_local_idf_gamma > 0.0:
            doc_rows: list[np.ndarray | None] = [None] * self.n_docs
            doc_vals: list[np.ndarray | None] = [None] * self.n_docs
            for g_id, d_arr in enumerate(self.leaf_doc_lists):
                l_csr = self.leaf_sparse_csrs[g_id]
                l_indptr = l_csr.indptr
                l_indices = l_csr.indices
                l_data = l_csr.data
                for slot_i, di in enumerate(d_arr):
                    di_int = int(di)
                    if doc_rows[di_int] is None:
                        s, e = int(l_indptr[slot_i]), int(l_indptr[slot_i + 1])
                        doc_rows[di_int] = l_indices[s:e]
                        doc_vals[di_int] = l_data[s:e]
            indptr = np.zeros(self.n_docs + 1, dtype=np.int64)
            c_list = []
            v_list = []
            for di in range(self.n_docs):
                if doc_rows[di] is None:
                    s, e = int(self.doc_sparse_csr.indptr[di]), int(self.doc_sparse_csr.indptr[di + 1])
                    c_arr = self.doc_sparse_csr.indices[s:e].astype(np.int32, copy=False)
                    v_arr = self.doc_sparse_csr.data[s:e].astype(np.float32, copy=False)
                else:
                    c_arr = doc_rows[di]
                    v_arr = doc_vals[di]
                c_list.append(c_arr)
                v_list.append(v_arr)
                indptr[di + 1] = indptr[di] + len(c_arr)
            tot = int(indptr[-1])
            self.doc_scalpel_csr = sparse.csr_matrix(
                (
                    np.concatenate(v_list) if tot > 0 else np.empty(0, dtype=np.float32),
                    np.concatenate(c_list) if tot > 0 else np.empty(0, dtype=np.int32),
                    indptr,
                ),
                shape=self.doc_sparse_csr.shape,
                dtype=np.float32,
            )
            self.doc_scalpel_csr.sort_indices()
        else:
            self.doc_scalpel_csr = self.doc_sparse_csr

        branch_groups: list[np.ndarray] = []
        for b_idx in range(self.n_branches_actual):
            valid = self.branch_leaf_valid_np[b_idx]
            g_ids = self.branch_leaf_global_np[b_idx, valid]
            if len(g_ids) == 0:
                branch_groups.append(np.empty(0, dtype=np.int32))
            else:
                branch_groups.append(np.unique(np.concatenate([self.leaf_doc_lists[int(g)] for g in g_ids])))

        self.branch_sparse_protos_csr = build_sparse_group_prototypes(
            self.doc_sparse_csr,
            branch_groups,
            top_k=self.sparse_branch_topk,
            mode=self.sparse_branch_proto_mode,
        )

        if self.sparse_build_leaf_protos:
            self.leaf_sparse_protos_csr = build_sparse_group_prototypes(
                self.doc_sparse_csr,
                self.leaf_doc_lists,
                top_k=self.sparse_leaf_topk,
                mode="mean",
            )
            self._rebuild_branch_leaf_sparse_csrs()
        else:
            self.leaf_sparse_protos_csr = None
            self._branch_leaf_sp_csrs = []

    def _rebuild_branch_leaf_sparse_csrs(self):
        self._branch_leaf_sp_csrs = []
        if self.leaf_sparse_protos_csr is None:
            return
        for b_idx in range(self.n_branches_actual):
            valid = self.branch_leaf_valid_np[b_idx]
            g_ids = self.branch_leaf_global_np[b_idx, valid]
            if len(g_ids) == 0:
                self._branch_leaf_sp_csrs.append(sparse.csr_matrix((0, self.sparse_vocab_dim), dtype=np.float32))
            else:
                self._branch_leaf_sp_csrs.append(self.leaf_sparse_protos_csr[g_ids].tocsr())

    def _fill_q_buf(self, q_cols: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
        if self._q_sp_buf is None or len(self._q_sp_buf) != self.sparse_vocab_dim:
            self._q_sp_buf = np.zeros(self.sparse_vocab_dim, dtype=np.float32)
        if len(q_cols) > 0:
            self._q_sp_buf[q_cols] = q_vals
        return self._q_sp_buf

    def _clear_q_buf(self, q_cols: np.ndarray):
        if self._q_sp_buf is not None and len(q_cols) > 0:
            self._q_sp_buf[q_cols] = 0.0

    def score_sparse_branches_from_buf(self, q_buf: np.ndarray) -> np.ndarray:
        if self.branch_sparse_protos_csr is None:
            return np.zeros(self.n_branches_actual, dtype=np.float32)
        return self.branch_sparse_protos_csr.dot(q_buf).astype(np.float32, copy=False)

    def score_sparse_branch_leaves_from_buf(self, branch_ids: np.ndarray, q_buf: np.ndarray) -> np.ndarray:
        k_b = len(branch_ids)
        max_l = self.max_leaves_per_branch
        out = np.zeros((k_b, max_l), dtype=np.float32)
        if not self._branch_leaf_sp_csrs:
            return out
        for pos_i, bid in enumerate(branch_ids):
            mat = self._branch_leaf_sp_csrs[int(bid)]
            n_l = mat.shape[0]
            if n_l > 0:
                out[pos_i, :n_l] = mat.dot(q_buf)
        return out

    def score_sparse_leaves_from_buf(self, global_leaf_ids: np.ndarray, q_buf: np.ndarray) -> np.ndarray:
        k_l = len(global_leaf_ids)
        out = np.zeros((k_l, self.max_slot), dtype=np.float32)
        if not self.leaf_sparse_csrs:
            return out
        for pos_i, g_id in enumerate(global_leaf_ids):
            mat = self.leaf_sparse_csrs[int(g_id)]
            cnt = mat.shape[0]
            if cnt > 0:
                out[pos_i, :cnt] = mat.dot(q_buf)
        return out

    def score_sparse_doc_ids_from_buf(self, doc_ids: list[int] | np.ndarray, q_buf: np.ndarray) -> np.ndarray:
        src = self.doc_scalpel_csr if self.doc_scalpel_csr is not None else self.doc_sparse_csr
        n_c = len(doc_ids)
        out = np.zeros(n_c, dtype=np.float32)
        if src is None or n_c == 0:
            return out
        indptr = src.indptr
        indices = src.indices
        data = src.data
        for i, di in enumerate(doc_ids):
            di_int = int(di)
            s, e = int(indptr[di_int]), int(indptr[di_int + 1])
            if s < e:
                out[i] = float(np.dot(data[s:e], q_buf[indices[s:e]]))
        return out

    def apply_focal_span_keys(self, span_mean_embs: np.ndarray, beta: float = 0.25):
        if self.doc_keys_np is None or self.leaf_keys_np is None:
            raise RuntimeError("Index must be built before applying focal span keys")
        blended = l2_normalize_np((1.0 - beta) * self.doc_keys_np + beta * l2_normalize_np(span_mean_embs))
        self._set_doc_keys(blended)
        self._pack_leaves(blended, self.leaf_doc_lists, self.leaf_branch_ids.tolist())
        if self.depth == 2 and self.branch_leaf_global_np is not None:
            for b_idx in range(self.n_branches_actual):
                valid = self.branch_leaf_valid_np[b_idx]
                g_ids = self.branch_leaf_global_np[b_idx, valid]
                self.branch_leaf_centroids_np[b_idx, valid] = self.leaf_centroids_flat_np[g_ids]
            self.level_protos_np = [self.branch_leaf_centroids_np[:, :, None, :]]
        self.invalidate_device_cache()

    def get_device_tensors(self, device: torch.device) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        key = str(device)
        if key in self._device_cache:
            return self._device_cache[key]
        cache: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "root_protos": torch.from_numpy(self.root_protos_np).to(device),
            "root_proto_mask": torch.from_numpy(self.root_proto_mask_np).to(device),
            "branch_summary": torch.from_numpy(self.branch_summary_np).to(device),
            "leaf_branch_ids": torch.from_numpy(self.leaf_branch_ids.astype(np.int64)).to(device),
            "leaf_keys": torch.from_numpy(self.leaf_keys_np).to(device),
            "leaf_doc_ids": torch.from_numpy(self.leaf_doc_ids_np.astype(np.int64)).to(device),
            "leaf_slot_mask": torch.from_numpy(self.leaf_slot_mask_np).to(device),
            "level_protos": [torch.from_numpy(x).to(device) for x in self.level_protos_np],
            "level_proto_mask": [torch.from_numpy(x).to(device) for x in self.level_proto_mask_np],
            "level_child_ids": [torch.from_numpy(x.astype(np.int64)).to(device) for x in self.level_child_ids_np],
            "level_child_mask": [torch.from_numpy(x).to(device) for x in self.level_child_mask_np],
        }
        self._device_cache[key] = cache
        return cache

    @torch.no_grad()
    def search_packed_cold(
        self,
        q_embs: np.ndarray,
        beams: tuple[int, ...] | None = None,
        top_k: int = 10,
        device: torch.device | None = None,
        branch_center_alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        dev = device or torch.device("cpu")
        t = self.get_device_tensors(dev)
        q_arr = l2_normalize_np(q_embs)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        q_t = torch.from_numpy(q_arr).to(dev)
        bsz = q_t.shape[0]

        if beams is None:
            if self.depth == 2:
                beams = (min(8, self.n_branches_actual), min(32, self.n_leaves_total))
            elif self.depth == 3:
                beams = (min(8, self.n_branches_actual), 24, min(44, self.n_leaves_total))
            else:
                beams = (min(8, self.n_branches_actual),) + (24,) * (self.depth - 2) + (min(48, self.n_leaves_total),)

        rp = t["root_protos"]
        rpm = t["root_proto_mask"]
        n_b, n_p, dim = rp.shape
        sims0 = torch.mm(q_t, rp.reshape(n_b * n_p, dim).T).view(bsz, n_b, n_p)
        sims0 = (sims0 * 16.0).masked_fill(~rpm.unsqueeze(0), -1e4)
        root_scores = torch.logsumexp(sims0, dim=-1) / 16.0
        _, curr_ids = torch.topk(root_scores, k=min(beams[0], n_b), dim=1)
        curr_valid = torch.ones_like(curr_ids, dtype=torch.bool)

        for li in range(len(t["level_protos"])):
            lp = t["level_protos"][li]
            lpm = t["level_proto_mask"][li]
            lcids = t["level_child_ids"][li]
            lcm = t["level_child_mask"][li]

            flat_p = curr_ids.reshape(-1)
            sel_p = lp.index_select(0, flat_p)
            sel_pm = lpm.index_select(0, flat_p)
            sel_cids = lcids.index_select(0, flat_p)
            sel_cm = lcm.index_select(0, flat_p)

            k_prev = curr_ids.shape[1]
            max_c = sel_p.shape[1]
            p_cnt = sel_p.shape[2]
            eff_cm = sel_cm.view(bsz, k_prev, max_c) & curr_valid.unsqueeze(-1)
            q_exp = q_t.unsqueeze(1).expand(bsz, k_prev, dim).reshape(bsz * k_prev, dim, 1)
            c_sims = torch.bmm(sel_p.reshape(bsz * k_prev, max_c * p_cnt, dim), q_exp).view(bsz, k_prev, max_c, p_cnt)
            if p_cnt > 1:
                c_scores = (
                    torch.logsumexp((c_sims * 16.0).masked_fill(~sel_pm.view(bsz, k_prev, max_c, p_cnt), -1e4), dim=-1)
                    / 16.0
                )
            else:
                c_scores = c_sims.squeeze(-1)
            c_scores = c_scores.masked_fill(~eff_cm, -1e9)

            flat_scores = c_scores.reshape(bsz, k_prev * max_c)
            flat_cids = sel_cids.view(bsz, k_prev * max_c)
            flat_cm = eff_cm.reshape(bsz, k_prev * max_c)
            k_next = min(beams[li + 1], flat_scores.shape[1])
            _, top_pos = torch.topk(flat_scores, k=k_next, dim=1)
            curr_ids = torch.gather(flat_cids, 1, top_pos)
            curr_valid = torch.gather(flat_cm, 1, top_pos)

        k_leaves = curr_ids.shape[1]
        flat_l = curr_ids.reshape(-1)
        lk = t["leaf_keys"].index_select(0, flat_l)
        ld = t["leaf_doc_ids"].index_select(0, flat_l).view(bsz, k_leaves * self.max_slot)
        lm = t["leaf_slot_mask"].index_select(0, flat_l) & curr_valid.reshape(-1, 1)

        q_lexp = q_t.unsqueeze(1).expand(bsz, k_leaves, dim).reshape(bsz * k_leaves, dim, 1)
        raw_sc = torch.bmm(lk, q_lexp).squeeze(-1)
        eff_alpha = self.cold_branch_center_alpha if branch_center_alpha is None else float(branch_center_alpha)
        if eff_alpha > 0.0 and "branch_summary" in t:
            lb_ids = t["leaf_branch_ids"].index_select(0, flat_l)
            b_mu = t["branch_summary"].index_select(0, lb_ids)
            lk_c = lk - eff_alpha * b_mu.unsqueeze(1)
            lk_c = lk_c / lk_c.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            q_c = q_lexp.squeeze(-1) - eff_alpha * b_mu
            q_c = q_c / q_c.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            sym_sc = torch.bmm(lk_c, q_c.unsqueeze(-1)).squeeze(-1)
            raw_sc = 0.5 * raw_sc + 0.5 * sym_sc
        scores = raw_sc.masked_fill(~lm, -1e9).view(bsz, k_leaves * self.max_slot)

        staged_ids = self.get_staged_doc_ids()
        staged_scores = (q_arr @ self.doc_keys_np[staged_ids].T) if len(staged_ids) > 0 else None
        active_docs = float(lm.view(bsz, -1).sum(dim=1).float().mean().item()) + float(len(staged_ids))
        active_pct = min(100.0, 100.0 * active_docs / max(1, self.n_docs))

        k_out = min(top_k, max(scores.shape[1], len(staged_ids)))
        top_vals, top_pos = torch.topk(scores, k=min(scores.shape[1], max(k_out * 3, 64)), dim=1)
        cand_ids = torch.gather(ld, 1, top_pos).cpu().numpy()
        cand_vals = top_vals.cpu().numpy()

        out_ids = np.full((bsz, k_out), -1, dtype=np.int32)
        out_scores = np.full((bsz, k_out), -1e9, dtype=np.float32)
        for qi in range(bsz):
            best_map: dict[int, float] = {}
            for di, sc in zip(cand_ids[qi], cand_vals[qi]):
                di_int = int(di)
                if di_int < 0:
                    continue
                sc_f = float(sc)
                prev = best_map.get(di_int)
                if prev is None or sc_f > prev:
                    best_map[di_int] = sc_f
            if staged_scores is not None:
                for di, sc in zip(staged_ids, staged_scores[qi]):
                    di_int = int(di)
                    sc_f = float(sc)
                    prev = best_map.get(di_int)
                    if prev is None or sc_f > prev:
                        best_map[di_int] = sc_f
            if best_map:
                u_ids = np.fromiter(best_map.keys(), dtype=np.int32, count=len(best_map))
                u_vals = np.fromiter(best_map.values(), dtype=np.float32, count=len(best_map))
                take = min(k_out, len(u_ids))
                if take < len(u_ids):
                    p = np.argpartition(-u_vals, take - 1)[:take]
                    p = p[np.argsort(-u_vals[p])]
                else:
                    p = np.argsort(-u_vals)
                out_ids[qi, :take] = u_ids[p]
                out_scores[qi, :take] = u_vals[p]
        return out_ids, out_scores, active_pct

    @torch.no_grad()
    def search_packed_cold_dual(
        self,
        q_embs: np.ndarray,
        q_sparse_csr: sparse.csr_matrix,
        alpha_route: float = 0.25,
        alpha_score: float = 0.35,
        use_branch_rescue: bool = True,
        use_leaf_rescue: bool = True,
        beams: tuple[int, int] | None = None,
        top_k: int = 10,
        branch_center_alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if not self.has_sparse or self.depth != 2:
            return self.search_packed_cold(q_embs, beams=beams, top_k=top_k, device=torch.device("cpu"))

        q_arr = l2_normalize_np(q_embs)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        q_sp = q_sparse_csr.tocsr()
        bsz = q_arr.shape[0]
        if beams is None:
            kb = min(8, self.n_branches_actual)
            kl_cap = min(32, self.n_leaves_total)
        else:
            kb = min(int(beams[0]), self.n_branches_actual)
            kl_cap = min(int(beams[1]), self.n_leaves_total)

        n_b, n_p, dim = self.root_protos_np.shape
        rp_flat = self.root_protos_np.reshape(n_b * n_p, dim)
        rpm = self.root_proto_mask_np

        k_out = min(top_k, self.n_docs)
        out_ids = np.full((bsz, k_out), -1, dtype=np.int32)
        out_scores = np.full((bsz, k_out), -1e9, dtype=np.float32)
        vis_sum = 0.0

        for qi in range(bsz):
            qv = q_arr[qi]
            s_q, e_q = int(q_sp.indptr[qi]), int(q_sp.indptr[qi + 1])
            q_cols = q_sp.indices[s_q:e_q]
            q_vals = q_sp.data[s_q:e_q].astype(np.float32, copy=False)
            q_buf = self._fill_q_buf(q_cols, q_vals)
            try:
                p_sims = (rp_flat @ qv).reshape(n_b, n_p)
                p_sims = np.where(rpm, p_sims * 16.0, -1e4)
                mx = p_sims.max(axis=1)
                dn_root = (mx + np.log(np.exp(p_sims - mx[:, None]).sum(axis=1) + 1e-12)) / 16.0

                if use_branch_rescue and alpha_route > 0.0 and len(q_cols) > 0:
                    sp_root = self.score_sparse_branches_from_buf(q_buf)
                    root_comb = (1.0 - alpha_route) * zscore_np(dn_root) + alpha_route * zscore_np(sp_root)
                else:
                    root_comb = zscore_np(dn_root)

                if kb < n_b:
                    top_b = np.argpartition(-root_comb, kb - 1)[:kb]
                    top_b = top_b[np.argsort(-root_comb[top_b])]
                else:
                    top_b = np.argsort(-root_comb)

                cents_sel = self.branch_leaf_centroids_np[top_b]
                valid_sel = self.branch_leaf_valid_np[top_b]
                glob_sel = self.branch_leaf_global_np[top_b]
                dn_leaf = np.einsum("kld,d->kl", cents_sel, qv)

                valid_flat = valid_sel.reshape(-1)
                n_valid = int(valid_flat.sum())
                kl = min(kl_cap, n_valid)
                dn_leaf_v = dn_leaf.reshape(-1)[valid_flat]
                if use_leaf_rescue and alpha_route > 0.0 and len(q_cols) > 0 and self.leaf_sparse_protos_csr is not None:
                    sp_leaf = self.score_sparse_branch_leaves_from_buf(top_b, q_buf)
                    sp_leaf_v = sp_leaf.reshape(-1)[valid_flat]
                    leaf_z = (1.0 - alpha_route) * zscore_np(dn_leaf_v) + alpha_route * zscore_np(sp_leaf_v)
                else:
                    leaf_z = zscore_np(dn_leaf_v)

                b_bonus = np.repeat(root_comb[top_b], self.max_leaves_per_branch)[valid_flat]
                comb_leaf = 0.25 * b_bonus + leaf_z
                glob_v = glob_sel.reshape(-1)[valid_flat]
                if kl < n_valid:
                    pick_l = np.argpartition(-comb_leaf, kl - 1)[:kl]
                    sel_g_ids = glob_v[pick_l]
                else:
                    sel_g_ids = glob_v

                lk = self.leaf_keys_np[sel_g_ids]
                ld = self.leaf_doc_ids_np[sel_g_ids]
                lm = self.leaf_slot_mask_np[sel_g_ids]
                dn_sc = np.einsum("lsd,d->ls", lk, qv)
                eff_alpha = self.cold_branch_center_alpha if branch_center_alpha is None else float(branch_center_alpha)
                if eff_alpha > 0.0 and self.branch_summary_np is not None and self.leaf_branch_ids is not None:
                    b_mu = self.branch_summary_np[self.leaf_branch_ids[sel_g_ids]]
                    lk_c = lk - eff_alpha * b_mu[:, None, :]
                    lk_c = lk_c / np.maximum(np.linalg.norm(lk_c, axis=-1, keepdims=True), 1e-12)
                    q_c = qv[None, :] - eff_alpha * b_mu
                    q_c = q_c / np.maximum(np.linalg.norm(q_c, axis=-1, keepdims=True), 1e-12)
                    sym_sc = np.einsum("lsd,ld->ls", lk_c, q_c)
                    dn_sc = 0.5 * dn_sc + 0.5 * sym_sc
                vis_sum += float(lm.sum())

                lm_flat = lm.reshape(-1)
                cand_docs = ld.reshape(-1)[lm_flat]
                dn_v = dn_sc.reshape(-1)[lm_flat]
                if alpha_score > 0.0 and len(q_cols) > 0:
                    sp_sc = self.score_sparse_leaves_from_buf(sel_g_ids, q_buf)
                    sp_v = sp_sc.reshape(-1)[lm_flat]
                    fused = (1.0 - alpha_score) * zscore_np(dn_v) + alpha_score * zscore_np(sp_v)
                else:
                    fused = dn_v

                staged_ids = self.get_staged_doc_ids()
                if len(staged_ids) > 0:
                    st_dn = (q_arr[qi] @ self.doc_keys_np[staged_ids].T).astype(np.float32, copy=False)
                    if alpha_score > 0.0 and len(q_cols) > 0:
                        st_sp = self.score_sparse_doc_ids_from_buf(staged_ids.tolist(), q_buf)
                        all_dn = np.concatenate([dn_v, st_dn], axis=0)
                        all_sp = np.concatenate([sp_v, st_sp], axis=0)
                        all_fused = (1.0 - alpha_score) * zscore_np(all_dn) + alpha_score * zscore_np(all_sp)
                        cand_docs = np.concatenate([cand_docs, staged_ids], axis=0)
                        fused = all_fused
                    else:
                        cand_docs = np.concatenate([cand_docs, staged_ids], axis=0)
                        fused = np.concatenate([fused, st_dn], axis=0)
                    vis_sum += float(len(staged_ids))

                best_map: dict[int, float] = {}
                for di, fv in zip(cand_docs, fused):
                    di_int = int(di)
                    if di_int < 0:
                        continue
                    fv_f = float(fv)
                    prev = best_map.get(di_int)
                    if prev is None or fv_f > prev:
                        best_map[di_int] = fv_f

                if best_map:
                    u_ids = np.fromiter(best_map.keys(), dtype=np.int32, count=len(best_map))
                    u_vals = np.fromiter(best_map.values(), dtype=np.float32, count=len(best_map))
                    take = min(k_out, len(u_ids))
                    if take < len(u_ids):
                        p = np.argpartition(-u_vals, take - 1)[:take]
                        p = p[np.argsort(-u_vals[p])]
                    else:
                        p = np.argsort(-u_vals)
                    out_ids[qi, :take] = u_ids[p]
                    out_scores[qi, :take] = u_vals[p]
            finally:
                self._clear_q_buf(q_cols)

        active_pct = min(100.0, 100.0 * (vis_sum / max(1, bsz)) / max(1, self.n_docs))
        return out_ids, out_scores, active_pct

    def _insert_doc_into_existing_branch(self, new_id: int, vec: np.ndarray) -> tuple[int, int, int]:
        p_sims = np.einsum("d,npd->np", vec, self.root_protos_np)
        p_sims = np.where(self.root_proto_mask_np, p_sims * 16.0, -1e4)
        m = p_sims.max(axis=1)
        b_scores = (m + np.log(np.exp(p_sims - m[:, None]).sum(axis=1) + 1e-12)) / 16.0
        b_idx = int(np.argmax(b_scores))

        valid_mask = self.branch_leaf_valid_np[b_idx]
        l_cents = self.branch_leaf_centroids_np[b_idx, valid_mask]
        local_li = int(np.argmax(l_cents @ vec))
        global_li = int(self.branch_leaf_global_np[b_idx, local_li])

        cur_docs = np.append(self.leaf_doc_lists[global_li], np.int32(new_id))
        if len(cur_docs) <= self.max_slot:
            self.leaf_doc_lists[global_li] = cur_docs
            self.doc_to_leaves[new_id] = [(b_idx, local_li, global_li)]
            self._update_single_leaf(global_li, b_idx, local_li)
            self.total_leaf_entries += 1
            return b_idx, local_li, global_li

        lk = self.doc_keys_np[cur_docs]
        sub_lbl, _ = fast_spherical_kmeans(lk, n_clusters=2, n_iters=6, seed=self.seed + new_id)
        grp0 = cur_docs[sub_lbl == 0]
        grp1 = cur_docs[sub_lbl == 1]
        if len(grp0) == 0 or len(grp1) == 0:
            mid = len(cur_docs) // 2
            grp0, grp1 = cur_docs[:mid], cur_docs[mid:]
        self.leaf_doc_lists[global_li] = grp0.astype(np.int32)
        new_global_li = self.n_leaves_total
        self.leaf_doc_lists.append(grp1.astype(np.int32))
        self._ensure_leaf_capacity(new_global_li + 1)
        self._leaf_branch_ids_buf[new_global_li] = np.int32(b_idx)
        self.n_leaves_total += 1
        self.total_leaf_entries += 1
        self._sync_leaf_views()

        new_local_li = int(self.branch_leaf_valid_np[b_idx].sum())
        if new_local_li >= self.max_leaves_per_branch:
            self._grow_branch_leaf_capacity(new_local_li + 1)
        self.branch_leaf_valid_np[b_idx, new_local_li] = True
        self.branch_leaf_global_np[b_idx, new_local_li] = new_global_li
        self._update_single_leaf(global_li, b_idx, local_li)
        self._update_single_leaf(new_global_li, b_idx, new_local_li)

        for di in grp1:
            di_int = int(di)
            entries = [e for e in self.doc_to_leaves.get(di_int, []) if e[2] != global_li]
            entries.append((b_idx, new_local_li, new_global_li))
            self.doc_to_leaves[di_int] = entries
        if new_id in grp0:
            self.doc_to_leaves[new_id] = [(b_idx, local_li, global_li)]
            ret = (b_idx, local_li, global_li)
        else:
            ret = (b_idx, new_local_li, new_global_li)

        self.level_protos_np = [self.branch_leaf_centroids_np[:, :, None, :]]
        self.level_proto_mask_np = [self.branch_leaf_valid_np[:, :, None]]
        self.level_child_ids_np = [self.branch_leaf_global_np]
        self.level_child_mask_np = [self.branch_leaf_valid_np]
        return ret

    def get_staged_doc_ids(self) -> np.ndarray:
        if not self._novel_doc_ids:
            return np.empty(0, dtype=np.int32)
        staged = [int(di) for di in self._novel_doc_ids if not self.doc_to_leaves.get(int(di))]
        if not staged:
            return np.empty(0, dtype=np.int32)
        return np.asarray(staged, dtype=np.int32)

    def _detach_docs_from_existing_leaves(self, doc_ids_set: set[int]):
        touched_leaves: set[tuple[int, int, int]] = set()
        for di in doc_ids_set:
            for b_idx, loc_l, g_id in self.doc_to_leaves.get(di, []):
                touched_leaves.add((b_idx, loc_l, g_id))
            self.doc_to_leaves[di] = []
        for b_idx, loc_l, g_id in touched_leaves:
            old_arr = self.leaf_doc_lists[g_id]
            kept = np.asarray([x for x in old_arr if int(x) not in doc_ids_set], dtype=np.int32)
            removed_cnt = len(old_arr) - len(kept)
            if removed_cnt <= 0:
                continue
            self.leaf_doc_lists[g_id] = kept
            self.total_leaf_entries -= removed_cnt
            if len(kept) > 0:
                self._update_single_leaf(g_id, b_idx, loc_l)
            else:
                self._leaf_keys_buf[g_id] = 0.0
                self._leaf_doc_ids_buf[g_id] = -1
                self._leaf_slot_mask_buf[g_id] = False
                self._leaf_centroids_buf[g_id] = 0.0
                self.branch_leaf_centroids_np[b_idx, loc_l] = 0.0
                self.branch_leaf_valid_np[b_idx, loc_l] = False

    def spawn_new_branches_from_docs(self, new_doc_ids: np.ndarray, k_new: int = 1) -> int:
        if len(new_doc_ids) == 0:
            return 0
        sub_keys = self.doc_keys_np[new_doc_ids]
        k_eff = min(max(1, k_new), max(1, len(new_doc_ids) // max(4, self.max_leaf_docs // 2)))
        if k_eff == 1:
            buckets = [new_doc_ids.astype(np.int32)]
        else:
            if self.balanced:
                lbls, _ = balanced_spherical_kmeans(
                    sub_keys,
                    n_clusters=k_eff,
                    n_iters=12,
                    bias_margin_scale=self.bias_margin_scale,
                    seed=self.seed + self._novel_spawn_events * 97,
                )
            else:
                lbls, _ = fast_spherical_kmeans(
                    sub_keys, n_clusters=k_eff, n_iters=12, seed=self.seed + self._novel_spawn_events * 97
                )
            buckets = [new_doc_ids[lbls == c].astype(np.int32) for c in range(k_eff) if np.any(lbls == c)]

        old_nb = self.n_branches_actual
        add_nb = len(buckets)
        new_nb = old_nb + add_nb
        dim = self.dim
        n_p = self.n_prototypes

        new_rp = np.zeros((new_nb, n_p, dim), dtype=np.float32)
        new_rpm = np.zeros((new_nb, n_p), dtype=bool)
        new_bs = np.zeros((new_nb, dim), dtype=np.float32)
        new_rp[:old_nb] = self.root_protos_np
        new_rpm[:old_nb] = self.root_proto_mask_np
        new_bs[:old_nb] = self.branch_summary_np

        added_branch_globals: list[list[int]] = []
        added_leaf_docs: list[np.ndarray] = []
        added_leaf_bids: list[int] = []

        for off, b_arr in enumerate(buckets):
            b_idx = old_nb + off
            b_keys = self.doc_keys_np[b_arr]
            bp = fit_prototypes(b_keys, n_p, seed=self.seed + b_idx * 13 + 7)
            new_rp[b_idx, : len(bp)] = bp
            new_rpm[b_idx, : len(bp)] = True
            new_bs[b_idx] = l2_normalize_np(bp.mean(axis=0, keepdims=True))[0]

            if self.balanced:
                chunks = balanced_bounded_leaves(
                    b_arr,
                    b_keys,
                    max_leaf_docs=self.max_slot,
                    target_fill=self.target_fill,
                    min_fill=self.min_fill,
                    bias_margin_scale=self.bias_margin_scale,
                    seed=self.seed + 2000 + b_idx,
                )
            else:
                chunks = split_to_bounded_leaves(
                    b_arr, b_keys, max_leaf_docs=self.max_slot, seed=self.seed + 2000 + b_idx
                )

            if self.free_slot_leaf_fill and len(chunks) > 1:
                chunks = add_leaf_margin_overlap_in_branch(
                    chunks,
                    self.doc_keys_np,
                    max_leaf_docs=self.max_slot,
                    tau_leaf=self.free_slot_tau_leaf,
                    free_slot_only=True,
                )

            g_ids = []
            for local_li, l_docs in enumerate(chunks):
                g_id = self.n_leaves_total + len(added_leaf_docs)
                added_leaf_docs.append(l_docs.astype(np.int32, copy=False))
                added_leaf_bids.append(b_idx)
                g_ids.append(g_id)
                for di in l_docs:
                    self.doc_to_leaves.setdefault(int(di), []).append((b_idx, local_li, g_id))
            added_branch_globals.append(g_ids)

        n_add_leaves = len(added_leaf_docs)
        old_n_leaves = self.n_leaves_total
        self._ensure_leaf_capacity(old_n_leaves + n_add_leaves)
        for li_off, (d_arr, bid) in enumerate(zip(added_leaf_docs, added_leaf_bids)):
            g_id = old_n_leaves + li_off
            cnt = len(d_arr)
            lk = self.doc_keys_np[d_arr]
            self._leaf_keys_buf[g_id] = 0.0
            self._leaf_doc_ids_buf[g_id] = -1
            self._leaf_slot_mask_buf[g_id] = False
            self._leaf_keys_buf[g_id, :cnt] = lk
            self._leaf_doc_ids_buf[g_id, :cnt] = d_arr
            self._leaf_slot_mask_buf[g_id, :cnt] = True
            self._leaf_centroids_buf[g_id] = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]
            self._leaf_branch_ids_buf[g_id] = np.int32(bid)

        self.leaf_doc_lists.extend(added_leaf_docs)
        self.n_leaves_total += n_add_leaves
        self.total_leaf_entries += int(sum(len(a) for a in added_leaf_docs))
        self._sync_leaf_views()

        new_max_l = max(self.max_leaves_per_branch, max(len(g) for g in added_branch_globals))
        new_blc = np.zeros((new_nb, new_max_l, dim), dtype=np.float32)
        new_blv = np.zeros((new_nb, new_max_l), dtype=bool)
        new_blg = np.zeros((new_nb, new_max_l), dtype=np.int32)
        old_ml = self.max_leaves_per_branch
        new_blc[:old_nb, :old_ml] = self.branch_leaf_centroids_np
        new_blv[:old_nb, :old_ml] = self.branch_leaf_valid_np
        new_blg[:old_nb, :old_ml] = self.branch_leaf_global_np

        for off, g_ids in enumerate(added_branch_globals):
            b_idx = old_nb + off
            cnt = len(g_ids)
            new_blc[b_idx, :cnt] = self.leaf_centroids_flat_np[g_ids]
            new_blv[b_idx, :cnt] = True
            new_blg[b_idx, :cnt] = np.asarray(g_ids, dtype=np.int32)

        self.n_branches_actual = new_nb
        self.max_leaves_per_branch = new_max_l
        self.root_protos_np = new_rp
        self.root_proto_mask_np = new_rpm
        self.branch_summary_np = new_bs
        self.branch_leaf_centroids_np = new_blc
        self.branch_leaf_valid_np = new_blv
        self.branch_leaf_global_np = new_blg
        self.level_protos_np = [new_blc[:, :, None, :]]
        self.level_proto_mask_np = [new_blv[:, :, None]]
        self.level_child_ids_np = [new_blg]
        self.level_child_mask_np = [new_blv]
        self._novel_spawn_events += 1
        self.invalidate_device_cache()
        return add_nb

    def flush_novel_branches(self, force: bool = False) -> int:
        if not self._novel_doc_ids:
            return 0
        min_docs = self._effective_min_branch_docs()
        arr = np.asarray(self._novel_doc_ids, dtype=np.int32)
        if len(arr) < min_docs and not force:
            return 0
        sub = self.doc_keys_np[arr]
        k_try = max(1, int(round(len(arr) / max(float(min_docs), float(self.dynamic_target_branch_size)))))
        if k_try == 1:
            lbls = np.zeros(len(arr), dtype=np.int32)
            cents = l2_normalize_np(sub.mean(axis=0, keepdims=True))
        else:
            lbls, cents = fast_spherical_kmeans(
                sub, n_clusters=k_try, n_iters=12, seed=self.seed + self._novel_spawn_events * 71
            )
        to_promote: list[np.ndarray] = []
        keep_pool: list[int] = []
        for ci in range(k_try):
            mask = lbls == ci
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            coh = float((sub[mask] @ cents[ci]).mean())
            if force or (cnt >= min_docs and coh >= self.dynamic_min_coherence):
                to_promote.append(arr[mask])
            else:
                keep_pool.extend(arr[mask].tolist())

        spawned = 0
        if to_promote:
            promoted_all = {int(di) for grp in to_promote for di in grp}
            self._detach_docs_from_existing_leaves(promoted_all)
            for grp in to_promote:
                spawned += self.spawn_new_branches_from_docs(grp, k_new=1)
            self._novel_doc_ids = keep_pool
            if self.has_sparse:
                self._rebuild_all_sparse_structures()
        return spawned

    def add_document(
        self,
        doc_emb: np.ndarray,
        doc_sparse: sparse.csr_matrix | None = None,
    ) -> int:
        if self.depth != 2 or self.doc_keys_np is None or self.root_protos_np is None:
            raise RuntimeError("Online add_document requires a built depth=2 index")
        vec = l2_normalize_np(doc_emb.reshape(1, -1))[0]
        new_id = self.n_docs
        self._ensure_doc_capacity(new_id + 1)
        self._doc_keys_buf[new_id] = vec
        self.n_docs += 1
        self.doc_keys_np = self._doc_keys_buf[: self.n_docs]

        if self.has_sparse:
            if doc_sparse is None:
                add_sp = sparse.csr_matrix((1, self.sparse_vocab_dim), dtype=np.float32)
            else:
                add_sp = doc_sparse.tocsr().astype(np.float32, copy=False)
                if add_sp.shape[0] != 1:
                    raise ValueError("doc_sparse must have exactly 1 row")
            self.doc_sparse_csr = sparse.vstack([self.doc_sparse_csr, add_sp], format="csr")

        max_sim = float(self._max_root_proto_similarity(vec[None, :])[0])
        is_novel = bool(self.enable_dynamic_branches and max_sim < self.novel_sim_threshold)
        if not (is_novel and self.stage_novel_docs):
            self._insert_doc_into_existing_branch(new_id, vec)

        spawned = 0
        if is_novel:
            self._novel_doc_ids.append(new_id)
            if len(self._novel_doc_ids) >= self._effective_min_branch_docs():
                spawned = self.flush_novel_branches(force=False)

        if self.has_sparse and spawned == 0:
            self._rebuild_all_sparse_structures()

        self.invalidate_device_cache()
        return new_id

    def add_documents(
        self,
        doc_embs: np.ndarray,
        doc_sparse_csr: sparse.csr_matrix | None = None,
        flush_remaining: bool = False,
        batch_check_size: int = 256,
    ) -> dict:
        if self.depth != 2 or self.doc_keys_np is None or self.root_protos_np is None:
            raise RuntimeError("Online add_documents requires a built depth=2 index")
        embs = l2_normalize_np(doc_embs)
        n_stream = len(embs)
        if n_stream == 0:
            return {"n_added": 0, "branches_spawned": 0}
        start_id = self.n_docs
        self._ensure_doc_capacity(start_id + n_stream)
        self._doc_keys_buf[start_id : start_id + n_stream] = embs
        self.n_docs += n_stream
        self.doc_keys_np = self._doc_keys_buf[: self.n_docs]

        if self.has_sparse:
            if doc_sparse_csr is None:
                add_sp = sparse.csr_matrix((n_stream, self.sparse_vocab_dim), dtype=np.float32)
            else:
                add_sp = doc_sparse_csr.tocsr().astype(np.float32, copy=False)
                if add_sp.shape[0] != n_stream:
                    raise ValueError("doc_sparse_csr row count must match doc_embs")
            self.doc_sparse_csr = sparse.vstack([self.doc_sparse_csr, add_sp], format="csr")

        branches_before = self.n_branches_actual
        n_flagged = 0
        n_routed_old = 0
        min_docs = self._effective_min_branch_docs()

        for start in range(0, n_stream, batch_check_size):
            end = min(n_stream, start + batch_check_size)
            chunk = embs[start:end]
            max_sims = self._max_root_proto_similarity(chunk)
            for loc_i in range(end - start):
                new_id = start_id + start + loc_i
                vec = chunk[loc_i]
                is_novel = bool(self.enable_dynamic_branches and float(max_sims[loc_i]) < self.novel_sim_threshold)
                if is_novel:
                    if not self.stage_novel_docs:
                        self._insert_doc_into_existing_branch(new_id, vec)
                    self._novel_doc_ids.append(new_id)
                    n_flagged += 1
                else:
                    self._insert_doc_into_existing_branch(new_id, vec)
                    n_routed_old += 1
            if self.enable_dynamic_branches and len(self._novel_doc_ids) >= min_docs:
                self.flush_novel_branches(force=False)

        if flush_remaining and self.enable_dynamic_branches and self._novel_doc_ids:
            self.flush_novel_branches(force=True)

        if self.has_sparse:
            self._rebuild_all_sparse_structures()

        self.invalidate_device_cache()
        return {
            "n_added": n_stream,
            "n_routed_existing": n_routed_old,
            "n_flagged_novel": n_flagged,
            "branches_before": branches_before,
            "branches_after": self.n_branches_actual,
            "branches_spawned": self.n_branches_actual - branches_before,
        }

    def _grow_branch_leaf_capacity(self, min_needed: int = 0):
        nb = self.n_branches_actual
        old_l = self.max_leaves_per_branch
        new_l = max(old_l * 2, old_l + 4, min_needed)
        new_c = np.zeros((nb, new_l, self.dim), dtype=np.float32)
        new_v = np.zeros((nb, new_l), dtype=bool)
        new_g = np.zeros((nb, new_l), dtype=np.int32)
        new_c[:, :old_l] = self.branch_leaf_centroids_np
        new_v[:, :old_l] = self.branch_leaf_valid_np
        new_g[:, :old_l] = self.branch_leaf_global_np
        self.branch_leaf_centroids_np = new_c
        self.branch_leaf_valid_np = new_v
        self.branch_leaf_global_np = new_g
        self.max_leaves_per_branch = new_l

    def _update_single_leaf(self, global_li: int, b_idx: int, local_li: int):
        d_arr = self.leaf_doc_lists[global_li]
        cnt = len(d_arr)
        lk = self.doc_keys_np[d_arr]
        self._leaf_keys_buf[global_li] = 0.0
        self._leaf_doc_ids_buf[global_li] = -1
        self._leaf_slot_mask_buf[global_li] = False
        self._leaf_keys_buf[global_li, :cnt] = lk
        self._leaf_doc_ids_buf[global_li, :cnt] = d_arr
        self._leaf_slot_mask_buf[global_li, :cnt] = True
        cent = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]
        self._leaf_centroids_buf[global_li] = cent
        self.branch_leaf_centroids_np[b_idx, local_li] = cent

    def structural_stats(self) -> dict[str, float]:
        leaf_sizes = np.asarray([len(a) for a in self.leaf_doc_lists], dtype=np.float32) if self.leaf_doc_lists else np.zeros(1)
        fill_pct = 100.0 * float(self.total_leaf_entries) / max(1.0, float(self.n_leaves_total * self.max_slot))
        ov = float(self.total_leaf_entries) / max(1.0, float(self.n_docs))
        dense_mb = (
            (self.leaf_keys_np.nbytes if self.leaf_keys_np is not None else 0)
            + (self.leaf_doc_ids_np.nbytes if self.leaf_doc_ids_np is not None else 0)
            + (self.leaf_slot_mask_np.nbytes if self.leaf_slot_mask_np is not None else 0)
            + (self.root_protos_np.nbytes if self.root_protos_np is not None else 0)
            + (self.branch_leaf_centroids_np.nbytes if self.branch_leaf_centroids_np is not None else 0)
        ) / (1024.0 * 1024.0)
        sparse_mb = 0.0
        if self.has_sparse and self.doc_sparse_csr is not None:
            sparse_mb = (
                self.doc_sparse_csr.data.nbytes
                + self.doc_sparse_csr.indices.nbytes
                + self.doc_sparse_csr.indptr.nbytes
            ) / (1024.0 * 1024.0)
            if self.branch_sparse_protos_csr is not None:
                sparse_mb += (
                    self.branch_sparse_protos_csr.data.nbytes
                    + self.branch_sparse_protos_csr.indices.nbytes
                    + self.branch_sparse_protos_csr.indptr.nbytes
                ) / (1024.0 * 1024.0)
            if self.leaf_sparse_protos_csr is not None:
                sparse_mb += (
                    self.leaf_sparse_protos_csr.data.nbytes
                    + self.leaf_sparse_protos_csr.indices.nbytes
                    + self.leaf_sparse_protos_csr.indptr.nbytes
                ) / (1024.0 * 1024.0)
        return {
            "n_docs": float(self.n_docs),
            "n_branches_actual": float(self.n_branches_actual),
            "n_leaves_total": float(self.n_leaves_total),
            "max_slot": float(self.max_slot),
            "mean_leaf_size": float(leaf_sizes.mean()),
            "fill_ratio_pct": float(fill_pct),
            "overlap_factor": float(ov),
            "dense_ram_mb": float(dense_mb),
            "sparse_ram_mb": float(sparse_mb),
            "total_ram_mb": float(dense_mb + sparse_mb),
            "root_partitioner_used": self.root_partitioner_used,
        }

    def state_dict(self) -> dict:
        sparse_payload = None
        if self.has_sparse and self.doc_sparse_csr is not None:
            sparse_payload = {
                "data": self.doc_sparse_csr.data,
                "indices": self.doc_sparse_csr.indices,
                "indptr": self.doc_sparse_csr.indptr,
                "shape": self.doc_sparse_csr.shape,
                "scalpel_mode": self.sparse_scalpel_mode,
                "local_idf_gamma": self.sparse_local_idf_gamma,
                "branch_proto_mode": self.sparse_branch_proto_mode,
                "branch_topk": self.sparse_branch_topk,
                "leaf_topk": self.sparse_leaf_topk,
                "build_leaf_protos": self.sparse_build_leaf_protos,
            }
        return {
            "meta": {
                "depth": self.depth,
                "n_branches": self.n_branches,
                "max_leaf_docs": self.max_leaf_docs,
                "balanced": self.balanced,
                "partitioner": self.partitioner,
                "emeans_min_n": self.emeans_min_n,
                "emeans_nepochs": self.emeans_nepochs,
                "emeans_batch_law": self.emeans_batch_law,
                "emeans_u": self.emeans_u,
                "emeans_lower_factor": self.emeans_lower_factor,
                "emeans_upper_factor": self.emeans_upper_factor,
                "emeans_backend": self.emeans_backend,
                "emeans_cuda_graphs": self.emeans_cuda_graphs,
                "root_partitioner_used": self.root_partitioner_used,
                "target_fill": self.target_fill,
                "min_fill": self.min_fill,
                "bias_margin_scale": self.bias_margin_scale,
                "root_overlap_mode": self.root_overlap_mode,
                "target_root_overlap": self.target_root_overlap,
                "root_overlap_ratio": self.root_overlap_ratio,
                "free_slot_leaf_fill": self.free_slot_leaf_fill,
                "free_slot_tau_leaf": self.free_slot_tau_leaf,
                "cold_branch_center_alpha": self.cold_branch_center_alpha,
                "n_prototypes": self.n_prototypes,
                "enable_dynamic_branches": self.enable_dynamic_branches,
                "stage_novel_docs": self.stage_novel_docs,
                "emeans_strict_min_n": self.emeans_strict_min_n,
                "dynamic_novel_quantile": self.dynamic_novel_quantile,
                "dynamic_min_branch_docs": self.dynamic_min_branch_docs,
                "dynamic_target_branch_size": self.dynamic_target_branch_size,
                "seed": self.seed,
                "n_docs": self.n_docs,
                "dim": self.dim,
                "n_branches_actual": self.n_branches_actual,
                "n_leaves_total": self.n_leaves_total,
                "total_leaf_entries": self.total_leaf_entries,
                "max_slot": self.max_slot,
                "max_leaves_per_branch": self.max_leaves_per_branch,
                "novel_sim_threshold": self.novel_sim_threshold,
                "dynamic_min_coherence": self.dynamic_min_coherence,
            },
            "doc_keys_np": self.doc_keys_np.copy() if self.doc_keys_np is not None else None,
            "doc_to_leaves": self.doc_to_leaves,
            "leaf_doc_lists": self.leaf_doc_lists,
            "leaf_branch_ids": self.leaf_branch_ids.copy() if self.leaf_branch_ids is not None else None,
            "root_protos_np": self.root_protos_np,
            "root_proto_mask_np": self.root_proto_mask_np,
            "branch_summary_np": self.branch_summary_np,
            "branch_leaf_centroids_np": self.branch_leaf_centroids_np,
            "branch_leaf_valid_np": self.branch_leaf_valid_np,
            "branch_leaf_global_np": self.branch_leaf_global_np,
            "level_protos_np": self.level_protos_np,
            "level_proto_mask_np": self.level_proto_mask_np,
            "level_child_ids_np": self.level_child_ids_np,
            "level_child_mask_np": self.level_child_mask_np,
            "leaf_keys_np": self.leaf_keys_np.copy() if self.leaf_keys_np is not None else None,
            "leaf_doc_ids_np": self.leaf_doc_ids_np.copy() if self.leaf_doc_ids_np is not None else None,
            "leaf_slot_mask_np": self.leaf_slot_mask_np.copy() if self.leaf_slot_mask_np is not None else None,
            "leaf_centroids_flat_np": (
                self.leaf_centroids_flat_np.copy() if self.leaf_centroids_flat_np is not None else None
            ),
            "novel_doc_ids": list(self._novel_doc_ids),
            "sparse": sparse_payload,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "PackedHTMemIndex":
        meta = state["meta"]
        obj = cls(
            depth=meta["depth"],
            n_branches=meta["n_branches"],
            max_leaf_docs=meta["max_leaf_docs"],
            balanced=meta.get("balanced", True),
            partitioner=meta.get("partitioner", "auto"),
            emeans_min_n=meta.get("emeans_min_n", 4096),
            emeans_strict_min_n=meta.get("emeans_strict_min_n", 100000),
            emeans_nepochs=meta.get("emeans_nepochs", 5.0),
            emeans_batch_law=meta.get("emeans_batch_law", "throughput"),
            emeans_u=meta.get("emeans_u", 0.005),
            emeans_lower_factor=meta.get("emeans_lower_factor", 0.70),
            emeans_upper_factor=meta.get("emeans_upper_factor", 1.35),
            emeans_backend=meta.get("emeans_backend", "auto"),
            emeans_cuda_graphs=meta.get("emeans_cuda_graphs", False),
            target_fill=meta.get("target_fill", 0.80),
            min_fill=meta.get("min_fill", 0.30),
            bias_margin_scale=meta.get("bias_margin_scale", 0.45),
            root_overlap_mode=meta.get("root_overlap_mode", "margin"),
            target_root_overlap=meta.get("target_root_overlap", 1.20),
            root_overlap_ratio=meta.get("root_overlap_ratio", 0.93),
            free_slot_leaf_fill=meta.get("free_slot_leaf_fill", True),
            free_slot_tau_leaf=meta.get("free_slot_tau_leaf", None),
            cold_branch_center_alpha=meta.get("cold_branch_center_alpha", 0.0),
            n_prototypes=meta["n_prototypes"],
            enable_dynamic_branches=meta.get("enable_dynamic_branches", True),
            stage_novel_docs=meta.get("stage_novel_docs", True),
            dynamic_novel_quantile=meta.get("dynamic_novel_quantile", 0.20),
            dynamic_min_branch_docs=meta.get("dynamic_min_branch_docs", 0),
            dynamic_target_branch_size=meta.get("dynamic_target_branch_size", 1100),
            seed=meta["seed"],
        )
        obj.root_partitioner_used = str(meta.get("root_partitioner_used", ""))
        obj.n_docs = meta["n_docs"]
        obj.dim = meta["dim"]
        obj.n_branches_actual = meta["n_branches_actual"]
        obj.n_leaves_total = meta["n_leaves_total"]
        obj.total_leaf_entries = meta["total_leaf_entries"]
        obj.max_slot = meta["max_slot"]
        obj.max_leaves_per_branch = meta["max_leaves_per_branch"]
        obj.novel_sim_threshold = meta.get("novel_sim_threshold", -1.0)
        obj.dynamic_min_coherence = meta.get("dynamic_min_coherence", 0.0)
        obj._novel_doc_ids = list(state.get("novel_doc_ids", []))

        if state["doc_keys_np"] is not None:
            obj._set_doc_keys(state["doc_keys_np"])
        obj.doc_to_leaves = state["doc_to_leaves"]
        obj.leaf_doc_lists = state["leaf_doc_lists"]
        obj._leaf_branch_ids_buf = state["leaf_branch_ids"]
        obj._leaf_keys_buf = state["leaf_keys_np"]
        obj._leaf_doc_ids_buf = state["leaf_doc_ids_np"]
        obj._leaf_slot_mask_buf = state["leaf_slot_mask_np"]
        obj._leaf_centroids_buf = state["leaf_centroids_flat_np"]
        if obj._leaf_keys_buf is not None:
            obj._sync_leaf_views()

        for attr in [
            "root_protos_np",
            "root_proto_mask_np",
            "branch_summary_np",
            "branch_leaf_centroids_np",
            "branch_leaf_valid_np",
            "branch_leaf_global_np",
            "level_protos_np",
            "level_proto_mask_np",
            "level_child_ids_np",
            "level_child_mask_np",
        ]:
            setattr(obj, attr, state[attr])

        sp = state.get("sparse")
        if sp is not None:
            csr = sparse.csr_matrix((sp["data"], sp["indices"], sp["indptr"]), shape=tuple(sp["shape"]), dtype=np.float32)
            obj.attach_sparse_keys(
                csr,
                scalpel_mode=sp.get("scalpel_mode", "none"),
                local_idf_gamma=float(sp.get("local_idf_gamma", 0.0)),
                branch_proto_mode=sp.get("branch_proto_mode", "mean"),
                branch_topk=int(sp.get("branch_topk", 512)),
                leaf_topk=int(sp.get("leaf_topk", 192)),
                build_leaf_protos=bool(sp.get("build_leaf_protos", False)),
            )
        return obj
