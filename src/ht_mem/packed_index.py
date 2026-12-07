import math
import numpy as np
import torch
import torch.nn.functional as F
from .math_ops import (
    DynamicBM25Index,
    assign_with_overlap,
    compute_leaf_delta_memory,
    compute_leaf_relax_matrix,
    fast_spherical_kmeans,
    fit_prototypes,
    l2_normalize_np,
    split_to_bounded_leaves,
)


class PackedHTMemIndex:
    def __init__(
        self,
        depth: int = 2,
        n_branches: int = 24,
        max_leaf_docs: int = 48,
        root_overlap_ratio: float = 0.93,
        n_prototypes: int = 6,
        exact_reg: float = 1e-3,
        use_lexical: bool = True,
        seed: int = 42,
    ):
        self.depth = max(2, int(depth))
        self.n_branches = n_branches
        self.max_leaf_docs = max_leaf_docs
        self.root_overlap_ratio = root_overlap_ratio
        self.n_prototypes = n_prototypes
        self.exact_reg = exact_reg
        self.use_lexical = use_lexical
        self.seed = seed

        self.n_docs = 0
        self.dim = 0
        self.n_branches_actual = 0
        self.n_leaves_total = 0
        self.total_leaf_entries = 0
        self.max_slot = 0
        self.max_leaves_per_branch = 0

        self.doc_keys_np: np.ndarray | None = None
        self.bm25 = DynamicBM25Index()
        self.doc_to_leaves: dict[int, list[tuple[int, int, int]]] = {}
        self.leaf_doc_lists: list[np.ndarray] = []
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

        self.leaf_keys_np: np.ndarray | None = None
        self.leaf_doc_ids_np: np.ndarray | None = None
        self.leaf_slot_mask_np: np.ndarray | None = None
        self.leaf_relax_np: np.ndarray | None = None
        self.leaf_exact_m_np: np.ndarray | None = None
        self.leaf_centroids_flat_np: np.ndarray | None = None

        self._device_cache: dict[str, dict[str, torch.Tensor | list[torch.Tensor]]] = {}

    def invalidate_device_cache(self):
        self._device_cache.clear()

    def build(
        self,
        doc_embs: np.ndarray,
        doc_texts: list[str] | None = None,
        compute_exact: bool = False,
        compute_relax: bool = False,
    ) -> "PackedHTMemIndex":
        self.invalidate_device_cache()
        keys = l2_normalize_np(doc_embs)
        self.n_docs, self.dim = keys.shape
        self.doc_keys_np = keys

        if self.use_lexical and doc_texts is not None:
            self.bm25.build(doc_texts)
        else:
            self.bm25 = DynamicBM25Index()

        if self.depth == 2:
            self._build_depth2(keys, compute_exact=compute_exact, compute_relax=compute_relax)
        else:
            self._build_recursive_depth(keys, compute_exact=compute_exact, compute_relax=compute_relax)
        return self

    def _pack_leaves(
        self,
        keys: np.ndarray,
        leaf_doc_lists: list[np.ndarray],
        leaf_branch_ids: list[int],
        compute_exact: bool,
        compute_relax: bool = False,
    ):
        n_leaves = len(leaf_doc_lists)
        max_slot = max(1, max(len(arr) for arr in leaf_doc_lists))
        self.n_leaves_total = n_leaves
        self.max_slot = max_slot
        self.leaf_doc_lists = [arr.astype(np.int32, copy=False) for arr in leaf_doc_lists]
        self.leaf_branch_ids = np.asarray(leaf_branch_ids, dtype=np.int32)
        self.total_leaf_entries = int(sum(len(arr) for arr in leaf_doc_lists))

        leaf_keys = np.zeros((n_leaves, max_slot, self.dim), dtype=np.float32)
        leaf_doc_ids = np.full((n_leaves, max_slot), -1, dtype=np.int32)
        leaf_slot_mask = np.zeros((n_leaves, max_slot), dtype=bool)
        leaf_relax = np.zeros((n_leaves, max_slot, max_slot), dtype=np.float32) if compute_relax else None
        leaf_exact = np.zeros((n_leaves, max_slot, self.dim), dtype=np.float32) if compute_exact else None
        leaf_cents = np.zeros((n_leaves, self.dim), dtype=np.float32)

        for li, d_arr in enumerate(self.leaf_doc_lists):
            cnt = len(d_arr)
            lk = keys[d_arr]
            leaf_keys[li, :cnt] = lk
            leaf_doc_ids[li, :cnt] = d_arr
            leaf_slot_mask[li, :cnt] = True
            leaf_cents[li] = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]
            if compute_relax and leaf_relax is not None and cnt > 1:
                leaf_relax[li, :cnt, :cnt] = compute_leaf_relax_matrix(lk, beta=12.0)

        if compute_exact and leaf_exact is not None:
            chunk = 512
            eye = torch.eye(max_slot, dtype=torch.float32).unsqueeze(0)
            for start in range(0, n_leaves, chunk):
                end = min(n_leaves, start + chunk)
                kt = torch.from_numpy(leaf_keys[start:end])
                gram = torch.bmm(kt, kt.transpose(1, 2)) + self.exact_reg * eye
                mt = torch.linalg.solve(gram, kt)
                mask = torch.from_numpy(leaf_slot_mask[start:end]).unsqueeze(-1)
                mt = mt.masked_fill(~mask, 0.0)
                leaf_exact[start:end] = mt.numpy()

        self.leaf_keys_np = leaf_keys
        self.leaf_doc_ids_np = leaf_doc_ids
        self.leaf_slot_mask_np = leaf_slot_mask
        self.leaf_relax_np = leaf_relax
        self.leaf_exact_m_np = leaf_exact
        self.leaf_centroids_flat_np = leaf_cents

    def _build_depth2(self, keys: np.ndarray, compute_exact: bool, compute_relax: bool = False):
        nb = min(
            self.n_branches,
            max(2, int(round(math.sqrt(self.n_docs / max(1, self.max_leaf_docs)) * 2.0))),
        )
        lbl0, c0 = fast_spherical_kmeans(keys, n_clusters=nb, n_iters=12, seed=self.seed)
        raw_buckets = assign_with_overlap(keys, c0, lbl0, overlap_ratio=self.root_overlap_ratio)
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

            chunks = split_to_bounded_leaves(b_arr, b_keys, max_leaf_docs=self.max_leaf_docs, seed=self.seed + 1000 + b_idx)
            g_ids = []
            for local_li, l_docs in enumerate(chunks):
                g_id = len(leaf_doc_lists)
                leaf_doc_lists.append(l_docs)
                leaf_branch_ids.append(b_idx)
                g_ids.append(g_id)
                for di in l_docs:
                    self.doc_to_leaves.setdefault(int(di), []).append((b_idx, local_li, g_id))
            branch_leaf_globals.append(g_ids)

        self._pack_leaves(keys, leaf_doc_lists, leaf_branch_ids, compute_exact=compute_exact, compute_relax=compute_relax)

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

    def _build_recursive_depth(self, keys: np.ndarray, compute_exact: bool, compute_relax: bool = False):
        est_leaves = max(2, int(math.ceil(self.n_docs / max(1, int(self.max_leaf_docs * 0.65)))))
        fanout = max(4, int(round(est_leaves ** (1.0 / float(self.depth)))))
        nb0 = min(self.n_docs, max(4, min(self.n_branches if self.n_branches > fanout else fanout, fanout)))

        lbl0, c0 = fast_spherical_kmeans(keys, n_clusters=nb0, n_iters=12, seed=self.seed)
        raw_buckets = assign_with_overlap(keys, c0, lbl0, overlap_ratio=self.root_overlap_ratio)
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
                    sub_chunks = split_to_bounded_leaves(
                        p_docs, p_keys, max_leaf_docs=self.max_leaf_docs, seed=self.seed + lvl * 10000 + p_idx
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
                        sub_lbl, _ = fast_spherical_kmeans(
                            p_keys, n_clusters=k_sub, n_iters=8, seed=self.seed + lvl * 10000 + p_idx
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

        self._pack_leaves(keys, curr_nodes, node_branch_origin, compute_exact=compute_exact, compute_relax=compute_relax)
        self.doc_to_leaves = {}
        for g_id, l_docs in enumerate(self.leaf_doc_lists):
            ob = int(self.leaf_branch_ids[g_id])
            for di in l_docs:
                self.doc_to_leaves.setdefault(int(di), []).append((ob, g_id, g_id))

    def apply_focal_span_keys(self, span_mean_embs: np.ndarray, beta: float = 0.25, compute_exact: bool = False):
        if self.doc_keys_np is None or self.leaf_keys_np is None:
            raise RuntimeError("Index must be built before applying focal span keys")
        blended = l2_normalize_np((1.0 - beta) * self.doc_keys_np + beta * l2_normalize_np(span_mean_embs))
        self.doc_keys_np = blended
        has_relax = self.leaf_relax_np is not None
        self._pack_leaves(blended, self.leaf_doc_lists, self.leaf_branch_ids.tolist(), compute_exact=compute_exact, compute_relax=has_relax)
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
            "leaf_keys": torch.from_numpy(self.leaf_keys_np).to(device),
            "leaf_doc_ids": torch.from_numpy(self.leaf_doc_ids_np.astype(np.int64)).to(device),
            "leaf_slot_mask": torch.from_numpy(self.leaf_slot_mask_np).to(device),
            "level_protos": [torch.from_numpy(x).to(device) for x in self.level_protos_np],
            "level_proto_mask": [torch.from_numpy(x).to(device) for x in self.level_proto_mask_np],
            "level_child_ids": [torch.from_numpy(x.astype(np.int64)).to(device) for x in self.level_child_ids_np],
            "level_child_mask": [torch.from_numpy(x).to(device) for x in self.level_child_mask_np],
        }
        if self.leaf_relax_np is not None:
            cache["leaf_relax"] = torch.from_numpy(self.leaf_relax_np).to(device)
        if self.leaf_exact_m_np is not None:
            cache["leaf_exact_m"] = torch.from_numpy(self.leaf_exact_m_np).to(device)
        self._device_cache[key] = cache
        return cache

    @torch.no_grad()
    def search_packed_cold(
        self,
        q_embs: np.ndarray,
        beams: tuple[int, ...] | None = None,
        top_k: int = 10,
        relax_alpha: float = 0.0,
        device: torch.device | None = None,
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
        k0 = min(beams[0], n_b)
        _, curr_ids = torch.topk(root_scores, k=k0, dim=1)

        lvl_protos_list = t["level_protos"]
        lvl_pmask_list = t["level_proto_mask"]
        lvl_cids_list = t["level_child_ids"]
        lvl_cmask_list = t["level_child_mask"]
        curr_valid = torch.ones_like(curr_ids, dtype=torch.bool)

        for li in range(len(lvl_protos_list)):
            lp = lvl_protos_list[li]
            lpm = lvl_pmask_list[li]
            lcids = lvl_cids_list[li]
            lcm = lvl_cmask_list[li]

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
            p_flat = sel_p.reshape(bsz * k_prev, max_c * p_cnt, dim)
            c_sims = torch.bmm(p_flat, q_exp).view(bsz, k_prev, max_c, p_cnt)
            if p_cnt > 1:
                c_sims = (c_sims * 16.0).masked_fill(~sel_pm.view(bsz, k_prev, max_c, p_cnt), -1e4)
                c_scores = torch.logsumexp(c_sims, dim=-1) / 16.0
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
        scores = torch.bmm(lk, q_lexp).squeeze(-1)
        if relax_alpha > 0.0 and "leaf_relax" in t:
            lr = t["leaf_relax"].index_select(0, flat_l)
            rel_s = torch.bmm(lr, scores.masked_fill(~lm, 0.0).unsqueeze(-1)).squeeze(-1)
            scores = (1.0 - relax_alpha) * scores + relax_alpha * rel_s
        scores = scores.masked_fill(~lm, -1e9).view(bsz, k_leaves * self.max_slot)

        active_docs = float(lm.view(bsz, -1).sum(dim=1).float().mean().item())
        active_pct = min(100.0, 100.0 * active_docs / max(1, self.n_docs))

        k_out = min(top_k, scores.shape[1])
        top_vals, top_pos = torch.topk(scores, k=min(scores.shape[1], max(k_out * 3, 64)), dim=1)
        cand_ids = torch.gather(ld, 1, top_pos).cpu().numpy()
        cand_vals = top_vals.cpu().numpy()

        out_ids = np.full((bsz, k_out), -1, dtype=np.int32)
        out_scores = np.full((bsz, k_out), -1e9, dtype=np.float32)
        for qi in range(bsz):
            seen: set[int] = set()
            pos_w = 0
            for di, sc in zip(cand_ids[qi], cand_vals[qi]):
                di_int = int(di)
                if di_int < 0 or di_int in seen:
                    continue
                seen.add(di_int)
                out_ids[qi, pos_w] = di_int
                out_scores[qi, pos_w] = float(sc)
                pos_w += 1
                if pos_w >= k_out:
                    break
        return out_ids, out_scores, active_pct

    @torch.no_grad()
    def exact_pointing_r1(
        self,
        probe_indices: np.ndarray,
        beams: tuple[int, ...] | None = None,
        device: torch.device | None = None,
    ) -> tuple[float, float]:
        if self.doc_keys_np is None or self.leaf_exact_m_np is None:
            raise RuntimeError("Index must be built with compute_exact=True for exact pointing")
        dev = device or torch.device("cpu")
        t = self.get_device_tensors(dev)
        probes = np.asarray(probe_indices, dtype=np.int64)
        q_t = torch.from_numpy(self.doc_keys_np[probes]).to(dev)
        bsz = len(probes)

        if beams is None:
            if self.depth == 2:
                beams = (min(8, self.n_branches_actual), min(32, self.n_leaves_total))
            else:
                beams = (min(8, self.n_branches_actual),) + (24,) * (self.depth - 2) + (min(48, self.n_leaves_total),)

        rp = t["root_protos"]
        rpm = t["root_proto_mask"]
        n_b, n_p, dim = rp.shape
        sims0 = torch.mm(q_t, rp.reshape(n_b * n_p, dim).T).view(bsz, n_b, n_p)
        sims0 = (sims0 * 16.0).masked_fill(~rpm.unsqueeze(0), -1e4)
        _, curr_ids = torch.topk(torch.logsumexp(sims0, dim=-1) / 16.0, k=min(beams[0], n_b), dim=1)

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
                c_scores = torch.logsumexp((c_sims * 16.0).masked_fill(~sel_pm.view(bsz, k_prev, max_c, p_cnt), -1e4), dim=-1) / 16.0
            else:
                c_scores = c_sims.squeeze(-1)
            c_scores = c_scores.masked_fill(~eff_cm, -1e9)
            k_next = min(beams[li + 1], k_prev * max_c)
            _, top_pos = torch.topk(c_scores.reshape(bsz, -1), k=k_next, dim=1)
            curr_ids = torch.gather(sel_cids.view(bsz, -1), 1, top_pos)
            curr_valid = torch.gather(eff_cm.reshape(bsz, -1), 1, top_pos)

        k_leaves = curr_ids.shape[1]
        flat_l = curr_ids.reshape(-1)
        lk = t["leaf_keys"].index_select(0, flat_l)
        lm = t["leaf_slot_mask"].index_select(0, flat_l) & curr_valid.reshape(-1, 1)
        q_lexp = q_t.unsqueeze(1).expand(bsz, k_leaves, dim).reshape(bsz * k_leaves, dim, 1)
        cos_scores = torch.bmm(lk, q_lexp).squeeze(-1).masked_fill(~lm, -1e9).view(bsz, k_leaves, self.max_slot)
        leaf_energy = cos_scores.max(dim=-1).values
        win_pos = torch.argmax(leaf_energy, dim=1)
        win_leaf = torch.gather(curr_ids, 1, win_pos.unsqueeze(1)).squeeze(1)

        win_m = t["leaf_exact_m"].index_select(0, win_leaf)
        win_mask = t["leaf_slot_mask"].index_select(0, win_leaf)
        win_docs = t["leaf_doc_ids"].index_select(0, win_leaf)
        delta_out = torch.bmm(win_m, q_t.unsqueeze(-1)).squeeze(-1).masked_fill(~win_mask, -1e9)
        slot_idx = torch.argmax(delta_out, dim=1)
        pred_ids = torch.gather(win_docs, 1, slot_idx.unsqueeze(1)).squeeze(1).cpu().numpy()

        id_acc = float(np.mean(pred_ids == probes))
        vec_cos = np.sum(self.doc_keys_np[pred_ids] * self.doc_keys_np[probes], axis=1)
        vec_acc = float(np.mean(vec_cos >= 0.9999))
        return id_acc, vec_acc

    def add_document(self, doc_emb: np.ndarray, doc_text: str | None = None) -> int:
        if self.depth != 2 or self.doc_keys_np is None or self.root_protos_np is None:
            raise RuntimeError("Online add_document requires a built depth=2 index")
        vec = l2_normalize_np(doc_emb.reshape(1, -1))[0]
        new_id = self.n_docs
        self.doc_keys_np = np.vstack([self.doc_keys_np, vec[None, :]])
        self.n_docs += 1
        if self.use_lexical and doc_text is not None:
            self.bm25.add_document(new_id, doc_text)

        p_sims = np.einsum("d,npd->np", vec, self.root_protos_np)
        p_sims = np.where(self.root_proto_mask_np, p_sims * 16.0, -1e4)
        m = p_sims.max(axis=1)
        b_scores = m + np.log(np.exp(p_sims - m[:, None]).sum(axis=1) + 1e-12) / 16.0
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
        else:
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
            self.leaf_branch_ids = np.append(self.leaf_branch_ids, np.int32(b_idx))
            self.n_leaves_total += 1
            self.total_leaf_entries += 1

            self._append_leaf_storage_slot()
            new_local_li = int(self.branch_leaf_valid_np[b_idx].sum())
            if new_local_li >= self.max_leaves_per_branch:
                self._grow_branch_leaf_capacity()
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

            self.level_protos_np = [self.branch_leaf_centroids_np[:, :, None, :]]
            self.level_proto_mask_np = [self.branch_leaf_valid_np[:, :, None]]
            self.level_child_ids_np = [self.branch_leaf_global_np]
            self.level_child_mask_np = [self.branch_leaf_valid_np]

        self.invalidate_device_cache()
        return new_id

    def _append_leaf_storage_slot(self):
        z_k = np.zeros((1, self.max_slot, self.dim), dtype=np.float32)
        z_d = np.full((1, self.max_slot), -1, dtype=np.int32)
        z_m = np.zeros((1, self.max_slot), dtype=bool)
        z_r = np.zeros((1, self.max_slot, self.max_slot), dtype=np.float32)
        z_c = np.zeros((1, self.dim), dtype=np.float32)
        self.leaf_keys_np = np.concatenate([self.leaf_keys_np, z_k], axis=0)
        self.leaf_doc_ids_np = np.concatenate([self.leaf_doc_ids_np, z_d], axis=0)
        self.leaf_slot_mask_np = np.concatenate([self.leaf_slot_mask_np, z_m], axis=0)
        if self.leaf_relax_np is not None:
            self.leaf_relax_np = np.concatenate([self.leaf_relax_np, z_r], axis=0)
        self.leaf_centroids_flat_np = np.concatenate([self.leaf_centroids_flat_np, z_c], axis=0)
        if self.leaf_exact_m_np is not None:
            self.leaf_exact_m_np = np.concatenate([self.leaf_exact_m_np, z_k.copy()], axis=0)

    def _grow_branch_leaf_capacity(self):
        nb = self.n_branches_actual
        old_l = self.max_leaves_per_branch
        new_l = old_l + 4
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
        self.leaf_keys_np[global_li] = 0.0
        self.leaf_doc_ids_np[global_li] = -1
        self.leaf_slot_mask_np[global_li] = False
        if self.leaf_relax_np is not None:
            self.leaf_relax_np[global_li] = 0.0
        self.leaf_keys_np[global_li, :cnt] = lk
        self.leaf_doc_ids_np[global_li, :cnt] = d_arr
        self.leaf_slot_mask_np[global_li, :cnt] = True
        cent = l2_normalize_np(lk.mean(axis=0, keepdims=True))[0]
        self.leaf_centroids_flat_np[global_li] = cent
        self.branch_leaf_centroids_np[b_idx, local_li] = cent
        if self.leaf_relax_np is not None and cnt > 1:
            self.leaf_relax_np[global_li, :cnt, :cnt] = compute_leaf_relax_matrix(lk, beta=12.0)
        if self.leaf_exact_m_np is not None:
            self.leaf_exact_m_np[global_li] = 0.0
            self.leaf_exact_m_np[global_li, :cnt] = compute_leaf_delta_memory(lk, reg=self.exact_reg)

    def state_dict(self) -> dict:
        return {
            "meta": {
                "depth": self.depth,
                "n_branches": self.n_branches,
                "max_leaf_docs": self.max_leaf_docs,
                "root_overlap_ratio": self.root_overlap_ratio,
                "n_prototypes": self.n_prototypes,
                "exact_reg": self.exact_reg,
                "use_lexical": self.use_lexical,
                "seed": self.seed,
                "n_docs": self.n_docs,
                "dim": self.dim,
                "n_branches_actual": self.n_branches_actual,
                "n_leaves_total": self.n_leaves_total,
                "total_leaf_entries": self.total_leaf_entries,
                "max_slot": self.max_slot,
                "max_leaves_per_branch": self.max_leaves_per_branch,
            },
            "doc_keys_np": self.doc_keys_np,
            "doc_to_leaves": self.doc_to_leaves,
            "leaf_doc_lists": self.leaf_doc_lists,
            "leaf_branch_ids": self.leaf_branch_ids,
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
            "leaf_keys_np": self.leaf_keys_np,
            "leaf_doc_ids_np": self.leaf_doc_ids_np,
            "leaf_slot_mask_np": self.leaf_slot_mask_np,
            "leaf_relax_np": self.leaf_relax_np,
            "leaf_exact_m_np": self.leaf_exact_m_np,
            "leaf_centroids_flat_np": self.leaf_centroids_flat_np,
            "bm25": {
                "doc_tf": self.bm25.doc_tf,
                "doc_len": self.bm25.doc_len,
                "df": dict(self.bm25.df),
                "n_docs": self.bm25.n_docs,
                "total_len": self.bm25.total_len,
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "PackedHTMemIndex":
        meta = state["meta"]
        obj = cls(
            depth=meta["depth"],
            n_branches=meta["n_branches"],
            max_leaf_docs=meta["max_leaf_docs"],
            root_overlap_ratio=meta["root_overlap_ratio"],
            n_prototypes=meta["n_prototypes"],
            exact_reg=meta["exact_reg"],
            use_lexical=meta["use_lexical"],
            seed=meta["seed"],
        )
        obj.n_docs = meta["n_docs"]
        obj.dim = meta["dim"]
        obj.n_branches_actual = meta["n_branches_actual"]
        obj.n_leaves_total = meta["n_leaves_total"]
        obj.total_leaf_entries = meta["total_leaf_entries"]
        obj.max_slot = meta["max_slot"]
        obj.max_leaves_per_branch = meta["max_leaves_per_branch"]
        for attr in [
            "doc_keys_np",
            "doc_to_leaves",
            "leaf_doc_lists",
            "leaf_branch_ids",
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
            "leaf_keys_np",
            "leaf_doc_ids_np",
            "leaf_slot_mask_np",
            "leaf_relax_np",
            "leaf_exact_m_np",
            "leaf_centroids_flat_np",
        ]:
            setattr(obj, attr, state[attr])
        b_st = state.get("bm25")
        if b_st is not None:
            obj.bm25.doc_tf = b_st["doc_tf"]
            obj.bm25.doc_len = b_st["doc_len"]
            obj.bm25.df.update(b_st["df"])
            obj.bm25.n_docs = b_st["n_docs"]
            obj.bm25.total_len = b_st["total_len"]
        return obj
