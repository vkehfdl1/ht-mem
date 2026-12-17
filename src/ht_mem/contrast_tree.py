from dataclasses import dataclass
from typing import Literal

import numpy as np

from .math_ops import l2_normalize_np
from .packed_index import PackedHTMemIndex

Policy = Literal["adaptive", "uniform", "all", "centroid", "shuffled"]


def _largest(values: np.ndarray, count: int) -> np.ndarray:
    if count >= len(values):
        return np.arange(len(values))
    if count == 0:
        return np.empty(0, dtype=np.int64)
    threshold = np.partition(values, len(values) - count)[-count]
    high = np.flatnonzero(values > threshold)
    ties = np.flatnonzero(values == threshold)
    return np.concatenate((high, ties[: count - len(high)]))


@dataclass(frozen=True, slots=True)
class ContrastRanking:
    ids: np.ndarray
    scores: np.ndarray
    candidates: np.ndarray
    branches: np.ndarray
    leaves: int
    postings: int
    axes_tested: int
    axes_used: int
    gain: float
    remaining_energy: float
    local_regret_bound: float


class ContrastTree:
    def __init__(self, index: PackedHTMemIndex, rank: int = 4):
        if (
            index.depth != 2
            or index.doc_keys_np is None
            or index.get_staged_doc_ids().size
        ):
            raise ValueError("Expected a fitted, static, depth-two index")
        if (
            index.root_protos_np is None
            or index.root_proto_mask_np is None
            or index.branch_leaf_global_np is None
            or index.branch_leaf_valid_np is None
            or index.leaf_doc_ids_np is None
        ):
            raise ValueError("Missing packed tree arrays")
        self.keys: np.ndarray = index.doc_keys_np
        self.roots: np.ndarray = index.root_protos_np
        self.valid: np.ndarray = index.root_proto_mask_np
        self.children: np.ndarray = index.branch_leaf_global_np
        self.child_mask: np.ndarray = index.branch_leaf_valid_np
        self.ids: np.ndarray = index.leaf_doc_ids_np
        leaves, slots = self.ids.shape
        if not 1 <= rank <= min(slots, self.keys.shape[1]):
            raise ValueError("Invalid residual rank")
        self.rank = rank
        self.summary = np.zeros((leaves, rank + 1, self.keys.shape[1]), np.float32)
        self.codes = np.zeros((leaves, rank, slots), np.float32)
        self.tail = np.zeros(leaves, np.float32)
        self.radius = np.zeros(leaves, np.float32)
        self.scales = np.zeros((leaves, rank), np.float32)
        for i, members in enumerate(index.leaf_doc_lists):
            block = self.keys[members].astype(np.float64)
            mean = block.mean(0)
            self.summary[i, 0] = mean
            residual = block - mean
            self.radius[i] = np.linalg.norm(residual, axis=1).max()
            u, s, vt = np.linalg.svd(residual, full_matrices=False)
            m = min(rank, int((s > 1e-10).sum()))
            self.summary[i, 1 : m + 1] = vt[:m]
            self.scales[i, :m] = s[:m]
            self.codes[i, :m, : len(block)] = (u[:, :m] * s[:m]).T
            error = residual - (u[:, :m] * s[:m]) @ vt[:m]
            self.tail[i] = np.linalg.norm(error, axis=1).max()

    def _route(self, q: np.ndarray, branches: int) -> tuple[np.ndarray, np.ndarray]:
        scores = (self.roots @ q) * 16.0
        scores[~self.valid] = -np.inf
        roots = _largest(np.logaddexp.reduce(scores, axis=1), branches)
        leaves = self.children[roots][self.child_mask[roots]]
        return roots, leaves

    def _allocate(self, gains: np.ndarray, policy: Policy, budget: int) -> np.ndarray:
        if policy == "adaptive":
            return _largest(gains.ravel(), budget)
        if policy == "uniform":
            return np.arange(0, gains.size, self.rank)
        if policy == "all":
            return np.arange(gains.size)
        if policy == "shuffled":
            return _largest(np.roll(gains, len(gains) // 2, axis=0).ravel(), budget)
        raise ValueError("Unknown allocation")

    def search(
        self,
        query: np.ndarray,
        *,
        k: int = 10,
        budget: int = 256,
        branches: int = 8,
        axes: int | None = None,
        policy: Policy = "adaptive",
        contrast: float = 0.0,
    ) -> ContrastRanking:
        if not 1 <= k <= budget or branches < 1 or not 0 <= contrast <= 1:
            raise ValueError("Invalid search limits")
        if axes is not None and (axes < 0 or policy not in ("adaptive", "shuffled")):
            raise ValueError("An axis budget requires adaptive or shuffled allocation")
        if query.shape != (self.keys.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Expected one finite query")
        q = l2_normalize_np(query)
        roots, leaves = self._route(q, branches)
        ids = self.ids[leaves]
        valid = ids >= 0
        approx = np.zeros(ids.shape, dtype=np.float32)
        used = tested = 0
        gain = remaining = 0.0
        if policy == "centroid":
            means = self.summary[leaves, 0] @ q
            bound = 2 * float(self.radius[leaves].max())
        else:
            projected = self.summary[leaves] @ q
            means, dots = projected[:, 0], projected[:, 1:]
            gains = np.square(self.scales[leaves] * dots)
            selected = self._allocate(
                gains, policy, len(leaves) if axes is None else axes
            )
            row, slot = np.divmod(selected, self.rank)
            values = dots[row, slot, None] * self.codes[leaves[row], slot]
            np.add.at(approx, row, values)
            used, tested = len(selected), gains.size
            gain = float(gains[row, slot].sum(dtype=np.float64))
            gains[row, slot] = 0
            remaining = float(gains.sum(dtype=np.float64))
            orthogonal = np.sqrt(np.maximum(0, 1 - np.square(dots).sum(1)))
            tail = self.tail[leaves] * orthogonal
            bound = 2 * float((np.sqrt(gains.sum(1)) + tail).max())
        proxy = means[:, None] + approx
        flat_ids = ids[valid]
        docs, inverse = np.unique(flat_ids, return_inverse=True)
        if len(docs) < k:
            raise ValueError("Fewer than k documents routed; increase branches")
        best = np.full(len(docs), -np.inf, dtype=np.float32)
        np.maximum.at(best, inverse, proxy[valid])
        selected_docs = _largest(best, budget)
        candidates = docs[selected_docs]
        scores = self.keys[candidates] @ q
        if contrast:
            shift = np.full(len(docs), -np.inf, dtype=np.float32)
            np.maximum.at(shift, inverse, approx[valid])
            scores += contrast * shift[selected_docs]
        order = np.lexsort((candidates, -scores))[:k]
        return ContrastRanking(
            candidates[order],
            scores[order],
            candidates,
            roots,
            len(leaves),
            len(flat_ids),
            tested,
            used,
            gain,
            remaining,
            bound,
        )
