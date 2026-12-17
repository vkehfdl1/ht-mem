from dataclasses import dataclass

import torch

from .neural_modules import MultiViewTreeHead
from .packed_index import PackedHTMemIndex
from .poly_screen import PolyScreen


@dataclass(frozen=True, slots=True)
class TreeRanking:
    ids: torch.Tensor
    scores: torch.Tensor
    documents: int
    branches_kept: int
    leaves_scored: int
    leaves_bounded: int


class _Caps:
    def __init__(self, keys: torch.Tensor, groups: list[torch.Tensor]):
        axes = []
        limits = []
        for ids in groups:
            rows = keys[ids]
            axis = rows.mean(0)
            if axis.norm() < 1e-12:
                axis = rows[0]
            axis = axis / axis.norm()
            axes.append(axis)
            limits.append((rows @ axis).min())
        self.axes = torch.stack(axes)
        self.cosine = torch.stack(limits).unsqueeze(1)

    def possible(
        self,
        y: torch.Tensor,
        beta: float,
        cutoff: torch.Tensor,
        selection: torch.Tensor | None = None,
    ) -> torch.Tensor:
        axes, limit = self.axes, self.cosine
        if selection is not None:
            axes, limit = axes[selection], limit[selection]
        eps = 64 * torch.finfo(y.dtype).eps * y.shape[1] + 1e-10
        limit = (limit - eps).clamp(-1, 1)
        dot = (axes @ y.T).clamp(-1, 1)
        radius = ((1 - limit.square()) * (1 - dot.square() + 2 * eps)).sqrt()
        mid = dot * limit
        upper = torch.where(dot >= limit, 1.0, mid + radius) + eps
        lower = torch.where(-dot >= limit, -1.0, mid - radius) - eps
        threshold = cutoff - eps * (1 + beta)
        a = (lower - threshold) * (beta * lower).exp()
        b = (upper - threshold) * (beta * upper).exp()
        return torch.maximum(a, b).sum(1) >= 0


class PolyTreeScreen(PolyScreen):
    def __init__(
        self, head: MultiViewTreeHead, keys: torch.Tensor, index: PackedHTMemIndex
    ):
        super().__init__(head, keys)
        if index.depth != 2 or index.leaf_branch_ids is None:
            raise ValueError("Expected a fitted depth-two index")
        if (self.keys.norm(dim=1) - 1).abs().max() > 1e-11:
            raise ValueError("Normalize keys in float64 before building caps")
        leaves = [torch.tensor(ids, dtype=torch.long) for ids in index.leaf_doc_lists]
        owners = torch.tensor(index.leaf_branch_ids, dtype=torch.long)
        if len(owners) != len(leaves) or any(not len(ids) for ids in leaves):
            raise ValueError("Expected one owner per nonempty leaf")
        if not torch.equal(torch.cat(leaves).unique(), torch.arange(len(self.keys))):
            raise ValueError("Leaves must cover the document matrix")
        _, self.parents = owners.unique(return_inverse=True)
        branches = [
            torch.cat([leaves[i] for i in torch.where(self.parents == b)[0].tolist()])
            for b in self.parents.unique()
        ]
        self.branches = _Caps(self.keys, branches)
        self.leaves = _Caps(self.keys, leaves)
        self.slots = torch.nn.utils.rnn.pad_sequence(
            leaves, batch_first=True, padding_value=-1
        )

    def _documents(self, leaves: torch.Tensor) -> torch.Tensor:
        ids = self.slots[leaves].flatten()
        return ids[ids >= 0].unique(sorted=True)

    @torch.no_grad()
    def search_tree(self, views: torch.Tensor, k: int = 10) -> TreeRanking:
        y, beta = self._query(views, k)
        if (y.norm(dim=1) - 1).abs().max() > 1e-11:
            raise ValueError("Normalize query views in float64 before search")
        roots = self.head.score_single_cands(y, self.branches.axes)
        best = roots.topk(min(2, len(roots))).indices
        local = torch.where(torch.isin(self.parents, best))[0]
        proxy = self.head.score_single_cands(y, self.leaves.axes[local])
        warm = local[proxy.topk(min(4, len(local))).indices]
        seed = self._documents(warm)
        initial = self.head.score_single_cands(y, self.keys[seed])
        cutoff = initial.topk(k).values[-1] if len(seed) >= k else y.new_tensor(-2.0)
        alive = self.branches.possible(y, beta, cutoff)
        check = alive[self.parents]
        check[warm] = False
        nodes = torch.where(check)[0]
        survivors = nodes[self.leaves.possible(y, beta, cutoff, nodes)]
        extra = self._documents(survivors)
        extra = extra[~torch.isin(extra, seed, assume_unique=True)]
        ids = torch.cat((seed, extra))
        values = torch.cat((initial, self.head.score_single_cands(y, self.keys[extra])))
        finalists = torch.where(values >= values.topk(k).values[-1])[0]
        finalists = finalists[ids[finalists].argsort()]
        take = finalists[values[finalists].argsort(descending=True, stable=True)[:k]]
        return TreeRanking(
            ids[take],
            values[take],
            len(ids),
            int(alive.sum()),
            len(warm) + len(survivors),
            len(nodes),
        )
