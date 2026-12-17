import torch
from torch import nn
from torch.nn import functional as F


class BlockKeys:
    def __init__(self, keys: torch.Tensor, groups: torch.Tensor):
        if keys.ndim != 2 or not len(keys) or groups.shape != (len(keys),):
            raise ValueError("Expected a matrix and one group per document")
        if groups.dtype != torch.long or groups.device != keys.device:
            raise ValueError("Group indices must be int64 on the keys' device")
        _, labels, counts = torch.unique(
            groups, return_inverse=True, return_counts=True
        )
        order = labels.argsort(stable=True)
        start = counts.cumsum(0) - counts
        slots = torch.arange(len(keys), device=keys.device) - start[labels[order]]
        width = int(counts.max())
        self.packed = keys.new_zeros((len(counts), width, keys.shape[1]))
        self.packed[labels[order], slots] = keys.detach()[order]
        self.positions = (labels[order] * width + slots)[order.argsort()]
        self.prototypes = F.normalize(self.packed.sum(dim=1), dim=-1)

    def project(self, evidence: torch.Tensor) -> torch.Tensor:
        shape = self.packed.shape[:2]
        valid = self.packed.new_zeros(shape)
        valid.flatten()[self.positions] = 1
        design = torch.cat((self.packed, valid.unsqueeze(-1)), dim=-1)
        packed = evidence.new_zeros((len(evidence), *shape))
        packed.flatten(1)[:, self.positions] = evidence
        coefficients = torch.linalg.pinv(design) @ packed.permute(1, 2, 0)
        scores = (design @ coefficients).permute(2, 0, 1)
        return scores.flatten(1).index_select(1, self.positions)


class BlockAffineHead(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, hidden: int = 128):
        super().__init__()
        self.query = nn.Sequential(
            nn.LayerNorm(query_dim), nn.Linear(query_dim, hidden), nn.GELU()
        )
        self.context = nn.Linear(key_dim, hidden)
        self.affine = nn.Linear(hidden, key_dim + 1)
        self.use_anchor = query_dim == key_dim
        nn.init.zeros_(self.affine.bias)
        nn.init.normal_(self.affine.weight, std=0.001)

    def forward(self, queries: torch.Tensor, index: BlockKeys) -> torch.Tensor:
        gate = 1 + self.context(index.prototypes).tanh()
        coefficients = self.affine(self.query(queries)[:, None] * gate)
        direction = coefficients[:, :, :-1]
        if self.use_anchor:
            direction = direction + queries[:, None, :]
        logits = torch.einsum("qbd,bld->qbl", direction, index.packed)
        logits = logits + coefficients[:, :, -1:]
        return logits.flatten(1).index_select(1, index.positions)
