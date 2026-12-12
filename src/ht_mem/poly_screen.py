from dataclasses import dataclass
from math import expm1, tanh

import torch

from .neural_modules import MultiViewTreeHead


@dataclass(frozen=True, slots=True)
class ScreenedRanking:
    ids: torch.Tensor
    scores: torch.Tensor
    candidates: int
    radius: float
    width: float


class PolyScreen:
    """Exact-arithmetic screening for dense PolyTree scores on a fixed CPU index."""

    def __init__(self, head: MultiViewTreeHead, keys: torch.Tensor):
        if keys.ndim != 2 or keys.shape[1] != head.dim or keys.shape[0] == 0:
            raise ValueError("Expected a nonempty document matrix matching the head")
        self.head: MultiViewTreeHead = head
        self.keys: torch.Tensor = keys.detach().to(
            device="cpu", dtype=torch.float64, copy=True
        )
        self.max_norm: float = float(self.keys.norm(dim=1).max())
        if not 0 < self.max_norm <= 1.00001:
            raise ValueError("Use finite, normalized document keys")

    @torch.no_grad()
    def search(self, views: torch.Tensor, k: int = 10) -> ScreenedRanking:
        shape = (self.head.n_views, self.head.dim)
        if views.shape != shape or not 1 <= k <= len(self.keys):
            raise ValueError("Expected one query and a valid top-k cutoff")
        y = views.to(device="cpu", dtype=torch.float64)
        if not y.norm(dim=1).max().item() <= 1.00001:
            raise ValueError("Use finite, normalized views")
        center = y.mean(dim=0)
        deviations = (y - center) * self.max_norm
        radius = float(deviations.norm(dim=1).max())
        beta = self.head.log_poly_beta.exp().clamp(1.0, 32.0).item()
        width = radius * tanh(beta * radius)
        if radius > 0:
            gram = deviations @ deviations.T
            variance = gram.abs().sum(dim=1).max().item() / len(y)
            width = min(width, variance * expm1(beta * radius) / radius)

        means = self.keys @ center
        cutoff = means.topk(k).values[-1]
        slack = 64 * torch.finfo(y.dtype).eps * (self.head.dim + len(y)) * (1 + beta)
        keep = torch.nonzero(means >= cutoff - width - slack).flatten()
        scores = self.head.score_single_cands(y, self.keys.index_select(0, keep))
        order = torch.argsort(scores, descending=True, stable=True)[:k]
        return ScreenedRanking(keep[order], scores[order], len(keep), radius, width)
