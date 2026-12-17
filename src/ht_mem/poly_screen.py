from dataclasses import dataclass
from math import cosh, expm1, log, tanh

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

    def __init__(
        self, head: MultiViewTreeHead, keys: torch.Tensor, *, copy_keys: bool = True
    ):
        if keys.ndim != 2 or keys.shape[1] != head.dim or keys.shape[0] == 0:
            raise ValueError("Expected a nonempty document matrix matching the head")
        self.head: MultiViewTreeHead = head
        self.keys: torch.Tensor = keys.detach().to(
            device="cpu", dtype=torch.float64, copy=copy_keys
        )
        self.max_norm: float = float(self.keys.norm(dim=1).max())
        if not 0 < self.max_norm <= 1.00001:
            raise ValueError("Use finite, normalized document keys")

    def _query(self, views: torch.Tensor, k: int) -> tuple[torch.Tensor, float]:
        shape = (self.head.n_views, self.head.dim)
        if views.shape != shape or not 1 <= k <= len(self.keys):
            raise ValueError("Expected one query and a valid top-k cutoff")
        y = views.to(device="cpu", dtype=torch.float64)
        if not y.norm(dim=1).max().item() <= 1.00001:
            raise ValueError("Use finite, normalized views")
        beta = self.head.log_poly_beta.exp().clamp(1.0, 32.0).item()
        return y, beta

    def _group(self, y: torch.Tensor, beta: float) -> tuple[torch.Tensor, float, float]:
        center = y.mean(dim=0)
        deviations = (y - center) * self.max_norm
        radius = float(deviations.norm(dim=1).max())
        width = radius * tanh(beta * radius)
        if radius > 0:
            gram = deviations @ deviations.T
            variance = gram.abs().sum(dim=1).max().item() / len(y)
            width = min(width, variance * expm1(beta * radius) / radius)

        return self.keys @ center, radius, width

    def _rerank(
        self, y: torch.Tensor, keep: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.cat(
            [
                self.head.score_single_cands(y, self.keys.index_select(0, batch))
                for batch in keep.split(16384)
            ]
        )
        winners = torch.nonzero(scores >= scores.topk(k).values[-1]).flatten()
        order = torch.argsort(scores[winners], descending=True, stable=True)[:k]
        best = winners[order]
        return keep[best], scores[best]

    @torch.no_grad()
    def search(self, views: torch.Tensor, k: int = 10) -> ScreenedRanking:
        y, beta = self._query(views, k)
        means, radius, width = self._group(y, beta)
        cutoff = means.topk(k).values[-1]
        slack = 64 * torch.finfo(y.dtype).eps * (self.head.dim + len(y)) * (1 + beta)
        keep = torch.nonzero(means >= cutoff - width - slack).flatten()
        ids, scores = self._rerank(y, keep, k)
        return ScreenedRanking(ids, scores, len(keep), radius, width)

    @torch.no_grad()
    def search_grouped(self, views: torch.Tensor, k: int = 10) -> ScreenedRanking:
        y, beta = self._query(views, k)
        if len(y) < 2:
            raise ValueError("Two groups require at least two views")
        a, b = y.chunk(2)
        left, ra, wa = self._group(a, beta)
        right, rb, wb = self._group(b, beta)
        diff = left - right
        odds = beta * diff + log(len(a) / len(b))
        lo = torch.sigmoid(odds - log(cosh(beta * rb)))
        hi = torch.sigmoid(odds + log(cosh(beta * ra)))
        lower = right + torch.minimum(lo * diff, hi * diff)
        delta = diff + wa - wb
        upper = right + wb + torch.maximum(lo * delta, hi * delta)
        slack = 128 * torch.finfo(y.dtype).eps * (self.head.dim + len(y)) * (1 + beta)
        cutoff = lower.topk(k).values[-1]
        keep = torch.nonzero(upper >= cutoff - slack).flatten()
        ids, scores = self._rerank(y, keep, k)
        return ScreenedRanking(
            ids, scores, len(keep), max(ra, rb), float((upper - lower).max())
        )
