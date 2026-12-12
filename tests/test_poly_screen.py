import math

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from ht_mem import MultiViewTreeHead
from ht_mem.poly_screen import PolyScreen


def make_head(m: int, d: int) -> MultiViewTreeHead:
    return MultiViewTreeHead(
        dim=d,
        root_protos=np.zeros((1, 1, d)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, d)),
        leaf_centroids=np.zeros((1, 1, d)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
        n_views=m,
    ).eval()


def test_screen_keeps_winner_outside_mean_top_one() -> None:
    head = make_head(2, 3)
    with torch.no_grad():
        _ = head.log_poly_beta.fill_(math.log(8))
    views = torch.tensor([[0.8, 0.6, 0], [0.8, -0.6, 0]])
    keys = torch.tensor([[0.5, 0, math.sqrt(0.75)]] * 16 + [[0, 1, 0], [-1, 0, 0]])
    result = PolyScreen(head, keys).search(views, 1)
    assert result.ids.item() == 16
    assert result.candidates == 17
    assert result.width == pytest.approx(result.scores.item())


def test_collapsed_views_preserve_cutoff_ties_by_index() -> None:
    keys = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]])
    result = PolyScreen(make_head(4, 2), keys).search(keys[1].repeat(4, 1), 2)
    assert result.ids.tolist() == [1, 0]
    assert result.candidates == 3
    assert result.width == 0


@pytest.mark.parametrize("scale", [0.001, 0.07, 0.7])
@pytest.mark.parametrize("beta", [1, 32])
def test_envelope_covers_every_document_and_preserves_order(
    scale: float, beta: int
) -> None:
    rng = torch.Generator().manual_seed(123)
    head = make_head(32, 16)
    with torch.no_grad():
        _ = head.log_poly_beta.fill_(math.log(beta))
    keys = normalize(torch.randn(400, 16, generator=rng, dtype=torch.float64))
    views = normalize(keys[0] + scale * torch.randn(32, 16, generator=rng))
    full = head.score_single_cands(views, keys)
    result = PolyScreen(head, keys).search(views, 10)
    lift = full - keys @ views.mean(0)
    assert lift.min() >= -1e-12
    assert lift.max() <= result.width + 1e-12
    assert torch.equal(result.ids, full.argsort(descending=True, stable=True)[:10])
