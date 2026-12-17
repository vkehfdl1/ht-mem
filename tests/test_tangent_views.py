import math

import pytest
import torch

from ht_mem.tangent_views import residual_views, tangent_views


def test_pairs_preserve_center_and_have_exact_centered_rank() -> None:
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(64, dtype=torch.float64, generator=rng)
    docs = torch.randn(20, 64, dtype=torch.float64, generator=rng)
    y, n = tangent_views(q, docs)
    assert n == 16
    torch.testing.assert_close(y.norm(dim=1), torch.ones_like(y[:, 0]))
    torch.testing.assert_close(y.mean(0), math.sqrt(1 - 0.25**2) * q / q.norm())
    z = y[:n] - y.mean(0)
    torch.testing.assert_close(z @ z.T, torch.eye(n, dtype=y.dtype) * 0.25**2)
    torch.testing.assert_close(y[:n] + y[n:], 2 * y.mean(0).expand(n, -1))


def test_duplicate_evidence_does_not_invent_new_directions() -> None:
    keys = torch.eye(5, dtype=torch.float64)
    y, n = tangent_views(keys[0], keys[[0, 1, 1, 0, 1]], pairs=3)
    assert n == 1
    torch.testing.assert_close(y[2:], keys[0].expand(4, -1))
    y, n = tangent_views(keys[0], keys[[0, 0]], pairs=3)
    assert n == 0
    torch.testing.assert_close(y, keys[0].expand(6, -1))


def test_nonlinear_bonus_distinguishes_a_tied_pair() -> None:
    keys = torch.eye(4, dtype=torch.float64)
    y, _ = tangent_views(keys[0], keys[[1, 2]], pairs=2)
    scores = keys @ y.T
    assert scores[1].mean() == scores[3].mean()
    pooled = (scores * (10 * scores).softmax(1)).sum(1)
    assert pooled[1] > pooled[3]
    assert pooled[1].item() == pytest.approx(0.25 * math.tanh(1.25))


def test_residual_views_retain_only_supported_axes() -> None:
    keys = torch.eye(8, dtype=torch.float64)
    views = torch.stack((keys[1], -keys[1], keys[1], -keys[1]))
    y, n = residual_views(keys[0], views)
    assert n == 1
    torch.testing.assert_close(y.mean(0) / y.mean(0).norm(), keys[0])
    flat, n = residual_views(keys[0], views[:1].repeat(4, 1))
    assert n == 0
    torch.testing.assert_close(flat, keys[0].expand(4, -1))
    with pytest.raises(ValueError, match="even"):
        residual_views(keys[0], views[:3])
