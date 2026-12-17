import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from ht_mem import HTMemConfig, HTMemEngine, MultiViewTreeHead


def head() -> MultiViewTreeHead:
    return MultiViewTreeHead(
        dim=16,
        root_protos=np.zeros((1, 1, 16)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, 16)),
        leaf_centroids=np.zeros((1, 1, 16)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
        n_views=8,
        attn_dim=16,
        n_heads=2,
    )


def test_pooled_score_has_no_first_order_contrast_at_collapse() -> None:
    model = head().double()
    views = torch.eye(16, dtype=torch.float64)[0].repeat(8, 1).requires_grad_()
    key = torch.eye(16, dtype=torch.float64)[1:2]
    score = model.score_single_cands(views, key)
    score.backward()
    assert views.grad is not None
    torch.testing.assert_close(views.grad, key.expand_as(views) / 8)
    delta = torch.zeros_like(views)
    delta[:4, 1] = 0.01
    delta[4:, 1] = -0.01
    beta = model.log_poly_beta.exp()
    lifted = model.score_single_cands(views + delta, key)
    torch.testing.assert_close(lifted[0], 0.01 * (0.01 * beta).tanh())


def test_targets_ignore_prefix_padding_and_short_inputs() -> None:
    torch.manual_seed(10)
    model = head().train()
    tokens = torch.randn(3, 6, 16)
    cls = normalize(tokens[:, 0])
    mask = torch.tensor(
        [[1, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]],
        dtype=torch.bool,
    )
    before = mask.clone()
    loss = model.specialization_loss(cls, tokens, mask)
    tokens[~mask] = 1000
    torch.testing.assert_close(
        model.specialization_loss(cls[:1], tokens[:1], mask[:1]), loss
    )
    assert model.specialization_loss(cls[1:], tokens[1:], mask[1:]).item() == 0
    assert torch.equal(before, mask)


def test_training_separates_views_without_dropout_or_encoder_gradients() -> None:
    torch.manual_seed(24)
    model = head().train()
    tokens = torch.randn(6, 9, 16, requires_grad=True)
    cls = normalize(tokens.detach()[:, 0])
    mask = torch.ones(6, 9, dtype=torch.bool)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    initial = model.specialization_loss(cls, tokens, mask)
    initial.backward()
    assert model.w_q.weight.grad is not None and model.w_q.weight.grad.norm() > 0
    assert model.w_o.weight.grad is not None and model.w_o.weight.grad.norm() > 0
    assert tokens.grad is None
    for _ in range(30):
        opt.zero_grad()
        loss = model.specialization_loss(cls, tokens, mask)
        loss.backward()
        opt.step()
    model.eval()
    y = model.encode_views(cls, tokens, mask)
    assert isinstance(y, torch.Tensor)
    assert (y - y.mean(1, keepdim=True)).norm(dim=2).mean() > 0.05
    assert model.specialization_loss(cls, tokens, mask) < initial * 0.6
    torch.testing.assert_close(y.norm(dim=2), torch.ones(6, 8))


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_bad_specialization_weight_rejected_before_loading_model(weight: float) -> None:
    engine = HTMemEngine(HTMemConfig(device="cpu")).fit_index(
        np.eye(32, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="specialization_weight"):
        engine.fit_text_e2e(["query"], [[0]], specialization_weight=weight)
