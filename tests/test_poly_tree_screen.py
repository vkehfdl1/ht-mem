from fractions import Fraction
from math import log

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from benchmarks.witness23 import obstruction
from ht_mem import MultiViewTreeHead
from ht_mem.packed_index import PackedHTMemIndex
from ht_mem.poly_tree_screen import PolyTreeScreen


def screen(keys: torch.Tensor, m: int, leaves: list[list[int]]) -> PolyTreeScreen:
    d = keys.shape[1]
    head = MultiViewTreeHead(
        dim=d,
        root_protos=np.zeros((1, 1, d)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, d)),
        leaf_centroids=np.zeros((1, 1, d)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
        n_views=m,
    ).eval()
    index = PackedHTMemIndex()
    index.leaf_doc_lists = [np.array(group) for group in leaves]
    index.leaf_branch_ids = np.arange(len(leaves)) // 3
    return PolyTreeScreen(head, keys, index)


def test_nonflat_top_pair_with_branch_pruning() -> None:
    keys = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.float64)
    keys = torch.cat((keys, keys[[0, 2] * 12]))
    index = screen(keys, 2, [[i] for i in range(len(keys))])
    y = keys[[1, 3]]
    result = index.search_tree(y, k=2)
    assert result.ids.tolist() == [1, 3]
    assert result.documents < len(keys)
    assert result.branches_kept < len(index.branches.axes)
    ids, weights = obstruction(keys, torch.tensor([1, 3, 0, 2]), 2)
    assert ids == [1, 3, 0, 2]
    assert weights == [1, 1, -1, -1]
    assert obstruction(keys, torch.tensor([0, 1, 2, 3]), 2) == ([], [])


def test_rational_witness_requires_exact_intersection() -> None:
    keys = torch.tensor([[0, 1], [0.7, 0], [0, -1], [-0.3, 0]], dtype=torch.float64)
    ids, weights = obstruction(keys, torch.tensor([1, 3, 0, 2]), 2)
    assert weights and sum(weights) == 0
    for column in keys[ids].T.tolist():
        assert sum(Fraction(x) * w for x, w in zip(column, weights)) == 0
    assert obstruction(keys, torch.tensor([1, 0, 2, 3]), 2) == ([], [])


@pytest.mark.parametrize("beta", [1, 8, 32])
@pytest.mark.parametrize("d", [4, 64])
def test_exact_with_overlap_ties_and_unequal_groups(beta: int, d: int) -> None:
    gen = torch.Generator().manual_seed(d)
    keys = normalize(torch.randn(193, d, dtype=torch.float64, generator=gen))
    keys[1:12] = keys[0]
    leaves = [list(range(i, min(i + 9, len(keys)))) for i in range(0, len(keys), 7)]
    index = screen(keys, 7, leaves)
    with torch.no_grad():
        index.head.log_poly_beta.fill_(log(beta))
    for y in (keys[:7], keys[9:16], keys[20:27]):
        scores = index.head.score_single_cands(y, keys)
        for k in (1, 10, 180):
            result = index.search_tree(y, k)
            assert result.documents <= len(keys)
            assert torch.equal(
                result.ids, scores.argsort(descending=True, stable=True)[:k]
            )
            torch.testing.assert_close(result.scores, scores[result.ids])


def test_missing_leaf_is_not_an_exact_index() -> None:
    with pytest.raises(ValueError, match="cover"):
        screen(torch.eye(3, dtype=torch.float64), 2, [[0], [2]])
