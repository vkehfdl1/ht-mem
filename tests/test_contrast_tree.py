from itertools import combinations

import numpy as np
import pytest

from ht_mem.contrast_tree import ContrastTree
from ht_mem.math_ops import l2_normalize_np
from ht_mem.packed_index import PackedHTMemIndex


def fixture_tree(keys: np.ndarray, groups: list[list[int]], rank: int) -> ContrastTree:
    index = PackedHTMemIndex(max_leaf_docs=8)
    index.doc_keys_np = l2_normalize_np(keys)
    index.leaf_doc_lists = [np.array(ids) for ids in groups]
    index.leaf_doc_ids_np = np.full((len(groups), 8), -1, dtype=np.int32)
    for i, ids in enumerate(groups):
        index.leaf_doc_ids_np[i, : len(ids)] = ids
    index.branch_leaf_global_np = np.arange(len(groups))[None, :]
    index.branch_leaf_valid_np = np.ones((1, len(groups)), dtype=bool)
    index.root_protos_np = index.doc_keys_np[None, :1]
    index.root_proto_mask_np = np.ones((1, 1), dtype=bool)
    return ContrastTree(index, rank)


def test_optimum_matches_all_axis_subsets_on_actual_postings() -> None:
    rng = np.random.default_rng(73)
    index = fixture_tree(
        rng.normal(size=(11, 8)), [list(range(6)), list(range(5, 11))], 3
    )
    for _ in range(8):
        q = l2_normalize_np(rng.normal(size=8))
        truth = index.keys[index.ids[:, :6]] @ q
        means = truth.mean(1, keepdims=True)
        centered = truth - means
        axes = index.summary[:, 1:] @ q
        components = axes[:, :, None] * index.codes[:, :, :6]
        for budget in range(7):
            result = index.search(q, k=2, budget=4, axes=budget)
            errors = []
            for subset in combinations(range(6), budget):
                approx = np.zeros_like(centered)
                for j in subset:
                    approx[j // 3] += components[j // 3, j % 3]
                errors.append(float(np.square(centered - approx).sum()))
            assert result.axes_used == budget
            assert np.square(centered).sum() - result.gain == pytest.approx(
                min(errors), abs=2e-6
            )
            assert len(np.unique(result.candidates)) == 4
            optimum = np.sort(index.keys @ q)[-2]
            assert optimum - result.scores[-1] <= result.local_regret_bound + 2e-6


def test_direction_contrast_separates_two_intersecting_hulls() -> None:
    keys = np.array([[1, 0.01], [-1, -0.01], [1, 0], [-1, 0], [1, -0.2], [-1, -0.2]])
    index = fixture_tree(keys, [[0], [1], [2, 4], [3, 5]], 1)
    q = np.array([0, 1])
    flat = index.search(q, k=2, budget=6)
    changed = index.search(q, k=2, budget=6, contrast=0.25)
    assert set(flat.candidates) == set(changed.candidates) == set(range(6))
    assert flat.ids.tolist() == [0, 2]
    assert changed.ids.tolist() == [2, 3]
    assert changed.scores.min() > 0.02
    np.testing.assert_array_equal(index.keys[0] + index.keys[1], np.zeros(2))
    np.testing.assert_array_equal(index.keys[2] + index.keys[3], np.zeros(2))


def test_overlapping_tied_leaves_and_constant_keys() -> None:
    keys = np.ones((5, 8))
    index = fixture_tree(keys, [[3, 2, 4], [2, 1, 0]], 4)
    r = index.search(keys[0], k=3, budget=3, axes=1)
    assert r.ids.tolist() == [0, 1, 2]
    assert r.postings == 6 and r.gain == 0
    with pytest.raises(ValueError):
        index.search(keys[0], k=4, budget=3)
    with pytest.raises(ValueError):
        index.search(keys[0], axes=-1)


def test_full_span_recovers_full_ranking_without_full_key_pass() -> None:
    rng = np.random.default_rng(2)
    keys = rng.normal(size=(40, 12))
    index = fixture_tree(keys, [list(range(i, i + 8)) for i in range(0, 40, 8)], 8)
    q = l2_normalize_np(rng.normal(size=12))
    result = index.search(q, k=5, budget=5, policy="all")
    expected = np.argsort(-(index.keys @ q))[:5]
    np.testing.assert_array_equal(result.ids, expected)
    assert result.local_regret_bound < 1e-6
    assert len(result.candidates) == 5
