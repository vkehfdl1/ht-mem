from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from ht_mem import HTMemConfig


@pytest.mark.parametrize("source", ["leaf", "random", "hard"])
def test_negative_source_preserves_background_and_unique_count(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_TMP", str(tmp_path))
    monkeypatch.setenv("TRACK27_OUT", str(tmp_path))
    from benchmarks.train27 import Experiment, Source

    model = Experiment(HTMemConfig(seed=42), Source(source))
    model.index.n_docs = 120
    model.extra_pool = [[101, 102], [4, 5, 6]]
    negatives = model._poly_negatives(1, {0, 8}, [1, 2, 3], [2, 4, 4], [4])

    assert len(negatives) == len(set(negatives)) == 4
    assert {2, 4} <= set(negatives)
    assert not {0, 8}.intersection(negatives)
    if source == "leaf":
        assert negatives == [1, 2, 3, 4]
    if source == "hard":
        assert set(negatives) == {2, 4, 5, 6}


def test_three_factor_attribution_splits_shared_gains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_TMP", str(tmp_path))
    monkeypatch.setenv("TRACK27_OUT", str(tmp_path))
    from benchmarks.audit27 import contrasts

    panel = defaultdict(lambda: np.zeros(1))
    for x, source in enumerate(("random", "leaf")):
        for y, route in enumerate(("full", "tree")):
            for z, score in enumerate(("dense", "raw")):
                panel[f"dense_{source}_{route}_{score}"] = np.array(
                    [x - 2 * y + 4 * z + 6 * x * y + 9 * x * y * z]
                )

    effects = contrasts(panel)
    assert effects["training_examples"].item() == 7
    assert effects["tree_search"].item() == 4
    assert effects["sparse_scoring"].item() == 7
    assert effects["three_way"].item() == 9
