import json
import math
from pathlib import Path

import numpy as np

from benchmarks.prepare27 import OUT, SEEDS

SOURCES = ("random", "leaf", "hard")
STAGES = ("dense", "joint")
METRICS = ("ndcg", "recall", "coverage", "count")
PRIMARY = (
    "training_examples",
    "tree_search",
    "sparse_scoring",
    "joint_examples",
    "native_rescue",
    "native_score",
    "training_package",
    "leaf_vs_hard",
)


def controls() -> None:
    for seed in SEEDS:
        trees = set()
        for stage in STAGES:
            records = [
                json.loads((OUT / f"{seed}-{stage}-{s}-fit.json").read_text())
                for s in SOURCES
            ]
            for field in ("init", "shared_draws", "unique_counts", "params"):
                if len({r[field] for r in records}) != 1:
                    raise ValueError((field, stage, seed))
            if len({r["selected_draws"] for r in records}) != 3:
                raise ValueError("Treatment did not change negatives")
            for r in records:
                if r["presentations"] != 6168 or not 0 < r["slots"] <= 8:
                    raise ValueError("Unexpected number of training exposures")
                trees.add(r["tree"])
        if len(trees) != 1:
            raise ValueError("Different trees under matched seed")


def verify(path: Path) -> dict[str, np.ndarray]:
    meta = json.loads((OUT / "inputs.json").read_text())
    rows = json.loads(path.read_text())
    if [r["qid"] for r in rows] != meta["test"]:
        raise ValueError("Query panel mismatch")
    discount = [1 / math.log2(i + 2) for i in range(10)]
    data = {key: [] for key in rows[0]["ranks"]}
    for row, gold in zip(rows, meta["gold"], strict=True):
        if (
            row["max_error"] > 1e-5
            or row["pools"]["short"][0] != row["pools"]["tree"][0]
        ):
            raise ArithmeticError(row["qid"])
        for key, found in row["ranks"].items():
            if (
                len(found) != 10
                or len(set(found)) != 10
                or not all(0 <= d < len(meta["docs"]) for d in found)
            ):
                raise ValueError(key)
            if key.startswith("native"):
                pool = "route" + key[-2]
            elif key in ("bge", "kure"):
                pool = "full"
            else:
                pool = key.split("_")[0]
            count, covered = row["pools"][pool]
            hits = len(set(gold).intersection(found))
            if not hits <= covered <= min(len(gold), count):
                raise ValueError((key, count, covered))
            dcg = sum(discount[i] for i, d in enumerate(found) if d in gold)
            score = dcg / sum(discount[: len(gold)])
            data[key].append([score, hits / len(gold), covered / len(gold), count])
    result = {key: np.array(values) for key, values in data.items()}
    for key, values in result.items():
        observed = [r["metrics"][key] for r in rows]
        np.testing.assert_allclose(values, observed, rtol=0, atol=1e-12)
    return result


def contrasts(panel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    a, b, c, d, e, f, g, h = [
        panel[f"dense_{source}_{route}_{score}"]
        for source in ("random", "leaf")
        for route in ("full", "tree")
        for score in ("dense", "raw")
    ]
    x, y, z = e - a, c - a, b - a
    xy, xz, yz = g - c - x, f - b - x, d - b - y
    xyz = h - a - x - y - z - xy - xz - yz
    results = {
        "training_examples": x + (xy + xz) / 2 + xyz / 3,
        "tree_search": y + (xy + yz) / 2 + xyz / 3,
        "sparse_scoring": z + (xz + yz) / 2 + xyz / 3,
        "examples_x_tree": xy,
        "examples_x_sparse": xz,
        "tree_x_sparse": yz,
        "three_way": xyz,
        "total": h - a,
        "leaf_vs_hard": e - panel["dense_hard_full_dense"],
        "training_package": panel["joint_leaf_tree_raw"] - h,
        "joint_examples": panel["joint_leaf_native11"] - panel["joint_random_native11"],
        "joint_vs_hard": panel["joint_leaf_native11"] - panel["joint_hard_native11"],
        "native_rescue": panel["joint_leaf_native11"] - panel["joint_leaf_native01"],
        "native_score": panel["joint_leaf_native11"] - panel["joint_leaf_native10"],
        "native_rescue_alone": panel["joint_leaf_native10"]
        - panel["joint_leaf_native00"],
        "native_score_alone": panel["joint_leaf_native01"]
        - panel["joint_leaf_native00"],
        "native_training": panel["joint_leaf_native00"] - panel["dense_leaf_native00"],
        "native_end_to_end": panel["joint_leaf_native11"]
        - panel["dense_leaf_native00"],
        "native_vs_kure": panel["joint_leaf_native11"] - panel["joint_leaf_kure"],
    }
    np.testing.assert_allclose(sum(results[k] for k in PRIMARY[:3]), h - a, atol=1e-10)
    results["native_interaction"] = (
        results["native_score"] - results["native_score_alone"]
    )
    for stage in STAGES:
        for source in SOURCES:
            prefix = f"{stage}_{source}_"
            for mode in ("dense", "raw", "local"):
                tree = panel[prefix + "tree_" + mode]
                for alt in ("full", "short", "rescue"):
                    results[prefix + mode + "_vs_" + alt] = (
                        tree - panel[prefix + alt + "_" + mode]
                    )
                if source != "random":
                    results[prefix + mode + "_vs_random"] = (
                        tree - panel[f"{stage}_random_tree_{mode}"]
                    )
            for route in ("tree", "full", "rescue", "short"):
                arm = prefix + route
                results[arm + "_local_lift"] = (
                    panel[arm + "_local"] - panel[arm + "_raw"]
                )
                results[arm + "_fusion"] = panel[arm + "_raw"] - panel[arm + "_dense"]
        results[stage + "_leaf_full_gain"] = (
            panel[stage + "_leaf_full_dense"] - panel[stage + "_random_full_dense"]
        )
    return results


def intervals(effects: dict[str, np.ndarray]) -> None:
    products = json.loads((OUT / "inputs.json").read_text())["products"]
    groups = sorted(set(products))
    if len(groups) != 8:
        raise ValueError(groups)
    membership = np.equal.outer(groups, products).astype(float)
    rng = np.random.default_rng(2701)
    n = len(products)
    q = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
    block = rng.multinomial(8, np.full(8, 1 / 8), size=10000) @ membership
    block /= block.sum(1, keepdims=True)
    loo = 1 - membership
    loo /= loo.sum(1, keepdims=True)
    report = {}
    for j, metric in enumerate(METRICS):
        values = np.stack([v[:, :, j].mean(0) for v in effects.values()], axis=1)
        per_query, per_product = q @ values, block @ values
        omitted = loo @ values
        for i, (name, effect) in enumerate(effects.items()):
            delta = values[:, i]
            record = {
                "mean": float(delta.mean()),
                "per_seed": effect[:, :, j].mean(1).tolist(),
                "per_product": dict(
                    zip(
                        groups,
                        (membership @ delta / membership.sum(1)).tolist(),
                        strict=True,
                    )
                ),
                "omit_one": [float(omitted[:, i].min()), float(omitted[:, i].max())],
                "wins": int((delta > 1e-10).sum()),
                "losses": int((delta < -1e-10).sum()),
            }
            for unit, draws in (("query", per_query), ("product", per_product)):
                record[unit] = np.quantile(draws[:, i], [0.025, 0.975]).tolist()
                if name in PRIMARY and metric == "ndcg":
                    tail = 0.025 / len(PRIMARY)
                    record[unit + "_adjusted"] = np.quantile(
                        draws[:, i], [tail, 1 - tail]
                    ).tolist()
            report.setdefault(name, {})[metric] = record
    (OUT / "effects.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    controls()
    panel = {}
    total = 0
    for stage in STAGES:
        for source in SOURCES:
            prefix = f"{stage}-{source}"
            scores = [verify(OUT / f"{s}-{prefix}-ranks.json") for s in SEEDS]
            for arm in scores[0]:
                values = np.stack([x[arm] for x in scores])
                if values.shape != (5, 211, 4) or not np.isfinite(values).all():
                    raise ArithmeticError(arm)
                panel[f"{stage}_{source}_{arm}"] = values
                total += 5 * 211
            print("AUDITED", prefix, len(scores[0]), flush=True)
    for key, values in panel.items():
        for base in ("bge", "kure"):
            if key.endswith("_" + base):
                np.testing.assert_array_equal(values, panel["dense_leaf_" + base])
    means = {
        k: dict(zip(METRICS, v.mean((0, 1)).tolist(), strict=True))
        for k, v in panel.items()
    }
    if total != 104445:
        raise ArithmeticError(total)
    intervals(contrasts(panel))
    (OUT / "means.json").write_text(json.dumps(means, indent=2, allow_nan=False))
    print("DONE_AUDIT", total)


if __name__ == "__main__":
    main()
