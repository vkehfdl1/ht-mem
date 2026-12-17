import csv
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(os.environ["TRACK23_OUT"])
Row = dict[str, str]


def verify(w: dict[str, Any], row: Row) -> None:
    winners = set(map(int, row["full_ids"].split()))
    ids, weights = w["ids"], w["weights"]
    positives = [i for i, v in zip(ids, weights, strict=True) if v > 0]
    negatives = [i for i, v in zip(ids, weights, strict=True) if v < 0]
    if (
        sum(weights)
        or not winners.issuperset(positives)
        or not winners.isdisjoint(negatives)
        or min(negatives) >= max(positives)
        or float(row["gap"]) <= 1e-9
    ):
        raise ArithmeticError("Invalid separating cut")
    for column in zip(*w["keys"], strict=True):
        if sum(Fraction(x) * v for x, v in zip(column, weights, strict=True)):
            raise ArithmeticError("Nonzero rational residual")
    for key, score in zip(w["keys"], w["scores"], strict=True):
        dots = [
            math.fsum(a * b for a, b in zip(key, y, strict=True)) for y in w["views"]
        ]
        exp = [math.exp(w["beta"] * x) for x in dots]
        actual = math.fsum(x * p for x, p in zip(dots, exp)) / math.fsum(exp)
        if abs(actual - score) > 1e-11:
            raise ArithmeticError("Invalid nonlinear score")
    if min(s for s, v in zip(w["scores"], weights) if v > 0) <= max(
        s for s, v in zip(w["scores"], weights) if v < 0
    ):
        raise ArithmeticError("No strict nonlinear separation")


def interval(values: list[float], paired: bool) -> list[float]:
    if not values:
        return []
    result = [float(np.mean(values))]
    if not paired:
        rng = np.random.default_rng(2026)
        means = np.concatenate(
            [rng.choice(values, (500, len(values))).mean(1) for _ in range(20)]
        )
        result.extend(np.quantile(means, [0.025, 0.975]).tolist())
    return result


def describe(rows: list[Row], meta: dict[str, Any]) -> dict[str, Any]:
    n = meta["documents"]
    timed = [r for r in rows if r["full_ms"]]
    if len(timed) != 128 or any(r["seed"] != "42" for r in timed):
        raise ValueError("Timing sample changed")
    paired = rows[0]["mode"] == "paired"
    by_query: dict[str, list[Row]] = {}
    for row in rows:
        by_query.setdefault(row["qid"], []).append(row)
        ids = row["tree_ids"].split()
        if (
            len(set(ids)) != 10
            or len(ids) != 10
            or row["tree_ids"] != row["full_ids"]
            or not 10 <= int(row["documents"]) <= n
        ):
            raise ArithmeticError(row)
    if len(by_query) != meta["queries"] or any(
        sorted(int(r["seed"]) for r in group) != meta["seeds"]
        for group in by_query.values()
    ):
        raise ValueError("Incomplete seed panel")
    nonflat = [r for r in rows if int(r["nonflat"])]
    restricted = [r for r in timed if int(r["nonflat"])]
    joint = [
        r
        for r in restricted
        if int(r["documents"]) < n and float(r["tree_ms"]) < float(r["full_ms"])
    ]
    stats: dict[str, Any] = {
        "n": len(rows),
        "documents": n,
        "max_error": max(float(r["error"]) for r in rows),
        "nonflat": len(nonflat),
        "linear_witness": sum(int(r["linear_witness"]) for r in rows),
        "nonflat_distinct": len({r["qid"] for r in nonflat}),
        "nonflat_each_seed": [
            sum(int(r["seed"]) == seed for r in nonflat) for seed in meta["seeds"]
        ],
        "pruned": sum(int(r["documents"]) < n for r in rows),
        "nonflat_pruned": sum(int(r["documents"]) < n for r in nonflat),
        "roots_pruned": sum(int(r["branches_kept"]) < meta["branches"] for r in rows),
        "read_fraction": float(np.mean([int(r["documents"]) / n for r in rows])),
        "mean_matches": sum(int(r["mean_exact"]) for r in rows),
        "timed": len(timed),
        "timed_nonflat": len(restricted),
        "timed_joint": len(joint),
        "joint_examples": [r["qid"] for r in joint[:3]],
    }
    for key in ("full", "mean", "frozen"):
        stats[key] = float(np.mean([float(r[key]) for r in rows]))
    for control in ("mean", "frozen"):
        diffs = [
            float(np.mean([float(r["full"]) - float(r[control]) for r in group]))
            for group in by_query.values()
        ]
        stats["delta_" + control] = interval(diffs, paired)
    for key in ("full_ms", "tree_ms", "grouped_ms", "mean_ms"):
        stats[key] = np.quantile([float(r[key]) for r in timed], [0.5, 0.95]).tolist()
    for name, subset in (("all", timed), ("nonflat", restricted)):
        stats["saved_ms_" + name] = interval(
            [float(r["full_ms"]) - float(r["tree_ms"]) for r in subset], paired
        )
    return stats


def main() -> None:
    summary = {}
    for d in (4, 384):
        for name in ("scifact", "nfcorpus", "scidocs"):
            stem = f"{name}-{d}"
            meta = json.loads((OUT / f"{stem}.json").read_text())
            with (OUT / f"{stem}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if d == 4:
                needed = {
                    (int(r["seed"]), r["qid"], r["mode"]): r
                    for r in rows
                    if int(r["nonflat"])
                }
                for w in json.loads((OUT / f"{stem}-witnesses.json").read_text()):
                    verify(w, needed.pop((w["seed"], w["qid"], w["mode"])))
                if needed:
                    raise ValueError("Missing certificates")
            for mode in ("natural", "paired"):
                subset = [r for r in rows if r["mode"] == mode]
                summary[f"{stem}/{mode}"] = describe(subset, meta)
            print("AUDITED", stem, len(rows), flush=True)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
