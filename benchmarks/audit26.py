import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(os.environ["TRACK26_OUT"])
NAMES = ("scifact", "nfcorpus", "scidocs", "qampari", "limit")
ROW = dict[str, str]


def compare(diffs: np.ndarray) -> dict[str, Any]:
    delta = diffs.mean(axis=0)
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [rng.choice(delta, (500, len(delta))).mean(1) for _ in range(20)]
    )
    return {
        "delta": float(delta.mean()),
        "per_seed": diffs.mean(1).tolist(),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "ci_ten": np.quantile(means, [0.0025, 0.9975]).tolist(),
        "wins": int((delta > 1e-10).sum()),
        "losses": int((delta < -1e-10).sum()),
    }


def validate(
    row: ROW, docs: list[str], gold: dict[str, int], methods: list[str]
) -> None:
    discount = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(
        d * (2**r - 1) for d, r in zip(discount, sorted(gold.values(), reverse=True))
    )
    reference = set(row["flat_ids"].split())
    for method in methods:
        ids = row[method + "_ids"].split()
        if len(ids) != 10 or len(set(ids)) != 10 or min(map(int, ids)) < 0:
            raise ValueError((method, ids))
        grades = [gold.get(docs[int(i)], 0) for i in ids]
        gain = sum(d * (2**r - 1) for d, r in zip(discount, grades, strict=True))
        for suffix, expected in (
            ("ndcg", gain / ideal),
            ("recall", sum(r > 0 for r in grades) / len(gold)),
            ("overlap", len(reference.intersection(ids)) / 10),
        ):
            actual = float(row[method + "_" + suffix])
            if not math.isfinite(actual) or abs(actual - expected) > 1e-10:
                raise ArithmeticError((method, row["qid"], suffix))
        if bool(row[method + "_ms"]) != bool(row["flat_ms"]):
            raise ValueError("Missing time")
    if int(row["used"]) != int(row["leaf_count"]) or int(row["tested"]) != 4 * int(
        row["used"]
    ):
        raise ValueError("Axis budget")
    if float(row["regret"]) > float(row["regret_bound"]) + 1e-5:
        raise ArithmeticError("Regret")
    for m in ("adaptive", "centroid", "contrast", "all", "uniform", "shuffled", "wide"):
        if int(row[m + "_fetched"]) != min(
            1024 if m == "wide" else 256, int(row["eligible_docs"])
        ):
            raise ValueError("Fetch budget")


def audit(stem: str) -> dict[str, Any]:
    meta = json.loads((OUT / f"{stem}.json").read_text())
    build = json.loads((OUT / f"{stem}-build.json").read_text())
    if not build["faiss"] or build["threads"] != 1:
        raise ValueError(build)
    with (OUT / f"{stem}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    qids = meta["qids"]
    expected = [(s, q) for s in (42, 43, 44) for q in qids]
    if [(int(r["seed"]), r["qid"]) for r in rows] != expected:
        raise ValueError("Incomplete seed panel")
    methods = [k.removesuffix("_ids") for k in rows[0] if k.endswith("_ids")]
    if len(methods) != 13:
        raise ValueError(methods)
    for row in rows:
        validate(row, meta["docs"], meta["test"][row["qid"]], methods)
    timed = [r for r in rows if r["flat_ms"]]
    sample = np.random.default_rng(2026).choice(len(qids), 128, replace=False)
    if (
        len(timed) != 128
        or any(r["seed"] != "42" for r in timed)
        or {r["qid"] for r in timed} != {qids[j] for j in sample}
    ):
        raise ValueError("Time sample differs")

    def values(key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in rows]).reshape(3, -1)

    stats = {}
    for m in methods:
        latency = [float(r[m + "_ms"]) for r in timed]
        if not all(t > 0 and math.isfinite(t) for t in latency):
            raise ValueError("Invalid timing")
        stats[m] = {
            "ndcg": float(values(m + "_ndcg").mean()),
            "recall": float(values(m + "_recall").mean()),
            "overlap": float(values(m + "_overlap").mean()),
            "exact": sum(r[m + "_ids"] == r["flat_ids"] for r in rows),
            "p50_ms": float(np.median(latency)),
            "p95_ms": float(np.quantile(latency, 0.95)),
        }
        if m + "_gain" in rows[0]:
            stats[m]["explained"] = float(
                values(m + "_gain").sum() / values("energy").sum()
            )
    comparisons = {}
    for a, b in (
        ("adaptive", "centroid"),
        ("adaptive", "beam8"),
        ("adaptive", "uniform"),
        ("adaptive", "shuffled"),
        ("adaptive", "all"),
        ("adaptive", "flat"),
        ("adaptive", "ann128"),
        ("contrast", "adaptive"),
        ("contrast", "flat"),
        ("wide", "beam32"),
    ):
        comparisons[a + "_vs_" + b] = {
            metric: compare(values(a + "_" + metric) - values(b + "_" + metric))
            for metric in ("ndcg", "recall", "overlap")
        }
    diagnostics = {
        k: float(values(k).mean())
        for k in (
            "eligible_docs",
            "postings",
            "leaf_count",
            "tested",
            "used",
            "beam8_postings",
            "beam32_postings",
            "adaptive_fetched",
            "wide_fetched",
            "root_overlap",
            "local_overlap",
            "regret",
            "regret_bound",
        )
    }
    diagnostics["max_regret"] = float(values("regret").max())
    return {
        "documents": len(meta["docs"]),
        "queries": len(qids),
        "rows": len(rows),
        "lists": len(rows) * len(methods),
        "timed": len(timed),
        "methods": stats,
        "comparisons": comparisons,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    report = {}
    for d in (768, 1024):
        for name in NAMES:
            dataset = f"{d}-{name}"
            report[dataset] = audit(dataset)
            print("AUDITED", dataset, report[dataset]["lists"], flush=True)
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("AUDIT_DONE")
