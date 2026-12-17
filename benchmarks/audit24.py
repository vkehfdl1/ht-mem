import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(os.environ["TRACK24_OUT"])
Row = dict[str, str]


def interval(values: list[float]) -> list[float]:
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [rng.choice(values, (500, len(values))).mean(1) for _ in range(20)]
    )
    return [float(np.mean(values)), *np.quantile(means, [0.025, 0.975]).tolist()]


def check(
    row: Row, meta: dict[str, Any], methods: list[str], counts: dict[str, int]
) -> None:
    gold = dict(meta["test"][row["qid"]])
    if row["second"]:
        for doc, grade in meta["test"][row["second"]].items():
            gold[doc] = max(gold.get(doc, 0), grade)
    discount = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(
        (2**grade - 1) * d
        for grade, d in zip(sorted(gold.values(), reverse=True), discount)
    )
    for method in methods:
        ranks = list(map(int, row[method + "_ids"].split()))
        if (
            len(ranks) != 10
            or len(set(ranks)) != 10
            or min(ranks) < 0
            or max(ranks) >= meta["documents"]
        ):
            raise ArithmeticError((row["qid"], method, ranks))
        grades = [gold.get(meta["doc_ids"][i], 0) for i in ranks]
        gain = sum((2**r - 1) * d for r, d in zip(grades, discount, strict=True))
        recall = sum(r > 0 for r in grades) / len(gold)
        if (
            abs(gain / ideal - float(row[method + "_ndcg"])) > 1e-12
            or abs(recall - float(row[method + "_recall"])) > 1e-12
        ):
            raise ArithmeticError((method, row["qid"], "judgments"))
        if row[method + "_ids"] == row["full_ids"]:
            counts[method] += 1
        elif method in ("tree", "screen", "grouped"):
            raise ArithmeticError((method, row["qid"], "exactness"))
    for method in ("tree", "screen", "grouped"):
        if not 10 <= int(row[method + "_rescored"]) <= meta["documents"]:
            raise ArithmeticError("Invalid count")


def summarize(
    rows: list[Row], meta: dict[str, Any], seeds: list[int], paired: bool
) -> dict[str, Any]:
    methods = [k.removesuffix("_ids") for k in rows[0] if k.endswith("_ids")]
    if len(methods) != 13 or not meta["faiss"] or meta["threads"] != 1:
        raise ValueError("Unexpected comparison")
    counts = dict.fromkeys(methods, 0)
    by_id: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        check(row, meta, methods, counts)
        by_id[row["qid"]].append(row)
    qids = sorted(meta["test"])
    if sorted(by_id) != qids or len(qids) != meta["queries"]:
        raise ValueError("Incomplete query set")
    for i, qid in enumerate(qids):
        panel = by_id[qid]
        second = qids[(i + len(qids) // 2) % len(qids)] if paired else ""
        if sorted(int(r["seed"]) for r in panel) != seeds or any(
            r["second"] != second for r in panel
        ):
            raise ValueError(qid)
    timed = [r for r in rows if r["full_ms"]]
    sample = np.random.default_rng(2026).choice(len(qids), 128, replace=False)
    if (
        len(timed) != 128
        or {r["qid"] for r in timed} != {qids[j] for j in sample}
        or any(r["seed"] != "42" for r in timed)
    ):
        raise ValueError("Incorrect timing population")
    stats: dict[str, Any] = {
        "rows": len(rows),
        "timed": len(timed),
        "branches_pruned": sum(
            int(r["branches_kept"]) < meta["branches"] for r in rows
        ),
        "queries_pruned": sum(
            int(r["tree_rescored"]) < meta["documents"] for r in rows
        ),
        "max_docs_skipped": max(
            meta["documents"] - int(r["tree_rescored"]) for r in rows
        ),
    }
    for method in methods:
        ms = [float(r[method + "_ms"]) for r in timed]
        if not all(math.isfinite(t) and t > 0 for t in ms):
            raise ValueError("Invalid wall time")
        ndcg = [float(r[method + "_ndcg"]) for r in rows]
        overlap = [
            len(set(r["full_ids"].split()) & set(r[method + "_ids"].split())) / 10
            for r in rows
        ]
        result: dict[str, Any] = {
            "ndcg": float(np.mean(ndcg)),
            "recall": float(np.mean([float(r[method + "_recall"]) for r in rows])),
            "exact": counts[method],
            "overlap": float(np.mean(overlap)),
            "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.quantile(ms, 0.95)),
        }
        if method in ("tree", "screen", "grouped"):
            rescored = [int(r[method + "_rescored"]) for r in rows]
            result["mean_rescored"] = float(np.mean(rescored))
            result["fraction"] = result["mean_rescored"] / meta["documents"]
        if not paired and method != "full":
            diffs = [
                float(
                    np.mean(
                        [
                            float(r["full_ndcg"]) - float(r[method + "_ndcg"])
                            for r in panel
                        ]
                    )
                )
                for panel in by_id.values()
            ]
            result["full_minus_method_ndcg"] = interval(diffs)
            result["full_minus_method_ms"] = interval(
                [float(r["full_ms"]) - t for r, t in zip(timed, ms, strict=True)]
            )
        stats[method] = result
    return stats


def main(dim: int) -> None:
    config = json.loads((OUT / f"input-{dim}.json").read_text())
    if config["dimension"] != dim or len(config["train_qids"]) != 807:
        raise ValueError("Unexpected model or training split")
    report = {}
    for name in config["datasets"]:
        prefix = OUT / f"{dim}-{name}"
        meta = json.loads(prefix.with_suffix(".json").read_text())
        if meta["dim"] != dim or meta["name"] != name:
            raise ValueError("Wrong corpus")
        with prefix.with_suffix(".csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for mode in ("natural", "paired"):
            panel = [r for r in rows if r["mode"] == mode]
            report[name + "/" + mode] = summarize(
                panel, meta, config["seeds"], mode == "paired"
            )
        print("AUDITED", dim, name, len(rows), flush=True)
    (OUT / f"summary-{dim}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
