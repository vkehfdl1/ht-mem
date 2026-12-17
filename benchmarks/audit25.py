import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(os.environ["TRACK25_OUT"])
Row = dict[str, str]


def read_rows(path: Path) -> list[Row]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def validate(
    row: Row, docs: list[str], qrels: dict[str, int], counts: Counter[str]
) -> None:
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(
        d * (2**r - 1) for d, r in zip(discounts, sorted(qrels.values(), reverse=True))
    )
    for key, value in row.items():
        if not key.endswith("_ids"):
            continue
        arm = key.removesuffix("_ids")
        ids = [int(i) for i in value.split()]
        if len(ids) != 10 or len(set(ids)) != 10 or min(ids) < 0:
            raise ValueError((key, ids))
        grades = [qrels.get(docs[i], 0) for i in ids]
        gain = sum(d * (2**r - 1) for d, r in zip(discounts, grades, strict=True))
        recall = sum(r > 0 for r in grades) / len(qrels)
        if not (
            abs(gain / ideal - float(row[arm])) < 1e-12
            and abs(recall - float(row[arm + "_recall"])) < 1e-12
        ):
            raise ArithmeticError((arm, row["qid"]))
        counts[arm] += 1


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, object]:
    diff = a - b
    by_query = diff.mean(0)
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [rng.choice(by_query, (500, len(by_query))).mean(1) for _ in range(20)]
    )
    tail = 0.025 / 6
    return {
        "delta": float(by_query.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "six_cell_interval": np.quantile(means, [tail, 1 - tail]).tolist(),
        "per_seed": diff.mean(1).tolist(),
        "wins": int((by_query > 1e-12).sum()),
        "losses": int((by_query < -1e-12).sum()),
    }


def audit(dim: int, name: str, seeds: list[int]) -> dict[str, object]:
    stem = f"{dim}-{name}"
    meta = json.loads((OUT / f"{stem}.json").read_text())
    groups = [
        read_rows(OUT / f"{prefix}{stem}.csv")
        for prefix in ("", "frames-", "restored-")
    ]
    qids = sorted(meta["test"])
    expected = [(s, q) for s in seeds for q in qids]
    totals: Counter[str] = Counter()
    for rows in groups:
        if [(int(r["seed"]), r["qid"]) for r in rows] != expected:
            raise ArithmeticError(stem)
        for row in rows:
            validate(row, meta["docs"], meta["test"][row["qid"]], totals)
    if sum(totals.values()) != 20 * len(expected):
        raise ValueError(totals)
    for original, frame, restored in zip(*groups, strict=True):
        if (
            frame["center_ids"] != original["roles_mean_ids"]
            or restored["center_ids"] != original["baseline_mean_ids"]
            or frame["terms_ids"] != restored["terms_ids"]
        ):
            raise ArithmeticError((stem, original["qid"], "center or terms changed"))

    def scores(group: int, key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in groups[group]]).reshape(len(seeds), -1)

    result: dict[str, object] = {
        "queries": len(qids),
        "verified_lists": sum(totals.values()),
        "roles_vs_mean": compare(scores(0, "roles"), scores(0, "roles_mean")),
        "roles_vs_linear": compare(scores(0, "roles"), scores(0, "linear")),
        "roles_vs_original": compare(scores(0, "roles"), scores(0, "baseline")),
    }
    for group, prefix in ((1, "frames"), (2, "restored")):
        for arm in ("lexical", "residual", "dense"):
            for control in ("baseline", "linear", "frozen", "center", "expansion"):
                ref = group if control in ("center", "expansion") else 0
                result[f"{prefix}_{arm}_vs_{control}"] = compare(
                    scores(group, arm), scores(ref, control)
                )
    return result


def main() -> None:
    report = {}
    for d in (768, 1024):
        cfg = json.loads((OUT / f"input-{d}.json").read_text())
        for name in cfg["datasets"]:
            result = audit(d, name, cfg["seeds"])
            report[f"{d}-{name}"] = result
            print("VERIFIED", d, name, result["verified_lists"], flush=True)
    (OUT / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
