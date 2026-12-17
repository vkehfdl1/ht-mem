import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import SEEDS
from benchmarks.scale22 import top
from benchmarks.transfer22 import Row, paired
from ht_mem import MultiViewTreeHead
from ht_mem.metrics import evaluate_rankings

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK25_OUT"])
ARMS = ("baseline", "linear", "roles")
METHODS = ("baseline", "baseline_mean", "linear", "roles", "roles_mean", "frozen")


def geometry(y: torch.Tensor) -> dict[str, float]:
    delta = y - y.mean(0)
    gram = delta @ delta.T
    trace = float(gram.trace())
    return {
        "cosine": 1.0 - trace / (len(y) - 1),
        "radius": float(delta.norm(dim=1).max()),
        "rank": trace**2 / float(gram.square().sum()) if trace > 1e-12 else 0.0,
    }


def summarize(rows: list[Row]) -> dict[str, object]:
    def values(key: str) -> np.ndarray:
        return np.array([float(row[key]) for row in rows])

    result: dict[str, object] = {
        "n": len(rows),
        "scores": {m: float(values(m).mean()) for m in METHODS},
        "recalls": {m: float(values(m + "_recall").mean()) for m in METHODS},
        "baseline_replayed": int(values("baseline_replayed").sum()),
    }
    for arm in ("baseline", "roles"):
        result[arm] = {
            "cosine": float(np.median(values(arm + "_cosine"))),
            "radius": float(np.median(values(arm + "_radius"))),
            "rank": float(np.median(values(arm + "_rank"))),
            "collapsed": int((values(arm + "_cosine") >= 0.99999).sum()),
            "changed": int(values(arm + "_changed").sum()),
            "changed_set": int(values(arm + "_changed_set").sum()),
        }
    for control in ("baseline", "linear", "roles_mean", "frozen"):
        diff = values("roles") - values(control)
        result["vs_" + control] = {
            "delta_ci": paired(rows, "roles", control),
            "positive": int((diff > 1e-12).sum()),
            "negative": int((diff < -1e-12).sum()),
            "per_seed": [float(diff[values("seed") == seed].mean()) for seed in SEEDS],
        }
    return result


@torch.no_grad()
def evaluate(dim: int, name: str) -> dict[str, object]:
    raw, frozen, docs, qids, test = torch.load(
        ROOT / f"{dim}-{name}.pt", weights_only=True
    )
    keys = normalize(raw.double())
    frozen = normalize(frozen.double())
    head = MultiViewTreeHead(
        dim=dim,
        root_protos=np.zeros((1, 1, dim)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, dim)),
        leaf_centroids=np.zeros((1, 1, dim)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
    ).eval()
    with (ROOT / "ht-mem-track24" / f"{dim}-{name}.csv").open() as stream:
        prior = {
            (int(r["seed"]), r["qid"]): r["full_ids"]
            for r in csv.DictReader(stream)
            if r["mode"] == "natural"
        }
    all_rows: list[Row] = []
    for seed in SEEDS:
        rows: list[Row] = [
            {
                "qid": q,
                "seed": seed,
                "frozen_ids": " ".join(map(str, top(keys @ x, 10).tolist())),
            }
            for q, x in zip(qids, frozen, strict=True)
        ]
        for arm in ARMS:
            suffix = "" if arm == "baseline" else "-" + arm
            tensor = ROOT / f"{dim}-{name}-{seed}{suffix}.pt"
            views, beta = torch.load(tensor, weights_only=True)
            head.log_poly_beta.copy_(beta)
            for row, y in zip(rows, normalize(views, dim=-1), strict=True):
                qid = str(row["qid"])
                mean = top(keys @ y.mean(0), 10).tolist()
                if arm == "linear":
                    row["linear_ids"] = " ".join(map(str, mean))
                    continue
                scores = head.score_single_cands(y, keys)
                ids = top(scores, 10).tolist()
                row[arm + "_ids"] = " ".join(map(str, ids))
                row[arm + "_mean_ids"] = " ".join(map(str, mean))
                row[arm + "_changed"] = int(ids != mean)
                row[arm + "_changed_set"] = int(set(ids) != set(mean))
                if arm == "baseline":
                    row["baseline_replayed"] = int(
                        row["baseline_ids"] == prior[seed, qid]
                    )
                for key, value in geometry(y).items():
                    row[arm + "_" + key] = value
        for row in rows:
            qid = str(row["qid"])
            for method in METHODS:
                ids = list(map(int, str(row[method + "_ids"]).split()))
                if len(set(ids)) != 10 or len(ids) != 10:
                    raise ArithmeticError((qid, method))
                metric = evaluate_rankings(
                    {qid: [docs[i] for i in ids]}, {qid: test[qid]}, ks=(10,)
                )
                row[method] = metric["nDCG@10"]
                row[method + "_recall"] = metric["Recall@10"]
        all_rows.extend(rows)
    prefix = OUT / f"{dim}-{name}"
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(all_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_rows)
    prefix.with_suffix(".json").write_text(
        json.dumps({"docs": docs, "test": test}, allow_nan=False)
    )
    return summarize(all_rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    dimension = int(sys.argv[1])
    report = {}
    for dataset in NAMES:
        report[dataset] = evaluate(dimension, dataset)
        print("EVALUATED", dimension, dataset, report[dataset]["scores"], flush=True)
    (OUT / f"summary-{dimension}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("EVAL_DONE", dimension)
