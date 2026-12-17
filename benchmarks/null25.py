import csv
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.evaluate25 import OUT, ROOT
from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import SEEDS
from benchmarks.scale22 import top
from benchmarks.transfer22 import Row, paired
from ht_mem.metrics import evaluate_rankings
from ht_mem.tangent_views import residual_views, tangent_views


@torch.no_grad()
def run(dim: int, name: str) -> dict[str, object]:
    stem = f"{dim}-{name}"
    raw, _, docs, qids, gold = torch.load(ROOT / f"{stem}.pt", weights_only=True)
    keys = normalize(raw.double())
    with (OUT / f"restored-{stem}.csv").open() as stream:
        restored = {(int(r["seed"]), r["qid"]): r for r in csv.DictReader(stream)}
    rows: list[Row] = []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        anchor, _ = torch.load(ROOT / f"{stem}-{seed}.pt", weights_only=True)
        roles, _ = torch.load(ROOT / f"{stem}-{seed}-roles.pt", weights_only=True)
        centers = normalize(normalize(anchor, dim=-1).mean(1))
        for i, q in enumerate(qids):
            previous = restored[seed, q]
            j = (i + len(qids) // 2) % len(qids)
            row: Row = {
                "seed": seed,
                "qid": q,
                "other": qids[j],
                "center": float(previous["center"]),
                "aligned": float(previous["residual"]),
            }
            noise = torch.randn(16, dim, generator=rng, dtype=torch.float64)
            for control, (frame, pairs) in (
                ("shuffled", residual_views(centers[i], roles[j])),
                ("random", tangent_views(centers[i], noise)),
            ):
                dots = keys @ frame.T
                ids = top((dots * (10 * dots).softmax(1)).sum(1), 10).tolist()
                ranking = {q: [docs[k] for k in ids]}
                metrics = evaluate_rankings(ranking, {q: gold[q]}, ks=(10,))
                row[control] = metrics["nDCG@10"]
                row[control + "_recall"] = metrics["Recall@10"]
                row[control + "_pairs"] = pairs
                row[control + "_ids"] = " ".join(map(str, ids))
            rows.append(row)
    with (OUT / f"null-{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        arm: {
            "score": float(np.mean([float(r[arm]) for r in rows])),
            "full_frames": sum(r[arm + "_pairs"] == 16 for r in rows),
            "aligned_minus_control": paired(rows, "aligned", arm),
        }
        for arm in ("shuffled", "random")
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    dimension = int(sys.argv[1])
    report = {n: run(dimension, n) for n in NAMES}
    (OUT / f"null-{dimension}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("NULL_DONE", dimension)
