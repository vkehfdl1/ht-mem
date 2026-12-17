import csv
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.corpora22 import TARGETS
from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import MODEL_REV, REVISIONS, SEEDS
from benchmarks.scale22 import top
from benchmarks.witness23 import obstruction
from ht_mem import MultiViewTreeHead
from ht_mem.metrics import evaluate_rankings
from ht_mem.packed_index import PackedHTMemIndex
from ht_mem.poly_tree_screen import PolyTreeScreen

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK23_OUT"])
K = 10


def build(keys: torch.Tensor) -> PolyTreeScreen:
    d = keys.shape[1]
    head = MultiViewTreeHead(
        dim=d,
        root_protos=np.zeros((1, 1, d)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, d)),
        leaf_centroids=np.zeros((1, 1, d)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
    ).eval()
    packed = PackedHTMemIndex(
        n_branches=32, seed=42, partitioner="balanced_kmeans", max_leaf_docs=32
    ).build(keys.float().numpy())
    return PolyTreeScreen(head, keys, packed)


def timed(
    index: PolyTreeScreen, y: torch.Tensor, reference: torch.Tensor, start: int
) -> dict[str, float]:
    keys = index.keys
    methods = {
        "full": lambda: top(index.head.score_single_cands(y, keys), K),
        "tree": lambda: index.search_tree(y, K).ids,
        "grouped": lambda: index.search_grouped(y, K).ids,
        "mean": lambda: top(keys @ y.mean(0), K),
    }
    times: dict[str, list[float]] = {key: [] for key in methods}
    names = list(methods)
    for repeat in range(4):
        shift = (start + repeat) % len(names)
        for key in names[shift:] + names[:shift]:
            method = methods[key]
            begin = perf_counter()
            ranked = method()
            times[key].append((perf_counter() - begin) * 1000)
            if key != "mean" and not torch.equal(ranked, reference):
                raise ArithmeticError((key, ranked, reference))
    return {key + "_ms": median(values) for key, values in times.items()}


@torch.no_grad()
def run(name: str, dim: int) -> None:
    data = torch.load(ROOT / f"{name}.pt", weights_only=True)
    doc_ids, qids = data["doc_ids"], data["qids"]
    raw = data["keys"].double()
    center = raw.mean(0)
    basis = None
    if dim != raw.shape[1]:
        _, _, vt = np.linalg.svd((raw - center).numpy(), full_matrices=False)
        basis = torch.from_numpy(vt[:dim].copy()).T

    def project(x: torch.Tensor) -> torch.Tensor:
        return normalize(x if basis is None else (x - center) @ basis, dim=-1)

    keys = project(raw)
    frozen = project(data["queries"].double())
    start = perf_counter()
    index = build(keys)
    seconds = perf_counter() - start
    prefix = f"{name}-{dim}"
    timed_ids = set(np.random.default_rng(2026).choice(len(qids), 128, replace=False))
    rows = []
    witnesses = []
    for seed in SEEDS:
        queries, beta = torch.load(ROOT / f"{name}-{seed}.pt", weights_only=True)
        index.head.log_poly_beta.copy_(beta)
        views = project(queries)
        for i, qid in enumerate(qids):
            j = (i + len(qids) // 2) % len(qids)
            for mode in ("natural", "paired"):
                pair = mode == "paired"
                y = torch.cat((views[i, :16], views[j, 16:])) if pair else views[i]
                gold = dict(data["gold"][qid])
                if pair:
                    for doc, grade in data["gold"][qids[j]].items():
                        gold[doc] = max(gold.get(doc, 0), grade)
                scores = index.head.score_single_cands(y, keys)
                reference = top(scores, K)
                result = index.search_tree(y, K)
                if not torch.equal(reference, result.ids):
                    raise ArithmeticError(
                        (name, dim, seed, i, mode, reference, result.ids)
                    )
                error = float((scores[reference] - result.scores).abs().max())
                if error > 1e-10:
                    raise ArithmeticError(error)
                times = {}
                if seed == 42 and i in timed_ids:
                    times = timed(index, y, reference, i)
                mean = top(keys @ y.mean(0), K)
                baseline = top(keys @ (frozen[i] + frozen[j] if pair else frozen[i]), K)
                gap = float(scores.topk(K + 1).values[-2:].diff().neg().item())
                witness = []
                realized = False
                if dim == 4 and gap > 1e-9:
                    witness, weights = obstruction(keys, top(scores, 96), K)
                    if witness:
                        witnesses.append(
                            {
                                "seed": seed,
                                "qid": qid,
                                "mode": mode,
                                "ids": witness,
                                "weights": weights,
                                "keys": keys[witness].tolist(),
                                "views": y.tolist(),
                                "beta": float(beta.exp().clamp(1, 32)),
                                "gap": gap,
                                "scores": scores[witness].tolist(),
                            }
                        )
                if dim == 384:
                    target = torch.linspace(1.01, 1.0, K, dtype=keys.dtype)
                    direction = torch.linalg.pinv(keys[reference]) @ target
                    linear = keys @ direction
                    best = top(linear, K + 1)
                    realized = torch.equal(best[:K], reference) and bool(
                        (linear[best].diff() < -1e-8).all()
                    )
                row = {
                    "seed": seed,
                    "qid": qid,
                    "mode": mode,
                    "second": qids[j] if pair else "",
                    "documents": result.documents,
                    "branches_kept": result.branches_kept,
                    "leaves_bounded": result.leaves_bounded,
                    "leaves_scored": result.leaves_scored,
                    "full_ids": " ".join(map(str, reference.tolist())),
                    "tree_ids": " ".join(map(str, result.ids.tolist())),
                    "error": error,
                    "gap": gap,
                    "nonflat": int(bool(witness)),
                    "linear_witness": int(realized),
                    "mean_exact": int(torch.equal(mean, reference)),
                    **times,
                }
                for label, order in (
                    ("full", reference),
                    ("mean", mean),
                    ("frozen", baseline),
                ):
                    ranking = [doc_ids[a] for a in order.tolist()]
                    row[label] = evaluate_rankings(
                        {qid: ranking}, {qid: gold}, ks=(10,)
                    )["nDCG@10"]
                rows.append(row)
        print(prefix, seed, len(rows), len(witnesses), flush=True)
    with (OUT / f"{prefix}.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "dataset": name,
        "revision": (REVISIONS | TARGETS)[name],
        "model": MODEL_REV,
        "train": len(data["train"]),
        "queries": len(qids),
        "documents": len(keys),
        "dim": dim,
        "build_s": seconds,
        "branches": len(index.branches.axes),
        "leaves": len(index.slots),
        "seeds": SEEDS,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "doc_ids": doc_ids,
    }
    (OUT / f"{prefix}.json").write_text(json.dumps(meta, allow_nan=False))
    if dim == 4:
        (OUT / f"{prefix}-witnesses.json").write_text(
            json.dumps(witnesses, allow_nan=False)
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for dimension in (4, 384):
        for dataset in NAMES:
            run(dataset, dimension)
    print("DONE")
