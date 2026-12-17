import csv
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmarks.run_track21 import SEEDS
from ht_mem.contrast_tree import ContrastRanking, ContrastTree, Policy
from ht_mem.hnsw_backend import HNSWMultiViewIndex
from ht_mem.math_ops import l2_normalize_np
from ht_mem.metrics import evaluate_rankings
from ht_mem.packed_index import PackedHTMemIndex

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK26_OUT"])
ARMS: dict[str, tuple[Policy, int, float]] = {
    "centroid": ("centroid", 256, 0.0),
    "uniform": ("uniform", 256, 0.0),
    "shuffled": ("shuffled", 256, 0.0),
    "adaptive": ("adaptive", 256, 0.0),
    "all": ("all", 256, 0.0),
    "contrast": ("adaptive", 256, 0.25),
    "wide": ("adaptive", 1024, 0.0),
}
GRAPH = {"ann32": 32, "ann128": 128, "ann512": 512}
BEAMS = {"beam8": 8, "beam32": 32}
METHODS = ("flat", *BEAMS, *GRAPH, *ARMS)


def top10(scores: np.ndarray) -> np.ndarray:
    cutoff = np.partition(scores, len(scores) - 10)[-10]
    ids = np.flatnonzero(scores >= cutoff)
    return ids[np.argsort(-scores[ids], kind="stable")[:10]]


def search(
    method: str,
    query: np.ndarray,
    tree: PackedHTMemIndex,
    index: ContrastTree,
    graph: HNSWMultiViewIndex,
) -> tuple[np.ndarray, ContrastRanking | float | None]:
    if method == "flat":
        return top10(index.keys @ l2_normalize_np(query)), None
    if method in GRAPH:
        ids, _ = graph.search_stage1(query, k=10, ef_search=GRAPH[method])
        return ids[0], None
    if method in BEAMS:
        ids, _, active = tree.search_packed_cold(
            query, beams=(8, BEAMS[method]), top_k=10
        )
        return ids[0], active * len(index.keys) / 100
    policy, budget, weight = ARMS[method]
    result = index.search(query, budget=budget, policy=policy, contrast=weight)
    return result.ids, result


def check_budget(
    keys: np.ndarray, query: np.ndarray, index: ContrastTree, result: ContrastRanking
) -> dict[str, float | int]:
    leaves = index.children[result.branches][index.child_mask[result.branches]]
    ids = index.ids[leaves]
    valid = ids >= 0
    routed = np.unique(ids[valid])
    exact = keys @ l2_normalize_np(query)
    local = routed[top10(exact[routed])]
    regret = float((exact[local] - exact[result.ids]).max())
    if regret > result.local_regret_bound + 1e-5:
        raise ArithmeticError("Local regret bound violated")
    centered = exact[ids] - (index.summary[leaves, 0] @ l2_normalize_np(query))[:, None]
    energy = float(np.square(centered[valid]).sum(dtype=np.float64))
    if result.gain > energy + 1e-4:
        raise ArithmeticError("Gain exceeds centered energy")
    return {
        "eligible_docs": len(routed),
        "leaf_count": len(leaves),
        "postings": result.postings,
        "tested": result.axes_tested,
        "used": result.axes_used,
        "energy": energy,
        "regret": max(0.0, regret),
        "regret_bound": result.local_regret_bound,
        "local_overlap": len(set(result.ids) & set(local)) / 10,
        "root_overlap": len(set(local) & set(top10(exact))) / 10,
    }


@torch.no_grad()
def run(stem: str) -> None:
    meta = json.loads((OUT / f"{stem}.json").read_text())
    docs, qids, test = meta["docs"], meta["qids"], meta["test"]
    keys, queries = torch.load(ROOT / f"{stem}.pt", weights_only=True)
    if keys.shape != (len(docs), meta["dim"]) or len(qids) != len(queries):
        raise ValueError(stem)
    started = perf_counter()
    graph = HNSWMultiViewIndex(keys.numpy(), m=32, ef_construction=128, ef_search=128)
    graph_s = perf_counter() - started
    if not graph.uses_faiss:
        raise RuntimeError("FAISS HNSW required")
    print("GRAPH", stem, graph_s, flush=True)
    rng = np.random.default_rng(26)
    sample = set(np.random.default_rng(2026).choice(len(qids), 128, replace=False))
    rows = []
    builds = []
    for seed in SEEDS:
        started = perf_counter()
        tree = PackedHTMemIndex(
            n_branches=32, max_leaf_docs=32, seed=seed, partitioner="balanced_kmeans"
        ).build(keys.numpy())
        elapsed = perf_counter() - started
        started = perf_counter()
        index = ContrastTree(tree)
        builds.append(
            {
                "seed": seed,
                "tree_s": elapsed,
                "geometry_s": perf_counter() - started,
                "extra_bytes": sum(
                    x.nbytes
                    for x in (
                        index.summary,
                        index.codes,
                        index.tail,
                        index.radius,
                        index.scales,
                    )
                ),
                "leaves": len(index.ids),
                "branches": len(index.roots),
                "max_slots": index.ids.shape[1],
            }
        )
        for method in METHODS:
            search(method, queries[0].numpy(), tree, index, graph)
        for i, (qid, query) in enumerate(zip(qids, queries.numpy(), strict=True)):
            row: dict[str, str | float | int] = {"seed": seed, "qid": qid}
            timed = seed == SEEDS[0] and i in sample
            ranks = {}
            results = {}
            timings: dict[str, list[float]] = {m: [] for m in METHODS}
            for _ in range(3 if timed else 1):
                order = list(METHODS)
                rng.shuffle(order)
                for method in order:
                    start = perf_counter()
                    ids, detail = search(method, query, tree, index, graph)
                    ms = 1000 * (perf_counter() - start)
                    if timed:
                        timings[method].append(ms)
                    found = ids.tolist()
                    if method in ranks and ranks[method] != found:
                        raise ArithmeticError((method, qid, "unstable"))
                    ranks[method] = found
                    if isinstance(detail, ContrastRanking):
                        results[method] = detail
                    elif detail is not None:
                        row[method + "_postings"] = round(detail)
            for method in METHODS:
                found = ranks[method]
                if len(set(found)) != 10 or min(found) < 0:
                    raise ArithmeticError((method, qid, found))
                metrics = evaluate_rankings(
                    {qid: [docs[j] for j in found]}, {qid: test[qid]}, ks=(10,)
                )
                row[method + "_ids"] = " ".join(map(str, found))
                row[method + "_ndcg"] = metrics["nDCG@10"]
                row[method + "_recall"] = metrics["Recall@10"]
                row[method + "_overlap"] = len(set(found) & set(ranks["flat"])) / 10
                row[method + "_ms"] = median(timings[method]) if timed else ""
            adaptive = results["adaptive"]
            row.update(check_budget(index.keys, query, index, adaptive))
            if not np.array_equal(results["contrast"].candidates, adaptive.candidates):
                raise ArithmeticError("Changed candidate set")
            for method, result in results.items():
                if not np.array_equal(adaptive.branches, result.branches):
                    raise ArithmeticError("Different root pools")
                if len(result.candidates) > ARMS[method][1]:
                    raise ArithmeticError("Key budget exceeded")
                if (
                    method in ("uniform", "shuffled")
                    and result.gain > adaptive.gain + 1e-6
                ):
                    raise ArithmeticError("Better equal-budget allocation")
                row[method + "_fetched"] = len(result.candidates)
                row[method + "_gain"] = result.gain
            rows.append(row)
        print("EVALUATED", stem, seed, len(rows), flush=True)
        del tree, index
    with (OUT / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT / f"{stem}-build.json").write_text(
        json.dumps(
            {
                "graph_s": graph_s,
                "faiss": graph.uses_faiss,
                "threads": torch.get_num_threads(),
                "trees": builds,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("FINISHED", stem, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for dataset in sys.argv[1:]:
        run(dataset)
