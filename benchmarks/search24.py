import csv
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import SEEDS
from benchmarks.scale22 import top
from benchmarks.tree23 import build
from ht_mem.hnsw_backend import HNSWMultiViewIndex
from ht_mem.metrics import evaluate_rankings
from ht_mem.poly_tree_screen import PolyTreeScreen

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK24_OUT"])
K = 10
BUDGETS = {"ann32": (32, 64), "ann128": (128, 128), "ann512": (512, 512)}
METHODS = (
    "full",
    "full32",
    "tree",
    "screen",
    "grouped",
    "mean",
    "mean32",
    "fixed16",
    "frozen",
    "hnsw",
    *BUDGETS,
)
EXACT = ("tree", "screen", "grouped")


def search(
    method: str,
    index: PolyTreeScreen,
    graph: HNSWMultiViewIndex,
    views: torch.Tensor,
    frozen: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    keys = index.keys
    if method == "full":
        scores = index.head.score_single_cands(views, keys)
        return top(scores, K), len(keys), 0
    if method == "full32":
        scores = index.head.score_single_cands(
            views.float(), torch.from_numpy(graph.doc_keys_np)
        )
        return top(scores, K), len(keys), 0
    if method == "tree":
        tree = index.search_tree(views, K)
        return tree.ids, tree.documents, tree.branches_kept
    if method in ("screen", "grouped"):
        screen = index.search if method == "screen" else index.search_grouped
        result = screen(views, K)
        return result.ids, result.candidates, 0
    if method == "frozen":
        return top(keys @ frozen, K), 0, 0
    if method == "hnsw":
        ids, _ = graph.search_stage1(frozen.numpy(), k=K, ef_search=128)
        return torch.from_numpy(ids[0]).long(), 0, 0
    center = views.mean(0)
    if method == "mean":
        return top(keys @ center, K), 0, 0
    if method == "mean32":
        return top(torch.from_numpy(graph.doc_keys_np) @ center.float(), K), 0, 0
    if method == "fixed16":
        pool = top(keys @ center, 16)
    else:
        count, ef = BUDGETS[method]
        ids, _ = graph.search_stage1(center.numpy(), k=count, ef_search=ef)
        pool = torch.from_numpy(ids[0]).long()
        if (pool < 0).any():
            raise ArithmeticError("Incomplete HNSW shortlist")
    pool = pool.sort().values
    scores = index.head.score_single_cands(views, keys.index_select(0, pool))
    return pool[top(scores, K)], len(pool), 0


@torch.no_grad()
def run(dim: int, name: str) -> None:
    raw, frozen, docs, qids, test = torch.load(
        ROOT / f"{dim}-{name}.pt", weights_only=True
    )
    keys = normalize(raw.double())
    frozen = normalize(frozen.double())
    start = perf_counter()
    index = build(keys)
    tree_seconds = perf_counter() - start
    start = perf_counter()
    graph = HNSWMultiViewIndex(
        keys.float().numpy(), m=32, ef_construction=128, ef_search=128
    )
    graph_seconds = perf_counter() - start
    if not graph.uses_faiss:
        raise RuntimeError("FAISS HNSW required")
    sample = set(np.random.default_rng(2026).choice(len(qids), 128, replace=False))
    rng = np.random.default_rng(24)
    rows = []
    scale = {}
    for seed in SEEDS:
        queries, beta = torch.load(ROOT / f"{dim}-{name}-{seed}.pt", weights_only=True)
        index.head.log_poly_beta.copy_(beta)
        scale[seed] = float(beta.exp().clamp(1, 32))
        queries = normalize(queries, dim=-1)
        if seed == SEEDS[0]:
            for method in METHODS:
                search(method, index, graph, queries[0], frozen[0])
        for i, qid in enumerate(qids):
            j = (i + len(qids) // 2) % len(qids)
            for mode in ("natural", "paired"):
                y = queries[i]
                base = frozen[i]
                gold = dict(test[qid])
                if mode == "paired":
                    y = torch.cat((y[:16], queries[j, 16:]))
                    base = normalize(base + frozen[j], dim=0)
                    for doc, grade in test[qids[j]].items():
                        gold[doc] = max(gold.get(doc, 0), grade)
                timed = seed == SEEDS[0] and i in sample
                latency: dict[str, list[float]] = {m: [] for m in METHODS}
                predictions: dict[str, list[int]] = {}
                row: dict[str, str | float | int] = {
                    "qid": qid,
                    "second": qids[j] if mode == "paired" else "",
                    "seed": seed,
                    "mode": mode,
                }
                for _ in range(5 if timed else 1):
                    order = list(METHODS)
                    rng.shuffle(order)
                    for method in order:
                        start = perf_counter()
                        ids, count, branches = search(method, index, graph, y, base)
                        elapsed = (perf_counter() - start) * 1000
                        ranked = ids.tolist()
                        if method in predictions and ranked != predictions[method]:
                            raise ArithmeticError((method, qid, "unstable"))
                        predictions[method] = ranked
                        if timed:
                            latency[method].append(elapsed)
                        if method == "tree":
                            row["branches_kept"] = branches
                        if method in EXACT:
                            row[method + "_rescored"] = count
                for method in METHODS:
                    ranked = predictions[method]
                    if len(set(ranked)) != K or min(ranked) < 0:
                        raise ArithmeticError((method, seed, qid, ranked))
                    if method in EXACT and ranked != predictions["full"]:
                        raise ArithmeticError((method, seed, qid, mode, ranked))
                    row[method + "_ids"] = " ".join(map(str, ranked))
                    row[method + "_ms"] = median(latency[method]) if timed else ""
                    metric = evaluate_rankings(
                        {qid: [docs[a] for a in ranked]}, {qid: gold}, ks=(K,)
                    )
                    row[method + "_ndcg"] = metric["nDCG@10"]
                    row[method + "_recall"] = metric["Recall@10"]
                rows.append(row)
        print("EVALUATED", dim, name, seed, len(rows), flush=True)
    prefix = OUT / f"{dim}-{name}"
    meta = {
        "dim": dim,
        "name": name,
        "tree_seconds": tree_seconds,
        "graph_seconds": graph_seconds,
        "faiss": graph.uses_faiss,
        "threads": torch.get_num_threads(),
        "documents": len(keys),
        "queries": len(qids),
        "branches": len(index.branches.axes),
        "leaves": len(index.slots),
        "beta": scale,
        "doc_ids": docs,
        "test": test,
    }
    prefix.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False))
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for dataset in sys.argv[2:] or NAMES:
        run(int(sys.argv[1]), dataset)
    print("DONE_SEARCH", sys.argv[1])
