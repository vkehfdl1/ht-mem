import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import torch

from ht_mem import MultiViewTreeHead
from ht_mem.poly_screen import PolyScreen

TMP: Final = Path(os.environ["RUN_TMP"])
SOURCE: Final = "olmer/wiki_bge_small_en_embeddings"
REV: Final = "729e917050ea8dbec5dcda59ab86b637484d1553"
ARMS: Final = ("full", "fixed16", "screen", "grouped")
MODES: Final = ("natural", "paired")
N: Final = 1_000_000


def prepare(shards: int) -> list[str]:
    hashes = []
    for i in range(shards):
        path = TMP / "wiki" / f"emb_{i:03d}.npy"
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
        x = np.load(path, mmap_mode="r")
        if x.shape != (N, 384) or x.dtype != np.float32:
            raise ValueError(path)
        dest = TMP / f"double-{i}.npy"
        buf = np.lib.format.open_memmap(dest, mode="w+", dtype="float64", shape=x.shape)
        buf[:] = x
        buf.flush()
        del buf
    if len(set(hashes)) != shards:
        raise ValueError("Repeated input shard")
    return hashes


def top(scores: torch.Tensor, k: int) -> torch.Tensor:
    ids = torch.nonzero(scores >= scores.topk(k).values[-1]).flatten()
    return ids[scores[ids].argsort(descending=True, stable=True)[:k]]


@torch.no_grad()
def query(index: list[PolyScreen], y: torch.Tensor, arm: str) -> tuple[list[int], int]:
    head = index[0].head
    if arm in ("fixed16", "proxy16"):
        if arm == "fixed16":
            mean = y.mean(0)
            means = torch.cat([s.keys @ mean for s in index])
        else:
            a, b = y.reshape(2, 16, -1).mean(dim=1)
            beta = head.log_poly_beta.exp().clamp(1.0, 32.0).item()
            blocks = []
            for shard in index:
                right = shard.keys @ b
                diff = shard.keys @ a - right
                blocks.append(right + diff * torch.sigmoid(beta * diff))
            means = torch.cat(blocks)
        ids = top(means, 16).sort().values
        selected = torch.stack([index[j // N].keys[j % N] for j in ids.tolist()])
        return ids[top(head.score_single_cands(y, selected), 10)].tolist(), 16
    all_ids, all_scores = [], []
    candidates = 0
    for i, shard in enumerate(index):
        if arm == "full":
            scores = torch.cat(
                [head.score_single_cands(y, x) for x in shard.keys.split(16384)]
            )
            ids = top(scores, 10)
            all_scores.append(scores[ids])
            candidates += len(scores)
        else:
            method = shard.search if arm == "screen" else shard.search_grouped
            result = method(y)
            ids = result.ids
            all_scores.append(result.scores)
            candidates += result.candidates
        all_ids.append(ids + i * N)
    return torch.cat(all_ids)[top(torch.cat(all_scores), 10)].tolist(), candidates


def load_index(
    shards: int,
) -> tuple[list[PolyScreen], list[tuple[int, str, torch.Tensor, torch.Tensor]]]:
    torch.set_num_threads(4)
    head = MultiViewTreeHead(
        dim=384,
        root_protos=np.zeros((1, 1, 384)),
        root_proto_mask=np.ones((1, 1), dtype=bool),
        branch_summary=np.zeros((1, 384)),
        leaf_centroids=np.zeros((1, 1, 384)),
        leaf_valid_mask=np.ones((1, 1), dtype=bool),
    ).eval()
    inputs = []
    for i in range(12):
        for mode in MODES:
            views, log_beta = torch.load(TMP / f"{mode}-{i}.pt", weights_only=True)
            inputs.append((i, mode, views, log_beta))
    with torch.no_grad():
        head.log_poly_beta.copy_(inputs[0][3])
    index = []
    for i in range(shards):
        keys = np.load(TMP / f"double-{i}.npy", mmap_mode="c")
        index.append(PolyScreen(head, torch.from_numpy(keys), copy_keys=False))
    return index, inputs


def measure(shards: int, arm: str) -> None:
    index, inputs = load_index(shards)
    query(index, inputs[0][2], arm)
    rows = []
    for i, mode, y, beta in inputs:
        if not torch.equal(beta, inputs[0][3]):
            raise ValueError("Mixed checkpoints")
        start = perf_counter()
        ids, count = query(index, y, arm)
        elapsed = 1000 * (perf_counter() - start)
        rows.append(
            {"mode": mode, "i": i, "ids": ids, "ms": elapsed, "candidates": count}
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary: dict[str, int | dict[str, float]] = {
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024
    }
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        latency = [r["ms"] for r in group]
        summary[mode] = {
            "median_ms": float(np.median(latency)),
            "p95_ms": float(np.quantile(latency, 0.95)),
            "mean_candidates": float(np.mean([r["candidates"] for r in group])),
        }
    result = {"summary": summary, "rows": rows}
    (TMP / f"{shards}-{arm}.json").write_text(json.dumps(result))
    print(shards, arm, summary, flush=True)


def interleave(shards: int) -> None:
    index, inputs = load_index(shards)
    root = Path("docs/results/track22")
    prior = json.loads((root / f"scale{shards}.json").read_text())
    arms = (*ARMS, "proxy16")
    for arm in arms:
        query(index, inputs[0][2], arm)
    rows = []
    for pos, (i, mode, y, beta) in enumerate(inputs):
        if not torch.equal(beta, inputs[0][3]):
            raise ValueError("Mixed checkpoints")
        order = pos % len(arms)
        reference = prior["methods"]["full"]["rows"][pos]
        if (reference["i"], reference["mode"]) != (i, mode):
            raise ValueError("Query order changed")
        for arm in arms[order:] + arms[:order]:
            before = resource.getrusage(resource.RUSAGE_SELF)
            start = perf_counter()
            ids, count = query(index, y, arm)
            elapsed = 1000 * (perf_counter() - start)
            after = resource.getrusage(resource.RUSAGE_SELF)
            if arm in ARMS and ids != prior["methods"][arm]["rows"][pos]["ids"]:
                raise ArithmeticError((i, mode, arm))
            rows.append(
                {
                    "i": i,
                    "mode": mode,
                    "arm": arm,
                    "ids": ids,
                    "exact": ids == reference["ids"],
                    "candidates": count,
                    "ms": elapsed,
                    "major_faults": after.ru_majflt - before.ru_majflt,
                    "minor_faults": after.ru_minflt - before.ru_minflt,
                }
            )
    out = root / f"interleaved{shards}.json"
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("INTERLEAVED_OK", shards * N)


def main(shards: int) -> None:
    hashes = prepare(shards)
    methods = {}
    for arm in ARMS:
        subprocess.run(
            [sys.executable, __file__, str(shards), arm], check=True, timeout=1800
        )
        methods[arm] = json.loads((TMP / f"{shards}-{arm}.json").read_text())
    for arm, result in methods.items():
        for mode in MODES:
            pairs = zip(methods["full"]["rows"], result["rows"], strict=True)
            matches = sum(
                a["ids"] == b["ids"] and a["i"] == b["i"] and b["mode"] == mode
                for a, b in pairs
                if a["mode"] == mode
            )
            if arm != "fixed16" and matches != 12:
                raise ArithmeticError((arm, mode, matches))
            result["summary"][mode]["ordered_matches"] = matches
    report = {
        "dataset": SOURCE,
        "revision": REV,
        "sha256": hashes,
        "documents": N * shards,
        "dimension": 384,
        "index_bytes": N * shards * 384 * 8,
        "torch": torch.__version__,
        "methods": methods,
    }
    out = Path(f"docs/results/track22/scale{shards}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("SCALE_OK", shards * N)


if __name__ == "__main__":
    count = int(sys.argv[1])
    if count not in (1, 10):
        raise ValueError("Expected 1 or 10 shards")
    if len(sys.argv) == 2:
        main(count)
    elif sys.argv[2] == "--interleaved":
        interleave(count)
    elif sys.argv[2] in ARMS:
        measure(count, sys.argv[2])
    else:
        raise ValueError(sys.argv[2])
