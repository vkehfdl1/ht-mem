import csv
import json
import math
import re
import sys
from collections import Counter

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.corpora22 import target
from benchmarks.evaluate25 import OUT, ROOT, geometry
from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import SEEDS, Corpus, load
from benchmarks.scale22 import top
from benchmarks.transfer22 import Row, paired
from ht_mem.metrics import evaluate_rankings
from ht_mem.tangent_views import residual_views, tangent_views

FRAMES = ("residual", "dense", "lexical")
CONTROLS = ("center", "terms", "expansion", "rrf")


def lexical_scores(data: Corpus) -> torch.Tensor:
    def terms(text: str) -> Counter[str]:
        return Counter(re.findall(r"\w+", text.casefold()))

    documents = [terms(text) for text in data.documents.values()]
    df = Counter(t for doc in documents for t in doc)
    idf = {t: math.log((len(documents) + 1) / (n + 1)) for t, n in df.items()}

    def weights(counts: Counter[str]) -> dict[str, float]:
        raw = {t: (1 + math.log(n)) * idf[t] for t, n in counts.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in raw.values()))
        return {t: v / norm for t, v in raw.items()} if norm else {}

    postings: dict[str, list[tuple[int, float]]] = {}
    for i, doc in enumerate(documents):
        for token, value in weights(doc).items():
            postings.setdefault(token, []).append((i, value))
    scores = np.zeros((len(data.test), len(documents)), dtype=np.float64)
    for j, q in enumerate(sorted(data.test)):
        for token, value in weights(terms(data.queries[q])).items():
            for i, weight in postings[token]:
                scores[j, i] += value * weight
    return torch.from_numpy(scores)


def rank_bonus(scores: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(descending=True, stable=True)
    return 1.0 / (61.0 + order.argsort().double())


@torch.no_grad()
def run(dim: int, name: str, restore: bool) -> dict[str, object]:
    data = load(name) if name == "scifact" else target(name)
    raw, _, docs, qids, gold = torch.load(ROOT / f"{dim}-{name}.pt", weights_only=True)
    if list(data.documents) != docs or sorted(data.test) != qids:
        raise ValueError("Mismatched corpus")
    keys = normalize(raw.double())
    sparse = lexical_scores(data)
    rows: list[Row] = []
    prefix = "restored" if restore else "frames"
    for seed in SEEDS:
        path = ROOT / f"{dim}-{name}-{seed}-roles.pt"
        y, _ = torch.load(path, weights_only=True)
        anchor = y
        if restore:
            anchor, _ = torch.load(ROOT / f"{dim}-{name}-{seed}.pt", weights_only=True)
        anchor = normalize(anchor, dim=-1)
        for qid, views, base, lex in zip(qids, y, anchor, sparse, strict=True):
            center = normalize(base.mean(0), dim=0)
            dense = keys @ center
            positive = lex > 0
            pivots = top(lex, 16)
            anchors = keys[pivots[positive[pivots]]]
            extension = anchors.mean(0) if len(anchors) else torch.zeros_like(center)
            scores = {
                "center": dense,
                "terms": lex,
                "expansion": keys @ (center + 0.25 * extension),
                "rrf": rank_bonus(dense) + positive * rank_bonus(lex),
            }
            row: Row = {"qid": qid, "seed": seed}
            for arm, (frame, pairs) in (
                ("residual", residual_views(center, views)),
                ("dense", tangent_views(center, keys[top(dense, 16)])),
                ("lexical", tangent_views(center, anchors)),
            ):
                direction = normalize(frame.mean(0), dim=0)
                if (direction - center).abs().max() > 1e-10:
                    raise ArithmeticError("Center changed")
                rank = geometry(frame)["rank"]
                if pairs == 16 and abs(rank - 16) > 1e-8:
                    raise ArithmeticError("Invalid tangent frame")
                row[arm + "_pairs"] = pairs
                row[arm + "_rank"] = rank
                dots = keys @ frame.T
                scores[arm] = (dots * (10 * dots).softmax(1)).sum(1)
            for method, values in scores.items():
                ids = top(values, 10).tolist()
                row[method + "_ids"] = " ".join(map(str, ids))
                result = evaluate_rankings(
                    {qid: [docs[i] for i in ids]}, {qid: gold[qid]}, ks=(10,)
                )
                row[method] = result["nDCG@10"]
                row[method + "_recall"] = result["Recall@10"]
            rows.append(row)
        print("FRAME", dim, name, seed, flush=True)
    with (OUT / f"{prefix}-{dim}-{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "rows": len(rows),
        "scores": {
            m: float(np.mean([float(r[m]) for r in rows])) for m in (*CONTROLS, *FRAMES)
        },
        "recall": {
            m: float(np.mean([float(r[m + "_recall"]) for r in rows]))
            for m in (*CONTROLS, *FRAMES)
        },
        "full_frames": {m: sum(r[m + "_pairs"] == 16 for r in rows) for m in FRAMES},
        "shifted": {
            m: sum(r[m + "_ids"] != r["center_ids"] for r in rows) for m in FRAMES
        },
        "minus_center": {m: paired(rows, m, "center") for m in FRAMES},
        "lexical_minus": {m: paired(rows, "lexical", m) for m in CONTROLS},
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    dimension = int(sys.argv[1])
    restored = "--restore" in sys.argv[2:]
    tag = "restored" if restored else "frames"
    summary = {n: run(dimension, n, restored) for n in NAMES}
    (OUT / f"{tag}-{dimension}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("FRAMES_DONE", dimension, tag)
