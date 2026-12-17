import csv
import json
import re
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.block22 import OUT, SEEDS, backbone, partition
from benchmarks.limit_capacity import records
from ht_mem import TopKLoRAEncoder
from ht_mem.block_head import BlockKeys


def grams(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.casefold())
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def features(queries: list[str], docs: list[str]) -> torch.Tensor:
    columns = []
    for size in (1, 2, 3):
        corpus = [grams(d, size) for d in docs]
        freq = Counter(term for row in corpus for term in row)
        weights = {t: np.log((1 + len(docs)) / (1 + n)) for t, n in freq.items()}
        rows = []
        for q in queries:
            terms = grams(q, size)
            rows.append(
                [
                    [len(terms & d), sum(weights[t] for t in sorted(terms & d))]
                    for d in corpus
                ]
            )
        columns.append(torch.tensor(rows, dtype=torch.float64))
    return torch.cat(columns, dim=2)


def main() -> None:
    torch.set_num_threads(4)
    corpus = records("corpus")
    queries = records("queries")
    docs = [d["text"] for d in corpus]
    x = features([q["text"] for q in queries], docs)
    qids = {r["_id"]: i for i, r in enumerate(queries)}
    doc_ids = {r["_id"]: i for i, r in enumerate(corpus)}
    gold = torch.zeros(x.shape[:2], dtype=torch.float64)
    for row in records("qrels"):
        if int(row["score"]) > 0:
            gold[qids[row["query-id"]], doc_ids[row["corpus-id"]]] = 1
    order = np.random.default_rng(42).permutation(len(queries))
    fit, test = order[:800], order[800:]
    encoder = TopKLoRAEncoder(model_name=backbone(), device=torch.device("cpu"))
    keys = encoder.encode_documents(docs).double().numpy()
    u, s, _ = np.linalg.svd(keys - keys.mean(axis=0), full_matrices=False)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (OUT / "evidence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "arm", "qid", "strict", "gap", "max_error", "safe"])
        for seed in SEEDS:
            torch.manual_seed(seed)
            network = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 1))
            network.double()
            optimizer = torch.optim.AdamW(network.parameters(), lr=0.03)
            for _ in range(100):
                pred = network(x[fit]).squeeze(-1)
                loss = F.cross_entropy(pred, gold[fit] / 2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                evidence = network(x[test]).squeeze(-1)
            scores = {"ngram": x[test, :, 1::2].sum(-1), "neural": evidence}
            for dim in (4, 8, 16):
                v = F.normalize(torch.from_numpy(u[:, :dim] * s[:dim]).double())
                groups = partition(len(v), seed)
                for arm, group in (("flat", torch.zeros_like(groups)), ("b8", groups)):
                    scores[f"{arm}-{dim}"] = BlockKeys(v, group).project(evidence)
            for arm, score in scores.items():
                correct = gold[test].bool()
                low = score.masked_fill(~correct, torch.inf).amin(1)
                gap = low - score.masked_fill(correct, -torch.inf).amax(1)
                error = (evidence - score).abs().amax(1)
                top = evidence.topk(3).values
                safe = top[:, 1] - top[:, 2] > 2 * error + 1e-10
                if not torch.equal(
                    score[safe].topk(2).indices.sort().values,
                    evidence[safe].topk(2).indices.sort().values,
                ):
                    raise ArithmeticError("Projection changed a certified top pair")
                summary[f"{seed}/{arm}"] = {
                    "strict_pairs": int((gap > 1e-10).sum()),
                    "certified": int(safe.sum()),
                    "max_error": float(error.max()),
                }
                for i, q in enumerate(test):
                    writer.writerow(
                        [
                            seed,
                            arm,
                            queries[q]["_id"],
                            int(gap[i] > 1e-10),
                            float(gap[i]),
                            float(error[i]),
                            int(safe[i]),
                        ]
                    )
    (OUT / "evidence.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("EVIDENCE_OK", len(summary))


if __name__ == "__main__":
    main()
