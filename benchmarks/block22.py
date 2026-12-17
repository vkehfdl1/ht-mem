import csv
import json
from pathlib import Path
from typing import Final

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F

from benchmarks.limit_capacity import records
from benchmarks.run_track21 import MODEL_REV, SEEDS
from ht_mem import TopKLoRAEncoder, assert_zero_leakage
from ht_mem.block_head import BlockAffineHead, BlockKeys

OUT: Final = Path("docs/results/track22")


def backbone() -> str:
    return snapshot_download(
        "BAAI/bge-small-en-v1.5",
        revision=MODEL_REV,
        allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
    )


def train(
    index: BlockKeys,
    samples: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    *,
    epochs: int,
    temperature: float,
) -> BlockAffineHead:
    queries, labels = samples
    torch.manual_seed(seed)
    head = BlockAffineHead(queries.shape[1], index.packed.shape[2])
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    targets = labels / labels.sum(1, keepdim=True)
    for _ in range(epochs):
        for ids in torch.randperm(len(queries)).split(64):
            logits = head(queries[ids], index) / temperature
            loss = F.cross_entropy(logits, targets[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def partition(n: int, seed: int) -> torch.Tensor:
    groups = [np.random.default_rng(seed).permutation(n)]
    for _ in range(3):
        groups = [part for group in groups for part in np.array_split(group, 2)]
    group_ids = torch.empty(n, dtype=torch.long)
    for i, part in enumerate(groups):
        group_ids[part] = i
    return group_ids


def main() -> None:
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    docs = records("corpus")
    queries = records("queries")
    qids = {r["_id"]: i for i, r in enumerate(queries)}
    doc_ids = {r["_id"]: i for i, r in enumerate(docs)}
    gold = torch.zeros(len(qids), len(docs))
    for row in records("qrels"):
        if int(row["score"]) > 0:
            gold[qids[row["query-id"]], doc_ids[row["corpus-id"]]] = 1
    if not torch.all(gold.sum(1) == 2) or len(gold.unique(dim=0)) != len(queries):
        raise ValueError("Expected one unique pair per query")
    order = np.random.default_rng(42).permutation(len(queries))
    fit, test = order[:800], order[800:]
    assert_zero_leakage(
        [queries[i]["_id"] for i in fit],
        [queries[i]["text"] for i in fit],
        [queries[i]["_id"] for i in test],
        [queries[i]["text"] for i in test],
    )
    encoder = TopKLoRAEncoder(model_name=backbone(), device=torch.device("cpu"))
    vectors = encoder.encode_documents([d["text"] for d in docs]).double().numpy()
    q = encoder.forward_texts_frozen([r["text"] for r in queries])
    u, s, _ = np.linalg.svd(vectors - vectors.mean(axis=0), full_matrices=False)
    with Path("docs/results/track21/limit.csv").open() as stream:
        oracle = {r["qid"]: r for r in csv.DictReader(stream)}
    rows = []
    for dim in (4, 8, 16):
        keys = F.normalize(torch.from_numpy(u[:, :dim] * s[:dim]).float())
        for seed in SEEDS:
            groups = partition(len(keys), seed)
            for arm, labels in (("flat", torch.zeros_like(groups)), ("b8", groups)):
                index = BlockKeys(keys, labels)
                head = train(
                    index, (q[fit], gold[fit]), seed, epochs=50, temperature=0.1
                )
                with torch.no_grad():
                    scores = head(q, index)
                ids = scores.argsort(dim=1, descending=True, stable=True)
                hits = gold.gather(1, ids)
                positive = scores.masked_fill(gold == 0, torch.inf).amin(1)
                gap = positive - scores.masked_fill(gold == 1, -torch.inf).amax(1)
                field = f"d{dim}_flat" if arm == "flat" else f"d{dim}_b8_s{seed}"
                for split, idx in (("fit", fit), ("test", test)):
                    for i in idx:
                        qid = queries[i]["_id"]
                        possible = float(oracle[qid][field]) > 1e-7
                        if gap[i] > 1e-5 and not possible:
                            raise ArithmeticError("Check PCA and partition alignment")
                        rows.append(
                            (
                                dim,
                                seed,
                                arm,
                                split,
                                qid,
                                int(possible),
                                int(gap[i] > 0),
                                float(hits[i, :2].sum() / 2),
                                float(hits[i, :10].sum() / 2),
                            )
                        )
    with (OUT / "block.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["dim", "seed", "arm", "split", "qid", "oracle", "both", "r2", "r10"]
        )
        writer.writerows(rows)
    summary = {}
    for key in sorted({r[:4] for r in rows}):
        group = np.array([r[5:] for r in rows if r[:4] == key])
        summary["/".join(map(str, key))] = group.mean(0).tolist()
    (OUT / "block.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("BLOCK_OK", len(rows))


if __name__ == "__main__":
    main()
