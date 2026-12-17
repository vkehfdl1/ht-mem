import csv
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download

from ht_mem import HTMemConfig, HTMemEngine, MultiViewTreeHead, TopKLoRAEncoder
from ht_mem.metrics import assert_zero_leakage, evaluate_rankings
from ht_mem.neural_modules import build_content_mask
from ht_mem.poly_screen import PolyScreen

REVISIONS: Final = {
    "scifact": (
        "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    ),
    "nfcorpus": (
        "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
    ),
}
MODEL_REV: Final = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SEEDS: Final = (42, 43, 44)
OUTPUT: Final = Path("docs/results/track21")
Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True, slots=True)
class Corpus:
    documents: dict[str, str]
    queries: dict[str, str]
    train: Qrels
    test: Qrels
    removed: int


def load(name: str) -> Corpus:
    data_rev, labels_rev = REVISIONS[name]

    def texts(split: str) -> dict[str, str]:
        path = hf_hub_download(
            f"BeIR/{name}",
            f"{split}/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=data_rev,
        )
        table = pq.read_table(path)
        rows = {
            str(r["_id"]): f"{r['title'] or ''} {r['text']}".strip()
            for r in table.to_pylist()
        }
        if len(rows) != len(table):
            raise ValueError("Duplicate record IDs")
        return rows

    documents, queries = texts("corpus"), texts("queries")

    def qrels(split: str) -> Qrels:
        path = hf_hub_download(
            f"BeIR/{name}-qrels",
            f"{split}.tsv",
            repo_type="dataset",
            revision=labels_rev,
        )
        result: Qrels = {}
        with Path(path).open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                q, d, grade = row["query-id"], row["corpus-id"], int(row["score"])
                if q not in queries or d not in documents:
                    raise ValueError("Unresolved judgment")
                if grade > 0:
                    result.setdefault(q, {})[d] = grade
        return result

    train, test = qrels("train"), qrels("test")
    blocked = {" ".join(queries[q].casefold().split()) for q in test}
    clean = {
        q: labels
        for q, labels in train.items()
        if q not in test and " ".join(queries[q].casefold().split()) not in blocked
    }
    assert_zero_leakage(
        list(clean), [queries[q] for q in clean], list(test), [queries[q] for q in test]
    )
    return Corpus(documents, queries, clean, test, len(train) - len(clean))


@torch.no_grad()
def audit(engine: HTMemEngine, data: Corpus) -> list[dict[str, str | float]]:
    head, encoder = engine.text_model, engine.lora_encoder
    keys = engine.index.doc_keys_np
    if not isinstance(head, MultiViewTreeHead) or encoder is None or keys is None:
        raise RuntimeError("Expected fitted PolyTree")
    screen = PolyScreen(head, torch.from_numpy(keys))
    doc_ids = list(data.documents)
    qids = sorted(data.test)
    queries = [data.queries[q] for q in qids]
    tree, _, active = engine.search_text_batch(
        queries, beam_branches=4, beam_leaves=8, top_k=10
    )
    rows: list[dict[str, str | float]] = []
    for start in range(0, len(qids), 32):
        tokens, cls, mask = encoder.forward_texts(queries[start : start + 32])
        content = build_content_mask(mask, prefix_tokens=encoder.prefix_tokens)
        batch = head.encode_views(torch.nn.functional.normalize(cls), tokens, content)
        if not isinstance(batch, torch.Tensor):
            raise TypeError("Expected query views")
        for i, y in enumerate(batch.double(), start):
            qid = qids[i]
            result = screen.search(y)
            full = head.score_single_cands(y, screen.keys)
            truth = torch.argsort(full, descending=True, stable=True)[:10]
            means = screen.keys @ y.mean(0)
            lift = full - means
            if lift.min() < -1e-10 or lift.max() > result.width + 1e-10:
                raise ArithmeticError(f"Bound violation: {qid}")
            if not torch.equal(truth, result.ids):
                raise ArithmeticError(f"Ordered top-10 mismatch: {qid}")
            order = torch.argsort(means, descending=True, stable=True)
            shortlist = order[:16].sort().values
            fixed = shortlist[
                full[shortlist].argsort(descending=True, stable=True)[:10]
            ]
            cutoff = means[order[9]]
            row: dict[str, str | float] = {
                "qid": qid,
                "radius": result.radius,
                "width": result.width,
                "max_lift": lift.max().item(),
                "candidates": result.candidates,
                "radius_candidates": (means >= cutoff - result.radius).sum().item(),
                "tree_active_pct": active,
            }
            for method, ids in (
                ("full", truth),
                ("screen", result.ids),
                ("mean", order[:10]),
                ("fixed16", fixed),
                ("tree", torch.as_tensor(tree[i])),
            ):
                ranking = [doc_ids[int(j)] for j in ids]
                row[method] = evaluate_rankings(
                    {qid: ranking}, {qid: data.test[qid]}, ks=(10,)
                )["nDCG@10"]
                row[method + "_exact"] = int(torch.equal(ids, truth))
                row[method + "_overlap"] = (
                    len(set(ids.tolist()) & set(truth.tolist())) / 10
                )
            rows.append(row)
    return rows


def summarize(
    runs: list[list[dict[str, str | float]]],
) -> dict[str, float | list[float]]:
    def values(key: str) -> np.ndarray:
        return np.array([[float(r[key]) for r in run] for run in runs])

    stats: dict[str, float | list[float]] = {
        key: float(values(key).mean()) for key in runs[0][0] if key != "qid"
    }
    stats["p95_candidates"] = float(np.quantile(values("candidates"), 0.95))
    stats["max_candidates"] = float(values("candidates").max())
    rng = np.random.default_rng(2026)
    n = len(runs[0])
    draws = rng.integers(n, size=(10000, n))
    for key in ("mean", "fixed16", "tree"):
        diff = (values("full") - values(key)).mean(axis=0)
        stats["full_minus_" + key + "_ci95"] = np.quantile(
            diff[draws].mean(axis=1), [0.025, 0.975]
        ).tolist()
    return stats


def main() -> None:
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = snapshot_download(
        "BAAI/bge-small-en-v1.5",
        revision=MODEL_REV,
        allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for name in REVISIONS:
        start = perf_counter()
        data = load(name)
        indices = {d: i for i, d in enumerate(data.documents)}
        train = sorted(data.train)
        print(name, len(indices), len(train), len(data.test), flush=True)
        encoder = TopKLoRAEncoder(model_name=model, device=device)
        docs = encoder.encode_documents(
            list(data.documents.values()), max_len=256, batch_size=32
        )
        runs: list[list[dict[str, str | float]]] = []
        for seed in SEEDS:
            config = HTMemConfig(
                backbone_name=model,
                device="cpu",
                seed=seed,
                partitioner="balanced_kmeans",
            )
            engine = HTMemEngine(config).fit_index(docs.numpy())
            _ = engine.fit_text_e2e(
                [data.queries[q] for q in train],
                [[indices[d] for d in data.train[q]] for q in train],
                epochs=3,
                batch_size=32,
            )
            rows = audit(engine, data)
            runs.append(rows)
            with (OUTPUT / f"{name}-{seed}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
            print(name, seed, round(perf_counter() - start, 2), flush=True)
        report = {
            "dataset": name,
            "revisions": REVISIONS[name],
            "model": MODEL_REV,
            "seeds": SEEDS,
            "documents": len(indices),
            "train": len(train),
            "removed": data.removed,
            "test": len(data.test),
            "document_device": str(device),
            "versions": {
                p: version(p) for p in ("torch", "numpy", "transformers", "pyarrow")
            },
            "seconds": round(perf_counter() - start, 2),
            "results": summarize(runs),
        }
        _ = (OUTPUT / f"{name}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
