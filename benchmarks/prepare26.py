import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from benchmarks.corpora22 import TARGETS, encode, target
from benchmarks.prepare24 import MODELS
from benchmarks.run_track21 import REVISIONS, Corpus, Qrels, load
from ht_mem import TopKLoRAEncoder

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK26_OUT"])
LIMIT = "215834026c13176e520b3bc9d0a055099537ef99"


def limit() -> Corpus:
    def rows(name: str) -> list[dict[str, str]]:
        source = hf_hub_download(
            "orionweller/LIMIT",
            name + ".jsonl",
            revision=LIMIT,
            repo_type="dataset",
        )
        return [json.loads(row) for row in Path(source).read_text().splitlines()]

    docs = {r["_id"]: r["text"] for r in rows("corpus")}
    queries = {r["_id"]: r["text"] for r in rows("queries")}
    gold: Qrels = {}
    for row in rows("qrels"):
        gold.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    if (
        len(docs) != 50000
        or len(gold) != 1000
        or any(len(g) != 2 for g in gold.values())
    ):
        raise ValueError("Unexpected LIMIT data")
    return Corpus(docs, queries, {}, gold, 0)


def prepare(dim: int, names: list[str]) -> None:
    torch.set_num_threads(4)
    model, revision, digest = MODELS[dim]
    location = ROOT / model
    if not location.exists():
        snapshot_download(
            "BAAI/" + model,
            revision=revision,
            allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
            local_dir=location,
        )
    with (location / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Model hash mismatch")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = TopKLoRAEncoder(model_name=str(location), device=device)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in names:
        if name == "limit":
            data = limit()
            revisions = (LIMIT, LIMIT)
        elif name == "qampari":
            from benchmarks.qampari26 import DIGEST, qampari

            data = qampari()
            revisions = (DIGEST, DIGEST)
        else:
            data = load(name) if name in REVISIONS else target(name)
            revisions = (REVISIONS | TARGETS)[name]
        docs, qids = list(data.documents), sorted(data.test)
        if set(docs) & set(qids) or any(
            g.keys() - data.documents.keys() for g in data.test.values()
        ):
            raise ValueError("Unaligned documents")
        print("START", name, dim, len(docs), len(qids), flush=True)
        keys = encoder.encode_documents(
            list(data.documents.values()), max_len=256, batch_size=32
        )
        queries = encode(encoder, [data.queries[q] for q in qids])
        for matrix, n in ((keys, len(docs)), (queries, len(qids))):
            if matrix.shape != (n, dim) or not torch.isfinite(matrix).all():
                raise ArithmeticError((name, matrix.shape))
        stem = f"{dim}-{name}"
        torch.save((keys, queries), ROOT / f"{stem}.pt")
        meta = {
            "name": name,
            "dim": dim,
            "model": model,
            "revision": revision,
            "sha256": digest,
            "revisions": revisions,
            "device": str(device),
            "versions": {
                p: version(p) for p in ("torch", "numpy", "transformers", "faiss-cpu")
            },
            "docs": docs,
            "qids": qids,
            "test": data.test,
        }
        (OUT / f"{stem}.json").write_text(json.dumps(meta, allow_nan=False))
        print("READY", stem, flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]), sys.argv[2:])
