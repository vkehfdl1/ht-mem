import csv
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from benchmarks.prepare24 import MODELS
from ht_mem import TopKLoRAEncoder

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK28_OUT"])
HASHES = {
    "test.tsv": "10669ab7d526cb04f52079139fd88c3d467a0776441b046567f540582798982b",
    "corpus.parquet": "d76cea1b2304dbe67a1a54f7376a61de294976682a1d7d58d82de27141f3ba4a",
    "queries.parquet": "80bd564b1218a519ef0a396fa7b874941b7188d8240933e8d6fa867d7db59d6f",
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(path)


def prepare(dim: int) -> None:
    for filename, expected in HASHES.items():
        verify(ROOT / filename, expected)
    model, revision, digest = MODELS[dim]
    directory = ROOT / model
    verify(directory / "model.safetensors", digest)
    with (ROOT / "test.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    ids = sorted({r["corpus-id"] for r in rows})
    positions = {x: i for i, x in enumerate(ids)}
    grades = np.full((50, len(ids)), -1, dtype=np.int8)
    for row in rows:
        i = int(row["query-id"]) - 1
        grades[i, positions[row["corpus-id"]]] = int(row["score"])
    texts = {
        r["_id"]: f"{r['title'] or ''} {r['text'] or ''}".strip()
        for r in pq.read_table(ROOT / "corpus.parquet").to_pylist()
        if r["_id"] in positions
    }
    queries = {
        int(r["_id"]): r["text"]
        for r in pq.read_table(ROOT / "queries.parquet").to_pylist()
    }
    questions = [queries[i] for i in range(1, 51)]
    if len(set(questions)) != 50 or len(ids) != 35480 or len(texts) != len(ids):
        raise ValueError("Input alignment")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = TopKLoRAEncoder(model_name=str(directory), device=device)
    enc.set_lora_train_mode(False)
    OUT.mkdir(exist_ok=True)
    print("START", dim, device, flush=True)
    with torch.no_grad():
        hidden, cls, mask = enc.forward_texts(questions, max_len=128)
        keys = enc.encode_documents([texts[x] for x in ids], max_len=256, batch_size=32)
    if keys.shape != (len(ids), dim) or not torch.isfinite(keys).all():
        raise ArithmeticError(dim)
    torch.save(
        (keys, hidden.cpu(), cls.cpu(), mask.cpu(), enc.prefix_tokens),
        ROOT / f"encoded-{dim}.pt",
    )
    np.save(OUT / f"grades-{dim}.npy", grades)
    data = {
        "ids": ids,
        "questions": questions,
        "model": model,
        "revision": revision,
        "digest": digest,
        "sources": HASHES,
        "device": str(device),
        "key_sha256": hashlib.sha256(keys.numpy().tobytes()).hexdigest(),
        "versions": {
            p: version(p) for p in ("torch", "transformers", "numpy", "scipy")
        },
    }
    (OUT / f"input-{dim}.json").write_text(json.dumps(data))
    print("DONE_INPUT", dim, keys.shape, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    prepare(int(sys.argv[1]))
