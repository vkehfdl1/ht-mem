import hashlib
import json
import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from ht_mem.sparse_encoder import SpladeEncoder

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path(os.environ["TRACK27_OUT"])
HUB = Path.home() / ".cache/huggingface/hub"
BGE = (
    HUB
    / "models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
KURE = (
    HUB
    / "models--nlpai-lab--KURE-Sparse-nano/snapshots/4d68cc696984e3c342d959c659e94b48fbe16578"
)
HERB = HUB / "datasets--Salesforce--HERB"
REVISION = "a00bca08f9118e482e6de9951fdcb654fbed5343"
SEEDS = range(42, 47)


def prepare() -> None:
    OUT.mkdir(exist_ok=True)
    if (HERB / "refs/main").read_text().strip() != REVISION:
        raise ValueError("Expected pinned offline HERB snapshot")
    legacy = import_module("run_track17_phase1")
    if legacy.__file__ != str(ROOT / "benchmarks/run_track17_phase1.py"):
        raise ValueError("Expected archived data loader")
    herb = legacy.load_herb_dataset()
    groups = herb["herb_3a"]
    docs = herb["doc_ids"]
    texts = herb["doc_texts"]
    if [len(docs), *(len(groups[s][0]) for s in ("fit", "val", "test"))] != [
        38540,
        514,
        90,
        211,
    ]:
        raise ValueError("Unexpected split sizes")
    normalized = [
        {" ".join(q.casefold().split()) for q in groups[s][1]}
        for s in ("fit", "val", "test")
    ]
    if sum(map(len, normalized)) != len(set.union(*normalized)):
        raise ValueError("Normalized query overlap")
    fit, test = groups["fit"], groups["test"]
    if set.union(*map(set, fit[3])) & set.union(*map(set, test[3])):
        raise ValueError("Shared positive documents")
    meta = {
        "docs": docs,
        "fit": fit[0],
        "val": groups["val"][0],
        "test": test[0],
        "products": [q.split("_")[1] for q in test[0]],
        "gold": test[3],
        "revisions": [REVISION, BGE.name, KURE.name],
        "versions": {
            p: version(p)
            for p in ("numpy", "torch", "scipy", "transformers", "datasets")
        },
        "text_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
    }
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("INPUTS", len(docs), len(test[0]), device, flush=True)
    if sys.argv[1:] != ["sparse"]:
        (OUT / "inputs.json").write_text(json.dumps(meta))
        (ROOT / "queries.json").write_text(json.dumps([fit[1], fit[3], test[1]]))
        dense = legacy.encode_dense_cached(
            str(ROOT / "dense.npz"), texts, {"test": test[1]}, str(BGE), device, 32
        )
        if not all(np.isfinite(x).all() for x in dense.values()):
            raise ArithmeticError("Invalid dense inputs")
        print("DENSE_READY", dense["doc_embs"].shape, flush=True)
        return
    saved = json.loads((OUT / "inputs.json").read_text())
    saved["versions"] = meta["versions"]
    if saved != meta or json.loads((ROOT / "queries.json").read_text()) != [
        fit[1],
        fit[3],
        test[1],
    ]:
        raise ValueError("Dense and sparse input mismatch")
    (OUT / "sparse_versions.json").write_text(json.dumps(meta["versions"]))
    encoder = SpladeEncoder(str(KURE), device=str(device))
    for name, inputs in (("fit", fit[1]), ("test", test[1]), ("doc", texts)):
        matrix = encoder.encode_to_csr(
            inputs,
            is_query=name != "doc",
            max_length=256 if name == "doc" else 128,
            batch_size=32,
            top_k=256,
            min_val=0.01,
        )
        if not np.isfinite(matrix.data).all() or not matrix.nnz:
            raise ArithmeticError(name)
        sparse.save_npz(ROOT / f"{name}.npz", matrix)
        print("SPARSE_READY", name, matrix.shape, matrix.nnz, flush=True)
    print("DONE_INPUTS")


if __name__ == "__main__":
    prepare()
