import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import snapshot_download

from benchmarks.corpora22 import TARGETS, Domain, target
from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import REVISIONS, SEEDS, load
from benchmarks.transfer22 import views
from ht_mem import HTMemConfig, HTMemEngine, TopKLoRAEncoder

MODELS = {
    768: (
        "bge-base-en-v1.5",
        "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
    ),
    1024: (
        "bge-large-en-v1.5",
        "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
        "45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7",
    ),
}


def prepare(dim: int) -> None:
    torch.set_num_threads(4)
    name, revision, digest = MODELS[dim]
    root = Path(os.environ["RUN_TMP"])
    out = Path(os.environ["TRACK24_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    model = root / name
    if not model.exists():
        snapshot_download(
            f"BAAI/{name}",
            revision=revision,
            allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
            local_dir=model,
        )
    with (model / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected model weights")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = TopKLoRAEncoder(model_name=str(model), device=device)
    domains = []
    encoding_seconds = {}
    for dataset in NAMES:
        data = load(dataset) if dataset == "scifact" else target(dataset)
        start = perf_counter()
        domain = Domain.build(dataset, data, encoder)
        encoding_seconds[dataset] = perf_counter() - start
        if set(domain.qids) & set(domain.doc_ids):
            raise ValueError("Self retrieval needs explicit exclusion")
        for rows in (domain.keys, domain.queries):
            if rows.shape[1] != dim or not torch.isfinite(rows).all():
                raise ValueError((name, rows.shape))
        if any(gold.keys() - data.documents.keys() for gold in data.test.values()):
            raise ValueError("Missing gold documents")
        domains.append(domain)
        print("CORPUS", dim, dataset, len(domain.doc_ids), len(domain.qids), flush=True)
    del encoder
    source = domains[0]
    blocked = {
        " ".join(d.data.queries[q].casefold().split()) for d in domains for q in d.qids
    }
    train = sorted(
        q
        for q in source.data.train
        if " ".join(source.data.queries[q].casefold().split()) not in blocked
    )
    positions = {d: i for i, d in enumerate(source.doc_ids)}
    for domain in domains:
        torch.save(
            (
                domain.keys,
                domain.queries,
                domain.doc_ids,
                domain.qids,
                domain.data.test,
            ),
            root / f"{dim}-{domain.name}.pt",
        )
    training_seconds = {}
    for seed in SEEDS:
        start = perf_counter()
        cfg = HTMemConfig(
            backbone_name=str(model),
            device="cpu",
            seed=seed,
            partitioner="balanced_kmeans",
        )
        engine = HTMemEngine(cfg).fit_index(source.keys.numpy())
        engine.fit_text_e2e(
            [source.data.queries[q] for q in train],
            [[positions[d] for d in source.data.train[q]] for q in train],
            epochs=3,
            batch_size=32,
        )
        training_seconds[seed] = perf_counter() - start
        for domain in domains:
            head, y = views(engine, domain)
            if y.shape != (len(domain.qids), 32, dim) or not torch.isfinite(y).all():
                raise ValueError((domain.name, y.shape))
            torch.save(
                (y, head.log_poly_beta.detach()),
                root / f"{dim}-{domain.name}-{seed}.pt",
            )
            del head, y
        del engine
        print("TRAINED", dim, seed, len(train), flush=True)
    metadata = {
        "model": name,
        "revision": revision,
        "sha256": digest,
        "dimension": dim,
        "device": str(device),
        "training_device": "cpu",
        "train_qids": train,
        "seeds": SEEDS,
        "datasets": {n: (REVISIONS | TARGETS)[n] for n in NAMES},
        "prepare_seconds": encoding_seconds,
        "training_seconds": training_seconds,
        "versions": {
            p: version(p) for p in ("numpy", "torch", "transformers", "faiss-cpu")
        },
    }
    (out / f"input-{dim}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("DONE_INPUTS", dim)


if __name__ == "__main__":
    prepare(int(sys.argv[1]))
