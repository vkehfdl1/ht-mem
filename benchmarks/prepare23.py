import os
from pathlib import Path

import torch

from benchmarks.block22 import backbone
from benchmarks.corpora22 import Domain, target
from benchmarks.run_track21 import SEEDS, load
from benchmarks.transfer22 import views
from ht_mem import HTMemConfig, HTMemEngine, TopKLoRAEncoder

NAMES = ("scifact", "nfcorpus", "scidocs")


def main() -> None:
    torch.set_num_threads(4)
    root = Path(os.environ["RUN_TMP"])
    model = backbone()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = TopKLoRAEncoder(model_name=model, device=device)
    source = Domain.build("scifact", load("scifact"), encoder)
    domains = [source, *(Domain.build(n, target(n), encoder) for n in NAMES[1:])]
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
        if set(domain.qids) & set(domain.doc_ids):
            raise ValueError("Self retrieval needs explicit exclusion")
        torch.save(
            {
                "keys": domain.keys,
                "queries": domain.queries,
                "doc_ids": domain.doc_ids,
                "qids": domain.qids,
                "gold": domain.data.test,
                "train": train,
            },
            root / f"{domain.name}.pt",
        )
    for seed in SEEDS:
        config = HTMemConfig(
            backbone_name=model, device="cpu", seed=seed, partitioner="balanced_kmeans"
        )
        engine = HTMemEngine(config).fit_index(source.keys.numpy())
        engine.fit_text_e2e(
            [source.data.queries[q] for q in train],
            [[positions[d] for d in source.data.train[q]] for q in train],
            epochs=3,
            batch_size=32,
        )
        for domain in domains:
            head, y = views(engine, domain)
            torch.save(
                (y, head.log_poly_beta.detach()), root / f"{domain.name}-{seed}.pt"
            )
        print("ENCODED", seed, len(train), flush=True)


if __name__ == "__main__":
    main()
