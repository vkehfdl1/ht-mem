import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from benchmarks.prepare23 import NAMES
from benchmarks.prepare24 import MODELS
from benchmarks.run_track21 import SEEDS, load
from benchmarks.trace25 import OUT, observe
from ht_mem import HTMemConfig, HTMemEngine, MultiViewTreeHead
from ht_mem.neural_modules import build_content_mask

ROOT = Path(os.environ["RUN_TMP"])


def linear_score(
    head: MultiViewTreeHead, views: torch.Tensor, keys: torch.Tensor
) -> torch.Tensor:
    return keys @ views.mean(0)


@torch.no_grad()
def predict(engine: HTMemEngine, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    head, encoder = engine.text_model, engine.lora_encoder
    if not isinstance(head, MultiViewTreeHead) or encoder is None:
        raise TypeError("Expected trained PolyTree")
    outputs = []
    for i in range(0, len(texts), 32):
        hidden, cls, mask = encoder.forward_texts(texts[i : i + 32])
        content = build_content_mask(mask, prefix_tokens=encoder.prefix_tokens)
        y = head.encode_views(normalize(cls), hidden, content)
        if not isinstance(y, torch.Tensor):
            raise TypeError("Expected view tensor")
        outputs.append(y)
    return torch.cat(outputs).double(), head.log_poly_beta.detach()


def train(dim: int, arm: str) -> None:
    from benchmarks.corpora22 import target

    if arm not in ("roles", "linear"):
        raise ValueError(arm)
    torch.set_num_threads(4)
    meta = json.loads((OUT / f"input-{dim}.json").read_text())
    train_ids = meta["train_qids"]
    data = {n: load(n) if n == "scifact" else target(n) for n in NAMES}
    source = data["scifact"]
    texts = [source.queries[q] for q in train_ids]
    keys, _, docs, _, _ = torch.load(ROOT / f"{dim}-scifact.pt", weights_only=True)
    if docs != list(source.documents) or keys.shape != (len(docs), dim):
        raise ValueError("Training key alignment")
    doc_map = {d: i for i, d in enumerate(docs)}
    labels = [[doc_map[d] for d in source.train[q]] for q in train_ids]
    trace = []
    for seed in SEEDS:
        config = HTMemConfig(
            backbone_name=str(ROOT / MODELS[dim][0]),
            device="cpu",
            seed=seed,
            partitioner="balanced_kmeans",
        )
        engine = HTMemEngine(config).fit_index(keys.numpy())
        control = (
            patch.object(MultiViewTreeHead, "score_single_cands", linear_score)
            if arm == "linear"
            else nullcontext()
        )
        start = perf_counter()
        with observe() as records, control:
            engine.fit_text_e2e(
                texts,
                labels,
                epochs=3,
                batch_size=32,
                specialization_weight=1.0 if arm == "roles" else 0.0,
            )
            elapsed = perf_counter() - start
            for name, corpus in data.items():
                queries = [corpus.queries[q] for q in sorted(corpus.test)]
                y, beta = predict(engine, queries)
                if y.shape != (len(queries), 32, dim) or not torch.isfinite(y).all():
                    raise ValueError((name, y.shape))
                torch.save((y, beta), ROOT / f"{dim}-{name}-{seed}-{arm}.pt")
        if len(records) != 1 or records[0].step != 78:
            raise ValueError("Training steps changed")
        trace.append(records[0].events)
        del engine
        print("TRAINED", dim, arm, seed, round(elapsed, 2), flush=True)
    (OUT / f"trace-{dim}-{arm}.json").write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for method in sys.argv[2:] or ["roles", "linear"]:
        train(int(sys.argv[1]), method)
