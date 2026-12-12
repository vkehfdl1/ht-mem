import json
import os
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy import sparse

REVISION = "4d68cc696984e3c342d959c659e94b48fbe16578"


def main() -> None:
    root = Path(os.environ["RUN_TMP"]) / "track17"
    original = import_module("run_track17_phase1")
    runner = root / "benchmarks/run_track17_phase1.py"
    if not original.__file__ or Path(original.__file__).resolve() != runner.resolve():
        raise RuntimeError("Expected the isolated Track 17 runner")
    model = (
        Path.home()
        / ".cache/huggingface/hub/models--nlpai-lab--KURE-Sparse-nano/snapshots"
        / REVISION
    )
    encoder = original.SpladeEncoder(str(model), device="mps")
    data = original.load_herb_dataset()
    ids, texts, gold, _ = data["herb_3a"]["test"]
    matrices = {}
    for name, inputs, is_query in (
        ("doc", data["doc_texts"], False),
        ("q_3a_test", texts, True),
    ):
        small = sparse.load_npz(
            root / "cache" / f"herb_kure_fulltext_{name}_sparse.npz"
        )
        order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
        chunks = []
        for start in range(0, len(order), 2048):
            path = root / "cache" / f"kure128_{name}_{start}.npz"
            if not path.exists():
                batches = []
                for offset in range(start, min(len(order), start + 2048), 128):
                    batch = encoder.encode_to_csr(
                        [inputs[i] for i in order[offset : offset + 128]],
                        is_query=is_query,
                        max_length=128 if is_query else 256,
                        batch_size=128,
                        top_k=256,
                        min_val=0.01,
                    )
                    batches.append(batch)
                    original.cleanup_torch_cache()
                sparse.save_npz(path, sparse.csr_matrix(sparse.vstack(batches)))
            chunks.append(sparse.load_npz(path))
            print(name, start, chunks[-1].shape, flush=True)
        stacked = sparse.csr_matrix(sparse.vstack(chunks))
        large = stacked[np.argsort(order)]
        matrices[name] = {32: small, 128: large}
    results = {}
    for db, docs in matrices["doc"].items():
        for qb, queries in matrices["q_3a_test"].items():
            scores = (queries @ docs.T).toarray()
            ranks = original.scores_to_rankings(scores, ids, data["doc_ids"], top_k=100)
            results[f"doc{db}_query{qb}"] = original.evaluate_full_metrics(
                ranks, gold, ks=(10, 20)
            )
    record = {
        "revision": REVISION,
        "queries": len(ids),
        "documents": len(data["doc_ids"]),
        "results": results,
    }
    out = Path("docs/results/track22/herb-sparse-batches.json")
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("HERB_BATCHES", results)


if __name__ == "__main__":
    main()
