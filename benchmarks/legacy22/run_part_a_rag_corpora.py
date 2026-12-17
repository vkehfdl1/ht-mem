import json
import os
from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True, slots=True)
class CorpusSplit:
    te_qids: list[str]
    te_qrels: dict[str, dict[str, int]]
    te_embs: np.ndarray
    te_sparse: sparse.csr_matrix


@dataclass(frozen=True, slots=True)
class CorpusBench:
    key: str
    doc_ids: list[str]
    doc_embs: np.ndarray
    doc_sparse: sparse.csr_matrix
    splits: list[CorpusSplit]


def _resolve_parity_root() -> str:
    env_root = os.environ.get("HTMEM_LEGACY_DATA_ROOT") or os.environ.get("HTMEM_BENCH_ROOT")
    if env_root and os.path.isdir(os.path.join(env_root, "parity")):
        return env_root
    raise FileNotFoundError("Set HTMEM_LEGACY_DATA_ROOT or HTMEM_BENCH_ROOT to the prepared legacy data root containing parity/.")


def load_corpus_bench(key: str) -> CorpusBench:
    root = _resolve_parity_root()
    suite_dir = os.path.join(root, "parity", key)
    if not os.path.isdir(suite_dir):
        raise FileNotFoundError(f"Prepared parity suite not found: {suite_dir}")

    with open(os.path.join(suite_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    dense = np.load(os.path.join(suite_dir, "dense.npz"))
    doc_embs = dense["doc_embs"].astype(np.float32, copy=False)
    te_embs = dense["te_embs"].astype(np.float32, copy=False)
    doc_sparse = sparse.load_npz(os.path.join(suite_dir, "doc_sparse.npz")).tocsr().astype(np.float32)
    te_sparse = sparse.load_npz(os.path.join(suite_dir, "te_sparse.npz")).tocsr().astype(np.float32)

    split = CorpusSplit(
        te_qids=meta["te_qids"],
        te_qrels=meta["te_qrels"],
        te_embs=te_embs,
        te_sparse=te_sparse,
    )
    return CorpusBench(
        key=key,
        doc_ids=meta["doc_ids"],
        doc_embs=doc_embs,
        doc_sparse=doc_sparse,
        splits=[split],
    )
