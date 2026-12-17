import hashlib
import json
import sys
from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

from benchmarks.prepare27 import OUT, ROOT
from benchmarks.routes27 import Query, encode, native
from ht_mem import HTMemEngine, MultiViewTreeHead, evaluate_rankings
from ht_mem.math_ops import zscore_np


def rank(scores: np.ndarray, ids: np.ndarray, k: int = 10) -> np.ndarray:
    values = scores[ids]
    threshold = np.partition(values, len(ids) - k)[-k]
    pool = ids[values >= threshold]
    return pool[np.lexsort((pool, -scores[pool]))[:k]]


@dataclass(frozen=True, slots=True)
class Row:
    qid: str
    gold: list[int]
    ranks: dict[str, list[int]]
    pools: dict[str, list[int]]
    metrics: dict[str, list[float]]

    def record(self, name: str, ids: np.ndarray, pool: str) -> None:
        found = ids.tolist()
        if len(set(found)) != 10 or len(found) != 10 or min(found) < 0:
            raise ValueError((name, found))
        scores = evaluate_rankings(
            {self.qid: list(map(str, found))},
            {self.qid: {str(i): 1 for i in self.gold}},
            (10,),
        )
        self.ranks[name] = found
        count, hits = self.pools[pool]
        self.metrics[name] = [
            scores["nDCG@10"],
            scores["Recall@10"],
            hits / len(self.gold),
            count,
        ]

    def candidates(self, name: str, ids: np.ndarray) -> None:
        self.pools[name] = [len(ids), int(np.isin(self.gold, ids).sum())]


def fixed(row: Row, query: Query, scores: dict[str, np.ndarray]) -> None:
    keys = query.engine.index.doc_keys_np
    if keys is None:
        raise ValueError("Missing keys")
    all_ids = np.arange(len(keys))
    tree = np.unique(query.postings(query.leaves(0.0)))
    rescue = np.unique(query.postings(query.leaves(0.25)))
    tree = tree[tree >= 0]
    rescue = rescue[rescue >= 0]
    short = rank(keys @ query.batch.cls[query.i].numpy(), all_ids, len(tree))
    for name, ids in (
        ("full", all_ids),
        ("tree", tree),
        ("rescue", rescue),
        ("short", short),
    ):
        row.candidates(name, ids)
        for mode, score in scores.items():
            row.record(f"{name}_{mode}", rank(score, ids), name)


def check_native(
    row: Row,
    query: Query,
    actual: dict[str, tuple[np.ndarray, np.ndarray]],
) -> float:
    error = 0.0
    for arm in ("00", "01", "10", "11") if "native11" in actual else ("00",):
        route = float(query.batch.route[query.i]) if arm[0] == "1" else 0.0
        score = float(query.batch.score[query.i]) if arm[1] == "1" else 0.0
        leaves = query.leaves(route)
        docs = np.unique(query.postings(leaves))
        pool = "route" + arm[0]
        row.candidates(pool, docs[docs >= 0])
        ids, vals = query.production(leaves, score)
        name = "native" + arm
        if name in actual:
            real_ids, real_scores = actual[name]
            np.testing.assert_array_equal(ids, real_ids, err_msg=name)
            error = max(error, float(np.abs(vals - real_scores).max()))
            if error > 1e-5:
                raise ArithmeticError((name, error))
        row.record(name, ids, pool)
    if row.pools["tree"] != row.pools["route0"]:
        raise ValueError("Inconsistent dense route")
    return error


@torch.no_grad()
def run(name: str) -> None:
    model = HTMemEngine.load(str(ROOT / f"{name}.pt"), device="cpu")
    meta = json.loads((OUT / "inputs.json").read_text())
    fit = json.loads((OUT / f"{name}-fit.json").read_text())
    idx = model.index
    if idx.leaf_doc_ids_np is None or idx.doc_keys_np is None:
        raise ValueError("Missing document embeddings")
    if hashlib.sha256(idx.leaf_doc_ids_np.tobytes()).hexdigest() != fit["tree"]:
        raise ValueError("Wrong tree")
    if not idx.has_sparse:
        model.attach_sparse_keys(sparse.load_npz(ROOT / "doc.npz"))
    head = model.text_model
    if not isinstance(head, MultiViewTreeHead):
        raise TypeError("Missing PolyTree")
    texts = json.loads((ROOT / "queries.json").read_text())[2]
    queries = sparse.csr_matrix(sparse.load_npz(ROOT / "test.npz"))
    if np.any(np.diff(queries.indptr) == 0):
        raise ValueError("Empty lexical query")
    if idx.doc_sparse_csr is None or idx.doc_scalpel_csr is None:
        raise ValueError("Missing sparse keys")
    raw = (queries @ idx.doc_sparse_csr.T.tocsr()).toarray()
    local = (queries @ idx.doc_scalpel_csr.T.tocsr()).toarray()
    keys = torch.from_numpy(idx.doc_keys_np)
    actual = native(model, texts, queries)
    rows = []
    with np.load(ROOT / "dense.npz") as frozen:
        baseline = frozen["q_test"] @ idx.doc_keys_np.T
    for start in range(0, len(texts), 32):
        group = texts[start : start + 32]
        batch = encode(model, group, queries[start : start + 32])
        for i in range(len(group)):
            j = start + i
            row = Row(meta["test"][j], meta["gold"][j], {}, {}, {})
            query = Query(model, head, batch, i, queries[j : j + 1].toarray().ravel())
            dense = head.score_single_cands(batch.views[i], keys).numpy()
            scores = {
                "dense": dense,
                "raw": 0.65 * zscore_np(dense) + 0.35 * zscore_np(raw[j]),
                "local": 0.65 * zscore_np(dense) + 0.35 * zscore_np(local[j]),
            }
            fixed(row, query, scores)
            err = check_native(
                row,
                query,
                {k: (ids[j], vals[j]) for k, (ids, vals) in actual.items()},
            )
            for key, values in (("bge", baseline[j]), ("kure", raw[j])):
                row.record(key, rank(values, np.arange(len(values))), "full")
            rows.append(
                {
                    "qid": row.qid,
                    "ranks": row.ranks,
                    "metrics": row.metrics,
                    "pools": row.pools,
                    "max_error": err,
                    "alpha": [float(batch.route[i]), float(batch.score[i])],
                }
            )
    (OUT / f"{name}-ranks.json").write_text(json.dumps(rows, allow_nan=False))
    print("SCORED", name, len(rows), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for stem in sys.argv[1:]:
        run(stem)
