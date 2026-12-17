import math
import numpy as np


def evaluate_rankings(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    ks: tuple[int, ...] = (5, 10, 20, 100),
) -> dict[str, float]:
    ndcgs = {k: [] for k in ks}
    recalls = {k: [] for k in ks}
    mrr10 = []

    for qid, rel_map in qrels.items():
        pos_rel = {d: r for d, r in rel_map.items() if r > 0}
        if not pos_rel:
            continue
        ranked = rankings.get(qid, [])
        ideal_rels = sorted(pos_rel.values(), reverse=True)

        rr = 0.0
        for idx, doc_id in enumerate(ranked[:10]):
            if doc_id in pos_rel:
                rr = 1.0 / float(idx + 1)
                break
        mrr10.append(rr)

        for k in ks:
            dcg = 0.0
            hits = 0
            for idx, doc_id in enumerate(ranked[:k]):
                rel = pos_rel.get(doc_id, 0)
                if rel > 0:
                    dcg += (2.0**rel - 1.0) / math.log2(idx + 2.0)
                    hits += 1
            idcg = sum((2.0**r - 1.0) / math.log2(idx + 2.0) for idx, r in enumerate(ideal_rels[:k]))
            ndcgs[k].append(dcg / idcg if idcg > 0.0 else 0.0)
            recalls[k].append(hits / float(len(pos_rel)))

    out = {"MRR@10": float(np.mean(mrr10)) if mrr10 else 0.0}
    for k in ks:
        out[f"nDCG@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0
        out[f"Recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
    return out


def all_gold_recall_at_k(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> float:
    hits = []
    for qid, rels in qrels.items():
        pos = {d for d, r in rels.items() if r > 0}
        if not pos:
            continue
        top_k = set(rankings.get(qid, [])[:k])
        hits.append(1.0 if pos.issubset(top_k) else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def evaluate_full_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    ks: tuple[int, ...] = (5, 10, 20, 100),
) -> dict[str, float]:
    out = evaluate_rankings(rankings, qrels, ks=ks)
    out["AllGold@10"] = all_gold_recall_at_k(rankings, qrels, k=10)
    return out


def scores_to_rankings(
    score_matrix: np.ndarray,
    qids: list[str],
    doc_ids: list[str],
    top_k: int = 100,
) -> dict[str, list[str]]:
    n_docs = len(doc_ids)
    k = min(top_k, n_docs)
    rankings = {}
    for qi, qid in enumerate(qids):
        row = score_matrix[qi]
        if k < n_docs:
            cand = np.argpartition(-row, k - 1)[:k]
            cand = cand[np.argsort(-row[cand])]
        else:
            cand = np.argsort(-row)
        rankings[qid] = [doc_ids[int(di)] for di in cand]
    return rankings


def assert_zero_leakage(
    train_qids: list[str],
    train_texts: list[str],
    test_qids: list[str],
    test_texts: list[str],
    val_qids: list[str] | None = None,
    val_texts: list[str] | None = None,
):
    te_ids = set(test_qids)
    te_norm = {t.strip().lower() for t in test_texts}
    tr_ids = set(train_qids)
    tr_norm = {t.strip().lower() for t in train_texts}
    if tr_ids & te_ids:
        raise AssertionError(f"Query ID leakage between train and test: {len(tr_ids & te_ids)}")
    if tr_norm & te_norm:
        raise AssertionError(f"Query text leakage between train and test: {len(tr_norm & te_norm)}")
    if val_qids is not None and val_texts is not None:
        va_ids = set(val_qids)
        va_norm = {t.strip().lower() for t in val_texts}
        if va_ids & te_ids:
            raise AssertionError(f"Query ID leakage between val and test: {len(va_ids & te_ids)}")
        if va_norm & te_norm:
            raise AssertionError(f"Query text leakage between val and test: {len(va_norm & te_norm)}")
        if tr_ids & va_ids:
            raise AssertionError(f"Query ID overlap between train and val: {len(tr_ids & va_ids)}")
        if tr_norm & va_norm:
            raise AssertionError(f"Query text overlap between train and val: {len(tr_norm & va_norm)}")


def filter_leak_free(
    tr_qids: list[str],
    tr_qs: list[str],
    tr_embs: np.ndarray,
    tr_qrels: dict[str, dict[str, int]],
    te_qids: list[str],
    te_qs: list[str],
    doc_id_to_idx: dict[str, int],
) -> tuple[list[str], list[str], np.ndarray, list[list[int]], int]:
    te_id_set = set(te_qids)
    te_norm_set = {q.strip().lower() for q in te_qs}
    kept_qids = []
    kept_qs = []
    kept_idx = []
    kept_pos = []
    removed = 0
    for i, (qid, qtxt) in enumerate(zip(tr_qids, tr_qs)):
        if qid in te_id_set or qtxt.strip().lower() in te_norm_set:
            removed += 1
            continue
        pos = [doc_id_to_idx[d] for d, r in tr_qrels.get(qid, {}).items() if r > 0 and d in doc_id_to_idx]
        if not pos:
            continue
        kept_qids.append(qid)
        kept_qs.append(qtxt)
        kept_idx.append(i)
        kept_pos.append(pos)
    kept_embs = tr_embs[kept_idx] if kept_idx else np.zeros((0, tr_embs.shape[1]), dtype=np.float32)
    assert_zero_leakage(kept_qids, kept_qs, te_qids, te_qs)
    return kept_qids, kept_qs, kept_embs, kept_pos, removed
