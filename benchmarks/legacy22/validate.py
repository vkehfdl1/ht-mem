import argparse
import json
import os

import numpy as np

from ht_mem import assert_zero_leakage, evaluate_full_metrics, scores_to_rankings

from .bench_loaders import (
    load_herb_enterprise,
    load_hippocamp_multidomain,
    load_multihop_rag,
)
from .run_part_a_rag_corpora import load_corpus_bench


def _check_dense(name: str, arr: np.ndarray, expected_rows: int, expected_dim: int | None = None) -> dict[str, float | str | list[int]]:
    assert arr.ndim == 2, f"{name}: expected 2D array, got {arr.shape}"
    assert arr.shape[0] == expected_rows, f"{name}: rows {arr.shape[0]} != {expected_rows}"
    if expected_dim is not None:
        assert arr.shape[1] == expected_dim, f"{name}: dim {arr.shape[1]} != {expected_dim}"
    assert arr.dtype == np.float32, f"{name}: dtype {arr.dtype} != float32"
    assert np.isfinite(arr).all(), f"{name}: non-finite values"
    norms = np.linalg.norm(arr, axis=1)
    assert norms.min() > 0.98 and norms.max() < 1.02, f"{name}: norms out of unit range [{norms.min()}, {norms.max()}]"
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }


def _check_qrels(name: str, doc_ids: list[str], qids: list[str], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    doc_set = set(doc_ids)
    assert len(doc_set) == len(doc_ids), f"{name}: duplicate doc_ids"
    assert len(set(qids)) == len(qids), f"{name}: duplicate qids"
    total_pos = 0
    for qid in qids:
        assert qid in qrels and len(qrels[qid]) > 0, f"{name}: missing/empty qrels for {qid}"
        for did, rel in qrels[qid].items():
            assert did in doc_set, f"{name}: unresolved gold doc_id {did}"
            assert int(rel) > 0, f"{name}: non-positive relevance {rel}"
            total_pos += 1
    return {
        "n_queries": len(qids),
        "total_positives": total_pos,
        "mean_positives": round(total_pos / max(1, len(qids)), 3),
    }


def validate_all(data_root: str) -> None:
    os.environ["HTMEM_LEGACY_DATA_ROOT"] = data_root
    report: dict[str, dict[str, dict[str, object]]] = {"v4_suites": {}, "parity_suites": {}}

    d_ids, _, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_multihop_rag()
    assert_zero_leakage(tr_ids, tr_qs, te_ids, te_qs)
    z_mh = np.load(os.path.join(data_root, "track2_e2e_lora", "cache", "multihop_rag_bge_small.npz"))
    m_mh = evaluate_full_metrics(scores_to_rankings(z_mh["te_embs"] @ z_mh["doc_embs"].T, te_ids, d_ids, top_k=10), te_qr, ks=(10,))
    report["v4_suites"]["multihop_rag"] = {
        "n_docs": len(d_ids),
        "train": _check_qrels("mh_tr", d_ids, tr_ids, tr_qr),
        "test": _check_qrels("mh_te", d_ids, te_ids, te_qr),
        "doc_embs": _check_dense("mh_doc", z_mh["doc_embs"], len(d_ids), 384),
        "tr_embs": _check_dense("mh_tr", z_mh["tr_embs"], len(tr_ids), 384),
        "te_embs": _check_dense("mh_te", z_mh["te_embs"], len(te_ids), 384),
        "full_scan_ndcg10": round(float(m_mh["nDCG@10"]), 4),
    }

    d_ids, _, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_hippocamp_multidomain()
    assert_zero_leakage(tr_ids, tr_qs, te_ids, te_qs)
    z_hc = np.load(os.path.join(data_root, "track2_e2e_lora", "cache", "hippocamp_bge_small.npz"))
    m_hc = evaluate_full_metrics(scores_to_rankings(z_hc["te_embs"] @ z_hc["doc_embs"].T, te_ids, d_ids, top_k=10), te_qr, ks=(10,))
    report["v4_suites"]["hippocamp"] = {
        "n_docs": len(d_ids),
        "train": _check_qrels("hc_tr", d_ids, tr_ids, tr_qr),
        "test": _check_qrels("hc_te", d_ids, te_ids, te_qr),
        "doc_embs": _check_dense("hc_doc", z_hc["doc_embs"], len(d_ids), 384),
        "tr_embs": _check_dense("hc_tr", z_hc["tr_embs"], len(tr_ids), 384),
        "te_embs": _check_dense("hc_te", z_hc["te_embs"], len(te_ids), 384),
        "full_scan_ndcg10": round(float(m_hc["nDCG@10"]), 4),
    }

    d_ids, _d_txts, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_herb_enterprise()
    assert_zero_leakage(tr_ids, tr_qs, te_ids, te_qs)
    z_hb = np.load(os.path.join(data_root, "cache", "herb_38k_bge_small.npz"))
    m_hb = evaluate_full_metrics(scores_to_rankings(z_hb["te_embs"] @ z_hb["doc_embs"].T, te_ids, d_ids, top_k=10), te_qr, ks=(10,))
    report["v4_suites"]["herb_38k"] = {
        "n_docs": len(d_ids),
        "train": _check_qrels("herb_tr", d_ids, tr_ids, tr_qr),
        "test": _check_qrels("herb_te", d_ids, te_ids, te_qr),
        "doc_embs": _check_dense("herb_doc", z_hb["doc_embs"], len(d_ids), 384),
        "tr_embs": _check_dense("herb_tr", z_hb["tr_embs"], len(tr_ids), 384),
        "te_embs": _check_dense("herb_te", z_hb["te_embs"], len(te_ids), 384),
        "full_scan_ndcg10": round(float(m_hb["nDCG@10"]), 4),
    }

    z_fq = np.load(os.path.join(data_root, "cache", "fiqa_bge_small.npz"))
    report["v4_suites"]["fiqa_packed"] = {
        "doc_embs": _check_dense("fiqa_doc", z_fq["doc_embs"], 57638, 384),
        "test_q_embs": _check_dense("fiqa_te", z_fq["test_q_embs"], 648, 384),
    }

    for key in ("multihop_eg2", "legalbench_eg2", "herb_38k_bge", "fiqa_bge"):
        suite_dir = os.path.join(data_root, "parity", key)
        if not os.path.isdir(suite_dir):
            report["parity_suites"][key] = {"status": "missing"}
            continue
        cb = load_corpus_bench(key)
        sp = cb.splits[0]
        assert cb.doc_sparse.shape is not None and sp.te_sparse.shape is not None
        assert cb.doc_sparse.shape[0] == len(cb.doc_ids)
        assert sp.te_sparse.shape[0] == len(sp.te_qids)
        assert cb.doc_sparse.shape[1] == sp.te_sparse.shape[1]
        assert np.isfinite(cb.doc_sparse.data).all()
        assert np.isfinite(sp.te_sparse.data).all()
        m_dn = evaluate_full_metrics(scores_to_rankings(sp.te_embs @ cb.doc_embs.T, sp.te_qids, cb.doc_ids, top_k=10), sp.te_qrels, ks=(10,))
        report["parity_suites"][key] = {
            "n_docs": len(cb.doc_ids),
            "test": _check_qrels(f"parity_{key}", cb.doc_ids, sp.te_qids, sp.te_qrels),
            "doc_embs": _check_dense(f"parity_{key}_doc", cb.doc_embs, len(cb.doc_ids)),
            "te_embs": _check_dense(f"parity_{key}_te", sp.te_embs, len(sp.te_qids), cb.doc_embs.shape[1]),
            "doc_sparse": {
                "shape": list(cb.doc_sparse.shape),
                "nnz": int(cb.doc_sparse.nnz),
                "mean_nnz": round(float(cb.doc_sparse.nnz) / max(1, cb.doc_sparse.shape[0]), 2),
            },
            "te_sparse": {
                "shape": list(sp.te_sparse.shape),
                "nnz": int(sp.te_sparse.nnz),
                "mean_nnz": round(float(sp.te_sparse.nnz) / max(1, sp.te_sparse.shape[0]), 2),
            },
            "full_scan_dense_ndcg10": round(float(m_dn["nDCG@10"]), 4),
        }

    out_path = os.path.join(data_root, "validation_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    args = parser.parse_args()
    validate_all(args.data_root)


if __name__ == "__main__":
    main()
