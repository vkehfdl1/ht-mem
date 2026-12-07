import argparse
import os
import sys
import time
import numpy as np
import torch
from ht_mem import (
    HTMemConfig,
    HTMemEngine,
    assert_zero_leakage,
    evaluate_full_metrics,
    filter_leak_free,
    l2_normalize_np,
    scores_to_rankings,
)


def split_train_val(c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(c_qids))
    val_n = max(20, int(0.15 * len(c_qids)))
    val_idx, fit_idx = perm[:val_n], perm[val_n:]
    fit_qids = [c_qids[int(i)] for i in fit_idx]
    fit_qs = [c_qs[int(i)] for i in fit_idx]
    fit_embs = c_embs[fit_idx]
    fit_pos = [c_pos[int(i)] for i in fit_idx]
    val_qids = [c_qids[int(i)] for i in val_idx]
    val_qs = [c_qs[int(i)] for i in val_idx]
    val_embs = c_embs[val_idx]
    val_pos = [c_pos[int(i)] for i in val_idx]
    val_qrels = {qid: tr_qrels[qid] for qid in val_qids}
    assert_zero_leakage(fit_qids, fit_qs, te_qids, te_qs, val_qids=val_qids, val_texts=val_qs)
    return fit_qids, fit_qs, fit_embs, fit_pos, val_qids, val_qs, val_embs, val_pos, val_qrels


def eval_vector_suite(
    title: str,
    doc_ids: list[str],
    doc_texts: list[str],
    tr_qids: list[str],
    tr_qs: list[str],
    tr_qrels: dict,
    te_qids: list[str],
    te_qs: list[str],
    te_qrels: dict,
    doc_embs: np.ndarray,
    tr_embs: np.ndarray,
    te_embs: np.ndarray,
    n_branches: int,
    max_leaf: int,
    beam_b: int,
    beam_l: int,
    soft_depth: int,
    extra_metric: str = "AllGold@10",
):
    doc_map = {d: i for i, d in enumerate(doc_ids)}
    c_qids, c_qs, c_embs, c_pos, removed = filter_leak_free(tr_qids, tr_qs, tr_embs, tr_qrels, te_qids, te_qs, doc_map)
    _, _, fit_embs, fit_pos, val_qids, val_qs, val_embs, val_pos, val_qrels = split_train_val(
        c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs
    )

    m_full = evaluate_full_metrics(scores_to_rankings(te_embs @ doc_embs.T, te_qids, doc_ids, top_k=100), te_qrels)
    cfg = HTMemConfig(
        depth=2,
        n_branches=n_branches,
        max_leaf_docs=max_leaf,
        soft_depth=soft_depth,
        use_lexical=True,
        seed=42,
    )
    t0 = time.time()
    eng = HTMemEngine(cfg).fit_index(doc_embs, doc_texts=doc_texts, compute_exact=True)
    eng.fit_vector_e2e(
        fit_embs,
        fit_pos,
        val_q_embs=val_embs,
        val_pos_lists=val_pos,
        val_q_texts=val_qs,
        val_qids=val_qids,
        doc_ids=doc_ids,
        val_qrels=val_qrels,
        beam_branches=beam_b,
        beam_leaves=beam_l,
        extra_metric=extra_metric,
        epochs=16,
        soft_epochs=24,
    )
    fit_s = time.time() - t0

    t_q = time.time()
    rankings = {}
    act_sum = 0.0
    for qi, qid in enumerate(te_qids):
        ids, _, act_p = eng.search(te_embs[qi], q_text=te_qs[qi], beam_branches=beam_b, beam_leaves=beam_l, top_k=100)
        rankings[qid] = [doc_ids[int(di)] for di in ids]
        act_sum += act_p
    q_ms = (time.time() - t_q) * 1000.0 / max(1, len(te_qids))
    act_avg = act_sum / max(1, len(te_qids))
    m_v4 = evaluate_full_metrics(rankings, te_qrels)

    probes = np.random.default_rng(42).choice(len(doc_ids), size=min(200, len(doc_ids)), replace=False)
    ex_id, ex_vec = eng.exact_pointing_r1(probes, beams=(beam_b, beam_l))

    print(
        f"[VectorE2E] {title:28s} | Full={m_full['nDCG@10']:.4f} -> v4={m_v4['nDCG@10']:.4f} "
        f"| MRR={m_v4['MRR@10']:.4f} | R@10={m_v4['Recall@10']:.4f} | {extra_metric}={m_v4[extra_metric]:.4f} "
        f"| Act={act_avg:4.1f}% | Lat={q_ms:4.2f}ms | ExR1={ex_id*100:.1f}%/{ex_vec*100:.1f}% | Fit={fit_s:.1f}s | cal={eng.val_cal}"
    )


def eval_text_suite(
    title: str,
    doc_ids: list[str],
    doc_texts: list[str],
    tr_qids: list[str],
    tr_qs: list[str],
    tr_qrels: dict,
    te_qids: list[str],
    te_qs: list[str],
    te_qrels: dict,
    doc_embs: np.ndarray,
    tr_embs: np.ndarray,
    te_embs: np.ndarray,
    n_branches: int,
    max_leaf: int,
    beam_b: int,
    beam_l: int,
    extra_metric: str = "AllGold@10",
):
    doc_map = {d: i for i, d in enumerate(doc_ids)}
    c_qids, c_qs, c_embs, c_pos, _ = filter_leak_free(tr_qids, tr_qs, tr_embs, tr_qrels, te_qids, te_qs, doc_map)
    _, fit_qs, _, fit_pos, val_qids, val_qs, _, val_pos, val_qrels = split_train_val(
        c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs
    )

    m_full = evaluate_full_metrics(scores_to_rankings(te_embs @ doc_embs.T, te_qids, doc_ids, top_k=100), te_qrels)
    cfg = HTMemConfig(
        depth=2,
        n_branches=n_branches,
        max_leaf_docs=max_leaf,
        use_lexical=False,
        content_addressed=True,
        top_k_layers=3,
        lora_rank=12,
        lora_alpha=24.0,
        pos_loss_mode="hybrid",
        n_intra_leaf_negs_text=6,
        seed=42,
    )
    t0 = time.time()
    eng = HTMemEngine(cfg).fit_index(doc_embs, doc_texts=None, compute_exact=True)
    eng.fit_text_e2e(
        fit_qs,
        fit_pos,
        val_q_texts=val_qs,
        val_pos_lists=val_pos,
        val_qids=val_qids,
        doc_ids=doc_ids,
        val_qrels=val_qrels,
        beam_branches=beam_b,
        beam_leaves=beam_l,
        epochs=12,
        batch_size=24,
    )
    fit_s = time.time() - t0

    t_q = time.time()
    ids_list, _, act_pct = eng.search_text_batch(te_qs, beam_branches=beam_b, beam_leaves=beam_l, top_k=100, batch_size=32)
    q_ms = (time.time() - t_q) * 1000.0 / max(1, len(te_qids))
    rankings = {te_qids[i]: [doc_ids[int(di)] for di in ids_list[i]] for i in range(len(te_qids))}
    m_v4 = evaluate_full_metrics(rankings, te_qrels)

    probes = np.random.default_rng(42).choice(len(doc_ids), size=min(200, len(doc_ids)), replace=False)
    ex_id, ex_vec = eng.exact_pointing_r1(probes, beams=(beam_b, beam_l))

    print(
        f"[TextE2E-O1] {title:27s} | Full={m_full['nDCG@10']:.4f} -> v4={m_v4['nDCG@10']:.4f} "
        f"| MRR={m_v4['MRR@10']:.4f} | R@10={m_v4['Recall@10']:.4f} | {extra_metric}={m_v4[extra_metric]:.4f} "
        f"| Act={act_pct:4.1f}% | Lat={q_ms:4.2f}ms | ExR1={ex_id*100:.1f}%/{ex_vec*100:.1f}% "
        f"| Params={eng.parameter_count()/1e3:.1f}K | Fit={fit_s:.1f}s"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=os.environ.get("HTMEM_BENCH_ROOT", ""))
    parser.add_argument("--mode", choices=["all", "vector", "scifact", "text", "packed"], default="all")
    args = parser.parse_args()
    if not args.data_root or not os.path.isdir(args.data_root):
        raise SystemExit("Provide --data-root pointing to cached benchmark datasets & loaders.")

    sys.path.insert(0, args.data_root)
    from bench_loaders import load_herb_enterprise, load_hippocamp_multidomain, load_multihop_rag
    from exp_beir import load_beir

    cache = os.path.join(args.data_root, "cache")
    t2_cache = os.path.join(args.data_root, "track2_e2e_lora", "cache")

    if args.mode in ("all", "packed"):
        z_fiqa = np.load(os.path.join(cache, "fiqa_bge_small.npz"))
        doc_fiqa = l2_normalize_np(z_fiqa["doc_embs"])
        q_fiqa = l2_normalize_np(z_fiqa["test_q_embs"])
        t0 = time.time()
        eng_p = HTMemEngine(HTMemConfig(depth=3, n_branches=32, max_leaf_docs=48, root_overlap_ratio=0.97, device="cpu")).fit_index(
            doc_fiqa, compute_exact=True
        )
        build_s = time.time() - t0
        torch.set_num_threads(1)
        t_q = time.time()
        for qi in range(min(100, len(q_fiqa))):
            eng_p.index.search_packed_cold(q_fiqa[qi : qi + 1], beams=(8, 24, 44), top_k=10, device=torch.device("cpu"))
        cpu1_ms = (time.time() - t_q) * 1000.0 / min(100, len(q_fiqa))
        probes = np.random.default_rng(42).choice(len(doc_fiqa), size=200, replace=False)
        ex_id, ex_vec = eng_p.exact_pointing_r1(probes, beams=(8, 24, 44))
        print(
            f"[Packed L=3] FiQA 57,638 (N/d=150.1x)    | Build={build_s:.1f}s | CPU 1q={cpu1_ms:.2f}ms "
            f"| ExR1={ex_id*100:.1f}%/{ex_vec*100:.1f}%"
        )

    if args.mode in ("all", "vector"):
        d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_multihop_rag()
        z = np.load(os.path.join(cache, "multihop_rag_gemma300m.npz"))
        eval_vector_suite("MultiHop-RAG (609d, EG3)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], z["tr_embs"], z["te_embs"], 12, 24, 6, 12, 9, "AllGold@10")

        d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_hippocamp_multidomain()
        z = np.load(os.path.join(cache, "hippocamp_gemma300m.npz"))
        eval_vector_suite("HippoCamp (1,532d, EG3)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], z["tr_embs"], z["te_embs"], 16, 28, 6, 16, 10, "AllGold@10")

        d_ids, d_txt, tr_ids_cp, tr_qs_cp, tr_qr_cp, te_ids_cp, te_qs_cp, te_qr_cp = load_herb_enterprise()
        z = np.load(os.path.join(cache, "herb_38k_bge_small.npz"))
        q_all = np.vstack([z["tr_embs"], z["te_embs"]])
        all_h_ids = tr_ids_cp + te_ids_cp
        all_h_qs = tr_qs_cp + te_qs_cp
        all_h_qr = {**tr_qr_cp, **te_qr_cp}
        perm_h = np.random.default_rng(42).permutation(len(all_h_ids))
        split_h = int(0.70 * len(all_h_ids))
        tr_idx_h = perm_h[:split_h]
        te_idx_h = perm_h[split_h:]
        tr_ids = [all_h_ids[int(i)] for i in tr_idx_h]
        tr_qs = [all_h_qs[int(i)] for i in tr_idx_h]
        tr_qr = {qid: all_h_qr[qid] for qid in tr_ids}
        te_ids = [all_h_ids[int(i)] for i in te_idx_h]
        te_qs = [all_h_qs[int(i)] for i in te_idx_h]
        te_qr = {qid: all_h_qr[qid] for qid in te_ids}
        tr_e = q_all[tr_idx_h]
        te_e = q_all[te_idx_h]
        eval_vector_suite("HERB 38k Intra (bge)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], tr_e, te_e, 32, 48, 8, 28, 10, "Recall@20")

    if args.mode in ("all", "vector", "scifact"):
        d_ids, d_titles, d_texts_raw, te_ids, te_qs, te_qr, tr_ids, tr_qs, tr_qr = load_beir("scifact")
        d_txt = [f"{t} {b}".strip() for t, b in zip(d_titles, d_texts_raw)]
        z = np.load(os.path.join(cache, "scifact_gemma300m.npz"))
        eval_vector_suite("BEIR SciFact (5,183d, EG3)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], z["train_q_embs"], z["test_q_embs"], 24, 36, 8, 24, 10, "AllGold@10")

    if args.mode in ("all", "text"):
        d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_multihop_rag()
        z = np.load(os.path.join(t2_cache, "multihop_rag_bge_small.npz"))
        eval_text_suite("MultiHop-RAG (bge 33M)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], z["tr_embs"], z["te_embs"], 12, 24, 6, 12, "AllGold@10")

        d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr = load_hippocamp_multidomain()
        z = np.load(os.path.join(t2_cache, "hippocamp_bge_small.npz"))
        eval_text_suite("HippoCamp (bge 33M)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], z["tr_embs"], z["te_embs"], 16, 28, 6, 16, "AllGold@10")

        d_ids, d_txt, tr_ids_cp, tr_qs_cp, tr_qr_cp, te_ids_cp, te_qs_cp, te_qr_cp = load_herb_enterprise()
        z = np.load(os.path.join(cache, "herb_38k_bge_small.npz"))
        q_all = np.vstack([z["tr_embs"], z["te_embs"]])
        eval_text_suite("HERB 3A CrossProd (0% ov)", d_ids, d_txt, tr_ids_cp, tr_qs_cp, tr_qr_cp, te_ids_cp, te_qs_cp, te_qr_cp, z["doc_embs"], z["tr_embs"], z["te_embs"], 32, 48, 8, 28, "Recall@20")

        all_h_ids = tr_ids_cp + te_ids_cp
        all_h_qs = tr_qs_cp + te_qs_cp
        all_h_qr = {**tr_qr_cp, **te_qr_cp}
        perm_h = np.random.default_rng(42).permutation(len(all_h_ids))
        split_h = int(0.70 * len(all_h_ids))
        tr_idx_h = perm_h[:split_h]
        te_idx_h = perm_h[split_h:]
        tr_ids = [all_h_ids[int(i)] for i in tr_idx_h]
        tr_qs = [all_h_qs[int(i)] for i in tr_idx_h]
        tr_qr = {qid: all_h_qr[qid] for qid in tr_ids}
        te_ids = [all_h_ids[int(i)] for i in te_idx_h]
        te_qs = [all_h_qs[int(i)] for i in te_idx_h]
        te_qr = {qid: all_h_qr[qid] for qid in te_ids}
        tr_e = q_all[tr_idx_h]
        te_e = q_all[te_idx_h]
        eval_text_suite("HERB 3B IntraCorp (30p)", d_ids, d_txt, tr_ids, tr_qs, tr_qr, te_ids, te_qs, te_qr, z["doc_embs"], tr_e, te_e, 32, 48, 8, 28, "Recall@20")


if __name__ == "__main__":
    main()
