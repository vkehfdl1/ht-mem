import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

from ht_mem import (
    HTMemConfig,
    HTMemEngine,
    assert_zero_leakage,
    evaluate_full_metrics,
    filter_leak_free,
)


def _split_train_val(c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(c_qids))
    val_n = max(20, int(0.15 * len(c_qids)))
    val_idx, fit_idx = perm[:val_n], perm[val_n:]
    fit_qids = [c_qids[int(i)] for i in fit_idx]
    fit_qs = [c_qs[int(i)] for i in fit_idx]
    fit_pos = [c_pos[int(i)] for i in fit_idx]
    val_qids = [c_qids[int(i)] for i in val_idx]
    val_qs = [c_qs[int(i)] for i in val_idx]
    val_pos = [c_pos[int(i)] for i in val_idx]
    val_qrels = {qid: tr_qrels[qid] for qid in val_qids}
    assert_zero_leakage(fit_qids, fit_qs, te_qids, te_qs, val_qids=val_qids, val_texts=val_qs)
    return fit_qs, fit_pos, val_qids, val_qs, val_pos, val_qrels


def _run_rust_json(rust_bin: str, args: list[str]) -> dict:
    proc = subprocess.run([rust_bin] + args, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _compare_doc_rankings(
    py_rankings: list[list[str]],
    py_scores: list[list[float]],
    rs_records: list[dict],
    top_k: int,
) -> dict:
    n_q = len(py_rankings)
    exact_q = 0
    top1_q = 0
    overlap_sum = 0.0
    max_score_diff = 0.0
    max_matched_diff = 0.0
    for qi in range(n_q):
        pi = py_rankings[qi][:top_k]
        ps = py_scores[qi][:top_k]
        hits = rs_records[qi]["hits"][:top_k]
        ri = [h["doc_id"] for h in hits]
        rs = [float(h["score"]) for h in hits]
        if pi == ri:
            exact_q += 1
        if pi and ri and pi[0] == ri[0]:
            top1_q += 1
        overlap_sum += len(set(pi) & set(ri)) / max(1, len(set(pi)))
        for a, b in zip(ps, rs):
            max_score_diff = max(max_score_diff, abs(a - b))
        pmap = dict(zip(pi, ps))
        for d_id, s_r in zip(ri, rs):
            if d_id in pmap:
                max_matched_diff = max(max_matched_diff, abs(pmap[d_id] - s_r))
    return {
        "n_queries": n_q,
        "top1_match_pct": 100.0 * top1_q / max(1, n_q),
        "exact_topk_id_match_pct": 100.0 * exact_q / max(1, n_q),
        "mean_topk_set_overlap_pct": 100.0 * overlap_sum / max(1, n_q),
        "max_score_diff": float(max_score_diff),
        "max_matched_id_score_diff": float(max_matched_diff),
    }


def _bench_python_text(engine: HTMemEngine, queries: list[str], beam_b: int, beam_l: int, top_k: int, batch_size: int, device: str, warmup: int = 1, repeats: int = 1):
    dev = torch.device(device)
    engine.lora_encoder.device = dev
    engine.lora_encoder.to(dev)
    engine.set_tree_device(dev)
    for _ in range(warmup):
        engine.search_text_batch(queries[:1], beam_branches=beam_b, beam_leaves=beam_l, top_k=top_k, batch_size=1)
    if dev.type == "mps":
        torch.mps.synchronize()

    last_ids = []
    last_scs = []
    last_act = 0.0
    t0 = time.perf_counter()
    for _ in range(repeats):
        last_ids, last_scs, last_act = engine.search_text_batch(
            queries, beam_branches=beam_b, beam_leaves=beam_l, top_k=top_k, batch_size=batch_size
        )
        if dev.type == "mps":
            torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, repeats)
    n_q = len(queries)
    return (
        last_ids,
        last_scs,
        {
            "device": device,
            "batch_size": batch_size,
            "n_queries": n_q,
            "mean_latency_ms": elapsed_ms / max(1, n_q),
            "qps": n_q / max(1e-9, elapsed_ms / 1000.0),
            "mean_active_pct": float(last_act),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--rust-bin", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    sys.path.insert(0, args.data_root)
    from bench_loaders import load_multihop_rag

    doc_ids, _, tr_qids, tr_qs, tr_qrels, te_qids, te_qs, te_qrels = load_multihop_rag()
    t2_cache = os.path.join(args.data_root, "track2_e2e_lora", "cache")
    z = np.load(os.path.join(t2_cache, "multihop_rag_bge_small.npz"))
    doc_embs = z["doc_embs"].astype(np.float32)
    tr_embs = z["tr_embs"].astype(np.float32)

    doc_map = {d: i for i, d in enumerate(doc_ids)}
    c_qids, c_qs, c_embs, c_pos, _ = filter_leak_free(tr_qids, tr_qs, tr_embs, tr_qrels, te_qids, te_qs, doc_map)
    fit_qs, fit_pos, val_qids, val_qs, val_pos, val_qrels = _split_train_val(
        c_qids, c_qs, c_embs, c_pos, tr_qrels, te_qids, te_qs, seed=42
    )

    beam_b, beam_l = 6, 12
    cfg = HTMemConfig(
        depth=2,
        n_branches=12,
        max_leaf_docs=24,
        top_k_layers=3,
        lora_rank=12,
        lora_alpha=24.0,
        pos_loss_mode="hybrid",
        n_intra_leaf_negs=0,
        seed=42,
    )

    t_fit0 = time.perf_counter()
    engine = HTMemEngine(cfg).fit_index(doc_embs)
    engine.fit_text_e2e(
        fit_qs,
        fit_pos,
        val_q_texts=val_qs,
        val_pos_lists=val_pos,
        val_qids=val_qids,
        doc_ids=doc_ids,
        val_qrels=val_qrels,
        beam_branches=beam_b,
        beam_leaves=beam_l,
        epochs=args.epochs,
        batch_size=24,
    )
    fit_s = time.perf_counter() - t_fit0

    report = {
        "dataset": "MultiHop-RAG",
        "backbone": cfg.backbone_name,
        "n_docs": len(doc_ids),
        "n_test_queries": len(te_qs),
        "epochs": args.epochs,
        "beams": [beam_b, beam_l],
        "top_k": args.top_k,
        "python_fit_s": fit_s,
        "trainable_params": engine.parameter_count(),
    }

    with tempfile.TemporaryDirectory() as tmp:
        bundle_dir = os.path.join(tmp, "multihop_v42.htmem")
        t_exp0 = time.perf_counter()
        manifest = engine.export_bundle(bundle_dir, doc_ids=doc_ids, default_beams=(beam_b, beam_l))
        export_s = time.perf_counter() - t_exp0
        report["export_s"] = export_s
        report["bundle_manifest"] = manifest

        inspect_out = _run_rust_json(args.rust_bin, ["inspect", "--index", bundle_dir])
        report["rust_inspect_ok"] = bool(
            inspect_out["manifest"]["n_docs"] == len(doc_ids)
            and inspect_out["manifest"]["has_text_model"]
            and inspect_out["manifest"]["dense_encoder"]["lora_merged"]
        )

        q_file = os.path.join(tmp, "test_queries.txt")
        with open(q_file, "w", encoding="utf-8") as f:
            for q in te_qs:
                f.write(q.replace("\n", " ").strip() + "\n")
        clean_qs = [q.replace("\n", " ").strip() for q in te_qs]

        torch.set_num_threads(1)
        py_ids_cpu1, py_scs_cpu1, py_bench_cpu1 = _bench_python_text(
            engine, clean_qs, beam_b, beam_l, args.top_k, batch_size=1, device="cpu", warmup=2, repeats=1
        )
        torch.set_num_threads(8)
        _, _, py_bench_cpu8_b32 = _bench_python_text(
            engine, clean_qs, beam_b, beam_l, args.top_k, batch_size=32, device="cpu", warmup=1, repeats=2
        )

        py_rankings_list = [[doc_ids[int(di)] for di in arr] for arr in py_ids_cpu1]
        py_scores_list = [[float(s) for s in arr] for arr in py_scs_cpu1]
        py_rankings_map = {te_qids[i]: py_rankings_list[i] for i in range(len(te_qids))}
        py_metrics = evaluate_full_metrics(py_rankings_map, te_qrels, ks=(10,))

        py_benchmarks = {
            "python_cpu_1t_bs1": py_bench_cpu1,
            "python_cpu_8t_bs32": py_bench_cpu8_b32,
        }
        if torch.backends.mps.is_available():
            _, _, py_bench_mps_bs1 = _bench_python_text(
                engine, clean_qs, beam_b, beam_l, args.top_k, batch_size=1, device="mps", warmup=3, repeats=1
            )
            _, _, py_bench_mps_bs32 = _bench_python_text(
                engine, clean_qs, beam_b, beam_l, args.top_k, batch_size=32, device="mps", warmup=2, repeats=3
            )
            py_benchmarks["python_mps_bs1"] = py_bench_mps_bs1
            py_benchmarks["python_mps_bs32"] = py_bench_mps_bs32

        report["python_metrics"] = py_metrics
        report["python_benchmarks"] = py_benchmarks

        rust_runs = {}
        parity = {}
        rust_metrics = {}
        configs = [
            ("rust_cpu_1t_bs1", "cpu", 1, 1, 1),
            ("rust_cpu_8t_bs32", "cpu", 32, 8, 2),
            ("rust_metal_1t_bs1", "metal", 1, 1, 1),
            ("rust_metal_8t_bs32", "metal", 32, 8, 3),
        ]
        for tag, dev, bs, threads, reps in configs:
            out_json = os.path.join(tmp, f"{tag}.json")
            try:
                summary = _run_rust_json(
                    args.rust_bin,
                    [
                        "search-bundle",
                        "--bundle",
                        bundle_dir,
                        "--queries-file",
                        q_file,
                        "--out",
                        out_json,
                        "--beams",
                        f"{beam_b},{beam_l}",
                        "--top-k",
                        str(args.top_k),
                        "--batch-size",
                        str(bs),
                        "--device",
                        dev,
                        "--warmup",
                        "2",
                        "--repeats",
                        str(reps),
                        "--threads",
                        str(threads),
                    ],
                )
            except subprocess.CalledProcessError as e:
                rust_runs[tag] = {"error": e.stderr.strip()}
                continue

            rust_runs[tag] = summary
            with open(out_json, "r", encoding="utf-8") as f:
                rs_recs = json.load(f)
            parity[tag] = _compare_doc_rankings(py_rankings_list, py_scores_list, rs_recs, args.top_k)
            rs_map = {te_qids[i]: [h["doc_id"] for h in rs_recs[i]["hits"]] for i in range(len(te_qids))}
            m_rs = evaluate_full_metrics(rs_map, te_qrels, ks=(10,))
            rust_metrics[tag] = {
                "metrics": m_rs,
                "delta_ndcg10": abs(m_rs["nDCG@10"] - py_metrics["nDCG@10"]),
                "delta_mrr10": abs(m_rs["MRR@10"] - py_metrics["MRR@10"]),
                "delta_recall10": abs(m_rs["Recall@10"] - py_metrics["Recall@10"]),
                "delta_allgold10": abs(m_rs["AllGold@10"] - py_metrics["AllGold@10"]),
            }

        jsonl_input = "\n".join(json.dumps({"query": q, "top_k": args.top_k}) for q in clean_qs[:5]) + "\n"
        jsonl_proc = subprocess.run(
            [
                args.rust_bin,
                "search-bundle",
                "--bundle",
                bundle_dir,
                "--jsonl",
                "--device",
                "cpu",
                "--threads",
                "1",
            ],
            input=jsonl_input,
            capture_output=True,
            text=True,
            check=True,
        )
        jsonl_lines = [json.loads(line) for line in jsonl_proc.stdout.strip().splitlines()]
        jsonl_exact = sum(
            1
            for i, rec in enumerate(jsonl_lines)
            if [h["doc_id"] for h in rec["result"]["hits"][: args.top_k]] == py_rankings_list[i][: args.top_k]
        )

        report["rust_benchmarks"] = rust_runs
        report["parity"] = parity
        report["rust_metrics"] = rust_metrics
        report["jsonl_stream_check"] = {
            "n_checked": len(jsonl_lines),
            "exact_top10_matches": jsonl_exact,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
