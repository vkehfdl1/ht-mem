import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import TypedDict

import numpy as np
import torch
from scipy import sparse

from ht_mem import (
    ContentAddressedTextTreeModule,
    HTMemConfig,
    HTMemEngine,
    evaluate_full_metrics,
    export_engine_to_htmm,
    l2_normalize_np,
    read_search_results_bin,
    write_csr_bin,
    write_encoded_queries_bin,
    write_f32_matrix_bin,
)


class RankingComparison(TypedDict):
    n_queries: int
    top1_match_pct: float
    exact_topk_id_match_pct: float
    mean_topk_set_overlap_pct: float
    max_score_diff: float
    max_matched_id_score_diff: float


class CorpusComparison(RankingComparison, total=False):
    differing_ranks: list[dict[str, float]]


def _run_rust(rust_bin: str, args: list[str]) -> dict:
    proc = subprocess.run([rust_bin] + args, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _compare_results(
    py_ids_list: list[np.ndarray],
    py_scs_list: list[np.ndarray],
    rs_ids_list: list[np.ndarray],
    rs_scs_list: list[np.ndarray],
    top_k: int,
    *,
    keys: np.ndarray | None = None,
    sparse_keys: sparse.csr_matrix | None = None,
) -> CorpusComparison:
    n_q = len(py_ids_list)
    exact_id_q = 0
    top1_match = 0
    total_overlap = 0.0
    max_score_diff = 0.0
    max_rank_matched_score_diff = 0.0
    differing_ranks: list[dict[str, float]] = []
    for qi in range(n_q):
        pi = [int(x) for x in py_ids_list[qi] if int(x) >= 0][:top_k]
        ps = [float(s) for x, s in zip(py_ids_list[qi], py_scs_list[qi]) if int(x) >= 0][:top_k]
        ri = [int(x) for x in rs_ids_list[qi] if int(x) >= 0][:top_k]
        rs = [float(s) for x, s in zip(rs_ids_list[qi], rs_scs_list[qi]) if int(x) >= 0][:top_k]
        if pi == ri:
            exact_id_q += 1
        elif keys is not None:
            for rank, (left, right) in enumerate(zip(pi, ri, strict=True), 1):
                if left == right:
                    continue
                mismatch: dict[str, float] = {
                    "query": qi,
                    "rank": rank,
                    "python_id": left,
                    "rust_id": right,
                    "python_score": ps[rank - 1],
                    "rust_score": rs[rank - 1],
                    "dense_l2": float(np.linalg.norm(keys[left] - keys[right])),
                }
                if sparse_keys is not None:
                    mismatch["sparse_l2"] = float(np.linalg.norm((sparse_keys[left] - sparse_keys[right]).data))
                differing_ranks.append(mismatch)
        if pi and ri and pi[0] == ri[0]:
            top1_match += 1
        set_p = set(pi)
        set_r = set(ri)
        total_overlap += len(set_p & set_r) / max(1, len(set_p))
        for a, b in zip(ps, rs):
            max_score_diff = max(max_score_diff, abs(a - b))
        pmap = dict(zip(pi, ps))
        for d_id, s_r in zip(ri, rs):
            if d_id in pmap:
                max_rank_matched_score_diff = max(max_rank_matched_score_diff, abs(pmap[d_id] - s_r))
    result: CorpusComparison = {
        "n_queries": n_q,
        "top1_match_pct": 100.0 * top1_match / max(1, n_q),
        "exact_topk_id_match_pct": 100.0 * exact_id_q / max(1, n_q),
        "mean_topk_set_overlap_pct": 100.0 * total_overlap / max(1, n_q),
        "max_score_diff": float(max_score_diff),
        "max_matched_id_score_diff": float(max_rank_matched_score_diff),
    }
    if keys is not None:
        result["differing_ranks"] = differing_ranks
    return result


def _make_synth(n_docs: int, dim: int, n_clusters: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    centers = l2_normalize_np(rng.normal(size=(n_clusters, dim)).astype(np.float32))
    embs = np.empty((n_docs, dim), dtype=np.float32)
    labels = np.empty(n_docs, dtype=np.int32)
    for i in range(n_docs):
        c = i % n_clusters
        labels[i] = c
        embs[i] = centers[c] + 0.25 * rng.normal(size=dim).astype(np.float32)
    embs = l2_normalize_np(embs)

    vocab = 512
    sp = np.zeros((n_docs, vocab), dtype=np.float32)
    stride = max(8, (vocab - 32) // n_clusters)
    for i in range(n_docs):
        c = int(labels[i])
        lo = (c * stride) % max(1, vocab - 16)
        cols = np.arange(lo, min(vocab, lo + 10))
        sp[i, cols] = rng.uniform(0.5, 2.0, size=len(cols))
        uniq = rng.choice(vocab, size=10, replace=False)
        sp[i, uniq] += rng.uniform(0.6, 2.5, size=10)
    sp_csr = sparse.csr_matrix(sp)
    return embs, sp_csr


def run_stage1_operator_parity(rust_bin: str) -> dict[str, CorpusComparison]:
    embs, sp_csr = _make_synth(640, 64, 10, seed=101)
    rng = np.random.default_rng(202)
    q_embs = l2_normalize_np(embs[:50] + 0.18 * rng.normal(size=(50, 64)).astype(np.float32))
    q_sp = sp_csr[:50].tocsr()
    results = {}

    with tempfile.TemporaryDirectory() as tmp:
        q_bin = os.path.join(tmp, "q.bin")
        q_sp_bin = os.path.join(tmp, "q_sp.bin")
        write_f32_matrix_bin(q_bin, q_embs)
        write_csr_bin(q_sp_bin, q_sp)

        for depth in (2, 3):
            for alpha in (0.0, 0.35):
                tag = f"cold_dense_d{depth}_a{alpha:.2f}"
                cfg = HTMemConfig(
                    depth=depth,
                    n_branches=10,
                    max_leaf_docs=24,
                    cold_branch_center_alpha=alpha,
                    device="cpu",
                )
                eng = HTMemEngine(cfg).fit_index(embs)
                beams = (6, 14) if depth == 2 else (6, 12, 18)
                py_ids, py_scs, _ = eng.index.search_packed_cold(
                    q_embs, beams=beams, top_k=10, device=torch.device("cpu")
                )
                idx_path = os.path.join(tmp, f"{tag}.htmm")
                out_path = os.path.join(tmp, f"{tag}.out")
                export_engine_to_htmm(eng, idx_path)
                _run_rust(
                    rust_bin,
                    [
                        "query",
                        "--index",
                        idx_path,
                        "--queries",
                        q_bin,
                        "--out",
                        out_path,
                        "--mode",
                        "dense",
                        "--beams",
                        ",".join(str(b) for b in beams),
                        "--top-k",
                        "10",
                        "--threads",
                        "1",
                    ],
                )
                rs_ids, rs_scs, _ = read_search_results_bin(out_path)
                cmp = _compare_results(list(py_ids), list(py_scs), rs_ids, rs_scs, top_k=10)
                results[tag] = cmp
                assert cmp["exact_topk_id_match_pct"] == 100.0, f"{tag} failed: {cmp}"
                assert cmp["max_score_diff"] < 1e-4, f"{tag} score diff too large: {cmp}"

        for mode, gam, leaf_res in (
            ("none", 0.0, False),
            ("residual", 0.25, False),
            ("local_idf", 0.50, False),
            ("local_idf_lift", 0.50, True),
        ):
            tag = f"cold_dual_{mode}_lr{int(leaf_res)}"
            cfg = HTMemConfig(
                depth=2,
                n_branches=10,
                max_leaf_docs=24,
                cold_branch_center_alpha=0.35 if mode == "local_idf_lift" else 0.0,
                sparse_scalpel_mode=mode,
                sparse_local_idf_gamma=gam,
                use_sparse_branch_rescue=True,
                use_sparse_leaf_rescue=leaf_res,
                cold_alpha_route=0.25,
                cold_alpha_score=0.35,
                device="cpu",
            )
            eng = HTMemEngine(cfg).fit_index(embs, doc_sparse_csr=sp_csr)
            py_ids, py_scs, _ = eng.index.search_packed_cold_dual(
                q_embs,
                q_sp,
                alpha_route=0.25,
                alpha_score=0.35,
                use_branch_rescue=True,
                use_leaf_rescue=leaf_res,
                beams=(6, 14),
                top_k=10,
            )
            idx_path = os.path.join(tmp, f"{tag}.htmm")
            out_path = os.path.join(tmp, f"{tag}.out")
            export_engine_to_htmm(eng, idx_path)
            _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    idx_path,
                    "--queries",
                    q_bin,
                    "--sparse-queries",
                    q_sp_bin,
                    "--out",
                    out_path,
                    "--mode",
                    "dual",
                    "--beams",
                    "6,14",
                    "--top-k",
                    "10",
                    "--threads",
                    "1",
                ],
            )
            rs_ids, rs_scs, _ = read_search_results_bin(out_path)
            cmp = _compare_results(list(py_ids), list(py_scs), rs_ids, rs_scs, top_k=10)
            results[tag] = cmp
            assert cmp["exact_topk_id_match_pct"] == 100.0, f"{tag} failed: {cmp}"
            assert cmp["max_score_diff"] < 1e-4, f"{tag} score diff too large: {cmp}"

        for use_dual in (False, True):
            tag = "neural_texte2e_dual" if use_dual else "neural_texte2e_dense"
            cfg = HTMemConfig(
                depth=2,
                n_branches=10,
                max_leaf_docs=24,
                sparse_scalpel_mode="residual",
                sparse_local_idf_gamma=0.25,
                use_sparse_branch_rescue=True,
                use_sparse_leaf_rescue=use_dual,
                device="cpu",
            )
            eng = HTMemEngine(cfg).fit_index(embs, doc_sparse_csr=sp_csr if use_dual else None)
            torch.manual_seed(777)
            tm = ContentAddressedTextTreeModule(
                dim=64,
                root_protos=eng.index.root_protos_np,
                root_proto_mask=eng.index.root_proto_mask_np,
                branch_summary=eng.index.branch_summary_np,
                leaf_centroids=eng.index.branch_leaf_centroids_np,
                leaf_valid_mask=eng.index.branch_leaf_valid_np,
                root_hidden=32,
                attn_dim=32,
                attn_heads=4,
                tok_proj_rank=16,
                use_token_attn=True,
                use_leaf_token_routing=True,
                use_leaf_token_attn=True,
                use_dynamic_proto=True,
                dropout=0.0,
                use_modality_gate=use_dual,
                use_adaptive_gate=True,
                gate_hidden=16,
                gate_dropout=0.0,
            )
            with torch.no_grad():
                for name, p in tm.named_parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.08)
                    elif "bias" in name:
                        p.normal_(0.0, 0.05)
            tm.eval()
            eng.text_model = tm

            class _StubEnc:
                prefix_tokens = 2

            eng.lora_encoder = _StubEnc()

            seq_len = 14
            h_tok = torch.randn(50, seq_len, 64, dtype=torch.float32)
            cls_t = torch.from_numpy(q_embs.copy())
            raw_mask = torch.ones(50, seq_len, dtype=torch.long)
            raw_mask[:, -2:] = 0

            py_ids_l, py_scs_l, _ = eng._score_text_encoded(
                h_tok,
                cls_t,
                raw_mask,
                beam_branches=6,
                beam_leaves=14,
                top_k=10,
                q_sparse_csr=q_sp if use_dual else None,
            )

            idx_path = os.path.join(tmp, f"{tag}.htmm")
            eq_path = os.path.join(tmp, f"{tag}_eq.bin")
            out_path = os.path.join(tmp, f"{tag}.out")
            export_engine_to_htmm(eng, idx_path, prefix_tokens=2)
            write_encoded_queries_bin(eq_path, cls_t.numpy(), h_tok.numpy(), raw_mask.numpy().astype(bool))
            cmd = [
                "query",
                "--index",
                idx_path,
                "--encoded-queries",
                eq_path,
                "--out",
                out_path,
                "--mode",
                "neural",
                "--beams",
                "6,14",
                "--top-k",
                "10",
                "--threads",
                "1",
            ]
            if use_dual:
                cmd += ["--sparse-queries", q_sp_bin]
            _run_rust(rust_bin, cmd)
            rs_ids, rs_scs, _ = read_search_results_bin(out_path)
            cmp = _compare_results(py_ids_l, py_scs_l, rs_ids, rs_scs, top_k=10)
            results[tag] = cmp
            assert cmp["exact_topk_id_match_pct"] == 100.0, f"{tag} failed: {cmp}"
            assert cmp["max_score_diff"] < 1e-4, f"{tag} score diff too large: {cmp}"

    return results


def _rankings_from_ids(ids_list: list[np.ndarray], qids: list[str], doc_ids: list[str]) -> dict[str, list[str]]:
    return {qids[i]: [doc_ids[int(di)] for di in ids_list[i] if int(di) >= 0] for i in range(len(qids))}


def run_stage2_real_corpora(rust_bin: str, bench_root: str) -> dict:
    t15_dir = os.path.join(bench_root, "track15_emeans_benchmark")
    t11_dir = os.path.join(bench_root, "track11_domain_benchmarks")
    t9_dir = os.path.join(bench_root, "track9_v41_core")
    for p in (bench_root, t9_dir, t11_dir, t15_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from run_part_a_rag_corpora import load_corpus_bench

    suites = [
        ("multihop_eg2", 12, 6, 8, "local_idf_lift", 0.50, 0.0, 0.35),
        ("legalbench_eg2", 32, 8, 28, "local_idf_lift", 0.50, 0.0, 0.15),
        ("herb_38k_bge", 28, 8, 28, "residual", 0.25, 0.20, 0.35),
        ("fiqa_bge", 48, 10, 40, "local_idf_lift", 0.50, 0.20, 0.35),
    ]
    out_report = {}

    for key, n_b, kb, kl, s_mode, s_gam, a_route, a_score in suites:
        cb = load_corpus_bench(key)
        sp = cb.splits[0]
        n_docs, dim = cb.doc_embs.shape
        n_q = len(sp.te_qids)
        print(f"[Stage 2] Benchmarking {key} (N={n_docs}, d={dim}, Q={n_q})...", flush=True)

        with tempfile.TemporaryDirectory() as tmp:
            docs_bin = os.path.join(tmp, "docs.bin")
            docs_sp_bin = os.path.join(tmp, "docs_sp.bin")
            q_bin = os.path.join(tmp, "q.bin")
            q_sp_bin = os.path.join(tmp, "q_sp.bin")
            write_f32_matrix_bin(docs_bin, cb.doc_embs)
            write_csr_bin(docs_sp_bin, cb.doc_sparse)
            write_f32_matrix_bin(q_bin, sp.te_embs)
            write_csr_bin(q_sp_bin, sp.te_sparse)

            cfg_py = HTMemConfig(
                depth=2,
                n_branches=n_b,
                max_leaf_docs=32,
                balanced=True,
                partitioner="auto",
                emeans_min_n=4096,
                emeans_nepochs=5.0,
                emeans_batch_law="throughput",
                emeans_u=0.005,
                emeans_lower_factor=0.70,
                emeans_upper_factor=1.35,
                sparse_scalpel_mode=s_mode,
                sparse_local_idf_gamma=s_gam,
                use_sparse_branch_rescue=True,
                use_sparse_leaf_rescue=False,
                cold_alpha_route=a_route,
                cold_alpha_score=a_score,
                seed=42,
                device="cpu",
            )
            t0 = time.perf_counter()
            eng_py = HTMemEngine(cfg_py).fit_index(cb.doc_embs)
            py_build_ms = (time.perf_counter() - t0) * 1000.0
            ts0 = time.perf_counter()
            eng_py.attach_sparse_keys(cb.doc_sparse)
            py_sparse_attach_ms = (time.perf_counter() - ts0) * 1000.0
            py_stats = eng_py.index.structural_stats()

            shared_htmm = os.path.join(tmp, "shared_py.htmm")
            export_engine_to_htmm(eng_py, shared_htmm)

            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            eng_py.index.search_packed_cold(sp.te_embs[:1], beams=(kb, kl), top_k=20, device=torch.device("cpu"))
            t_dn_py = time.perf_counter()
            py_dn_ids, py_dn_scs, py_dn_act = [], [], []
            for qi in range(n_q):
                ids_i, scs_i, act_i = eng_py.index.search_packed_cold(
                    sp.te_embs[qi : qi + 1], beams=(kb, kl), top_k=20, device=torch.device("cpu")
                )
                py_dn_ids.append(ids_i[0])
                py_dn_scs.append(scs_i[0])
                py_dn_act.append(act_i)
            py_dn_1t_ms = (time.perf_counter() - t_dn_py) * 1000.0 / n_q

            eng_py.index.search_packed_cold_dual(
                sp.te_embs[:1],
                sp.te_sparse[:1],
                alpha_route=a_route,
                alpha_score=a_score,
                use_branch_rescue=True,
                use_leaf_rescue=False,
                beams=(kb, kl),
                top_k=20,
            )
            t_du_py = time.perf_counter()
            py_du_ids, py_du_scs, py_du_act = [], [], []
            for qi in range(n_q):
                ids_i, scs_i, act_i = eng_py.index.search_packed_cold_dual(
                    sp.te_embs[qi : qi + 1],
                    sp.te_sparse[qi : qi + 1],
                    alpha_route=a_route,
                    alpha_score=a_score,
                    use_branch_rescue=True,
                    use_leaf_rescue=False,
                    beams=(kb, kl),
                    top_k=20,
                )
                py_du_ids.append(ids_i[0])
                py_du_scs.append(scs_i[0])
                py_du_act.append(act_i)
            py_du_1t_ms = (time.perf_counter() - t_du_py) * 1000.0 / n_q
            torch.set_num_threads(prev_threads)

            rs_dn_out = os.path.join(tmp, "rs_shared_dn.out")
            rs_du_out = os.path.join(tmp, "rs_shared_du.out")
            rs_dn_1t = _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    shared_htmm,
                    "--queries",
                    q_bin,
                    "--out",
                    rs_dn_out,
                    "--mode",
                    "dense",
                    "--beams",
                    f"{kb},{kl}",
                    "--top-k",
                    "20",
                    "--warmup",
                    "2",
                    "--repeats",
                    "3",
                    "--threads",
                    "1",
                ],
            )
            rs_dn_mt = _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    shared_htmm,
                    "--queries",
                    q_bin,
                    "--mode",
                    "dense",
                    "--beams",
                    f"{kb},{kl}",
                    "--top-k",
                    "20",
                    "--warmup",
                    "2",
                    "--repeats",
                    "3",
                    "--threads",
                    "8",
                ],
            )
            rs_du_1t = _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    shared_htmm,
                    "--queries",
                    q_bin,
                    "--sparse-queries",
                    q_sp_bin,
                    "--out",
                    rs_du_out,
                    "--mode",
                    "dual",
                    "--beams",
                    f"{kb},{kl}",
                    "--top-k",
                    "20",
                    "--warmup",
                    "2",
                    "--repeats",
                    "3",
                    "--threads",
                    "1",
                ],
            )
            rs_du_mt = _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    shared_htmm,
                    "--queries",
                    q_bin,
                    "--sparse-queries",
                    q_sp_bin,
                    "--mode",
                    "dual",
                    "--beams",
                    f"{kb},{kl}",
                    "--top-k",
                    "20",
                    "--warmup",
                    "2",
                    "--repeats",
                    "3",
                    "--threads",
                    "8",
                ],
            )

            rs_dn_ids, rs_dn_scs, _ = read_search_results_bin(rs_dn_out)
            rs_du_ids, rs_du_scs, _ = read_search_results_bin(rs_du_out)

            dn_parity = _compare_results(py_dn_ids, py_dn_scs, rs_dn_ids, rs_dn_scs, top_k=10, keys=cb.doc_embs)
            du_parity = _compare_results(
                py_du_ids, py_du_scs, rs_du_ids, rs_du_scs, top_k=10, keys=cb.doc_embs, sparse_keys=cb.doc_sparse
            )

            py_dn_m = evaluate_full_metrics(_rankings_from_ids(py_dn_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))
            rs_dn_m = evaluate_full_metrics(_rankings_from_ids(rs_dn_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))
            py_du_m = evaluate_full_metrics(_rankings_from_ids(py_du_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))
            rs_du_m = evaluate_full_metrics(_rankings_from_ids(rs_du_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))

            fresh_htmm = os.path.join(tmp, "fresh_rs.htmm")
            fresh_build = _run_rust(
                rust_bin,
                [
                    "build",
                    "--docs",
                    docs_bin,
                    "--sparse-docs",
                    docs_sp_bin,
                    "--out",
                    fresh_htmm,
                    "--depth",
                    "2",
                    "--branches",
                    str(n_b),
                    "--max-leaf-docs",
                    "32",
                    "--partitioner",
                    "auto",
                    "--emeans-min-n",
                    "4096",
                    "--emeans-nepochs",
                    "5.0",
                    "--emeans-batch-law",
                    "throughput",
                    "--emeans-u",
                    "0.005",
                    "--emeans-lower-factor",
                    "0.70",
                    "--emeans-upper-factor",
                    "1.35",
                    "--scalpel-mode",
                    s_mode,
                    "--scalpel-gamma",
                    str(s_gam),
                    "--seed",
                    "42",
                ],
            )
            fr_dn_out = os.path.join(tmp, "fresh_rs_dn.out")
            fr_du_out = os.path.join(tmp, "fresh_rs_du.out")
            _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    fresh_htmm,
                    "--queries",
                    q_bin,
                    "--out",
                    fr_dn_out,
                    "--mode",
                    "dense",
                    "--beams",
                    f"{kb},{kl}",
                    "--top-k",
                    "20",
                    "--threads",
                    "1",
                ],
            )
            _run_rust(
                rust_bin,
                [
                    "query",
                    "--index",
                    fresh_htmm,
                    "--queries",
                    q_bin,
                    "--sparse-queries",
                    q_sp_bin,
                    "--out",
                    fr_du_out,
                    "--mode",
                    "dual",
                    "--beams",
                    f"{kb},{kl}",
                    "--alpha-route",
                    str(a_route),
                    "--alpha-score",
                    str(a_score),
                    "--top-k",
                    "20",
                    "--threads",
                    "1",
                ],
            )
            fr_dn_ids, _, _ = read_search_results_bin(fr_dn_out)
            fr_du_ids, _, _ = read_search_results_bin(fr_du_out)
            fr_dn_m = evaluate_full_metrics(_rankings_from_ids(fr_dn_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))
            fr_du_m = evaluate_full_metrics(_rankings_from_ids(fr_du_ids, sp.te_qids, cb.doc_ids), sp.te_qrels, ks=(10, 20))

            out_report[key] = {
                "n_docs": int(n_docs),
                "dim": int(dim),
                "n_queries": int(n_q),
                "shared_index_parity": {
                    "dense": dn_parity,
                    "dual": du_parity,
                    "py_dense_ndcg10": py_dn_m["nDCG@10"],
                    "rs_dense_ndcg10": rs_dn_m["nDCG@10"],
                    "dense_ndcg10_abs_diff": abs(py_dn_m["nDCG@10"] - rs_dn_m["nDCG@10"]),
                    "py_dual_ndcg10": py_du_m["nDCG@10"],
                    "rs_dual_ndcg10": rs_du_m["nDCG@10"],
                    "dual_ndcg10_abs_diff": abs(py_du_m["nDCG@10"] - rs_du_m["nDCG@10"]),
                },
                "latency_and_speedup": {
                    "py_dense_1t_ms": py_dn_1t_ms,
                    "rs_dense_1t_ms": rs_dn_1t["mean_latency_ms"],
                    "rs_dense_8t_qps": rs_dn_mt["qps"],
                    "dense_1t_speedup_x": py_dn_1t_ms / max(1e-9, rs_dn_1t["mean_latency_ms"]),
                    "py_dual_1t_ms": py_du_1t_ms,
                    "rs_dual_1t_ms": rs_du_1t["mean_latency_ms"],
                    "rs_dual_8t_qps": rs_du_mt["qps"],
                    "dual_1t_speedup_x": py_du_1t_ms / max(1e-9, rs_du_1t["mean_latency_ms"]),
                },
                "fresh_build_comparison": {
                    "py_build_ms": py_build_ms,
                    "rs_build_ms": fresh_build["build_ms"],
                    "build_speedup_x": py_build_ms / max(1e-9, fresh_build["build_ms"]),
                    "py_sparse_attach_ms": py_sparse_attach_ms,
                    "rs_sparse_attach_ms": fresh_build["sparse_attach_ms"],
                    "sparse_attach_speedup_x": py_sparse_attach_ms / max(1e-9, fresh_build["sparse_attach_ms"]),
                    "py_root_part": py_stats["root_partitioner_used"],
                    "rs_root_part": fresh_build["stats"]["root_partitioner_used"],
                    "py_fill_pct": py_stats["fill_ratio_pct"],
                    "rs_fill_pct": fresh_build["stats"]["fill_ratio_pct"],
                    "py_ram_mb": py_stats["total_ram_mb"],
                    "rs_ram_mb": fresh_build["stats"]["total_ram_mb"],
                    "rs_branch_gini": fresh_build["stats"]["branch_gini"],
                    "py_dense_ndcg10": py_dn_m["nDCG@10"],
                    "rs_fresh_dense_ndcg10": fr_dn_m["nDCG@10"],
                    "py_dual_ndcg10": py_du_m["nDCG@10"],
                    "rs_fresh_dual_ndcg10": fr_du_m["nDCG@10"],
                    "py_dual_r10": py_du_m["Recall@10"],
                    "rs_fresh_dual_r10": fr_du_m["Recall@10"],
                },
            }

            if key == "herb_38k_bge":
                torch.manual_seed(42)
                tm = ContentAddressedTextTreeModule(
                    dim=dim,
                    root_protos=eng_py.index.root_protos_np,
                    root_proto_mask=eng_py.index.root_proto_mask_np,
                    branch_summary=eng_py.index.branch_summary_np,
                    leaf_centroids=eng_py.index.branch_leaf_centroids_np,
                    leaf_valid_mask=eng_py.index.branch_leaf_valid_np,
                    root_hidden=96,
                    attn_dim=96,
                    attn_heads=4,
                    tok_proj_rank=48,
                    use_token_attn=True,
                    use_leaf_token_routing=True,
                    use_leaf_token_attn=True,
                    use_dynamic_proto=True,
                    dropout=0.0,
                    use_modality_gate=True,
                    use_adaptive_gate=True,
                    gate_hidden=24,
                    gate_dropout=0.0,
                )
                with torch.no_grad():
                    for name, p in tm.named_parameters():
                        if p.ndim >= 2:
                            p.normal_(0.0, 0.04)
                tm.eval()
                eng_py.text_model = tm

                class _StubEnc2:
                    prefix_tokens = 8

                eng_py.lora_encoder = _StubEnc2()
                n_nb = min(200, n_q)
                seq_len = 24
                h_tok = torch.randn(n_nb, seq_len, dim, dtype=torch.float32)
                cls_t = torch.from_numpy(sp.te_embs[:n_nb].copy())
                raw_m = torch.ones(n_nb, seq_len, dtype=torch.long)

                n_htmm = os.path.join(tmp, "herb_neural.htmm")
                eq_bin = os.path.join(tmp, "herb_eq.bin")
                n_out = os.path.join(tmp, "herb_neural.out")
                export_engine_to_htmm(eng_py, n_htmm, prefix_tokens=8)
                write_encoded_queries_bin(eq_bin, cls_t.numpy(), h_tok.numpy(), raw_m.numpy().astype(bool))
                write_csr_bin(os.path.join(tmp, "q_sp_nb.bin"), sp.te_sparse[:n_nb].tocsr())

                torch.set_num_threads(1)
                eng_py._score_text_encoded(
                    h_tok[:1], cls_t[:1], raw_m[:1], kb, kl, top_k=20, q_sparse_csr=sp.te_sparse[:1]
                )
                t_nn_py = time.perf_counter()
                py_nn_ids, py_nn_scs = [], []
                for qi in range(n_nb):
                    il, sl, _ = eng_py._score_text_encoded(
                        h_tok[qi : qi + 1],
                        cls_t[qi : qi + 1],
                        raw_m[qi : qi + 1],
                        kb,
                        kl,
                        top_k=20,
                        q_sparse_csr=sp.te_sparse[qi : qi + 1],
                    )
                    py_nn_ids.append(il[0])
                    py_nn_scs.append(sl[0])
                py_nn_1t_ms = (time.perf_counter() - t_nn_py) * 1000.0 / n_nb
                torch.set_num_threads(prev_threads)

                rs_nn_1t = _run_rust(
                    rust_bin,
                    [
                        "query",
                        "--index",
                        n_htmm,
                        "--encoded-queries",
                        eq_bin,
                        "--sparse-queries",
                        os.path.join(tmp, "q_sp_nb.bin"),
                        "--out",
                        n_out,
                        "--mode",
                        "neural",
                        "--beams",
                        f"{kb},{kl}",
                        "--top-k",
                        "20",
                        "--warmup",
                        "2",
                        "--repeats",
                        "2",
                        "--threads",
                        "1",
                    ],
                )
                rs_nn_mt = _run_rust(
                    rust_bin,
                    [
                        "query",
                        "--index",
                        n_htmm,
                        "--encoded-queries",
                        eq_bin,
                        "--sparse-queries",
                        os.path.join(tmp, "q_sp_nb.bin"),
                        "--mode",
                        "neural",
                        "--beams",
                        f"{kb},{kl}",
                        "--top-k",
                        "20",
                        "--warmup",
                        "2",
                        "--repeats",
                        "2",
                        "--threads",
                        "8",
                    ],
                )
                rs_nn_ids, rs_nn_scs, _ = read_search_results_bin(n_out)
                nn_par = _compare_results(
                    py_nn_ids, py_nn_scs, rs_nn_ids, rs_nn_scs, top_k=10, keys=cb.doc_embs, sparse_keys=cb.doc_sparse
                )
                out_report["herb_38k_neural_texte2e_dual"] = {
                    "n_queries": n_nb,
                    "seq_len": seq_len,
                    "parity": nn_par,
                    "py_1t_ms": py_nn_1t_ms,
                    "rs_1t_ms": rs_nn_1t["mean_latency_ms"],
                    "rs_8t_qps": rs_nn_mt["qps"],
                    "speedup_1t_x": py_nn_1t_ms / max(1e-9, rs_nn_1t["mean_latency_ms"]),
                }

    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(123)
        n_100k, d_100k = 100_000, 384
        centers = l2_normalize_np(rng.normal(size=(64, d_100k)).astype(np.float32))
        idx_c = rng.integers(0, 64, size=n_100k)
        embs_100k = l2_normalize_np(centers[idx_c] + 0.30 * rng.normal(size=(n_100k, d_100k)).astype(np.float32))
        q_100k = l2_normalize_np(embs_100k[:200] + 0.12 * rng.normal(size=(200, d_100k)).astype(np.float32))
        docs_bin = os.path.join(tmp, "d100k.bin")
        q_bin = os.path.join(tmp, "q100k.bin")
        rs_htmm = os.path.join(tmp, "rs100k.htmm")
        write_f32_matrix_bin(docs_bin, embs_100k)
        write_f32_matrix_bin(q_bin, q_100k)

        print("[Stage 2] Benchmarking 100k x 384 depth=3 Auto-Tiered build & search...", flush=True)
        cfg_d3 = HTMemConfig(depth=3, max_leaf_docs=32, partitioner="auto", emeans_min_n=4096, device="cpu")
        t0 = time.perf_counter()
        eng_d3 = HTMemEngine(cfg_d3).fit_index(embs_100k)
        py_d3_build_ms = (time.perf_counter() - t0) * 1000.0

        prev_t = torch.get_num_threads()
        torch.set_num_threads(1)
        eng_d3.index.search_packed_cold(q_100k[:1], beams=(8, 24, 44), top_k=10, device=torch.device("cpu"))
        tq = time.perf_counter()
        for qi in range(200):
            eng_d3.index.search_packed_cold(q_100k[qi : qi + 1], beams=(8, 24, 44), top_k=10, device=torch.device("cpu"))
        py_d3_1t_ms = (time.perf_counter() - tq) * 1000.0 / 200.0
        torch.set_num_threads(prev_t)

        rs_d3_b = _run_rust(
            rust_bin,
            [
                "build",
                "--docs",
                docs_bin,
                "--out",
                rs_htmm,
                "--depth",
                "3",
                "--max-leaf-docs",
                "32",
                "--partitioner",
                "auto",
                "--emeans-min-n",
                "4096",
                "--seed",
                "42",
            ],
        )
        rs_d3_1t = _run_rust(
            rust_bin,
            [
                "query",
                "--index",
                rs_htmm,
                "--queries",
                q_bin,
                "--mode",
                "dense",
                "--beams",
                "8,24,44",
                "--top-k",
                "10",
                "--warmup",
                "2",
                "--repeats",
                "3",
                "--threads",
                "1",
            ],
        )
        rs_d3_mt = _run_rust(
            rust_bin,
            [
                "query",
                "--index",
                rs_htmm,
                "--queries",
                q_bin,
                "--mode",
                "dense",
                "--beams",
                "8,24,44",
                "--top-k",
                "10",
                "--warmup",
                "2",
                "--repeats",
                "3",
                "--threads",
                "8",
            ],
        )
        out_report["scale_100k_depth3_auto_tiered"] = {
            "py_build_ms": py_d3_build_ms,
            "rs_build_ms": rs_d3_b["build_ms"],
            "build_speedup_x": py_d3_build_ms / max(1e-9, rs_d3_b["build_ms"]),
            "py_1t_ms": py_d3_1t_ms,
            "rs_1t_ms": rs_d3_1t["mean_latency_ms"],
            "query_1t_speedup_x": py_d3_1t_ms / max(1e-9, rs_d3_1t["mean_latency_ms"]),
            "rs_8t_qps": rs_d3_mt["qps"],
            "py_stats": eng_d3.index.structural_stats(),
            "rs_stats": rs_d3_b["stats"],
        }

    return out_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-bin", required=True)
    parser.add_argument("--bench-root", default="")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    stage1 = run_stage1_operator_parity(args.rust_bin)
    print("STAGE 1 OPERATOR PARITY: ALL PASSED (100% Top-10 ID match, <1e-4 score diff)", flush=True)
    for k, v in stage1.items():
        print(
            f"  {k:28s} | top1={v['top1_match_pct']:5.1f}% | exact10={v['exact_topk_id_match_pct']:5.1f}% "
            f"| max_diff={v['max_score_diff']:.2e}",
            flush=True,
        )

    report = {"stage1_operator_parity": stage1}
    if args.bench_root and os.path.isdir(args.bench_root):
        report["stage2_real_corpora"] = run_stage2_real_corpora(args.rust_bin, args.bench_root)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
