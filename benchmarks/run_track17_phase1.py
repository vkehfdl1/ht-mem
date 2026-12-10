import argparse
import copy
import json
import math
import os
import re
import time
import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

from ht_mem import (
    HTMemConfig,
    HTMemEngine,
    assert_zero_leakage,
    evaluate_full_metrics,
    l2_normalize_np,
    scores_to_rankings,
)
from ht_mem.engine import _compute_nce_loss, _mine_frozen_hard_negatives
from ht_mem.lora_encoder import TopKLoRAEncoder
from ht_mem.math_ops import cleanup_torch_cache
from ht_mem.neural_modules import build_content_mask
from ht_mem.sparse_encoder import SpladeEncoder

HERB_T1_PRODUCTS = [
    "ActionGenie",
    "CoachForce",
    "ContextForce",
    "EdgeForce",
    "ExplainabilityForce",
    "ForecastForce",
    "KnowledgeForce",
    "LeadForce",
    "MonitorForce",
    "SearchFlow",
    "SecurityForce",
    "SummarizeForce",
    "SupportForce",
    "WorkFlowGenie",
]
HERB_T2_PRODUCTS = [
    "AnomalyForce",
    "AutoTuneForce",
    "ConnectForce",
    "FlowForce",
    "PersonalizeForce",
    "ProposalForce",
    "TrendForce",
    "VizForce",
]
HERB_T3_PRODUCTS = [
    "CollaborateForce",
    "CollaborationForce",
    "ContentForce",
    "FeedbackForce",
    "InsightForce",
    "PitchForce",
    "SearchForce",
    "SentimentForce",
]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _per_query_ndcg10(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], qids: list[str]) -> np.ndarray:
    vals = np.zeros(len(qids), dtype=np.float64)
    for qi, qid in enumerate(qids):
        rel_map = qrels.get(qid, {})
        pos_rel = {d: r for d, r in rel_map.items() if r > 0}
        if not pos_rel:
            continue
        ranked = rankings.get(qid, [])[:10]
        dcg = 0.0
        for r_idx, doc_id in enumerate(ranked):
            rel = pos_rel.get(doc_id, 0)
            if rel > 0:
                dcg += (2.0**rel - 1.0) / math.log2(r_idx + 2.0)
        ideal = sorted(pos_rel.values(), reverse=True)[:10]
        idcg = sum((2.0**rel - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(ideal))
        vals[qi] = (dcg / idcg) if idcg > 0 else 0.0
    return vals


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean()) if n > 0 else 0.0
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "p_value": 1.0, "ci_lo": 0.0, "ci_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    p_lo = float((np.sum(boot_means <= 0.0) + 1.0) / (n_boot + 1.0))
    p_hi = float((np.sum(boot_means >= 0.0) + 1.0) / (n_boot + 1.0))
    p_val = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "diff": round(obs, 6),
        "p_value": round(p_val, 6),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
    }


def _agg_seed_metrics(per_seed_dicts: list[dict], per_seed_pq: list[np.ndarray]) -> dict:
    keys = ["nDCG@10", "MRR@10", "Recall@10", "Recall@20", "AllGold@10", "Recall@2"]
    out: dict = {}
    for k in keys:
        if all(k in d for d in per_seed_dicts):
            vals = [float(d[k]) for d in per_seed_dicts]
            out[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
                "per_seed": [round(v, 4) for v in vals],
            }
    out["_pq_mean"] = np.mean(np.stack(per_seed_pq, axis=0), axis=0)
    out["_pq_seeds"] = per_seed_pq
    return out


def _strip_internal(obj):
    if isinstance(obj, dict):
        return {k: _strip_internal(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_internal(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj

def _to_json_full(obj):
    if isinstance(obj, dict):
        return {k: _to_json_full(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_full(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _restore_partial_summary(summary: dict) -> dict:
    for v in summary.values():
        if isinstance(v, dict):
            if "_pq_mean" in v:
                v["_pq_mean"] = np.asarray(v["_pq_mean"], dtype=np.float64)
            if "_pq_seeds" in v:
                v["_pq_seeds"] = [np.asarray(x, dtype=np.float64) for x in v["_pq_seeds"]]
    return summary


def _pairwise_sig(agg_a: dict, agg_b: dict, n_boot: int = 10000) -> dict:
    res = _paired_bootstrap(agg_a["_pq_mean"], agg_b["_pq_mean"], n_boot=n_boot, seed=42)
    sa = agg_a["_pq_seeds"]
    sb = agg_b["_pq_seeds"]
    n_s = min(len(sa), len(sb))
    wins = 0
    seed_pvals = []
    for i in range(n_s):
        ma = float(np.mean(sa[i]))
        mb = float(np.mean(sb[i]))
        if ma > mb:
            wins += 1
        sp = _paired_bootstrap(sa[i], sb[i], n_boot=min(2000, n_boot), seed=100 + i)
        seed_pvals.append(round(sp["p_value"], 4))
    res["wins"] = int(wins)
    res["n_seeds"] = int(n_s)
    res["per_seed_pvals"] = seed_pvals
    return res


def _compute_rank_stats(score_mat: np.ndarray) -> dict:
    mat = np.asarray(score_mat, dtype=np.float32)
    centered = mat - mat.mean(axis=1, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    s = np.asarray(s, dtype=np.float64)
    s_max = float(s[0]) if len(s) > 0 else 1.0
    hard_1e4 = int(np.sum(s > 1e-4 * s_max))
    p = s / max(1e-12, float(s.sum()))
    p_nz = p[p > 1e-15]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz)))) if len(p_nz) > 0 else 0.0
    sq = s * s
    cum = np.cumsum(sq) / max(1e-12, float(sq.sum()))
    rank99 = int(np.searchsorted(cum, 0.99) + 1) if len(cum) > 0 else 0
    return {
        "hard_rank_1e4": hard_1e4,
        "effective_rank": round(eff_rank, 2),
        "energy_rank_99": rank99,
    }


def _format_herb_item(pname: str, kind: str, item: dict) -> str:
    if kind == "slack":
        ch = item.get("Channel", {})
        ch_name = ch.get("name", "") if isinstance(ch, dict) else str(ch)
        msg = item.get("Message", {})
        user = msg.get("User", {}) if isinstance(msg, dict) else {}
        uid = user.get("userId", "") if isinstance(user, dict) else ""
        ts = user.get("timestamp", "") if isinstance(user, dict) else ""
        txt = user.get("text", "") if isinstance(user, dict) else ""
        replies = item.get("ThreadReplies") or []
        rep_txt = " ".join(
            str(r.get("User", {}).get("text", "") if isinstance(r, dict) and isinstance(r.get("User"), dict) else "")
            for r in replies[:4]
        ).strip()
        body = f"{txt} {rep_txt}".strip()
        return f"[HERB Slack | {pname} | #{ch_name} | {uid} | {ts}] {body}".strip()
    if kind == "documents":
        dtype = item.get("type", "")
        author = item.get("author", "")
        content = item.get("content", "")
        return f"[HERB Document | {pname} | {dtype} | {author}] {content}".strip()
    if kind == "meeting_transcripts":
        dtype = item.get("document_type", "")
        tr = item.get("transcript", "")
        return f"[HERB Meeting | {pname} | {dtype}] {tr}".strip()
    if kind == "meeting_chats":
        txt = item.get("text", "")
        return f"[HERB MeetingChat | {pname}] {txt}".strip()
    if kind == "urls":
        link = item.get("link", "")
        desc = item.get("description", "")
        return f"[HERB URL | {pname} | {link}] {desc}".strip()
    if kind == "prs":
        title = item.get("title", "")
        summary = item.get("summary", "")
        state = item.get("state", "")
        return f"[HERB PR | {pname} | {state}] {title}\n{summary}".strip()
    return str(item)


def load_herb_dataset() -> dict:
    all_prods = HERB_T1_PRODUCTS + HERB_T2_PRODUCTS + HERB_T3_PRODUCTS
    stage_of = {}
    for p in HERB_T1_PRODUCTS:
        stage_of[p] = "T1"
    for p in HERB_T2_PRODUCTS:
        stage_of[p] = "T2"
    for p in HERB_T3_PRODUCTS:
        stage_of[p] = "T3"

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    doc_stages: list[str] = []
    doc_seen: set[str] = set()
    stage_queries: dict[str, list[tuple[str, str, list[str]]]] = {"T1": [], "T2": [], "T3": []}

    for pname in all_prods:
        fpath = hf_hub_download("Salesforce/HERB", f"products/{pname}.json", repo_type="dataset")
        with open(fpath, "r", encoding="utf-8") as f:
            pdata = json.load(f)
        st = stage_of[pname]
        for kind in ("slack", "documents", "meeting_transcripts", "meeting_chats", "urls", "prs"):
            for item in pdata.get(kind, []):
                did = str(item.get("id", ""))
                if not did or did in doc_seen:
                    continue
                doc_seen.add(did)
                doc_ids.append(did)
                doc_texts.append(_format_herb_item(pname, kind, item))
                doc_stages.append(st)
        for qi, qobj in enumerate(pdata.get("answerable_questions", [])):
            qtext = str(qobj.get("question", "")).strip()
            cits = [str(c) for c in (qobj.get("citations") or []) if str(c) in doc_seen]
            cits = list(dict.fromkeys(cits))
            if qtext and cits:
                stage_queries[st].append((f"herb_{pname}_{qi}", qtext, cits))

    doc_map = {d: i for i, d in enumerate(doc_ids)}
    t1_doc_idx = np.asarray([i for i, s in enumerate(doc_stages) if s == "T1"], dtype=np.int32)
    t2_doc_idx = np.asarray([i for i, s in enumerate(doc_stages) if s == "T2"], dtype=np.int32)
    t3_doc_idx = np.asarray([i for i, s in enumerate(doc_stages) if s == "T3"], dtype=np.int32)

    t12_qs = stage_queries["T1"] + stage_queries["T2"]
    t3_qs = stage_queries["T3"]
    rng = np.random.default_rng(42)
    perm_3a = rng.permutation(len(t12_qs))
    val_n = max(20, int(0.15 * len(t12_qs)))
    val_3a = [t12_qs[int(i)] for i in perm_3a[:val_n]]
    fit_3a = [t12_qs[int(i)] for i in perm_3a[val_n:]]

    t1_all = stage_queries["T1"]
    perm_t1 = np.random.default_rng(42).permutation(len(t1_all))
    n_t1_test = int(round(0.20 * len(t1_all)))
    n_t1_val = int(round(0.15 * len(t1_all)))
    t1_test = [t1_all[int(i)] for i in perm_t1[:n_t1_test]]
    t1_val = [t1_all[int(i)] for i in perm_t1[n_t1_test : n_t1_test + n_t1_val]]
    t1_fit = [t1_all[int(i)] for i in perm_t1[n_t1_test + n_t1_val :]]

    def _pack_split(rows):
        qids = [r[0] for r in rows]
        qtexts = [r[1] for r in rows]
        qrels = {r[0]: {cid: 1 for cid in r[2]} for r in rows}
        pos = [[doc_map[cid] for cid in r[2]] for r in rows]
        return qids, qtexts, qrels, pos

    f3_ids, f3_tx, f3_qr, f3_pos = _pack_split(fit_3a)
    v3_ids, v3_tx, v3_qr, v3_pos = _pack_split(val_3a)
    e3_ids, e3_tx, e3_qr, e3_pos = _pack_split(t3_qs)
    assert_zero_leakage(f3_ids, f3_tx, e3_ids, e3_tx, val_qids=v3_ids, val_texts=v3_tx)

    st1_f = _pack_split(t1_fit)
    st1_v = _pack_split(t1_val)
    st1_e = _pack_split(t1_test)
    st2_e = _pack_split(stage_queries["T2"])
    st3_e = _pack_split(stage_queries["T3"])
    assert_zero_leakage(st1_f[0], st1_f[1], st1_e[0] + st2_e[0] + st3_e[0], st1_e[1] + st2_e[1] + st3_e[1], val_qids=st1_v[0], val_texts=st1_v[1])

    t1_doc_set = set(doc_ids[int(i)] for i in t1_doc_idx)
    t2_doc_set = set(doc_ids[int(i)] for i in t2_doc_idx)
    t3_doc_set = set(doc_ids[int(i)] for i in t3_doc_idx)
    assert len(t1_doc_set & t2_doc_set) == 0 and len(t1_doc_set & t3_doc_set) == 0 and len(t2_doc_set & t3_doc_set) == 0

    return {
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "doc_map": doc_map,
        "herb_3a": {
            "fit": (f3_ids, f3_tx, f3_qr, f3_pos),
            "val": (v3_ids, v3_tx, v3_qr, v3_pos),
            "test": (e3_ids, e3_tx, e3_qr, e3_pos),
        },
        "stream": {
            "t1_doc_idx": t1_doc_idx,
            "t2_doc_idx": t2_doc_idx,
            "t3_doc_idx": t3_doc_idx,
            "t1_fit": st1_f,
            "t1_val": st1_v,
            "t1_test": st1_e,
            "t2_test": st2_e,
            "t3_test": st3_e,
        },
    }


def load_multihop_dataset() -> dict:
    cp = hf_hub_download("yixuantt/MultiHopRAG", "corpus.json", repo_type="dataset")
    qp = hf_hub_download("yixuantt/MultiHopRAG", "MultiHopRAG.json", repo_type="dataset")
    with open(cp, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(qp, "r", encoding="utf-8") as f:
        qa = json.load(f)

    doc_ids = [str(d["url"]) for d in corpus]
    doc_texts = [f"{d.get('title', '')}\n{d.get('body', '')}".strip() for d in corpus]
    doc_map = {d: i for i, d in enumerate(doc_ids)}

    rows = []
    seen_norm: set[str] = set()
    for i, item in enumerate(qa):
        if item.get("question_type") == "null_query":
            continue
        qtext = str(item.get("query", "")).strip()
        nt = _norm_text(qtext)
        if not qtext or nt in seen_norm:
            continue
        golds = list(dict.fromkeys(str(e["url"]) for e in item.get("evidence_list", []) if str(e.get("url", "")) in doc_map))
        if not golds:
            continue
        seen_norm.add(nt)
        rows.append((f"mh_{i}", qtext, golds))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rows))
    n_tot = len(rows)
    n_test = int(round(0.20 * n_tot))
    n_val = int(round(0.10 * n_tot))
    te_rows = [rows[int(i)] for i in perm[:n_test]]
    va_rows = [rows[int(i)] for i in perm[n_test : n_test + n_val]]
    fi_rows = [rows[int(i)] for i in perm[n_test + n_val :]]

    def _pack(rs):
        qids = [r[0] for r in rs]
        qtx = [r[1] for r in rs]
        qrels = {r[0]: {u: 1 for u in r[2]} for r in rs}
        pos = [[doc_map[u] for u in r[2]] for r in rs]
        return qids, qtx, qrels, pos

    fi = _pack(fi_rows)
    va = _pack(va_rows)
    te = _pack(te_rows)
    assert_zero_leakage(fi[0], fi[1], te[0], te[1], val_qids=va[0], val_texts=va[1])
    return {"doc_ids": doc_ids, "doc_texts": doc_texts, "doc_map": doc_map, "fit": fi, "val": va, "test": te}


def load_limit_full_dataset() -> dict:
    ds_c = load_dataset("orionweller/LIMIT", "corpus", split="corpus")
    ds_q = load_dataset("orionweller/LIMIT", "queries", split="queries")
    ds_r = load_dataset("orionweller/LIMIT", "default", split="test")

    doc_ids = [str(x["_id"]) for x in ds_c]
    doc_texts = [f"{x.get('title', '')} {x.get('text', '')}".strip() for x in ds_c]
    doc_map = {d: i for i, d in enumerate(doc_ids)}

    qrel_by_q: dict[str, list[str]] = {}
    for row in ds_r:
        if int(row.get("score", 1)) > 0:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            if cid in doc_map:
                qrel_by_q.setdefault(qid, []).append(cid)

    rows = []
    for x in ds_q:
        qid = str(x["_id"])
        qtx = str(x["text"]).strip()
        cids = list(dict.fromkeys(qrel_by_q.get(qid, [])))
        if qtx and cids:
            rows.append((qid, qtx, cids))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rows))
    te_rows = [rows[int(i)] for i in perm[:150]]
    va_rows = [rows[int(i)] for i in perm[150:300]]
    fi_rows = [rows[int(i)] for i in perm[300:]]

    def _pack(rs):
        qids = [r[0] for r in rs]
        qtx = [r[1] for r in rs]
        qrels = {r[0]: {u: 1 for u in r[2]} for r in rs}
        pos = [[doc_map[u] for u in r[2]] for r in rs]
        return qids, qtx, qrels, pos

    fi = _pack(fi_rows)
    va = _pack(va_rows)
    te = _pack(te_rows)
    assert_zero_leakage(fi[0], fi[1], te[0], te[1], val_qids=va[0], val_texts=va[1])
    return {"doc_ids": doc_ids, "doc_texts": doc_texts, "doc_map": doc_map, "fit": fi, "val": va, "test": te}


def encode_dense_cached(
    cache_path: str,
    doc_texts: list[str],
    query_groups: dict[str, list[str]],
    backbone_name: str,
    device: torch.device,
    doc_batch_size: int = 128,
) -> dict[str, np.ndarray]:
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        if "doc_embs" in z and all(f"q_{k}" in z for k in query_groups):
            out = {"doc_embs": z["doc_embs"].astype(np.float32, copy=False)}
            for k in query_groups:
                out[k] = z[f"q_{k}"].astype(np.float32, copy=False)
            return out

    enc = TopKLoRAEncoder(model_name=backbone_name, top_k_layers=0, device=device)
    doc_embs = l2_normalize_np(enc.encode_documents(doc_texts, max_len=384, batch_size=doc_batch_size).numpy())
    save_dict = {"doc_embs": doc_embs}
    out = {"doc_embs": doc_embs}
    with torch.no_grad():
        for k, qs in query_groups.items():
            parts = []
            for s in range(0, len(qs), 128):
                _, cn, _ = enc.forward_texts(qs[s : s + 128], max_len=128)
                parts.append(cn.detach().cpu().numpy())
            q_arr = l2_normalize_np(np.vstack(parts)) if parts else np.zeros((0, doc_embs.shape[1]), dtype=np.float32)
            save_dict[f"q_{k}"] = q_arr
            out[k] = q_arr
    del enc
    cleanup_torch_cache()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, **save_dict)
    return out


def encode_sparse_cached(
    cache_dir: str,
    prefix: str,
    doc_texts: list[str],
    query_groups: dict[str, list[str]],
    device_str: str,
    batch_size: int = 128,
) -> dict[str, sparse.csr_matrix]:
    doc_p = os.path.join(cache_dir, f"{prefix}_doc_sparse.npz")
    q_paths = {k: os.path.join(cache_dir, f"{prefix}_q_{k}_sparse.npz") for k in query_groups}
    if os.path.exists(doc_p) and all(os.path.exists(p) for p in q_paths.values()):
        out = {"doc_sparse": sparse.load_npz(doc_p).tocsr()}
        for k, p in q_paths.items():
            out[k] = sparse.load_npz(p).tocsr()
        return out

    snapshot_download("nlpai-lab/KURE-Sparse-nano", allow_patterns=["1_ShiftedTopKSpladePooling/*"])
    sp = SpladeEncoder("nlpai-lab/KURE-Sparse-nano", device=device_str)
    doc_sp = sp.encode_to_csr(doc_texts, is_query=False, max_length=256, batch_size=batch_size, top_k=256, min_val=0.01)
    os.makedirs(cache_dir, exist_ok=True)
    sparse.save_npz(doc_p, doc_sp)
    out = {"doc_sparse": doc_sp}
    for k, qs in query_groups.items():
        q_sp = sp.encode_to_csr(qs, is_query=True, max_length=128, batch_size=batch_size, top_k=256, min_val=0.01)
        sparse.save_npz(q_paths[k], q_sp)
        out[k] = q_sp
    del sp
    cleanup_torch_cache()
    return out


def fit_query_lora_fullscan(
    doc_embs: np.ndarray,
    doc_ids: list[str],
    fit_qs: list[str],
    fit_pos: list[list[int]],
    val_qs: list[str],
    val_qids: list[str],
    val_qrels: dict,
    te_qs: list[str],
    backbone_name: str,
    device: torch.device,
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 24,
    proj_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    enc = TopKLoRAEncoder(model_name=backbone_name, top_k_layers=3, rank=12, alpha=24.0, dropout=0.08, device=device)
    h_tr, ids_tr, m_tr, cls_tr_f = enc.precompute_prefix_states(fit_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_va, ids_va, m_va, cls_va_f = enc.precompute_prefix_states(val_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_te, ids_te, m_te, _ = enc.precompute_prefix_states(te_qs, max_len=128, batch_size=32, return_input_ids=True)

    proj_t = torch.from_numpy(proj_mat.astype(np.float32)).to(device) if proj_mat is not None else None
    out_dim = int(doc_embs.shape[1])
    head = nn.Linear(enc.output_dim, out_dim, bias=False).to(device) if proj_t is not None else None
    if head is not None:
        with torch.no_grad():
            head.weight.copy_(proj_t.T)

    log_temp = nn.Parameter(torch.tensor(math.log(18.0), dtype=torch.float32, device=device))
    params = list(enc.trainable_parameters()) + [log_temp] + (list(head.parameters()) if head is not None else [])
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    k_t = torch.from_numpy(doc_embs).to(device)
    cls_tr_proj = l2_normalize_np(cls_tr_f.numpy() @ proj_mat) if proj_mat is not None else cls_tr_f.numpy()
    hard_negs = _mine_frozen_hard_negatives(cls_tr_proj, doc_embs, fit_pos, top_k=64)
    pos_sets = [set(p) for p in fit_pos]

    def _encode_q(h_pre, ids, mask):
        parts = []
        with torch.no_grad():
            for s in range(0, len(h_pre), 64):
                e = min(len(h_pre), s + 64)
                ib = ids[s:e].to(device) if enc.needs_input_ids else None
                _, cn = enc.forward_from_prefix(h_pre[s:e].to(device), mask[s:e].to(device), input_ids=ib)
                if head is not None:
                    cn = F.normalize(head(cn), p=2, dim=-1)
                parts.append(cn.cpu().numpy())
        return l2_normalize_np(np.vstack(parts))

    best_val = evaluate_full_metrics(scores_to_rankings(_encode_q(h_va, ids_va, m_va) @ doc_embs.T, val_qids, doc_ids, top_k=50), val_qrels, ks=(10,))["nDCG@10"]
    best_lora = enc.lora_state_dict()
    best_head = copy.deepcopy(head.state_dict()) if head is not None else None
    best_lt = float(log_temp.item())

    for _ in range(epochs):
        enc.set_lora_train_mode(True)
        if head is not None:
            head.train()
        perm = rng.permutation(len(fit_qs))
        for start in range(0, len(fit_qs), batch_size):
            b_idx = perm[start : start + batch_size]
            ib = ids_tr[b_idx].to(device) if enc.needs_input_ids else None
            opt.zero_grad(set_to_none=True)
            _, cn = enc.forward_from_prefix(h_tr[b_idx].to(device), m_tr[b_idx].to(device), input_ids=ib)
            q_out = F.normalize(head(cn), p=2, dim=-1) if head is not None else cn
            cls_f_b = cls_tr_f[b_idx].to(device)
            loss_anchor = (1.0 - (cn * cls_f_b).sum(dim=-1)).mean()
            temp = torch.exp(log_temp).clamp(4.0, 48.0)

            loss_nce = torch.zeros((), device=device)
            cnt = 0
            for bi, qi in enumerate(b_idx):
                qi = int(qi)
                plist = fit_pos[qi]
                if not plist:
                    continue
                psub = [plist[int(x)] for x in rng.choice(len(plist), size=8, replace=False)] if len(plist) > 8 else plist
                hp = hard_negs[qi]
                hn = [hp[int(x)] for x in rng.choice(len(hp), size=6, replace=False)] if len(hp) > 6 else list(hp)
                rn = [int(x) for x in rng.integers(0, len(doc_embs), size=58) if int(x) not in pos_sets[qi]]
                negs = list(dict.fromkeys(hn + rn))
                if not negs:
                    continue
                qv = q_out[bi : bi + 1]
                ps = torch.mm(qv, k_t[psub].T).squeeze(0) * temp
                ns = torch.mm(qv, k_t[negs].T).squeeze(0) * temp
                loss_nce = loss_nce + _compute_nce_loss(ps, ns, "hybrid")
                cnt += 1
            if cnt == 0:
                continue
            loss = (loss_nce / cnt) + 0.20 * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()
        sched.step()

        enc.set_lora_train_mode(False)
        if head is not None:
            head.eval()
        vq = _encode_q(h_va, ids_va, m_va)
        vn = evaluate_full_metrics(scores_to_rankings(vq @ doc_embs.T, val_qids, doc_ids, top_k=50), val_qrels, ks=(10,))["nDCG@10"]
        if vn > best_val:
            best_val = vn
            best_lora = enc.lora_state_dict()
            best_head = copy.deepcopy(head.state_dict()) if head is not None else None
            best_lt = float(log_temp.item())

    enc.load_lora_state_dict(best_lora)
    if head is not None and best_head is not None:
        head.load_state_dict(best_head)
    with torch.no_grad():
        log_temp.fill_(best_lt)
    enc.set_lora_train_mode(False)
    if head is not None:
        head.eval()
    val_scores = _encode_q(h_va, ids_va, m_va) @ doc_embs.T
    te_scores = _encode_q(h_te, ids_te, m_te) @ doc_embs.T
    n_params = sum(p.numel() for p in params)
    del enc, head, k_t
    cleanup_torch_cache()
    return val_scores, te_scores, float(best_val), int(n_params)


class PolyEncoderHead(nn.Module):
    def __init__(self, dim: int, m_codes: int = 32):
        super().__init__()
        self.dim = dim
        self.m_codes = m_codes
        self.codes = nn.Parameter(torch.randn(m_codes, dim) * 0.02)
        self.code_proj = nn.Linear(dim, dim, bias=False)
        self.view_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.code_proj.weight)
        nn.init.zeros_(self.view_proj.weight)
        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0), dtype=torch.float32))
        self.log_poly_temp = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def encode_views(self, h_tok: torch.Tensor, cls_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k = self.code_proj(h_tok)
        att = torch.einsum("md,bld->bml", self.codes, k) / math.sqrt(self.dim)
        att = att.masked_fill(~mask.bool().unsqueeze(1), -1e4)
        w = F.softmax(att, dim=-1)
        ctx = torch.bmm(w, h_tok)
        views = F.normalize(cls_norm.unsqueeze(1) + 0.5 * self.view_proj(ctx), p=2, dim=-1)
        return views

    def score_docs(self, views: torch.Tensor, doc_k: torch.Tensor) -> torch.Tensor:
        sims = torch.einsum("bmd,nd->bmn", views, doc_k)
        pt = torch.exp(self.log_poly_temp).clamp(1.0, 32.0)
        w = F.softmax(sims * pt, dim=1)
        return (w * sims).sum(dim=1)


def fit_poly_encoder_fullscan(
    doc_embs: np.ndarray,
    doc_ids: list[str],
    fit_qs: list[str],
    fit_pos: list[list[int]],
    val_qs: list[str],
    val_qids: list[str],
    val_qrels: dict,
    te_qs: list[str],
    backbone_name: str,
    device: torch.device,
    m_codes: int = 32,
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    enc = TopKLoRAEncoder(model_name=backbone_name, top_k_layers=3, rank=12, alpha=24.0, dropout=0.08, device=device)
    poly = PolyEncoderHead(dim=int(doc_embs.shape[1]), m_codes=m_codes).to(device)
    h_tr, ids_tr, m_tr, cls_tr_f = enc.precompute_prefix_states(fit_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_va, ids_va, m_va, _ = enc.precompute_prefix_states(val_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_te, ids_te, m_te, _ = enc.precompute_prefix_states(te_qs, max_len=128, batch_size=32, return_input_ids=True)

    opt = torch.optim.AdamW(
        [
            {"params": enc.trainable_parameters(), "lr": 3e-4},
            {"params": list(poly.parameters()), "lr": 2e-3},
        ],
        weight_decay=1.5e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    k_t = torch.from_numpy(doc_embs).to(device)
    hard_negs = _mine_frozen_hard_negatives(cls_tr_f.numpy(), doc_embs, fit_pos, top_k=64)
    pos_sets = [set(p) for p in fit_pos]

    def _score_all(h_pre, ids, mask):
        out_rows = []
        with torch.no_grad():
            for s in range(0, len(h_pre), 16):
                e = min(len(h_pre), s + 16)
                ib = ids[s:e].to(device) if enc.needs_input_ids else None
                ht, cn = enc.forward_from_prefix(h_pre[s:e].to(device), mask[s:e].to(device), input_ids=ib)
                views = poly.encode_views(ht, cn, mask[s:e].to(device))
                sc_chunks = []
                for ds in range(0, len(doc_embs), 8192):
                    de = min(len(doc_embs), ds + 8192)
                    sc_chunks.append(poly.score_docs(views, k_t[ds:de]).cpu().numpy())
                out_rows.append(np.concatenate(sc_chunks, axis=1))
        return np.vstack(out_rows).astype(np.float32)

    poly.eval()
    enc.set_lora_train_mode(False)
    best_val = evaluate_full_metrics(scores_to_rankings(_score_all(h_va, ids_va, m_va), val_qids, doc_ids, top_k=50), val_qrels, ks=(10,))["nDCG@10"]
    best_lora = enc.lora_state_dict()
    best_poly = copy.deepcopy(poly.state_dict())

    for _ in range(epochs):
        enc.set_lora_train_mode(True)
        poly.train()
        perm = rng.permutation(len(fit_qs))
        for start in range(0, len(fit_qs), batch_size):
            b_idx = perm[start : start + batch_size]
            ib = ids_tr[b_idx].to(device) if enc.needs_input_ids else None
            opt.zero_grad(set_to_none=True)
            ht, cn = enc.forward_from_prefix(h_tr[b_idx].to(device), m_tr[b_idx].to(device), input_ids=ib)
            views = poly.encode_views(ht, cn, m_tr[b_idx].to(device))
            cls_f_b = cls_tr_f[b_idx].to(device)
            loss_anchor = (1.0 - (cn * cls_f_b).sum(dim=-1)).mean()
            temp = torch.exp(poly.log_temp).clamp(4.0, 48.0)

            loss_nce = torch.zeros((), device=device)
            cnt = 0
            for bi, qi in enumerate(b_idx):
                qi = int(qi)
                plist = fit_pos[qi]
                if not plist:
                    continue
                psub = [plist[int(x)] for x in rng.choice(len(plist), size=8, replace=False)] if len(plist) > 8 else plist
                hp = hard_negs[qi]
                hn = [hp[int(x)] for x in rng.choice(len(hp), size=6, replace=False)] if len(hp) > 6 else list(hp)
                rn = [int(x) for x in rng.integers(0, len(doc_embs), size=58) if int(x) not in pos_sets[qi]]
                negs = list(dict.fromkeys(hn + rn))
                if not negs:
                    continue
                vb = views[bi : bi + 1]
                ps = poly.score_docs(vb, k_t[psub]).squeeze(0) * temp
                ns = poly.score_docs(vb, k_t[negs]).squeeze(0) * temp
                loss_nce = loss_nce + _compute_nce_loss(ps, ns, "hybrid")
                cnt += 1
            if cnt == 0:
                continue
            loss = (loss_nce / cnt) + 0.20 * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.trainable_parameters()) + list(poly.parameters()), 1.5)
            opt.step()
        sched.step()

        enc.set_lora_train_mode(False)
        poly.eval()
        vn = evaluate_full_metrics(scores_to_rankings(_score_all(h_va, ids_va, m_va), val_qids, doc_ids, top_k=50), val_qrels, ks=(10,))["nDCG@10"]
        if vn > best_val:
            best_val = vn
            best_lora = enc.lora_state_dict()
            best_poly = copy.deepcopy(poly.state_dict())

    enc.load_lora_state_dict(best_lora)
    poly.load_state_dict(best_poly)
    enc.set_lora_train_mode(False)
    poly.eval()
    val_scores = _score_all(h_va, ids_va, m_va)
    te_scores = _score_all(h_te, ids_te, m_te)
    n_params = enc.count_trainable_params() + sum(p.numel() for p in poly.parameters())
    del enc, poly, k_t
    cleanup_torch_cache()
    return val_scores, te_scores, float(best_val), int(n_params)


def _zscore_rows(mat: np.ndarray, floor: float = 0.02) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    mu = arr.mean(axis=1, keepdims=True)
    sd = np.maximum(arr.std(axis=1, keepdims=True), floor)
    return ((arr - mu) / sd).astype(np.float32, copy=False)


def calibrate_and_fuse_hybrid(
    val_dn: np.ndarray,
    val_sp: np.ndarray,
    val_qids: list[str],
    val_qrels: dict,
    te_dn: np.ndarray,
    te_sp: np.ndarray,
    doc_ids: list[str],
) -> tuple[np.ndarray, dict]:
    val_dn_z = _zscore_rows(val_dn)
    val_sp_z = _zscore_rows(val_sp)
    te_dn_z = _zscore_rows(te_dn)
    te_sp_z = _zscore_rows(te_sp)

    best_cfg = {"mode": "zscore", "w_sparse": 0.0, "val_ndcg10": -1.0}
    for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        fused = (1.0 - w) * val_dn_z + w * val_sp_z
        rk = scores_to_rankings(fused, val_qids, doc_ids, top_k=50)
        nd = evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"]
        if nd > best_cfg["val_ndcg10"]:
            best_cfg = {"mode": "zscore", "w_sparse": float(w), "val_ndcg10": round(float(nd), 4)}

    val_dn_mm = (val_dn - val_dn.min(axis=1, keepdims=True)) / np.maximum(val_dn.max(axis=1, keepdims=True) - val_dn.min(axis=1, keepdims=True), 1e-8)
    val_sp_mm = (val_sp - val_sp.min(axis=1, keepdims=True)) / np.maximum(val_sp.max(axis=1, keepdims=True) - val_sp.min(axis=1, keepdims=True), 1e-8)
    te_dn_mm = (te_dn - te_dn.min(axis=1, keepdims=True)) / np.maximum(te_dn.max(axis=1, keepdims=True) - te_dn.min(axis=1, keepdims=True), 1e-8)
    te_sp_mm = (te_sp - te_sp.min(axis=1, keepdims=True)) / np.maximum(te_sp.max(axis=1, keepdims=True) - te_sp.min(axis=1, keepdims=True), 1e-8)
    for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        fused = (1.0 - w) * val_dn_mm + w * val_sp_mm
        rk = scores_to_rankings(fused, val_qids, doc_ids, top_k=50)
        nd = evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"]
        if nd > best_cfg["val_ndcg10"]:
            best_cfg = {"mode": "minmax", "w_sparse": float(w), "val_ndcg10": round(float(nd), 4)}

    w_best = best_cfg["w_sparse"]
    if best_cfg["mode"] == "zscore":
        te_fused = (1.0 - w_best) * te_dn_z + w_best * te_sp_z
    else:
        te_fused = (1.0 - w_best) * te_dn_mm + w_best * te_sp_mm
    return te_fused.astype(np.float32), best_cfg


class ReTreeverCrossAttnTree(nn.Module):
    def __init__(self, dim: int, depth: int = 7, attn_dim: int = 128):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.n_internal = (1 << depth) - 1
        self.n_leaves = 1 << depth
        self.node_queries = nn.Parameter(torch.randn(self.n_internal, attn_dim) * 0.05)
        self.tok_k = nn.Linear(dim, attn_dim, bias=False)
        self.tok_v = nn.Linear(dim, attn_dim, bias=False)
        self.split_w = nn.Parameter(torch.randn(self.n_internal, attn_dim) * 0.05)
        self.split_b = nn.Parameter(torch.zeros(self.n_internal))
        self.d_proj = nn.Linear(dim, self.n_internal, bias=True)
        nn.init.normal_(self.d_proj.weight, std=0.05)
        nn.init.zeros_(self.d_proj.bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def query_split_logits(self, h_tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k = self.tok_k(h_tok)
        v = self.tok_v(h_tok)
        att = torch.einsum("nd,bld->bnl", self.node_queries, k) / math.sqrt(k.shape[-1])
        att = att.masked_fill(~mask.bool().unsqueeze(1), -1e4)
        w = F.softmax(att, dim=-1)
        ctx = torch.bmm(w, v)
        return (ctx * self.split_w.unsqueeze(0)).sum(dim=-1) + self.split_b.unsqueeze(0)

    def logits_to_leaf_probs(self, logits: torch.Tensor, target_depth: int | None = None) -> torch.Tensor:
        d_lim = self.depth if target_depth is None else min(target_depth, self.depth)
        log_l = F.logsigmoid(logits)
        log_r = F.logsigmoid(-logits)
        log_cur = torch.zeros((logits.shape[0], 1), device=logits.device, dtype=logits.dtype)
        for lvl in range(d_lim):
            s = (1 << lvl) - 1
            e = (1 << (lvl + 1)) - 1
            log_cur = torch.stack([log_cur + log_l[:, s:e], log_cur + log_r[:, s:e]], dim=2).reshape(logits.shape[0], -1)
        return torch.exp(log_cur)

    def query_leaf_probs(self, h_tok: torch.Tensor, mask: torch.Tensor, target_depth: int | None = None) -> torch.Tensor:
        return self.logits_to_leaf_probs(self.query_split_logits(h_tok, mask), target_depth=target_depth)

    def doc_leaf_probs(self, doc_k: torch.Tensor, target_depth: int | None = None) -> torch.Tensor:
        return self.logits_to_leaf_probs(self.d_proj(doc_k), target_depth=target_depth)


def run_retreever_ca_audit(
    doc_embs: np.ndarray,
    doc_ids: list[str],
    seen_doc_idx: np.ndarray,
    unseen_doc_idx: np.ndarray,
    fit_qs: list[str],
    fit_pos: list[list[int]],
    val_qs: list[str],
    val_qids: list[str],
    val_qrels: dict,
    te_seen_qs: list[str],
    te_seen_qids: list[str],
    te_seen_qrels: dict,
    te_unseen_qs: list[str],
    te_unseen_qids: list[str],
    te_unseen_qrels: dict,
    backbone_name: str,
    device: torch.device,
    seed: int = 42,
    depth: int = 7,
    epochs: int = 16,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    enc = TopKLoRAEncoder(model_name=backbone_name, top_k_layers=3, rank=12, alpha=24.0, dropout=0.08, device=device)
    tree = ReTreeverCrossAttnTree(dim=int(doc_embs.shape[1]), depth=depth, attn_dim=128).to(device)

    h_tr, ids_tr, m_tr, _ = enc.precompute_prefix_states(fit_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_va, ids_va, m_va, _ = enc.precompute_prefix_states(val_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_ts, ids_ts, m_ts, _ = enc.precompute_prefix_states(te_seen_qs, max_len=128, batch_size=32, return_input_ids=True)
    h_tu, ids_tu, m_tu, _ = enc.precompute_prefix_states(te_unseen_qs, max_len=128, batch_size=32, return_input_ids=True)

    k_all = torch.from_numpy(doc_embs).to(device)
    seen_idx_t = torch.from_numpy(seen_doc_idx.astype(np.int64)).to(device)

    @torch.no_grad()
    def _audit_snapshot():
        enc.set_lora_train_mode(False)
        tree.eval()
        pd_chunks = []
        for s in range(0, len(doc_embs), 2048):
            pd_chunks.append(tree.doc_leaf_probs(k_all[s : s + 2048]))
        pd_raw = torch.cat(pd_chunks, dim=0)
        pd_norm = F.normalize(pd_raw, p=2, dim=-1)

        seen_leaf_mass = pd_raw[seen_doc_idx].mean(dim=0)
        unseen_leaf_mass = pd_raw[unseen_doc_idx].mean(dim=0)
        doc_leaf_assign = pd_raw.argmax(dim=-1).cpu().numpy()
        seen_counts = np.bincount(doc_leaf_assign[seen_doc_idx], minlength=tree.n_leaves)
        unseen_counts = np.bincount(doc_leaf_assign[unseen_doc_idx], minlength=tree.n_leaves)
        seen_dom_leaves = np.where((seen_counts > 0) & (seen_counts >= unseen_counts))[0]
        unseen_only_leaves = np.where((unseen_counts > 0) & (seen_counts == 0))[0]
        unseen_dom_leaves = np.where(unseen_counts > seen_counts)[0]

        def _q_probs(h_pre, ids, mask):
            ps = []
            for s in range(0, len(h_pre), 32):
                e = min(len(h_pre), s + 32)
                ib = ids[s:e].to(device) if enc.needs_input_ids else None
                ht, _ = enc.forward_from_prefix(h_pre[s:e].to(device), mask[s:e].to(device), input_ids=ib)
                ps.append(tree.query_leaf_probs(ht, mask[s:e].to(device)))
            return torch.cat(ps, dim=0)

        pq_s = _q_probs(h_ts, ids_ts, m_ts)
        pq_u = _q_probs(h_tu, ids_tu, m_tu)
        pq_s_n = F.normalize(pq_s, p=2, dim=-1)
        pq_u_n = F.normalize(pq_u, p=2, dim=-1)

        sc_s = torch.mm(pq_s_n, pd_norm.T)
        sc_u = torch.mm(pq_u_n, pd_norm.T)

        log_pq_u = torch.log(pq_u.clamp(min=1e-12))
        seen_dom_logp = float(log_pq_u[:, seen_dom_leaves].mean().item()) if len(seen_dom_leaves) > 0 else 0.0
        unseen_dom_logp = float(log_pq_u[:, unseen_dom_leaves].mean().item()) if len(unseen_dom_leaves) > 0 else 0.0
        unseen_only_logp = float(log_pq_u[:, unseen_only_leaves].mean().item()) if len(unseen_only_leaves) > 0 else 0.0
        mass_on_seen_dom_for_unseen_q = float(pq_u[:, seen_dom_leaves].sum(dim=-1).mean().item()) if len(seen_dom_leaves) > 0 else 0.0
        mass_on_unseen_dom_for_unseen_q = float(pq_u[:, unseen_dom_leaves].sum(dim=-1).mean().item()) if len(unseen_dom_leaves) > 0 else 0.0

        seen_doc_scores_on_unseen_q = sc_u[:, seen_doc_idx]
        unseen_doc_scores_on_unseen_q = sc_u[:, unseen_doc_idx]
        top10_unseen_q = torch.topk(sc_u, k=10, dim=-1).indices.cpu().numpy()
        seen_set = set(int(x) for x in seen_doc_idx)
        top10_stolen_by_seen_pct = 100.0 * float(np.mean([sum(1 for d in row if int(d) in seen_set) / 10.0 for row in top10_unseen_q]))

        rk_s = scores_to_rankings(sc_s.cpu().numpy(), te_seen_qids, doc_ids, top_k=50)
        rk_u = scores_to_rankings(sc_u.cpu().numpy(), te_unseen_qids, doc_ids, top_k=50)
        m_s = evaluate_full_metrics(rk_s, te_seen_qrels, ks=(10,))["nDCG@10"]
        m_u = evaluate_full_metrics(rk_u, te_unseen_qrels, ks=(10,))["nDCG@10"]

        return {
            "seen_test_ndcg10": round(float(m_s), 4),
            "unseen_test_ndcg10": round(float(m_u), 4),
            "n_seen_dom_leaves": int(len(seen_dom_leaves)),
            "n_unseen_dom_leaves": int(len(unseen_dom_leaves)),
            "n_unseen_only_leaves": int(len(unseen_only_leaves)),
            "unseen_q_mass_on_seen_dom_leaves": round(mass_on_seen_dom_for_unseen_q, 4),
            "unseen_q_mass_on_unseen_dom_leaves": round(mass_on_unseen_dom_for_unseen_q, 4),
            "unseen_q_mean_logp_seen_dom_leaves": round(seen_dom_logp, 4),
            "unseen_q_mean_logp_unseen_dom_leaves": round(unseen_dom_logp, 4),
            "unseen_q_mean_logp_unseen_only_leaves": round(unseen_only_logp, 4),
            "unseen_q_mean_score_seen_docs": round(float(seen_doc_scores_on_unseen_q.mean().item()), 4),
            "unseen_q_mean_score_unseen_docs": round(float(unseen_doc_scores_on_unseen_q.mean().item()), 4),
            "unseen_q_p95_score_seen_docs": round(float(torch.quantile(seen_doc_scores_on_unseen_q.reshape(-1), 0.95).item()), 4),
            "unseen_q_p95_score_unseen_docs": round(float(torch.quantile(unseen_doc_scores_on_unseen_q.reshape(-1), 0.95).item()), 4),
            "unseen_q_top10_stolen_by_seen_docs_pct": round(top10_stolen_by_seen_pct, 2),
            "seen_vs_unseen_leaf_cosine": round(float(F.cosine_similarity(seen_leaf_mass.unsqueeze(0), unseen_leaf_mass.unsqueeze(0)).item()), 4),
        }

    pre_audit = _audit_snapshot()

    opt = torch.optim.AdamW(
        [
            {"params": enc.trainable_parameters(), "lr": 3e-4},
            {"params": list(tree.parameters()), "lr": 3e-3},
        ],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = -1.0
    best_lora = enc.lora_state_dict()
    best_tree = copy.deepcopy(tree.state_dict())

    for _ in range(epochs):
        enc.set_lora_train_mode(True)
        tree.train()
        perm = rng.permutation(len(fit_qs))
        for start in range(0, len(fit_qs), 24):
            b_idx = perm[start : start + 24]
            pos_pick = [fit_pos[int(i)][int(rng.integers(0, len(fit_pos[int(i)])))] for i in b_idx]
            neg_pick = seen_doc_idx[rng.integers(0, len(seen_doc_idx), size=max(48, len(b_idx) * 2))]
            pool = np.unique(np.concatenate([np.asarray(pos_pick, dtype=np.int64), neg_pick.astype(np.int64)]))
            pmap = {int(d): idx for idx, d in enumerate(pool)}
            targets = torch.tensor([pmap[int(d)] for d in pos_pick], dtype=torch.long, device=device)
            d_lvl = int(rng.integers(max(3, depth - 3), depth + 1)) if rng.random() < 0.5 else depth

            ib = ids_tr[b_idx].to(device) if enc.needs_input_ids else None
            opt.zero_grad(set_to_none=True)
            ht, _ = enc.forward_from_prefix(h_tr[b_idx].to(device), m_tr[b_idx].to(device), input_ids=ib)
            pq = F.normalize(tree.query_leaf_probs(ht, m_tr[b_idx].to(device), target_depth=d_lvl), p=2, dim=-1)
            pd = F.normalize(tree.doc_leaf_probs(k_all[pool], target_depth=d_lvl), p=2, dim=-1)
            sc = torch.exp(tree.log_scale).clamp(4.0, 48.0)
            loss = F.cross_entropy(torch.mm(pq, pd.T) * sc, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.trainable_parameters()) + list(tree.parameters()), 1.5)
            opt.step()
        sched.step()

        enc.set_lora_train_mode(False)
        tree.eval()
        with torch.no_grad():
            pd_seen = torch.cat([F.normalize(tree.doc_leaf_probs(k_all[seen_idx_t[s : s + 2048]]), p=2, dim=-1) for s in range(0, len(seen_idx_t), 2048)], dim=0)
            pq_v_parts = []
            for s in range(0, len(h_va), 32):
                e = min(len(h_va), s + 32)
                ib = ids_va[s:e].to(device) if enc.needs_input_ids else None
                ht, _ = enc.forward_from_prefix(h_va[s:e].to(device), m_va[s:e].to(device), input_ids=ib)
                pq_v_parts.append(F.normalize(tree.query_leaf_probs(ht, m_va[s:e].to(device)), p=2, dim=-1))
            pq_v = torch.cat(pq_v_parts, dim=0)
            sc_v = torch.mm(pq_v, pd_seen.T).cpu().numpy()
            seen_doc_id_list = [doc_ids[int(i)] for i in seen_doc_idx]
            rk_v = scores_to_rankings(sc_v, val_qids, seen_doc_id_list, top_k=50)
            vn = evaluate_full_metrics(rk_v, val_qrels, ks=(10,))["nDCG@10"]
            if vn > best_val:
                best_val = vn
                best_lora = enc.lora_state_dict()
                best_tree = copy.deepcopy(tree.state_dict())

    enc.load_lora_state_dict(best_lora)
    tree.load_state_dict(best_tree)
    post_audit = _audit_snapshot()
    n_params = enc.count_trainable_params() + sum(p.numel() for p in tree.parameters())
    del enc, tree, k_all
    cleanup_torch_cache()
    return {
        "best_val_ndcg10": round(float(best_val), 4),
        "params": int(n_params),
        "epoch0_before_train": pre_audit,
        "after_train": post_audit,
    }


@torch.no_grad()
def measure_t1_beam_intrusion(
    eng: HTMemEngine,
    t1_qs: list[str],
    t1_qids: list[str],
    t1_qrels: dict,
    doc_ids: list[str],
    n_t1_branches: int,
    n_t1_docs: int,
    stage1_ids: list[np.ndarray],
    stage1_scs: list[np.ndarray],
    beam_branches: int = 8,
    beam_leaves: int = 28,
) -> dict:
    eng.lora_encoder.set_lora_train_mode(False)
    eng.text_model.eval()
    tdev = eng.tree_device
    kb = min(beam_branches, eng.index.n_branches_actual)

    intruded_flags = []
    top1_intruded_flags = []
    intruded_slot_counts = []
    unintruded_score_diffs = []
    unintruded_top10_matches = []
    all_top10_matches = []
    top10_new_doc_fracs = []
    t1_scoped_top10_matches = []
    t1_scoped_score_diffs = []

    all_ids, all_scs, act_pct = eng.search_text_batch(t1_qs, beam_branches=beam_branches, beam_leaves=beam_leaves, top_k=100, batch_size=32)
    rk_unified = {t1_qids[i]: [doc_ids[int(di)] for di in all_ids[i]] for i in range(len(t1_qids))}
    rk_stage1 = {t1_qids[i]: [doc_ids[int(di)] for di in stage1_ids[i]] for i in range(len(t1_qids))}
    ndcg_unified = evaluate_full_metrics(rk_unified, t1_qrels, ks=(10,))["nDCG@10"]
    ndcg_stage1 = evaluate_full_metrics(rk_stage1, t1_qrels, ks=(10,))["nDCG@10"]

    rk_t1_scoped = {}
    for i in range(len(t1_qids)):
        t1_only = [int(di) for di in all_ids[i] if int(di) < n_t1_docs]
        rk_t1_scoped[t1_qids[i]] = [doc_ids[di] for di in t1_only]
        top10_new = sum(1 for di in all_ids[i][:10] if int(di) >= n_t1_docs)
        top10_new_doc_fracs.append(top10_new / 10.0)
        all_top10_matches.append(bool(np.array_equal(all_ids[i][:10], stage1_ids[i][:10])))

    ndcg_t1_filtered_from_unified = evaluate_full_metrics(rk_t1_scoped, t1_qrels, ks=(10,))["nDCG@10"]

    t_idx = eng.index.get_device_tensors(tdev)
    pw = max(0.0, min(0.08, float(eng.text_model.path_weight.item()) * 0.12))
    b_leaf_glob = torch.from_numpy(eng.index.branch_leaf_global_np.astype(np.int64)).to(tdev)
    for start in range(0, len(t1_qs), 32):
        end = min(len(t1_qs), start + 32)
        h_tok, cls_n, raw_m = eng.lora_encoder.forward_texts(t1_qs[start:end], max_len=eng.cfg.max_query_len)
        cmask = build_content_mask(raw_m.to(tdev), prefix_tokens=eng.lora_encoder.prefix_tokens)
        _, qb_all, r_logits, tok_cache = eng.text_model.compute_branch_queries_and_root_logits(cls_n.to(tdev), h_tok=h_tok.to(tdev), content_mask=cmask)
        top_b = torch.topk(r_logits, k=kb, dim=-1).indices.cpu().numpy()
        r_t1 = r_logits[:, :n_t1_branches]
        kb_t1 = min(beam_branches, n_t1_branches)
        top_b_t1 = torch.topk(r_t1, k=kb_t1, dim=-1).indices
        for off in range(end - start):
            qi = start + off
            n_new = int(np.sum(top_b[off] >= n_t1_branches))
            intruded = n_new > 0
            intruded_flags.append(intruded)
            top1_intruded_flags.append(bool(int(top_b[off, 0]) >= n_t1_branches))
            intruded_slot_counts.append(n_new)
            t10_match = all_top10_matches[qi]
            if not intruded:
                unintruded_top10_matches.append(t10_match)
                k_min = min(len(all_scs[qi]), len(stage1_scs[qi]), 10)
                if k_min > 0:
                    unintruded_score_diffs.append(float(np.max(np.abs(all_scs[qi][:k_min] - stage1_scs[qi][:k_min]))))

            tok_item = tuple(x[off] for x in tok_cache) if tok_cache is not None else None
            tb_i = top_b_t1[off]
            r_lp = F.log_softmax(r_t1[off] * 12.0, dim=-1)
            qb_sel = qb_all[off, tb_i, :]
            l_logits = eng.text_model.leaf_logits_selected(tb_i, qb_sel, tok_cache_item=tok_item)
            valid_sel = eng.text_model.leaf_valid_mask[tb_i]
            l_lp = F.log_softmax(l_logits * 12.0, dim=-1)
            comb_route = (0.35 * r_t1[off, tb_i].unsqueeze(1) + l_logits).masked_fill(~valid_sel, -1e9)
            comb_lp = r_lp[tb_i].unsqueeze(1) + l_lp
            kl = min(beam_leaves, int(valid_sel.sum().item()))
            top_pos = torch.topk(comb_route.reshape(-1), k=kl).indices
            max_l = eng.index.max_leaves_per_branch
            sel_b_pos = top_pos // max_l
            sel_loc_l = top_pos % max_l
            sel_b_ids = tb_i[sel_b_pos]
            sel_g_ids = b_leaf_glob[sel_b_ids, sel_loc_l]
            sel_lp = comb_lp.reshape(-1)[top_pos]
            q_leaf = qb_sel[sel_b_pos]
            if eng.cfg.use_leaf_token_attn and eng.text_model.token_cross_attn is not None and tok_item is not None:
                sel_cents = eng.text_model.leaf_centroids[sel_b_ids, sel_loc_l]
                h_sp, kt_i, vt_i, sal_i, cm_i, _ = tok_item
                q_leaf = eng.text_model.token_cross_attn.refine_leaf_queries(q_leaf, sel_cents, h_sp, kt_i, vt_i, sal_i, cm_i)
            lk = t_idx["leaf_keys"].index_select(0, sel_g_ids)
            ld = t_idx["leaf_doc_ids"].index_select(0, sel_g_ids)
            lm = t_idx["leaf_slot_mask"].index_select(0, sel_g_ids)
            sc = (torch.bmm(lk, q_leaf.unsqueeze(-1)).squeeze(-1) + pw * sel_lp.unsqueeze(1)).masked_fill(~lm, -1e9)
            tv, tp = torch.topk(sc.reshape(-1), k=min(sc.numel(), 128))
            cids = ld.reshape(-1)[tp].cpu().numpy()
            cvals = tv.cpu().numpy()
            seen_d: set[int] = set()
            u_ids, u_sc = [], []
            for di, sv in zip(cids, cvals):
                d_int = int(di)
                if d_int < 0 or d_int in seen_d:
                    continue
                seen_d.add(d_int)
                u_ids.append(d_int)
                u_sc.append(float(sv))
                if len(u_ids) >= 10:
                    break
            u_ids_arr = np.asarray(u_ids, dtype=np.int32)
            u_sc_arr = np.asarray(u_sc, dtype=np.float32)
            t1_scoped_top10_matches.append(bool(np.array_equal(u_ids_arr[:10], stage1_ids[qi][:10])))
            km = min(len(u_sc_arr), len(stage1_scs[qi]), 10)
            if km > 0:
                t1_scoped_score_diffs.append(float(np.max(np.abs(u_sc_arr[:km] - stage1_scs[qi][:km]))))

    n_q = len(t1_qs)
    n_intr = int(sum(intruded_flags))
    n_clean = n_q - n_intr
    return {
        "n_t1_queries": n_q,
        "n_t1_branches": int(n_t1_branches),
        "n_total_branches": int(eng.index.n_branches_actual),
        "beam_branches_kb": int(kb),
        "beam_intrusion_rate_pct": round(100.0 * n_intr / max(1, n_q), 2),
        "top1_branch_intrusion_pct": round(100.0 * float(np.mean(top1_intruded_flags)), 2),
        "unintruded_queries_pct": round(100.0 * n_clean / max(1, n_q), 2),
        "intruded_branch_slots_mean": round(float(np.mean(intruded_slot_counts)), 4),
        "intruded_branch_slots_max": int(np.max(intruded_slot_counts)) if intruded_slot_counts else 0,
        "unified_top10_exact_match_pct": round(100.0 * float(np.mean(all_top10_matches)), 2),
        "unified_top10_new_domain_doc_pct": round(100.0 * float(np.mean(top10_new_doc_fracs)), 2),
        "t1_scoped_top10_exact_match_pct": round(100.0 * float(np.mean(t1_scoped_top10_matches)), 2),
        "t1_scoped_top10_score_max_diff": float(np.max(t1_scoped_score_diffs)) if t1_scoped_score_diffs else 0.0,
        "stage1_t1_ndcg10": round(float(ndcg_stage1), 4),
        "unified_t1_ndcg10": round(float(ndcg_unified), 4),
        "unified_t1_filtered_to_t1_ndcg10": round(float(ndcg_t1_filtered_from_unified), 4),
        "unified_t1_ndcg10_delta": round(float(ndcg_unified - ndcg_stage1), 4),
        "active_pct": round(float(act_pct), 4),
    }


def _evaluate_htmem_ablation_suite(
    suite_name: str,
    doc_embs: np.ndarray,
    doc_ids: list[str],
    fit_tuple: tuple,
    val_tuple: tuple,
    test_tuple: tuple,
    te_q_embs: np.ndarray,
    n_branches: int,
    beam_b: int,
    beam_l: int,
    seeds: list[int],
    backbone_name: str,
    device: torch.device,
    n_boot: int,
    epochs: int = 12,
    proj_mat: np.ndarray | None = None,
    extra_beams: list[tuple[str, int, int]] | None = None,
    baseline_device: torch.device | None = None,
    partial_path: str | None = None,
) -> dict:
    bdev = baseline_device if baseline_device is not None else device
    _, fit_qs, _, fit_pos = fit_tuple
    val_qids, val_qs, val_qrels, val_pos = val_tuple
    te_qids, te_qs, te_qrels, _ = test_tuple

    fd_scores = te_q_embs @ doc_embs.T
    fd_rk = scores_to_rankings(fd_scores, te_qids, doc_ids, top_k=100)
    fd_m = evaluate_full_metrics(fd_rk, te_qrels, ks=(2, 10, 20))
    fd_pq = _per_query_ndcg10(fd_rk, te_qrels, te_qids)
    fd_agg = _agg_seed_metrics([fd_m], [fd_pq])
    fd_agg["active_pct"] = 100.0
    fd_agg["params"] = 0
    if len(doc_ids) <= 50000 and len(te_qids) <= 500:
        fd_agg["rank_stats"] = _compute_rank_stats(fd_scores)

    variants = [
        ("Abl00_Tree_MLP_Only", dict(top_k_layers=0, use_token_attn=False, use_leaf_token_routing=False, use_leaf_token_attn=False, free_slot_leaf_fill=True)),
        ("Abl10_Tree_LoRA_NoTokAttn", dict(top_k_layers=3, use_token_attn=False, use_leaf_token_routing=False, use_leaf_token_attn=False, free_slot_leaf_fill=True)),
        ("Abl01_Tree_TokAttn_NoLoRA", dict(top_k_layers=0, use_token_attn=True, use_leaf_token_routing=True, use_leaf_token_attn=True, free_slot_leaf_fill=True)),
        ("Abl11_Full_HTMEM_v42", dict(top_k_layers=3, use_token_attn=True, use_leaf_token_routing=True, use_leaf_token_attn=True, free_slot_leaf_fill=True)),
        ("Abl_NoLeafAttn", dict(top_k_layers=3, use_token_attn=True, use_leaf_token_routing=True, use_leaf_token_attn=False, free_slot_leaf_fill=True)),
        ("Abl_NoFreeSlot", dict(top_k_layers=3, use_token_attn=True, use_leaf_token_routing=True, use_leaf_token_attn=True, free_slot_leaf_fill=False)),
    ]

    summary: dict[str, dict] = {}
    if partial_path and os.path.exists(partial_path):
        with open(partial_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        summary = _restore_partial_summary(saved.get("summary", {}))
    summary["Frozen_Dense_FullScan"] = fd_agg

    def _flush_partial():
        if partial_path:
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump(_to_json_full({"suite": suite_name, "seeds": seeds, "summary": summary}), f)

    if "Matched_QueryLoRA_FullScan" not in summary or "_pq_mean" not in summary["Matched_QueryLoRA_FullScan"]:
        ql_ms, ql_pqs, ql_vals = [], [], []
        ql_params = 0
        ql_rank = None
        for sd in seeds:
            _, te_sc, bv, np_q = fit_query_lora_fullscan(
                doc_embs, doc_ids, fit_qs, fit_pos, val_qs, val_qids, val_qrels, te_qs,
                backbone_name=backbone_name, device=bdev, seed=sd, epochs=epochs, proj_mat=proj_mat,
            )
            rk = scores_to_rankings(te_sc, te_qids, doc_ids, top_k=100)
            ql_ms.append(evaluate_full_metrics(rk, te_qrels, ks=(2, 10, 20)))
            ql_pqs.append(_per_query_ndcg10(rk, te_qrels, te_qids))
            ql_vals.append(bv)
            ql_params = np_q
            if sd == seeds[0] and len(doc_ids) <= 50000 and len(te_qids) <= 500:
                ql_rank = _compute_rank_stats(te_sc)
        ql_agg = _agg_seed_metrics(ql_ms, ql_pqs)
        ql_agg["active_pct"] = 100.0
        ql_agg["best_val_ndcg10"] = round(float(np.mean(ql_vals)), 4)
        ql_agg["params"] = ql_params
        if ql_rank is not None:
            ql_agg["rank_stats"] = ql_rank
        summary["Matched_QueryLoRA_FullScan"] = ql_agg
        _flush_partial()
    ql_agg = summary["Matched_QueryLoRA_FullScan"]
    print(f"[{suite_name}] Matched_QueryLoRA_FullScan   | nDCG@10={ql_agg['nDCG@10']['mean']:.4f}±{ql_agg['nDCG@10']['std']:.4f} | AllG={ql_agg['AllGold@10']['mean']:.4f} | Act=100.00% | Params={ql_agg['params']}", flush=True)

    for vname, vopts in variants:
        if vname in summary and "_pq_mean" in summary[vname]:
            v_agg = summary[vname]
            print(f"[{suite_name}] {vname:28s} | nDCG@10={v_agg['nDCG@10']['mean']:.4f}±{v_agg['nDCG@10']['std']:.4f} | AllG={v_agg['AllGold@10']['mean']:.4f} | Act={v_agg['active_pct']:.2f}% | Params={v_agg['params']} (cached)", flush=True)
            continue
        v_ms, v_pqs, v_vals, v_acts, v_times = [], [], [], [], []
        v_params = 0
        extra_acc: dict[str, tuple[list, list, list]] = {}
        if extra_beams:
            for lbl, _, _ in extra_beams:
                extra_acc[lbl] = ([], [], [])

        for sd in seeds:
            cfg = HTMemConfig(
                depth=2,
                n_branches=n_branches,
                max_leaf_docs=32,
                balanced=True,
                partitioner="emeans_softband",
                emeans_min_n=4096,
                emeans_nepochs=5.0,
                emeans_u=0.005,
                emeans_lower_factor=0.70,
                emeans_upper_factor=1.35,
                free_slot_leaf_fill=vopts["free_slot_leaf_fill"],
                top_k_layers=vopts["top_k_layers"],
                lora_rank=12,
                lora_alpha=24.0,
                use_token_attn=vopts["use_token_attn"],
                use_leaf_token_routing=vopts["use_leaf_token_routing"],
                use_leaf_token_attn=vopts["use_leaf_token_attn"],
                backbone_name=backbone_name,
                seed=sd,
                device=str(device),
                saturation_val_threshold=1.0,
            )
            t0 = time.time()
            eng = HTMemEngine(cfg).fit_index(doc_embs)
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
                epochs=epochs,
                batch_size=24,
            )
            tr_s = time.time() - t0
            ids_l, _, act_p = eng.search_text_batch(te_qs, beam_branches=beam_b, beam_leaves=beam_l, top_k=100, batch_size=32)
            rk = {te_qids[i]: [doc_ids[int(di)] for di in ids_l[i]] for i in range(len(te_qids))}
            v_ms.append(evaluate_full_metrics(rk, te_qrels, ks=(2, 10, 20)))
            v_pqs.append(_per_query_ndcg10(rk, te_qrels, te_qids))
            v_vals.append(float(eng.fit_info.get("best_val_ndcg", 0.0)))
            v_acts.append(float(act_p))
            v_times.append(tr_s)
            v_params = int(eng.parameter_count())

            if extra_beams:
                for lbl, eb, el in extra_beams:
                    eids, _, eact = eng.search_text_batch(te_qs, beam_branches=eb, beam_leaves=el, top_k=100, batch_size=32)
                    erk = {te_qids[i]: [doc_ids[int(di)] for di in eids[i]] for i in range(len(te_qids))}
                    extra_acc[lbl][0].append(evaluate_full_metrics(erk, te_qrels, ks=(2, 10, 20)))
                    extra_acc[lbl][1].append(_per_query_ndcg10(erk, te_qrels, te_qids))
                    extra_acc[lbl][2].append(float(eact))

            del eng
            cleanup_torch_cache()

        v_agg = _agg_seed_metrics(v_ms, v_pqs)
        v_agg["active_pct"] = round(float(np.mean(v_acts)), 3)
        v_agg["best_val_ndcg10"] = round(float(np.mean(v_vals)), 4)
        v_agg["train_s_mean"] = round(float(np.mean(v_times)), 2)
        v_agg["params"] = v_params
        summary[vname] = v_agg

        if extra_beams:
            for lbl, _, _ in extra_beams:
                em, epq, eac = extra_acc[lbl]
                e_agg = _agg_seed_metrics(em, epq)
                e_agg["active_pct"] = round(float(np.mean(eac)), 3)
                e_agg["params"] = v_params
                summary[f"{vname}__{lbl}"] = e_agg

        _flush_partial()
        print(f"[{suite_name}] {vname:28s} | nDCG@10={v_agg['nDCG@10']['mean']:.4f}±{v_agg['nDCG@10']['std']:.4f} | AllG={v_agg['AllGold@10']['mean']:.4f} | Act={v_agg['active_pct']:.2f}% | Params={v_params}", flush=True)

    sig = {}
    ref_key = "Abl11_Full_HTMEM_v42"
    for k, v in summary.items():
        if k == ref_key or "__" in k:
            continue
        sig[f"{ref_key}_vs_{k}"] = _pairwise_sig(summary[ref_key], v, n_boot=n_boot)
    sig["Abl00_Tree_MLP_Only_vs_Matched_QueryLoRA_FullScan"] = _pairwise_sig(summary["Abl00_Tree_MLP_Only"], summary["Matched_QueryLoRA_FullScan"], n_boot=n_boot)
    sig["Abl01_Tree_TokAttn_NoLoRA_vs_Abl00_Tree_MLP_Only"] = _pairwise_sig(summary["Abl01_Tree_TokAttn_NoLoRA"], summary["Abl00_Tree_MLP_Only"], n_boot=n_boot)
    sig["Abl11_Full_HTMEM_v42_vs_Abl10_Tree_LoRA_NoTokAttn"] = _pairwise_sig(summary["Abl11_Full_HTMEM_v42"], summary["Abl10_Tree_LoRA_NoTokAttn"], n_boot=n_boot)

    return {
        "suite": suite_name,
        "n_docs": len(doc_ids),
        "split_sizes": {"fit": len(fit_qs), "val": len(val_qs), "test": len(te_qs)},
        "seeds": seeds,
        "summary": summary,
        "significance": sig,
    }


def _evaluate_dual_fair_suite(
    suite_name: str,
    doc_embs: np.ndarray,
    doc_sparse: sparse.csr_matrix,
    doc_ids: list[str],
    fit_tuple: tuple,
    val_tuple: tuple,
    test_tuple: tuple,
    val_q_embs: np.ndarray,
    te_q_embs: np.ndarray,
    fit_q_sp: sparse.csr_matrix,
    val_q_sp: sparse.csr_matrix,
    te_q_sp: sparse.csr_matrix,
    n_branches: int,
    beam_b: int,
    beam_l: int,
    seeds: list[int],
    backbone_name: str,
    device: torch.device,
    n_boot: int,
    epochs: int = 12,
    baseline_device: torch.device | None = None,
    partial_path: str | None = None,
) -> dict:
    bdev = baseline_device if baseline_device is not None else device
    _, fit_qs, _, fit_pos = fit_tuple
    val_qids, val_qs, val_qrels, val_pos = val_tuple
    te_qids, te_qs, te_qrels, _ = test_tuple

    val_dn_f = val_q_embs @ doc_embs.T
    te_dn_f = te_q_embs @ doc_embs.T
    t_sp0 = time.time()
    val_sp_f = (val_q_sp @ doc_sparse.T).toarray().astype(np.float32)
    te_sp_f = (te_q_sp @ doc_sparse.T).toarray().astype(np.float32)
    sp_ms_1q = (time.time() - t_sp0) * 1000.0 / max(1, len(val_qids) + len(te_qids))

    summary: dict[str, dict] = {}
    if partial_path and os.path.exists(partial_path):
        with open(partial_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        summary = _restore_partial_summary(saved.get("summary", {}))

    def _flush_dual_partial():
        if partial_path:
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump(_to_json_full({"suite": suite_name, "seeds": seeds, "summary": summary}), f)
    for name, sc in [("Frozen_Dense_FullScan", te_dn_f), ("Frozen_KURE_Sparse_FullScan", te_sp_f)]:
        rk = scores_to_rankings(sc, te_qids, doc_ids, top_k=100)
        m = evaluate_full_metrics(rk, te_qrels, ks=(2, 10, 20))
        pq = _per_query_ndcg10(rk, te_qrels, te_qids)
        agg = _agg_seed_metrics([m], [pq])
        agg["active_pct"] = 100.0
        agg["params"] = 0
        if "Sparse" in name:
            agg["full_sparse_ms_1q"] = round(sp_ms_1q, 3)
        summary[name] = agg

    fh_sc, fh_cal = calibrate_and_fuse_hybrid(val_dn_f, val_sp_f, val_qids, val_qrels, te_dn_f, te_sp_f, doc_ids)
    fh_rk = scores_to_rankings(fh_sc, te_qids, doc_ids, top_k=100)
    fh_agg = _agg_seed_metrics([evaluate_full_metrics(fh_rk, te_qrels, ks=(2, 10, 20))], [_per_query_ndcg10(fh_rk, te_qrels, te_qids)])
    fh_agg["active_pct"] = 100.0
    fh_agg["params"] = 0
    fh_agg["val_calibration"] = fh_cal
    summary["Frozen_Hybrid_FullScan"] = fh_agg

    if "QueryLoRA_Plus_FrozenSPLADE" not in summary or "_pq_mean" not in summary["QueryLoRA_Plus_FrozenSPLADE"]:
        qld_ms, qld_pqs, qlh_ms, qlh_pqs, qlh_cals = [], [], [], [], []
        ql_params = 0
        for sd in seeds:
            v_sc, t_sc, _, np_q = fit_query_lora_fullscan(
                doc_embs, doc_ids, fit_qs, fit_pos, val_qs, val_qids, val_qrels, te_qs,
                backbone_name=backbone_name, device=bdev, seed=sd, epochs=epochs,
            )
            rk_d = scores_to_rankings(t_sc, te_qids, doc_ids, top_k=100)
            qld_ms.append(evaluate_full_metrics(rk_d, te_qrels, ks=(2, 10, 20)))
            qld_pqs.append(_per_query_ndcg10(rk_d, te_qrels, te_qids))

            fused_t, cal = calibrate_and_fuse_hybrid(v_sc, val_sp_f, val_qids, val_qrels, t_sc, te_sp_f, doc_ids)
            rk_h = scores_to_rankings(fused_t, te_qids, doc_ids, top_k=100)
            qlh_ms.append(evaluate_full_metrics(rk_h, te_qrels, ks=(2, 10, 20)))
            qlh_pqs.append(_per_query_ndcg10(rk_h, te_qrels, te_qids))
            qlh_cals.append(cal)
            ql_params = np_q

        summary["QueryLoRA_Dense_FullScan"] = _agg_seed_metrics(qld_ms, qld_pqs)
        summary["QueryLoRA_Dense_FullScan"].update({"active_pct": 100.0, "params": ql_params})
        summary["QueryLoRA_Plus_FrozenSPLADE"] = _agg_seed_metrics(qlh_ms, qlh_pqs)
        summary["QueryLoRA_Plus_FrozenSPLADE"].update({"active_pct": 100.0, "params": ql_params, "val_calibrations": qlh_cals})
        _flush_dual_partial()
    print(f"[{suite_name}] QueryLoRA+SPLADE             | nDCG@10={summary['QueryLoRA_Plus_FrozenSPLADE']['nDCG@10']['mean']:.4f}±{summary['QueryLoRA_Plus_FrozenSPLADE']['nDCG@10']['std']:.4f}", flush=True)

    if "PolyEncoder_m32_Plus_FrozenSPLADE" not in summary or "_pq_mean" not in summary["PolyEncoder_m32_Plus_FrozenSPLADE"]:
        pd_ms, pd_pqs, ph_ms, ph_pqs, ph_cals = [], [], [], [], []
        poly_params = 0
        for sd in seeds:
            v_sc, t_sc, _, np_p = fit_poly_encoder_fullscan(
                doc_embs, doc_ids, fit_qs, fit_pos, val_qs, val_qids, val_qrels, te_qs,
                backbone_name=backbone_name, device=bdev, m_codes=32, seed=sd, epochs=epochs,
            )
            rk_d = scores_to_rankings(t_sc, te_qids, doc_ids, top_k=100)
            pd_ms.append(evaluate_full_metrics(rk_d, te_qrels, ks=(2, 10, 20)))
            pd_pqs.append(_per_query_ndcg10(rk_d, te_qrels, te_qids))

            fused_t, cal = calibrate_and_fuse_hybrid(v_sc, val_sp_f, val_qids, val_qrels, t_sc, te_sp_f, doc_ids)
            rk_h = scores_to_rankings(fused_t, te_qids, doc_ids, top_k=100)
            ph_ms.append(evaluate_full_metrics(rk_h, te_qrels, ks=(2, 10, 20)))
            ph_pqs.append(_per_query_ndcg10(rk_h, te_qrels, te_qids))
            ph_cals.append(cal)
            poly_params = np_p

        summary["PolyEncoder_m32_Dense_FullScan"] = _agg_seed_metrics(pd_ms, pd_pqs)
        summary["PolyEncoder_m32_Dense_FullScan"].update({"active_pct": 100.0, "params": poly_params})
        summary["PolyEncoder_m32_Plus_FrozenSPLADE"] = _agg_seed_metrics(ph_ms, ph_pqs)
        summary["PolyEncoder_m32_Plus_FrozenSPLADE"].update({"active_pct": 100.0, "params": poly_params, "val_calibrations": ph_cals})
        _flush_dual_partial()
    print(f"[{suite_name}] Poly32+SPLADE                | nDCG@10={summary['PolyEncoder_m32_Plus_FrozenSPLADE']['nDCG@10']['mean']:.4f}±{summary['PolyEncoder_m32_Plus_FrozenSPLADE']['nDCG@10']['std']:.4f}", flush=True)
    ht_modes = [
        ("HTMEM_v42_Dual_NoScalpel", "none", 0.0),
        ("HTMEM_v42_Dual_Res025", "residual", 0.25),
        ("HTMEM_v42_Dual_LocalIDFLift050", "local_idf_lift", 0.50),
    ]
    for hname, smode, sgamma in ht_modes:
        if hname in summary and "_pq_mean" in summary[hname]:
            agg = summary[hname]
            print(f"[{suite_name}] {hname:28s} | nDCG@10={agg['nDCG@10']['mean']:.4f}±{agg['nDCG@10']['std']:.4f} | Act={agg['active_pct']:.2f}% (cached)", flush=True)
            continue
        hm, hpq, hact = [], [], []
        h_params = 0
        for sd in seeds:
            cfg = HTMemConfig(
                depth=2,
                n_branches=n_branches,
                max_leaf_docs=32,
                balanced=True,
                partitioner="emeans_softband",
                emeans_min_n=4096,
                emeans_nepochs=5.0,
                emeans_u=0.005,
                emeans_lower_factor=0.70,
                emeans_upper_factor=1.35,
                sparse_scalpel_mode=smode,
                sparse_local_idf_gamma=sgamma,
                backbone_name=backbone_name,
                seed=sd,
                device=str(device),
                saturation_val_threshold=1.0,
            )
            eng = HTMemEngine(cfg).fit_index(doc_embs, doc_sparse_csr=doc_sparse)
            eng.fit_text_e2e(
                fit_qs,
                fit_pos,
                val_q_texts=val_qs,
                val_pos_lists=val_pos,
                val_qids=val_qids,
                doc_ids=doc_ids,
                val_qrels=val_qrels,
                train_q_sparse=fit_q_sp,
                val_q_sparse=val_q_sp,
                beam_branches=beam_b,
                beam_leaves=beam_l,
                epochs=epochs,
                batch_size=24,
            )
            ids_l, _, act_p = eng.search_text_batch(te_qs, sparse_queries=te_q_sp, beam_branches=beam_b, beam_leaves=beam_l, top_k=100, batch_size=32)
            rk = {te_qids[i]: [doc_ids[int(di)] for di in ids_l[i]] for i in range(len(te_qids))}
            hm.append(evaluate_full_metrics(rk, te_qrels, ks=(2, 10, 20)))
            hpq.append(_per_query_ndcg10(rk, te_qrels, te_qids))
            hact.append(float(act_p))
            h_params = int(eng.parameter_count())
            del eng
            cleanup_torch_cache()

        agg = _agg_seed_metrics(hm, hpq)
        agg["active_pct"] = round(float(np.mean(hact)), 3)
        agg["params"] = h_params
        summary[hname] = agg
        _flush_dual_partial()
        print(f"[{suite_name}] {hname:28s} | nDCG@10={agg['nDCG@10']['mean']:.4f}±{agg['nDCG@10']['std']:.4f} | Act={agg['active_pct']:.2f}%", flush=True)

    sig = {}
    for target in ("HTMEM_v42_Dual_LocalIDFLift050", "HTMEM_v42_Dual_Res025"):
        sig[target] = {}
        for comp in (
            "Frozen_Hybrid_FullScan",
            "QueryLoRA_Plus_FrozenSPLADE",
            "PolyEncoder_m32_Plus_FrozenSPLADE",
            "HTMEM_v42_Dual_NoScalpel",
        ):
            sig[target][comp] = _pairwise_sig(summary[target], summary[comp], n_boot=n_boot)

    return {
        "suite": suite_name,
        "n_docs": len(doc_ids),
        "split_sizes": {"fit": len(fit_qs), "val": len(val_qs), "test": len(te_qs)},
        "seeds": seeds,
        "summary": summary,
        "significance": sig,
    }


def _run_exp3_intrusion_and_retreever(
    herb: dict,
    herb_doc_embs: np.ndarray,
    seeds: list[int],
    backbone_name: str,
    device: torch.device,
    epochs: int = 12,
) -> dict:
    doc_ids = herb["doc_ids"]
    st = herb["stream"]
    t1_idx = st["t1_doc_idx"]
    t2_idx = st["t2_doc_idx"]
    t3_idx = st["t3_doc_idx"]
    t12_idx = np.concatenate([t1_idx, t2_idx])
    t123_idx = np.concatenate([t1_idx, t2_idx, t3_idx])

    t1_id_map = {doc_ids[int(g)]: loc for loc, g in enumerate(t1_idx)}
    t12_id_map = {doc_ids[int(g)]: loc for loc, g in enumerate(t12_idx)}
    t123_id_map = {doc_ids[int(g)]: loc for loc, g in enumerate(t123_idx)}

    t1_doc_ids = [doc_ids[int(g)] for g in t1_idx]
    t12_doc_ids = [doc_ids[int(g)] for g in t12_idx]
    t123_doc_ids = [doc_ids[int(g)] for g in t123_idx]

    t1_f_qids, t1_f_qs, t1_f_qr, _ = st["t1_fit"]
    t1_v_qids, t1_v_qs, t1_v_qr, _ = st["t1_val"]
    t1_e_qids, t1_e_qs, t1_e_qr, _ = st["t1_test"]
    t2_e_qids, t2_e_qs, t2_e_qr, _ = st["t2_test"]
    t3_e_qids, t3_e_qs, t3_e_qr, _ = st["t3_test"]

    t1_f_pos = [[t1_id_map[c] for c in t1_f_qr[qid] if c in t1_id_map] for qid in t1_f_qids]
    t1_v_pos = [[t1_id_map[c] for c in t1_v_qr[qid] if c in t1_id_map] for qid in t1_v_qids]

    intr_s2_list = []
    intr_s3_list = []
    s3_t2_ndcgs = []
    s3_t3_ndcgs = []
    retreever_audits = []

    for sd in seeds:
        cfg = HTMemConfig(
            depth=2,
            n_branches=14,
            max_leaf_docs=32,
            balanced=True,
            partitioner="emeans_softband",
            emeans_min_n=64,
            emeans_nepochs=5.0,
            emeans_u=0.005,
            emeans_lower_factor=0.70,
            emeans_upper_factor=1.35,
            backbone_name=backbone_name,
            seed=sd,
            device=str(device),
            saturation_val_threshold=1.0,
        )
        eng = HTMemEngine(cfg).fit_index(herb_doc_embs[t1_idx])
        eng.fit_text_e2e(
            t1_f_qs,
            t1_f_pos,
            val_q_texts=t1_v_qs,
            val_pos_lists=t1_v_pos,
            val_qids=t1_v_qids,
            doc_ids=t1_doc_ids,
            val_qrels=t1_v_qr,
            beam_branches=8,
            beam_leaves=28,
            epochs=epochs,
            batch_size=24,
        )
        n_t1_b = int(eng.index.n_branches_actual)
        rp_t1 = eng.index.root_protos_np[:n_t1_b].copy()
        bs_t1 = eng.index.branch_summary_np[:n_t1_b].copy()
        n_t1_l = int(eng.index.n_leaves_total)
        lc_t1 = eng.index._leaf_centroids_buf[:n_t1_l].copy()

        s1_ids, s1_scs, _ = eng.search_text_batch(t1_e_qs, beam_branches=8, beam_leaves=28, top_k=100, batch_size=32)

        t2_embs = herb_doc_embs[t2_idx]
        s2_start = eng.index.n_docs
        eng.index._ensure_doc_capacity(s2_start + len(t2_embs))
        eng.index._doc_keys_buf[s2_start : s2_start + len(t2_embs)] = t2_embs
        eng.index.n_docs += len(t2_embs)
        eng.index.doc_keys_np = eng.index._doc_keys_buf[: eng.index.n_docs]
        eng.index.spawn_new_branches_from_docs(np.arange(s2_start, s2_start + len(t2_embs), dtype=np.int32), k_new=9)
        eng.index.invalidate_device_cache()
        eng.text_model.sync_index_buffers(
            eng.index.root_protos_np,
            eng.index.root_proto_mask_np,
            eng.index.branch_summary_np,
            eng.index.branch_leaf_centroids_np,
            eng.index.branch_leaf_valid_np,
        )
        intr_s2 = measure_t1_beam_intrusion(eng, t1_e_qs, t1_e_qids, t1_e_qr, t12_doc_ids, n_t1_b, len(t1_idx), s1_ids, s1_scs)
        intr_s2["t1_root_proto_max_drift"] = float(np.max(np.abs(eng.index.root_protos_np[:n_t1_b] - rp_t1)))
        intr_s2["t1_branch_summary_max_drift"] = float(np.max(np.abs(eng.index.branch_summary_np[:n_t1_b] - bs_t1)))
        intr_s2["t1_leaf_centroid_max_drift"] = float(np.max(np.abs(eng.index._leaf_centroids_buf[:n_t1_l] - lc_t1)))
        intr_s2_list.append(intr_s2)

        t3_embs = herb_doc_embs[t3_idx]
        s3_start = eng.index.n_docs
        eng.index._ensure_doc_capacity(s3_start + len(t3_embs))
        eng.index._doc_keys_buf[s3_start : s3_start + len(t3_embs)] = t3_embs
        eng.index.n_docs += len(t3_embs)
        eng.index.doc_keys_np = eng.index._doc_keys_buf[: eng.index.n_docs]
        eng.index.spawn_new_branches_from_docs(np.arange(s3_start, s3_start + len(t3_embs), dtype=np.int32), k_new=10)
        eng.index.invalidate_device_cache()
        eng.text_model.sync_index_buffers(
            eng.index.root_protos_np,
            eng.index.root_proto_mask_np,
            eng.index.branch_summary_np,
            eng.index.branch_leaf_centroids_np,
            eng.index.branch_leaf_valid_np,
        )
        intr_s3 = measure_t1_beam_intrusion(eng, t1_e_qs, t1_e_qids, t1_e_qr, t123_doc_ids, n_t1_b, len(t1_idx), s1_ids, s1_scs)
        intr_s3["t1_root_proto_max_drift"] = float(np.max(np.abs(eng.index.root_protos_np[:n_t1_b] - rp_t1)))
        intr_s3["t1_branch_summary_max_drift"] = float(np.max(np.abs(eng.index.branch_summary_np[:n_t1_b] - bs_t1)))
        intr_s3["t1_leaf_centroid_max_drift"] = float(np.max(np.abs(eng.index._leaf_centroids_buf[:n_t1_l] - lc_t1)))
        intr_s3_list.append(intr_s3)

        ids_t2, _, _ = eng.search_text_batch(t2_e_qs, beam_branches=8, beam_leaves=28, top_k=100, batch_size=32)
        ids_t3, _, _ = eng.search_text_batch(t3_e_qs, beam_branches=8, beam_leaves=28, top_k=100, batch_size=32)
        rk_t2 = {t2_e_qids[i]: [t123_doc_ids[int(di)] for di in ids_t2[i]] for i in range(len(t2_e_qids))}
        rk_t3 = {t3_e_qids[i]: [t123_doc_ids[int(di)] for di in ids_t3[i]] for i in range(len(t3_e_qids))}
        s3_t2_ndcgs.append(evaluate_full_metrics(rk_t2, t2_e_qr, ks=(10,))["nDCG@10"])
        s3_t3_ndcgs.append(evaluate_full_metrics(rk_t3, t3_e_qr, ks=(10,))["nDCG@10"])

        del eng
        cleanup_torch_cache()

        t1_seen_g = np.arange(0, len(t1_idx), dtype=np.int32)
        t23_unseen_g = np.arange(len(t1_idx), len(t123_idx), dtype=np.int32)
        t1_f_pos_u = [[t123_id_map[c] for c in t1_f_qr[qid] if c in t123_id_map] for qid in t1_f_qids]
        ra = run_retreever_ca_audit(
            herb_doc_embs[t123_idx],
            t123_doc_ids,
            t1_seen_g,
            t23_unseen_g,
            t1_f_qs,
            t1_f_pos_u,
            t1_v_qs,
            t1_v_qids,
            t1_v_qr,
            t1_e_qs,
            t1_e_qids,
            t1_e_qr,
            t3_e_qs,
            t3_e_qids,
            t3_e_qr,
            backbone_name=backbone_name,
            device=device,
            seed=sd,
            depth=7,
            epochs=16,
        )
        retreever_audits.append(ra)
        print(
            f"[Exp3 seed={sd}] S3 Top1Intr={intr_s3['top1_branch_intrusion_pct']:.1f}% "
            f"Top10NewDocs={intr_s3['unified_top10_new_domain_doc_pct']:.1f}% "
            f"T1ScopedExact={intr_s3['t1_scoped_top10_exact_match_pct']:.1f}% (maxDiff={intr_s3['t1_scoped_top10_score_max_diff']:.2e}) "
            f"UnifiedDelta={intr_s3['unified_t1_ndcg10_delta']:+.4f} | "
            f"ReTreever-CA Seen={ra['after_train']['seen_test_ndcg10']:.4f} Unseen={ra['after_train']['unseen_test_ndcg10']:.4f} "
            f"StolenTop10={ra['after_train']['unseen_q_top10_stolen_by_seen_docs_pct']:.1f}%",
            flush=True,
        )

    def _agg_intr(rows):
        keys = [
            "beam_intrusion_rate_pct",
            "top1_branch_intrusion_pct",
            "unintruded_queries_pct",
            "intruded_branch_slots_mean",
            "unified_top10_exact_match_pct",
            "unified_top10_new_domain_doc_pct",
            "t1_scoped_top10_exact_match_pct",
            "stage1_t1_ndcg10",
            "unified_t1_ndcg10",
            "unified_t1_filtered_to_t1_ndcg10",
            "unified_t1_ndcg10_delta",
            "active_pct",
        ]
        out = {k: {"mean": round(float(np.mean([r[k] for r in rows])), 4), "std": round(float(np.std([r[k] for r in rows])), 4)} for k in keys}
        out["t1_scoped_top10_score_max_diff"] = float(np.max([r["t1_scoped_top10_score_max_diff"] for r in rows]))
        out["t1_root_proto_max_drift"] = float(np.max([r["t1_root_proto_max_drift"] for r in rows]))
        out["t1_branch_summary_max_drift"] = float(np.max([r["t1_branch_summary_max_drift"] for r in rows]))
        out["t1_leaf_centroid_max_drift"] = float(np.max([r["t1_leaf_centroid_max_drift"] for r in rows]))
        out["per_seed"] = rows
        return out
    def _agg_rt(phase_key: str):
        keys = list(retreever_audits[0][phase_key].keys())
        return {k: {"mean": round(float(np.mean([r[phase_key][k] for r in retreever_audits])), 4), "std": round(float(np.std([r[phase_key][k] for r in retreever_audits])), 4)} for k in keys}

    return {
        "seeds": seeds,
        "htmem_disjoint_dynamic_beam_intrusion": {
            "stage_2": _agg_intr(intr_s2_list),
            "stage_3": _agg_intr(intr_s3_list),
            "stage_3_t2_ndcg10": {"mean": round(float(np.mean(s3_t2_ndcgs)), 4), "std": round(float(np.std(s3_t2_ndcgs)), 4)},
            "stage_3_t3_ndcg10": {"mean": round(float(np.mean(s3_t3_ndcgs)), 4), "std": round(float(np.std(s3_t3_ndcgs)), 4)},
        },
        "retreever_ca_negative_suppression_audit": {
            "depth": 7,
            "params": int(retreever_audits[0]["params"]),
            "best_val_ndcg10_mean": round(float(np.mean([r["best_val_ndcg10"] for r in retreever_audits])), 4),
            "epoch0_before_train": _agg_rt("epoch0_before_train"),
            "after_train": _agg_rt("after_train"),
            "per_seed": retreever_audits,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default="/tmp/htmem_t17/cache")
    parser.add_argument("--out-dir", type=str, default="/tmp/htmem_t17/results")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--baseline-device", type=str, default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--only", type=str, default="all", choices=["all", "exp1", "exp2", "exp3"])
    parser.add_argument("--suites", type=str, default="all")
    parser.add_argument("--out-file", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    suite_filter = None if args.suites == "all" else {x.strip() for x in args.suites.split(",") if x.strip()}
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        if args.device == "auto"
        else args.device
    )
    baseline_device = torch.device(
        ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        if args.baseline_device == "auto"
        else args.baseline_device
    )
    if device.type == "cpu" and args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    backbone = "BAAI/bge-small-en-v1.5"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    t_all = time.time()

    print(f"Track 17 Phase 1 | device={device} | seeds={seeds} | epochs={args.epochs} | only={args.only} | suites={args.suites}", flush=True)

    enc_dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    herb = load_herb_dataset()
    mh = load_multihop_dataset()
    lim = load_limit_full_dataset() if args.only in ("all", "exp1") and (suite_filter is None or "limit_full_d384" in suite_filter) else None

    herb_dense = encode_dense_cached(
        os.path.join(args.cache_dir, "herb_bge_small_fulltext.npz"),
        herb["doc_texts"],
        {
            "3a_fit": herb["herb_3a"]["fit"][1],
            "3a_val": herb["herb_3a"]["val"][1],
            "3a_test": herb["herb_3a"]["test"][1],
        },
        backbone_name=backbone,
        device=enc_dev,
    )
    mh_dense = encode_dense_cached(
        os.path.join(args.cache_dir, "multihop_bge_small_all2255.npz"),
        mh["doc_texts"],
        {"fit": mh["fit"][1], "val": mh["val"][1], "test": mh["test"][1]},
        backbone_name=backbone,
        device=enc_dev,
    )

    if args.only in ("all", "exp1"):
        t1 = time.time()
        exp1_path = args.out_file or os.path.join(args.out_dir, "results_exp1_2x2_ablation.json")
        if os.path.exists(exp1_path):
            with open(exp1_path, "r", encoding="utf-8") as f:
                res_exp1 = json.load(f)
        else:
            res_exp1 = {
                "meta": {
                    "experiment": "track17_exp1_2x2_component_ablation",
                    "backbone": backbone,
                    "seeds": seeds,
                    "epochs": args.epochs,
                    "leakage": 0,
                    "n_boot": args.n_boot,
                    "pure_dense_zero_splade": True,
                    "partitioner": "emeans_softband",
                },
                "suites": {},
            }

        if suite_filter is None or "multihop_rag_bge" in suite_filter:
            res_exp1["suites"]["multihop_rag_bge"] = _evaluate_htmem_ablation_suite(
                "MultiHop-RAG (bge-small)",
                mh_dense["doc_embs"],
                mh["doc_ids"],
                mh["fit"],
                mh["val"],
                mh["test"],
                mh_dense["test"],
                n_branches=12,
                beam_b=6,
                beam_l=8,
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                n_boot=args.n_boot,
                epochs=args.epochs,
                baseline_device=baseline_device,
                partial_path=os.path.join(args.cache_dir, "partial_exp1_multihop_rag_bge.json"),
            )
            res_exp1["meta"]["elapsed_s"] = round(time.time() - t1, 2)
            with open(exp1_path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(res_exp1), f, indent=2)
            print("Checkpoint saved: Exp 1 multihop_rag_bge", flush=True)

        if suite_filter is None or "herb_3a_bge" in suite_filter:
            res_exp1["suites"]["herb_3a_bge"] = _evaluate_htmem_ablation_suite(
                "HERB 3A (bge-small, full-text)",
                herb_dense["doc_embs"],
                herb["doc_ids"],
                herb["herb_3a"]["fit"],
                herb["herb_3a"]["val"],
                herb["herb_3a"]["test"],
                herb_dense["3a_test"],
                n_branches=28,
                beam_b=8,
                beam_l=28,
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                n_boot=args.n_boot,
                epochs=args.epochs,
                baseline_device=baseline_device,
                partial_path=os.path.join(args.cache_dir, "partial_exp1_herb_3a_bge.json"),
            )
            res_exp1["meta"]["elapsed_s"] = round(time.time() - t1, 2)
            with open(exp1_path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(res_exp1), f, indent=2)
            print("Checkpoint saved: Exp 1 herb_3a_bge", flush=True)

        if suite_filter is None or "limit_full_d384" in suite_filter:
            lim_dense = encode_dense_cached(
                os.path.join(args.cache_dir, "limit_full_bge_small.npz"),
                lim["doc_texts"],
                {"fit": lim["fit"][1], "val": lim["val"][1], "test": lim["test"][1]},
                backbone_name=backbone,
                device=enc_dev,
            )
            res_exp1["suites"]["limit_full_d384"] = _evaluate_htmem_ablation_suite(
                "LIMIT-full 50k d=384 (bge-small)",
                lim_dense["doc_embs"],
                lim["doc_ids"],
                lim["fit"],
                lim["val"],
                lim["test"],
                lim_dense["test"],
                n_branches=32,
                beam_b=8,
                beam_l=32,
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                n_boot=args.n_boot,
                epochs=args.epochs,
                extra_beams=[("beam_5pct", 16, 116), ("beam_25pct", 32, 580)],
                baseline_device=baseline_device,
                partial_path=os.path.join(args.cache_dir, "partial_exp1_limit_full_d384.json"),
            )
            res_exp1["meta"]["elapsed_s"] = round(time.time() - t1, 2)
            with open(exp1_path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(res_exp1), f, indent=2)
            print("Checkpoint saved: Exp 1 limit_full_d384", flush=True)

        print(f"Saved Exp 1 in {res_exp1['meta']['elapsed_s']}s", flush=True)
    if args.only in ("all", "exp2"):
        t2 = time.time()
        sp_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        exp2_path = args.out_file or os.path.join(args.out_dir, "results_exp2_fair_dual_hybrid.json")
        if os.path.exists(exp2_path):
            with open(exp2_path, "r", encoding="utf-8") as f:
                res_exp2 = json.load(f)
        else:
            res_exp2 = {
                "meta": {
                    "experiment": "track17_exp2_fair_learned_dual_hybrid",
                    "backbone": backbone,
                    "sparse_encoder": "nlpai-lab/KURE-Sparse-nano",
                    "seeds": seeds,
                    "epochs": args.epochs,
                    "leakage": 0,
                    "n_boot": args.n_boot,
                    "partitioner": "emeans_softband",
                },
                "suites": {},
            }

        if suite_filter is None or "multihop_rag_bge" in suite_filter:
            mh_sp = encode_sparse_cached(
                args.cache_dir,
                "multihop_kure",
                mh["doc_texts"],
                {"fit": mh["fit"][1], "val": mh["val"][1], "test": mh["test"][1]},
                device_str=sp_dev,
            )
            res_exp2["suites"]["multihop_rag_bge"] = _evaluate_dual_fair_suite(
                "MultiHop-RAG (Dual Fair)",
                mh_dense["doc_embs"],
                mh_sp["doc_sparse"],
                mh["doc_ids"],
                mh["fit"],
                mh["val"],
                mh["test"],
                mh_dense["val"],
                mh_dense["test"],
                mh_sp["fit"],
                mh_sp["val"],
                mh_sp["test"],
                n_branches=12,
                beam_b=6,
                beam_l=8,
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                n_boot=args.n_boot,
                epochs=args.epochs,
                baseline_device=baseline_device,
                partial_path=os.path.join(args.cache_dir, "partial_exp2_multihop_rag_bge.json"),
            )
            res_exp2["meta"]["elapsed_s"] = round(time.time() - t2, 2)
            with open(exp2_path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(res_exp2), f, indent=2)
            print("Checkpoint saved: Exp 2 multihop_rag_bge", flush=True)

        if suite_filter is None or "herb_3a_bge" in suite_filter:
            herb_sp = encode_sparse_cached(
                args.cache_dir,
                "herb_kure_fulltext",
                herb["doc_texts"],
                {
                    "3a_fit": herb["herb_3a"]["fit"][1],
                    "3a_val": herb["herb_3a"]["val"][1],
                    "3a_test": herb["herb_3a"]["test"][1],
                },
                device_str=sp_dev,
            )
            res_exp2["suites"]["herb_3a_bge"] = _evaluate_dual_fair_suite(
                "HERB 3A (Dual Fair)",
                herb_dense["doc_embs"],
                herb_sp["doc_sparse"],
                herb["doc_ids"],
                herb["herb_3a"]["fit"],
                herb["herb_3a"]["val"],
                herb["herb_3a"]["test"],
                herb_dense["3a_val"],
                herb_dense["3a_test"],
                herb_sp["3a_fit"],
                herb_sp["3a_val"],
                herb_sp["3a_test"],
                n_branches=28,
                beam_b=8,
                beam_l=28,
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                n_boot=args.n_boot,
                epochs=args.epochs,
                baseline_device=baseline_device,
                partial_path=os.path.join(args.cache_dir, "partial_exp2_herb_3a_bge.json"),
            )
            res_exp2["meta"]["elapsed_s"] = round(time.time() - t2, 2)
            with open(exp2_path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(res_exp2), f, indent=2)
            print("Checkpoint saved: Exp 2 herb_3a_bge", flush=True)

        print(f"Saved Exp 2 in {res_exp2['meta']['elapsed_s']}s", flush=True)

    if args.only in ("all", "exp3"):
        t3 = time.time()
        res_exp3 = {
            "meta": {
                "experiment": "track17_exp3_beam_intrusion_and_retreever_audit",
                "backbone": backbone,
                "seeds": seeds,
                "epochs": args.epochs,
                "leakage": 0,
                "pure_dense_zero_splade": True,
                "partitioner": "emeans_softband",
            },
            "herb_continual_stream": _run_exp3_intrusion_and_retreever(
                herb,
                herb_dense["doc_embs"],
                seeds=seeds,
                backbone_name=backbone,
                device=device,
                epochs=args.epochs,
            ),
        }
        res_exp3["meta"]["elapsed_s"] = round(time.time() - t3, 2)
        with open(os.path.join(args.out_dir, "results_exp3_intrusion_and_retreever_audit.json"), "w", encoding="utf-8") as f:
            json.dump(_strip_internal(res_exp3), f, indent=2)
        print(f"Saved Exp 3 in {res_exp3['meta']['elapsed_s']}s", flush=True)

    print(f"Track 17 Phase 1 COMPLETE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
