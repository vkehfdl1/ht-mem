import ast
import csv
import glob
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq

from ht_mem import assert_zero_leakage

DEFAULT_MULTIHOP_DIR = "/Volumes/SSD2/bench/ltr-multihop-rag/data"
DEFAULT_HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _hf_hub_dir() -> str:
    return os.environ.get("HTMEM_HF_HUB_DIR", DEFAULT_HF_HUB)


def _find_snapshot(repo_folder: str, required_relpath: str) -> str:
    snaps_root = os.path.join(_hf_hub_dir(), repo_folder, "snapshots")
    if not os.path.isdir(snaps_root):
        raise FileNotFoundError(f"Missing HF cache folder: {snaps_root}")
    for entry in sorted(os.listdir(snaps_root)):
        cand = os.path.join(snaps_root, entry)
        if os.path.exists(os.path.join(cand, required_relpath)):
            return cand
    raise FileNotFoundError(f"No snapshot in {snaps_root} contains {required_relpath}")


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_multihop_rag_data(data_dir: str | None = None):
    base = data_dir or os.environ.get("MULTIHOP_DATA_DIR", DEFAULT_MULTIHOP_DIR)
    with open(os.path.join(base, "corpus.json"), "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(os.path.join(base, "train_1000.json"), "r", encoding="utf-8") as f:
        tr_raw = json.load(f)
    with open(os.path.join(base, "test_300.json"), "r", encoding="utf-8") as f:
        te_raw = json.load(f)

    doc_ids = [f"doc_{i:04d}" for i in range(len(corpus))]
    doc_texts = [f"{d.get('title', '')}\n{d.get('body', '')}".strip() for d in corpus]
    doc_set = set(doc_ids)

    tr_qids, tr_qs, tr_qrels = [], [], {}
    for row in tr_raw:
        qid = str(row["qid"])
        golds = [str(g) for g in row.get("gold_doc_ids", []) if str(g) in doc_set]
        if not golds:
            continue
        tr_qids.append(qid)
        tr_qs.append(str(row["query"]))
        tr_qrels[qid] = {g: 1 for g in golds}

    te_qids, te_qs, te_qrels = [], [], {}
    for row in te_raw:
        qid = str(row["qid"])
        golds = [str(g) for g in row.get("gold_doc_ids", []) if str(g) in doc_set]
        if not golds:
            continue
        te_qids.append(qid)
        te_qs.append(str(row["query"]))
        te_qrels[qid] = {g: 1 for g in golds}

    return doc_ids, doc_texts, tr_qids, tr_qs, tr_qrels, te_qids, te_qs, te_qrels


def load_fiqa_data():
    data_snap = _find_snapshot("datasets--BeIR--fiqa", "corpus/corpus-00000-of-00001.parquet")
    qrel_snap = _find_snapshot("datasets--BeIR--fiqa-qrels", "test.tsv")

    c_tbl = pq.read_table(os.path.join(data_snap, "corpus", "corpus-00000-of-00001.parquet")).to_pylist()
    q_tbl = pq.read_table(os.path.join(data_snap, "queries", "queries-00000-of-00001.parquet")).to_pylist()

    doc_ids = [str(r["_id"]) for r in c_tbl]
    doc_texts = [f"{r.get('title') or ''}\n{r.get('text') or ''}".strip() for r in c_tbl]
    doc_set = set(doc_ids)
    q_map = {str(r["_id"]): str(r["text"]) for r in q_tbl}

    def read_split(filename: str):
        qrels = {}
        with open(os.path.join(qrel_snap, filename), "r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                score = int(row["score"])
                if score <= 0:
                    continue
                qid = str(row["query-id"])
                did = str(row["corpus-id"])
                if qid not in q_map or did not in doc_set:
                    continue
                qrels.setdefault(qid, {})[did] = score
        qids = sorted(qrels.keys())
        qs = [q_map[q] for q in qids]
        return qids, qs, qrels

    tr_qids, tr_qs, tr_qrels = read_split("train.tsv")
    dev_path = os.path.join(qrel_snap, "dev.tsv")
    if os.path.exists(dev_path):
        dv_qids, dv_qs, dv_qrels = read_split("dev.tsv")
        seen_tr = set(tr_qids)
        for qid, q in zip(dv_qids, dv_qs):
            if qid not in seen_tr:
                tr_qids.append(qid)
                tr_qs.append(q)
                tr_qrels[qid] = dv_qrels[qid]
    te_qids, te_qs, te_qrels = read_split("test.tsv")

    te_norm = {_norm_q(q) for q in te_qs}
    te_id_set = set(te_qids)
    clean_tr_qids, clean_tr_qs, clean_tr_qrels = [], [], {}
    for qid, q in zip(tr_qids, tr_qs):
        if qid in te_id_set or _norm_q(q) in te_norm:
            continue
        clean_tr_qids.append(qid)
        clean_tr_qs.append(q)
        clean_tr_qrels[qid] = tr_qrels[qid]

    assert_zero_leakage(clean_tr_qids, clean_tr_qs, te_qids, te_qs)
    return doc_ids, doc_texts, clean_tr_qids, clean_tr_qs, clean_tr_qrels, te_qids, te_qs, te_qrels


def load_hippocamp_data(seed: int = 42):
    snap = _find_snapshot("datasets--MMMem-org--HippoCamp", "viewer_parquet")
    parquet_files = sorted(glob.glob(os.path.join(snap, "viewer_parquet", "*", "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files under {snap}/viewer_parquet")

    doc_map = {}
    records = []
    for pf in parquet_files:
        persona = os.path.basename(os.path.dirname(pf))
        qtype = os.path.splitext(os.path.basename(pf))[0]
        rows = pq.read_table(pf).to_pylist()
        for row in rows:
            fps = row["file_path"]
            ftxts = row["file_text"]
            if isinstance(fps, str):
                fps = ast.literal_eval(fps)
            if isinstance(ftxts, str):
                ftxts = ast.literal_eval(ftxts)
            golds = []
            for fp, ft in zip(fps, ftxts):
                did = f"{persona}/{fp}"
                txt = str(ft or "").strip() or str(fp)
                if did not in doc_map:
                    doc_map[did] = txt
                golds.append(did)
            if not golds:
                continue
            qid = f"{persona}_{qtype}_{row['id']}"
            qtext = str(row["question"]).strip()
            records.append((persona, qtype, qid, qtext, {g: 1 for g in golds}))

    doc_ids = list(doc_map.keys())
    doc_texts = [doc_map[d] for d in doc_ids]

    by_stratum = {}
    for rec in records:
        by_stratum.setdefault((rec[0], rec[1]), []).append(rec)

    rng = np.random.default_rng(seed)
    tr_recs, te_recs = [], []
    for key in sorted(by_stratum.keys()):
        group = by_stratum[key]
        perm = rng.permutation(len(group))
        n_te = max(1, round(0.30 * len(group)))
        te_idx = {int(i) for i in perm[:n_te]}
        for idx, rec in enumerate(group):
            if idx in te_idx:
                te_recs.append(rec)
            else:
                tr_recs.append(rec)

    tr_qids = [r[2] for r in tr_recs]
    tr_qs = [r[3] for r in tr_recs]
    tr_qrels = {r[2]: r[4] for r in tr_recs}
    te_qids = [r[2] for r in te_recs]
    te_qs = [r[3] for r in te_recs]
    te_qrels = {r[2]: r[4] for r in te_recs}

    assert_zero_leakage(tr_qids, tr_qs, te_qids, te_qs)
    return doc_ids, doc_texts, tr_qids, tr_qs, tr_qrels, te_qids, te_qs, te_qrels
