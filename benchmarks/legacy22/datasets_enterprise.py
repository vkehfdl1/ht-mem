import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ht_mem import assert_zero_leakage

from .datasets import _find_snapshot, _norm_q

DEFAULT_HERB_DIR = "/Volumes/SSD2/bench/ltr-herb"


def _format_herb_item(prod_name: str, kind: str, item: dict[str, Any]) -> str:
    if kind == "slack":
        ch = (item.get("Channel") or {}).get("name", "")
        msg = item.get("Message") or {}
        usr = msg.get("User") or {}
        uid = usr.get("userId", "")
        txt = usr.get("text", "") or msg.get("text", "")
        replies = []
        for rep in item.get("ThreadReplies") or []:
            r_usr = (rep.get("User") or {}) if isinstance(rep, dict) else {}
            r_txt = r_usr.get("text", "") or (rep.get("text", "") if isinstance(rep, dict) else "")
            if r_txt:
                replies.append(str(r_txt))
        body = f"[{prod_name}][slack:{ch}] {uid}: {txt}"
        if replies:
            body += "\n" + "\n".join(replies)
        return body.strip()
    if kind == "documents":
        return f"[{prod_name}][doc:{item.get('type', '')}] {item.get('author', '')}\n{item.get('content', '')}".strip()
    if kind == "meeting_transcripts":
        return f"[{prod_name}][meeting:{item.get('document_type', '')}]\n{item.get('transcript', '')}".strip()
    if kind == "meeting_chats":
        return f"[{prod_name}][meeting_chat]\n{item.get('text', '')}".strip()
    if kind == "urls":
        return f"[{prod_name}][url] {item.get('link', '')}\n{item.get('description', '')}".strip()
    if kind == "prs":
        return f"[{prod_name}][pr] {item.get('title', '')}\n{item.get('summary', '')}".strip()
    return f"[{prod_name}][{kind}] {json.dumps(item, ensure_ascii=False)}"


def load_herb_enterprise_data(herb_dir: str | None = None):
    base = herb_dir or os.environ.get("HERB_DATA_DIR", DEFAULT_HERB_DIR)
    prod_files = sorted(glob.glob(os.path.join(base, "raw", "products", "*.json")))
    if not prod_files:
        raise FileNotFoundError(f"No HERB product JSONs in {base}/raw/products")

    doc_ids = []
    doc_texts = []
    seen = set()
    kinds = ("slack", "documents", "meeting_transcripts", "meeting_chats", "urls", "prs")

    for pf in prod_files:
        prod_name = os.path.splitext(os.path.basename(pf))[0]
        with open(pf, "r", encoding="utf-8") as f:
            pdata = json.load(f)
        for kind in kinds:
            for item in pdata.get(kind, []):
                did = item.get("id")
                if not did:
                    continue
                did = str(did)
                if did in seen:
                    continue
                seen.add(did)
                doc_ids.append(did)
                doc_texts.append(_format_herb_item(prod_name, kind, item))

    doc_set = set(doc_ids)

    def load_qsplit(path: str):
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        qids, qs, qrels = [], [], {}
        for row in rows:
            if not row.get("answerable"):
                continue
            golds = [str(c) for c in row.get("gold_citations", []) if str(c) in doc_set]
            if not golds:
                continue
            qid = str(row["qid"])
            qids.append(qid)
            qs.append(str(row["query"]))
            qrels[qid] = {g: 1 for g in golds}
        return qids, qs, qrels

    tr_qids, tr_qs, tr_qrels = load_qsplit(os.path.join(base, "data", "train_products22.json"))
    te_qids, te_qs, te_qrels = load_qsplit(os.path.join(base, "data", "test_products8.json"))

    assert_zero_leakage(tr_qids, tr_qs, te_qids, te_qs)
    return doc_ids, doc_texts, tr_qids, tr_qs, tr_qrels, te_qids, te_qs, te_qrels


def load_legalbench_rag_data(chunk_chars: int = 1500, seed: int = 42):
    snap = _find_snapshot("datasets--awinml--legalbench-rag", "benchmarks/contractnli.json")
    subcorpora = ("contractnli", "cuad", "privacy_qa")

    doc_ids = []
    doc_texts = []
    file_chunks = {}

    for sub in subcorpora:
        cdir = os.path.join(snap, "corpus", sub)
        for fn in sorted(os.listdir(cdir)):
            rel = f"{sub}/{fn}"
            txt = Path(os.path.join(cdir, fn)).read_text(encoding="utf-8", errors="replace")
            n_chunks = max(1, (len(txt) + chunk_chars - 1) // chunk_chars)
            spans = []
            for ci in range(n_chunks):
                lo = ci * chunk_chars
                hi = min(len(txt), (ci + 1) * chunk_chars)
                did = f"{rel}::chunk_{ci:04d}"
                header = f"{sub} | {os.path.splitext(fn)[0]}\n"
                doc_ids.append(did)
                doc_texts.append((header + txt[lo:hi]).strip())
                spans.append((lo, hi, did))
            file_chunks[rel] = spans

    records = []
    seen_norm = set()
    for sub in subcorpora:
        bpath = os.path.join(snap, "benchmarks", f"{sub}.json")
        with open(bpath, "r", encoding="utf-8") as f:
            bdata = json.load(f)
        for idx, row in enumerate(bdata.get("tests", [])):
            qtext = str(row["query"]).strip()
            qn = _norm_q(qtext)
            if qn in seen_norm:
                continue
            golds = {}
            for sn in row.get("snippets", []):
                fp = str(sn["file_path"])
                span = sn.get("span")
                if fp not in file_chunks or not span or len(span) != 2:
                    continue
                s0, s1 = int(span[0]), int(span[1])
                for lo, hi, did in file_chunks[fp]:
                    if hi > s0 and lo < s1:
                        golds[did] = 1
            if not golds:
                continue
            seen_norm.add(qn)
            records.append((sub, f"{sub}_{idx:05d}", qtext, golds))

    by_sub = {}
    for rec in records:
        by_sub.setdefault(rec[0], []).append(rec)

    rng = np.random.default_rng(seed)
    tr_recs, te_recs = [], []
    for sub in sorted(by_sub.keys()):
        group = by_sub[sub]
        perm = rng.permutation(len(group))
        n_te = max(1, round(0.20 * len(group)))
        te_idx = {int(i) for i in perm[:n_te]}
        for i, rec in enumerate(group):
            if i in te_idx:
                te_recs.append(rec)
            else:
                tr_recs.append(rec)

    tr_qids = [r[1] for r in tr_recs]
    tr_qs = [r[2] for r in tr_recs]
    tr_qrels = {r[1]: r[3] for r in tr_recs}
    te_qids = [r[1] for r in te_recs]
    te_qs = [r[2] for r in te_recs]
    te_qrels = {r[1]: r[3] for r in te_recs}

    assert_zero_leakage(tr_qids, tr_qs, te_qids, te_qs)
    return doc_ids, doc_texts, tr_qids, tr_qs, tr_qrels, te_qids, te_qs, te_qrels
