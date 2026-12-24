import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
import lancedb
import numpy as np
from scipy import sparse
import torch
from .config import HTMemConfig
from .engine import HTMemEngine
from .lora_encoder import TopKLoRAEncoder
from .math_ops import l2_normalize_np
from .query_tuner import QueryTunerConfig, ZeroReembedQueryTuner, normalize_backbone_id, resolve_torch_device
from .rust_interop import export_bundle_from_engine


def _norm(s) -> str:
    return unicodedata.normalize("NFC", str(s or "").strip())


def _strip_markup(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[|*#`_>\[\]()\"'“”‘’]+", " ", s)
    return " ".join(s.lower().split())


def _resolve_minsync_identity(minsync_dir: str, backbone_arg: str, query_prefix_arg: str) -> tuple[str, str]:
    identity_path = os.path.join(minsync_dir, "autorag-embedding-identity.json")
    model_id = ""
    query_prefix = "auto"
    if os.path.isfile(identity_path):
        with open(identity_path, "r", encoding="utf-8") as f:
            ident = json.load(f)
        model_id = normalize_backbone_id(str(ident.get("model") or ""))
        if "queryPrefix" in ident and ident["queryPrefix"] is not None:
            query_prefix = str(ident["queryPrefix"])
    if backbone_arg and backbone_arg != "auto":
        model_id = normalize_backbone_id(backbone_arg)
    if not model_id:
        model_id = "Qwen/Qwen3-Embedding-0.6B"
    if query_prefix_arg != "auto":
        query_prefix = query_prefix_arg
    return model_id, query_prefix


def _lance_path_to_display(lp: str, workspace_root: str | None) -> str:
    lp_n = _norm(lp)
    if lp_n.startswith("files/"):
        rel = lp_n[len("files/") :]
        if rel.endswith(".md") and os.path.splitext(rel[:-3])[1]:
            rel = rel[:-3]
        if workspace_root:
            candidate = os.path.join(workspace_root, rel)
            if os.path.exists(candidate):
                return _norm(candidate)
        home_cand = os.path.join(os.path.expanduser("~"), rel)
        if os.path.exists(home_cand):
            return _norm(home_cand)
        return _norm(rel)
    return lp_n


def _match_excerpt(ex: str, rows: list[int], texts: list[str], clean_cache: dict[int, str]) -> list[int]:
    ex_s = ex.strip()
    if len(ex_s) < 12:
        return []
    probe = ex_s[:90].strip()
    hits = [ri for ri in rows if probe in texts[ri] or (len(texts[ri]) >= 40 and texts[ri][:90].strip() in ex_s)]
    if hits:
        return hits[:5]
    ex_c = _strip_markup(ex_s)
    if len(ex_c) < 12:
        return []
    probe_c = ex_c[:80]
    for ri in rows:
        tc = clean_cache.get(ri)
        if tc is None:
            tc = _strip_markup(texts[ri])
            clean_cache[ri] = tc
        if probe_c in tc or (len(tc) >= 40 and tc[:80] in ex_c):
            hits.append(ri)
    return hits[:5]


def _load_lancedb(store_dir: str, workspace_root: str | None):
    db = lancedb.connect(store_dir)
    tbl = db.open_table("documents")
    schema_names = set(tbl.schema.names)
    meta_tbl = tbl.search().select(["id", "path", "text"]).limit(None).to_arrow()
    chunk_ids = [str(x) for x in meta_tbl["id"].to_pylist()]
    raw_paths = [str(x or "") for x in meta_tbl["path"].to_pylist()]
    texts = [str(x or "") for x in meta_tbl["text"].to_pylist()]
    del meta_tbl

    display_paths = [_lance_path_to_display(p, workspace_root) for p in raw_paths]

    vec_tbl = tbl.search().select(["vector"]).limit(None).to_arrow()
    vec_col = vec_tbl["vector"]
    first_dim = int(vec_col.type.list_size)
    parts = [
        np.asarray(chunk.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, first_dim)
        for chunk in vec_col.chunks
    ]
    doc_embs = l2_normalize_np(np.vstack(parts).astype(np.float32, copy=False))
    del vec_tbl, vec_col, parts

    doc_sp = None
    if "sparse_indices" in schema_names and "sparse_values" in schema_names:
        sp_tbl = tbl.search().select(["sparse_indices", "sparse_values"]).limit(None).to_arrow()
        sp_idx_list = sp_tbl["sparse_indices"].to_pylist()
        sp_val_list = sp_tbl["sparse_values"].to_pylist()
        del sp_tbl
        indptr = np.zeros(len(sp_idx_list) + 1, dtype=np.int64)
        max_col = 0
        total_nnz = 0
        for i, cols in enumerate(sp_idx_list):
            if cols:
                total_nnz += len(cols)
                mc = max(cols)
                if mc > max_col:
                    max_col = int(mc)
            indptr[i + 1] = total_nnz
        if total_nnz > 0:
            indices_arr = np.empty(total_nnz, dtype=np.int32)
            data_arr = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for cols, vals in zip(sp_idx_list, sp_val_list):
                if cols:
                    n_c = len(cols)
                    indices_arr[pos : pos + n_c] = np.asarray(cols, dtype=np.int32)
                    data_arr[pos : pos + n_c] = np.asarray(vals, dtype=np.float32)
                    pos += n_c
            doc_sp = sparse.csr_matrix(
                (data_arr, indices_arr, indptr),
                shape=(len(sp_idx_list), max_col + 1),
                dtype=np.float32,
            )
            doc_sp.sum_duplicates()
            doc_sp.eliminate_zeros()

    return chunk_ids, display_paths, raw_paths, texts, doc_embs, doc_sp


def _match_training_jsonl(
    jsonl_path: str,
    chunk_ids: list[str],
    display_paths: list[str],
    raw_paths: list[str],
    texts: list[str],
) -> tuple[list[str], list[list[int]]]:
    if not jsonl_path or not os.path.isfile(jsonl_path):
        return [], []
    id_to_row = {cid: i for i, cid in enumerate(chunk_ids)}
    path_to_rows: dict[str, list[int]] = defaultdict(list)
    basename_to_rows: dict[str, list[int]] = defaultdict(list)
    sha_to_row: dict[str, int] = {}

    for idx, (dp, rp, txt) in enumerate(zip(display_paths, raw_paths, texts)):
        path_to_rows[dp].append(idx)
        path_to_rows[_norm(rp)].append(idx)
        basename_to_rows[_norm(os.path.basename(dp))].append(idx)
        for src in (dp, _norm(rp)):
            sha_to_row[hashlib.sha256(f"{src}\0{txt}".encode("utf-8")).hexdigest()[:24]] = idx
            sha_to_row[hashlib.sha256(f"{src}\0{txt.strip()}".encode("utf-8")).hexdigest()[:24]] = idx

    clean_cache: dict[int, str] = {}
    q_to_rows: dict[str, set[int]] = defaultdict(set)
    q_orig: dict[str, str] = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            q = str(row.get("query") or row.get("question") or "").strip()
            if len(q) < 4:
                continue
            qk = " ".join(q.lower().split())
            matched: set[int] = set()

            for cid in row.get("positives") or []:
                c_s = str(cid or "").strip()
                if c_s in id_to_row:
                    matched.add(id_to_row[c_s])
                elif c_s in sha_to_row:
                    matched.add(sha_to_row[c_s])

            for ev in row.get("positive_evidence") or []:
                ev_cid = str(ev.get("chunk_id") or "").strip()
                if ev_cid in id_to_row:
                    matched.add(id_to_row[ev_cid])
                    continue
                if ev_cid in sha_to_row:
                    matched.add(sha_to_row[ev_cid])
                    continue
                src = _norm(ev.get("source") or "")
                ex = str(ev.get("excerpt") or "")
                cand_rows = path_to_rows.get(src) or basename_to_rows.get(_norm(os.path.basename(src))) or []
                if cand_rows and ex:
                    for ri in _match_excerpt(ex, cand_rows, texts, clean_cache):
                        matched.add(ri)
                elif cand_rows and not ex:
                    matched.add(cand_rows[0])

            if matched:
                q_orig.setdefault(qk, q)
                q_to_rows[qk].update(matched)

    q_texts = []
    pos_lists = []
    for qk, rows_set in q_to_rows.items():
        q_texts.append(q_orig[qk])
        pos_lists.append(sorted(rows_set))
    return q_texts, pos_lists


def _parse_beams(beams_str: str, n_docs: int) -> tuple[int, int]:
    if beams_str:
        parts = [int(x.strip()) for x in beams_str.split(",") if x.strip()]
        if len(parts) >= 2:
            return max(1, parts[0]), max(1, parts[1])
    if n_docs >= 50_000:
        return 8, 48
    if n_docs >= 5_000:
        return 8, 32
    return 6, 20


def _resolve_tree_shape(n_docs: int) -> tuple[int, int]:
    if n_docs >= 100_000:
        return 64, 128
    if n_docs >= 20_000:
        return 32, 128
    if n_docs >= 2_000:
        return 16, 64
    if n_docs >= 128:
        return 8, 32
    return max(2, min(4, n_docs // 4)), max(8, min(32, n_docs // 2))


def main():
    parser = argparse.ArgumentParser(prog="ht-mem-train-lancedb")
    parser.add_argument("--lancedb", required=True)
    parser.add_argument("--minsync-dir", default="")
    parser.add_argument("--workspace-root", default="")
    parser.add_argument("--training-jsonl", default="")
    parser.add_argument("--out-bundle", required=True)
    parser.add_argument("--backbone", default="auto")
    parser.add_argument("--query-prefix", default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beams", default="")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--min-queries", type=int, default=12)
    parser.add_argument("--trainer", choices=["query_lora", "polytree"], default="query_lora")
    parser.add_argument(
        "--negative-strategy",
        choices=["mix_4qhard_4kmeans", "mix_4nv_4kmeans", "nv_margin", "query_hard", "doc_kmeans", "random"],
        default="mix_4qhard_4kmeans",
    )
    parser.add_argument("--lora-top-layers", type=int, default=9)
    parser.add_argument("--val-gate-min-gain", type=float, default=0.002)
    parser.add_argument("--saturation-val-threshold", type=float, default=0.95)
    parser.add_argument("--cold-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    resolved_device = str(resolve_torch_device(args.device))
    if resolved_device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 4))

    minsync_dir = args.minsync_dir or os.path.dirname(os.path.abspath(args.lancedb))
    model_id, query_prefix = _resolve_minsync_identity(minsync_dir, args.backbone, args.query_prefix)

    chunk_ids, display_paths, raw_paths, texts, doc_embs, doc_sp = _load_lancedb(
        args.lancedb,
        args.workspace_root or None,
    )
    n_docs = len(chunk_ids)
    if n_docs == 0:
        raise RuntimeError(f"LanceDB table 'documents' at {args.lancedb} is empty")

    n_branches, max_leaf_docs = _resolve_tree_shape(n_docs)
    beam_b, beam_l = _parse_beams(args.beams, n_docs)

    cfg = HTMemConfig(
        depth=2,
        n_branches=n_branches,
        max_leaf_docs=max_leaf_docs,
        partitioner="emeans" if n_docs >= 4096 else "balanced_kmeans",
        emeans_backend="torch_cpu",
        target_root_overlap=1.20 if n_docs >= 128 else 1.0,
        backbone_name=model_id,
        query_prefix=query_prefix,
        head_type="polytree",
        n_poly_views=32,
        poly_attn_dim=128,
        poly_attn_heads=4,
        n_intra_leaf_negs=8,
        device=resolved_device,
        seed=args.seed,
    )

    eng = HTMemEngine(cfg)
    eng.fit_index(doc_embs)
    if doc_sp is not None:
        eng.attach_sparse_keys(doc_sp)

    q_texts, pos_lists = _match_training_jsonl(args.training_jsonl, chunk_ids, display_paths, raw_paths, texts)
    n_matched = len(q_texts)

    selected_mode = "cold"
    val_ndcg_cold = None
    val_ndcg_trained = None

    if not args.cold_only and n_matched >= args.min_queries:
        n_val = max(2, int(round(0.20 * n_matched)))
        has_val = (n_matched - n_val) >= 4
        if args.trainer == "query_lora":
            tr_qs, va_qs = (q_texts[:-n_val], q_texts[-n_val:]) if has_val else (q_texts, None)
            tr_pos, va_pos = (pos_lists[:-n_val], pos_lists[-n_val:]) if has_val else (pos_lists, None)
            tuner_cfg = QueryTunerConfig(
                model_name=model_id,
                query_prefix=query_prefix,
                top_k_layers=args.lora_top_layers,
                negative_strategy=args.negative_strategy,
                epochs=args.epochs,
                batch_size=min(24, len(tr_qs)),
                val_gate_min_gain=args.val_gate_min_gain,
                saturation_val_threshold=args.saturation_val_threshold,
                val_split_ratio=0.0,
                seed=args.seed,
                device=resolved_device,
            )
            tuner = ZeroReembedQueryTuner(tuner_cfg)
            tune_res = tuner.fit(
                doc_embeddings=doc_embs,
                train_queries=tr_qs,
                train_positives=tr_pos,
                val_queries=va_qs,
                val_positives=va_pos,
            )
            eng.lora_encoder = tuner.encoder
            eng.text_model = None
            eng.mode = "cold"
            val_ndcg_cold = tune_res.frozen_val_ndcg10
            val_ndcg_trained = tune_res.tuned_val_ndcg10
            selected_mode = "query_lora_tuned" if tune_res.accepted else "cold_rollback"
        elif has_val:
            tr_qs, va_qs = q_texts[:-n_val], q_texts[-n_val:]
            tr_pos, va_pos = pos_lists[:-n_val], pos_lists[-n_val:]
            va_qids = [f"v_{i}" for i in range(len(va_qs))]
            va_qrels = {va_qids[i]: {chunk_ids[r]: 1 for r in va_pos[i]} for i in range(len(va_qs))}

            eng.fit_text_e2e(
                train_q_texts=tr_qs,
                train_pos_lists=tr_pos,
                val_q_texts=va_qs,
                val_pos_lists=va_pos,
                val_qids=va_qids,
                doc_ids=chunk_ids,
                val_qrels=va_qrels,
                beam_branches=beam_b,
                beam_leaves=beam_l,
                epochs=args.epochs,
                batch_size=min(24, len(tr_qs)),
            )
            val_ndcg_cold = eng.fit_info.get("frozen_val_ndcg")
            val_ndcg_trained = eng.fit_info.get("best_val_ndcg")

            if (
                val_ndcg_cold is not None
                and val_ndcg_trained is not None
                and float(val_ndcg_trained) < float(val_ndcg_cold)
            ):
                eng.text_model = None
                for mod in eng.lora_encoder.modules():
                    if hasattr(mod, "lora_b"):
                        mod.lora_b.data.zero_()
                eng.lora_encoder.freeze_all_lora()
                eng.mode = "cold"
                selected_mode = "cold_rollback"
            else:
                selected_mode = str(eng.mode)
        else:
            eng.fit_text_e2e(
                train_q_texts=q_texts,
                train_pos_lists=pos_lists,
                beam_branches=beam_b,
                beam_leaves=beam_l,
                epochs=args.epochs,
                batch_size=min(24, len(q_texts)),
            )
            selected_mode = str(eng.mode)
    else:
        eng.lora_encoder = TopKLoRAEncoder(
            model_name=model_id,
            query_prefix=query_prefix,
            top_k_layers=0,
            device=eng.device,
        )
        selected_mode = "cold"

    manifest = export_bundle_from_engine(
        eng,
        args.out_bundle,
        doc_ids=chunk_ids,
        export_encoder=True,
        default_beams=(beam_b, beam_l),
    )

    doc_meta = {
        cid: {
            "source": dp,
            "raw_path": rp,
            "excerpt": txt[:1200],
        }
        for cid, dp, rp, txt in zip(chunk_ids, display_paths, raw_paths, texts)
    }
    with open(os.path.join(args.out_bundle, "doc_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(doc_meta, f, ensure_ascii=False)

    print(
        json.dumps(
            {
                "ok": True,
                "bundle_path": os.path.abspath(args.out_bundle),
                "backbone": model_id,
                "architecture": (manifest.get("dense_encoder") or {}).get("architecture"),
                "n_docs": n_docs,
                "dim": int(doc_embs.shape[1]),
                "has_sparse": bool(doc_sp is not None),
                "n_queries_matched": n_matched,
                "selected_mode": selected_mode,
                "trainer": args.trainer,
                "negative_strategy": args.negative_strategy,
                "val_ndcg_cold": val_ndcg_cold,
                "val_ndcg_trained": val_ndcg_trained,
                "default_beams": [beam_b, beam_l],
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
