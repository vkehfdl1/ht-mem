import argparse
import json
import os
import time

import numpy as np
from scipy import sparse

from .datasets import load_fiqa_data, load_hippocamp_data, load_multihop_rag_data
from .datasets_enterprise import load_herb_enterprise_data, load_legalbench_rag_data
from .encoders import encode_bge_small, encode_embeddinggemma_2, encode_kure_sparse_csr


def _load_verified_bge(exp_path: str | None, texts: list[str], is_query: bool, batch_size: int = 128):
    if exp_path and os.path.exists(exp_path):
        arr = np.load(exp_path)
        if arr.shape == (len(texts), 384) and np.isfinite(arr).all() and len(texts) > 0:
            probes = sorted({0, 1, len(texts) // 2, max(0, len(texts) - 2), len(texts) - 1})
            probes = [i for i in probes if i < len(texts)]
            ref = encode_bge_small([texts[i] for i in probes], batch_size=len(probes), is_query=is_query)
            cos = (ref * arr[probes].astype(np.float32)).sum(axis=1)
            if float(cos.min()) >= 0.9999:
                return arr.astype(np.float32, copy=False), f"verified:{exp_path}:min_cos={float(cos.min()):.6f}"
    return encode_bge_small(texts, batch_size=batch_size, is_query=is_query), "encoded_fresh"


def _write_shims(data_root: str, repo_root: str):
    bench_loader_shim = (
        "import os, sys\n"
        f"_repo = os.environ.get('HTMEM_REPO_ROOT', {repo_root!r})\n"
        "_p = os.path.join(_repo, 'benchmarks')\n"
        "if _p not in sys.path:\n"
        "    sys.path.insert(0, _p)\n"
        "from legacy22.bench_loaders import (\n"
        "    load_herb_enterprise,\n"
        "    load_hippocamp_multidomain,\n"
        "    load_multihop_rag,\n"
        ")\n"
    )
    with open(os.path.join(data_root, "bench_loaders.py"), "w", encoding="utf-8") as f:
        f.write(bench_loader_shim)

    part_a_shim = (
        "import os, sys\n"
        f"os.environ.setdefault('HTMEM_LEGACY_DATA_ROOT', {os.path.abspath(data_root)!r})\n"
        f"_repo = os.environ.get('HTMEM_REPO_ROOT', {repo_root!r})\n"
        "_p = os.path.join(_repo, 'benchmarks')\n"
        "if _p not in sys.path:\n"
        "    sys.path.insert(0, _p)\n"
        "from legacy22.run_part_a_rag_corpora import CorpusBench, CorpusSplit, load_corpus_bench\n"
    )
    with open(os.path.join(data_root, "run_part_a_rag_corpora.py"), "w", encoding="utf-8") as f:
        f.write(part_a_shim)


def _save_parity(data_root: str, key: str, d_ids, te_ids, te_qr, d_emb, te_emb, d_sp, te_sp, d_model: str, s_model: str):
    suite_dir = os.path.join(data_root, "parity", key)
    os.makedirs(suite_dir, exist_ok=True)
    np.savez(os.path.join(suite_dir, "dense.npz"), doc_embs=d_emb.astype(np.float32), te_embs=te_emb.astype(np.float32))
    sparse.save_npz(os.path.join(suite_dir, "doc_sparse.npz"), d_sp.tocsr().astype(np.float32))
    sparse.save_npz(os.path.join(suite_dir, "te_sparse.npz"), te_sp.tocsr().astype(np.float32))
    meta = {
        "key": key,
        "dense_model": d_model,
        "sparse_model": s_model,
        "n_docs": len(d_ids),
        "dim": int(d_emb.shape[1]),
        "n_test_queries": len(te_ids),
        "sparse_vocab": int(d_sp.shape[1]),
        "doc_ids": d_ids,
        "te_qids": te_ids,
        "te_qrels": te_qr,
    }
    with open(os.path.join(suite_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def prepare_all(data_root: str, exp_cache: str, suites: set[str], force: bool = False):
    os.makedirs(os.path.join(data_root, "cache"), exist_ok=True)
    os.makedirs(os.path.join(data_root, "track2_e2e_lora", "cache"), exist_ok=True)
    os.makedirs(os.path.join(data_root, "parity"), exist_ok=True)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    _write_shims(data_root, repo_root)
    manifest: dict[str, dict[str, dict[str, str | list[str] | float]]] = {"suites": {}}

    if "multihop" in suites or "parity_multihop" in suites:
        t0 = time.time()
        d_ids, d_txts, _tr_ids, tr_qs, _, te_ids, te_qs, te_qr = load_multihop_rag_data()
        mh_npz = os.path.join(data_root, "track2_e2e_lora", "cache", "multihop_rag_bge_small.npz")
        if "multihop" in suites and (force or not os.path.exists(mh_npz)):
            d_emb, src_d = _load_verified_bge(os.path.join(exp_cache, "mh_docs.npy"), d_txts, False)
            tr_emb, src_tr = _load_verified_bge(os.path.join(exp_cache, "mh_tr.npy"), tr_qs, True)
            te_emb, src_te = _load_verified_bge(os.path.join(exp_cache, "mh_te.npy"), te_qs, True)
            np.savez(mh_npz, doc_embs=d_emb, tr_embs=tr_emb, te_embs=te_emb)
            manifest["suites"]["multihop_bge"] = {"path": mh_npz, "sources": [src_d, src_tr, src_te], "elapsed_s": round(time.time() - t0, 2)}
        if "parity_multihop" in suites and (force or not os.path.exists(os.path.join(data_root, "parity", "multihop_eg2", "meta.json"))):
            tp = time.time()
            d_eg = encode_embeddinggemma_2(d_txts, batch_size=64, is_query=False)
            te_eg = encode_embeddinggemma_2(te_qs, batch_size=64, is_query=True)
            d_sp = encode_kure_sparse_csr(d_txts, batch_size=64)
            te_sp = encode_kure_sparse_csr(te_qs, batch_size=64, is_query=True)
            _save_parity(data_root, "multihop_eg2", d_ids, te_ids, te_qr, d_eg, te_eg, d_sp, te_sp, "google/embeddinggemma-2", "nlpai-lab/KURE-Sparse-nano")
            manifest["suites"]["parity_multihop_eg2"] = {"elapsed_s": round(time.time() - tp, 2)}

    if "hippocamp" in suites:
        hc_npz = os.path.join(data_root, "track2_e2e_lora", "cache", "hippocamp_bge_small.npz")
        if force or not os.path.exists(hc_npz):
            t0 = time.time()
            _, d_txts, _, tr_qs, _, _, te_qs, _ = load_hippocamp_data(seed=42)
            np.savez(
                hc_npz,
                doc_embs=encode_bge_small(d_txts, batch_size=128, is_query=False),
                tr_embs=encode_bge_small(tr_qs, batch_size=128, is_query=True),
                te_embs=encode_bge_small(te_qs, batch_size=128, is_query=True),
            )
            manifest["suites"]["hippocamp_bge"] = {"path": hc_npz, "elapsed_s": round(time.time() - t0, 2)}

    if "fiqa" in suites or "parity_fiqa" in suites:
        t0 = time.time()
        d_ids, d_txts, _, _, _, te_ids, te_qs, te_qr = load_fiqa_data()
        fiqa_npz = os.path.join(data_root, "cache", "fiqa_bge_small.npz")
        if force or not os.path.exists(fiqa_npz):
            d_emb, src_d = _load_verified_bge(os.path.join(exp_cache, "fiqa_docs.npy"), d_txts, False, batch_size=256)
            te_emb, src_te = _load_verified_bge(os.path.join(exp_cache, "fiqa_te.npy"), te_qs, True, batch_size=256)
            np.savez(fiqa_npz, doc_embs=d_emb, test_q_embs=te_emb)
            manifest["suites"]["fiqa_bge"] = {"path": fiqa_npz, "sources": [src_d, src_te], "elapsed_s": round(time.time() - t0, 2)}
        else:
            zf = np.load(fiqa_npz)
            d_emb, te_emb = zf["doc_embs"], zf["test_q_embs"]
        if "parity_fiqa" in suites and (force or not os.path.exists(os.path.join(data_root, "parity", "fiqa_bge", "meta.json"))):
            tp = time.time()
            d_sp = encode_kure_sparse_csr(d_txts, batch_size=96)
            te_sp = encode_kure_sparse_csr(te_qs, batch_size=96, is_query=True)
            _save_parity(data_root, "fiqa_bge", d_ids, te_ids, te_qr, d_emb, te_emb, d_sp, te_sp, "BAAI/bge-small-en-v1.5", "nlpai-lab/KURE-Sparse-nano")
            manifest["suites"]["parity_fiqa_bge"] = {"elapsed_s": round(time.time() - tp, 2)}

    if "herb" in suites or "parity_herb" in suites:
        t0 = time.time()
        d_ids, d_txts, _, tr_qs, _, te_ids, te_qs, te_qr = load_herb_enterprise_data()
        herb_npz = os.path.join(data_root, "cache", "herb_38k_bge_small.npz")
        if force or not os.path.exists(herb_npz):
            d_emb = encode_bge_small(d_txts, batch_size=256, is_query=False)
            tr_emb = encode_bge_small(tr_qs, batch_size=256, is_query=True)
            te_emb = encode_bge_small(te_qs, batch_size=256, is_query=True)
            np.savez(herb_npz, doc_embs=d_emb, tr_embs=tr_emb, te_embs=te_emb)
            manifest["suites"]["herb_38k_bge"] = {"path": herb_npz, "elapsed_s": round(time.time() - t0, 2)}
        else:
            zh = np.load(herb_npz)
            d_emb, te_emb = zh["doc_embs"], zh["te_embs"]
        if "parity_herb" in suites and (force or not os.path.exists(os.path.join(data_root, "parity", "herb_38k_bge", "meta.json"))):
            tp = time.time()
            d_sp = encode_kure_sparse_csr(d_txts, batch_size=96)
            te_sp = encode_kure_sparse_csr(te_qs, batch_size=96, is_query=True)
            _save_parity(data_root, "herb_38k_bge", d_ids, te_ids, te_qr, d_emb, te_emb, d_sp, te_sp, "BAAI/bge-small-en-v1.5", "nlpai-lab/KURE-Sparse-nano")
            manifest["suites"]["parity_herb_38k_bge"] = {"elapsed_s": round(time.time() - tp, 2)}

    if "parity_legalbench" in suites and (force or not os.path.exists(os.path.join(data_root, "parity", "legalbench_eg2", "meta.json"))):
        tp = time.time()
        d_ids, d_txts, _, _, _, te_ids, te_qs, te_qr = load_legalbench_rag_data(chunk_chars=1500, seed=42)
        d_eg = encode_embeddinggemma_2(d_txts, batch_size=64, is_query=False)
        te_eg = encode_embeddinggemma_2(te_qs, batch_size=64, is_query=True)
        d_sp = encode_kure_sparse_csr(d_txts, batch_size=96)
        te_sp = encode_kure_sparse_csr(te_qs, batch_size=96, is_query=True)
        _save_parity(data_root, "legalbench_eg2", d_ids, te_ids, te_qr, d_eg, te_eg, d_sp, te_sp, "google/embeddinggemma-2", "nlpai-lab/KURE-Sparse-nano")
        manifest["suites"]["parity_legalbench_eg2"] = {"elapsed_s": round(time.time() - tp, 2)}

    with open(os.path.join(data_root, "prepare_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--exp-cache", type=str)
    parser.add_argument("--suites", type=str, default="multihop,hippocamp,fiqa,herb")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    prepare_all(args.data_root, args.exp_cache or os.path.join(args.data_root, "emb_cache"), suites, force=args.force)


if __name__ == "__main__":
    main()
