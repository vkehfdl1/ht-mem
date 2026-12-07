import numpy as np
from scipy import sparse
from .engine import HTMemEngine
from .metrics import evaluate_full_metrics
from .sparse_ht_mem import SparseHTMemEngine


def fuse_candidate_maps(
    dense_maps: list[dict[int, float]],
    sparse_maps: list[dict[int, float]],
    mode: str = "zscore",
    w_sparse: float = 0.25,
    rrf_k: float = 40.0,
    top_k: int = 100,
) -> list[tuple[np.ndarray, np.ndarray]]:
    out: list[tuple[np.ndarray, np.ndarray]] = []
    w_dense = 1.0 - w_sparse
    for dm, sm in zip(dense_maps, sparse_maps):
        all_docs = set(dm.keys()) | set(sm.keys())
        if not all_docs:
            out.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)))
            continue
        if mode == "rrf":
            d_rank = {di: r + 1 for r, (di, _) in enumerate(sorted(dm.items(), key=lambda kv: -kv[1]))}
            s_rank = {di: r + 1 for r, (di, _) in enumerate(sorted(sm.items(), key=lambda kv: -kv[1]))}
            fused = {
                di: ((w_dense / (rrf_k + d_rank[di])) if di in d_rank else 0.0)
                + ((w_sparse / (rrf_k + s_rank[di])) if di in s_rank else 0.0)
                for di in all_docs
            }
        elif mode == "minmax":
            d_vals = list(dm.values())
            s_vals = list(sm.values())
            d_min, d_max = (min(d_vals), max(d_vals)) if d_vals else (0.0, 1.0)
            s_min, s_max = (min(s_vals), max(s_vals)) if s_vals else (0.0, 1.0)
            d_span = max(d_max - d_min, 1e-6)
            s_span = max(s_max - s_min, 1e-6)
            fused = {
                di: w_dense * (((dm[di] - d_min) / d_span) if di in dm else -0.15)
                + w_sparse * (((sm[di] - s_min) / s_span) if di in sm else -0.15)
                for di in all_docs
            }
        elif mode == "zscore":
            d_arr = np.fromiter(dm.values(), dtype=np.float32) if dm else np.array([0.0], dtype=np.float32)
            s_arr = np.fromiter(sm.values(), dtype=np.float32) if sm else np.array([0.0], dtype=np.float32)
            d_mu, d_sd = float(d_arr.mean()), float(d_arr.std()) + 1e-6
            s_mu, s_sd = float(s_arr.mean()), float(s_arr.std()) + 1e-6
            d_floor = (float(d_arr.min()) - d_mu) / d_sd - 0.5
            s_floor = (float(s_arr.min()) - s_mu) / s_sd - 0.5
            fused = {
                di: w_dense * (((dm[di] - d_mu) / d_sd) if di in dm else d_floor)
                + w_sparse * (((sm[di] - s_mu) / s_sd) if di in sm else s_floor)
                for di in all_docs
            }
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")
        items = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        out.append((np.asarray([k for k, _ in items], dtype=np.int32), np.asarray([v for _, v in items], dtype=np.float32)))
    return out


class HybridHTMemEngine:
    def __init__(self, dense_engine: HTMemEngine, sparse_engine: SparseHTMemEngine):
        self.dense_engine = dense_engine
        self.sparse_engine = sparse_engine
        self.fusion_cfg = {"mode": "zscore", "w_sparse": 0.25, "rrf_k": 40.0}

    def calibrate_on_val(
        self,
        val_dense_embs: np.ndarray,
        val_sparse_q: sparse.csr_matrix,
        val_q_texts: list[str] | None,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        beam_branches: int = 8,
        beam_leaves: int = 28,
        extra_metric: str = "AllGold@10",
    ) -> dict:
        d_maps = []
        s_maps = []
        for qi in range(len(val_qids)):
            d_ids, d_sc, _ = self.dense_engine.search(
                val_dense_embs[qi],
                q_text=val_q_texts[qi] if val_q_texts else None,
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                top_k=100,
            )
            s_ids, s_sc, _ = self.sparse_engine.search_e2e_single(
                val_sparse_q[qi],
                beam_branches=beam_branches,
                beam_leaves=beam_leaves,
                top_k=100,
            )
            d_maps.append({int(di): float(v) for di, v in zip(d_ids, d_sc)})
            s_maps.append({int(di): float(v) for di, v in zip(s_ids, s_sc)})

        best_obj = -1.0
        best_cfg = {"mode": "zscore", "w_sparse": 0.25, "rrf_k": 40.0, "val_obj": 0.0}
        for mode in ("minmax", "zscore", "rrf"):
            ws_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0)
            k_grid = (20.0, 40.0, 60.0) if mode == "rrf" else (0.0,)
            for ws in ws_grid:
                for rk_k in k_grid:
                    fused = fuse_candidate_maps(d_maps, s_maps, mode=mode, w_sparse=ws, rrf_k=rk_k, top_k=100)
                    rk = {val_qids[i]: [doc_ids[int(di)] for di in fused[i][0]] for i in range(len(val_qids))}
                    m = evaluate_full_metrics(rk, val_qrels, ks=(10, 20))
                    obj = 0.45 * m["nDCG@10"] + 0.15 * m["MRR@10"] + 0.25 * m["Recall@10"] + 0.15 * m.get(extra_metric, m["Recall@10"])
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = {"mode": mode, "w_sparse": ws, "rrf_k": rk_k, "val_obj": float(obj)}
        self.fusion_cfg = best_cfg
        return dict(best_cfg)

    def search(
        self,
        dense_query: np.ndarray,
        sparse_query: sparse.csr_matrix,
        q_text: str | None = None,
        beam_branches: int = 8,
        beam_leaves: int = 28,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        d_ids, d_sc, d_act = self.dense_engine.search(
            dense_query,
            q_text=q_text,
            beam_branches=beam_branches,
            beam_leaves=beam_leaves,
            top_k=max(100, top_k),
        )
        s_ids, s_sc, s_vis = self.sparse_engine.search_e2e_single(
            sparse_query,
            beam_branches=beam_branches,
            beam_leaves=beam_leaves,
            top_k=max(100, top_k),
        )
        dm = {int(di): float(v) for di, v in zip(d_ids, d_sc)}
        sm = {int(di): float(v) for di, v in zip(s_ids, s_sc)}
        ids, scs = fuse_candidate_maps(
            [dm],
            [sm],
            mode=self.fusion_cfg["mode"],
            w_sparse=float(self.fusion_cfg["w_sparse"]),
            rrf_k=float(self.fusion_cfg.get("rrf_k", 40.0)),
            top_k=top_k,
        )[0]
        s_act = 100.0 * s_vis / max(1, self.sparse_engine.n_docs)
        return ids, scs, min(100.0, d_act + s_act)
