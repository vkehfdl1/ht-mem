import sys
import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F
from .math_ops import compute_sparse_query_stats, l2_normalize_np, zscore_t
from .metrics import evaluate_full_metrics
from .neural_modules import MultiViewTreeHead, build_content_mask
from .packed_index import _build_leaf_sparse_csr


def faiss_available() -> bool:
    try:
        import faiss

        return hasattr(faiss, "IndexHNSWFlat")
    except Exception:
        return False


def _resolve_candidate_scalpel_mode(mode: str) -> str | None:
    m = str(mode).lower()
    if m in ("candidate_local_idf_lift", "local_idf_lift"):
        return "local_idf_lift"
    if m in ("candidate_local_idf", "local_idf"):
        return "local_idf"
    if m in ("candidate_residual", "residual"):
        return "residual"
    return None


class HNSWMultiViewIndex:
    def __init__(
        self,
        doc_keys_np: np.ndarray,
        head: MultiViewTreeHead | None = None,
        lora_encoder=None,
        doc_sparse_csr: sparse.csr_matrix | None = None,
        doc_scalpel_csr: sparse.csr_matrix | None = None,
        branch_sparse_protos_csr: sparse.csr_matrix | None = None,
        sparse_scalpel_mode: str = "none",
        sparse_local_idf_gamma: float = 0.0,
        alpha_score: float | None = None,
        default_alpha_score: float = 0.35,
        m: int = 32,
        ef_construction: int = 128,
        ef_search: int = 128,
        max_query_len: int = 128,
        prefix_tokens: int | None = None,
        use_faiss: bool = True,
        device: str | torch.device | None = None,
    ):
        keys = np.ascontiguousarray(l2_normalize_np(doc_keys_np), dtype=np.float32)
        if keys.ndim != 2 or keys.shape[0] == 0:
            raise ValueError("doc_keys_np must be a non-empty 2D array")
        self.doc_keys_np = keys
        self.n_docs, self.dim = int(keys.shape[0]), int(keys.shape[1])
        self.head = head
        self.lora_encoder = lora_encoder
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.max_query_len = int(max_query_len)
        self.prefix_tokens = (
            int(prefix_tokens)
            if prefix_tokens is not None
            else (int(lora_encoder.prefix_tokens) if lora_encoder is not None else 0)
        )
        if device is not None:
            self.device = torch.device(device) if isinstance(device, str) else device
        elif head is not None:
            self.device = head.root_protos.device
        else:
            self.device = torch.device("cpu")

        self.doc_sparse_csr: sparse.csr_matrix | None = None
        self.doc_scalpel_csr: sparse.csr_matrix | None = None
        self.branch_sparse_protos_csr: sparse.csr_matrix | None = branch_sparse_protos_csr
        self.sparse_vocab_dim: int = 0
        self.sparse_scalpel_mode = str(sparse_scalpel_mode)
        self.sparse_local_idf_gamma = float(sparse_local_idf_gamma)
        self.alpha_score = float(alpha_score) if alpha_score is not None else None
        self.default_alpha_score = float(default_alpha_score)
        self._q_sp_buf: np.ndarray | None = None

        if doc_sparse_csr is not None:
            sp = doc_sparse_csr.tocsr().astype(np.float32, copy=False)
            if sp.shape[0] != self.n_docs:
                raise ValueError(f"doc_sparse_csr rows ({sp.shape[0]}) != n_docs ({self.n_docs})")
            self.doc_sparse_csr = sp
            self.sparse_vocab_dim = int(sp.shape[1])
            self._q_sp_buf = np.zeros(self.sparse_vocab_dim, dtype=np.float32)
            if doc_scalpel_csr is not None:
                sc = doc_scalpel_csr.tocsr().astype(np.float32, copy=False)
                if sc.shape != sp.shape:
                    raise ValueError(f"doc_scalpel_csr shape {sc.shape} != doc_sparse_csr shape {sp.shape}")
                self.doc_scalpel_csr = sc
            else:
                self.doc_scalpel_csr = sp

        self._doc_keys_t: torch.Tensor | None = None
        self._faiss_index = None
        if use_faiss and faiss_available():
            import faiss

            idx = faiss.IndexHNSWFlat(self.dim, self.m, faiss.METRIC_L2)
            idx.hnsw.efConstruction = self.ef_construction
            idx.hnsw.efSearch = self.ef_search
            idx.add(self.doc_keys_np)
            self._faiss_index = idx

    @classmethod
    def from_engine(
        cls,
        engine,
        m: int = 32,
        ef_construction: int = 128,
        ef_search: int = 128,
        use_faiss: bool = True,
    ) -> "HNSWMultiViewIndex":
        if engine.index.doc_keys_np is None:
            raise RuntimeError("build_hnsw_companion requires a built index")
        if engine.text_model is not None and not isinstance(engine.text_model, MultiViewTreeHead):
            raise TypeError("build_hnsw_companion requires head_type='polytree' (MultiViewTreeHead) or cold index")
        return cls(
            doc_keys_np=engine.index.doc_keys_np,
            head=engine.text_model,
            lora_encoder=engine.lora_encoder,
            doc_sparse_csr=engine.index.doc_sparse_csr if engine.index.has_sparse else None,
            doc_scalpel_csr=engine.index.doc_scalpel_csr if engine.index.has_sparse else None,
            branch_sparse_protos_csr=engine.index.branch_sparse_protos_csr if engine.index.has_sparse else None,
            sparse_scalpel_mode=engine.index.sparse_scalpel_mode if engine.index.has_sparse else "none",
            sparse_local_idf_gamma=engine.index.sparse_local_idf_gamma if engine.index.has_sparse else 0.0,
            default_alpha_score=engine.cfg.cold_alpha_score,
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            max_query_len=engine.cfg.max_query_len,
            prefix_tokens=engine.lora_encoder.prefix_tokens if engine.lora_encoder is not None else 0,
            use_faiss=use_faiss,
            device=engine.tree_device,
        )

    @property
    def has_sparse(self) -> bool:
        return self.doc_sparse_csr is not None

    @property
    def uses_faiss(self) -> bool:
        return self._faiss_index is not None

    def parameter_count(self) -> int:
        total = 0
        if self.lora_encoder is not None:
            total += self.lora_encoder.count_trainable_params()
        if self.head is not None:
            total += sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        return total

    def _get_doc_keys_tensor(self, dev: torch.device) -> torch.Tensor:
        if self._doc_keys_t is None or self._doc_keys_t.device != dev or self._doc_keys_t.shape[0] != self.n_docs:
            self._doc_keys_t = torch.from_numpy(self.doc_keys_np).to(dev)
        return self._doc_keys_t

    def _fill_q_buf(self, q_cols: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
        if self._q_sp_buf is None or len(self._q_sp_buf) != self.sparse_vocab_dim:
            self._q_sp_buf = np.zeros(self.sparse_vocab_dim, dtype=np.float32)
        if len(q_cols) > 0:
            self._q_sp_buf[q_cols] = q_vals
        return self._q_sp_buf

    def _clear_q_buf(self, q_cols: np.ndarray):
        if self._q_sp_buf is not None and len(q_cols) > 0:
            self._q_sp_buf[q_cols] = 0.0

    def add_documents(
        self,
        doc_embs: np.ndarray,
        doc_sparse_csr: sparse.csr_matrix | None = None,
        doc_scalpel_csr: sparse.csr_matrix | None = None,
    ) -> dict:
        arr = np.asarray(doc_embs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        new_keys = np.ascontiguousarray(l2_normalize_np(arr), dtype=np.float32)
        n_new = int(new_keys.shape[0])
        if n_new == 0:
            return {
                "n_added": 0,
                "n_docs_before": self.n_docs,
                "n_docs_after": self.n_docs,
                "first_new_id": self.n_docs,
                "last_new_id": self.n_docs - 1,
            }
        if int(new_keys.shape[1]) != self.dim:
            raise ValueError(f"doc_embs dim ({new_keys.shape[1]}) != index dim ({self.dim})")

        old_n = self.n_docs
        self.doc_keys_np = np.ascontiguousarray(np.vstack([self.doc_keys_np, new_keys]), dtype=np.float32)
        self.n_docs = int(self.doc_keys_np.shape[0])
        self._doc_keys_t = None

        if self._faiss_index is not None:
            self._faiss_index.add(new_keys)

        if doc_sparse_csr is not None:
            new_sp = doc_sparse_csr.tocsr().astype(np.float32, copy=False)
            if new_sp.shape[0] != n_new:
                raise ValueError(f"doc_sparse_csr rows ({new_sp.shape[0]}) != n_new ({n_new})")
            if self.doc_sparse_csr is None:
                v_dim = int(new_sp.shape[1])
                pad = sparse.csr_matrix((old_n, v_dim), dtype=np.float32)
                self.doc_sparse_csr = sparse.vstack([pad, new_sp], format="csr", dtype=np.float32)
                self.sparse_vocab_dim = v_dim
                self._q_sp_buf = np.zeros(v_dim, dtype=np.float32)
                if doc_scalpel_csr is not None:
                    new_sc = doc_scalpel_csr.tocsr().astype(np.float32, copy=False)
                    self.doc_scalpel_csr = sparse.vstack([pad, new_sc], format="csr", dtype=np.float32)
                else:
                    self.doc_scalpel_csr = self.doc_sparse_csr
            else:
                if new_sp.shape[1] != self.sparse_vocab_dim:
                    raise ValueError(
                        f"doc_sparse_csr vocab ({new_sp.shape[1]}) != sparse_vocab_dim ({self.sparse_vocab_dim})"
                    )
                self.doc_sparse_csr = sparse.vstack([self.doc_sparse_csr, new_sp], format="csr", dtype=np.float32)
                if doc_scalpel_csr is not None:
                    new_sc = doc_scalpel_csr.tocsr().astype(np.float32, copy=False)
                    base_sc = self.doc_scalpel_csr if self.doc_scalpel_csr is not None else self.doc_sparse_csr[:old_n]
                    self.doc_scalpel_csr = sparse.vstack([base_sc, new_sc], format="csr", dtype=np.float32)
                elif self.doc_scalpel_csr is not None:
                    self.doc_scalpel_csr = sparse.vstack(
                        [self.doc_scalpel_csr, new_sp], format="csr", dtype=np.float32
                    )
        elif self.doc_sparse_csr is not None:
            pad = sparse.csr_matrix((n_new, self.sparse_vocab_dim), dtype=np.float32)
            self.doc_sparse_csr = sparse.vstack([self.doc_sparse_csr, pad], format="csr", dtype=np.float32)
            if self.doc_scalpel_csr is not None:
                self.doc_scalpel_csr = sparse.vstack([self.doc_scalpel_csr, pad], format="csr", dtype=np.float32)

        return {
            "n_added": n_new,
            "n_docs_before": old_n,
            "n_docs_after": self.n_docs,
            "first_new_id": old_n,
            "last_new_id": self.n_docs - 1,
        }

    def add_document(
        self,
        doc_emb: np.ndarray,
        doc_sparse: sparse.csr_matrix | None = None,
    ) -> int:
        rep = self.add_documents(doc_emb, doc_sparse_csr=doc_sparse)
        return int(rep["first_new_id"])

    def search_stage1(
        self,
        q_embs: np.ndarray,
        k: int = 128,
        ef_search: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.asarray(q_embs, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        q_norm = np.ascontiguousarray(l2_normalize_np(q_arr), dtype=np.float32)
        k_eff = max(1, min(int(k), self.n_docs))
        if self._faiss_index is not None:
            eff_ef = int(ef_search) if ef_search is not None else max(self.ef_search, k_eff)
            self._faiss_index.hnsw.efSearch = max(eff_ef, k_eff)
            if sys.platform == "darwin" and q_norm.shape[0] > 1:
                n_q = int(q_norm.shape[0])
                out_ids = np.empty((n_q, k_eff), dtype=np.int32)
                out_sims = np.empty((n_q, k_eff), dtype=np.float32)
                for qi in range(n_q):
                    d_i, id_i = self._faiss_index.search(q_norm[qi : qi + 1], k_eff)
                    out_ids[qi] = id_i[0]
                    out_sims[qi] = 1.0 - 0.5 * d_i[0]
                return out_ids, out_sims
            dists, ids = self._faiss_index.search(q_norm, k_eff)
            sims = (1.0 - 0.5 * dists).astype(np.float32, copy=False)
            return ids.astype(np.int32, copy=False), sims
        sims_all = q_norm @ self.doc_keys_np.T
        n_q = q_norm.shape[0]
        out_ids = np.empty((n_q, k_eff), dtype=np.int32)
        out_sims = np.empty((n_q, k_eff), dtype=np.float32)
        for qi in range(n_q):
            row = sims_all[qi]
            if k_eff < self.n_docs:
                idx = np.argpartition(-row, k_eff - 1)[:k_eff]
                idx = idx[np.argsort(-row[idx], kind="mergesort")]
            else:
                idx = np.argsort(-row, kind="mergesort")
            out_ids[qi] = idx.astype(np.int32, copy=False)
            out_sims[qi] = row[idx].astype(np.float32, copy=False)
        return out_ids, out_sims

    def _score_sparse_candidates(
        self,
        cand_ids: np.ndarray,
        q_buf: np.ndarray,
        sparse_mode: str | None = None,
        sparse_gamma: float | None = None,
    ) -> np.ndarray:
        n_c = int(len(cand_ids))
        out = np.zeros(n_c, dtype=np.float32)
        if n_c == 0 or self.doc_sparse_csr is None:
            return out
        if sparse_mode is None:
            if (
                self.doc_scalpel_csr is not None
                and self.sparse_scalpel_mode != "none"
                and self.sparse_local_idf_gamma > 0.0
            ):
                eff_mode = "leaf_local"
            else:
                eff_mode = "raw"
        else:
            eff_mode = str(sparse_mode).lower()

        cand_scalpel = _resolve_candidate_scalpel_mode(eff_mode)
        if cand_scalpel is not None:
            if sparse_gamma is not None:
                eff_gamma = float(sparse_gamma)
            elif self.sparse_local_idf_gamma > 0.0:
                eff_gamma = float(self.sparse_local_idf_gamma)
            else:
                eff_gamma = 0.25 if cand_scalpel == "residual" else 0.50
            cand_csr = _build_leaf_sparse_csr(
                self.doc_sparse_csr,
                cand_ids,
                scalpel_mode=cand_scalpel,
                local_idf_gamma=eff_gamma,
            )
            return cand_csr.dot(q_buf).astype(np.float32, copy=False)

        if eff_mode == "leaf_local" and self.doc_scalpel_csr is not None:
            src = self.doc_scalpel_csr
        elif eff_mode in ("raw", "none", "leaf_local"):
            src = self.doc_sparse_csr
        else:
            raise ValueError(f"Unknown HNSW sparse_mode: {sparse_mode}")

        indptr = src.indptr
        indices = src.indices
        data = src.data
        for i, di in enumerate(cand_ids):
            di_int = int(di)
            s, e = int(indptr[di_int]), int(indptr[di_int + 1])
            if s < e:
                out[i] = float(np.dot(q_buf[indices[s:e]], data[s:e]))
        return out

    @torch.no_grad()
    def search_encoded(
        self,
        h_tok: torch.Tensor | None,
        cls_norm: torch.Tensor,
        raw_mask: torch.Tensor | None = None,
        stage1_k: int = 128,
        top_k: int = 10,
        stage1_query_embs: np.ndarray | None = None,
        q_sparse_csr: sparse.csr_matrix | None = None,
        sparse_mode: str | None = None,
        sparse_gamma: float | None = None,
        alpha_score: float | None = None,
        ef_search: int | None = None,
        gate_trace: list[dict[str, float]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        dev = self.head.root_protos.device if self.head is not None else self.device
        cls_t = F.normalize(cls_norm.to(dev), p=2, dim=-1)
        bsz = int(cls_t.shape[0])

        if stage1_query_embs is not None:
            s1_q = np.asarray(stage1_query_embs, dtype=np.float32)
            if s1_q.ndim == 1:
                s1_q = s1_q[None, :]
        else:
            s1_q = cls_t.detach().cpu().numpy()

        cand_ids_mat, cand_sims_mat = self.search_stage1(s1_q, k=stage1_k, ef_search=ef_search)

        y_q = None
        r_logits_dn = None
        if self.head is not None and h_tok is not None and raw_mask is not None:
            self.head.eval()
            cmask = build_content_mask(raw_mask.to(dev), prefix_tokens=self.prefix_tokens)
            y_q = self.head.encode_views(cls_t, h_tok.to(dev), cmask)
            if (
                q_sparse_csr is not None
                and self.doc_sparse_csr is not None
                and self.head.modality_gate is not None
                and alpha_score is None
                and self.alpha_score is None
                and self.branch_sparse_protos_csr is not None
            ):
                r_logits_dn = self.head.compute_root_logits(cls_t, y_q)

        k_t = self._get_doc_keys_tensor(dev) if y_q is not None else None
        use_dual = bool(self.doc_sparse_csr is not None and q_sparse_csr is not None)
        q_sp = q_sparse_csr.tocsr().astype(np.float32, copy=False) if use_dual else None
        sp_stats_t = torch.from_numpy(compute_sparse_query_stats(q_sp)).to(dev) if use_dual else None

        out_ids: list[np.ndarray] = []
        out_scs: list[np.ndarray] = []
        vis_sum = 0.0

        for bi in range(bsz):
            raw_row = cand_ids_mat[bi]
            valid_mask = raw_row >= 0
            cands = raw_row[valid_mask]
            if len(cands) == 0:
                out_ids.append(np.empty(0, dtype=np.int32))
                out_scs.append(np.empty(0, dtype=np.float32))
                continue
            cands = np.asarray(list(dict.fromkeys(int(x) for x in cands)), dtype=np.int32)
            vis_sum += float(len(cands))

            if y_q is not None and k_t is not None:
                c_t = torch.from_numpy(cands.astype(np.int64, copy=False)).to(dev)
                dn_sc = self.head.score_single_cands(y_q[bi], k_t.index_select(0, c_t))
            else:
                if len(cands) == len(raw_row[valid_mask]):
                    dn_sc = torch.from_numpy(cand_sims_mat[bi, valid_mask].copy()).to(dev)
                else:
                    c_embs = torch.from_numpy(self.doc_keys_np[cands]).to(dev)
                    dn_sc = torch.mv(c_embs, cls_t[bi])

            q_cols = np.empty(0, dtype=np.int32)
            q_buf = None
            if use_dual:
                sq, eq = int(q_sp.indptr[bi]), int(q_sp.indptr[bi + 1])
                q_cols = q_sp.indices[sq:eq]
                q_vals = q_sp.data[sq:eq]
                q_buf = self._fill_q_buf(q_cols, q_vals)

            try:
                if use_dual and len(q_cols) > 0:
                    sp_sc_np = self._score_sparse_candidates(
                        cands, q_buf, sparse_mode=sparse_mode, sparse_gamma=sparse_gamma
                    )
                    sp_sc = torch.from_numpy(sp_sc_np).to(dev)
                    if alpha_score is not None:
                        a_s_val = float(alpha_score)
                    elif self.alpha_score is not None:
                        a_s_val = float(self.alpha_score)
                    elif self.head is not None and self.head.modality_gate is not None:
                        if r_logits_dn is not None and self.branch_sparse_protos_csr is not None:
                            sp_b_t = torch.from_numpy(
                                self.branch_sparse_protos_csr.dot(q_buf).astype(np.float32, copy=False)
                            ).to(dev)
                            _, a_s_t, _ = self.head.compute_modality_alphas(
                                cls_t[bi : bi + 1],
                                sp_stats_t[bi : bi + 1],
                                r_logits_dn[bi : bi + 1],
                                sp_b_t.unsqueeze(0),
                                freeze_delta=False,
                            )
                        else:
                            _, a_s_t, _ = self.head.compute_modality_alphas(
                                cls_t[bi : bi + 1],
                                sp_stats_t[bi : bi + 1],
                                dn_sc.unsqueeze(0),
                                sp_sc.unsqueeze(0),
                                freeze_delta=False,
                            )
                        a_s_val = float(a_s_t[0].item())
                    else:
                        a_s_val = self.default_alpha_score
                    if gate_trace is not None:
                        gate_trace.append({"alpha_score": a_s_val})
                    final_sc = (1.0 - a_s_val) * zscore_t(dn_sc, dim=0) + a_s_val * zscore_t(sp_sc, dim=0)
                else:
                    if gate_trace is not None:
                        gate_trace.append({"alpha_score": 0.0})
                    final_sc = dn_sc

                k_out = min(int(top_k), len(cands))
                vals, pos = torch.topk(final_sc, k=k_out, largest=True, sorted=True)
                pos_np = pos.cpu().numpy()
                out_ids.append(cands[pos_np].astype(np.int32, copy=False))
                out_scs.append(vals.cpu().numpy().astype(np.float32, copy=False))
            finally:
                if use_dual:
                    self._clear_q_buf(q_cols)

        active_pct = 100.0 * (vis_sum / max(1, bsz)) / max(1, self.n_docs)
        return out_ids, out_scs, float(active_pct)

    def search_text_batch(
        self,
        queries: list[str],
        sparse_queries: sparse.csr_matrix | None = None,
        stage1_mode: str = "poly_self_cls",
        stage1_query_embs: np.ndarray | None = None,
        stage1_k: int = 128,
        top_k: int = 100,
        batch_size: int = 32,
        sparse_mode: str | None = None,
        sparse_gamma: float | None = None,
        alpha_score: float | None = None,
        ef_search: int | None = None,
        gate_trace: list[dict[str, float]] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        if self.lora_encoder is None:
            raise RuntimeError("search_text_batch requires lora_encoder")
        if stage1_mode not in ("poly_self_cls", "frozen_dense", "external_query"):
            raise ValueError(f"Unknown stage1_mode: {stage1_mode}")
        if stage1_mode == "external_query" and stage1_query_embs is None:
            raise ValueError("stage1_query_embs is required when stage1_mode='external_query'")
        self.lora_encoder.set_lora_train_mode(False)

        all_ids: list[np.ndarray] = []
        all_scs: list[np.ndarray] = []
        act_accum = 0.0
        n_total = len(queries)

        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                q_slice = queries[start:end]
                h_tok, cls_n, mask_b = self.lora_encoder.forward_texts(q_slice, max_len=self.max_query_len)
                if stage1_mode == "poly_self_cls":
                    s1_b = None
                elif stage1_mode == "frozen_dense":
                    s1_b = self.lora_encoder.forward_texts_frozen(q_slice, max_len=self.max_query_len).cpu().numpy()
                else:
                    s1_b = stage1_query_embs[start:end]
                sp_b = sparse_queries[start:end] if sparse_queries is not None else None
                ids_l, sc_l, act_p = self.search_encoded(
                    h_tok,
                    cls_n,
                    mask_b,
                    stage1_k=stage1_k,
                    top_k=top_k,
                    stage1_query_embs=s1_b,
                    q_sparse_csr=sp_b,
                    sparse_mode=sparse_mode,
                    sparse_gamma=sparse_gamma,
                    alpha_score=alpha_score,
                    ef_search=ef_search,
                    gate_trace=gate_trace,
                )
                all_ids.extend(ids_l)
                all_scs.extend(sc_l)
                act_accum += act_p * (end - start)

        return all_ids, all_scs, act_accum / max(1, n_total)

    def search(
        self,
        query: np.ndarray | str,
        sparse_query: sparse.csr_matrix | None = None,
        stage1_mode: str = "poly_self_cls",
        stage1_query_emb: np.ndarray | None = None,
        stage1_k: int = 128,
        top_k: int = 10,
        sparse_mode: str | None = None,
        sparse_gamma: float | None = None,
        alpha_score: float | None = None,
        ef_search: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if isinstance(query, str):
            s1_arg = (
                np.asarray(stage1_query_emb, dtype=np.float32)[None, :]
                if (stage1_query_emb is not None and np.asarray(stage1_query_emb).ndim == 1)
                else stage1_query_emb
            )
            ids_l, sc_l, act_p = self.search_text_batch(
                [query],
                sparse_queries=sparse_query,
                stage1_mode=stage1_mode,
                stage1_query_embs=s1_arg,
                stage1_k=stage1_k,
                top_k=top_k,
                sparse_mode=sparse_mode,
                sparse_gamma=sparse_gamma,
                alpha_score=alpha_score,
                ef_search=ef_search,
            )
            return ids_l[0], sc_l[0], act_p

        q_vec = np.asarray(query, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec[None, :]
        cls_t = torch.from_numpy(q_vec)
        ids_l, sc_l, act_p = self.search_encoded(
            h_tok=None,
            cls_norm=cls_t,
            raw_mask=None,
            stage1_k=stage1_k,
            top_k=top_k,
            stage1_query_embs=stage1_query_emb,
            q_sparse_csr=sparse_query,
            sparse_mode=sparse_mode,
            sparse_gamma=sparse_gamma,
            alpha_score=alpha_score,
            ef_search=ef_search,
        )
        return ids_l[0], sc_l[0], act_p

    def calibrate_alpha_on_val(
        self,
        val_queries: list[str] | np.ndarray,
        val_sparse_queries: sparse.csr_matrix,
        val_qids: list[str],
        doc_ids: list[str],
        val_qrels: dict[str, dict[str, int]],
        stage1_mode: str = "poly_self_cls",
        stage1_query_embs: np.ndarray | None = None,
        stage1_k: int = 128,
        sparse_mode: str | None = None,
        sparse_gamma: float | None = None,
        ef_search: int | None = None,
        alpha_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80),
    ) -> dict[str, float]:
        if not self.has_sparse:
            raise RuntimeError("calibrate_alpha_on_val requires attached sparse keys")
        is_text = isinstance(val_queries, list)
        best_ndcg = -1.0
        best_alpha = self.default_alpha_score
        for a_s in alpha_grid:
            if is_text:
                ids_l, _, _ = self.search_text_batch(
                    val_queries,
                    sparse_queries=val_sparse_queries,
                    stage1_mode=stage1_mode,
                    stage1_query_embs=stage1_query_embs,
                    stage1_k=stage1_k,
                    top_k=50,
                    sparse_mode=sparse_mode,
                    sparse_gamma=sparse_gamma,
                    alpha_score=a_s,
                    ef_search=ef_search,
                )
            else:
                q_arr = np.asarray(val_queries, dtype=np.float32)
                ids_l, _, _ = self.search_encoded(
                    h_tok=None,
                    cls_norm=torch.from_numpy(q_arr),
                    raw_mask=None,
                    stage1_k=stage1_k,
                    top_k=50,
                    stage1_query_embs=stage1_query_embs,
                    q_sparse_csr=val_sparse_queries,
                    sparse_mode=sparse_mode,
                    sparse_gamma=sparse_gamma,
                    alpha_score=a_s,
                    ef_search=ef_search,
                )
            rk = {val_qids[i]: [doc_ids[int(di)] for di in ids_l[i] if int(di) >= 0] for i in range(len(val_qids))}
            ndcg = float(evaluate_full_metrics(rk, val_qrels, ks=(10,))["nDCG@10"])
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_alpha = float(a_s)
        self.alpha_score = best_alpha
        return {"alpha_score": best_alpha, "val_ndcg10": best_ndcg}
