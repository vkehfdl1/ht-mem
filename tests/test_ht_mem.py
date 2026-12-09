import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
from ht_mem import (
    BGE_QUERY_PREFIX,
    ConfidenceAdaptiveModalityGate,
    ContentAddressedTextTreeModule,
    GEMMA2_MODEL_NAME,
    GEMMA2_QUERY_PREFIX,
    HTMemConfig,
    HTMemEngine,
    HybridHTMemEngine,
    LoRALinear,
    SparseHTMemConfig,
    SparseHTMemEngine,
    assert_zero_leakage,
    compute_informative_fraction,
    compute_sparse_query_stats,
    emeans_available,
    l2_normalize_np,
    resolve_backbone_dtype,
    resolve_emeans_backend,
    resolve_query_prefix,
)


def _make_clustered_corpus(n_docs: int = 240, dim: int = 64, n_clusters: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    centers = l2_normalize_np(rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32))
    embs = np.empty((n_docs, dim), dtype=np.float32)
    labels = np.empty(n_docs, dtype=np.int32)
    for i in range(n_docs):
        c = i % n_clusters
        labels[i] = c
        embs[i] = centers[c] + 0.28 * rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return l2_normalize_np(embs), labels


def _make_sparse_for_labels(labels: np.ndarray, vocab: int = 256, seed: int = 72) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    n_docs = len(labels)
    sp_mat = np.zeros((n_docs, vocab), dtype=np.float32)
    n_c = max(1, int(labels.max()) + 1)
    stride = max(8, (vocab - 32) // n_c)
    for i in range(n_docs):
        c = int(labels[i])
        lo = (c * stride) % max(1, vocab - 16)
        base_cols = np.arange(lo, min(vocab, lo + 12))
        sp_mat[i, base_cols] = rng.uniform(0.5, 2.0, size=len(base_cols))
        uniq_cols = rng.choice(vocab, size=8, replace=False)
        sp_mat[i, uniq_cols] += rng.uniform(0.8, 2.5, size=8)
    return sparse.csr_matrix(sp_mat)


class TestHTMemEngine(unittest.TestCase):
    def test_packed_depth2_and_depth3_cold_search(self):
        embs, _ = _make_clustered_corpus(n_docs=320, dim=64, n_clusters=8, seed=7)
        for depth in (2, 3):
            cfg = HTMemConfig(depth=depth, n_branches=8, max_leaf_docs=24, root_overlap_ratio=0.95, device="cpu")
            eng = HTMemEngine(cfg).fit_index(embs)
            ids, scores, act_pct = eng.search(embs[10], top_k=5)
            self.assertEqual(int(ids[0]), 10)
            self.assertGreaterEqual(scores[0], scores[-1])
            self.assertGreater(act_pct, 0.0)
            self.assertLessEqual(act_pct, 100.0)

    def test_balanced_geometry_free_slot_fill_and_auto_branches(self):
        rng = np.random.default_rng(19)
        dim = 64
        base_dir = l2_normalize_np(rng.normal(0.0, 1.0, size=(1, dim)).astype(np.float32))
        centers = l2_normalize_np(base_dir + 0.06 * rng.normal(0.0, 1.0, size=(12, dim)).astype(np.float32))
        embs = np.empty((1200, dim), dtype=np.float32)
        for i in range(1200):
            c = i % 12
            embs[i] = centers[c] + 0.025 * rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        embs = l2_normalize_np(embs)

        cfg_naive = HTMemConfig(
            depth=2,
            n_branches=12,
            max_leaf_docs=48,
            balanced=False,
            root_overlap_mode="ratio",
            root_overlap_ratio=0.93,
            free_slot_leaf_fill=False,
            device="cpu",
        )
        eng_naive = HTMemEngine(cfg_naive).fit_index(embs)
        st_naive = eng_naive.index.structural_stats()

        cfg_bal = HTMemConfig(
            depth=2,
            n_branches=12,
            max_leaf_docs=32,
            balanced=True,
            target_fill=0.80,
            root_overlap_mode="margin",
            target_root_overlap=1.20,
            free_slot_leaf_fill=True,
            device="cpu",
        )
        eng_bal = HTMemEngine(cfg_bal).fit_index(embs)
        st_bal = eng_bal.index.structural_stats()

        self.assertEqual(eng_bal.index.n_branches_actual, 12)
        self.assertGreater(st_bal["fill_ratio_pct"], st_naive["fill_ratio_pct"])
        self.assertGreater(st_bal["fill_ratio_pct"], 85.0)
        self.assertLess(st_bal["dense_ram_mb"], st_naive["dense_ram_mb"] * 0.85)

        eng_auto = HTMemEngine(HTMemConfig(depth=2, n_branches=0, max_leaf_docs=32, device="cpu")).fit_index(embs)
        self.assertGreaterEqual(eng_auto.index.n_branches_actual, 4)
        ids, _, _ = eng_auto.search(embs[77], top_k=5)
        self.assertEqual(int(ids[0]), 77)

    def test_online_add_document_and_local_leaf_split(self):
        embs, _ = _make_clustered_corpus(n_docs=96, dim=48, n_clusters=4, seed=21)
        cfg = HTMemConfig(
            depth=2,
            n_branches=4,
            max_leaf_docs=12,
            root_overlap_mode="none",
            free_slot_leaf_fill=False,
            enable_dynamic_branches=False,
            device="cpu",
        )
        eng = HTMemEngine(cfg).fit_index(embs)
        orig_leaves = eng.index.n_leaves_total

        rng = np.random.default_rng(99)
        added_ids = []
        for _ in range(25):
            v = l2_normalize_np(embs[0] + 0.15 * rng.normal(0.0, 1.0, size=48).astype(np.float32))
            added_ids.append(eng.add_document(v))

        self.assertEqual(eng.index.n_docs, 121)
        self.assertGreater(eng.index.n_leaves_total, orig_leaves)
        ids, _, _ = eng.search(
            eng.index.doc_keys_np[added_ids[-1]], beam_branches=4, beam_leaves=eng.index.n_leaves_total, top_k=5
        )
        self.assertEqual(int(ids[0]), added_ids[-1])

    def test_coherence_gated_dynamic_branch_creation(self):
        rng = np.random.default_rng(51)
        dim = 64
        old_centers = np.zeros((4, dim), dtype=np.float32)
        for i in range(4):
            old_centers[i, i * 8 : (i + 1) * 8] = 1.0
        old_centers = l2_normalize_np(old_centers)
        old_embs = np.vstack(
            [l2_normalize_np(old_centers[i % 4] + 0.12 * rng.normal(0.0, 1.0, size=dim).astype(np.float32)) for i in range(160)]
        )

        novel_center = np.zeros(dim, dtype=np.float32)
        novel_center[48:64] = 1.0
        novel_center = l2_normalize_np(novel_center)
        novel_embs = np.vstack(
            [l2_normalize_np(novel_center + 0.10 * rng.normal(0.0, 1.0, size=dim).astype(np.float32)) for _ in range(60)]
        )

        cfg = HTMemConfig(
            depth=2,
            n_branches=4,
            max_leaf_docs=16,
            balanced=True,
            root_overlap_mode="none",
            free_slot_leaf_fill=False,
            enable_dynamic_branches=True,
            dynamic_novel_quantile=0.20,
            dynamic_min_branch_docs=32,
            device="cpu",
        )
        eng = HTMemEngine(cfg).fit_index(old_embs)
        eng.text_model = ContentAddressedTextTreeModule(
            dim=dim,
            root_protos=eng.index.root_protos_np,
            root_proto_mask=eng.index.root_proto_mask_np,
            branch_summary=eng.index.branch_summary_np,
            leaf_centroids=eng.index.branch_leaf_centroids_np,
            leaf_valid_mask=eng.index.branch_leaf_valid_np,
            root_hidden=32,
            attn_dim=32,
            attn_heads=4,
            tok_proj_rank=16,
            use_modality_gate=True,
            use_adaptive_gate=True,
            gate_hidden=16,
        )
        params_before = eng.parameter_count()
        branches_before = eng.index.n_branches_actual
        info = eng.add_documents(novel_embs, flush_remaining=False)

        self.assertGreater(info["branches_spawned"], 0)
        self.assertGreater(eng.index.n_branches_actual, branches_before)
        self.assertEqual(eng.index.n_docs, 220)
        self.assertEqual(eng.parameter_count(), params_before)
        self.assertEqual(eng.text_model.root_protos.shape[0], eng.index.n_branches_actual)

        ids_old, _, _ = eng.search(old_embs[12], beam_branches=4, beam_leaves=12, top_k=5)
        self.assertEqual(int(ids_old[0]), 12)
        ids_new, _, _ = eng.search(novel_embs[5], beam_branches=4, beam_leaves=12, top_k=5)
        self.assertEqual(int(ids_new[0]), 165)

    def test_zero_label_focal_span_and_save_load(self):
        embs, _ = _make_clustered_corpus(n_docs=160, dim=48, n_clusters=6, seed=33)
        rng = np.random.default_rng(44)
        span_embs = l2_normalize_np(embs + 0.12 * rng.normal(0.0, 1.0, size=embs.shape).astype(np.float32))
        cfg = HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")
        eng = HTMemEngine(cfg).fit_index(embs).fit_zero_label(span_embs, focal_beta=0.20)
        ids_before, sc_before, _ = eng.search(embs[5], top_k=10)
        self.assertIn(5, set(ids_before.tolist()))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "htmem.pt")
            eng.save(ckpt)
            reloaded = HTMemEngine.load(ckpt, device="cpu")
            ids_after, sc_after, _ = reloaded.search(embs[5], top_k=10)
            self.assertTrue(np.array_equal(ids_before, ids_after))
            self.assertTrue(np.allclose(sc_before, sc_after, atol=1e-5))

    def test_unified_single_tree_dual_modal_scalpels_and_save_load(self):
        embs, labels = _make_clustered_corpus(n_docs=180, dim=48, n_clusters=6, seed=61)
        d_sp = _make_sparse_for_labels(labels, vocab=256, seed=62)

        for s_mode, s_gam in (("none", 0.0), ("residual", 0.25), ("local_idf", 0.50), ("local_idf_lift", 0.50)):
            cfg = HTMemConfig(
                depth=2,
                n_branches=6,
                max_leaf_docs=24,
                balanced=True,
                sparse_scalpel_mode=s_mode,
                sparse_local_idf_gamma=s_gam,
                use_sparse_branch_rescue=True,
                use_sparse_leaf_rescue=False,
                device="cpu",
            )
            eng = HTMemEngine(cfg).fit_index(embs, doc_sparse_csr=d_sp)
            self.assertTrue(eng.index.has_sparse)
            self.assertEqual(eng.index.branch_sparse_protos_csr.shape[0], eng.index.n_branches_actual)

            ids, scs, act = eng.search(embs[17], sparse_query=d_sp[17:18], beam_branches=4, beam_leaves=10, top_k=5)
            self.assertEqual(int(ids[0]), 17)
            self.assertGreaterEqual(scs[0], scs[-1])
            self.assertGreater(act, 0.0)

        val_qids = [f"q{i}" for i in range(20)]
        doc_ids = [f"d{i}" for i in range(180)]
        val_qrels = {f"q{i}": {f"d{i}": 1} for i in range(20)}
        cal = eng.calibrate_cold_dual(embs[:20], d_sp[:20], val_qids, doc_ids, val_qrels, beam_branches=4, beam_leaves=10)
        self.assertGreater(cal["val_ndcg10"], 0.90)

        ids_before, sc_before, _ = eng.search(embs[17], sparse_query=d_sp[17:18], beam_branches=4, beam_leaves=10, top_k=5)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "htmem_dual.pt")
            eng.save(ckpt)
            reloaded = HTMemEngine.load(ckpt, device="cpu")
            self.assertTrue(reloaded.index.has_sparse)
            ids_after, sc_after, _ = reloaded.search(
                embs[17], sparse_query=d_sp[17:18], beam_branches=4, beam_leaves=10, top_k=5
            )
            self.assertTrue(np.array_equal(ids_before, ids_after))
            self.assertTrue(np.allclose(sc_before, sc_after, atol=1e-5))

        new_vec = l2_normalize_np(embs[0] + 0.05 * np.ones(48, dtype=np.float32))
        new_id = eng.add_document(new_vec, doc_sparse=d_sp[0:1])
        self.assertEqual(new_id, 180)
        self.assertEqual(eng.index.doc_sparse_csr.shape[0], 181)

    def test_content_addressed_text_tree_and_modality_gate_o1_invariance(self):
        embs_small, labels_s = _make_clustered_corpus(n_docs=120, dim=64, n_clusters=6, seed=11)
        embs_large, labels_l = _make_clustered_corpus(n_docs=480, dim=64, n_clusters=18, seed=12)
        eng1 = HTMemEngine(HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")).fit_index(
            embs_small, doc_sparse_csr=_make_sparse_for_labels(labels_s, vocab=256, seed=13)
        )
        eng2 = HTMemEngine(HTMemConfig(depth=2, n_branches=18, max_leaf_docs=24, device="cpu")).fit_index(
            embs_large, doc_sparse_csr=_make_sparse_for_labels(labels_l, vocab=256, seed=14)
        )

        m1 = ContentAddressedTextTreeModule(
            dim=64,
            root_protos=eng1.index.root_protos_np,
            root_proto_mask=eng1.index.root_proto_mask_np,
            branch_summary=eng1.index.branch_summary_np,
            leaf_centroids=eng1.index.branch_leaf_centroids_np,
            leaf_valid_mask=eng1.index.branch_leaf_valid_np,
            root_hidden=32,
            attn_dim=32,
            attn_heads=4,
            tok_proj_rank=16,
            use_modality_gate=True,
            use_adaptive_gate=True,
            gate_hidden=24,
        )
        m2 = ContentAddressedTextTreeModule(
            dim=64,
            root_protos=eng2.index.root_protos_np,
            root_proto_mask=eng2.index.root_proto_mask_np,
            branch_summary=eng2.index.branch_summary_np,
            leaf_centroids=eng2.index.branch_leaf_centroids_np,
            leaf_valid_mask=eng2.index.branch_leaf_valid_np,
            root_hidden=32,
            attn_dim=32,
            attn_heads=4,
            tok_proj_rank=16,
            use_modality_gate=True,
            use_adaptive_gate=True,
            gate_hidden=24,
        )
        p1 = sum(p.numel() for p in m1.parameters() if p.requires_grad)
        p2 = sum(p.numel() for p in m2.parameters() if p.requires_grad)
        self.assertEqual(p1, p2)

        cls_t = torch.nn.functional.normalize(torch.randn(2, 64), p=2, dim=-1)
        h_tok = torch.randn(2, 12, 64)
        cmask = torch.ones(2, 12, dtype=torch.bool)
        q0, qb, r_logits, tok_cache = m1.compute_branch_queries_and_root_logits(cls_t, h_tok=h_tok, content_mask=cmask)
        self.assertEqual(q0.shape, (2, 64))
        self.assertEqual(qb.shape, (2, eng1.index.n_branches_actual, 64))
        self.assertEqual(r_logits.shape, (2, eng1.index.n_branches_actual))
        self.assertIsNotNone(tok_cache)

        sp_stats = torch.from_numpy(compute_sparse_query_stats(eng1.index.doc_sparse_csr[:2]))
        sp_b = torch.randn(2, eng1.index.n_branches_actual)
        ar, a_s, delta = m1.compute_modality_alphas(q0, sp_stats, r_logits, sp_b)
        self.assertEqual(ar.shape, (2,))
        self.assertEqual(a_s.shape, (2,))
        self.assertEqual(delta.shape, (2, 2))
        self.assertTrue(bool(((ar > 0.0) & (ar < 1.0)).all()))
        self.assertTrue(bool(((a_s > 0.0) & (a_s < 1.0)).all()))

        m1.sync_index_buffers(
            eng2.index.root_protos_np,
            eng2.index.root_proto_mask_np,
            eng2.index.branch_summary_np,
            eng2.index.branch_leaf_centroids_np,
            eng2.index.branch_leaf_valid_np,
        )
        p1_after = sum(p.numel() for p in m1.parameters() if p.requires_grad)
        self.assertEqual(p1, p1_after)
        _, qb_new, r_new, _ = m1.compute_branch_queries_and_root_logits(cls_t, h_tok=h_tok, content_mask=cmask)
        self.assertEqual(qb_new.shape[1], eng2.index.n_branches_actual)
        self.assertEqual(r_new.shape[1], eng2.index.n_branches_actual)

        gate_fixed = ConfidenceAdaptiveModalityGate(dim=64, use_adaptive=False)
        self.assertEqual(sum(p.numel() for p in gate_fixed.parameters()), 2)

    def test_gemma2_dtype_prefix_and_mixed_precision_lora(self):
        self.assertEqual(resolve_query_prefix(GEMMA2_MODEL_NAME, "auto", is_gemma2=True), GEMMA2_QUERY_PREFIX)
        self.assertEqual(resolve_query_prefix("BAAI/bge-small-en-v1.5", "auto", is_gemma2=False), BGE_QUERY_PREFIX)
        self.assertEqual(resolve_query_prefix(GEMMA2_MODEL_NAME, "custom: ", is_gemma2=True), "custom: ")

        self.assertEqual(resolve_backbone_dtype(torch.device("mps"), True, "auto"), torch.bfloat16)
        self.assertEqual(resolve_backbone_dtype(torch.device("cpu"), True, "auto"), torch.float32)
        self.assertEqual(resolve_backbone_dtype(torch.device("cpu"), True, "bf16"), torch.float32)
        self.assertEqual(resolve_backbone_dtype(torch.device("cpu"), False, "auto"), torch.float32)
        with self.assertRaises(ValueError):
            resolve_backbone_dtype(torch.device("mps"), True, "fp16")

        base = nn.Linear(32, 48, bias=False).to(dtype=torch.bfloat16)
        lora = LoRALinear(base, rank=4, alpha=8.0, dropout=0.0)
        self.assertEqual(lora.lora_a.dtype, torch.float32)
        self.assertEqual(lora.lora_b.dtype, torch.float32)
        x_bf16 = torch.randn(3, 5, 32, dtype=torch.bfloat16)
        y = lora(x_bf16)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(y.shape, (3, 5, 48))
        self.assertTrue(torch.isfinite(y).all())

    def test_frozen_saturation_gate_skips_lora_cleanly(self):
        embs, _ = _make_clustered_corpus(n_docs=96, dim=32, n_clusters=4, seed=81)
        cfg = HTMemConfig(
            depth=2,
            n_branches=4,
            max_leaf_docs=16,
            saturation_val_threshold=0.90,
            device="cpu",
        )
        eng = HTMemEngine(cfg).fit_index(embs)

        class _FakeEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.needs_input_ids = False
                self.prefix_tokens = 0
                self.w = nn.Parameter(torch.zeros(4, 4))

            def precompute_prefix_states(self, queries, max_len=128, batch_size=32, return_input_ids=False):
                n = len(queries)
                h = torch.zeros(n, 4, 32)
                ids = torch.zeros(n, 4, dtype=torch.int32)
                m = torch.ones(n, 4, dtype=torch.long)
                pooled = torch.from_numpy(embs[:n].copy())
                return (h, ids, m, pooled) if return_input_ids else (h, m, pooled)

            def freeze_all_lora(self):
                for p in self.parameters():
                    p.requires_grad = False

            def set_lora_train_mode(self, training):
                pass

            def count_trainable_params(self):
                return sum(p.numel() for p in self.parameters() if p.requires_grad)

            def forward_texts(self, queries, max_len=128):
                n = len(queries)
                return torch.zeros(n, 4, 32), torch.from_numpy(embs[:n].copy()), torch.ones(n, 4, dtype=torch.long)

        doc_ids = [f"d{i}" for i in range(96)]
        val_qids = [f"vq{i}" for i in range(16)]
        val_qs = [f"query {i}" for i in range(16)]
        val_qrels = {f"vq{i}": {f"d{i}": 1} for i in range(16)}

        with patch("ht_mem.engine.TopKLoRAEncoder", return_value=_FakeEncoder()):
            eng.fit_text_e2e(
                train_q_texts=[f"tq {i}" for i in range(20)],
                train_pos_lists=[[i] for i in range(20)],
                val_q_texts=val_qs,
                val_qids=val_qids,
                doc_ids=doc_ids,
                val_qrels=val_qrels,
                beam_branches=4,
                beam_leaves=16,
                epochs=2,
            )

        self.assertEqual(eng.mode, "cold_saturated")
        self.assertTrue(eng.fit_info.get("skipped_saturated"))
        self.assertIsNone(eng.text_model)
        self.assertEqual(eng.parameter_count(), 0)
        ids, _, _ = eng.search("query 0", beam_branches=4, beam_leaves=16, top_k=5)
        self.assertEqual(int(ids[0]), 0)

    def test_sparse_splade_and_hybrid_ht_mem(self):
        embs, labels = _make_clustered_corpus(n_docs=120, dim=48, n_clusters=6, seed=71)
        d_sp = _make_sparse_for_labels(labels, vocab=256, seed=72)

        cfg_sp = SparseHTMemConfig(
            n_branches=6,
            max_leaf_docs=24,
            latent_dim=32,
            n_facets=2,
            root_hidden=32,
            aux_hidden=16,
            branch_hidden=16,
            branch_vocab_k=64,
            soft_depth=5,
            train_device="cpu",
            seed=42,
        )
        sp_eng = SparseHTMemEngine(cfg_sp).fit_index(d_sp)
        ids_cold, _, _ = sp_eng.search_cold_single(d_sp[10], beam_branches=4, beam_leaves=10, top_k=5)
        self.assertEqual(int(ids_cold[0]), 10)

        tr_pos = [[i, (i + 6) % 120] for i in range(48)]
        va_pos = [[i, (i + 6) % 120] for i in range(48, 68)]
        doc_ids = [f"d{i}" for i in range(120)]
        va_qids = [f"vq{i}" for i in range(20)]
        va_qrels = {f"vq{i}": {f"d{48 + i}": 1, f"d{(54 + i) % 120}": 1} for i in range(20)}

        sp_eng.fit_e2e(
            d_sp[:48],
            tr_pos,
            val_q_csr=d_sp[48:68],
            val_pos_lists=va_pos,
            val_qids=va_qids,
            doc_ids=doc_ids,
            val_qrels=va_qrels,
            beam_branches=4,
            beam_leaves=10,
            epochs=2,
            soft_epochs=2,
            batch_size=16,
        )
        dn_eng = HTMemEngine(HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")).fit_index(embs)
        hyb = HybridHTMemEngine(dn_eng, sp_eng)
        cal = hyb.calibrate_on_val(embs[48:68], d_sp[48:68], va_qids, doc_ids, va_qrels, beam_branches=4, beam_leaves=10)
        self.assertIn(cal["mode"], ("minmax", "zscore", "rrf"))
        h_ids, h_scs, h_act = hyb.search(embs[50], d_sp[50], beam_branches=4, beam_leaves=10, top_k=5)
        self.assertGreater(len(h_ids), 0)
        self.assertGreaterEqual(h_scs[0], h_scs[-1])
        self.assertGreater(h_act, 0.0)

    def test_zero_leakage_guard(self):
        assert_zero_leakage(["q1", "q2"], ["Hello World", "Second Query"], ["q3"], ["Third Query"])
        with self.assertRaises(AssertionError):
            assert_zero_leakage(["q1"], ["Hello World"], ["q1"], ["Different Text"])
        with self.assertRaises(AssertionError):
            assert_zero_leakage(["q1"], ["  hello world "], ["q2"], ["Hello World"])

    def test_v42_auto_tiered_emeans_partitioners_and_fallback(self):
        embs, _ = _make_clustered_corpus(n_docs=320, dim=48, n_clusters=8, seed=91)
        cfg_small = HTMemConfig(
            depth=2,
            n_branches=8,
            max_leaf_docs=24,
            partitioner="auto",
            emeans_min_n=4096,
            device="cpu",
        )
        eng_small = HTMemEngine(cfg_small).fit_index(embs)
        self.assertEqual(eng_small.index.root_partitioner_used, "balanced_kmeans")
        self.assertEqual(eng_small.index.structural_stats()["root_partitioner_used"], "balanced_kmeans")

        if emeans_available():
            backend = resolve_emeans_backend("auto")
            self.assertIn(backend, ("cuda", "numpy", "torch_cpu"))

            cfg_auto_em = HTMemConfig(
                depth=2,
                n_branches=8,
                max_leaf_docs=24,
                partitioner="auto",
                emeans_min_n=200,
                emeans_nepochs=3.0,
                device="cpu",
            )
            eng_auto_em = HTMemEngine(cfg_auto_em).fit_index(embs)
            self.assertTrue(eng_auto_em.index.root_partitioner_used.startswith("emeans_softband:"))
            ids_a, sc_a, _ = eng_auto_em.search(embs[15], beam_branches=6, beam_leaves=16, top_k=5)
            self.assertEqual(int(ids_a[0]), 15)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt = os.path.join(tmp, "htmem_v42.pt")
                eng_auto_em.save(ckpt)
                reloaded = HTMemEngine.load(ckpt, device="cpu")
                self.assertEqual(reloaded.index.root_partitioner_used, eng_auto_em.index.root_partitioner_used)
                self.assertEqual(reloaded.index.partitioner, "auto")
                ids_r, sc_r, _ = reloaded.search(embs[15], beam_branches=6, beam_leaves=16, top_k=5)
                self.assertTrue(np.array_equal(ids_a, ids_r))
                self.assertTrue(np.allclose(sc_a, sc_r, atol=1e-5))

            for mode_name in ("emeans_strict", "emeans_spherical", "hybrid_emeans"):
                cfg_m = HTMemConfig(
                    depth=2,
                    n_branches=8,
                    max_leaf_docs=24,
                    partitioner=mode_name,
                    emeans_nepochs=2.0,
                    device="cpu",
                )
                eng_m = HTMemEngine(cfg_m).fit_index(embs)
                self.assertTrue(eng_m.index.root_partitioner_used.startswith(f"{mode_name}:"))
                ids_m, _, _ = eng_m.search(embs[22], beam_branches=6, beam_leaves=16, top_k=5)
                self.assertEqual(int(ids_m[0]), 22)

            cfg_d3 = HTMemConfig(
                depth=3,
                n_branches=8,
                max_leaf_docs=24,
                partitioner="auto",
                emeans_min_n=200,
                emeans_nepochs=2.0,
                device="cpu",
            )
            eng_d3 = HTMemEngine(cfg_d3).fit_index(embs)
            self.assertTrue(eng_d3.index.root_partitioner_used.startswith("emeans_softband:"))
            ids_d3, _, _ = eng_d3.search(embs[9], top_k=5)
            self.assertEqual(int(ids_d3[0]), 9)

        with patch("ht_mem.partitioners.emeans_available", return_value=False):
            cfg_fb = HTMemConfig(
                depth=2,
                n_branches=8,
                max_leaf_docs=24,
                partitioner="emeans_softband",
                device="cpu",
            )
            eng_fb = HTMemEngine(cfg_fb).fit_index(embs)
            self.assertEqual(eng_fb.index.root_partitioner_used, "balanced_kmeans")
            ids_fb, _, _ = eng_fb.search(embs[3], beam_branches=6, beam_leaves=16, top_k=5)
            self.assertEqual(int(ids_fb[0]), 3)

    def test_v42_symmetric_branch_local_centering_cold_search(self):
        embs, labels = _make_clustered_corpus(n_docs=240, dim=48, n_clusters=6, seed=97)
        d_sp = _make_sparse_for_labels(labels, vocab=256, seed=98)

        cfg_d2 = HTMemConfig(
            depth=2,
            n_branches=6,
            max_leaf_docs=24,
            cold_branch_center_alpha=0.35,
            sparse_scalpel_mode="local_idf_lift",
            sparse_local_idf_gamma=0.50,
            device="cpu",
        )
        eng_d2 = HTMemEngine(cfg_d2).fit_index(embs, doc_sparse_csr=d_sp)
        ids_dn, sc_dn, _ = eng_d2.search(embs[19], beam_branches=4, beam_leaves=10, top_k=5)
        self.assertEqual(int(ids_dn[0]), 19)
        self.assertTrue(np.all(np.isfinite(sc_dn)))

        ids_du, sc_du, _ = eng_d2.search(embs[19], sparse_query=d_sp[19:20], beam_branches=4, beam_leaves=10, top_k=5)
        self.assertEqual(int(ids_du[0]), 19)
        self.assertTrue(np.all(np.isfinite(sc_du)))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "htmem_center.pt")
            eng_d2.save(ckpt)
            reloaded = HTMemEngine.load(ckpt, device="cpu")
            self.assertAlmostEqual(reloaded.index.cold_branch_center_alpha, 0.35, places=6)
            ids_r, sc_r, _ = reloaded.search(embs[19], sparse_query=d_sp[19:20], beam_branches=4, beam_leaves=10, top_k=5)
            self.assertTrue(np.array_equal(ids_du, ids_r))
            self.assertTrue(np.allclose(sc_du, sc_r, atol=1e-5))

        cfg_d3 = HTMemConfig(
            depth=3,
            n_branches=6,
            max_leaf_docs=24,
            cold_branch_center_alpha=0.35,
            device="cpu",
        )
        eng_d3 = HTMemEngine(cfg_d3).fit_index(embs)
        ids_d3, sc_d3, _ = eng_d3.search(embs[11], top_k=5)
        self.assertEqual(int(ids_d3[0]), 11)
        self.assertTrue(np.all(np.isfinite(sc_d3)))

    def test_v42_corpus_hygiene_informative_fraction(self):
        self.assertEqual(compute_informative_fraction([]), 0.0)
        texts = [
            "Short stub",
            "A" * 120,
            "   " + "B" * 85 + "   ",
            None,
            "Tiny header",
        ]
        self.assertAlmostEqual(compute_informative_fraction(texts, min_chars=80), 0.40, places=6)
        self.assertAlmostEqual(compute_informative_fraction(["X" * 100, "Y" * 90], min_chars=80), 1.0, places=6)

    def test_lora_merge_and_bundle_export(self):
        import json

        torch.manual_seed(77)
        base = nn.Linear(32, 48, bias=True)
        lora = LoRALinear(base, rank=6, alpha=12.0, dropout=0.0)
        with torch.no_grad():
            lora.lora_b.normal_(mean=0.0, std=0.1)
        lora.eval()
        x = torch.randn(4, 7, 32)
        with torch.no_grad():
            y_lora = lora(x)
            w_merged = lora.merged_weight()
            y_merged = torch.nn.functional.linear(x, w_merged, base.bias)
        self.assertTrue(torch.allclose(y_lora, y_merged, atol=1e-5))

        embs, labels = _make_clustered_corpus(n_docs=120, dim=32, n_clusters=4, seed=99)
        d_sp = _make_sparse_for_labels(labels, vocab=128, seed=100)
        eng = HTMemEngine(HTMemConfig(depth=2, n_branches=4, max_leaf_docs=24, device="cpu")).fit_index(
            embs, doc_sparse_csr=d_sp
        )
        doc_ids = [f"doc-{i:04d}" for i in range(120)]
        with tempfile.TemporaryDirectory() as tmp:
            bdir = os.path.join(tmp, "sample.htmem")
            manifest = eng.export_bundle(bdir, doc_ids=doc_ids, default_beams=(4, 12))
            self.assertEqual(manifest["format"], "ht-mem-bundle")
            self.assertEqual(manifest["n_docs"], 120)
            self.assertEqual(manifest["default_beams"], [4, 12])
            self.assertTrue(manifest["has_sparse"])
            self.assertFalse(manifest["has_text_model"])
            self.assertTrue(os.path.isfile(os.path.join(bdir, "manifest.json")))
            self.assertTrue(os.path.isfile(os.path.join(bdir, "index.htmm")))
            with open(os.path.join(bdir, "doc_ids.json"), "r", encoding="utf-8") as f:
                loaded_ids = json.load(f)
            self.assertEqual(loaded_ids, doc_ids)

    def test_lemma33_strict_bounded_residual_and_zero_gate_init(self):
        from ht_mem.neural_modules import PrototypeTokenCrossAttention

        torch.manual_seed(123)
        attn_zero = PrototypeTokenCrossAttention(dim=32, attn_dim=32, n_heads=4, tok_proj_rank=16, zero_gate_init=True)
        for p in (
            attn_zero.geo_val_gate,
            attn_zero.proj_val_gate,
            attn_zero.tok_route_scale,
            attn_zero.tok_maxsim_weight,
            attn_zero.leaf_tok_route_w,
            attn_zero.leaf_ctx_gate,
        ):
            self.assertAlmostEqual(float(p.item()), 0.0, places=7)

        attn = PrototypeTokenCrossAttention(dim=32, attn_dim=32, n_heads=4, tok_proj_rank=16, out_max_norm=0.85)
        with torch.no_grad():
            attn.w_o.weight.normal_(0.0, 2.0)
            attn.geo_val_gate.fill_(100.0)
            attn.proj_val_gate.fill_(100.0)
        attn.eval()
        h_tok = torch.nn.functional.normalize(torch.randn(4, 8, 32), p=2, dim=-1)
        cmask = torch.ones(4, 8, dtype=torch.bool)
        h_space, k, v, sal_bias, cm, _ = attn.encode_tokens(h_tok, cmask)
        nodes = torch.nn.functional.normalize(torch.randn(4, 6, 32), p=2, dim=-1)
        geo_aff = torch.matmul(nodes, h_space.transpose(-2, -1))
        with torch.no_grad():
            delta = attn.attend_node_vectors(nodes, geo_aff, h_space, k, v, sal_bias, cm)
        norms = delta.norm(dim=-1)
        self.assertLessEqual(float(norms.max().item()), 0.8501)
        q0 = torch.nn.functional.normalize(torch.randn(4, 1, 32), p=2, dim=-1)
        sum_norms = (q0 + delta).norm(dim=-1)
        self.assertGreaterEqual(float(sum_norms.min().item()), 0.1499)

    def test_staged_novel_docs_zero_t1_leaf_drift_and_immediate_search(self):
        rng = np.random.default_rng(2026)
        t1_centers = np.zeros((4, 32), dtype=np.float32)
        for c in range(4):
            t1_centers[c, c * 4 : (c + 1) * 4] = 1.0
        t1_centers = l2_normalize_np(t1_centers)
        t1_embs = np.vstack(
            [l2_normalize_np(t1_centers[i % 4] + 0.05 * rng.normal(size=(1, 32)).astype(np.float32)) for i in range(160)]
        )
        cfg = HTMemConfig(
            depth=2,
            n_branches=4,
            max_leaf_docs=24,
            enable_dynamic_branches=True,
            stage_novel_docs=True,
            dynamic_min_branch_docs=40,
            device="cpu",
        )
        eng = HTMemEngine(cfg).fit_index(t1_embs)
        t1_leaves_before = eng.index.n_leaves_total
        t1_leaf_cents_before = eng.index.leaf_centroids_flat_np[:t1_leaves_before].copy()
        t1_root_protos_before = eng.index.root_protos_np.copy()

        t2_center = np.zeros((1, 32), dtype=np.float32)
        t2_center[0, 24:32] = 1.0
        t2_center = l2_normalize_np(t2_center)[0]
        t2_part1 = np.vstack(
            [l2_normalize_np(t2_center + 0.04 * rng.normal(size=(1, 32)).astype(np.float32)) for _ in range(20)]
        )
        t2_part2 = np.vstack(
            [l2_normalize_np(t2_center + 0.04 * rng.normal(size=(1, 32)).astype(np.float32)) for _ in range(40)]
        )

        eng.add_documents(t2_part1, flush_remaining=False)
        self.assertEqual(len(eng.index.get_staged_doc_ids()), 20)
        ids_pre, _, _ = eng.search(t2_part1[0], beam_branches=4, beam_leaves=8, top_k=5)
        self.assertEqual(int(ids_pre[0]), 160)
        self.assertEqual(eng.index.n_leaves_total, t1_leaves_before)

        rep = eng.add_documents(t2_part2, flush_remaining=True)
        self.assertGreaterEqual(rep["branches_spawned"], 1)
        self.assertEqual(len(eng.index.get_staged_doc_ids()), 0)
        t1_leaf_drift = float(np.max(np.abs(eng.index.leaf_centroids_flat_np[:t1_leaves_before] - t1_leaf_cents_before)))
        t1_root_drift = float(
            np.max(np.abs(eng.index.root_protos_np[: len(t1_root_protos_before)] - t1_root_protos_before))
        )
        self.assertEqual(t1_leaf_drift, 0.0)
        self.assertEqual(t1_root_drift, 0.0)
        ids_post, _, _ = eng.search(t2_part2[0], beam_branches=5, beam_leaves=10, top_k=5)
        self.assertEqual(int(ids_post[0]), 180)

    def test_staged_novel_docs_text_encoded_search_and_default_config(self):
        self.assertFalse(HTMemConfig().own_leaf_neg_scoring)
        rng = np.random.default_rng(2027)
        t1_centers = np.zeros((4, 32), dtype=np.float32)
        for c in range(4):
            t1_centers[c, c * 4 : (c + 1) * 4] = 1.0
        t1_centers = l2_normalize_np(t1_centers)
        t1_embs = np.vstack(
            [l2_normalize_np(t1_centers[i % 4] + 0.05 * rng.normal(size=(1, 32)).astype(np.float32)) for i in range(160)]
        )
        cfg = HTMemConfig(
            depth=2,
            n_branches=4,
            max_leaf_docs=24,
            enable_dynamic_branches=True,
            stage_novel_docs=True,
            dynamic_min_branch_docs=40,
            device="cpu",
        )
        eng = HTMemEngine(cfg).fit_index(t1_embs)
        from types import SimpleNamespace

        eng.lora_encoder = SimpleNamespace(prefix_tokens=0)
        eng.text_model = ContentAddressedTextTreeModule(
            dim=32,
            root_protos=eng.index.root_protos_np,
            root_proto_mask=eng.index.root_proto_mask_np,
            branch_summary=eng.index.branch_summary_np,
            leaf_centroids=eng.index.branch_leaf_centroids_np,
            leaf_valid_mask=eng.index.branch_leaf_valid_np,
            root_hidden=32,
            attn_dim=32,
            attn_heads=4,
            tok_proj_rank=16,
            zero_gate_init=True,
        )
        t2_center = np.zeros((1, 32), dtype=np.float32)
        t2_center[0, 24:32] = 1.0
        t2_center = l2_normalize_np(t2_center)[0]
        t2_part1 = np.vstack(
            [l2_normalize_np(t2_center + 0.04 * rng.normal(size=(1, 32)).astype(np.float32)) for _ in range(20)]
        )
        eng.add_documents(t2_part1, flush_remaining=False)
        self.assertEqual(len(eng.index.get_staged_doc_ids()), 20)
        q_cls = torch.from_numpy(t2_part1[:2].copy())
        h_tok = torch.nn.functional.normalize(torch.randn(2, 6, 32), p=2, dim=-1)
        cmask = torch.ones(2, 6, dtype=torch.bool)
        ids_list, scs_list, act_pct = eng._score_text_encoded(
            h_tok, q_cls, cmask, beam_branches=4, beam_leaves=8, top_k=5
        )
        self.assertEqual(int(ids_list[0][0]), 160)
        self.assertGreater(act_pct, 0.0)
        self.assertGreaterEqual(float(scs_list[0][0]), float(scs_list[0][-1]))

    def test_sparse_hard_negative_mining_csr_inverted_index_exactness(self):
        from ht_mem.engine import _mine_sparse_hard_negatives

        embs, labels = _make_clustered_corpus(n_docs=100, dim=32, n_clusters=5, seed=31)
        d_sp = _make_sparse_for_labels(labels, vocab=128, seed=32)
        q_sp = d_sp[:12].tocsr()
        pos_lists = [[i] for i in range(12)]
        mined = _mine_sparse_hard_negatives(q_sp, d_sp, pos_lists, top_k=10)
        dense_sims = (q_sp @ d_sp.T).toarray()
        for qi in range(12):
            row = dense_sims[qi].copy()
            row[qi] = -1.0
            exp = [int(x) for x in np.argsort(-row) if row[x] > 0.0][:10]
            self.assertEqual(len(mined[qi]), len(exp))
            for a, b in zip(mined[qi], exp):
                self.assertAlmostEqual(float(dense_sims[qi, a]), float(dense_sims[qi, b]), places=5)

    def test_auto_partitioner_three_tier_routing(self):
        from ht_mem.partitioners import partition_vectors

        embs, _ = _make_clustered_corpus(n_docs=200, dim=32, n_clusters=4, seed=55)
        _, _, u_small = partition_vectors(embs, n_clusters=4, partitioner="auto", emeans_min_n=500, emeans_strict_min_n=1000)
        self.assertEqual(u_small, "balanced_kmeans")
        if emeans_available():
            _, _, u_mid = partition_vectors(
                embs, n_clusters=4, partitioner="auto", emeans_min_n=64, emeans_strict_min_n=500, emeans_nepochs=1.0
            )
            self.assertTrue(u_mid.startswith("emeans_softband:"))
            _, _, u_big = partition_vectors(
                embs, n_clusters=4, partitioner="auto", emeans_min_n=64, emeans_strict_min_n=150, emeans_nepochs=1.0
            )
            self.assertTrue(u_big.startswith("emeans_strict:"))


if __name__ == "__main__":
    unittest.main()
