import os
import tempfile
import unittest
import numpy as np
from scipy import sparse
import torch
from ht_mem import (
    ContentAddressedTextTreeModule,
    HTMemConfig,
    HTMemEngine,
    HybridHTMemEngine,
    SparseHTMemConfig,
    SparseHTMemEngine,
    assert_zero_leakage,
    l2_normalize_np,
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

    def test_online_add_document_and_local_leaf_split(self):
        embs, _ = _make_clustered_corpus(n_docs=96, dim=48, n_clusters=4, seed=21)
        cfg = HTMemConfig(depth=2, n_branches=4, max_leaf_docs=12, root_overlap_ratio=1.0, device="cpu")
        eng = HTMemEngine(cfg).fit_index(embs)
        orig_leaves = eng.index.n_leaves_total

        rng = np.random.default_rng(99)
        added_ids = []
        for _ in range(25):
            v = l2_normalize_np(embs[0] + 0.15 * rng.normal(0.0, 1.0, size=48).astype(np.float32))
            added_ids.append(eng.add_document(v))

        self.assertEqual(eng.index.n_docs, 121)
        self.assertGreater(eng.index.n_leaves_total, orig_leaves)
        ids, _, _ = eng.search(eng.index.doc_keys_np[added_ids[-1]], beam_branches=4, beam_leaves=eng.index.n_leaves_total, top_k=5)
        self.assertEqual(int(ids[0]), added_ids[-1])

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

    def test_content_addressed_text_tree_module_o1_params(self):
        embs_small, _ = _make_clustered_corpus(n_docs=120, dim=64, n_clusters=6, seed=11)
        embs_large, _ = _make_clustered_corpus(n_docs=320, dim=64, n_clusters=16, seed=12)
        eng1 = HTMemEngine(HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")).fit_index(embs_small)
        eng2 = HTMemEngine(HTMemConfig(depth=2, n_branches=16, max_leaf_docs=24, device="cpu")).fit_index(embs_large)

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

    def test_sparse_splade_and_hybrid_ht_mem(self):
        embs, labels = _make_clustered_corpus(n_docs=120, dim=48, n_clusters=6, seed=71)
        rng = np.random.default_rng(72)
        vocab = 256
        sp_mat = np.zeros((120, vocab), dtype=np.float32)
        for i in range(120):
            c = int(labels[i])
            base_cols = np.arange(c * 24, c * 24 + 16)
            sp_mat[i, base_cols] = rng.uniform(0.5, 2.0, size=len(base_cols))
            uniq_cols = rng.choice(vocab, size=8, replace=False)
            sp_mat[i, uniq_cols] += rng.uniform(0.8, 2.5, size=8)
        d_sp = sparse.csr_matrix(sp_mat)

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


if __name__ == "__main__":
    unittest.main()
