import os
import tempfile
import unittest
import numpy as np
from scipy import sparse
from ht_mem import (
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
    texts = []
    for i in range(n_docs):
        c = i % n_clusters
        labels[i] = c
        embs[i] = centers[c] + 0.28 * rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        texts.append(f"topic_{c} document_{i} entity_{i % 19} token_{c}_{i % 7}")
    return l2_normalize_np(embs), labels, texts


class TestHTMemEngine(unittest.TestCase):
    def test_packed_depth2_and_depth3_exact_pointing(self):
        embs, _, texts = _make_clustered_corpus(n_docs=320, dim=64, n_clusters=8, seed=7)
        probes = np.arange(0, 320, 4)
        for depth in (2, 3):
            cfg = HTMemConfig(depth=depth, n_branches=8, max_leaf_docs=24, root_overlap_ratio=0.95, device="cpu")
            eng = HTMemEngine(cfg).fit_index(embs, doc_texts=texts, compute_exact=True)
            id_acc, vec_acc = eng.exact_pointing_r1(probes)
            self.assertEqual(id_acc, 1.0)
            self.assertEqual(vec_acc, 1.0)
            ids, scores, act_pct = eng.search(embs[10], top_k=5)
            self.assertEqual(int(ids[0]), 10)
            self.assertGreaterEqual(scores[0], scores[-1])
            self.assertGreater(act_pct, 0.0)
            self.assertLessEqual(act_pct, 100.0)

    def test_collinear_leaf_two_stage_delta_stability(self):
        embs, _, _ = _make_clustered_corpus(n_docs=180, dim=64, n_clusters=6, seed=11)
        base = embs[0].copy()
        rng = np.random.default_rng(12)
        for i in range(1, 20):
            embs[i] = l2_normalize_np(base + 1e-4 * rng.normal(0.0, 1.0, size=64).astype(np.float32))
        cfg = HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")
        eng = HTMemEngine(cfg).fit_index(embs, compute_exact=True)
        unique_probes = np.arange(25, 180, 5)
        id_acc, vec_acc = eng.exact_pointing_r1(unique_probes)
        self.assertEqual(id_acc, 1.0)
        self.assertEqual(vec_acc, 1.0)

    def test_online_add_document_and_local_leaf_split(self):
        embs, _, texts = _make_clustered_corpus(n_docs=96, dim=48, n_clusters=4, seed=21)
        cfg = HTMemConfig(depth=2, n_branches=4, max_leaf_docs=12, root_overlap_ratio=1.0, device="cpu")
        eng = HTMemEngine(cfg).fit_index(embs, doc_texts=texts, compute_exact=True)
        orig_leaves = eng.index.n_leaves_total

        rng = np.random.default_rng(99)
        added_ids = []
        for k in range(25):
            v = l2_normalize_np(embs[0] + 0.15 * rng.normal(0.0, 1.0, size=48).astype(np.float32))
            did = eng.add_document(v, doc_text=f"topic_0 fresh_doc_{k}")
            added_ids.append(did)

        self.assertEqual(eng.index.n_docs, 121)
        self.assertGreater(eng.index.n_leaves_total, orig_leaves)
        probes = np.concatenate([np.arange(0, 96, 6), np.asarray(added_ids)])
        id_acc, vec_acc = eng.exact_pointing_r1(probes, beams=(4, eng.index.n_leaves_total))
        self.assertEqual(id_acc, 1.0)
        self.assertEqual(vec_acc, 1.0)

    def test_zero_label_and_vector_e2e_and_save_load_roundtrip(self):
        embs, _, texts = _make_clustered_corpus(n_docs=160, dim=48, n_clusters=6, seed=33)
        rng = np.random.default_rng(44)
        span_embs = l2_normalize_np(embs + 0.12 * rng.normal(0.0, 1.0, size=embs.shape).astype(np.float32))
        pseudo_q = l2_normalize_np(embs[:60] + 0.18 * rng.normal(0.0, 1.0, size=(60, 48)).astype(np.float32))

        cfg_zl = HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")
        eng_zl = HTMemEngine(cfg_zl).fit_index(embs, doc_texts=texts, compute_exact=True)
        eng_zl.fit_zero_label(pseudo_q, span_mean_embs=span_embs, focal_beta=0.2, epochs=2, batch_size=16)
        ids_zl, _, _ = eng_zl.search(embs[5], top_k=5)
        self.assertIn(5, set(ids_zl.tolist()))

        doc_ids = [f"d{i}" for i in range(160)]
        tr_pos = [[i, (i + 6) % 160] for i in range(60)]
        tr_q = l2_normalize_np(0.55 * embs[:60] + 0.45 * embs[np.arange(6, 66) % 160])
        va_pos = [[i, (i + 6) % 160] for i in range(60, 80)]
        va_q = l2_normalize_np(0.55 * embs[60:80] + 0.45 * embs[np.arange(66, 86) % 160])
        va_qids = [f"vq{i}" for i in range(20)]
        va_qrels = {f"vq{i}": {f"d{60 + i}": 1, f"d{(66 + i) % 160}": 1} for i in range(20)}

        cfg_v3 = HTMemConfig(
            depth=2,
            n_branches=6,
            max_leaf_docs=24,
            n_facets=3,
            root_hidden=32,
            aux_hidden=16,
            branch_hidden=16,
            soft_depth=6,
            soft_asym_rank=8,
            device="cpu",
        )
        eng = HTMemEngine(cfg_v3).fit_index(embs, doc_texts=texts, compute_exact=True)
        eng.fit_vector_e2e(
            tr_q,
            tr_pos,
            val_q_embs=va_q,
            val_pos_lists=va_pos,
            val_q_texts=[texts[i] for i in range(60, 80)],
            val_qids=va_qids,
            doc_ids=doc_ids,
            val_qrels=va_qrels,
            beam_branches=4,
            beam_leaves=10,
            epochs=3,
            soft_epochs=4,
            batch_size=16,
        )
        ids_before, sc_before, _ = eng.search(va_q[0], q_text=texts[60], beam_branches=4, beam_leaves=10, top_k=10)
        self.assertGreater(len(ids_before), 0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "htmem.pt")
            eng.save(ckpt)
            reloaded = HTMemEngine.load(ckpt, device="cpu")
            ids_after, sc_after, _ = reloaded.search(va_q[0], q_text=texts[60], beam_branches=4, beam_leaves=10, top_k=10)
            self.assertTrue(np.array_equal(ids_before, ids_after))
            self.assertTrue(np.allclose(sc_before, sc_after, atol=1e-4))

    def test_default_lightweight_production_mode(self):
        embs, _, texts = _make_clustered_corpus(n_docs=180, dim=64, n_clusters=6, seed=55)
        eng = HTMemEngine(HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")).fit_index(
            embs, doc_texts=texts
        )
        self.assertIsNone(eng.index.leaf_exact_m_np)
        self.assertIsNone(eng.index.leaf_relax_np)
        ids, scores, _ = eng.search(embs[12], top_k=5)
        self.assertEqual(int(ids[0]), 12)
        new_id = eng.add_document(embs[12], doc_text="topic_0 fresh_lightweight")
        self.assertEqual(new_id, 180)
        self.assertIsNone(eng.index.leaf_exact_m_np)
        self.assertIsNone(eng.index.leaf_relax_np)

    def test_sparse_splade_and_hybrid_ht_mem(self):
        embs, labels, texts = _make_clustered_corpus(n_docs=120, dim=48, n_clusters=6, seed=71)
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
        ex_id, ex_vec = sp_eng.exact_pointing_r1(np.arange(0, 120, 6), beam_branches=6, beam_leaves=20)
        self.assertEqual(ex_id, 1.0)
        self.assertEqual(ex_vec, 1.0)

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
        dn_eng = HTMemEngine(HTMemConfig(depth=2, n_branches=6, max_leaf_docs=24, device="cpu")).fit_index(
            embs, doc_texts=texts
        )
        hyb = HybridHTMemEngine(dn_eng, sp_eng)
        cal = hyb.calibrate_on_val(
            embs[48:68],
            d_sp[48:68],
            texts[48:68],
            va_qids,
            doc_ids,
            va_qrels,
            beam_branches=4,
            beam_leaves=10,
        )
        self.assertIn(cal["mode"], ("minmax", "zscore", "rrf"))
        h_ids, h_scs, h_act = hyb.search(embs[50], d_sp[50], q_text=texts[50], beam_branches=4, beam_leaves=10, top_k=5)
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
