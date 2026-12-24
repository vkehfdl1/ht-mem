import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ht_mem import (
    QueryTunerConfig,
    ZeroReembedQueryTuner,
    l2_normalize_np,
    spherical_kmeans_clusters,
)
from ht_mem.query_tuner import (
    normalize_backbone_id,
    precompute_negative_pools,
    resolve_torch_device,
    sample_negatives_for_query,
)


class _MockLoRAEncoder(nn.Module):
    def __init__(self, dim: int, query_to_vec: dict[str, np.ndarray], needs_input_ids: bool = False):
        super().__init__()
        self.device = torch.device("cpu")
        self.needs_input_ids = needs_input_ids
        self.query_to_vec = query_to_vec
        self.adapter = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.adapter.weight)
        self.seen_input_ids_calls = 0

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [self.adapter.weight]

    def count_trainable_params(self) -> int:
        return int(self.adapter.weight.numel())

    def set_lora_train_mode(self, training: bool):
        self.adapter.train(training)

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {"adapter.weight": self.adapter.weight.detach().clone()}

    def load_lora_state_dict(self, state: dict[str, torch.Tensor]):
        with torch.no_grad():
            self.adapter.weight.copy_(state["adapter.weight"])

    def precompute_prefix_states(self, queries, max_len=128, batch_size=32, return_input_ids=False):
        vecs = np.stack([self.query_to_vec[q] for q in queries], axis=0).astype(np.float32)
        t = torch.from_numpy(vecs)
        h = t.unsqueeze(1)
        m = torch.ones((len(queries), 1), dtype=torch.long)
        ids = torch.full((len(queries), 1), 77, dtype=torch.int32)
        pooled = F.normalize(t, p=2, dim=-1)
        if return_input_ids:
            return h, ids, m, pooled
        return h, m, pooled

    def forward_from_prefix(self, h_pre, raw_mask, input_ids=None):
        if self.needs_input_ids:
            assert input_ids is not None
            assert input_ids.dtype == torch.int32
            assert torch.all(input_ids == 77)
            assert raw_mask.dtype == torch.long
            assert torch.all(raw_mask == 1)
            self.seen_input_ids_calls += 1
        base = h_pre[:, 0, :].float()
        out = F.normalize(base + self.adapter(base), p=2, dim=-1)
        return out.unsqueeze(1), out

    def forward_texts(self, queries, max_len=128):
        h, m, _ = self.precompute_prefix_states(queries, max_len=max_len)
        tok, pooled = self.forward_from_prefix(h, m)
        return tok, pooled, m


def _make_misaligned_problem(seed: int = 7, n_docs: int = 256, dim: int = 16, n_queries: int = 40):
    rng = np.random.default_rng(seed)
    centers = l2_normalize_np(rng.normal(size=(8, dim)).astype(np.float32))
    docs = np.empty((n_docs, dim), dtype=np.float32)
    for i in range(n_docs):
        c = centers[i % 8]
        docs[i] = c + 0.15 * rng.normal(size=dim).astype(np.float32)
    docs = l2_normalize_np(docs)

    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)).astype(np.float32))
    rot = q_mat.astype(np.float32)

    queries = [f"q_{i}" for i in range(n_queries)]
    positives = [[int((i * 5) % n_docs)] for i in range(n_queries)]
    query_to_vec = {}
    for q, plist in zip(queries, positives):
        v_pos = docs[plist[0]]
        q_misaligned = l2_normalize_np((v_pos @ rot.T + 0.05 * rng.normal(size=dim)).reshape(1, -1))[0]
        query_to_vec[q] = q_misaligned
    return docs, queries, positives, query_to_vec


def test_spherical_kmeans_clusters_partition_all_docs():
    rng = np.random.default_rng(0)
    docs = l2_normalize_np(rng.normal(size=(160, 16)).astype(np.float32))
    labels, clusters = spherical_kmeans_clusters(docs, target_cluster_size=32, iters=10, seed=42)
    assert labels.shape == (160,)
    assert len(clusters) == 5
    seen = sorted(int(i) for c in clusters for i in c)
    assert seen == list(range(160))


@pytest.mark.parametrize(
    "strategy",
    ["mix_4qhard_4kmeans", "mix_4nv_4kmeans", "nv_margin", "query_hard", "doc_kmeans", "random"],
)
def test_negative_sampling_excludes_positives_and_deduplicates(strategy: str):
    docs, queries, positives, query_to_vec = _make_misaligned_problem()
    frozen_q = np.stack([query_to_vec[q] for q in queries], axis=0)
    cfg = QueryTunerConfig(negative_strategy=strategy, n_mined_negatives=8, n_random_negatives=16, seed=42)
    qh, nv, labels, clusters = precompute_negative_pools(frozen_q, docs, positives, cfg)
    rng = np.random.default_rng(42)
    for qi, plist in enumerate(positives):
        pos_set = set(plist)
        negs = sample_negatives_for_query(
            qi=qi,
            pos_id=plist[0],
            pos_set=pos_set,
            n_docs=docs.shape[0],
            qh_pool=qh[qi],
            nv_pool=nv[qi],
            doc_labels=labels,
            doc_clusters=clusters,
            cfg=cfg,
            rng=rng,
        )
        assert len(negs) == 24
        assert len(set(int(x) for x in negs)) == len(negs)
        assert pos_set.isdisjoint(set(int(x) for x in negs))


def test_zero_reembed_tuner_improves_and_respects_val_gate():
    docs, queries, positives, query_to_vec = _make_misaligned_problem(n_queries=48)
    tr_q, va_q = queries[:36], queries[36:]
    tr_p, va_p = positives[:36], positives[36:]

    enc = _MockLoRAEncoder(dim=16, query_to_vec=query_to_vec)
    cfg = QueryTunerConfig(
        negative_strategy="mix_4qhard_4kmeans",
        n_mined_negatives=8,
        n_random_negatives=24,
        epochs=10,
        batch_size=12,
        lr=0.15,
        val_gate_min_gain=0.05,
        seed=42,
    )
    tuner = ZeroReembedQueryTuner(cfg=cfg, encoder=enc)
    res = tuner.fit(docs, tr_q, tr_p, val_queries=va_q, val_positives=va_p)
    assert res.accepted is True
    assert res.frozen_val_ndcg10 is not None
    assert res.tuned_val_ndcg10 is not None
    assert res.tuned_val_ndcg10 > res.frozen_val_ndcg10 + 0.1
    top_ids, top_scores = tuner.search(va_q, docs, top_k=5)
    assert top_ids.shape == (len(va_q), 5)
    assert top_scores.shape == (len(va_q), 5)

    enc_gate = _MockLoRAEncoder(dim=16, query_to_vec=query_to_vec)
    cfg_gate = QueryTunerConfig(
        negative_strategy="mix_4qhard_4kmeans",
        n_mined_negatives=8,
        n_random_negatives=24,
        epochs=3,
        batch_size=12,
        lr=0.1,
        val_gate_min_gain=0.99,
        seed=42,
    )
    tuner_gate = ZeroReembedQueryTuner(cfg=cfg_gate, encoder=enc_gate)
    res_gate = tuner_gate.fit(docs, tr_q, tr_p, val_queries=va_q, val_positives=va_p)
    assert res_gate.accepted is False
    assert torch.allclose(enc_gate.adapter.weight, torch.zeros_like(enc_gate.adapter.weight))


def test_zero_reembed_tuner_unpacks_input_ids_tuple_order_for_gemma2():
    docs, queries, positives, query_to_vec = _make_misaligned_problem(n_queries=32)
    tr_q, va_q = queries[:24], queries[24:]
    tr_p, va_p = positives[:24], positives[24:]

    enc = _MockLoRAEncoder(dim=16, query_to_vec=query_to_vec, needs_input_ids=True)
    cfg = QueryTunerConfig(
        negative_strategy="mix_4qhard_4kmeans",
        n_mined_negatives=8,
        n_random_negatives=16,
        epochs=4,
        batch_size=8,
        lr=0.15,
        val_gate_min_gain=0.01,
        seed=42,
    )
    tuner = ZeroReembedQueryTuner(cfg=cfg, encoder=enc)
    res = tuner.fit(docs, tr_q, tr_p, val_queries=va_q, val_positives=va_p)
    assert enc.seen_input_ids_calls > 0
    assert res.accepted is True
    assert res.tuned_val_ndcg10 is not None
    assert res.frozen_val_ndcg10 is not None
    assert res.tuned_val_ndcg10 > res.frozen_val_ndcg10


def test_zero_reembed_tuner_saturation_guard_skips_training():
    rng = np.random.default_rng(11)
    docs = l2_normalize_np(rng.normal(size=(64, 16)).astype(np.float32))
    queries = [f"q_{i}" for i in range(20)]
    positives = [[i] for i in range(20)]
    query_to_vec = {q: docs[i] for i, q in enumerate(queries)}
    enc = _MockLoRAEncoder(dim=16, query_to_vec=query_to_vec, needs_input_ids=True)
    cfg = QueryTunerConfig(
        negative_strategy="mix_4qhard_4kmeans",
        epochs=5,
        batch_size=8,
        saturation_val_threshold=0.95,
        seed=42,
    )
    tuner = ZeroReembedQueryTuner(cfg=cfg, encoder=enc)
    res = tuner.fit(docs, queries[:14], positives[:14], val_queries=queries[14:], val_positives=positives[14:])
    assert res.accepted is False
    assert res.best_epoch == 0
    assert res.frozen_val_ndcg10 == pytest.approx(1.0)
    assert enc.seen_input_ids_calls == 0
    assert torch.allclose(enc.adapter.weight, torch.zeros_like(enc.adapter.weight))


def test_device_and_backbone_id_normalization():
    assert resolve_torch_device("cpu") == torch.device("cpu")
    metal_dev = resolve_torch_device("metal")
    assert metal_dev.type in ("mps", "cpu")
    auto_dev = resolve_torch_device("auto")
    assert auto_dev.type in ("cuda", "mps", "cpu")
    assert normalize_backbone_id("native:google/embeddinggemma-2") == "google/embeddinggemma-2"
    assert normalize_backbone_id("native-multimodal:google/embeddinggemma-2") == "google/embeddinggemma-2"
    assert normalize_backbone_id("BAAI/bge-small-en-v1.5") == "BAAI/bge-small-en-v1.5"
