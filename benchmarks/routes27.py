from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from torch.nn.functional import normalize

from ht_mem import HTMemEngine, MultiViewTreeHead, compute_sparse_query_stats
from ht_mem.math_ops import zscore_t
from ht_mem.neural_modules import build_content_mask


@dataclass(frozen=True, slots=True)
class Encoded:
    views: torch.Tensor
    cls: torch.Tensor
    roots: torch.Tensor
    lexical: torch.Tensor
    route: torch.Tensor
    score: torch.Tensor


def encode(
    engine: HTMemEngine, texts: list[str], queries: sparse.csr_matrix
) -> Encoded:
    encoder, head = engine.lora_encoder, engine.text_model
    if encoder is None or not isinstance(head, MultiViewTreeHead):
        raise TypeError("Expected PolyTree")
    hidden, cls, mask = encoder.forward_texts(texts, max_len=128)
    cls = normalize(cls)
    content = build_content_mask(mask, prefix_tokens=encoder.prefix_tokens)
    views = head.encode_views(cls, hidden, content)
    if not isinstance(views, torch.Tensor):
        raise TypeError("Expected view tensor")
    roots = head.compute_root_logits(cls, views)
    lexical = torch.from_numpy(
        np.stack(
            [engine.index.score_sparse_branches_from_buf(q) for q in queries.toarray()]
        )
    )
    stats = torch.from_numpy(compute_sparse_query_stats(queries))
    alphas = [
        head.compute_modality_alphas(
            cls[i : i + 1], stats[i : i + 1], roots[i : i + 1], lexical[i : i + 1]
        )
        for i in range(len(texts))
    ]
    return Encoded(
        views,
        cls,
        roots,
        lexical,
        torch.cat([a[0] for a in alphas]),
        torch.cat([a[1] for a in alphas]),
    )


@dataclass(frozen=True, slots=True)
class Query:
    engine: HTMemEngine
    head: MultiViewTreeHead
    batch: Encoded
    i: int
    sparse_vector: np.ndarray

    def leaves(self, weight: float) -> np.ndarray:
        scores = self.batch.roots[self.i]
        if weight:
            scores = (1 - weight) * zscore_t(scores) + weight * zscore_t(
                self.batch.lexical[self.i]
            )
        branches = torch.topk(scores, 8).indices
        logits = self.head.compute_leaf_logits_selected(
            branches, self.batch.views[self.i], self.batch.cls[self.i]
        )
        logits = logits.masked_fill(~self.head.leaf_valid_mask[branches], -1e9)
        positions = torch.topk(logits.flatten(), 28).indices.numpy()
        mapping = self.engine.index.branch_leaf_global_np
        if mapping is None:
            raise ValueError("Missing branch mapping")
        leaves = mapping[branches.numpy()].ravel()[positions]
        if len(set(leaves)) != 28 or min(leaves) < 0:
            raise ArithmeticError("Invalid route")
        return leaves

    def postings(self, leaves: np.ndarray) -> np.ndarray:
        ids = self.engine.index.leaf_doc_ids_np
        if ids is None:
            raise ValueError("Missing document mapping")
        return ids[leaves]

    def production(
        self, leaves: np.ndarray, weight: float
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self.engine.index
        if idx.leaf_keys_np is None:
            raise ValueError("Missing leaf keys")
        keys = torch.from_numpy(idx.leaf_keys_np[leaves]).reshape(-1, self.head.dim)
        doc_ids = self.postings(leaves).ravel()
        valid = torch.from_numpy(doc_ids >= 0)
        dense = self.head.score_single_cands(self.batch.views[self.i], keys)
        if weight:
            lexical = idx.score_sparse_leaves_from_buf(leaves, self.sparse_vector)
            scores = (1 - weight) * zscore_t(dense[valid]) + weight * zscore_t(
                torch.from_numpy(lexical.ravel())[valid]
            )
            doc_ids = doc_ids[valid.numpy()]
        else:
            scores = dense.masked_fill(~valid, -1e9)
        values, pos = torch.topk(scores, 128)
        ids = doc_ids[pos.numpy()]
        _, first = np.unique(ids, return_index=True)
        take = np.sort(first)[:10]
        return ids[take], values.numpy()[take]


def native(
    engine: HTMemEngine, texts: list[str], queries: sparse.csr_matrix
) -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    result = {}
    ids, scores, _ = engine.search_text_batch(texts, top_k=10)
    result["native00"] = (ids, scores)
    if engine.mode == "dual_text_e2e":
        for enabled in (False, True):
            engine.cfg.use_sparse_branch_rescue = enabled
            ids, scores, _ = engine.search_text_batch(
                texts, sparse_queries=queries, top_k=10
            )
            result[f"native{int(enabled)}1"] = (ids, scores)
    return result
