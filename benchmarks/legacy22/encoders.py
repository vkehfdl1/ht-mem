import numpy as np
import torch
from scipy import sparse

from ht_mem import BGE_QUERY_PREFIX, SpladeEncoder, TopKLoRAEncoder
from ht_mem.math_ops import resolve_device

from .datasets import _find_snapshot


def encode_bge_small(
    texts: list[str], batch_size: int = 128, is_query: bool = False
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    snap = _find_snapshot("models--BAAI--bge-small-en-v1.5", "model.safetensors")
    model = SentenceTransformer(snap, device=str(resolve_device()))
    inputs = [BGE_QUERY_PREFIX + t for t in texts] if is_query else texts
    return model.encode(
        inputs,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)


def encode_embeddinggemma_2(
    texts: list[str], batch_size: int = 16, is_query: bool = False
) -> np.ndarray:
    snap = _find_snapshot("models--google--embeddinggemma-2", "model.safetensors")
    model = TopKLoRAEncoder(model_name=snap, device=resolve_device())
    if is_query:
        return torch.cat(
            [
                model.forward_texts_frozen(texts[i : i + 16]).cpu()
                for i in range(0, len(texts), 16)
            ]
        ).numpy()
    return model.encode_documents(texts, batch_size=batch_size).numpy()


def encode_kure_sparse_csr(
    texts: list[str], batch_size: int, *, is_query: bool = False
) -> sparse.csr_matrix:
    snap = _find_snapshot("models--nlpai-lab--KURE-Sparse-nano", "model.safetensors")
    model = SpladeEncoder(snap)
    return model.encode_to_csr(texts, batch_size=min(32, batch_size), is_query=is_query)
