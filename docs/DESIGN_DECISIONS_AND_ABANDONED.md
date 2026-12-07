# Design Decisions & Abandoned Approaches (실험 기록지)

This log documents every architectural idea we implemented, measured empirically under strict Zero Data Leakage (`LEAKAGE=0`), and **explicitly decided NOT to keep** in the core HT-MEM retrieval engine, along with the exact data behind each decision.

## Core Problem Statement
> Every user/organization has a different corpus where generalized single-vector embeddings hit a performance ceiling. Our goal is a **clean, fast, corpus-specific retrieval architecture** that adapts to a target corpus using **few or zero queries**, **without re-indexing frozen document embeddings**, and **without catastrophic forgetting** when new documents or topics arrive.

---

## What We Keep (Core Architecture)
1. **Packed-`bmm` $L$-Depth Sparse Tree Index (`src/ht_mem/packed_index.py`)**: Fast sub-millisecond cold traversal (`0.35ms` at 57k docs, `1.21ms` at 1M docs) over frozen single-vector document embeddings + 1-pass online `add_document` with local leaf splits.
2. **Content-Addressed $O(1)$ Text-to-Tree (`TextE2E-O1`, `src/ht_mem/engine.py`, `neural_modules.py`, `lora_encoder.py`)**: Top-$K$ LoRA query encoder + ONE shared $O(1)$-param (`388.7K`) Prototype-Token Cross-Attention operator over frozen corpus prototypes/centroids. Beats 100% Full-Scan Query-LoRA by `+6.18%p` 4-suite mean and `+9.0%p` on completely unseen products (`HERB 3A 0% overlap`) with **0% forgetting**.
3. **Sparse-Native SPLADE HT-MEM (`KURE-Sparse-nano`) & Hybrid Fusion (`src/ht_mem/sparse_ht_mem.py`, `hybrid.py`)**: Active-vocab branch term re-weighting + expansion (`HERB 38.5k: 0.4542` standalone, `0.4855` / `6.5x R@20` hybrid).

---

## Approaches Tested & Explicitly Abandoned / Removed from Core

| # | Approach Tested | Empirical Observation | Why We Removed / Do Not Use It |
|---|---|---|---|
| **1** | **Inverse Delta Memory (`leaf_exact_m = (K K^T + λI)^{-1} K`)** | Achieved `100.0%` synthetic self-pointing (`q = k_i`), but **hurt natural-language query retrieval (`nDCG@10`)** and **doubled index RAM** (`5.76 GB -> 10.07 GB` at 1M docs). | Real RAG queries contain paraphrase noise that pseudoinverse inversion amplifies. It was never used during semantic `search()`, only for synthetic self-pointing proofs. Removed completely from core to cut RAM in half and eliminate misleading *"Hopfield-Delta"* branding. |
| **2** | **Intra-Leaf Hopfield Relaxation (`leaf_relax` smoothing)** | Added only `~0.1–0.5%p` marginal smoothing while requiring an `N_L × 48 × 48` float matrix per leaf. | Poor complexity/memory-to-gain ratio for production RAG. Removed completely from core. |
| **3** | **`VectorE2E` (Cluster-ID Branch MLPs + `root_router_bias` + `leaf_delta_w` + `AnchoredSoftBinaryTree` + 2-Hop Bridge + Leaf BM25)** | Strong on seen-domain frozen-vector splits (`MultiHop 0.9181`, `HippoCamp 0.7526`), **BUT collapsed (`0.0815` vs `0.1314` Full-Scan)** on unseen enterprise products (`HERB 3A 0% overlap`) and degraded `ExactR@1` (`98.5% -> 46%`). | (a) Cluster-ID-bound weights receive pure negative softmax gradients on unseen/new topics, causing catastrophic forgetting; (b) stacking Soft-Tree + 2-Hop + BM25 created an over-engineered bag of tricks; (c) **`TextE2E-O1`** beats `VectorE2E` cleanly on the same `bge-small` backbone (`0.8565` vs `0.7570` MultiHop, `0.2500` vs `0.0815` HERB 3A) using a single $O(1)$ `388.7K` module with 0% forgetting. |
| **4** | **Flat Fast-Weight / Single-Matrix TTT Memory** | At `FiQA 57,638` (`d=384`, load $N/d = 150.1\times$): collapsed to **`0.00%` Exact R@1** and **`0.0002` nDCG@10**. | Violates linear associative capacity ($N \gg d$); proved hierarchical partitioning is mandatory. |
| **5** | **Zero-Label 1-Hot Hard-Negative InfoNCE (`SD-v1`)** | Regressed badly below Cold baseline on all benchmarks (`HippoCamp -8.8%p`, `SciFact -5.2%p`, `HERB -7.7%p`). | Treating top-24 semantic neighbors of a literal document span as hard negatives tears apart pretrained semantic neighborhoods. Replaced by Focal-Span Keys (`SD-v4a`, `105–107%` of Full-Scan on HERB with 0 queries). |
| **6** | **Global ZCA Corpus Whitening (`SD-v2c`)** | Helped homogeneous `MultiHop-RAG` (`+1.1%p`), but **crashed bimodal `HERB 38k` by `-36%`** and `HippoCamp` by `-3.7%`. | Fails catastrophically on heterogeneous corpora (e.g., 87% short Slack headers + 13% long docs). Not safe as a general default. |
| **7** | **PRISM (3-Tier Hybrid Reranking Stack)** | Improved BEIR metrics via post-hoc multi-view + BM25 + SPLADE stacking. | Post-processing reranker over frozen embeddings, not a unified corpus-specific retrieval model. Dropped early. |
| **8** | **LEDI (Local Confuser Subtraction) / Episodic Doc-Memory / Naive Doc-Level Forest & LOVO-GBDT** | LEDI hurt all 3 BEIR benchmarks; Episodic Doc-Memory caused CV optimism on NFCorpus; Doc-Level Forests failed due to query-doc asymmetry and view-count leakage. | Empirically falsified under strict zero-leakage testing; abandoned immediately. |

---

## Historical Archive Note
Raw benchmark logs for all removed prototypes (`Track 1` 1M scaling & Zero-Label, `Track 2` TextE2E ablations, `Track 3` VectorE2E v3 ablation, `Track 4` SparseHTMem) remain preserved under `docs/results/` for full scientific reproducibility and auditability.
