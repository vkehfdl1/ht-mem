# HT-MEM: Hierarchical Tree-Structured Hopfield-Delta Fast-Weight Memory

A corpus-specific neural retrieval engine unifying **Packed-`bmm` Recursive $L$-Depth Tree Indexing**, **Zero-Interference Fast-Weight Leaf Memories ($n_\ell \ll d$)**, **Multi-Facet / Intra-Leaf Hard-Negative Vector E2E Learning**, and **Content-Addressed $O(1)$ Text-to-Tree Cross-Attention with Top-$K$ LoRA**.

All reported benchmarks enforce strict **Zero Data Leakage** (`train ∩ test == ∅` on both query IDs and normalized query texts; all checkpoints and fusion weights calibrated strictly on internal `val`).

---

## Architecture Overview

```mermaid
flowchart TD
    Q["Query (Embedding or Raw Text)"] --> M{"Engine Mode"}
    M -->|"Cold / Zero-Label (L=2..4)"| P["Packed-bmm L-Depth Tree Index"]
    M -->|"Vector E2E"| V["Multi-Facet Root Expert (M=3) + Branch Expert Bank"]
    M -->|"Text E2E (O(1) Params)"| T["Top-K LoRA Encoder + Hierarchical Token-to-Tree Cross-Attention"]
    V --> R["Entropy-Adaptive Leaf Beam + Sparse CSR Soft-Tree Rescue"]
    T --> R2["100% Content-Addressed Branch/Leaf Routing (0% Forgetting)"]
    P --> L["Bounded Leaves (n_l << d): Cosine + Hopfield Relax + Two-Stage Delta Memory M_l"]
    R --> L
    R2 --> L
    L --> H2["Optional Val-Gated Doc-Space 2-Hop Bridge & Leaf BM25"]
    H2 --> OUT["Top-K Ranked Documents"]
```

### Key Innovations
1. **Packed-`bmm` Recursive $L$-Depth Substrate (`src/ht_mem/packed_index.py`)**: Flat contiguous leaf tensors (`leaf_keys`, `leaf_doc_ids`, `leaf_slot_mask`, `leaf_relax`, `leaf_exact_m`) with zero Python loops during cold traversal (`0.35ms` CPU 1q at 57.6k docs, `1.21ms` at 1M docs [$6.1\times$ faster than Exact Full-Scan], reading only `0.17%` of memory), plus 1-pass online `add_document` with local bounded leaf splits.
2. **Two-Stage Hopfield-Energy-Gated Exact Pointing**: Resolves collinear-leaf pseudoinverse norm blowup (`9.0% -> 98.5% ID / 100.0% unique & vec` on HERB 38k; **`100.0%` Exact R@1 at 1,000,000 docs**, load factor $N/d = 2,604\times$).
3. **Multi-Facet Vector E2E (`fit_vector_e2e`)**: Combines `M=3` residual query facets, hybrid Per-Positive InfoNCE + Facet-0 Precision Anchor (eliminating `logsumexp(pos)` multi-hop gradient shadowing), order-invariant `count^1.5` routing, zero-cost intra-leaf hard negatives, corpus-anchored sparse CSR Soft-Tree candidate rescue, and a Val-gated doc-space 2-Hop bridge.
4. **Content-Addressed $O(1)$ Text-to-Tree E2E (`fit_text_e2e`)**: Couples Top-3 LoRA (`bge-small`) with hierarchical Prototype-Token Cross-Attention using **zero cluster-ID parameters (`388.7K` constant params independent of $N$)**, eliminating catastrophic forgetting (`ExactR@1: pre == post`) and generalizing to completely unseen enterprise domains (`HERB 3A 0%-overlap products`).

---

## Live Verified `HT-MEM v4` (`HTMemEngine`) Benchmarks

Executed via `benchmarks/run_v4_benchmark.py` on Apple M4 Max (`LEAKAGE=0` verified on every split):

### 1. Vector E2E Mode (`HTMemEngine.fit_vector_e2e`) vs. Full-Scan & ReTreever (2025)
| Benchmark | Exact Full-Scan (100%) | ReTreever-2025 Best | **HT-MEM v4 (`VectorE2E`)** | MRR@10 | R@10 | AllGold@10 / R@20 | Active % | Latency | Exact R@1 (ID/Vec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG** (`609d, EG3`) | 0.6995 | 0.7826 *(AllG 79.6%)* | **0.9181** *(+21.9%p)* | **0.9613** | **0.9648** | **0.9208** *(AllG)* | 30.1% | **1.72ms** | **100.0% / 100.0%** |
| **HippoCamp** (`1,532d, EG3`) | 0.6908 | 0.7199 *(Sym 0.538)* | **0.7526** *(+6.2%p)* | **0.7744** | **0.8010** | **0.7241** *(AllG)* | **18.7%** | **1.97ms** | **100.0% / 100.0%** |
| **BEIR SciFact** (`5,183d, EG3`) | 0.7921 | 0.7948 *(Sym 0.622)* | **0.8414** *(+4.9%p)* | **0.8257** | 0.9042 | 0.8967 *(AllG)* | **11.3%** | **3.02ms** | **100.0% / 100.0%** |
| **HERB 38k Intra** (`38.5k, bge`) | 0.1477 | 0.2759 *(R@20 0.089)* | **0.3598** *(243.6%)* | 0.5766 | 0.0834 | **0.1369** *(R@20, 4.07x)* | **1.7%** | **6.87ms** | **98.5% / 100.0%** |

### 2. Text E2E Content-Addressed $O(1)$ Mode (`HTMemEngine.fit_text_e2e`, `bge-small 33M`, `388.7K` constant params)
| Benchmark (`bge-small 33M`) | Frozen Full-Scan (100%) | Matched LoRA Full-Scan (100%) | **HT-MEM v4 (`TextE2E-O1`)** | MRR@10 | R@10 | AllGold@10 / R@20 | Active % | Latency | Exact R@1 (ID/Vec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG** (`609d`) | 0.6292 | 0.8046 | **0.8565** *(+22.7%p)* | **0.9243** | **0.9085** | **0.8000** *(AllG)* | 25.0% | **3.40ms** | **100.0% / 100.0%** |
| **HippoCamp** (`1,532d`) | 0.5598 | 0.6152 | **0.5986** *(+3.9%p)* | 0.6154 | 0.7021 | 0.6264 *(AllG)* | 15.8% | **4.58ms** | **100.0% / 100.0%** |
| **HERB 3A CrossProd (0% ov)** | 0.1314 | 0.1572 | **0.2063** *(+4.9%p vs LoRA Full!)* | 0.3127 | 0.0453 | 0.0707 *(R@20)* | **1.9%** | **3.40ms** | **98.5% / 100.0%** |
| **HERB 3B IntraCorp (30p)** | 0.1477 | 0.2676 | **0.2635** *(178.4%)* | 0.4219 | 0.0501 | 0.0893 *(R@20)* | **1.9%** | **4.03ms** | **98.5% / 100.0%** |

### 3. Sparse-Native SPLADE HT-MEM (`KURE-Sparse-nano`) & Hybrid (`Dense + SPLADE`) HT-MEM
| Benchmark | `KURE-Sparse-nano` Full-Scan | **`SparseHTMem` (`KURE`)** | Dense `HT-MEM v4` | **Hybrid `HT-MEM` (Dense + SPLADE)** |
|---|---:|---:|---:|---:|
| **HERB 38.5k** (`seed=42`, bge) | 0.1784 | **0.4542** *(+27.6%p, 1H `0.4407` [2.1%])* | 0.3591 | **0.4855** *(MRR `0.7108`, R@20 `0.2059` [6.5×])* |
| **HERB 38.5k** (`seed=77` check) | 0.1905 | **0.4572** *(beats Dense v3 `0.4085`!)* | 0.3762 | **0.4815** *(R@20 `0.1981`)* |
| **MultiHop-RAG** (`609d`, EG3) | 0.6577 | **0.8786** *(+22.1%p, AllG `86.4%`)* | 0.9181 | **0.9204** (`KURE`) / **0.9205** (`splade-v3`) |
| **BEIR SciFact** (`5,183d`, EG3) | 0.6959 | **0.7985** *(1H, beats 300M Dense Full!)* | 0.8414 | **0.8483** (`KURE`, MRR `0.8340`) |
| **HippoCamp** (`1,532d`, EG3) | 0.5962 | **0.6322** *(splade-v3: `0.6635`)* | 0.7526 | **0.7606** (`KURE`) / **0.7707** (`splade-v3`) |

Full visual report with all 5 publication figures & raw JSON logs: [docs/HT_MEM_BENCHMARK_REPORT.md](docs/HT_MEM_BENCHMARK_REPORT.md) and [docs/results/](docs/results/).

### 4. Packed $L$-Depth Scaling (`depth=3`, Zero Labeled Queries)
| Corpus | Load $N/d$ | Build | Active % | CPU 1q Latency | Exact Pointing R@1 (ID / Vec) |
|---|---:|---:|---:|---:|---:|
| **FiQA 57,638** (`bge-small`, live v4) | 150.1× | 6.6s | 2.2% | **0.35ms** | **100.0% / 100.0%** |
| **1,000,000 Manifold** (Track 1 scale study) | 2,604.2× | 61.8s | **0.17%** | **1.21ms** *(Full: 7.41ms)* | **100.0% / 100.0%** |

---

## Installation & Quickstart

```bash
pip install -e .
python -m unittest discover -s tests -v
```

### Usage Examples

```python
import numpy as np
from ht_mem import HTMemConfig, HTMemEngine

cfg = HTMemConfig(depth=2, n_branches=24, max_leaf_docs=48)
engine = HTMemEngine(cfg).fit_index(doc_embs, doc_texts=doc_texts)

# 1) Cold / Packed sub-millisecond search (lightweight default: exact delta & relax OFF)
ids, scores, active_pct = engine.search(query_emb, top_k=10)

# Optional: opt into exact delta pointing (compute_exact=True) or leaf smoothing (use_hopfield_relax=True)
# engine = HTMemEngine(HTMemConfig(compute_exact=True, use_hopfield_relax=True)).fit_index(doc_embs)
# id_r1, vec_r1 = engine.exact_pointing_r1(np.arange(min(200, len(doc_embs))))

# 2) Online 1-pass dynamic document write (zero forgetting, local leaf split)
new_id = engine.add_document(new_doc_emb, doc_text="New enterprise artifact")

# 3) Zero-Label Corpus Self-Distillation (0 labeled queries)
engine.fit_zero_label(pseudo_q_embs, span_mean_embs=span_mean_embs, focal_beta=0.25)

# 4) Vector E2E (Multi-Facet + Intra-Leaf Hard Negs + Sparse Soft-Tree + Val-Gated 2-Hop)
engine.fit_vector_e2e(
    train_q_embs, train_pos_lists,
    val_q_embs=val_q_embs, val_pos_lists=val_pos_lists,
    val_q_texts=val_q_texts, val_qids=val_qids, doc_ids=doc_ids, val_qrels=val_qrels,
)

# 5) Content-Addressed O(1) Text-to-Tree E2E (Top-3 LoRA + Token-to-Tree Cross-Attention)
engine.fit_text_e2e(
    train_q_texts, train_pos_lists,
    val_q_texts=val_q_texts, val_pos_lists=val_pos_lists,
    val_qids=val_qids, doc_ids=doc_ids, val_qrels=val_qrels,
)
ids, scores, active_pct = engine.search("Which report compares Q3 margins?", top_k=10)

# Persistence
engine.save("htmem_checkpoint.pt")
restored = HTMemEngine.load("htmem_checkpoint.pt")
```

---

## Honest Limitations & Engineering Trade-offs
1. **Zero-Label Frozen-Vector Ceiling**: Operating with 0 user queries on frozen single-vector embeddings yields `~99–107%` of Exact Full-Scan (proving fast sparse indexing without degradation rather than a large accuracy leap). Large accuracy leaps (`+15%p` to `+25%p`) require supervised corpus adaptation (`fit_vector_e2e` or `fit_text_e2e`).
2. **Active % vs. Recall Knob on `TextE2E-O1` HERB**: Strict `max_leaf_docs=48` bounds leaves tightly (`1.9%` active at `beam_leaves=28`, `3.4–4.0ms`), yielding lower HERB `TextE2E` nDCG (`0.206 / 0.264`) than wider `max_leaf_docs=96` (`3.2%` active, `0.247 / 0.374`) with `n_intra_leaf_negs_text=0`. Increasing `beam_leaves` or disabling intra-leaf negatives on noisy 70-gold corpora recovers higher recall smoothly.
3. **1M Index Padding Overhead**: Unbalanced recursive k-means leaves ~39% average slot fill at `1M` scale; capacity-balanced k-means (`~80%` fill) is a straightforward next optimization to cut memory ~2.5×.

## License
MIT
