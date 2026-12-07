# HT-MEM: Content-Addressed Hierarchical Tree-Structured Retrieval Memory

> **Problem Statement**: Every user and organization has a distinct corpus where generalized single-vector embeddings hit a hard representational ceiling. HT-MEM is a clean, fast, corpus-specific retrieval architecture that lifts retrieval quality dramatically using **few or zero queries**, **without re-indexing frozen document embeddings**, and **without catastrophic forgetting** when new documents or topics arrive.

All reported benchmarks enforce strict **Zero Data Leakage** (`train ∩ test == ∅` on both query IDs and normalized query texts; all checkpoints and fusion weights are calibrated strictly on internal `val`).

---

## Architecture Overview

```mermaid
flowchart TD
    Q["Query (Raw Text or Frozen Vector)"] --> M{"Engine Mode"}
    M -->|"Cold / Zero-Label (L=2..4)"| P["Packed-bmm L-Depth Tree Index"]
    M -->|"TextE2E-O1 (Core, 388.7K O(1) Params)"| T["Top-K LoRA Query Encoder + Shared Prototype-Token Cross-Attention"]
    M -->|"Sparse-Native (KURE-Sparse-nano)"| S["SparseHTMem Active-Vocab Branch Routing & Term Re-Weighting"]
    T --> R["100% Content-Addressed Branch -> Leaf Routing (0% Forgetting)"]
    R --> L["Leaf-Conditioned Query Scoring Over Frozen Document Embeddings"]
    P --> C["Bounded Contiguous Leaves (Cosine Dot-Product Only)"]
    L --> OUT["Top-K Ranked Documents"]
    C --> OUT
    S --> OUT
```

### Core Components
1. **Packed-`bmm` Recursive $L$-Depth Sparse Tree (`src/ht_mem/packed_index.py`)**: Contiguous leaf tensors (`leaf_keys`, `leaf_doc_ids`, `leaf_slot_mask`) with zero Python loops during cold traversal (`0.35ms` CPU 1q at 57.6k docs, `1.21ms` at 1M docs [$6.1\times$ faster than Exact Full-Scan] reading only `0.17%` of memory), plus 1-pass online `add_document` with local leaf splits.
2. **Content-Addressed $O(1)$ Text-to-Tree (`TextE2E-O1`, `src/ht_mem/engine.py`, `neural_modules.py`, `lora_encoder.py`)**: Couples Top-3 LoRA on the query encoder (anchored to the frozen document embedding space via cosine anchor loss) with ONE shared **Prototype-Token Cross-Attention** operator (`388.7K` constant parameters, independent of corpus size $N$ and tree size). Because zero parameters are tied to cluster IDs, adapting to a user's corpus yields **0% catastrophic forgetting** and generalizes cleanly to unseen domains (`HERB 3A 0%-overlap products`).
3. **Sparse-Native SPLADE HT-MEM (`src/ht_mem/sparse_ht_mem.py`) & Hybrid Fusion (`src/ht_mem/hybrid.py`)**: Operates directly on `KURE-Sparse-nano` shifted-SPLADE lexical-semantic sparse vectors for high-precision enterprise artifact retrieval (`HERB 38.5k: 0.4542` standalone, `0.4855` / `6.5× R@20` hybrid).

### What We Tested & Explicitly Removed
`VectorE2E` (cluster-ID branch MLPs, Soft-Tree, 2-Hop bridge, BM25), Inverse Delta Memory (`leaf_exact_m`), Hopfield Relax (`leaf_relax`), Flat Fast-Weight Memory, Global ZCA Whitening, and `SD-v1` hard-negative zero-label InfoNCE were empirically evaluated and **explicitly removed from the core engine**. Full evidence and reasoning are recorded in:
- **[docs/DESIGN_DECISIONS_AND_ABANDONED.md](docs/DESIGN_DECISIONS_AND_ABANDONED.md)** (Experimental Decision Log)
- **[docs/ICML_NOVELTY_SURVEY_192_PAPERS.md](docs/ICML_NOVELTY_SURVEY_192_PAPERS.md)** (192-Paper Literature & Novelty Audit)

---

## Verified Benchmarks (`LEAKAGE=0`)

### 1. Core `TextE2E-O1` (`bge-small 33M`, `388.7K` constant $O(1)$ params, 0% forgetting)
| Benchmark (`bge-small 33M`) | Frozen Full-Scan (100%) | Matched LoRA Full-Scan (100%) | **HT-MEM `TextE2E-O1` (Track 2 / Unified)** | Gain vs. 100% LoRA Full | Active % | Latency |
|---|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG** (`609d`) | 0.6292 | 0.8046 | **0.8565** *(AllG `80.0%`)* | **+5.19%p** | 25.0% | **3.40ms** |
| **HippoCamp** (`1,532d`) | 0.5598 | 0.6152 | **0.6240** *(Unified: `0.5986`)* | **+0.88%p** | 15.8% | **4.58ms** |
| **HERB 3A CrossProd (0% ov)** | 0.1314 | 0.1572 | **0.2500** *(Unified `L=48`: `0.2063`)* | **+9.28%p** | **3.1%** | **3.40ms** |
| **HERB 3B IntraCorp (30p)** | 0.1477 | 0.2676 | **0.3825** *(Unified `L=48`: `0.2635`)* | **+11.49%p** | **3.2%** | **4.03ms** |
| **4-Suite Macro Mean** | 0.3686 | 0.4611 | **0.5229** | **+6.18%p** | — | — |

### 2. Sparse-Native SPLADE (`KURE-Sparse-nano`) & Hybrid (`Dense + SPLADE`)
| Benchmark | `KURE-Sparse-nano` Full-Scan | **`SparseHTMem` (`KURE`)** | Hybrid `HT-MEM` (`Dense + KURE`) |
|---|---:|---:|---:|
| **HERB 38.5k** (`seed=42`) | 0.1784 | **0.4542** *(1H `0.4407` [2.1% act, `4.55ms`])* | **0.4855** *(MRR `0.7108`, R@20 `0.2059` [6.5×])* |
| **HERB 38.5k** (`seed=77`) | 0.1905 | **0.4572** | **0.4815** *(R@20 `0.1981`)* |
| **MultiHop-RAG** (`609d`) | 0.6577 | **0.8786** *(AllG `86.4%`)* | **0.9204** |
| **BEIR SciFact** (`5,183d`) | 0.6959 | **0.7985** *(1H)* | **0.8483** *(MRR `0.8340`)* |
| **HippoCamp** (`1,532d`) | 0.5962 | **0.6322** *(splade-v3: `0.6635`)* | **0.7606** *(splade-v3: `0.7707`)* |

### 3. Cold Packed $L$-Depth Scaling & Zero-Label (`0` Queries)
| Corpus | Load $N/d$ | Build Time | Active % | CPU 1q Latency | Zero-Label Focal-Span Ratio vs. Full-Scan |
|---|---:|---:|---:|---:|---:|
| **FiQA 57,638** (`bge-small`, `L=3`) | 150.1× | 6.6s | 2.2% | **0.35ms** | — |
| **1,000,000 Manifold** (`L=3`, Track 1) | 2,604.2× | 61.8s | **0.17%** | **1.21ms** *(Full: 7.41ms)* | — |
| **HERB 38.5k / MultiHop / HippoCamp / SciFact** | — | — | 2–25% | 0.35–1.5ms | **105.3–106.8% / 101.1% / 100.1% / 99.1%** |

Full historical benchmark report & raw JSON logs: [docs/HT_MEM_BENCHMARK_REPORT.md](docs/HT_MEM_BENCHMARK_REPORT.md) and [docs/results/](docs/results/).

---

## Installation & Quickstart

```bash
pip install -e .
python -m unittest discover -s tests -v
```

```python
from ht_mem import HTMemConfig, HTMemEngine

cfg = HTMemConfig(depth=2, n_branches=24, max_leaf_docs=96)
engine = HTMemEngine(cfg).fit_index(doc_embs)

ids, scores, active_pct = engine.search(query_emb, top_k=10)

new_id = engine.add_document(new_doc_emb)

engine.fit_zero_label(span_mean_embs, focal_beta=0.25)

engine.fit_text_e2e(
    train_q_texts,
    train_pos_lists,
    val_q_texts=val_q_texts,
    val_pos_lists=val_pos_lists,
    val_qids=val_qids,
    doc_ids=doc_ids,
    val_qrels=val_qrels,
)
ids, scores, active_pct = engine.search("Which report compares Q3 margins?", top_k=10)

engine.save("htmem_checkpoint.pt")
restored = HTMemEngine.load("htmem_checkpoint.pt")
```

---

## Honest Limitations & Active Research
1. **Zero-Query Accuracy Ceiling**: On frozen single vectors with 0 queries, Zero-Label Focal-Span achieves `~99–107%` of Exact Full-Scan (fast sparse retrieval without accuracy loss), not a `+15%p` leap. Breaking past the generalized-embedding ceiling with 0 user queries requires self-generated synthetic corpus queries feeding into `TextE2E-O1`.
2. **Tree Geometry & K-Means Imbalance**: Unbalanced recursive K-Means creates size skew, boundary splits, and static branch counts. Capacity-balanced partitioning, margin overlap, and dynamic new-branch creation are under active empirical evaluation (Track 5).
3. **Stronger Backbones & Hardware Sizing**: Evaluating `google/embeddinggemma-2` (300M) `TextE2E-O1` accuracy and local LoRA memory/speed footprints across consumer Macs, GPUs, and CPUs (Track 6).
4. **Joint Single-Tree Dense + SPLADE**: Investigating whether a unified hybrid tree matches dual-tree late fusion at half the active set and latency (Track 7).

## License
MIT
