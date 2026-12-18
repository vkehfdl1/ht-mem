# HT-MEM: Frozen-Key Capacity and Certified Multi-View Screening

HT-MEM adapts queries while keeping document embeddings fixed. Its tree and HNSW paths trade candidate recall for index work. An unchanged old subtree does not guarantee unchanged rankings after insertion.

**[Track 21: theory, reproduction and limitations](docs/TRACK21_FROZEN_CAPACITY_AND_SCREENING.md) · [Manuscript](paper/main.pdf) · [Per-query results](docs/results/track21/)**

**[Track 22: learned blocks, transfer and 1M/10M measurements](docs/TRACK22_BENCHMARKS.md) · [Raw results](docs/results/track22/) · [Historical inventory](docs/TRACK22_HISTORICAL_INVENTORY.md)**

`PolyScreen.search_grouped` bounds the softmax mass of two groups of views. It preserved all 18,174 ordered top tens in the four-domain audit. A fixed budget of 16 using both group means also matched; using one mean missed 8,782 of 9,087 constructed two-intent lists. SciFact adaptation hurt all three external domains. The reconstructed HERB data exposed tied keys with different document IDs, limiting the historical Rust parity claim.

On LIMIT-small, 270 of 1,000 pairs were separable with a flat affine query on fixed 4D BGE projections, versus 999 with eight independent blocks. Designed 4D keys supported all pairs. This is a label-aware capacity audit. Numerical score rank does not establish a sign-rank barrier.

For dense PolyTree scores, `ht_mem.poly_screen.PolyScreen` uses a mean scan and a one-sided bound to preserve exhaustive top-k in real arithmetic. On SciFact and NFCorpus it preserved every ordered top ten over 623 queries and three seeds. Fixed16 matched too. See Track 21 for the counterexample, cost and the training checkpoint fix. Earlier `LEAKAGE=0` flags describe split checks, not pretraining or selection independence. The historical reports below retain their original version-specific measurements.

> **Track 19 Unified `v5.0` Benchmark (`PolyTree-32` + Zero-Retrain `HNSW-Poly32` Companion + Rust Parity)**: See [docs/TRACK19_UNIFIED_V5_BENCHMARK.md](docs/TRACK19_UNIFIED_V5_BENCHMARK.md) for the complete bug-free evaluation across all 10 benchmarks (`HERB 3A` 5-seed `0.2575` Pure / `0.2939` Dual, `HERB T1->T2->T3` 5-seed `0.3189` Pure / `0.3505` Dual, `MultiHop-RAG` `0.8761 / 0.9011`, `Sym-LoRA` 3/4 Pure & 4/4 Dual wins + `0.9010` synergy, `LegalBench` 3-seed `0.7119`, `FiQA` `0.4251`, `CoSQA-Unique` `0.8193`, `NFCorpus` `0.3807`, unmasked `LIMIT d=128` `cross_attn` vs `polytree` rank separation, `200k` non-saturated `HotpotQA` scale crossover, and `265/265` 100% E2E Rust Metal parity).
>
> **Track 17 Fair Audit (`v4.2.1`)**: See [docs/TRACK17_FAIR_AUDIT_AND_FIXES.md](docs/TRACK17_FAIR_AUDIT_AND_FIXES.md) for the complete bug-free, fair killer-baseline re-verification across all 5 benchmark suites (`HERB 3A`, `MultiHop-RAG`, `HERB T1->T2->T3` continual stream, `Sym-LoRA`, Specialist Domains, and 3-seed unmasked `LIMIT-full`) with fixed `CSR @ CSR` inverted-index timing, `bs=1` CPU `idx_1q` + full `e2e_1q` latencies, and all honest wins and losses reported side-by-side.

### What's New in `v4.2`
- **Auto-Tiered Meta FAIR `e-means` Partitioner (`src/ht_mem/partitioners.py`, optional `faiss-cpu>=1.16.0`)**: Automatically dispatches **`BalEmeans-SoftBand`** (`[0.70, 1.35], u=0.005, batch_law="throughput"`) at large tree nodes (`N >= 4,096`) and falls back to `balanced_spherical_kmeans` on tiny leaf nodes (`N < 4,096`) or when `faiss` is unavailable. Lifts downstream `TextE2E-O1` on **4/4 corpora** (`HERB 3A 0.2147 → 0.2804 [+6.57%p]`, `HERB 3B +3.01%p`, `MultiHop +1.61%p`, `LegalBench 200-shot +1.40%p`) and cuts `1M depth=3` build time **`6.75×`** vs. naive all-`e-means` trees (`245.4s → 36.37s`).
- **Symmetric Branch-Local Centering & Corpus Hygiene Gate (`src/ht_mem/packed_index.py`, `partitioners.py`)**: Zero-training (`0.0s`) `cold_branch_center_alpha` symmetric local-residual scoring (`0.5(q·k) + 0.5(q_b'·k_i')`) for Dense & Dual cold search, plus `compute_informative_fraction` (`>= 0.50` Day-0 corpus hygiene guard against empty-body stub corpora).
- **Safe Cross-Platform Runtime Dispatch**: Automatically routes `e-means` across CUDA (`cuda_graphs=False` by default for Blackwell stability), Linux CPU (`NumpyEmeans`), and macOS CPU (`torch_cpu` to avoid dual `libomp.dylib` clashes), with full checkpoint persistence (`save()` / `load()`).
- **Split Architecture — Train in Python (`ht_mem`), Serve & Run Everywhere in Rust Crates (`crates/`)**:
  - **Python Training Plane (`src/ht_mem/`)**: Runs offline Top-K LoRA + `$O(1)` `TextE2E-O1` + Dual Modality Gate training and exports a self-contained portable **`.htmem/` bundle** via `engine.export_bundle(...)` (`manifest.json`, `index.htmm`, `doc_ids.json`, and LoRA-merged `query_encoder/model.safetensors`).
  - **Rust Production Workspace (`ht-mem-core`, `ht-mem`, `ht-mem-candle`, `ht-mem-cli`)**: Zero-Python, zero-C++/FAISS production inference and indexing. `ht-mem` exposes zero-ML-framework `HtMemBundle`, `HtMemRuntime`, and pluggable `DenseQueryEncoder` / `SparseQueryEncoder` traits (for `im-not-llm`/`inl`, HTTP, ONNX, or local encoders); optional `ht-mem-candle` runs merged BERT/BGE `safetensors` natively on CPU / Accelerate / Metal / CUDA; `ht-mem-cli` serves raw text via `ht-mem search-bundle` (`--query`, `--queries-file`, `--jsonl`).
  - **Verified End-to-End Parity & Speedup**: **`100.0%` exact Top-10 ID match (`|Δ nDCG@10| = 0.000000`)** across all 10 index/neural operators (`max_diff <= 9.54e-7`), 4 real corpora (`2,158` queries), AND full raw-text `MultiHop-RAG` `TextE2E-O1` (`265/265` exact Top-10 match, `max_diff = 4.50e-7`, **`4.997 ms/q` Metal interactive = `3.25×` faster than Python MPS / `1.72×` faster than Python CPU**). Vector/index builds run **`2.7×–14.9×` faster** and `1t` search runs **`2.1×–5.4×` faster** (up to **`315k QPS` @ `8t`**).

---

## Architecture Overview (`v4.2` Pure $O(1)$ Core)

```mermaid
flowchart TD
    DOCS["Frozen Document Embeddings (+ Optional KURE-Sparse-nano CSR)"] --> PART["v4.2 Auto-Tiered Partitioner (N >= 4096: BalEmeans-SoftBand [0.70, 1.35] | N < 4096: Balanced Spherical K-Means)"]
    PART --> TREE["Balanced Packed-bmm Tree (L=32, 95-99% Fill, 0-RAM Free-Slot Boundary Fill, Dynamic Branches)"]
    Q["Raw Query Text"] --> ENC["Top-K LoRA Query Encoder (bge-small 33M or EmbeddingGemma-2 Text-Only 271M)"]
    Q --> SP["Frozen KURE-Sparse-nano SPLADE Encoder"]
    ENC --> TOK["Unit-Normalized Query Tokens H + Anchored Dense q0"]
    TOK --> CA["Shared O(1) Prototype-Token Cross-Attention (Zero Cluster-ID Params)"]
    SP --> GATE["Confidence-Aware O(1) Modality Gate alpha(q) (Uses Live Branch Margins)"]
    CA --> ROUTE["Tree Routing + Optional Content-Addressed Branch Sparse Prototype Rescue (0% Forgetting)"]
    GATE --> ROUTE
    TREE --> LEAF["Single-Tree Bounded Leaves: Frozen Dense Keys (+ Optional Sym Centering) + KURE SPLADE Leaf-Local Scalpel"]
    ROUTE --> LEAF
    GATE --> LEAF
    LEAF --> OUT["Top-K Ranked Documents (2-30% Active, 0s Doc Re-Indexing)"]
```

### Core `v4.2` Capabilities
1. **Auto-Tiered `BalEmeans-SoftBand` + Capacity-Balanced Tree + Online New-Branch Creation (`src/ht_mem/partitioners.py`, `packed_index.py`)**:
   - Uses Meta FAIR `EmeansBalanced` Soft-Band (`[0.70, 1.35], u=0.005`) for `N >= 4,096` nodes and margin-adaptive balanced spherical k-means (`max_bias = clip(0.45 * median(margin), 0.004, 0.06)`, `max_leaf_docs=32`) for `N < 4,096` leaf sub-problems + quantile cosine-margin root overlap (`1.20×`) + **0-RAM Free-Slot Leaf Boundary Fill** (`93–99%` fill, **`-39% to -66%` Dense RAM**, so adding full `KURE-Sparse-nano` keys still uses **less total RAM** than `v4.0` Dense-only!).
   - Doubling-buffer preallocation + **Coherence-Gated Dynamic New-Branch Creation** in `add_document` / `add_documents` (cuts unseen-product drift Branch Miss **`14.8×`** with `0%` forgetting).
2. **`EmbeddingGemma-2` Text-Only (`271M`, `0.505 GB bf16`) & BERT/BGE `TextE2E-O1` (`src/ht_mem/lora_encoder.py`, `neural_modules.py`, `engine.py`)**:
   - Auto-loads text-only `google/embeddinggemma-2` (`63.6%` smaller than `744M` multimodal, `0.00e+00` bit-exact), bit-exact sliced-`PLE` prefix caching, safe dtype guard (`bf16` on MPS/Ampere+, `fp32` on CPU/Turing, never `fp16`), and automatic **Frozen Saturation Gate** (`val > 0.95`).
   - Runs full Index + LoRA Train (`1.5 min` on 16GB Apple Silicon / RTX 4060 8GB; `2.5 min` on CPU-only `fp32`) + Serving (`24.8 ms/q` Hybrid MPS encoder + CPU tree) with **`1.2–2.5 MB`** per-corpus $O(1)$ checkpoints.
3. **Decoupled-Geometry Single-Tree Dual-Modal `TextE2E-O1` + SPLADE Leaf Scalpel + Zero-LLM Cold-Start (`src/ht_mem/packed_index.py`, `neural_modules.py`, `engine.py`)**:
   - *"Cluster folders by Dense semantics (`β=0.0`), pinpoint entities/IDs inside leaves with SPLADE!"*
   - Pre-sliced per-leaf C++ SciPy CSR (`6×` faster), **Zero-Param Intra-Leaf Residual / Local-IDF Scalpel** (`6/6` win over raw SPLADE), zero-ID-param Branch Sparse Rescue, optional `0.0s` Symmetric Branch-Local Centering (`cold_branch_center_alpha`), and `~10K–19K`-param Confidence-Aware $O(1)$ Modality Gate trained jointly under one unified loss.

---

## Verified Benchmarks (`LEAKAGE=0`, `seed=42`)

### 1. `v4.2` Auto-Tiered `BalEmeans-SoftBand` Upgrade (`Track 15`, `faiss==1.16.1`)
| Benchmark (`Docs`, Active %) | `v4.1` Balanced K-Means | **`v4.2` Auto-Tiered `BalEmeans-SoftBand`** | Delta / Highlight |
|---|---:|---:|---|
| **HERB 3A (`38.5k`, 0% Unseen, Dual `TextE2E-O1`, `2.3%`)** | `0.2147` (`MRR 0.3633`) | **`0.2804`** (`MRR 0.4414`, `1.70ms`) | **`+6.57%p`** nDCG@10 (`+7.81%p` MRR) |
| **HERB 3B (`38.5k`, 30 Prod, Dual `TextE2E-O1`, `2.3%`)** | `0.3102` (`MRR 0.4910`) | **`0.3403`** (`MRR 0.5141`, `1.71ms`) | **`+3.01%p`** nDCG@10 |
| **MultiHop-RAG (`EG2`, Dual `TextE2E-O1`, `~30%`)** | `0.8599` | **`0.8760`** *(Hybrid-Emeans: `0.8774`)* | **`+1.61%p`** nDCG@10 |
| **LegalBench-RAG (`18.3k`, 200-shot Dual `TextE2E-O1`, `4.6%`)** | `0.4846` | **`0.4986`** *(Emeans-Sph: `0.5025`)* | **`+1.40%p`** *(cures Strict `-2.04%p` skew drop)* |
| **BeIR/FiQA (`57.6k`, 0-Query Dual Cold, `~2.1%`, `0.21ms`)** | `0.3867` | **`0.3994`** *(Hybrid-Emeans: **`0.4049`**)* | Beats 100% Frozen Dense FullScan (`0.4035`) |
| **MS MARCO `1,000,000` (`depth=3`, `d=384`, GPU RTX PRO 6000)** | `40.17s` build (`CPU`), `R@10 0.793` | **`36.37s` build** (`Gini 0.052`, `Fill 96.7%`, `1.84ms`, **`R@10 0.8007`**) | **`6.75×` faster** than naive all-`e-means` tree (`245.4s`), **`4.3×` faster** than Lloyd (`155.3s`) |

*(Flat `1M × 384, k=1024`: `Emeans` runs in **`5.19s` CPU (`8.5×` vs `v4.1-Bal`)** / **`0.253s–0.278s` GPU (`123×–133×` vs CPU Lloyd)** at lower MSE.)*

### 2. Unified Single-Tree `TextE2E-O1` + SPLADE Scalpel (`v4.1` Full-Train Baseline, 100% $O(1)$ Params, `0` Cluster-ID Params)
| Benchmark | Frozen Dense 100% | Frozen Hybrid 100% | Matched LoRA 100% | Dense `TextE2E-O1` | **Dual Single-Tree + Scalpel** | Active % | $O(1)$ Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG (`EG2`+KURE)** | 0.6994 | 0.7209 | 0.8373 | 0.8569 | **`0.8806`** *(AllG `0.8604`, `2.84ms`)* | 31.0% | `722.3K` |
| **MultiHop-RAG (`bge`+KURE)** | 0.6292 | 0.6846 | 0.8052 | 0.8614 | **`0.8736`** *(MRR `0.9507`, `1.50ms`)* | 30.5% | `398.2K` |
| **HippoCamp (`EG2`+KURE)** | 0.7007 | 0.7215 | 0.7179 | 0.7217 | **`0.7314`** *(MRR `0.7627`)* | 19.7% | `722.3K` |
| **HippoCamp (`bge`+KURE)** | 0.5598 | 0.6374 | 0.6185 | 0.6059 | **`0.6783`** *(`1.68ms`)* | 20.0% | `398.2K` |
| **HERB 3A (0%-Overlap Unseen!)** | 0.1314 | 0.1472 | 0.1635 | 0.1882 | **`0.2565`** *(+9.30%p > LoRA; `v4.2`: **`0.2804`**)* | **2.30%** | `398.2K` |
| **HERB 3B (30 Products)** | 0.1541 | 0.1761 | 0.2606 | 0.2918 | **`0.3377`** *(+7.71%p > LoRA; `v4.2`: **`0.3403`**)* | **2.31%** | `398.2K` |

### 3. Widely-Used Specialist Domain Benchmarks (`EG2 271M` + `KURE`, Unsaturated `val <= 0.435`, `Track 11`)
| Specialist Domain (`Docs`, Act%) | Frozen Dense | Frozen Hybrid 100% (CPU) | Matched LoRA 100% | Dual Cold (`0q`) | **Single-Tree Dual `TextE2E-O1` (CPU)** | Few-Shot (`50 / 200q` vs LoRA) |
|---|---:|---:|---:|---:|---:|---|
| **Legal (`LegalBench-RAG`, `18.3k`, `4.6%`)** | 0.4328 | 0.4364 (`22.1ms`) | 0.6162 | **0.4439** | **`0.6375`** (`4.28ms` = **5.2× faster**, +2.13%p > LoRA) | `+2.77%p / +4.42%p` > LoRA |
| **Finance (`BeIR/fiqa`, `57.6k`, `2.2%`)** | 0.3131 | 0.3886 (`113.7ms`) | 0.3519 | 0.3603 | **`0.4014`** (`6.60ms` = **17.2× faster**, +4.95%p > LoRA) | `+2.61%p / +2.95%p` > LoRA |
| **Code (`CoIR/cosqa`, `20.6k`, `4.2%`)** | 0.4330 | 0.4442 (`30.7ms`) | **0.4607** | 0.4391 | **`0.4556`** (`4.30ms` = **7.1× faster**, `98.9%` of LoRA) | `0.4476` / `+0.85%p` > LoRA |
| **Biomedical (`BeIR/nfcorpus`, `3.6k`, `18.8%`)** | 0.3688 | **0.3790** (`5.07ms`) | **0.3790** | 0.3538 | `0.3471` *(honest boundary: tiny 3.6k corpus, 38.2 scattered golds/q)* | — |

### 4. Head-to-Head vs. Symmetric Full-Reindex LoRA (Query + Document LoRA + 100% Re-Embedding, `Track 12`)
| Suite (`bge-small 33M` / `EG2 271M`) | Query-Only LoRA 100% | Sym-LoRA Matched Depth (Re-Emb) | Sym-LoRA Full Ceiling (`All12` / `L4`, Re-Emb) | **`HT-MEM TextE2E-O1` (`0.0s` Re-Emb!)** |
|---|---:|---:|---:|---:|
| **MultiHop-RAG (`bge` / `EG2`)** | `0.8046 / 0.8279` | `0.8395 / 0.8554` | `0.8436 / 0.8602` | **`0.8450 / 0.8689`** *(28–29% act)* |
| **HippoCamp (`bge` / `EG2`)** | `0.6152 / 0.7167` | `0.6321 / 0.7206` | **`0.6584 / 0.7308`** *(Dual: `0.6783 / 0.7314`!)* | `0.6084 / 0.7128` *(17–21% act)* |
| **HERB 3A Unseen (`bge`, 38.5k)** | `0.1572` | `0.2298` (`131.9s`) | `0.2537` (`248.9s`) | **`0.2579`** *(3.3% act, `72.8s`)* |
| **HERB 3B 30-Prod (`bge`, 38.5k)** | `0.2676` | `0.2658` (`133.2s`) | `0.3032` (`218.1s`) | **`0.3710`** *(+6.78%p, `50.1s`)* |
| **Orthogonal Synergy (`MultiHop bge`)** | — | — | `Sym-Top3 Full-Scan: 0.8395` | **`Sym-Top3 Docs + HierTokTree: 0.8784` (`AllG 87.55%`!)** |

### 5. Zero-Query (`0` Real Queries), Zero-LLM Pure-Document Cold-Start & Few-Shot Warm-Start (`Tracks 10 & 13`)
- **0.0s Zero-Training (`P0`)**: Balanced Dense Tree + Symmetric Branch-Local Centering (`cold_branch_center_alpha=0.35`) + `Leaf-Local-IDF / Residual 0.25` beats 100% Frozen Dense Full-Scan on **6/6 splits** (`MultiHop EG2 0.7282 [104.1%]`, `Legal 0.4399 [101.6%]`, `HERB 3B 0.1774 [115.1%]`).
- **Zero-LLM Pure-Document Self-Training (`0.6–19.9s` prep, `25×–880×` faster than `Qwen2.5-1.5B` LLM synth)**:
  - **`CoIR/cosqa`**: `1.3s` Python AST docstring+signature crop + 2-doc concat (`P2`) hits **`0.4604` (`MRR 0.3687`)** at `4.24%` active — matching `9,020` real-query supervised 100% Full-Scan LoRA (`0.4607`) with **0 real queries & 0 LLM calls**.
  - **`MultiHop-RAG (EG2)`**: `0.6s` 2-doc sentence concatenation (`P2 + Res25`) reaches **`0.7384` (`AllGold 0.6189`)**, beating 8-minute `Qwen2.5-1.5B` LLM-Synth (`0.7203`) on Day 0 (`+1.81%p`) AND at `10 / 25 / 50` real-query warm-start (`0.7398 / 0.7583 / 0.7715` vs `Qwen 0.6792 / 0.7527 / 0.7686`).
  - **Corpus Hygiene Guard (`0.0s`)**: `compute_informative_fraction(doc_texts) < 0.50` automatically flags stub-heavy corpora (e.g., `HERB` `12.7%` rich docs) and stays on `0.0s P0` instead of training on unrepresentative rich subsets.

### 6. Historical `LIMIT` scores, 5-seed competitors and MS MARCO scaling
- **LIMIT:** The earlier `d=8` comparison (`0.5550` vs `0.9975` recall@2) used free queries without a held-out split. It does not measure trained generalization or an optimal flat ceiling. Track 21 tests feasibility directly.
- **5-Seed Unseen-Product Rigor (`HERB 3A`, 0% overlap, `p=0.0001` paired bootstrap `n=10,000` — Theorem 2)**: `ReTreever-CA (ICML 2026)` collapses `-98%` (`0.3245 → 0.0073 ± 0.0040`) and `Search-Adaptor (ACL 2024)` collapses `-86%` (`0.4065 → 0.0559 ± 0.0014`), while **`HT-MEM Dual` finishes #1 overall (`0.2360 ± 0.0171`, `MRR 0.3816`, `R@20 0.0810`, `2.3%` active, `3.63ms`)**, beating `Poly-Encoder` (`0.2307`) at `43×` fewer scanned docs.
- **Real `MS MARCO 300k & 1M` Passages vs. C++ `FAISS`**:
  - `300k` (`depth=3`): builds in **`14.34s` (`25.6×` faster than `FAISS HNSWFlat` `367.18s`)** at **`97.1%` fill** (`649 MB`), running in **`2.47ms` (`405 QPS`, `Dev 0.7832`, `DL19 0.6948`)** — `3.0×–14.1×` faster than `FAISS IVFFlat` (`34.8ms`) and `+4.91%p` Dev / `+2.95%p` DL19 above `FAISS IVFPQ`.
  - `1M` (`v4.2` Auto-Tiered `depth=3`): builds in **`36.37s`** (`Gini=0.052`, `96.7%` fill, `2,131 MB`, **`1.84ms`**, `Dev R@10 0.8007`).

---

## Executive Summary Visual Charts (`docs/figures/`)
| Slide | Topic | File |
|---|---|---|
| **Slide 1** | Specialist Domain Benchmarks (`Legal`, `Finance`, `Code`, `HERB`, `MultiHop`) | [slide1_domain_benchmarks.png](docs/figures/slide1_domain_benchmarks.png) |
| **Slide 2** | Head-to-Head vs. Symmetric Full-Reindex LoRA & Orthogonal Synergy | [slide2_vs_symmetric_lora_showdown.png](docs/figures/slide2_vs_symmetric_lora_showdown.png) |
| **Slide 3** | Zero-Query & Few-Shot Learning Curves (`0 → 200` Queries) | [slide3_fewshot_and_zero_query.png](docs/figures/slide3_fewshot_and_zero_query.png) |
| **Slide 4** | Production Efficiency: RAM Budget, Re-Indexing Cost & 0% Drift | [slide4_efficiency_ram_and_drift.png](docs/figures/slide4_efficiency_ram_and_drift.png) |
| **Slide 5** | Official `LIMIT` Sign-Rank Proof, 5-Seed ICML Competitors & `300k` `FAISS` | [slide5_icml_theory_and_competitors.png](docs/figures/slide5_icml_theory_and_competitors.png) |
| **Slide 6** | Zero-LLM Pure-Document Cold-Start (`0.0–19.9s` vs 8-Min LLM Synth) | [slide6_zero_llm_pure_doc.png](docs/figures/slide6_zero_llm_pure_doc.png) |

---

## Documentation & Research Archive
- [docs/FINAL_CONCLUSION_SIGIR.md](docs/FINAL_CONCLUSION_SIGIR.md) — **최종 연구 결론 및 SIGIR 방향 정리 (Track 1–28 종합)**: 인덱스 기반 저비용 검색 적응(재임베딩 0초, 동일 잎 오답 학습 효과, 이중 서빙) 중심 재정립, Track 21–28 감사 결과 및 SIGIR 추가 실험 로드맵
- [docs/DESIGN_DECISIONS_AND_ABANDONED.md](docs/DESIGN_DECISIONS_AND_ABANDONED.md) — Core architectural decisions, platform guards, and 19 approaches tested & explicitly removed/bounded (Tracks 1–28)
- [docs/TRACK21_FROZEN_CAPACITY_AND_SCREENING.md](docs/TRACK21_FROZEN_CAPACITY_AND_SCREENING.md) — Frozen-key feasibility vs. sign-rank audit and `PolyScreen` certified screening
- [docs/TRACK22_BENCHMARKS.md](docs/TRACK22_BENCHMARKS.md) — 10M-scale latency, two-group screening, 4-domain transfer, and Track 17/18/21 reproduction audits
- [docs/TRACK22_HISTORICAL_INVENTORY.md](docs/TRACK22_HISTORICAL_INVENTORY.md) — Historical artifact inventory and seed aggregate verification
- [docs/TRACK5_TREE_GEOMETRY_AND_KMEANS.md](docs/TRACK5_TREE_GEOMETRY_AND_KMEANS.md) — Balanced K-Means (`L=32`), Free-Slot Leaf Fill, Coherence-Gated Dynamic Branch Creation
- [docs/TRACK6_EMBEDDINGGEMMA2_AND_HARDWARE.md](docs/TRACK6_EMBEDDINGGEMMA2_AND_HARDWARE.md) — `EmbeddingGemma-2` Text-Only `271M` & real hardware/RAM/CPU/GPU sizing profile
- [docs/TRACK7_JOINT_SINGLE_TREE_HYBRID.md](docs/TRACK7_JOINT_SINGLE_TREE_HYBRID.md) — Decoupled-Geometry Single-Tree Dense+SPLADE discovery
- [docs/TRACK9_V41_DUAL_MODAL_O1.md](docs/TRACK9_V41_DUAL_MODAL_O1.md) — `v4.1` Core Integration & Dual-Modal $O(1)$ Ablations
- [docs/TRACK10_ZERO_QUERY_SELF_TRAINING.md](docs/TRACK10_ZERO_QUERY_SELF_TRAINING.md) — Zero-Query Synthetic Self-Training & Few-Shot Bridge Curves
- [docs/TRACK11_DOMAIN_BENCHMARKS.md](docs/TRACK11_DOMAIN_BENCHMARKS.md) — Specialist Domain Suite (`LegalBench-RAG`, `FiQA`, `CoSQA`, `NFCorpus`)
- [docs/TRACK12_SYMMETRIC_LORA_SHOWDOWN.md](docs/TRACK12_SYMMETRIC_LORA_SHOWDOWN.md) — Symmetric Full-Reindex LoRA vs. Query-Only LoRA vs. `TextE2E-O1` & Synergy Proof
- [docs/TRACK13_PURE_DOC_COLDSTART.md](docs/TRACK13_PURE_DOC_COLDSTART.md) — Zero-LLM Pure-Document Cold-Start Self-Training (`0.0–19.9s` vs 8-min LLM Synth)
- [docs/TRACK14_LIMIT_COMPETITORS_AND_MSMARCO.md](docs/TRACK14_LIMIT_COMPETITORS_AND_MSMARCO.md) — Official `LIMIT` Theorem 1 Proof, 5-Seed Fair ICML Competitors (`ReTreever-CA`, `Poly-Encoder`, `Search-Adaptor`), & `300k` Real `MS MARCO` vs. `FAISS`
- [docs/TRACK15_EMEANS_BENCHMARK.md](docs/TRACK15_EMEANS_BENCHMARK.md) — Meta FAIR `e-means` (`faiss==1.16.1`, `BalEmeans-SoftBand` & Auto-Tiered `1M` Builder) vs. `HT-MEM v4.1` Balanced Spherical K-Means
- [docs/TRACK16_ICML_STRENGTHENING.md](docs/TRACK16_ICML_STRENGTHENING.md) — Historical Track 16 ICML Strengthening Suite (superseded in latency, continual `Poly-32`, unmasked `LIMIT` rank, and fair killer baselines by Track 17 below)
- [docs/TRACK19_UNIFIED_V5_BENCHMARK.md](docs/TRACK19_UNIFIED_V5_BENCHMARK.md) — **Unified `HT-MEM v5.0` Benchmark (`PolyTree-32` + Zero-Retrain `HNSW-Poly32` Companion + E2E Rust Parity)**: full 10-benchmark bug-free audit demonstrating two-head separation (`cross_attn` unmasked `HardRank=150>128` on `LIMIT d=128` vs. `polytree` real-world/continual gains), two-backend operating crossover (`PolyTree-32` winning `HERB 3A` Dual `0.2939` & `T1->T2->T3` Dual `0.3505` with Sparse Branch Rescue & `0.000000` drift vs. zero-retrain `HNSW-Poly32` curing `FiQA 0.4251`/`NFCorpus 0.3807`/`CoSQA-Unique 0.8193`/`LegalBench 0.7119` and winning `200k` `HotpotQA` over `Poly-32` at `34.6×` speedup), `Sym-LoRA` 3/4 Pure & 4/4 Dual wins + `0.9010` synergy, and `265/265 (100%)` Rust Metal parity
- [docs/TRACK17_FAIR_AUDIT_AND_FIXES.md](docs/TRACK17_FAIR_AUDIT_AND_FIXES.md) — **`v4.2.1` Fair Killer-Baseline Audit & Core Bug Fixes**: fixed `CSR @ CSR` inverted index (true `1.56×–2.17×` hybrid index speedup + CPU 4T E2E latency), strict `0.85` Lemma 3.3 clamp, `own_leaf_neg_scoring=False` regression fix, unlabeled `stage_novel_docs=True` staging buffer (`2,967 -> 1,459` leaves), unmasked `100% leaves` `LIMIT-full` rank proof (`HardRank=150 > 128`, `EffRank=60.9`), unified `v4.2.1` vs. `Sym-LoRA`, `CoIR/CoSQA` tie-break confounder audit, and complete honest wins & losses against `Param-Matched Query-LoRA (389K)`, `Supervised Hybrid`, `Two-Stage Query-LoRA -> Poly-32`, fair `Corpus-Reg Search-Adaptor`, and fair `Symmetric ReTreever-CA`
- [docs/ARCHITECTURE_SPLIT.md](docs/ARCHITECTURE_SPLIT.md) — **Train-in-Python / Serve-Everywhere-in-Rust** split architecture, `.htmem/` portable bundle contract, pluggable encoder traits, and live end-to-end raw-text parity (`100.0%` Top-10 match, `4.997 ms/q` Metal)
- [docs/RUST_PORT_AND_PARITY_REPORT.md](docs/RUST_PORT_AND_PARITY_REPORT.md) — Pure-Rust `v4.2` Crates Architecture, Exact Python↔Rust Operator, Real-Corpus & E2E Raw-Text Parity Verification (`0.000000` `nDCG@10` diff), and Speedup Benchmarks (`2.7×–14.9×` build, `2.1×–5.4×` `1t` query, up to `315k QPS`)
- [docs/HT_MEM_BENCHMARK_REPORT.md](docs/HT_MEM_BENCHMARK_REPORT.md) — Historical Track 1–4 (`v3/v4.0`) research report archive

---

## Installation & Quickstart (`v4.2`)

### Production Inference & Usage: Rust Crates (`ht-mem-core` / `ht-mem` / `ht-mem-candle` / `ht-mem-cli`)

```bash
cargo test --workspace --release
cargo run -p ht-mem --example quickstart --release
cargo build -p ht-mem-cli --release --features accelerate,metal
```

**Option 1 — Zero-Python Raw-Text Serving from an Exported `.htmem/` Bundle (`ht-mem-candle`):**
```rust
use ht_mem_candle::{open_bundle_runtime, CandleDeviceKind};

let rt = open_bundle_runtime("my_corpus.htmem", CandleDeviceKind::Auto)?;
let out = rt.search_text("Which clause governs indemnification caps?", 10)?;
```
Or directly from the CLI / JSONL stdio server:
```bash
ht-mem search-bundle --bundle my_corpus.htmem --query "Which clause governs indemnification caps?" --device auto
echo '{"query": "indemnification caps", "top_k": 10}' | ht-mem search-bundle --bundle my_corpus.htmem --jsonl
```

**Option 2 — Embedded Vector / Dual-Modal Index or Custom Encoder Trait (`ht-mem`, Zero ML Deps):**
```toml
[dependencies]
ht-mem = { git = "https://github.com/vkehfdl1/ht-mem", package = "ht-mem" }
```

```rust
use ht_mem::{HtMemEngine, PartitionerMode, SparseScalpelMode};

let mut engine = HtMemEngine::builder()
    .depth(2)
    .max_leaf_docs(32)
    .partitioner(PartitionerMode::Auto)
    .branch_center_alpha(0.35)
    .sparse_scalpel(SparseScalpelMode::Residual, 0.25)
    .build()
    .fit_index_with_sparse(&doc_embs, n_docs, dim, doc_sparse)?;

let res = engine.search_dual(&query_emb, q_cols, q_vals, Some((8, 28)), 10)?;
let new_id = engine.add_document(&new_doc_emb, Some(&new_doc_sparse))?;

engine.save("htmem_v42.htmm")?;
let restored = HtMemEngine::load("htmem_v42.htmm")?;
```

### Offline Training & Bundle Export: Python (`src/ht_mem/`)

Train `Top-K LoRA` + `$O(1)` `TextE2E-O1` in Python, then export a self-contained `.htmem/` bundle (merges LoRA weights into standard `query_encoder/model.safetensors`) for Rust serving:
```python
engine.export_bundle("my_corpus.htmem", doc_ids=doc_ids, default_beams=(8, 28))
```

```bash
pip install -e .
pip install -e ".[emeans]"
python -m unittest discover -s tests -v
```

```python
from ht_mem import HTMemConfig, HTMemEngine, compute_informative_fraction

cfg = HTMemConfig(
    depth=2,
    n_branches=0,
    max_leaf_docs=32,
    balanced=True,
    partitioner="auto",
    emeans_min_n=4096,
    emeans_nepochs=5.0,
    emeans_lower_factor=0.70,
    emeans_upper_factor=1.35,
    cold_branch_center_alpha=0.35,
    target_root_overlap=1.20,
    free_slot_leaf_fill=True,
    enable_dynamic_branches=True,
    backbone_name="google/embeddinggemma-2",
    sparse_scalpel_mode="residual",
    sparse_local_idf_gamma=0.25,
    use_sparse_branch_rescue=True,
    use_adaptive_modality_gate=True,
)
engine = HTMemEngine(cfg).fit_index(doc_embs, doc_sparse_csr=doc_sparse_csr)

ids, scores, active_pct = engine.search(query_emb, sparse_query=query_sparse_csr, top_k=10)
new_id = engine.add_document(new_doc_emb, doc_sparse=new_doc_sparse_csr)

if compute_informative_fraction(doc_texts) >= 0.50:
    engine.fit_text_e2e(
        train_q_texts,
        train_pos_lists,
        train_q_sparse=train_q_sparse_csr,
        val_q_texts=val_q_texts,
        val_pos_lists=val_pos_lists,
        val_q_sparse=val_q_sparse_csr,
        val_qids=val_qids,
        doc_ids=doc_ids,
        val_qrels=val_qrels,
    )
    ids, scores, active_pct = engine.search(
        "Which clause governs indemnification caps?",
        sparse_query=query_sparse_csr,
        top_k=10,
    )

engine.save("htmem_v42.pt")
restored = HTMemEngine.load("htmem_v42.pt")
```

## Citation

If you use HT-MEM in academic work or production benchmarks, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{kim2026htmem,
  author  = {Dongkyu Kim},
  title   = {HT-MEM: Learning from the Index for Efficient Retrieval Adaptation without Document Re-embedding},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/vkehfdl1/ht-mem}
}
```

## License

Copyright (C) 2026 Dongkyu Kim.

HT-MEM is dual-licensed:
- **Open Source:** [GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE).
- **Commercial License:** Available separately from copyright holder Dongkyu Kim for proprietary products and commercial services without AGPL-3.0 obligations. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
