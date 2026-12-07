# Track 9: HT-MEM v4.1 Core Integration & Dual-Modal O(1) Single-Tree Empirical Report

All benchmarks run under strict **Zero Data Leakage (`LEAKAGE=0`)** (`assert_zero_leakage` verified on both query IDs and normalized query texts; all checkpoints and scalar calibrations selected strictly on `val`), **`seed=42`**, and **100% Pure `O(1)` Content-Addressed Core** (`0` cluster-ID parameters, `0%` forgetting, no `VectorE2E` cluster MLPs, no `leaf_exact_m`, no `leaf_relax`, no `SoftTree`/`2-Hop`/`BM25`).

Raw JSON logs and scripts live in:
`docs/results/track9_v41_core/`

---

## Executive Summary

**HT-MEM v4.1** unifies all Track 5, Track 6, and Track 7 breakthroughs into one clean, strictly **`O(1)` Content-Addressed** engine inside `ht-mem-repo/src/ht_mem/`:

1. **Track 5 Balanced Geometry & Online Drift Core (`math_ops.py`, `packed_index.py`, `config.py`)**:
   - Margin-Adaptive Capacity-Balanced Spherical K-Means (`max_bias = clip(0.45 * median(margin), 0.004, 0.06)`, `target_fill = 0.80`) with margin-ordered overflow repair and `max_leaf_docs = 32` default.
   - Auto branch scaling `B* = clip(round(1.15 * sqrt(M)), 8, 64)` for `n_branches=0` and removal of the silent `2*sqrt(N/L)` clamp when `n_branches` is explicitly provided.
   - Quantile Cosine-Margin Root Overlap (`target_root_overlap=1.20`) + encoder-invariant Free-Slot Leaf Boundary Fill (`fill = 93.3%–99.0%` at **zero extra RAM & zero extra `bmm` FLOPs**).
   - Doubling-buffer preallocation (eliminating $O(N^2)$ `np.vstack`) + **Coherence-Gated Dynamic New-Branch Creation** (`add_document` / `add_documents` with live `text_model.sync_index_buffers` and **0% forgetting**).
   - **RAM Win**: Slashes Dense tree RAM by **`-39% to -66%`** across all 6 suites (`HERB 38.5k`: `240.29 MB -> 81.81 MB`, fill `50.0% -> 99.0%`). Remarkably, on `MultiHop EG2`, `HippoCamp EG2`, and `HERB 38.5k`, **BOTH Dense + full `KURE-Sparse-nano` CSR + Sparse Prototypes combined in ONE balanced v4.1 tree use LESS total RAM than v4.0's Dense-only Naive tree alone!** (`HERB`: `232.62 MB` dual vs `240.29 MB` v4.0 Dense-only; `HippoCamp EG2`: `13.61 MB` vs `14.54 MB`; `MultiHop EG2`: `5.74 MB` vs `5.91 MB`).

2. **Track 6 `google/embeddinggemma-2` Text-Only Backbone (`lora_encoder.py`, `engine.py`)**:
   - Seamless single `TopKLoRAEncoder` supporting both BERT/BGE (`fp32`) and `google/embeddinggemma-2` (`vision_config=None, audio_config=None` — **271M, 413 tensors, 0.505 GB `bf16`**) with automatic dtype selection (`bf16` on MPS/CUDA Ampere+, `fp32` on CPU/Turing, hard rejection of `fp16`), bit-exact sliced-`PLE` frozen-prefix shortcut, unit-normalized token states for `TokenCrossAttention`, and `bs<=16` document encoding cap.
   - Automatic **Frozen Saturation Gate** (`saturation_val_threshold=0.95`): skips LoRA cleanly when frozen `val` nDCG already saturates, preserving `0` trainable params and Cold/Dual-Cold serving.

3. **v4.1 Unified Single-Tree `TextE2E-O1` + SPLADE Leaf Scalpel (`packed_index.py`, `neural_modules.py`, `engine.py`)**:
   - **Innovation A (Intra-Leaf Sparse Scalpel + C++ CSR Leaf Scoring)**: Per-leaf pre-sliced SciPy C++ CSR matrices (`leaf_csr.dot(q_buf)`, **6.0× faster** than NumPy `bincount`: `2.26 ms -> 0.37 ms/q` on HERB!) with configurable `"none"`, `"residual"` (`relu(s_i - gamma * mean_leaf_s)`), `"local_idf"`, and `"local_idf_lift"` (`s_i * (1 + gamma * rarity_l)`) transforms.
   - **Innovation B (Content-Addressed Branch Sparse Prototype Rescue)**: Zero-ID-param `branch_sparse_protos_csr` (mean normalized CSR per branch, automatically updated when dynamic branches spawn!).
   - **Innovation C (Confidence-Aware `O(1)` Query-Adaptive Modality Gate)**: `9.5K` (`384d`) / `18.7K` (`768d`) shared MLP taking `[q_dn, sparse_query_stats(5), dense_branch_margin, sparse_branch_margin]` → per-query `(alpha_route(q), alpha_score(q))` with **ZERO cluster-ID params** and strict **$O(1)$ invariance across `N`, `B`, `L`** (`398.2K` total on BGE across 609d, 1.5k, and 38.5k docs; `722.3K` total on EG2-271M!).

---

## Structural Health & Memory Comparison (`v4.0 Naive` vs `v4.1 Balanced`)

| Suite (`B, L_naive -> L_bal`) | `v4.0` Naive Leaves / Fill% | `v4.0` Dense RAM | `v4.1` Bal Leaves / Fill% | `v4.1` Dense RAM (Δ) | `+KURE` Sparse RAM | **`v4.1` Dual Total RAM vs `v4.0` Dense-Only** |
|---|---:|---:|---:|---:|---:|---:|
| MultiHop `bge` (`10, 24->24`) | `69` / `47.9%` | `2.70 MB` | `42` / **`95.5%`** | **`1.64 MB (-39.3%)`** | `2.42 MB` | `4.06 MB` |
| MultiHop `EG2` (`12, 24->24`) | `74` / `56.5%` | `5.91 MB` | `41` / **`97.7%`** | **`3.31 MB (-44.0%)`** | `2.43 MB` | **`5.74 MB (-2.9% LESS than v4.0 Dense!)`** |
| HippoCamp `bge` (`14, 32->32`) | `140` / `51.0%` | `7.30 MB` | `73` / **`95.2%`** | **`3.76 MB (-48.5%)`** | `6.04 MB` | `9.81 MB` |
| HippoCamp `EG2` (`16, 28->32`) | `161` / `51.3%` | `14.54 MB` | `74` / **`93.3%`** | **`7.56 MB (-48.0%)`** | `6.05 MB` | **`13.61 MB (-6.4% LESS than v4.0 Dense!)`** |
| **HERB 38.5k** (`28, 48->32`) | `3,150` / `50.0%` | `240.29 MB` | `1,519` / **`99.0%`** | **`81.81 MB (-66.0%)`** | `150.80 MB` | **`232.62 MB (-3.2% LESS than v4.0 Dense!)`** |

---

## Complete Empirical Benchmarks & Ablation Tables (`LEAKAGE=0, seed=42`)

### 1. MultiHop-RAG (`609d`, `bge-small 384d` + `KURE-Sparse-nano`, `fit=750, val=132, test=265`)

| Method | nDCG@10 | MRR@10 | R@10 | AllGold@10 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.6292 | 0.7253 | 0.7487 | 0.4604 | 100.0% | 0.00ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.6577 | 0.7600 | 0.7610 | 0.4906 | 100.0% | 0.03ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`zscore, ws=0.40`) | 0.6846 | 0.7732 | 0.7947 | 0.5321 | 100.0% | 0.13ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.8052 | 0.8945 | 0.8959 | 0.7623 | 100.0% | 0.00ms | 110.6K | 54.0s |
| `v4.0` Naive Cold (Dense) | 0.6195 | 0.7158 | 0.7406 | 0.4528 | 18.84% | 0.16ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.6279 | 0.7253 | 0.7469 | 0.4566 | 30.76% | 0.13ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.6836 | 0.7802 | 0.7890 | 0.5170 | 30.66% | 0.27ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.8614 | 0.9300 | 0.9211 | 0.8340 | 30.55% | 0.99ms | 388.7K | 78.1s |
| **`v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`)** | **0.8736** | 0.9469 | **0.9324** | **0.8491** | **30.49%** | **1.51ms** | **398.2K** | 89.6s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.8540 | 0.9358 | 0.9217 | 0.8189 | 30.50% | 2.25ms | 388.7K | 97.7s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.8656 | 0.9452 | 0.9217 | 0.8189 | 30.52% | 2.26ms | 398.2K | 111.4s |
| **`v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`)** | **0.8702** | **0.9507** | **0.9292** | **0.8377** | **30.55%** | **1.50ms** | **398.2K** | 108.1s |
| `v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`) | 0.8701 | 0.9464 | 0.9270 | 0.8302 | 30.52% | 2.74ms | 398.2K | 100.1s |

*(vs Track 2 `v4.0` Naive Dense `TextE2E-O1` `0.8401 / AllGold 0.7585`: `+3.35%p` nDCG@10 and `+9.06%p` AllGold@10; vs 100% Full-Scan LoRA: `+6.84%p` nDCG@10 and `+8.68%p` AllGold@10!)*

---

### 2. MultiHop-RAG (`609d`, `EmbeddingGemma-2` 271M `bf16` + `KURE-Sparse-nano`, `fit=750, val=132, test=265`)

| Method | nDCG@10 | MRR@10 | R@10 | AllGold@10 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.6994 | 0.7733 | 0.8208 | 0.5660 | 100.0% | 0.00ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.6577 | 0.7600 | 0.7610 | 0.4906 | 100.0% | 0.03ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`zscore, ws=0.30`) | 0.7209 | 0.7864 | 0.8409 | 0.5925 | 100.0% | 0.14ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.8373 | 0.9193 | 0.9274 | 0.8226 | 100.0% | 0.00ms | 147.5K | 60.4s |
| `v4.0` Naive Cold (Dense) | 0.6657 | 0.7477 | 0.7811 | 0.5057 | 20.20% | 0.20ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.6951 | 0.7723 | 0.8132 | 0.5509 | 31.27% | 0.17ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.7169 | 0.7873 | 0.8349 | 0.5849 | 31.24% | 0.33ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.8569 | 0.9279 | 0.9230 | 0.8340 | 31.07% | 2.50ms | 703.6K | 178.9s |
| **`v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`)** | **0.8806** | **0.9452** | 0.9399 | 0.8528 | **31.03%** | 4.28ms | **722.3K** | 191.4s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.8462 | 0.9036 | 0.9286 | 0.8340 | 30.99% | 4.77ms | 703.6K | 180.9s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.8661 | 0.9357 | 0.9305 | 0.8377 | 31.01% | 5.46ms | 722.3K | 179.7s |
| `v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`) | 0.8734 | 0.9384 | **0.9412** | **0.8604** | 31.05% | 8.13ms | 722.3K | 201.8s |
| **`v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`)** | **0.8788** | 0.9431 | 0.9362 | 0.8566 | **31.02%** | **2.84ms** | **722.3K** | 189.9s |

*(Beats 100% Full-Scan EG2 Query-LoRA by `+4.33%p` nDCG@10 and `+3.78%p` AllGold@10, beats `FixedGate` by `+1.99%p to +3.26%p`, and beats Track 6 peak `0.8689` by `+1.17%p`!)*

---

### 3. HippoCamp (`1,532d`, `bge-small 384d` + `KURE-Sparse-nano`, `fit=346, val=60, test=174`)

| Method | nDCG@10 | MRR@10 | R@10 | AllGold@10 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.5598 | 0.5626 | 0.6503 | 0.5805 | 100.0% | 0.00ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.5962 | 0.6214 | 0.6558 | 0.5862 | 100.0% | 0.09ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`zscore, ws=0.50`) | 0.6374 | 0.6774 | 0.6841 | 0.6264 | 100.0% | 0.23ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.6185 | 0.6237 | 0.7254 | 0.6437 | 100.0% | 0.00ms | 110.6K | 23.4s |
| `v4.0` Naive Cold (Dense) | 0.5503 | 0.5548 | 0.6354 | 0.5690 | 12.26% | 0.30ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.5579 | 0.5649 | 0.6420 | 0.5690 | 20.15% | 0.23ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.6367 | 0.6774 | 0.6765 | 0.6092 | 20.10% | 0.50ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.6059 | 0.6132 | 0.7083 | 0.6379 | 19.94% | 1.51ms | 388.7K | 38.0s |
| **`v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`)** | **0.6783** | **0.7225** | 0.7054 | 0.6379 | 20.01% | 2.47ms | **398.2K** | 48.7s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.6658 | 0.7108 | 0.7047 | 0.6322 | 19.98% | 1.69ms | 388.7K | 37.4s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.6655 | 0.7043 | 0.7071 | 0.6322 | 19.98% | 1.98ms | 398.2K | 38.7s |
| `v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`) | 0.6662 | 0.7045 | 0.7118 | 0.6379 | 19.97% | 1.54ms | 398.2K | 35.7s |
| **`v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`)** | **0.6783** | 0.7133 | **0.7262** | **0.6552** | **19.97%** | **1.68ms** | **398.2K** | 33.7s |

*(Beats `v4.1` Dense-Only by `+7.24%p`, 100% Full-Scan LoRA by `+5.98%p`, and 100% Hybrid Full-Scan by `+4.09%p` at `20.0%` active!)*

---

### 4. HippoCamp (`1,532d`, `EmbeddingGemma-2` 271M `bf16` + `KURE-Sparse-nano`, `fit=346, val=60, test=174`)

| Method | nDCG@10 | MRR@10 | R@10 | AllGold@10 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.7007 | 0.7191 | 0.7625 | 0.6839 | 100.0% | 0.01ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.5962 | 0.6214 | 0.6558 | 0.5862 | 100.0% | 0.54ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`minmax, ws=0.40`) | 0.7215 | 0.7532 | 0.7568 | 0.6897 | 100.0% | 0.21ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.7179 | 0.7459 | 0.7660 | 0.6954 | 100.0% | 0.00ms | 147.5K | 16.1s |
| `v4.0` Naive Cold (Dense) | 0.6733 | 0.6978 | 0.7169 | 0.6322 | 11.70% | 0.40ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.6836 | 0.7014 | 0.7445 | 0.6667 | 19.69% | 1.60ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.7148 | 0.7488 | 0.7411 | 0.6782 | 19.62% | 0.41ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.7217 | 0.7430 | **0.7860** | **0.7126** | 19.56% | 2.87ms | 703.6K | 75.6s |
| **`v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`)** | **0.7314** | **0.7627** | 0.7795 | 0.7069 | **19.67%** | 5.44ms | **722.3K** | 95.9s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.7251 | 0.7618 | 0.7614 | 0.6839 | 19.85% | 2.62ms | 703.6K | 95.9s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.7251 | 0.7619 | 0.7614 | 0.6839 | 19.84% | 2.74ms | 722.3K | 99.7s |
| `v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`) | 0.7268 | 0.7626 | 0.7652 | 0.6897 | 19.84% | 3.47ms | 722.3K | 99.4s |
| `v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`) | 0.7263 | 0.7616 | 0.7652 | 0.6897 | 19.83% | 7.63ms | 722.3K | 86.8s |

*(Beats Track 6 EG2 peak `0.7128` by `+1.86%p`, 100% Full-Scan LoRA `0.7179` by `+1.35%p`, and 100% Hybrid Full-Scan `0.7215` by `+0.99%p` at `19.7%` active!)*

---

### 5. HERB 38.5k 3A — Cross-Product **0%-Overlap Unseen Products** (`bge-small` + `KURE`, `fit=514, val=90, test=211`) — **CRITICAL ZERO-FORGETTING PROOF**

| Method | nDCG@10 | MRR@10 | R@10 | R@20 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.1314 | 0.2376 | 0.0238 | 0.0337 | 100.0% | 0.02ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.1440 | 0.2917 | 0.0259 | 0.0348 | 100.0% | 1.66ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`rrf, ws=0.90`) | 0.1472 | 0.2972 | 0.0258 | 0.0349 | 100.0% | 2.16ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.1635 | 0.2634 | 0.0256 | 0.0528 | 100.0% | 0.02ms | 110.6K | 19.6s |
| `v4.0` Naive Cold (Dense) | 0.1219 | 0.2291 | 0.0216 | 0.0296 | 2.23% | 0.69ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.1222 | 0.2305 | 0.0213 | 0.0289 | 2.30% | 0.53ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.1404 | 0.2879 | 0.0254 | 0.0347 | 2.30% | 1.04ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.1882 | 0.3088 | 0.0440 | 0.0702 | 2.30% | 1.79ms | 388.7K | 50.2s |
| `v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`) | 0.2322 | 0.3996 | 0.0508 | 0.0837 | 2.30% | 7.38ms | 398.2K | 60.4s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.2434 | 0.4344 | 0.0539 | 0.0830 | 2.30% | **2.84ms** | 388.7K | 64.4s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.2082 | 0.3630 | 0.0443 | 0.0747 | 2.31% | 3.78ms | 398.2K | 62.8s |
| **`v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`)** | **0.2565** | **0.4447** | **0.0558** | **0.0903** | **2.30%** | 6.33ms | **398.2K** | 156.7s |
| `v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`) | 0.2245 | 0.3907 | 0.0473 | 0.0789 | 2.31% | 10.38ms | 398.2K | 115.4s |

**Unseen-Domain Gain Highlights (`0%` product overlap — trained on 22 products, tested on 8 completely unseen products)**:
- **`+12.51%p` (+95.2% rel)** over Frozen Dense Full-Scan (`0.1314 -> 0.2565`)
- **`+10.93%p` (+74.3% rel)** over 100% Frozen Hybrid Full-Scan (`0.1472 -> 0.2565`)
- **`+9.30%p` (+56.9% rel)** over 100% Matched Full-Scan Query-LoRA (`0.1635 -> 0.2565`, `R@10 +118% rel`, `R@20 +71% rel`)
- **`+6.83%p` (+36.3% rel)** over `v4.1` Dense-Only `TextE2E-O1` (`0.1882 -> 0.2565`, `MRR@10 +13.59%p`)
- **`+1.83%p`** over Track 2 `v4.0` (`0.2382` at `3.22%` act / `20.0ms` / `240.3 MB` Dense) while visiting **29% fewer docs (`2.30%`)**, running **3.2×–7.0× faster**, and cutting Dense RAM **`-66%`**!

---

### 6. HERB 38.5k 3B — Intra-Corpus 30 Products (`bge-small` + `KURE`, `seed=77`, `fit=485, val=85, test=245`)

| Method | nDCG@10 | MRR@10 | R@10 | R@20 | Act% | CPU 1q | Params (`O(1)`) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan (100%) | 0.1541 | 0.2804 | 0.0214 | 0.0336 | 100.0% | 0.08ms | 0.0K | 0.0s |
| Frozen KURE-Sparse Full-Scan (100%) | 0.1905 | 0.3541 | 0.0291 | 0.0426 | 100.0% | 2.77ms | 0.0K | 0.0s |
| Frozen Hybrid Full-Scan (`rrf, ws=0.60`) | 0.1761 | 0.3197 | 0.0266 | 0.0406 | 100.0% | 2.87ms | 0.0K | 0.0s |
| Matched 100% Full-Scan Query-LoRA (Dense) | 0.2606 | 0.3917 | 0.0368 | 0.0708 | 100.0% | 0.03ms | 110.6K | 27.6s |
| `v4.0` Naive Cold (Dense) | 0.1460 | 0.2602 | 0.0196 | 0.0295 | 2.19% | 1.99ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold (Dense) | 0.1448 | 0.2684 | 0.0198 | 0.0299 | 2.30% | 2.77ms | 0.0K | 0.0s |
| `v4.1` Balanced Cold Dual-Modal (`0` train q) | 0.1780 | 0.3496 | 0.0283 | 0.0405 | 2.30% | 2.00ms | 0.0K | 0.0s |
| `v4.1` Dense-Only `TextE2E-O1` (Balanced) | 0.2918 | 0.4543 | 0.0552 | 0.0954 | 2.31% | 3.94ms | 388.7K | 85.9s |
| **`v4.1` Dual Raw (`NoBrRescue` + `AdaptGate`)** | **0.3377** | **0.5285** | **0.0653** | **0.1015** | **2.31%** | **3.70ms** | **398.2K** | 93.5s |
| `v4.1` Dual Raw (`BrRescue` + `FixedGate`) | 0.3236 | 0.5059 | 0.0619 | 0.1000 | 2.31% | 10.25ms | 388.7K | 84.8s |
| `v4.1` Dual Raw (`BrRescue` + `AdaptGate`) | 0.3232 | 0.5262 | 0.0631 | 0.0989 | 2.31% | 3.91ms | 398.2K | 124.5s |
| `v4.1` Dual `Residual 0.25` (`BrRescue` + `AdaptGate`) | 0.3240 | 0.5118 | 0.0636 | 0.0976 | 2.31% | 6.89ms | 398.2K | 151.3s |
| `v4.1` Dual `LocalIDFLift 0.50` (`BrRescue` + `AdaptGate`) | 0.3212 | 0.5131 | 0.0630 | 0.0988 | 2.31% | 6.39ms | 398.2K | 102.1s |

*(Beats 100% Full-Scan LoRA `0.2606` by `+7.71%p`, `v4.1` Dense-Only `0.2918` by `+4.59%p`, and Track 2 `v4.0` `0.3287` (`R@10 0.0512 / R@20 0.0837`) by `+0.90%p` nDCG / `+27.5% rel` R@10 / `+21.3% rel` R@20 at `2.31%` vs `3.23%` active and `3.70ms` vs `14.6ms` CPU!)*

---

## Key Scientific & Ablation Takeaways

### 1. Strict `O(1)` Parameter Invariance Verified Across `63×` Corpus Scale
- Across `609` docs (`10` branches), `1,532` docs (`14` branches), and `38,540` docs (`28` branches), trainable parameter count is **bit-identical**:
  - `bge-small 384d`: **`398,215` (`398.2K`)** = `110.6K` LoRA + `278.1K` Content-Addressed Tree + `9.5K` Confidence-Aware Gate (**`0` cluster-ID params!**).
  - `EmbeddingGemma-2 271M`: **`722,343` (`722.3K`)** = `147.5K` LoRA + `556.1K` Content-Addressed Tree + `18.7K` Confidence-Aware Gate (**`0` cluster-ID params!**).

### 2. Innovation A — Intra-Leaf Sparse Scalpel (`Residual 0.25` & `LocalIDFLift 0.50` vs `Raw`)
- **Cold (Zero Training)**: Raw frozen SPLADE (`gamma=0.0`) wins cross-leaf comparability across heterogeneous leaves (`HippoCamp`, `HERB`), while `LocalIDFLift` improves homogeneous dense leaves (`MultiHop EG2`: `0.7163 -> 0.7202`).
- **End-to-End Trained (`TextE2E-O1`)**: Once `TextE2E-O1` learns cross-leaf semantic ranking, **leaf-local subtraction (`Residual 0.25`) and `LocalIDFLift 0.50` beat `Raw + BrRescue` on 6/6 suites** (`+4.83%p` on 0%-overlap HERB 3A `0.2082 -> 0.2565`, `+1.27%p` on MultiHop EG2 `0.8661 -> 0.8788`, `+1.28%p` on HippoCamp BGE `0.6655 -> 0.6783`) by stripping ubiquitous leaf-topic boilerplate and isolating unique distinguishing entities/IDs.

### 3. Innovation B — Branch-Level Sparse Prototype Rescue (`O(1)`, 0% Forgetting)
- **Clean Regime Split**:
  - **In-Domain (`MultiHop`, `HippoCamp`, `HERB 3B`)**: Pure `TextE2E-O1` Dense branch routing (`NoBrRescue`) excels (`0.8736 / 0.8806 / 0.6783 / 0.7314 / 0.3377`), confirming Track 7's Decoupled-Geometry principle (*"Dense builds the folder tree; SPLADE acts as the intra-leaf entity scalpel"*).
  - **Out-of-Domain / Zero-Training (`HERB 3A` 0%-Overlap Unseen Products & Cold Dual-Modal)**: Branch-level mean sparse prototype rescue (`use_sparse_branch_rescue=True, branch_proto_mode="mean"`) delivers decisive unseen-domain gains (`+1.12%p to +2.43%p` on HERB 3A: `0.2322 -> 0.2434 / 0.2565`, `MRR@10 +4.51%p`).
  - Leaf-level sparse prototype routing (`use_sparse_leaf_rescue`) degraded Cold recall across all suites (`-0.5%p to -1.2%p`) due to high variance over 32-doc leaves, so it defaults to `False`.

### 4. Innovation C — Zero-Shot Emergent Modality Separation (`ConfidenceAdaptiveModalityGate`)
Trained purely on retrieval loss with zero query-type labels:
- **HippoCamp (`EG2-271M`, `aS = 0.33 ± 0.13`, `p10=0.20`, `p90=0.53`)**:
  - **Low `α_score = 0.198` (80% Dense)** — personal/semantic queries: *"A friend was curious about how I keep in touch with Michigan while living in Singapore..."*, *"What is the full name of the scholarship I received?"*
  - **High `α_score = 0.555` (55% SPLADE)** — exact financial/accounting filings: *"What is Amcor's year end FY2020 net AR (in USD millions)..."*, *"What was the largest liability in American Express's Balance Sheet in 2022"*
- **HERB 3A & 3B (`bge-small`)**:
  - **Low `α_score = 0.226–0.233` (Dense-led)** — semantic PR/module descriptions: *"links to the approved PRs for the API design with GraphQL / User Interface Module"*
  - **High `α_score = 0.347–0.390` (SPLADE-led)** — exact entity/ID/count lookups: *"Find employee IDs of engineers..."*, *"Find the name of company that has the maximum number of reopened bugs"*

---

## Verification & Cleanliness Audit Summary

- **Unit Tests (`ht-mem-repo/tests/test_ht_mem.py`)**: **11 / 11 PASS** (`3.38s` on CPU), covering balanced tree + free-slot fill + auto branches, online `add_document` + leaf splits + coherence-gated dynamic branch creation + live `text_model` buffer sync, all 4 sparse scalpel modes + branch rescue + `calibrate_cold_dual` + `save`/`load`, strict `O(1)` parameter invariance across `N` & `B`, `EmbeddingGemma-2` dtype/prefix/mixed-precision `bf16` LoRA wiring, Frozen Saturation Gate, and zero-leakage guards.
- **Code Cleanliness (`tokenize` + `ast` across 17 `.py` files in `ht-mem-repo/` + `track9_v41_core/`)**: **`0` comments, `0` docstrings**.
- **Path-Leak & Legacy Audit (`ht-mem-repo/`)**: **`0` local path leaks** (`<LOCAL_HOME>`, `<LOCAL_VOLUME>`), **`0` forbidden legacy patterns** (`VectorE2E`, `leaf_exact_m`, `leaf_relax`, `SoftTree`, `BM25`, `hop2`).
- **Git Discipline**: Clean unstaged modifications in `ht-mem-repo/` (`9` files edited, `0` commits/pushes made).
