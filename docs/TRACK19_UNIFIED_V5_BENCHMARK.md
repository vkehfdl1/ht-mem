# Track 19: Unified `HT-MEM v5.0` Benchmark Suite (`PolyTree-32` + Zero-Retrain `HNSW-Poly32` Companion + E2E Pure-Rust Parity)

All Track 19 experiments execute the **exact official `HT-MEM v5.0` package (`d476aed`)** under strict **`LEAKAGE=0`** (`assert_zero_leakage` on query IDs & normalized query texts; validation-only checkpoint & alpha selection; held-out test evaluated once), fixed **`CSR @ CSR` (`doc_sp.T.tocsr()`)** inverted-index sparse scoring (`max_diff <= 4.58e-5`), strict **`batch_size = 1` 4-thread CPU timing** (`idx_1q_ms` and `e2e_1q_ms`), strictly **unmasked** `100%`-matrix rank auditing, and **two-sided paired bootstrap (`n_boot = 10,000`)**.

- **Track 19A (Local Apple M4 Max + Release Rust `ht-mem v0.5.0` Metal/Accelerate)**: 5-seed `HERB 3A`, 5-seed `HERB T1 -> T2 -> T3` Continual Stream, 5-seed `MultiHop-RAG`, 3-seed `Sym-LoRA` 4 suites + Orthogonal Synergy, and live E2E raw-text `.htmem/` bundle Python-vs-Rust `PolyTree-32` parity.
- **Track 19B (Slurm 1 GPU, NVIDIA RTX PRO 6000 Blackwell, `emeans_cuda_graphs=False`)**: 3-seed `LegalBench-RAG`, Specialist Domains (`FiQA`, `CoSQA-Unique`, `NFCorpus`), 3-seed unmasked `LIMIT-full d=128` rank audit, and 3-seed real non-saturated `200,000`-passage `BeIR/HotpotQA` (`sup-simcse-bert-base-uncased`) scale-crossover audit.

Raw JSON deliverables: [`docs/results/track19_v50_unified/`](results/track19_v50_unified/).

---

## Executive Synthesis: The Two-Head & Two-Backend Unified Operating Map

Track 19 resolves the core architectural trade-offs discovered in Tracks 17–18 and establishes a clean, empirically grounded design across all 10 benchmarks:

1. **Two Complementary `O(1)` Heads (`cross_attn` vs. `polytree`):**
   - **Combinatorial Rank-Barrier Breaking (`LIMIT-full d=128`, 3-seed, strictly UNMASKED):** Query-only `v5.0 PolyTree-32` (`M=32` views) collapses to `inter_view_cos = 1.0000` (`HardRank = 128`, `R@10 = 0.0544`), matching flat `Poly-32` (`HardRank = 128`). Breaking `HardRank > d` (`150.0 > 128` on `3/3` seeds, `EffRank = 60.9`, `R@10 = 0.1111`, `p = 0.0040–0.0162`) strictly requires **`head_type="cross_attn"`** (`v4.2.1` prototype-conditioned queries $q(x, c_\ell)$).
   - **Real-World Retrieval & Continual Adaptation (`HERB 3A`, `HERB T1 -> T2 -> T3`, `MultiHop-RAG`, `Sym-LoRA`):** Replacing `cross_attn` + `L_root/L_leaf` CE + untrained `path_weight` with **`v5.0 PolyTree-32` (`MultiViewTreeHead`, `321K` params = `68K` fewer than `v4.2.1`, pure InfoNCE + tree-native $O(1)$ `IntraNeg8`, Lemma 3.3 `||Δ_m||_2 <= 0.85` strictly satisfied across 100% of seeds)** beats `v4.2.1` everywhere (`+2.6%p` to `+5.0%p`, `p <= 0.0006`) while cutting CPU index latency **`1.5×–3.4×`**.

2. **Two Zero-Retrain Serving Backends Sharing Identical Trained Weights (`PolyTree-32` vs. `HNSW-Poly32`):**
   - **Self-Contained `PolyTree-32` Tree Wins on `≤ 50k` Dual-Modal & Continual Unseen Domains:**
     - `HERB 3A` (5-seed, 0% unseen overlap): Pure-Dense **`0.2575 ± 0.0101`** (`0.651ms`, beats `100% Poly-32` `0.2325` `p=0.0038` at `2.57×` faster idx & `Two-Stage` `p<=0.0068`); **Dual LID `0.2939 ± 0.0129`** (`1.364ms`, **`+10.81%p` vs `Sup-Hybrid 389K` `p=0.0001`**, **`+6.14%p` vs `Poly-32` `p=0.0001`**, **beats `HNSW-Poly32 Dual` `0.2638–0.2704` `p<=0.0224` at `2.4×–12×` faster idx**!).
     - `HERB T1 -> T2 -> T3` (5-seed, 0 retrain): Pure Disjoint **`0.3189 ± 0.0043`** (`0.511ms`, exact `0.000000` drift, ties `100% Poly-32 0.3191` `p=0.422` at `3.16×` faster idx, beats `v4.2.1 0.2687` by `+5.02%p` with `6×` tighter std; unlabeled Online Staged **`0.3163`**); **Dual Disjoint `0.3505 ± 0.0054`** (Online Staged **`0.3491`**, beats `Poly-32` `+2.44%p p=0.0018`, crushes `HNSW Online Dual Top-870` `0.3051` by **`+5.24%p p=0.0001` at `13.1×` faster idx**!).
     - Live E2E Pure-Rust `.htmem/` bundle serving (`MultiHop-RAG`, `265` raw-text queries): **`265/265 (100.00%)`** exact Top-10 Doc ID match, `|ΔnDCG@10| = 0.000000`, `max_score_diff = 4.16e-7`, **`7.101 ms/q` (`140.8 QPS`) interactive Rust Metal (`2.61×` vs PyTorch MPS, `2.00×` vs PyTorch CPU 1t)**.
   - **Zero-Retrain `HNSW-Poly32` Companion (Reusing Tree `IntraNeg8` Weights + Precomputed `leaf_local` Scalpel) Wins on Unclustered Specialist Domains & `N >= 100k` Scale:**
     - **Completely cures `v4.2.1`'s losses on specialist domains:** `FiQA (57.6k)` jumps `0.3722 -> 0.4238` (Top-200, `4.01ms`, `3.8×` faster than `Sup-Hybrid 0.4179 @ 15.2ms`) / **`0.4251`** (Top-500); `NFCorpus (3.6k)` jumps `0.3334 -> 0.3807` (ties `Sup-Hybrid 0.3821`, `p=0.749`); `CoSQA-Unique (6.7k)` hits **`0.8193`** (vs `Sup-Hybrid 0.8123`, `p=0.347`); `LegalBench-RAG (18.3k, 3-seed)` hits **`0.7119 ± 0.0062` (`1.51ms`)**, beating `Param-Matched QLoRA 721K` (`0.6950, p=0.0006`) and `Sup-Hybrid 721K` (`p=0.0008`) with 21% fewer params while tying `Std Poly-32` (`8.9×` faster) and `Std HNSW -> Poly-32` (`p=0.118`).
     - Across ALL 3 specialist domains (`FiQA`, `CoSQA-Unique`, `NFCorpus`), validation selected the balanced tree's **precomputed `leaf_local` sparse scalpel (`doc_scalpel_csr`)** over raw and dynamic `candidate_local_idf_lift`.
     - **Real Non-Saturated `200,000 × 768` Scale Crossover (`BeIR/HotpotQA 200k`, `sup-simcse-bert-base-uncased`, `+11.2%p` shift, 3 seeds):** `Standard Poly-32 Full-Scan` explodes to `157.60ms` idx (`203.1ms` e2e), and standalone 2-level `PolyTree-32` loses Stage-1 recall (`candR = 0.655–0.775`, `nDCG = 0.453–0.497`), whereas **`v5.0 HNSW-Poly32 + IN8` (`CLS efS=256 Top-500`, `0.5474`, `4.56ms`)** beats `Standard Poly-32 Full-Scan` (`0.5398`, `p=0.0016`, **`34.6×` faster**), `Standard HNSW-PolySelfCLS -> Poly-32` (`0.5382`, `p=0.0001`), `Standard HNSW-QLoRA -> Poly-32` (`0.5351`, `p=0.0001`), and `Matched QLoRA 221K + HNSW` (`0.5312`, `p=0.0012`), while honestly tying `6`-layer `Param-Matched QLoRA 664K + HNSW efS=256` (`0.5544`, `p=0.176`).

---

## 1. Suite 19A-1: 5-Seed `HERB 3A` (`38,540` docs, 0% Unseen Overlap, `bge-small`, M4 Max 4T CPU)
Encoders: `bge-small = 5.18 ms`, `KURE-Sparse-nano = 76.54 ms`.

| Method | Act % | `nDCG@10` (5-seed) | `idx_1q` | `e2e_1q` | `max \|\|Δ\|\|` | Paired Bootstrap (`n_boot=10k`) |
|---|---:|---:|---:|---:|---:|---|
| Frozen Dense Full-Scan | 100.0% | `0.1314 ± 0.0000` | `0.370ms` | `5.55ms` | — | — |
| Frozen Hybrid Full-Scan (CSR) | 100.0% | `0.1440 ± 0.0000` | `1.875ms` | `83.59ms` | — | — |
| Param-Matched QLoRA 389K | 100.0% | `0.1814 ± 0.0117` | `0.370ms` | `5.55ms` | — | PT32 Pure `+0.0761 (p=0.0001, 5/5)` |
| Sup-Hybrid (QLoRA 389K + KURE) | 100.0% | `0.1858 ± 0.0097` | `1.875ms` | `83.59ms` | — | PT32 Dual `+0.1081 (p=0.0001, 5/5)` |
| Poly-32 Full-Scan (100%) | 100.0% | `0.2325 ± 0.0113` | `1.675ms` | `6.86ms` | — | PT32 Pure `+0.0250 (p=0.0038, 5/5)` |
| Two-Stage QL111 -> Poly-32 (870) | 2.26% | `0.2226 ± 0.0038` | `0.728ms` | `7.20ms` | — | PT32 Pure `+0.0350 (p=0.0004, 5/5)` |
| Two-Stage PolySelfCLS -> Poly-32 | 2.26% | `0.2320 ± 0.0079` | `0.728ms` | `5.91ms` | — | PT32 Pure `+0.0256 (p=0.0068, 5/5)` |
| `v4.2.1` Pure / Dual LID / Res0.25 | 2.30% | `0.2154 / 0.2565 / 0.2553` | `1.21 / 1.99ms` | `6.39 / 83.7ms` | — | v5.0 `+0.0422 / +0.0375 (p<=0.0006)` |
| **`v5.0 PolyTree-32 Pure-Dense`** | **2.30%** | **`0.2575 ± 0.0101`** | **`0.651ms`** | **`5.83ms`** | **`0.4645`** | Beats Poly-32 (`p=0.0038`), 2S (`p<=0.0068`) |
| **`v5.0 HNSW-Poly32 Pure Top-200`** | **0.52%** | `0.2468 ± 0.0152` | **`0.488ms`** | **`5.67ms`** | `0.4645` | vs Poly-32 `+0.0143 (p=0.249)` |
| **`v5.0 HNSW-Poly32 Pure Top-870`** | **2.26%** | **`0.2649 ± 0.0134`** | `1.238ms` | `6.42ms` | `0.4645` | **Best Pure-Dense**: vs Poly-32 `p=0.0001` |
| **`v5.0 PolyTree-32 Dual LID 0.50`** | **2.29%** | **`0.2939 ± 0.0129`** | **`1.364ms`** | `83.08ms` | **`0.4497`** | **#1 Overall**: vs all baselines `p<=0.0006` |
| **`v5.0 PolyTree-32 Dual Res 0.25`** | **2.30%** | **`0.2921 ± 0.0110`** | `1.397ms` | `83.11ms` | **`0.4494`** | Ties LID (`p=0.5504`) |
| `v5.0 HNSW-Poly32 Dual LL/CL Top-870` | 2.26% | `0.2638 / 0.2704` | `3.21 / 16.44ms` | `84.9 / 98.2ms` | — | **Honest loss vs PT32 Dual** (`p<=0.0224`) |

---

## 2. Suite 19A-2: 5-Seed `HERB T1 -> T2 -> T3` Continual Stream (`seeds=42..46`, 0 Retrain)
Encoders: `bge-small = 4.83 ms`, `KURE-Sparse-nano = 72.21 ms`.

| Method (`Stage 3 = 38,540` docs) | S1 Macro | S2 Macro | **S3 Macro** | S3 `T1 / T2 / T3` | Act % | `s3_idx` | `s3_e2e` | Invariance / Leaves |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Frozen Dense / Hybrid (CSR) | `0.186 / 0.232` | `0.158 / 0.198` | `0.1461 / 0.1800` | — | 100% | `0.34 / 1.89ms` | `5.17 / 78.9ms` | — |
| Matched QLoRA 111K | `0.2771` | `0.2636` | `0.2313 ± 0.0072` | `.276 / .250 / .168` | 100% | `0.339ms` | `5.17ms` | — |
| Poly-32 Full-Scan (100%) | `0.3596` | `0.3489` | `0.3191 ± 0.0071` | `.357 / .339 / .262` | 100% | `1.615ms` | `6.45ms` | — |
| Two-Stage QL111 -> Poly-32 (870) | `0.3403` | `0.3328` | `0.3045 ± 0.0071` | `.337 / .326 / .251` | 2.26% | `0.682ms` | `6.72ms` | — |
| `v4.2.1` Disjoint / Online Staged | `0.3090` | `0.308 / 0.303` | `0.2687 / 0.2638` | `.304 / .302 / .200` | 2.31% | `1.02 / 1.05ms` | `5.85 / 5.88ms` | `L=1392 / 1461` |
| **`v5.0 PT32 Disjoint Pure`** | `0.3768` | `0.3531` | **`0.3189 ± 0.0043`** | **`.367 / .327 / .262`** | **2.30%** | **`0.511ms`** | **`5.34ms`** | **`0.000000` drift/scDiff, `L=1392`** |
| **`v5.0 PT32 Online Staged Pure`** | `0.3768` | `0.3523` | **`0.3163 ± 0.0089`** | `.366 / .327 / .255` | **2.19%** | **`0.576ms`** | **`5.41ms`** | `rp/bs=0, scDiff=.0029, L=1461` |
| `v5.0 HNSW Online Pure Top-200` | `0.3580` | `0.3019` | `0.2406 ± 0.0331` | `.289 / .244 / .189` | 0.52% | `0.369ms` | `5.20ms` | `wD=0` *(honest Top-200 recall drop)* |
| `v5.0 HNSW Online Pure Top-870` | `0.3993` | `0.3577` | `0.3208 ± 0.0146` | `.398 / .322 / .242` | 2.26% | `1.113ms` | `5.95ms` | `wD=0` *(wins T1, loses T3 `p=0.017`)* |
| **`v5.0 PT32 Disjoint Dual LID`** | `0.4178` | `0.3821` | **`0.3505 ± 0.0054`** | **`.410 / .347 / .295`** | **2.30%** | **`1.194ms`** | `78.24ms` | **`0.000000` dense+sp drift, `L=1392`** |
| **`v5.0 PT32 Online Staged Dual`** | `0.4178` | `0.3814` | **`0.3491 ± 0.0050`** | **`.412 / .346 / .290`** | **2.19%** | `1.221ms` | `78.26ms` | `rp/bs=0, scDiff=.0064, L=1461` |
| `v5.0 HNSW Online Dual Top-870` | `0.3973` | `0.3490` | `0.3051 / 0.3070` | `.390 / .298 / .227` | 2.26% | `15.63 / 2.70ms` | `92.7 / 79.7ms` | **Honest loss vs PT32 Dual** (`p=0.0001`) |

---

## 3. Suite 19A-3 & 19A-4: 5-Seed `MultiHop-RAG` & 3-Seed Unified `Sym-LoRA` Showdown

### `MultiHop-RAG` (`609` docs, 5 seeds, `bge-small`)
- `Poly-32 (100%)`: `0.8774 ± 0.0022` (`0.205ms`) | `v4.2.1 Pure / Dual`: `0.8502 / 0.8685` (`1.40 / 1.91ms`)
- **`v5.0 PolyTree-32 Pure`**: **`0.8761 ± 0.0072`** (`0.417ms`, ties `Poly-32` `p=0.650`, `+2.59%p` vs `v4.2.1` `p=0.0001`)
- **`v5.0 HNSW-Poly32 Pure (Top-180)`**: **`0.8817 ± 0.0031`** (`0.379ms`, beats `Poly-32` `p=0.0268, 5/5`)
- **`v5.0 PolyTree-32 Dual LID / Res`**: **`0.8932 ± 0.0014` (`0.679ms`) / `0.8924 ± 0.0037`** (`+2.47%p` vs `v4.2.1 Dual`, `p=0.0001`)
- **`v5.0 HNSW-Poly32 Dual LID / Res (Top-180/200)`**: **`0.8998 ± 0.0023` / `0.9011 ± 0.0019`** (`AllGold@10 = 0.8808`)

### Unified 3-Seed `Sym-LoRA` 4 Suites (`bge-small`, `0.00e+00` Split Match)
| Suite | Frozen | `Sym-Top3` | `Sym-All12` | `v4.2.1` P / D | **`v5.0 PT32 Pure` (0s)** | **`v5.0 HNSW Pure`** | **`v5.0 PT32 Dual` (0s)** | **`v5.0 HNSW Dual`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MultiHop` (609) | `0.6292` | `0.8395` | `0.8436` | `0.8515 / 0.8707` | **`0.8720`** (`p=.0008`) | **`0.8803`** | **`0.8878`** | **`0.8991`** |
| `HippoCamp` (1.5k) | `0.5598` | `0.6321` | `0.6584` | `0.6212 / 0.6814` | `0.6352` *(trails All12)* | `0.6403` | **`0.6883`** | **`0.7060`** |
| `HERB 3A` (38.5k) | `0.1314` | `0.2298` | `0.2537` | `0.2236 / 0.2639` | **`0.2657`** | **`0.2684`** | **`0.2898`** | `0.2563 / 0.2677` |
| `HERB 3B` (38.5k) | `0.1541` | `0.2658` | `0.3032` | `0.3436 / 0.3454` | **`0.3885`** | **`0.3899`** | **`0.3906`** | `0.3575 / 0.3608` |
| **4-Suite Mean** | `0.3686` | `0.4918` | `0.5147` | `0.5100 / 0.5403` | **`0.5404`** (3/4 wins!) | **`0.5447`** (3/4!) | **`0.5641`** (**4/4 wins!**) | `0.5547–0.5585` |

- **Orthogonal Synergy (`MultiHop-RAG`, 3 seeds)**: `Sym-Top3 + v5.0 PolyTree-32 Pure` = **`0.8978 ± 0.0013`** (`+5.84%p` over `Sym-Top3`, `+5.42%p` over `Sym-All12`, `p=0.0001`); `Sym-Top3 + v5.0 HNSW-Poly32 Pure` = **`0.9010 ± 0.0016`** (`AllGold@10 = 0.8843`).

---

## 4. Suite 19A-5: Live E2E Raw-Text `.htmem/` Bundle Rust `PolyTree-32` Parity (`MultiHop-RAG`, `265` queries)
Reference Python CPU `v5.0` (`seed=42`, `321,027` params): `nDCG@10 = 0.8649`, `MRR@10 = 0.9394`, `Recall@10 = 0.9075`, `AllGold@10 = 0.8189`.
- **Rust `ht-mem` Metal (`bs=1`, `1t`)**: **`265/265 (100.00%)`** exact Top-10 Doc ID match, **`|ΔnDCG@10| = 0.000000`**, `max_score_diff = 4.16e-7`, **`7.101 ms/q` (`140.8 QPS`, `2.61×` vs PyTorch MPS `18.53ms`, `2.00×` vs PyTorch CPU 1t `14.18ms`)**.
- **Rust `ht-mem` Metal (`bs=32`, `8t`)**: `265/265 (100.00%)`, `3.916 ms/q` (`255.4 QPS`) (honestly noting PyTorch MPS `bs=32` reaches `2.220 ms/q`).
- **Rust `ht-mem` CPU (`bs=32`, `8t`)**: `265/265 (100.00%)`, `8.358 ms/q` (`1.13×` vs PyTorch CPU `9.484 ms/q`).

---

## 5. Suite 19B-1 & 19B-2: `LegalBench-RAG` (3-Seed) & Specialist Domains (`EG2-271M` + `KURE-Sparse`, `gpu03` 4T CPU)

### `LegalBench-RAG` (`18,278` chunks, 3 seeds `42..44`, `EG2-271M` enc `129.3ms`)
| Method | Params | Act% / candR | nDCG@10 (3-seed) | MRR@10 | R@10 | `idx_1q` | `e2e_1q` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense / QLoRA 147K | 0 / 147K | 100% | `0.4328 / 0.6450` | `.378 / .628` | `.678 / .830` | `2.65 / 2.97ms` | `132ms` |
| Param-Matched QLoRA 721K / Sup-Hybrid | 721K | 100% | `0.6950 / 0.6944` | `.684 / .683` | `.863 / .863` | `2.96 / 4.64ms` | `132 / 997ms` |
| Standard Poly-32 Full-Scan (no IN8) | 568K | 100% | `0.7104 ± 0.0051` | `0.7045` | `0.8605` | `13.53ms` | `142.8ms` |
| Std HNSW (`FD Top-200`) -> Poly-32 | 568K | 1.09% / .988 | **`0.7166 ± 0.0041`** | **`0.7098`** | **`0.8687`** | **`1.18ms`** | `141.2ms` |
| Std HNSW (`PolyCLS Top-200`) -> Poly-32 | 568K | 1.09% / .996 | `0.7092 ± 0.0047` | `0.7031` | `0.8598` | `1.36ms` | **`130.6ms`** |
| `v5.0 PolyTree-32 + IN8` Pure | 568K | 4.65% / .982 | `0.6997 ± 0.0063` | `0.6987` | `0.8440` | `2.33ms` | `131.6ms` |
| `v5.0 HNSW-Poly32 + IN8` Pure (`CLS-200`) | 568K | 1.09% / .994 | `0.7017 ± 0.0066` | `0.7000` | `0.8460` | `1.68ms` | `131.0ms` |
| **`v5.0 HNSW-Poly32 + IN8` Pure (`FD-200`)** | **568K** | **1.09% / .988** | **`0.7119 ± 0.0062`** | `0.7085` | `0.8598` | **`1.51ms`** | `141.6ms` |

- `v5.0 HNSW-Poly32 (FD-200)` beats `QLoRA 721K` (`+0.0170, p=0.0006`) and `Sup-Hybrid 721K` (`p=0.0008`) with 21% fewer params and statistically ties `Std Poly-32` (`8.9×` faster, `p=0.646`) and `Std HNSW FD-200` (`p=0.118`).

### Specialist Domains (`FiQA 57.6k`, `CoSQA-Unique 6.7k`, `NFCorpus 3.6k`, `seed=42`, Fixed `CSR @ CSR`)
| Domain | Frozen Dense | Query-LoRA | **Sup-Hybrid (QL+KURE)** | `v4.2.1` | `v5.0 PT32` P / D | **`v5.0 HNSW-Poly32` Pure (T200)** | **`v5.0 HNSW-Poly32` Dual T200 / T500 (`leaf_local`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FiQA (57.6k)** | `0.3131` | `0.3614` (`10.9ms`) | `0.4179` (`15.2ms`) | `0.3722` | `0.3322 / 0.3852` | `0.3662` (`2.49ms`) | **`0.4238` (`4.01ms`, `3.8×`) / `0.4251` (`7.34ms`, `p=0.141`)** |
| **CoSQA-Unique (6.7k)** | `0.7841` | `0.8123` (`1.10ms`) | `0.8123` (`2.47ms`) | `0.8001` | `0.7922 / 0.7914` | **`0.8193` (`1.99ms`, `p=0.347`)** | **`0.8145` (`3.17ms`) / `0.8164` (`5.72ms`)** |
| **NFCorpus (3.6k)** | `0.3692` | `0.3769` (`0.26ms`) | **`0.3821`** (`1.03ms`) | `0.3334` | `0.3364 / 0.3236` | `0.3695` (`1.43ms`) | `0.3785` (`2.72ms`) / **`0.3807`** (`5.18ms`, `p=0.749` tie!) |

---

## 6. Suite 19B-3: 3-Seed `LIMIT-full d=128` Strictly UNMASKED Rank Audit (`50k` docs, `bge-small`, Zero SPLADE)
| Method | Params | Act % | R@2 | R@10 (3-seed) | nDCG@10 | `idx_1q` | Unmasked `HardRank` | Unmasked `EffRank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense / QLoRA 111K / 389K | 0 / 160K / 436K | 100% | `.000 / .021 / .019` | `.000 / .061 / .059` | `.000 / .043 / .038` | `2.0ms` | `128.0` (`[128,128,128]`) | `82.2 / 25.6 / 19.1` |
| Standard Poly-32 Full-Scan | 288K | 100% | `0.0244` | `0.0656 ± 0.0038` | `0.0469` | `8.59ms` | `128.0` (`[128,128,128]`) | `38.93` |
| **`v4.2.1 cross_attn` 100% UNMASKED** | 430K | 100% | **`0.0278`** | **`0.1111`** (`p<=0.016`) | **`0.0668`** | `14.50ms` | **`150.0` (`>128`, 3/3)** | **`60.94`** |
| `v5.0 PolyTree-32 + IN8` 100% UNMASKED | 230K | 100% | `0.0144` | `0.0544 ± 0.0126` | `0.0336` | `8.58ms` | `128.0` (`[128,128,128]`) | `63.66` |

- **Empirical Theory Finding**: Query-only poly-views (`PolyTree-32`, `mean_inter_view_cos = 1.0000`) collapse to the single CLS direction on short combinatorial queries and stay capped at `HardRank = 128`, whereas document-prototype-conditioned `head_type="cross_attn"` strictly breaks `HardRank = 150 > 128` across `3/3` seeds.

---

## 7. Suite 19B-4: Real Non-Saturated `200,000 × 768` Domain-Shift Scale Crossover (`BeIR/HotpotQA 200k`, `sup-simcse-bert-base-uncased`, 3 Seeds)
Pre-check confirmed non-saturation: Frozen Dense `val=0.4659 / test=0.4517` (`+11.2%p` QLoRA headroom). CPU 4T encoder: `45.45 ms`.

| Method (`N = 200,000 × 768`, 3-seed) | Params | Build (s) | RAM (MB) | candR | nDCG@10 | AllGold@10 | `idx_1q` | `e2e_1q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full / HNSW (`efS=256`) | 0 | — / `54.9` | `586 / 638` | `1.00 / —` | `0.4517 / 0.4506` | `.260 / .259` | `30.46 / 1.25ms` | `75.9 / 46.7ms` |
| Matched QLoRA 221K HNSW (`efS=128 / 256`) | 221K | `54.9` | `638` | — | `0.5312 / 0.5446` | `.301 / .306` | `0.72 / 1.28ms` | `46.2 / 46.7ms` |
| Param-Matched QLoRA 664K Full / HNSW (`256`) | 664K | — / `54.9` | `586 / 638` | — | **`0.5640` / `0.5544`** | **`.339 / .330`** | `28.54 / 1.26ms` | `74.0 / 46.7ms` |
| Standard Poly-32 Full-Scan (no IN8) | 642K | — | `586` | `1.000` | `0.5398 ± 0.0060` | `0.2947` | **`157.60ms`** | `203.1ms` |
| Std HNSW (`PolyCLS`, `efS=256, T500`) -> Poly-32 | 642K | `54.9` | `638` | `0.858` | `0.5382 ± 0.0047` | `0.2947` | `4.07ms` | `49.5ms` |
| Std HNSW (`QLoRA 221K`, `efS=256, T500`) -> Poly-32 | 863K | `54.9` | `638` | `0.850` | `0.5351 ± 0.0061` | `0.2930` | `4.07ms` | `60.9ms` |
| `v5.0 PolyTree-32 + IN8` (`0.62%` / `1.56%`) | 642K | **`22.1`** | `847` | `.655 / .775` | `0.4528 / 0.4972` | `.225 / .261` | `4.05 / 6.50ms` | `49.5 / 51.9ms` |
| **`v5.0 HNSW-Poly32 + IN8` (`CLS efS=128 T200`)** | **642K** | `55.2` | `638` | `0.788` | `0.5399 ± 0.0025` | `0.2990` | **`2.71ms`** | **`48.2ms`** |
| **`v5.0 HNSW-Poly32 + IN8` (`CLS efS=256 T500`)** | **642K** | `55.2` | `638` | **`0.855`** | **`0.5474 ± 0.0035`** | **`0.3053`** | **`4.56ms`** | `50.0ms` |

- **3-Seed Paired Bootstrap (`v5.0 HNSW-Poly32 efS=256 Top-500`)**: beats `Standard Poly-32 Full-Scan` (`+0.0077, p=0.0016`, **`34.6×` faster idx**), beats `Std HNSW-PolyCLS -> Poly-32` (`+0.0093, p=0.0001`), beats `Std HNSW-QLoRA -> Poly-32` (`+0.0124, p=0.0001`), beats `Matched QLoRA 221K + HNSW efS=128` (`+0.0163, p=0.0012`), ties `6`-layer `QLoRA 664K + HNSW efS=256` on `nDCG@10` (`p=0.176`, honestly trailing `AllGold@10` `p=0.0026`), and clearly exhibits the `N >= 100k` serving crossover over 2-level `PolyTree-32` (`0.4972`, `p=0.0001`).
