# Track 17: Fair Killer-Baseline Audit, Package Bug Fixes, and Unvarnished `v4.2.1` Re-Verification

**Repository**: `vkehfdl1/ht-mem` (`HT-MEM v4.2.1`, building on `3d89018`)  
**Protocol**: Strict `LEAKAGE=0` (`assert_zero_leakage` on query IDs + normalized query texts; validation-only checkpoint, calibration, and scalpel selection; held-out test evaluated once), fixed `CSR @ CSR` inverted index (`doc_sp.T.tocsr()`, exactness verified `max_diff <= 4.58e-5`), identical `batch_size=1` 4-thread CPU latency harness (`idx_1q_ms` + `e2e_1q_ms` + `e2e_parallel_1q_ms`), and strictly unmasked `100% leaves` rank auditing.

All raw per-seed JSON outputs are committed under [`docs/results/track17_fair_audit/`](results/track17_fair_audit/):
- [`results_suite_a_5seed_killer_baselines.json`](results/track17_fair_audit/results_suite_a_5seed_killer_baselines.json)
- [`results_suite_b_continual_fair.json`](results/track17_fair_audit/results_suite_b_continual_fair.json)
- [`results_suite_c_symlora_v421.json`](results/track17_fair_audit/results_suite_c_symlora_v421.json)
- [`results_suite_d_domains_fair.json`](results/track17_fair_audit/results_suite_d_domains_fair.json)
- [`results_suite_e_limit_3seed_unmasked.json`](results/track17_fair_audit/results_suite_e_limit_3seed_unmasked.json)

---

## 1. Summary of Core Code & Benchmark Fixes

### 1.1 Fixes Landed in `3d89018` + Track 17 Package Fixes
1. **Inverted-Index Bug Fixed (`src/ht_mem/engine.py`)**: Replaced catastrophic `doc_sp.T.tocsc()` (`CSR @ CSC` O(N) column-scan) with **`doc_sp.T.tocsr()` (`CSR @ CSR` posting-list inverted index)** across all sparse/hybrid baselines and training hard-negative mining. Verified exactness vs. dense products: `max_diff <= 4.58e-5` across every corpus.
   - **Impact on previous latency claims**: On `HERB 3A (38.5k)`, `Frozen KURE-Sparse Full-Scan` drops from the buggy `101.6 ms` down to **`3.11 ms`**, and `Frozen Hybrid Full-Scan` drops from `101.6 ms` to **`6.49 ms`**. The **true** CPU index speedup of `HT-MEM v4.2.1 Dual` (`4.15 ms`) over `Frozen Hybrid` (`6.49 ms`) is **`1.56×`** (not `20.4×`). On `FiQA (57.6k)`, `Frozen Hybrid` drops from `113.7 ms` to **`11.88 ms`**, making the true index speedup **`2.17×`** (not `17.2×`).
2. **Lemma 3.3 Strict Bounded-Residual Clamp (`src/ht_mem/neural_modules.py`, `crates/ht-mem-core/src/neural.rs`)**: Enforced `||delta||_2 <= out_max_norm = 0.85` in both Python and Rust so `||q0 + delta||_2 >= 0.15` strictly holds.
3. **Unlabeled Novel-Doc Staging Buffer (`src/ht_mem/packed_index.py`, `src/ht_mem/engine.py`)**: Implemented `stage_novel_docs=True` to stage novel online documents before flushing into coherent dynamic branches, plus fixed a `NameError` (`q0_all[bi]` -> `q0[bi]`) in `_score_text_encoded` staged-doc scoring (covered by new unit test `test_staged_novel_docs_text_encoded_search_and_default_config`).
4. **3-Tier Auto Partitioner (`src/ht_mem/partitioners.py`)**: `partitioner="auto"` routes `N < 4,096` -> `balanced_kmeans`, `4,096 <= N < 100,000` -> `emeans_softband`, and `N >= 100,000` -> `emeans_strict`.
5. **Ablation-Caught Regression Fix — Flipped `own_leaf_neg_scoring` Default to `False` (`src/ht_mem/config.py`)**: A 5-seed paired bootstrap ablation on `HERB 3A` (0%-overlap unseen products) proved that `own_leaf_neg_scoring=True` **significantly degraded** both Pure-Dense and Dual generalization (`Pure-Dense: 0.2247 -> 0.1971 [-0.0276, 0/5 seeds, p = 0.0010]`; `Dual Local-IDF-Lift: 0.2575 -> 0.2185 [-0.0390]`; `Dual Res0.25: 0.2599 -> 0.2080 [-0.0519]`). Scoring negatives with each negative's own leaf centroid teaches `refine_leaf_queries` to anti-align with unfamiliar centroids, hurting zero-shot product generalization. Default flipped to `False`.
6. **`transformers 5.23+` Compatibility (`src/ht_mem/lora_encoder.py`)**: Dispatched `_create_attention_masks` via `inspect.signature` to support both `transformers 4.x` (`cache`, `position_ids`) and `transformers 5.23+` (`past_key_values`). All 20 Python unit tests pass.
7. **Discovery of Major Duplicate-Doc Tie-Breaking Artifact in `CoIR/CoSQA`**: `84.8%` of `CoSQA`'s `20,604` documents belong to exact-duplicate embedding clusters (`6,665` unique embeddings), and `81.6%` of the 500 test gold documents (all positioned at indices `20,104..20,603`) have an average of `6.07` exact copies earlier in the corpus. For **bit-identical cosine scores**, `Frozen Dense nDCG@10` swings by **`+31.7%p to +34.3%p`** purely from tie-breaking order (`0.3405` ascending `doc_id` vs. `0.4612` random vs. `0.6831` descending `doc_id`), causing the exact same `HT-MEM` tree to score `0.4418` on CPU `torch.topk` vs. `0.3461` on CUDA `torch.topk`. All other 6 evaluated corpora (`MultiHop-RAG`, `HippoCamp`, `HERB 3A/3B`, `LegalBench-RAG`, `FiQA`, `NFCorpus`) have `<= 0.0008` tie-break swing (`0.0000` on 5/6). We report both raw `CoSQA` and exact-embedding-deduplicated `CoSQA-Unique` (`6,665` docs, `swing = 0.0000`).

---

## 2. Brutally Honest Scorecard: Every Verified Win vs. Every Verified Loss / Tie

| Evaluation Arena | Honest Verdict | Exact Headline Numbers (`HT-MEM v4.2.1` vs. Best Fair Competitor) |
|---|---|---|
| **Suite A: `HERB 3A` (38.5k, 0% unseen, 5 seeds)** | **CLEAR WIN (Dual #1; Pure-Dense beats all single-vector & ties Poly-32 at `4.3×` faster idx)** | **Dual Res0.25 `0.2599 ± 0.0078`** / **Dual-LID `0.2575 ± 0.0114`** (`2.30%` act, `idx=4.11–4.15ms`) beats **every** competitor `5/5` seeds (`p <= 0.0132`): `Poly-32 100% 0.2306 (12.31ms)`, `Two-Stage QL->Poly-32 0.2197 (6.55ms)`, `Fair Search-Adaptor 0.1975 (2.43ms)`, `Sup-Hybrid 389K 0.1842 (6.37ms)`, `v4.1 Dual-LID 0.2359 (+2.16%p, p=0.0001)`. **Pure-Dense `0.2247 ± 0.0194` (`2.88ms`)** beats `QLoRA 389K` (`0.1791, p=0.0028`), `Sup-Hybrid 389K` (`0.1842, p=0.0104`), edges `Fair Search-Adaptor` (`p=0.0558, 4/5`), and statistically ties `Poly-32 100%` (`p=0.5752`) & `Two-Stage QL->Poly-32` (`p=0.6384`) at `4.3×`/`2.3×` lower index latency and higher `MRR/R@10/R@20`. |
| **Suite A: `MultiHop-RAG` (609d tiny corpus, 5 seeds)** | **HONEST LOSS (Pure-Dense) / TIE (Dual) vs. `Poly-32` & `Fair Search-Adaptor`** | On tiny `609`-doc corpus, **`Poly-32 100%` (`0.8791, idx=0.55ms`)**, **`Two-Stage QL->Poly-32` (`0.8791`)**, and **`Fair Search-Adaptor` (`0.8778, idx=0.18ms`)** beat `HT-MEM Pure-Dense` (`0.8504, idx=2.26ms, p=0.0001`) and statistically tie `HT-MEM Dual-LID` (`0.8698, p=0.1108 / 0.1428`) at lower latency. Tree routing overhead is unnecessary when `N = 609`. |
| **Suite B: `HERB T1->T2->T3` Continual (Pure-Dense, 5 seeds)** | **HONEST ACCURACY LOSS vs. `Poly-32` & `Two-Stage Poly-32`; CLEAR INDEX-SPEED & ONLINE-TREE WIN** | **`Poly-32 100%` wins #1 Macro `0.3196` (`idx=12.25ms, p=0.0001`)** and **`Two-Stage QL->Poly-32` wins #2 Macro `0.3045` (`idx=7.36ms, p=0.0001`)** over `HT-MEM Disjoint Dynamic` (`0.2688, idx=2.75ms`) and `Online Dynamic Staged` (`0.2639, idx=3.13ms`). `HT-MEM` beats `Frozen Dense (0.1461)`, `QLoRA 111K/389K (0.2302/0.2439, p<=0.0124)`, and `Fair Sym-ReTreever (0.1338/0.2224, p=0.0001)`, ties `Fair Search-Adaptor (0.2687, p=0.2458)`, is **`4.45×` faster index than `Poly-32`** (`2.68×` vs `Two-Stage`), and `stage_novel_docs=True` cuts Stage 3 leaves `2,967 -> 1,459` & `T1`-scoped diff `0.0124 -> 0.00195` (honest residual `lcDrift=0.5751` from high-sim docs absorbed into existing branches). |
| **Suite C: Unified `v4.2.1` vs. `Sym-LoRA` (3 seeds + s42)** | **MIXED (Pure-Dense 2W/2L vs `Sym-All12`; Dual 4W/0L with 0s re-embed; Synergy verified)** | **Pure-Dense** beats `Sym-All12` (full 100% doc re-embed) on `HERB 3B` (`0.3436` vs `0.3032`) & `MultiHop-RAG` (`0.8515` vs `0.8436`), but **honestly trails `Sym-All12`** on `HERB 3A` (`0.2236` vs `0.2537`) & `HippoCamp` (`0.6212` vs `0.6584`) once unified to `v4.2.1` (`L=32`, `0.85` clamp). **Dual-LID** beats `Sym-All12` on **4/4 corpora** (`MultiHop 0.8707`, `HippoCamp 0.6814`, `HERB 3A 0.2639`, `HERB 3B 0.3454`) with `0.0s` doc re-embedding. **Synergy** (`Sym-Top3 + v4.2.1 Pure-Dense`) reaches **`0.8801 ± 0.0051`** (`s42=0.8830`). |
| **Suite D: Specialist Domains (`EG2-271M` + `KURE`, fixed CSR)** | **1 MASSIVE WIN (`LegalBench`), 1 NEAR-TIE (`CoSQA-Unique`), 2 HONEST LOSSES (`FiQA`, `NFCorpus`)** | **`LegalBench-RAG` (18.3k)**: **HT-MEM Pure-Dense `0.7000`** / **Dual `0.6991`** (`4.65%` act, `3.29ms`) crushes `Query-LoRA` & `Sup-Hybrid` (`0.6463`, **`+5.37%p, p=0.0001`**). **`CoSQA-Unique` (6.7k, 0% dup)**: `HT-MEM Pure-Dense 0.8001` (`8.5%` act) beats `Frozen Dense 0.7841` (`+1.60%p`) and trails `Query-LoRA 0.8122` by `-1.21%p` (`p=0.224`). **`FiQA` (57.6k)**: **`Sup-Hybrid 0.4159` (`11.67ms`) beats `HT-MEM Dual 0.3722` (`5.41ms`, `2.16×` faster idx, `p=0.0001`)**. **`NFCorpus` (3.6k, 38.2 scattered golds/q)**: **`Sup-Hybrid 0.3820` (`1.10ms`) beats `HT-MEM Pure 0.3334` (`2.56ms, p=0.0001`)**. |
| **Suite E: `LIMIT-full` 3-Seed Unmasked Rank Audit (Zero SPLADE)** | **UNMASKED THEOREM 1 WIN at `d=128`; HONEST FULL-DIM LOSS at `d=384`** | **`d=128` (rank-bottlenecked)**: **HT-MEM Pure-Dense** achieves **UNMASKED `HardRank = 150.0 > 128`**, **`EffRank = 60.9 ± 3.7`** (`2.38×` QL111 `25.6`, `3.19×` QL389 `19.1`, `1.57×` Poly-32 `38.9`), and **`R@10 = 0.1111`** (`p=0.0040–0.0172` vs ALL baselines; `R@2` `+0.003–0.009` non-sig `p=0.34–0.75`). **`d=384` (unbottlenecked)**: **`QLoRA 389K` (`0.1252`)**, **`Poly-32` (`0.1212`)**, and **`QLoRA 111K` (`0.1210`)** beat `HT-MEM` (`0.0987–0.1016`, `p=0.16–0.27`). |
| **CPU 4-Thread E2E Latency Truth (All Dual/Hybrid Methods)** | **HONEST BOTTLENECK DISCLOSURE** | On 4-thread CPU, `KURE-Sparse-nano` query encoding takes **`135–801 ms/q`** (`291.1 ms` on `HERB 3A`, `800.8 ms` on `MultiHop`, `145–488 ms` on Suite D), vs. **`10.9–24.1 ms`** for `bge-small` and **`66.1–103.8 ms`** for `EG2-271M`. Thus **every** KURE-Sparse dual/hybrid method is CPU-E2E dominated by sparse query encoding unless dense+sparse encoders run on GPU/NPU or a lighter lexical encoder is used; **Pure-Dense `HT-MEM v4.2.1`** remains truly fast end-to-end (`17.4 ms` on `HERB 3A`, `107.1 ms` on `LegalBench-RAG`). |

---

## 3. Suite A: Fair 5-Seed Killer-Baseline Showdown (`seeds = 42..46`, `bge-small-en-v1.5`)

All CPU 1-query latencies (`idx_1q_ms`) were timed with an identical `batch_size=1` loop (`torch.set_num_threads(4)`, warmup + 50 queries). `e2e_1q_ms` adds sequential CPU 4-thread query encoder time (`bge-small` + `KURE-Sparse-nano` if dual/hybrid); `e2e_par` assumes parallel dense + sparse encoding (`max(enc_dn, enc_sp) + idx`).

### 3.1 `HERB 3A` (`38,540` docs, `514 / 90 / 211` queries, `0%` product overlap)
- **CSR Inverted-Index Verification**: `max_diff(CSR@CSR, dense) = 1.53e-5`
- **CPU 4T Query Encoders**: `bge-small = 14.50 ms`, `KURE-Sparse-nano = 291.11 ms`

| Method | Params | Act % | nDCG@10 (5-seed) | MRR@10 | R@10 | R@20 | `idx_1q` | `e2e_1q` (`par`) | `p` vs Dual-LID | `p` vs Pure-Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan | 0 | 100.0% | `0.1314 ± 0.0000` | 0.2376 | 0.0238 | 0.0337 | 1.95 ms | 16.45 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Frozen KURE-Sparse Full-Scan (Fixed CSR) | 0 | 100.0% | `0.1440 ± 0.0000` | 0.2917 | 0.0259 | 0.0348 | **3.11 ms** | 294.23 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Frozen Hybrid Full-Scan (Fixed CSR, val-cal) | 0 | 100.0% | `0.1440 ± 0.0000` | 0.2917 | 0.0259 | 0.0348 | **6.49 ms** | 312.10 (297.60) | `0.0001` (5/5) | `0.0001` (5/5) |
| Matched Query-LoRA (top3, r=12) | 110,593 | 100.0% | `0.1616 ± 0.0105` | 0.2496 | 0.0255 | 0.0521 | 1.95 ms | 16.45 ms | `0.0001` (5/5) | `0.0002` (5/5) |
| Supervised Hybrid (QLoRA 111K + KURE) | 110,593 | 100.0% | `0.1680 ± 0.0116` | 0.2517 | 0.0274 | 0.0548 | 6.45 ms | 312.06 (297.56) | `0.0001` (5/5) | `0.0004` (5/5) |
| **Param-Matched Query-LoRA (top6, r=21)** | **387,073** | 100.0% | `0.1791 ± 0.0128` | 0.2792 | 0.0296 | 0.0592 | 1.95 ms | 16.45 ms | `0.0001` (5/5) | `0.0028` (5/5) |
| **Supervised Hybrid (QLoRA 389K + KURE)** | **387,073** | 100.0% | `0.1842 ± 0.0104` | 0.2867 | 0.0304 | 0.0618 | 6.37 ms | 311.98 (297.49) | `0.0001` (5/5) | `0.0104` (5/5) |
| **Fair Corpus-Reg Search-Adaptor (ACL'24)** | 198,018 | 100.0% | `0.1975 ± 0.0088` | 0.3284 | 0.0415 | 0.0753 | 2.43 ms | 16.93 ms | `0.0001` (5/5) | `0.0558` (4/5) |
| Fair Symmetric ReTreever-CA D=7 | 375,168 | 100.0% | `0.0758 ± 0.0096` | 0.1593 | 0.0151 | 0.0251 | 5.85 ms | 20.35 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Fair Symmetric ReTreever-CA D=7 + TieBreak | 375,168 | 100.0% | `0.1448 ± 0.0661` | 0.2648 | 0.0289 | 0.0460 | 14.85 ms | 29.35 ms | `0.0001` (5/5) | `0.0001` (4/5) |
| Poly-Encoder m=32 (100% Full-Scan) | 321,027 | 100.0% | `0.2306 ± 0.0135` | 0.3539 | 0.0442 | 0.0714 | 12.31 ms | 26.81 ms | **`0.0132` (5/5)** | `0.5752` (2/5 tie) |
| Two-Stage: Frozen Dense Top-870 -> Poly-32 | 321,027 | 2.26% | `0.1805 ± 0.0110` | 0.3140 | 0.0397 | 0.0600 | 7.02 ms | 25.14 (21.51) | `0.0001` (5/5) | `0.0040` (5/5) |
| **Two-Stage: QLoRA 111K Top-870 -> Poly-32** | 431,620 | 2.26% | `0.2197 ± 0.0077` | 0.3258 | 0.0423 | 0.0691 | 6.55 ms | 24.67 (21.05) | **`0.0012` (5/5)** | `0.6384` (4/5 tie) |
| Two-Stage: Poly-32 Self-CLS Top-870 -> Poly-32 | 321,027 | 2.26% | `0.2295 ± 0.0099` | 0.3513 | 0.0446 | 0.0725 | 6.65 ms | 21.15 ms | **`0.0116` (5/5)** | `0.6518` (1/5 tie) |
| **HT-MEM v4.2.1 Pure-Dense (`auto`, `own_leaf=F`)** | **388,715** | **2.30%** | **`0.2247 ± 0.0194`** | **0.3578** | **0.0540** | **0.0824** | **2.88 ms** | **17.38 ms** | `0.0002` (1/5) | — |
| *Ablation*: HT-MEM v4.2.1 Pure-Dense (`own_leaf=T`) | 388,715 | 2.31% | `0.1971 ± 0.0189` | 0.3189 | 0.0452 | 0.0741 | 2.85 ms | 17.35 ms | `0.0001` (5/5) | **`0.0010` (0/5)** |
| HT-MEM v4.1 Dual-LID 0.50 (`bal_kmeans`) | 398,247 | 2.31% | `0.2359 ± 0.0051` | 0.3889 | 0.0489 | 0.0806 | 4.57 ms | 310.18 (295.68) | **`0.0001` (5/5)** | — |
| **HT-MEM v4.2.1 Dual-LID 0.50 (`auto` -> `emeans`)** | **398,247** | **2.30%** | **`0.2575 ± 0.0114`** | **0.4225** | **0.0548** | **0.0892** | **4.15 ms** | 309.77 (295.27) | — | `0.0002` (4/5) |
| **HT-MEM v4.2.1 Dual Res0.25 (`auto` -> `emeans`)** | **398,247** | **2.30%** | **`0.2599 ± 0.0078`** | **0.4243** | **0.0547** | **0.0883** | **4.11 ms** | 309.73 (295.23) | `0.5410` (3/5) | `0.0002` (4/5) |

**Key Takeaways on `HERB 3A`**:
- **Unconfounded `v4.1 -> v4.2.1` partitioner scalpel proof**: Identical `Local-IDF-Lift 0.50` scalpel, differing **only** in `balanced_kmeans` (`0.2359 ± 0.0051`) vs. `emeans_softband` (`0.2575 ± 0.0114`), delivers **`+2.16%p` (`5/5` seeds, `p = 0.0001`)**.
- **Fair Search-Adaptor & Fair Symmetric ReTreever-CA**: Adding corpus recovery loss `L_rec` + lower `lr` + bounded `alpha <= 0.5` completely cured Track 16's `Search-Adaptor` collapse (`0.1041 -> 0.1975`), making it a strong baseline that beats `Query-LoRA 389K` (`0.1791`). By contrast, even with symmetric tied projections (`q_split_w == d_split_w`), `ReTreever-CA D=7` still fails on 0%-overlap products (`0.0758`; `+TieBreak: 0.1448 ± 0.0661`), confirming that learned axis splits over unseen products collapse without content-addressed prototypes.
- **`own_leaf_neg_scoring=True` Ablation (Dual Archive)**: On our initial 5-seed `HERB 3A` run with `own_leaf_neg_scoring=True`, Dual models also degraded sharply: `v4.1 Dual-LID 0.1954 ± 0.0156`, `v4.2.1 Dual-LID 0.2185 ± 0.0249` (`-3.90%p`), `v4.2.1 Dual-Res0.25 0.2080 ± 0.0124` (`-5.19%p`). Setting `own_leaf_neg_scoring=False` as default restored full generalization across all variants.

### 3.2 `MultiHop-RAG` (`609` docs, `750 / 132 / 265` queries) — Honest Small-Corpus Boundary
- **CSR Inverted-Index Verification**: `max_diff = 3.05e-5`
- **CPU 4T Query Encoders**: `bge-small = 24.06 ms`, `KURE-Sparse-nano = 800.79 ms`

| Method | Params | Act % | nDCG@10 (5-seed) | MRR@10 | AllGold@10 | `idx_1q` | `e2e_1q` (`par`) | `p` vs Dual-LID | `p` vs Pure-Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan | 0 | 100.0% | `0.6292 ± 0.0000` | 0.7253 | 0.4604 | 0.03 ms | 24.10 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Frozen KURE-Sparse Full-Scan (Fixed CSR) | 0 | 100.0% | `0.6577 ± 0.0000` | 0.7600 | 0.4906 | 0.15 ms | 800.94 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Frozen Hybrid Full-Scan (Fixed CSR) | 0 | 100.0% | `0.6812 ± 0.0000` | 0.7703 | 0.5283 | 0.33 ms | 825.19 (801.13) | `0.0001` (5/5) | `0.0001` (5/5) |
| Matched Query-LoRA (111K) | 110,593 | 100.0% | `0.8038 ± 0.0013` | 0.8917 | 0.7555 | 0.03 ms | 24.09 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Supervised Hybrid (QLoRA 111K + KURE) | 110,593 | 100.0% | `0.8055 ± 0.0035` | 0.8773 | 0.7864 | 0.37 ms | 825.23 (801.17) | `0.0001` (5/5) | `0.0001` (5/5) |
| Param-Matched Query-LoRA (389K) | 387,073 | 100.0% | `0.8350 ± 0.0042` | 0.9318 | 0.7781 | 0.03 ms | 24.09 ms | `0.0001` (5/5) | `0.0798` (4/5) |
| Supervised Hybrid (QLoRA 389K + KURE) | 387,073 | 100.0% | `0.8374 ± 0.0023` | 0.9180 | 0.8091 | 0.39 ms | 825.25 (801.19) | `0.0001` (5/5) | `0.1754` (4/5) |
| **Fair Corpus-Reg Search-Adaptor (ACL'24)** | 198,018 | 100.0% | **`0.8778 ± 0.0028`** | **0.9409** | **0.8475** | **0.18 ms** | **24.24 ms** | `0.1428` (0/5) | **`0.0001` (0/5)** |
| Fair Symmetric ReTreever-CA D=7 | 375,168 | 100.0% | `0.7730 ± 0.0061` | 0.8362 | 0.7374 | 0.74 ms | 24.81 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| Fair Symmetric ReTreever-CA D=7 + TieBreak | 375,168 | 100.0% | `0.8161 ± 0.0061` | 0.8799 | 0.7902 | 0.84 ms | 24.90 ms | `0.0001` (5/5) | `0.0001` (5/5) |
| **Poly-Encoder m=32 (100% Full-Scan)** | 321,027 | 100.0% | **`0.8791 ± 0.0027`** | 0.9389 | 0.8468 | **0.55 ms** | **24.61 ms** | `0.1108` (0/5) | **`0.0001` (0/5)** |
| **Two-Stage: QLoRA 111K Top-180 -> Poly-32** | 431,620 | 29.56% | **`0.8791 ± 0.0027`** | 0.9389 | 0.8468 | 1.33 ms | 31.41 (25.39) | `0.1108` (0/5) | **`0.0001` (0/5)** |
| HT-MEM v4.2.1 Pure-Dense (`own_leaf=F`) | 388,715 | 29.85% | `0.8504 ± 0.0080` | 0.9209 | 0.8023 | 2.26 ms | 26.32 ms | `0.0014` (0/5) | — |
| HT-MEM v4.2.1 Pure-Dense (`own_leaf=T`) | 388,715 | 29.89% | `0.8530 ± 0.0104` | 0.9226 | 0.8075 | 2.34 ms | 26.40 ms | `0.0076` (1/5) | `0.3774` (2/5) |
| HT-MEM v4.2.1 Dual-LID 0.50 (`bal_kmeans`) | 398,247 | 29.90% | `0.8698 ± 0.0071` | 0.9387 | 0.8438 | 3.09 ms | 827.95 (803.88) | — | `0.0014` (5/5) |
| HT-MEM v4.2.1 Dual Res0.25 (`bal_kmeans`) | 398,247 | 29.91% | `0.8683 ± 0.0059` | 0.9355 | 0.8453 | 2.90 ms | 827.76 (803.69) | `0.3672` (2/5) | `0.0018` (5/5) |

**Honest Small-Corpus Finding**: When `N = 609`, full-scan `Poly-32` (`0.55 ms`) and `Fair Search-Adaptor` (`0.18 ms`) are both faster and more accurate (`0.8791 / 0.8778`) than `HT-MEM Pure-Dense` (`0.8504, 2.26 ms, p = 0.0001`), and statistically tie `HT-MEM Dual-LID` (`0.8698, p = 0.11–0.14`) without needing sparse query encoding (`800.8 ms` on CPU). Tree routing pays off at `>= 15k–50k+` documents, not `N = 609`.

---

## 4. Suite B: Fair 5-Seed `HERB T1 -> T2 -> T3` Continual Stream (`seeds = 42..46`, Pure-Dense, Zero Retraining)

Disjoint 3-stage corporate stream (`T1`: 14 products, `17,956` docs, `237/55/73` q -> `T2`: +8 unseen products, `+9,764` docs, `239` test q -> `T3`: +8 unseen products, `+10,820` docs, `211` test q; total `38,540` docs; `0%` overlap; **zero retraining after Stage 1**; CPU 4T `bge-small = 14.03 ms`).

| Method (Pure-Dense, Zero Retrain) | Params | S1 `T1` | S3 `T1` (`Δ S1->S3`) | S3 `T2` | S3 `T3` | **S3 Macro (5-seed)** | Act % | `idx_1q` | `e2e_1q` | `p` vs Disjoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan | 0 | 0.1862 | 0.1796 (`-0.0065`) | 0.1273 | 0.1314 | `0.1461 ± 0.0000` | 100.0% | 1.92 ms | 15.96 ms | `0.0001` |
| Matched Query-LoRA (111K) | 110,593 | 0.2748 | 0.2736 (`-0.0012`) | 0.2496 | 0.1673 | `0.2302 ± 0.0068` | 100.0% | 1.94 ms | 15.97 ms | `0.0001` |
| Param-Matched Query-LoRA (389K) | 387,073 | 0.2981 | 0.2969 (`-0.0012`) | 0.2533 | 0.1815 | `0.2439 ± 0.0166` | 100.0% | 1.93 ms | 15.96 ms | `0.0026` |
| Fair Corpus-Reg Search-Adaptor (ACL'24) | 198,018 | 0.3419 | 0.3395 (`-0.0024`) | 0.2776 | 0.1891 | `0.2687 ± 0.0124` | 100.0% | 2.39 ms | 16.43 ms | `0.2458` (tie) |
| Fair Symmetric ReTreever-CA D=7 | 375,168 | 0.2926 | 0.2891 (`-0.0035`) | 0.0595 | 0.0528 | `0.1338 ± 0.0100` | 100.0% | 7.22 ms | 21.25 ms | `0.0001` |
| Fair Symmetric ReTreever-CA + TieBreak | 375,168 | 0.3233 | 0.3197 (`-0.0037`) | 0.1942 | 0.1535 | `0.2224 ± 0.0476` | 100.0% | 7.22 ms | 21.25 ms | `0.0001` |
| **Poly-Encoder m=32 (100% Full-Scan)** | 321,027 | **0.3573** | **0.3552 (`-0.0021`)** | **0.3433** | **0.2604** | **`0.3196 ± 0.0038`** | 100.0% | 12.25 ms | 26.28 ms | **`0.0001` (L)** |
| **Two-Stage: QLoRA 111K Top-870 -> Poly-32** | 431,620 | 0.3366 | 0.3342 (`-0.0024`) | 0.3294 | 0.2500 | **`0.3045 ± 0.0025`** | 2.26% | 7.36 ms | 24.90 ms | **`0.0001` (L)** |
| **HT-MEM v4.2.1 Online Dynamic Staged** | **388,715** | 0.3059 | 0.3028 (`-0.0031`) | 0.2904 | 0.1984 | `0.2639 ± 0.0409` | **2.18%** | **3.13 ms** | **17.16 ms** | `0.0742` |
| **HT-MEM v4.2.1 Disjoint Dynamic** | **388,715** | 0.3059 | 0.3021 (`-0.0038`) | 0.3020 | 0.2024 | `0.2688 ± 0.0279` | **2.30%** | **2.75 ms** | **16.78 ms** | — |

### 4.1 Online Dynamic Staging Buffer (`stage_novel_docs=True`) Structural Audit at Stage 3

| HT-MEM Continual Mode | S3 Branches | S3 Leaves | `T1` Root Proto Drift | `T1` Branch Summary Drift | `T1` Leaf Centroid Drift | `T1`-Scoped nDCG Max Diff | Union `T1` `Δ S1->S3` | Root Miss `T1 / T2 / T3` | Insert Time (S2 / S3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Previous Track 16 Online (No Staging)* | `33` | `2,967` | `0.000000` | `0.000000` | `> 0.50` | `0.0124` | `-0.0040` | `0.0 / 0.1 / 0.6%` | — |
| **NEW `v4.2.1` Online Dynamic Staged (100% Unlabeled)** | **`33.0`** | **`1,459.4`** (`-50.8%`!) | **`0.000000`** | **`0.000000`** | `0.57510` *(honest residual)* | **`0.00195`** (`-6.4×`!) | **`-0.0031`** | **`0.00 / 0.08 / 0.57%`** | `1.76s / 2.33s` |
| **`v4.2.1` Disjoint Dynamic (Batch-Scoped)** | **`33.0`** | **`1,395.4`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** (`scDiff 2.1e-7`) | `-0.0038` | **`0.00 / 0.00 / 0.00%`** | `0.83s / 0.96s` |

**Brutally Honest Analysis of Suite B**:
1. **Honest loss to `Poly-32` and `Two-Stage Poly-32`**: Track 16 omitted `Poly-Encoder m=32` from the continual stream. Adding it back reveals that on Pure-Dense zero-retrain continual streaming, `Poly-32 (0.3196)` and `Two-Stage QLoRA->Poly-32 (0.3045)` outperform `HT-MEM v4.2.1` (`0.2688 / 0.2639`, `p = 0.0001`) on accuracy because `Poly-32`'s cross-attention operates directly over raw frozen document vectors without leaf-boundary pruning, while `HT-MEM` holds a **`4.45×` index latency advantage** over `Poly-32` (`2.75 ms` vs. `12.25 ms`) and **`2.68×`** over `Two-Stage` (`7.36 ms`).
2. **Honest staging-buffer behavior**: The new 100%-unlabeled staging buffer (`stage_novel_docs=True`) halved Stage 3 leaf bloat (`2,967 -> 1,459.4` leaves, matching Disjoint's `1,395.4`) and reduced `T1`-scoped nDCG drift `6.4×` (`0.0124 -> 0.00195`), with exact `0.000000` root-prototype and branch-summary drift. However, we honestly report that `683` T2 docs and `1,325` T3 docs (out of `20,584` new docs) had high cosine similarity above the novelty threshold and were routed into existing `T1` leaves, causing residual `t1_leaf_centroid_max_drift = 0.57510` on those specific updated leaves (whereas `Disjoint Dynamic` achieves literal `0.000000` everywhere). We also distinguish **exact `T1`-scoped invariance (`0.000000` Disjoint / `0.00195` Staged)** from **union-corpus `T1` delta `S1->S3` (`-0.0031` to `-0.0038`, comparable to `Poly-32`'s `-0.0021` due to distractor interference from `+20.6k` new docs)**.

---

## 5. Suite C: Unified `Sym-LoRA` vs. Actual Fixed `HT-MEM v4.2.1` (`bge-small`, 3 Seeds `42..44` + Exact Seed-42 Match)

Every dataset was verified to match Track 12's exact splits to 0 floating-point error (`|Frozen_Dense_T17 - Frozen_Dense_T12| == 0.00e+00` on all 4 corpora). Legacy Track 2 results are fully replaced by actual fixed **`HT-MEM v4.2.1` (`max_leaf_docs=32`, `partitioner="auto"`, `0.85` clamp, `own_leaf_neg_scoring=False`)**.

| Corpus (`Docs`, `FD diff=0.00`) | Query-Only LoRA (T12 s42) | `Sym-Top3` (Re-Emb) | `Sym-All12` (Re-Emb, 664K) | `Sym-All12` Stale Frozen Docs | **ACTUAL `v4.2.1` Pure-Dense (3-seed / `s42`, `0s` Re-Emb)** | **ACTUAL `v4.2.1` Dual-LID (3-seed / `s42`, `0s` Re-Emb)** | Act % | `idx_1q` (Pure / Dual) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG (`609`)** | 0.8046 | 0.8395 (`2.3s`) | 0.8436 (`3.0s`) | 0.6995 | **`0.8515 ± 0.0102` (`0.8581`)** | **`0.8707 ± 0.0044` (`0.8725`)** | 29.8% | `2.28 / 2.83 ms` |
| **HippoCamp (`1,532`)** | 0.6152 | 0.6321 (`5.9s`) | **0.6584** (`7.5s`) | 0.5814 | `0.6212 ± 0.0154` (`0.6331`) *(honest trail)* | **`0.6814 ± 0.0201` (`0.6740`)** | 20.0% | `2.37 / 3.03 ms` |
| **HERB 3A (`38.5k`, 0% ovl)** | 0.1572 | 0.2298 (`19.3s`) | **0.2537** (`27.7s`) | 0.1472 | `0.2236 ± 0.0076` (`0.2199`) *(honest trail)* | **`0.2639 ± 0.0063` (`0.2645`)** | 2.30% | `2.92 / 4.23 ms` |
| **HERB 3B (`38.5k`, 30 prod)** | 0.2676 | 0.2658 (`21.4s`) | 0.3032 (`23.7s`) | 0.1807 | **`0.3436 ± 0.0066` (`0.3492`)** | **`0.3454 ± 0.0029` (`0.3467`)** | 2.30% | `2.94 / 4.18 ms` |

- **Orthogonal Synergy Verified (`MultiHop-RAG`, `Sym-Top3` Re-Embedded Docs + Actual `HT-MEM v4.2.1 Pure-Dense`)**:
  - `Sym-Top3 Full-Scan` (verified exact): `0.8395`
  - **`Sym-Top3 + HT-MEM v4.2.1 Pure-Dense`**: **`0.8801 ± 0.0051` (`seed 42 = 0.8830`, `AllGold@10 = 0.8629 [s42: 0.8755]`, `MRR@10 = 0.9321`, `27.4%` active, `idx = 2.13 ms`, `e2e = 25.64 ms`)** — beating Track 12's legacy synergy (`0.8765`) and lifting `Sym-Top3` by **`+4.06%p`**!
- **Honest Disclosure**: Track 12's previous `0.2579` Pure-Dense score on `HERB 3A` came from the legacy Track 2 model (`max_leaf_docs=48`, unbounded residual). Unified **`v4.2.1` Pure-Dense** (`L=32`, `0.85` clamp) scores `0.2236 ± 0.0076` on `HERB 3A` (`-3.01%p` behind `Sym-All12 0.2537`), whereas **`v4.2.1` Dual-LID** reaches **`0.2639 ± 0.0063`**, beating `Sym-All12` on **all 4/4 corpora** without re-embedding a single document (`Sym-All12` collapses to `0.1472–0.1807` if documents are not re-embedded).

---

## 6. Suite D: Specialist Domains (`EG2-271M` + `KURE-Sparse-nano`, Fixed `.tocsr()`, `seed = 42`)

All 4 domains use `google/embeddinggemma-2` (`271M` text-only, `dim=768`) + `nlpai-lab/KURE-Sparse-nano` with fixed `CSR @ CSR` inverted index (`max_diff <= 4.58e-5`) and `bs=1` 4-thread CPU timing. We report **both** standard `v4.2.1` (`lr_tree=2e-3`) and an explicit `EG2Safe` ablation (`zero_gate_init=True, lr_tree=3e-4, anchor_weight=0.30`), plus deduplicated **`CoSQA-Unique` (`6,665` unique code snippets, `swing = 0.0000`)**.

### 6.1 Main Specialist Domain Comparison (`nDCG@10`, `MRR@10`, `Active %`, `idx_1q_ms`, `e2e_1q_ms`)

| Domain (`Docs`, `CSR diff`) | Method | Act % | nDCG@10 | MRR@10 | R@10 | `idx_1q` | `e2e_1q` (`par`) | `p` vs Sup-Hybrid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LegalBench-RAG** (`18,278`, `4.58e-5`, enc `103.8 / 488.5ms`) | Frozen Dense (100%) | 100.0% | 0.4328 | 0.3780 | 0.6781 | 1.67 ms | 105.48 ms | — |
| | Frozen Hybrid (100%, CSR) | 100.0% | 0.4395 | 0.3839 | 0.6825 | **3.82 ms** | 596.09 (492.28) | — |
| | Query-LoRA (100%) | 100.0% | 0.6463 | 0.6295 | 0.8327 | 1.65 ms | 105.46 ms | — |
| | Supervised Hybrid (QLoRA + KURE) | 100.0% | 0.6463 | 0.6295 | 0.8327 | 3.80 ms | 596.08 (492.26) | — |
| | **HT-MEM v4.2.1 Pure-Dense** | **4.65%** | **`0.7000`** | **0.6833** | 0.8794 | **3.29 ms** | **107.10 ms** | **`+0.0537 (p=0.0001)`** |
| | **HT-MEM v4.2.1 Dual (ValSel: LID)** | **4.64%** | **`0.6991`** | 0.6780 | **0.8827** | 4.67 ms | 596.94 (493.13) | **`+0.0527 (p=0.0001)`** |
| | *Ablation*: HT-MEM v4.2.1 Pure / Dual (`EG2Safe 3e-4`) | 4.65% | `0.5421 / 0.5518` | `0.489 / 0.499` | — | `3.23 / 4.60 ms` | — | `-0.104 / -0.095` |
| **FiQA** (`57,638`, `3.05e-5`, enc `74.8 / 180.3ms`) | Frozen Dense (100%) | 100.0% | 0.3131 | 0.3848 | 0.3699 | 5.53 ms | 80.31 ms | — |
| | Frozen KURE-Sparse (100%, CSR) | 100.0% | 0.3678 | 0.4414 | 0.4363 | **4.48 ms** | 184.81 ms | — |
| | Frozen Hybrid (100%, CSR) | 100.0% | 0.3827 | 0.4623 | 0.4483 | **11.88 ms** | 266.99 (192.21) | — |
| | Query-LoRA (100%) | 100.0% | 0.3601 | 0.4233 | 0.4392 | 5.44 ms | 80.22 ms | — |
| | **Supervised Hybrid (QLoRA + KURE)** | 100.0% | **`0.4159`** | **0.4930** | **0.4832** | 11.67 ms | 266.78 (192.00) | — |
| | HT-MEM v4.2.1 Pure-Dense *(honest loss)* | **2.17%** | `0.3114` | 0.3852 | 0.3698 | **3.81 ms** | **78.59 ms** | `-0.1046 (p=0.0001)` |
| | HT-MEM v4.2.1 Dual (ValSel: Res0.25 / LID) *(honest loss)* | **2.17%** | `0.3712` (`0.3722`) | 0.4547 | 0.4255 | **5.47 ms** (`5.41`) | 260.58 (185.80) | `-0.0447 (p=0.0001)` |
| | *Ablation*: HT-MEM v4.2.1 Pure / Dual (`EG2Safe 3e-4`) | 2.17% | `0.3151 / 0.3670` | `0.388 / 0.455` | — | `3.83 / 5.46 ms` | — | `-0.101 / -0.049` |
| **NFCorpus** (`3,633`, `2.29e-5`, enc `66.1 / 145.1ms`) | Frozen Dense (100%) | 100.0% | 0.3692 | 0.5652 | 0.1858 | **0.09 ms** | 66.21 ms | — |
| | Frozen Hybrid (100%, CSR) | 100.0% | 0.3768 | 0.5792 | 0.1873 | **0.81 ms** | 212.04 (145.92) | — |
| | Query-LoRA (100%) | 100.0% | 0.3764 | 0.5668 | 0.1942 | **0.09 ms** | **66.20 ms** | — |
| | **Supervised Hybrid (QLoRA + KURE)** | 100.0% | **`0.3820`** | **0.5866** | **0.1954** | 1.10 ms | 212.34 (146.22) | — |
| | HT-MEM v4.2.1 Pure-Dense *(honest boundary)* | 18.94% | `0.3334` (`EG2Safe 0.3355`) | 0.5374 | 0.1602 | 2.56 ms | 68.67 ms | `-0.0485 (p=0.0001)` |
| | HT-MEM v4.2.1 Dual (ValSel: LID) *(honest boundary)* | 18.93% | `0.3121` (`EG2Safe 0.3089`) | 0.5166 | 0.1398 | 4.38 ms | 215.61 (149.50) | `-0.0699 (p=0.0001)` |
| **CoSQA-Unique** (`6,665` dedup, **`swing=0.0000`**, enc `67.4 / 135.0ms`) | Frozen Dense (100%) | 100.0% | 0.7841 | 0.7242 | 0.9660 | 0.45 ms | 67.81 ms | — |
| | Frozen KURE-Sparse (100%, CSR) | 100.0% | 0.4681 | 0.4008 | 0.6800 | 1.28 ms | 136.29 ms | — |
| | Frozen Hybrid (100%, CSR) | 100.0% | 0.7810 | 0.7204 | 0.9660 | 2.22 ms | 204.60 (137.24) | — |
| | **Query-LoRA (100%)** | 100.0% | **`0.8122`** | **0.7575** | **0.9780** | **0.44 ms** | **67.80 ms** | — |
| | **Supervised Hybrid (QLoRA + KURE)** | 100.0% | **`0.8122`** | **0.7575** | **0.9780** | 2.32 ms | 204.70 (137.33) | — |
| | **HT-MEM v4.2.1 Pure-Dense** | **8.50%** | **`0.8001`** *(+1.60%p > FD)* | 0.7505 | 0.9500 | 2.48 ms | 69.85 ms | `-0.0121 (p=0.2240)` |
| | HT-MEM v4.2.1 Dual (ValSel: LID) | 8.51% | `0.7866` (`Res: 0.7860`) | 0.7339 | 0.9480 | 3.63 ms | 206.01 (138.65) | `-0.0256 (p=0.0082)` |
| *Raw `CoIR/CoSQA` (`20,604` docs, **CONFOUNDED `swing=0.3169–0.3426`**)* | Frozen Dense / QLoRA / Sup-Hybrid (argpartition) | 100.0% | `0.4557 / 0.4823 / 0.4843` | `0.361 / 0.381 / 0.382` | — | `1.84 / 1.83 / 6.21` | — | *(tie-break confounded)* |
| | HT-MEM v4.2.1 Pure / Dual (CUDA `topk` asc-bias) | 4.18% | `0.3616 / 0.3732` (`LID 0.3795`) | `0.252 / 0.269` | — | `2.97 / 4.51 ms` | — | *(same tree: CPU 0.4418 vs CUDA 0.3461!)* |

### 6.2 Why `HT-MEM` Wins Big on `LegalBench-RAG` (`+5.37%p`) vs. Trails `Sup-Hybrid` on `FiQA` & `NFCorpus`
- **`LegalBench-RAG` (`+5.37%p, p = 0.0001`)**: Legal contract clauses cluster tightly by contract type & obligation structure; `HT-MEM`'s tree prototypes act as clause-type specialists (`0.7000` Pure-Dense at `4.65%` active vs. `0.6463` Query-LoRA/Sup-Hybrid).
- **`FiQA` (`57.6k`, honest loss `-4.47%p` to `Sup-Hybrid`)**: Open-domain personal finance Q&A passages do not cluster cleanly in frozen `EG2` geometry (`Cold Dense = 0.2856 < Frozen Dense 0.3131`). With fixed CSR inverted index, `Supervised Hybrid (Query-LoRA + KURE)` hits **`0.4159`** (`11.67 ms`) — beating `HT-MEM v4.2.1 Dual` (`0.3722`, `5.41 ms`, **`2.16×` faster index**) and even exceeding Track 11's tuned `0.4014`.
- **`NFCorpus` (`3.6k`, honest boundary)**: With `38.2` scattered positive biomedical abstracts per query on a tiny `3,633`-doc corpus, pruning to `18.9%` active drops scattered golds and is slower than a `0.09 ms` flat dot product.
- **`CoIR/CoSQA` Tie-Breaking Discovery**: Raw `CoSQA` has `67.7%` duplicate embeddings (`6,665` unique out of `20,604`; `84.8%` of docs in duplicate clusters), causing a `+31.7–34.3%p` tie-break swing. On clean deduplicated `CoSQA-Unique` (`swing = 0.0000`), `HT-MEM Pure-Dense` beats Frozen Dense (`0.8001` vs. `0.7841`, `p = 0.16`) at `8.5%` active and statistically ties `Query-LoRA` (`0.8122`, `p = 0.224`).

---

## 7. Suite E: `LIMIT-full` 3-Seed Unmasked Rank Audit (`seeds = 42, 43, 44`, `bge-small`, Pure-Dense, Zero SPLADE)

Dataset: official `orionweller/LIMIT` (`50,000` docs, `700 / 150 / 150` queries, `0/150` pair overlap, `LEAKAGE=0`, CPU 4T `bge-small = 10.91 ms`).  
**Strict Unmasked Rank Rule**: `HardRank` (`sv > 1e-4 * sv[0]`) and `EffRank` (`exp(H(sv / sum(sv)))`) are **NEVER** computed on `-1e8` beam-masked matrices. For `HT-MEM`, rank metrics are computed **exclusively** on the **unmasked `100% leaves` full-partition score matrix**.

### 7.1 Bottlenecked Regime: `d = 128` (Corpus PCA — Linear Barrier `HardRank <= 128 < n_test = 150`)

| Method (Pure-Dense, Zero SPLADE) | Params | Act % (`goldInBeam`) | R@2 (3-seed) | **R@10 (3-seed)** | **nDCG@10 (3-seed)** | `idx_1q` | `e2e_1q` | **Unmasked `HardRank`** | **Unmasked `EffRank`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan | 0 | 100.0% | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | 0.87 ms | 11.77 ms | `128.0` | `82.2` |
| Matched Query-LoRA (111K) | 159,745 | 100.0% | `0.0211 ± 0.0038` | `0.0611 ± 0.0069` | `0.0426 ± 0.0027` | 0.88 ms | 11.78 ms | `128.0` | `25.6 ± 5.5` |
| **Param-Matched Query-LoRA (389K)** | **436,225** | 100.0% | `0.0189 ± 0.0038` | `0.0578 ± 0.0051` | `0.0380 ± 0.0018` | 0.87 ms | 11.78 ms | `128.0` | `19.1 ± 15.0` |
| Poly-Encoder m=32 (100% Full-Scan) | 288,259 | 100.0% | `0.0244 ± 0.0051` | `0.0656 ± 0.0038` | `0.0469 ± 0.0027` | 6.95 ms | 17.86 ms | `128.0` | `38.9 ± 0.3` |
| HT-MEM v4.2.1 (`1.4%` default leaves) | 252,523 | 1.97% (`0.154`) | `0.0278 ± 0.0158` | `0.0744 ± 0.0255` | `0.0505 ± 0.0205` | 1.90 ms | 12.81 ms | *(omitted: masked)* | *(omitted: masked)* |
| **HT-MEM v4.2.1 (`5%` leaves)** | 252,523 | 6.25% (`0.288`) | `0.0278 ± 0.0102` | **`0.1022 ± 0.0310`** | `0.0633 ± 0.0191` | **2.23 ms** | **13.13 ms** | *(omitted: masked)* | *(omitted: masked)* |
| HT-MEM v4.2.1 (`10%` leaves) | 252,523 | 12.16% (`0.414`) | `0.0278 ± 0.0069` | `0.1056 ± 0.0267` | `0.0650 ± 0.0155` | 2.65 ms | 13.56 ms | *(omitted: masked)* | *(omitted: masked)* |
| **HT-MEM v4.2.1 (`25%` leaves)** | 252,523 | 28.80% (`0.660`) | `0.0267 ± 0.0033` | **`0.1111 ± 0.0315`** | **`0.0668 ± 0.0146`** | 4.27 ms | 15.18 ms | *(omitted: masked)* | *(omitted: masked)* |
| **HT-MEM v4.2.1 (`100%` UNMASKED)** | 252,523 | 100.0% (`1.000`) | **`0.0278 ± 0.0038`** | **`0.1111 ± 0.0315`** | **`0.0668 ± 0.0147`** | 14.50 ms | 25.41 ms | **`150.0` (`> 128`, 3/3)** | **`60.9 ± 3.7`** |

- **Pooled 3-seed paired bootstrap (`n_boot = 10,000`) for `HT-MEM 100% UNMASKED` (and `25%` leaves) at `d = 128`**:
  - vs. `Frozen Dense`: `R@2 +0.0278 (p=0.0001)`, `R@10 +0.1111 (p=0.0001)`, `nDCG@10 +0.0668 (p=0.0001)`
  - vs. `Query-LoRA 111K`: `R@2 +0.0067 (p=0.523, ns)`, **`R@10 +0.0500 (p=0.0050)`**, `nDCG@10 +0.0242 (p=0.0674)`
  - vs. `Param-Matched Query-LoRA 389K`: `R@2 +0.0089 (p=0.343, ns)`, **`R@10 +0.0533 (p=0.0040)`**, **`nDCG@10 +0.0288 (p=0.0244)`**
  - vs. `Poly-Encoder m=32`: `R@2 +0.0033 (p=0.751, ns)`, **`R@10 +0.0456 (p=0.0162)`**, `nDCG@10 +0.0199 (p=0.1616)`
- **Theorem 1 Verification**: Even strictly unmasked (`100% leaves`, zero `-1e8` masking), `HT-MEM` breaks the `d = 128` linear rank cap on **3/3 seeds** (`HardRank = 150.0`, `EffRank = 60.9` vs. `19.1–38.9` for all single-vector & Poly-32 baselines) and delivers statistically significant **`+4.6%p to +5.3%p` (`1.70×–1.92×`) `R@10` gains** (`p = 0.0040–0.0162`). (Honest caveat: `R@2` gaps at `n=150` are positive but not statistically significant.)

### 7.2 Unbottlenecked Full-Dim Regime: `d = 384` (Identity — `n_test = 150 < d = 384`) — Honest Loss

| Method (Pure-Dense, Zero SPLADE) | Params | Act % (`goldInBeam`) | R@2 (3-seed) | R@10 (3-seed) | nDCG@10 (3-seed) | `idx_1q` | `e2e_1q` | Unmasked `HardRank` | Unmasked `EffRank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense Full-Scan | 0 | 100.0% | `0.0000 ± 0.0000` | `0.0033 ± 0.0000` | `0.0014 ± 0.0000` | 2.54 ms | 13.44 ms | 150.0 | 99.9 |
| Matched Query-LoRA (111K) | 110,593 | 100.0% | `0.0656 ± 0.0038` | `0.1867 ± 0.0033` | `0.1210 ± 0.0015` | 2.55 ms | 13.46 ms | 150.0 | 26.0 |
| **Param-Matched Query-LoRA (389K)** | **387,073** | 100.0% | `0.0711 ± 0.0077` | **`0.1889 ± 0.0038`** | **`0.1252 ± 0.0041`** | **2.55 ms** | **13.46 ms** | 150.0 | 34.3 |
| **Poly-Encoder m=32 (100% Full-Scan)** | 321,027 | 100.0% | **`0.0744 ± 0.0038`** | `0.1800 ± 0.0120` | `0.1212 ± 0.0029` | 15.60 ms | 26.51 ms | 150.0 | 36.0 |
| HT-MEM v4.2.1 (`1.4%` default leaves) | 388,715 | 1.97% (`0.213`) | `0.0500 ± 0.0133` | `0.1100 ± 0.0173` | `0.0800 ± 0.0176` | 2.38 ms | 13.29 ms | *(omitted: masked)* | *(omitted: masked)* |
| HT-MEM v4.2.1 (`5%` leaves) | 388,715 | 6.07% (`0.416`) | `0.0533 ± 0.0167` | `0.1411 ± 0.0214` | `0.0936 ± 0.0217` | 3.33 ms | 14.24 ms | *(omitted: masked)* | *(omitted: masked)* |
| HT-MEM v4.2.1 (`10%` leaves) | 388,715 | 11.90% (`0.601`) | `0.0556 ± 0.0150` | `0.1578 ± 0.0184` | `0.1016 ± 0.0176` | 4.87 ms | 15.78 ms | *(omitted: masked)* | *(omitted: masked)* |
| HT-MEM v4.2.1 (`25%` leaves) | 388,715 | 28.36% (`0.846`) | `0.0533 ± 0.0120` | `0.1533 ± 0.0153` | `0.0998 ± 0.0148` | 7.98 ms | 18.89 ms | *(omitted: masked)* | *(omitted: masked)* |
| HT-MEM v4.2.1 (`100%` UNMASKED) | 388,715 | 100.0% (`1.000`) | `0.0522 ± 0.0102` | `0.1511 ± 0.0158` | `0.0987 ± 0.0147` | 40.84 ms | 51.74 ms | 150.0 | **`63.2 ± 4.4`** |

**Honest Interpretation**: At full `d = 384` (where `d = 384 > n_test = 150`, so single-vector models are NOT yet rank-bottlenecked), `HT-MEM` still produces `1.8×–2.4×` higher unmasked `EffRank` (`63.2` vs. `26.0–36.0`), but **trails `Param-Matched Query-LoRA 389K` (`0.1252`) and `Poly-32` (`0.1212`) on synthetic uniform-attribute `LIMIT-full`** (`0.0987–0.1016`, non-sig `p = 0.16–0.27`). This sharpens Theorem 1's empirical scope: piecewise-linear leaf routing pays off specifically when corpus geometry is **clusterable** (`HERB`, `LegalBench`) or **rank-bottlenecked** (`d < n_combinations`).

---

## 8. Actionable Checklist to Sync `paper/main.tex` to 100% Ground Truth

1. **Retract inflated `.tocsc()` hybrid speedups**: Replace `20.4×` (`HERB 3A`) with **`1.56×`** (`4.15 ms` vs. `6.49 ms`), `17.2×` (`FiQA`) with **`2.17×`** (`5.47 ms` vs. `11.88 ms`), and report both `idx_1q_ms` and full CPU 4T `e2e_1q_ms` (explicitly noting the `KURE-Sparse-nano` CPU encoder bottleneck).
2. **Replace masked `LIMIT-full` `EffRank` numbers**: Report strictly unmasked `100% leaves` `HardRank = 150.0 > 128` and `EffRank = 60.9 ± 3.7` (3 seeds) at `d = 128`, and honestly report the `d = 384` 3-seed loss to `Query-LoRA 389K` (`0.1252`) & `Poly-32` (`0.1212`).
3. **Update Suite A (`HERB 3A` & `MultiHop-RAG`) tables**: Add `Param-Matched Query-LoRA (389K)`, `Supervised Hybrid (QLoRA 111K/389K + KURE)`, `Two-Stage Query-LoRA Top-K -> Poly-32`, fair `Corpus-Regularized Search-Adaptor (ACL'24)` (`0.1975` on `HERB 3A`, `0.8778` on `MultiHop`), and fair `Symmetric ReTreever-CA` (`0.0758 / 0.1448`), plus the unconfounded `v4.1` (`0.2359`) vs. `v4.2.1` (`0.2575`, `p = 0.0001`) `Local-IDF-Lift` comparison.
4. **Update Suite B (Continual Stream)**: Add `Poly-32 (0.3196)` and `Two-Stage QLoRA->Poly-32 (0.3045)` and honestly frame `HT-MEM` (`0.2688 / 0.2639`) as the **`2.7×–4.5×` lower-index-latency** continual alternative; report `stage_novel_docs=True` leaf reduction (`2,967 -> 1,459`) alongside honest residual `lcDrift = 0.5751` vs. Disjoint's literal `0.000000`.
5. **Update Suite C (`Sym-LoRA`)**: Replace legacy Track 2 `HT-MEM` row with actual unified `v4.2.1` Pure-Dense & Dual-LID across all 4 corpora (`0.00e+00` verified split match) and MultiHop Synergy (`0.8801 ± 0.0051`).
6. **Update Suite D (Specialist Domains)**: Add `Supervised Hybrid (Query-LoRA + KURE)`, honestly report `FiQA` (`0.3722` vs. `Sup-Hybrid 0.4159`) & `NFCorpus` (`0.3334` vs. `0.3820`), highlight `LegalBench-RAG` (`0.7000` vs. `0.6463`, `+5.37%p, p = 0.0001`), and document the `CoIR/CoSQA` `84.8%` duplicate-doc tie-breaking confounder alongside clean `CoSQA-Unique` (`0.8001` vs. `Frozen Dense 0.7841`, `Query-LoRA 0.8122`).
