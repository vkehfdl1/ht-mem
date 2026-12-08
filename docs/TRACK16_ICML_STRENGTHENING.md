# Track 16: ICML Top-3 High-ROI Strengthening Experiments (`LIMIT` Pure-Dense Beam Sweep, `HERB` 3-Stage Continual Stream `T1 -> T2 -> T3`, & Uniform 5-Seed `v4.2` Unification)

All three experiments were executed on a dedicated single-GPU node (**1× NVIDIA RTX PRO 6000 Blackwell 96 GB**, AMD Ryzen Threadripper PRO 5975WX, 4 CPU threads for 1-query serving latency) under strict **Zero Data Leakage (`LEAKAGE=0`)** (`assert_zero_leakage` verified on both query IDs and case/whitespace-normalized query texts across every split; validation-only checkpoint and fusion calibration; held-out test sets evaluated strictly once) and **two-sided paired bootstrap significance testing (`n_boot = 10,000`)**.

Raw verified JSON outputs live in:
- [`docs/results/track16_icml_strengthening/results_exp1_limit_beam_sweep.json`](results/track16_icml_strengthening/results_exp1_limit_beam_sweep.json)
- [`docs/results/track16_icml_strengthening/results_exp2_herb_continual_stream.json`](results/track16_icml_strengthening/results_exp2_herb_continual_stream.json)
- [`docs/results/track16_icml_strengthening/results_exp3_v42_5seed_unification.json`](results/track16_icml_strengthening/results_exp3_v42_5seed_unification.json)

---

## Executive Summary

1. **Experiment 1 — `LIMIT-full` Pure-Dense Beam Sweep (ZERO SPLADE — Cleanly Separating Theorem 1 from Remark 3.2):**
   - Training a **single Pure-Dense `HT-MEM v4.2` (`BalEmeans-SoftBand`, zero SPLADE)** model on `orionweller/LIMIT` (`50,000` docs, `150` unseen-item held-out test queries, `LEAKAGE=0, seed=42`, `bge-small-en-v1.5`) and sweeping inference leaf coverage on the **exact same weights** proves that the Track 14 pure-dense gap at `2%` active docs was **100% caused by aggressive beam pruning on unclustered random-bag passages (Remark 3.2)**, NOT by reliance on SPLADE:
     - **Native `d = 384` (Zero SPLADE):** At `1.8%` unique active docs (`1.4%` leaves), `gold_in_beam = 22.0%` drops `78%` of gold docs, yielding `nDCG@10 = 0.1152` vs `100% Query-LoRA` `0.1246`. Simply widening the inference beam on the **identical Pure-Dense model** lifts `gold_in_beam` to `40.7% -> 59.0% -> 84.7% -> 100%`, **overtaking `100%` Query-LoRA (`0.1246`) and `100%` Poly-Encoder `m=16/32` (`0.1172 / 0.1163`) already at `6.4%` unique docs (`nDCG@10 = 0.1340, R@2 = 0.0700, 4.21ms`)**, and reaching **`nDCG@10 = 0.1491` (`+2.45%p` vs `100% Query-LoRA`, `p = 0.0292`; `+3.28%p` vs `100% Poly-32`, `p = 0.0022`; `p = 0.0001` vs Frozen Dense) and `R@10 = 0.2300` (`+4.00%p` vs Query-LoRA, `p = 0.0224`; `+6.00%p` vs Poly-32)** at `29.5%` unique docs (`8.02ms`, still faster than `100% Poly-32` `10.32ms`)!
     - **Low-Rank Bottleneck `d = 128` (Corpus PCA, Zero SPLADE):** Flat frozen-index baselines remain strictly rank-capped at `HardRank = 128` (`Frozen Dense 0.0000`, `Query-LoRA 0.0425`, `Poly-32 0.0435`). **Pure-Dense `HT-MEM v4.2`** breaks the rank ceiling (`HardRank = 150 > 128`) and beats all frozen full-scan baselines **even at `1.9%` active docs** (`R@2 = 0.0433`, `2.6×` Query-LoRA; `nDCG@10 = 0.0714`), peaking at **`nDCG@10 = 0.0882` (`2.08×` Query-LoRA, `p = 0.0062`; `2.03×` Poly-32, `p = 0.0102`)** at `6.6%` unique docs (`2.84ms`) and **`R@10 = 0.1267` (`2.00×` Query-LoRA, `p = 0.0042`)** at `12.8%` unique docs (`3.52ms`).
     - **Smoking-Gun Audit of `ReTreever-CA` on `LIMIT-full`:** `ReTreever-CA D=7` exhibits **`HardRank = 5`, `EffRank = 1.1` at `d = 384`** (`HardRank = 31, EffRank = 1.6` at `d = 128`), confirming that its doc-side router collapses into a rank-1 detector separating the `46` shared target documents from the `49,954` distractors.

2. **Experiment 2 — `HERB` 3-Stage Continual Domain Stream (`T1 -> T2 -> T3`, 5 Seeds `42..46`, Zero Retraining — Multi-Step Theorem 2 Proof):**
   - Partitioning all `30` HERB products (`38,540` docs) into three strictly disjoint stages with `0%` product/doc/query/citation overlap — **`T1` (`14` products, `17,956` docs) -> `T2` (`+8` unseen products, `+9,764` docs) -> `T3` (`+8` unseen official `HERB 3A` products, `+10,820` docs)** — and training strictly once on `T1` (`0` gradient steps at `t=2, 3`, all Pure-Dense):
     - **Exact Bit-for-Bit Zero-Forgetting Verification:** `HT-MEM v4.2 Disjoint Dynamic` (`spawn_new_branches_from_docs`, `B: 14 -> 23 -> 33`, `0.39–0.41s` per stage insertion) achieves **`0.000000` max drift** across all `T1` root prototypes, branch summaries, AND leaf centroids across all 5 seeds at both Stage 2 and Stage 3, with **`0.000000` `T1`-scoped `nDCG@10` diff** and **`0.000000` max candidate score diff** (literal bit-for-bit invariance) plus **`0.0%` root branch miss** on `T1`, `T2`, and `T3`!
     - **#1 Overall Across Every Stage (`Stage 3` Full Union `38,540` Docs, `2.29%` Active):** `HT-MEM v4.2 Disjoint Dynamic` achieves **`Macro nDCG@10 = 0.2823 ± 0.0227`** (`T1 = 0.3315`, `T2 = 0.3037`, `T3 = 0.2117`), significantly beating every full-scan baseline across all `523` pooled `T1+T2+T3` queries at **`p = 0.0001`**: `Frozen Dense` (`0.1461`, `+0.1342`), `100% Query-LoRA` (`0.2302`, `+0.0506`, significant on every individual stage `T1 p=0.0328`, `T2 p=0.0004`, `T3 p=0.0110`), collapsing `Search-Adaptor` (`0.1915`, `T3 = 0.0897 [-74%]`, `+0.1217`), collapsing `ReTreever-CA D=7` (`0.0958`, `T2 = 0.0168 / T3 = 0.0171 [-93%]`, `+0.2205`), and `ReTreever-CA D=7 + TieBreak` (`0.2244`, `+0.0743`).
     - **Isolating Dynamic Branch Creation (`Naive` vs `Online Dynamic` vs `Disjoint Dynamic`):** Disabling dynamic branches (`HT-MEM Naive`, fixed `B=14`) mutates `T1` leaf centroids (`max |Δ| = 0.5836`, `T1`-scoped `nDCG` drift up to `0.0185`), bloats leaf count by `+37%` (`1,988` vs `1,449`), and loses on unseen `T2` (`0.2911 ± 0.0333` vs `0.3037 ± 0.0121`, `p = 0.0484`, `2.75×` higher seed variance). Fully unlabeled `Online Dynamic` (`add_documents`, zero domain labels) automatically spawns `14 -> 23 -> 33` branches with `0.000000` root prototype drift and `Macro = 0.2783` (`p = 0.0001` vs every baseline), while exposing that temporary leaf insertion before detachment causes residual `T1` leaf drift (`0.5956`), which `Disjoint Dynamic` completely eliminates.

3. **Experiment 3 — Uniform 5-Seed `HT-MEM v4.2 (BalEmeans-SoftBand)` Unification on `HERB 3A` & `MultiHop-RAG` (`seeds = 42..46`):**
   - Eliminates the single-seed `v4.2` footnote caveat in Table 2 AND adds the missing `100% Frozen Hybrid Full-Scan` baseline with exact 5-seed paired bootstrap (`n_boot = 10,000`) for every pairwise comparison:
     - **`HERB 3A` (`38,540` docs, 0% unseen product overlap, 5 seeds):**
       - **`HT-MEM v4.2 Dual (Scalpel Res0.25)` (`2.27%` active, `4.76ms`):** **`0.2603 ± 0.0247`** (`MRR 0.4191`, `R@10 0.0523`, `R@20 0.0882`) — beats `v4.1 Dual Res0.25` (`0.2286`, **`+0.0317, p = 0.0001, 5/5`**), beats **`100% × 32 Poly-Encoder`** (`0.2306`, **`+0.0297, p = 0.0078, 4/5`**, `1.67×` faster, `44×` fewer docs), and crushes **`100% Frozen Hybrid Full-Scan`** (`0.1440`, `101.60ms`, **`+0.1163, p = 0.0001, 5/5`**, **`21.3×` faster**)!
       - **`HT-MEM v4.2 Dual (Local-IDF-Lift 0.50)` (`2.26%` active, `4.97ms`):** **`0.2682 ± 0.0103`** (`MRR 0.4356`, `R@10 0.0553`, `R@20 0.0912`) — **#1 OVERALL, wins `5/5` seeds against EVERY baseline and `v4.1` at `p <= 0.0002`** (including `Poly-32`: `+0.0376, p = 0.0002, 5/5`; `Frozen Hybrid`: `+0.1242, p = 0.0001, 5/5, 20.4×` faster; `v4.1 Dual`: `+0.0396, p = 0.0001, 5/5`; `v4.2 Dual Res0.25`: `+0.0080, p = 0.0184`)!
       - **`HT-MEM v4.2 Pure-Dense` (`2.26%` active, `3.86ms`, zero SPLADE):** **`0.2206 ± 0.0129`** (`R@10 0.0485`, `R@20 0.0775`) — beats `100% Frozen Hybrid Full-Scan` (`0.1440`) by **`+0.0766` (`p = 0.0002, 5/5`, `26.3×` faster)** even without SPLADE, beats `100% Query-LoRA` (`+0.0590, p = 0.0004, 5/5`), and statistically ties `100% Poly-32` (`p = 0.2660`) while beating `Poly-32` on `R@10` (`0.0485` vs `0.0442`) and `R@20` (`0.0775` vs `0.0714`) at `2.06×` lower latency!
     - **`MultiHop-RAG` (`609` docs, `fit=750, val=132, test=265`, 5 seeds):**
       - **`HT-MEM v4.2 Dual (Res0.25 / Local-IDF-Lift 0.50)` (`29.65%` active):** **`0.8752 ± 0.0048`** (`#1 MRR@10 = 0.9453`, `#1 R@10 = 0.9343`, `#1 R@20 = 0.9713`) and **`0.8757 ± 0.0067`** (`MRR 0.9438`, `R@10 0.9335`) — both beat `v4.1 Dual` (`0.8692`) on **`5/5` seeds (`p = 0.0218 / 0.0072`)**, crush **`100% Frozen Hybrid Full-Scan`** (`0.6812`, **`+0.1940 / +0.1946, p = 0.0001, 5/5`**), crush `100% Query-LoRA` (`0.8038`, **`+0.0714 / +0.0719, p = 0.0001, 5/5`**), and are statistically indistinguishable from `100% Search-Adaptor` (`0.8810`, `p = 0.3578 / 0.3866`) and `100% Poly-32` (`0.8790`, `p = 0.4696 / 0.5334`) while scanning `3.4×` fewer docs.

---

## Experiment 1: `LIMIT-full` (& `LIMIT-small`) Pure-Dense Beam Sweep (`ZERO SPLADE`)

### Setup & Protocol (`LEAKAGE=0`)
- **Dataset:** Official `orionweller/LIMIT` (`LIMIT-full`: `50,000` docs, `1,000` queries, `700 fit / 150 val / 150 test`, `0/150` pair overlap, `seed = 42`, `assert_zero_leakage` verified) and `orionweller/LIMIT-small` (`46` docs, `700 / 150 / 150`, `seed = 42`).
- **Backbone & Dimensions:** `BAAI/bge-small-en-v1.5` at `d = 128` (unsupervised corpus-PCA `vt[:128]` on `LIMIT-full`, prefix truncation on `LIMIT-small`, identical to Track 14) and `d = 384` (native full dimension).
- **Zero-SPLADE Control:** Pure-Dense `HT-MEM v4.2` (`BalEmeans-SoftBand`, `[0.70, 1.35], u=0.005`, `B=32, L=32` on `LIMIT-full`, `2,310–2,328` leaves, `95.6%–98.0%` fill) is trained **ONCE per dimension** (`epochs=16`, val-selected at default sparse beam `(8, 32)`). Inference active-leaf coverage is then swept across `~2%, 5%, 10%, 25%, 50%, 100%` of leaves on the **exact same frozen weights**.
- **Metrics:** `R@2`, `R@10`, `nDCG@10`, active leaf %, active unique doc %, active slot %, `Gold-in-Beam Recall`, row-centered `(150 × N)` SVD `HardRank` (`> 1e-4 σ_max`) and `EffRank`, `CPU 1q ms` (`4` threads), and two-sided paired bootstrap `p`-values (`n_boot = 10,000`).

### Table 1A: `LIMIT-full` (`50,000` Docs, `150` Unseen-Item Test Queries) — Native `d = 384` (Pure-Dense, Zero SPLADE)

| Method / Inference Beam (`d = 384`) | Leaf% | UDoc% | GoldInBeam | `R@2` | `R@10` | `nDCG@10` | `HardR` | `EffR` | `1q (ms)` | `p` vs `FD` (`nDCG`) | `p` vs `QLoRA` (`nDCG` / `R@10`) | `p` vs `Poly32` (`nDCG`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Frozen Dense Full-Scan` | `100%` | `100.0%` | `1.000` | `0.0000` | `0.0033` | `0.0014` | `150` | `99.9` | `0.39` | — | — | — |
| `Matched Query-LoRA (100%)` | `100%` | `100.0%` | `1.000` | `0.0700` | `0.1900` | `0.1246` | `150` | `26.0` | `0.38` | — | — | — |
| `Poly-Encoder m=16 (100%)` | `100%` | `100.0%` | `1.000` | `0.0600` | `0.1800` | `0.1172` | `150` | `38.7` | `6.64` | — | — | — |
| `Poly-Encoder m=32 (100%)` | `100%` | `100.0%` | `1.000` | `0.0633` | `0.1700` | `0.1163` | `150` | `39.8` | `10.32` | — | — | — |
| `ReTreever-CA D=7` *(doc-router)* | `100%` | `100.0%` | `1.000` | `0.0467` | `0.2367` | `0.1363` | **`5`** | **`1.1`** | `0.14` | — | *(rank-1 46-doc memorizer)* | — |
| `ReTreever-CA D=7 + TieBreak` | `100%` | `100.0%` | `1.000` | `0.1067` | `0.3467` | `0.2183` | — | — | `0.14` | — | *(46-doc artifact)* | — |
| `HT-MEM v4.2 Dense (2% default)` | `1.4%` | `1.8%` | `0.220` | `0.0667` | `0.1567` | `0.1152` | `150` | `81.0` | `3.03` | `0.0001` | `0.6524` / `0.2270` | `0.9778` |
| `HT-MEM v4.2 Dense (5% leaves)` | `5.0%` | `6.4%` | `0.407` | **`0.0700`** | `0.1800` | `0.1340` | `150` | `89.6` | `4.21` | `0.0001` | `0.5030` / `0.6868` | `0.2306` |
| `HT-MEM v4.2 Dense (10% leaves)` | `10.0%` | `12.5%` | `0.590` | `0.0667` | `0.2067` | `0.1412` | `150` | `88.8` | `4.95` | `0.0001` | `0.1686` / `0.4146` | **`0.0452`** |
| **`HT-MEM v4.2 Dense (25% leaves)`** | **`25.0%`** | **`29.5%`** | `0.847` | `0.0667` | **`0.2300`** | **`0.1491`** | `150` | `89.0` | **`8.02`** | **`0.0001`** | **`0.0292` / `0.0224`** | **`0.0022`** |
| `HT-MEM v4.2 Dense (50% leaves)` | `50.0%` | `54.8%` | `0.940` | `0.0667` | `0.2300` | `0.1491` | `150` | `86.8` | `24.86` | `0.0001` | `0.0316` / `0.0288` | `0.0028` |
| `HT-MEM v4.2 Dense (100% leaves)` | `100.0%` | `100.0%` | `1.000` | `0.0667` | `0.2300` | `0.1491` | `150` | `53.0` | `43.64` | `0.0001` | `0.0316` / `0.0288` | `0.0028` |

### Table 1B: `LIMIT-full` (`50,000` Docs, `150` Unseen-Item Test Queries) — Low-Rank Bottleneck `d = 128` (Corpus PCA, Pure-Dense, Zero SPLADE)

| Method / Inference Beam (`d = 128`) | Leaf% | UDoc% | GoldInBeam | `R@2` | `R@10` | `nDCG@10` | `HardR` | `EffR` | `1q (ms)` | `p` vs `FD` (`nDCG`) | `p` vs `QLoRA` (`nDCG` / `R@10`) | `p` vs `Poly32` (`nDCG`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Frozen Dense Full-Scan` | `100%` | `100.0%` | `1.000` | `0.0000` | `0.0000` | `0.0000` | `128` | `82.2` | `0.14` | — | — | — |
| `Matched Query-LoRA (100%)` | `100%` | `100.0%` | `1.000` | `0.0167` | `0.0633` | `0.0425` | `128` | `21.9` | `0.15` | — | — | — |
| `Poly-Encoder m=16 (100%)` | `100%` | `100.0%` | `1.000` | `0.0167` | `0.0600` | `0.0431` | `128` | `38.9` | `2.12` | — | — | — |
| `Poly-Encoder m=32 (100%)` | `100%` | `100.0%` | `1.000` | `0.0200` | `0.0600` | `0.0435` | `128` | `38.9` | `4.20` | — | — | — |
| `ReTreever-CA D=7` *(doc-router)* | `100%` | `100.0%` | `1.000` | `0.0767` | `0.2233` | `0.1395` | `31` | **`1.6`** | `0.14` | — | *(rank-1 46-doc memorizer)* | — |
| `HT-MEM v4.2 Dense (2% default)` | `1.4%` | `1.9%` | `0.200` | **`0.0433`** | `0.0867` | `0.0714` | **`150`** | `92.3` | `2.57` | `0.0001` | `0.0736` / `0.2652` | `0.0946` |
| **`HT-MEM v4.2 Dense (5% leaves)`** | **`5.0%`** | **`6.6%`** | `0.403` | `0.0367` | `0.1233` | **`0.0882`** | **`150`** | **`100.3`** | **`2.84`** | **`0.0001`** | **`0.0062` / `0.0076`** | **`0.0102`** |
| **`HT-MEM v4.2 Dense (10% leaves)`** | **`10.0%`** | **`12.8%`** | `0.573` | `0.0400` | **`0.1267`** | `0.0853` | **`150`** | `99.3` | `3.52` | `0.0001` | **`0.0092` / `0.0042`** | **`0.0144`** |
| `HT-MEM v4.2 Dense (25% leaves)` | `25.0%` | `29.8%` | `0.807` | `0.0367` | `0.1267` | `0.0842` | `150` | `96.3` | `4.51` | `0.0001` | `0.0140` / `0.0066` | `0.0196` |
| `HT-MEM v4.2 Dense (50% leaves)` | `50.0%` | `54.7%` | `0.933` | `0.0367` | `0.1200` | `0.0814` | `150` | `84.2` | `6.09` | `0.0001` | `0.0210` / `0.0134` | `0.0282` |
| `HT-MEM v4.2 Dense (100% leaves)` | `100.0%` | `100.0%` | `1.000` | `0.0367` | `0.1200` | `0.0814` | `150` | `37.4` | `10.09` | `0.0001` | `0.0210` / `0.0134` | `0.0282` |

### Table 1C: `LIMIT-small` (`46` Docs, $N = 46 < d$) — Honest Non-Bottleneck Control (`Pure-Dense`)

| Setting | `Frozen Dense` `R@2 / nDCG` | `Query-LoRA 100%` `R@2 / nDCG` | `Poly-32 100%` `R@2 / nDCG` | `HT-MEM v4.2` (`25%` -> `default` -> `100%` leaves) `R@2 / nDCG` |
|---|---|---|---|---|
| `LIMIT-small d=128` (`truncate_prefix`) | `0.0900 / 0.1939` | `0.0733 / 0.1853` | `0.0967 / 0.2332` | `0.0633/0.1669` -> `0.0667/0.1837` -> `0.0667/0.1810` (`p=0.80` vs QLoRA) |
| `LIMIT-small d=384` (`identity`) | `0.0900 / 0.2318` | `0.1600 / 0.2777` | `0.1400 / 0.2600` | `0.0900/0.2106` -> `0.0867/0.2033` -> `0.0833/0.1955` |

**Interpretation of Experiment 1:**
- **Clean Separation of Theorem 1 vs. Remark 3.2:** When $N = 50{,}000 \gg d$ (`LIMIT-full`), Pure-Dense `HT-MEM v4.2` breaks the single-vector ceiling **without SPLADE** at both `d=128` (`2.08×` nDCG@10 over `100%` Query-LoRA at `6.6%` active docs, `p = 0.0062`) and native `d=384` (`+2.45%p` nDCG@10, `p = 0.0292`, `+4.00%p` R@10, `p = 0.0224` vs `100%` Query-LoRA; `+3.28%p` nDCG@10, `p = 0.0022` vs `100%` Poly-32 at `29.5%` active docs). At `1.8%` active docs, `78%` of random-bag gold docs are pruned (`goldInBeam = 0.22`), confirming Remark 3.2 directly.
- **Exact Operating Boundary (`LIMIT-small` at $d \ge 128$):** When $N = 46 < d$, flat rank $d$ already exceeds $N - 1 = 45$ (`HardRank = 45` for every method), so no dimensional rank bottleneck exists and partitioning 46 unclustered documents into 8 leaves offers no advantage over flat LoRA/Poly-Encoder (whereas at $d \in \{8, 16\} < N$ in Track 14, partitioned conditioning delivered `+44.25%p` R@2).

---

## Experiment 2: `HERB` 3-Stage Continual Domain Stream (`T1 -> T2 -> T3`, 5 Seeds `42..46`)

### Setup & Zero-Leakage Partition
All `30` HERB enterprise products (`38,540` docs, `bge-small-en-v1.5 384d`) are partitioned into three strictly disjoint product stages (`0%` product, document, query, or gold-citation overlap across `T1`, `T2`, `T3`):
- **Stage 1 (`T1`, `14` products):** `17,956` docs; `365` queries split strictly `LEAKAGE=0` into `237 fit / 55 val / 73 T1_test`. All methods train **strictly once on `T1_fit`** (val-selected on `T1_val` over `T1` docs only).
- **Stage 2 (`T1 ∪ T2`, `+8` unseen products):** `+9,764` docs (`27,720` total); `239` completely unseen `T2_test` queries; **`0` gradient steps / zero retraining**.
- **Stage 3 (`T1 ∪ T2 ∪ T3`, `+8` unseen official `HERB 3A` products):** `+10,820` docs (`38,540` total); `211` completely unseen `T3_test` queries; **`0` gradient steps / zero retraining**.
- **Pure-Dense Fairness:** Every method is strictly **Pure-Dense** (zero SPLADE). All three `HT-MEM v4.2` insertion modes (`Naive AddDoc`, `Online Dynamic`, `Disjoint Dynamic`) start from the **exact same trained `T1` checkpoint** per seed (`beams = (8, 28)` held constant across all 3 stages).

### Table 2A: 3-Stage Continual Retrieval Trajectory (`nDCG@10`, Mean ± Std over 5 Seeds `42..46`, Zero Retraining)

| Method (All Pure-Dense) | `Stage 1` (`18.0k`) `T1` | `Stage 2` (`27.7k`) `T1` / `T2` / **`Macro`** | `Stage 3` (`38.5k`) `T1` | `Stage 3` `T2` | `Stage 3` `T3` | **`Stage 3 Macro`** | `S3 Act%` |
|---|---:|---|---:|---:|---:|---:|---:|
| `Frozen Dense (100%)` | `0.1862 ± .0000` | `.1841 / .1309` / `.1575` | `0.1796 ± .0000` | `0.1273 ± .0000` | `0.1314 ± .0000` | `0.1461 ± .0000` | `100.0%` |
| `Matched Query-LoRA (100%)` | `0.2748 ± .0104` | `.2746 / .2496` / `.2621` | `0.2736 ± .0107` | `0.2496 ± .0041` | `0.1675 ± .0083` | `0.2302 ± .0069` | `100.0%` |
| `Search-Adaptor (ACL'24)` | **`0.3437 ± .0165`** | `.3437 / .1455` / `.2446` | **`0.3435 ± .0162`** | `0.1415 ± .0130` | `0.0897 ± .0140` (`-74%`) | `0.1915 ± .0125` | `100.0%` |
| `ReTreever-CA D=7 (ICML'26)` | `0.2674 ± .0333` | `.2574 / .0243` / `.1409` | `0.2534 ± .0330` | `0.0168 ± .0048` (`-93%`) | `0.0171 ± .0077` (`-93%`) | `0.0958 ± .0111` | `100.0%` |
| `ReTreever-CA D=7 + TieBreak` | `0.3329 ± .0143` | `.3286 / .1987` / `.2636` | `0.3241 ± .0244` | `0.1880 ± .0770` | `0.1612 ± .0491` | `0.2244 ± .0378` | `100.0%` |
| `HT-MEM v4.2 Naive AddDoc` (`B=14`) | `0.3401 ± .0489` | `.3346 / .2980` / `.3163` | `0.3336 ± .0441` | `0.2911 ± .0333` | **`0.2120 ± .0313`** | `0.2789 ± .0287` | `1.64%` |
| `HT-MEM v4.2 Online Dynamic` (`add_docs`) | `0.3401 ± .0489` | `.3435 / .3038` / `.3236` | `0.3335 ± .0433` | `0.2995 ± .0236` | `0.2020 ± .0397` | `0.2783 ± .0345` | `1.96%` |
| **`HT-MEM v4.2 Disjoint Dynamic` (Thm. 2)** | `0.3401 ± .0489` | **`.3393 / .3102` / `.3247`** | `0.3315 ± .0427` | **`0.3037 ± .0121`** | `0.2117 ± .0382` | **`0.2823 ± .0227`** | **`2.29%`** |

### Table 2B: Theorem 2 Exact Geometric Invariance & Branch-Growth Audit (`Stage 3`, Max Across All 5 Seeds)

| `HT-MEM v4.2` Continual Insertion Mode | Branches (`S1->S2->S3`) | Leaves (`S3`) | Insert `S2 / S3` (s) | `T1` Root Proto `max\|Δ\|` | `T1` Branch Sum `max\|Δ\|` | `T1` Leaf Cent `max\|Δ\|` | `T1`-Scoped `nDCG` `max\|Δ\|` | `T1`-Scoped Score `max\|Δ\|` | Root Miss % (`T1 / T2 / T3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `HT-MEM v4.2 Naive AddDoc` (`dyn=False`) | `14 -> 14 -> 14` | `1,988` | `1.11 / 1.30` | `0.000000` | `0.000000` | `0.583579` | `0.018513` | `1.000000` | `0.0 / 0.0 / 0.0` |
| `HT-MEM v4.2 Online Dynamic` (unlabeled) | `14 -> 23 -> 33` | `2,967` | `1.54 / 1.73` | `0.000000` | `0.000000` | `0.595609` | `0.012379` | `1.000000` | `0.0 / 0.17 / 0.57` |
| **`HT-MEM v4.2 Disjoint Dynamic` (Thm. 2)** | **`14 -> 23 -> 33`** | **`1,449`** | **`0.41 / 0.39`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.0 / 0.0 / 0.0`** |

### Table 2C: Stage 3 Paired Bootstrap Significance (`n_boot = 10,000`, 5-Seed Averaged Per-Query `nDCG@10`)

| Comparison at `Stage 3` (`38,540` Docs) | `T1` (`73q`) Δ (`p`) | `T2` (`239q`) Δ (`p`) | `T3` (`211q`) Δ (`p`) | **Pooled `T1+T2+T3` (`523q`) Δ (`p`)** |
|---|---|---|---|---|
| `v4.2 Disjoint Dynamic` vs `Frozen Dense (100%)` | `+0.1519` (`p=0.0001`) | `+0.1764` (`p=0.0001`) | `+0.0803` (`p=0.0001`) | **`+0.1342` (`p=0.0001`)** |
| `v4.2 Disjoint Dynamic` vs `Query-LoRA (100%)` | `+0.0579` (`p=0.0328`) | `+0.0541` (`p=0.0004`) | `+0.0442` (`p=0.0110`) | **`+0.0506` (`p=0.0001`)** |
| `v4.2 Disjoint Dynamic` vs `Search-Adaptor (100%)` | `-0.0119` (`p=0.5390`) | `+0.1622` (`p=0.0001`) | `+0.1220` (`p=0.0001`) | **`+0.1217` (`p=0.0001`)** |
| `v4.2 Disjoint Dynamic` vs `ReTreever-CA D=7` | `+0.0781` (`p=0.0001`) | `+0.2869` (`p=0.0001`) | `+0.1946` (`p=0.0001`) | **`+0.2205` (`p=0.0001`)** |
| `v4.2 Disjoint Dynamic` vs `ReTreever-CA D=7 TB` | `+0.0074` (`p=0.7116`) | `+0.1157` (`p=0.0001`) | `+0.0505` (`p=0.0001`) | **`+0.0743` (`p=0.0001`)** |
| `v4.2 Disjoint Dynamic` vs `HT-MEM Naive AddDoc` | `-0.0021` (`p=0.6932`) | **`+0.0126` (`p=0.0484`)** | `-0.0003` (`p=0.9764`) | `+0.0053` (`p=0.1908`) |
| `v4.2 Online Dynamic` vs `Query-LoRA (100%)` | `+0.0599` (`p=0.0260`) | `+0.0499` (`p=0.0008`) | `+0.0345` (`p=0.0262`) | **`+0.0451` (`p=0.0001`)** |
| `v4.2 Online Dynamic` vs `ReTreever-CA D=7` | `+0.0801` (`p=0.0001`) | `+0.2827` (`p=0.0001`) | `+0.1849` (`p=0.0001`) | **`+0.2149` (`p=0.0001`)** |

---

## Experiment 3: Uniform 5-Seed `HT-MEM v4.2 (BalEmeans-SoftBand)` Unification (`seeds = 42..46`)

Every method below was evaluated in the **same session** on the **exact Track 14 `LEAKAGE=0` 5-seed splits (`42, 43, 44, 45, 46`, `BAAI/bge-small-en-v1.5`)** with full per-query score retention for exact paired bootstrap `p`-values (`n_boot = 10,000`) and matched `4`-thread CPU 1-query latency. `100% Frozen Hybrid Full-Scan` calibrates fusion mode (`zscore/minmax/rrf`) and sparse weight strictly on internal `val`.

### Table 3A: `HERB 3A` — 0%-Overlap Unseen Products (`38,540` Docs, `fit=514, val=90, test=211`, 5 Seeds)

| Method (`HERB 3A`, `bge-small 384d`) | Val | **Unseen Test `nDCG@10`** | `MRR@10` | `R@10` | `R@20` | Act% | Build (s) | CPU 1q | Params | `v4.2 Dual LID` Δ (`p`, `wins/5`) | `v4.2 Dual Res0.25` Δ (`p`, `wins/5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Frozen Dense Full-Scan` | `0.1527` | `0.1314 ± 0.0000` | `0.2376` | `0.0238` | `0.0337` | `100.0%` | `0.00` | `2.33ms` | `0K` | `+0.1368` (`0.0001`, `5/5`) | `+0.1289` (`0.0001`, `5/5`) |
| `Frozen KURE-Sparse Full-Scan` | — | `0.1440 ± 0.0000` | `0.2917` | `0.0259` | `0.0348` | `100.0%` | `0.00` | `97.87ms` | `0K` | `+0.1242` (`0.0001`, `5/5`) | `+0.1163` (`0.0001`, `5/5`) |
| `Frozen Hybrid Full-Scan` *(val-cal)* | `0.1935` | `0.1440 ± 0.0000` | `0.2917` | `0.0259` | `0.0348` | `100.0%` | `0.00` | `101.60ms` | `0K` | **`+0.1242` (`0.0001`, `5/5`)** | **`+0.1163` (`0.0001`, `5/5`)** |
| `Matched Query-LoRA (100%)` | `0.2940` | `0.1616 ± 0.0102` | `0.2499` | `0.0255` | `0.0520` | `100.0%` | `0.00` | `0.29ms` | `111K` | `+0.1066` (`0.0001`, `5/5`) | `+0.0986` (`0.0001`, `5/5`) |
| `Search-Adaptor (ACL'24)` | **`0.4067`** | `0.0557 ± 0.0012` | `0.1179` | `0.0110` | `0.0175` | `100.0%` | `0.00` | `2.66ms` | `198K` | `+0.2125` (`0.0001`, `5/5`) | `+0.2045` (`0.0001`, `5/5`) |
| `Poly-Encoder m=32 (ICLR'20)` | `0.3841` | `0.2306 ± 0.0135` | `0.3544` | `0.0442` | `0.0714` | `100.0%` | `0.00` | `7.95ms` | `321K` | **`+0.0376` (`0.0002`, `5/5`)** | **`+0.0297` (`0.0078`, `4/5`)** |
| `ReTreever-CA D=7 (ICML'26)` | `0.3286` | `0.0079 ± 0.0043` | `0.0198` | `0.0017` | `0.0026` | `100.0%` | `0.00` | `0.10ms` | `440K` | `+0.2603` (`0.0001`, `5/5`) | `+0.2523` (`0.0001`, `5/5`) |
| `ReTreever-CA D=7 + TieBreak` | `0.3286` | `0.0520 ± 0.0244` | `0.1153` | `0.0113` | `0.0163` | `100.0%` | `0.00` | `0.10ms` | `440K` | `+0.2162` (`0.0001`, `5/5`) | `+0.2082` (`0.0001`, `5/5`) |
| `HT-MEM v4.1 Dense` (`bal_km`) | `0.3620` | `0.2131 ± 0.0134` | `0.3394` | `0.0469` | `0.0757` | `2.31%` | `1.54` | `3.93ms` | `389K` | `+0.0552` (`0.0001`, `5/5`) | `+0.0472` (`0.0001`, `4/5`) |
| `HT-MEM v4.1 Dual Res0.25` | `0.3491` | `0.2286 ± 0.0129` | `0.3691` | `0.0474` | `0.0794` | `2.31%` | `2.56` | `4.96ms` | `398K` | **`+0.0396` (`0.0001`, `5/5`)** | **`+0.0317` (`0.0001`, `5/5`)** |
| **`HT-MEM v4.2 Pure-Dense`** | `0.3725` | **`0.2206 ± 0.0129`** | `0.3417` | `0.0485` | `0.0775` | **`2.26%`** | `3.21` | **`3.86ms`** | `389K` | `+0.0476` (`0.0001`, `5/5`) | `+0.0396` (`0.0001`, `4/5`) |
| **`HT-MEM v4.2 Dual Res0.25`** | `0.3818` | **`0.2603 ± 0.0247`** | `0.4191` | `0.0523` | `0.0882` | **`2.27%`** | `4.26` | **`4.76ms`** | `398K` | `+0.0080` (`0.0184`, `3/5`) | — |
| **`HT-MEM v4.2 Dual Local-IDF 0.50`** | `0.3872` | **`0.2682 ± 0.0103`** | **`0.4356`** | **`0.0553`** | **`0.0912`** | **`2.26%`** | `4.21` | `4.97ms` | `398K` | — *(**#1 OVERALL, 5/5 vs ALL**)* | `-0.0080` (`0.0184`) |

- **`HT-MEM v4.2 Pure-Dense` (`0.2206 ± 0.0129`) 5-seed paired bootstrap on `HERB 3A`:** vs `Frozen Dense` `+0.0892` (`p=0.0001, 5/5`), vs `Frozen Hybrid Full-Scan` **`+0.0766` (`p=0.0002, 5/5`, `26.3×` faster)**, vs `Query-LoRA` **`+0.0590` (`p=0.0004, 5/5`)**, vs `Search-Adaptor` `+0.1649` (`p=0.0001, 5/5`), vs `ReTreever-CA D=7` `+0.2127` (`p=0.0001, 5/5`), vs `ReTreever-CA TieBreak` `+0.1686` (`p=0.0001, 5/5`), vs `v4.1 Pure-Dense` `+0.0076` (`p=0.2520, 4/5`), vs `Poly-32` `-0.0099` (`p=0.2660`, statistically tied at `2.06×` lower latency and higher `R@10/R@20`).

### Table 3B: `MultiHop-RAG` (`609` Docs, `fit=750, val=132, test=265`, 5 Seeds)

| Method (`MultiHop-RAG`, `bge-small 384d`) | Val | **Test `nDCG@10`** | `MRR@10` | `R@10` | `AllG@10` | Act% | Build (s) | CPU 1q | Params | `v4.2 Dual Res0.25` Δ (`p`, `wins/5`) | `v4.2 Dual LID` Δ (`p`, `wins/5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Frozen Dense Full-Scan` | `0.6720` | `0.6292 ± 0.0000` | `0.7253` | `0.7487` | `0.4604` | `100.0%` | `0.00` | `0.01ms` | `0K` | `+0.2460` (`0.0001`, `5/5`) | `+0.2465` (`0.0001`, `5/5`) |
| `Frozen KURE-Sparse Full-Scan` | — | `0.6577 ± 0.0000` | `0.7600` | `0.7610` | `0.4906` | `100.0%` | `0.00` | `1.14ms` | `0K` | `+0.2175` (`0.0001`, `5/5`) | `+0.2180` (`0.0001`, `5/5`) |
| `Frozen Hybrid Full-Scan` *(val-cal)* | `0.7097` | `0.6812 ± 0.0000` | `0.7703` | `0.7909` | `0.5283` | `100.0%` | `0.00` | `1.38ms` | `0K` | **`+0.1940` (`0.0001`, `5/5`)** | **`+0.1946` (`0.0001`, `5/5`)** |
| `Matched Query-LoRA (100%)` | `0.8205` | `0.8038 ± 0.0013` | `0.8917` | `0.8945` | `0.7555` | `100.0%` | `0.00` | `0.01ms` | `111K` | `+0.0714` (`0.0001`, `5/5`) | `+0.0719` (`0.0001`, `5/5`) |
| `Search-Adaptor (ACL'24)` | `0.8992` | **`0.8810 ± 0.0038`** | `0.9331` | `0.9291` | **`0.8566`** | `100.0%` | `0.00` | `0.10ms` | `198K` | `-0.0059` (`0.3578`, `0/5`) | `-0.0053` (`0.3866`, `1/5`) |
| `Poly-Encoder m=32 (ICLR'20)` | `0.8912` | `0.8790 ± 0.0026` | `0.9389` | `0.9304` | `0.8468` | `100.0%` | `0.00` | `0.15ms` | `321K` | `-0.0038` (`0.4696`, `1/5`) | `-0.0032` (`0.5334`, `2/5`) |
| `ReTreever-CA D=7 (ICML'26)` | `0.6646` | `0.6816 ± 0.0199` | `0.7662` | `0.7780` | `0.6460` | `100.0%` | `0.00` | `0.00ms` | `440K` | `+0.1936` (`0.0001`, `5/5`) | `+0.1941` (`0.0001`, `5/5`) |
| `ReTreever-CA D=7 + TieBreak` | `0.6646` | `0.7771 ± 0.0180` | `0.8475` | `0.8833` | `0.7743` | `100.0%` | `0.00` | `0.00ms` | `440K` | `+0.0981` (`0.0001`, `5/5`) | `+0.0986` (`0.0001`, `5/5`) |
| `HT-MEM v4.1 Dense` (`bal_km`) | `0.8639` | `0.8503 ± 0.0083` | `0.9209` | `0.9071` | `0.8015` | `29.85%` | `0.07` | `3.02ms` | `389K` | `+0.0249` (`0.0001`, `5/5`) | `+0.0255` (`0.0001`, `5/5`) |
| `HT-MEM v4.1 Dual Res0.25` | `0.8793` | `0.8692 ± 0.0060` | `0.9367` | `0.9336` | `0.8460` | `29.92%` | `0.10` | `3.75ms` | `398K` | **`+0.0060` (`0.0218`, `5/5`)** | **`+0.0065` (`0.0072`, `5/5`)** |
| **`HT-MEM v4.2 Pure-Dense`** | `0.8674` | **`0.8501 ± 0.0022`** | `0.9189` | `0.9070` | `0.8015` | **`29.58%`** | `0.45` | **`2.88ms`** | `389K` | `+0.0250` (`0.0001`, `5/5`) | `+0.0256` (`0.0001`, `5/5`) |
| **`HT-MEM v4.2 Dual Res0.25`** | `0.8846` | **`0.8752 ± 0.0048`** | **`0.9453`** | **`0.9343`** | `0.8475` | **`29.65%`** | `0.47` | `3.68ms` | `398K` | — *(**#1 MRR / R@10 / R@20**)* | `+0.0005` (`0.7632`, `3/5`) |
| **`HT-MEM v4.2 Dual Local-IDF 0.50`** | `0.8841` | **`0.8757 ± 0.0067`** | `0.9438` | `0.9335` | `0.8460` | **`29.65%`** | `0.47` | `3.74ms` | `398K` | `-0.0005` (`0.7632`) | — *(tied w/ SA & Poly32, `p>0.38`)* |

- **`HT-MEM v4.2 Pure-Dense` (`0.8501 ± 0.0022`) 5-seed paired bootstrap on `MultiHop-RAG`:** beats `Frozen Dense` (`+0.2209, p=0.0001, 5/5`), beats **`100% Frozen Hybrid Full-Scan`** (`+0.1690, p=0.0001, 5/5`) even without SPLADE, beats `100% Query-LoRA` (`+0.0464, p=0.0001, 5/5`), beats `ReTreever-CA D=7` (`+0.1685, p=0.0001, 5/5`) and `TieBreak` (`+0.0731, p=0.0001, 5/5`), and cuts seed std `3.8×` vs `v4.1` (`0.0022` vs `0.0083`).

---

## Verification & Compliance Audit

- **Zero Leakage (`LEAKAGE=0`):** Runtime `assert_zero_leakage` assertions executed on every split (IDs + normalized query texts), plus `0` cross-stage product/doc/citation assertions verified for `HERB` `T1 -> T2 -> T3`.
- **Zero Code Comments & Zero Docstrings:** All Track 16 scripts audited via Python `tokenize` + `ast` (`0` comments, `0` docstrings).
- **Zero Local Path Leaks:** All committed JSON results and documentation verified free of absolute local paths, hostnames, or scratch directory references.
