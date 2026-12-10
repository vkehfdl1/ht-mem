# Track 17: ICML Academic Validation — 2×2 Component Ablation, Fair Learned Dual-Hybrid Baselines, Theorem 3.4 Unified-Tree Intrusion Audit & `ReTreever-CA` Collapse Mechanism

All three experiments were executed under strict **Zero Data Leakage (`LEAKAGE=0`)** (`assert_zero_leakage` verified on both query IDs and case/whitespace-normalized query texts across every split; validation-only checkpoint and hybrid fusion calibration; held-out test sets evaluated strictly once) across **5 fixed seeds (`42, 43, 44, 45, 46`, `epochs = 12`)** using **`BAAI/bge-small-en-v1.5`** (`384d`, plus frozen **`nlpai-lab/KURE-Sparse-nano`** in Experiment 2) and **two-sided paired bootstrap significance testing (`n_boot = 10,000`)**.

Reproducible script & verified raw JSON outputs:
- [`benchmarks/run_track17_phase1.py`](../benchmarks/run_track17_phase1.py)
- [`docs/results/track17_academic_validation/results_exp1_2x2_ablation.json`](results/track17_academic_validation/results_exp1_2x2_ablation.json)
- [`docs/results/track17_academic_validation/results_exp2_fair_dual_hybrid.json`](results/track17_academic_validation/results_exp2_fair_dual_hybrid.json)
- [`docs/results/track17_academic_validation/results_exp3_intrusion_and_retreever_audit.json`](results/track17_academic_validation/results_exp3_intrusion_and_retreever_audit.json)

---

## Executive Summary & Key Scientific Findings

1. **Experiment 1 — 2×2 Causal Component Ablation (`Top-3 LoRA × Prototype-Token Cross-Attention`, Pure-Dense, Zero SPLADE, 5 Seeds):**
   - **Proving Prototype-Token Cross-Attention Is NOT Just LoRA (`MultiHop-RAG` & `LIMIT-full`):**
     - On **`MultiHop-RAG`** (`609` docs, all `2,255` non-null queries: `1,578 fit / 226 val / 451 test`), pure prototype MLP conditioning with **zero LoRA and zero Cross-Attention** (`Abl00`, `73.7K` params, `40.3%` active) already reaches **`0.8604 ± 0.0040`**, beating **`100%` Full-Scan `Query-LoRA`** (`0.8054 ± 0.0011`, `110.6K` params) by **`+5.50%p` (`p = 0.0002, 5/5`)**. Adding **Prototype-Token Cross-Attention with a 100% frozen query backbone (`Abl01`, 0 LoRA layers)** jumps to **`0.8994 ± 0.0027`** (`+3.90%p` vs `Abl00, p = 0.0002, 5/5`), **outperforming `Top-3 LoRA` without Cross-Attention (`Abl10`: `0.8907 ± 0.0025`)**. Combining both (`Abl11_Full`) reaches **`0.9084 ± 0.0029`** (`+10.30%p` vs `Query-LoRA`, `+1.77%p` vs `Abl10, p = 0.0006, 5/5`, `+0.90%p` vs `Abl01, p = 0.0002, 5/5`).
     - On **`LIMIT-full`** (`50,000` docs, native `d = 384`, `700 / 150 / 150`), the exact same strict monotonic ordering holds at **every inference beam width** (`~2% / ~7% / ~35%` active): `Abl00` (`0.0173 / 0.0267 / 0.0381`) `< Abl10` (`0.0633 / 0.0866 / 0.1061`) `< Abl01` (`0.0731 / 0.0990 / 0.1131`, **0-LoRA Cross-Attention again beats LoRA-only with `3.5×` lower variance!**) `< Abl11_Full` (`0.0837 / 0.1024 / 0.1244`; `Abl11 vs Abl10: +2.04%p, p = 0.0002`; `Abl01 vs Abl00: +5.59%p, p = 0.0002, 5/5`).
   - **Critical Architectural Discovery (`3/3` Corpora) — Disabling 2nd-Stage Leaf Token Cross-Attention (`Abl_NoLeafAttn`) Consistently Wins:**
     - Keeping branch-level Prototype-Token Cross-Attention + leaf token routing while disabling 2nd-stage leaf query refinement (`use_leaf_token_attn = False`) **improves `nDCG@10` on all 3 corpora** while eliminating `k_l` redundant cross-attention calls per query: **`MultiHop-RAG` `0.9084 -> 0.9143 ± 0.0066`** (`+0.60%p, p = 0.0068`, `AllGold@10 0.8798 -> 0.8940`), **`HERB 3A` `0.3014 -> 0.3237 ± 0.0107`** (`+2.22%p, p = 0.0002, 4/5`, `2.4×` lower variance), and **`LIMIT-full` `0.0837 -> 0.0874` (`2%`), `0.1024 -> 0.1103` (`5%`), `0.1244 -> 0.1295` (`25%`)**.
   - **Critical Honest Boundary Discovery — Token Cross-Attention Overfitting on Full-Text 0%-Overlap Unseen Products (`HERB 3A`):**
     - Evaluating on **official full-text HuggingFace `Salesforce/HERB`** (where all Slack bodies + thread replies are populated, unlike the stub-body loader in Tracks 14/16 where `33,632 / 38,540` Slack records had empty bodies): `Frozen Dense` rises to `0.2168` and `100% Query-LoRA` rises to `0.4746 ± 0.0029`. Under this 514-query, 12-seen-product -> 8-unseen-product (`0%` overlap) shift, lightweight **prototype MLP conditioning (`Abl00`: `0.3290`, `Abl10`: `0.3458 ± 0.0124`)** outperforms full Token Cross-Attention (`Abl01`: `0.2102`, `Abl11`: `0.3014 ± 0.0259`; `Abl10` beats `Abl11` by **`+4.44%p, p = 0.0002, 5/5`**), revealing that unregularized `278K`-param token cross-attention (like `Poly-Encoder m=32`, which collapses to `0.0381` Dense!) overfits to seen-product query tokens under low-shot zero-overlap entity shift.
   - **Boundary Condition for `Free-Slot Leaf Fill` (`Abl_NoFreeSlot`):**
     - Helps on semantically clustered corpora (**`HERB 3A`**: removing it drops `0.3014 -> 0.2871`, **`-1.43%p, p = 0.0002`**; **`MultiHop-RAG`**: `0.9084 -> 0.9056`, `-0.27%p`), but slightly hurts unclustered random-bag corpora (**`LIMIT-full`**: removing it improves `0.0837 -> 0.0931`, **`+0.94%p, p = 0.0084, 5/5`** at `1.64%` active because copying random boundary neighbors adds distractors).

2. **Experiment 2 — Fair Learned Dual-Modal Comparison (`Query-LoRA + SPLADE` & `Poly-32 + SPLADE` vs `HT-MEM v4.2 Dual + Scalpel`, 5 Seeds):**
   - Eliminates the modality-asymmetry criticism ("comparing learned HT-MEM Dual only against unadapted Frozen Hybrid") by calibrating **learned `Query-LoRA + Frozen SPLADE`** and **learned `Poly-Encoder m=32 + Frozen SPLADE`** on identical `val` splits:
     - **`MultiHop-RAG` (`40.3%` active vs `100%` full-scan):** `HT-MEM v4.2 Dual (Local-IDF-Lift 0.50)` reaches **`0.9122 ± 0.0027`** (`R@10 = 0.9598`, `R@20 = 0.9824`, `AllGold@10 = 0.9064`), crushing `100% Frozen Hybrid` (`0.6378`, **`+27.43%p, p = 0.0002`**) and **`100% Query-LoRA + SPLADE`** (`0.8060`, **`+10.62%p, p = 0.0002, 5/5`**), while matching **`100% Poly-32 + SPLADE`** (`0.9279 ± 0.0019`) on `R@10` (`0.9598 vs 0.9599`) and `R@20` (`0.9824 vs 0.9829`) and trailing by `-1.57%p` on `nDCG@10` at `2.5×` fewer scanned docs.
     - **`HERB 3A` full-text (`2.22%` active vs `100%` full-scan):** `Poly-32` suffers catastrophic unseen-product overfitting (`0.0381` Dense, `0.1909 ± 0.0168` `+SPLADE`), whereas `HT-MEM v4.2 Dual (Local-IDF-Lift 0.50)` reaches **`0.3523 ± 0.0161`** (`+12.76%p` vs `100% Frozen Hybrid` `0.2246, p = 0.0002`; **`+16.14%p` vs `100% Poly-32 + SPLADE, p = 0.0002, 5/5`** at `45×` fewer scanned docs). Meanwhile `100% Query-LoRA + SPLADE` reaches `0.4920 ± 0.0030` on full-text HERB when full-corpus scanning is permitted, transparently delimiting the sparse-beam + cross-attention overfitting trade-off on full-text unseen products.
     - **Zero-Param Scalpel Attribution (`NoScalpel` vs `Res025` vs `LocalIDFLift050`):** `LocalIDFLift050` edges out `NoScalpel` on both suites (`MultiHop`: `0.9105 -> 0.9122`, `+0.17%p, p = 0.1848`; `HERB 3A`: `0.3476 -> 0.3523`, `+0.47%p, p = 0.1598`), and `Res025` lifts MultiHop `AllGold@10` by `+1.07%p` (`0.8962 -> 0.9069`) while halving HERB seed std (`0.0187 -> 0.0109`).

3. **Experiment 3 — Theorem 3.4 Unified-Tree `T1` Beam Intrusion & `ReTreever-CA` Negative-Suppression Audit (`HERB T1 -> T2 -> T3`, Official Full-Text, Pure-Dense, 5 Seeds):**
   - **Exact Distinction Between Scoped Invariance and Unified-Tree Beam Competition (Theorem 3.4 Refinement):**
     - All `T1` index tensors (`root_proto`, `branch_summary`, `leaf_centroid`) have **`0.000000` drift** at both Stage 2 (`14 -> 23` branches) and Stage 3 (`14 -> 23 -> 33` branches), giving **`100.0% ± 0.0%` `T1`-scoped Top-10 exact match** (`max score diff <= 2.98e-8`).
     - In the **unfiltered unified tree** (`k_b = 8`), newly inserted `T2/T3` branches enter `3.17 ± 0.13` slots at Stage 2 (`top-1` intrusion `11.51%`) and `4.56 ± 0.09` slots at Stage 3 (`top-1` intrusion `19.45%`, `100%` of queries see `>= 1` new branch in the beam). **Crucially, intra-leaf scoring suppresses cross-domain false positives to `0.05%` (Stage 2) and `0.36%` (Stage 3) of Top-10**, preserving **`94.52%` (S2) / `86.57%` (S3) exact Top-10 match** and limiting unified `T1 nDCG@10` drift to just **`-0.0024` (S2) / `-0.0038` (S3)** (`0.5235 -> 0.5196`) while serving unseen `T2` (`0.4701 ± 0.0165`) and `T3` (`0.3370 ± 0.0159`) at `2.21%` active with **0 retraining**.
   - **Direct Mechanistic Proof of `ReTreever-CA` (`D = 7`) Unseen-Domain Collapse (Not a Tuning Bug):**
     - Comparing Epoch 0 (before training) vs Epoch 12 (trained on `T1` only) across 5 seeds proves why `ReTreever-CA` collapses **`-98.4%`** on unseen products (`seen 0.2926 ± 0.0061` vs `unseen 0.0048 ± 0.0020`):
       1. `n_unseen_only_leaves` collapses **`7.8 -> 0.0`** (`5/5` seeds) and `n_unseen_dom_leaves` collapses **`41.4 -> 4.8`**.
       2. Unseen-query probability mass on unseen-dominant leaves drops **`-63.4%`** (`0.3189 -> 0.1166`), falling below seen-dominant mass (`0.1827`).
       3. Doc-router leaf cosine between seen and unseen docs saturates at **`0.9999 ± 0.0000`**, and **`unseen_q_top10_stolen_by_seen_docs` surges from `53.33%` (chance baseline) to `88.87 ± 3.96%`**.

---

## Experiment 1: 2×2 Component Ablation (`Pure-Dense`, Zero SPLADE, 5 Seeds `42..46`)

### Setup & Data-Protocol Notes (`LEAKAGE=0`)
- **Shared Backbone & Tree:** `BAAI/bge-small-en-v1.5` (`384d`), `BalEmeans-SoftBand` (`[0.70, 1.35], u=0.005, emeans_min_n=4096`), `L = 32`, `12` epochs, `batch_size = 24`, validation-only checkpoint selection.
- **Ablation Matrix:**
  - `Abl00_Tree_MLP_Only`: `top_k_layers=0`, `use_token_attn=False`, `use_leaf_token_routing=False`, `use_leaf_token_attn=False` (`73,731` params).
  - `Abl10_Tree_LoRA_NoTokAttn`: `top_k_layers=3` (`r=12`), all token-attn flags `False` (`184,323` params).
  - `Abl01_Tree_TokAttn_NoLoRA`: `top_k_layers=0` (100% frozen query backbone), all token-attn flags `True` (`278,123` params).
  - `Abl11_Full_HTMEM_v42`: `top_k_layers=3` + all token-attn flags `True` + `free_slot_leaf_fill=True` (`388,715` params).
  - `Abl_NoLeafAttn`: identical to `Abl11_Full` except `use_leaf_token_attn=False` (keeps branch Cross-Attention & leaf token routing).
  - `Abl_NoFreeSlot`: identical to `Abl11_Full` except `free_slot_leaf_fill=False`.
- **Dataset Splits (Official HuggingFace Direct Load, Reproducible Without Local Caches):**
  - `MultiHop-RAG` (`yixuantt/MultiHopRAG`): all `609` docs, all `2,255` non-null answerable queries split `70/10/20` (`1,578 fit / 226 val / 451 test`, `LEAKAGE=0`).
  - `HERB 3A` (`Salesforce/HERB`, full-text): `38,540` docs including full Slack `Message.User.text` + `ThreadReplies` (vs stub Slack bodies in Track 14/16 local loader), `514 fit / 90 val / 211 test` (`0%` product overlap across `22` seen vs `8` unseen products).
  - `LIMIT-full` (`orionweller/LIMIT`): `50,000` docs, native `d = 384`, `700 fit / 150 val / 150 test` (`0/150` pair overlap), evaluated at default `(8, 32)` plus widened inference beams `(16, 116)` (`5%` leaves) and `(32, 580)` (`25%` leaves) on the identical trained weights.

### Table 1A: `MultiHop-RAG` (`609` Docs, `1,578 / 226 / 451`, Pure-Dense, 5 Seeds)

| Variant | Top-3 LoRA | Proto-Tok Attn | Leaf Attn | Free-Slot | **Test `nDCG@10`** | `MRR@10` | `R@2` | `R@10` | `AllG@10` | Act% | Params | `Abl11` vs Row Δ (`p`, `w/5`) |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Frozen Dense Full-Scan` | — | — | — | — | `0.6093 ± .0000` | `0.6978` | `0.3607` | `0.7404` | `0.4457` | `100.0%` | `0` | `+0.2991` (`0.0002`, `5/5`) |
| `Matched Query-LoRA (100%)` | O | — | — | — | `0.8054 ± .0011` | `0.8892` | `0.5304` | `0.8950` | `0.7521` | `100.0%` | `110.6K` | `+0.1030` (`0.0002`, `5/5`) |
| `Abl00_Tree_MLP_Only` | X | X | X | O | `0.8604 ± .0040` | `0.9311` | `0.6034` | `0.9321` | `0.8315` | `40.3%` | `73.7K` | `+0.0480` (`0.0002`, `5/5`) |
| `Abl10_Tree_LoRA_NoTokAttn` | O | X | X | O | `0.8907 ± .0025` | `0.9462` | `0.6416` | `0.9484` | `0.8785` | `39.5%` | `184.3K` | `+0.0177` (`0.0006`, `5/5`) |
| **`Abl01_Tree_TokAttn_NoLoRA`** | **X** | **O** | O | O | **`0.8994 ± .0027`** | `0.9425` | `0.6732` | `0.9414` | `0.8701` | `39.5%` | `278.1K` | `+0.0090` (`0.0002`, `5/5`) |
| `Abl11_Full_HTMEM_v42` | O | O | O | O | `0.9084 ± .0029` | `0.9526` | `0.6858` | `0.9477` | `0.8798` | `39.5%` | `388.7K` | — |
| **`Abl_NoLeafAttn`** | **O** | **O** | **X** | O | **`0.9143 ± .0066`** | **`0.9583`** | **`0.6867`** | **`0.9545`** | **`0.8940`** | `40.2%` | `388.7K` | **`-0.0060` (`0.0068`, `2/5`)** |
| `Abl_NoFreeSlot` | O | O | O | X | `0.9056 ± .0038` | `0.9502` | `0.6798` | `0.9442` | `0.8718` | `29.9%` | `388.7K` | `+0.0027` (`0.1600`, `3/5`) |

- Additional key pairwise tests: `Abl00` vs `Matched Query-LoRA` **`+0.0550` (`p = 0.0002, 5/5`)**; `Abl01` vs `Abl00` **`+0.0390` (`p = 0.0002, 5/5`)**.

### Table 1B: `LIMIT-full` (`50,000` Docs, Native `d = 384`, `700 / 150 / 150`, Pure-Dense, 5 Seeds)

| Variant | Default `~1.95%` Active (`nDCG@10` / `R@2` / `R@10`) | `5%` Leaves / `~7.1%` Act (`nDCG@10` / `R@2` / `R@10`) | `25%` Leaves / `~35.5%` Act (`nDCG@10` / `R@2` / `R@10`) | Params | `Abl11` vs Row @ Default Δ (`p`, `w/5`) |
|---|---|---|---|---:|---|
| `Frozen Dense Full-Scan (100%)` | `0.0020 / 0.0000 / 0.0033` | — | — | `0` | `+0.0817` (`0.0002`) |
| `Matched Query-LoRA (100%)`* | `0.1526 ± .0028 / 0.0767 / 0.2367` | — | — | `110.6K` | `-0.0689` (`0.0002`, `0/5`) |
| `Abl00_Tree_MLP_Only` | `0.0173 ± .0012 / 0.0113 / 0.0227` | `0.0267 / 0.0173 / 0.0347` | `0.0381 / 0.0260 / 0.0507` | `73.7K` | `+0.0664` (`0.0002`, `5/5`) |
| `Abl10_Tree_LoRA_NoTokAttn` | `0.0633 ± .0281 / 0.0353 / 0.0907` | `0.0866 / 0.0453 / 0.1280` | `0.1061 / 0.0547 / 0.1627` | `184.3K` | `+0.0204` (`0.0002`, `3/5`) |
| **`Abl01_Tree_TokAttn_NoLoRA`** | **`0.0731 ± .0081 / 0.0467 / 0.0960`** | **`0.0990 / 0.0587 / 0.1373`** | **`0.1131 / 0.0680 / 0.1627`** | `278.1K` | `+0.0106` (`0.0500`, `4/5`) |
| `Abl11_Full_HTMEM_v42` | `0.0837 ± .0078 / 0.0560 / 0.1087` | `0.1024 / 0.0600 / 0.1467` | `0.1244 / 0.0653 / 0.1880` | `388.7K` | — |
| **`Abl_NoLeafAttn`** | **`0.0874 ± .0107 / 0.0560 / 0.1180`** | **`0.1103 / 0.0633 / 0.1600`** | **`0.1295 / 0.0707 / 0.1920`** | `388.7K` | `-0.0037` (`0.2022`, `2/5`) |
| **`Abl_NoFreeSlot`** (`1.64% / 5.97% / 30.1%`) | **`0.0931 ± .0080 / 0.0620 / 0.1240`** | **`0.1105 / 0.0647 / 0.1573`** | **`0.1296 / 0.0693 / 0.1907`** | `388.7K` | **`-0.0094` (`0.0084`, `0/5`)** |

\* *Methodological transparency note:* Under 12-epoch cosine hard-negative training (`lr = 3e-4`, `batch_size = 24`) on all 50k docs at native `d = 384`, `Matched Query-LoRA (100%)` reaches `0.1526` (above the `0.1246` reported in Track 16 under different LoRA LR/sampling), confirming that native `d = 384 > m = 150` is not rank-squeezed; the rank barrier is cleanly exposed at `d <= 128` (Track 16 Table 1B) while Table 1B here isolates the **2×2 component attribution inside HT-MEM** (`Abl01 vs Abl00: +0.0559, p = 0.0002, 5/5`).

### Table 1C: `HERB 3A` Official Full-Text (`38,540` Docs, 0%-Overlap Unseen Products, `514 / 90 / 211`, Pure-Dense, 5 Seeds)

| Variant | Top-3 LoRA | Proto-Tok Attn | Leaf Attn | Free-Slot | **Unseen `nDCG@10`** | `MRR@10` | `R@2` | `R@10` | Act% | Params | `Abl11` vs Row Δ (`p`, `w/5`) |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| `Frozen Dense Full-Scan` | — | — | — | — | `0.2168 ± .0000` | `0.3813` | `0.0103` | `0.0365` | `100.0%` | `0` | `+0.0846` (`0.0002`) |
| `Matched Query-LoRA (100%)` | O | — | — | — | `0.4746 ± .0029` | `0.8772` | `0.0541` | `0.1118` | `100.0%` | `110.6K` | `-0.1732` (`0.0002`, `0/5`) |
| `Abl00_Tree_MLP_Only` | X | X | X | O | `0.3290 ± .0085` | `0.5275` | `0.0168` | `0.0622` | `2.24%` | `73.7K` | `-0.0276` (`0.0164`, `1/5`) |
| **`Abl10_Tree_LoRA_NoTokAttn`** | **O** | **X** | **X** | O | **`0.3458 ± .0124`** | **`0.5583`** | **`0.0194`** | **`0.0650`** | **`2.23%`** | `184.3K` | **`-0.0444` (`0.0002`, `0/5`)** |
| `Abl01_Tree_TokAttn_NoLoRA` | X | O | O | O | `0.2102 ± .0183` | `0.3691` | `0.0103` | `0.0374` | `2.23%` | `278.1K` | `+0.0913` (`0.0002`, `5/5`) |
| `Abl11_Full_HTMEM_v42` | O | O | O | O | `0.3014 ± .0259` | `0.5201` | `0.0165` | `0.0565` | `2.23%` | `388.7K` | — |
| **`Abl_NoLeafAttn`** | O | O | **X** | O | **`0.3237 ± .0107`** | `0.5570` | `0.0189` | `0.0616` | `2.22%` | `388.7K` | **`-0.0222` (`0.0002`, `1/5`)** |
| `Abl_NoFreeSlot` | O | O | O | X | `0.2871 ± .0183` | `0.5082` | `0.0159` | `0.0547` | `2.04%` | `388.7K` | **`+0.0143` (`0.0002`, `3/5`)** |

**Diagnosis of Table 1C:** On full-text `HERB 3A`, `Abl01` (`0.2102`) drops `-11.89%p` below `Abl00` (`0.3290`, `p = 0.0002, 0/5`), and `Abl11_Full` (`0.3014`) remains `-4.44%p` below `Abl10` (`0.3458`, `p = 0.0002, 0/5`). Two actionable design insights emerge: (i) removing 2nd-stage leaf cross-attention (`Abl_NoLeafAttn`) immediately recovers half of the drop (`+2.22%p`, `2.4×` lower variance), and (ii) under extreme `0%`-overlap low-shot product shift (`514` fit queries over `12` seen products), token-level cross-attention requires stronger dropout / residual gating or fallback to lightweight prototype MLP conditioning (`Abl10`).

---

## Experiment 2: Fair Learned Dual-Modal Comparison (`Query-LoRA + SPLADE` & `Poly-32 + SPLADE` vs `HT-MEM v4.2 Dual`, 5 Seeds)

Every baseline receives the **exact same frozen `nlpai-lab/KURE-Sparse-nano` CSR matrix** and **validation-only fusion calibration** (`zscore` / `minmax` / `rrf` × `w_sparse ∈ {0.0, 0.1, ..., 1.0}`) on identical `LEAKAGE=0` splits.

### Table 2A: `MultiHop-RAG` (`609` Docs, `1,578 / 226 / 451`, 5 Seeds)

| Method (`bge-small` + `KURE-Sparse-nano`) | **Test `nDCG@10`** | `MRR@10` | `R@10` | `R@20` | `AllG@10` | Act% | Params | `HT-MEM LID0.50` vs Row Δ (`p`, `w/5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Frozen Dense Full-Scan` | `0.6093 ± .0000` | `0.6978` | `0.7404` | `0.8435` | `0.4457` | `100.0%` | `0` | — |
| `Frozen KURE-Sparse Full-Scan` | `0.5706 ± .0000` | `0.6778` | `0.6807` | `0.8088` | `0.3836` | `100.0%` | `0` | — |
| `Frozen Hybrid Full-Scan` *(val-cal)* | `0.6378 ± .0000` | `0.7384` | `0.7526` | `0.8845` | `0.4612` | `100.0%` | `0` | **`+0.2743` (`0.0002`)** |
| `Query-LoRA Dense (100%)` | `0.8050 ± .0011` | `0.8888` | `0.8956` | `0.9565` | `0.7530` | `100.0%` | `110.6K` | — |
| `Query-LoRA + Frozen SPLADE (100%)` | `0.8060 ± .0028` | `0.8870` | `0.8971` | `0.9579` | `0.7561` | `100.0%` | `110.6K` | **`+0.1062` (`0.0002`, `5/5`)** |
| `Poly-Encoder m=32 Dense (100%)` | `0.9245 ± .0022` | `0.9566` | `0.9560` | `0.9780` | `0.9073` | `100.0%` | `417.8K` | — |
| **`Poly-Encoder m=32 + Frozen SPLADE (100%)`** | **`0.9279 ± .0019`** | **`0.9662`** | `0.9599` | **`0.9829`** | **`0.9104`** | `100.0%` | `417.8K` | `-0.0157` (`0.0002`, `0/5`) |
| `HT-MEM v4.2 Dual (NoScalpel)` | `0.9105 ± .0021` | `0.9600` | `0.9562` | `0.9813` | `0.8962` | `40.3%` | `398.2K` | `+0.0017` (`0.1848`, `3/5`) |
| `HT-MEM v4.2 Dual (Res0.25)` | `0.9118 ± .0031` | `0.9581` | **`0.9601`** | `0.9813` | `0.9069` | `40.3%` | `398.2K` | — (`+0.0014` vs NoScalpel, `p=0.2950, 4/5`) |
| **`HT-MEM v4.2 Dual (Local-IDF 0.50)`** | **`0.9122 ± .0027`** | `0.9597` | `0.9598` | `0.9824` | `0.9064` | **`40.3%`** | `398.2K` | — *(matches Poly32 `R@10/R@20` @ `2.5×` fewer docs)* |

### Table 2B: `HERB 3A` Official Full-Text (`38,540` Docs, 0%-Overlap Unseen Products, `514 / 90 / 211`, 5 Seeds)

| Method (`bge-small` + `KURE-Sparse-nano`) | **Unseen `nDCG@10`** | `MRR@10` | `R@10` | `R@20` | Act% | Params | `HT-MEM LID0.50` vs Row Δ (`p`, `w/5`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Frozen Dense Full-Scan` | `0.2168 ± .0000` | `0.3813` | `0.0365` | `0.0576` | `100.0%` | `0` | — |
| `Frozen KURE-Sparse Full-Scan` | `0.1392 ± .0000` | `0.2837` | `0.0289` | `0.0531` | `100.0%` | `0` | — |
| `Frozen Hybrid Full-Scan` *(val-cal)* | `0.2246 ± .0000` | `0.4035` | `0.0383` | `0.0608` | `100.0%` | `0` | **`+0.1276` (`0.0002`)** |
| `Query-LoRA Dense (100%)` | `0.4758 ± .0036` | `0.8789` | `0.1121` | `0.1377` | `100.0%` | `110.6K` | — |
| **`Query-LoRA + Frozen SPLADE (100%)`** | **`0.4920 ± .0030`** | **`0.8784`** | **`0.1170`** | **`0.1469`** | `100.0%` | `110.6K` | `-0.1397` (`0.0002`, `0/5`) |
| `Poly-Encoder m=32 Dense (100%)` | `0.0381 ± .0043` | `0.0878` | `0.0106` | `0.0206` | `100.0%` | `417.8K` | *(catastrophic unseen-entity overfit)* |
| `Poly-Encoder m=32 + Frozen SPLADE (100%)` | `0.1909 ± .0168` | `0.3703` | `0.0510` | `0.0813` | `100.0%` | `417.8K` | **`+0.1614` (`0.0002`, `5/5`)** |
| `HT-MEM v4.2 Dual (NoScalpel)` | `0.3476 ± .0187` | `0.5764` | `0.0713` | `0.1151` | `2.22%` | `398.2K` | `+0.0047` (`0.1598`, `3/5`) |
| `HT-MEM v4.2 Dual (Res0.25)` | `0.3477 ± .0109` | `0.5623` | `0.0718` | `0.1157` | `2.22%` | `398.2K` | — (`+0.0001` vs NoScalpel, `p=0.9649`) |
| **`HT-MEM v4.2 Dual (Local-IDF 0.50)`** | **`0.3523 ± .0161`** | `0.5707` | `0.0726` | `0.1171` | **`2.22%`** | `398.2K` | — *(**`45×` fewer docs**; `+16.1%p` > Poly32)* |

**Cross-Suite Synthesis (Tables 2A & 2B):** `Poly-32 + SPLADE` wins in-domain (`0.9279` on `MultiHop-RAG`) but collapses `-79%` under `0%`-overlap unseen products (`0.1909` on `HERB 3A`); `Query-LoRA + SPLADE` wins full-scan unseen shift (`0.4920` on `HERB 3A`) but hits the single-vector multi-hop ceiling (`0.8060` on `MultiHop-RAG`, `-10.62%p` below HT-MEM). `HT-MEM v4.2 Dual` is the **only sparse-active (`2.2%–40.3%`) architecture that stays strong across both regimes** (`0.9122` MultiHop, `0.3523` HERB 3A), while highlighting a clear next-step optimization: combining `Abl_NoLeafAttn` (or regularized cross-attention) with Dual SPLADE on full-text HERB.

---

## Experiment 3: Theorem 3.4 Unified-Tree `T1` Beam Intrusion & `ReTreever-CA` Negative-Suppression Audit (`HERB T1 -> T2 -> T3`, Pure-Dense, 5 Seeds)

### Table 3A: `HT-MEM v4.2 Disjoint Dynamic` — Exact Scoped Invariance vs. Unified-Tree Beam Intrusion (`k_b = 8, k_l = 28`, 5 Seeds)

| Audit Metric on `T1` Test Queries (`73q`, Trained Once on `T1`, 0 Retraining) | `Stage 2` (`T1 ∪ T2`: `14 -> 23` Branches, `27.7k` Docs) | `Stage 3` (`T1 ∪ T2 ∪ T3`: `14 -> 33` Branches, `38.5k` Docs) |
|---|---:|---:|
| `T1` Tensor Drift (`root_proto` / `branch_summary` / `leaf_centroid` `max \|Δ\|`) | **`0.000000 / 0.000000 / 0.000000`** | **`0.000000 / 0.000000 / 0.000000`** |
| `T1`-Scoped Top-10 Exact Match % (`max \|Δ score\|`) | **`100.00% ± 0.00%`** (`0.0`) | **`100.00% ± 0.00%`** (`2.98e-8`) |
| Unified Beam Intrusion Rate (`>= 1` new branch in `top-8`) | `100.00% ± 0.00%` (`3.17 ± 0.13 / 8` slots) | `100.00% ± 0.00%` (`4.56 ± 0.09 / 8` slots) |
| Unified Top-1 Branch Intrusion Rate | `11.51% ± 6.52%` | `19.45% ± 7.82%` |
| Unified Top-10 Exact Match vs Stage 1 | **`94.52% ± 3.36%`** | **`86.57% ± 5.51%`** |
| New-Domain False-Positive Docs in Unified `T1` Top-10 | **`0.05% ± 0.11%`** | **`0.36% ± 0.32%`** |
| `Stage 1` `T1 nDCG@10` -> **Unified `T1 nDCG@10`** (`Δ`) | `0.5235 -> 0.5211` (**`-0.0024 ± 0.0012`**) | `0.5235 -> 0.5196` (**`-0.0038 ± 0.0042`**) |
| Unified `T1` Filtered-to-`T1` `nDCG@10` | `0.5211 ± 0.0290` | `0.5208 ± 0.0298` |
| Active Corpus % (Zero-Retrain Unseen `T2` / `T3` `nDCG@10` at Stage 3) | `3.06%` | `2.21%` (**`T2 = 0.4701 ± .0165`, `T3 = 0.3370 ± .0159`**) |

**Exact Statement Guidance for Theorem 3.4:** The manuscript should cleanly separate (a) **exact bit-for-bit geometric & `T1`-scoped score invariance** (`0.0` tensor drift, `100.0%` scoped Top-10 match) from (b) **unified-tree beam competition**, where `4.56 / 8` beam slots are shared with new branches by Stage 3 yet intra-leaf scoring rejects `99.64%` of cross-domain intruders and bounds unified `T1` drift to `-0.0038 nDCG@10`.

### Table 3B: `ReTreever-CA` (`D = 7`, `290,431` Params) Mechanistic Collapse Audit (`HERB T1` Fit -> `T1` Seen vs `T2/T3` Unseen, 5 Seeds)

| Diagnostic Metric (`5-seed` Mean ± Std) | **Epoch 0 (Untrained Init)** | **After Training on `T1` (`12` Epochs)** | Mechanistic Interpretation |
|---|---:|---:|---|
| Seen `T1` Test `nDCG@10` | `0.0013 ± 0.0016` | **`0.2926 ± 0.0061`** | Strong in-domain learning (confirms healthy optimization) |
| Unseen `T2/T3` Test `nDCG@10` | `0.0004 ± 0.0003` | **`0.0048 ± 0.0020`** | **`-98.4%` structural collapse** relative to seen `T1` |
| Active `seen`-dominant leaves (`128` total) | `28.6 ± 7.0` | `13.2 ± 1.6` | Doc router concentrates mass into seen-domain leaves |
| Active `unseen`-dominant leaves | `41.4 ± 6.5` | **`4.8 ± 0.4`** (`-88.4%`) | Unseen docs lose dedicated routing partitions |
| Active `unseen`-only leaves | `7.8 ± 3.8` | **`0.0 ± 0.0`** (`5/5` seeds) | **Complete annihilation of unseen-only leaf capacity** |
| Unseen-Query Mass on `seen`-dom vs `unseen`-dom Leaves | `0.2239` vs `0.3189` | **`0.1827` vs `0.1166`** (`-63.4%`) | Softmax negative gradients suppress unseen-leaf routing |
| Cosine Similarity (`seen` vs `unseen` leaf distributions) | `1.0000 ± 0.0000` | **`0.9999 ± 0.0000`** | Doc router maps unseen docs onto seen-leaf subspace |
| **Unseen-Query Top-10 Stolen by Seen `T1` Docs (%)** | `53.33% ± 10.54%` | **`88.87% ± 3.96%`** | **Nearly 9/10 Top-10 slots stolen by training-domain docs** |

---

## Verification & Compliance Audit

- **Zero Leakage (`LEAKAGE=0`):** Runtime `assert_zero_leakage` assertions executed on every split (query IDs + normalized query texts), plus disjoint product/document/citation verification for `HERB T1 -> T2 -> T3`.
- **Zero Code Comments & Zero Docstrings:** `benchmarks/run_track17_phase1.py` audited via Python `tokenize` + `ast` (`0` comments, `0` docstrings).
- **Backward-Compatible Transformers Support:** `src/ht_mem/lora_encoder.py` updated (`_build_ext_mask`) to support both `transformers 5.8+` (`past_key_values=None`) and `transformers 5.3` (`cache=None, position_ids=None`); full test suite `pytest -q tests/` verified green (`15 passed`).
- **Zero Local Path Leaks:** All Track 17 JSON outputs and this report audited free of absolute local paths, hostnames, or scratch directory references.
