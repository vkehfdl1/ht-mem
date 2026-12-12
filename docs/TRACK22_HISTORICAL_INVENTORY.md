# Track 22 Historical Results Inventory & Provenance Audit (`e87c9c7`)

> **Epistemic Boundary:** This inventory audits archived result files, git history, branches, runner scripts, data paths, and internal arithmetic aggregates at commit `e87c9c7`. Passing internal aggregate checks (CSV-to-JSON sums, part-to-combined equality, per-seed mean/std consistency, and parity delta checks) verifies **internal numerical consistency of archived artifacts only**. It does **not** verify or imply that re-running training, clustering, or evaluation reproduces any archived number.

## 1. Coverage & Runnability Summary

- **Base commit:** `e87c9c774f7f7ffb13f7cd6449efb91b52427510` (`bench/track22-reproduction`, matching `paper/track21-beir-audit`)
- **Pre-Track22 archived results at `e87c9c7`:** **`70 / 70`** files accounted for (exact 1:1 match with `git ls-files docs/results` and `git ls-tree -r --name-only e87c9c7 -- docs/results`).
- **Unmerged branch-only results (not in `e87c9c7`):** **`8`** additional JSON files across 3 remote branches (`origin/exp/track17-academic-validation`, `origin/exp/track18-qspg-softcell`, `origin/feat/icml-academic-storyline`), plus **`2`** unmerged runner scripts (`benchmarks/run_track17_phase1.py`, `benchmarks/exp_qspg_softcell.py`).
- **Missing / doc-only tracks:** **Track 8** does not exist anywhere in git history (`docs/` or `docs/results/`). **Track 20** (`docs/TRACK20_GRAPH_PAGERANK_EXPERIMENT.md`, merged in `fb1bbd3`) is doc-only with no archived JSON/CSV output under `docs/results/`.
- **Machine-readable companion:** `docs/results/track22/inventory.json` is the baseline manifest. `benchmarks/inventory22.py` independently checks the manifest and aggregates against immutable Git objects.

### Runnability Classification Counts (`e87c9c7`, N = 70)

| Classification | Count | Definition |
|---|---:|---|
| `runnable_original` | 10 | Self-contained original runner committed in `benchmarks/` at `e87c9c7` with pinned HuggingFace dataset & model revisions (`benchmarks/limit_capacity.py`, `benchmarks/run_track21.py`). |
| `runnable_original_external_data` | 2 | Original runner committed in `benchmarks/` (`verify_e2e_bundle_parity.py`, `verify_rust_vs_python.py`) + `ht-mem-cli`, but full real-corpus execution requires an unversioned external `--data-root` / `--bench-root` (`bench_loaders.py`, `.npz` caches, external Track 9/11/15 modules). Stage 1 synthetic parity in `verify_rust_vs_python.py` is self-contained. |
| `reconstruction` | 49 | Original experiment runner script was never committed to git (only named in `docs/TRACK*.md` or omitted), but core engine operators exist in `src/ht_mem/` and underlying public datasets/models are documented so a new script could reconstruct the protocol (subject to version/hardware drift). |
| `archived_only` | 9 | Original runner is absent **and** either depends on removed v3/v4.0 codepaths (`VectorE2E`, `Hopfield-Delta`, exact-delta, coupled `beta>0` clustering), unarchived LLM-generated synthetic queries (Track 10), synthetic 1M manifold/hardware profiles (Tracks 1, 6 Part C, 15 Part B), or unarchived rank probes. |
| **Total (`e87c9c7`)** | **70** | Matches `git ls-files docs/results` at `e87c9c7`. |

---

## 2. Complete Inventory of All 70 Pre-Track22 Files at `e87c9c7`

### 2.1 Parity & Serving (`2` files)

| Path | Commit | Family | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|---|---|
| `docs/results/e2e_bundle_parity_and_bench.json` | `c922277` | v4.2 E2E Bundle Parity | MultiHop-RAG (609d, 265 test; 85/15 fit/val in runner) | `42` (in runner) | nDCG@10, MRR@10, Recall@10, AllGold@10, top1/exact-top10 parity, max score diff, latency/QPS, JSONL stream | `benchmarks/verify_e2e_bundle_parity.py` + `ht-mem-cli search-bundle` (needs external `--data-root`) | `runnable_original_external_data` |
| `docs/results/rust_v42_parity_and_bench.json` | `1f29fc5` | v4.2 Rust Operator & Real-Corpus Parity | Stage 1: synth 640x64 (50q); Stage 2: MultiHop EG2, LegalBench EG2, HERB 38.5k BGE, FiQA BGE, 100k d=3 | Stage 1: `101/202`; Stage 2: `42` | top1/exact-top10 match %, set overlap %, max score diff, nDCG@10, latency/speedup | `benchmarks/verify_rust_vs_python.py` + `ht-mem-cli` (Stage 1 self-contained; Stage 2 needs external `--bench-root`) | `runnable_original_external_data` |

### 2.2 Tracks 1–4 (`8` files, commit `f1ab3dd`, doc: `docs/HT_MEM_BENCHMARK_REPORT.md`)

| Path | Family | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|---|
| `docs/results/track1_1m_scaling.json` | Track 1 (1M Scaling) | 38.5k HERB / 115.8k real + synthetic manifold up to 1,000,000d (384d) | `42` (doc) | median_nn_cos, build_s, RAM MB, active %, CPU 1q ms, recall@10 | Unversioned external Track 1 script (partial FiQA L=3 overlap in `benchmarks/run_v4_benchmark.py`) | `archived_only` |
| `docs/results/track1_zero_label_v4.json` | Track 1 (Zero-Label Cold) | MultiHop-RAG, HippoCamp, HERB 38.5k, SciFact | `42` (doc) | nDCG@5/10/20/100, MRR@10, Recall@5/10/20/100, AllGold@10, latency | Unversioned external Track 1 script (covers removed Hopfield/exact-delta ablations) | `archived_only` |
| `docs/results/track2_ablations.json` | Track 2 (TextE2E Ablations) | MultiHop-RAG, HippoCamp, HERB 3A, HERB 3B | `42` (doc) | nDCG@5/10/20/100, MRR@10, Recall@5/10/20/100, AllGold@10 | Unversioned external Track 2 script (`benchmarks/run_v4_benchmark.py` covers subset with `--data-root`) | `reconstruction` |
| `docs/results/track2_texte2e_v3_final.json` | Track 2 (v3 Final 1h/2h) | MultiHop-RAG, HippoCamp, HERB 3A, HERB 3B | `42` (doc) | nDCG@5/10/20/100, MRR@10, Recall@5/10/20/100, AllGold@10 | Unversioned external v3 script (legacy v3 head variants) | `archived_only` |
| `docs/results/track3_v3_ablation.txt` | Track 3 (v3 VectorE2E/Hopfield/Delta) | MultiHop (609d, 750/132/265), HippoCamp (1,532d, 346/60/174), HERB 3B (38,540d, 485/85/245), SciFact (5,183d, 686/121/300) | `42` (doc) | nDCG@10, MRR@10, Recall@10/20, AllGold@10, active %, latency | Unversioned external Track 3 script (VectorE2E/Hopfield/exact-delta removed in `dec1269`) | `archived_only` |
| `docs/results/track4_kure_herb_seed77.json` | Track 4 (KURE-Sparse HERB) | HERB 38.5k intra-corpus | `77` (filename/doc) | nDCG@10, MRR@10, Recall@10, Recall@20 | Unversioned external Track 4 script (`SparseHTMem`/`HybridHTMemEngine` in `src/ht_mem/sparse_ht_mem.py`) | `reconstruction` |
| `docs/results/track4_kure_sparse_all4.json` | Track 4 (KURE-Sparse 4 Corpora) | MultiHop-RAG, HippoCamp, HERB 3A/3B, SciFact | `42` (doc) | nDCG@10, MRR@10, Recall@10, Recall@20, AllGold@10 | Unversioned external Track 4 script | `reconstruction` |
| `docs/results/track4_spladev3_all4.json` | Track 4 (SPLADE-v3 4 Corpora) | MultiHop-RAG, HippoCamp, HERB 3A/3B, SciFact | `42` (doc) | nDCG@10, MRR@10, Recall@10, Recall@20, AllGold@10 | Unversioned external Track 4 script (needs gated `naver/splade-v3`) | `reconstruction` |

### 2.3 Track 5 — Tree Geometry & K-Means Pathology (`6` files, commit `1e4e75d`, doc: `docs/TRACK5_TREE_GEOMETRY_AND_KMEANS.md`)

All 6 files ran under `seed=42`, `LEAKAGE=0`, `compute_exact=False, use_hopfield_relax=False`. Original Track 5 scripts were never committed to git.

| Path | Datasets & Splits | Scoring / Metrics | Runnability |
|---|---|---|---|
| `docs/results/track5_kmeans_geometry/part_a_failure_decomp.json` | MultiHop (609d), HippoCamp (1,532d), SciFact (5,183d), HERB intra (38.5k), FiQA (57.6k) | nDCG@5/10/20/100, MRR@10, Recall@5/10/20/100, AllGold@10, tree health & failure decomp | `reconstruction` |
| `docs/results/track5_kmeans_geometry/part_b_cold_sweep.json` | SciFact (5,183d), HERB intra (38.5k), FiQA (57.6k) | Full retrieval metrics, active %, latency | `reconstruction` |
| `docs/results/track5_kmeans_geometry/part_b_e2e_geometry.json` | SciFact (5,183d), HERB intra (38.5k) | Full retrieval metrics (E2E geometry sweep) | `reconstruction` |
| `docs/results/track5_kmeans_geometry/part_c_fiqa_soft_bal.json` | FiQA (57,638d) | Full retrieval metrics, `fill_ratio_pct`, `overlap_factor` | `reconstruction` |
| `docs/results/track5_kmeans_geometry/part_c_fix1_fix2.json` | SciFact L48, HERB L48/L96, FiQA L48/L96 | Full retrieval metrics (cold & E2E) | `reconstruction` |
| `docs/results/track5_kmeans_geometry/part_c_fix3_drift.json` | HERB 22 old -> 8 new products (`product_sequential` & `fully_shuffled`) | Full retrieval metrics, `ann_at_10_pct`, drift decomposition | `reconstruction` |

### 2.4 Track 6 — EmbeddingGemma-2 & Hardware Profile (`3` files, commit `8469ba0`, doc: `docs/TRACK6_EMBEDDINGGEMMA2_AND_HARDWARE.md`)

Doc names external scripts (`run_part_a_inspect_and_cache.py`, `run_part_b_benchmarks.py`, `run_part_c_hardware_profile.py`, `data_gemma2.py`, `gemma2_backbone.py`, `texte2e_runner.py`); none are in git. `seed=42`, `torch 2.15.0`, `transformers 5.26.0`, Apple M4 Max MPS `bf16`.

| Path | Datasets & Splits | Scoring / Metrics | Runnability |
|---|---|---|---|
| `docs/results/track6_embeddinggemma2_texte2e/results_part_a.json` | MultiHop (609d, 750/132/265), HippoCamp (1,532d), SciFact (5,183d) | Full retrieval metrics, bf16 vs fp32 cosine & nDCG parity | `reconstruction` |
| `docs/results/track6_embeddinggemma2_texte2e/results_part_b.json` | MultiHop (609d), HippoCamp (1,532d), SciFact (5,183d) | Full retrieval metrics (L2 r12, fp32 vs bf16, ablations) | `reconstruction` |
| `docs/results/track6_embeddinggemma2_texte2e/results_part_c.json` | MultiHop (750 fit), SciFact (5,183d) M4 Max isolated subprocess profiles | RSS/MPS GB, docs/s, prefix cache MB, step ms, serving ms, checkpoint sizes | `archived_only` |

### 2.5 Track 7 — Joint Single-Tree Dense + SPLADE Hybrid (`3` files, commit `830e74e`, doc: `docs/TRACK7_JOINT_SINGLE_TREE_HYBRID.md`)

All 3 files ran under `seed=42`, `LEAKAGE=0`; scripts not in git.

| Path | Datasets & Splits | Scoring / Metrics | Runnability |
|---|---|---|---|
| `docs/results/track7_joint_hybrid_tree/results_track7_all4.json` | MultiHop-RAG, HippoCamp, HERB 3A/3B, SciFact | nDCG@10, MRR@10, Recall@10/20, AllGold@10, learned `alpha_score` | `reconstruction` |
| `docs/results/track7_joint_hybrid_tree/results_track7_beta020.json` | MultiHop-RAG, HippoCamp, HERB 3A/3B, SciFact (coupled clustering `beta=0.20`) | Same metrics (coupled clustering `beta>0` rejected & abandoned) | `archived_only` |
| `docs/results/track7_joint_hybrid_tree/test_herb_r256.json` | HERB 38.5k (rank-256 probe) | nDCG@10, MRR@10, Recall@10/20 | `archived_only` |

### 2.6 Track 9 — v4.1 Dual-Modal O(1) Single-Tree Core (`7` files, commit `8324c7e`, doc: `docs/TRACK9_V41_DUAL_MODAL_O1.md`)

Original Track 9 runner scripts were never committed to git; core operators exist in `src/ht_mem/`.

| Path | Datasets & Splits | Seeds | Scoring / Metrics | Runnability |
|---|---|---|---|---|
| `docs/results/track9_v41_core/results_cold_scalpel_diag.json` | MultiHop (bge/gemma2), HippoCamp (bge/gemma2), HERB 3A/3B (bge) | `42` (3B: `77`) | Full retrieval metrics, naive vs balanced stats, cold dual scalpel modes | `reconstruction` |
| `docs/results/track9_v41_core/results_herb_3a_bge.json` | HERB 3A (38,540d, 514/90/211, bge-small + KURE) | `42` (doc) | Full retrieval metrics, RAM MB, latency | `reconstruction` |
| `docs/results/track9_v41_core/results_herb_3b_bge.json` | HERB 3B (38,540d, 485/85/245, bge-small + KURE) | `77` (doc sec. 6) | Full retrieval metrics, RAM MB, latency | `reconstruction` |
| `docs/results/track9_v41_core/results_hippocamp_bge.json` | HippoCamp (1,532d, 346/60/174, bge-small + KURE) | `42` (doc) | Full retrieval metrics, RAM MB, latency | `reconstruction` |
| `docs/results/track9_v41_core/results_hippocamp_gemma2.json` | HippoCamp (1,532d, 346/60/174, EG2-271M + KURE) | `42` (doc) | Full retrieval metrics, RAM MB, latency | `reconstruction` |
| `docs/results/track9_v41_core/results_multihop_bge.json` | MultiHop-RAG (609d, 750/132/265, bge-small + KURE) | `42` (doc) | Full retrieval metrics, RAM MB, latency | `reconstruction` |
| `docs/results/track9_v41_core/results_multihop_gemma2.json` | MultiHop-RAG (609d, 750/132/265, EG2-271M + KURE) | `42` (doc) | Full retrieval metrics, RAM MB, latency | `reconstruction` |

### 2.7 Tracks 10–13 (`9` files)

| Path | Commit | Family | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|---|---|
| `docs/results/track10_zero_query_selftrain/results_track10_zero_query.json` | `65e7d08` | Track 10 (Zero-Query LLM Synth) | MultiHop (609d), NFCorpus (3,633d), HERB 38.5k (3A/3B) + few-shot bridge | `42` (doc) | Full retrieval metrics, synth filter pass rates | Unversioned external scripts named in `TRACK10_ZERO_QUERY_SELF_TRAINING.md` (`run_part1_generate_synth.py`..`run_part4_fewshot_bridge.py`, `synth_generator.py`); LLM-generated queries not archived | `archived_only` |
| `docs/results/track11_domain_benchmarks/audit_saturation.json` | `de7c00d` | Track 11 (Domain Saturation Audit) | NFCorpus (3,633d, 2568/322/323), CoSQA, LegalBench-RAG, FiQA | `42` (doc) | Frozen backbone nDCG@10 saturation, KURE-Sparse nDCG@10, leakage audit | Unversioned external `run_track11.py`, `domain_datasets.py` | `reconstruction` |
| `docs/results/track11_domain_benchmarks/results_track11_domains.json` | `de7c00d` | Track 11 (Domain Benchmarks) | NFCorpus, LegalBench-RAG, CoSQA, FiQA (EG2 main, BGE secondary, few-shot) | `42` (doc) | Full retrieval metrics + embedded `saturation_audit` (identical to `audit_saturation.json`) | Unversioned external `run_track11.py`, `domain_datasets.py`, `models_v41.py` | `reconstruction` |
| `docs/results/track12_symmetric_lora_showdown/pilot_val_tuning.json` | `0c74e87` | Track 12 (Sym-LoRA Val Pilot) | MultiHop-RAG val (132q, bge-small) | `42` (JSON) | val nDCG@10 hyperparameter sweep (Top3 vs All12) | Unversioned external `run_pilot_val_tuning.py` | `reconstruction` |
| `docs/results/track12_symmetric_lora_showdown/results_part_a_bge.json` | `0c74e87` | Track 12 (Sym-LoRA Part A BGE) | MultiHop (609d, 750/132/265), HippoCamp (1,532d), HERB 3A, HERB 3B | `42` (JSON) | Full retrieval metrics, re-embed time | Unversioned external `run_part_a_bge_showdown.py`, `bge_symmetric_lora.py` | `reconstruction` |
| `docs/results/track12_symmetric_lora_showdown/results_part_b_gemma2.json` | `0c74e87` | Track 12 (Sym-LoRA Part B EG2) | MultiHop (609d), HippoCamp (1,532d), EG2-271M | `42` (JSON) | Full retrieval metrics, re-embed time | Unversioned external `run_part_b_gemma2_showdown.py`, `gemma2_symmetric_lora.py` | `reconstruction` |
| `docs/results/track12_symmetric_lora_showdown/results_part_c_synergy.json` | `0c74e87` | Track 12 (Sym-LoRA Part C Synergy) | MultiHop (609d, bge-small) | `42` (JSON) | Full retrieval metrics | Unversioned external `run_part_c_synergy.py` | `reconstruction` |
| `docs/results/track12_symmetric_lora_showdown/results_track12_showdown.json` | `0c74e87` | Track 12 (Combined Showdown) | Exact aggregation of the 4 Track 12 part JSONs | `42` (JSON) | Identical to 4 part JSONs | Unversioned Track 12 combiner (exact equality verified) | `reconstruction` |
| `docs/results/track13_pure_doc_coldstart/results_track13_pure_doc.json` | `7ad27d7` | Track 13 (LLM-Free Pure-Doc) | MultiHop (EG2/bge), LegalBench (EG2), CoSQA (EG2), HERB 38.5k (bge) + few-shot | `42` (JSON) | Full retrieval metrics, `informative_frac` hygiene gate, Track 10/11 refs | Unversioned external `run_part1_p0_and_day0.py`, `run_part2_fewshot_bridge.py`, `pure_doc_crops.py`, `compile_results.py` | `reconstruction` |

### 2.8 Tracks 14–17 (`14` files)

| Path | Commit | Family | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|---|---|
| `docs/results/track14_limit_and_icml_scale/results_track14_5seed_competitors.json` | `1d2f913` | Track 14 (5-Seed Competitors) | MultiHop (bge/EG2, 609d), HERB 3A (bge, 38,540d) | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10 (mean/std `ddof=1` + bootstrap) | Unversioned `run_part_b_5seed_competitors.py`, `t14_baselines.py` (ReTreever helper in `benchmarks/retreever_baseline.py`) | `reconstruction` |
| `docs/results/track14_limit_and_icml_scale/results_track14_limit.json` | `1d2f913` | Track 14 (LIMIT) | LIMIT-small (46d) & LIMIT-full (50,000d), 150 test q, bge & EG2 | `42` | nDCG@10, MRR@10, Recall@2/5/10/20/100, AllGold@10 | Unversioned `run_part_a_limit.py` | `reconstruction` |
| `docs/results/track14_limit_and_icml_scale/results_track14_msmarco_scale.json` | `1d2f913` | Track 14 (MS MARCO 300k) | MS MARCO 300k (fit=2000, val=300, dev=1000, DL19=43, bge-small) | `42` | nDCG@10, MRR@10, Recall@10/20/100, AllGold@10, RAM, build_s, latency | Unversioned `run_part_c_msmarco_scale.py` (Slurm `gpu01` RTX PRO 6000) | `reconstruction` |
| `docs/results/track15_emeans_benchmark/results_part_0_api_micro.json` | `cbb932f` | Track 15 (e-means API & Micro) | MultiHop EG2, LegalBench EG2, HERB 38.5k BGE, FiQA BGE (M4 Max CPU 4t) | `42` (doc) | `faiss` API probe, root clustering time, MSE, balance | Unversioned `run_part_0_api_micro.py`, `emeans_partitioners.py` (dead links in `TRACK15_EMEANS_BENCHMARK.md`) | `reconstruction` |
| `docs/results/track15_emeans_benchmark/results_part_a_rag_corpora.json` | `cbb932f` | Track 15 (e-means RAG Corpora) | Cold: MultiHop/LegalBench/HERB/FiQA; TextE2E: MultiHop/LegalBench/HERB 3A/3B | `42` | Full retrieval metrics, build_s, fill/balance | Unversioned `run_part_a_rag_corpora.py` (also imported by `benchmarks/verify_rust_vs_python.py` Stage 2) | `reconstruction` |
| `docs/results/track15_emeans_benchmark/results_part_b_scale_gpu01.json` | `cbb932f` | Track 15 (e-means 300k/1M gpu01) | MS MARCO 300k & 1M (dev=1000, DL19=43), flat k=36/1024 + depth-3 + tiered | `42` | Retrieval metrics, GPU/CPU Triton clustering time, MSE | Unversioned `run_part_b_scale_gpu01.py`, `run_part_b_tiered_verify.py` (RTX PRO 6000 Blackwell) | `archived_only` |
| `docs/results/track16_icml_strengthening/results_exp1_limit_beam_sweep.json` | `dfa4b11` | Track 16 (LIMIT Beam Sweep) | LIMIT-full (50,000d) & LIMIT-small (46d), 150 test q, bge-small pure-dense | `42` | nDCG@10, MRR@10, Recall@2/5/10/20/100, AllGold@10, active % | Unversioned Slurm Track 16 script | `reconstruction` |
| `docs/results/track16_icml_strengthening/results_exp2_herb_continual_stream.json` | `dfa4b11` | Track 16 (HERB T1->T2->T3) | HERB 3-stage stream (17,956 -> 38,540d, zero retrain after T1, bge pure-dense) | `[42..46]` | nDCG@10, MRR@10, Recall@10/20 (5-seed `ddof=1` + stage-3 significance) | Unversioned Slurm Track 16 script | `reconstruction` |
| `docs/results/track16_icml_strengthening/results_exp3_v42_5seed_unification.json` | `dfa4b11` | Track 16 (v4.2 5-Seed Unification) | HERB 3A (38,540d), MultiHop-RAG (609d), bge-small | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10 (5-seed `ddof=1` + bootstrap) | Unversioned Slurm Track 16 script | `reconstruction` |
| `docs/results/track17_fair_audit/results_suite_a_5seed_killer_baselines.json` | `9ca9202` | Track 17 (Fair Audit Suite A) | HERB 3A (38,540d, 514/90/211), MultiHop-RAG (609d, 750/132/265), bge-small | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10, CPU 4t bs=1 ms (`ddof=1`) | Unversioned Track 17 fair-audit script (distinct from branch-only `run_track17_phase1.py`) | `reconstruction` |
| `docs/results/track17_fair_audit/results_suite_b_continual_fair.json` | `9ca9202` | Track 17 (Fair Audit Suite B) | HERB T1->T2->T3 continual stream (17,956 -> 38,540d, bge pure-dense) | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, drift, CPU 4t ms (`ddof=1`) | Unversioned Track 17 fair-audit script | `reconstruction` |
| `docs/results/track17_fair_audit/results_suite_c_symlora_v421.json` | `9ca9202` | Track 17 (Fair Audit Suite C) | MultiHop (609d), HippoCamp (1,532d), HERB 3A, HERB 3B (bge-small) | `[42..44]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10 (3-seed `ddof=1`) | Unversioned Track 17 fair-audit script | `reconstruction` |
| `docs/results/track17_fair_audit/results_suite_d_domains_fair.json` | `9ca9202` | Track 17 (Fair Audit Suite D) | NFCorpus, LegalBench-RAG, CoSQA, CoSQA-dedup-unique, FiQA (EG2 + KURE) | `42` | nDCG@10, MRR@10, Recall@2/5/10/20/100, AllGold@10, CPU 4t bs=1 ms | Unversioned Track 17 fair-audit script | `reconstruction` |
| `docs/results/track17_fair_audit/results_suite_e_limit_3seed_unmasked.json` | `9ca9202` | Track 17 (Fair Audit Suite E) | LIMIT-full (50,000d, 150 test q), d=128 & d=384, bge pure-dense unmasked | `[42..44]` (`split_seed=42`) | nDCG@10, MRR@10, Recall@2, Recall@10 (3-seed `ddof=1`) | Unversioned Track 17 fair-audit script | `reconstruction` |

### 2.9 Track 19 — Unified v5.0 (`PolyTree-32` + `HNSW-Poly32`) (`8` files, commit `e4426a8`, doc: `docs/TRACK19_UNIFIED_V5_BENCHMARK.md`)

All 8 Track 19 runner scripts were never committed to git; `MultiViewTreeHead` (`polytree`) and `HNSWMultiViewIndex` live in `src/ht_mem/` and Rust v0.5.0 serving lives in `crates/`.

| Path | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|
| `docs/results/track19_v50_unified/results_t19a_continual_5seed.json` | HERB T1->T2->T3 (17,956 -> 38,540d, bge-small, zero retrain after T1) | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, drift, latency (5-seed `ddof=1` + stage-3 sig) | Unversioned Track 19A script (M4 Max) | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19a_herb3a_multihop_5seed.json` | HERB 3A (38,540d, 514/90/211), MultiHop-RAG (609d, 750/132/265), bge-small | `[42..46]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10, latency (5-seed `ddof=1`) | Unversioned Track 19A script (M4 Max) | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19a_rust_e2e_polytree.json` | MultiHop-RAG (609d, 265 test q, bge-small, `polytree` head) | `42` | nDCG@10, MRR@10, Recall@10, AllGold@10, top1/exact-top10 parity, CPU/Metal latency/QPS, JSONL | Unversioned PolyTree variant of `benchmarks/verify_e2e_bundle_parity.py` + `ht-mem-cli` v0.5.0 | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19a_symlora_3seed.json` | MultiHop (609d), HippoCamp (1,532d), HERB 3A, HERB 3B (bge-small) | `[42..44]` | nDCG@10, MRR@10, Recall@10/20, AllGold@10 (3-seed `ddof=1`) | Unversioned Track 19A script | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19b_domains_fair.json` | NFCorpus (3,633d), CoSQA-dedup-unique, FiQA (57,638d), EG2 + KURE | `42` | nDCG@10, MRR@10, Recall@2/5/10/20/100, AllGold@10, CPU 4t ms | Unversioned Track 19B Slurm script | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19b_legalbench_3seed.json` | LegalBench-RAG (18,278d, 3621/517/1034, EG2 + KURE) | `[42..44]` | Full retrieval metrics (raw `per_seed.methods` + 3-seed `ddof=1` + sig) | Unversioned Track 19B Slurm script | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19b_limit128_3seed.json` | LIMIT-full (50,000d, 150 test q, d=128, bge pure-dense) | `[42..44]` (`split_seed=42`) | nDCG@10, MRR@10, Recall@2/10, beam sweep + HNSW-Poly32 (`ddof=1`) | Unversioned Track 19B Slurm script | `reconstruction` |
| `docs/results/track19_v50_unified/results_t19b_scale200k_crossover.json` | BeIR/HotpotQA 200k (200,000d, 3000/400/1000, `sup-simcse-bert-base-uncased`) | `[42..44]` | Full retrieval metrics, latency (raw `per_seed.methods` + 3-seed `ddof=1` + sig) | Unversioned Track 19B Slurm script | `reconstruction` |

### 2.10 Track 21 — Frozen-Key Capacity & Certified PolyScreen (`10` files, commits `3256776` & `976f300`, doc: `docs/TRACK21_FROZEN_CAPACITY_AND_SCREENING.md`)

All 10 files have self-contained, pinned-revision original runners in `benchmarks/`.

| Path | Commit | Datasets & Splits | Seeds | Scoring / Metrics | Runner Provenance | Runnability |
|---|---|---|---|---|---|---|
| `docs/results/track21/limit.csv` | `3256776` | `orionweller/LIMIT-small` rev `956e57a6` (46d, 1,000q; BGE rev `5c38ec7c` PCA d=4,8,16) | `[42, 43, 44]` | Per-query LP margins (`circle4_gap` + 30 flat/bisected cols) | `benchmarks/limit_capacity.py` | `runnable_original` |
| `docs/results/track21/limit.json` | `3256776` | Same | `[42, 43, 44]` | `min_circle_gap`, `strictly_realizable` (>1e-7) over 31 cols | `benchmarks/limit_capacity.py` | `runnable_original` |
| `docs/results/track21/nfcorpus-42.csv` | `976f300` | `BeIR/nfcorpus` rev `b5026a0e` + qrels `a451b3b2` (3,633d, 2,586 train, 4 removed, 323 test) | `42` | Per-query radius, width, max_lift, candidates, nDCG@10/exact/overlap (`full/screen/mean/fixed16/tree`) | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/nfcorpus-43.csv` | `976f300` | Same | `43` | Same | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/nfcorpus-44.csv` | `976f300` | Same | `44` | Same | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/nfcorpus.json` | `976f300` | Same | `[42, 43, 44]` (CI rng `2026`) | 3-seed means, p95/max candidates, bootstrap 95% CIs | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/scifact-42.csv` | `976f300` | `BeIR/scifact` rev `b3b53356` + qrels `2938d17d` (5,183d, 807 train, 2 removed, 300 test) | `42` | Per-query PolyScreen bound & ranking audit | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/scifact-43.csv` | `976f300` | Same | `43` | Same | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/scifact-44.csv` | `976f300` | Same | `44` | Same | `benchmarks/run_track21.py` | `runnable_original` |
| `docs/results/track21/scifact.json` | `976f300` | Same | `[42, 43, 44]` (CI rng `2026`) | 3-seed means, p95/max candidates, bootstrap 95% CIs | `benchmarks/run_track21.py` | `runnable_original` |

---

## 3. Missing / Unmerged Suites in Branches & Git History

Git branch inspection (`git ls-tree` across all remote refs) revealed **8 archived results files**, **2 self-contained runner scripts**, and **2 documentation reports** that exist on unmerged remote branches and are **absent from `e87c9c7`**:

| Remote Branch | Commit | Missing Results / Runner / Doc Paths | Runnability & Key Notes |
|---|---|---|---|
| `origin/exp/track17-academic-validation` | `2f19b80` | `docs/results/track17_academic_validation/results_exp1_2x2_ablation.json`<br>`docs/results/track17_academic_validation/results_exp2_fair_dual_hybrid.json`<br>`docs/results/track17_academic_validation/results_exp3_intrusion_and_retreever_audit.json`<br>`benchmarks/run_track17_phase1.py` (2,107 LOC)<br>`docs/TRACK17_ACADEMIC_VALIDATION.md` | `runnable_original_other_branch`: Self-contained HF loaders (`Salesforce/HERB`, `yixuantt/MultiHopRAG`, `orionweller/LIMIT`); default cache `/tmp/htmem_t17/cache`, output `/tmp/htmem_t17/results`. Note: `exp1` and `exp2` compute `std` with **`ddof=0`**, unlike `e87c9c7` Track 14/16/17/19 (`ddof=1`). |
| `origin/exp/track18-qspg-softcell` | `35c85b6` | `docs/results/track18_qspg_softcell/qspg_v2_fiqa.json`<br>`docs/results/track18_qspg_softcell/qspg_v2_mh_nf.json`<br>`benchmarks/exp_qspg_softcell.py` (1,030 LOC)<br>`docs/TRACK18_QSPG_SOFTCELL_BENCHMARK.md` | `runnable_original_other_branch`: Self-contained HF loaders (`BeIR` FiQA/NFCorpus, MultiHop-RAG), seed `42`. |
| `origin/feat/icml-academic-storyline` | `c4eb714` | `docs/results/track18_icml_mechanistic/results_same_tree_herb3a.json`<br>`docs/results/track18_icml_mechanistic/results_same_tree_multihop.json`<br>`docs/results/track18_icml_mechanistic/results_w1_and_scaling.json` | `archived_only`: No runner committed on branch; `same_tree_*` use 5 seeds (`ddof=1`). |
| *(absent)* | — | **Track 8** | No doc, script, or results directory exists anywhere in git history. |
| `main` / `e87c9c7` | `8aff98b` | **Track 20** (`docs/TRACK20_GRAPH_PAGERANK_EXPERIMENT.md`) | Doc-only record of opt-in PageRank/PPR experiment (`seed=42`); no archived `docs/results/track20*` files or runner script. |

---

## 4. Overlooked Runner & Data Paths

1. **External unversioned `--data-root` / `--bench-root` dependencies in committed runners:**
   - `benchmarks/run_v4_benchmark.py` requires `--data-root` (or `HTMEM_BENCH_ROOT`) containing unversioned `bench_loaders.py` (`load_herb_enterprise`, `load_hippocamp_multidomain`, `load_multihop_rag`), `cache/fiqa_bge_small.npz`, `cache/herb_38k_bge_small.npz`, `track2_e2e_lora/cache/multihop_rag_bge_small.npz`, and `track2_e2e_lora/cache/hippocamp_bge_small.npz`. It prints stdout lines only (no JSON output).
   - `benchmarks/verify_e2e_bundle_parity.py` requires `--data-root` with unversioned `bench_loaders.py` (`load_multihop_rag`) and `track2_e2e_lora/cache/multihop_rag_bge_small.npz`, plus `--rust-bin`.
   - `benchmarks/verify_rust_vs_python.py` Stage 1 is self-contained (synthetic 640x64), but Stage 2 (`run_stage2_real_corpora`) requires `--bench-root` containing unversioned `track15_emeans_benchmark/run_part_a_rag_corpora.py` (`load_corpus_bench`), `track11_domain_benchmarks/`, and `track9_v41_core/`.
2. **Helper-only benchmark module:** `benchmarks/retreever_baseline.py` exposes `ReTreeverTree` and `ReTreeverTrainer` with no CLI entrypoint.
3. **Overlooked Rust runners:** `crates/ht-mem-cli/src/main.rs` (`inspect`, `build`, `query`, `search-bundle` — required by parity runners) and `crates/ht-mem/examples/quickstart.rs`.
4. **Hardcoded figure generator:** `paper/make_paper_figures.py` (758 LOC) generates all 5 PDFs in `paper/figures/` from **hardcoded arrays** rather than reading `docs/results/*.json`.
5. **Dead script links in Track 15 docs:** `docs/TRACK15_EMEANS_BENCHMARK.md` links to `docs/results/track15_emeans_benchmark/*.py` (`audit_clean_code.py`, `emeans_partitioners.py`, `run_part_0_api_micro.py`, `run_part_a_rag_corpora.py`, `run_part_b_scale_gpu01.py`, `run_part_b_tiered_verify.py`), none of which exist in git.
6. **External temp paths in branch-only runners:** `origin/exp/track17-academic-validation:benchmarks/run_track17_phase1.py` defaults to `--cache-dir /tmp/htmem_t17/cache` and `--out-dir /tmp/htmem_t17/results`.

---

## 5. Aggregate & Internal Consistency Checks (`26 / 26` Passed)

All deterministic aggregate checks implemented in `benchmarks/inventory22.py` passed with zero discrepancies (note: 4-decimal rounding in stored `per_seed` arrays bounds mean/std reconstruction error to `<= 1e-4`):

| Check | Scope | Result | Max Observed Error / Detail |
|---|---|---|---|
| `track21/limit.csv -> limit.json` | 1,000 rows, 31 columns | PASS | `min_circle_gap` diff `0.00e+00`, `0/31` count mismatches |
| `track21/nfcorpus-{42,43,44}.csv -> nfcorpus.json` | 3 x 323 rows, bootstrap rng `2026` | PASS | `max_mean_err=0.00e+00`, `p95/max/ci95_err=0.00e+00` |
| `track21/scifact-{42,43,44}.csv -> scifact.json` | 3 x 300 rows, bootstrap rng `2026` | PASS | `max_mean_err=0.00e+00`, `p95/max/ci95_err=0.00e+00` |
| `track12` combined vs 4 part JSONs | `pilot_val_tuning`, `part_a`, `part_b`, `part_c` | PASS | Exact structural equality (`True` for all 4) |
| `track11` `audit_saturation.json` vs `results_track11_domains.json` | `saturation_audit` key | PASS | Exact structural equality (`True`) |
| Parity deltas (`e2e_bundle_parity_and_bench.json`, `results_t19a_rust_e2e_polytree.json`) | 16 + 23 delta fields | PASS | `max_err=0.00e+00` |
| Track 19B raw `per_seed.methods` -> `summary.per_seed` | LegalBench (162 blocks), Scale 200k (174 blocks) | PASS | `max_err=5.00e-05`, `0` outliers |
| `{mean, std, per_seed}` across 13 `e87c9c7` JSONs (Tracks 14, 16, 17, 19) | 1,576 blocks total | PASS | `ddof=1` for multiple seeds; 15 singleton entries store zero, which is not an uncertainty estimate. Tolerance `1e-4`. |
| Multi-seed `{mean, std, per_seed}` across 4 branch-only JSONs (Track 17 acad., Track 18 mech.) | 386 blocks total | PASS | Track 17 acad. uses **`ddof=0`** (336 blocks); Track 18 mech. uses **`ddof=1`** (50 blocks); `0` outliers |

---

## 6. Verification Commands & Evidence

Run from a checkout containing the three branch commits above, using the Track 21 environment:

```bash
git ls-tree -r --name-only e87c9c7 -- docs/results | wc -l
python -m benchmarks.inventory22
```
