# Track 21: Which rankings are possible, and which survive pruning?

The two experiments answer different questions. `limit_capacity.py` is a label-aware feasibility audit, with no test of learning. `run_track21.py` learns from training queries only and compares candidate policies on held-out queries. Both use the same BGE model revision. Neither experiment estimates a universal dimension threshold or a deployment speedup.

## Reproduction

From the repository root, with Python 3.12:

```sh
uv venv --python 3.12
uv pip install -e '.[dev,bench]' transformers==4.57.6 torch==2.15.0 numpy==2.5.5 scipy==1.18.1 pyarrow==26.0.1 huggingface-hub==0.36.2
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
.venv/bin/python benchmarks/limit_capacity.py
.venv/bin/python benchmarks/run_track21.py
.venv/bin/python -m pytest -q
```

The scripts pin Hub snapshots and write to [results/track21](results/track21/). Set `HF_HUB_OFFLINE=1` when the snapshots are cached. The recorded run used an M4 Max, MPS for BEIR document encoding, CPU for all training, LIMIT encoding and ranking. Device, library and floating-point differences can change learned scores. The scripts fail on an ambiguous LP margin, a failed nested refinement, a violated score bound or a single ordered top-10 mismatch.

## Why numerical rank is insufficient

The old unmasked score matrix has 150 rows. Rank 150 rules out that **matrix** as a 128-dimensional dot product; it says nothing about the minimum rank that gives the same binary decisions. In particular a pair can be picked by a degree-two trigonometric polynomial, regardless of corpus size. See [Wang et al.](https://arxiv.org/abs/2601.20844) for the general dimension result and [Weller et al.](https://arxiv.org/abs/2508.21038) for the benchmark.

On the 46 documents of [LIMIT-small](https://huggingface.co/datasets/orionweller/LIMIT-small), the constructed 4D unit keys give a strictly positive top-two gap on 1,000/1,000 queries (minimum 0.00003002). The oracle uses the two judged IDs to construct its query, and substitutes keys; it is not an encoder.

We next hold keys fixed within each dimension: BGE CLS, 512 tokens, centered corpus PCA, then row normalization. For every distinct sign pattern in each block, maximize the minimum signed affine score with each weight and bias in [-1,1]. Positive margin is equivalent to separability by rescaling. Each block has independent coefficients; the query margin is the minimum of block optima. HiGHS feasibility tolerances are 1e-9, the positive cutoff is 1e-7, and the script checks the achieved primal margin. These are numerical classifications, not exact rational infeasibility certificates.

| Dimension | Flat | 2 blocks | 4 blocks | 8 blocks |
|---|---:|---:|---:|---:|
| 4 | 270 | 736–745 | 940–944 | 999 |
| 8 | 889 | 987–992 | 999–1,000 | 1,000 |
| 16 | 1,000 | 1,000 | 1,000 | 1,000 |

Counts are out of 1,000; ranges span seeds 42–44. We recursively bisect a permuted ID list. A child can copy its parent's coefficients, so refinement cannot reduce the optimum. Random splits isolate added degrees of freedom. They do not establish that semantic clustering, a shared head, a bounded update or a pruned tree learns the oracle. At 16 dimensions the flat control already saturates. [Per-query margins](results/track21/limit.csv) and [summary](results/track21/limit.json).

## What the screen guarantees

`ht_mem.poly_screen.PolyScreen(head, keys).search(views, k)` uses the existing dense `score_single_cands` reranker. Supply the fitted `MultiViewTreeHead`, a document matrix in row-ID order and the M by d views of one query. It stores a CPU float64 snapshot; rebuild after key changes. It does not operate on fused sparse scores or path bonuses. The proof is in the manuscript. The method reads the entire matrix once for the mean view and scores all views only on survivors. Keeping equality at the cutoff and stable row order protects ties. The floating-point slack is a numerical precaution, not an interval-arithmetic proof.

The reference ranks all keys with the same learned views and temperature. Mean uses the average view alone. Fixed16 restricts the same scores to the 16 highest means. Tree runs the standard float32 tree with four branches and eight leaves, without sparse features. Its visited slots can include duplicates. The screen, fixed and mean arms all need a linear scan; tree does not. Counts are not elapsed time. The model uses balanced k-means, default IntraNeg8 and query LoRA, three epochs, batch 32, no validation selection. Documents concatenate title and text, truncated to 256 tokens; queries use the BGE prefix and 128-token limit.

We use the official positive train/test qrels of [SciFact](https://huggingface.co/datasets/BeIR/scifact) and [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus). Excluding test IDs and case-folded, whitespace-normalized test texts removes 2/809 and 4/2,590 training queries respectively. This controls exact query reuse only. The corpus is shared, and pretraining exposure and paraphrase overlap are unknown. The fixed training path now retains final weights when no validation scores exist. The old code silently restored initialization in this case; the defect does not establish which historical runs, if any, were affected.

Per-seed CSVs contain one row per query in sorted ID order. `*_exact` requires equality of all ten IDs in order, `*_overlap` is set intersection divided by ten, and each method's score is repository nDCG@10 (gain `2^grade - 1`). `tree_active_pct` is the run mean repeated for context. `radius_candidates` uses the looser Cauchy bound alone. The summary averages over seeds and queries; intervals resample paired **queries after averaging seeds**, with 10,000 draws and seed 2026. They are marginal percentile intervals conditional on the three trained models, not uncertainty over new training runs.

| Measure | [SciFact](results/track21/scifact.json) | [NFCorpus](results/track21/nfcorpus.json) |
|---|---:|---:|
| Documents / test queries | 5,183 / 300 | 3,633 / 323 |
| Full = screen = Fixed16 nDCG@10 | 0.80330 | 0.34354 |
| Mean / tree nDCG@10 | 0.80330 / 0.70337 | 0.34334 / 0.26249 |
| Screen minus tree, paired 95% interval | [0.07444, 0.12665] | [0.06581, 0.09710] |
| Mean ordered matches | 892/900 | 836/969 |
| Screen and Fixed16 ordered matches, each | 900/900 | 969/969 |
| Mean survivors, radius only → screen | 25.08 → 10.63 | 508.66 → 157.53 |
| Screen survivors p95 / maximum | 13 / 16 | 874.2 / 3,572 |
| Screen mean survivors by seed 42 / 43 / 44 | 10.57 / 10.64 / 10.67 | 45.38 / 347.37 / 79.85 |

The bound held for 8,185,077 query-document scores. Fixed16 reproduced the full ranking in every run too, and spent fewer reranking calls on average on NFCorpus. The advantage of screening is the guarantee, not better observed relevance than Fixed16. A counterexample in `tests/test_poly_screen.py` puts the actual winner below 16 higher mean scores. NFCorpus also shows why average work alone is misleading. No comparison here matches the tree's memory traffic or establishes lower wall time, and the query-level intervals do not establish a gain over the mean alone.

## Limits of the earlier record

- [Track 19 LIMIT](results/track19_v50_unified/results_t19b_limit128_3seed.json) reports zero repeated test pairs but 46/46 target documents shared with training. It tests combinations of seen targets, not new targets. Numerical score rank and a rounded mean cosine do not certify a sign-rank lower bound or identical views.
- The [200k precheck](results/track19_v50_unified/results_t19b_scale200k_crossover.json) logs test scores for all three backbones, including rejected ones, and 9/1,000 repeated gold pairs. This does not prove selection on test scores. It prevents independently establishing blind selection from the archive. The 1M index build does not extend the trained crossover to 1M.
- Historical bootstrap tables do not ship all query-level predictions and training entry points. Treat reported p-values as exploratory. A non-significant contrast is not equivalence. IntraNeg8 donation materially strengthens the flat baseline; the sparse and dense arms also have different encoders and costs.
- An unchanged old subtree says nothing about union routing, candidate-dependent normalization, distractors or the cost of re-ranking. The new guarantee is for the fixed dense score only. Test larger corpora, new target documents, a disjoint development protocol and matched latency/memory budgets before extrapolating.
