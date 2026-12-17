# Track 22: What survives a change of keys, queries or scale?

Start from the [historical inventory](TRACK22_HISTORICAL_INVENTORY.md) for the
distinction between a repeatable experiment, a reconstructed input pipeline,
and an arithmetic check. The [raw tables](results/track22/) retain failures.
All comparisons below were run on the same 64 GiB Apple M4 Max. The machine
was shared with other training jobs. These measurements do not estimate
dedicated-host throughput.

## Reproduction

Use the [Track 21 environment](TRACK21_FROZEN_CAPACITY_AND_SCREENING.md).
Run the commands from the repository root, with Python 3.12 on PATH. Use a
scratch volume with at least 50 GB free for the Wikipedia inputs and maps.
Run `benchmarks.transfer22` before `scale22.py`: it saves the encoded views
and temperature needed by the latter. Preload the Hub snapshots when offline.

```sh
export RUN_TMP="$(mktemp -d)"
export TMPDIR="$RUN_TMP" OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
mkdir "$RUN_TMP/replay" "$RUN_TMP/wiki"
ROOT="$PWD"
(cd "$RUN_TMP/replay" && python "$ROOT/benchmarks/limit_capacity.py" && python "$ROOT/benchmarks/run_track21.py")
cargo build -p ht-mem-cli --release --features accelerate,metal
export CLI="$(cargo metadata --format-version 1 --no-deps | python -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')/release/ht-mem"
python benchmarks/verify_rust_vs_python.py --rust-bin "$CLI" --out-json "$RUN_TMP/operators.json"
python benchmarks/replay22.py
python -m benchmarks.inventory22
python -m benchmarks.block22
python -m benchmarks.evidence22
python -m benchmarks.transfer22
curl -fsSL --parallel --parallel-max 3 -o "$RUN_TMP/wiki/emb_00#1.npy" 'https://huggingface.co/datasets/olmer/wiki_bge_small_en_embeddings/resolve/729e917050ea8dbec5dcda59ab86b637484d1553/data/en/embs/emb_00[0-9].npy'
python benchmarks/scale22.py 1
python benchmarks/scale22.py 10
python benchmarks/scale22.py 1 --interleaved
python benchmarks/scale22.py 10 --interleaved
```

The macOS build uses Metal; for CPU-only operation omit the feature flags.
The inventory uses Git objects `e87c9c7`, `2f19b80`, `35c85b6`, `c4eb714`.
Review the JSON reports before removing the scratch directory. The scale
runner writes `double-*.npy` in scratch, not to the source corpus. Keep
the mapped arrays immutable for the lifetime of `PolyScreen(copy_keys=False)`.

## Frozen-key capacity versus generalization

On [LIMIT-small](https://huggingface.co/datasets/orionweller/LIMIT-small),
we hold 200 unique pairs out of 1,000 using permutation seed 42 and use
the other 800 for training. No pair or normalized query appears in both.
This new split is separate from the historical 700/150/150 protocol.
CLS query features remain 384-dimensional. Corpus PCA, key normalization
and the three recursive block partitions reproduce the Track 21 audit.
Only the keys are compressed. For every row we check feasibility against
the same partition's LP, never giving the learner the optimal coefficients.

`BlockAffineHead` predicts directions and biases with a shared query network,
gated by each block's normalized key sum. It has no trainable block IDs.
One group and eight groups have identical parameter counts at each dimension.
Fit uses AdamW (0.002), 50 epochs, 64 queries per batch, cross entropy with
uniform mass on positive keys and temperature 0.1. Success here means both
positive scores strictly exceed all negatives, not partial recall.

| Key dimension | Fit: flat / 8 groups | Held out: flat / 8 groups | Held-out LP: flat / 8 groups |
|---:|---:|---:|---:|
| 4 | 19.46% / 83.75% | 0.17% / 0.17% | 26.0% / 100% |
| 8 | 65.08% / 96.04% | 0% / 0% | 90.5% / 100% |
| 16 | 98.38% / 99.63% | 0% / 0.17% | 100% / 100% |

These are three-seed means, not independent queries across seeds.
The extra capacity is learnable on seen pairs and almost useless for
predicting new ones from these features alone. [Raw rows](results/track22/block.csv).

**Exploratory follow-up with document text.** After seeing that gap we trained
a six-input MLP on unigram, bigram and trigram overlaps and their IDF sums.
This uses the full document text at query time. We project its score vector
onto the column space of each block's augmented keys `[V, 1]`. The projection
is exactly the identity on that block if it has full row rank. If the
second-to-third evidence gap exceeds twice the maximum absolute projection
error, the top pair is unchanged. The CSV's `safe` is a sufficient condition
relative to the neural evidence, not a ground-truth guarantee.

| Same 200 test queries | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Unprojected IDF overlap | 200 | 200 | 200 |
| Unprojected learned evidence | 200 | 200 | 200 |
| Flat projection, 4D | 16 | 13 | 13 |
| Eight blocks, 4D | 193 | 196 | 197 |
| Flat projection, 8D | 71 | 69 | 69 |
| Eight blocks, 8D | 200 | 200 | 200 |

The lexical control saturates. This is a test of information retention,
not a neural improvement over lexical retrieval, a faster retrieval path
or evidence that the original query-only model generalized.
[Evidence rows](results/track22/evidence.csv).

## Transfer and candidate fidelity

The only supervised source is SciFact (807 training queries after normalized
text exclusion against all four test sets). Training uses final checkpoints
at fixed epochs, not target-domain checkpoint selection. Evaluate all original
queries on the corresponding corpora. The shared affine model uses 32 balanced
spherical clusters (seed 42), an additive query anchor, five epochs, batch 64
and temperature 0.04. Its matched flat control uses one group. The separate
PolyTree model uses three epochs, batch 32 and query LoRA as in Track 21.
All three use seeds 42–44. Corpus-specific prototypes are computed from keys
without judgments. These arms differ in architecture and training cost.

| Natural queries | Queries | Frozen | Flat | Block | Full PolyTree | Block minus flat, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| SciFact | 300 | .7005 | .7546 | .7576 | .8033 | [-.00055, .00653] |
| NFCorpus | 323 | .3461 | .1823 | .1849 | .3380 | [.00049, .00461] |
| SciDocs | 1,000 | .2035 | .0704 | .0706 | .1897 | [-.00082, .00118] |
| ArguAna | 1,406 | .5753 | .2884 | .2871 | .5502 | [-.00340, .00068] |

Scores are repository nDCG@10, gain `2^rel - 1`. These are marginal
10,000-draw query bootstrap intervals after averaging paired differences over
seeds. They do not adjust for multiple testing or include training uncertainty.
ArguAna excludes same-ID documents from retrieval; five qrels refer to missing
documents, retained as zero credit. Source labels are disjoint from target
training by construction; pretraining exposure is not ruled out. Every
adapted scorer trails frozen BGE on every external dataset. Do not transfer
the source checkpoint blindly.

For paired stress, concatenate the first 16 views of query `i` with the last
16 of `i + floor(n/2)` modulo `n` in sorted query-ID order. Grade against the
union of judgments using maximum grade, removing both query IDs. These are
constructed queries with dependent pairs, not a new official BEIR split.
For excluded documents the screens fetch extra positions before filtering.
Fixed16 uses the 16 largest mean scores, reranked exactly. If the gap from
mean rank 10 to 17 exceeds the one-group width, no excluded document can
enter the exhaustive top ten. This sufficient condition held for 9,078 of
9,087 natural query-seed rows and none of the paired rows. Fixed16 missed
0 natural lists and 8,782 paired lists. Failing the certificate does not
imply an error.

**Two-group control.** Keep the original view order, split into halves, and
compute a separate interval for each. The softmax mass of a group is not
generally one half. Bound it with the ratio of the groups' partition sums,
using Jensen's inequality for a lower bound and the secant of the exponential
for an upper bound. `PolyScreen.search_grouped` keeps every item whose upper
endpoint meets the tenth-largest lower endpoint. It computes full 32-view
scores in batches of at most 16,384 survivors. `width` is the maximum
per-document interval length in this mode; `radius` is the larger within-group
radius. Both refer to one index or shard. The real-arithmetic theorem assumes
finite fixed weights and keys; the numerical slack is not directed rounding.

| Query-seed observations | Fixed16 misses | One-group mean reranked | Two-group mean reranked | Two-group p95 / max |
|---|---:|---:|---:|---:|
| 9,087 natural | 0 | 10.91 | 10.87 | 12 / 19 |
| 9,087 paired | 8,782 | 13,397.32 | 11.47 | 14 / 24 |

The two screens matched exhaustive ranking in all 18,174 cases. Scoring
just the two group means by the same softmax and reranking the best 16
(`proxy16`) also matched every list here. This is an important control:
the paired-query failure is specific to the **single** mean. The two-group
certificate adapts its budget and proves inclusion; no measured relevance
gain over `proxy16` is claimed. The static proxy can still fail: repeat
the two opposing views of the rank-17 counterexample within each group,
so that both group means are identical. The paired construction favors
the grouping; arbitrary or interleaved views may yield loose bounds.

## Wikipedia ranking benchmark

The 384-dimensional inputs are the first one or ten million-row shards
of [Wikipedia BGE vectors](https://huggingface.co/datasets/olmer/wiki_bge_small_en_embeddings/tree/729e917050ea8dbec5dcda59ab86b637484d1553/data/en/embs).
All ten distinct input hashes matched their LFS SHA-256 digests. No document
tiling. The query vectors are the first 12 SciDocs test inputs in sorted ID
order, natural and paired, from seed 42. A second training run produced
identical tensors for all 24 inputs. They have no Wikipedia labels. Ordered
top-ten fidelity to exhaustive scoring is the only quality metric here.

Each screen reranks to ten **per million-row shard**, then merges the winners.
With a fixed tie order no global winner can be outside its own local top ten.
Both fixed budgets select 16 globally. The one-group screen reads each key
once for its bound, the two-group screen twice. Candidate counts only measure
subsequent 32-view scoring. Full uses the same 16,384-row batch limit.

### Latency and resident memory

PyTorch 2.15.0, CPU, four threads, one query at a time. No setup, query
encoding or index creation in the timer. We ran two protocols:

* [1M](results/track22/scale1.json) and [10M](results/track22/scale10.json)
  give a new process for each of four methods, one warm-up query, and peak
  RSS including runtime and file-backed memory. The 10M double matrix was
  split between internal (shard zero) and external SSD storage. The 10M
  exhaustive run ranged from 909 to 84,956 ms. Its first 16 queries took
  49–85 seconds each while the last eight took less than 1.5 seconds each.
  These separate process timings cannot support a speedup ratio.
* After observing that drift, we added [interleaved 1M](results/track22/interleaved1.json)
  and [interleaved 10M](results/track22/interleaved10.json). In one process,
  warm all five methods once, then rotate the starting method by one per
  input. The `proxy16` arm uses the equivalent sigmoid expression for pooling
  two equally sized groups. The original four methods must reproduce every
  previous ID list. Wall time includes candidate selection and merging.
  The 10M run recorded 3,898 major page faults during timed calls; no samples
  were discarded. We did not measure a separate peak RSS for `proxy16`.

The table uses the interleaved median / linear p95 in ms and separate-process
peak RSS in decimal GB. Each mode has only 12 samples. The two maps occupy
3.072 and 30.72 GB before overhead.

| Keys | Method | Natural | Paired | Paired mean rescored | Peak GB |
|---:|---|---:|---:|---:|---:|
| 1M | Full | 90.1 / 94.4 | 90.1 / 91.0 | 1,000,000 | 4.67 |
| 1M | Fixed16 | 15.0 / 15.6 | 14.6 / 15.9 | 16 | 4.68 |
| 1M | Proxy16 | 29.0 / 30.1 | 28.4 / 29.8 | 16 | — |
| 1M | One group | 14.5 / 15.2 | 134.6 / 139.3 | 1,000,000 | 4.78 |
| 1M | Two groups | 30.9 / 31.9 | 31.1 / 31.9 | 12.08 | 4.76 |
| 10M | Full | 901.5 / 1,043.0 | 956.4 / 1,165.7 | 10,000,000 | 30.80 |
| 10M | Fixed16 | 144.3 / 155.7 | 148.4 / 187.3 | 16 | 32.63 |
| 10M | Proxy16 | 289.6 / 333.2 | 296.5 / 322.2 | 16 | — |
| 10M | One group | 150.9 / 249.4 | 1,360.7 / 1,493.3 | 10,000,000 | 32.43 |
| 10M | Two groups | 315.0 / 379.6 | 315.2 / 524.3 | 115.83 | 32.05 |

All methods matched every natural ranking. On paired inputs only Fixed16
missed, 12/12 at both scales. The grouped certificate is useful when a
single mean loses the ordering but the views within each group stay close.
The empirical cost of certification over Proxy16 was 6.3% at 10M on pairs.
Neither time nor memory is sublinear in the number of keys.

## What was reproduced

The isolated rerun produced all seven Track 21 CSVs byte for byte (2,869
rows), plus three equal JSONs after removing elapsed time. Ten Rust operators
had 100% top-ten agreement with Python. [Machine-readable check](results/track22/replay.json).
The separately reconstructed [v4 suite](results/track22/v4.txt) completed all
five rows. The historical script still prints `v4` while calling the installed
default PolyTree head. The [bundle replay](results/track22/bundle.json)
matched Python on all 265 MultiHop queries for each CPU and Metal setting.
See [input contracts](../benchmarks/legacy22/README.md). This tests parity
on shared inputs, not identity with historical splits.

**Rust shared-index replay.** The [validation report](results/track22/validation.json)
describes the reconstructed arrays. On [identical indexes](results/track22/real-parity.json),
MultiHop (265 queries), LegalBench (1,034) and FiQA (648) matched every
ordered dense and dual top ten. HERB did not:

| HERB comparison | Ordered matches | Different rank positions | Absolute nDCG@10 difference |
|---|---:|---:|---:|
| Dense | 174/211 | 91 | .001450 |
| Dual | 184/211 | 75 | .000475 |
| Neural dual, random token states | 172/200 | 77 | Not evaluated |

For each disagreement, `differing_ranks` gives the zero-based query offset,
one-based rank, both row IDs and scores, and distance between the two keys.
All 243 positions exchanged distinct documents with zero dense distance
and, for dual scoring, zero sparse distance. There were 37,912 unique dense
rows among 38,540. Equal keys do not imply equal judgments. This explains
why score agreement is insufficient to establish ID or metric parity.
The historical 100% result does not extend to this reconstruction. Neither
freshly reclustered trees nor a trained HERB neural reranker are being tested
for exact agreement here.

The pre-Track 22 manifest has 70 results. Of these, 49 lack their original
generator here and nine depend on removed paths or unavailable inputs.
We cannot infer a historical seed, split or training trace from a table.
The numerical checks on 1,962 groups of values from Git history are separate
from the model runs. The academic Track 17 branch is distinct from the
Track 17 fair-audit tables in the main history.

### Recovering the two unmerged runners

Use an absolute Python environment on PATH and start from a clean scratch
directory. Each subshell imports `ht_mem` from the specified historical tree.
The Track 18 MultiHop loader needs the same external LTR export as the
legacy adapter. In this replay we copied an existing embedding cache into
`track18/cache` before running; omit that copy for fresh BGE encoding.
Retraining with cached features is not independent re-encoding.

```sh
mkdir "$RUN_TMP/track17" "$RUN_TMP/track18"
git archive 2f19b80 src benchmarks | tar -x -C "$RUN_TMP/track17"
git archive 35c85b6 src benchmarks | tar -x -C "$RUN_TMP/track18"
(
  cd "$RUN_TMP/track17"
  export PYTHONPATH="$PWD/src"
  python -u benchmarks/run_track17_phase1.py --cache-dir "$PWD/cache" --out-dir "$PWD/results"
)
(
  cd "$RUN_TMP/track18"
  export PYTHONPATH="$PWD/src"
  python -u benchmarks/exp_qspg_softcell.py --suites multihop nfcorpus --epochs 8 --multihop-dir "$MULTIHOP_DATA_DIR" --cache-dir cache --out mh_nf.json
  python -u benchmarks/exp_qspg_softcell.py --suites fiqa --epochs 6 --cache-dir cache --out fiqa.json
)
python -m benchmarks.historical22 17
python -m benchmarks.historical22 18
```

Use a complete KURE snapshot. The historical resolver chooses the last
snapshot by pathname even when it contains only pooling configuration.
For Track 17 we precomputed the `multihop_kure` and `herb_kure_fulltext`
CSR files with the original dataset loaders, original `SpladeEncoder`,
snapshot `4d68cc696984e3c342d959c659e94b48fbe16578` and the separate
Transformers 5.27.0 environment. We used MPS, batch 32 instead of 128,
document/query length 256/128, top 256, threshold .01. The original
trainer loads cached inputs and resumes at completed variant boundaries.
Do not share caches between runs with different data, seeds or weights.
The comparison checks the original metric paths before writing the JSON
outputs and paired CSVs; it never substitutes archived values for missing
experiments.

**Track 17 component ablations.** The original runner completed 36
configurations (8 MultiHop, 8 HERB, 20 LIMIT including beam variants).
Every trained row used seeds 42–46 and 12 epochs. The frozen baseline
has one measurement, not five replications. After the first process
reached its time limit the original runner reused completed MultiHop
variants; its reported elapsed time excludes work before that restart.

| Held-out suite | Test queries | Frozen | Matched Query-LoRA | Full v4.2 archive | Full v4.2 replay |
|---|---:|---:|---:|---:|---:|
| MultiHop-RAG | 451 | .6093 | .8054 | .9084 | .9057 |
| HERB 3A | 211 | .2168 | .4758 | .3014 | .2941 |
| LIMIT-full, 384D | 150 | .0020 | .1520 | .0837 | .0766 |

The entries are mean nDCG@10 at the original default beam for that
suite. The tree overtook matched full-scan Query-LoRA on MultiHop but
trailed it on the other two. On HERB the tree without token attention
reached .3409 versus .2941 for the full model. This limits any claim that
adding token attention always improves the trained retriever. The 451
MultiHop queries in this academic runner differ from the 265 in the LTR
export. The LIMIT-full task has 50,000 documents and is distinct from the
46-document geometry experiment above.

**Track 17 dual retrieval.** We recovered all ten methods for each suite.
On MultiHop, local IDF scored .9132 compared with .9281 for the full-scan
PolyEncoder hybrid and .8070 for the Query-LoRA hybrid. On HERB the order
reversed: .3706, .3150 and .5075 respectively. Against the tree without
the local adjustment, the original script's paired bootstrap gave a mean
difference of -.00136 on MultiHop (95% interval [-.00424, .00144]) and
+.00372 on HERB ([-.00388, .01138]). Neither interval rules out zero.
The frozen HERB sparse baseline alone changed from .1392 in the archive
to .2621 in this run, so hybrid changes cannot be attributed solely to
training.

To isolate the batch setting, keep the Track 17 batch-32 CSR files and
re-encode only the frozen HERB documents and test queries at the original
nominal batch size of 128. Use the same model snapshot and encoder as above.
The encoder lowers the batch size for long documents in both runs.

```sh
PYTHONPATH="$RUN_TMP/track17/src:$RUN_TMP/track17/benchmarks" \
  "$EG_PYTHON" benchmarks/herb_sparse22.py
```

All [four document/query batch combinations](results/track22/herb-sparse-batches.json)
gave the same six aggregate metrics, including nDCG@10 .262080 and
MRR@10 .444576. Changing the nominal batch size from 32 to 128 does not
explain the difference from the archive in this environment. The original
sparse matrices were unavailable, so the cause remains unresolved. After
a Metal memory error we reused 30,720 completed rows and released cached
GPU allocations between batches. We checked that the sorted batches
preserve the original 345 document and two query groups and restore row
order before evaluation.

**Track 17 continual retrieval.** At stages two and three every T1 top
ten stayed unchanged when scoped to T1. Under unified retrieval, branches
from later stages took the top routing position for 19.454% of T1 queries
at stage three, and mean T1 nDCG@10 changed by -.0038. The separate
ReTreever-CA test reproduced the archived seen/unseen means of .2926 and
.0048. Those are different retrieval settings: preserving a subtree does
not guarantee that a query will reach it.

For [338 selected summary fields](results/track22/track17-diff.csv),
36/180 ablation, 29/100 hybrid and 55/58 continual scores matched at the
stored precision. The largest change was HERB PolyEncoder plus frozen
SPLADE MRR@10 (.3703 to .5411). The comparison counts values, not
independent trials, and excludes timings and significance statistics.

**Track 18.** [All 60 matched fields](results/track22/track18-diff.csv)
cover five methods on each corpus and four retrieval metrics. All 40
MultiHop and NFCorpus values and 16 of 20 FiQA values were identical at
the reported precision. On FiQA the v4.2.1 tree moved from .3776 to .3658
nDCG@10, .4600 to .4547 MRR@10, .4332 to .4164 Recall@10 and .4894 to
.4783 Recall@20. The number of parameters (388,715) and the reported
active fraction (2.2%) were unchanged. The archived summaries do not
identify which training or partitioning step caused this difference.
Neither hard nor soft QSPG beat frozen FiQA retrieval in the replay.

## Verification record

| Check | Observed result |
|---|---|
| `.venv/bin/python -m pytest -q` | 39 passed, 2 subtests passed in 5.64 s |
| `cargo test --workspace --release` | 7 + 1 tests passed; no failures |
| `cargo build -p ht-mem-cli --release --features accelerate,metal` | Exit 0; CLI used by the operator, bundle and real-corpus runs |
| `python benchmarks/replay22.py` | 10 result files and 10 operator comparisons checked |
| `python -m benchmarks.inventory22` | `ARCHIVE_OK 70 8 1962` |
| `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$RUN_TMP/pdf" main.tex` in `paper/` | Exit 0, 20 pages including 8 body pages. No unresolved references or overfull boxes. Template warning for an empty hyperref anchor on line 62. |

The Python suite includes the rank-17 counterexample, tied scores spanning
reranking chunks, unequal group sizes and training on identical keys in
different blocks. The CLI comparisons use the same inputs across languages.
They cannot validate the relevance of the labels. The Python runtime tests
pass despite outstanding static diagnostics in the existing parity harness:
optional prototype arrays, the two synthetic encoder substitutes, the external
loader import and two unparameterized return types.
