# HT-MEM v4.2 Pure-Rust Port, Exact Parity Verification & Performance Report

> **Audit & Protocol Compliance:** Strict Zero Data Leakage (`LEAKAGE=0`, `seed=42`), Apple M4 Max (ARM64 NEON SIMD + `gemm 0.19` + `rayon`), `rustc 1.100.0` (`--release`, `lto="thin"`, `codegen-units=1`, **0 compiler warnings**), `0` comments/docstrings across all `.rs` & `.py` files (`// SAFETY:` directives only on encapsulated SIMD/GEMM `unsafe` blocks), `0` local path leaks.
> **Raw Verification JSON:** [rust_v42_parity_and_bench.json](./results/rust_v42_parity_and_bench.json) · [e2e_bundle_parity_and_bench.json](./results/e2e_bundle_parity_and_bench.json)
> **Split Architecture Guide:** [ARCHITECTURE_SPLIT.md](./ARCHITECTURE_SPLIT.md)

---

## 1. Crate Architecture (Zero C++/FAISS/Python Runtime Dependencies)

The repository is structured around a clean **Train-in-Python / Serve-Everywhere-in-Rust** Cargo workspace (`version = "0.4.2"`), organized into four crates:

| Crate | Path | Role |
|---|---|---|
| **`ht-mem-core`** | `crates/ht-mem-core` | Pure-Rust `v4.2` engine: Auto-Tiered Meta FAIR `e-means` (`Emeans` Spherical + `EmeansBalanced` SoftBand/Strict + Hybrid-Emeans + Balanced Spherical K-Means), `PackedHtMemIndex` (`depth=2` & `depth>=3`), Free-Slot Leaf Fill, Symmetric Branch-Local Centering, Unified Single-Tree SPLADE CSR + all 4 Intra-Leaf Scalpels (`none`, `residual`, `local_idf`, `local_idf_lift`), Online `add_document`/`add_documents` + Coherence-Gated Dynamic Branch Creation, Pure-Rust `$O(1)` `TextE2E-O1` neural inference (`neural.rs`), portable `HTMM` binary I/O (`io.rs`), and IR metrics + zero-leakage guard. |
| **`ht-mem`** | `crates/ht-mem` | Zero-ML-framework production Rust facade: `HtMemEngine` & `HtMemBuilder`, portable `.htmem/` `HtMemBundle` (external `String` `doc_ids` mapping + live `add_document_with_id`), pluggable `DenseQueryEncoder` & `SparseQueryEncoder` traits, and `HtMemRuntime<D, S>` plus `examples/quickstart.rs`. |
| **`ht-mem-candle`** | `crates/ht-mem-candle` | Optional Pure-Rust local neural encoder backend (`candle-core` + `candle-nn` + `tokenizers`) implementing `CandleBertEncoder` with fused QKV GEMM on CPU / Apple Accelerate / Apple Metal / CUDA (`open_bundle_runtime`). |
| **`ht-mem-cli`** | `crates/ht-mem-cli` | Standalone `ht-mem` binary (`build`, `query`, `inspect`, and zero-Python `search-bundle` supporting `--query`, `--queries-file`, and `--jsonl` stdio serving). |
| **Python Training & Export** | `src/ht_mem/{lora_encoder,engine,rust_interop}.py` | Offline PyTorch training (`TopKLoRAEncoder` + `$O(1)` `TextE2E-O1`) plus `TopKLoRAEncoder.export_merged_safetensors()` and `HTMemEngine.export_bundle()` writing portable `.htmem/` directories. |

---

## 2. Exact Operator & Numerical Parity (Python `v4.2` vs. Rust `v4.2`)

### 2.1 Stage 1 — Exhaustive Operator Matrix (Shared Index + Shared Weights, `50` Queries Each)
Every search operator, scalpel mode, recursive depth, symmetric branch-local centering mode, and full `$O(1)` `TextE2E-O1` neural tree module (with non-zero randomized weights across `ResidualMLPExpert`, `PrototypeTokenCrossAttention`, `LeafTokenRouting`, `LeafTokenAttn`, and `ConfidenceAdaptiveModalityGate`) was exported from Python `v4.2` and evaluated in Rust `v4.2`:

| Operator / Mode | Top-1 Match | Exact Top-10 ID Match | Top-10 Set Overlap | Max `|score_py - score_rs|` |
|---|---:|---:|---:|---:|
| `depth=2` Cold Dense (`α=0.00`) | **100.0%** | **100.0%** | **100.0%** | `1.19e-07` |
| `depth=2` Cold Dense + Sym Centering (`α=0.35`) | **100.0%** | **100.0%** | **100.0%** | `1.19e-07` |
| `depth=3` Recursive Cold Dense (`α=0.00`) | **100.0%** | **100.0%** | **100.0%** | `1.19e-07` |
| `depth=3` Recursive Cold Dense + Sym Centering (`α=0.35`) | **100.0%** | **100.0%** | **100.0%** | `1.19e-07` |
| `depth=2` Dual Cold (`scalpel=none`, BrRescue) | **100.0%** | **100.0%** | **100.0%** | `9.54e-07` |
| `depth=2` Dual Cold (`scalpel=residual 0.25`, BrRescue) | **100.0%** | **100.0%** | **100.0%** | `9.54e-07` |
| `depth=2` Dual Cold (`scalpel=local_idf 0.50`, BrRescue) | **100.0%** | **100.0%** | **100.0%** | `9.54e-07` |
| `depth=2` Dual Cold (`scalpel=local_idf_lift 0.50`, Br+LeafRescue, `α=0.35`) | **100.0%** | **100.0%** | **100.0%** | `9.54e-07` |
| Full `$O(1)` `TextE2E-O1` Neural Tree (Dense) | **100.0%** | **100.0%** | **100.0%** | `1.19e-07` |
| Full `$O(1)` `TextE2E-O1` Neural Tree (Dual + Adaptive Gate + Scalpel) | **100.0%** | **100.0%** | **100.0%** | `9.54e-07` |

### 2.2 Stage 2A — Real-Corpus Shared-Index Exact Parity (`LEAKAGE=0`, `2,158` Total Real Test Queries)
On every real corpus, the Python `v4.2` index + raw sparse CSR was exported to `.htmm` (Rust rebuilds all per-leaf SPLADE scalpels and branch sparse prototypes from raw CSR upon load) and evaluated against Python `v4.2` on the complete real test split:

| Real Corpus (`Docs × Dim`, Queries) | Mode | Exact Top-10 ID Match | Python `nDCG@10` | Rust `nDCG@10` | `|Δ nDCG@10|` | Max Score Diff |
|---|---|---:|---:|---:|---:|---:|
| **`MultiHop-RAG`** (`609 × 768`, `265q`) | Dense / Dual (`LIDF 0.50`) | **100.0% / 100.0%** | `0.6968 / 0.7182` | `0.6968 / 0.7182` | **`0.000000`** | `2.38e-7 / 6.20e-6` |
| **`LegalBench-RAG`** (`18,278 × 768`, `1,034q`) | Dense / Dual (`LIDF 0.50`) | **100.0% / 100.0%** | `0.4313 / 0.4419` | `0.4313 / 0.4419` | **`0.000000`** | `2.38e-7 / 1.24e-5` |
| **`HERB 38.5k 3A`** (`38,540 × 384`, `211q`) | Dense / Dual (`Res 0.25`) | **100.0% / 100.0%** | `0.1226 / 0.1469` | `0.1226 / 0.1469` | **`0.000000`** | `1.79e-7 / 8.82e-6` |
| **`HERB 38.5k`** (`200q`, `seq=24`) | Full Dual `TextE2E-O1` Neural | **100.0%** | — | — | — | `8.23e-6` |
| **`BeIR/FiQA`** (`57,638 × 384`, `648q`) | Dense / Dual (`LIDF 0.50`) | **100.0% / 100.0%** | `0.3783 / 0.3956` | `0.3783 / 0.3956` | **`0.000000`** | `2.38e-7 / 5.96e-6` |

### 2.3 Bugs Caught & Eliminated During Cross-Verification
Running strict real-corpus fresh-build parity caught two subtle bugs in the initial Rust draft that unit tests alone would have missed:
1. **`repair_bounded_leaves` self-eviction bug (`kmeans.rs`)**: Using `std::mem::take(&mut members[c])` temporarily set `members[c].len() == 0`, allowing the fallback relocation loop to pick `u == c` and immediately overwrite `members[c] = keep`, silently dropping ~3–4% of docs on skewed branches (`LegalBench` fresh `nDCG@10` `0.4143 → 0.4322`, `HERB` fill `94.2% → 98.2%`). Fixed with `u != c` plus explicit 100%-coverage assertion in `crates/ht-mem/tests/integration.rs`.
2. **Empty-cluster EMA zero-sink in `emeans_balanced` (`kmeans.rs`)**: Aligning centroid updates to Meta FAIR's exact in-place `_ema_step` (`w = alpha * cnt / mass`, leaving `cnt == 0` clusters untouched) prevents decaying empty clusters from zeroing out to `[0..0]`.

---

## 3. Performance & Speedup Benchmarks (Apple M4 Max, Python `v4.2` vs. Rust `v4.2`)

### 3.1 Query Latency (`1-Thread` Exact Comparison) & Multi-Thread Throughput (`8 Threads`)
| Benchmark (`Docs × Dim`, Mode) | Python `v4.2` (`1t`) | **Rust `v4.2` (`1t`)** | **`1t` Speedup** | **Rust `8t` QPS** |
|---|---:|---:|---:|---:|
| **`MultiHop-RAG`** (`609 × 768`, Dense Cold) | `0.096 ms` | **`0.018 ms`** | **`5.39×`** | **`315,013 QPS`** |
| **`MultiHop-RAG`** (`609 × 768`, Dual + LIDF) | `0.267 ms` | **`0.096 ms`** | **`2.77×`** | **`68,443 QPS`** |
| **`LegalBench-RAG`** (`18.3k × 768`, Dense Cold) | `0.160 ms` | **`0.070 ms`** | **`2.29×`** | **`93,359 QPS`** |
| **`LegalBench-RAG`** (`18.3k × 768`, Dual + LIDF) | `0.734 ms` | **`0.347 ms`** | **`2.11×`** | **`20,662 QPS`** |
| **`HERB 38.5k`** (`38.5k × 384`, Dense Cold) | `0.178 ms` | **`0.049 ms`** | **`3.67×`** | **`127,203 QPS`** |
| **`HERB 38.5k`** (`38.5k × 384`, Dual + Res25) | `0.739 ms` | **`0.322 ms`** | **`2.29×`** | **`21,062 QPS`** |
| **`HERB 38.5k`** (Full Dual `TextE2E-O1` Neural, `seq=24`) | `1.369 ms` | **`0.924 ms`** | **`1.48×`** | **`7,493 QPS`** |
| **`BeIR/FiQA`** (`57.6k × 384`, Dense Cold) | `0.172 ms` | **`0.072 ms`** | **`2.38×`** | **`91,731 QPS`** |
| **`BeIR/FiQA`** (`57.6k × 384`, Dual + LIDF) | `0.970 ms` | **`0.468 ms`** | **`2.07×`** | **`14,856 QPS`** |
| **`100k × 384` `depth=3`** (Auto-Tiered Dense Cold) | `0.226 ms` | **`0.096 ms`** | **`2.35×`** | **`56,548 QPS`** |

### 3.2 Fresh Independent Index Build & Sparse Scalpel Attachment (`partitioner="auto"`)
| Corpus (`Docs × Dim`) | Py Build | **Rust Build** | **Build Speedup** | Py Sparse Attach | **Rust Sparse Attach** | **Sparse Speedup** | Py / Rust Fill % | Py / Rust Fresh Dense `nDCG@10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MultiHop-RAG`** (`609 × 768`) | `117.4 ms` | **`7.9 ms`** | **`14.92×`** | `20.5 ms` | **`4.2 ms`** | **`4.90×`** | `95.4% / 94.4%` | `0.6968 / 0.6950` |
| **`LegalBench-RAG`** (`18.3k × 768`) | `511.7 ms` | **`186.5 ms`** | **`2.74×`** | `393.1 ms` | **`71.8 ms`** | **`5.48×`** | `93.1% / 93.5%` | `0.4313 / 0.4322` |
| **`HERB 38.5k`** (`38.5k × 384`) | `860.0 ms` | **`237.6 ms`** | **`3.62×`** | `708.2 ms` | **`123.5 ms`** | **`5.73×`** | `98.2% / 98.2%` | `0.1226 / 0.1228` |
| **`BeIR/FiQA`** (`57.6k × 384`) | `1,052.0 ms` | **`355.0 ms`** | **`2.96×`** | `1,271.1 ms` | **`241.4 ms`** | **`5.27×`** | `97.9% / 97.8%` | `0.3783 / 0.3760` |
| **`100k × 384` `depth=3`** | `4,954.9 ms` | **`563.9 ms`** | **`8.79×`** | — | — | — | `99.5% / 99.6%` | `Gini 0.027`, `226.5 MB` |

### 3.3 Key Rust Systems Optimizations That Drove the Speedup
1. **Explicit Hardware SIMD `dot_f32` (`math.rs`)**: 4-accumulator ARM64 NEON (`vfmaq_f32`, 16 floats/iter) + x86 AVX2/FMA (`_mm256_fmadd_ps`) + scalar fallback (`3×–4×` speedup over scalar Rust loops).
2. **Native SIMD GEMM (`gemm 0.19`)**: Powers both multi-threaded root `e-means` (`Parallelism::Rayon`) and single-threaded batched `TextE2E-O1` token/prototype projections (`Parallelism::None`, zero oversubscription inside parallel branch builds).
3. **Zero-Copy Leaf Scoring & Zero-HashMap Top-K Dedup (`dedup_topk_desc`)**: Eliminated per-query `index_select` tensor copies and SipHash `HashMap` insertions across 1,000+ visited leaf slots; partial-selects top `max(4k, 64)` directly in L1 cache.
4. **Zero C++/OpenMP Dependency**: Pure-Rust `e-means` eliminates `faiss` C++ linking and macOS dual-`libomp.dylib` clashes completely while matching `RAM` and `Fill %` to 3–4 significant digits.

---

## 4. End-to-End Raw-Text Bundle Parity & Speedup (Python-Train → `.htmem/` → Pure-Rust Serve)

To prove complete zero-Python production serving from raw UTF-8 text queries, we trained a real `BAAI/bge-small-en-v1.5` `TextE2E-O1` model (`388.7K` trainable params, `8` epochs, `LEAKAGE=0`) on `MultiHop-RAG` (`609` docs, `265` real test queries), exported it via `engine.export_bundle(...)` (`0.128s`, merging Top-3 LoRA algebraically into `query_encoder/model.safetensors`), and evaluated all `265` raw-text queries in Pure Rust (`ht-mem search-bundle`, zero Python):

| Runtime / Device | Batch Size | Exact Top-10 Doc ID Match | `max |score_py - score_rs|` | `|Δ nDCG@10|` | Mean Latency | QPS |
|---|---:|---:|---:|---:|---:|---:|
| Python PyTorch CPU (`1t`) | `1` | reference (`nDCG@10 = 0.8409`) | `0.0` | `0.000000` | `8.60 ms/q` | `116.3` |
| Python PyTorch MPS | `1` | reference (`AllGold@10 = 0.8113`) | `0.0` | `0.000000` | `16.25 ms/q` | `61.5` |
| **Rust `ht-mem-candle` Metal (`1t`)** | `1` | **100.0% (`265/265`)** | **`4.50e-07`** | **`0.000000`** | **`4.997 ms/q`** (`3.25×` vs MPS, `1.72×` vs CPU) | **`200.1`** |
| **Rust `ht-mem-candle` CPU (`1t`)** | `1` | **100.0% (`265/265`)** | **`4.79e-07`** | **`0.000000`** | `12.08 ms/q` | `82.8` |
| **Rust `ht-mem-candle` Metal (`8t`)** | `32` | **100.0% (`265/265`)** | **`4.73e-07`** | **`0.000000`** | **`3.23 ms/q`** | **`309.4`** |
| **Rust `ht-mem-candle` CPU (`8t`)** | `32` | **100.0% (`265/265`)** | **`6.30e-07`** | **`0.000000`** | `5.68 ms/q` | `176.2` |

All four IR metrics (`nDCG@10 = 0.8409`, `MRR@10 = 0.9080`, `Recall@10 = 0.9154`, `AllGold@10 = 0.8113`) and `--jsonl` stdin/stdout streaming matched Python PyTorch with **`0.000000` difference**.
