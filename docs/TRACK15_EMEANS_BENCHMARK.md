# Track 15: Meta FAIR `e-means` (`arXiv:2611.09501`, `faiss==1.16.1`) vs. `HT-MEM v4.1` Balanced Spherical K-Means

> **Audit & Protocol Compliance:** Strict zero data leakage (`LEAKAGE=0`, `seed=42`, verified with `assert_zero_leakage` on every split), official Meta FAIR `faiss.contrib.e_means` (`faiss-cpu==1.16.1`), read-only access to `ht-mem-repo/` and prior track caches, all `.py` files audited (`0` comments, `0` docstrings).

---

## 1. Executive Verdict

**Should `ht-mem` adopt Meta FAIR's `e-means` / `EmeansBalanced`?**

**YES — via a Tiered Auto-Threshold & Soft-Band Architecture, NOT as a blind drop-in replacement at every tree node.**

Our head-to-head benchmark across **6 real RAG evaluation suites** (`MultiHop-RAG`, `LegalBench-RAG`, `HERB 3A` unseen products, `HERB 3B` intra-corpus, `BeIR/FiQA`, and `MS MARCO 300k / 1M + TREC DL19`) reveals **four concrete, non-obvious findings**:

1. **Lower clustering MSE DOES translate into major downstream `TextE2E-O1` RAG gains — especially on narrow-cone skewed corpora.**
   - On **`HERB 3A` (38.5k, zero-overlap unseen products)**, replacing `HTMem-v4.1-Bal` with **`BalEmeans-SoftBand-5`** (`u=0.005, lower_factor=0.70, upper_factor=1.35, batch_law="throughput"`) lifts supervised `TextE2E-O1 (+SPLADE Scalpel)` **`nDCG@10` from `0.2147` to `0.2804` (`+6.57%p`!)** and `MRR@10` from `0.3633` to `0.4414` (`+7.81%p`), at identical `~2.3%` active docs and faster `1.70ms` latency.
   - Across **all 4 `TextE2E-O1` suites**, **`BalEmeans-SoftBand-5`** beats `HTMem-v4.1-Bal` on **4/4** (`MultiHop-RAG +1.61%p`, `LegalBench-RAG 200-shot +1.40%p`, `HERB 3A +6.57%p`, `HERB 3B +3.01%p`), while **`Emeans-Sph-2.5`** wins `LegalBench-RAG` outright (`0.5025`, `+1.79%p`) and `HERB 3A/3B` Dual-Modal Cold (`0.1580` / `0.1838`, exceeding 100% Hybrid FullScan at `2.3%` active!).
2. **`EmeansBalanced` DOES NOT fall into Track 5's FiQA/HERB narrow-cone anisotropy trap — AND `Hybrid-Emeans-2.5` wins FiQA outright.**
   - On `BeIR/FiQA (57.6k, bge-small)`, where naive hard balancing previously lost `-1.4%p`, **`BalEmeans-Strict-5-Qual`** crushes Gini to **`0.058`** (`max/mean=1.26`, `Fill=99.1%`, `1q=0.21ms`) while **beating** `HTMem-v4.1-Bal` (`Dense Cold 0.3834 vs 0.3734`, `Dual Cold 0.3994 vs 0.3867`).
   - Combining `e-means` centroids with Track 5 margin-adaptive soft assignment (**`Hybrid-Emeans-2.5`**) sets the best FiQA result overall: **`Dense Cold 0.3882` (`+1.48%p`)** and **`Dual Cold 0.4049` (`+1.82%p`, surpassing Frozen Dense FullScan `0.4035` at `~2%` active and `0.21ms`!)**.
   - **Pitfall exposed:** Strict `1.0/1.0` balancing (`BalEmeans-Strict-5`) *does* still hurt `LegalBench-RAG` `TextE2E-O1` (`0.4821`, `-2.04%p` below `Emeans-Sph-2.5` `0.5025`) because contract clause clusters have heavily skewed natural sizes; relaxing to Meta FAIR's **Balanced Size Band (`[0.70, 1.35], u=0.005`)** completely cures this (`0.4986`).
3. **At `1,000,000` vectors (`k=1024`), `e-means` delivers the advertised ~6–8.5× CPU speedup and >120× GPU speedup — at LOWER MSE.**
   - On `1,000,000` real MS MARCO passages (`d=384, k=1024`):
     - **CPU (12t):** `Emeans-Sph-1.5-CPU` (`5.20s`) is **6.6× faster** than `FaissLloyd-25ep-CPU` (`34.26s`) at identical MSE (`0.21791 vs 0.21790`); `BalEmeans-Strict-3-CPU` (`5.19s`) is **8.5× faster** than `HTMem-v4.1-Bal-CPU` (`43.96s`) with lower MSE (`0.21859 vs 0.21900`) and 3× lower Gini (`0.012 vs 0.036`).
     - **GPU (RTX PRO 6000 Blackwell, Triton warmed):** `Emeans-Sph-5.0-GPU` completes in **`0.278s`** (**123× faster** than `FaissLloyd-25ep-CPU`, **2.7× faster** than `Lloyd-25ep-GPU` `0.754s`) with the **lowest distortion (`0.21741`)**; `BalEmeans-Strict-3-GPU` takes **`0.253s`** (`Gini=0.011`).
4. **CRITICAL SYSTEMS DISCOVERY: Never call `e-means` at every tiny leaf node (`N < 4,096`) in a recursive tree!**
   - On small corpora (`609d–57.6k`) and at Level 2 of a `depth=3` tree (`529` sub-branches of `N≈680` at `300k`; `~1,300` sub-branches of `N≈900` at `1M`), `e-means`'s mini-batch Python loop & per-node overhead makes a **naive all-levels `e-means` `depth=3` tree 4×–6× SLOWER** than `HTMem-v4.1-Bal-CPU` (`61.6s vs 10.8s` at `300k`; `152.8–245.4s vs 40.2s` at `1M`), with `80–86%` of build time trapped in tiny leaf sub-problems!
   - **Verified Architectural Solution (`Tiered Auto-Threshold Builder`):** Running `Emeans` / `EmeansBalanced` only for nodes with **`N >= 4,096`** (Root & Mid levels) and `HTMem-v4.1-Bal` for tiny leaf sub-problems (`N < 4,096`) cuts `1M depth=3` balanced tree build time from **`245.35s` -> `36.37s` (`6.75×` speedup, beating `HTMem-v4.1-Bal-CPU` `40.17s` and `4.3×` faster than `FaissLloyd-25ep-CPU` `155.27s`)**, while preserving **`Gini=0.052`, `RAM=2,131 MB`, `1q=1.84ms`, and highest `Dev Recall@10=0.8007` (`nDCG@10=0.6509`)**!

---

## 2. Part 0: Official `faiss.contrib.e_means` API Audit & Systems Reality Check

Inspected directly from installed `faiss-cpu==1.16.1` (`results_part_0_api_micro.json`):

### Verified API Capabilities & Hard Constraints
| Class | Backend | `spherical=True` | Fractional `nepochs` | Default `nepochs` / `batch_law` | Verified Constraints / Pitfalls |
|---|---|---|---|---|---|
| `NumpyEmeans` | CPU (`faiss.knn`) | **Yes** | **Yes** (`1.5, 2.5`) | `5` / `"auto"` | macOS dual `libomp.dylib` hazard when mixed with `torch` OpenMP in the same process |
| `Emeans` | PyTorch CPU / CUDA (Triton, CuTe) | **Yes** | **Yes** (`1.5, 2.5`) | `5` / `"auto"` | **No Apple MPS** (`AssertionError: Torch not compiled with CUDA enabled`); Triton compiles per-`k` kernel on first call (`1.5–15.6s` cold JIT) |
| `NumpyEmeansBalanced` | CPU (`faiss.knn`) | **No** (`ValueError`) | **No** (int only) | `25` / `"quality"` | Raises `ValueError: NumpyEmeansBalanced supports Euclidean clustering only`; `batch_law="quality"` uses 8× smaller batches (`3–6×` slower on CPU than `"throughput"`) |
| `EmeansBalanced` | PyTorch CPU / CUDA (Triton) | **No** (`ValueError`) | **No** (int only) | `25` / `"quality"` | Raises `ValueError` on `spherical=True`; **default `cuda_graphs=True` crashes on PyTorch 2.11+cu128 Blackwell** (`RuntimeError: Attempt to increase offset for a CUDA generator not in capture mode`), requiring `cuda_graphs=False` |

> **Engineering Note on Euclidean `EmeansBalanced` on L2-Normalized Vectors:** On unit-norm embeddings ($\|x\|_2 = 1$), minimizing $\|x - c_j\|^2 - b_j$ produces interior means ($\|c_j\| < 1$) whose directions $\hat{c}_j = c_j / \|c_j\|$ match spherical means, while the dual multipliers $b_j$ yield balanced labels. Retaining `EmeansBalanced`'s biased labels and unit-normalizing $\hat{c}_j$ integrates cleanly with HT-MEM's cosine-margin root overlap (`margins = s_prim - s_alt`), which automatically places bias-shifted boundary documents into both their balanced branch and their geometric nearest branch.

### Root-Level CPU Micro-Benchmark (Apple M4 Max, 4 Threads)
Clean-process separation: `NumpyEmeans*` ran in a pure NumPy/FAISS process (no `torch`), `Emeans*` / `Lloyd` / `HTMem` ran in a PyTorch CPU process (`results_part_0_api_micro.json`):

| Corpus `(N, d, k)` | `Lloyd-12it` (Torch) | `HTMem-v4.1-Bal` (Torch) | `Emeans-2.5` (Torch) | `NumpyEmeans-2.5` (FAISS) | `EmeansBal-5-tp` (Torch) | `NumpyEmeansBal-5-tp` (FAISS) | `EmeansBal-5-qual` (Torch) |
|---|---|---|---|---|---|---|---|
| **MultiHop** `(609, 768, 12)` | `0.0043s` / `0.19792` | `0.0041s` / `0.19731` | `0.0247s` / **`0.19302`** | `0.0059s` / `0.19406` | `0.0262s` / `0.19794` | `0.0097s` / `0.19613` | `0.1908s` / `0.19819` |
| **LegalBench** `(18.3k, 768, 32)` | `0.0243s` / `0.12955` | `0.0308s` / `0.13051` | `0.0715s` / **`0.12821`** | `0.0345s` / `0.12856` | `0.0569s` / `0.13124` | `0.0421s` / `0.13168` | `0.2675s` / `0.13064` |
| **HERB** `(38.5k, 384, 28)` | `0.0284s` / `0.05246` | `0.0386s` / `0.05154` | `0.0832s` / `0.04977` | `0.0385s` / **`0.04912`** | `0.1187s` / `0.05242` | `0.0678s` / `0.05219` | `0.5603s` / `0.05196` |
| **FiQA** `(57.6k, 384, 48)` | `0.0673s` / `0.16962` | `0.0916s` / `0.17001` | `0.1034s` / `0.16924` | **`0.0546s`** / **`0.16915`** | `0.1413s` / `0.16995` | `0.0920s` / `0.16995` | `0.4475s` / `0.16992` |

*(Each cell shows `wall_time_s / root_spherical_MSE`, where `spherical_MSE = 1 - mean(cos(x, c))`.)*

**Key Part 0 Takeaways:**
- **`e-means` achieves lower spherical MSE than both `Lloyd-12it` and `HTMem-v4.1-Bal` on 4/4 real corpora** (`-3.5%` to `-6.4%` MSE reduction on `HERB 38.5k`).
- **`NumpyEmeans` (`faiss.knn`) is ~2× faster than PyTorch-CPU `Emeans`** and overtakes `Lloyd-12it` / `HTMem-v4.1-Bal` on CPU right around **`N = 38k–58k`**, whereas at tiny `N = 609`, full-batch `torch.mm` is `6×–45×` faster due to Python mini-batch overhead.
- **`batch_law="throughput"` is essential for `EmeansBalanced` on CPU:** default `batch_law="quality"` is `3×–7×` slower with nearly identical MSE.

---

## 3. Part A: Real RAG Tree Construction & Downstream Retrieval (`LEAKAGE=0, seed=42`)

All non-naive partitioners share the **exact same `HT-MEM v4.1` tree architecture** (`max_leaf_docs=32`, quantile cosine-margin root overlap `1.20x`, Free-Slot Leaf Boundary Fill `True`, `n_prototypes=6`, `seed=42`). `Lloyd-Naive-v4.0` is the `v4.0` reference (`L=48`, ratio overlap `0.93`, no free-slot fill). Dual-Modal Cold uses `+KURE-Sparse-nano` with `local_idf_lift` (`gamma=0.50`) calibrated strictly on `val` (`results_part_a_rag_corpora.json`).

### 3.1 Stage A1: Clustering Quality, Systems Health, Dense Cold & Dual-Modal Cold

#### Corpus 1: `MultiHop-RAG` (`609d`, `EG2-271M 768d`, `B=12`, `beams=(6, 8)`)
*FullScan Reference: Dense `0.6994 / 0.8208` | Hybrid `0.7243 / 0.8415`*

| Partitioner | Build (s) | Root sphMSE | Leaf IntraCos | Dead | Gini (`max/m`) | Fill % | RAM (MB) | Dense Cold nDCG@10 / R@10 (1q ms) | Dual Cold nDCG@10 / R@10 (1q ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Lloyd-Naive-v4.0` (`L=48`) | **0.03** | 0.19792 | 0.8104 | 0 | 0.324 (2.16) | 61.5 | 5.3 | 0.6977 / 0.8182 (0.22ms) | **0.7222** / **0.8381** (0.29ms) |
| `HTMem-v4.1-Bal` (Default) | 0.05 | 0.19731 | 0.8125 | 0 | 0.130 (1.53) | 95.4 | 3.6 | 0.6968 / 0.8170 (0.14ms) | 0.7168 / 0.8314 (0.28ms) |
| `Emeans-Sph-1.5` | 0.20 | 0.19522 | 0.8156 | 0 | 0.216 (1.53) | 94.9 | **3.2** | 0.6978 / 0.8201 (0.13ms) | 0.7149 / 0.8296 (0.26ms) |
| `Emeans-Sph-2.5` | 0.24 | **0.19296** | 0.8155 | 0 | 0.142 (1.50) | 90.7 | 3.3 | 0.6994 / **0.8208** (0.13ms) | 0.7195 / 0.8352 (0.28ms) |
| `Emeans-Sph-5.0` | 0.30 | 0.19326 | 0.8136 | 0 | 0.229 (1.66) | 92.0 | 3.4 | 0.6983 / 0.8189 (0.14ms) | 0.7184 / 0.8358 (0.27ms) |
| `BalEmeans-Strict-3` | 0.21 | 0.19824 | 0.8115 | 0 | 0.075 (1.27) | 94.4 | 3.8 | **0.6996** / **0.8208** (0.14ms) | 0.7194 / 0.8352 (0.28ms) |
| `BalEmeans-Strict-5` | 0.24 | 0.19794 | 0.8105 | 0 | 0.043 (1.07) | 96.1 | 3.7 | 0.6936 / 0.8104 (0.13ms) | 0.7184 / 0.8343 (0.28ms) |
| `BalEmeans-Strict-5-Qual` | 0.67 | 0.19819 | 0.8092 | 0 | **0.018 (1.03)** | **97.4** | 3.8 | 0.6962 / 0.8170 (0.13ms) | 0.7206 / 0.8352 (0.26ms) |
| `BalEmeans-SoftBand-5` | 0.22 | 0.19589 | **0.8159** | 0 | 0.213 (1.54) | 91.2 | 3.4 | 0.6974 / 0.8189 (0.13ms) | 0.7174 / 0.8346 (0.27ms) |
| `Hybrid-Emeans-2.5` | 0.26 | 0.19417 | 0.8139 | 0 | 0.092 (1.19) | 94.6 | 3.5 | 0.6979 / 0.8170 (0.13ms) | 0.7213 / 0.8343 (0.26ms) |

#### Corpus 2: `LegalBench-RAG` (`18,278d`, `EG2-271M 768d`, `B=32`, `beams=(8, 28)`, `~4.6%` active)
*FullScan Reference: Dense `0.4328 / 0.6781` | Hybrid `0.4395 / 0.6825`*

| Partitioner | Build (s) | Root sphMSE | Leaf IntraCos | Dead | Gini (`max/m`) | Fill % | RAM (MB) | Dense Cold nDCG@10 / R@10 (1q ms) | Dual Cold nDCG@10 / R@10 (1q ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Lloyd-Naive-v4.0` (`L=48`) | 0.59 | 0.12955 | 0.9164 | 0 | 0.335 (3.25) | 52.9 | 197.3 | **0.4339** / 0.6800 (0.58ms) | **0.4388** / **0.6905** (0.87ms) |
| `HTMem-v4.1-Bal` (Default) | **0.29** | 0.13051 | 0.9162 | 0 | 0.149 (1.53) | 94.2 | **80.1** | 0.4286 / 0.6721 (0.20ms) | 0.4315 / 0.6807 (0.78ms) |
| `Emeans-Sph-1.5` | 1.43 | 0.12852 | 0.9150 | 0 | 0.316 (2.70) | 93.7 | 83.3 | 0.4302 / 0.6727 (0.33ms) | 0.4369 / 0.6838 (0.88ms) |
| `Emeans-Sph-2.5` | 1.51 | **0.12819** | 0.9158 | 0 | 0.295 (2.11) | 93.9 | 81.6 | 0.4308 / 0.6745 (0.35ms) | 0.4358 / 0.6860 (0.76ms) |
| `Emeans-Sph-5.0` | 2.07 | 0.12846 | 0.9158 | 0 | 0.275 (2.33) | 92.0 | 83.2 | 0.4285 / 0.6700 (0.35ms) | 0.4310 / 0.6685 (0.82ms) |
| `BalEmeans-Strict-3` | 1.18 | 0.13113 | 0.9169 | 0 | 0.103 (1.32) | 93.8 | 87.1 | 0.4338 / **0.6805** (0.20ms) | 0.4371 / 0.6762 (0.74ms) |
| `BalEmeans-Strict-5` | 1.44 | 0.13124 | **0.9181** | 0 | 0.107 (1.33) | 93.7 | 87.2 | 0.4321 / 0.6761 (**0.19ms**) | 0.4344 / 0.6727 (0.75ms) |
| `BalEmeans-Strict-5-Qual` | 9.37 | 0.13064 | 0.9164 | 0 | **0.058 (1.27)** | **96.4** | 88.7 | 0.4321 / 0.6763 (0.20ms) | 0.4357 / 0.6747 (0.78ms) |
| `BalEmeans-SoftBand-5` | 1.34 | 0.12929 | 0.9163 | 0 | 0.197 (1.61) | 93.3 | 82.2 | 0.4316 / 0.6758 (0.20ms) | 0.4302 / 0.6676 (0.76ms) |
| `Hybrid-Emeans-2.5` | 1.72 | 0.13077 | 0.9175 | 0 | 0.206 (2.11) | 92.2 | 84.5 | 0.4323 / 0.6776 (0.35ms) | 0.4335 / 0.6743 (0.75ms) |

#### Corpus 3: `HERB 38.5k` (`38,540d`, `bge-small 384d`, `B=28`, `beams=(8, 28)`, `~2.3%` active — Narrow Cone + Extreme Skew!)
*FullScan Reference: `3A` Dense `0.1314 / 0.0238`, Hybrid `0.1440 / 0.0259` | `3B` Dense `0.1541 / 0.0214`, Hybrid `0.1759 / 0.0271`*

| Partitioner | Build (s) | Root sphMSE | Leaf IntraCos | Gini (`max/m`) | Fill % | RAM (MB) | `3A` Dense / Dual Cold nDCG@10 | `3B` Dense / Dual Cold nDCG@10 | 1q Dn/Du (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `Lloyd-Naive-v4.0` (`L=48`) | 1.34 | 0.05246 | **0.9867** | 0.531 (4.08) | 50.0 | 245.0 | 0.1219 / 0.1419 | 0.1460 / 0.1827 | 0.38 / 0.88 |
| `HTMem-v4.1-Bal` (Default) | **0.51** | 0.05154 | 0.9789 | 0.466 (4.58) | **99.0** | 84.1 | 0.1222 / 0.1366 | 0.1448 / 0.1740 | 0.35 / 0.79 |
| `Emeans-Sph-1.5` | 1.14 | 0.04977 | 0.9778 | 0.323 (4.21) | 98.6 | 81.9 | 0.1264 / 0.1446 | 0.1471 / 0.1838 | 0.31 / 0.76 |
| `Emeans-Sph-2.5` | 1.37 | **0.04976** | 0.9788 | 0.345 (4.38) | 98.0 | 83.4 | **0.1295** / **0.1580** | **0.1506** / 0.1838 | 0.31 / 0.83 |
| `Emeans-Sph-5.0` | 1.56 | 0.05022 | 0.9803 | 0.399 (4.59) | 98.4 | 83.1 | 0.1232 / 0.1440 | 0.1460 / 0.1769 | 0.30 / 0.86 |
| `BalEmeans-Strict-3` | 1.15 | 0.05361 | 0.9843 | 0.243 (2.35) | 96.1 | 89.3 | 0.1257 / 0.1408 | 0.1504 / **0.1918** | 0.34 / 0.74 |
| `BalEmeans-Strict-5` | 1.51 | 0.05242 | 0.9828 | 0.171 (2.18) | 96.1 | 88.8 | 0.1252 / 0.1459 | 0.1471 / 0.1860 | 0.29 / 0.74 |
| `BalEmeans-Strict-5-Qual` | 7.91 | 0.05196 | 0.9825 | **0.098 (1.37)** | 96.3 | 90.4 | 0.1278 / 0.1461 | 0.1472 / 0.1860 | **0.27 / 0.71** |
| `BalEmeans-SoftBand-5` | 1.37 | 0.05111 | 0.9817 | 0.359 (3.19) | 96.6 | 86.9 | 0.1249 / 0.1425 | 0.1446 / 0.1912 | 0.31 / 0.81 |
| `Hybrid-Emeans-2.5` | 1.46 | 0.04981 | 0.9788 | 0.276 (2.95) | 98.5 | **81.4** | 0.1294 / 0.1425 | 0.1494 / 0.1820 | 0.30 / 0.77 |

#### Corpus 4: `BeIR/FiQA` (`57,638d`, `bge-small 384d`, `B=48`, `beams=(10, 40)`, `~2.1%` active — Narrow-Cone Anisotropy Test!)
*FullScan Reference: Dense `0.4035 / 0.4639` | Hybrid `0.4206 / 0.4831`*

| Partitioner | Build (s) | Root sphMSE | Leaf IntraCos | Dead | Gini (`max/m`) | Fill % | RAM (MB) | Dense Cold nDCG@10 / R@10 (1q ms) | Dual Cold nDCG@10 / R@10 (1q ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Lloyd-Naive-v4.0` (`L=48`) | 2.24 | 0.16962 | **0.8732** | 0 | 0.224 (1.92) | 50.5 | 344.8 | 0.3848 / 0.4366 (0.35ms) | 0.3967 / 0.4509 (0.99ms) |
| `HTMem-v4.1-Bal` (Default) | **0.70** | 0.17001 | 0.8699 | 0 | 0.129 (1.97) | 98.2 | **116.1** | 0.3734 / 0.4245 (0.41ms) | 0.3867 / 0.4399 (0.95ms) |
| `Emeans-Sph-1.5` | 2.23 | 0.16953 | 0.8696 | 0 | 0.188 (1.79) | 97.0 | 121.0 | 0.3697 / 0.4171 (0.41ms) | 0.3809 / 0.4308 (0.91ms) |
| `Emeans-Sph-2.5` | 2.63 | 0.16917 | 0.8712 | 0 | 0.184 (1.86) | 95.3 | 125.2 | 0.3783 / 0.4267 (0.41ms) | 0.3937 / 0.4440 (0.99ms) |
| `Emeans-Sph-5.0` | 3.09 | **0.16916** | 0.8722 | 0 | 0.214 (2.06) | 94.8 | 127.8 | 0.3803 / 0.4363 (0.41ms) | 0.3888 / 0.4384 (0.95ms) |
| `BalEmeans-Strict-3` | 1.99 | 0.17013 | 0.8715 | 0 | 0.060 (1.28) | 98.9 | 137.7 | 0.3803 / 0.4324 (**0.21ms**) | 0.3960 / 0.4483 (1.14ms) |
| `BalEmeans-Strict-5` | 2.55 | 0.16995 | 0.8721 | 0 | **0.058** (1.31) | 99.0 | 137.9 | 0.3773 / 0.4260 (**0.21ms**) | 0.3922 / 0.4446 (0.95ms) |
| `BalEmeans-Strict-5-Qual` | 14.98 | 0.16992 | 0.8710 | 0 | **0.058 (1.26)** | **99.1** | 137.7 | 0.3834 / 0.4351 (**0.21ms**) | 0.3994 / 0.4546 (0.96ms) |
| `BalEmeans-SoftBand-5` | 2.21 | 0.16930 | 0.8722 | 0 | 0.166 (1.71) | 94.9 | 132.2 | 0.3785 / 0.4320 (0.41ms) | 0.3929 / 0.4461 (0.97ms) |
| **`Hybrid-Emeans-2.5`** | 2.78 | 0.16957 | 0.8723 | 0 | 0.130 (1.49) | 95.2 | 127.1 | **0.3882** / **0.4374** (**0.21ms**) | **0.4049** / **0.4589** (**0.93ms**) |

**Why `EmeansBalanced` Escaped Track 5's FiQA/HERB Trap:** Track 5's naive hard balancing imposed a static bias penalty (`max_bias=0.05`) exceeding `2.6×` the narrow-cone cosine margin (`med=0.019`), shattering semantic clusters. By contrast, `EmeansBalanced` scales its dual step `u` dynamically by the running mean squared distance, uses a margin-ordered batch capacity cap (`cap_factor=2.0`) that evicts only the lowest-margin boundary points, and converges biases smoothly during a cosine-annealed polish phase. On FiQA, `BalEmeans-Strict-5-Qual` slashes Gini from `0.224 -> 0.058` and cuts RAM `2.5×` (`344.8 -> 137.7 MB`) while **beating** `HTMem-v4.1-Bal` by `+1.00%p` Dense Cold and `+1.27%p` Dual Cold, and **`Hybrid-Emeans-2.5`** reaches **`0.4049` Dual Cold** (`+1.82%p` over `HTMem-v4.1-Bal`, exceeding Frozen Dense FullScan `0.4035`!).

---

### 3.2 Stage A2: Downstream Supervised `TextE2E-O1` (+ Single-Tree SPLADE Scalpel)

Every partitioner was trained identically using `HTMemEngine.fit_text_e2e` (`epochs=12, rank=12, alpha=24, local_idf_lift gamma=0.50`, branch rescue + adaptive modality gate, `LEAKAGE=0, seed=42`):

| Suite (Split / Fit) | Partitioner | Build (s) | Train (s) | `nDCG@10` | `MRR@10` | `Recall@10` | Extra Metric | Active % | 1q (ms) | Gini / Fill% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`MultiHop-RAG`** | `Lloyd-Naive-v4.0` (`L=48`) | 0.03 | 125.1 | **0.8840** | 0.9406 | **0.9491** | **0.8792** (AG@10) | 39.85 | 1.33 | 0.324 / 61.5% |
| `(609d, EG2-271M,` | `HTMem-v4.1-Bal` | 0.05 | 88.2 | 0.8599 | 0.9199 | 0.9355 | 0.8491 | 40.42 | 1.67 | 0.130 / 95.4% |
| `fit=750, te=265)` | `Emeans-Sph-2.5` | 0.25 | 100.8 | 0.8753 | 0.9341 | 0.9374 | 0.8491 | **37.00** | 1.24 | 0.142 / 90.7% |
| | `BalEmeans-Strict-5` | 0.25 | 89.8 | 0.8718 | 0.9352 | 0.9368 | 0.8604 | 40.60 | 1.40 | **0.043** / **96.1%** |
| | `BalEmeans-SoftBand-5` | 0.25 | **84.1** | 0.8760 | 0.9384 | 0.9406 | 0.8604 | 37.06 | 1.19 | 0.213 / 91.2% |
| | `Hybrid-Emeans-2.5` | 0.27 | 90.5 | 0.8774 | **0.9434** | 0.9390 | 0.8528 | 39.59 | **1.18** | 0.092 / 94.6% |
| **`LegalBench-RAG`** | `Lloyd-Naive-v4.0` (`L=48`) | 0.86 | 54.9 | 0.4976 | 0.4585 | **0.7224** | **0.8451** (R@20) | 4.08 | 2.59 | 0.335 / 52.9% |
| `(18.3k, EG2-271M,` | `HTMem-v4.1-Bal` | **0.37** | 46.5 | 0.4846 | 0.4449 | 0.7085 | 0.8348 | 4.62 | 1.93 | 0.149 / **94.2%** |
| `200-shot, te=1034)` | **`Emeans-Sph-2.5`** | 1.67 | 46.9 | **0.5025** | **0.4663** | 0.7209 | 0.8433 | 4.67 | 1.86 | 0.295 / 93.9% |
| | `BalEmeans-Strict-5` | 1.40 | 45.9 | 0.4821 | 0.4392 | 0.7102 | 0.8329 | 4.57 | **1.79** | **0.107** / 93.7% |
| | **`BalEmeans-SoftBand-5`** | 1.39 | 47.2 | 0.4986 | 0.4630 | 0.7114 | 0.8295 | 4.58 | 2.02 | 0.197 / 93.3% |
| | `Hybrid-Emeans-2.5` | 1.78 | **45.6** | 0.4764 | 0.4316 | 0.7084 | 0.8369 | 4.49 | 1.89 | 0.206 / 92.2% |
| **`HERB 3A`** | `Lloyd-Naive-v4.0` (`L=48`) | 1.35 | 177.7 | 0.1571 | 0.2184 | 0.0322 | 0.0597 (R@20) | 1.95 | 1.89 | 0.531 / 50.0% |
| `(38.5k, UNSEEN PRODS,` | `HTMem-v4.1-Bal` | **0.51** | 143.3 | 0.2147 | 0.3633 | 0.0428 | 0.0743 | 2.31 | 1.81 | 0.466 / **99.0%** |
| `fit=514, te=211)` | `Emeans-Sph-2.5` | 1.38 | 206.4 | 0.2331 | 0.3927 | 0.0478 | 0.0736 | 2.31 | 1.97 | 0.345 / 98.0% |
| | `BalEmeans-Strict-5` | 1.53 | 148.3 | 0.2661 | 0.4347 | 0.0569 | 0.0914 | **2.26** | 1.88 | **0.171** / 96.1% |
| | **`BalEmeans-SoftBand-5`** | 1.36 | **139.2** | **0.2804** | **0.4414** | **0.0588** | **0.0942** | 2.27 | **1.70** | 0.359 / 96.6% |
| | `Hybrid-Emeans-2.5` | 1.41 | 143.9 | 0.2288 | 0.3908 | 0.0508 | 0.0871 | 2.30 | 1.71 | 0.276 / 98.5% |
| **`HERB 3B`** | `Lloyd-Naive-v4.0` (`L=48`) | 1.36 | 169.9 | 0.2760 | 0.4260 | 0.0488 | 0.0858 (R@20) | 1.93 | 1.86 | 0.531 / 50.0% |
| `(38.5k, INTRA-CORPUS,` | `HTMem-v4.1-Bal` | **0.50** | 138.8 | 0.3102 | 0.5033 | 0.0599 | 0.0928 | 2.31 | 1.76 | 0.466 / **99.0%** |
| `fit=485, te=245)` | `Emeans-Sph-2.5` | 1.32 | 135.7 | 0.3383 | 0.5473 | 0.0654 | 0.1007 | 2.29 | 1.75 | 0.345 / 98.0% |
| | `BalEmeans-Strict-5` | 1.42 | 138.3 | 0.3366 | 0.5408 | 0.0666 | 0.1033 | **2.25** | **1.62** | **0.171** / 96.1% |
| | **`BalEmeans-SoftBand-5`** | 1.25 | 138.4 | **0.3403** | **0.5539** | **0.0670** | **0.1048** | 2.26 | 1.77 | 0.359 / 96.6% |
| | `Hybrid-Emeans-2.5` | 1.43 | **118.5** | 0.3275 | 0.5297 | 0.0630 | 0.0963 | 2.29 | 1.66 | 0.276 / 98.5% |

**Key Part A2 Discovery:** Better `e-means` partitions do **NOT** merely accelerate indexing — they create measurably cleaner semantic neighborhoods for both `Leaf-Local-IDF` sparse scoring and `TextE2E-O1` cross-attention routing! On `HERB 3A` (unseen products), `BalEmeans-SoftBand-5` delivers **`+6.57%p` `nDCG@10`** over `HTMem-v4.1-Bal` (`+12.33%p` over `Lloyd-Naive-v4.0`), and beats `HTMem-v4.1-Bal` on **all 4/4 `TextE2E-O1` benchmarks** (`mean gain = +3.15%p nDCG@10` across the 4 suites!).

---

## 4. Part B: Large-Scale `300,000` & `1,000,000` Real `MS MARCO` Benchmark (`gpu01`, 1× RTX PRO 6000 Blackwell)

Executed on Slurm node `gpu01` (`1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB, SM 12.0`, `12 CPU cores`, `torch 2.11.0+cu128`, `triton 3.6.0`, `faiss 1.16.1`). All `1,000,000` real `BeIR/msmarco` passages (`bge-small-en-v1.5`, `384d`, encoded in `178.7s` at `5,596 docs/s`) include 100% of `Dev` (`1,000q`) and `TREC DL19` (`43q`) relevant documents (`LEAKAGE=0`, `results_part_b_scale_gpu01.json`).

### 4.1 Flat Large-Scale Clustering on `1,000,000 × 384` Real MS MARCO Passages (`k=36` & `k=1024`)

| Method | `k=36` Time (Cold / Warm) | `k=36` sphMSE | `k=36` Gini (`max/m`) | `k=1024` Time (Cold / Warm) | `k=1024` Speedup vs FaissLloyd | `k=1024` sphMSE | `k=1024` Gini (`max/m`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FaissLloyd-25ep-CPU` (12t) | 5.645s | 0.27739 | 0.107 (1.48) | 34.256s | 1.0× | 0.21790 | 0.173 (2.48) |
| `HTMem-v4.1-Bal-CPU` (12t) | 3.263s | 0.27940 | 0.066 (1.31) | 43.960s | 0.8× | 0.21900 | 0.036 (1.78) |
| `Emeans-Sph-1.5-CPU` (`NumpyEmeans`) | **0.859s** | 0.27706 | 0.121 (1.43) | **5.201s** | **6.6×** | 0.21791 | 0.164 (2.41) |
| `Emeans-Sph-2.5-CPU` (`NumpyEmeans`) | 1.323s | 0.27699 | 0.133 (1.56) | 6.893s | **5.0×** | 0.21764 | 0.167 (2.06) |
| `Emeans-Sph-5.0-CPU` (`NumpyEmeans`) | 3.431s | **0.27698** | 0.146 (1.73) | 11.319s | 3.0× | 0.21753 | 0.169 (2.38) |
| `BalEmeans-Strict-3-CPU` (tp) | 1.242s | 0.27736 | 0.002 (1.01) | **5.188s** | **6.6× (8.5× vs HTMem)** | 0.21859 | 0.012 (1.06) |
| `BalEmeans-Strict-5-CPU` (tp) | 2.937s | 0.27731 | 0.003 (1.01) | 8.754s | 3.9× (5.0× vs HTMem) | 0.21836 | 0.012 (1.08) |
| `Lloyd-25ep-GPU` (PyTorch) | 0.219s / 0.236s | 0.27772 | 0.139 (1.81) | 0.730s / 0.754s | 45.4× | 0.21787 | 0.171 (2.68) |
| `Emeans-Sph-1.5-GPU` (Triton) | 1.269s* / 0.319s | 0.27712 | 0.125 (1.84) | 2.833s* / **0.258s** | **132.8× (2.9× vs GPU-Lloyd)** | 0.21791 | 0.160 (2.05) |
| `Emeans-Sph-2.5-GPU` (Triton) | 0.664s* / 0.261s | 0.27708 | 0.125 (1.83) | 0.682s* / 0.273s | **125.5× (2.8× vs GPU-Lloyd)** | 0.21774 | 0.168 (2.39) |
| `Emeans-Sph-5.0-GPU` (Triton) | **0.228s** / **0.256s** | 0.27708 | 0.126 (1.83) | 0.343s / 0.278s | **123.2× (2.7× vs GPU-Lloyd)** | **0.21741** | 0.171 (2.49) |
| `BalEmeans-Strict-3-GPU` (`cg=False`) | 3.291s* / 0.343s | 0.27760 | **0.001 (1.01)** | 1.421s* / **0.253s** | **135.4×** | 0.21870 | **0.011 (1.07)** |
| `BalEmeans-Strict-5-GPU` (`cg=False`) | 0.305s / 0.301s | 0.27768 | 0.002 (1.01) | **0.301s** / 0.292s | **117.3×** | 0.21834 | 0.013 (1.08) |
| `BalEmeans-SoftBand-5-GPU` (`cg=False`) | — / 0.307s | 0.27720 | 0.111 (1.36) | — / 0.298s | **115.0×** | 0.21791 | 0.133 (1.47) |
| `Hybrid-Emeans-2.5-GPU` | 0.278s / 0.314s | 0.27757 | 0.039 (1.40) | 0.424s / 0.457s | 75.0× | 0.21820 | 0.072 (1.71) |

*\*First call for a new `(N, k)` shape incurs one-time Triton per-`k` JIT kernel compilation (`~1.0–3.0s`); steady-state warmed timings are shown right of `/`. Dead clusters = `0` for all methods.*

---

### 4.2 Full `depth=3` Tree Build & Real Retrieval (`MS MARCO 300k` & `1M`, `L=32`, `beams=(8, 32, 192)`)

#### `MS MARCO 300,000` Real Passages (`depth=3`, `~2.0%` active)
*FAISS `IndexFlatIP` 100% Ceiling: Dev `nDCG@10 = 0.8105, R@10 = 0.9349` | TREC DL19 `nDCG@10 = 0.7197`*

| Partitioner | Total Build (s) | Breakdown `rt / mid / lf` (s) | Root sphMSE | Gini (`max/m`) | Fill % | RAM (MB) | Dev nDCG@10 / R@10 | DL19 nDCG@10 | 1q 4t (ms) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `FaissLloyd-25ep-CPU` | 51.05 | 1.19 / 1.18 / 42.59 | 0.28610 | 0.127 (1.39) | 98.2 | 635 | 0.7747 / 0.8902 | 0.6754 | 1.78 |
| `Lloyd-25ep-GPU` | 53.29 | **0.08 / 0.20** / 46.65 | **0.28481** | 0.135 (1.38) | 98.3 | **629** | 0.7737 / 0.8904 | 0.6802 | 1.79 |
| `HTMem-v4.1-Bal-CPU` (Default) | **10.79** | 1.40 / 1.10 / **4.39** | 0.28712 | **0.037** (1.20) | 97.2 | 669 | 0.7727 / 0.8854 | 0.7055 | 1.70 |
| `Emeans-Sph-1.5-CPU` | 66.90 | 0.25 / 2.81 / 50.77 | 0.28614 | 0.127 (1.41) | 97.1 | 642 | 0.7776 / **0.8924** | 0.6682 | 1.69 |
| `Emeans-Sph-2.5-CPU` | 60.58 | 0.34 / 1.15 / 52.87 | 0.28596 | 0.124 (1.37) | 95.7 | 666 | **0.7783** / **0.8924** | 0.6841 | 1.75 |
| `Emeans-Sph-5.0-CPU` | 62.54 | 0.64 / 1.42 / 54.20 | 0.28612 | 0.117 (1.34) | 95.1 | 679 | 0.7745 / 0.8894 | 0.6733 | 1.81 |
| `Emeans-Sph-1.5-GPU` | 69.69 | 0.21 / 0.49 / 57.41 | 0.28638 | 0.144 (1.48) | 97.2 | 652 | 0.7722 / 0.8849 | 0.6779 | 1.75 |
| `Emeans-Sph-2.5-GPU` | 61.63 | 0.10 / 0.49 / 53.04 | 0.28604 | 0.152 (1.48) | 95.7 | 671 | 0.7723 / 0.8874 | 0.6774 | 1.81 |
| `Emeans-Sph-5.0-GPU` | 65.20 | 0.10 / 0.56 / 58.02 | 0.28622 | 0.123 (1.40) | 95.3 | 676 | 0.7736 / 0.8879 | **0.7087** | 1.75 |
| `BalEmeans-Strict-3-CPU` | 56.90 | 0.33 / 0.90 / 49.68 | 0.28665 | 0.046 (1.13) | 99.0 | 722 | 0.7605 / 0.8769 | 0.6809 | 1.64 |
| `BalEmeans-Strict-5-CPU` | 61.51 | 0.58 / 1.41 / 53.47 | 0.28663 | 0.046 (**1.13**) | **99.2** | 722 | 0.7605 / 0.8754 | 0.6799 | 1.61 |
| `BalEmeans-SoftBand-5-CPU` | 57.39 | 0.57 / 1.35 / 49.45 | 0.28606 | 0.115 (1.30) | 95.3 | 702 | 0.7733 / 0.8874 | 0.6722 | 1.71 |
| `BalEmeans-Strict-3-GPU` | 64.16 | 0.23 / 2.85 / 54.70 | 0.28683 | 0.045 (1.19) | 99.0 | 723 | 0.7692 / 0.8864 | 0.6973 | 1.63 |
| `BalEmeans-Strict-5-GPU` | 65.03 | 0.27 / 4.48 / 54.19 | 0.28679 | 0.045 (1.18) | 99.1 | 723 | 0.7706 / 0.8869 | 0.6902 | 1.69 |
| `Hybrid-Emeans-2.5-GPU` | 73.30 | 0.13 / 0.62 / 66.47 | 0.28671 | 0.085 (1.27) | 95.9 | 696 | 0.7706 / 0.8866 | 0.6830 | 1.77 |
| **`Tiered-Emeans2.5-CPU+HTMemLeaf`** | **11.43** | 0.37 / 1.30 / **3.89** | 0.28596 | 0.129 | 97.2 | 671 | 0.7757 / 0.8889 | 0.6719 | 1.86 |
| **`Tiered-Emeans2.5-GPU+HTMemLeaf`** | **14.31** | **0.09 / 0.51** / 4.64 | 0.28604 | 0.154 | 97.2 | 673 | 0.7754 / 0.8899 | 0.6819 | 1.76 |
| **`Tiered-BalEmeansStrict5-GPU+HTMemLeaf`** | **14.37** | 0.26 / 4.65 / **3.98** | 0.28679 | 0.046 | 97.3 | 656 | 0.7722 / 0.8884 | 0.6919 | **1.59** |

#### `MS MARCO 1,000,000` Real Passages (`depth=3`, `~0.60%` active!)
*FAISS `IndexFlatIP` 100% Ceiling: Dev `nDCG@10 = 0.6955, R@10 = 0.8572` | TREC DL19 `nDCG@10 = 0.7013`*

| Partitioner | Total Build (s) | Breakdown `rt / mid / lf` (s) | Root sphMSE | Gini (`max/m`) | Fill % | RAM (MB) | Dev nDCG@10 / R@10 | DL19 nDCG@10 | 1q 4t (ms) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `FaissLloyd-25ep-CPU` | 155.27 | 5.84 / 6.55 / 111.48 | 0.27859 | 0.109 (1.28) | 98.6 | **2,044** | 0.6426 / 0.7897 | **0.6664** | 2.02 |
| `Lloyd-25ep-GPU` | 139.41 | **0.24 / 0.47** / 109.67 | **0.27717** | 0.138 (1.52) | 98.6 | 2,065 | 0.6430 / 0.7833 | 0.6371 | 2.16 |
| `HTMem-v4.1-Bal-CPU` (Default) | 40.17 | 5.27 / 5.62 / 13.79 | 0.28039 | 0.075 (1.41) | 96.8 | 2,162 | 0.6495 / 0.7914 | 0.6531 | 1.93 |
| `Emeans-Sph-2.5-CPU` | 168.54 | 1.25 / 6.22 / 127.19 | 0.27830 | 0.129 (1.68) | 95.5 | 2,264 | 0.6520 / 0.7963 | 0.6531 | 2.33 |
| `Emeans-Sph-2.5-GPU` | 152.77 | 0.25 / 0.95 / 121.54 | 0.27830 | 0.116 (1.66) | 95.4 | 2,245 | 0.6383 / 0.7863 | 0.6394 | 2.16 |
| `Emeans-Sph-5.0-GPU` | 161.22 | 0.26 / 1.17 / 130.49 | 0.27833 | 0.128 (1.66) | 94.7 | 2,259 | 0.6476 / 0.7933 | 0.6462 | 2.15 |
| `BalEmeans-Strict-5-CPU` | 151.92 | 3.70 / 4.25 / 124.87 | 0.27861 | **0.049 (1.17)** | **98.7** | 2,391 | 0.6494 / 0.7937 | 0.6398 | 1.93 |
| `BalEmeans-Strict-5-GPU` | 245.35 | 0.30 / 7.03 / 207.46 | 0.27865 | 0.053 (1.18) | **98.7** | 2,391 | **0.6533** / **0.8007** | 0.6422 | **1.75** |
| `Hybrid-Emeans-2.5-GPU` | 191.65 | 0.30 / 1.26 / 152.16 | 0.27873 | 0.073 (1.41) | 95.2 | 2,259 | 0.6478 / 0.7947 | 0.6518 | 1.88 |
| **`Tiered-BalEmeansStrict5-GPU+HTMemLeaf`** | **36.37** | **0.30** / 6.68 / **12.63** | 0.27865 | 0.052 | 96.7 | **2,131** | 0.6509 / **0.8007** | 0.6421 | 1.84 |
| **`Tiered-Emeans2.5-GPU+HTMemLeaf`** | 41.92 | 0.27 / **0.97** / 13.23 | 0.27830 | 0.116 | 96.8 | 2,237 | 0.6334 / 0.7823 | 0.6496 | 2.68 |
| **`Tiered-Emeans2.5-CPU+HTMemLeaf`** | 44.09 | 1.39 / 4.00 / 12.87 | 0.27830 | 0.128 | 96.8 | 2,255 | 0.6469 / 0.7897 | 0.6536 | 2.26 |

---

## 5. Concrete Engineering Recommendation for `ht-mem`

Based strictly on our verified measurements, `ht-mem` should adopt `e-means` as an **optional, auto-tiered partitioner backend** (`partitioner="auto"` or `"emeans_softband"`) rather than replacing `balanced_spherical_kmeans` blindly everywhere:

1. **Tiered Node-Size Threshold (`N_threshold = 4,096`):**
   - **`N < 4,096` (all Level-2 leaf sub-problems + tiny corpora like MultiHop 609d):** Keep `HTMem-v4.1-Bal` (`balanced_spherical_kmeans`, 4-thread PyTorch full-batch) for speed — it is `4×–12×` faster than mini-batch `e-means` on small `N`. *(Opt-in `"quality"` mode can still enable `BalEmeans-SoftBand-5` on medium corpora like `HERB`/`LegalBench` where `+1.4%p` to `+6.6%p` `TextE2E-O1` accuracy outweighs `+1s` extra build time.)*
   - **`N >= 4,096` (Root & Mid levels of `18k–1M+` trees):** Dispatch to `faiss.contrib.e_means`:
     - **Default General-Purpose / TextE2E Preset:** `BalEmeans-SoftBand-5` (`nepochs=5, batch_law="throughput", u=0.005, lower_factor=0.70, upper_factor=1.35`, `cuda_graphs=False` on CUDA) — wins **4/4 `TextE2E-O1` suites** (`+1.40%p` to `+6.57%p` over `v4.1`) without strict-balance degradation on skewed contract corpora.
     - **Latency / Strict-SLA Scale Preset (`N >= 300k` Cold):** `Tiered-BalEmeansStrict5-GPU+HTMemLeaf` (`u=0.02, 1.0/1.0, batch_law="throughput", cuda_graphs=False` at `N >= 4,096`, `HTMem-v4.1-Bal` at `N < 4,096`) — builds a `1,000,000`-passage `depth=3` tree in **`36.37s`** (`Gini=0.052`, `1.84ms` 1q latency, `Dev R@10=0.8007`).
     - **Narrow-Cone Cold-Only Preset (e.g., FiQA zero-query):** `Hybrid-Emeans-2.5` (`Emeans(nepochs=2.5, spherical=True)` + 6 iters Track 5 margin-adaptive dual refinement) achieves the best FiQA Cold (`0.3882`) and Dual-Cold (`0.4049`) accuracy at `0.21ms`.
2. **Backend Dispatch & Packaging Guardrails:**
   - **Optional dependency:** Keep `faiss-cpu>=1.16.1` optional (`extras_require["emeans"]`) and fall back gracefully to `balanced_spherical_kmeans` when absent.
   - **CUDA:** Use `Emeans` / `EmeansBalanced(..., cuda_graphs=False)` (avoids PyTorch 2.11+cu128 CUDA-graph generator capture error on Blackwell).
   - **Linux CPU:** Use `NumpyEmeans` / `NumpyEmeansBalanced` (`faiss.knn`, `2×` faster than PyTorch-CPU `Emeans`).
   - **macOS CPU:** Use PyTorch-CPU `Emeans` / `EmeansBalanced` (never mix `NumpyEmeans` `faiss.knn` with `torch` OpenMP in the same macOS process due to dual `libomp.dylib` conflict, and never route to `mps`).

---

## 6. Artifacts & Verification Files

All deliverables live under `scratch/track15_emeans_benchmark/`:
- [audit_clean_code.py](file://docs/results/track15_emeans_benchmark/audit_clean_code.py) — AST + `tokenize` zero-comment/docstring auditor (`6/6` passed)
- [emeans_partitioners.py](file://docs/results/track15_emeans_benchmark/emeans_partitioners.py) — unified `PartitionedHTMemIndex` subclass & partitioner wrappers
- [run_part_0_api_micro.py](file://docs/results/track15_emeans_benchmark/run_part_0_api_micro.py) & [results_part_0_api_micro.json](file://docs/results/track15_emeans_benchmark/results_part_0_api_micro.json)
- [run_part_a_rag_corpora.py](file://docs/results/track15_emeans_benchmark/run_part_a_rag_corpora.py) & [results_part_a_rag_corpora.json](file://docs/results/track15_emeans_benchmark/results_part_a_rag_corpora.json)
- [run_part_b_scale_gpu01.py](file://docs/results/track15_emeans_benchmark/run_part_b_scale_gpu01.py), [run_part_b_tiered_verify.py](file://docs/results/track15_emeans_benchmark/run_part_b_tiered_verify.py), & [results_part_b_scale_gpu01.json](file://docs/results/track15_emeans_benchmark/results_part_b_scale_gpu01.json)
