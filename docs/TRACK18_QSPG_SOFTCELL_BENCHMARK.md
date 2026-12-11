# Track 18: Query-Steered Prototype Graph (QSPG) + Soft-Cell Ablation vs. HT-MEM v4.2.1 Tree

**Protocol**: Strict `LEAKAGE=0` (`assert_zero_leakage` on query IDs and normalized query texts), validation-only early stopping, identical frozen `BAAI/bge-small-en-v1.5` document embeddings, identical `L=32` balanced cells, identical $O(1)$ `PrototypeTokenCrossAttention` (`out_max_norm=0.85`, `0` cluster-ID params), matched active cell budget (`beam_leaves`), and identical `bs=1` 4-thread CPU `idx_1q` timing (`torch.set_num_threads(4)`).

- **Benchmark script**: [`benchmarks/exp_qspg_softcell.py`](../benchmarks/exp_qspg_softcell.py)
- **Raw JSON results**:
  - [`docs/results/track18_qspg_softcell/qspg_v2_mh_nf.json`](results/track18_qspg_softcell/qspg_v2_mh_nf.json)
  - [`docs/results/track18_qspg_softcell/qspg_v2_fiqa.json`](results/track18_qspg_softcell/qspg_v2_fiqa.json)

---

## 1. Architecture Tested

1. **Query-Steered Prototype Graph (`QSPG Hard-Cell`, `r=1`)**:
   - Replaces the parent-child tree router with a flat `k=16` kNN Prototype Graph over `L=32` balanced leaf cells.
   - Entry seed cells compute locally steered queries $q_s = f_\theta(H_q, c_s, \mathcal{N}_6(c_s))$ via `attend_node_vectors` + `refine_leaf_queries`, then expand graph neighbors using the locally steered tangent queries rather than a static global query.
   - Zero cluster-ID parameters (`364.1K` total params vs. `388.7K` for `HT-MEM v4.2.1 Tree`), preserving 0% forgetting on dynamic cell additions.
2. **Soft-Cell Barycentric Membership (`QSPG + Soft-Cell`, `r=2`)**:
   - Assigns each document soft barycentric weights `(w1, w2)` over its top-2 nearest cells (`tau=0.08`) and blends primary/secondary steered query scores when the secondary cell lies in the steered frontier.

---

## 2. Verified Benchmark Results (`LEAKAGE=0`, `seed=42`, Pure-Dense)

### 2.1 `BeIR/FiQA` (`57,638` docs, `fit=1800 / val=200 / test=648`, `beam_l=40`, 6 epochs)
| Method | Params | Act % | nDCG@10 | MRR@10 | R@10 | R@20 | Gold-in-Beam | CPU 4T `idx_1q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense 100% | 0.0K | 100.0% | 0.4035 | 0.4879 | 0.4639 | 0.5429 | 100.0% | 1.20 ms |
| Query-LoRA 100% | 110.6K | 100.0% | 0.4035 | 0.4879 | 0.4639 | 0.5429 | 100.0% | 1.20 ms |
| HT-MEM v4.2.1 Tree | 388.7K | 2.2% | 0.3776 | 0.4600 | 0.4332 | 0.4894 | — | 3.04 ms |
| **QSPG Hard-Cell (`r=1`)** | **364.1K** | **2.1%** | **0.3863** | **0.4736** | **0.4364** | **0.5027** | 75.6% | **1.91 ms** |
| QSPG + Soft-Cell (`r=2`) | 364.1K | 2.1% | 0.3862 | 0.4734 | 0.4364 | 0.5027 | 75.6% | 4.01 ms |

### 2.2 `BeIR/NFCorpus` (`3,633` docs, `fit=2297 / val=200 / test=323`, `beam_l=20`, 8 epochs)
| Method | Params | Act % | nDCG@10 | MRR@10 | R@10 | R@20 | Gold-in-Beam | CPU 4T `idx_1q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense 100% | 0.0K | 100.0% | 0.3451 | 0.5284 | 0.1620 | 0.2004 | 100.0% | 0.06 ms |
| Query-LoRA 100% | 110.6K | 100.0% | 0.3451 | 0.5284 | 0.1620 | 0.2004 | 100.0% | 0.06 ms |
| HT-MEM v4.2.1 Tree | 388.7K | 17.1% | 0.3215 | 0.5092 | 0.1409 | 0.1715 | — | 1.46 ms |
| **QSPG Hard-Cell (`r=1`)** | **364.1K** | **16.6%** | **0.3282** | **0.5164** | **0.1461** | **0.1808** | 42.1% | **0.98 ms** |
| QSPG + Soft-Cell (`r=2`) | 364.1K | 16.6% | 0.3281 | 0.5164 | 0.1461 | 0.1808 | 42.1% | 2.92 ms |

### 2.3 `MultiHop-RAG` (`609` docs, `fit=750 / val=132 / test=265`, `beam_l=6`, 8 epochs)
| Method | Params | Act % | nDCG@10 | MRR@10 | R@10 | R@20 | Gold-in-Beam | CPU 4T `idx_1q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Dense 100% | 0.0K | 100.0% | 0.6066 | 0.7060 | 0.7286 | 0.8387 | 100.0% | 0.02 ms |
| Query-LoRA 100% | 110.6K | 100.0% | 0.7739 | 0.8618 | 0.8742 | 0.9487 | 100.0% | 0.02 ms |
| **HT-MEM v4.2.1 Tree** | 388.7K | 30.9% | **0.8364** | **0.9201** | **0.9066** | **0.9415** | — | 1.02 ms |
| QSPG Hard-Cell (`r=1`) | **364.1K** | **26.7%** | 0.8327 | 0.9050 | 0.9016 | 0.9399 | 97.3% | **0.97 ms** |
| QSPG + Soft-Cell (`r=2`) | 364.1K | 26.7% | 0.8290 | 0.9037 | 0.8934 | 0.9355 | 97.1% | 1.47 ms |

---

## 3. Takeaways

1. **QSPG (`r=1`) outperforms `HT-MEM v4.2.1 Tree` on both accuracy and CPU latency at scale**, with fewer parameters (`364.1K` vs. `388.7K`) and fewer active docs:
   - `FiQA (57.6k)`: `+0.87%p` nDCG@10, `+1.36%p` MRR@10, `+1.33%p` R@20, **`1.59×` faster** (`1.91ms` vs. `3.04ms`).
   - `NFCorpus (3.6k)`: `+0.67%p` nDCG@10, `+0.72%p` MRR@10, `+0.93%p` R@20, **`1.49×` faster** (`0.98ms` vs. `1.46ms`).
   - `MultiHop-RAG (609d)`: virtual tie (`0.8327` vs. `0.8364`) at `4.2%p` fewer active docs (`26.7%` vs. `30.9%`) and faster (`0.97ms` vs. `1.02ms`).
2. **Soft-Cell (`r=2`) barycentric blending should be dropped**: `0.00%p` to `-0.37%p` nDCG change while inflating CPU `idx_1q` latency `1.5×–3.0×` (`1.91ms -> 4.01ms` on FiQA, `0.98ms -> 2.92ms` on NFCorpus).
3. **Next lever**: Pairing 2-hop `QSPG` navigation with the `SPLADE Leaf Scalpel` to close the remaining `Gold-in-Beam` gap against 100% Frozen Dense on `FiQA` and `NFCorpus`.
