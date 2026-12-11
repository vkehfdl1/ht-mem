# Track 20: Exchange-Signal Graph & PageRank / Active-Subgraph PPR Experiment (Opt-In Study, Not Merged into Core)

**Status**: **Experimental Record Only — Not Merged into Core `src/ht_mem/`**  
**Decision**: Keep core `HT-MEM` pure (frozen dense tree + optional SPLADE scalpel + $O(1)$ neural head). If a future deployment targets **link-rich, multi-hop, low-active-beam (`2%–15%`) Cold / Few-Shot corpora** (e.g., local file graphs, wikis, enterprise cross-referenced docs), **Active-Subgraph 2-Step PPR + Out-of-Beam 1-Hop Expand** is the only variant worth enabling as a strictly **opt-in**, dual-gated (`coverage >= 0.35` AND `mean_out_degree >= 1.50`) + validation-gated extension.

---

## 1. Motivation & Tested Hypothesis

We tested whether **document-to-document exchange signals** (explicit links/paths/imports, directional title mentions, structured IDs like `PROJ-42`/`#123`/`Section X`, version lineage, and bounded rare-entity bridges) combined with **PageRank / Personalized PageRank (PPR)** can improve `HT-MEM` retrieval **without**:
- re-indexing frozen document embeddings (`0.0s`),
- adding cluster-ID-bound parameters (`0` extra neural params, `0%` catastrophic forgetting), or
- violating `LEAKAGE=0` (static corpus-only graph; no click/view-count logs).

All experiments were run on `BAAI/bge-small-en-v1.5` (`33M`), `seed=42`, `depth=2` `PackedHTMemIndex`, under strict `LEAKAGE=0`.

---

## 2. Three Graph Mechanisms Evaluated

1. **Branch-Level 1-Step PPR Rescue** (`branch_adj_csr`, `beta_route=0.15`): Aggregate doc edges to branch-to-branch transitions and propagate top-beam branch probabilities 1 step.
2. **Static Intra-Leaf PageRank Tie-Breaker** (`doc_pr_log`, `authority_gamma=0.05`): Compute offline global PageRank (`d=0.85`, 20 iters) and add leaf-internal `dn_std`-scaled z-score bonus.
3. **Document-Level Active-Subgraph 2-Step PPR + Out-of-Beam 1-Hop Expand** (`beta_score=0.15..0.25`, `ppr_steps=2`, `ppr_lambda=0.50`, `expand=16`): Seed from top-32 active candidates, optionally pull up to 16 unvisited 1-hop neighbors of the top-8 seeds into the candidate pool (scored with the query embedding), run 2-step PPR on the active subgraph CSR, and blend z-scored base and PPR scores.

---

## 3. Empirical Results (`LEAKAGE=0`, `BAAI/bge-small-en-v1.5`)

### 3.1 Cold (`0.0s` Training) Component Ablation

#### A. `HotpotQA-500q` (Wikipedia Multi-Hop, `N=4,937`, `Q=500`, 2-gold, `beams=(6, 16)`)
| Variant | nDCG@10 | MRR@10 | Recall@10 | AllGold@10 | Active % | Lat (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| `0. Full-Scan Dense (100%)` | `0.8711` | `0.9310` | `0.9350` | `0.8700` | `100.0%` | — |
| `1. HT-MEM Cold Base` | `0.8338` | `0.9120` | `0.8850` | `0.7860` | `10.2%` | `0.18` |
| `DirOnly (title_mention+ID, cov=43.3%, deg=0.41)` + Subgraph PPR + Exp16 (`b=0.25`) | `0.8583` (`+2.45%p`) | `0.9061` | `0.9160` | `0.8480` (`+6.20%p`) | `10.2%` | `0.49` |
| **`AllEdges (+EntityBridge, cov=78.8%, deg=4.00)` + Subgraph PPR + Exp16 (`b=0.25`)** | **`0.8687` (`+3.49%p`)** | **`0.9186`** | **`0.9280` (`+4.30%p`)** | **`0.8660` (`+8.00%p`)** | **`10.3%`** | **`0.71`** |
| `AllEdges` + Branch 1-Step PPR only (`b=0.15`) | `0.8307` (`-0.31%p`) | `0.9096` | `0.8810` | `0.7800` | `10.2%` | `0.19` |
| `AllEdges` + Leaf PR Tie-Break only (`g=0.05`, `dn_std`-scaled) | `0.8322` (`-0.16%p`) | `0.9086` | `0.8840` | `0.7840` | `10.2%` | `0.43` |

- Recovers **93.6% of the gap to 100% Full-Scan** (`0.8338 -> 0.8687` vs `0.8711`) while touching only **`10.3%`** of documents (`+0.1%p` active docs).

#### B. `MultiHop-RAG` (News Multi-Hop, `N=609`, `Q=2,255`, `beams=(6, 12)`)
| Variant | nDCG@10 | MRR@10 | Recall@10 | AllGold@10 | Active % | Lat (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| `0. Full-Scan Dense (100%)` | `0.5828` | `0.6711` | `0.7049` | `0.4018` | `100.0%` | — |
| `1. HT-MEM Cold Base` | `0.5819` | `0.6709` | `0.7032` | `0.3991` | `46.4%` | `0.12` |
| `DirOnly (cov=17.6%, deg=1.42)` + Subgraph PPR + Exp16 (`b=0.25`) | `0.5844` (`+0.25%p`) | `0.6759` | `0.7036` | `0.3991` | `46.7%` | `0.37` |
| **`AllEdges (cov=92.4%, deg=6.06)` + Subgraph PPR + Exp16 (`b=0.25`)** | **`0.5935` (`+1.16%p`)** | **`0.6865`** | **`0.7145`** | **`0.4102` (`+1.11%p`)** | **`47.6%`** | **`0.57`** |
| `AllEdges` + Branch 1-Step PPR only (`b=0.15`) | `0.5814` (`-0.05%p`) | `0.6701` | `0.7026` | `0.3991` | `46.4%` | `0.16` |
| `AllEdges` + Leaf PR Tie-Break only (`g=0.05`, `dn_std`-scaled) | `0.5875` (`+0.56%p`) | `0.6791` | `0.7064` | `0.4009` | `46.4%` | `0.33` |

- Beats **100% Full-Scan Dense** (`0.5828 -> 0.5935`, `+1.07%p`) at `0.0s` training.

#### C. `SciFact` (Scientific Single-Hop, `N=5,183`, `Q=300`, `beams=(6, 16)`) — Boundary & Dual-Gate Check
| Variant | nDCG@10 | MRR@10 | Recall@10 | AllGold@10 | Active % | Lat (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| `0. Full-Scan Dense (100%)` | `0.7005` | `0.6669` | `0.8279` | `0.8133` | `100.0%` | — |
| `1. HT-MEM Cold Base` | `0.6548` | `0.6229` | `0.7784` | `0.7633` | `9.7%` | `0.18` |
| `AllEdges (cov=23.7%, deg=0.72)` — **Ungated** Subgraph PPR (`b=0.25`) | `0.6507` (`-0.41%p`) | `0.6186` | `0.7718` | `0.7567` | `9.8%` | `0.50` |
| **`AllEdges` — Dual-Gated (`cov>=0.35 & deg>=1.50` -> `OFF`)** | **`0.6548` (`+0.00%p`)** | **`0.6229`** | **`0.7784`** | **`0.7633`** | **`9.7%`** | **`0.17`** |

---

### 3.2 `TextE2E-O1` (`PolyTree-32`, `321.0K` params, `epochs=8`, `LEAKAGE=0`) Orthogonal Synergy

| Dataset (`fit/val/test`, `Act%`) | `TextE2E-O1` Base | `+ Subgraph PPR (b=0.15, Exp16)` | `+ Subgraph PPR (b=0.25, Exp16)` | Verdict |
|---|---:|---:|---:|---|
| **HotpotQA-500q** (`298/52/150`, `10.2%`) | `0.8366` (`AllG 0.7800`) | `0.8648` (`AllG 0.8600`) | **`0.8715` (`+3.49%p`, `AllG +8.00%p`)** | **Strong orthogonal win** (low active beam needs 2-hop out-of-beam rescue) |
| **MultiHop-RAG** (`1342/236/677`, `45.8%`) | **`0.9026` (`AllG 0.8804`)** | `0.8883` (`-1.43%p`) | `0.8883` (`-1.43%p`) | **Honest loss** (near-saturated high-shot `PolyTree-32` smeared by post-hoc PPR) |

---

## 4. Key Takeaways & Opt-In Adoption Boundary

1. **Rejected for Core**:
   - **Branch-level 1-Step PPR**: Hurt `3/3` datasets (`-0.05%p` to `-0.38%p`) because branch-level (~300 docs) edge aggregation is too coarse for per-query routing.
   - **Static Leaf PageRank Tie-Breaker**: Requires leaf-local `dn_std` scaling (unscaled z-score collapsed `nDCG@10` from `0.8338 -> 0.4886`); even when properly scaled, it was neutral to slightly negative on `2/3` datasets (`HotpotQA -0.16%p`, `SciFact -0.40%p`, `MultiHop +0.56%p`).
   - **Unconditional Post-Hoc PPR on High-Shot Saturated `TextE2E-O1`**: Hurts `-1.43%p` on `MultiHop-RAG` (`0.9026 -> 0.8883`) where `PolyTree-32` already produces sharp rankings over `45.8%` of a small corpus.
2. **Valid Opt-In Regime (Future Extension Reference)**:
   - **Only** enable **Document-Level Active-Subgraph 2-Step PPR + Out-of-Beam 1-Hop Expand (`expand=16`, `beta_score=0.20..0.25`, `ppr_lambda=0.50`)** when:
     1. Static graph density gate passes: **`coverage >= 0.35` AND `mean_out_degree >= 1.50`**, and
     2. Retrieval operates in a **Cold / Few-Shot / Low-Active-Beam (`Act <= 25%`)** or **validation-verified non-saturated** regime.
   - Expected benefit in that regime: **`+1.16%p` to `+3.49%p` `nDCG@10`** and up to **`+8.00%p` `AllGold@10`** at `0.0s` extra training, `0` extra neural params, and `+0.3–0.5ms/q` CPU overhead.
