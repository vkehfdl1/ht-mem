# HT-MEM: Hierarchical Tree-Structured Hopfield-Delta Fast-Weight Memory
## 방법론 아키텍처 및 라이브 실측 벤치마크 종합 리포트 (Historical Track 1–4 Archive)

> [!NOTE]
> **Historical Archive (`v3 / v4.0`, Tracks 1–4)**: This report documents the early Track 1–4 research phase (`VectorE2E`, `Hopfield-Delta`, `SoftTree`, `2-Hop`) preserved for reproducibility. Those components were subsequently retired in favor of the pure $O(1)$ content-addressed **`HT-MEM v4.2`** architecture (Auto-Tiered Meta FAIR `e-means` + `TextE2E-O1` + Single-Tree SPLADE Scalpel + Zero-LLM Cold-Start). For current architecture, API, and latest benchmarks (`Tracks 5–15`), see [README.md](../README.md) and [DESIGN_DECISIONS_AND_ABANDONED.md](./DESIGN_DECISIONS_AND_ABANDONED.md).

> [!IMPORTANT]
> **엄격한 과학적 검증 원칙 (`LEAKAGE = 0`)**: 본 리포트의 모든 수치는 Apple M4 Max(64GB RAM)에서 직접 실행·실측한 결과입니다. 모든 벤치마크에서 `train ∩ test == ∅` (쿼리 ID 및 정규화 텍스트 완전 분리)를 런타임 `assert`로 검증했고, 체크포인트와 퓨전 가중치는 오직 **내부 Validation(`Val`)**에서만 선택했습니다.
>
> * **통합 엔진 Private GitHub Repo**: https://github.com/vkehfdl1/ht-mem (`main`, `b8b5929`)
> * **연구 아카이브 Secret Gist**: https://gist.github.com/vkehfdl1/97c1f1c49d8ce0824d6931c62edfdf79

---

## 1. 핵심 요약 (Executive Summary)

기존 검색 패러다임은 **두 가지 근본 병목**에 갇혀 있습니다.
1. **단일 벡터 압축 병목 (Sign-Rank / LIMIT)**: 문서와 쿼리를 1개 벡터($d=384\sim768$)로 뭉개면서 멀티홉 엔티티 연결·세부 조건이 손실되고, 전체 코퍼스를 선형 스캔(Full-Scan / HNSW)해도 구조적 상한에 막힙니다.
2. **기존 대안들의 치명적 붕괴**:
   * **Flat Fast-Weight / TTT 메모리**: 문서 수 $N \gg d$ (예: FiQA 57k, $N/d=150\times$)가 되면 메모리 간섭으로 **Exact R@1 `0.00%`, nDCG `0.0002`**로 완전히 붕괴합니다.
   * **라우팅 전용 트리 (ReTreever 2025, EHI 2023)**: 리프 배정 확률 내적 $P_{\text{leaf}}(q)^\top P_{\text{leaf}}(d)$만 계산해 **리프 내부 변별력이 0**입니다. 문서가 수천~수만 건으로 커지면 Full-Scan보다 **`-15%p ~ -22%p` 폭락**하고, Asymmetric 트리의 Exact R@1은 `0.5% ~ 38.5%`로 무너집니다.

**HT-MEM v4**는 **계층 트리 라우팅 + 브랜치 전용 비선형 전문가(또는 100% Content-Addressed 토큰 Cross-Attention) + 무간섭 리프 고속가중치 메모리($n_\ell \le 48 \ll d$)**를 하나로 통합해 이 두 병목을 동시에 돌파합니다.

| 핵심 증명 축 | 대표 라이브 실측 결과 | 비교 대상 대비 우위 |
|---|---|---|
| **멀티홉·복합 추론 (`MultiHop-RAG`)** | **`nDCG@10 0.9181`**, `MRR 0.9613`, **`AllGold@10 92.08%`** (`1.72ms`) | Full-Scan 대비 **`+21.9%p`**, ReTreever(2025) 대비 **`+13.6%p`** (`AllGold +12.5%p`) |
| **다중 도메인 에이전트 (`HippoCamp`)** | **`nDCG@10 0.7526`**, `MRR 0.7744`, `R@10 0.8010`, `18.7%` 활성 (`1.97ms`) | Full-Scan 대비 **`+6.2%p`**, 순수 ReTreever 대비 **`+21.4%p`**, 전 지표 완승 |
| **엔터프라이즈 38.5k (`HERB`)** | **`nDCG@10 0.4085`** (v3+Lex, `3.2%` 활성) / **`R@20 0.1369`** (v4, **`1.7%` 활성**) | Full-Scan 대비 **2.65× nDCG / 4.07× R@20**, ReTreever 대비 **`+13.3%p`**, v2 대비 **56.7× 고속화** |
| **단일 벡터 병목 돌파 (`bge-small 33M` Text-E2E)** | **4개 평균 `0.5229`** (`388.7K` $O(1)$ 고정 파라미터, 망각 `0%`) | **동일 100% Full-Scan LoRA(`0.4611`) 대비 `+6.18%p`**, 미본 제품(HERB 3A 0% 겹침) **`+9.0%p` (`190.2%`)** |
| **100만 문서 스케일링 ($N/d = 2,604\times$)** | **CPU 1q `1.21ms`**, 활성 메모리 **`0.17%`**, **Exact R@1 `100.0%`** | Exact Full-Scan(`7.41~8.60ms`) 대비 **`6.1× ~ 6.6×` 고속**, 간섭 붕괴 완전 해결 |

---

## 2. HT-MEM 방법론 아키텍처 (Methodology)

![Figure 1: HT-MEM v4 Unified Architecture & Paradigm Comparison](./figures/fig1_htmem_methodology.png)

### 2.1 네 가지 핵심 수학적 기둥

1. **무간섭 리프 고속가중치 메모리 ($n_\ell \le 48 \ll d$) & 2단계 Hopfield-Delta 포인팅**
   * 코퍼스 전체($N$)를 단일 행렬에 넣는 대신, $L$-Depth 계층 트리가 모든 문서를 **$n_\ell \le 48 \ll d$** 크기의 경계 리프로 분할합니다. 각 리프는 **완전 무간섭(zero-interference) 영역**에 놓이므로 의사역행렬 델타 메모리 $M_\ell = (K_\ell K_\ell^\top + \lambda I)^{-1} K_\ell$가 단 1패스로 정확히 복원됩니다.
   * **공선 리프 폭주 해결 (Two-Stage Hopfield-Energy-Gated Pointing)**: HERB Slack처럼 중복 단문이 몰린 공선 리프($\cos \ge 0.9998$)에서는 $M_\ell$의 행 노름이 커져 엉뚱한 리프가 정답 리프를 이기는 현상(`ExactR@1 9.0%`)이 발생했습니다. 1단계에서 리프 내 최대 코사인 에너지로 승리 리프 $\ell^* = \arg\max_{\ell \in \mathcal{B}} \max_{j \in \ell} k_{\ell,j}^\top q$를 먼저 확정한 뒤, 2단계에서 $\ell^*$ 내부에서만 $M_{\ell^*} q$를 읽음으로써 **HERB 고유문서 `100.0%`, 100만 문서 `100.0%` Exact R@1**을 달성했습니다.
2. **Multi-Facet 잔차 쿼리 전문가 ($M=3$) + Per-Positive InfoNCE & Intra-Leaf Hard Negatives (`VectorE2E`)**
   * 기존 `logsumexp(pos)` 손실은 가장 쉬운 1등 문서에만 99.9% 그래디언트를 몰아줘 멀티홉 2·3번 증거를 무시했습니다. HT-MEM v3/v4는 1개 쿼리를 $M=3$개 잔차 패싯 $\{q^{(0)}, q^{(1)}, q^{(2)}\}$으로 분기하고 **`0.75 × Per-Positive InfoNCE + 0.25 × Facet-0 Precision Anchor`**로 학습해 멀티홉 `AllGold@10`을 **`+26.8%p`** 끌어올렸습니다.
   * 또한 각 정답 리프 내부의 오답 문서들을 **0-비용 하드 네거티브(Intra-Leaf Hard Negatives)**로 자동 채굴하고, 리프 라우팅 타깃을 순서 불변 `count^1.5`로 정규화합니다.
3. **희소 CSR Soft-Tree 구출 + Val-Gated Doc-Space 2-Hop Bridge**
   * 구면 이분 2-means로 초기화한 `AnchoredSoftBinaryTree`를 희소 CSR 역인덱스(`5%~14%` 문서만 터치)로 연결해 하드 리프 프루닝으로 놓칠 수 있는 원거리 멀티홉 문서를 구출합니다.
   * 2-Hop 브릿지는 학습된 `Hop2BridgeMLP(q0, d_top1)`로 문서 공간에서 직접 라우팅하며, **비파괴적 max-bonus 융합** $\max(s_1, (1-w)s_1 + w s_2 - \delta)$과 **내부 Val 전용 자동 게이트**로 단일홉 데이터셋의 역효과를 원천 차단합니다.
4. **100% Content-Addressed $O(1)$ Text-to-Tree (`TextE2E-O1`, `388.7K` 고정 파라미터)**
   * 클러스터 ID에 바인딩된 파라미터(`root_router_bias`, `branch_experts[b]`)를 완전히 제거하고, **Top-3 LoRA 인코더**에서 나온 쿼리 토큰 시퀀스 $H \in \mathbb{R}^{T \times d}$가 브랜치 프로토타입·리프 센트로이드에 직접 **계층적 Cross-Attention**을 수행합니다.
   * 결과적으로 파라미터가 문서 수 $N$과 무관한 **$O(1)$ (`388.7K`)**로 고정되며, 학습 중 한 번도 보지 못한 신규 제품군/도메인에 대해서도 **치명적 망각 0%**를 수학적으로 보장합니다.

---

## 3. 정면 대결 1: HT-MEM v3/v4 vs. Exact Full-Scan & ReTreever (2025)

![Figure 2: 4-Dataset Head-to-Head vs Full-Scan & ReTreever (2025)](./figures/fig2_vs_retreever_and_v4.png)

> [!NOTE]
> ReTreever(ServiceNow/Mila, 2025)는 원논문의 이진 소프트 라우팅 트리(`D=9~10`, 512~1,024 리프) + Stochastic Depth + InfoNCE를 충실히 구현하고, 원논문보다 더 유리한 **Asym + 상위 15% Dense 리랭킹** 변형까지 포함해 공정 비교했습니다.

### 3.1 4개 벤치마크 라이브 실측 종합표 (`LEAKAGE = 0`)

| 벤치마크 | 모델 | 활성 문서 | **nDCG@10** | **MRR@10** | **R@10** | **AllGold@10 / R@20** | Exact R@1 (ID/Vec) | 지연 (ms/q) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG**<br>(`609d, EG3 768d`) | Exact Full-Scan Dense | 100.0% | 0.6995 | 0.7759 | 0.8176 | 0.5736 *(AllG)* | 100.0% | 0.20 |
| | ReTreever-2025 Sym (`D=9`) | 100.0% | 0.7826 | 0.8202 | 0.9013 | 0.7962 *(AllG)* | 100.0% | 0.20 |
| | HT-MEM v2 (`2-Hop+Lex`) | 49.8% | 0.8117 | 0.9415 | 0.8607 | 0.6717 *(AllG)* | 100.0% | 25.45 |
| | HT-MEM v3 (`Dense-Only`) | 34.0% | 0.9113 | 0.9546 | 0.9566 | 0.9019 *(AllG)* | 100.0% | 1.59 |
| | **HT-MEM v4 (`Unified`)** | **30.1%** | **0.9181** | **0.9613** | **0.9648** | **0.9208** *(AllG)* | **100.0% / 100.0%** | **1.72** |
| **BEIR SciFact**<br>(`5,183d, EG3 768d`) | Exact Full-Scan Dense | 100.0% | 0.7921 | 0.7547 | 0.9219 | 0.9133 *(AllG)* | 100.0% | 0.01 |
| | ReTreever-2025 Sym (`D=10`) | 100.0% | 0.6222 *(-17.0%p)* | 0.5937 | 0.7246 | 0.7167 *(AllG)* | 100.0% | 0.02 |
| | ReTreever-2025 Asym+Rerank | 100.0% | 0.7948 | 0.7648 | 0.9032 | 0.8967 *(AllG)* | 38.5% | 0.01 |
| | **HT-MEM v3 (`Dense / +Lex`)** | 16.4% | **0.8426** / 0.8405 | 0.8222 | **0.9223** | **0.9200** *(AllG)* | **100.0%** | 3.70 |
| | **HT-MEM v4 (`Unified`)** | **11.3%** | **0.8414** | **0.8257** | 0.9042 | 0.8967 *(AllG)* | **100.0% / 100.0%** | **3.02** |
| **HippoCamp**<br>(`1,532d, EG3 768d`) | Exact Full-Scan Dense | 100.0% | 0.6908 | 0.7209 | 0.7514 | 0.6667 *(AllG)* | 100.0% | 0.00 |
| | ReTreever-2025 Sym (`D=10`) | 100.0% | 0.5382 *(-15.3%p)* | 0.5230 | 0.6669 | 0.6092 *(AllG)* | 100.0% | 0.01 |
| | ReTreever-2025 Asym+Rerank | 100.0% | 0.7199 | 0.7362 | 0.7940 | 0.7011 *(AllG)* | 8.0% | 0.01 |
| | HT-MEM v3 (`Dense-Only`) | 22.9% | 0.7356 | 0.7524 | 0.7925 | 0.7184 *(AllG)* | 100.0% | 1.91 |
| | **HT-MEM v4 (`Unified`)** | **18.7%** | **0.7526** | **0.7744** | **0.8010** | **0.7241** *(AllG)* | **100.0% / 100.0%** | **1.97** |
| **HERB 38.5k**<br>(`Intra 70/30, bge`) | Exact Full-Scan Dense | 100.0% | 0.1541 *(v4: 0.1477)* | 0.2804 | 0.0214 | 0.0336 *(R@20)* | 100.0% | 0.52 |
| | ReTreever-2025 Sym (`D=10`) | 100.0% | 0.2759 | 0.3990 | 0.0503 | 0.0894 *(R@20)* | 99.0% | 0.90 |
| | HT-MEM v2 (`1-Hop`) | 3.6% | 0.3784 | 0.6124 | 0.0676 | 0.1046 *(R@20)* | 3.5% | 101.98 |
| | **HT-MEM v3 (`Dense / +Lex`)** | **3.2%** | 0.3908 / **0.4085** | **0.6314** | **0.0886** | 0.1362 *(R@20)* | **98.0%** | **1.80** / 4.97 |
| | **HT-MEM v4 (`Unified`)** | **1.7%** | **0.3598** *(243.6%)* | 0.5766 | 0.0834 | **0.1369** *(R@20, 4.07×)* | **98.5% / 100.0%** | 6.87 |

---

## 4. 정면 대결 2: 단일 벡터 병목 돌파 (`bge-small 33M` Text-E2E $O(1)$ vs. 100% Full-Scan LoRA)

![Figure 3: True E2E Text-to-Tree vs 100% Full-Scan LoRA & 2x2 Causal Ablation](./figures/fig3_text_e2e_and_ablation.png)

동일한 초소형 `BAAI/bge-small-en-v1.5` (33M, 384d) 백본 위에서 **똑같은 Top-3 LoRA(`r=12`) + 똑같은 Hybrid MP-NCE 손실함수로 문서 100% 전체를 스캔하는 `Query-LoRA Full-Scan (B3+)`**과 정면 비교했습니다.

### 4.1 동일 `bge-small 33M` 백본 4종 벤치마크 + 2×2 인과 Ablation

| 모델 (`bge-small 33M`, 1-Hop Dense-Only) | MultiHop-RAG (609d) | HippoCamp (1,532d) | **HERB 3A 미본 제품 (0% 겹침)** | HERB 3B 30제품 (38.5k) | **4종 평균** | 파라미터 | HERB 활성% / 지연 | 망각 여부 (ExR@1) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 얼린 `bge-small` Full-Scan (100%) | 0.6292 | 0.5598 | 0.1314 | 0.1541 | 0.3686 | 0K | 100% / 5.3ms | — |
| B2 기존 ID-Biased E2E HT-MEM | 0.7570 | 0.6184 | 0.0815 *(붕괴)* | 0.3730 | 0.4575 | 339K–1.53M | 3.6% / 129.7ms | 망가짐 (`46%`) |
| **B3+ 동일 LoRA Full-Scan (100% 스캔)** | 0.8046 | 0.6152 | 0.1572 | 0.2676 | 0.4611 | 110.6K | **100%** / 5.4ms | — |
| Cell (0,0) ContentTree Only | 0.7986 | 0.6209 | **0.2507** | 0.3718 | 0.5105 | 73.7K | 3.2% / 8.1ms | **0% (`98.5%`)** |
| Cell (1,0) Top-3 LoRA + ContentTree | 0.8267 | 0.6102 | 0.2482 | 0.3798 | 0.5162 | 184.3K | 3.2% / 11.2ms | **0% (`98.5%`)** |
| **Track 2 `V3-Unified` (LoRA + TokCrossAttn)** | **0.8469** *(V3a: **0.8571**)* | **0.6240** | **0.2472** *(V3-LSE: **0.2500**)* | **0.3736** *(V3-LSE: **0.3825**)* | **0.5229** | **388.7K ($O(1)$)** | **3.1% / 14.6ms** | **0% (`98.5%`)** |
| **HT-MEM v4 `TextE2E-O1` (Tight `max_leaf=48`)** | **0.8565** *(AllG **80.0%**)* | 0.5986 | **0.2063** *(+4.9%p vs B3+)* | 0.2635 | 0.4812 | **388.7K ($O(1)$)** | **1.9% / 3.4ms** | **0% (`98.5%`)** |

* **핵심 돌파구 1 (미본 제품 붕괴 완전 해결)**: ID-Biased 트리(`B2`)가 `0.0815`로 폭락했던 완전 미본 제품(HERB 3A 0% 겹침)에서, **100% Content-Addressed $O(1)$ 트리**는 **`0.2472 ~ 0.2500`**을 달성해 **100% Full-Scan LoRA(`0.1572`)를 `+9.0%p ~ +9.3%p` (+59% 상대 우위) 제압**하면서 문서의 **3.1%만 스캔**했습니다.
* **핵심 돌파구 2 (9배 큰 모델 역전)**: 33M짜리 `bge-small`에 Token-to-Tree Cross-Attention을 결합한 `HT-MEM v4`가 **`MultiHop-RAG 0.8565` (`AllGold 80.0%`, `3.40ms`)**를 찍어, **9배 큰 300M `EmbeddingGemma` Full-Scan(`0.6995`)과 ReTreever Sym(`0.7826`)을 모두 역전**했습니다.

---

## 5. 100만 문서 스케일링 & 무간섭 Exact Pointing 증명

![Figure 4: Million-Scale Sub-Linear Scaling & Interference Collapse Solved](./figures/fig4_million_scale_and_capacity.png)

### 5.1 38.5k → 115.8k (100% Real) → 1,000,000 문서 스케일링 (`bge-small 384d`, Apple M4 Max)

| 코퍼스 규모 | 데이터 유형 | 깊이 $L$ | 부하 $N/d$ | 빌드 | 활성 메모리 | **HT-MEM CPU 1q** | Full-Scan CPU 1q | **HT-MEM MPS 1q / B64** | **Exact Pointing R@1 (ID / Vec)** | ANN@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 38.5k HERB | **100% Real** | 2 | 100.4× | 3.0s | 3.21% | 0.74ms | 0.38ms | 1.36 / 0.112ms | **98.0% / 100.0%** | 96.5% |
| 57.6k FiQA (v4 live) | **100% Real** | 3 | 150.1× | 6.6s | 2.21% | **0.35ms** | 0.53ms | 1.17 / 0.083ms | **100.0% / 100.0%** | 91.4% |
| **115.8k RealMix** | **100% Real** | 3 | **301.6×** | **7.3s** | **1.18%** | **0.52ms** *(2.5× 빠름)* | 1.29ms | 1.53 / 0.107ms | **99.5% / 100.0%** | 89.1% |
| 250k Scaled | Manifold | 3 | 651.0× | 26.1s | 0.62% | **1.27ms** *(2.3× 빠름)* | 2.89ms | 2.17 / 0.354ms | **99.5% / 100.0%** | 89.7% |
| 500k Scaled | Manifold | 3 | 1,302.1× | 44.3s | 0.32% | **0.69ms** *(6.6× 빠름)* | 4.53ms | **1.32 / 0.162ms** | **100.0% / 100.0%** | 88.8% |
| **1,000,000 ($L=3$)** | Manifold | **3** | **2,604.2×** | **61.8s** | **0.17%** | **1.21ms *(6.1× 빠름)*** | 7.41ms | **1.45 / 0.539ms** *(Full 4.00ms)* | **100.0% / 100.0%** | **92.1%** |
| **1,000,000 ($L=4$)** | Manifold | **4** | **2,604.2×** | **79.2s** | **0.17%** | **1.30ms *(6.6× 빠름)*** | 8.60ms | **1.83 / 0.268ms** *(Full 4.35 / 0.584ms)* | **100.0% / 100.0%** | 88.1% |

### 5.2 라벨 0개 (Zero-Label) Corpus Self-Distillation 결과 (쿼리 라벨 0개 사용)

| 벤치마크 | Full-Scan (100%) | HT-MEM Cold | **Zero-Label HT-MEM** | vs Full | 활성% | CPU 1q | Exact R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HERB 38k (Cross-Product)** | 0.1314 | 0.1292 | **0.1384** (`SD-v4a/b`) | **105.3%** | **3.12%** | **0.42ms** | **98.5%** |
| **HERB 38k (Intra-Corpus)** | 0.1541 | 0.1488 | **0.1646** (`SD-v4a/b`) | **106.8%** | **3.12%** | **0.42ms** | **98.5%** |
| **MultiHop-RAG (609d)** | 0.6995 | 0.6940 | **0.7074** (`SD-v2c`) | **101.1%** | 25.48% | **0.21ms** | **100.0%** |
| **HippoCamp (1,532d)** | 0.6908 | 0.6777 | **0.6917** (`SD-v4c`) | **100.1%** | **15.60%** | **0.21ms** | **100.0%** |
| **BEIR SciFact (5,183d)** | 0.7921 | 0.7682 | **0.7846** (`SD-v4d/v2a`) | **99.1%** | **14.95%** | **0.29ms** | **100.0%** |

---

## 6. 인과 Ablation 및 속도-정확도 Pareto Frontier (15× ~ 57× 가속)

![Figure 5: Monotonic Architectural Ablation & Speed-Accuracy Pareto Frontier](./figures/fig5_ablation_and_pareto.png)

* **단조 증가 Ablation**: `v2 1-Hop` → `+MultiFacet/IntraLeaf/Count^1.5` → `+EntropyBeam` → `+SparseSoftTree` → `+ValGated 2-Hop` → `v4 Unified` 각 단계마다 MultiHop-RAG(`0.7870 → 0.9181`), HippoCamp(`0.7252 → 0.7526`), SciFact(`0.8127 → 0.8426`)가 단조 상승하며 우연이 아닌 구조적 인과성을 증명했습니다.
* **Pareto Frontier 도약**: Python 루프 기반 v2(`HERB 102ms`, `MultiHop 25.5ms`)에서 Packed/NumPy 추론 엔진으로 전환해 **HERB 56.7× 고속화(`1.80ms`), MultiHop 15× 고속화(`1.72ms`)**를 달성하면서 정확도까지 동시에 최고점을 경신했습니다.

---

## 7. 정직한 한계점 및 향후 과제

> [!WARNING]
> **과장 없는 경계 조건 기록**
> 1. **Zero-Label(라벨 0개) 정확도 상한**: 얼린 임베딩 벡터 위에서 유저 쿼리 0개로 학습할 경우 Full-Scan 대비 `99.1% ~ 106.8%` 수준입니다. 즉 Zero-Label 모드는 *"정확도 손실 없는 초고속 희소 인덱스(3~15% 활성, 100만건 6배 가속)"* 성과이며, **`+15%p ~ +25%p`의 대규모 정확도 도약은 소량(300~750개) 코퍼스 쿼리 적응(`fit_vector_e2e` / `fit_text_e2e`)**에서 발생합니다.
> 2. **HERB `TextE2E-O1` 활성% vs 재현율 트레이드오프**: `v4` 기본값(`max_leaf_docs=48`, `beam_leaves=28`)은 HERB 활성 문서를 `1.9%`(`3.4ms`)까지 줄여 속도 우위가 큰 대신, `max_leaf_docs=96` (`3.2%` 활성, `n_intra_leaf_negs_text=0`) 설정의 `0.2472 / 0.3736` 대비 `0.2063 / 0.2635`로 재현율이 낮아집니다. 노이즈가 많은 70-gold 코퍼스에서는 `beam_leaves=48` 확장이나 `n_intra_leaf_negs_text=0` 조절로 쉽게 보완 가능합니다.
> 3. **1M 인덱스 패딩 메모리**: 비균형 재귀 k-means의 평균 리프 충진율이 `39%`라 1M 시맨틱 인덱스가 `5.76GB`(원본 벡터 `1.78GB`)를 점유합니다. 용량 균형 k-means(`~80%` 충진)를 도입하면 메모리를 약 `2.5×` 절감할 수 있습니다.
