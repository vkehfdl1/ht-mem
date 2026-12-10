# HT-MEM v4.2.1 설계도, 문서 DB 동결·수정 분석 및 Related Work 정리

본 문서는 **`HT-MEM v4.2.1`** (`src/ht_mem/`, `crates/`, `origin/main @ 529b72b` 기준)의 전체 아키텍처, 핵심 설계 파라미터의 실험적 근거(`Track 5`, `Track 12`, `Track 14`, `Track 15`, `Track 16`, **`Track 17 Fair Audit`**), **문서 벡터 DB를 동결할지 수정할지에 대한 트레이드오프와 직교 시너지**, 그리고 **선행연구(Related Work) 계보·구조 차이·노블티 경계**를 정리한 기준 문서이다.

---

## 1. 전체 설계도 (추상화 → 상세)

### 1.1 핵심 한 줄 요약
**문서 임베딩 DB는 단일 벡터 그대로 100% 동결(재임베딩 0초)해 둔 채, 노드 ID 파라미터가 0개인 공유 $O(1)$ Cross-Attention 연산자가 트리 프로토타입을 보고 질문만 영역별 맞춤 벡터로 즉석 변환해 전체의 2~5%만 탐색하는 검색기.**

```mermaid
flowchart LR
    D["1. 문서 트리<br/>(동결 문서 벡터를<br/>책장 → 32칸 서랍으로 패킹)"]
    Q["질문 입력"] --> E["2. 가벼운 질문 인코더<br/>(하위층 동결 · 상위 3층 LoRA)"]
    E -->|"요약 벡터 q_cls<br/>+ 토큰 상태 H_q"| A["3. 공유 O(1) 사서 f_θ<br/>(노드 ID 파라미터 0개<br/>프로토타입 보고 q_b, q_bl 합성)"]
    D -.프로토타입 c_v 참조.-> A
    A -->|"유력 2~5% 서랍 선택"| S["4. 최종 채점<br/>(동결 K_l 직접 내적<br/>+ 선택: SPLADE Scalpel & Gate)"]
    D --> S
    S --> R["Top-K 문서"]
```

### 1.2 4개 계층과 코드 매핑

| 계층 | Python (`src/ht_mem/`) | Rust (`crates/`) | 핵심 역할 |
|---|---|---|---|
| **1. 문서 트리 인덱스** | `partitioners.py`, `packed_index.py`, `math_ops.py` | `ht-mem-core/src/{kmeans,index,sparse}.rs` | 3-Tier 자동 균형 분할(`balanced_kmeans` / `BalEmeans-SoftBand` / `BalEmeans-Strict`), `1.20×` 마진 경계 복제, 32칸 0-RAM Free-Slot 패킹, Staging Buffer 기반 온라인 분기 증설 |
| **2. 질문 인코더** | `lora_encoder.py` | `ht-mem-candle` (병합 모델 로드) | 하위 $L{-}3$층 동결 + Prefix Caching, 상위 3층 `Q/K/V/O` LoRA(`r=12, α=24`), 배포 시 $W + (\alpha/r)BA$ 대수 병합 |
| **3. 공유 $O(1)$ 트리 모듈** | `neural_modules.py` (`PrototypeTokenCrossAttention`, `ContentAddressedTextTreeModule`) | `ht-mem-core/src/neural.rs` | 동결 프로토타입 $c_v$를 Query로 써서 질문 토큰 $H_q$에 Cross-Attention + 엄격한 잔차 노름 클램프(`out_max_norm = 0.85`) → 책장별 $q_b$ 및 서랍별 $q_{b,\ell}$ 재귀 합성 |
| **4. 선택적 Dual-Modal** | `packed_index.py`, `neural_modules.py` (`ConfidenceAdaptiveModalityGate`), `sparse_encoder.py` | `ht-mem-core/src/sparse.rs`, `ht-mem` | Dense 기하 유지($\beta=0$) + 리프별 CSR 슬라이스 + 0-파라미터 SPLADE Leaf Scalpel + 실시간 마진 기반 $O(1)$ Modality Gate |

### 1.3 학습·서빙 분리 아키텍처 (`docs/ARCHITECTURE_SPLIT.md`)

```mermaid
flowchart LR
    PY["오프라인 학습 (Python / PyTorch)<br/>src/ht_mem/"] -->|"LoRA 대수 병합<br/>export_bundle()"| BDL[".htmem/ 단일 번들<br/>manifest.json · index.htmm<br/>doc_ids.json · model.safetensors"]
    BDL --> RS["프로덕션 서빙 (순수 Rust)<br/>ht-mem-core · ht-mem · ht-mem-candle · ht-mem-cli<br/>(Python 의존성 0 · 100% Top-10 일치)"]
```

---

## 2. 블록 1·2 동작 원리와 실험적 근거

### 2.1 블록 1: 문서 트리 (`PackedHTMemIndex`)

```mermaid
flowchart TD
    IN["동결 문서 벡터 N개"] --> P["① 3-Tier 규모별 균형 군집화 (partitioner='auto')<br/>N < 4,096: Balanced Spherical K-Means<br/>4,096 ≤ N < 100k: BalEmeans-SoftBand [0.70, 1.35]<br/>N ≥ 100k: BalEmeans-Strict [1.0, 1.0]"]
    P --> OV["② 경계 보험 (target_root_overlap = 1.20×)<br/>(1등-2등) 마진 하위 20%를 2등 책장에도 복제"]
    OV --> TAG["책장 이름표: 서브프로토타입 6개 + 평균 c_b"]
    OV --> LF["③ 서랍 분할 (max_leaf_docs = 32)"]
    LF --> FILL["④ 0-RAM Free-Slot Fill<br/>32칸 고정 배열의 남는 빈칸에 인접 경계 문서 채움"]
    FILL --> PACK["서랍 이름표 c_bl + (M × 32 × d) 연속 배열 패킹"]
```

1. **왜 `4,096` / `100,000` 3-Tier로 자동 분기하는가 (`Track 15`, `v4.2.1`):**
   - `N < 4,096` (`emeans_min_n = 4096`): `e-means`는 미니배치 Python 루프 오버헤드가 있어 소형 노드(`N ≈ 609~900`)에 호출하면 빌드 시간의 **80~86%**가 오버헤드에 묶여 오히려 4~6배 느려짐 → `balanced_spherical_kmeans` 사용.
   - `4,096 ≤ N < 100,000` (`emeans_strict_min_n = 100000`): `BalEmeans-SoftBand` (`[0.70, 1.35], u=0.005`) 사용. 엄격한 `1.0/1.0` 균형은 자연 크기 편차가 큰 법률 계약(`LegalBench-RAG`)에서 `-2.04%p` 하락하므로 느슨한 대역을 유지해 정확도를 극대화 (`HERB 3A` 동일 `Local-IDF-Lift` 조건에서 `v4.1 k-means 0.2359` → `v4.2.1 emeans 0.2575`, `+2.16%p, 5/5 seeds, p=0.0001`).
   - `N ≥ 100,000`: 대규모 지연·균형 SLA를 위해 `BalEmeans-Strict` (`[1.0, 1.0], u ≥ 0.02`)로 자동 전환 (`1M MS MARCO depth=3` 빌드 `245.4s → 36.4s`, **6.75× 가속**, `Gini=0.052`, `1.84ms`).

   | 조건 | 전 레벨 `e-means` | `k-means`만 | **3-Tier 자동 분기 (`v4.2.1`)** |
   |---|---:|---:|---:|
   | 소형 노드 (`MultiHop 609d`) | 0.026s | **0.004s** | **0.004s** |
   | `MS MARCO 1M` (`depth=3`) 빌드 | 245.4s | 40.2s | **36.4s (`6.75×` 가속)** |
   | `HERB 3A` (`38.5k`, Dual-LID, 5-seed) | 0.2575 | 0.2359 | **0.2575 (`+2.16%p, p=0.0001`)** |

2. **경계 보험 (`target_root_overlap = 1.20×`) 동작 원리 (`Track 5`):**
   - 경계에 걸린 문서는 검색 시 반대쪽 책장만 선택되면 누락됨(실측: 경계 문서는 내부 문서보다 **1.76×~6.84×** 높은 Branch Miss).
   - 각 문서마다 `margin = cos(x, c_1st) - cos(x, c_2nd)`를 계산해, 마진이 가장 작은 **하위 20%**를 2등 책장에도 복제(`assign_root_by_cosine_margin`).
   - 과거 비율 규칙(`cos_2nd >= 0.93 * cos_1st`)은 `bge-small`처럼 좁은 원뿔(anisotropic cone, `med(cos1)=0.962, med(margin)=0.019`)에 몰린 임베딩에서 전체 문서의 **93~95%**를 복제해 RAM을 2배 폭발시키는 결함이 있었음. 분위수 방식으로 교체해 모델과 무관하게 정확히 `1.20×`로 고정.

3. **왜 서랍 크기가 `32`인가 (`Track 5` 90-config 스윕):**
   - 특정 백본 종속 값이 아니라 `max_leaf_docs = 32` 트리 기하 상수(`bge-small`, `EmbeddingGemma-2`, `EG3` 공통).
   - 정확도 최적 구간은 평균 서랍 크기 **24~32개**. `L=96/128/256`으로 키우면 서랍 센트로이드 해상도가 무너져 Cold·E2E 모두 하락(`HERB` E2E `-4.9%p`, `SciFact` `-2.3%p`).
   - 기존 일반 k-means는 채움률이 `49~58%`라 `L=48`을 잡아야 평균 `24~28개`가 나오고 절반이 0-패딩 낭비였음. 균형 분할(`93~99%` 채움)에서는 **`L=32`만으로 동일한 최적 평균 크기(`27~29개`)**를 맞추며 **RAM 30~66% 절감, 지연시간 29~46% 단축**.

4. **왜 빈칸 채우기(`Free-Slot Fill`)의 추가 메모리·연산이 `0`인가:**
   - 배치 행렬곱(`packed bmm`)을 위해 서랍 텐서는 무조건 `(n_leaves × 32 × d)` 고정 크기로 할당됨.
   - 예컨대 25개만 들어찬 서랍의 남는 7칸은 이미 `0.0`으로 RAM을 점유하고 행렬곱 연산도 그대로 통과한 뒤 마스크로 버려짐.
   - 이 **이미 할당·연산되는 7개 빈칸**에 같은 책장 내 인접 서랍 경계 문서를 채워 넣고 슬롯 마스크만 켜므로, **추가 RAM 0 바이트·추가 FLOPs 0**으로 리프 누락만 대폭 감소(`SciFact` 리프 미스 `25.7% → 6.1%`, 4.2× 감소).

5. **운영 중 새 문서 추가 (온라인 확장, `v4.2.1` Staging Buffer 포함):**
   - **배치 단위 신규 도메인 (`Disjoint Dynamic`, `spawn_new_branches_from_docs`):** 기존 루트 프로토타입·브랜치 요약·리프 센트로이드를 한 비트도 수정하지 않고(`0.000000 drift`, `T1`-scoped nDCG diff `0.000000`) 신규 책장만 옆에 증설.
   - **무라벨 스트리밍 (`Online Dynamic`, `stage_novel_docs=True`):** 낯선 문서를 바로 기존 리프에 꽂지 않고 스테이징 버퍼에 모아 응집도(coherence) 조건 충족 시 신규 책장으로 승격. `v4.2.1` 도입으로 Stage 3 리프 폭증을 절반 이하로 억제(`2,967 → 1,459.4`개)하고 `T1`-scoped nDCG 편차를 `6.4×` 축소(`0.0124 → 0.00195`, 루트 프로토타입 drift `0.000000`). *(정직한 한계: 기존 도메인과 코사인 유사도가 높아 신규 임계치를 넘는 일부 문서는 기존 리프로 유입되어 해당 리프의 센트로이드 잔여 변화 `0.5751` 발생.)*

### 2.2 블록 2: 가벼운 질문 인코더 (`TopKLoRAEncoder`)

- **분할 구조:** 하위 $L{-}3$층 완전 동결 + 상위 3층 Attention(`q, k, v, o`)에만 LoRA(`r=12, α=24`) 부착.
- **Prefix Caching:** 하위 층이 불변이므로 학습 시작 전 전체 학습 질문을 하위 층까지 1회 통과시켜 `H_pre`를 캐싱 → 학습 루프는 상위 3층만 역전파해 전체 백본 연산의 **75~90% 생략**.
- **2종 출력:** 일반 Bi-Encoder와 달리 문장 요약 벡터 `q_cls` 1개뿐 아니라 **접두어·패딩을 제외한 단어별 토큰 벡터 $H_q$**를 함께 3번(공유 사서)으로 전달.
- **배포 시 오버헤드 0:** 번들 export 시 $W_{\text{merged}} = W_{\text{base}} + (\alpha/r) B A$를 `fp32`로 대수 병합해 표준 HuggingFace `safetensors`로 저장 → Rust 추론 시 추가 LoRA 커널·연산량 0.
- **안전 게이트:** 사전학습 모델만으로 검증 `nDCG@10 > 0.95`면 LoRA 학습을 자동 생략(`cold_saturated`).
- **학습 손실 (`engine.py:fit_text_e2e`, `v4.2.1`):**
  $$\mathcal{L} = 0.65\,\mathcal{L}_{\text{root}} + 0.50\,\mathcal{L}_{\text{leaf}} + \mathcal{L}_{\text{NCE}} + \lambda_{\text{anc}}\mathcal{L}_{\text{anchor}} + \mathcal{L}_{\text{gate\_reg}}$$
  - $\mathcal{L}_{\text{NCE}}$: Decoupled InfoNCE + LogSumExp InfoNCE 0.5:0.5 결합.
  - **`v4.2.1` 절제 검증 수정 (`own_leaf_neg_scoring=False` 기본값 복원):** negative를 자기 리프 센트로이드 정제 쿼리로 채점하는 `own_leaf_neg_scoring=True`는 5-seed `HERB 3A` 미학습 제품에서 `refine_leaf_queries`가 낯선 센트로이드와 반대로 정렬하도록 학습시켜 성능을 유의미하게 깎는 것(`Pure-Dense 0.2247 → 0.1971, p=0.0010`; `Dual-LID 0.2575 → 0.2185`)이 확인되어 기본값을 `False`로 확정.

---

## 3. 문서 DB를 정말 못 건드리는가? — 동결 vs 수정 vs 직교 시너지

### 3.1 결론: "못 건드리는 것"이 아니라 "안 건드려도 되는 설계"
HT-MEM은 문서 벡터를 기술적으로 수정할 수 없어서 동결한 것이 아니라, **실제 운영 환경의 재임베딩 비용과 인덱스 호환성 붕괴를 피하기 위해 동결을 기본 전제로 채택**한 것이다. 문서 DB를 건드릴 수 있는 상황이라면 총 4가지 선택지가 존재한다.

| 전략 | 대표 방식 | DB 수정 / 재임베딩 | 장점 | 단점 / 리스크 |
|---|---|---|---|---|
| **① DB 완전 동결 + 쿼리 트리 조건화** | **HT-MEM v4.2.1** | **없음 (0초)** | 재인덱싱 0, 0% 망각, 단일 벡터 Rank 한계 돌파, 2~5% 탐색 | 문서 자체 인코딩 노이즈가 극심한 소형 코퍼스에선 Pure-Dense 단독으로 문서 수정에 열세 |
| **② 대칭 파인튜닝 + 전체 재임베딩** | **Sym-LoRA** (Bi-Encoder LoRA) | **100% 전체 재임베딩** | 노이즈 많은 소형 문서 표현 자체를 교정 (`HippoCamp` 우위) | 공간 47~66° 회전(기존 DB 호환 파괴), 10만 문서당 `EG2` ~63분 재임베딩, **단일 벡터 Rank ≤ d+1 한계 잔존** |
| **③ 하위 호환 점진 갱신** | **$\text{L}^2\text{R}$** (CIKM'23) 등 | **신규 문서만 재임베딩** | 기존 문서 임베딩과 정렬 손실로 호환성 일부 유지 | 호환 제약으로 적응 폭 축소, 여전히 평면 단일 벡터(Rank ≤ d+1) |
| **④ DB 수정 + HT-MEM 적층 (직교 시너지)** | **Sym-LoRA Docs + HT-MEM v4.2.1** | **주기적 배치 재임베딩 1회** | **문서 노이즈 제거 + Rank 한계 돌파 동시 달성 (최고 성능)** | 오프라인 배치 재임베딩 창구 필요 |

### 3.2 `Track 12` & `Track 17 Suite C` 통일 실측 근거 (`bge-small`, 3-seed)

1. **12층 전체 대칭 재임베딩(`Sym-LoRA-All12`, `664K` params) vs 통일 `HT-MEM v4.2.1` (`L=32`, `0.85` clamp, `0s` 재임베딩):**

| 코퍼스 (`Docs`) | `Sym-Top3` (재임베딩) | `Sym-All12` (재임베딩) | `Sym-All12` 재임베딩 생략 시 | **실제 `v4.2.1` Pure-Dense (3-seed)** | **실제 `v4.2.1` Dual-LID (3-seed)** | Active % |
|---|---:|---:|---:|---:|---:|---:|
| **MultiHop-RAG (`609`)** | 0.8395 (`2.3s`) | 0.8436 (`3.0s`) | 0.6995 (`-14.4%p`) | **`0.8515 ± 0.0102`** | **`0.8707 ± 0.0044`** | 29.8% |
| **HippoCamp (`1,532`)** | 0.6321 (`5.9s`) | **0.6584** (`7.5s`) | 0.5814 (`-7.7%p`) | `0.6212 ± 0.0154` *(정직한 열세)* | **`0.6814 ± 0.0201`** | 20.0% |
| **HERB 3A (`38.5k`, 0% ovl)** | 0.2298 (`19.3s`) | **0.2537** (`27.7s`) | 0.1472 (`-10.7%p`) | `0.2236 ± 0.0076` *(정직한 열세)* | **`0.2639 ± 0.0063`** | 2.30% |
| **HERB 3B (`38.5k`, 30 prod)** | 0.2658 (`21.4s`) | 0.3032 (`23.7s`) | 0.1807 (`-12.3%p`) | **`0.3436 ± 0.0066`** | **`0.3454 ± 0.0029`** | 2.30% |

- **정직한 판정:** 통일된 `v4.2.1` Pure-Dense 단독은 `Sym-All12` 대비 **2승 2패**(`MultiHop`, `HERB 3B` 승 / `HippoCamp`, `HERB 3A` 패)이지만, **Dual-LID (`0s` 재임베딩)**는 **4/4 코퍼스 전부 `Sym-All12`를 초과**한다.
- **DB 수정 시 호환성 붕괴:** `Sym-LoRA`는 문서 벡터 공간을 평균 **47°~66° 회전**(`cos = 0.40~0.68`)시키므로 재임베딩을 생략하면 이득의 **60~94%가 증발**하며, `EmbeddingGemma-2` 실측 속도(`26.4 docs/s`) 기준 10만 문서 재임베딩에 매 주기 **~63분**이 소요된다.

2. **핵심 발견 — DB를 건드릴 수 있다면 경쟁이 아니라 덧셈(+) 시너지 (`MultiHop-RAG`, `bge-small`, `Track 17 Suite C`):**

| 구성 | `nDCG@10` | `AllGold@10` | Active % | 비고 |
|---|---:|---:|---:|---|
| Frozen Full-Scan (`B0`) | 0.6292 | 46.04% | 100.0% | 기준선 |
| `Sym-LoRA-Top3` Full-Scan (100% 재임베딩) | 0.8395 | 81.51% | 100.0% | DB 수정 단독 |
| `Frozen Docs + HT-MEM v4.2.1 Pure-Dense` | `0.8515 ± 0.0102` | — | 29.8% | DB 동결 + HT-MEM 단독 |
| **`Sym-LoRA-Top3 Docs + HT-MEM v4.2.1 Pure-Dense` (3-seed)** | **`0.8801 ± 0.0051`** (`s42: 0.8830`) | **`86.29%`** (`s42: 87.55%`) | **27.4%** | **`+4.06%p` vs Sym-Top3 단독** |

- **해석:** 문서 파인튜닝은 **문서 표현의 노이즈 교정**을 해결하고, HT-MEM은 **단일 벡터 Rank 천장($\le d+1$)과 서브선형 프루닝**을 해결하는 **직교(orthogonal) 메커니즘**이다. 따라서 DB를 못 건드리는 실시간/멀티테넌트 환경에서는 동결 상태로 쓰고, 주기적 배치 재인덱싱이 허용되면 `Sym-LoRA` 위에 HT-MEM을 적층해 최고 성능을 얻을 수 있다.

---

## 4. Related Work (선행연구 계보 · 구조 차이 · 노블티 경계)

### 4.1 6개 선행연구 계보

#### (1) 단일 벡터 병목 이론 & 멀티벡터 / 공간분할 검색
- **Sign-Rank 이론:** Forster (JCSS 2002)와 Alon, Moran, & Yehudayoff (JMLR 2016)의 sign-rank 하한을 밀집 검색에 직접 연결한 **LIMIT** (Weller et al., ICLR 2026)는 단일 벡터 Bi-Encoder가 $\text{rank}(S) \le d+1$ 천장에 갇혀 조합적 Top-$k$ 검색에 구조적으로 실패함을 증명했다.
- **문서 측 멀티벡터 확장:** **ME-BERT** (Luan et al., TACL 2021), **ColBERT / ColBERTv2 / PLAID** (Khattab & Zaharia, SIGIR 2020; Santhanam et al., NAACL/CIKM 2022), **CITADEL** (Li et al., ICML 2023), **WARP** (Scheerer et al., SIGIR 2025)는 문서 토큰별 다중 벡터와 Late Interaction(MaxSim)으로 랭크 한계를 돌파하지만, $O(N L_d d)$ 저장 공간(10~50× RAM)과 도메인 적응 시 전체 재인덱싱 비용을 치른다.
- **공간분할 압축 (MUVERA와의 쌍대성):** **MUVERA** (Jayaram et al., NeurIPS 2024)는 공간 분할을 통해 멀티벡터 문서를 하나의 고차원 고정 벡터(FDE)로 압축해 단일 벡터 MIPS로 환원한다. **HT-MEM은 MUVERA의 정확한 쌍대(Dual)**로, 문서는 $d$차원 단일 벡터로 동결한 채 공간 분할을 이용해 **쿼리 쪽만 활성 파티션별로 확장**한다.

#### (2) 멀티-뷰 쿼리 어텐션
- **Poly-Encoders** (Humeau et al., ICLR 2020)는 $m$개의 전역 학습 코드가 입력 토큰에 Cross-Attention을 수행해 $m$개 뷰를 생성한 뒤 단일 벡터 후보와 매칭한다. HT-MEM과 구조적으로 가장 가깝지만, Poly-Encoder는 코퍼스 기하와 무관한 고정 코드를 쓰며 **모든 $N$개 문서에 $O(mN)$ 전수 스캔**을 수행한다(또는 2단계 `Query-LoRA Top-K → Poly-32` 리랭킹이 필요). HT-MEM은 고정 코드를 동결된 트리 프로토타입으로 대체해 단일 패스 $O(\log N)$ 서브선형 탐색과 영역별 2단 정제를 결합한다.

#### (3) 학습형 트리 인덱스 & 극단 다중분류(XMC)
- **신경망 트리 인덱스:** **TDM** (Zhu et al., KDD 2018), **JTM** (Zhu et al., NeurIPS 2019), **ELIAS** (Gupta et al., NeurIPS 2022), **EHI** (Kumar et al., TMLR 2024), **ReTreever** (Gupta et al., ICML 2026)는 트리 라우팅과 인코더를 공동 학습한다. 특히 **ReTreever**는 내부 노드에서 토큰 Cross-Attention 분기 함수를 사용한다는 점에서 가장 근접한 경쟁작이지만, ① 내부 노드마다 ID에 결합된 파라미터($O(2^D d)$)를 학습해 대칭 가중치(`q_split_w == d_split_w`)로 공정 보강하더라도 미학습 제품(`HERB 3A`)에서 급락(`0.0758`; `+TieBreak 0.1448 ± 0.0661`), ② 최종 점수가 리프 확률 내적($p_q^\top p_d$)이라 리프 내부 개별 문서 해상도가 0이다.
- **XMC 계층 트리:** **Parabel** (Prabhu et al., WWW 2018), **AttentionXML** (You et al., NeurIPS 2019), **Bonsai** (Khandagale et al., MLJ 2020), **XR-Transformer** (Zhang et al., NeurIPS 2021), **CascadeXML** (Kharbanda et al., NeurIPS 2022), **PECOS** (Yu et al., KDD 2022)는 구형 k-means 얕은 트리, 토큰 어텐션, 계층별 coarse-to-fine 표현 및 shortlist 하드 네거티브를 확립했다. 그러나 모든 XMC 계열은 라벨(문서) ID별 1-vs-All 분류기 가중치($O(Nd)$)를 학습하므로, 학습에 없던 신규 문서·신규 도메인에 제로샷으로 작동하지 못한다.

#### (4) 동결 인덱스 쿼리 적응 & 연속 검색(Continual Retrieval)
- **쿼리 측 경량 어댑터:** **ADORE** (Zhan et al., SIGIR 2021), **Search-Adaptor** (Yoon et al., ACL 2024), **SB-MoE** (Sokli et al., 2024/2025), **MODE** (Anand, 2025)는 문서 임베딩을 동결한 채 쿼리 측만 적응시킨다. `Track 17` 공정 보강(코퍼스 복원 손실 `L_rec` + 바운드 `α ≤ 0.5`)을 적용한 `Fair Search-Adaptor`는 미학습 붕괴를 상당히 완화(`HERB 3A 0.1975`)하지만 여전히 평면 전수 스캔과 단일 벡터 한계($\text{rank} \le d+1$)에 머문다.
- **연속·생성형 검색:** **DSI** (Tay et al., NeurIPS 2022), **IncDSI** (Kishore et al., ICML 2023), **DSI++** (Mehta et al., EMNLP 2023), **CLEVER** (Chen et al., CIKM 2023)는 DocID를 모델 가중치에 암기하므로 신규 문서 유입 시 망각 방지용 리허설·제약 최적화가 필요하다. **$\text{L}^2\text{R}$** (Cai et al., CIKM 2023)은 하위 호환 정렬 손실로 점진 업데이트를 다루며, **CREAM** (Son et al., KDD 2026)은 스트리밍 적응형 소프트 메모리를 제안한다. HT-MEM은 리허설이나 제약 최적화 없이 Content-Addressed 라우팅 + Disjoint Branch 증설만으로 구조적 0% 망각(`0.000000 drift`)을 보장한다.

#### (5) 시스템 ANN, 균형 파티셔닝 & 학습형 Sparse 인덱싱
- **ANN & 균형 트리:** **FAISS** (Douze et al., 2024), **HNSW** (Malkov & Yashunin, TPAMI 2020), **SPANN** (Chen et al., NeurIPS 2021), **SPFresh** (Xu et al., SOSP 2023), Meta FAIR **e-means** (Bessa et al., 2026)는 균형 클러스터링, 경계 복제, 온라인 분할의 시스템적 토대다. 단, 이들은 동결된 거리 함수를 보존하는 가속기(정확도 상한 = 원본 풀스캔)이다.
- **학습형 Sparse & Block-Max:** **SPLADE / SPLADE-v3** (Formal et al., SIGIR 2021; Lassance et al., 2024), **Seismic** (Bruch et al., SIGIR 2024 Best Paper), **BMP** (Mallia et al., SIGIR 2024)는 기하 군집 기반 블록 최대값(Block-Max) 요약으로 Sparse 검색을 가속한다. HT-MEM의 선택적 Dual 확장은 이 위에 **리프 내부 공통어를 제거하는 Zero-Param SPLADE Scalpel**과 실시간 마진 기반 $O(1)$ Modality Gate를 결합한다.

#### (6) LLM 기반 계층·그래프 RAG
- **RAPTOR** (Sarthi et al., ICLR 2024), **GraphRAG** (Edge et al., 2024), **HippoRAG / HippoRAG 2** (Gutiérrez et al., NeurIPS 2024 / ICML 2025), **LATTICE** (Gupta et al., 2025)는 LLM 요약 트리나 지식 그래프(KG+PPR)로 멀티홉·연속 메모리를 구현하지만 인덱싱과 질의에 고비용 LLM 호출이 필요하다. HT-MEM은 LLM 호출 0회로 수 초 내 트리를 구축하고 밀리초(ms) 단위로 인덱스를 서빙한다.

---

### 4.2 핵심 경쟁 모델 4종 텐서·수식 수준 구조 비교

| 비교 축 | **Poly-Encoder** (ICLR'20) | **ReTreever-CA** (ICML'26) | **ColBERT / MUVERA** | **HT-MEM v4.2.1 (`TextE2E-O1`)** |
|---|---|---|---|---|
| **Cross-Attn Query** | 학습 고정 코드 $C_{\text{learn}} \in \mathbb{R}^{m \times d}$ | 노드 ID별 학습 벡터 $e_t \in \mathbb{R}^{(2^D-1)\times d}$ | 없음 (토큰 $H_q$ 그대로 / FDE 투영) | **동결 트리 프로토타입 $c_v \in \mathbb{S}^{d-1}$** (데이터 자체) |
| **Attention 출력** | 전역 쿼리 뷰 $m$개 ($u_1 \dots u_m$) | 분기점 좌/우 이동 확률(스칼라 $z_t$) | 토큰 집합 / 고차원 단일 FDE | **영역별 맞춤 쿼리 벡터 $q_b, q_{b,\ell} \in \mathbb{S}^{d-1}$** |
| **문서 인덱스** | 평면 1벡터 × $N$ (동결) | 이진 트리 리프 확률 $p_d \in \mathbb{R}^{2^D}$ | 토큰별 저장(RAM 10~50×) / 고차원 FDE | **1벡터 × $N$ 완전 동결** + 균형 트리($L=32$) |
| **파라미터 vs $N, B$** | $O(md)$ | $O(2^D d)$ (노드 ID 결합) | 백본 가중치 (적응 시 문서 재인덱싱) | **$O(1)$ 고정** (ID 파라미터 0개, `bge` 388.7K) |
| **최종 채점 & 탐색** | 100% 전수 스캔, $O(mN)$ | 리프 확률 내적 $p_q^\top p_d$ (리프 내 구분 불가) | 토큰 MaxSim / FDE 내적 | **상위 2~5% 서랍만 선택** → 2단 $q_{b,\ell}$로 원본 $K_\ell$ 직접 내적 |
| **구조적 귀결** | 소규모·연속 정확도 강세, $N$ 증가 시 $O(mN)$ 지연 | 미학습 도메인 붕괴 + 리프 해상도 상실 | 표현력 최상급, RAM·재인덱싱 고비용 | **Rank $\le \min(B(d+1),m,N)$ 돌파 + 0% 망각 + `4.3×` 빠른 인덱스** |

**텐서·수식 수준 배선 대비:**
- **Poly-Encoder (`PolyEncoderHead`):**
  $$A = \text{softmax}\!\left(\frac{C_{\text{learn}} (W_K H_q)^\top}{\sqrt{d}}\right), \qquad u_k = \text{norm}\bigl(q_{\text{cls}} + 0.5\, W_V (A H_q)_k\bigr)$$
  - 모든 문서 $v_j$가 $m$개 뷰 전체와 내적한 뒤 $\sum_{k=1}^m \text{softmax}_k(v_j \cdot u_k)(v_j \cdot u_k)$로 합산 → $O(mN)$ 전수 스캔 강제 (`HERB 3A` 인덱스 `12.31ms` vs `HT-MEM Pure-Dense 2.88ms`).
- **ReTreever-CA (`ReTreeverCrossAttnTree`):**
  $$z_t = \langle w_t,\; \text{Attn}(e_t, H_q) \rangle + b_t \in \mathbb{R}, \qquad p_q(\text{leaf}) = \prod_{t \in \text{path}} \sigma(\pm z_t)$$
  - 최종 점수가 리프 확률 내적 $p_q^\top p_d$라 리프 내부 문서 해상도가 0이며, 학습에 없던 브랜치의 $e_t, w_t$는 분모에서만 음수 기울기를 맞아 미학습 제품에서 붕괴.
- **HT-MEM (`PrototypeTokenCrossAttention`, `v4.2.1` 엄격 클램프 포함):**
  $$\tilde{a}_{v,t}^{(h)} = \frac{\langle W_Q^{(h)}\text{LN}(c_v), W_K^{(h)}\text{LN}(h_t)\rangle}{\sqrt{d_h}} + \beta \langle h_{\text{space}, t}, c_v\rangle + s_{\text{sal}, t}$$
  $$\Delta_v = \text{clamp}_{0.85}\!\Bigl(\gamma_{\text{geo}}\,\text{norm}(\bar{A}_v H_{\text{space}}) + \gamma_{\text{proj}}\,\text{clamp}_\rho(W_O A_v V_q)\Bigr), \qquad q_v = \text{norm}(q_{\text{parent}} + \Delta_v)$$
  - 동일한 $f_\theta$를 **1단계(Root → Branch: $q_0 \xrightarrow{c_b} q_b$)**와 **2단계(Branch → Leaf: $q_b \xrightarrow{c_{b,\ell}} q_{b,\ell}$)**에 재귀 호출 → 최종 점수 행렬이 블록 구조 $S = [U^{(1)}V_1^\top \mid \dots \mid U^{(B)}V_B^\top]$가 됨.
- **Seismic / BMP vs HT-MEM Dual:** `Seismic/BMP`는 SPLADE 포스팅을 블록 최대값으로 가속하는 정확도 보존형 인덱스(상한 = 평면 SPLADE). HT-MEM Dual은 Dense 트리($\beta=0$) 내부 32-문서 리프에서 공통 보일러플레이트를 깎아내는 0-파라미터 `Leaf Scalpel`($\tilde{x}_{i,t}=\max(0, x_{i,t}-\gamma\bar{x}_{\ell,t})$)과 실시간 브랜치 마진 기반 $O(1)$ `ConfidenceAdaptiveModalityGate`를 결합해 풀스캔 Hybrid 정확도 자체를 초과(`HERB 3A`, `LegalBench`).

---

### 4.3 진짜 노블티 vs 비-노블티 vs 정직한 한계 경계 (`Track 17 Fair Audit` 반영)

1. **진짜 노블티 (Core Thesis):**
   - 트리 파티션을 단순 근사 가속(ANN)이 아니라, **동결된 단일 벡터 문서 위에서 점수 행렬의 Rank를 확장하는 ID-없는 쿼리 조건화 연산자**로 전환한 것.
   - 하나의 구조(`Content-Addressed O(1) Cross-Attention`)에서 두 이론적 보장을 동시에 도출:
     - **Theorem 3.1 (Block-Rank 분리):** 동결 $V$ 위에서 $\text{rank}(S^{\text{tree}}) \le \min(B(d+1), m, N)$ 달성. (`LIMIT-full d=128` strictly unmasked `100% leaves` 감사에서 3/3 시드 `HardRank = 150.0 > 128`, `EffRank = 60.9 ± 3.7`, `R@10 = 0.1111`, `p = 0.0040–0.0162` vs 모든 베이스라인.)
     - **Theorem 3.4 (0% 망각 & $W_1$ 경계):** Disjoint 신규 브랜치 삽입 시 기존 쿼리 점수 비트 단위 불변(`0.000000 drift`), 신규 도메인 리스크 상한이 $N, B$와 무관.
2. **노블티로 주장하면 안 되는 재사용 부품:**
   - 균형 구형 k-means / 경계 복제 / 온라인 분할 (`Parabel`, `SPANN`, `SPFresh`, `e-means`)
   - Decoupled Per-Positive InfoNCE (`SupCon 2020`, `DCL 2022`)
   - SPLADE 블록 요약 벡터 (`Seismic 2024`, `BMP 2024`)
   - Top-$K$ LoRA + Prefix Caching (표준 PEFT)
   - ~~Hopfield-Delta Fast-Weight Memory~~ (실제 의미 검색에서 비활성화 및 RAM 2배 낭비로 완전 삭제)
3. **정직한 승패 경계 및 작동 한계 (`Track 17 Fair Audit` 기준):**
   - **확실히 이기는 영역:**
     - **군집성이 뚜렷하고 규모가 큰 코퍼스 (`HERB 3A 38.5k`, `LegalBench-RAG 18.3k`):** `HERB 3A`에서 `Dual Res0.25/LID`(`0.2599 / 0.2575`, `2.30%` act, `4.11–4.15ms`)가 `Poly-32`, `Two-Stage QL→Poly-32`, `Fair Search-Adaptor`, `Sup-Hybrid 389K` 전부 5/5 시드 유의미 승리(`p ≤ 0.0132`). `LegalBench-RAG`에서 `Pure-Dense 0.7000`이 `Query-LoRA/Sup-Hybrid(0.6463)`를 `+5.37%p (p=0.0001)` 압도.
     - **차원 병목 구간 (`LIMIT-full d=128`):** Unmasked `HardRank = 150 > 128` 돌파 및 `R@10` 유의미 우위(`p ≤ 0.0162`).
   - **정직하게 열세이거나 비등한 영역 (과장 금지):**
     - **초소형 코퍼스 (`MultiHop-RAG 609d`, `NFCorpus 3.6k`):** `MultiHop`에서는 `Poly-32(0.8791, 0.55ms)`·`Fair Search-Adaptor(0.8778, 0.18ms)`가 `Pure-Dense(0.8504, 2.26ms)`보다 빠르고 정확하며 `Dual-LID(0.8698)`와 비등. `NFCorpus`는 `Sup-Hybrid(0.3820)` 우위.
     - **Pure-Dense 연속 스트림 정확도 (`HERB T1→T3`):** `Poly-32(0.3196, 12.25ms)` 및 `Two-Stage QL→Poly-32(0.3045, 7.36ms)`가 정확도에서 `HT-MEM(0.2688, 2.75ms)`에 우위; 대신 HT-MEM은 **`2.7×–4.5×` 낮은 인덱스 지연시간**이 강점.
     - **군집성 낮은 오픈도메인 Q&A / 비병목 무작위 백 (`FiQA 57.6k`, `LIMIT-full d=384`):** 고정 CSR 기준 `FiQA`는 `Sup-Hybrid(0.4159, 11.67ms)`가 `HT-MEM Dual(0.3722, 5.41ms)` 대비 정확도 우위(`2.16×` 느림). `LIMIT-full d=384`(`n_test=150 < d`)에서는 `QLoRA 389K(0.1252)`·`Poly-32(0.1212)`가 `HT-MEM(0.0987–0.1016)`에 우위.
     - **CPU 4스레드 E2E 지연시간:** `CSR @ CSR` 버그 수정 후 Dual의 진짜 인덱스 가속은 `1.56×`(`HERB 3A`, `4.15 vs 6.49ms`)~`2.17×`(`FiQA`, `5.47 vs 11.88ms`)이며, CPU에서는 `KURE-Sparse-nano` 쿼리 인코딩 자체가 `135–801 ms/q`를 차지하므로 CPU-only E2E에서는 **Pure-Dense `HT-MEM v4.2.1`**(`17.4ms` on `HERB 3A`)이 진정으로 빠름.
     - **데이터셋 함정 발견 (`CoIR/CoSQA`):** 원본 `CoSQA(20.6k)`의 `84.8%`가 완전 중복 임베딩 클러스터라 tie-breaking 순서만으로 `nDCG@10`이 `+31.7~34.3%p` 요동침 → 중복 제거 `CoSQA-Unique(6,665)`에서는 `Pure-Dense 0.8001`이 `Frozen Dense(0.7841)`를 이기고 `Query-LoRA(0.8122, p=0.224)`와 비등.

---

### 4.4 공정 비교 프로토콜 및 현황

- **필수 평가 4축:** ① 본 도메인 vs 미학습·연속 스트림($T_1 \to T_2 \to T_3$) 망각, ② `LIMIT` 차원별 **Strictly Unmasked** `HardRank / EffRank` + 빔 스윕, ③ `nDCG@10` – RAM – 인덱스 지연(`idx_1q`) & 전체 E2E 지연(`e2e_1q`) – 재임베딩 시간 4차원 파레토, ④ Pure-Dense vs Dual-Modal(SPLADE) 완전 분리 + `LEAKAGE=0` + 5-seed paired bootstrap + 파라미터 매칭(`389K`).
- **완료된 공정 비교 (`Track 12, 14, 15, 16, 17`):** `Frozen Dense/KURE/Hybrid (fixed CSR)`, `Query-LoRA (111K & param-matched 389K)`, `Supervised Hybrid (QLoRA+KURE)`, `Sym-LoRA (Top-3/All12)`, `Poly-Encoder (m=32)`, `Two-Stage QLoRA -> Poly-32`, `Fair Corpus-Reg Search-Adaptor`, `Fair Symmetric ReTreever-CA (D=7 + TieBreak)`, `FAISS (Flat/IVFFlat/IVFPQ/HNSW)`.
- **추가 보강 후보 (미실행 레퍼런스):** `ColBERTv2 / PLAID / WARP` 및 `MUVERA` (RAM·재인덱싱 파레토), `EHI / XR-Transformer / CascadeXML` (신규 도메인 업데이트 비용 비교), `Seismic / BMP` (Dual-Modal 속도선), `Full BEIR (13+) / LoTTE / BRIGHT`.
