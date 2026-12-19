# HT-MEM 최종 연구 결론 및 논문 재정의 (Track 1–32 통합)

**기준일:** 2026-12-19  
**대상 범위:** Track 1 – Track 30 확정 결과 + 문헌조사(`Cluster GOOBS`) + Track 31–32 진행 중  
**목표 학회:** SIGIR / EMNLP / CIKM (실증 진단 + 동결 인덱스 저비용 도메인 적응)

---

## 1. 최종 논문 정체성 (완전 재정의)

> **Learning from Frozen Document Manifolds: Why Query-Space Hard Negatives Fail under Domain Shift and How Index-Cluster Negatives Recover Zero-Reembedding Adaptation**

### 핵심 Problem Statement
현업 검색(사내 RAG, 법률·금융 아카이브)은 **문서 코퍼스는 거대($N \sim 10^4\text{--}10^7$)한데 파인튜닝할 쿼리는 적다($\sim 10^2\text{--}10^3$)**는 비대칭 환경에 놓여 있다.
- 문서까지 같이 파인튜닝(`Sym-LoRA`)하면 매번 100% 문서 재임베딩 + 인덱스 재구축 비용이 폭발하고, 소량 쿼리에서 문서 공간이 크게 틀어져(`47°–66°`) 미본 도메인 과적합이 발생한다.
- 문서를 동결하고 쿼리만 적응(`Query-LoRA`, `ADORE`)하면 재임베딩은 `0초`지만, 기존 표준 방식인 Query-Space Hard Negative Mining을 쓰면 성능 향상이 너무 낮거나 오히려 **무작위 오답보다도 못하게 붕괴**한다.

---

## 2. 확정된 4가지 핵심 주장 & Technical Novelties

1. **Technical Novelty #1 — Query-Document Misalignment Collapse (실패 원인 규명):**
   - 도메인 시프트 하에서 동결된 초기 쿼리 벡터 $q_0$가 정답 문서 $d^+$와 각도 오정렬되어 있기 때문에, **숨은 정답(False Negative)을 마진 필터로 줄여도(`NV-Retriever`: `28.91% → 22.68%`)** 모든 Query-Space Hard Negative(`0.3972–0.4104`)가 **무작위 오답(`0.4343`)보다도 못하게 무너진다.**
   - *진행 중 검증:* Track 32 오라클 그래디언트 정렬도 + 오정렬 크로스오버 실험 (`[PENDING: Track 32]`).
2. **Technical Novelty #2 — Document-Manifold Voronoi Regularization (기하학적 원리):**
   - 질문 공간 대신 **동결 문서 공간**에서 오답을 뽑으면 오정렬에 100% 면역이다.
   - 단순 최근접 문서(`doc_knn_exact`)는 쌍둥이 중복(`cos ≥ 0.90`이 `97.6%`)에 빠져 `0.4726`에 머무르지만, **거친 구면 K-means 보로노이 분할(`K ≈ N/32`)**은 중복을 `33–45%`로 억제하면서 난이도와 다양성의 황금 지대를 형성해 `doc_knn_exact`를 `+3.60%p`, `NV-Retriever`를 `+9.71–9.82%p` 압도한다.
   - *진행 중 검증:* Track 32 클러스터 크기 `L = 4..1024` 스윕 + 밀도 적응형 대역폭 검증 (`[PENDING: Track 32]`).
3. **Zero-Cost Index-Leaf Reuse & Architecture Independence:**
   - Track 27/29/30 통제 분해 결과, 트리 추론 가지치기(`−3.39%p`)나 균형 트리 구조(`0.5065` vs 평면 K-means `0.5086`)는 정확도의 핵심 원인이 아니었다.
   - 대신 **이미 검색용으로 구축된 동결 IVF-Flat 또는 균형 트리(`e-means`) 인덱스의 클러스터/리프를 추가 마이닝 비용 0원, 재임베딩 0초로 학습 오답에 재사용**한다.
   - 이 오답만으로 **깡통 `Query-LoRA` (332K, 트리·헤드 없음)**도 `0.3972 → 0.4943 (+9.71%p)`로 폭등하며, 경량 어텐션 헤드(`PolyTree-32`, 321K)는 시드 분산을 `7.7×` 줄이고 `0.5086`에 도달해 12층 `Sym-LoRA`를 4개 중 3개 스위트에서 이긴다.
4. **Honest Positioning vs. Prior Art & Multi-Corpus Operating Map:**
   - **Cluster GOOBS (Meta, Jul 2026)**는 추천시스템(RecSys) 인기 편향 해결을 위해 아이템 K-means 오답을 제안했다. 따라서 *"K-means 오답 마이닝 최초 발명"*이나 *"RecSys 논문의 IR 최초 적용"*을 주장하지 않고, **IR 동결 도메인 시프트에서의 Query-Space 오정렬 붕괴 진단 + Doc k-NN 중복 함정 해소 + 기존 인덱스 공짜 재사용**으로 명확히 차별화한다.
   - **2×2 운영 지도:** `적은 쿼리 × 큰 코퍼스`가 핵심 승부처이며, 소형 코퍼스(`HippoCamp`)·대량 쿼리(`HotpotQA 200k`)·타 도메인 제로샷 전이(`SciFact → 타 BEIR`)의 한계를 투명하게 공개한다.
   - *진행 중 검증:* Track 31 최소 11종 IR 데이터셋 교차 검증 (`[PENDING: Track 31]`).

---

## 3. Track 27–30 확정 수치 요약 (HERB 3A, 5-시드 전수 Dense 검색)

| 모델 + 오답 방식 | 파라미터 | nDCG@10 | 시드 편차 | Recall@10 | `cos ≥ 0.90` |
|---|---:|---:|---:|---:|---:|
| `PolyTree-32` + `query_hard` | 321K | 0.39446 | 0.00837 | 0.10161 | 15.2% |
| `Plain Query-LoRA` + `nv_margin` *(현존 표준)* | 332K | 0.39722 | 0.01209 | 0.09489 | 13.4% |
| `PolyTree-32` + `nv_margin` | 321K | 0.41041 | 0.00511 | 0.10592 | 13.4% |
| `PolyTree-32` + `query_band (50..200)` | 321K | 0.41044 | 0.00871 | 0.10528 | 13.0% |
| `PolyTree-32` + `random` | 321K | 0.43428 | 0.00507 | 0.11203 | 2.1% |
| `Plain Query-LoRA (Top-3)` + `plain_kmeans` | 111K | 0.46403 | 0.00649 | 0.11156 | 45.1% |
| `PolyTree-32` + `doc_knn_exact` | 321K | 0.47257 | 0.00787 | 0.11949 | 97.6% |
| `PolyTree-32` + `doc_knn_32` | 321K | 0.49584 | 0.00783 | 0.12832 | 58.4% |
| **`Plain Query-LoRA (Top-9)` + `plain_kmeans`** | **332K** | **0.49432** | 0.01506 | 0.11744 | 45.1% |
| `PolyTree-32` + `htmem_intraneg8` *(균형 트리)* | 321K | 0.50646 | 0.00822 | 0.13039 | 32.8% |
| **`PolyTree-32` + `plain_kmeans`** | **321K** | **0.50861** | **0.00195** | **0.13133** | **45.1%** |

---

## 4. 폐기된 주장 (논문에서 완전 삭제 완료)

- ~~"HT-MEM 균형 트리가 자연어에서 단일 벡터 Sign-Rank 한계를 돌파한다"~~ → 삭제.
- ~~"구면-캡 정확 트리 스크리닝이 고차원(768/1024)에서 전수 검색보다 빠르다"~~ → 삭제.
- ~~"균형 트리(`IntraNeg8`)의 균형 제약이 평면 K-means보다 우월한 오답을 만든다"~~ → Track 29에서 기각(`0.5065` vs `0.5086`).
- ~~"추천시스템의 클러스터 오답 기법을 IR에 최초 적용했다"~~ → 리뷰어 리젝트 사유이므로 절대 사용 금지.

---

## 5. 다음 단계 (Track 31 & Track 32 완료 시 즉시 반영)

1. **Track 31 (`docs/results/track31_10dataset/`):** 11종 IR 데이터셋 결과가 나오는 대로 `paper/main.tex`의 Table 4 (`\texttt{[PENDING: Track 31]}`) 채우기.
2. **Track 32 (`docs/results/track32_theory_ablation/`):** 오라클 그래디언트 정렬도·오정렬 크로스오버·`L=4..1024` 스윕 결과가 나오는 대로 `paper/main.tex`의 Section 3 & Section 5.5 (`\texttt{[PENDING: Track 32]}`) 채우기.
3. **Go / No-Go 판정:** 11종 데이터셋에서 `doc_kmeans`가 `nv_margin` 대비 다수 코퍼스에서 유의미하게 승리하면 SIGIR/EMNLP 투고 진행; HERB 특수 현상으로 판명되면 즉시 손절.
