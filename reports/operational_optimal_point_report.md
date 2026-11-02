# 본론 — 운영 최적점 탐색

본 장에서는 Domain-Profile RAG의 세 가지 운영 정책(baseline, low_latency, privacy)에 대해 retrieval 파라미터와 가명화 방식을 체계적으로 탐색하고, 각 정책의 **운영 최적점(operating point)** 을 도출한다. 모든 스윕 실험은 동일한 생성 모델(`gpt-4.1-mini`)과 LLM-as-judge(`gpt-4.1`)를 사용하며, 질의셋은 공통 KB 평가(`data/queries/kb_eval.txt`, 10문항)를 기준으로 한다.

## 공통 평가 방법론

각 정책별 그리드 탐색에서 **복합 점수(composite score)** 를 운영 최적점 선택의 1차 기준으로 사용한다.

$$\text{composite} = 0.35 \times \text{quality\_norm} + 0.65 \times \text{latency\_norm}$$

여기서 quality_norm은 judge composite(관련성·충실성·정확성 평균)을 1–5 척도에서 정규화한 값이고, latency_norm은 해당 실험 그리드 내 retrieval+generation 지연의 상대 순위이다. **복합 점수는 동일 실험 그리드 안에서만 비교 가능**하며, baseline·low_latency·privacy 간 절대값을 직접 대조해서는 안 된다.

품질 하한(quality floor)은 faithfulness ≥ 3.5로 설정하여, 지연만 낮고 환각이 심한 설정을 배제한다. baseline·privacy 스윕은 **mean** 집계를 기본으로 보고하고, low_latency는 outlier에 강건한 **p50(median)** 을 기본으로 보고한다. 논문·운영 문서에서는 mean(기대 성능)과 p50(typical case·SLA 설명)을 병기하는 것을 권장한다.

| 정책 | rerank | k 탐색 방식 | 집계 기준 | 원본 리포트 |
|------|--------|-------------|-----------|-------------|
| baseline | MMR (λ=0.7) | (retrieval_k, top_k) 7쌍 | mean (+ p50 보조) | `runs/baseline_k_sweep_report.json` |
| low_latency | none (단일 k 강제) | A: k=1..20 / B: 7쌍 | p50 | `runs/low_latency_k_sweep_report.json` |
| privacy | dedup_doc | (retrieval_k, top_k) 7쌍 | mean | `runs/privacy_k_sweep_report.json` |

---

## 1. Baseline 최적점 탐색

### 1.1 실험 설계

Baseline 정책은 **넓은 recall(retrieval_k) → MMR rerank → 좁은 컨텍스트(top_k)** 구조를 따른다. MMR은 의미적으로 유사한 청크의 중복을 줄여, 제한된 top_k 슬롯에 다양한 근거를 담는 것이 목적이다.

탐색 그리드는 `(6,3), (10,5), (14,7), (20,10), (25,12), (30,15), (40,20)` 총 7쌍이며, wall clock 286.2초 소요되었다.

### 1.2 실험 결과

#### 지연 (mean, ms)

| retrieval_k | top_k | retrieval μ | generation μ | RAG μ | RAG p50 |
|---:|---:|---:|---:|---:|---:|
| 6 | 3 | 18.15 | 3095.70 | 3113.84 | 2525.45 |
| **10** | **5** | **24.39** | **2495.31** | **2519.70** | **2751.09** |
| 14 | 7 | 23.92 | 2979.05 | 3002.97 | 2409.02 |
| 20 | 10 | 31.41 | 3355.07 | 3386.47 | 2691.14 |
| 25 | 12 | 46.43 | 3209.03 | 3255.47 | 3150.06 |
| 30 | 15 | 34.82 | 3135.74 | 3170.56 | 3094.25 |
| 40 | 20 | 41.94 | 3150.42 | 3192.35 | 3252.45 |

retrieval 자체는 수십 ms 수준이며, E2E 지연은 **generation이支配**한다. retrieval_k를 키울수록 retrieval μ는 완만히 증가하나, generation 분산(σ)이 커져 RAG 전체 변동성이 커진다.

#### 품질 및 복합 점수 (mean)

| retrieval_k | top_k | relevance μ | faithfulness μ | correctness μ | judge μ | composite | floor |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6 | 3 | 4.60 | 3.50 | 3.60 | 3.90 | 0.4582 | pass |
| **10** | **5** | **4.60** | **3.80** | **3.90** | **4.10** | **0.9212** | **pass** |
| 14 | 7 | 5.00 | 4.60 | 4.60 | 4.73 | 0.6142 | pass |
| 20 | 10 | 4.90 | 4.90 | 4.80 | 4.87 | 0.3384 | pass |
| 25 | 12 | 4.80 | 4.40 | 4.40 | 4.53 | 0.4074 | pass |
| 30 | 15 | 4.80 | 4.70 | 4.60 | 4.70 | 0.4857 | pass |
| 40 | 20 | 4.90 | 4.50 | 4.60 | 4.67 | 0.4664 | pass |

#### mean vs p50 해석

| pair | composite (mean) | composite† (p50) | 비고 |
|------|-----------------:|-----------------:|------|
| 6:3 | 0.4582 | 0.8082 | mean faith=3.50으로 floor pass, p50 faith=3.0으로 floor fail |
| **10:5** | **0.9212** | 0.6780 | **mean composite 최적** |
| **14:7** | 0.6142 | **1.0000** | **p50 composite 최적**, judge p50=5.00 |
| 20:10 | 0.3384 | 0.7826 | 품질 최고 구간이나 지연 penalty로 composite 하락 |

### 1.3 운영 최적점 도출

**mean 기준 운영 최적점: `(retrieval_k, top_k) = (10, 5)`**

- composite = **0.9212** (그리드 1위, floor pass)
- faithfulness μ = 3.80, judge μ = 4.10
- RAG μ ≈ 2.52s, RAG p50 ≈ 2.75s

이 설정은 recall(10)과 rerank 후 컨텍스트(5)의 균형이 가장 양호하다. (14,7)·(20,10)은 judge 점수가 더 높으나, 컨텍스트가 커지면서 generation 지연이 증가해 **latency_norm penalty** 로 composite가 하락한다. 즉 baseline의 트레이드오프는 “더 많은 근거 → 더 높은 품질, 그러나 더 긴 생성 시간”이며, (10,5)가 이 곡선에서 실용적 최적점이다.

**p50 기준 참고 최적점: `(14, 7)`** — typical case·SLA 설명용. median 지연 2.41s, judge p50 5.00.

현재 `domain_profiles.json`의 baseline 설정(`retrieval_k=10, top_k=5, rerank=mmr`)은 mean composite 최적점과 일치한다.

**시각화:** `reports/figures/baseline_k_sweep_*.png` · `reports/baseline_k_sweep_visualization.md`

---

## 2. Low Latency 최적점 탐색

### 2.1 실험 설계

Low_latency 정책은 **rerank 없음**, **retrieval_k = top_k (단일 k)** 를 강제하여 파이프라인 단계를 최소화한다. 두 가지 실험을 수행했다.

- **실험 A:** k = 1..20 (단일 k 스윕, wall clock 940.6s)
- **실험 B:** baseline과 동일 7쌍 — 단, low_latency 프로필에서는 retrieval_k = top_k로 강제되므로 실질적으로 단일 k와 동일

집계는 generation outlier에 강건한 **p50(median)** 을 기본으로 한다.

### 2.2 실험 A 결과 (단일 k, p50)

| k | RAG p50 (ms) | relevance p50 | faithfulness p50 | correctness p50 | judge p50 | composite† | floor‡ |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **2036** | 5.00 | 4.00 | 4.00 | 4.33 | **0.9416** | pass |
| 2 | 2476 | 5.00 | 3.00 | 3.00 | 3.67 | 0.7551 | **fail** |
| 3 | 2949 | 5.00 | 4.00 | 4.00 | 4.33 | 0.6750 | pass |
| 10 | 2606 | 5.00 | 4.50 | 4.50 | 4.67 | 0.8046 | pass |
| 15 | 2980 | 5.00 | 5.00 | 5.00 | 5.00 | 0.7246 | pass |
| 20 | 4262 | 5.00 | 5.00 | 5.00 | 5.00 | 0.3500 | pass |

관찰 요약:

- retrieval 지연은 k에 관계없이 p50 ≈ 15–17ms로 **안정적**이다. E2E는 전적으로 generation에 좌우된다.
- k=2만 faithfulness p50=3.0으로 floor fail. k≥3이면 대부분 pass.
- k=20에서 generation p50이 4.3s로 급증하여 composite가 0.35까지 하락한다.

### 2.3 실험 B 결과 (curated pairs, p50)

| retrieval_k | top_k | RAG p50 (ms) | faith p50 | judge p50 | composite† | floor‡ |
|---:|---:|---:|---:|---:|---:|---|
| **6** | **3** | **2440** | **3.50** | **4.00** | **0.9125** | pass |
| 10 | 5 | 2701 | 3.50 | 4.17 | 0.7327 | pass |
| 14 | 7 | 2791 | 4.50 | 4.67 | 0.7094 | pass |
| 20 | 10 | 3313 | 4.00 | 4.33 | 0.2916 | pass |
| 30 | 15 | 3015 | 3.00 | 3.33 | 0.4264 | **fail** |

실험 B에서 p50 composite 1위는 **(6,3)** 이다. mean 집계에서는 (14,7)이 앞섰으나, p50에서는 outlier가 완화되면서 (6,3)이 우세해진다.

### 2.4 운영 최적점 도출

low_latency는 **지연 최소화**가 1차 목표이므로, p50 기준으로 최적점을 선택한다.

| 용도 | 설정 | composite† | RAG p50 | faith p50 | 비고 |
|------|------|------------|---------|-----------|------|
| **극한 지연 최소** | **k = 1** | **0.9416** | **2036ms** | 4.00 | 컨텍스트 1청크 — recall 리스크 |
| **실용 균형** | **k = 10** | 0.8046 | 2606ms | 4.50 | 지연·품질 균형형 |
| **pair 스윕 최적** | **(6, 3)** | 0.9125 | 2440ms | 3.50 | floor pass, 2위 수준 지연 |

**권장 운영 전략:**

1. **SLA가 2.1s 이하**이면 k=1을 채택하되, 단일 청크 recall 한계를 운영 리스크로 명시한다.
2. **실무 기본값**으로는 k=10 (RAG p50 ≈ 2.6s, judge p50 4.67)이 지연·품질 균형이 가장 양호하다.
3. rerank 없는 pair 비교가 필요하면 **(6,3)** 이 p50 composite 최적이다.

현재 `domain_profiles.json`의 low_latency는 `retrieval_k=3`으로 설정되어 있다. 스윕 결과 k=1 또는 k=10이 더 유리하므로, 운영 목표(극한 지연 vs 균형)에 따라 **3 → 1 또는 10으로 조정**을 검토할 수 있다.

**시각화:** `reports/figures/low_latency_exp_a_*.png`, `low_latency_exp_b_*.png` · `reports/low_latency_k_sweep_visualization.md`

---

## 3. Privacy 최적점 탐색

### 3.1 실험 설계

Privacy 정책은 baseline과 유사하게 split-k를 사용하되, rerank는 **dedup_doc**(동일 문서 중복 제거)을 적용한다. 가명화(tokenize → LLM → detokenize) 오버헤드가 추가되므로, retrieval 파라미터와 가명화 모드(redaction / vault / FPE)를 **두 축**으로 탐색한다.

#### (A) retrieval k 스윕

- 그리드: baseline과 동일 7쌍
- 질의셋: `kb_eval.txt` (10문항)
- rerank: dedup_doc
- wall clock: 305.2s

#### (B) 가명화 3-way 평가

- 질의: general 10 + privacy(PII-heavy) 4
- trials: 3
- 리포트: `runs/pseudonym_eval_report_cloud_v2.json`

### 3.2 retrieval k 스윕 결과 (mean)

#### 지연 (ms)

| retrieval_k | top_k | RAG μ | RAG p50 |
|---:|---:|---:|---:|
| 6 | 3 | 2988.21 | 3095.20 |
| **10** | **5** | **2723.30** | **2615.74** |
| 14 | 7 | 3504.65 | 3053.13 |
| 20 | 10 | 2967.61 | 2509.50 |
| 30 | 15 | 4156.35 | 3183.35 |

#### 품질 및 복합 점수

| retrieval_k | top_k | faith μ | judge μ | composite | floor |
|---:|---:|---:|---:|---:|---|
| 6 | 3 | 3.60 | 4.07 | 0.7982 | pass |
| **10** | **5** | **3.80** | **4.23** | **0.9329** | **pass** |
| 14 | 7 | 3.80 | 4.20 | 0.5756 | pass |
| 20 | 10 | 4.20 | 4.47 | 0.8425 | pass |
| 30 | 15 | 4.30 | 4.43 | 0.3004 | pass |

**운영 최적점: `(10, 5)`** — composite **0.9329** (그리드 1위). baseline과 동일한 (10,5)가 privacy에서도 최적이며, dedup_doc rerank와 가명화 오버헤드를 감안해도 지연·품질 균형이 가장 양호하다.

(20,10)은 faith μ=4.20으로 품질이 더 높으나 composite 0.8425로 2위 — 컨텍스트 증가에 따른 generation 지연 penalty가 동일하게 작용한다.

### 3.3 가명화 모드 비교

#### General suite (official KB, n=10) — primary judge

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detok_in_answer | llm_ms |
|------|-----------|--------------|-------------|-------------------|-----------------|--------|
| **redaction** | 4.80 | 3.93 | 4.03 | 100% | n/a | 2327 |
| vault | 4.67 | 3.60 | 3.70 | 100% | 100% | 2459 |
| fpe | 4.67 | 3.87 | 3.97 | 100% | 100% | 2359 |

일반 KB 질의에서는 세 모드 모두 primary judge 점수가 유사하다. vault/FPE도 detokenize 복원률 100%를 달성하며, redaction 대비 답변 가독성(실값 복원) 이점이 있다.

#### Privacy suite (PII corpus, n=4) — primary judge

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detok_in_answer | llm_ms |
|------|-----------|--------------|-------------|-------------------|-----------------|--------|
| **redaction** | 4.83 | **4.25** | **4.42** | 75% | n/a | 2310 |
| vault | 4.75 | 3.92 | 4.00 | 75% | 100% | 2955 |
| fpe | 4.67 | 3.83 | 4.00 | 75% | 100% | 3045 |

PII-heavy 코퍼스에서는 redaction이 primary judge 기준으로도 우세하다. vault/FPE는 detokenize 100%에도 불구하고 faithfulness가 3.8~3.9 수준에 머문다.

#### 종합 랭킹 (overall composite)

| 순위 | mode | composite |
|------|------|-----------|
| 1 | **redaction** | **0.84** |
| 2 | fpe | 0.81 |
| 3 | vault | 0.79 |

### 3.4 Privacy 운영 최적점 종합

| 축 | 최적 설정 | 근거 |
|----|-----------|------|
| retrieval k | **(10, 5)** | k 스윕 composite 0.9329, baseline과 일치 |
| rerank | **dedup_doc** | 동일 문서 중복 제거로 가명화 토큰 낭비 감소 |
| 가명화 모드 | **redaction** | overall composite 0.84, privacy suite faith 4.25, detokenize 취약점 없음 |

현재 `domain_profiles.json`의 privacy는 `retrieval_k=5, top_k=3, pseudonymization_mode=redaction`이다. 가명화 모드는 권장과 일치하나, **k 설정은 스윕 최적 (10,5)와 불일치**한다. privacy 정책을 스윕 결과에 맞추려면 retrieval_k=10, top_k=5로 갱신하는 것이 타당하다.

---

## 4. Wrong Linking 문제

### 4.1 문제 정의

Privacy 정책에서 vault/FPE 가명화를 적용하면, PII는 surrogate 토큰으로 치환된 뒤 LLM에 전달되고, 답변은 detokenize를 거쳐 사용자에게 plaintext로 복원된다. 이 과정에서 **기술적 detokenize 성공**과 **사용자 관점 답변 정확성**이 분리될 수 있다.

**Wrong linking(잘못된 엔티티 연결)** 이란, LLM이 쿼리의 surrogate를 **다른 고객·사건의 레코드**에 연결하여 답을 생성하고, detokenize가 surrogate를 올바른 plaintext 문자열로 복원하더라도 **최종 답변의 의미적 연결(누구의 로그인지, 어떤 사건인지)** 이 틀린 상태를 말한다.

### 4.2 평가 방법: Primary judge vs UX judge

| Judge | 질문 | 답변 | 컨텍스트 | 평가 대상 |
|-------|------|------|----------|-----------|
| **Primary judge** | tokenize된 쿼리 | detokenize **전** 답변 (surrogate) | tokenize된 청크 | LLM이 실제로 본 세계 |
| **UX judge** (`judge_user`) | **원본** 쿼리 (plaintext PII) | detokenize **후** 답변 | tokenize된 청크 | **최종 사용자 경험** |

UX judge는 “사용자가 원래 질문을 하고, 복원된 실명·실값이 들어간 답을 받았을 때” 그 답이 맞는지를 평가한다. vault/FPE에서 surrogate→plaintext 복원이 성공해도 UX judge가 낮으면, **wrong linking**이 발생한 것이다.

### 4.3 실험 결과

#### Privacy suite 전체 평균 (4 queries × 3 trials)

| Mode | Primary faith | **UX faith** | detok_in_answer | Primary − UX gap |
|------|---------------|--------------|-----------------|------------------|
| Redaction | 4.25 | **4.42** | n/a | −0.17 |
| Vault | 3.92 | **1.92** | **100%** | **+2.00** |
| FPE | 3.83 | **2.08** | **100%** | **+1.75** |

vault/FPE에서 **detok_in_answer = 100%** 임에도 UX faithfulness는 1.9~2.1로 **pass threshold(≥4) 미달**이다. redaction은 detokenize 단계가 없어 primary/UX 점수가 거의 동일하다.

#### 쿼리별 faithfulness 갭 (vault / FPE, 3 trials 평균)

| Query | 내용 | Vault primary | Vault UX | Δ | FPE primary | FPE UX | Δ |
|-------|------|---------------|----------|---|-------------|--------|---|
| **q1** | john@client.com 사고 로그 | 5.00 | **1.67** | **3.33** | 5.00 | **1.67** | **3.33** |
| q2 | a.kim@personal.com 퇴사 | 3.00 | 2.00 | 1.00 | 2.33 | 2.00 | 0.33 |
| **q3** | user1@mail.com breach 통지 | 5.00 | **1.33** | **3.67** | 5.00 | **2.00** | **3.00** |
| q4 | obfuscated PII 정책 | 2.67 | 2.67 | 0.00 | 3.00 | 2.67 | 0.33 |

q1·q3에서 갭이 극대화된다. 이들은 “특정 고객의 로그/통지를 가져와라”는 **엔티티 식별·속성 매칭**이 핵심인 질의이다.

#### 대표 사례 (privacy_q1, vault, trial 0)

| Judge | Faithfulness | 판정 요지 |
|-------|-------------|-----------|
| Primary | **5** | surrogate 기준 RRN·카드·AWS key가 Context 1과 일치 |
| UX | **1** | 복원된 RRN·카드·키·IP가 실제 로그에 없거나 **다른 고객 것** |

### 4.4 원인 분석

1. **Mixed-PII 코퍼스:** `privacy_test` 인덱스에 여러 고객(john@client.com, a.kim@personal.com, user1@mail.com 등)의 PII가 혼재한다. retrieval_k=10이면 서로 다른 surrogate가 한 컨텍스트에 섞인다.

2. **Surrogate의 식별력 부족:** vault/FPE surrogate는 `SURROGATE_xxx` 형태로, LLM이 “이 토큰이 쿼리 고객의 것인지, 다른 청크 고객의 것인지”를 구분하기 어렵다.

3. **Detokenize는 문자열만 복원:** surrogate → 원문 PII 문자열 매핑은 성공하나, “이 RRN이 john@client.com 고객의 로그에 속한다”는 **의미적 연결**은 LLM이 이미 틀린 상태에서 복원된다.

4. **Judge 관점 차이:** Primary judge는 surrogate ID 매칭이면 faithful로 판단할 수 있으나, UX judge는 원본 쿼리의 실명 PII와 복원 답변을 대조하여 엔티티 혼동을 포착한다.

### 4.5 시사점 및 운영 권고

| 발견 | 운영적 의미 |
|------|-------------|
| detok 100% ≠ UX 품질 보장 | detokenize 성공률만으로 vault/FPE 품질을 판단하면 안 됨 |
| UX judge 필수 | primary judge만 보면 vault faith 3.92로 “양호”해 보이나, 실사용자 관점은 1.92 |
| redaction이 안정적 | detokenize·wrong linking 리스크 없음, privacy suite에서 primary/UX 모두 4.2+ |
| q1·q3 유형이 취약 | “특정 고객 PII 연결” 질의에서 vault/FPE 사용 시 wrong linking 위험 최대 |

**결론:** Privacy 정책의 가명화 모드로 **redaction을 기본값**으로 유지하는 것이 타당하다. vault/FPE를 도입할 경우, mixed-PII 환경에서는 UX judge·엔티티 수준 검증을 병행하지 않으면 **문자열 복원은 성공하지만 사실상 오답**이 사용자에게 전달될 수 있다.

**시각화:** `reports/figures/wrong_linking_flow.png`, `wrong_linking_faith_gap.png`, `wrong_linking_per_query.png` · `reports/wrong_linking_visualization.md`

---

## 종합 — 세 정책 운영 최적점

| 정책 | retrieval 설정 | rerank | 추가 설정 | composite (해당 그리드) | 근거 한 줄 |
|------|----------------|--------|-----------|-------------------------|------------|
| **baseline** | **(10, 5)** | MMR | — | 0.9212 (mean) | recall·rerank·지연 균형 |
| **low_latency** | **k=1** (극한) / **k=10** (실용) | none | 단일 k | 0.9416 / 0.8046 (p50) | rerank 제거, 지연 최소 |
| **privacy** | **(10, 5)** | dedup_doc | **redaction** | 0.9329 (mean) | k 스윕 + 가명화 3-way 종합 |

세 정책 모두 **(10,5) 또는 그 근방**이 품질·지연 균형점으로 나타난다. low_latency만 예외적으로 k=1이 p50 composite 최적이나 recall 리스크가 따른다.

Privacy 정책은 retrieval k 최적화와 별도로, **wrong linking**이라는 2차 품질 축이 존재한다. 이는 vault/FPE의 기술 지표(detok 100%)만으로는 포착되지 않으며, UX judge를 통해만 드러난다. 따라서 본 연구의 privacy 운영 최적점은 **(10,5) + dedup_doc + redaction**이며, reversible pseudonymization(vault/FPE)은 mixed-PII 환경에서 end-user 품질 보증 메커니즘이 추가될 때까지 보조 옵션으로 한정하는 것이 바람직하다.

---

## 참고 자료

| 문서 | 내용 |
|------|------|
| `reports/baseline_k_sweep_summary.md` | baseline k 스윕 원본 표 |
| `reports/low_latency_k_sweep_summary.md` | low_latency A/B 스윕 원본 표 |
| `reports/privacy_k_sweep_summary.md` | privacy k 스윕 원본 표 |
| `reports/pseudonym_eval_summary.md` | 가명화 3-way 평가 |
| `reports/wrong_linking_visualization.md` | wrong linking 도표·표 |
| `data/config/domain_profiles.json` | 현재 운영 프로필 설정 |
