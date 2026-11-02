# RAG 운영 최적점 탐색 : 지연·정확성·정보보호 Trade-off 분석

**English Title:** *Finding Operating Points in RAG: A Trade-off Analysis of Latency, Accuracy, and Privacy*

---

## 초록

검색 증강 생성(RAG)은 외부 지식을 활용해 대규모 언어 모델의 답변 품질을 높이지만, 운영 시 **지연**, **정확성**, **정보보호**를 동시에 만족하기 어렵다. 본 연구는 동일 지식베이스 위에 **baseline(정확성)**, **low_latency(지연)**, **privacy(정보보호)** 운영 프로파일을 설계하고, privacy 프로파일에서 **redaction, vault, FPE** 3-way 가명화를 구현·비교하였다. low_latency k-sweep과 LLM-as-judge 기반 pseudonym eval(v2)을 통해 trade-off를 측정한 결과, low_latency는 **k=3**이 지연–정확성 측면의 운영 최적점이었고, privacy에서는 **redaction**이 overall composite에서 최우수였다. 특히 PII-heavy 코퍼스에서 vault/FPE는 detokenize in-answer **100%**에도 불구하고 **judge_user(주체–PII 연결)** 점수가 **1~2점** 수준으로 하락하여, **기계적 복원 성공과 end-user 관점 주체 정확성이 분리됨**을 확인하였다. 본 연구는 trade-off를 **측정 가능한 운영점**으로 정리하고 Web UI에서 사용자가 프로파일·가명화 옵션을 선택할 수 있는 RAG 시스템을 제시한다.

**핵심어:** RAG, 운영 프로파일, trade-off, 가명화, LLM-as-judge, 정보보호

---

## 1. 서론

검색 증강 생성(Retrieval-Augmented Generation, RAG)은 대규모 언어 모델(LLM)의 답변을 외부 지식베이스에 근거하게 함으로써 환각을 줄이고 도메인 지식을 반영할 수 있다. 그러나 RAG 시스템을 실제로 운영할 때는 **응답 지연**, **답변 정확성**, **개인정보 및 민감정보 보호**가 동시에 요구되며, 이 세 가치는 구조적으로 상충한다. 검색 범위를 넓히면 정확성은 오를 수 있으나 지연이 증가하고, 개인정보를 강하게 마스킹하면 정보 유출 위험은 줄지만 답변의 구체성과 사용자 관점 정확성이 저하될 수 있다.

기존 연구는 RAG에서의 privacy–utility trade-off, anonymization placement, masking과 pseudonymization 비교 등을 다루어 왔으나, 대부분 **단일 anonymization 방식** 또는 **이진적 privacy 설정**에 머무는 경우가 많다. 또한 가역 가명화(vault, format-preserving encryption)의 **기계적 복원(detokenize) 성공**과 **질문 주체에 맞는 PII 연결(주체 정확성)** 을 분리하여 평가한 사례는 드물다.

본 연구는 단일 통합 지식베이스(AWS·Docker·Google Drive 공식 문서)와 PII 중심 평가 코퍼스를 대상으로, **baseline(정확성)**, **low_latency(지연)**, **privacy(정보보호)** 세 가지 **운영 프로파일**을 설계하고, privacy 프로파일 내 **redaction / vault / FPE** 3-way 가명화를 구현한다. 이를 통해 RAG의 핵심 가치 간 trade-off를 측정하고 **운영 최적점**을 도출하며, 사용자가 Web UI에서 프로파일과 가명화 옵션을 선택할 수 있는 시스템을 구축한다.

---

## 2. 본론

### 2.1 연구 목표

**첫째**, RAG 파이프라인 위에 **운영 프로파일**을 정의하여, 동일 인덱스에서 지연·정확성·정보보호를 각각 우선하는 검색·후처리·가명화 정책을 분리한다.

**둘째**, 프로파일별·파라미터별 **trade-off를 정량적으로 측정**한다. 지연은 단계별 latency, 정확성은 검색 랭킹 지표(MRR, nDCG@k) 및 LLM-as-judge(relevance, faithfulness, correctness), 정보보호는 plaintext leak rate, detokenize in-answer success rate, judge_user(주체–PII 연결) 등으로 평가한다.

**셋째**, 측정 결과로부터 **운영 최적점**을 도출하고, `domain_profiles.json` 및 Web UI의 default·선택 옵션으로 반영한다.

**넷째**, privacy 프로파일에서 **redaction, vault, FPE** 3-way 가명화를 동일 조건에서 비교하여, 단순 privacy ON/OFF를 넘어선 **가명화 전략 선택**의 근거를 제공한다.

**연구 질문(RQ)**

| RQ | 내용 |
|----|------|
| RQ1 | low_latency에서 retrieval_k를 어떻게 설정하면 지연–정확성 trade-off에서 유리한 운영점을 얻을 수 있는가? |
| RQ2 | general KB와 PII-heavy 코퍼스에서 redaction, vault, FPE 중 어떤 mode가 privacy–utility trade-off에서 유리한가? |
| RQ3 | vault/FPE의 detokenize 성공과 judge_user 기반 주체–PII 연결 정확성은 일치하는가? |
| RQ4 | 도출된 운영 최적점을 사용자 선택형 RAG 애플리케이션에 어떻게 반영할 수 있는가? |

---

### 2.2 연구 내용

#### 2.2.1 시스템 개요

단일 노드 RAG 파이프라인: 문서 수집 → 청킹(size=500, overlap=100) → TF-IDF 임베딩 → FAISS 인덱싱 → top-k 검색 → (선택) rerank → 프롬프트 → LLM 생성 → latency 로깅.

- **코퍼스:** `data/index/official` (AWS/Docker/Drive), `data/index/privacy_test` (PII eval)
- **생성/심판:** generator `gpt-4.1-mini`, judge `gpt-4.1`
- **인터페이스:** CLI + FastAPI Web UI (`run_web.py`)

#### 2.2.2 운영 프로파일

| 프로파일 | 추구 가치 | retrieval / rerank |
|----------|-----------|-------------------|
| **baseline** | 정확성(recall) | retrieve 10 → MMR → top 5 |
| **low_latency** | 지연 | k=3, rerank 없음 |
| **privacy** | 정보보호 | retrieve 5 → dedup_doc → top 3 + PII 가명화 |

privacy 프로파일: retrieval은 **원문 질의**, LLM 입력은 **tokenized query** + tokenized chunk. vault/FPE는 답변 detokenize 후 사용자에게 반환.

#### 2.2.3 가명화 3-way

| mode | LLM 입력 | 사용자 답변 |
|------|----------|-------------|
| **redaction** | `[REDACTED_*]` | 마스킹 유지 |
| **vault** | 형식 유지 surrogate | session vault detokenize |
| **fpe** | FF1 (숫자형 PII) | detokenize (email/aws_key는 vault fallback) |

#### 2.2.4 평가 설계

**지연–정확성:** `scripts/run_low_latency_k_sweep.py` — k=1..20, composite = 0.35×quality + 0.65×latency, faithfulness floor ≥ 3.5.

**정보보호–utility:** `scripts/run_pseudonym_eval.py` v2

- **general:** 10문항 (`pseudonym_kb_eval.jsonl`)
- **privacy:** 4문항 (`privacy_eval_labeled.jsonl`)
- **Primary judge:** tokenized Q + pre-detokenize A + tokenized context
- **judge_user:** original Q + post-detokenize A (주체–PII 연결)
- **detokenize_in_answer_success_rate:** 답에 등장한 surrogate만 분모

리포트: `runs/pseudonym_eval_report_cloud_v2.json`, `reports/pseudonym_eval_summary.md`, `reports/low_latency_k_sweep_summary.md`

---

### 2.3 연구 결과

#### 2.3.1 RQ1: Low Latency 운영 최적점

k-sweep 결과 **k=3**에서 composite **0.8945** (최고), faithfulness floor 통과. retrieval+generation 약 2,246 ms, faithfulness 3.60.

**권장:** low_latency default **k=3**.

#### 2.3.2 RQ2: General KB — 3-way 가명화 (primary judge)

| mode | relevance | faithfulness | correctness | detok_in_answer |
|------|-----------|--------------|-------------|-----------------|
| redaction | 4.80 | 3.93 | 4.03 | n/a |
| vault | 4.67 | 3.60 | 3.70 | 100% |
| fpe | 4.67 | 3.87 | 3.97 | 100% |

general KB에서는 세 mode 간 utility 차이가 제한적.

#### 2.3.3 RQ2·RQ3: Privacy 코퍼스 — 주체 정확성

| mode | primary faithfulness | **judge_user faithfulness** | detok_in_answer |
|------|---------------------|----------------------------|-----------------|
| redaction | 4.25 | **4.42** | n/a |
| vault | 3.92 | **1.92** | 100% |
| fpe | 3.83 | **2.08** | 100% |

**핵심 발견:** detokenize 100% ≠ 주체–PII 연결 정확. multi-subject chunk + quasi-identifier overlap에서 vault/FPE는 tokenized faithfulness는 높으나 judge_user 급락.

#### 2.3.4 종합 ranking (v2 cloud, trials=3)

1. redaction (0.8425)
2. fpe (0.8096)
3. vault (0.7883)

| 시나리오 | 권장 |
|----------|------|
| 빠른 응답 | low_latency, k=3 |
| 일반 KB | baseline, MMR top-5 |
| PII-heavy | privacy, **redaction** |
| cloud pseudonymization + 복원 | vault/fpe (wrong-linking 리스크 인지) |

#### 2.3.5 RQ4: Web UI

Baseline / Low latency / Privacy 정책 선택, Privacy 시 Pseudonymization(redaction/vault/fpe) dropdown, 단계별 latency·masking summary 표시.

---

## 3. 결론

본 연구는 RAG의 **지연, 정확성, 정보보호**를 **운영 프로파일**로 분리하여 trade-off를 측정·선택할 수 있는 framework와 Web 애플리케이션을 제시하였다.

- **k=3** (low_latency): 지연–정확성 운영 최적점
- **redaction** (privacy): overall composite 및 judge_user(주체 정확성) 우위
- **vault/FPE:** detokenize in-answer 100%와 judge_user 1~2점 공존 → **기계적 복원 ≠ end-user entity consistency**

**한계:** TF-IDF 검색 정밀도, privacy eval 4문항, person-level chunking 미구현, judge 변동성.

**향후:** entity-scoped chunking, query-subject filter, subject–PII consistency gold metric.

---

## 참고문헌

1. Bodea, A. GuardRAG / arXiv:2604.15958 — *A Case Study on the Impact of Anonymization Along the RAG Pipeline*
2. ACL PrivateNLP 2025 — *Balancing Privacy and Utility in Personal LLM Writing Tasks*
3. arXiv:2603.26074 — *TRIP-RAG: Not All Entities are Created Equal*
4. arXiv:2502.18545 — *PII-Bench: Evaluating Query-Aware Privacy Protection Systems*
5. AmbigDocs — *Reasoning across Documents on Different Entities under the Same Name*
6. DER-RAG — *Don't Lose Entities from Retrieval to Generation* (OpenReview)
7. Es et al. — RAGAS (2023)

---

## 부록: 관련 산출물

| 산출물 | 경로 |
|--------|------|
| Pseudonym eval v2 | `runs/pseudonym_eval_report_cloud_v2.json` |
| Pseudonym 요약 | `reports/pseudonym_eval_summary.md` |
| k-sweep 요약 | `reports/low_latency_k_sweep_summary.md` |
| 프로파일 설정 | `data/config/domain_profiles.json` |
