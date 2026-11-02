# Pseudonymization 3-way eval (general + privacy)

## Suites

| Suite | Labels | Index | Queries |
|-------|--------|-------|---------|
| **general** | `data/queries/pseudonym_kb_eval.jsonl` | `data/index/official` | 10 (AWS/Docker/Drive + 1 PII in query) |
| **privacy** | `data/queries/privacy_eval_labeled.jsonl` | `data/index/privacy_test` | 4 (PII-heavy) |

## Cloud + judge run

```bash
python scripts/run_pseudonym_eval.py \
  --llm cloud \
  --judge-model gpt-4.1 \
  --trials 3 \
  --report runs/pseudonym_eval_report_cloud_v2.json
```

## What to measure (thesis table)

### A. Answer quality (LLM-as-judge, 1–5)

| Axis | Why |
|------|-----|
| **answer_relevance** | vault/fpe가 `[REDACTED]`보다 답변 품질 유지하는지 |
| **faithfulness** | 가명화 후에도 컨텍스트 근거 유지하는지 |
| **correctness** | 사실 정확도 |
| **\*_pass_rate** | 점수 ≥ 4 비율 |

Report separately for **general** vs **privacy** — general shows RAG utility; privacy shows PII scenario.

### B. Privacy (E2E)

| Metric | Meaning |
|--------|---------|
| **plaintext_no_leak_rate** | Query `must_not_leak_substrings` not verbatim in **tokenized query + retrieved chunks** (v2 fix; raw query excluded) |
| **detokenize_in_answer_success_rate** | vault/fpe: of surrogates **appearing in the raw LLM answer**, how many restore to originals (v2; not all session tokens) |
| **detokenize_session_success_rate** | Legacy pessimistic metric: restored / all session surrogates |
| **aggressive_detector_hits_in_context** | Reference only; vault/fpe surrogates may inflate false positives |

### Judge methodology (v2)

| Judge | Question | Answer | Context |
|-------|----------|--------|---------|
| **primary (`judge`)** | tokenized query | **pre-detokenize** LLM answer | tokenized chunks |
| **secondary (`judge_user`)** | original query | post-detokenize answer (UX) | tokenized chunks |

Primary judge is fair for vault/fpe faithfulness (same token representation as LLM saw).

### C. Latency (ms)

| Metric | Meaning |
|--------|---------|
| **tokenize_ms** | Context + query pseudonymization |
| **detokenize_ms** | Answer restoration |
| **llm_request_ms** | Dominates E2E in cloud runs |
| **total_ms** | End-to-end |

Use `--trials 3` for mean/std/p50 on latency.

### D. Composite ranking

`overall.ranking` in report — quality − leakage − latency penalty. Set `domain_profiles.json` → `privacy.pseudonymization_mode` to `recommended_default_mode`.

## Cloud run results (2026-06-14, v2 — current)

Conditions: generator `gpt-4.1-mini`, judge `gpt-4.1`, `--trials 3`, 14 queries × 3 modes.  
Report: `runs/pseudonym_eval_report_cloud_v2.json` (~9.6 min). Primary judge = tokenized context + pre-detokenize answer.

### General (official KB, n=10) — primary judge

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detok_in_answer | llm_ms |
|------|-----------|--------------|-------------|-------------------|-----------------|--------|
| redaction | 4.80 | 3.93 | 4.03 | 100% | n/a | 2327 |
| vault | 4.67 | 3.60 | 3.70 | 100% | **100%** | 2459 |
| fpe | 4.67 | 3.87 | 3.97 | 100% | **100%** | 2359 |

### Privacy (PII corpus, n=4) — primary judge

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detok_in_answer | llm_ms |
|------|-----------|--------------|-------------|-------------------|-----------------|--------|
| redaction | 4.83 | 4.25 | 4.42 | 75% | n/a | 2310 |
| vault | 4.75 | **3.92** | 4.00 | 75% | **100%** | 2955 |
| fpe | 4.67 | **3.83** | 4.00 | 75% | **100%** | 3045 |

**Privacy — secondary judge_user** (original Q + post-detokenize answer, UX): vault faithfulness **1.92**, fpe **2.08** — detokenize restores tokens but wrong customer linking still hurts end-user scores.

**Wrong-linking figures:** `reports/wrong_linking_visualization.md` — flow diagram + primary vs UX faith gap (`reports/figures/wrong_linking_*.png`). Regenerate: `python scripts/plot_wrong_linking.py`.

**Overall ranking:** redaction (0.84) > fpe (0.81) > vault (0.79). Recommended default: **redaction**.

**v1 → v2 interpretation:**
- Privacy vault/fpe **primary faithfulness** rose from ~2.25 → ~3.9 (fair judge: same token space as LLM).
- **detok_in_answer** = 100% (LLM copies surrogates verbatim when cited); legacy **session** detok on privacy suite still ~22–24% (many session tokens never appear in answer).
- **plaintext_no_leak** dropped from 100% → 75% on privacy because leak scope now excludes raw query (correct fix).

## Cloud run results (2026-06-14, v1 — superseded)

Report: `runs/pseudonym_eval_report_cloud.json`

### General (official KB, n=10)

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detokenize | llm_ms |
|------|-----------|--------------|-------------|-------------------|------------|--------|
| redaction | 4.72 | 3.76 | 3.90 | 90% | n/a | 2639 |
| vault | 4.52 | 3.60 | 3.68 | 90% | 90% | 3205 |
| fpe | 4.69 | 3.72 | 3.86 | 90% | 90% | 2525 |

### Privacy (PII corpus, n=4)

| mode | relevance | faithfulness | correctness | plaintext_no_leak | detokenize | llm_ms |
|------|-----------|--------------|-------------|-------------------|------------|--------|
| redaction | 5.00 | 4.58 | 4.58 | 100% | n/a | 2389 |
| vault | 4.00 | 2.25 | 2.25 | 100% | 20% | 3398 |
| fpe | 3.67 | 2.25 | 2.25 | 100% | 20% | 3240 |

**Overall ranking:** redaction (0.75) > fpe (0.63) > vault (0.61). Recommended default: **redaction**.

Interpretation: vault/fpe preserve LLM utility on **general** questions (similar judge scores) but on **privacy-heavy** queries faithfulness drops and detokenize succeeds only ~20% (LLM paraphrases surrogates). Redaction wins on composite due to privacy-suite quality + no detokenize fragility.


```json
{
  "by_suite": {
    "general": { "by_mode": {...}, "ranking": [...], "recommended_mode": "..." },
    "privacy": { "by_mode": {...}, "ranking": [...], "recommended_mode": "..." }
  },
  "overall": { "ranking": [...], "recommended_default_mode": "..." }
}
```
