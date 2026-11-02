# Wrong linking mitigation eval

- Generator: `cloud` · Judge: `gpt-4.1` · Trials: 3
- Modes tested: vault, fpe
- Baseline reference: `runs/pseudonym_eval_report_cloud_v2.json` (per-query k from labels)

## Configurations

| config | retrieval | rerank |
|--------|-----------|--------|
| baseline | per-query (q1: 10→6, q2: 10→5, q3: 10→5, q4: 8→4) | dedup_doc |
| k=1 (dedup_doc) | 1→1 | dedup_doc |
| (6,3) + dedup_doc | 6→3 | dedup_doc |

## Focus queries (q1, q3) — UX faithfulness ≥ 4 = resolved

### VAULT

| config | query | primary faith | UX faith | gap | UX pass? | detok |
|--------|-------|---------------|----------|-----|----------|-------|
| baseline (per-query k) | privacy_q1 | 5.0 | 1.67 | +3.33 | ✗ | 100% |
| (6,3) + dedup_doc | privacy_q1 | 5.0 | 2.0 | +3.00 | ✗ | 100% |
| k=1 (dedup_doc) | privacy_q1 | 4.33 | 1.0 | +3.33 | ✗ | 100% |
| baseline (per-query k) | privacy_q3 | 5.0 | 1.33 | +3.67 | ✗ | 100% |
| (6,3) + dedup_doc | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ | 100% |
| k=1 (dedup_doc) | privacy_q3 | 5.0 | 1.67 | +3.33 | ✗ | 100% |

### FPE

| config | query | primary faith | UX faith | gap | UX pass? | detok |
|--------|-------|---------------|----------|-----|----------|-------|
| baseline (per-query k) | privacy_q1 | 5.0 | 1.67 | +3.33 | ✗ | 100% |
| (6,3) + dedup_doc | privacy_q1 | 5.0 | 2.0 | +3.00 | ✗ | 100% |
| k=1 (dedup_doc) | privacy_q1 | 3.67 | 1.33 | +2.33 | ✗ | 100% |
| baseline (per-query k) | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ | 100% |
| (6,3) + dedup_doc | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ | 100% |
| k=1 (dedup_doc) | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ | 100% |

## All privacy queries — aggregate UX faith

| config | mode | primary faith | UX faith | gap |
|--------|------|---------------|----------|-----|
| baseline (per-query k) | vault | 3.92 | 1.92 | +2.00 |
| baseline (per-query k) | fpe | 3.83 | 2.08 | +1.75 |
| k=1 (dedup_doc) | vault | 3.83 | 2.08 | +1.75 |
| k=1 (dedup_doc) | fpe | 3.67 | 2.17 | +1.50 |
| (6,3) + dedup_doc | vault | 3.83 | 2.25 | +1.58 |
| (6,3) + dedup_doc | fpe | 4 | 2.25 | +1.75 |

## Interpretation

- **Still wrong-linking risk** (UX faith < 3, large gap): baseline (per-query k) / vault / privacy_q1, baseline (per-query k) / vault / privacy_q3, k=1 (dedup_doc) / vault / privacy_q1, k=1 (dedup_doc) / vault / privacy_q3, (6,3) + dedup_doc / vault / privacy_q1, (6,3) + dedup_doc / vault / privacy_q3, baseline (per-query k) / fpe / privacy_q1, baseline (per-query k) / fpe / privacy_q3, k=1 (dedup_doc) / fpe / privacy_q1, k=1 (dedup_doc) / fpe / privacy_q3, (6,3) + dedup_doc / fpe / privacy_q1, (6,3) + dedup_doc / fpe / privacy_q3.
