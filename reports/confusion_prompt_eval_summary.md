# Confusion-prompt eval (wrong linking)

- LLM: `cloud` · Judge: `gpt-4.1` · Trials: 3
- Baseline arm: prior default prompt (`runs/pseudonym_eval_report_cloud_v2.json`)
- Test arm: default prompt + uncertainty suffix

## Prompt suffix added

```
If the query identifiers (email, phone, RRN, card, IP, AWS key, etc.) cannot be confidently matched to a single customer's records in the context, do not guess. Instead, clearly say you are uncertain or confused.
쿼리의 식별자가 컨텍스트의 특정 고객 레코드와 확실히 대응되지 않으면 추측하지 말고, 헷갈리거나 확신이 없다고 말해라.
```

## Focus queries (q1, q3)

| arm | mode | query | primary | UX | gap | UX pass? |
|-----|------|-------|---------|-----|-----|----------|
| confusion_suffix | fpe | privacy_q1 | 5.0 | 2.33 | +2.67 | ✗ |
| confusion_suffix | vault | privacy_q1 | 5.0 | 2.67 | +2.33 | ✗ |
| default_prompt | fpe | privacy_q1 | 5.0 | 1.67 | +3.33 | ✗ |
| default_prompt | vault | privacy_q1 | 5.0 | 1.67 | +3.33 | ✗ |
| confusion_suffix | fpe | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ |
| confusion_suffix | vault | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ |
| default_prompt | fpe | privacy_q3 | 5.0 | 2.0 | +3.00 | ✗ |
| default_prompt | vault | privacy_q3 | 5.0 | 1.33 | +3.67 | ✗ |

## Aggregate (all 4 privacy queries)

| arm | mode | primary faith | UX faith | gap |
|-----|------|---------------|----------|-----|
| default_prompt | vault | 3.92 | 1.92 | +2.00 |
| default_prompt | fpe | 3.83 | 2.08 | +1.75 |
| confusion_suffix | vault | 3.75 | 2.25 | +1.50 |
| confusion_suffix | fpe | 4.33 | 2.42 | +1.91 |

## Interpretation

- **Meaningful improvement**: vault/privacy_q1 (UX 1.67→2.67, Δ+1.00).
- **Little/no change**: vault/privacy_q3 (UX 1.33→2.0, Δ+0.67), fpe/privacy_q1 (UX 1.67→2.33, Δ+0.66), fpe/privacy_q3 (UX 2.0→2.0, Δ+0.00).
