# Wrong linking visualization

Pseudonym eval (privacy suite, `runs/pseudonym_eval_report_cloud_v2.json`).

## What is wrong linking?

Vault/FPE replace PII with **surrogate tokens** in query and retrieved context. The LLM may **associate a query surrogate with another customer's record** in mixed-PII corpora. Detokenize then restores the **correct plaintext strings** (detok_in_answer = 100%), but the **semantic link** (which customer owns which log) is wrong in the final UX answer.

## Figures

| Figure | Description |
|--------|-------------|
| `figures/wrong_linking_flow.png` | Conceptual pipeline: tokenize → wrong surrogate binding → detokenize OK → UX judge fails |
| `figures/wrong_linking_faith_gap.png` | Aggregate primary vs UX faithfulness by mode (privacy suite) |
| `figures/wrong_linking_per_query.png` | Per-query gap for vault and FPE |

## Aggregate (privacy suite, n=4 queries × 3 trials)

| Mode | Primary faith | UX faith | detok_in_answer | Gap (primary − UX) |
|------|---------------|----------|-----------------|----------------------|
| Redaction | 4.25 | 4.42 | n/a | -0.17 |
| Vault | 3.92 | 1.92 | 100% | 2.00 |
| FPE | 3.83 | 2.08 | 100% | 1.75 |

**Takeaway:** Vault/FPE show a large primary→UX faith gap (~2.0) despite 100% detokenize success. Redaction has no detokenize step and similar primary/UX scores.

## Regenerate

```bash
python scripts/plot_wrong_linking.py
```
