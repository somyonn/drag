# Plaintext vs pseudonym wrong-linking eval

- LLM: `cloud` · Judge: `gpt-4.1` · Trials: 3
- **plaintext**: query+context+answer sent to LLM without masking (`pseudonymization_mode=off`)
- **vault/fpe**: same retrieval k as labels; UX judge = original query + post-detokenize answer

## Focus queries (entity-linking risk)

| arm | query | faith (UX) | primary | gap | pass? | detok | leak-safe? |
|-----|-------|------------|---------|-----|-------|-------|------------|
| fpe | privacy_q1 | 1.67 | 5.0 | +3.33 | ✗ | 100% | 0% |
| plaintext (no masking) | privacy_q1 | 5.0 | 5.0 | +0.00 | ✓ | n/a | 0% (PII sent) |
| vault | privacy_q1 | 2.0 | 5.0 | +3.00 | ✗ | 100% | 0% |
| fpe | privacy_q3 | 1.67 | 5.0 | +3.33 | ✗ | 100% | 0% |
| plaintext (no masking) | privacy_q3 | 5.0 | 5.0 | +0.00 | ✓ | n/a | 0% (PII sent) |
| vault | privacy_q3 | 1.33 | 5.0 | +3.67 | ✗ | 100% | 0% |

## All queries — aggregate faithfulness

| arm | faith (UX) | relevance | correctness | leak rate |
|-----|------------|-----------|-------------|-----------|
| plaintext (no masking) | 3.75 | 4.5 | 4 | 0% (by design) |
| vault | 2 | 3.67 | 2.17 | 0% |
| fpe | 2 | 3.75 | 2.08 | 0% |

## Interpretation

- **privacy_q1**: plaintext faith=5.0; vault UX=2.0 (gap 3.0); fpe UX=1.67
- **privacy_q3**: plaintext faith=5.0; vault UX=1.33 (gap 3.67); fpe UX=1.67
- Plaintext (5.00) > vault UX (1.67): vault/FPE surrogates may **worsen** linking vs raw PII.
