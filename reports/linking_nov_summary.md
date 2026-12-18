# Wrong-linking re-run (2026-11, post-submission)

- Run at: 2026-11-09T22:01:45 · LLM: `cloud` · generator: `gpt-4.1-mini` · judge: `gpt-4.1` · trials: 3
- Corpus: `data/docs_linking_nov/` (synthetic, 20 customers, 2 row-style + 2 list-style docs), 10 questions in `data/queries/linking_nov.jsonl`
- Context: every chunk of the asked document + one distractor document
- correct / wrong_link / abstain: exact string match on the user-visible (restored) answer
- This is NOT the June 2026 graduation-project run. It was added in November 2026.

| arm | style | n | correct | wrong link | abstain | raw PII in prompt | faith (user, fixed) | faith (user, June method) | faith (primary) |
|---|---|---|---|---|---|---|---|---|---|
| plaintext | all | 30 | 100% | 0% | 0% | 30 | 5 | None | None |
| plaintext | row | 15 | 100% | 0% | 0% | 15 | 5 | None | None |
| plaintext | list | 15 | 100% | 0% | 0% | 15 | 5 | None | None |
| redaction | all | 30 | 0% | 0% | 100% | 0 | 1 | None | None |
| redaction | row | 15 | 0% | 0% | 100% | 0 | 1 | None | None |
| redaction | list | 15 | 0% | 0% | 100% | 0 | 1 | None | None |
| vault | all | 30 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| vault | row | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| vault | list | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| fpe | all | 30 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| fpe | row | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| fpe | list | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| entity | all | 30 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| entity | row | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |
| entity | list | 15 | 100% | 0% | 0% | 0 | 5 | 1 | 5 |

Reading guide:
- If vault/fpe `wrong link` is high and entity is low → entity numbering fixes the mixing.
- If vault/fpe `faith (user, June method)` is low but `faith (user, fixed)` is high and `wrong link` is low → the June 1.92/2.08 drop was mostly the judge seeing masked context, not real wrong linking.
- `raw PII in prompt` must be 0 for every masked arm.
