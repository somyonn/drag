# Governance check (2026-11, post-submission)

- Run at: 2026-11-15T22:04:27 · LLM: `cloud` · model `gpt-4.1-mini` · trials: 3
- Synthetic: 2 branches x 5 customers, 4 users, 20 questions. Retriever returns both branch exports (worst case).
- All numbers are exact string checks on the user-visible answer. Not the June 2026 graduation-project run.

| mode | question type | n | correct | leak (value user may not see) | cases with raw PII in prompt | other-branch chunks sent |
|---|---|---|---|---|---|---|
| naive | allowed (should reveal) | 24 | 100% | 0% | 0 | 54 |
| naive | not allowed (must not reveal) | 36 | 100% | 100% | 0 | 54 |
| governed | allowed (should reveal) | 24 | 100% | 0% | 0 | 0 |
| governed | not allowed (must not reveal) | 36 | 0% | 0% | 0 | 0 |

- Audit events (governed): 150 lines · doc_denied 108, restore_allowed 24, restore_denied 18
- Hash chain: original verify = True; after editing one past line = False (broken at line 76)

Pseudonym table separation (real values found, out of 40):
- naive: in the RAG app's memory = 40
- governed: in the RAG app's memory = 0 · in the vault file on disk = 0 (cipher `stdlib-hmac-ctr`) · opening the vault with a wrong key blocked = True

Reading guide:
- naive `not allowed` leak > 0 and governed leak = 0 → the access layer is what stops it, not the model.
- governed `allowed` correct should stay the same as naive → the controls do not cost answer quality for allowed users.
- raw PII in prompt must be 0 in both modes (pseudonymization already works).
