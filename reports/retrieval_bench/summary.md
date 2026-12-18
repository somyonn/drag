# 검색 방식 비교 결과

- 문서 30개, 질문 24개 (lexical 12, paraphrase 12)
- 임베딩: st:jhgan/ko-sroberta-nli, st:intfloat/multilingual-e5-small, openai:text-embedding-3-small
- 지연은 질문 하나를 벡터로 바꾸고 전체 문서와 비교하는 시간(ms). 색인 시간은 문서 전체를 준비하는 시간(초), 캐시를 쓴 경우 0에 가까움.

## 전체

| 방식 | R@1 | R@3 | R@5 | MRR | nDCG@5 | 지연 p50 | 지연 p95 | 색인(초) |
|---|---|---|---|---|---|---|---|---|
| tfidf_word | 0.40 | 0.48 | 0.48 | 0.47 | 0.44 | 0.12 | 0.14 | 0.00 |
| tfidf_char | 0.56 | 0.71 | 0.83 | 0.66 | 0.70 | 0.13 | 0.15 | 0.00 |
| bm25_char2 | 0.52 | 0.75 | 0.83 | 0.66 | 0.70 | 0.05 | 0.07 | 0.00 |
| dense[st:jhgan/ko-sroberta-nli] | 0.81 | 0.94 | 0.94 | 0.89 | 0.89 | 75.63 | 328.39 | 13.71 |
| dense[st:intfloat/multilingual-e5-small] | 0.65 | 0.75 | 0.88 | 0.75 | 0.77 | 26.78 | 193.74 | 18.66 |
| dense[openai:text-embedding-3-small] | 0.73 | 0.83 | 0.88 | 0.80 | 0.82 | 206.90 | 237.24 | 3.06 |
| hybrid_rrf[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.77 | 0.83 | 0.83 | 0.82 | 0.81 | 15.74 | 23.46 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.60 | 0.92 | 0.96 | 0.77 | 0.82 | 11.87 | 16.26 | 0.00 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.56 | 0.71 | 0.92 | 0.70 | 0.74 | 9.36 | 11.10 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.56 | 0.88 | 0.96 | 0.73 | 0.79 | 9.06 | 10.03 | 0.00 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.60 | 0.83 | 0.88 | 0.73 | 0.76 | 211.15 | 239.29 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.60 | 0.83 | 0.92 | 0.74 | 0.79 | 207.53 | 235.96 | 0.00 |

## 질문 종류: lexical

| 방식 | R@1 | R@3 | MRR |
|---|---|---|---|
| tfidf_word | 0.71 | 0.71 | 0.76 |
| tfidf_char | 0.96 | 1.00 | 1.00 |
| bm25_char2 | 0.96 | 1.00 | 1.00 |
| dense[st:jhgan/ko-sroberta-nli] | 0.88 | 0.96 | 0.96 |
| dense[st:intfloat/multilingual-e5-small] | 0.96 | 1.00 | 1.00 |
| dense[openai:text-embedding-3-small] | 0.96 | 1.00 | 1.00 |
| hybrid_rrf[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.96 | 1.00 | 1.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.96 | 1.00 | 1.00 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.96 | 1.00 | 1.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.96 | 1.00 | 1.00 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.96 | 1.00 | 1.00 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.96 | 1.00 | 1.00 |

## 질문 종류: paraphrase

| 방식 | R@1 | R@3 | MRR |
|---|---|---|---|
| tfidf_word | 0.08 | 0.25 | 0.18 |
| tfidf_char | 0.17 | 0.42 | 0.32 |
| bm25_char2 | 0.08 | 0.50 | 0.33 |
| dense[st:jhgan/ko-sroberta-nli] | 0.75 | 0.92 | 0.82 |
| dense[st:intfloat/multilingual-e5-small] | 0.33 | 0.50 | 0.50 |
| dense[openai:text-embedding-3-small] | 0.50 | 0.67 | 0.60 |
| hybrid_rrf[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.58 | 0.67 | 0.65 |
| hybrid_wsum0.5[tfidf_char+dense[st:jhgan/ko-sroberta-nli]] | 0.25 | 0.83 | 0.55 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.17 | 0.42 | 0.39 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.17 | 0.75 | 0.46 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.25 | 0.67 | 0.46 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.25 | 0.67 | 0.48 |
