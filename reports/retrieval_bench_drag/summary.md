# 검색 방식 비교 결과

- 조각 37330개 (원문 문서 1801개, 채점은 문서 단위), 질문 90개 (lexical 40, original 10, paraphrase 40)
- 임베딩: st:intfloat/multilingual-e5-small, st:BAAI/bge-small-en-v1.5, openai:text-embedding-3-small
- 지연은 예열 뒤 질문 하나를 벡터로 바꾸고 전체 문서와 비교하는 시간(ms). 색인 시간은 문서 전체를 준비하는 시간(초), 캐시를 쓴 경우 0에 가까움.

## 전체

| 방식 | R@1 | R@3 | R@5 | MRR | nDCG@5 | 지연 p50 | 지연 p95 | 색인(초) |
|---|---|---|---|---|---|---|---|---|
| tfidf_drag | 0.23 | 0.38 | 0.44 | 0.33 | 0.35 | 5.74 | 6.43 | 2.10 |
| tfidf_char | 0.39 | 0.50 | 0.56 | 0.46 | 0.48 | 59.26 | 71.02 | 8.92 |
| bm25_word | 0.44 | 0.56 | 0.65 | 0.52 | 0.55 | 87.97 | 137.38 | 0.69 |
| dense[st:intfloat/multilingual-e5-small] | 0.49 | 0.59 | 0.65 | 0.56 | 0.58 | 17.84 | 19.20 | 576.94 |
| dense[st:BAAI/bge-small-en-v1.5] | 0.52 | 0.71 | 0.76 | 0.62 | 0.65 | 17.52 | 18.79 | 522.60 |
| dense[openai:text-embedding-3-small] | 0.62 | 0.75 | 0.76 | 0.69 | 0.70 | 220.37 | 255.73 | 234.42 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.48 | 0.61 | 0.68 | 0.56 | 0.58 | 73.21 | 88.49 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.48 | 0.59 | 0.65 | 0.55 | 0.57 | 69.85 | 79.28 | 0.00 |
| hybrid_rrf[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.53 | 0.63 | 0.71 | 0.61 | 0.62 | 75.29 | 86.52 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.50 | 0.61 | 0.68 | 0.58 | 0.59 | 70.47 | 82.26 | 0.00 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.57 | 0.67 | 0.73 | 0.65 | 0.66 | 267.31 | 440.09 | 0.00 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.59 | 0.66 | 0.72 | 0.65 | 0.66 | 267.11 | 326.32 | 0.00 |

## 질문 종류: lexical

| 방식 | R@1 | R@3 | MRR |
|---|---|---|---|
| tfidf_drag | 0.42 | 0.60 | 0.54 |
| tfidf_char | 0.70 | 0.90 | 0.80 |
| bm25_word | 0.80 | 0.88 | 0.85 |
| dense[st:intfloat/multilingual-e5-small] | 0.80 | 0.95 | 0.88 |
| dense[st:BAAI/bge-small-en-v1.5] | 0.85 | 0.97 | 0.91 |
| dense[openai:text-embedding-3-small] | 0.85 | 0.95 | 0.90 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.88 | 0.95 | 0.91 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.88 | 0.93 | 0.91 |
| hybrid_rrf[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.85 | 0.95 | 0.90 |
| hybrid_wsum0.5[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.88 | 0.95 | 0.91 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.93 | 0.97 | 0.95 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.95 | 0.97 | 0.96 |

## 질문 종류: original

| 방식 | R@1 | R@3 | MRR |
|---|---|---|---|
| tfidf_drag | 0.30 | 0.43 | 0.43 |
| tfidf_char | 0.40 | 0.50 | 0.48 |
| bm25_word | 0.33 | 0.43 | 0.47 |
| dense[st:intfloat/multilingual-e5-small] | 0.50 | 0.58 | 0.62 |
| dense[st:BAAI/bge-small-en-v1.5] | 0.40 | 0.67 | 0.56 |
| dense[openai:text-embedding-3-small] | 0.60 | 0.63 | 0.67 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.50 | 0.60 | 0.58 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.40 | 0.61 | 0.54 |
| hybrid_rrf[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.50 | 0.60 | 0.59 |
| hybrid_wsum0.5[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.40 | 0.60 | 0.54 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.50 | 0.62 | 0.63 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.50 | 0.63 | 0.66 |

## 질문 종류: paraphrase

| 방식 | R@1 | R@3 | MRR |
|---|---|---|---|
| tfidf_drag | 0.03 | 0.15 | 0.10 |
| tfidf_char | 0.07 | 0.10 | 0.12 |
| bm25_word | 0.10 | 0.28 | 0.21 |
| dense[st:intfloat/multilingual-e5-small] | 0.17 | 0.23 | 0.23 |
| dense[st:BAAI/bge-small-en-v1.5] | 0.23 | 0.45 | 0.35 |
| dense[openai:text-embedding-3-small] | 0.40 | 0.57 | 0.49 |
| hybrid_rrf[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.07 | 0.28 | 0.20 |
| hybrid_wsum0.5[tfidf_char+dense[st:intfloat/multilingual-e5-small]] | 0.10 | 0.25 | 0.20 |
| hybrid_rrf[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.23 | 0.33 | 0.32 |
| hybrid_wsum0.5[tfidf_char+dense[st:BAAI/bge-small-en-v1.5]] | 0.15 | 0.28 | 0.25 |
| hybrid_rrf[tfidf_char+dense[openai:text-embedding-3-small]] | 0.23 | 0.38 | 0.35 |
| hybrid_wsum0.5[tfidf_char+dense[openai:text-embedding-3-small]] | 0.25 | 0.35 | 0.33 |
