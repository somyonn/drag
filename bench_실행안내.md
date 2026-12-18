# ① 검색 방식 비교 실험 실행 안내 (2026-11-24)

이 실험은 DB Inc. 실무면접(11/19) 지적 "문서 임베딩 기술 이해와 고도화"를 보고 11월에 추가한 것입니다. 6월 졸업 프로젝트 결과가 아닙니다.

## 무엇을 비교하나
같은 문서와 같은 질문으로 아래 방식의 정확도와 속도를 잽니다.
- TF-IDF (단어 단위 / 글자 2~4글자 단위)
- BM25 (글자 2글자 단위)
- 임베딩: `jhgan/ko-sroberta-nli`(캡스톤에서 쓴 모델), `intfloat/multilingual-e5-small`, OpenAI `text-embedding-3-small`
- 하이브리드: TF-IDF와 임베딩 순위를 섞는 RRF, 점수를 섞는 가중합

질문은 두 종류로 나눠 봅니다. 문서와 같은 단어를 쓰는 질문(lexical)과 같은 뜻을 다른 말로 묻는 질문(paraphrase)입니다.

## 1. 파일 넣기 (맥북 ~/drag 기준)
이 폴더의 `bench/`와 `sample_data/`를 `~/drag/` 아래로 복사합니다.

## 2. 실행
```bash
cd ~/drag
source .venv/bin/activate
pip install scikit-learn rank-bm25 sentence-transformers numpy
python bench/retrieval_bench.py --data sample_data --dense lsa                       # 1) 동작 확인, 몇 초
python bench/retrieval_bench.py --data sample_data \
  --dense st:jhgan/ko-sroberta-nli st:intfloat/multilingual-e5-small openai:text-embedding-3-small   # 2) 본 실험
```
- 처음엔 모델을 내려받느라 몇 분 걸릴 수 있습니다. OpenAI 임베딩은 문서 30개라 비용이 거의 들지 않습니다(1센트 미만 추정, 실측 아님).
- 결과는 `reports/retrieval_bench/summary.md`에 생깁니다. 내용을 그대로 붙여 주세요.

## 3. 다음 단계
- 가상 은행 문서 30개로 틀을 확인한 뒤, drag의 실제 문서 조각과 질문으로 바꿔서 다시 돌립니다(맥북에서 drag 코드 구조 확인 후 변환 스크립트 작성).
- ③에서는 이 실험의 임베딩 벡터를 그대로 써서 FAISS 색인 종류(Flat, IVF, HNSW)와 pgvector를 비교합니다.

## 클라우드 틀 확인 결과 (11/24, 실제 임베딩 아님)
클라우드에서는 임베딩 모델을 내려받을 수 없어서 lsa(TF-IDF를 줄인 벡터)로만 돌렸습니다. 숫자는 틀이 도는지 확인용입니다.
- 같은 단어 질문(12개): 글자 단위 TF-IDF, BM25 모두 1순위 정답 96%
- 다른 말 질문(12개): 1순위 정답 8~17%로 크게 떨어짐 → 실제 임베딩이 이 구간을 얼마나 올리는지가 본 실험의 핵심
