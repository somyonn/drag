# 고도화 2차 맥북 실행 안내 (⑤ 문서 정제, ⑥ PII, ⑦ 벡터 DB) — 2026-11-30

drag의 원래 venv는 건드리지 않도록, 이번 도구는 별도 venv(`~/drag_bench2_venv`)에 설치한다. 끝나면 폴더째 지우면 된다.

## 0. 준비
```bash
python3 -m venv ~/drag_bench2_venv && source ~/drag_bench2_venv/bin/activate
pip install -U pip
pip install numpy faiss-cpu presidio-analyzer presidio-anonymizer chromadb lancedb pymilvus milvus-lite qdrant-client "psycopg[binary]" trafilatura beautifulsoup4 lxml
python -m spacy download en_core_web_lg && python -m spacy download ko_core_news_lg && python -m spacy download ko_core_news_sm
B=/mnt/project-files/gradproject-upgrade-2026-11-24   # 맥에서는 이 폴더 내용을 ~/drag/bench2/ 로 복사해서 사용
```

## ⑥ PII: drag의 실제 탐지기 포함
```bash
cd ~/drag
python bench2/pii/make_pii_set.py --out bench2/pii/pii_set.jsonl
python bench2/pii/pii_bench.py --data bench2/pii/pii_set.jsonl --out reports/pii_bench --drag
```
`--drag`는 `rag/profiles/privacy/detect.py`의 `detect_spans`를 같이 잰다.

## ⑦ 벡터 DB: 실제 bge 임베딩 + Qdrant 서버 + pgvector
```bash
open -a Docker
docker run -d --name qd -p 6333:6333 qdrant/qdrant
docker run -d --name pgv -e POSTGRES_PASSWORD=bench -p 5433:5432 pgvector/pgvector:pg16
EMB=$(ls reports/retrieval_bench_drag/emb_cache/st_BAAI_bge-small-en-v1.5_*.npy | tail -1)
QDRANT_URL=http://localhost:6333 PG_DSN=postgresql://postgres:bench@localhost:5433/postgres \
  python bench2/bench/vdb_bench.py --emb "$EMB" --out reports/vdb_bench_bge
docker rm -f qd pgv && docker rmi qdrant/qdrant pgvector/pgvector:pg16
```

## ⑤ 문서 정제
drag가 원본 문서(AWS/Docker/Google Drive)를 어떤 형식으로 받아 어떻게 정제하는지 먼저 코드에서 확인한 뒤, 같은 원본에 trafilatura, BeautifulSoup 등을 적용해 ① 검색 실험(질문 90개, 문서 단위 정답)으로 비교한다. 스크립트는 drag 구조를 본 뒤 만든다.
