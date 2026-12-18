"""① 검색 방식 비교 실험: TF-IDF vs BM25 vs 임베딩(dense) vs 하이브리드.

같은 문서와 같은 질문으로 각 방식의 정확도(Recall@k, MRR, nDCG)와 속도(색인 시간, 질문당 지연)를 잰다.
질문은 type(lexical, paraphrase)별로도 나눠 본다.

입력
  corpus.jsonl   {"id": ..., "text": ...}
  queries.jsonl  {"qid": ..., "type": ..., "query": ..., "gold": [문서 id, ...]}

임베딩 모델(--dense, 여러 개 가능)
  st:<모델 이름>       sentence-transformers 로컬 모델 (예: st:jhgan/ko-sroberta-nli, st:intfloat/multilingual-e5-small)
  openai:<모델 이름>   OpenAI 임베딩 API (예: openai:text-embedding-3-small), .env의 OPENAI_API_KEY 사용
  lsa                  TF-IDF를 SVD로 줄인 벡터. 신경망 임베딩이 아님. 모델을 받을 수 없는 환경에서 틀 확인용

실행 예
  python bench/retrieval_bench.py --data sample_data --dense lsa
  python bench/retrieval_bench.py --data sample_data --dense st:jhgan/ko-sroberta-nli openai:text-embedding-3-small
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

K_LIST = (1, 3, 5)
TOP_N = 10


# ----------------------------------------------------------------------------- data
def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------- retrievers
class Retriever:
    name = "base"

    def build(self, ids: list[str], texts: list[str]) -> None: ...

    def scores(self, query: str) -> np.ndarray:
        """문서 순서대로 점수 배열을 돌려준다(클수록 관련)."""
        raise NotImplementedError


class TfidfRetriever(Retriever):
    def __init__(self, analyzer: str):
        self.analyzer = analyzer
        self.name = f"tfidf_{analyzer}"

    def build(self, ids, texts):
        if self.analyzer == "drag":  # drag rag/indexing/embed.py 현재 설정 그대로
            self.vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        elif self.analyzer == "word":
            self.vec = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b")
        else:  # 한국어 조사 문제를 줄이려고 글자 2~4-gram
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.mat = self.vec.fit_transform(texts)  # 행마다 L2 정규화됨

    def scores(self, query):
        return (self.mat @ self.vec.transform([query]).T).toarray().ravel()


def char_bigrams(text: str) -> list[str]:
    toks = []
    for w in text.split():
        toks += [w[i : i + 2] for i in range(max(1, len(w) - 1))]
    return toks


def words(text: str) -> list[str]:
    import re

    return re.findall(r"\w+", text.lower())


class BM25Retriever(Retriever):
    """tok=char2: 글자 2개 단위(한국어용), tok=word: 단어 단위(영어용)"""

    def __init__(self, tok: str = "char2"):
        self.tok = char_bigrams if tok == "char2" else words
        self.name = f"bm25_{tok}"

    def build(self, ids, texts):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([self.tok(t) for t in texts])

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(self.tok(query)), dtype=float)


class DenseRetriever(Retriever):
    """문서 벡터를 만들어 두고 코사인 유사도(정규화한 벡터의 내적)로 찾는다.
    ③에서 이 내적 검색을 FAISS 색인과 pgvector로 바꿔 끼운다."""

    def __init__(self, spec: str, cache_dir: Path):
        self.spec = spec
        self.name = f"dense[{spec}]"
        self.cache_dir = cache_dir

    # -- 인코더
    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        kind, _, model = self.spec.partition(":")
        if kind == "st":
            from sentence_transformers import SentenceTransformer

            if not hasattr(self, "_st"):
                # BENCH_DEVICE=cpu 로 장치 지정 가능(맥 MPS 메모리 부족 대비). 없으면 자동 선택
                self._st = SentenceTransformer(model, device=os.environ.get("BENCH_DEVICE") or None)
            if "e5" in model:  # e5 계열은 접두어가 필요
                texts = [("query: " if is_query else "passage: ") + t for t in texts]
            v = self._st.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v, dtype=np.float32)
        if kind == "openai":
            import requests

            out = []
            for i in range(0, len(texts), 100):
                r = requests.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                    json={"model": model, "input": texts[i : i + 100]},
                    timeout=60,
                )
                r.raise_for_status()
                out += [d["embedding"] for d in r.json()["data"]]
            v = np.asarray(out, dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        if kind == "lsa":
            v = self._svd.transform(self._lsa_vec.transform(texts))
            n = np.linalg.norm(v, axis=1, keepdims=True)
            return (v / np.where(n == 0, 1, n)).astype(np.float32)
        raise ValueError(f"모르는 임베딩 지정: {self.spec}")

    def build(self, ids, texts):
        if self.spec == "lsa":
            from sklearn.decomposition import TruncatedSVD

            self._lsa_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            m = self._lsa_vec.fit_transform(texts)
            self._svd = TruncatedSVD(n_components=min(128, m.shape[0] - 1, m.shape[1] - 1), random_state=0).fit(m)
        key = hashlib.sha1((self.spec + "\n".join(texts)).encode()).hexdigest()[:16]
        cache = self.cache_dir / f"{self.spec.replace('/', '_').replace(':', '_')}_{key}.npy"
        if cache.exists() and self.spec != "lsa":
            self.doc_vecs = np.load(cache)
            self.cached = True
        else:
            self.doc_vecs = self._encode(texts, is_query=False)
            self.cached = False
            if self.spec != "lsa":
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.doc_vecs)

    def scores(self, query):
        q = self._encode([query], is_query=True)[0]
        return self.doc_vecs @ q


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


class HybridRetriever(Retriever):
    """희소(TF-IDF/BM25)와 dense를 섞는다.
    rrf: 두 순위의 역수 합(점수 크기 차이를 신경 쓰지 않아도 됨)
    wsum: 두 점수를 0~1로 맞춘 뒤 alpha*dense + (1-alpha)*sparse"""

    def __init__(self, sparse: Retriever, dense: Retriever, mode: str, alpha: float = 0.5, k: int = 60):
        self.sparse, self.dense, self.mode, self.alpha, self.k = sparse, dense, mode, alpha, k
        tag = f"rrf" if mode == "rrf" else f"wsum{alpha}"
        self.name = f"hybrid_{tag}[{sparse.name}+{dense.name}]"

    def build(self, ids, texts):
        pass  # 이미 만든 두 검색기를 재사용

    def scores(self, query):
        s, d = self.sparse.scores(query), self.dense.scores(query)
        if self.mode == "rrf":
            rs = np.empty_like(s); rs[np.argsort(-s)] = np.arange(1, len(s) + 1)
            rd = np.empty_like(d); rd[np.argsort(-d)] = np.arange(1, len(d) + 1)
            return 1 / (self.k + rs) + 1 / (self.k + rd)
        return self.alpha * minmax(d) + (1 - self.alpha) * minmax(s)


# ----------------------------------------------------------------------------- metrics
def evaluate(ret: Retriever, ids: list[str], queries: list[dict], doc_of: list[str] | None = None) -> dict:
    per_type: dict[str, dict[str, list[float]]] = {}
    lat = []
    for q in queries:
        t0 = time.perf_counter()
        sc = ret.scores(q["query"])
        if doc_of is None:
            top = [ids[i] for i in np.argsort(-sc)[:TOP_N]]
        else:  # 문서 단위 채점: 조각 순위를 문서로 바꾸고 중복 제거
            top = []
            for i in np.argsort(-sc)[: TOP_N * 20]:
                d = doc_of[i]
                if d not in top:
                    top.append(d)
                if len(top) == TOP_N:
                    break
        lat.append((time.perf_counter() - t0) * 1000)
        gold = set(q["gold"])
        m = {f"R@{k}": len(gold & set(top[:k])) / len(gold) for k in K_LIST}
        rank = next((i + 1 for i, d in enumerate(top) if d in gold), None)
        m["MRR"] = 1 / rank if rank else 0.0
        dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(top[:5]) if d in gold)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 5)))
        m["nDCG@5"] = dcg / idcg
        for bucket in ("all", q.get("type", "all")):
            for k, v in m.items():
                per_type.setdefault(bucket, {}).setdefault(k, []).append(v)
    res = {b: {k: statistics.mean(v) for k, v in d.items()} | {"n": len(d["MRR"])} for b, d in per_type.items()}
    lat.sort()
    res["latency_ms"] = {"p50": lat[len(lat) // 2], "p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))]}
    return res


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="corpus.jsonl, queries.jsonl이 있는 폴더")
    ap.add_argument("--dense", nargs="*", default=["lsa"], help="임베딩 모델 지정(여러 개)")
    ap.add_argument("--alpha", type=float, default=0.5, help="wsum 하이브리드의 dense 비중")
    ap.add_argument("--out", default="reports/retrieval_bench")
    ap.add_argument("--skip", nargs="*", default=[], help="뺄 희소 방식 이름(tfidf_drag, tfidf_word, tfidf_char, bm25_char2, bm25_word)")
    ap.add_argument("--warmup", type=int, default=3, help="지연 측정 전 예열 질문 수")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    data = Path(args.data)
    corpus, queries = load_jsonl(data / "corpus.jsonl"), load_jsonl(data / "queries.jsonl")
    ids, texts = [d["id"] for d in corpus], [d["text"] for d in corpus]
    doc_of = [d["doc_id"] for d in corpus] if all("doc_id" in d for d in corpus) else None
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    sparse = [r for r in (TfidfRetriever("drag"), TfidfRetriever("word"), TfidfRetriever("char"), BM25Retriever("char2"), BM25Retriever("word")) if r.name not in args.skip]
    dense = [DenseRetriever(s, out / "emb_cache") for s in args.dense]
    rows = []
    for r in sparse + dense:
        t0 = time.perf_counter(); r.build(ids, texts); build_s = time.perf_counter() - t0
        for q in queries[: args.warmup]:  # 모델 예열(첫 호출 지연이 측정에 섞이지 않게)
            r.scores(q["query"])
        rows.append((r, build_s, evaluate(r, ids, queries, doc_of)))
        print(f"done {r.name} ({build_s:.1f}s)", flush=True)
    best_sparse = next((r for r, _, _ in rows if r.name == "tfidf_char"), None)  # 하이브리드에는 글자 n-gram TF-IDF
    if best_sparse is None:
        best_sparse = TfidfRetriever("char"); best_sparse.build(ids, texts)
    for d in dense:
        for h in (HybridRetriever(best_sparse, d, "rrf"), HybridRetriever(best_sparse, d, "wsum", args.alpha)):
            rows.append((h, 0.0, evaluate(h, ids, queries, doc_of)))

    types = sorted({q.get("type", "all") for q in queries} - {"all"})
    lines = [
        "# 검색 방식 비교 결과",
        "",
        f"- {'조각' if doc_of else '문서'} {len(corpus)}개" + (f" (원문 문서 {len(set(doc_of))}개, 채점은 문서 단위)" if doc_of else "") + f", 질문 {len(queries)}개 ({', '.join(f'{t} {sum(q.get('type')==t for q in queries)}' for t in types)})",
        f"- 임베딩: {', '.join(args.dense)}" + ("  ※ lsa는 신경망 임베딩이 아님(틀 확인용)" if "lsa" in args.dense else ""),
        "- 지연은 예열 뒤 질문 하나를 벡터로 바꾸고 전체 문서와 비교하는 시간(ms). 색인 시간은 문서 전체를 준비하는 시간(초), 캐시를 쓴 경우 0에 가까움.",
        "",
        "## 전체",
        "",
        "| 방식 | R@1 | R@3 | R@5 | MRR | nDCG@5 | 지연 p50 | 지연 p95 | 색인(초) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r, b, res in rows:
        a = res["all"]
        lines.append(
            f"| {r.name} | {a['R@1']:.2f} | {a['R@3']:.2f} | {a['R@5']:.2f} | {a['MRR']:.2f} | {a['nDCG@5']:.2f} "
            f"| {res['latency_ms']['p50']:.2f} | {res['latency_ms']['p95']:.2f} | {b:.2f} |"
        )
    for t in types:
        lines += ["", f"## 질문 종류: {t}", "", "| 방식 | R@1 | R@3 | MRR |", "|---|---|---|---|"]
        for r, _, res in rows:
            a = res[t]
            lines.append(f"| {r.name} | {a['R@1']:.2f} | {a['R@3']:.2f} | {a['MRR']:.2f} |")
    report = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(report, encoding="utf-8")
    (out / "raw.json").write_text(
        json.dumps({r.name: {"build_s": b, **res} for r, b, res in rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
