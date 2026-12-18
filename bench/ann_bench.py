"""③ 벡터 색인 비교: FAISS Flat / IVF / HNSW / IVF-PQ (+ 있으면 pgvector).

①에서 만든 문서 임베딩 캐시(emb_cache/*.npy)를 그대로 쓴다. 다시 임베딩하지 않는다.
비교 항목
  - 색인 만드는 시간, 색인 크기(메모리)
  - 질문 1개당 검색 지연(p50, p95)
  - recall@10 vs Flat: 전수 탐색(Flat)이 찾은 상위 10개 중 몇 개를 같이 찾았는지(근사 검색이 얼마나 놓치나)
  - 실제 정답률 R@1, R@5(문서 단위): 90개 평가 질문 기준

질문 벡터
  - 평가 질문 90개: --model로 같은 임베딩 모델을 불러 인코딩(로컬 모델 권장, 몇 초)
  - recall 측정용: 문서 벡터 중 1,000개를 무작위로 뽑아 질문처럼 씀(색인 품질만 보는 표준 방법)

pgvector: 환경변수 PG_DSN(예: postgresql://localhost/bench)이 있고 psycopg가 있으면 같은 벡터로 HNSW 색인을 만들어 비교. 없으면 건너뜀.

실행 예
  python bench/ann_bench.py --data bench_data/drag_official --cache reports/retrieval_bench_drag/emb_cache \
      --model st:BAAI/bge-small-en-v1.5 --out reports/ann_bench_drag
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
# faiss는 main()에서 늦게 불러온다. 맥에서 torch(sentence-transformers)와 faiss가 각자 OpenMP(libomp)를
# 들고 와 한 프로세스에 둘이 올라가면 OMP 오류로 강제 종료되므로, 질문 인코딩은 별도 프로세스에서 한다.
faiss = None

K = 10


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def encode_queries(spec: str, texts: list[str]) -> np.ndarray:
    """질문 인코딩을 별도 파이썬 프로세스에서 실행(faiss와 torch를 한 프로세스에 같이 올리지 않음)."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        qin, qout = os.path.join(td, "q.json"), os.path.join(td, "q.npy")
        json.dump({"spec": spec, "texts": texts}, open(qin, "w", encoding="utf-8"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--_encode", qin, qout], check=True)
        return np.load(qout)


def _encode_in_child(spec: str, texts: list[str]) -> np.ndarray:
    kind, _, model = spec.partition(":")
    if kind == "st":
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(model, device=os.environ.get("BENCH_DEVICE"))
        if "e5" in model:
            texts = ["query: " + t for t in texts]
        return np.asarray(st.encode(texts, normalize_embeddings=True), dtype=np.float32)
    if kind == "openai":
        import requests

        r = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={"model": model, "input": texts},
            timeout=60,
        )
        r.raise_for_status()
        v = np.asarray([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    raise ValueError(spec)


def index_bytes(index) -> int:
    return int(faiss.serialize_index(index).nbytes)


def search_each(index, Q: np.ndarray, k: int) -> tuple[np.ndarray, list[float]]:
    """실서비스처럼 질문을 하나씩 보내 지연을 잰다."""
    out = np.empty((len(Q), k), dtype=np.int64)
    lat = []
    for i in range(len(Q)):
        t0 = time.perf_counter()
        _, I = index.search(Q[i : i + 1], k)
        lat.append((time.perf_counter() - t0) * 1000)
        out[i] = I[0]
    return out, lat


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def doc_metrics(I: np.ndarray, doc_of: list[str], queries: list[dict]) -> dict:
    r1, r5 = [], []
    for row, q in zip(I, queries):
        docs = []
        for i in row:
            if i < 0:
                continue
            d = doc_of[i]
            if d not in docs:
                docs.append(d)
        gold = set(q["gold"])
        r1.append(len(gold & set(docs[:1])) / len(gold))
        r5.append(len(gold & set(docs[:5])) / len(gold))
    return {"R@1": statistics.mean(r1), "R@5": statistics.mean(r5)}


def main() -> None:
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "--_encode":  # 자식 프로세스: 질문만 인코딩하고 끝
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        job = json.load(open(sys.argv[2], encoding="utf-8"))
        np.save(sys.argv[3], _encode_in_child(job["spec"], job["texts"]))
        return
    global faiss
    import faiss as _faiss

    faiss = _faiss

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True, help="①의 emb_cache 폴더")
    ap.add_argument("--model", default="st:BAAI/bge-small-en-v1.5", help="①에서 쓴 임베딩 지정과 같은 이름")
    ap.add_argument("--out", default="reports/ann_bench")
    ap.add_argument("--n-probe-queries", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1, help="FAISS 스레드 수(1이면 질문 1개 지연을 공정하게 잼)")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    faiss.omp_set_num_threads(args.threads)

    data = Path(args.data)
    corpus = load_jsonl(data / "corpus.jsonl")
    queries = load_jsonl(data / "queries.jsonl")
    doc_of = [c["doc_id"] for c in corpus]
    prefix = args.model.replace("/", "_").replace(":", "_")
    files = sorted(glob.glob(os.path.join(args.cache, f"{prefix}_*.npy")))
    if not files:
        raise SystemExit(f"캐시 없음: {args.cache}/{prefix}_*.npy (①을 먼저 이 모델로 돌려야 함)")
    X = np.ascontiguousarray(np.load(files[-1]).astype(np.float32))
    assert len(X) == len(corpus), "캐시 벡터 수와 조각 수가 다름"
    n, dim = X.shape
    print(f"벡터 {n}개, {dim}차원, 캐시 {files[-1]}")

    Qeval = encode_queries(args.model, [q["query"] for q in queries])
    rng = random.Random(0)
    probe_ids = rng.sample(range(n), min(args.n_probe_queries, n))
    Qprobe = X[probe_ids]

    nlist = int(4 * np.sqrt(n))  # 흔히 쓰는 기준: 4*sqrt(N)
    m_pq = 48 if dim % 48 == 0 else (32 if dim % 32 == 0 else 16)
    configs = [
        ("Flat (전수 탐색, drag 현재와 같은 방식)", lambda: faiss.IndexFlatIP(dim), {}),
    ]
    for nprobe in (1, 8, 32):
        configs.append((f"IVF-Flat nlist={nlist} nprobe={nprobe}", lambda: faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT), {"nprobe": nprobe}))
    for ef in (16, 64, 256):
        configs.append((f"HNSW M=32 efSearch={ef}", lambda: faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT), {"efSearch": ef}))
    configs.append((f"IVF-PQ nlist={nlist} m={m_pq} nprobe=32 (압축)", lambda: faiss.IndexIVFPQ(faiss.IndexFlatIP(dim), dim, nlist, m_pq, 8, faiss.METRIC_INNER_PRODUCT), {"nprobe": 32}))

    rows = []
    built: dict[str, tuple] = {}
    truth_probe = None
    for name, make, params in configs:
        family = name.split(" ")[0] + ("PQ" if "PQ" in name else "")
        if family in built:  # 같은 색인을 검색 파라미터만 바꿔 재사용
            index, build_s, size = built[family]
        else:
            index = make()
            if hasattr(index, "hnsw"):
                index.hnsw.efConstruction = 80
            t0 = time.perf_counter()
            if not index.is_trained:
                index.train(X)
            index.add(X)
            build_s = time.perf_counter() - t0
            size = index_bytes(index)
            built[family] = (index, build_s, size)
        if "nprobe" in params:
            index.nprobe = params["nprobe"]
        if "efSearch" in params:
            index.hnsw.efSearch = params["efSearch"]
        Ip, lat = search_each(index, Qprobe, K)
        if truth_probe is None:
            truth_probe = Ip
        recall = statistics.mean(len(set(a) & set(b)) / K for a, b in zip(Ip, truth_probe))
        Ie, _ = search_each(index, Qeval, K * 5)
        m = doc_metrics(Ie, doc_of, queries)
        rows.append({"name": name, "build_s": build_s, "size_mb": size / 1e6, "p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "recall10": recall, **m})
        print(f"done {name}", flush=True)

    # pgvector (선택)
    dsn = os.environ.get("PG_DSN")
    pg_note = "PG_DSN이 없어 건너뜀"
    if dsn:
        try:
            rows += pgvector_bench(dsn, X, Qprobe, Qeval, truth_probe, doc_of, queries)
            pg_note = "실행함"
        except Exception as e:  # 설치 문제 등
            pg_note = f"실패: {type(e).__name__}: {e}"

    lines = [
        "# 벡터 색인 비교 결과 (③)",
        "",
        f"- 벡터 {n}개, {dim}차원 ({args.model}), FAISS 스레드 {args.threads}개",
        f"- recall@10은 문서 벡터 {len(probe_ids)}개를 질문으로 써서 Flat 결과와 비교. R@1, R@5는 평가 질문 {len(queries)}개의 문서 단위 정답률",
        f"- pgvector: {pg_note}",
        "",
        "| 색인 | 만드는 시간(초) | 크기(MB) | 지연 p50(ms) | 지연 p95(ms) | recall@10 vs Flat | R@1 | R@5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['name']} | {r['build_s']:.2f} | {r['size_mb']:.1f} | {r['p50']:.3f} | {r['p95']:.3f} | {r['recall10']:.3f} | {r['R@1']:.2f} | {r['R@5']:.2f} |")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rep = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(rep, encoding="utf-8")
    (out / "raw.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(rep)


def pgvector_bench(dsn, X, Qprobe, Qeval, truth_probe, doc_of, queries) -> list[dict]:
    import psycopg

    dim = X.shape[1]
    rows = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("DROP TABLE IF EXISTS bench_chunks")
        cur.execute(f"CREATE TABLE bench_chunks (id int PRIMARY KEY, emb vector({dim}))")
        t0 = time.perf_counter()
        with cur.copy("COPY bench_chunks (id, emb) FROM STDIN") as cp:
            for i, v in enumerate(X):
                cp.write_row((i, "[" + ",".join(f"{x:.6f}" for x in v) + "]"))
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        cur.execute("CREATE INDEX bench_hnsw ON bench_chunks USING hnsw (emb vector_ip_ops) WITH (m = 16, ef_construction = 64)")
        build_s = time.perf_counter() - t0
        cur.execute("SELECT pg_relation_size('bench_hnsw')")
        size = cur.fetchone()[0]
        for ef in (40, 100):
            cur.execute(f"SET hnsw.ef_search = {ef}")

            def run(Q, k):
                out, lat = [], []
                for q in Q:
                    lit = "[" + ",".join(f"{x:.6f}" for x in q) + "]"
                    t = time.perf_counter()
                    cur.execute("SELECT id FROM bench_chunks ORDER BY emb <#> %s::vector LIMIT %s", (lit, k))
                    ids = [r[0] for r in cur.fetchall()]
                    lat.append((time.perf_counter() - t) * 1000)
                    out.append(ids + [-1] * (k - len(ids)))
                return np.asarray(out), lat

            Ip, lat = run(Qprobe, K)
            recall = statistics.mean(len(set(a) & set(b)) / K for a, b in zip(Ip, truth_probe))
            Ie, _ = run(Qeval, K * 5)
            rows.append({"name": f"pgvector HNSW m=16 ef_search={ef} (적재 {load_s:.0f}초 별도)", "build_s": build_s, "size_mb": size / 1e6,
                         "p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "recall10": recall, **doc_metrics(Ie, doc_of, queries)})
        cur.execute("DROP TABLE bench_chunks")
    return rows


if __name__ == "__main__":
    main()
