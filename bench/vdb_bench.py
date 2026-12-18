"""⑦ 벡터 DB 비교: 같은 벡터, 같은 권한 조건으로 FAISS / Chroma / LanceDB / Milvus Lite (+ 맥에서 Qdrant, pgvector)를 잰다.

면접 질문 "FAISS, Chroma 말고는?"에 답하려면 '검색 속도'보다 '권한 조건을 검색과 같이 걸 수 있나'가 중요하다.
그래서 조각마다 지점 번호(branch 0~99)를 붙이고 세 가지로 검색한다.
  - 조건 없음
  - branch == 7        (전체의 약 1%: 한 지점 직원이 자기 지점 문서만)
  - branch < 20        (약 20%)
정답은 조건에 맞는 벡터만 놓고 전수 탐색한 상위 10개. recall@10과 '10개를 다 돌려줬나'를 같이 본다.

벡터
  --emb 경로.npy  : 맥의 실제 임베딩 캐시(예: reports/retrieval_bench_drag/emb_cache/st_BAAI_bge-small-en-v1.5_*.npy)
  없으면           : 군집이 있는 합성 벡터(클라우드에서 틀 확인용, 숫자 인용 금지)

실행
  python bench/vdb_bench.py --out reports/vdb_bench                         # 합성
  python bench/vdb_bench.py --emb <npy> --out reports/vdb_bench_bge          # 실제
  QDRANT_URL=http://localhost:6333 python bench/vdb_bench.py --emb <npy> ... # Qdrant 서버(Docker)도 포함
  PG_DSN=postgresql://... 도 주면 pgvector 포함
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

K = 10
FILTERS = {"없음": None, "branch==7 (1%)": ("eq", 7), "branch<20 (20%)": ("lt", 20)}


def synth(n=37330, d=384, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(200, d)).astype(np.float32)
    X = centers[rng.integers(0, 200, n)] + 0.6 * rng.normal(size=(n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def mask_of(branch, f):
    if f is None:
        return np.ones(len(branch), bool)
    op, v = f
    return branch == v if op == "eq" else branch < v


def truth(X, Q, branch):
    out = {}
    for name, f in FILTERS.items():
        m = mask_of(branch, f)
        idx = np.where(m)[0]
        S = Q @ X[idx].T
        top = np.argsort(-S, axis=1)[:, :K]
        out[name] = [set(idx[t].tolist()) for t in top]
    return out


def run_queries(search, Q, gt):
    rows = {}
    for name, f in FILTERS.items():
        lat, rec, cnt = [], [], []
        for i in range(len(Q)):
            t = time.perf_counter()
            ids = search(Q[i], f)
            lat.append((time.perf_counter() - t) * 1000)
            ids = [int(x) for x in ids][:K]
            cnt.append(len(ids))
            rec.append(len(set(ids) & gt[name][i]) / K)
        rows[name] = {"p50": statistics.median(lat), "p95": sorted(lat)[int(len(lat) * 0.95)], "recall": statistics.mean(rec), "full": statistics.mean(c == K for c in cnt)}
    return rows


# ---------------------------------------------------------------- 엔진들
def eng_faiss(X, branch, tmp):
    import faiss
    faiss.omp_set_num_threads(1)
    t = time.perf_counter()
    h = faiss.IndexHNSWFlat(X.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = 80
    h.add(X)
    build = time.perf_counter() - t
    h.hnsw.efSearch = 64
    sel_cache = {}

    def post10(q, f):  # 흔한 방식: 먼저 10개 찾고 조건으로 거름
        _, I = h.search(q[None], K)
        m = mask_of(branch, f)
        return [i for i in I[0] if i >= 0 and m[i]]

    def post100(q, f):  # 넉넉히 100개 찾고 거름
        _, I = h.search(q[None], 100)
        m = mask_of(branch, f)
        return [i for i in I[0] if i >= 0 and m[i]][:K]

    def selector(q, f):  # FAISS의 ID 선택자: 검색 중에 조건 밖 벡터를 건너뜀
        if f is None:
            _, I = h.search(q[None], K)
            return [i for i in I[0] if i >= 0]
        if f not in sel_cache:
            sel_cache[f] = faiss.IDSelectorBatch(np.where(mask_of(branch, f))[0].astype("int64"))
        p = faiss.SearchParametersHNSW(sel=sel_cache[f], efSearch=64)
        _, I = h.search(q[None], K, params=p)
        return [i for i in I[0] if i >= 0]

    size = faiss.serialize_index(h).nbytes / 1e6
    return [("FAISS HNSW + 검색 뒤 거르기(10개)", post10, build, size), ("FAISS HNSW + 검색 뒤 거르기(100개)", post100, build, size), ("FAISS HNSW + ID 선택자", selector, build, size)]


def eng_chroma(X, branch, tmp):
    import chromadb
    path = os.path.join(tmp, "chroma")
    cli = chromadb.PersistentClient(path=path)
    t = time.perf_counter()
    col = cli.create_collection("bench", metadata={"hnsw:space": "ip"})
    B = 5000
    for s in range(0, len(X), B):
        col.add(ids=[str(i) for i in range(s, min(s + B, len(X)))], embeddings=X[s:s + B].tolist(), metadatas=[{"branch": int(b)} for b in branch[s:s + B]])
    build = time.perf_counter() - t

    def where(f):
        if f is None:
            return None
        op, v = f
        return {"branch": {"$eq": v}} if op == "eq" else {"branch": {"$lt": v}}

    def search(q, f):
        r = col.query(query_embeddings=[q.tolist()], n_results=K, where=where(f))
        return [int(i) for i in r["ids"][0]]

    return [("Chroma (HNSW, where 조건)", search, build, _du(path))]


def eng_lancedb(X, branch, tmp):
    import lancedb
    import pyarrow as pa
    path = os.path.join(tmp, "lance")
    db = lancedb.connect(path)
    d = X.shape[1]
    t = time.perf_counter()
    tbl = db.create_table("t", pa.table({"id": np.arange(len(X)), "branch": branch.astype("int32"), "vector": pa.FixedSizeListArray.from_arrays(pa.array(X.ravel()), d)}))
    build_flat = time.perf_counter() - t

    def mk(tb):
        def search(q, f):
            s = tb.search(q).metric("dot").limit(K)
            if f is not None:
                op, v = f
                s = s.where(f"branch = {v}" if op == "eq" else f"branch < {v}", prefilter=True)
            return s.to_arrow()["id"].to_pylist()
        return search

    return [("LanceDB (색인 없음 = 전수, where 조건)", mk(tbl), build_flat, _du(path))]


def eng_lancedb_index(X, branch, tmp):
    import lancedb
    import pyarrow as pa
    path = os.path.join(tmp, "lance_idx")
    db = lancedb.connect(path)
    d = X.shape[1]
    t = time.perf_counter()
    tbl = db.create_table("t", pa.table({"id": np.arange(len(X)), "branch": branch.astype("int32"), "vector": pa.FixedSizeListArray.from_arrays(pa.array(X.ravel()), d)}))
    tbl.create_index(metric="dot", index_type="IVF_HNSW_SQ", vector_column_name="vector")
    tbl.create_scalar_index("branch")
    build = time.perf_counter() - t

    def search(q, f):
        s = tbl.search(q).metric("dot").limit(K)
        if f is not None:
            op, v = f
            s = s.where(f"branch = {v}" if op == "eq" else f"branch < {v}", prefilter=True)
        return s.to_arrow()["id"].to_pylist()

    return [("LanceDB (IVF_HNSW_SQ 색인, where 조건)", search, build, _du(path))]


def eng_milvus(X, branch, tmp):
    from pymilvus import MilvusClient
    path = os.path.join(tmp, "milvus.db")
    cli = MilvusClient(path)
    t = time.perf_counter()
    cli.create_collection("c", dimension=X.shape[1], metric_type="IP", auto_id=False)
    B = 5000
    for s in range(0, len(X), B):
        cli.insert("c", [{"id": i, "vector": X[i].tolist(), "branch": int(branch[i])} for i in range(s, min(s + B, len(X)))])
    cli.flush("c")  # 넣은 데이터를 색인된 묶음으로 확정
    cli.load_collection("c")
    build = time.perf_counter() - t

    def search(q, f):
        flt = "" if f is None else (f"branch == {f[1]}" if f[0] == "eq" else f"branch < {f[1]}")
        r = cli.search("c", data=[q.tolist()], limit=K, filter=flt)
        return [h["id"] for h in r[0]]

    return [("Milvus Lite (내장 시험판, AUTOINDEX, filter 조건)", search, build, _du(path))]


def eng_qdrant(X, branch, tmp):
    url = os.environ.get("QDRANT_URL")
    if not url:
        return []
    from qdrant_client import QdrantClient, models
    cli = QdrantClient(url=url, timeout=120)
    if cli.collection_exists("bench"):
        cli.delete_collection("bench")
    t = time.perf_counter()
    cli.create_collection("bench", vectors_config=models.VectorParams(size=X.shape[1], distance=models.Distance.DOT),
                          hnsw_config=models.HnswConfigDiff(m=32, ef_construct=80))
    cli.create_payload_index("bench", field_name="branch", field_schema=models.PayloadSchemaType.INTEGER)
    B = 2000
    for s in range(0, len(X), B):
        cli.upsert("bench", points=models.Batch(ids=list(range(s, min(s + B, len(X)))), vectors=X[s:s + B].tolist(), payloads=[{"branch": int(b)} for b in branch[s:s + B]]))
    while cli.get_collection("bench").status != models.CollectionStatus.GREEN:
        time.sleep(0.5)
    build = time.perf_counter() - t

    def search(q, f):
        flt = None
        if f is not None:
            rng = models.MatchValue(value=f[1]) if f[0] == "eq" else None
            cond = models.FieldCondition(key="branch", match=rng) if rng else models.FieldCondition(key="branch", range=models.Range(lt=f[1]))
            flt = models.Filter(must=[cond])
        r = cli.query_points("bench", query=q.tolist(), limit=K, query_filter=flt, search_params=models.SearchParams(hnsw_ef=64))
        return [p.id for p in r.points]

    return [("Qdrant 서버 (HNSW, payload 조건)", search, build, float("nan"))]


def eng_pgvector(X, branch, tmp):
    dsn = os.environ.get("PG_DSN")
    if not dsn:
        return []
    import psycopg
    conn = psycopg.connect(dsn, autocommit=True)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("DROP TABLE IF EXISTS vdb_bench")
    cur.execute(f"CREATE TABLE vdb_bench (id int primary key, branch int, v vector({X.shape[1]}))")
    t = time.perf_counter()
    with cur.copy("COPY vdb_bench (id, branch, v) FROM STDIN") as cp:
        for i in range(len(X)):
            cp.write_row((i, int(branch[i]), "[" + ",".join(f"{x:.6f}" for x in X[i]) + "]"))
    cur.execute("CREATE INDEX ON vdb_bench USING hnsw (v vector_ip_ops) WITH (m=16, ef_construction=64)")
    cur.execute("CREATE INDEX ON vdb_bench (branch)")
    build = time.perf_counter() - t
    cur.execute("SET hnsw.ef_search = 64")
    try:
        cur.execute("SET hnsw.iterative_scan = relaxed_order")  # pgvector 0.8+: 조건 때문에 결과가 모자라면 더 찾음
        it = True
    except Exception:
        it = False

    def search(q, f):
        lit = "[" + ",".join(f"{x:.6f}" for x in q) + "]"
        w = "" if f is None else (f"WHERE branch = {f[1]}" if f[0] == "eq" else f"WHERE branch < {f[1]}")
        cur.execute(f"SELECT id FROM vdb_bench {w} ORDER BY v <#> %s::vector LIMIT {K}", (lit,))
        return [r[0] for r in cur.fetchall()]

    return [(f"pgvector (HNSW, SQL WHERE{', iterative scan' if it else ''})", search, build, float("nan"))]


def _du(p):
    tot = 0
    for root, _, files in os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), [], [os.path.basename(p)])]:
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e6


ENGINES = {"faiss": eng_faiss, "chroma": eng_chroma, "lancedb": eng_lancedb, "lancedb_index": eng_lancedb_index, "milvus": eng_milvus, "qdrant": eng_qdrant, "pgvector": eng_pgvector}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    ap.add_argument("--n-queries", type=int, default=200)
    ap.add_argument("--engines", nargs="*", default=list(ENGINES))
    ap.add_argument("--out", default="reports/vdb_bench")
    a = ap.parse_args()
    X = np.load(a.emb).astype(np.float32) if a.emb else synth()
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(42)
    branch = rng.integers(0, 100, len(X))
    qi = rng.choice(len(X), a.n_queries, replace=False)
    Q = X[qi] + rng.normal(scale=0.02, size=(a.n_queries, X.shape[1])).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    gt = truth(X, Q, branch)
    tmp = tempfile.mkdtemp(prefix="vdb_")
    res = []
    try:
        for e in a.engines:
            try:
                for name, fn, build, size in ENGINES[e](X, branch, tmp):
                    fn(Q[0], None)
                    res.append((name, build, size, run_queries(fn, Q, gt)))
                    print("done", name, flush=True)
            except Exception as ex:  # 한 엔진이 실패해도 나머지는 잰다
                print(f"[skip] {e}: {type(ex).__name__}: {ex}", flush=True)
                res.append((f"{e} (실패: {type(ex).__name__})", float("nan"), float("nan"), None))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    src = f"실제 임베딩 {Path(a.emb).name}" if a.emb else "합성 벡터(틀 확인용, 숫자 인용 금지)"
    L = ["# ⑦ 벡터 DB 비교 (권한 조건 포함)", "", f"- 벡터 {len(X):,}개 × {X.shape[1]}차원, {src}. 질문 {a.n_queries}개, 상위 {K}개.",
         "- 조각마다 지점 번호 0~99를 붙여 '내 지점 문서만'(1%)과 '20개 지점'(20%) 조건으로 검색. 정답은 조건에 맞는 것만 전수 탐색한 결과.",
         "- 지연은 한 질문씩(같은 프로세스 또는 로컬 서버 왕복 포함). '10개 다 줌'은 상위 10개를 다 채워 돌려준 질문 비율.", "",
         "| 방법 | 넣고 색인(초) | 크기(MB) | 조건 | 지연 p50(ms) | p95(ms) | recall@10 | 10개 다 줌 |", "|---|---|---|---|---|---|---|---|"]
    for name, build, size, rows in res:
        if rows is None:
            L.append(f"| {name} | - | - | - | - | - | - | - |")
            continue
        for fname, r in rows.items():
            L.append(f"| {name} | {build:.1f} | {size:.0f} | {fname} | {r['p50']:.2f} | {r['p95']:.2f} | {r['recall']:.3f} | {r['full']:.2f} |")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
