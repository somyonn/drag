"""② 대용량 측정: 벡터 수를 3.7만 → 10만 → 30만 → 100만으로 늘리며 색인별 시간, 메모리, 정확도를 잰다.

실제 drag 조각은 37,330개뿐이라, 그 이상은 실제 벡터를 바탕으로 만든 합성 벡터로 채운다.
  합성 벡터 = 정규화(실제 벡터 a + 0.5 * (실제 벡터 b - a) * u + 작은 잡음), u는 0~1 무작위
  → 실제 벡터들 사이 공간에 놓인 점들. 분포가 실제와 완전히 같지는 않으므로 "규모가 커질 때의 경향"을 보는 용도.
정답률(R@1)이 아니라 검색 엔진 자체의 성질(시간, 메모리, 전수 탐색 대비 recall@10)을 본다.

측정
  - 색인 만드는 시간(모든 코어 사용), 색인 크기
  - 질문 1개 검색 지연 p50/p95 (스레드 1개, 실서비스 한 요청 기준)
  - 처리량 QPS (질문 1,000개를 한 번에, 모든 코어)
  - recall@10 vs Flat (질문 300개: 실제 벡터에 잡음을 넣은 것)
  - 임베딩 비용 추정: ①에서 잰 조각당 임베딩 시간으로 N개 문서를 처음 임베딩하는 데 걸릴 시간

실행 예
  python bench/scale_bench.py --cache reports/retrieval_bench_drag/emb_cache --model st:BAAI/bge-small-en-v1.5 \
      --sizes 37330 100000 300000 1000000 --out reports/scale_bench_bge
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import statistics
import time
from pathlib import Path

import faiss
import numpy as np

K = 10


def synth(X: np.ndarray, n_total: int, seed: int = 0) -> np.ndarray:
    n0, d = X.shape
    if n_total <= n0:
        return X[:n_total].copy()
    rng = np.random.default_rng(seed)
    out = np.empty((n_total, d), dtype=np.float32)
    out[:n0] = X
    step = 100_000
    for s in range(n0, n_total, step):
        m = min(step, n_total - s)
        a = X[rng.integers(0, n0, m)]
        b = X[rng.integers(0, n0, m)]
        u = rng.random((m, 1), dtype=np.float32)
        v = a + 0.5 * (b - a) * u + rng.normal(scale=0.02, size=(m, d)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        out[s : s + m] = v
    return out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if r > 1e7 else r / 1e3  # macOS는 바이트, 리눅스는 KB


def bench_index(name, index, X, Q, truth, params, ncores):
    faiss.omp_set_num_threads(ncores)
    t0 = time.perf_counter()
    if not index.is_trained:
        ntrain = min(len(X), max(100_000, 50 * getattr(index, "nlist", 0)))
        index.train(X[np.random.default_rng(1).choice(len(X), ntrain, replace=False)] if ntrain < len(X) else X)
    index.add(X)
    build = time.perf_counter() - t0
    size = int(faiss.serialize_index(index).nbytes) / 1e6
    rows = []
    for p in params:
        if "nprobe" in p:
            index.nprobe = p["nprobe"]
        if "efSearch" in p:
            index.hnsw.efSearch = p["efSearch"]
        faiss.omp_set_num_threads(1)
        lat, got = [], []
        for i in range(len(Q)):
            t = time.perf_counter()
            _, I = index.search(Q[i : i + 1], K)
            lat.append((time.perf_counter() - t) * 1000)
            got.append(I[0])
        recall = statistics.mean(len(set(a) & set(b)) / K for a, b in zip(got, truth)) if truth is not None else 1.0
        faiss.omp_set_num_threads(ncores)
        Qb = np.repeat(Q, max(1, 1000 // len(Q)) + 1, axis=0)[:1000]
        t = time.perf_counter()
        index.search(Qb, K)
        qps = len(Qb) / (time.perf_counter() - t)
        tag = " ".join(f"{k}={v}" for k, v in p.items())
        rows.append({"index": f"{name} {tag}".strip(), "build_s": build, "size_mb": size, "p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "qps": qps, "recall10": recall})
        print(f"  done {rows[-1]['index']}", flush=True)
    return rows, [np.asarray(g) for g in got]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default="st:BAAI/bge-small-en-v1.5")
    ap.add_argument("--sizes", nargs="*", type=int, default=[37330, 100000, 300000, 1000000])
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--embed-sec-per-chunk", type=float, default=None, help="①에서 잰 조각당 임베딩 시간(초). 없으면 표에서 뺌")
    ap.add_argument("--skip-hnsw-over", type=int, default=2_000_000)
    ap.add_argument("--out", default="reports/scale_bench")
    args = ap.parse_args()

    prefix = args.model.replace("/", "_").replace(":", "_")
    files = sorted(glob.glob(os.path.join(args.cache, f"{prefix}_*.npy")))
    if not files:
        raise SystemExit(f"캐시 없음: {prefix}_*.npy")
    X0 = np.load(files[-1]).astype(np.float32)
    d = X0.shape[1]
    ncores = os.cpu_count() or 4
    rng = np.random.default_rng(42)
    qi = rng.choice(len(X0), args.n_queries, replace=False)
    Q = X0[qi] + rng.normal(scale=0.02, size=(args.n_queries, d)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    all_rows = []
    for n in args.sizes:
        print(f"N={n}", flush=True)
        X = synth(X0, n)
        flat_rows, truth = bench_index("Flat", faiss.IndexFlatIP(d), X, Q, None, [{}], ncores)
        rows = flat_rows
        nlist = int(4 * np.sqrt(n))
        r, _ = bench_index(f"IVF(nlist={nlist})", faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT), X, Q, truth, [{"nprobe": 8}, {"nprobe": 32}], ncores)
        rows += r
        if n <= args.skip_hnsw_over:
            h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            h.hnsw.efConstruction = 80
            r, _ = bench_index("HNSW(M=32)", h, X, Q, truth, [{"efSearch": 32}, {"efSearch": 128}], ncores)
            rows += r
        m = 48 if d % 48 == 0 else 32
        r, _ = bench_index(f"IVF-PQ(nlist={nlist},m={m})", faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT), X, Q, truth, [{"nprobe": 32}], ncores)
        rows += r
        for row in rows:
            row["N"] = n
            row["synthetic"] = max(0, n - len(X0))
        all_rows += rows
        del X

    lines = [
        "# 대용량 측정 결과 (②)",
        "",
        f"- 임베딩 {args.model} ({d}차원), 실제 벡터 {len(X0)}개 + 그 이상은 실제 벡터 사이의 합성 벡터",
        f"- 코어 {ncores}개. 지연은 스레드 1개로 질문 1개씩, QPS는 질문 1,000개를 모든 코어로 한 번에",
        f"- recall@10은 같은 N의 Flat(전수 탐색) 결과 대비, 질문 {args.n_queries}개",
        f"- 프로세스 최대 메모리 {rss_mb():.0f}MB",
        "",
        "| N | 색인 | 만드는 시간(초) | 크기(MB) | 지연 p50(ms) | 지연 p95(ms) | QPS | recall@10 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in all_rows:
        lines.append(f"| {r['N']:,} | {r['index']} | {r['build_s']:.1f} | {r['size_mb']:.0f} | {r['p50']:.3f} | {r['p95']:.3f} | {r['qps']:.0f} | {r['recall10']:.3f} |")
    if args.embed_sec_per_chunk:
        lines += ["", "## 처음 임베딩하는 데 걸릴 시간 추정(①의 실측 속도 기준, 이 맥 한 대)", "", "| N | 예상 시간 |", "|---|---|"]
        for n in args.sizes:
            s = n * args.embed_sec_per_chunk
            lines.append(f"| {n:,} | {s/60:.0f}분 ({s/3600:.1f}시간) |")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rep = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(rep, encoding="utf-8")
    (out / "raw.json").write_text(json.dumps(all_rows, indent=1), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
