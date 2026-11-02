# Baseline k sweep — (retrieval_k, top_k) pairs

> **시각화·운영 최적점:** [`baseline_k_sweep_visualization.md`](./baseline_k_sweep_visualization.md) (p50) · [`baseline_k_sweep_visualization_mean.md`](./baseline_k_sweep_visualization_mean.md) (mean) · `python scripts/plot_baseline_k_sweep.py`

- 질의셋: `data/queries/kb_eval.txt` (10문항/조합)
- rerank: `mmr`
- 생성 LLM: `gpt-4.1-mini` · 심판: `gpt-4.1` · `cloud`
- composite = 0.35×quality_norm + 0.65×latency_norm (latency = retrieval + generation mean)
- 품질 하한: faithfulness_mean ≥ 3.5
- **p50 표·차트:** [`baseline_k_sweep_visualization.md`](./baseline_k_sweep_visualization.md) · `python scripts/plot_baseline_k_sweep.py`

pairs: `6:3,10:5,14:7,20:10,25:12,30:15,40:20`. wall clock **286.2s**.

원본: `runs/baseline_k_sweep_report.json`

μ = mean, σ = std, p50 = median.

### 지연 (ms)

| retrieval_k | top_k | retr μ | retr σ | retr p50 | gen μ | gen σ | gen p50 | rag μ | rag σ | rag p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 3 | 18.15 | 5.62 | 17.98 | 3095.70 | 1547.14 | 2508.71 | 3113.84 | 1548.15 | 2525.45 |
| 10 | 5 | 24.39 | 11.98 | 17.84 | 2495.31 | 515.51 | 2734.01 | 2519.70 | 507.78 | 2751.09 |
| 14 | 7 | 23.92 | 11.96 | 20.53 | 2979.05 | 1654.96 | 2368.22 | 3002.97 | 1653.23 | 2409.02 |
| 20 | 10 | 31.41 | 16.97 | 21.89 | 3355.07 | 1870.27 | 2672.12 | 3386.47 | 1862.78 | 2691.14 |
| 25 | 12 | 46.43 | 56.48 | 26.06 | 3209.03 | 1153.86 | 3126.97 | 3255.47 | 1187.76 | 3150.06 |
| 30 | 15 | 34.82 | 10.45 | 31.95 | 3135.74 | 1078.64 | 3045.24 | 3170.56 | 1079.71 | 3094.25 |
| 40 | 20 | 41.94 | 13.55 | 38.99 | 3150.42 | 1036.46 | 3212.17 | 3192.35 | 1042.41 | 3252.45 |

### Judge (1–5) + composite

| retrieval_k | top_k | rel μ | faith μ | corr μ | judge μ | composite | floor |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6 | 3 | 4.60 | 3.50 | 3.60 | 3.90 | 0.4582 | pass |
| 10 | 5 | 4.60 | 3.80 | 3.90 | 4.10 | 0.9212 ** | pass |
| 14 | 7 | 5.00 | 4.60 | 4.60 | 4.73 | 0.6142 | pass |
| 20 | 10 | 4.90 | 4.90 | 4.80 | 4.87 | 0.3384 | pass |
| 25 | 12 | 4.80 | 4.40 | 4.40 | 4.53 | 0.4074 | pass |
| 30 | 15 | 4.80 | 4.70 | 4.60 | 4.70 | 0.4857 | pass |
| 40 | 20 | 4.90 | 4.50 | 4.60 | 4.67 | 0.4664 | pass |

**추천:** `(10, 5)` (composite = 0.9212)
