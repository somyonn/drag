# Baseline k-sweep — 시각화 및 운영 최적점

원본 표: [`baseline_k_sweep_summary.md`](./baseline_k_sweep_summary.md)

- **mean 차트:** `baseline_k_sweep_*_mean.png` · [`baseline_k_sweep_visualization_mean.md`](./baseline_k_sweep_visualization_mean.md)
- **p50 차트:** `baseline_k_sweep_*.png` (suffix 없음)
- 재생성: `python scripts/plot_baseline_k_sweep.py`

---

## median (p50) charts

![Baseline overview (median (p50))](./figures/baseline_k_sweep_overview.png)

![Baseline trend (median (p50))](./figures/baseline_k_sweep_trend.png)

![Baseline trade-off (median (p50))](./figures/baseline_k_sweep_tradeoff.png)

### 운영 최적점 (median (p50))

- **composite† 최적 (floor pass):** (14, 7) — composite†=1.0000, RAG p50=2409ms, judge p50=5.00, faith p50=5.00
- **지연 우선 (floor pass):** (14, 7) — RAG p50=2409ms
- **Pareto:** (14,7)

---

## mean vs p50

| pair | composite (mean) | composite† (p50) |
|------|-----------------:|-----------------:|
| 6:3 | 0.4582 | 0.8082 |
| 10:5 | 0.9212 | 0.6780 |
| 14:7 | 0.6142 | 1.0000 |
| 20:10 | 0.3384 | 0.7826 |
| 25:12 | 0.4074 | 0.4289 |
| 30:15 | 0.4857 | 0.4719 |
| 40:20 | 0.4664 | 0.3500 |

## 결론

1. **mean composite 최적: (10, 5)** — summary `recommended` 와 일치.
2. **p50 composite† 최적: (14, 7)** — typical case·SLA 설명용.
3. (6,3)은 mean floor pass, p50 faith=3.0으로 floor fail.
