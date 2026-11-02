# Baseline k-sweep — 시각화 (mean)

원본 표: [`baseline_k_sweep_summary.md`](./baseline_k_sweep_summary.md)

- **집계: mean** — latency·judge·composite 모두 평균 기준 (summary 표와 동일)
- composite = 0.35×quality_norm + 0.65×latency_norm
- 품질 하한: faithfulness **mean** ≥ 3.5
- 그래프: `python scripts/plot_baseline_k_sweep.py` → `reports/figures/baseline_k_sweep_*_mean.png`

---

## Overview (7 pairs)

![Baseline overview (mean)](./figures/baseline_k_sweep_overview_mean.png)

![Baseline trend (mean)](./figures/baseline_k_sweep_trend_mean.png)

![Baseline trade-off (mean)](./figures/baseline_k_sweep_tradeoff_mean.png)

### 관찰 (mean)

| 패턴 | 설명 |
|------|------|
| **composite peak** | **(10, 5)** = 0.9212 — RAG mean ~2520ms, judge mean 4.10 |
| **품질 상위** | (14,7), (20,10) judge mean 4.7+ 이지만 지연 penalty로 composite 하락 |
| **(6,3)** | faith mean 3.5 (floor barely pass), composite 0.46 |

---

## 운영 최적점 (mean)

### 1. composite 최적 (floor pass)

| pair | composite | RAG mean | judge mean | faith mean |
|------|-----------|----------|------------|------------|
| **(10, 5)** | **0.9212** | 2520 | 4.10 | 3.80 |

### 2. 지연 우선 (floor pass)

| pair | RAG mean | composite | judge mean |
|------|----------|-----------|------------|
| **(10, 5)** | **2520** | 0.9212 | 4.10 |

### 3. Pareto (RAG mean ↔ judge mean, floor pass)

**(10,5)** → **(14,7)** → **(20,10)**

---

## 결론

1. **baseline 추천 pair: (10, 5)** — JSON `recommended` · summary 와 일치.
2. retrieve 10 → rerank top 5가 지연·composite 균형 최적.
3. p50 비교는 [`baseline_k_sweep_visualization.md`](./baseline_k_sweep_visualization.md) 참고.
