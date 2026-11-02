# Low Latency k-sweep — 시각화 및 운영 최적점

원본 표: [`low_latency_k_sweep_summary.md`](./low_latency_k_sweep_summary.md)

- **집계: p50 (median)** — latency·judge·composite 모두 중간값 기준
- composite† = 0.35×quality_norm + 0.65×latency_norm (p50)
- 품질 하한‡: faithfulness **p50** ≥ 3.5
- 그래프: `python scripts/plot_low_latency_k_sweep.py` → `reports/figures/`

---

## 실험 A: 단일 k (retrieval_k = top_k)

![Experiment A overview](./figures/low_latency_exp_a_overview.png)

![Experiment A judge axes](./figures/low_latency_exp_a_judge_axes.png)

### 관찰 (p50)

| 패턴 | 설명 |
|------|------|
| **지연 안정** | RAG p50 ≈ 2.0–3.6s (k=1~19). k=20만 4.3s spike |
| **mean vs p50** | mean에서 보이던 k=8/11 outlier가 p50에서는 완화 — **중간값이 outlier에 robust** |
| **judge p50** | k≥4에서 relevance p50=5.0 다수. faith p50은 k=2만 3.0 (floor fail) |
| **composite†** | **k=1** peak (0.9416). k=10 (0.8046)이 floor pass 구간 2위 |

---

## 실험 B: curated pairs (p50)

![Experiment B overview](./figures/low_latency_exp_b_overview.png)

![Experiment B trade-off](./figures/low_latency_exp_b_tradeoff.png)

### mean → p50 변화

| pair | composite (mean) | composite† (p50) |
|------|------------------:|-----------------:|
| (6, 3) | 0.9125 | **0.9125** |
| (14, 7) | **0.9203** | 0.7094 |
| (10, 5) | 0.6545 | 0.7327 |

p50 기준 **(6,3)이 composite 1위** — mean에서 (14,7)이 앞섰던 것과 다름.

---

## 운영 최적점 (p50)

### 1. composite† 최적 (floor pass)

| 실험 | 설정 | composite† | RAG p50 | judge p50 | faith p50 |
|------|------|------------|---------|-----------|-----------|
| **A** | **k = 1** | **0.9416** | 2036 | 4.33 | 4.00 |
| **A (실용)** | **k = 10** | 0.8046 | 2606 | 4.67 | 4.50 |
| **B** | **(6, 3)** | **0.9125** | 2440 | 4.00 | 3.50 |

> k=1은 컨텍스트 1청크로 faith p50=4.0이나 실무 recall 리스크 있음. **k=10**은 p50 latency·judge 균형형.

---

### 2. 지연 우선 (floor pass, RAG p50 ≤ ~2.8s)

| k | RAG p50 | judge p50 | composite† |
|---|---------|-----------|------------|
| **1** | 2036 | 4.33 | 0.9416 |
| 2 | 2476 | 3.67 | fail (faith p50=3.0) |
| 4 | 2800 | 4.67 | 0.7478 |

---

### 3. Pareto (RAG p50 ↔ judge p50, floor pass)

**A:** k=1 (2036, 4.33) → k=10 (2606, 4.67) → k=6 (2967, 4.83) → k=15 (2980, 5.00)

**B:** (6,3) → (10,5) → (14,7)

---

### 4. 프로필 매핑

| 프로필 | p50 기준 설정 | composite† | RAG p50 |
|--------|---------------|------------|---------|
| **low_latency** | k=1 또는 k=10 | 0.94 / 0.80 | ~2.0s / ~2.6s |
| **balanced (B)** | **(6, 3)** | **0.9125** | ~2.4s |
| quality-first (A) | k=15~19 | ~0.68–0.72 | ~3.0s |

---

## 결론

1. **p50 표·차트**로 전환 — generation outlier에 덜 민감, 곡선이 mean 대비 매끈함.
2. **A composite† 최적: k=1** (0.9416). 실용 후보 **k=10** (0.8046, RAG p50 ~2.6s).
3. **B composite† 최적: (6,3)** — mean 기준 (14,7)과 다름; p50에서는 retrieve 6 → top 3이 우세.
4. thesis 권장: **mean·p50 병기** — mean은 기대값, p50은 SLA/typical case 설명용.
