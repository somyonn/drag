#!/usr/bin/env python3
"""Visualize baseline (retrieval_k, top_k) k-sweep — mean and p50 charts separately."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
ARCHIVE = ROOT / "runs/baseline_k_sweep_report.json"

QUALITY_WEIGHT = 0.35
LATENCY_WEIGHT = 0.65
MIN_FAITHFULNESS = 3.5
FLOOR = MIN_FAITHFULNESS


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _judge_val(judge: dict, axis: str, stat: str) -> float:
    suffix = "median" if stat == "median" else "mean"
    return float(judge[f"{axis}_{suffix}"])


def _lat_val(lat: dict, key: str, stat: str) -> float:
    field = "median_ms" if stat == "median" else "mean_ms"
    return float(lat[key][field])


def _add_composite(rows: list[tuple]) -> list[tuple]:
    rags = [r[4] for r in rows]
    min_rag, span = min(rags), max(max(rags) - min(rags), 1e-9)
    out: list[tuple] = []
    for rk, tk, retr, gen, rag, rel, faith, corr, judge in rows:
        qn = (judge - 1) / 4
        ln = 1.0 - (rag - min_rag) / span
        comp = round(QUALITY_WEIGHT * qn + LATENCY_WEIGHT * ln, 4)
        floor = faith >= MIN_FAITHFULNESS
        out.append((rk, tk, retr, gen, rag, rel, faith, corr, judge, comp, floor))
    return out


def build_rows(stat: str) -> list[tuple]:
    """rk, tk, retr, gen, rag, rel, faith, corr, judge, composite, floor_pass"""
    summaries = _load_json(ARCHIVE)["grid_summaries"]
    raw: list[tuple] = []
    for g in sorted(summaries, key=lambda x: (x["retrieval_k"], x["top_k"])):
        lat, j = g["latency"], g["judge"]
        raw.append(
            (
                g["retrieval_k"],
                g["top_k"],
                _lat_val(lat, "retrieval_ms", stat),
                _lat_val(lat, "generation_ms", stat),
                _lat_val(lat, "retrieval_plus_generation_ms", stat),
                _judge_val(j, "answer_relevance", stat),
                _judge_val(j, "faithfulness", stat),
                _judge_val(j, "correctness", stat),
                _judge_val(j, "judge_composite", stat),
            )
        )
    rows = _add_composite(raw)
    if stat == "mean":
        by_key = {(g["retrieval_k"], g["top_k"]): g for g in summaries}
        fixed: list[tuple] = []
        for r in rows:
            g = by_key[(r[0], r[1])]
            fixed.append(
                (
                    r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                    float(g["composite_score"]),
                    bool(g["passes_quality_floor"]),
                )
            )
        return fixed
    return rows


@dataclass
class StatRun:
    stat: str
    rows: list[tuple]
    suffix: str
    stat_label: str
    composite_label: str
    floor_label: str

    @classmethod
    def make(cls, stat: str) -> StatRun:
        return cls(
            stat=stat,
            rows=build_rows(stat),
            suffix="" if stat == "median" else "_mean",
            stat_label="median (p50)" if stat == "median" else "mean",
            composite_label="composite†" if stat == "median" else "composite",
            floor_label="floor‡" if stat == "median" else "floor",
        )

    def _label(self, rk: int, tk: int) -> str:
        return f"{rk}:{tk}"

    def best_composite(self) -> tuple:
        passed = [r for r in self.rows if r[10]]
        return max(passed, key=lambda r: r[9]) if passed else max(self.rows, key=lambda r: r[9])

    def find_optima(self) -> dict:
        passed = [r for r in self.rows if r[10]]
        best_comp = max(passed, key=lambda r: r[9]) if passed else max(self.rows, key=lambda r: r[9])
        pool = passed if passed else self.rows
        best_lat = min(pool, key=lambda r: r[4])
        pareto = []
        for r in pool:
            dominated = any(
                o[4] <= r[4] and o[8] >= r[8] and (o[4] < r[4] or o[8] > r[8])
                for o in pool
                if (o[0], o[1]) != (r[0], r[1])
            )
            if not dominated:
                pareto.append(r)
        return {"composite_optimal": best_comp, "latency_optimal": best_lat, "pareto": pareto}

    def _out(self, stem: str) -> Path:
        return OUT / f"{stem}{self.suffix}.png"

    def plot_overview(self) -> None:
        best = self.best_composite()
        labels = [self._label(r[0], r[1]) for r in self.rows]
        x = np.arange(len(labels))
        rag = [r[4] for r in self.rows]
        comp = [r[9] for r in self.rows]
        floor_ok = [r[10] for r in self.rows]
        best_i = labels.index(self._label(best[0], best[1]))

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(
            f"Baseline k-sweep: (retrieval_k, top_k) pairs — {self.stat_label}",
            fontsize=14,
            fontweight="bold",
        )

        ax = axes[0]
        ax.bar(x, rag, color="#2563eb", alpha=0.85, label=f"RAG {self.stat_label} (ms)")
        ax.axvline(best_i, color="#16a34a", linestyle="--", alpha=0.7, label=f"best ({best[0]},{best[1]})")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("End-to-end latency")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[1]
        w = 0.25
        ax.bar(x - w, [r[5] for r in self.rows], w, label="relevance")
        ax.bar(x, [r[6] for r in self.rows], w, label="faithfulness")
        ax.bar(x + w, [r[7] for r in self.rows], w, label="correctness")
        ax.axhline(FLOOR, color="#dc2626", linestyle=":", linewidth=1, label=f"faith floor {FLOOR}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Score (1–5)")
        ax.set_title(f"Judge axes ({self.stat_label})")
        ax.set_ylim(2.5, 5.2)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[2]
        colors = ["#16a34a" if ok else "#94a3b8" for ok in floor_ok]
        bars = ax.bar(x, comp, color=colors, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel(self.composite_label)
        ax.set_title(f"{self.composite_label} (green = {self.floor_label} pass)")
        ax.grid(True, axis="y", alpha=0.3)
        bars[best_i].set_edgecolor("#fbbf24")
        bars[best_i].set_linewidth(2.5)

        plt.tight_layout()
        path = self._out("baseline_k_sweep_overview")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")

    def plot_tradeoff(self) -> None:
        best = self.best_composite()
        labels = [self._label(r[0], r[1]) for r in self.rows]
        rag = [r[4] for r in self.rows]
        judge = [r[8] for r in self.rows]
        comp = [r[9] for r in self.rows]
        floor_ok = [r[10] for r in self.rows]

        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(
            rag, judge, c=comp,
            s=[120 if ok else 60 for ok in floor_ok],
            cmap="plasma", edgecolors="k", linewidths=0.8,
        )
        for i, lbl in enumerate(labels):
            ax.annotate(lbl, (rag[i], judge[i]), textcoords="offset points", xytext=(6, 4), fontsize=10)
        ax.annotate(
            f"best ({best[0]},{best[1]})",
            (best[4], best[8]),
            textcoords="offset points", xytext=(8, -12),
            fontsize=9, color="#16a34a", fontweight="bold",
        )
        ax.set_xlabel(f"RAG latency {self.stat_label} (ms)")
        ax.set_ylabel(f"Judge composite {self.stat_label} (1–5)")
        ax.set_title(f"Baseline: latency vs quality ({self.stat_label})")
        fig.colorbar(sc, ax=ax, label=self.composite_label)
        ax.grid(True, alpha=0.3)

        path = self._out("baseline_k_sweep_tradeoff")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")

    def plot_trend(self) -> None:
        best = self.best_composite()
        rk = [r[0] for r in self.rows]
        rag = [r[4] for r in self.rows]
        judge = [r[8] for r in self.rows]
        comp = [r[9] for r in self.rows]

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fig.suptitle(f"Baseline k-sweep vs retrieval_k — {self.stat_label}", fontsize=14, fontweight="bold")

        ax = axes[0, 0]
        ax.plot(rk, rag, "o-", color="#2563eb", linewidth=2, markersize=8)
        ax.axvline(best[0], color="#16a34a", linestyle="--", alpha=0.8, label=f"best rk={best[0]}")
        ax.set_xlabel("retrieval_k")
        ax.set_ylabel(f"RAG {self.stat_label} (ms)")
        ax.set_title("Latency")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        ax.plot(rk, judge, "s-", color="#7c3aed", linewidth=2, markersize=8, label=f"judge {self.stat_label}")
        ax.plot(rk, [r[6] for r in self.rows], "^--", color="#f59e0b", linewidth=1.5, markersize=6, label=f"faith {self.stat_label}")
        ax.axhline(FLOOR, color="#dc2626", linestyle=":", label=f"floor {FLOOR}")
        ax.axvline(best[0], color="#16a34a", linestyle="--", alpha=0.8)
        ax.set_xlabel("retrieval_k")
        ax.set_ylabel("Score (1–5)")
        ax.set_title("Judge composite & faithfulness")
        ax.set_ylim(2.5, 5.2)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        colors = ["#16a34a" if r[10] else "#94a3b8" for r in self.rows]
        ax.bar(rk, comp, width=3.5, color=colors, edgecolor="white")
        ax.axvline(best[0], color="#16a34a", linestyle="--", alpha=0.8, label=f"({best[0]},{best[1]})")
        ax.set_xlabel("retrieval_k")
        ax.set_ylabel(self.composite_label)
        ax.set_title(f"{self.composite_label} ({self.stat_label}-based)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[1, 1]
        ax.scatter(rag, judge, c=comp, cmap="viridis", s=100, edgecolors="k", linewidths=0.5)
        for r in self.rows:
            ax.annotate(f"{r[0]}:{r[1]}", (r[4], r[8]), textcoords="offset points", xytext=(5, 5), fontsize=9)
        ax.set_xlabel(f"RAG {self.stat_label} (ms)")
        ax.set_ylabel(f"Judge {self.stat_label}")
        ax.set_title(f"Trade-off (color = {self.composite_label})")
        fig.colorbar(ax.collections[0], ax=ax, label=self.composite_label)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self._out("baseline_k_sweep_trend")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")

    def plot_all(self) -> None:
        self.plot_overview()
        self.plot_tradeoff()
        self.plot_trend()


def _viz_section(run: StatRun, img_suffix: str) -> list[str]:
    opt = run.find_optima()
    best = opt["composite_optimal"]
    best_lat = opt["latency_optimal"]
    pareto = opt["pareto"]
    comp_name = run.composite_label
    floor_name = run.floor_label
    rag_label = "RAG p50" if run.stat == "median" else "RAG mean"
    judge_label = "judge p50" if run.stat == "median" else "judge mean"
    faith_label = "faith p50" if run.stat == "median" else "faith mean"

    lines = [
        f"## {run.stat_label} charts",
        "",
        f"![Baseline overview ({run.stat_label})](./figures/baseline_k_sweep_overview{img_suffix}.png)",
        "",
        f"![Baseline trend ({run.stat_label})](./figures/baseline_k_sweep_trend{img_suffix}.png)",
        "",
        f"![Baseline trade-off ({run.stat_label})](./figures/baseline_k_sweep_tradeoff{img_suffix}.png)",
        "",
        f"### 운영 최적점 ({run.stat_label})",
        "",
        f"- **{comp_name} 최적 (floor pass):** ({best[0]}, {best[1]}) — {comp_name}={best[9]:.4f}, "
        f"{rag_label}={best[4]:.0f}ms, {judge_label}={best[8]:.2f}, {faith_label}={best[6]:.2f}",
        f"- **지연 우선 (floor pass):** ({best_lat[0]}, {best_lat[1]}) — {rag_label}={best_lat[4]:.0f}ms",
        f"- **Pareto:** {' → '.join(f'({r[0]},{r[1]})' for r in pareto) if pareto else '—'}",
        "",
    ]
    return lines


def update_visualization_markdown(p50: StatRun, mean: StatRun) -> Path:
    archive = _load_json(ARCHIVE)
    mean_by = {(g["retrieval_k"], g["top_k"]): g["composite_score"] for g in archive["grid_summaries"]}

    lines = [
        "# Baseline k-sweep — 시각화 및 운영 최적점",
        "",
        "원본 표: [`baseline_k_sweep_summary.md`](./baseline_k_sweep_summary.md)",
        "",
        "- **mean 차트:** `baseline_k_sweep_*_mean.png` · [`baseline_k_sweep_visualization_mean.md`](./baseline_k_sweep_visualization_mean.md)",
        "- **p50 차트:** `baseline_k_sweep_*.png` (suffix 없음)",
        "- 재생성: `python scripts/plot_baseline_k_sweep.py`",
        "",
        "---",
        "",
    ]
    lines.extend(_viz_section(p50, ""))
    lines.extend(
        [
            "---",
            "",
            "## mean vs p50",
            "",
            "| pair | composite (mean) | composite† (p50) |",
            "|------|-----------------:|-----------------:|",
        ]
    )
    for r in p50.rows:
        mk = (r[0], r[1])
        lines.append(f"| {mk[0]}:{mk[1]} | {mean_by[mk]:.4f} | {r[9]:.4f} |")

    p50_best = p50.best_composite()
    mean_best = mean.best_composite()
    lines.extend(
        [
            "",
            "## 결론",
            "",
            f"1. **mean composite 최적: ({mean_best[0]}, {mean_best[1]})** — summary `recommended` 와 일치.",
            f"2. **p50 composite† 최적: ({p50_best[0]}, {p50_best[1]})** — typical case·SLA 설명용.",
            "3. (6,3)은 mean floor pass, p50 faith=3.0으로 floor fail.",
        ]
    )
    path = ROOT / "reports/baseline_k_sweep_visualization.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def update_mean_visualization_markdown(mean: StatRun) -> Path:
    opt = mean.find_optima()
    best = opt["composite_optimal"]
    best_lat = opt["latency_optimal"]
    pareto = opt["pareto"]

    lines = [
        "# Baseline k-sweep — 시각화 (mean)",
        "",
        "원본 표: [`baseline_k_sweep_summary.md`](./baseline_k_sweep_summary.md)",
        "",
        "- **집계: mean** — latency·judge·composite 모두 평균 기준 (summary 표와 동일)",
        "- composite = 0.35×quality_norm + 0.65×latency_norm",
        "- 품질 하한: faithfulness **mean** ≥ 3.5",
        "- 그래프: `python scripts/plot_baseline_k_sweep.py` → `reports/figures/baseline_k_sweep_*_mean.png`",
        "",
        "---",
        "",
        "## Overview (7 pairs)",
        "",
        "![Baseline overview (mean)](./figures/baseline_k_sweep_overview_mean.png)",
        "",
        "![Baseline trend (mean)](./figures/baseline_k_sweep_trend_mean.png)",
        "",
        "![Baseline trade-off (mean)](./figures/baseline_k_sweep_tradeoff_mean.png)",
        "",
        "### 관찰 (mean)",
        "",
        "| 패턴 | 설명 |",
        "|------|------|",
        f"| **composite peak** | **({best[0]}, {best[1]})** = {best[9]:.4f} — RAG mean ~{best[4]:.0f}ms, judge mean {best[8]:.2f} |",
        "| **품질 상위** | (14,7), (20,10) judge mean 4.7+ 이지만 지연 penalty로 composite 하락 |",
        "| **(6,3)** | faith mean 3.5 (floor barely pass), composite 0.46 |",
        "",
        "---",
        "",
        "## 운영 최적점 (mean)",
        "",
        "### 1. composite 최적 (floor pass)",
        "",
        "| pair | composite | RAG mean | judge mean | faith mean |",
        "|------|-----------|----------|------------|------------|",
        f"| **({best[0]}, {best[1]})** | **{best[9]:.4f}** | {best[4]:.0f} | {best[8]:.2f} | {best[6]:.2f} |",
        "",
        "### 2. 지연 우선 (floor pass)",
        "",
        "| pair | RAG mean | composite | judge mean |",
        "|------|----------|-----------|------------|",
        f"| **({best_lat[0]}, {best_lat[1]})** | **{best_lat[4]:.0f}** | {best_lat[9]:.4f} | {best_lat[8]:.2f} |",
        "",
        "### 3. Pareto (RAG mean ↔ judge mean, floor pass)",
        "",
        " → ".join(f"**({r[0]},{r[1]})**" for r in pareto) if pareto else "—",
        "",
        "---",
        "",
        "## 결론",
        "",
        f"1. **baseline 추천 pair: ({best[0]}, {best[1]})** — JSON `recommended` · summary 와 일치.",
        "2. retrieve 10 → rerank top 5가 지연·composite 균형 최적.",
        "3. p50 비교는 [`baseline_k_sweep_visualization.md`](./baseline_k_sweep_visualization.md) 참고.",
    ]
    path = ROOT / "reports/baseline_k_sweep_visualization_mean.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p50 = StatRun.make("median")
    mean = StatRun.make("mean")

    p50.plot_all()
    mean.plot_all()

    viz = update_visualization_markdown(p50, mean)
    viz_mean = update_mean_visualization_markdown(mean)
    print(f"Updated {viz}")
    print(f"Updated {viz_mean}")

    for label, run in [("p50", p50), ("mean", mean)]:
        r = run.best_composite()
        print(
            f"\n{label} composite-optimal: ({r[0]},{r[1]}) composite={r[9]:.4f} "
            f"rag={r[4]:.0f}ms judge={r[8]:.2f}"
        )


if __name__ == "__main__":
    main()
