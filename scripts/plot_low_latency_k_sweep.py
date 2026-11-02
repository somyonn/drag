#!/usr/bin/env python3
"""Visualize low_latency k-sweep from archive JSON (median / p50 by default)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
ARCHIVE_A = ROOT / "runs/archive/low_latency_single_k_1_20_report.json"
ARCHIVE_B = ROOT / "runs/archive/low_latency_curated_pairs_report.json"

QUALITY_WEIGHT = 0.35
LATENCY_WEIGHT = 0.65
MIN_FAITHFULNESS = 3.5
FLOOR = MIN_FAITHFULNESS
STAT = "median"  # use p50 fields from sweep report


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _summaries(archive: dict) -> list[dict]:
    return archive.get("grid_summaries") or archive.get("k_summaries") or []


def _judge_val(judge: dict, axis: str, stat: str) -> float:
    if stat == "median":
        return float(judge[f"{axis}_median"])
    return float(judge[f"{axis}_mean"])


def _lat_val(lat: dict, key: str, stat: str) -> float:
    block = lat[key]
    field = "median_ms" if stat == "median" else "mean_ms"
    return float(block[field])


def build_exp_a(stat: str = STAT) -> list[tuple]:
    """k, retr, gen, rag, rel, faith, corr, judge, composite, floor_pass"""
    summaries = _summaries(_load_json(ARCHIVE_A))
    raw: list[tuple] = []
    for g in sorted(summaries, key=lambda x: x["retrieval_k"]):
        lat, j = g["latency"], g["judge"]
        raw.append(
            (
                g["retrieval_k"],
                _lat_val(lat, "retrieval_ms", stat),
                _lat_val(lat, "generation_ms", stat),
                _lat_val(lat, "retrieval_plus_generation_ms", stat),
                _judge_val(j, "answer_relevance", stat),
                _judge_val(j, "faithfulness", stat),
                _judge_val(j, "correctness", stat),
                _judge_val(j, "judge_composite", stat),
            )
        )
    return _add_composite(raw)


def build_exp_b(stat: str = STAT) -> list[tuple]:
    """rk, tk, rag, rel, faith, corr, judge, composite, floor_pass"""
    summaries = _summaries(_load_json(ARCHIVE_B))
    raw: list[tuple] = []
    for g in sorted(summaries, key=lambda x: (x["retrieval_k"], x["top_k"])):
        lat, j = g["latency"], g["judge"]
        raw.append(
            (
                g["retrieval_k"],
                g["top_k"],
                _lat_val(lat, "retrieval_plus_generation_ms", stat),
                _judge_val(j, "answer_relevance", stat),
                _judge_val(j, "faithfulness", stat),
                _judge_val(j, "correctness", stat),
                _judge_val(j, "judge_composite", stat),
            )
        )
    rows = _add_composite_b(raw)
    return rows


def _add_composite(
    rows: list[tuple],
) -> list[tuple]:
    rags = [r[3] for r in rows]
    min_rag, span = min(rags), max(rags) - min(rags)
    span = max(span, 1e-9)
    out: list[tuple] = []
    for k, retr, gen, rag, rel, faith, corr, judge in rows:
        qn = (judge - 1) / 4
        ln = 1.0 - (rag - min_rag) / span
        comp = round(QUALITY_WEIGHT * qn + LATENCY_WEIGHT * ln, 4)
        floor = faith >= MIN_FAITHFULNESS
        out.append((k, retr, gen, rag, rel, faith, corr, judge, comp, floor))
    return out


def _add_composite_b(rows: list[tuple]) -> list[tuple]:
    rags = [r[2] for r in rows]
    min_rag, span = min(rags), max(rags) - min(rags)
    span = max(span, 1e-9)
    out: list[tuple] = []
    for rk, tk, rag, rel, faith, corr, judge in rows:
        qn = (judge - 1) / 4
        ln = 1.0 - (rag - min_rag) / span
        comp = round(QUALITY_WEIGHT * qn + LATENCY_WEIGHT * ln, 4)
        floor = faith >= MIN_FAITHFULNESS
        out.append((rk, tk, rag, rel, faith, corr, judge, comp, floor))
    return out


EXP_A = build_exp_a()
EXP_B = build_exp_b()


def _best_floor_k() -> int:
    passed = [r for r in EXP_A if r[9]]
    return max(passed, key=lambda r: r[8])[0] if passed else 3


def plot_exp_a() -> None:
    best_k = _best_floor_k()
    stat_label = "median (p50)" if STAT == "median" else "mean"
    k = [r[0] for r in EXP_A]
    rag = [r[3] for r in EXP_A]
    judge = [r[7] for r in EXP_A]
    comp = [r[8] for r in EXP_A]
    faith = [r[5] for r in EXP_A]
    floor_ok = [r[9] for r in EXP_A]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Experiment A: single k — {stat_label}",
        fontsize=14,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(k, rag, "o-", color="#2563eb", linewidth=2, markersize=6, label=f"RAG total {stat_label} (ms)")
    ax.axvline(best_k, color="#16a34a", linestyle="--", alpha=0.8, label=f"optimal k={best_k}")
    ax.set_xlabel("k")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("End-to-end latency")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(k, judge, "s-", color="#7c3aed", linewidth=2, markersize=6, label=f"Judge {stat_label}")
    ax.axhline(FLOOR, color="#dc2626", linestyle=":", label=f"faith floor ref {FLOOR}")
    ax.axvline(best_k, color="#16a34a", linestyle="--", alpha=0.8)
    ax.set_xlabel("k")
    ax.set_ylabel("Score (1–5)")
    ax.set_title("Judge composite vs k")
    ax.set_ylim(3.0, 5.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    colors = ["#16a34a" if ok else "#94a3b8" for ok in floor_ok]
    ax.bar(k, comp, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(best_k, color="#16a34a", linestyle="--", alpha=0.8, label=f"k={best_k} (best composite)")
    ax.set_xlabel("k")
    ax.set_ylabel("Composite score")
    ax.set_title("Composite (green = floor pass, p50-based)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.scatter(rag, judge, c=comp, cmap="viridis", s=80, edgecolors="k", linewidths=0.5)
    annotate = {best_k, 10, 6} & set(k)
    for i, ki in enumerate(k):
        if ki in annotate:
            ax.annotate(f"k={ki}", (rag[i], judge[i]), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel(f"RAG latency {stat_label} (ms)")
    ax.set_ylabel(f"Judge composite {stat_label}")
    ax.set_title("Trade-off: latency vs quality (color = composite)")
    fig.colorbar(ax.collections[0], ax=ax, label="composite")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = OUT / "low_latency_exp_a_overview.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")

    fig, ax = plt.subplots(figsize=(10, 5))
    rel = [r[4] for r in EXP_A]
    corr = [r[6] for r in EXP_A]
    ax.plot(k, rel, "o-", label="relevance", linewidth=2)
    ax.plot(k, faith, "s-", label="faithfulness", linewidth=2)
    ax.plot(k, corr, "^-", label="correctness", linewidth=2)
    ax.axhline(FLOOR, color="#dc2626", linestyle=":", label="faith floor 3.5")
    ax.axvline(best_k, color="#16a34a", linestyle="--", alpha=0.7, label=f"k={best_k}")
    ax.set_xlabel("k")
    ax.set_ylabel(f"Judge score {stat_label} (1–5)")
    ax.set_title(f"Experiment A: judge axes vs k ({stat_label})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = OUT / "low_latency_exp_a_judge_axes.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def plot_exp_b() -> None:
    stat_label = "median (p50)" if STAT == "median" else "mean"
    labels = [f"{rk}:{tk}" for rk, tk, *_ in EXP_B]
    x = np.arange(len(labels))
    rag = [r[2] for r in EXP_B]
    judge = [r[6] for r in EXP_B]
    comp = [r[7] for r in EXP_B]
    floor_ok = [r[8] for r in EXP_B]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(f"Experiment B: curated pairs — {stat_label}", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.bar(x, rag, color="#2563eb", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(f"RAG latency {stat_label} (ms)")
    ax.set_title("Latency")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    width = 0.25
    rel = [r[3] for r in EXP_B]
    faith = [r[4] for r in EXP_B]
    corr = [r[5] for r in EXP_B]
    ax.bar(x - width, rel, width, label="relevance")
    ax.bar(x, faith, width, label="faithfulness")
    ax.bar(x + width, corr, width, label="correctness")
    ax.axhline(FLOOR, color="#dc2626", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Score (1–5)")
    ax.set_title(f"Judge axes ({stat_label})")
    ax.legend(fontsize=8)
    ax.set_ylim(2.5, 5.2)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[2]
    colors = ["#16a34a" if ok else "#dc2626" for ok in floor_ok]
    bars = ax.bar(x, comp, color=colors, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Composite")
    ax.set_title("Composite (p50-based, green=pass floor)")
    ax.grid(True, axis="y", alpha=0.3)
    eligible = [i for i, ok in enumerate(floor_ok) if ok]
    if eligible:
        best_i = max(eligible, key=lambda i: comp[i])
        bars[best_i].set_edgecolor("#fbbf24")
        bars[best_i].set_linewidth(2.5)

    plt.tight_layout()
    path = OUT / "low_latency_exp_b_overview.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(rag, judge, c=comp, s=[120 if ok else 60 for ok in floor_ok], cmap="plasma", edgecolors="k")
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (rag[i], judge[i]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel(f"RAG latency {stat_label} (ms)")
    ax.set_ylabel(f"Judge composite {stat_label}")
    ax.set_title(f"Experiment B: latency vs quality ({stat_label})")
    fig.colorbar(sc, ax=ax, label="composite")
    ax.grid(True, alpha=0.3)
    path = OUT / "low_latency_exp_b_tradeoff.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def find_optima() -> dict:
    a_pass = [r for r in EXP_A if r[9]]
    a_best_comp = max(a_pass, key=lambda r: r[8])
    a_best_judge_low_lat = max(
        (r for r in a_pass if r[3] <= 2800),
        key=lambda r: r[7],
        default=None,
    )
    a_pareto = []
    for r in a_pass:
        dominated = any(
            o[3] <= r[3] and o[7] >= r[7] and (o[3] < r[3] or o[7] > r[7])
            for o in a_pass
            if o[0] != r[0]
        )
        if not dominated:
            a_pareto.append(r)

    b_pass = [r for r in EXP_B if r[8]]
    b_best_comp = max(b_pass, key=lambda r: r[7])
    b_best_lat = min(b_pass, key=lambda r: r[2])
    b_pareto = []
    for r in b_pass:
        dominated = any(
            o[2] <= r[2] and o[6] >= r[6] and (o[2] < r[2] or o[6] > r[6])
            for o in b_pass
            if o != r
        )
        if not dominated:
            b_pareto.append(r)

    return {
        "exp_a_composite_optimal": a_best_comp,
        "exp_a_quality_low_latency": a_best_judge_low_lat,
        "exp_a_pareto": a_pareto,
        "exp_b_composite_optimal": b_best_comp,
        "exp_b_latency_optimal": b_best_lat,
        "exp_b_pareto": b_pareto,
    }


def render_exp_a_markdown_table() -> list[str]:
    archive = _load_json(ARCHIVE_A)
    summaries = _summaries(archive)
    best_k = _best_floor_k()
    lines = [
        "| k | retrieval p50 (ms) | generation p50 (ms) | RAG p50 (ms) | "
        "relevance p50 | faithfulness p50 | correctness p50 | judge p50 | "
        "rel pass | faith pass | corr pass | composite† | floor‡ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    by_k = {g["retrieval_k"]: g for g in summaries}
    for row in EXP_A:
        k = row[0]
        g = by_k[k]
        j = g["judge"]
        star = " **" if k == best_k else ""
        floor = "pass" if row[9] else "fail"
        lines.append(
            f"| {k} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | "
            f"{row[4]:.2f} | {row[5]:.2f} | {row[6]:.2f} | {row[7]:.2f} | "
            f"{j.get('answer_relevance_pass_rate', '—')} | {j.get('faithfulness_pass_rate', '—')} | "
            f"{j.get('correctness_pass_rate', '—')} | {row[8]}{star} | {floor} |"
        )
    rec = next(r for r in EXP_A if r[0] == best_k)
    lines.extend(
        [
            "",
            f"**추천 (A):** `retrieval_k = {best_k}` (composite† = {rec[8]})",
            "",
            "> † composite = 0.35×quality_norm + 0.65×latency_norm, **p50 latency · p50 judge** 기준",
            "> ‡ floor = faithfulness **p50** ≥ 3.5",
        ]
    )
    return lines


def render_exp_b_median_table() -> list[str]:
    archive = _load_json(ARCHIVE_B)
    summaries = _summaries(archive)
    best = max((r for r in EXP_B if r[8]), key=lambda r: r[7], default=None)
    lines = [
        "### 지연 + judge + composite (p50 기준)",
        "",
        "| retrieval_k | top_k | retr p50 | gen p50 | rag p50 | rel p50 | faith p50 | corr p50 | judge p50 | composite† | floor‡ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    by_key = {(g["retrieval_k"], g["top_k"]): g for g in summaries}
    for row in EXP_B:
        rk, tk = row[0], row[1]
        g = by_key[(rk, tk)]
        lat = g["latency"]
        star = " **" if best and (rk, tk) == (best[0], best[1]) else ""
        floor = "pass" if row[8] else "fail"
        lines.append(
            f"| {rk} | {tk} | "
            f"{lat['retrieval_ms']['median_ms']:.2f} | {lat['generation_ms']['median_ms']:.2f} | "
            f"{row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {row[5]:.2f} | {row[6]:.2f} | "
            f"{row[7]}{star} | {floor} |"
        )
    if best:
        lines.extend(
            [
                "",
                f"**추천 (B):** `({best[0]}, {best[1]})` (composite† = {best[7]})",
            ]
        )
    return lines


def update_summary_markdown() -> Path:
    summary_path = ROOT / "reports/low_latency_k_sweep_summary.md"
    archive_a = _load_json(ARCHIVE_A)
    archive_b = _load_json(ARCHIVE_B)
    best_a = _best_floor_k()
    rec_a = next(r for r in EXP_A if r[0] == best_a)
    best_b = max((r for r in EXP_B if r[8]), key=lambda r: r[7])

    lines = [
        "# Low Latency sweep — 통합 요약",
        "",
        "> **시각화·운영 최적점:** [`low_latency_k_sweep_visualization.md`](./low_latency_k_sweep_visualization.md) · "
        "`python scripts/plot_low_latency_k_sweep.py`",
        "",
        f"- 질의셋: `{archive_a['queries_file']}` (10문항/조합)",
        f"- 생성 LLM: `{archive_a['generator_model']}` · 심판: `{archive_a['judge_model']}` · `{archive_a['llm_condition']}`",
        "- **집계: p50 (median)** — latency·judge 축 및 composite†",
        "- composite† = 0.35×quality_norm + 0.65×latency_norm (quality/latency 모두 p50)",
        "- 품질 하한‡: faithfulness p50 ≥ 3.5 · pass rate 열은 mean run 기준 유지",
        "",
        "---",
        "",
        "## 실험 A: 단일 retrieval_k (k=1..20)",
        "",
        f"`retrieval_k = top_k = k`. wall clock **{archive_a.get('wall_clock_sec', '—')}s**.",
        "",
        "원본: `runs/archive/low_latency_single_k_1_20_report.json`",
        "",
    ]
    lines.extend(render_exp_a_markdown_table())
    lines.extend(
        [
            "",
            "---",
            "",
            "## 실험 B: (retrieval_k, top_k) curated pairs",
            "",
            f"pairs: `{archive_b.get('pairs', '—')}`. wall clock **{archive_b.get('wall_clock_sec', '—')}s**.",
            "",
            "원본: `runs/low_latency_k_sweep_report.json` · 아카이브: `runs/archive/low_latency_curated_pairs_report.json`",
            "",
        ]
    )
    lines.extend(render_exp_b_median_table())
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = update_summary_markdown()
    print(f"Updated {summary}")
    plot_exp_a()
    plot_exp_b()
    opt = find_optima()
    print("\n=== Operating points (p50) ===")
    r = opt["exp_a_composite_optimal"]
    print(f"A composite-optimal: k={r[0]} composite={r[8]:.4f} rag_p50={r[3]:.0f}ms judge_p50={r[7]:.2f}")
    r = opt["exp_a_quality_low_latency"]
    if r:
        print(f"A quality@low-latency (rag_p50<=2800): k={r[0]} judge={r[7]:.2f} composite={r[8]:.4f}")
    print(f"A Pareto: {[(x[0], round(x[3]), round(x[7],2)) for x in opt['exp_a_pareto']]}")
    r = opt["exp_b_composite_optimal"]
    print(f"B composite-optimal: ({r[0]},{r[1]}) composite={r[7]:.4f} rag_p50={r[2]:.0f}ms judge_p50={r[6]:.2f}")
    r = opt["exp_b_latency_optimal"]
    print(f"B latency-optimal (floor pass): ({r[0]},{r[1]}) rag_p50={r[2]:.0f}ms composite={r[7]:.4f}")
    print(f"B Pareto: {[(x[0],x[1], round(x[2]), round(x[6],2)) for x in opt['exp_b_pareto']]}")


if __name__ == "__main__":
    main()
