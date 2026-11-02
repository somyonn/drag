#!/usr/bin/env python3
"""Visualize pseudonym wrong-linking: primary vs UX judge faithfulness gap."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "runs" / "pseudonym_eval_report_cloud_v2.json"
OUT = ROOT / "reports" / "figures"

MODES = ("redaction", "vault", "fpe")
MODE_LABELS = {
    "redaction": "Redaction",
    "vault": "Vault",
    "fpe": "FPE",
}
PRIMARY_COLOR = "#4C72B0"
UX_COLOR = "#C44E52"
DETOK_COLOR = "#55A868"
GAP_COLOR = "#DD8452"


def _load_report() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def _privacy_by_mode(report: dict) -> dict:
    return report["by_suite"]["privacy"]["by_mode"]


def _case_faith_gaps(by_mode: dict, mode: str) -> list[tuple[str, float, float]]:
    """(query_id, primary_faith, judge_user_faith) averaged over trials."""
    buckets: dict[str, list[tuple[float, float]]] = {}
    for case in by_mode[mode]["cases"]:
        qid = case["id"]
        pf = float(case["judge"]["faithfulness"])
        uf = float(case["judge_user"]["faithfulness"])
        buckets.setdefault(qid, []).append((pf, uf))
    out: list[tuple[str, float, float]] = []
    for qid in sorted(buckets):
        pairs = buckets[qid]
        out.append(
            (
                qid,
                sum(p[0] for p in pairs) / len(pairs),
                sum(p[1] for p in pairs) / len(pairs),
            )
        )
    return out


def plot_faith_gap(by_mode: dict) -> None:
    primary = [by_mode[m]["judge"]["faithfulness"] for m in MODES]
    ux = [by_mode[m]["judge_user"]["faithfulness"] for m in MODES]
    detok = [
        by_mode[m].get("avg_detokenize_in_answer_success_rate")
        for m in MODES
    ]

    x = range(len(MODES))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_p = ax.bar(
        [i - width / 2 for i in x],
        primary,
        width,
        label="Primary judge (tokenized answer)",
        color=PRIMARY_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )
    bars_u = ax.bar(
        [i + width / 2 for i in x],
        ux,
        width,
        label="UX judge (post-detokenize answer)",
        color=UX_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )

    for i, m in enumerate(MODES):
        gap = primary[i] - ux[i]
        if gap > 0.3:
            mid = (primary[i] + ux[i]) / 2
            ax.annotate(
                "",
                xy=(i + width / 2, ux[i] + 0.05),
                xytext=(i - width / 2, primary[i] - 0.05),
                arrowprops=dict(arrowstyle="<->", color=GAP_COLOR, lw=1.8),
            )
            ax.text(
                i + 0.42,
                mid,
                f"Δ {gap:.2f}",
                fontsize=9,
                color=GAP_COLOR,
                va="center",
            )
        if detok[i] is not None:
            ax.text(
                i,
                0.35,
                f"detok_in_answer\n{detok[i] * 100:.0f}%",
                ha="center",
                fontsize=8,
                color=DETOK_COLOR,
                bbox=dict(boxstyle="round,pad=0.25", fc="#f0f8f0", ec=DETOK_COLOR, lw=0.8),
            )

    ax.bar_label(bars_p, fmt="%.2f", padding=2, fontsize=9)
    ax.bar_label(bars_u, fmt="%.2f", padding=2, fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels([MODE_LABELS[m] for m in MODES])
    ax.set_ylabel("Faithfulness (1–5)")
    ax.set_ylim(0, 5.2)
    ax.axhline(4.0, color="#888", ls="--", lw=0.9, alpha=0.7)
    ax.text(2.55, 4.05, "pass threshold (≥4)", fontsize=8, color="#666")
    ax.set_title(
        "Privacy suite: primary vs UX faithfulness\n"
        "(vault/fpe: detokenize succeeds but wrong customer linking hurts UX scores)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "wrong_linking_faith_gap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_per_query_gap(by_mode: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    fig.suptitle(
        "Per-query faithfulness gap (privacy suite, vault & FPE)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, mode in zip(axes, ("vault", "fpe")):
        gaps = _case_faith_gaps(by_mode, mode)
        labels = [g[0].replace("privacy_q", "q") for g in gaps]
        primary = [g[1] for g in gaps]
        ux = [g[2] for g in gaps]
        y = range(len(labels))

        ax.barh([yi - 0.18 for yi in y], primary, height=0.34, color=PRIMARY_COLOR, label="Primary")
        ax.barh([yi + 0.18 for yi in y], ux, height=0.34, color=UX_COLOR, label="UX")
        for yi, p, u in zip(y, primary, ux):
            if p - u > 0.5:
                ax.annotate(
                    f"Δ {p - u:.1f}",
                    xy=(max(p, u) + 0.1, yi),
                    fontsize=8,
                    color=GAP_COLOR,
                    va="center",
                )
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Faithfulness")
        ax.set_xlim(0, 5.5)
        ax.set_title(MODE_LABELS[mode])
        ax.axvline(4.0, color="#888", ls="--", lw=0.9, alpha=0.7)
        ax.grid(axis="x", alpha=0.25)
        if ax is axes[0]:
            ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "wrong_linking_per_query.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_flow_diagram() -> None:
    """Conceptual wrong-linking pipeline for thesis slides."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#333", fontsize=9):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=fc,
            ec=ec,
            lw=1.2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2, color="#444"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=12,
                color=color,
                lw=1.5,
            )
        )

    ax.text(
        6,
        6.65,
        "Wrong linking in vault/FPE pseudonym RAG",
        ha="center",
        fontsize=14,
        fontweight="bold",
    )

    # Row 1: user path
    box(
        0.3,
        4.8,
        2.4,
        1.0,
        "User query\njohn@client.com\n+ RRN, card, IP…",
        "#E8F4FC",
    )
    arrow(2.7, 5.3, 3.5, 5.3)
    box(
        3.5,
        4.8,
        2.2,
        1.0,
        "Tokenize\nquery PII → surrogates",
        "#FFF3CD",
    )
    arrow(5.7, 5.3, 6.5, 5.3)
    box(
        6.5,
        4.8,
        2.6,
        1.0,
        "Retrieve chunks\n(mixed customers,\nsurrogate tokens)",
        "#FFF3CD",
    )
    arrow(9.1, 5.3, 9.7, 5.3)
    box(9.7, 4.8, 2.0, 1.0, "LLM answer\n(surrogate IDs)", "#FFF3CD")

    # Wrong link highlight
    box(
        6.3,
        3.55,
        3.0,
        0.95,
        "⚠ Wrong linking:\nLLM binds query surrogate\nto another customer's record",
        "#FCE4E4",
        ec=GAP_COLOR,
        fontsize=8.5,
    )
    arrow(7.8, 4.8, 7.8, 4.52, color=GAP_COLOR)

    # Row 2: detokenize
    arrow(10.7, 4.8, 10.7, 3.9)
    box(
        9.5,
        2.85,
        2.4,
        1.0,
        "Detokenize answer\n100% token restore",
        "#E8F8E8",
        ec=DETOK_COLOR,
    )
    arrow(9.5, 3.35, 8.3, 3.35)
    box(
        6.0,
        2.85,
        2.2,
        1.0,
        "UX answer\njohn@client.com shown\nbut wrong incident/log",
        "#FCE4E4",
        ec=GAP_COLOR,
    )

    # Row 3: judges
    arrow(7.1, 2.85, 7.1, 2.1)
    box(
        5.5,
        1.15,
        3.2,
        0.9,
        "Primary judge: tokenized answer\nfaith ≈ 3.9–4.0 (fair to LLM)",
        "#E8F0FA",
        ec=PRIMARY_COLOR,
        fontsize=8.5,
    )
    arrow(7.1, 2.85, 4.0, 2.1, color=UX_COLOR)
    box(
        1.0,
        1.15,
        3.5,
        0.9,
        "UX judge: original Q + plaintext answer\nfaith ≈ 1.9–2.1 (wrong entity link)",
        "#FCE4E4",
        ec=UX_COLOR,
        fontsize=8.5,
    )

    # Example callout
    box(
        0.5,
        0.15,
        11.0,
        0.85,
        "Example (privacy_q1, vault): primary faith 5.0 vs UX faith 1.0 — "
        "detokenize restores RRN/card/key strings, but they belong to a different customer's log.",
        "#F8F8F8",
        ec="#999",
        fontsize=8.5,
    )

    legend_handles = [
        mpatches.Patch(color="#FFF3CD", label="Pseudonym pipeline"),
        mpatches.Patch(color="#E8F8E8", label="Detokenize OK"),
        mpatches.Patch(color="#FCE4E4", label="Wrong linking / UX failure"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "wrong_linking_flow.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_markdown(by_mode: dict) -> None:
    lines = [
        "# Wrong linking visualization",
        "",
        "Pseudonym eval (privacy suite, `runs/pseudonym_eval_report_cloud_v2.json`).",
        "",
        "## What is wrong linking?",
        "",
        "Vault/FPE replace PII with **surrogate tokens** in query and retrieved context. "
        "The LLM may **associate a query surrogate with another customer's record** in mixed-PII corpora. "
        "Detokenize then restores the **correct plaintext strings** (detok_in_answer = 100%), "
        "but the **semantic link** (which customer owns which log) is wrong in the final UX answer.",
        "",
        "## Figures",
        "",
        "| Figure | Description |",
        "|--------|-------------|",
        "| `figures/wrong_linking_flow.png` | Conceptual pipeline: tokenize → wrong surrogate binding → detokenize OK → UX judge fails |",
        "| `figures/wrong_linking_faith_gap.png` | Aggregate primary vs UX faithfulness by mode (privacy suite) |",
        "| `figures/wrong_linking_per_query.png` | Per-query gap for vault and FPE |",
        "",
        "## Aggregate (privacy suite, n=4 queries × 3 trials)",
        "",
        "| Mode | Primary faith | UX faith | detok_in_answer | Gap (primary − UX) |",
        "|------|---------------|----------|-----------------|----------------------|",
    ]
    for m in MODES:
        pf = by_mode[m]["judge"]["faithfulness"]
        uf = by_mode[m]["judge_user"]["faithfulness"]
        det = by_mode[m].get("avg_detokenize_in_answer_success_rate")
        det_s = "n/a" if det is None else f"{det * 100:.0f}%"
        lines.append(f"| {MODE_LABELS[m]} | {pf:.2f} | {uf:.2f} | {det_s} | {pf - uf:.2f} |")

    lines.extend(
        [
            "",
            "**Takeaway:** Vault/FPE show a large primary→UX faith gap (~2.0) despite 100% detokenize success. "
            "Redaction has no detokenize step and similar primary/UX scores.",
            "",
            "## Regenerate",
            "",
            "```bash",
            "python scripts/plot_wrong_linking.py",
            "```",
            "",
        ]
    )
    (ROOT / "reports" / "wrong_linking_visualization.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = _load_report()
    by_mode = _privacy_by_mode(report)
    plot_faith_gap(by_mode)
    plot_per_query_gap(by_mode)
    plot_flow_diagram()
    write_markdown(by_mode)
    print(f"Wrote figures to {OUT}/wrong_linking_*.png")
    print(f"Wrote {ROOT / 'reports' / 'wrong_linking_visualization.md'}")


if __name__ == "__main__":
    main()
