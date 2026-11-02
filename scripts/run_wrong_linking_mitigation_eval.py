#!/usr/bin/env python3
"""Test whether narrower retrieval mitigates vault/FPE wrong linking on privacy suite.

Compares:
  - baseline (per-query k from labels — reference from prior report)
  - k1: retrieval_k=1, top_k=1, dedup_doc rerank (privacy profile)
  - dedup_6_3: retrieval_k=6, top_k=3, dedup_doc rerank

Runs vault + fpe only (modes where wrong linking was observed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

from scripts._eval_common import load_jsonl, write_report
from scripts.run_judge_eval import JUDGE_AXES, JUDGE_PASS_THRESHOLD, build_context_block, call_judge
from scripts.run_pseudonym_eval import (
    DEFAULT_PRIVACY_INDEX,
    DEFAULT_PRIVACY_LABELS,
    aggregate_latency,
    ensure_privacy_index,
    plaintext_leak_substrings,
    summarize_judge,
)
from rag.indexing.cache import warm_index_cache
from rag.profiles.query import DEFAULT_PROFILES_PATH, load_profiles, redact_with_counts, run_profile_query

DEFAULT_BASELINE_REPORT = "runs/pseudonym_eval_report_cloud_v2.json"
DEFAULT_REPORT = "runs/wrong_linking_mitigation_report.json"
MITIGATION_CONFIGS = {
    "k1": {"retrieval_k": 1, "top_k": 1, "label": "k=1 (dedup_doc)"},
    "dedup_6_3": {"retrieval_k": 6, "top_k": 3, "label": "(6,3) + dedup_doc"},
}
TEST_MODES = ("vault", "fpe")
FOCUS_QUERIES = ("privacy_q1", "privacy_q3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wrong-linking mitigation eval (privacy suite).")
    parser.add_argument("--privacy-labels", default=DEFAULT_PRIVACY_LABELS)
    parser.add_argument("--privacy-index-dir", default=DEFAULT_PRIVACY_INDEX)
    parser.add_argument("--privacy-docs-dir", default="data/docs_privacy_test")
    parser.add_argument("--baseline-report", default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--llm", default="cloud", choices=("mock", "cloud", "auto"))
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--log-path", default="runs/wrong_linking_mitigation_logs.jsonl")
    parser.add_argument("--query-ids", default="", help="Comma-separated privacy query ids (default: all)")
    return parser.parse_args()


def load_baseline_cases(report_path: Path, modes: tuple[str, ...]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """config_id -> mode -> cases from prior pseudonym eval (per-label retrieval k)."""
    if not report_path.exists():
        return {}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, list[dict[str, Any]]]] = {"baseline": {}}
    by_mode = report.get("by_suite", {}).get("privacy", {}).get("by_mode", {})
    for mode in modes:
        cases = by_mode.get(mode, {}).get("cases", [])
        out["baseline"][mode] = deepcopy(cases)
    return out


def run_config(
    args: argparse.Namespace,
    labels: list[dict[str, Any]],
    config_id: str,
    config: dict[str, Any],
    modes: tuple[str, ...],
) -> dict[str, Any]:
    profiles = load_profiles(Path(DEFAULT_PROFILES_PATH))
    profiles["privacy"]["index_dir"] = args.privacy_index_dir
    rk = config["retrieval_k"]
    tk = config["top_k"]

    by_mode: dict[str, Any] = {}
    for mode in modes:
        cases: list[dict[str, Any]] = []
        for label in labels:
            must_not_leak = list(label.get("must_not_leak_substrings") or [])
            for trial in range(args.trials):
                result = run_profile_query(
                    query=label["query"],
                    profile_name="privacy",
                    profiles=profiles,
                    llm_name=args.llm,
                    log_path=Path(args.log_path),
                    skip_external_sync=True,
                    top_k=tk,
                    retrieval_k=rk,
                    pseudonymization_mode=mode,
                )
                summary = result.get("masking_summary") or {}
                latency = result["latency_ms"]
                ret_ms = latency.get("retrieval_ms") or {}
                gen_ms = latency.get("generation_ms") or {}

                llm_bound = result.get("prompt_query") or label["query"]
                chunk_texts = [r["text"] for r in result["retrieved"]]
                combined = llm_bound + "\n" + "\n".join(chunk_texts)
                leaked = plaintext_leak_substrings(combined, must_not_leak)

                detok_in_answer = summary.get("detokenize_in_answer_success_rate")
                if detok_in_answer is None:
                    detok_in_answer = summary.get("detokenize_success_rate")

                aggressive_residual: dict[str, int] = {}
                for text in chunk_texts:
                    for k, v in dict(redact_with_counts(text, level="aggressive")[1]).items():
                        aggressive_residual[k] = aggressive_residual.get(k, 0) + v

                case: dict[str, Any] = {
                    "id": label.get("id"),
                    "suite": "privacy",
                    "trial": trial,
                    "config_id": config_id,
                    "retrieval_k": rk,
                    "top_k": tk,
                    "rerank": profiles["privacy"].get("rerank", "dedup_doc"),
                    "mode": mode,
                    "num_retrieved": len(result.get("retrieved") or []),
                    "retrieved_uris": [r.get("uri") for r in result.get("retrieved") or []],
                    "is_mock_answer": result["is_mock_answer"],
                    "plaintext_leak_substrings": leaked,
                    "plaintext_no_leak": not leaked,
                    "aggressive_detector_hits_in_context": aggressive_residual,
                    "detokenize_in_answer_success_rate": detok_in_answer,
                    "latency_ms": {
                        "tokenize_ms": ret_ms.get("privacy_tokenize_ms", 0.0),
                        "detokenize_ms": gen_ms.get("privacy_detokenize_ms", 0.0),
                        "llm_request_ms": gen_ms.get("llm_request_ms", 0.0),
                        "total_ms": latency.get("total", 0.0),
                    },
                }

                use_judge = (
                    args.llm == "cloud"
                    and not args.skip_judge
                    and args.judge_model
                    and not result["is_mock_answer"]
                )
                if use_judge:
                    ctx = build_context_block(result["retrieved"], max_chunks=8, max_chars=900)
                    judge_args = argparse.Namespace(judge_model=args.judge_model, judge_timeout=40)
                    answer_tokenized = (result.get("answer_raw") or result["answer"] or "").strip()
                    answer_user = (result["answer"] or "").split("\n\n[")[0].strip()
                    judge_question = result.get("prompt_query") or label["query"]

                    scores_tokenized = call_judge(
                        question=judge_question,
                        answer=answer_tokenized,
                        context=ctx,
                        args=judge_args,
                    )
                    if scores_tokenized:
                        case["judge"] = scores_tokenized

                    scores_user = call_judge(
                        question=label["query"],
                        answer=answer_user,
                        context=ctx,
                        args=judge_args,
                    )
                    if scores_user:
                        case["judge_user"] = scores_user

                cases.append(case)

        by_mode[mode] = {
            "mode": mode,
            "config_id": config_id,
            "retrieval_k": rk,
            "top_k": tk,
            "num_cases": len(cases),
            "plaintext_no_leak_rate": round(
                sum(1 for c in cases if c["plaintext_no_leak"]) / len(cases), 4
            ) if cases else 0.0,
            "avg_detokenize_in_answer_success_rate": round(
                mean(
                    c["detokenize_in_answer_success_rate"]
                    for c in cases
                    if c["detokenize_in_answer_success_rate"] is not None
                ),
                4,
            ) if any(c["detokenize_in_answer_success_rate"] is not None for c in cases) else None,
            "latency": {k: aggregate_latency(cases, k) for k in ("tokenize_ms", "detokenize_ms", "llm_request_ms", "total_ms")},
            "judge": summarize_judge(cases, "judge"),
            "judge_user": summarize_judge(cases, "judge_user"),
            "cases": cases,
        }
    return {
        "config_id": config_id,
        "label": config["label"],
        "retrieval_k": rk,
        "top_k": tk,
        "rerank": profiles["privacy"].get("rerank", "dedup_doc"),
        "by_mode": by_mode,
    }


def per_query_faith_table(
    config_results: dict[str, Any],
    mode: str,
    query_ids: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_id, cfg in config_results.items():
        arm = cfg.get("by_mode", {}).get(mode)
        if not arm:
            if config_id == "baseline":
                arm = {"cases": cfg.get(mode, [])}
            else:
                continue
        buckets: dict[str, list[tuple[float, float, float]]] = {}
        for case in arm.get("cases", []):
            qid = case.get("id")
            if query_ids and qid not in query_ids:
                continue
            if not case.get("judge") or not case.get("judge_user"):
                continue
            buckets.setdefault(qid, []).append(
                (
                    float(case["judge"]["faithfulness"]),
                    float(case["judge_user"]["faithfulness"]),
                    float(case.get("detokenize_in_answer_success_rate") or 0.0),
                )
            )
        for qid in sorted(buckets):
            pairs = buckets[qid]
            pf = mean(p[0] for p in pairs)
            uf = mean(p[1] for p in pairs)
            detok = mean(p[2] for p in pairs)
            rows.append(
                {
                    "config_id": config_id,
                    "config_label": cfg.get("label", config_id),
                    "mode": mode,
                    "query_id": qid,
                    "primary_faith": round(pf, 2),
                    "ux_faith": round(uf, 2),
                    "gap": round(pf - uf, 2),
                    "ux_pass": uf >= JUDGE_PASS_THRESHOLD,
                    "detok_in_answer": round(detok, 2) if detok else None,
                    "trials": len(pairs),
                }
            )
    return rows


def build_summary_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Wrong linking mitigation eval",
        "",
        f"- Generator: `{report.get('llm')}` · Judge: `{report.get('judge_model')}` · Trials: {report.get('trials')}",
        f"- Modes tested: {', '.join(report.get('modes', []))}",
        f"- Baseline reference: `{report.get('baseline_report')}` (per-query k from labels)",
        "",
        "## Configurations",
        "",
        "| config | retrieval | rerank |",
        "|--------|-----------|--------|",
        "| baseline | per-query (q1: 10→6, q2: 10→5, q3: 10→5, q4: 8→4) | dedup_doc |",
    ]
    for cid, cfg in report["configs"].items():
        if cid == "baseline":
            continue
        lines.append(f"| {cfg['label']} | {cfg['retrieval_k']}→{cfg['top_k']} | {cfg['rerank']} |")

    lines.extend(["", "## Focus queries (q1, q3) — UX faithfulness ≥ 4 = resolved", ""])
    for mode in report["modes"]:
        lines.append(f"### {mode.upper()}")
        lines.append("")
        lines.append("| config | query | primary faith | UX faith | gap | UX pass? | detok |")
        lines.append("|--------|-------|---------------|----------|-----|----------|-------|")
        rows = [
            r for r in report["per_query_rows"]
            if r["mode"] == mode and r["query_id"] in FOCUS_QUERIES
        ]
        for r in sorted(rows, key=lambda x: (x["query_id"], x["config_id"])):
            detok = "n/a" if r["detok_in_answer"] is None else f"{r['detok_in_answer']:.0%}"
            ux_pass = "✓" if r["ux_pass"] else "✗"
            lines.append(
                f"| {r['config_label']} | {r['query_id']} | {r['primary_faith']} | {r['ux_faith']} | {r['gap']:+.2f} | {ux_pass} | {detok} |"
            )
        lines.append("")

    lines.extend(["## All privacy queries — aggregate UX faith", ""])
    lines.append("| config | mode | primary faith | UX faith | gap |")
    lines.append("|--------|------|---------------|----------|-----|")
    for cid, cfg in report["configs"].items():
        for mode in report["modes"]:
            arm = cfg.get("by_mode", {}).get(mode)
            if not arm or not arm.get("judge") or not arm.get("judge_user"):
                continue
            pf = arm["judge"]["faithfulness"]
            uf = arm["judge_user"]["faithfulness"]
            label = cfg.get("label", cid)
            lines.append(f"| {label} | {mode} | {pf} | {uf} | {pf - uf:+.2f} |")

    lines.extend(["", "## Interpretation", ""])
    lines.append(report.get("interpretation", "_See per-query table._"))
    return "\n".join(lines) + "\n"


def interpret_results(report: dict[str, Any]) -> str:
    focus = [r for r in report["per_query_rows"] if r["query_id"] in FOCUS_QUERIES]
    resolved: list[str] = []
    partial: list[str] = []
    still_bad: list[str] = []

    for r in focus:
        key = f"{r['config_label']} / {r['mode']} / {r['query_id']}"
        if r["ux_pass"] and r["gap"] <= 0.5:
            resolved.append(key)
        elif r["ux_faith"] >= 3.0 or r["gap"] < 1.0:
            partial.append(key)
        else:
            still_bad.append(key)

    parts = []
    if resolved:
        parts.append(f"- **Likely resolved** (UX faith ≥ 4, gap ≤ 0.5): {', '.join(resolved)}.")
    if partial:
        parts.append(f"- **Partial improvement** (UX faith ≥ 3 or gap < 1.0): {', '.join(partial)}.")
    if still_bad:
        parts.append(f"- **Still wrong-linking risk** (UX faith < 3, large gap): {', '.join(still_bad)}.")
    if not parts:
        parts.append("- Insufficient judge data; re-run with `--llm cloud` and API key.")
    return "\n".join(parts)


def main() -> None:
    load_dotenv()
    args = parse_args()
    ensure_privacy_index(args.privacy_docs_dir, args.privacy_index_dir, False)
    warm_index_cache(args.privacy_index_dir)

    labels = load_jsonl(args.privacy_labels)
    if args.query_ids.strip():
        wanted = {x.strip() for x in args.query_ids.split(",") if x.strip()}
        labels = [l for l in labels if l.get("id") in wanted]

    baseline_cases = load_baseline_cases(Path(args.baseline_report), TEST_MODES)
    config_results: dict[str, Any] = {
        "baseline": {
            "config_id": "baseline",
            "label": "baseline (per-query k)",
            "by_mode": {
                mode: {
                    "mode": mode,
                    "cases": baseline_cases.get("baseline", {}).get(mode, []),
                    "judge": summarize_judge(baseline_cases.get("baseline", {}).get(mode, []), "judge"),
                    "judge_user": summarize_judge(baseline_cases.get("baseline", {}).get(mode, []), "judge_user"),
                }
                for mode in TEST_MODES
            },
        }
    }

    for config_id, config in MITIGATION_CONFIGS.items():
        print(f"Running config {config_id} ({config['label']}) …", flush=True)
        config_results[config_id] = run_config(args, labels, config_id, config, TEST_MODES)

    per_query_rows: list[dict[str, Any]] = []
    for mode in TEST_MODES:
        per_query_rows.extend(per_query_faith_table(config_results, mode))

    report: dict[str, Any] = {
        "llm": args.llm,
        "judge_model": args.judge_model if not args.skip_judge else None,
        "trials": args.trials,
        "modes": list(TEST_MODES),
        "baseline_report": args.baseline_report,
        "configs": config_results,
        "per_query_rows": per_query_rows,
        "focus_queries": list(FOCUS_QUERIES),
    }
    report["interpretation"] = interpret_results(report)

    out = write_report(args.report, report)
    md_path = Path("reports/wrong_linking_mitigation_summary.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_summary_markdown(report), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {md_path}")
    print(report["interpretation"])


if __name__ == "__main__":
    main()
