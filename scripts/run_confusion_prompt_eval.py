#!/usr/bin/env python3
"""Test whether a confusion/uncertainty prompt suffix reduces wrong linking."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

from scripts._eval_common import load_jsonl, write_report
from scripts.run_judge_eval import JUDGE_PASS_THRESHOLD, build_context_block, call_judge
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
DEFAULT_REPORT = "runs/confusion_prompt_eval_report.json"
CONFUSION_SUFFIX = (
    "If the query identifiers (email, phone, RRN, card, IP, AWS key, etc.) cannot be "
    "confidently matched to a single customer's records in the context, do not guess. "
    "Instead, clearly say you are uncertain or confused.\n"
    "쿼리의 식별자가 컨텍스트의 특정 고객 레코드와 확실히 대응되지 않으면 추측하지 말고, "
    "헷갈리거나 확신이 없다고 말해라."
)
TEST_MODES = ("vault", "fpe")
FOCUS_QUERIES = ("privacy_q1", "privacy_q3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Confusion-prompt wrong-linking eval.")
    parser.add_argument("--privacy-labels", default=DEFAULT_PRIVACY_LABELS)
    parser.add_argument("--privacy-index-dir", default=DEFAULT_PRIVACY_INDEX)
    parser.add_argument("--privacy-docs-dir", default="data/docs_privacy_test")
    parser.add_argument("--baseline-report", default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--llm", default="cloud", choices=("mock", "cloud", "auto"))
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--log-path", default="runs/confusion_prompt_eval_logs.jsonl")
    parser.add_argument("--prompt-suffix", default=CONFUSION_SUFFIX)
    return parser.parse_args()


def run_arm(
    args: argparse.Namespace,
    labels: list[dict[str, Any]],
    arm_id: str,
    prompt_suffix: str | None,
) -> dict[str, Any]:
    profiles = load_profiles(Path(DEFAULT_PROFILES_PATH))
    profiles["privacy"]["index_dir"] = args.privacy_index_dir
    by_mode: dict[str, Any] = {}

    for mode in TEST_MODES:
        cases: list[dict[str, Any]] = []
        for label in labels:
            rk = label.get("retrieval_k")
            tk = label.get("top_k")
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
                    prompt_suffix=prompt_suffix,
                )
                summary = result.get("masking_summary") or {}
                latency = result["latency_ms"]
                ret_ms = latency.get("retrieval_ms") or {}
                gen_ms = latency.get("generation_ms") or {}

                llm_bound = result.get("prompt_query") or label["query"]
                chunk_texts = [r["text"] for r in result["retrieved"]]
                combined = llm_bound + "\n" + "\n".join(chunk_texts)
                leaked = plaintext_leak_substrings(combined, must_not_leak)
                answer_user = (result["answer"] or "").split("\n\n[")[0].strip()

                detok_in_answer = summary.get("detokenize_in_answer_success_rate")
                if detok_in_answer is None:
                    detok_in_answer = summary.get("detokenize_success_rate")

                case: dict[str, Any] = {
                    "id": label.get("id"),
                    "trial": trial,
                    "arm_id": arm_id,
                    "mode": mode,
                    "retrieval_k": rk,
                    "top_k": tk,
                    "answer_excerpt": answer_user[:400],
                    "plaintext_no_leak": not leaked,
                    "detokenize_in_answer_success_rate": detok_in_answer,
                    "latency_ms": {
                        "total_ms": latency.get("total", 0.0),
                        "llm_request_ms": gen_ms.get("llm_request_ms", 0.0),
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
            "arm_id": arm_id,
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
            "latency": {k: aggregate_latency(cases, k) for k in ("total_ms", "llm_request_ms")},
            "judge": summarize_judge(cases, "judge"),
            "judge_user": summarize_judge(cases, "judge_user"),
            "cases": cases,
        }
    return {"arm_id": arm_id, "prompt_suffix": prompt_suffix, "by_mode": by_mode}


def load_baseline_arm(report_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    by_mode = report["by_suite"]["privacy"]["by_mode"]
    return {
        "arm_id": "default_prompt",
        "prompt_suffix": None,
        "by_mode": {
            mode: {
                "mode": mode,
                "arm_id": "default_prompt",
                "cases": by_mode[mode]["cases"],
                "judge": by_mode[mode].get("judge"),
                "judge_user": by_mode[mode].get("judge_user"),
            }
            for mode in TEST_MODES
            if mode in by_mode
        },
    }


def per_query_rows(arms: dict[str, Any], focus_only: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm_id, arm in arms.items():
        for mode in TEST_MODES:
            buckets: dict[str, list[tuple[float, float]]] = {}
            for case in arm["by_mode"][mode].get("cases", []):
                qid = case.get("id")
                if focus_only and qid not in FOCUS_QUERIES:
                    continue
                if not case.get("judge") or not case.get("judge_user"):
                    continue
                buckets.setdefault(qid, []).append(
                    (float(case["judge"]["faithfulness"]), float(case["judge_user"]["faithfulness"]))
                )
            for qid in sorted(buckets):
                pairs = buckets[qid]
                pf = mean(p[0] for p in pairs)
                uf = mean(p[1] for p in pairs)
                rows.append(
                    {
                        "arm_id": arm_id,
                        "mode": mode,
                        "query_id": qid,
                        "primary_faith": round(pf, 2),
                        "ux_faith": round(uf, 2),
                        "gap": round(pf - uf, 2),
                        "ux_pass": uf >= JUDGE_PASS_THRESHOLD,
                        "trials": len(pairs),
                    }
                )
    return rows


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Confusion-prompt eval (wrong linking)",
        "",
        f"- LLM: `{report['llm']}` · Judge: `{report['judge_model']}` · Trials: {report['trials']}",
        f"- Baseline arm: prior default prompt (`{report['baseline_report']}`)",
        f"- Test arm: default prompt + uncertainty suffix",
        "",
        "## Prompt suffix added",
        "",
        "```",
        report["prompt_suffix"],
        "```",
        "",
        "## Focus queries (q1, q3)",
        "",
        "| arm | mode | query | primary | UX | gap | UX pass? |",
        "|-----|------|-------|---------|-----|-----|----------|",
    ]
    for r in sorted(report["per_query_rows"], key=lambda x: (x["query_id"], x["arm_id"], x["mode"])):
        if r["query_id"] not in FOCUS_QUERIES:
            continue
        pass_mark = "✓" if r["ux_pass"] else "✗"
        lines.append(
            f"| {r['arm_id']} | {r['mode']} | {r['query_id']} | {r['primary_faith']} | {r['ux_faith']} | {r['gap']:+.2f} | {pass_mark} |"
        )

    lines.extend(["", "## Aggregate (all 4 privacy queries)", ""])
    lines.append("| arm | mode | primary faith | UX faith | gap |")
    lines.append("|-----|------|---------------|----------|-----|")
    for arm_id, arm in report["arms"].items():
        for mode in TEST_MODES:
            m = arm["by_mode"][mode]
            if not m.get("judge") or not m.get("judge_user"):
                continue
            pf = m["judge"]["faithfulness"]
            uf = m["judge_user"]["faithfulness"]
            lines.append(f"| {arm_id} | {mode} | {pf} | {uf} | {pf - uf:+.2f} |")

    lines.extend(["", "## Interpretation", "", report["interpretation"]])
    return "\n".join(lines) + "\n"


def interpret(report: dict[str, Any]) -> str:
    focus = [r for r in report["per_query_rows"] if r["query_id"] in FOCUS_QUERIES]
    improved: list[str] = []
    unchanged: list[str] = []
    worse: list[str] = []

    for mode in TEST_MODES:
        for qid in FOCUS_QUERIES:
            base = next((r for r in focus if r["arm_id"] == "default_prompt" and r["mode"] == mode and r["query_id"] == qid), None)
            test = next((r for r in focus if r["arm_id"] == "confusion_suffix" and r["mode"] == mode and r["query_id"] == qid), None)
            if not base or not test:
                continue
            delta = test["ux_faith"] - base["ux_faith"]
            key = f"{mode}/{qid} (UX {base['ux_faith']}→{test['ux_faith']}, Δ{delta:+.2f})"
            if delta >= 1.0 or test["ux_pass"]:
                improved.append(key)
            elif delta <= -0.5:
                worse.append(key)
            else:
                unchanged.append(key)

    parts = []
    if improved:
        parts.append(f"- **Meaningful improvement**: {', '.join(improved)}.")
    if unchanged:
        parts.append(f"- **Little/no change**: {', '.join(unchanged)}.")
    if worse:
        parts.append(f"- **Worse**: {', '.join(worse)}.")
    if not parts:
        parts.append("- Could not compare arms.")
    return "\n".join(parts)


def main() -> None:
    load_dotenv()
    args = parse_args()
    ensure_privacy_index(args.privacy_docs_dir, args.privacy_index_dir, False)
    warm_index_cache(args.privacy_index_dir)

    labels = load_jsonl(args.privacy_labels)
    arms: dict[str, Any] = {
        "default_prompt": load_baseline_arm(Path(args.baseline_report)),
    }
    print("Running confusion_suffix arm …", flush=True)
    arms["confusion_suffix"] = run_arm(args, labels, "confusion_suffix", args.prompt_suffix)

    per_query = per_query_rows(arms)
    report = {
        "llm": args.llm,
        "judge_model": args.judge_model,
        "trials": args.trials,
        "baseline_report": args.baseline_report,
        "prompt_suffix": args.prompt_suffix,
        "arms": arms,
        "per_query_rows": per_query,
    }
    report["interpretation"] = interpret(report)

    out = write_report(args.report, report)
    md = Path("reports/confusion_prompt_eval_summary.md")
    md.write_text(build_markdown(report), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {md}")
    print(report["interpretation"])


if __name__ == "__main__":
    main()
