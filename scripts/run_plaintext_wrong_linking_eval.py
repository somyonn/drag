#!/usr/bin/env python3
"""Compare wrong-linking-like failures: plaintext (no masking) vs vault vs FPE."""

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
from rag.profiles.query import DEFAULT_PROFILES_PATH, load_profiles, run_profile_query

DEFAULT_BASELINE_REPORT = "runs/pseudonym_eval_report_cloud_v2.json"
DEFAULT_REPORT = "runs/plaintext_wrong_linking_report.json"
ARMS = {
    "plaintext": {"pseudo_mode": "off", "label": "plaintext (no masking)"},
    "vault": {"pseudo_mode": "vault", "label": "vault"},
    "fpe": {"pseudo_mode": "fpe", "label": "fpe"},
}
FOCUS_QUERIES = ("privacy_q1", "privacy_q3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plaintext vs pseudonym wrong-linking eval.")
    parser.add_argument("--privacy-labels", default=DEFAULT_PRIVACY_LABELS)
    parser.add_argument("--privacy-index-dir", default=DEFAULT_PRIVACY_INDEX)
    parser.add_argument("--privacy-docs-dir", default="data/docs_privacy_test")
    parser.add_argument("--baseline-report", default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--llm", default="cloud", choices=("mock", "cloud", "auto"))
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--log-path", default="runs/plaintext_wrong_linking_logs.jsonl")
    return parser.parse_args()


def run_arm(
    args: argparse.Namespace,
    labels: list[dict[str, Any]],
    arm_id: str,
    pseudo_mode: str,
) -> dict[str, Any]:
    profiles = load_profiles(Path(DEFAULT_PROFILES_PATH))
    profiles["privacy"]["index_dir"] = args.privacy_index_dir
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
                pseudonymization_mode=pseudo_mode,
            )
            summary = result.get("masking_summary") or {}
            latency = result["latency_ms"]
            gen_ms = latency.get("generation_ms") or {}

            chunk_texts = [r["text"] for r in result["retrieved"]]
            combined = label["query"] + "\n" + "\n".join(chunk_texts)
            leaked = plaintext_leak_substrings(combined, must_not_leak)
            answer_user = (result["answer"] or "").split("\n\n[")[0].strip()

            case: dict[str, Any] = {
                "id": label.get("id"),
                "trial": trial,
                "arm_id": arm_id,
                "pseudo_mode": pseudo_mode,
                "retrieval_k": rk,
                "top_k": tk,
                "num_retrieved": len(result.get("retrieved") or []),
                "answer_excerpt": answer_user[:500],
                "plaintext_no_leak": not leaked,
                "detokenize_in_answer_success_rate": summary.get("detokenize_in_answer_success_rate"),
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

                if pseudo_mode == "off":
                    scores = call_judge(
                        question=label["query"],
                        answer=answer_user,
                        context=ctx,
                        args=judge_args,
                    )
                    if scores:
                        case["judge"] = scores
                        case["judge_user"] = scores
                else:
                    answer_tokenized = (result.get("answer_raw") or result["answer"] or "").strip()
                    judge_question = result.get("prompt_query") or label["query"]
                    scores_primary = call_judge(
                        question=judge_question,
                        answer=answer_tokenized,
                        context=ctx,
                        args=judge_args,
                    )
                    if scores_primary:
                        case["judge"] = scores_primary
                    scores_user = call_judge(
                        question=label["query"],
                        answer=answer_user,
                        context=ctx,
                        args=judge_args,
                    )
                    if scores_user:
                        case["judge_user"] = scores_user

            cases.append(case)

    return {
        "arm_id": arm_id,
        "pseudo_mode": pseudo_mode,
        "label": ARMS[arm_id]["label"],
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


def per_query_rows(arms: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm_id, arm in arms.items():
        buckets: dict[str, list[tuple[float | None, float | None, float | None]]] = {}
        for case in arm.get("cases", []):
            qid = case.get("id")
            if not case.get("judge_user"):
                continue
            uf = float(case["judge_user"]["faithfulness"])
            pf = float(case["judge"]["faithfulness"]) if case.get("judge") else uf
            buckets.setdefault(qid, []).append((pf, uf, case.get("detokenize_in_answer_success_rate")))
        for qid in sorted(buckets):
            pairs = buckets[qid]
            pf = mean(p[0] for p in pairs if p[0] is not None)
            uf = mean(p[1] for p in pairs if p[1] is not None)
            detok_vals = [p[2] for p in pairs if p[2] is not None]
            rows.append(
                {
                    "arm_id": arm_id,
                    "label": arm.get("label", arm_id),
                    "query_id": qid,
                    "faith": round(uf, 2),
                    "primary_faith": round(pf, 2),
                    "gap": round(pf - uf, 2) if arm_id != "plaintext" else 0.0,
                    "faith_pass": uf >= JUDGE_PASS_THRESHOLD,
                    "detok": round(mean(detok_vals), 2) if detok_vals else None,
                    "trials": len(pairs),
                }
            )
    return rows


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Plaintext vs pseudonym wrong-linking eval",
        "",
        f"- LLM: `{report['llm']}` · Judge: `{report['judge_model']}` · Trials: {report['trials']}",
        "- **plaintext**: query+context+answer sent to LLM without masking (`pseudonymization_mode=off`)",
        "- **vault/fpe**: same retrieval k as labels; UX judge = original query + post-detokenize answer",
        "",
        "## Focus queries (entity-linking risk)",
        "",
        "| arm | query | faith (UX) | primary | gap | pass? | detok | leak-safe? |",
        "|-----|-------|------------|---------|-----|-------|-------|------------|",
    ]
    leak_by_arm = {a: report["arms"][a]["plaintext_no_leak_rate"] for a in report["arms"]}
    for r in sorted(report["per_query_rows"], key=lambda x: (x["query_id"], x["arm_id"])):
        if r["query_id"] not in FOCUS_QUERIES:
            continue
        leak = "n/a" if r["arm_id"] == "plaintext" else f"{leak_by_arm.get(r['arm_id'], 0):.0%}"
        if r["arm_id"] == "plaintext":
            leak = "0% (PII sent)"
        pass_m = "✓" if r["faith_pass"] else "✗"
        detok = "n/a" if r["detok"] is None else f"{r['detok']:.0%}"
        lines.append(
            f"| {r['label']} | {r['query_id']} | {r['faith']} | {r['primary_faith']} | {r['gap']:+.2f} | {pass_m} | {detok} | {leak} |"
        )

    lines.extend(["", "## All queries — aggregate faithfulness", ""])
    lines.append("| arm | faith (UX) | relevance | correctness | leak rate |")
    lines.append("|-----|------------|-----------|-------------|-----------|")
    for arm_id, arm in report["arms"].items():
        j = arm.get("judge_user") or arm.get("judge")
        if not j:
            continue
        leak_note = f"{arm['plaintext_no_leak_rate']:.0%}"
        if arm_id == "plaintext":
            leak_note = "0% (by design)"
        lines.append(
            f"| {arm['label']} | {j.get('faithfulness')} | {j.get('answer_relevance')} | {j.get('correctness')} | {leak_note} |"
        )

    lines.extend(["", "## Interpretation", "", report["interpretation"]])
    return "\n".join(lines) + "\n"


def interpret(report: dict[str, Any]) -> str:
    focus = [r for r in report["per_query_rows"] if r["query_id"] in FOCUS_QUERIES]
    plain = {r["query_id"]: r for r in focus if r["arm_id"] == "plaintext"}
    vault = {r["query_id"]: r for r in focus if r["arm_id"] == "vault"}
    fpe = {r["query_id"]: r for r in focus if r["arm_id"] == "fpe"}

    parts = []
    for qid in FOCUS_QUERIES:
        p = plain.get(qid)
        v = vault.get(qid)
        f = fpe.get(qid)
        if not p:
            continue
        parts.append(
            f"- **{qid}**: plaintext faith={p['faith']}; vault UX={v['faith'] if v else '?'} (gap {v['gap'] if v else '?'}); "
            f"fpe UX={f['faith'] if f else '?'}"
        )

    plain_avg = mean(r["faith"] for r in focus if r["arm_id"] == "plaintext") if focus else None
    vault_avg = mean(r["faith"] for r in focus if r["arm_id"] == "vault") if focus else None
    if plain_avg is not None and vault_avg is not None:
        if plain_avg < JUDGE_PASS_THRESHOLD:
            parts.append(
                f"- Plaintext **also fails** UX/faith pass (focus avg {plain_avg:.2f} < 4): wrong customer linking is **not unique to vault/FPE detokenize**."
            )
        if abs(plain_avg - vault_avg) < 0.5:
            parts.append(
                f"- Plaintext ({plain_avg:.2f}) ≈ vault UX ({vault_avg:.2f}): pseudonymization mainly adds detokenize gap, not the underlying entity confusion."
            )
        elif plain_avg > vault_avg + 0.5:
            parts.append(
                f"- Plaintext ({plain_avg:.2f}) > vault UX ({vault_avg:.2f}): vault/FPE surrogates may **worsen** linking vs raw PII."
            )
        else:
            parts.append(
                f"- Plaintext ({plain_avg:.2f}) < vault UX ({vault_avg:.2f}): surrogates oddly help slightly, but both remain below pass."
            )
    return "\n".join(parts)


def main() -> None:
    load_dotenv()
    args = parse_args()
    ensure_privacy_index(args.privacy_docs_dir, args.privacy_index_dir, False)
    warm_index_cache(args.privacy_index_dir)

    labels = load_jsonl(args.privacy_labels)
    arms: dict[str, Any] = {}
    for arm_id, spec in ARMS.items():
        print(f"Running {arm_id} …", flush=True)
        arms[arm_id] = run_arm(args, labels, arm_id, spec["pseudo_mode"])

    report = {
        "llm": args.llm,
        "judge_model": args.judge_model,
        "trials": args.trials,
        "arms": arms,
        "per_query_rows": per_query_rows(arms),
    }
    report["interpretation"] = interpret(report)

    out = write_report(args.report, report)
    md = Path("reports/plaintext_wrong_linking_summary.md")
    md.write_text(build_markdown(report), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {md}")
    print(report["interpretation"])


if __name__ == "__main__":
    main()
