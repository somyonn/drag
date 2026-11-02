#!/usr/bin/env python3
"""Compare privacy pseudonymization arms: redaction vs vault vs FPE.

Supports two query suites on their respective indexes:
  - general: official KB (``data/queries/pseudonym_kb_eval.jsonl``)
  - privacy: PII-heavy synthetic corpus (``data/queries/privacy_eval_labeled.jsonl``)

Reports per-suite and overall aggregates, optional LLM-as-judge (--llm cloud).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

from scripts._eval_common import load_jsonl, write_report
from scripts.run_judge_eval import JUDGE_AXES, JUDGE_PASS_THRESHOLD, build_context_block, call_judge
from rag.indexing.cache import warm_index_cache
from rag.pipeline import ingest_pipeline
from rag.profiles.privacy.factory import PSEUDONYMIZATION_MODES
from rag.profiles.query import DEFAULT_PROFILES_PATH, load_profiles, redact_with_counts, run_profile_query

DEFAULT_PRIVACY_LABELS = "data/queries/privacy_eval_labeled.jsonl"
DEFAULT_KB_LABELS = "data/queries/pseudonym_kb_eval.jsonl"
DEFAULT_PRIVACY_INDEX = "data/index/privacy_test"
DEFAULT_PRIVACY_DOCS = "data/docs_privacy_test"
DEFAULT_OFFICIAL_INDEX = "data/index/official"
DEFAULT_REPORT = "runs/pseudonym_eval_report.json"

PSEUDO_ARMS = PSEUDONYMIZATION_MODES
SUITES = ("general", "privacy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3-way pseudonymization eval (general + privacy suites).")
    parser.add_argument("--kb-labels", default=DEFAULT_KB_LABELS)
    parser.add_argument("--privacy-labels", default=DEFAULT_PRIVACY_LABELS)
    parser.add_argument("--suites", default="general,privacy", help="Comma-separated: general,privacy")
    parser.add_argument("--privacy-index-dir", default=DEFAULT_PRIVACY_INDEX)
    parser.add_argument("--privacy-docs-dir", default=DEFAULT_PRIVACY_DOCS)
    parser.add_argument("--official-index-dir", default=DEFAULT_OFFICIAL_INDEX)
    parser.add_argument("--llm", default="mock", choices=("mock", "cloud", "auto"))
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-judge even with cloud LLM")
    parser.add_argument("--trials", type=int, default=1, help="Repeat each query for latency variance")
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--log-path", default="runs/pseudonym_eval_logs.jsonl")
    parser.add_argument("--rebuild-privacy-index", action="store_true")
    return parser.parse_args()


def ensure_privacy_index(docs_dir: str, index_dir: str, rebuild: bool) -> None:
    meta = Path(index_dir) / "meta.json"
    if rebuild or not meta.exists():
        ingest_pipeline(docs_dir=docs_dir, index_dir=index_dir)


def load_suite_labels(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    selected = {s.strip() for s in args.suites.split(",") if s.strip()}
    out: dict[str, list[dict[str, Any]]] = {}
    if "general" in selected:
        out["general"] = load_jsonl(args.kb_labels)
    if "privacy" in selected:
        out["privacy"] = load_jsonl(args.privacy_labels)
    return out


def plaintext_leak_substrings(text: str, substrings: list[str]) -> list[str]:
    """Return original substrings still present verbatim in *text*."""
    return [s for s in substrings if s and s in text]


def aggregate_latency(cases: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [c["latency_ms"][key] for c in cases if c["latency_ms"].get(key) is not None]
    if not vals:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0}
    sorted_vals = sorted(vals)
    p50 = sorted_vals[len(sorted_vals) // 2]
    return {
        "mean": round(mean(vals), 3),
        "std": round(pstdev(vals), 3) if len(vals) > 1 else 0.0,
        "p50": round(p50, 3),
    }


def summarize_judge(cases: list[dict[str, Any]], key: str = "judge") -> dict[str, Any] | None:
    scores = [c[key] for c in cases if c.get(key)]
    if not scores:
        return None
    summary: dict[str, Any] = {"num_judged": len(scores)}
    for axis in JUDGE_AXES:
        vals = [int(s[axis]) for s in scores if axis in s]
        summary[axis] = round(mean(vals), 2) if vals else None
        summary[f"{axis}_pass_rate"] = round(
            sum(1 for s in scores if s.get(axis, 0) >= JUDGE_PASS_THRESHOLD) / len(scores), 2
        )
    return summary


def run_arm_on_suite(
    args: argparse.Namespace,
    labels: list[dict[str, Any]],
    suite: str,
    pseudo_mode: str,
) -> dict[str, Any]:
    profiles = load_profiles(Path(DEFAULT_PROFILES_PATH))
    cases: list[dict[str, Any]] = []

    for label in labels:
        index_dir = label.get("index_dir") or (
            args.official_index_dir if suite == "general" else args.privacy_index_dir
        )
        profiles["privacy"]["index_dir"] = index_dir
        must_not_leak = list(label.get("must_not_leak_substrings") or [])

        for trial in range(args.trials):
            result = run_profile_query(
                query=label["query"],
                profile_name="privacy",
                profiles=profiles,
                llm_name=args.llm,
                log_path=Path(args.log_path),
                skip_external_sync=True,
                top_k=label.get("top_k"),
                retrieval_k=label.get("retrieval_k"),
                pseudonymization_mode=pseudo_mode,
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
                "suite": suite,
                "trial": trial,
                "index_dir": index_dir,
                "is_mock_answer": result["is_mock_answer"],
                "plaintext_leak_substrings": leaked,
                "plaintext_no_leak": not leaked,
                "aggressive_detector_hits_in_context": aggressive_residual,
                "detokenize_in_answer_success_rate": detok_in_answer,
                "detokenize_session_success_rate": summary.get("detokenize_session_success_rate"),
                "detokenize_tokens_in_answer": summary.get("detokenize_tokens_in_answer"),
                "stage_counts": {
                    "query": summary.get("query", {}),
                    "context": summary.get("context", {}),
                    "answer": summary.get("answer", {}),
                },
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

    lat_keys = ("tokenize_ms", "detokenize_ms", "llm_request_ms", "total_ms")
    return {
        "mode": pseudo_mode,
        "suite": suite,
        "num_cases": len(cases),
        "num_queries": len(labels),
        "trials": args.trials,
        "plaintext_no_leak_rate": round(
            sum(1 for c in cases if c["plaintext_no_leak"]) / len(cases), 4
        ) if cases else 0.0,
        "avg_detokenize_in_answer_success_rate": round(
            mean(c["detokenize_in_answer_success_rate"] for c in cases if c["detokenize_in_answer_success_rate"] is not None), 4
        ) if any(c["detokenize_in_answer_success_rate"] is not None for c in cases) else None,
        "latency": {k: aggregate_latency(cases, k) for k in lat_keys},
        "judge": summarize_judge(cases, "judge"),
        "judge_user": summarize_judge(cases, "judge_user"),
        "cases": cases,
    }


def composite_score(arm: dict[str, Any]) -> float:
    judge = arm.get("judge") or {}
    if judge:
        vals = [judge.get(a) for a in JUDGE_AXES if judge.get(a) is not None]
        quality = mean(vals) / 5.0 if vals else 0.5
    else:
        quality = arm["plaintext_no_leak_rate"]

    leak_penalty = 1.0 - arm["plaintext_no_leak_rate"]
    lat = arm["latency"]
    tok = lat.get("tokenize_ms", {}).get("mean", 0)
    det = lat.get("detokenize_ms", {}).get("mean", 0)
    lat_norm = min(1.0, (tok + det) / 50.0)
    detok = arm.get("avg_detokenize_in_answer_success_rate")
    detok_bonus = (detok or 1.0) if arm["mode"] in ("vault", "fpe") else 1.0
    return round((quality * detok_bonus) - 0.3 * leak_penalty - 0.1 * lat_norm, 4)


def rank_modes(arms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = sorted(
        [{"mode": a["mode"], "composite_score": composite_score(a), **a} for a in arms],
        key=lambda x: x["composite_score"],
        reverse=True,
    )
    return [{"mode": r["mode"], "composite_score": r["composite_score"]} for r in ranked]


def main() -> None:
    load_dotenv()
    args = parse_args()
    ensure_privacy_index(args.privacy_docs_dir, args.privacy_index_dir, args.rebuild_privacy_index)

    if Path(args.official_index_dir).exists():
        warm_index_cache(args.official_index_dir)
    if Path(args.privacy_index_dir).exists():
        warm_index_cache(args.privacy_index_dir)

    suite_labels = load_suite_labels(args)
    by_suite: dict[str, dict[str, Any]] = {}

    for suite, labels in suite_labels.items():
        by_mode = {m: run_arm_on_suite(args, labels, suite, m) for m in PSEUDO_ARMS}
        by_suite[suite] = {
            "num_queries": len(labels),
            "by_mode": by_mode,
            "ranking": rank_modes(list(by_mode.values())),
            "recommended_mode": rank_modes(list(by_mode.values()))[0]["mode"] if by_mode else "redaction",
        }

    all_arms: list[dict[str, Any]] = []
    for suite_data in by_suite.values():
        all_arms.extend(suite_data["by_mode"].values())

    overall_by_mode: dict[str, Any] = {}
    for mode in PSEUDO_ARMS:
        mode_cases = []
        for suite_data in by_suite.values():
            mode_cases.extend(suite_data["by_mode"][mode]["cases"])
        arms_for_mode = [a for a in all_arms if a["mode"] == mode]
        if not arms_for_mode:
            continue
        overall_by_mode[mode] = {
            "mode": mode,
            "num_cases": sum(a["num_cases"] for a in arms_for_mode),
            "plaintext_no_leak_rate": round(
                sum(a["plaintext_no_leak_rate"] * a["num_cases"] for a in arms_for_mode)
                / max(sum(a["num_cases"] for a in arms_for_mode), 1),
                4,
            ),
            "latency": {
                k: {
                    "mean": round(
                        mean(
                            a["latency"][k]["mean"]
                            for a in arms_for_mode
                            if a["latency"].get(k) is not None
                        ),
                        3,
                    )
                    if arms_for_mode
                    else 0.0
                }
                for k in ("tokenize_ms", "detokenize_ms", "llm_request_ms", "total_ms")
            },
            "judge": summarize_judge(mode_cases, "judge"),
            "judge_user": summarize_judge(mode_cases, "judge_user"),
        }

    overall_ranking = rank_modes(list(overall_by_mode.values())) if overall_by_mode else []

    report = {
        "llm_condition": args.llm,
        "judge_model": None if args.skip_judge else (args.judge_model if args.llm == "cloud" else None),
        "judge_methodology": {
            "primary_judge": "tokenized_context_and_pre_detokenize_answer",
            "secondary_judge_user": "tokenized_context_and_post_detokenize_answer",
            "plaintext_leak_scope": "tokenized_query_plus_retrieved_chunks",
            "detokenize_metric": "success_among_tokens_in_answer_only",
        },
        "generator_model": os.getenv("OPENAI_MODEL"),
        "trials": args.trials,
        "suites_run": list(suite_labels.keys()),
        "by_suite": by_suite,
        "overall": {
            "by_mode": overall_by_mode,
            "ranking": overall_ranking,
            "recommended_default_mode": overall_ranking[0]["mode"] if overall_ranking else "redaction",
        },
    }

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    write_report(args.report, report)
    print(
        json.dumps(
            {
                "suites": report["suites_run"],
                "overall_ranking": overall_ranking,
                "recommended": report["overall"]["recommended_default_mode"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
