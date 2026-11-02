#!/usr/bin/env python3
"""Sweep (retrieval_k, top_k) pairs for baseline or privacy policy on KB eval queries.

Baseline: wide recall + MMR rerank (from domain_profiles.json).
Privacy: dedup_doc rerank + default pseudonymization before LLM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

from scripts._eval_common import load_queries, write_report
from scripts.run_judge_eval import (
    JUDGE_AXES,
    JUDGE_PASS_THRESHOLD,
    build_context_block,
    call_judge,
)
from rag.indexing.cache import warm_index_cache
from rag.llm.generate import OpenAIChatClient
from rag.pipeline import query_pipeline
from rag.profiles.query import DEFAULT_PROFILES_PATH, load_profiles, run_profile_query

DEFAULT_PAIRS = "6:3,10:5,14:7,20:10,25:12,30:15,40:20"
QUALITY_WEIGHT = 0.35
LATENCY_WEIGHT = 0.65
MIN_FAITHFULNESS_MEAN = 3.5


def parse_pairs(raw: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        rk_s, tk_s = part.split(":", 1)
        pairs.append((int(rk_s), int(tk_s)))
    return pairs


def build_grid_from_pairs(pairs: list[tuple[int, int]]) -> list[dict]:
    return [
        {"retrieval_k": rk, "top_k": tk, "base_k": tk, "variant": "custom"}
        for rk, tk in pairs
    ]


def distribution_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "mean": round(mean(values), 3),
        "std": round(pstdev(values), 3) if len(values) > 1 else 0.0,
        "median": round(median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def judge_composite(judge: dict) -> float | None:
    if "judge_error" in judge:
        return None
    return mean(judge[axis] for axis in JUDGE_AXES)


def summarize_judge(rows: list[dict]) -> dict:
    scored = [r for r in rows if judge_composite(r["judge"]) is not None]
    summary: dict[str, object] = {
        "num_queries": len(rows),
        "num_judged": len(scored),
        "num_judge_errors": len(rows) - len(scored),
    }
    composites = [judge_composite(r["judge"]) for r in scored]
    comp_stats = distribution_stats(composites)
    summary["judge_composite_mean"] = comp_stats["mean"]
    summary["judge_composite_std"] = comp_stats["std"]
    summary["judge_composite_median"] = comp_stats["median"]
    for axis in JUDGE_AXES:
        vals = [float(r["judge"][axis]) for r in scored]
        axis_stats = distribution_stats(vals)
        summary[f"{axis}_mean"] = axis_stats["mean"]
        summary[f"{axis}_std"] = axis_stats["std"]
        summary[f"{axis}_median"] = axis_stats["median"]
        summary[f"{axis}_pass_rate"] = (
            round(sum(1 for v in vals if v >= JUDGE_PASS_THRESHOLD) / len(vals), 3) if vals else None
        )
    return summary


def _prompt_chars(latency_ms: dict) -> int:
    gen = latency_ms.get("generation_ms") or {}
    return int(gen.get("prompt_chars") or 0)


def summarize_latency(rows: list[dict]) -> dict:
    totals = [r["latency_ms"]["total"] for r in rows]
    generations = [r["latency_ms"]["generation"] for r in rows]
    retrievals = [r["latency_ms"]["retrieval"] for r in rows]
    rag_totals = [g + r for g, r in zip(generations, retrievals)]
    prompt_chars = [_prompt_chars(r["latency_ms"]) for r in rows]

    def stats(values: list[float]) -> dict:
        s = distribution_stats(values)
        return {
            "mean_ms": s["mean"],
            "std_ms": s["std"],
            "median_ms": s["median"],
            "min_ms": s["min"],
            "max_ms": s["max"],
        }

    prompt_stats = distribution_stats([float(x) for x in prompt_chars])
    return {
        "total_ms": stats(totals),
        "retrieval_ms": stats(retrievals),
        "generation_ms": stats(generations),
        "retrieval_plus_generation_ms": stats(rag_totals),
        "prompt_chars_mean": prompt_stats["mean"],
        "prompt_chars_std": prompt_stats["std"],
        "prompt_chars_median": prompt_stats["median"],
    }


def run_query(
    policy: str,
    query: str,
    retrieval_k: int,
    top_k: int,
    *,
    profiles: dict,
    args: argparse.Namespace,
    llm_client: OpenAIChatClient | None,
) -> dict:
    if policy == "baseline":
        index_dir = profiles.get("baseline", {}).get("index_dir", "data/index/official")
        return query_pipeline(
            query=query,
            index_dir=index_dir,
            top_k=top_k,
            retrieval_k=retrieval_k,
            log_path=args.log,
            llm_client=llm_client,
            profiles=profiles,
        )
    return run_profile_query(
        query=query,
        profile_name="privacy",
        profiles=profiles,
        llm_name=args.llm,
        log_path=args.log,
        skip_external_sync=True,
        retrieval_k=retrieval_k,
        top_k=top_k,
        pseudonymization_mode=args.pseudonymization_mode,
    )


def evaluate_one(
    query: str,
    retrieval_k: int,
    top_k: int,
    *,
    profiles: dict,
    args: argparse.Namespace,
    llm_client: OpenAIChatClient | None,
) -> dict:
    last_err: Exception | None = None
    for attempt in range(args.max_attempts):
        try:
            result = run_query(
                args.policy,
                query,
                retrieval_k,
                top_k,
                profiles=profiles,
                args=args,
                llm_client=llm_client,
            )
            break
        except (requests.ReadTimeout, requests.ConnectionError) as exc:
            last_err = exc
            if attempt + 1 >= args.max_attempts:
                raise
            wait = 2.0 * (attempt + 1)
            print(f"       retry {attempt + 2}/{args.max_attempts} after {exc.__class__.__name__} (sleep {wait:.0f}s)")
            time.sleep(wait)
    else:
        raise last_err  # type: ignore[misc]

    answer = result.get("answer", "") or ""
    retrieved = result.get("retrieved") or []
    context = build_context_block(retrieved, args.max_context_chunks, args.max_context_chars)
    judged = call_judge(query, answer, context, args)
    latency = result.get("latency_ms") or {}
    return {
        "query": query,
        "retrieval_k": retrieval_k,
        "top_k": top_k,
        "rerank_mode": result.get("rerank_mode"),
        "pseudonymization_mode": result.get("pseudonymization_mode"),
        "is_mock_answer": bool(result.get("is_mock_answer")),
        "num_context_chunks": len(retrieved),
        "latency_ms": latency,
        "judge": judged,
        "judge_composite": judge_composite(judged),
    }


def add_composite_scores(summaries: list[dict]) -> list[dict]:
    rag_means = [
        g["latency"]["retrieval_plus_generation_ms"]["mean_ms"]
        for g in summaries
        if g["latency"]["retrieval_plus_generation_ms"]["mean_ms"] is not None
    ]
    min_rag = min(rag_means) if rag_means else 0.0
    max_rag = max(rag_means) if rag_means else 0.0
    rag_span = max(max_rag - min_rag, 1e-9)

    for g in summaries:
        jc = g["judge"].get("judge_composite_mean")
        rag = g["latency"]["retrieval_plus_generation_ms"]["mean_ms"]
        quality_norm = ((jc - 1) / 4) if jc is not None else None
        latency_norm = (1.0 - (rag - min_rag) / rag_span) if rag is not None else None
        composite = (
            QUALITY_WEIGHT * quality_norm + LATENCY_WEIGHT * latency_norm
            if quality_norm is not None and latency_norm is not None
            else None
        )
        g["quality_norm"] = round(quality_norm, 4) if quality_norm is not None else None
        g["latency_norm"] = round(latency_norm, 4) if latency_norm is not None else None
        g["composite_score"] = round(composite, 4) if composite is not None else None
        faith = g["judge"].get("faithfulness_mean")
        g["passes_quality_floor"] = faith is not None and faith >= MIN_FAITHFULNESS_MEAN

    eligible = [g for g in summaries if g.get("passes_quality_floor") and g.get("composite_score") is not None]
    best = max(eligible, key=lambda x: x["composite_score"]) if eligible else None
    if best is None:
        best = max(
            (g for g in summaries if g.get("composite_score") is not None),
            key=lambda x: x["composite_score"],
            default=None,
        )
    for g in summaries:
        g["is_recommended"] = best is not None and g is best
    return summaries


def _fmt(v: object, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def write_summary_markdown(report: dict, out_path: Path) -> Path:
    policy = report["policy"]
    rerank = report.get("rerank_mode", "—")
    lines = [
        f"# {policy.title()} k sweep — (retrieval_k, top_k) pairs\n",
        f"- 질의셋: `{report['queries_file']}` ({report['queries_per_combo']}문항/조합)",
        f"- rerank: `{rerank}`",
        f"- 생성 LLM: `{report['generator_model']}` · 심판: `{report['judge_model']}` · `{report['llm_condition']}`",
        "- composite = 0.35×quality_norm + 0.65×latency_norm (latency = retrieval + generation mean)",
        "- 품질 하한: faithfulness_mean ≥ 3.5",
        "",
        f"pairs: `{report.get('pairs')}`. wall clock **{report['wall_clock_sec']}s**.",
        "",
        f"원본: `{report.get('_report_path')}`",
        "",
        "μ = mean, σ = std, p50 = median.",
        "",
        "### 지연 (ms)\n",
        "| retrieval_k | top_k | retr μ | retr σ | retr p50 | gen μ | gen σ | gen p50 | rag μ | rag σ | rag p50 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in sorted(report["grid_summaries"], key=lambda x: (x["retrieval_k"], x["top_k"])):
        lat = g["latency"]
        r, gms, rag = lat["retrieval_ms"], lat["generation_ms"], lat["retrieval_plus_generation_ms"]
        lines.append(
            f"| {g['retrieval_k']} | {g['top_k']} | "
            f"{_fmt(r['mean_ms'])} | {_fmt(r['std_ms'])} | {_fmt(r['median_ms'])} | "
            f"{_fmt(gms['mean_ms'])} | {_fmt(gms['std_ms'])} | {_fmt(gms['median_ms'])} | "
            f"{_fmt(rag['mean_ms'])} | {_fmt(rag['std_ms'])} | {_fmt(rag['median_ms'])} |"
        )
    lines.extend(
        [
            "",
            "### Judge (1–5) + composite\n",
            "| retrieval_k | top_k | rel μ | faith μ | corr μ | judge μ | composite | floor |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for g in sorted(report["grid_summaries"], key=lambda x: (x["retrieval_k"], x["top_k"])):
        j = g["judge"]
        floor = "pass" if g.get("passes_quality_floor") else "fail"
        star = " **" if g.get("is_recommended") else ""
        lines.append(
            f"| {g['retrieval_k']} | {g['top_k']} | "
            f"{_fmt(j.get('answer_relevance_mean'))} | {_fmt(j.get('faithfulness_mean'))} | "
            f"{_fmt(j.get('correctness_mean'))} | {_fmt(j.get('judge_composite_mean'))} | "
            f"{g.get('composite_score', '—')}{star} | {floor} |"
        )
    rec = report.get("recommended")
    if rec:
        lines.extend(
            [
                "",
                f"**추천:** `({rec['retrieval_k']}, {rec['top_k']})` "
                f"(composite = {rec['composite_score']})",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline or privacy (retrieval_k, top_k) sweep")
    parser.add_argument("--policy", choices=("baseline", "privacy"), required=True)
    parser.add_argument("--queries", default="data/queries/kb_eval.txt")
    parser.add_argument("--profiles-path", default=str(DEFAULT_PROFILES_PATH))
    parser.add_argument("--pairs", default=DEFAULT_PAIRS)
    parser.add_argument("--pseudonymization-mode", default=None, help="Privacy only; default from config")
    parser.add_argument("--llm", choices=("cloud", "auto", "mock"), default="cloud")
    parser.add_argument("--llm-timeout", type=int, default=120)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    parser.add_argument("--judge-timeout", type=int, default=40)
    parser.add_argument("--max-context-chunks", type=int, default=60)
    parser.add_argument("--max-context-chars", type=int, default=1200)
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--log", default=None)
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    pairs = parse_pairs(args.pairs)
    if not pairs:
        raise SystemExit("--pairs must list at least one retrieval_k:top_k")

    if args.report_path is None:
        args.report_path = f"runs/{args.policy}_k_sweep_report.json"
    if args.summary_path is None:
        args.summary_path = f"reports/{args.policy}_k_sweep_summary.md"
    if args.log is None:
        args.log = f"runs/{args.policy}_k_sweep.jsonl"

    grid = build_grid_from_pairs(pairs)
    queries = load_queries(Path(args.queries))
    profiles = load_profiles(Path(args.profiles_path))
    index_key = "baseline" if args.policy == "baseline" else "privacy"
    index_dir = profiles[index_key].get("index_dir", "data/index/official")
    rerank_mode = profiles[index_key].get("rerank", "none")
    warm_index_cache(index_dir)

    if args.llm == "cloud" and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required for --llm cloud")

    llm_client: OpenAIChatClient | None = None
    if args.llm == "cloud":
        timeout = int(args.llm_timeout)
        llm_client = OpenAIChatClient(timeout_s=timeout)

        def _cloud_llm(_name: str = "cloud"):
            return OpenAIChatClient(timeout_s=timeout)

        if args.policy == "privacy":
            import rag.profiles.query as profile_query

            profile_query.pick_llm = _cloud_llm  # type: ignore[assignment]

    all_runs: list[dict] = []
    grid_summaries: list[dict] = []
    started = time.perf_counter()

    print(f"Policy: {args.policy} · rerank: {rerank_mode} · {len(grid)} combos × {len(queries)} queries")

    for combo in grid:
        combo_rows: list[dict] = []
        rk, tk = combo["retrieval_k"], combo["top_k"]
        print(f"\n--- ({rk}, {tk}) ---")
        for i, query in enumerate(queries, start=1):
            print(f"  [{i}/{len(queries)}] {query[:65]}...")
            row = evaluate_one(
                query, rk, tk, profiles=profiles, args=args, llm_client=llm_client
            )
            combo_rows.append(row)
            all_runs.append(row)
            lat = row["latency_ms"]
            jc = row.get("judge_composite")
            print(
                f"       retr={lat.get('retrieval', 0):.1f}ms  "
                f"gen={lat.get('generation', 0):.0f}ms  "
                f"judge={jc if jc is not None else 'ERR'}"
            )

        grid_summaries.append(
            {
                **combo,
                "judge": summarize_judge(combo_rows),
                "latency": summarize_latency(combo_rows),
            }
        )

    grid_summaries = add_composite_scores(grid_summaries)
    wall = round(time.perf_counter() - started, 1)
    recommended = next((g for g in grid_summaries if g.get("is_recommended")), None)

    report = {
        "policy": args.policy,
        "rerank_mode": rerank_mode,
        "parameter_model": "explicit (retrieval_k, top_k) pairs",
        "pairs": args.pairs,
        "queries_file": args.queries,
        "queries_per_combo": len(queries),
        "index_dir": index_dir,
        "llm_condition": args.llm,
        "generator_model": "mock" if args.llm == "mock" else os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "judge_model": args.judge_model,
        "pseudonymization_mode": args.pseudonymization_mode or profiles.get("privacy", {}).get("pseudonymization_mode"),
        "num_combinations": len(grid),
        "scoring": {
            "quality_weight": QUALITY_WEIGHT,
            "latency_weight": LATENCY_WEIGHT,
            "latency_metric": "retrieval_ms + generation_ms (mean for composite)",
            "min_faithfulness_mean": MIN_FAITHFULNESS_MEAN,
        },
        "wall_clock_sec": wall,
        "recommended": (
            {
                "retrieval_k": recommended["retrieval_k"],
                "top_k": recommended["top_k"],
                "composite_score": recommended["composite_score"],
            }
            if recommended
            else None
        ),
        "grid_summaries": grid_summaries,
        "runs": all_runs,
    }

    report_path = write_report(args.report_path, report)
    report["_report_path"] = str(report_path)
    summary_path = write_summary_markdown(report, Path(args.summary_path))

    if recommended:
        print(
            f"\nRecommended ({args.policy}): ({recommended['retrieval_k']}, {recommended['top_k']}) "
            f"composite={recommended['composite_score']}"
        )
    print(f"\nFull report: {report_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
