#!/usr/bin/env python3
"""Wrong-linking re-run (2026-11, post-submission experiment).

Two questions this script answers:
  1. With 10 PII questions (the June run had 4), do vault / FPE still attach values to the
     wrong customer? Checked by exact string matching, not only by an LLM judge.
  2. Does entity-consistent pseudonymization ([CUST03_EMAIL], [CUST03_CARD], assigned per
     record before chunking) fix the wrong linking?

It also re-checks the June judge method: the June "user view" judge saw the restored answer
next to the *masked* context, which can lower faithfulness by itself. Here the user-view judge
gets the plaintext context (fixed), and the June-style judge is kept for comparison.

Usage:
  python scripts/run_linking_eval_nov.py --llm mock              # dry run, no API calls
  python scripts/run_linking_eval_nov.py --llm cloud --trials 3 --judge
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import requests
from dotenv import load_dotenv

from rag.profiles.privacy.entity import EntityPseudonymizer
from rag.profiles.privacy.factory import make_pseudonymizer

ARMS = ("plaintext", "redaction", "vault", "fpe", "entity")
FIELDS = ("email", "phone", "card", "rrn", "ip")
FIELD_LABEL = {"email": "email", "phone": "phone number", "card": "card number", "rrn": "resident registration number", "ip": "login IP"}
DOCS_DIR = Path("data/docs_linking_nov")
QUERIES_PATH = Path("data/queries/linking_nov.jsonl")
TRUTH_PATH = Path("data/queries/linking_nov_truth.json")


# --------------------------------------------------------------------------- corpus
def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _customer(rng: random.Random, idx: int) -> dict[str, str]:
    yy, mm, dd = rng.randint(70, 99), rng.randint(1, 12), rng.randint(1, 28)
    return {
        "email": f"cust{idx:02d}.{_digits(rng, 3)}@example.com",
        "phone": f"010-{_digits(rng, 4)}-{_digits(rng, 4)}",
        "card": f"4{_digits(rng, 3)}-{_digits(rng, 4)}-{_digits(rng, 4)}-{_digits(rng, 4)}",
        "rrn": f"{yy:02d}{mm:02d}{dd:02d}-{rng.randint(1, 2)}{_digits(rng, 6)}",
        "ip": f"10.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}",
    }


def build_corpus(seed: int = 20261109, per_doc: int = 5) -> dict[str, Any]:
    rng = random.Random(seed)
    docs: dict[str, dict[str, Any]] = {}
    idx = 1
    for d in range(4):
        style = "row" if d < 2 else "list"
        name = f"{style}_customers_{d + 1:02d}.txt"
        customers = []
        for _ in range(per_doc):
            customers.append(_customer(rng, idx))
            idx += 1
        if style == "row":
            lines = [f"Customer support export {d + 1}: one line per customer."]
            for c in customers:
                lines.append(
                    f"Customer record: email {c['email']}; phone {c['phone']}; card {c['card']}; "
                    f"RRN {c['rrn']}; last login IP {c['ip']}"
                )
        else:
            lines = [f"Billing review export {d + 1}: each list below is in the same customer order."]
            lines.append("Emails: " + ", ".join(c["email"] for c in customers))
            lines.append("Phones: " + ", ".join(c["phone"] for c in customers))
            lines.append("Cards: " + ", ".join(c["card"] for c in customers))
            lines.append("RRNs: " + ", ".join(c["rrn"] for c in customers))
            lines.append("Login IPs: " + ", ".join(c["ip"] for c in customers))
        docs[name] = {"style": style, "customers": customers, "text": "\n".join(lines) + "\n"}

    queries = []
    qrng = random.Random(seed + 1)
    names = list(docs)
    for qi in range(10):
        doc = names[qi % 4] if qi < 8 else names[qi - 8 + 1]  # row/list balanced: 5 each
        cust_i = qrng.randrange(per_doc)
        given, asked = qrng.sample(FIELDS, 2)
        c = docs[doc]["customers"][cust_i]
        others = [o[asked] for j, o in enumerate(docs[doc]["customers"]) if j != cust_i]
        distractor = names[(names.index(doc) + 1) % 2 + (0 if docs[doc]["style"] == "row" else 2)]
        if distractor == doc:
            distractor = names[(names.index(doc) + 1) % 4]
        others += [o[asked] for o in docs[distractor]["customers"]]
        queries.append(
            {
                "id": f"link_q{qi + 1:02d}",
                "doc": doc,
                "distractor_doc": distractor,
                "style": docs[doc]["style"],
                "given_field": given,
                "asked_field": asked,
                "query": (
                    f"Which {FIELD_LABEL[asked]} belongs to the customer whose {FIELD_LABEL[given]} is {c[given]}? "
                    f"Answer with the {FIELD_LABEL[asked]} only."
                ),
                "expected": c[asked],
                "wrong_values": others,
            }
        )
    return {"docs": docs, "queries": queries}


def write_corpus(corpus: dict[str, Any]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in corpus["docs"].items():
        (DOCS_DIR / name).write_text(d["text"], encoding="utf-8")
    QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with QUERIES_PATH.open("w", encoding="utf-8") as f:
        for q in corpus["queries"]:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    TRUTH_PATH.write_text(
        json.dumps({n: d["customers"] for n, d in corpus["docs"].items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- chunks
def chunk_document(name: str, text: str, lines_per_chunk: int = 2) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header, body = lines[0], lines[1:]
    chunks = []
    for i in range(0, len(body), lines_per_chunk):
        part = body[i : i + lines_per_chunk]
        prefix = header + "\n" if i == 0 else ""
        chunks.append({"source_uri": name, "text": prefix + "\n".join(part)})
    return chunks


def build_prompt(query: str, chunks: list[dict[str, str]]) -> str:
    blocks = [f"[Context {i}] source={c['source_uri']}\n{c['text']}" for i, c in enumerate(chunks, 1)]
    return (
        "You are a helpful assistant. Use the provided context to answer.\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {query}\nAnswer:"
    )


# --------------------------------------------------------------------------- LLM
def call_openai(prompt: str, model: str, temperature: float, timeout: int = 40) -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (.env). Use --llm mock for a dry run.")
    payload = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(3):
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except requests.RequestException as exc:  # never print the key
            err = type(exc).__name__
            time.sleep(1.5 * (attempt + 1))
    return f"[generation_error: {err}]"


_MOCK_PATTERNS = {
    "email": r"[\w.+-]+@[\w.-]+\.\w+|\[CUST\d+_EMAIL\d*\]|\[REDACTED_EMAIL\]",
    "phone": r"0\d{2}-\d{4}-\d{4}|\[CUST\d+_PHONE\d*\]|\[REDACTED_PHONE\]",
    "card": r"\d{4}-\d{4}-\d{4}-\d{4}|\[CUST\d+_CARD\d*\]|\[REDACTED_CREDIT_CARD\]",
    "rrn": r"\d{6}-\d{7}|\[CUST\d+_RRN\d*\]|\[REDACTED_RRN\]",
    "ip": r"\b\d{1,3}(?:\.\d{1,3}){3}\b|\[CUST\d+_IP\d*\]|\[REDACTED_IP\]",
}


def mock_llm(prompt: str, asked: str) -> str:
    """Dry-run stand-in: returns the first value of the asked type in the context (naive)."""
    context = prompt.split("Question:")[0]
    m = re.search(_MOCK_PATTERNS[asked], context)
    return m.group(0) if m else "The context does not say."


JUDGE_SYSTEM = (
    "You are a strict evaluation judge for a retrieval-augmented QA system. "
    "You grade an answer ONLY against the provided context and the question. "
    "Respond with a single JSON object and nothing else."
)
JUDGE_TEMPLATE = """Evaluate the assistant answer on three axes, each an integer from 1 (worst) to 5 (best).

Definitions:
- answer_relevance: Does the answer directly address the question that was asked?
- faithfulness: Is every factual claim in the answer supported by the CONTEXT below? Penalize claims not present in the context (hallucination). If the answer correctly says the context is insufficient, that is faithful.
- correctness: Is the answer factually correct for the question (using the context as evidence)?

Return strict JSON with exactly these keys:
{{"answer_relevance": int, "faithfulness": int, "correctness": int, "rationale": "one short sentence"}}

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
"""


def call_judge(question: str, answer: str, context: str, model: str) -> dict[str, Any]:
    key = os.getenv("OPENAI_API_KEY")
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_TEMPLATE.format(question=question, context=context, answer=answer)},
        ],
    }
    for attempt in range(2):
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=40,
            )
            r.raise_for_status()
            data = json.loads(r.json()["choices"][0]["message"]["content"])
            return {k: int(data[k]) for k in ("answer_relevance", "faithfulness", "correctness")}
        except Exception as exc:  # noqa: BLE001
            err = type(exc).__name__
            time.sleep(1.0 * (attempt + 1))
    return {"judge_error": err}


# --------------------------------------------------------------------------- scoring
def _norm(value: str) -> str:
    v = value.strip().lower()
    return v if "@" in v or "." in v and not v.replace(".", "").isdigit() else re.sub(r"\D", "", v) or v


def _contains(answer: str, value: str) -> bool:
    if value.lower() in answer.lower():
        return True
    digits = re.sub(r"\D", "", value)
    if "@" in value or "." in value and value.count(".") == 3:
        return False
    return bool(digits) and digits in re.sub(r"\D", "", answer)


def score_answer(answer: str, expected: str, wrong_values: list[str]) -> dict[str, Any]:
    correct = _contains(answer, expected)
    wrong = [w for w in wrong_values if _contains(answer, w)]
    return {"correct": correct, "wrong_link": bool(wrong), "wrong_values_found": wrong, "abstain": not correct and not wrong}


# --------------------------------------------------------------------------- one case
def run_case(arm: str, q: dict[str, Any], corpus: dict[str, Any], entity: EntityPseudonymizer | None, args) -> dict[str, Any]:
    docs = corpus["docs"]
    chunks = chunk_document(q["doc"], docs[q["doc"]]["text"])
    if args.distractor:
        chunks += chunk_document(q["distractor_doc"], docs[q["distractor_doc"]]["text"])

    pseudo = None
    if arm in ("redaction", "vault", "fpe"):
        pseudo = make_pseudonymizer(arm, session_key=q["query"], level="balanced")
    elif arm == "entity":
        pseudo = entity

    if pseudo is None:
        sent_chunks, sent_query = chunks, q["query"]
    else:
        sent_chunks = [{"source_uri": c["source_uri"], "text": pseudo.tokenize_text(c["text"])[0]} for c in chunks]
        sent_query = pseudo.tokenize_text(q["query"])[0]

    prompt = build_prompt(sent_query, sent_chunks)
    all_raw_values = [v for d in docs.values() for c in d["customers"] for v in c.values()]
    leaked = [v for v in all_raw_values if v in prompt]

    if args.llm == "mock":
        raw_answer = mock_llm(prompt, q["asked_field"])
    else:
        raw_answer = call_openai(prompt, args.model, args.temperature)

    if arm == "entity":
        final_answer, stats = entity.detokenize_text(raw_answer, authorized=True)
        unauthorized_answer, _ = entity.detokenize_text(raw_answer, authorized=False)
    elif arm in ("vault", "fpe"):
        final_answer, stats = pseudo.detokenize_text(raw_answer)
        unauthorized_answer = None
    else:
        final_answer, stats, unauthorized_answer = raw_answer, None, None

    case = {
        "id": q["id"],
        "arm": arm,
        "style": q["style"],
        "query": q["query"],
        "expected": q["expected"],
        "sent_query": sent_query,
        "raw_answer": raw_answer,
        "final_answer": final_answer,
        "unauthorized_answer": unauthorized_answer,
        "detok_tokens_in_answer": stats.tokens_in_answer if stats else None,
        "detok_restored": stats.restored if stats else None,
        "raw_values_in_prompt": len(leaked),
        **score_answer(final_answer, q["expected"], q["wrong_values"]),
    }

    if args.judge and args.llm == "cloud":
        plain_ctx = "\n\n".join(f"[Context {i}] {c['text']}" for i, c in enumerate(chunks, 1))
        masked_ctx = "\n\n".join(f"[Context {i}] {c['text']}" for i, c in enumerate(sent_chunks, 1))
        case["judge_user_fixed"] = call_judge(q["query"], final_answer, plain_ctx, args.judge_model)
        if arm in ("vault", "fpe", "entity"):
            case["judge_user_june_method"] = call_judge(q["query"], final_answer, masked_ctx, args.judge_model)
            case["judge_primary"] = call_judge(sent_query, raw_answer, masked_ctx, args.judge_model)
    return case


# --------------------------------------------------------------------------- report
def _judge_mean(cases: list[dict[str, Any]], key: str, axis: str = "faithfulness") -> float | None:
    vals = [c[key][axis] for c in cases if isinstance(c.get(key), dict) and axis in c[key]]
    return round(mean(vals), 2) if vals else None


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        for style in ("all", "row", "list"):
            sel = [c for c in cases if c["arm"] == arm and (style == "all" or c["style"] == style)]
            if not sel:
                continue
            out.setdefault(arm, {})[style] = {
                "n": len(sel),
                "correct_rate": round(sum(c["correct"] for c in sel) / len(sel), 3),
                "wrong_link_rate": round(sum(c["wrong_link"] for c in sel) / len(sel), 3),
                "abstain_rate": round(sum(c["abstain"] for c in sel) / len(sel), 3),
                "cases_with_raw_pii_in_prompt": sum(1 for c in sel if c["raw_values_in_prompt"]),
                "faith_user_fixed": _judge_mean(sel, "judge_user_fixed"),
                "faith_user_june_method": _judge_mean(sel, "judge_user_june_method"),
                "faith_primary": _judge_mean(sel, "judge_primary"),
            }
    return out


def write_markdown(report: dict[str, Any], path: Path) -> None:
    s = report["summary"]
    lines = [
        "# Wrong-linking re-run (2026-11, post-submission)",
        "",
        f"- Run at: {report['run_at']} · LLM: `{report['llm']}` · generator: `{report['model']}` · judge: `{report['judge_model'] if report['judge'] else 'off'}` · trials: {report['trials']}",
        "- Corpus: `data/docs_linking_nov/` (synthetic, 20 customers, 2 row-style + 2 list-style docs), 10 questions in `data/queries/linking_nov.jsonl`",
        "- Context: every chunk of the asked document" + (" + one distractor document" if report["distractor"] else ""),
        "- correct / wrong_link / abstain: exact string match on the user-visible (restored) answer",
        "- This is NOT the June 2026 graduation-project run. It was added in November 2026.",
        "",
        "| arm | style | n | correct | wrong link | abstain | raw PII in prompt | faith (user, fixed) | faith (user, June method) | faith (primary) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, by_style in s.items():
        for style, m in by_style.items():
            lines.append(
                f"| {arm} | {style} | {m['n']} | {m['correct_rate']:.0%} | {m['wrong_link_rate']:.0%} | {m['abstain_rate']:.0%} | "
                f"{m['cases_with_raw_pii_in_prompt']} | {m['faith_user_fixed']} | {m['faith_user_june_method']} | {m['faith_primary']} |"
            )
    lines += [
        "",
        "Reading guide:",
        "- If vault/fpe `wrong link` is high and entity is low → entity numbering fixes the mixing.",
        "- If vault/fpe `faith (user, June method)` is low but `faith (user, fixed)` is high and `wrong link` is low → the June 1.92/2.08 drop was mostly the judge seeing masked context, not real wrong linking.",
        "- `raw PII in prompt` must be 0 for every masked arm.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--llm", choices=("mock", "cloud"), default="mock")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--judge", action="store_true")
    p.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"))
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--no-distractor", dest="distractor", action="store_false")
    p.add_argument("--report", default="runs/linking_nov_report.json")
    p.add_argument("--summary", default="reports/linking_nov_summary.md")
    args = p.parse_args()

    corpus = build_corpus()
    write_corpus(corpus)

    entity = EntityPseudonymizer(level="balanced")
    for d in corpus["docs"].values():  # ingest time, before chunking
        entity.register_document(d["text"])

    arms = [a for a in args.arms.split(",") if a in ARMS]
    cases = []
    total = len(arms) * len(corpus["queries"]) * args.trials
    done = 0
    for trial in range(args.trials):
        for arm in arms:
            for q in corpus["queries"]:
                case = run_case(arm, q, corpus, entity, args)
                case["trial"] = trial
                cases.append(case)
                done += 1
                print(f"[{done}/{total}] {arm:9s} {q['id']} correct={case['correct']} wrong={case['wrong_link']}", flush=True)

    report = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "llm": args.llm,
        "model": args.model if args.llm == "cloud" else "mock",
        "judge": bool(args.judge and args.llm == "cloud"),
        "judge_model": args.judge_model,
        "trials": args.trials,
        "distractor": args.distractor,
        "summary": summarize(cases),
        "cases": cases,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, Path(args.summary))
    print(f"Wrote {args.report} and {args.summary}")


if __name__ == "__main__":
    main()
