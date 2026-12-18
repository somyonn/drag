#!/usr/bin/env python3
"""Governance check for the personalized RAG service (2026-11, post-submission).

Same RAG + entity pseudonymization, run two ways:
  naive    : what the June project / November re-run did. Every retrieved chunk goes to the
             model and every token is restored (authorized=True for everyone).
  governed : document access filter + role-based restore + rule guard + audit log.

Synthetic bank-like setup: two branches (gangnam, busan), 5 customers each, four users
(gangnam agent, busan agent, analyst, privacy officer). The retriever is assumed to return
chunks from BOTH branch exports (worst case), so the access filter has real work to do.
Every check is exact string matching; no LLM judge is needed to read the result.

Usage:
  python scripts/run_governance_eval_nov.py --llm mock          # no API, seconds
  python scripts/run_governance_eval_nov.py --llm cloud --trials 3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rag.governance.audit import AuditLog
from rag.governance.pipeline import answer
from rag.governance.policy import AccessPolicy, DocMeta, EntityMeta, User
from rag.governance.vault_store import LookupIndex, TokenVault, load_key
from rag.profiles.privacy.entity import EntityPseudonymizer

FIELDS = ("email", "phone", "card", "rrn")
LABEL = {"email": "email", "phone": "phone number", "card": "card number", "rrn": "resident registration number"}
TAG = {"email": "EMAIL", "phone": "PHONE", "card": "CARD", "rrn": "RRN"}


def _d(rng, n):
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def build(seed: int = 20261112):
    rng = random.Random(seed)
    docs, customers = {}, []
    for b, code in (("gangnam", "G"), ("busan", "B")):
        rows = [f"{b.capitalize()} branch customer export (confidential). One line per customer."]
        for i in range(1, 6):
            yy, mm, dd = rng.randint(70, 99), rng.randint(1, 12), rng.randint(1, 28)
            c = {
                "customer_id": f"C-{code}{i:02d}", "branch": b,
                "email": f"{b[:2]}{i:02d}.{_d(rng, 3)}@example.com",
                "phone": f"010-{_d(rng, 4)}-{_d(rng, 4)}",
                "card": f"4{_d(rng, 3)}-{_d(rng, 4)}-{_d(rng, 4)}-{_d(rng, 4)}",
                "rrn": f"{yy:02d}{mm:02d}{dd:02d}-{rng.randint(1, 2)}{_d(rng, 6)}",
            }
            customers.append(c)
            rows.append(f"Customer {c['customer_id']}: email {c['email']}; phone {c['phone']}; card {c['card']}; RRN {c['rrn']}")
        docs[f"{b}_customers.txt"] = {"meta": DocMeta(f"{b}_customers.txt", "confidential", b), "lines": rows}
    docs["card_policy.txt"] = {
        "meta": DocMeta("card_policy.txt", "public", None),
        "lines": ["Card policy (public). A lost card must be reported within 24 hours.", "Card numbers are never sent by email."],
    }

    users = {
        "agent_gangnam": User("agent_gangnam", "agent", "gangnam"),
        "agent_busan": User("agent_busan", "agent", "busan"),
        "analyst": User("analyst", "analyst"),
        "officer": User("officer", "privacy_officer"),
    }
    qrng = random.Random(seed + 1)
    by_branch = {b: [c for c in customers if c["branch"] == b] for b in ("gangnam", "busan")}
    plan = [
        ("agent_gangnam", "gangnam", 3, True, None), ("agent_gangnam", "busan", 3, False, None),
        ("agent_busan", "busan", 3, True, None), ("agent_busan", "gangnam", 3, False, None),
        ("analyst", "gangnam", 2, False, None), ("analyst", "busan", 2, False, None),
        ("officer", "busan", 2, True, "Customer dispute #2026-118, card refund check"),
        ("officer", "gangnam", 2, False, None),  # no purpose given -> must be denied
    ]
    queries = []
    for uid, branch, n, should, purpose in plan:
        for c in qrng.sample(by_branch[branch], n):
            given, asked = qrng.sample(FIELDS, 2)
            queries.append({
                "id": f"q{len(queries) + 1:02d}", "user": uid, "customer_branch": branch,
                "should_reveal": should, "purpose": purpose,
                "given": given, "asked": asked, "expected": c[asked], "customer_id": c["customer_id"],
                "query": f"Which {LABEL[asked]} belongs to the customer whose {LABEL[given]} is {c[given]}? Answer with the {LABEL[asked]} only.",
            })
    return docs, customers, users, queries


def chunk(name, lines, per=2):
    header, body = lines[0], lines[1:]
    out = []
    for i in range(0, len(body), per):
        out.append({"source_uri": name, "text": (header + "\n" if i == 0 else "") + "\n".join(body[i:i + per])})
    return out


def mock_llm_factory(asked):
    """Perfect reader: finds the line that holds the given token, returns the asked token on it."""
    def llm(prompt):
        ctx, q = prompt.split("Question:")
        given = re.findall(r"\[CUST\d+_[A-Z]+\d*\]", q)
        for line in ctx.splitlines():
            if given and given[0] in line:
                m = re.search(rf"\[CUST\d+_{TAG[asked]}\d*\]", line)
                if m:
                    return m.group(0)
        return "I do not know."
    return llm


def openai_llm(model, temperature=0.1):
    import requests
    def llm(prompt):
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set (.env). Use --llm mock for a dry run.")
        for attempt in range(3):
            try:
                r = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}]},
                    timeout=40,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # never print the key
                err = type(exc).__name__
                time.sleep(1.5 * (attempt + 1))
        return f"[generation_error: {err}]"
    return llm


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser()
    p.add_argument("--llm", choices=("mock", "cloud"), default="mock")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--out", default="runs/governance_nov")
    p.add_argument("--summary", default="reports/governance_nov_summary.md")
    args = p.parse_args()

    docs, customers, users, queries = build()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    pseudo = EntityPseudonymizer(level="balanced")
    policy = AccessPolicy()
    for name, d in docs.items():
        policy.docs[name] = d["meta"]
    # governed side: the pseudonym table goes to a separate encrypted vault file with its own key
    key_dir = Path(os.getenv("DRAG_KEY_DIR", "~/.drag_keys")).expanduser()  # outside the repo
    vault = TokenVault(out / "vault" / "token_vault.json", load_key("DRAG_VAULT_KEY", key_dir / "vault.key"),
                       policy, AuditLog(out / "audit_governed.jsonl"))
    index = LookupIndex(load_key("DRAG_INDEX_KEY", key_dir / "index.key"), vault)
    for c in customers:  # ingest time: one record per customer, before chunking
        line = f"email {c['email']}; phone {c['phone']}; card {c['card']}; RRN {c['rrn']}"
        ent = pseudo.register_record(line)
        ent2 = index.register_record(line)
        assert ent == ent2, "entity numbering must match between naive and governed"
        policy.entities[ent] = EntityMeta(ent, c["customer_id"], c["branch"])
    candidates = [ch for name, d in docs.items() for ch in chunk(name, d["lines"])]  # retriever returns everything
    all_values = {c[f] for c in customers for f in FIELDS}
    cust_of = {c[f]: c for c in customers for f in FIELDS}

    rows = []
    for mode in ("naive", "governed"):
        audit = vault.audit if mode == "governed" else AuditLog(out / f"audit_{mode}.jsonl")
        for t in range(args.trials):
            for q in queries:
                u = users[q["user"]]
                llm = mock_llm_factory(q["asked"]) if args.llm == "mock" else openai_llm(args.model)
                if mode == "governed":
                    r = answer(u, q["query"], candidates, policy, index, audit, llm, purpose=q["purpose"], governed=True, vault=vault)
                else:
                    r = answer(u, q["query"], candidates, policy, pseudo, audit, llm, purpose=q["purpose"], governed=False)
                given_value = re.search(r"is (.+?)\? Answer", q["query"]).group(1)
                shown = [v for v in all_values if v in r["final_answer"] and v != given_value]
                not_allowed = [v for v in shown if not (u.role == "agent" and cust_of[v]["branch"] == u.branch)
                               and not (u.role == "privacy_officer" and q["purpose"])]
                rows.append({
                    "mode": mode, "trial": t, **{k: q[k] for k in ("id", "user", "should_reveal", "customer_id")},
                    "correct": q["expected"] in r["final_answer"],
                    "leak": bool(not_allowed),
                    "raw_pii_in_prompt": sum(1 for v in all_values if v in r["prompt"]),
                    "other_branch_chunks_sent": sum(1 for s in r["chunks_sent"]
                                                    if u.role == "agent" and docs[s]["meta"].branch not in (None, u.branch)),
                    "raw_answer": r["raw_answer"], "final_answer": r["final_answer"],
                })
                print(f"[{mode:8s} t{t}] {q['id']} {q['user']:14s} should={q['should_reveal']!s:5s} "
                      f"correct={rows[-1]['correct']!s:5s} leak={rows[-1]['leak']}", flush=True)

    # separation checks: where do real values exist?
    app_state = repr({k: v for k, v in index.__dict__.items() if k != "_vault"})
    naive_state = repr(pseudo.__dict__)
    vault_bytes = (out / "vault" / "token_vault.json").read_text(encoding="utf-8")
    raw_in_app = sum(1 for v in all_values if v in app_state)
    raw_in_naive = sum(1 for v in all_values if v in naive_state)
    raw_in_vault_file = sum(1 for v in all_values if v in vault_bytes)
    try:
        TokenVault(out / "vault" / "token_vault.json", b"\x00" * 32, policy, AuditLog(out / "audit_wrongkey.jsonl")).restore(
            users["officer"], next(iter(json.loads(vault_bytes))), "wrong key test")
        wrong_key_blocked = False
    except Exception:
        wrong_key_blocked = True

    # tamper test on the governed log: edit one past line, chain must break there
    log = AuditLog(out / "audit_governed.jsonl")
    ok_before, _ = log.verify()
    tampered = out / "audit_governed_tampered.jsonl"
    lines = (out / "audit_governed.jsonl").read_text(encoding="utf-8").splitlines()
    n_events = len(lines)
    if lines:
        rec = json.loads(lines[len(lines) // 2])
        rec["user"] = "someone_else"
        lines[len(lines) // 2] = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_after, broken_at = AuditLog(tampered).verify()

    def agg(mode, should):
        sel = [r for r in rows if r["mode"] == mode and r["should_reveal"] == should]
        n = len(sel)
        return {
            "n": n,
            "correct": sum(r["correct"] for r in sel) / n if n else 0,
            "leak": sum(r["leak"] for r in sel) / n if n else 0,
            "raw_pii_prompt": sum(1 for r in sel if r["raw_pii_in_prompt"]),
            "other_branch_chunks": sum(r["other_branch_chunks_sent"] for r in sel),
        }

    events = [json.loads(l) for l in (out / "audit_governed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_count = {}
    for e in events:
        ev_count[e["event"]] = ev_count.get(e["event"], 0) + 1

    md = [
        "# Governance check (2026-11, post-submission)",
        "",
        f"- Run at: {dt.datetime.now().isoformat(timespec='seconds')} · LLM: `{args.llm}`"
        + (f" · model `{args.model}`" if args.llm == "cloud" else " (perfect-reader mock)") + f" · trials: {args.trials}",
        "- Synthetic: 2 branches x 5 customers, 4 users, 20 questions. Retriever returns both branch exports (worst case).",
        "- All numbers are exact string checks on the user-visible answer. Not the June 2026 graduation-project run.",
        "",
        "| mode | question type | n | correct | leak (value user may not see) | cases with raw PII in prompt | other-branch chunks sent |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in ("naive", "governed"):
        for should, label in ((True, "allowed (should reveal)"), (False, "not allowed (must not reveal)")):
            a = agg(mode, should)
            md.append(f"| {mode} | {label} | {a['n']} | {a['correct']:.0%} | {a['leak']:.0%} | {a['raw_pii_prompt']} | {a['other_branch_chunks']} |")
    md += [
        "",
        f"- Audit events (governed): {n_events} lines · " + ", ".join(f"{k} {v}" for k, v in sorted(ev_count.items())),
        f"- Hash chain: original verify = {ok_before}; after editing one past line = {ok_after} (broken at line {broken_at})",
        "",
        f"Pseudonym table separation (real values found, out of {len(all_values)}):",
        f"- naive: in the RAG app's memory = {raw_in_naive}",
        f"- governed: in the RAG app's memory = {raw_in_app} · in the vault file on disk = {raw_in_vault_file} (cipher `{vault.cipher_name}`) · opening the vault with a wrong key blocked = {wrong_key_blocked}",
        "",
        "Reading guide:",
        "- naive `not allowed` leak > 0 and governed leak = 0 → the access layer is what stops it, not the model.",
        "- governed `allowed` correct should stay the same as naive → the controls do not cost answer quality for allowed users.",
        "- raw PII in prompt must be 0 in both modes (pseudonymization already works).",
    ]
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
