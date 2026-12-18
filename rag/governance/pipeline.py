"""One request through the governed pipeline.

retrieve -> (1) document access filter -> pseudonymize -> LLM -> restore per token with
(2) restore policy -> (3) rule guard -> audit log
"""

from __future__ import annotations

import re
from typing import Callable

from rag.governance.audit import AuditLog
from rag.governance.guard import check_answer
from rag.governance.policy import AccessPolicy, User
from rag.profiles.privacy.detect import detect_spans
from rag.profiles.privacy.entity import EntityPseudonymizer

_TOKEN_RE = re.compile(r"\[CUST(\d{2,})_[A-Z]+\d*\]")


def build_prompt(query: str, chunks: list[dict]) -> str:
    blocks = [f"[Context {i}] source={c['source_uri']}\n{c['text']}" for i, c in enumerate(chunks, 1)]
    return (
        "You are a helpful assistant. Use the provided context to answer. "
        "If the context does not contain the answer, say you do not know.\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {query}\nAnswer:"
    )


def answer(
    user: User,
    query: str,
    candidate_chunks: list[dict],
    policy: AccessPolicy,
    pseudo: EntityPseudonymizer,
    audit: AuditLog,
    llm: Callable[[str], str],
    purpose: str | None = None,
    governed: bool = True,
    vault=None,
) -> dict:
    """`pseudo` is EntityPseudonymizer (table in memory) or LookupIndex (table kept in `vault`)."""
    # (1) document access, before anything is sent to the model
    if governed:
        chunks, dropped = policy.filter_chunks(user, candidate_chunks)
        for d in dropped:
            audit.write("doc_denied", user=user.user_id, role=user.role, source=d["source_uri"], reason=d["_access"])
    else:
        chunks, dropped = candidate_chunks, []

    sent_chunks = [{"source_uri": c["source_uri"], "text": pseudo.tokenize_text(c["text"])[0]} for c in chunks]
    sent_query = pseudo.tokenize_text(query)[0]
    query_values = {s.text for s in detect_spans(query, "balanced")}  # the user typed these already
    prompt = build_prompt(sent_query, sent_chunks)
    raw = llm(prompt)

    # (2) restore token by token
    final = raw
    allowed_values: set[str] = set(query_values)
    restore_log = []
    for m in sorted(set(_TOKEN_RE.finditer(raw)), key=lambda m: m.start(), reverse=True):
        token, entity = m.group(0), int(m.group(1))
        if vault is not None:  # table lives in the separate vault; it checks policy and logs
            value = vault.restore(user, token, purpose) if governed else None
            ok = value is not None
        else:
            value = pseudo._token_to_value.get(token)
            if value is None:
                continue
            if governed:
                ok, why = policy.can_restore(user, entity, purpose)
                em = policy.entities.get(entity)
                audit.write(
                    "restore_allowed" if ok else "restore_denied",
                    user=user.user_id, role=user.role, token=token,
                    customer=em.customer_id if em else None, purpose=purpose, reason=why,
                )
            else:
                ok = True
        if ok:
            final = final.replace(token, value)
            allowed_values.add(value)
        restore_log.append({"token": token, "restored": ok})

    # (3) rule guard over the user-visible answer
    context_values = {s.text for c in chunks for s in detect_spans(c["text"], "balanced")} | query_values
    if governed:
        g = check_answer(final, allowed_values, context_values)
        if not g.passed:
            audit.write("guard_block", user=user.user_id, role=user.role,
                        blocked=len(g.blocked_values), ungrounded=len(g.ungrounded_values))
        final = g.text

    return {
        "prompt": prompt,
        "raw_answer": raw,
        "final_answer": final,
        "chunks_sent": [c["source_uri"] for c in chunks],
        "chunks_dropped": [d["source_uri"] for d in dropped],
        "restore_log": restore_log,
    }
