"""Entity-consistent pseudonymization (added 2026-11, post-submission experiment).

Idea: before documents are chunked, every PII value that belongs to the same record
(same customer row, or the same position across parallel lists) gets one shared entity
number, e.g. ``[CUST03_EMAIL]`` and ``[CUST03_CARD]``. The number stays the same across
chunks and documents, so the model can see which values belong together, and the token
does not look like a real value. Real values stay in this object and are restored only
when the caller says the requester is authorized.
"""

from __future__ import annotations

import re

from rag.profiles.privacy.detect import PiiSpan, detect_spans
from rag.profiles.privacy.pseudonymizer import DetokenizeStats

_TYPE_TAG = {
    "email": "EMAIL",
    "phone": "PHONE",
    "rrn": "RRN",
    "credit_card": "CARD",
    "ip": "IP",
    "aws_key": "AWSKEY",
}

_TOKEN_RE = re.compile(r"\[CUST\d{2,}_[A-Z]+\d*\]")


def records_from_document(text: str, level: str = "balanced") -> list[str]:
    """Split a document into record units that each belong to one entity.

    - Parallel lists: lines whose PII items are all one type and comma separated
      (e.g. ``Emails: a, b, c`` / ``Cards: x, y, z``) with the same item count are
      zipped by position, so item i of every list forms record i.
    - Otherwise every line is one record.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    list_lines: list[list[str]] = []
    other_lines: list[str] = []
    for ln in lines:
        spans = detect_spans(ln, level)
        types = {s.pii_type for s in spans}
        if len(spans) >= 2 and len(types) == 1 and "," in ln:
            list_lines.append([s.text for s in spans])
        else:
            other_lines.append(ln)

    records: list[str] = []
    if list_lines:
        sizes = {len(items) for items in list_lines}
        if len(sizes) == 1:
            n = sizes.pop()
            for i in range(n):
                records.append(" | ".join(items[i] for items in list_lines))
        else:
            for items in list_lines:
                records.extend(items)
    records.extend(other_lines)
    return records


class EntityPseudonymizer:
    mode = "entity"

    def __init__(self, level: str = "balanced") -> None:
        self.level = level
        self._value_to_entity: dict[tuple[str, str], int] = {}
        self._value_to_token: dict[tuple[str, str], str] = {}
        self._token_to_value: dict[str, str] = {}
        self._entity_type_counts: dict[tuple[int, str], int] = {}
        self._next_entity = 1

    # ---- ingest time (before chunking) ----
    def register_document(self, text: str) -> None:
        for record in records_from_document(text, self.level):
            self.register_record(record)

    def register_record(self, record: str) -> int | None:
        spans = detect_spans(record, self.level)
        if not spans:
            return None
        entity = None
        for s in spans:
            entity = self._value_to_entity.get((s.pii_type, s.text))
            if entity is not None:
                break
        if entity is None:
            entity = self._new_entity()
        for s in spans:
            self._assign(s, entity)
        return entity

    def _new_entity(self) -> int:
        entity = self._next_entity
        self._next_entity += 1
        return entity

    def _assign(self, span: PiiSpan, entity: int) -> str:
        key = (span.pii_type, span.text)
        if key in self._value_to_token:
            return self._value_to_token[key]
        tag = _TYPE_TAG.get(span.pii_type, "PII")
        count = self._entity_type_counts.get((entity, tag), 0) + 1
        self._entity_type_counts[(entity, tag)] = count
        suffix = "" if count == 1 else str(count)
        token = f"[CUST{entity:02d}_{tag}{suffix}]"
        self._value_to_entity[key] = entity
        self._value_to_token[key] = token
        self._token_to_value[token] = span.text
        return token

    # ---- query / context time ----
    def tokenize_text(self, text: str) -> tuple[str, dict[str, int]]:
        spans = detect_spans(text, self.level)
        counts: dict[str, int] = {}
        parts: list[str] = []
        last = 0
        for s in spans:
            parts.append(text[last:s.start])
            key = (s.pii_type, s.text)
            token = self._value_to_token.get(key)
            if token is None:  # value never seen at ingest: its own new entity
                token = self._assign(s, self._new_entity())
            parts.append(token)
            counts[s.pii_type] = counts.get(s.pii_type, 0) + 1
            last = s.end
        parts.append(text[last:])
        return "".join(parts), counts

    def detokenize_text(self, text: str, authorized: bool = True) -> tuple[str, DetokenizeStats]:
        in_answer = sorted(set(_TOKEN_RE.findall(text)))
        if not authorized:
            return text, DetokenizeStats(
                total_tokens=len(in_answer),
                restored=0,
                unrestored=in_answer,
                session_tokens=len(self._token_to_value),
                tokens_in_answer=len(in_answer),
            )
        restored = 0
        for token in in_answer:
            original = self._token_to_value.get(token)
            if original is None:
                continue
            text = text.replace(token, original)
            restored += 1
        return text, DetokenizeStats(
            total_tokens=len(in_answer),
            restored=restored,
            unrestored=[t for t in in_answer if t in text],
            session_tokens=len(self._token_to_value),
            tokens_in_answer=len(in_answer),
        )
