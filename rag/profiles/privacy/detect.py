"""Non-overlapping PII span detection."""

from __future__ import annotations

from dataclasses import dataclass

from rag.profiles.privacy.patterns import PII_PATTERN_SETS


@dataclass(frozen=True)
class PiiSpan:
    pii_type: str
    start: int
    end: int
    text: str


def detect_spans(text: str, level: str = "balanced") -> list[PiiSpan]:
    """Return non-overlapping PII spans in document order."""
    patterns = PII_PATTERN_SETS.get(level, PII_PATTERN_SETS["balanced"])
    occupied = bytearray(len(text))
    spans: list[PiiSpan] = []

    for pii_type, pattern, _replacement in patterns:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if start >= end or any(occupied[start:end]):
                continue
            for i in range(start, end):
                occupied[i] = 1
            spans.append(PiiSpan(pii_type=pii_type, start=start, end=end, text=match.group()))

    spans.sort(key=lambda s: s.start)
    return spans
