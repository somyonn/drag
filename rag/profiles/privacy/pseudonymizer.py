"""Pseudonymization strategies: redaction, vault surrogate, FPE."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.profiles.privacy.detect import PiiSpan, detect_spans
from rag.profiles.privacy.fpe_engine import FpeSession
from rag.profiles.privacy.patterns import PII_PATTERN_SETS, PII_REPLACEMENTS
from rag.profiles.privacy.vault import SessionVault


@dataclass
class DetokenizeStats:
    """Detokenize outcomes. ``success_rate`` uses tokens that appeared in the answer."""

    total_tokens: int = 0
    restored: int = 0
    unrestored: list[str] = field(default_factory=list)
    session_tokens: int = 0
    tokens_in_answer: int = 0

    @property
    def success_rate(self) -> float:
        if self.tokens_in_answer == 0:
            return 1.0
        return self.restored / self.tokens_in_answer

    @property
    def session_success_rate(self) -> float:
        """Legacy: restored / all session surrogates (often pessimistic)."""
        if self.session_tokens == 0:
            return 1.0
        return self.restored / self.session_tokens


def _apply_spans(text: str, spans: list[PiiSpan], replace_fn) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    if not spans:
        return text, counts
    parts: list[str] = []
    last = 0
    for span in spans:
        parts.append(text[last:span.start])
        replacement = replace_fn(span)
        parts.append(replacement)
        counts[span.pii_type] = counts.get(span.pii_type, 0) + 1
        last = span.end
    parts.append(text[last:])
    return "".join(parts), counts


class RedactionPseudonymizer:
    mode = "redaction"

    def __init__(self, level: str = "balanced") -> None:
        self.level = level
        self._replacements = {t: PII_REPLACEMENTS[t] for t in PII_REPLACEMENTS}

    def tokenize_text(self, text: str) -> tuple[str, dict[str, int]]:
        patterns = PII_PATTERN_SETS.get(self.level, PII_PATTERN_SETS["balanced"])
        counts: dict[str, int] = {}
        for name, pattern, replacement in patterns:
            text, n = pattern.subn(replacement, text)
            if n:
                counts[name] = counts.get(name, 0) + n
        return text, counts

    def detokenize_text(self, text: str) -> tuple[str, DetokenizeStats]:
        return text, DetokenizeStats()


class VaultPseudonymizer:
    mode = "vault"

    def __init__(self, vault: SessionVault | None = None, level: str = "balanced") -> None:
        self.vault = vault or SessionVault()
        self.level = level

    def tokenize_text(self, text: str) -> tuple[str, dict[str, int]]:
        spans = detect_spans(text, self.level)
        return _apply_spans(text, spans, self.vault.surrogate_for)

    def detokenize_text(self, text: str) -> tuple[str, DetokenizeStats]:
        surrogates = self.vault.all_surrogates()
        in_answer = [s for s in surrogates if s in text]
        restored = 0
        for surrogate in surrogates:
            original = self.vault.surrogate_to_original.get(surrogate)
            if not original or surrogate not in text:
                continue
            text = text.replace(surrogate, original)
            restored += 1
        stats = DetokenizeStats(
            total_tokens=len(in_answer),
            restored=restored,
            unrestored=[s for s in in_answer if s in text],
            session_tokens=len(surrogates),
            tokens_in_answer=len(in_answer),
        )
        return text, stats


class FpePseudonymizer:
    mode = "fpe"

    def __init__(self, session: FpeSession | None = None, level: str = "balanced") -> None:
        self.session = session or FpeSession()
        self.level = level

    def tokenize_text(self, text: str) -> tuple[str, dict[str, int]]:
        spans = detect_spans(text, self.level)
        return _apply_spans(text, spans, self.session.tokenize_span)

    def detokenize_text(self, text: str) -> tuple[str, DetokenizeStats]:
        candidates = self.session.detokenize_candidates()
        in_answer = [token for token, _ in candidates if token in text]
        restored = 0
        unrestored: list[str] = []
        for token, kind in candidates:
            original = self.session.detokenize_token(token, kind)
            if original is None:
                continue
            if token not in text:
                continue
            text = text.replace(token, original)
            restored += 1
        for token in in_answer:
            if token in text:
                unrestored.append(token)
        stats = DetokenizeStats(
            total_tokens=len(in_answer),
            restored=restored,
            unrestored=unrestored,
            session_tokens=len(candidates),
            tokens_in_answer=len(in_answer),
        )
        return text, stats
