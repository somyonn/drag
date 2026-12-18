"""Rule checks that sit above the LLM (and above any LLM judge).

The answer from the LLM, and a score from an LLM judge, are both treated as untrusted.
These checks are plain code, so they give the same result every time:
  - leak check: every personal value in the final answer must belong to a customer the
    user may see; anything else is masked and logged.
  - grounding check: every personal value in the answer must appear in the context the
    model was given (catches made-up values).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.profiles.privacy.detect import detect_spans


@dataclass
class GuardResult:
    text: str
    blocked_values: list[str] = field(default_factory=list)
    ungrounded_values: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.blocked_values and not self.ungrounded_values


def check_answer(answer: str, allowed_values: set[str], context_values: set[str], level: str = "balanced") -> GuardResult:
    res = GuardResult(text=answer)
    for s in sorted(detect_spans(answer, level), key=lambda s: s.start, reverse=True):
        v = s.text
        if v not in context_values:
            res.ungrounded_values.append(v)
        if v not in allowed_values:
            res.blocked_values.append(v)
            res.text = res.text[: s.start] + f"[BLOCKED_{s.pii_type.upper()}]" + res.text[s.end :]
    return res
