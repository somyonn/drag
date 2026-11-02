"""Session-scoped vault for reversible surrogate pseudonymization."""

from __future__ import annotations

import random
import re
import secrets
import string
from typing import Callable

from rag.profiles.privacy.detect import PiiSpan

_ALNUM = string.ascii_uppercase + string.digits


def _random_digits(n: int, rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _format_with_template(original: str, digit_template: str, rng: random.Random) -> str:
    digits = list(_random_digits(len(digit_template), rng))
    out: list[str] = []
    di = 0
    for ch in original:
        if ch.isdigit():
            out.append(digits[di] if di < len(digits) else str(rng.randint(0, 9)))
            di += 1
        else:
            out.append(ch)
    return "".join(out)


def _surrogate_phone(original: str, rng: random.Random) -> str:
    digit_count = sum(c.isdigit() for c in original)
    if digit_count == 0:
        return original
    return _format_with_template(original, "0" * digit_count, rng)


def _surrogate_rrn(original: str, rng: random.Random) -> str:
    return _format_with_template(original, "0" * 13, rng)


def _surrogate_credit_card(original: str, rng: random.Random) -> str:
    return _format_with_template(original, "0" * 16, rng)


def _surrogate_ip(original: str, rng: random.Random) -> str:
    if ":" in original:
        parts = original.split(":")
        return ":".join(secrets.token_hex(2)[: len(p)] if p else p for p in parts)
    octets = original.split(".")
    return ".".join(str(rng.randint(0, 255)) for _ in octets)


def _surrogate_email(original: str, rng: random.Random) -> str:
    _ = rng
    local, _, domain = original.partition("@")
    if not domain:
        return f"user_{secrets.token_hex(3)}@masked.local"
    safe_local = re.sub(r"[^a-zA-Z0-9._+-]", "_", local)[:24] or "user"
    return f"{safe_local}_{secrets.token_hex(2)}@{domain}"


def _surrogate_aws_key(original: str, rng: random.Random) -> str:
    prefix = original[:4].upper() if len(original) >= 4 else "AKIA"
    body = "".join(rng.choice(_ALNUM) for _ in range(16))
    return f"{prefix}{body}"


_SURROGATE_BY_TYPE: dict[str, Callable[[str, random.Random], str]] = {
    "phone": _surrogate_phone,
    "rrn": _surrogate_rrn,
    "credit_card": _surrogate_credit_card,
    "ip": _surrogate_ip,
    "email": _surrogate_email,
    "aws_key": _surrogate_aws_key,
}


class SessionVault:
    """Maps original PII values to session-consistent surrogates."""

    def __init__(self, seed: int | None = None) -> None:
        self._original_to_surrogate: dict[tuple[str, str], str] = {}
        self._surrogate_to_original: dict[str, str] = {}
        self._rng = random.Random(seed)

    def surrogate_for(self, span: PiiSpan) -> str:
        key = (span.pii_type, span.text)
        if key in self._original_to_surrogate:
            return self._original_to_surrogate[key]

        generator = _SURROGATE_BY_TYPE.get(span.pii_type, _surrogate_email)
        candidate = generator(span.text, self._rng)
        attempts = 0
        while candidate in self._surrogate_to_original and self._surrogate_to_original[candidate] != span.text:
            candidate = generator(span.text, self._rng)
            attempts += 1
            if attempts > 32:
                candidate = f"{span.pii_type}_{secrets.token_hex(4)}"
                break

        self._original_to_surrogate[key] = candidate
        self._surrogate_to_original[candidate] = span.text
        return candidate

    @property
    def surrogate_to_original(self) -> dict[str, str]:
        return dict(self._surrogate_to_original)

    def all_surrogates(self) -> list[str]:
        return sorted(self._surrogate_to_original.keys(), key=len, reverse=True)
