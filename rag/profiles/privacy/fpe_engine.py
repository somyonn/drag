"""Format-preserving encryption (NIST FF1) for structured PII types."""

from __future__ import annotations

import os
from typing import Callable

from fastfpe import ff1

from rag.profiles.privacy.detect import PiiSpan
from rag.profiles.privacy.vault import SessionVault

FPE_PII_TYPES: frozenset[str] = frozenset({"phone", "rrn", "credit_card", "ip"})
VAULT_FALLBACK_TYPES: frozenset[str] = frozenset({"email", "aws_key"})
FPE_MIN_DIGITS = 6

_DEFAULT_DEV_KEY = "2b7e151628aed2a6abf7158809cf4f3c"
_DIGITS = "0123456789"


def fpe_key() -> str:
    return os.getenv("FPE_KEY", _DEFAULT_DEV_KEY)


def fpe_tweak(pii_type: str) -> str:
    """FF1 tweak must be hex; derive a stable hex tweak per PII type."""
    explicit = os.getenv("FPE_TWEAK", "")
    if explicit:
        return explicit
    import hashlib

    return hashlib.sha256(f"drag-{pii_type}".encode("utf-8")).hexdigest()[:16]


def _encrypt_digits(plaintext_digits: str, pii_type: str) -> str:
    if not plaintext_digits:
        return plaintext_digits
    if len(set(plaintext_digits)) < 2 and len(plaintext_digits) > 1:
        plaintext_digits = plaintext_digits[:-1] + str((int(plaintext_digits[-1]) + 1) % 10)
    return ff1.encrypt(fpe_key(), fpe_tweak(pii_type), _DIGITS, plaintext_digits)


def _decrypt_digits(ciphertext_digits: str, pii_type: str) -> str:
    if not ciphertext_digits:
        return ciphertext_digits
    return ff1.decrypt(fpe_key(), fpe_tweak(pii_type), _DIGITS, ciphertext_digits)


def _swap_digits(original: str, encrypted_digits: str) -> str:
    out: list[str] = []
    di = 0
    for ch in original:
        if ch.isdigit():
            out.append(encrypted_digits[di] if di < len(encrypted_digits) else ch)
            di += 1
        else:
            out.append(ch)
    return "".join(out)


def _extract_digits(text: str) -> str:
    return "".join(c for c in text if c.isdigit())


def fpe_encrypt_span(span: PiiSpan) -> str:
    if span.pii_type not in FPE_PII_TYPES:
        raise ValueError(f"FPE not supported for type: {span.pii_type}")
    digits = _extract_digits(span.text)
    if not digits:
        return span.text
    encrypted = _encrypt_digits(digits, span.pii_type)
    return _swap_digits(span.text, encrypted)


def fpe_decrypt_token(token: str, pii_type: str) -> str:
    digits = _extract_digits(token)
    if not digits:
        return token
    decrypted = _decrypt_digits(digits, pii_type)
    return _swap_digits(token, decrypted)


class FpeSession:
    """FF1 for numeric PII; vault surrogates for email/aws_key."""

    def __init__(self, vault: SessionVault | None = None) -> None:
        self._vault = vault or SessionVault()
        self._fpe_tokens: dict[str, tuple[str, str]] = {}

    @property
    def vault(self) -> SessionVault:
        return self._vault

    def tokenize_span(self, span: PiiSpan) -> str:
        if span.pii_type in VAULT_FALLBACK_TYPES:
            return self._vault.surrogate_for(span)
        digits = _extract_digits(span.text)
        if span.pii_type in FPE_PII_TYPES and len(digits) >= FPE_MIN_DIGITS:
            token = fpe_encrypt_span(span)
            self._fpe_tokens[token] = (span.text, span.pii_type)
            return token
        return self._vault.surrogate_for(span)

    def detokenize_candidates(self) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for token in self._fpe_tokens:
            items.append((token, "fpe"))
        for surrogate in self._vault.all_surrogates():
            items.append((surrogate, "vault"))
        items.sort(key=lambda x: len(x[0]), reverse=True)
        return items

    def detokenize_token(self, token: str, kind: str) -> str | None:
        if kind == "vault":
            return self._vault.surrogate_to_original.get(token)
        if token in self._fpe_tokens:
            original, pii_type = self._fpe_tokens[token]
            try:
                return fpe_decrypt_token(token, pii_type)
            except Exception:
                return original
        return None
