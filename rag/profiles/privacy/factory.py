"""Factory for privacy pseudonymizers."""

from __future__ import annotations

import hashlib

from rag.profiles.privacy.fpe_engine import FpeSession
from rag.profiles.privacy.pseudonymizer import FpePseudonymizer, RedactionPseudonymizer, VaultPseudonymizer
from rag.profiles.privacy.vault import SessionVault

PSEUDONYMIZATION_MODES: tuple[str, ...] = ("redaction", "vault", "fpe")


def make_pseudonymizer(
    mode: str,
    *,
    session_key: str = "",
    level: str = "balanced",
):
    normalized = (mode or "redaction").lower()
    if normalized not in PSEUDONYMIZATION_MODES:
        normalized = "redaction"

    seed = int(hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:8], 16) if session_key else None
    vault = SessionVault(seed=seed)

    if normalized == "vault":
        return VaultPseudonymizer(vault=vault, level=level)
    if normalized == "fpe":
        return FpePseudonymizer(session=FpeSession(vault=vault), level=level)
    return RedactionPseudonymizer(level=level)
