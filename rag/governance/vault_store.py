"""Keep the pseudonym table apart from the RAG app (added 2026-11).

Problem: whoever holds the table "real value <-> pseudonym token" (or the key that makes it)
can re-identify everyone. In the earlier code that table lived inside the same object the RAG
app used, so anything that could read the app's memory could read every real value.

Split here into two parts, each with its own key:
  - LookupIndex (lives in the RAG app): keyed hash of a value -> token. Enough to replace a
    value with its token at ingest / query time. Holds no real value and cannot be reversed
    without the index key.
  - TokenVault (separate store): token -> encrypted real value, written to its own file.
    The vault key is loaded from outside the repo (env var or key file). The only way to get
    a real value back is `restore(user, token, purpose)`, which checks the access policy and
    writes the decision to the audit log.

Encryption: uses `cryptography` (Fernet, AES-128-CBC + HMAC) when installed. Otherwise a
stdlib fallback (HMAC-SHA256 counter-mode keystream, encrypt-then-MAC) so the experiment runs
without new packages. In production this belongs in a managed KMS / HSM, not in app code.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path

from rag.governance.audit import AuditLog
from rag.governance.policy import AccessPolicy, User
from rag.profiles.privacy.detect import detect_spans

_TAG = {"email": "EMAIL", "phone": "PHONE", "rrn": "RRN", "credit_card": "CARD", "ip": "IP", "aws_key": "AWSKEY"}
_TOKEN_RE = re.compile(r"\[CUST(\d{2,})_[A-Z]+\d*\]")


# --------------------------------------------------------------------------- keys
def load_key(env_name: str, key_file: str | Path | None = None) -> bytes:
    """Key from env var (base64) or a key file outside the repo. Created on first use."""
    v = os.getenv(env_name)
    if v:
        return base64.urlsafe_b64decode(v)
    if key_file is None:
        raise RuntimeError(f"{env_name} is not set and no key file was given")
    p = Path(key_file).expanduser()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.urlsafe_b64encode(secrets.token_bytes(32)))
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return base64.urlsafe_b64decode(p.read_bytes())


# --------------------------------------------------------------------------- cipher
class _Cipher:
    def __init__(self, key: bytes, stdlib_only: bool = False) -> None:
        try:
            if stdlib_only:
                raise ImportError
            from cryptography.fernet import Fernet  # type: ignore
            self._f = Fernet(base64.urlsafe_b64encode(hashlib.sha256(key).digest()))
            self.name = "fernet"
        except ImportError:
            self._f = None
            self.name = "stdlib-hmac-ctr"
            self._ek = hmac.new(key, b"enc", hashlib.sha256).digest()
            self._mk = hmac.new(key, b"mac", hashlib.sha256).digest()

    def encrypt(self, plain: str) -> str:
        if self._f:
            return self._f.encrypt(plain.encode()).decode()
        nonce = secrets.token_bytes(16)
        data = plain.encode()
        stream = b"".join(hmac.new(self._ek, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
                          for i in range((len(data) + 31) // 32))
        ct = bytes(a ^ b for a, b in zip(data, stream))
        tag = hmac.new(self._mk, nonce + ct, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(nonce + ct + tag).decode()

    def decrypt(self, blob: str) -> str:
        if self._f:
            return self._f.decrypt(blob.encode()).decode()
        raw = base64.urlsafe_b64decode(blob)
        nonce, ct, tag = raw[:16], raw[16:-32], raw[-32:]
        if not hmac.compare_digest(tag, hmac.new(self._mk, nonce + ct, hashlib.sha256).digest()):
            raise ValueError("vault entry failed integrity check (wrong key or tampered)")
        stream = b"".join(hmac.new(self._ek, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
                          for i in range((len(ct) + 31) // 32))
        return bytes(a ^ b for a, b in zip(ct, stream)).decode()


# --------------------------------------------------------------------------- vault
class TokenVault:
    """Separate store: token -> encrypted real value. Restore only through policy + audit."""

    def __init__(self, path: str | Path, key: bytes, policy: AccessPolicy, audit: AuditLog) -> None:
        self.path = Path(path)
        self._cipher = _Cipher(key)
        self.policy = policy
        self.audit = audit
        self._rows: dict[str, str] = {}
        if self.path.exists():
            self._rows = json.loads(self.path.read_text(encoding="utf-8"))

    @property
    def cipher_name(self) -> str:
        return self._cipher.name

    def put(self, token: str, value: str) -> None:
        if token not in self._rows:
            self._rows[token] = self._cipher.encrypt(value)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._rows, ensure_ascii=False), encoding="utf-8")

    def restore(self, user: User, token: str, purpose: str | None = None) -> str | None:
        m = _TOKEN_RE.fullmatch(token)
        if not m or token not in self._rows:
            self.audit.write("restore_denied", user=user.user_id, role=user.role, token=token, reason="unknown token")
            return None
        entity = int(m.group(1))
        ok, why = self.policy.can_restore(user, entity, purpose)
        em = self.policy.entities.get(entity)
        self.audit.write("restore_allowed" if ok else "restore_denied", user=user.user_id, role=user.role,
                         token=token, customer=em.customer_id if em else None, purpose=purpose, reason=why)
        return self._cipher.decrypt(self._rows[token]) if ok else None


# --------------------------------------------------------------------------- app side
class LookupIndex:
    """What the RAG app keeps: keyed hash -> token. No real values."""

    def __init__(self, index_key: bytes, vault: TokenVault, level: str = "balanced") -> None:
        self._k = index_key
        self._vault = vault  # write-only use: put()
        self.level = level
        self._index: dict[str, str] = {}
        self._entity_type_counts: dict[tuple[int, str], int] = {}
        self._next_entity = 1

    def _h(self, pii_type: str, value: str) -> str:
        return hmac.new(self._k, f"{pii_type}|{value}".encode(), hashlib.sha256).hexdigest()

    def _assign(self, pii_type: str, value: str, entity: int) -> str:
        h = self._h(pii_type, value)
        if h in self._index:
            return self._index[h]
        tag = _TAG.get(pii_type, "PII")
        n = self._entity_type_counts.get((entity, tag), 0) + 1
        self._entity_type_counts[(entity, tag)] = n
        token = f"[CUST{entity:02d}_{tag}{'' if n == 1 else n}]"
        self._index[h] = token
        self._vault.put(token, value)  # real value leaves the app here, encrypted
        return token

    def register_record(self, record: str) -> int | None:
        spans = detect_spans(record, self.level)
        if not spans:
            return None
        entity = None
        for s in spans:
            t = self._index.get(self._h(s.pii_type, s.text))
            if t:
                entity = int(_TOKEN_RE.fullmatch(t).group(1))
                break
        if entity is None:
            entity = self._next_entity
            self._next_entity += 1
        for s in spans:
            self._assign(s.pii_type, s.text, entity)
        return entity

    def tokenize_text(self, text: str) -> tuple[str, dict[str, int]]:
        spans = detect_spans(text, self.level)
        out, last, counts = [], 0, {}
        for s in spans:
            out.append(text[last:s.start])
            t = self._index.get(self._h(s.pii_type, s.text))
            if t is None:
                e = self._next_entity
                self._next_entity += 1
                t = self._assign(s.pii_type, s.text, e)
            out.append(t)
            counts[s.pii_type] = counts.get(s.pii_type, 0) + 1
            last = s.end
        out.append(text[last:])
        return "".join(out), counts
