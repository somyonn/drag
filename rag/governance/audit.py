"""Append-only audit log with a hash chain.

Each line stores the hash of the previous line, so deleting or editing a past line breaks
the chain and `verify()` reports where. Real values are never written to the log; only the
token, the customer id, the decision and the reason.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last = self._tail_hash()

    def _tail_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                last = json.loads(line)["hash"]
        return last

    def write(self, event: str, **fields) -> dict:
        rec = {
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
            "event": event,
            **fields,
            "prev": self._last,
        }
        body = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        rec["hash"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        self._last = rec["hash"]
        return rec

    def verify(self) -> tuple[bool, int | None]:
        """Return (ok, first broken line number)."""
        prev = GENESIS
        if not self.path.exists():
            return True, None
        for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec.get("prev") != prev:
                return False, i
            body = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            if hashlib.sha256(body.encode("utf-8")).hexdigest() != h:
                return False, i
            prev = h
        return True, None
