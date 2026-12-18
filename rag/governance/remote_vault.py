"""금고 서버에 요청을 보내는 쪽(앱, 수집 작업). 금고 키는 없고, 자기 서비스 서명 키 하나만 가진다.

TokenVault와 같은 모양(put, restore)이라 LookupIndex(vault=RemoteVault(...))처럼 그대로 끼울 수 있다.
"""
from __future__ import annotations

import base64
import json
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag.governance.policy import User
from rag.governance.vault_server import sign


class RemoteVault:
    def __init__(self, base_url: str, service: str, key_file: str | Path) -> None:
        self.base = base_url.rstrip("/")
        self.service = service
        self._key = base64.urlsafe_b64decode(Path(key_file).expanduser().read_bytes())

    def _post(self, path: str, payload: dict, *, sign_with: bytes | None = None, nonce: str | None = None, ts: str | None = None) -> tuple[int, dict, dict]:
        body = json.dumps(payload).encode()
        ts = ts or str(time.time())
        nonce = nonce or secrets.token_hex(16)
        headers = {"Content-Type": "application/json", "X-Service": self.service, "X-Timestamp": ts, "X-Nonce": nonce,
                   "X-Signature": sign(sign_with if sign_with is not None else self._key, self.service, ts, nonce, path, body)}
        req = urllib.request.Request(self.base + path, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read()), headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}"), headers

    # TokenVault와 같은 이름
    def put(self, token: str, value: str) -> None:
        code, d, _ = self._post("/put", {"token": token, "value": value})
        if code != 200 or not d.get("ok"):
            raise RuntimeError(f"vault put failed: {code} {d}")

    def register_entity(self, entity: int, customer_id: str, branch: str) -> None:
        code, d, _ = self._post("/register_entity", {"entity": entity, "customer_id": customer_id, "branch": branch})
        if code != 200:
            raise RuntimeError(f"register failed: {code} {d}")

    def restore(self, user: User, token: str, purpose: str | None = None) -> str | None:
        code, d, _ = self._post("/restore", {"user_id": user.user_id, "role": user.role, "branch": user.branch, "token": token, "purpose": purpose})
        return d.get("value") if code == 200 and d.get("ok") else None

    def restore_raw(self, user: User, token: str, purpose: str | None = None) -> tuple[int, dict]:
        code, d, _ = self._post("/restore", {"user_id": user.user_id, "role": user.role, "branch": user.branch, "token": token, "purpose": purpose})
        return code, d

    def rotate(self, reason: str) -> tuple[int, dict]:
        code, d, _ = self._post("/admin/rotate", {"reason": reason})
        return code, d
