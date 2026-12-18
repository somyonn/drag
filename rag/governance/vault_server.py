"""④ 금고를 별도 서버(별도 프로세스)로 분리 (2026-11 고도화, DB Inc. 면접 지적 "금고 기술과 구조").

11/15 버전(vault_store.TokenVault)은 금고가 RAG 앱과 같은 프로그램 안의 객체였다. 앱 메모리를 읽을 수 있으면
금고 키도 읽을 수 있었다. 이번에는 금고를 따로 띄운 HTTP 서버로 옮기고, 앱은 요청만 보낼 수 있게 했다.

구조
  [수집 작업(ingest)] --put--> [금고 서버] <--restore-- [RAG 앱(app)]
                                  |  금고 키(키링)  ← 이 프로세스만 읽음
                                  |  고객 소유 정보(entities) ← 권한 판단을 서버가 직접 함
                                  |  감사 로그(해시 체인)
  - 서비스 인증: 요청마다 HMAC 서명(서비스 이름, 시각, 1회용 번호, 본문). 서명 없거나 틀리면 거절,
    60초가 지났거나 같은 1회용 번호를 다시 쓰면(재전송) 거절.
  - 최소 권한: ingest는 put만, app은 restore만, admin은 키 교체만. 목록 조회나 전체 내보내기 API는 없음.
  - 권한 판단은 서버에서: 앱이 "허용"이라고 우겨도 소용없음. 사용자 역할과 지점, 사유로 서버가 policy.can_restore 판단.
  - 키 교체(로테이션): 키에 버전(v1, v2, ...)을 붙여 저장. rotate하면 새 키를 만들고 모든 항목을 새 키로 다시 암호화한 뒤
    옛 키를 키링에서 지움. 파일은 임시 파일에 쓰고 한 번에 바꿔(원자적 교체) 중간에 꺼져도 반쯤 바뀐 파일이 남지 않음.
  - 남용 감지: 사용자별 1분에 복원 N회 초과 시 거절하고 감사 로그에 rate_limited 기록.

한계(면접에서 먼저 말할 것)
  - 같은 맥 안의 다른 프로세스일 뿐, 다른 서버나 망 분리는 아님. 키링도 파일(권한 600)이고 KMS나 HSM이 아님.
  - 사용자 신원(역할, 지점)은 앱이 요청에 담아 보냄. 실제로는 SSO 토큰(JWT)을 금고가 직접 검증해야 함.
  - HTTP 평문(127.0.0.1만 열림). 실제로는 TLS, 가능하면 상호 TLS(mTLS).

실행
  python -m rag.governance.vault_server --dir runs/vault_server --port 8765
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag.governance.audit import AuditLog
from rag.governance.policy import AccessPolicy, EntityMeta, User
from rag.governance.vault_store import _Cipher

TOKEN_RE = re.compile(r"\[CUST(\d{2,})_[A-Z]+\d*\]")
SERVICES = ("ingest", "app", "admin")
ALLOWED = {"/put": "ingest", "/register_entity": "ingest", "/restore": "app", "/admin/rotate": "admin"}
MAX_SKEW_S = 60


# --------------------------------------------------------------------------- 서명 (클라이언트와 공유하는 규칙)
def sign(key: bytes, service: str, ts: str, nonce: str, path: str, body: bytes) -> str:
    msg = b"\n".join([service.encode(), ts.encode(), nonce.encode(), path.encode(), hashlib.sha256(body).hexdigest().encode()])
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def write_atomic(p: Path, text: str) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


def ensure_service_keys(key_dir: Path) -> None:
    """서비스별 서명 키. 각 서비스는 자기 키 파일 하나만 받는다(실제로는 비밀 관리 도구로 배포)."""
    key_dir.mkdir(parents=True, exist_ok=True)
    for s in SERVICES:
        p = key_dir / f"svc_{s}.key"
        if not p.exists():
            p.write_bytes(base64.urlsafe_b64encode(secrets.token_bytes(32)))
            os.chmod(p, 0o600)


class Keyring:
    """버전이 붙은 금고 키 묶음. 서버 프로세스만 읽는다."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
        else:
            d = {"active": "v1", "keys": {"v1": base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()}}
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(path, json.dumps(d))
        self.active = d["active"]
        self.keys = {k: base64.urlsafe_b64decode(v) for k, v in d["keys"].items()}
        self._ciphers = {k: _Cipher(v) for k, v in self.keys.items()}

    def cipher(self, ver: str) -> _Cipher:
        return self._ciphers[ver]

    def save(self) -> None:
        write_atomic(self.path, json.dumps({"active": self.active, "keys": {k: base64.urlsafe_b64encode(v).decode() for k, v in self.keys.items()}}))


class VaultCore:
    def __init__(self, data_dir: Path, key_dir: Path, rate_per_min: int = 20) -> None:
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.keyring = Keyring(key_dir / "vault_keyring.json")
        self.svc_keys = {s: base64.urlsafe_b64decode((key_dir / f"svc_{s}.key").read_bytes()) for s in SERVICES}
        self.audit = AuditLog(data_dir / "vault_audit.jsonl")
        self.store_path = data_dir / "vault_entries.json"
        self.entities_path = data_dir / "entities.json"
        self.rows: dict[str, dict] = json.loads(self.store_path.read_text(encoding="utf-8")) if self.store_path.exists() else {}
        self.policy = AccessPolicy()
        if self.entities_path.exists():
            for e, m in json.loads(self.entities_path.read_text(encoding="utf-8")).items():
                self.policy.entities[int(e)] = EntityMeta(int(e), m["customer_id"], m["branch"])
        self.lock = threading.Lock()
        self.seen_nonces: dict[str, float] = {}
        self.rate_per_min = rate_per_min
        self.recent: dict[str, deque] = {}

    # -- 인증
    def authenticate(self, path: str, headers, body: bytes) -> tuple[bool, str, str]:
        service, ts, nonce, sig = (headers.get(h, "") for h in ("X-Service", "X-Timestamp", "X-Nonce", "X-Signature"))
        if service not in self.svc_keys:
            return False, service, "unknown service"
        try:
            if abs(time.time() - float(ts)) > MAX_SKEW_S:
                return False, service, "timestamp outside window"
        except ValueError:
            return False, service, "bad timestamp"
        if not hmac.compare_digest(sig, sign(self.svc_keys[service], service, ts, nonce, path, body)):
            return False, service, "bad signature"
        with self.lock:
            now = time.time()
            for n, t in list(self.seen_nonces.items()):
                if now - t > MAX_SKEW_S:
                    del self.seen_nonces[n]
            if nonce in self.seen_nonces:
                return False, service, "replayed request"
            self.seen_nonces[nonce] = now
        if ALLOWED.get(path) != service:
            return False, service, f"service {service} may not call {path}"
        return True, service, "ok"

    # -- 동작
    def register_entity(self, d: dict) -> dict:
        with self.lock:
            self.policy.entities[int(d["entity"])] = EntityMeta(int(d["entity"]), d["customer_id"], d["branch"])
            write_atomic(self.entities_path, json.dumps({e: {"customer_id": m.customer_id, "branch": m.branch} for e, m in self.policy.entities.items()}))
        self.audit.write("entity_registered", entity=int(d["entity"]), customer=d["customer_id"], branch=d["branch"])
        return {"ok": True}

    def put(self, d: dict) -> dict:
        token, value = d["token"], d["value"]
        if not TOKEN_RE.fullmatch(token):
            return {"ok": False, "reason": "bad token"}
        with self.lock:
            if token not in self.rows:
                ver = self.keyring.active
                self.rows[token] = {"kv": ver, "ct": self.keyring.cipher(ver).encrypt(value)}
                write_atomic(self.store_path, json.dumps(self.rows))
        self.audit.write("put", token=token)
        return {"ok": True}

    def restore(self, d: dict) -> dict:
        user = User(d["user_id"], d["role"], d.get("branch"))
        token, purpose = d["token"], d.get("purpose")
        now = time.time()
        with self.lock:
            q = self.recent.setdefault(user.user_id, deque())
            while q and now - q[0] > 60:
                q.popleft()
            limited = len(q) >= self.rate_per_min
            if not limited:
                q.append(now)
        if limited:
            self.audit.write("rate_limited", user=user.user_id, role=user.role, token=token)
            return {"ok": False, "reason": f"more than {self.rate_per_min} restores per minute"}
        m = TOKEN_RE.fullmatch(token)
        row = self.rows.get(token)
        if not m or row is None:
            self.audit.write("restore_denied", user=user.user_id, role=user.role, token=token, reason="unknown token")
            return {"ok": False, "reason": "unknown token"}
        entity = int(m.group(1))
        ok, why = self.policy.can_restore(user, entity, purpose)
        em = self.policy.entities.get(entity)
        self.audit.write("restore_allowed" if ok else "restore_denied", user=user.user_id, role=user.role, token=token,
                         customer=em.customer_id if em else None, purpose=purpose, reason=why)
        if not ok:
            return {"ok": False, "reason": why}
        return {"ok": True, "value": self.keyring.cipher(row["kv"]).decrypt(row["ct"])}

    def rotate(self, d: dict) -> dict:
        with self.lock:
            old = self.keyring.active
            new = f"v{int(old[1:]) + 1}"
            self.keyring.keys[new] = secrets.token_bytes(32)
            self.keyring._ciphers[new] = _Cipher(self.keyring.keys[new])
            # 1) 새 키를 키링에 먼저 저장(이 단계에서 꺼져도 옛 키로 모두 읽을 수 있음)
            self.keyring.save()
            # 2) 모든 항목을 새 키로 다시 암호화해 한 번에 교체
            new_rows = {t: {"kv": new, "ct": self.keyring.cipher(new).encrypt(self.keyring.cipher(r["kv"]).decrypt(r["ct"]))} for t, r in self.rows.items()}
            write_atomic(self.store_path, json.dumps(new_rows))
            self.rows = new_rows
            # 3) 활성 키를 바꾸고 옛 키를 지움
            retired = [k for k in self.keyring.keys if k != new]
            for k in retired:
                del self.keyring.keys[k]
                del self.keyring._ciphers[k]
            self.keyring.active = new
            self.keyring.save()
        self.audit.write("key_rotated", old=old, new=new, reencrypted=len(new_rows), retired=retired, reason=d.get("reason"))
        return {"ok": True, "old": old, "new": new, "reencrypted": len(new_rows)}


def make_handler(core: VaultCore):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 표준 출력에 요청 로그를 찍지 않음
            pass

        def _send(self, code: int, obj: dict) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "entries": len(core.rows), "key_version": core.keyring.active})
            self._send(404, {"ok": False})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            ok, service, why = core.authenticate(self.path, self.headers, body)
            if not ok:
                core.audit.write("auth_rejected", service=service, path=self.path, reason=why)
                code = 403 if why.startswith("service ") else 401
                return self._send(code, {"ok": False, "reason": why})
            d = json.loads(body or b"{}")
            fn = {"/put": core.put, "/register_entity": core.register_entity, "/restore": core.restore, "/admin/rotate": core.rotate}[self.path]
            self._send(200, fn(d))

    return H


class _LocalHTTPServer(ThreadingHTTPServer):
    """HTTPServer.server_bind는 socket.getfqdn(역방향 DNS)을 부르는데, 맥에서 이 조회가 0~35초씩 걸려 서버 시작이 늦어진다.
    127.0.0.1에만 여니 DNS 조회 없이 이름을 고정한다."""

    def server_bind(self):
        import socketserver

        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/vault_server")
    ap.add_argument("--key-dir", default=os.environ.get("DRAG_VAULT_KEY_DIR", "~/.drag_keys/vault_server"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--rate", type=int, default=20)
    args = ap.parse_args()
    key_dir = Path(args.key_dir).expanduser()
    ensure_service_keys(key_dir)
    core = VaultCore(Path(args.dir), key_dir, args.rate)
    srv = _LocalHTTPServer(("127.0.0.1", args.port), make_handler(core))
    print(f"vault server on 127.0.0.1:{args.port} entries={len(core.rows)} key={core.keyring.active}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
