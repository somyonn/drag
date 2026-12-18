"""④ 금고 서버 분리 확인 실험. 가상 고객 데이터만 씀(실제 개인정보 없음).

금고 서버를 별도 프로세스로 띄우고, 이 스크립트(= 앱과 수집 작업 역할)는 서비스 서명 키로만 요청한다.
확인 항목
  A. 분리: 이 프로세스(앱 쪽)는 금고 키를 갖지 않음, 금고 파일에 평문 없음
  B. 인증: 서명 없음, 틀린 키, 재전송, 오래된 요청, 남의 권한(app이 put, ingest가 restore, app이 키 교체) 거절
  C. 권한은 서버가 판단: 상담원 자기 지점 허용, 다른 지점 거절, 분석가 거절, 책임자 사유 없음 거절, 사유 있음 허용
  D. 남용 감지: 1분에 21번째 복원부터 거절
  E. 키 교체: v1 → v2, 모든 항목 재암호화, 옛 키 삭제, 교체 뒤에도 복원 됨, 옛 키로는 새 파일을 못 엶
  F. 감사 로그: 해시 체인 검증 통과, 한 줄 고치면 그 줄에서 실패
  G. 속도: 서버 경유 복원 지연 vs 같은 프로세스 안 복호화

실행 (~/drag에서)
  python scripts/check_vault_server_nov.py
결과: reports/vault_server_nov_summary.md
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.governance.audit import AuditLog  # noqa: E402
from rag.governance.policy import User  # noqa: E402
from rag.governance.remote_vault import RemoteVault  # noqa: E402
from rag.governance.vault_store import _Cipher  # noqa: E402

CUSTOMERS = [  # 가상 고객: (entity, customer_id, branch, email, phone)
    (i, f"C{i:03d}", "gangnam" if i <= 5 else "busan", f"cust{i:02d}.test@example.com", f"010-0000-{1200 + i:04d}")
    for i in range(1, 11)
]
USERS = {
    "agent_gn": User("u_agent_gn", "agent", "gangnam"),
    "agent_bs": User("u_agent_bs", "agent", "busan"),
    "analyst": User("u_analyst", "analyst", None),
    "officer": User("u_officer", "privacy_officer", None),
}


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def wait_up(port: int, proc) -> None:
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("vault server exited: " + proc.stdout.read().decode(errors="replace"))
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("vault server did not start")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    work = Path(tempfile.mkdtemp(prefix="vault_nov_"))
    key_dir, data_dir = work / "keys", work / "data"
    port = free_port()
    env = {**os.environ, "PYTHONPATH": str(root)}
    proc = subprocess.Popen([sys.executable, "-m", "rag.governance.vault_server", "--dir", str(data_dir), "--key-dir", str(key_dir),
                             "--port", str(port), "--rate", "20"], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    checks: list[tuple[str, bool, str]] = []
    lat_lines: list[str] = []
    try:
        wait_up(port, proc)
        url = f"http://127.0.0.1:{port}"
        ingest = RemoteVault(url, "ingest", key_dir / "svc_ingest.key")
        app = RemoteVault(url, "app", key_dir / "svc_app.key")
        admin = RemoteVault(url, "admin", key_dir / "svc_admin.key")

        # 수집: 고객 등록과 실제 값 저장(수집 작업만 할 수 있음)
        tokens = {}
        for e, cid, br, email, phone in CUSTOMERS:
            ingest.register_entity(e, cid, br)
            for tag, val in (("EMAIL", email), ("PHONE", phone)):
                t = f"[CUST{e:02d}_{tag}]"
                ingest.put(t, val)
                tokens[t] = val
        all_values = list(tokens.values())

        # A. 분리
        app_state = repr({k: v for k, v in app.__dict__.items()}) + repr(ingest.__dict__)
        keyring_bytes = (key_dir / "vault_keyring.json").read_bytes()
        checks.append(("A1 앱 쪽 객체에 금고 키 없음", keyring_bytes not in app_state.encode() and "vault_keyring" not in app_state, "앱은 서비스 서명 키 파일 하나만 읽음"))
        vfile = (data_dir / "vault_entries.json").read_text()
        checks.append(("A2 금고 파일에 평문 0개", sum(v in vfile for v in all_values) == 0, f"실제 값 {len(all_values)}개 중 파일에 보이는 수 = {sum(v in vfile for v in all_values)}"))

        # B. 인증
        t0 = "[CUST01_EMAIL]"
        code, d, _ = app._post("/restore", {"user_id": "x", "role": "agent", "branch": "gangnam", "token": t0}, sign_with=b"\x00" * 32)
        checks.append(("B1 틀린 서명 키 거절", code == 401, f"{code} {d.get('reason')}"))
        import urllib.request
        try:
            urllib.request.urlopen(urllib.request.Request(url + "/restore", data=b"{}", method="POST"), timeout=5)
            checks.append(("B2 서명 없는 요청 거절", False, "200"))
        except urllib.error.HTTPError as e:
            checks.append(("B2 서명 없는 요청 거절", e.code == 401, str(e.code)))
        ts, nonce = str(time.time()), "fixed-nonce-for-replay-test"
        payload = {"user_id": "u_agent_gn", "role": "agent", "branch": "gangnam", "token": t0}
        c1, _, _ = app._post("/restore", payload, nonce=nonce, ts=ts)
        c2, d2, _ = app._post("/restore", payload, nonce=nonce, ts=ts)
        checks.append(("B3 같은 요청 재전송 거절", c1 == 200 and c2 == 401, f"첫 요청 {c1}, 재전송 {c2} {d2.get('reason')}"))
        c, d, _ = app._post("/restore", payload, ts=str(time.time() - 300))
        checks.append(("B4 5분 지난 요청 거절", c == 401, f"{c} {d.get('reason')}"))
        c, d, _ = app._post("/put", {"token": "[CUST99_EMAIL]", "value": "x"})
        checks.append(("B5 앱은 금고에 쓰기 불가", c == 403, f"{c} {d.get('reason')}"))
        c, d = ingest.restore_raw(USERS["officer"], t0, "dispute #118 refund check")
        checks.append(("B6 수집 작업은 복원 불가", c == 403, f"{c} {d.get('reason')}"))
        c, d = app.rotate("app tries rotation")
        checks.append(("B7 앱은 키 교체 불가", c == 403, f"{c} {d.get('reason')}"))

        # C. 권한 판단은 서버
        cases = [
            ("C1 강남 상담원, 강남 고객 → 허용", USERS["agent_gn"], "[CUST02_PHONE]", None, True),
            ("C2 부산 상담원, 강남 고객 → 거절", USERS["agent_bs"], "[CUST02_PHONE]", None, False),
            ("C3 분석가 → 거절", USERS["analyst"], "[CUST07_EMAIL]", None, False),
            ("C4 책임자, 사유 없음 → 거절", USERS["officer"], "[CUST07_EMAIL]", None, False),
            ("C5 책임자, 사유 있음 → 허용", USERS["officer"], "[CUST07_EMAIL]", "dispute #118 refund check", True),
            ("C6 모르는 토큰 → 거절", USERS["officer"], "[CUST55_EMAIL]", "dispute #118 refund check", False),
        ]
        for name, u, t, p, expect in cases:
            v = app.restore(u, t, p)
            got = v is not None
            right_value = (v == tokens.get(t)) if got else True
            checks.append((name, got == expect and right_value, "허용" if got else "거절"))

        # D. 남용 감지(같은 사용자 1분 20회 한도)
        burst_user = User("u_agent_burst", "agent", "gangnam")
        res = [app.restore(burst_user, "[CUST03_EMAIL]") is not None for _ in range(25)]
        checks.append(("D1 1분에 21번째부터 거절", sum(res) == 20 and not any(res[20:]), f"허용 {sum(res)} / 거절 {25 - sum(res)}"))

        # G. 속도(교체 전에 잼). 한도에 안 걸리게 사용자를 바꿔 가며
        lat = []
        for i in range(200):
            u = User(f"u_lat_{i // 15}", "agent", "gangnam")
            t = time.perf_counter(); app.restore(u, "[CUST01_EMAIL]"); lat.append((time.perf_counter() - t) * 1000)
        c_local = _Cipher(os.urandom(32)); blob = c_local.encrypt("cust01.test@example.com")
        loc = []
        for _ in range(200):
            t = time.perf_counter(); c_local.decrypt(blob); loc.append((time.perf_counter() - t) * 1000)
        lat.sort(); loc.sort()
        lat_lines = [f"| 금고 서버 경유 복원(HTTP, 서명, 권한 판단, 감사 기록 포함) | {lat[100]:.2f} | {lat[190]:.2f} |",
                     f"| 같은 프로세스 안 복호화만(11/15 방식에 가까움) | {loc[100]:.3f} | {loc[190]:.3f} |"]

        # E. 키 교체
        old_keyring = json.loads(keyring_bytes)
        old_file = vfile
        c, d = admin.rotate("scheduled 90-day rotation")
        new_keyring = json.loads((key_dir / "vault_keyring.json").read_text())
        new_file = (data_dir / "vault_entries.json").read_text()
        rows = json.loads(new_file)
        checks.append(("E1 관리자 키 교체 성공 v1→v2", c == 200 and d.get("new") == "v2" and d.get("reencrypted") == len(tokens), f"{c} {d}"))
        checks.append(("E2 모든 항목이 새 키 버전", all(r["kv"] == "v2" for r in rows.values()), f"{len(rows)}개"))
        checks.append(("E3 옛 키 v1은 키링에서 삭제", list(new_keyring["keys"]) == ["v2"], f"키링 = {list(new_keyring['keys'])}"))
        checks.append(("E4 암호문이 바뀜", old_file != new_file, ""))
        old_c = _Cipher(base64.urlsafe_b64decode(old_keyring["keys"]["v1"]))
        try:
            old_c.decrypt(rows["[CUST01_EMAIL]"]["ct"]); blocked = False
        except Exception:
            blocked = True
        checks.append(("E5 옛 키로 새 파일 못 엶", blocked, "유출된 옛 키는 교체 후 쓸모없음"))
        v = app.restore(User("u_after_rot", "agent", "gangnam"), "[CUST01_EMAIL]")
        checks.append(("E6 교체 뒤에도 정상 복원", v == tokens["[CUST01_EMAIL]"], ""))
        checks.append(("E7 교체 뒤 파일에도 평문 0개", sum(x in new_file for x in all_values) == 0, ""))

        # F. 감사 로그
        log = data_dir / "vault_audit.jsonl"
        proc.terminate(); proc.wait(timeout=5)
        ok, bad = AuditLog(log).verify()
        n_lines = sum(1 for _ in log.open())
        checks.append(("F1 감사 로그 해시 체인 검증", ok, f"{n_lines}줄"))
        tampered = work / "tampered.jsonl"
        lines = log.read_text().splitlines()
        rec = json.loads(lines[5]); rec["user"] = "someone_else"; lines[5] = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        tampered.write_text("\n".join(lines) + "\n")
        ok2, bad2 = AuditLog(tampered).verify()
        checks.append(("F2 한 줄 고치면 그 줄에서 검증 실패", (not ok2) and bad2 == 6, f"실패 위치 {bad2}번째 줄"))
        events = {}
        for line in log.read_text().splitlines():
            e = json.loads(line)["event"]; events[e] = events.get(e, 0) + 1
        checks.append(("F3 감사 로그에 실제 값 0개", sum(v in log.read_text() for v in all_values) == 0, ", ".join(f"{k} {v}" for k, v in sorted(events.items()))))
    finally:
        if proc.poll() is None:
            proc.terminate(); proc.wait(timeout=5)

    passed = sum(ok for _, ok, _ in checks)
    out = Path("reports"); out.mkdir(exist_ok=True)
    md = ["# 금고 서버 분리 확인 결과 (④, 11월 고도화)", "",
          f"- {passed}/{len(checks)} 통과. 가상 고객 10명, 실제 값 20개(이메일, 전화). 금고 서버 = 같은 맥의 별도 프로세스(127.0.0.1)",
          "", "| 확인 | 결과 | 내용 |", "|---|---|---|"]
    md += [f"| {n} | {'통과' if ok else '실패'} | {info} |" for n, ok, info in checks]
    md += ["", "## 속도", "", "| 방식 | p50(ms) | p95(ms) |", "|---|---|---|", *lat_lines,
           "", "## 한계", "- 같은 맥 안의 별도 프로세스일 뿐 다른 서버, 망 분리는 아님. 키링은 권한 600 파일이고 KMS나 HSM이 아님.",
           "- 사용자 신원(역할, 지점)은 앱이 보냄. 실제로는 금고가 SSO 토큰(JWT)을 직접 검증해야 함.",
           "- HTTP 평문(로컬만). 실제로는 TLS나 mTLS. 감사 로그도 같은 디스크 파일."]
    (out / "vault_server_nov_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{passed}/{len(checks)} passed")


if __name__ == "__main__":
    main()
