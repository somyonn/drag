#!/usr/bin/env python3
"""Offline unit checks for rag/governance (no API). Each line prints PASS or FAIL."""
import sys, tempfile, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.governance.audit import AuditLog
from rag.governance.guard import check_answer
from rag.governance.policy import AccessPolicy, DocMeta, EntityMeta, User

pol = AccessPolicy()
pol.docs["g.txt"] = DocMeta("g.txt", "confidential", "gangnam")
pol.docs["pub.txt"] = DocMeta("pub.txt", "public", None)
pol.entities[1] = EntityMeta(1, "C-G01", "gangnam")
pol.entities[2] = EntityMeta(2, "C-B01", "busan")
gn, bs = User("a", "agent", "gangnam"), User("b", "agent", "busan")
an, of = User("c", "analyst"), User("d", "privacy_officer")

checks = [
    ("agent reads own-branch doc", pol.can_read_doc(gn, "g.txt")[0] is True),
    ("agent blocked from other-branch doc", pol.can_read_doc(bs, "g.txt")[0] is False),
    ("everyone reads public doc", pol.can_read_doc(bs, "pub.txt")[0] is True),
    ("doc without metadata denied", pol.can_read_doc(of, "unknown.txt")[0] is False),
    ("agent restores own-branch customer", pol.can_restore(gn, 1)[0] is True),
    ("agent cannot restore other-branch customer", pol.can_restore(gn, 2)[0] is False),
    ("analyst never restores", pol.can_restore(an, 1)[0] is False),
    ("officer without purpose denied", pol.can_restore(of, 1)[0] is False),
    ("officer with purpose allowed", pol.can_restore(of, 1, "dispute #118 refund check")[0] is True),
    ("unknown token owner denied", pol.can_restore(gn, 99)[0] is False),
]
g = check_answer("Her card is 4111-2222-3333-4444.", allowed_values=set(), context_values=set())
checks.append(("guard masks a value the user may not see", "4111" not in g.text and g.blocked_values))
checks.append(("guard flags a value not in the context", bool(g.ungrounded_values)))
g2 = check_answer("Email is a@example.com", allowed_values={"a@example.com"}, context_values={"a@example.com"})
checks.append(("guard passes an allowed, grounded value", g2.passed))

with tempfile.TemporaryDirectory() as tmp:
    log = AuditLog(Path(tmp) / "a.jsonl")
    for i in range(5):
        log.write("restore_denied", user="x", token=f"[CUST0{i}_CARD]")
    checks.append(("audit chain verifies", log.verify()[0]))
    lines = (Path(tmp) / "a.jsonl").read_text().splitlines()
    rec = json.loads(lines[2]); rec["user"] = "y"; lines[2] = json.dumps(rec, sort_keys=True)
    (Path(tmp) / "a.jsonl").write_text("\n".join(lines) + "\n")
    ok, at = AuditLog(Path(tmp) / "a.jsonl").verify()
    checks.append(("edited past line is detected", ok is False and at == 3))

# pseudonym table kept apart: encrypted vault + restore only through policy and audit
from rag.governance.vault_store import TokenVault, _Cipher
with tempfile.TemporaryDirectory() as tmp:
    key = bytes(range(32))
    vlog = AuditLog(Path(tmp) / "v.jsonl")
    v = TokenVault(Path(tmp) / "vault.json", key, pol, vlog)
    v.put("[CUST01_EMAIL]", "kim.test@example.com")
    v.put("[CUST02_PHONE]", "010-0000-1234")
    on_disk = (Path(tmp) / "vault.json").read_text()
    checks.append(("vault file holds no real value", "kim.test" not in on_disk and "0000-1234" not in on_disk))
    checks.append(("officer with purpose restores the right value",
                   v.restore(of, "[CUST01_EMAIL]", "dispute #118 refund check") == "kim.test@example.com"))
    checks.append(("analyst restore returns nothing", v.restore(an, "[CUST01_EMAIL]") is None))
    checks.append(("agent cannot restore other-branch token", v.restore(gn, "[CUST02_PHONE]") is None))
    events = [json.loads(x)["event"] for x in (Path(tmp) / "v.jsonl").read_text().splitlines()]
    checks.append(("every restore attempt is logged", events == ["restore_allowed", "restore_denied", "restore_denied"]))
    try:
        TokenVault(Path(tmp) / "vault.json", b"\x00" * 32, pol, vlog).restore(of, "[CUST01_EMAIL]", "dispute #118 refund check")
        checks.append(("wrong vault key cannot decrypt", False))
    except Exception:
        checks.append(("wrong vault key cannot decrypt", True))
c = _Cipher(bytes(range(32)), stdlib_only=True)
blob = c.encrypt("kim.test@example.com")
checks.append(("stdlib cipher round-trips", c.decrypt(blob) == "kim.test@example.com"))
raw = bytearray(__import__("base64").urlsafe_b64decode(blob)); raw[20] ^= 1
try:
    c.decrypt(__import__("base64").urlsafe_b64encode(bytes(raw)).decode()); checks.append(("stdlib cipher detects tampering", False))
except ValueError:
    checks.append(("stdlib cipher detects tampering", True))

fails = 0
for name, ok in checks:
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok
print(f"{len(checks) - fails}/{len(checks)} passed")
sys.exit(1 if fails else 0)
