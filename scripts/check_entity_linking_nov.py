"""Offline check (no API): does entity numbering put each question's given value and
expected answer under the same customer number? Run after run_linking_eval_nov.py."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.profiles.privacy.entity import EntityPseudonymizer

docs_dir = Path("data/docs_linking_nov")
ent = EntityPseudonymizer(level="balanced")
for p in sorted(docs_dir.glob("*.txt")):
    ent.register_document(p.read_text(encoding="utf-8"))
ok = 0
qs = [json.loads(l) for l in open("data/queries/linking_nov.jsonl", encoding="utf-8")]
for q in qs:
    tq = ent.tokenize_text(q["query"])[0]
    given = re.findall(r"\[CUST(\d+)_", tq)
    exp = re.findall(r"\[CUST(\d+)_", ent.tokenize_text(q["expected"])[0])
    same = bool(given) and given[0] == (exp[0] if exp else None)
    ok += same
    print(q["id"], q["style"], "given", given, "expected", exp, "OK" if same else "MISMATCH")
print(f"{ok}/{len(qs)} questions linked to the same entity number")
