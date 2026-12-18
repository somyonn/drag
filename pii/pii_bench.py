"""⑥ PII 탐지 비교: 규칙 기반 vs Microsoft Presidio(그대로 / 한국어 설정) vs 둘을 합친 것.

마스킹은 '찾은 곳을 가린다'이므로 탐지 종류 이름이 달라도 위치만 맞으면 가린 것으로 본다.
  - 완전히 가림: 정답 개인정보 글자의 90% 이상이 탐지 구간에 덮임 (일부만 가리면 나머지 숫자가 새므로 따로 셈)
  - 정밀도: 탐지 구간 중 글자 절반 이상이 실제 개인정보인 비율
  - 헷갈리는 문장 오탐: 개인정보가 없는 문장에서 무언가를 가린 비율

실행
  python pii_bench.py --data pii_set.jsonl --out ../results/pii             # 클라우드: 규칙 기준선은 이 파일 안의 것
  cd ~/drag && python <경로>/pii_bench.py --data ... --drag                  # 맥북: drag의 실제 detect_spans도 같이 비교
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------- 규칙 기준선 (클라우드용, drag 것 아님)
RULES = [
    ("RRN", r"(?<!\d)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])-?[1-4]\d{6}(?!\d)"),
    ("CARD", r"(?<!\d)\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}(?!\d)"),
    ("PHONE", r"(?<!\d)01[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)"),
    ("PHONE", r"(?<!\d)0(2|[3-6]\d)-\d{3,4}-\d{4}(?!\d)"),
    ("PHONE", r"\(\d{3}\) \d{3}-\d{4}|(?<!\d)\d{3}-\d{3}-\d{4}(?!\d)"),
    ("EMAIL", r"[\w.+-]+@[\w-]+(\.[\w-]+)+"),
    ("ACCOUNT", r"(?<!\d)\d{3,4}-\d{2,4}-\d{4,6}(-\d{2})?(?!\d)"),
    ("ADDRESS", r"(서울특별시|부산광역시|대구광역시|인천광역시|광주광역시|대전광역시|울산광역시|세종특별자치시|경기도|강원도|충청[남북]도|전라[남북]도|경상[남북]도|제주특별자치도)( \S+[시군구])+ \S+(로|길) \d+(-\d+)?"),
    ("PERSON", r"(?<![가-힣])[가-힣]{2,4}(?=\s?(고객님|고객|님|씨))"),
]
_RULES = [(t, re.compile(p)) for t, p in RULES]


def rule_detect(text: str, lang: str):
    out = []
    for t, rx in _RULES:
        for m in rx.finditer(text):
            out.append((m.start(), m.end(), t))
    return out


# ---------------------------------------------------------------- Presidio
def _offline_tld():
    # Presidio 이메일 검사는 tldextract가 인터넷에서 도메인 목록을 받으려 함. 네트워크와 무관하게 같은 결과가 나오도록 내장 목록만 쓴다.
    import tldextract
    tldextract.extract = tldextract.TLDExtract(suffix_list_urls=())
    try:
        import presidio_analyzer.predefined_recognizers.generic.email_recognizer as em
        em.tldextract = tldextract
    except Exception:
        pass


ENTITIES = ["PERSON", "LOCATION", "PHONE_NUMBER", "KR_PHONE", "EMAIL_ADDRESS", "CREDIT_CARD", "KR_RRN", "BANK_ACCOUNT"]


def build_presidio(mode: str, size: str = "lg"):
    _offline_tld()
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    if mode == "default":
        prov = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}]})  # Presidio 기본값과 같은 모델
        eng = AnalyzerEngine(nlp_engine=prov.create_engine(), supported_languages=["en"])
        return lambda text, lang: [(r.start, r.end, r.entity_type) for r in eng.analyze(text=text, language="en")]

    # 한국어 설정: ko 문장은 한국어 spaCy 모델(이름 PS, 지명 LC)과 한국 번호 규칙, en 문장은 영어 기본
    conf = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": f"en_core_web_{size}"}, {"lang_code": "ko", "model_name": f"ko_core_news_{size}"}],
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {"PERSON": "PERSON", "PER": "PERSON", "PS": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION", "LC": "LOCATION"},
            "low_confidence_score_multiplier": 0.4,
            "low_score_entity_names": [],
        },
    }
    nlp = NlpEngineProvider(nlp_configuration=conf).create_engine()
    reg = RecognizerRegistry(supported_languages=["en", "ko"])
    reg.load_predefined_recognizers(languages=["en", "ko"], nlp_engine=nlp)
    from presidio_analyzer.predefined_recognizers import CreditCardRecognizer, EmailRecognizer, KrRrnRecognizer
    reg.add_recognizer(KrRrnRecognizer(supported_language="ko"))
    reg.add_recognizer(EmailRecognizer(supported_language="ko"))
    reg.add_recognizer(CreditCardRecognizer(supported_language="ko"))
    reg.add_recognizer(PatternRecognizer(supported_entity="KR_PHONE", supported_language="ko", patterns=[
        Pattern("mobile", r"(?<!\d)01[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)", 0.6), Pattern("landline", r"(?<!\d)0(2|[3-6]\d)-\d{3,4}-\d{4}(?!\d)", 0.5)]))
    acct = [Pattern("acct", r"(?<!\d)\d{3,4}-\d{2,4}-\d{4,6}(-\d{2})?(?!\d)", 0.4)]
    for lg in ("ko", "en"):
        reg.add_recognizer(PatternRecognizer(supported_entity="BANK_ACCOUNT", supported_language=lg, patterns=acct, context=["계좌", "account", "통장"]))
    eng = AnalyzerEngine(registry=reg, nlp_engine=nlp, supported_languages=["en", "ko"])
    return lambda text, lang: [(r.start, r.end, r.entity_type) for r in eng.analyze(text=text, language=lang, entities=ENTITIES, score_threshold=0.35)]


def load_drag():
    from rag.profiles.privacy.detect import detect_spans  # ~/drag 안에서 실행할 때만
    return lambda text, lang: [(s.start, s.end, str(s.pii_type).upper()) for s in detect_spans(text, "balanced")]


# ---------------------------------------------------------------- 채점
def covered(a, b, spans):
    if b <= a:
        return 0.0
    hit = sum(1 for i in range(a, b) if any(s <= i < e for s, e, _ in spans))
    return hit / (b - a)


def evaluate(name, fn, rows):
    per_type, fp_neg, n_neg, lat = {}, 0, 0, []
    tp_pred = n_pred = 0
    misses = []
    for r in rows:
        t0 = time.perf_counter()
        pred = fn(r["text"], r["lang"])
        lat.append((time.perf_counter() - t0) * 1000)
        gold = [tuple(s) for s in r["spans"]]
        for s, e, typ in gold:
            c = covered(s, e, pred)
            d = per_type.setdefault((r["lang"], typ), [0, 0, 0])
            d[0] += 1
            d[1] += c >= 0.9
            d[2] += 0 < c < 0.9
            if c < 0.9 and len(misses) < 400:
                misses.append({"id": r["id"], "type": typ, "value": r["text"][s:e], "covered": round(c, 2)})
        for s, e, _ in pred:
            n_pred += 1
            tp_pred += covered(s, e, gold) >= 0.5
        if not gold:
            n_neg += 1
            fp_neg += bool(pred)
            if pred:
                misses.append({"id": r["id"], "type": "FALSE_ALARM", "value": [r["text"][s:e] for s, e, _ in pred]})
    tot = sum(v[0] for v in per_type.values())
    full = sum(v[1] for v in per_type.values())
    return {"name": name, "recall_full": full / tot, "precision": tp_pred / n_pred if n_pred else 0.0,
            "neg_false_alarm": fp_neg / n_neg if n_neg else 0.0, "lat_p50": statistics.median(lat),
            "per_type": {f"{k[0]}/{k[1]}": v for k, v in sorted(per_type.items())}, "misses": misses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pii_set.jsonl")
    ap.add_argument("--out", default="../results/pii")
    ap.add_argument("--drag", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    methods = [("규칙 기준선(클라우드)", rule_detect)]
    if a.drag:
        methods.insert(0, ("drag detect_spans", load_drag()))
    methods.append(("Presidio 그대로(영어 기본)", build_presidio("default")))
    methods.append(("Presidio 한국어 설정(spaCy sm)", build_presidio("ko", "sm")))
    pk = build_presidio("ko", "lg")
    methods.append(("Presidio 한국어 설정(spaCy lg)", pk))
    base = methods[0][1]
    methods.append((f"{methods[0][0]} + Presidio 한국어(lg)", lambda t, l: base(t, l) + pk(t, l)))
    for _, fn in methods:  # 첫 호출 준비 시간 빼기
        fn("준비 문장", "ko"); fn("warm up", "en")
    res = [evaluate(n, f, rows) for n, f in methods]

    types = sorted({k for r in res for k in r["per_type"]})
    L = ["# ⑥ PII 탐지 비교", "", f"- 가상 데이터 {len(rows)}문장(한국어 상담 메모, 영어 문장, 개인정보 없는 헷갈리는 문장), 개인정보 {sum(len(r['spans']) for r in rows)}개. 값은 전부 무작위 가짜.",
         "- 완전히 가림 = 정답 글자 90% 이상 덮음. 정밀도 = 탐지 구간 중 실제 개인정보 비율. 오탐 = 개인정보 없는 문장에서 무언가 가린 비율.", "",
         "| 방법 | 완전히 가림 | 정밀도 | 헷갈리는 문장 오탐 | 문장당 지연(ms) |", "|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['name']} | {r['recall_full']:.3f} | {r['precision']:.3f} | {r['neg_false_alarm']:.3f} | {r['lat_p50']:.2f} |")
    L += ["", "## 종류별 완전히 가린 수 / 전체 (일부만 가림)", "", "| 종류 | " + " | ".join(r["name"] for r in res) + " |", "|---|" + "---|" * len(res)]
    for t in types:
        cells = []
        for r in res:
            v = r["per_type"].get(t, [0, 0, 0])
            cells.append(f"{v[1]}/{v[0]} ({v[2]})")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "misses.json").write_text(json.dumps({r["name"]: r["misses"] for r in res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
