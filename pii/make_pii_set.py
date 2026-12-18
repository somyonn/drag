"""⑥ PII 마스킹 비교용 가상 데이터 만들기. 모든 값은 무작위로 만든 가짜이고, 실제 사람과 관계없다.

한국어 상담 메모(은행 상황) + 영어 문장(drag 문서가 영어라서) + 개인정보처럼 생겼지만 아닌 문장(헷갈리는 예).
각 줄: {"id", "lang", "text", "spans": [[start, end, type], ...]}
type: PERSON, PHONE, RRN, EMAIL, ACCOUNT, CARD, ADDRESS
"""
from __future__ import annotations

import argparse
import json
import random

SUR = list("김이박최정강조윤장임한오서신권황안송류홍")
GIV = list("민서준지현우예은도하윤수연성재영진혜경태호유나주원승")
GU = [("서울특별시", ["강남구", "마포구", "송파구", "종로구"], ["테헤란로", "월드컵북로", "올림픽로", "종로"]),
      ("부산광역시", ["해운대구", "부산진구"], ["해운대로", "중앙대로"]),
      ("경기도 성남시", ["분당구"], ["판교역로", "황새울로"])]
EN_FIRST = ["James", "Olivia", "Daniel", "Grace", "Ethan", "Chloe", "Ryan", "Hannah", "Lucas", "Emily"]
EN_LAST = ["Carter", "Bennett", "Hughes", "Foster", "Morgan", "Reed", "Parker", "Brooks", "Hayes", "Ward"]
EN_STREET = ["Maple Ave", "Oak Street", "Pine Road", "Cedar Lane", "Elm Drive"]
EN_CITY = ["Springfield", "Riverton", "Lakeview", "Fairmont"]
DOMAINS = ["example.com", "example.net", "corp.example.org"]


def gen(r: random.Random):
    v = {}
    v["name"] = r.choice(SUR) + r.choice(GIV) + r.choice(GIV)
    v["phone"] = r.choice(["010-{}-{}", "010{}{}", "010 {} {}"]).format(r.randint(1000, 9999), r.randint(1000, 9999))
    v["tel"] = "02-{}-{}".format(r.randint(200, 999), r.randint(1000, 9999))
    yy, mm, dd = r.randint(60, 99), r.randint(1, 12), r.randint(1, 28)
    v["rrn"] = f"{yy:02d}{mm:02d}{dd:02d}-{r.choice('12')}{r.randint(0, 999999):06d}"
    v["email"] = r.choice(["kim", "lee", "park", "user", "cs", "help"]) + str(r.randint(10, 999)) + "@" + r.choice(DOMAINS)
    v["account"] = r.choice(["{}-{}-{}", "{}-{}-{}-{}"]).format(r.randint(100, 999), r.randint(10, 9999), r.randint(100000, 999999), r.randint(10, 99))
    body = "4" + "".join(str(r.randint(0, 9)) for _ in range(14))
    c = body + str(next(x for x in range(10) if _luhn_valid(body + str(x))))
    sep = r.choice(["-", " "])
    v["card"] = sep.join(c[i:i + 4] for i in range(0, 16, 4))
    si, gus, roads = r.choice(GU)
    v["addr"] = f"{si} {r.choice(gus)} {r.choice(roads)} {r.randint(1, 300)}"
    v["ename"] = f"{r.choice(EN_FIRST)} {r.choice(EN_LAST)}"
    v["ephone"] = r.choice(["(555) {}-{}", "555-{}-{}"]).format(r.randint(100, 999), r.randint(1000, 9999))
    v["eaddr"] = f"{r.randint(10, 999)} {r.choice(EN_STREET)}, {r.choice(EN_CITY)}"
    return v


def _luhn_valid(s: str) -> bool:
    t = 0
    for i, ch in enumerate(reversed(s)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        t += d
    return t % 10 == 0


KO = [
    "{name:PERSON} 고객님이 {phone:PHONE}로 연락 주셨습니다. 계좌 {account:ACCOUNT} 이체 한도 문의입니다.",
    "상담 메모: {name:PERSON}님 주민번호 {rrn:RRN}, 주소 {addr:ADDRESS}로 카드 재발급 요청.",
    "고객 이메일 {email:EMAIL}로 대출 안내 메일을 보냈습니다.",
    "{name:PERSON} 님 카드번호 {card:CARD} 분실 신고 접수했습니다.",
    "{addr:ADDRESS} 거주 {name:PERSON}님, 연락처 {phone:PHONE}.",
    "담당자 {name:PERSON} 대리가 처리함. 문의는 {email:EMAIL} 또는 {tel:PHONE}.",
    "{name:PERSON}의 급여 계좌는 {account:ACCOUNT}이고 자동이체가 3건 있습니다.",
    "본인 확인: {rrn:RRN} 일치, 휴대폰 {phone:PHONE} 인증 완료.",
    "{name:PERSON} 고객 요청으로 우편물 주소를 {addr:ADDRESS}로 바꿨습니다.",
    "어제 {name:PERSON}씨가 지점에 와서 통장을 새로 만들었습니다.",
]
EN = [
    "Customer {ename:PERSON} called from {ephone:PHONE} about account {account:ACCOUNT}.",
    "Please send the invoice to {email:EMAIL} by Friday.",
    "{ename:PERSON} reported card {card:CARD} as lost.",
    "Ship the replacement device to {eaddr:ADDRESS}.",
    "Contact {ename:PERSON} ({email:EMAIL}) if the backup job fails.",
]
NEG_KO = [
    "주문번호 2025-1130-4471 처리 완료.", "상품코드 KB-2291-03 판매 중지.", "2026-11-30 14:00 상담 예약이 있습니다.",
    "금리 3.25% 적용, 한도 5,000만 원입니다.", "강남역 지점은 9시에 엽니다.", "버전 3.11.2 배포 후 점검했습니다.",
    "김치냉장고 할부 상품 문의가 늘었습니다.", "서울 지역 영업점 12곳의 실적을 비교했습니다.", "정기예금 12개월, 우대금리 0.3%p.",
    "콜센터 대표번호는 1588-0000입니다.",
]
NEG_EN = [
    "Set the port to 8080 and restart Docker 24.0.7.", "Run aws s3 cp s3://bucket/key ./ --region us-east-1.",
    "Amazon S3 stores objects in buckets.", "Google Drive API v3 returns 404 when the file is missing.",
    "The instance i-0abcd1234ef567890 is running since 2026-11-30T01:00:00Z.", "Use SHA-256 and rotate keys every 90 days.",
    "Docker Compose reads docker-compose.yml from the current folder.", "Jordan is a region name in the sample dataset.",
]


def fill(tpl: str, v: dict):
    out, spans, i = "", [], 0
    while i < len(tpl):
        if tpl[i] == "{":
            j = tpl.index("}", i)
            key, typ = tpl[i + 1:j].split(":")
            s = len(out)
            out += v[key]
            spans.append([s, len(out), typ])
            i = j + 1
        else:
            out += tpl[i]
            i += 1
    return out, spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ko", type=int, default=200)
    ap.add_argument("--n-en", type=int, default=80)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="pii_set.jsonl")
    a = ap.parse_args()
    r = random.Random(a.seed)
    rows = []
    for k in range(a.n_ko):
        t, s = fill(KO[k % len(KO)], gen(r))
        rows.append({"id": f"ko{k}", "lang": "ko", "text": t, "spans": s})
    for k in range(a.n_en):
        t, s = fill(EN[k % len(EN)], gen(r))
        rows.append({"id": f"en{k}", "lang": "en", "text": t, "spans": s})
    for k, t in enumerate(NEG_KO * 3):
        rows.append({"id": f"nko{k}", "lang": "ko", "text": t, "spans": []})
    for k, t in enumerate(NEG_EN * 3):
        rows.append({"id": f"nen{k}", "lang": "en", "text": t, "spans": []})
    with open(a.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows, {sum(len(x['spans']) for x in rows)} PII spans -> {a.out}")


if __name__ == "__main__":
    main()
