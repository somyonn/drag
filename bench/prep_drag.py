"""drag 공식 문서 색인을 비교 실험 입력으로 바꾼다(drag 파일은 읽기만 함).

출력(--out 폴더)
  corpus.jsonl   조각 하나가 한 줄: {"id": chunk_id, "doc_id": ..., "text": ...}
  queries.jsonl  {"qid", "type", "query", "gold": [doc_id, ...]}
    type=original     data/queries/kb_eval_labeled.jsonl 10문항. 정답은 source_uri에 relevant_uri_substrings가 들어간 문서.
    type=lexical      무작위로 고른 조각을 보고 GPT가 만든 질문(문서 단어를 그대로 써도 됨)
    type=paraphrase   같은 조각에 대해 문서의 핵심 단어를 피하고 다른 말로 물은 질문
  생성 질문의 정답은 그 조각의 문서 하나로 둔다. 다른 문서도 답할 수 있으면 실제보다 점수가 낮게 나올 수 있다(보고서에 적음).

실행 예
  python bench/prep_drag.py --out bench_data/drag_official --n-gen 40
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import requests

PROMPT = """You write evaluation questions for a document search system.
Below is one passage from technical documentation. Write two questions in English that this passage answers.
1. "lexical": a natural user question that may reuse the passage's own key terms.
2. "paraphrase": the same information need, but AVOID the passage's distinctive terms (product names, feature names, exact phrases). Describe the need the way a user who does not know the official terms would.
Each question must be answerable from this passage alone and specific enough that a generic page would not answer it.
Return JSON only: {"lexical": "...", "paraphrase": "..."}

Passage (source: %s):
%s
"""


def gen_questions(text: str, uri: str, model: str) -> dict:
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={
            "model": model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT % (uri, text[:1500])}],
        },
        timeout=60,
    )
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/official/chunks.json")
    ap.add_argument("--labeled", default="data/queries/kb_eval_labeled.jsonl")
    ap.add_argument("--out", default="bench_data/drag_official")
    ap.add_argument("--n-gen", type=int, default=40, help="질문을 만들 조각 수(조각마다 lexical 1 + paraphrase 1)")
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    raw = json.load(open(args.index, encoding="utf-8"))
    chunks = raw["chunks"] if isinstance(raw, dict) and "chunks" in raw else raw
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"id": c["chunk_id"], "doc_id": c["doc_id"], "text": c["text"]}, ensure_ascii=False) + "\n")
    uri_of = {}
    for c in chunks:
        uri_of.setdefault(c["doc_id"], c.get("source_uri", ""))
    print(f"조각 {len(chunks)}개, 문서 {len(uri_of)}개")

    queries = []
    # 1) 기존 평가 질문
    if Path(args.labeled).exists():
        for i, line in enumerate(open(args.labeled, encoding="utf-8")):
            if not line.strip():
                continue
            q = json.loads(line)
            subs = q.get("relevant_uri_substrings") or q.get("expected_source_substrings") or []
            # drag scripts/run_kb_eval.py uri_matches_groups와 같은 규칙: 그룹(리스트)은 모두 포함(AND), 그룹끼리는 OR, 소문자 비교
            groups = [[t.lower() for t in (g if isinstance(g, list) else [g])] for g in subs]
            gold = sorted(d for d, u in uri_of.items() if any(all(t in u.lower() for t in g) for g in groups))
            if gold:
                queries.append({"qid": f"o{i:02d}", "type": "original", "query": q["query"], "gold": gold})
            else:
                print(f"기존 질문 {i}: 정답 문서를 못 찾아 뺌")
    # 2) 생성 질문
    rng = random.Random(args.seed)
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        if len(c["text"]) >= 300:
            by_doc.setdefault(c["doc_id"], []).append(c)
    docs = sorted(by_doc)
    rng.shuffle(docs)
    made = 0
    for d in docs:
        if made >= args.n_gen:
            break
        c = rng.choice(by_doc[d])
        try:
            qs = gen_questions(c["text"], c.get("source_uri", ""), args.model)
        except Exception as e:  # 한 건 실패는 건너뜀
            print(f"생성 실패 {d}: {e}")
            continue
        for kind in ("lexical", "paraphrase"):
            if qs.get(kind):
                queries.append({"qid": f"g{made:02d}{kind[0]}", "type": kind, "query": qs[kind], "gold": [d], "source_chunk": c["chunk_id"]})
        made += 1
    with open(out / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"질문 {len(queries)}개 -> {out}")


if __name__ == "__main__":
    main()
