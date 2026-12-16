"""
Retrieval-only check of Ask Alwaraq's book search (retrieval.retrieve): no LLM,
no OpenAI calls. The question itself is the only query and its content words
(normalize.question_keywords) the keywords, as when the rewrite step is
skipped; the live chat also searches the LLM's rewrites, so it can only do as
well as this or better.

For each question: the rank of the first passage containing the expected text
among the `--limit` passages retrieve() returns (the chat's rerank candidates),
with window search off (ALWARAQ_WINDOWS=off, today's search) and on.

Usage:
    venv/bin/python -m scripts.alwaraq_chat_search_eval scripts/alwaraq_voice_search_golden.jsonl
"""

import argparse
import json
import os

from app.langchain.alwaraq_lib import retrieval
from app.langchain.alwaraq_lib.normalize import normalize_for_match, question_keywords


def _rank(passages: list[dict], expect: str) -> int | None:
    want = normalize_for_match(expect)
    for i, p in enumerate(passages, 1):
        if want in normalize_for_match(p.get("text") or ""):
            return i
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("golden")
    parser.add_argument("--limit", type=int, default=30, help="passages kept (the chat rerank candidates, ALWARAQ_RERANK_CANDIDATES)")
    args = parser.parse_args()
    with open(args.golden, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    hits = {"off": 0, "on": 0}
    print(f"{'off':>4} {'on':>4}  question   (rank among the {args.limit} passages retrieve() returns)")
    for case in cases:
        ranks = {}
        for mode in ("off", "on"):
            os.environ["ALWARAQ_WINDOWS"] = mode
            found = retrieval.retrieve(
                [case["document_id"]], [case["query"]], question_keywords(case["query"]), limit=args.limit
            )
            ranks[mode] = _rank(found, case["expect"])
            hits[mode] += ranks[mode] is not None
        fmt = lambda r: str(r) if r else "-"
        print(f"{fmt(ranks['off']):>4} {fmt(ranks['on']):>4}  {case['query'][:70]}")
    print(f"\nfound among {args.limit}: windows off {hits['off']}/{len(cases)}, on {hits['on']}/{len(cases)}")


if __name__ == "__main__":
    main()
