"""
Retrieval-only check of Alwaraq Voice's book search: no LLM, no OpenAI calls.

For each question, the rank of the first passage that contains the expected
text (compared normalized: diacritics and letter forms ignored), under
  - chunks: the old search (chunk vectors in `books` only), and
  - voice:  the current book_search.search (windows + keywords, per config).
A rank within ALWARAQ_VOICE_TOP_K (default 4) means the LLM would see it.

Golden file: JSON Lines, {"document_id", "query", "expect"}.

Usage:
    venv/bin/python -m scripts.alwaraq_voice_search_eval scripts/alwaraq_voice_search_golden.jsonl
Settings such as ALWARAQ_VOICE_KEYWORD_WEIGHT can be set in the environment to compare.
"""

import argparse
import json
import time

from alwaraq_voice import book_search, config, db
from voice_core.arabic_terms import normalize

DEPTH = 50


def _rank(texts: list[str], expect: str) -> int | None:
    want = normalize(expect)
    for i, text in enumerate(texts, 1):
        if want in normalize(text):
            return i
    return None


def old_search(book_id: str, query: str) -> list[str]:
    vector = book_search._vector_literal(book_search.embed(query))
    rows = book_search.chunk_hits(book_id, vector, DEPTH)
    texts = {r["id"]: r["text_content"] for r in db.fetch_all(book_search._TEXT_SQL, ([r["id"] for r in rows],))}
    return [texts.get(r["id"]) or "" for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("golden")
    args = parser.parse_args()
    with open(args.golden, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    book_search.warm_up()
    k = config.TOP_K
    hits = {"chunks": 0, "voice": 0}
    timings = []
    print(f"{'chunks':>6} {'voice':>6}  question   (rank of the expected passage; top {k} reach the LLM)")
    for case in cases:
        old = _rank(old_search(case["document_id"], case["query"]), case["expect"])
        started = time.perf_counter()
        # Whole chunks (not clipped) up to DEPTH, so ranks beyond TOP_K are visible.
        passages = book_search.search(case["document_id"], case["query"], top_k=DEPTH, clip_text=False)
        timings.append(time.perf_counter() - started)
        new = _rank([p.text for p in passages], case["expect"])
        for name, rank in (("chunks", old), ("voice", new)):
            if rank and rank <= k:
                hits[name] += 1
        fmt = lambda r: str(r) if r else f">{DEPTH}"
        print(f"{fmt(old):>6} {fmt(new):>6}  {case['query'][:70]}")
    n = len(cases)
    timings.sort()
    print(f"\nin top {k}: chunks {hits['chunks']}/{n}, voice {hits['voice']}/{n}")
    print(f"voice search time: median {1000 * timings[n // 2]:.0f} ms, max {1000 * timings[-1]:.0f} ms")
    print(f"settings: window {config.WINDOW_WEIGHT}, chunk {config.CHUNK_VECTOR_WEIGHT}, "
          f"keyword {config.KEYWORD_WEIGHT}, candidates {config.SEARCH_CANDIDATES}")


if __name__ == "__main__":
    main()
