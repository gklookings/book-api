"""
Refill books whose text is missing or partial in the `books` table, from the
Alwaraq page API (one request per page, `pageStriped` = the page's plain text).

Found 2026-12-04: 401 catalogue books held 1-3 chunks (a title page, or the
literal text "undefined"), and 62 more held under 10% of their pages. Ask
Alwaraq could not answer anything from them.

Only books already in the collection are touched. The text is chunked and
embedded exactly as app/langchain/chroma_store.store_document does it
("Page Number : N <text>" pages, 512-token windows with 50 overlap, the
multilingual mpnet model), so refilled books look like every other book.

Safety:
  - Per book, the old chunks are deleted and the new ones inserted in ONE
    transaction: readers see the old text or the new, never an empty book.
  - A book is skipped (left as it is) when more than 1% of its pages could not
    be fetched, or when the new text is not clearly larger than what is stored.
  - Progress is saved to a state file after every book; a re-run continues.
  - Afterwards: keyword index sync, language detection and routing profiles
    for the refilled books.

Usage (from the repo root, DB credentials in the environment / .env):
    venv/bin/python -m scripts.alwaraq_refill_books --books-file ids.txt
    venv/bin/python -m scripts.alwaraq_refill_books --books 90648 89
    venv/bin/python -m scripts.alwaraq_refill_books --thin          # every catalogue book with <= 3 chunks
    add --dry-run to fetch and chunk without writing.
"""

import argparse
import html
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv(".env")

from psycopg2 import extras  # noqa: E402

from app.langchain.alwaraq_lib import db, retrieval, search_index, summary_cache  # noqa: E402

API = "https://alwaraqapi.electronicvillage.org"
MAX_TOKENS, OVERLAP = 512, 50  # as chroma_store.split_text_into_chunks
MIN_GROWTH = 1.5  # a stored book is replaced only by text this many times bigger
MAX_FAILED_PAGES = 0.01
INSERT_BATCH = 500

_log_lock = threading.Lock()


def log(msg: str) -> None:
    with _log_lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def _get(url: str, attempts: int = 4) -> str | None:
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace")
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def book_info(book_id: str) -> dict:
    raw = _get(f"{API}/json_booklist.php?bookId={book_id}")
    try:
        return (json.loads(raw).get("entities") or [{}])[0] if raw else {}
    except ValueError:
        return {}


_SPACES = re.compile(r"\s+")


def fetch_page(book_id: str, page: int) -> tuple[int, str | None]:
    """(page, text); text "" for an empty or missing page, None when it could not be fetched."""
    raw = _get(f"{API}/json_bookpage.php?bookId={book_id}&page={page}&language=2")
    if raw is None:
        return page, None
    if "No records Fetched" in raw:  # past the end; that reply is not valid JSON
        return page, ""
    try:
        text = json.loads(raw, strict=False).get("pageStriped") or ""  # some pages hold raw control characters
    except ValueError:
        return page, None
    return page, _SPACES.sub(" ", html.unescape(text)).strip()


def count_pages(book_id: str) -> int:
    """Last page number, for books missing from the book list: probe upwards, then bisect."""
    has = lambda p: bool(fetch_page(book_id, p)[1])  # noqa: E731
    if not has(1):
        return 0
    low, high = 1, 2
    while has(high):
        low, high = high, high * 2
        if high > 100000:
            return 0
    while high - low > 1:  # page `low` has text, page `high` does not
        mid = (low + high) // 2
        low, high = (mid, high) if has(mid) else (low, mid)
    return low


def fetch_book(book_id: str, total_pages: int, pool: ThreadPoolExecutor) -> tuple[str, int, int]:
    """(text, pages with text, failed pages)."""
    results = dict(pool.map(lambda p: fetch_page(book_id, p), range(1, total_pages + 1)))
    failed = [p for p, t in results.items() if t is None]
    if failed:  # one slow retry for pages that failed under load
        results.update(dict(fetch_page(book_id, p) for p in failed))
        failed = [p for p, t in results.items() if t is None]
    pages = [(p, t) for p, t in sorted(results.items()) if t]
    return " ".join(f"Page Number : {p} {t}" for p, t in pages), len(pages), len(failed)


_tokenizer = None


def split(text: str) -> list[str]:
    """chroma_store.split_text_into_chunks, without its per-chunk printing."""
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
        _tokenizer = AutoTokenizer.from_pretrained(retrieval.EMBEDDING_MODEL)
    tokens = _tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(tokens), MAX_TOKENS - OVERLAP):
        chunks.append(_tokenizer.decode(tokens[i : i + MAX_TOKENS], skip_special_tokens=True))
        if i + MAX_TOKENS >= len(tokens):
            break
    return [c for c in chunks if c.strip()]


def embed(chunks: list[str]) -> list[str]:
    vectors = retrieval._get_model().encode(chunks, batch_size=64)
    return [db.to_vector_literal([float(x) for x in v]) for v in vectors]


def replace_chunks(book_id: str, old_ids: list[int], chunks: list[str], vectors: list[str]) -> None:
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = 600000")
            cur.execute("DELETE FROM books WHERE id = ANY(%s)", (old_ids,))
            extras.execute_values(
                cur,
                "INSERT INTO books (bookid, text_content, embedding_vector) VALUES %s",
                [(book_id, c, v) for c, v in zip(chunks, vectors)],
                template="(%s, %s, %s::vector)",
                page_size=INSERT_BATCH,
            )
    # get_conn commits here; any error above rolled the whole book back


def refill(book_id: str, pool: ThreadPoolExecutor, dry_run: bool) -> dict:
    started = time.time()
    old = db.fetch_all("SELECT id, LENGTH(text_content) AS n FROM books WHERE bookid = %s", (book_id,))
    old_ids, old_chars = [r["id"] for r in old], sum(r["n"] or 0 for r in old)
    info = book_info(book_id)
    total = int(info.get("totalpages") or 0) or count_pages(book_id)
    if not total:
        return {"status": "skipped", "reason": "no page count from the book list"}
    text, pages, failed = fetch_book(book_id, total, pool)
    if failed > max(2, total * MAX_FAILED_PAGES):
        return {"status": "skipped", "reason": f"{failed}/{total} pages could not be fetched"}
    if len(text) < max(old_chars * MIN_GROWTH, 500):
        return {"status": "skipped", "reason": f"fetched text ({len(text)} chars) not clearly larger than stored ({old_chars})"}
    chunks = split(text)
    if len(chunks) <= len(old_ids):
        return {"status": "skipped", "reason": f"{len(chunks)} new chunks vs {len(old_ids)} stored"}
    vectors = embed(chunks)
    if not dry_run:
        replace_chunks(book_id, old_ids, chunks, vectors)
    return {
        "status": "dry_run" if dry_run else "refilled",
        "pages": total, "pages_with_text": pages, "failed_pages": failed,
        "old_chunks": len(old_ids), "new_chunks": len(chunks), "chars": len(text),
        "seconds": int(time.time() - started),
    }


def thin_books() -> list[str]:
    counts = {
        r["bookid"]: r["n"]
        for r in db.fetch_all("SELECT bookid, COUNT(*) AS n FROM books GROUP BY bookid", settings={"statement_timeout": 120000})
    }
    return [c["legacy_bookid"] for c in retrieval.get_catalogue() if c.get("legacy_bookid") and counts.get(c["legacy_bookid"], 0) <= 3]


def finish(book_ids: list[str]) -> None:
    """Keyword index, languages and routing profiles for the refilled books."""
    if not book_ids:
        return
    log(f"keyword index sync: {search_index.sync(log=lambda m: None)}")
    log(f"languages: {retrieval.detect_book_languages(book_ids)}")
    retrieval.invalidate_catalogue()
    built = retrieval.build_profiles(book_ids)
    log(f"routing profiles built: {built['built']}/{built['total']}")
    log(f"stored summaries dropped: {summary_cache.drop_books(book_ids)}")  # made from the old text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", nargs="*", default=[])
    ap.add_argument("--books-file")
    ap.add_argument("--thin", action="store_true", help="every catalogue book with <= 3 chunks")
    ap.add_argument("--workers", type=int, default=10, help="parallel page requests")
    ap.add_argument("--state", default="alwaraq_refill_state.json")
    ap.add_argument("--finish-every", type=int, default=25, help="sync index/profiles after this many refills")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    catalogue = {c["legacy_bookid"] for c in retrieval.get_catalogue() if c.get("legacy_bookid")}
    books = list(args.books)
    if args.books_file:
        books += [b.strip() for b in open(args.books_file) if b.strip()]
    if args.thin:
        books += thin_books()
    books = [b for b in dict.fromkeys(books) if b in catalogue]  # never adds a new book

    state = json.load(open(args.state)) if os.path.exists(args.state) else {}
    todo = [b for b in books if state.get(b, {}).get("status") not in ("refilled", "skipped")]
    log(f"{len(books)} books requested, {len(todo)} to do (state file {args.state})")

    pending_finish: list[str] = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, book_id in enumerate(todo, 1):
            try:
                result = refill(book_id, pool, args.dry_run)
            except Exception as e:
                result = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            state[book_id] = result
            json.dump(state, open(args.state, "w"), indent=1)
            log(f"[{i}/{len(todo)}] book {book_id}: {result}")
            if result["status"] == "refilled":
                pending_finish.append(book_id)
            if len(pending_finish) >= args.finish_every:
                finish(pending_finish)
                pending_finish = []
    finish(pending_finish)

    summary: dict[str, int] = {}
    for b in books:
        s = state.get(b, {}).get("status", "not run")
        summary[s] = summary.get(s, 0) + 1
    log(f"done: {summary}")


if __name__ == "__main__":
    sys.exit(main())
