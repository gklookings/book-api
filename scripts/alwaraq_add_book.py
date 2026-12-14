"""
Add a NEW book to the library, so Ask Alwaraq (chat) and Alwaraq Voice can use it.

scripts/alwaraq_refill_books.py only re-fills books already in the collection;
this one adds one that is not there yet. The text comes from the Alwaraq page API
(`--source api`, one request per page) or from the book's PDFs (`--source pdf`),
which for some books are a clean transcription of the same text the API serves
as OCR.

PDF text is aligned to the Alwaraq pages: every PDF word is matched (unique
4-word shingles) against the API pages, and a "Page Number : N" marker is put
wherever the Alwaraq page changes. Chat cites pages from those markers, so a
PDF-based book still cites the page a reader finds in the Alwaraq reader.

Either way the text is chunked and embedded exactly as every other book
("Page Number : N <text>", 512-token windows with 50 overlap, the multilingual
mpnet model), and then everything the library keeps per book is filled in:
    alwaraq_books          name, author, subject (book list) and language (detected)
    alwaraq_book_facts     publisher, date, page count, description, Arabic author
    alwaraq_chunk_text     keyword search index
    alwaraq_book_profiles  routing profile (which books a question goes to)
    card_embedding         recommendation card

Safety: a book that already has chunks is refused unless --replace is given;
the chunks are written in ONE transaction. No OpenAI call is made.

Usage (from the repo root, DB credentials in the environment / .env):
    PYTHONPATH=. venv/bin/python -m scripts.alwaraq_add_book 91970 --source pdf --pdf ../91970-1.pdf ../91970-2.pdf
    PYTHONPATH=. venv/bin/python -m scripts.alwaraq_add_book 12345 --source api
    add --dry-run to fetch, align and chunk without writing (writes the text to --dump if given).
"""

import argparse
import bisect
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv(".env")

from psycopg2 import extras  # noqa: E402

from app.langchain.alwaraq_lib import (  # noqa: E402
    book_facts, book_names, db, recommend, retrieval, search_index, summary_cache,
)
from scripts.alwaraq_refill_books import _get, API, embed, fetch_book, log, split  # noqa: E402

INSERT_BATCH = 500
SHINGLE = 4  # words per shingle when aligning PDF text to API pages
WINDOW = 30  # words per alignment window
MIN_OWN_RUN = 3  # out-of-order windows kept with their own page (e.g. end notes) when this many agree in a row


# ── Upstream metadata ────────────────────────────────────────────────────────


def entity(book_id: str, language: int) -> dict:
    raw = _get(f"{API}/json_booklist.php?bookId={book_id}&language={language}")
    try:
        found = (json.loads(raw).get("entities") or [{}])[0] if raw else {}
    except ValueError:
        found = {}
    if str(found.get("bookId")) != str(book_id):
        raise SystemExit(f"book {book_id}: not in the Alwaraq book list (language={language})")
    return found


# ── Text from the API pages ──────────────────────────────────────────────────


def api_text(book_id: str, total_pages: int) -> str:
    with ThreadPoolExecutor(10) as pool:
        text, pages, failed = fetch_book(book_id, total_pages, pool)
    log(f"API: {pages}/{total_pages} pages with text, {failed} failed, {len(text)} chars")
    if failed:
        raise SystemExit(f"{failed} pages could not be fetched; nothing written")
    return text


def api_pages(text: str) -> dict[int, str]:
    parts = re.split(r"Page Number : (\d+) ", text)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


# ── Text from PDFs, with Alwaraq page markers ────────────────────────────────


def _norm(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def pdf_words(paths: list[str]) -> list[str]:
    import pypdf

    words = []
    for path in paths:
        reader = pypdf.PdfReader(path)
        before = len(words)
        for page in reader.pages:
            words += (page.extract_text() or "").split()
        log(f"PDF {path}: {len(reader.pages)} pages, {len(words) - before} words")
    return words


def _longest_non_decreasing(points: list[tuple[int, int]]) -> set[int]:
    """Window indexes of the longest run of (window, page) points whose pages never go down."""
    tails, tails_at, prev = [], [], [None] * len(points)
    for n, (_, page) in enumerate(points):
        pos = bisect.bisect_right(tails, page)
        if pos == len(tails):
            tails.append(page)
            tails_at.append(n)
        else:
            tails[pos], tails_at[pos] = page, n
        prev[n] = tails_at[pos - 1] if pos else None
    keep, n = set(), (tails_at[-1] if tails_at else None)
    while n is not None:
        keep.add(points[n][0])
        n = prev[n]
    return keep


def align(words: list[str], pages: dict[int, str]) -> tuple[list[int], dict]:
    """The Alwaraq page of every PDF word."""
    owner = defaultdict(set)
    for page, text in pages.items():
        w = [x for x in map(_norm, text.split()) if x]
        for i in range(len(w) - SHINGLE + 1):
            owner[tuple(w[i : i + SHINGLE])].add(page)
    normed = [_norm(w) for w in words]
    real = [i for i, w in enumerate(normed) if w]
    seq = [normed[i] for i in real]
    hit: list[int | None] = [None] * len(words)  # page of the unique shingle starting at this word
    for j in range(len(seq) - SHINGLE + 1):
        found = owner.get(tuple(seq[j : j + SHINGLE]))
        if found and len(found) == 1:
            hit[real[j]] = next(iter(found))

    votes = []
    for start in range(0, len(words), WINDOW):
        c = Counter(h for h in hit[start : start + WINDOW] if h is not None)
        votes.append(c.most_common(1)[0][0] if c else None)
    voted = [(k, p) for k, p in enumerate(votes) if p is not None]
    in_order = _longest_non_decreasing(voted)

    # Out-of-order windows: a run of several that agree (end notes the API prints
    # inline) keeps its own page; a lone one is a repeated phrase and is ignored.
    own = set()
    k = 0
    while k < len(votes):
        if votes[k] is None or k in in_order:
            k += 1
            continue
        run = [k]
        while run[-1] + 1 < len(votes) and votes[run[-1] + 1] is not None and run[-1] + 1 not in in_order \
                and abs(votes[run[-1] + 1] - votes[run[-1]]) <= 2:
            run.append(run[-1] + 1)
        if len(run) >= MIN_OWN_RUN:
            own.update(run)
        k = run[-1] + 1

    window_page: list[int | None] = [votes[k] if (k in in_order or k in own) else None for k in range(len(votes))]
    first = next((p for p in window_page if p is not None), 1)
    current = first
    for k, p in enumerate(window_page):  # windows with no usable vote keep the page before them
        current = p if p is not None else current
        window_page[k] = current

    word_page = [first] * len(words)
    for k, page in enumerate(window_page):
        start, end = k * WINDOW, min((k + 1) * WINDOW, len(words))
        prev_page = window_page[k - 1] if k else page
        cut = start
        if page != prev_page:  # the page starts at its first matching word inside this window
            cut = next((i for i in range(start, end) if hit[i] == page), start)
            for i in range(start, cut):
                word_page[i] = prev_page
        for i in range(cut, end):
            word_page[i] = page

    seen = set(word_page)
    stats = {
        "windows": len(votes),
        "windows_voted": len(voted),
        "windows_in_order": len(in_order),
        "windows_own_page": len(own),
        "api_pages": len(pages),
        "api_pages_marked": len(seen & set(pages)),
        "api_pages_unmarked": sorted(set(pages) - seen)[:50],
    }
    return word_page, stats


def pdf_text(words: list[str], word_page: list[int]) -> str:
    out, last = [], None
    for word, page in zip(words, word_page):
        if page != last:
            out.append(f"Page Number : {page}")
            last = page
        out.append(word)
    return " ".join(out)


# ── Writing ──────────────────────────────────────────────────────────────────


def write_chunks(book_id: str, chunks: list[str], vectors: list[str], replace: bool) -> int:
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = 600000")
            cur.execute("SELECT COUNT(*) FROM books WHERE bookid = %s", (book_id,))
            existing = cur.fetchone()[0]
            if existing and not replace:
                raise SystemExit(f"book {book_id} already has {existing} chunks; use --replace to overwrite")
            cur.execute("DELETE FROM books WHERE bookid = %s", (book_id,))
            extras.execute_values(
                cur,
                "INSERT INTO books (bookid, text_content, embedding_vector) VALUES %s",
                [(book_id, c, v) for c, v in zip(chunks, vectors)],
                template="(%s, %s, %s::vector)",
                page_size=INSERT_BATCH,
            )
    return existing


def write_metadata(book_id: str, en: dict, ar: dict) -> None:
    book_names.save_entries([{
        "book_id": book_id,
        "name": str(en.get("name") or "").strip(),
        "author": str(en.get("author") or "").strip() or None,
        "genre": str(en.get("subjectName") or "").strip() or None,
    }])
    book_facts.ensure_table()
    row = book_facts._row(en)
    row["author_ar"] = book_facts._clean(ar.get("author"))
    row["subject_ar"] = book_facts._clean(ar.get("subjectName"))
    cols = list(row)
    db.execute(
        f"INSERT INTO alwaraq_book_facts ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
        f"ON CONFLICT (legacy_bookid) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "legacy_bookid")
        + ", card_embedding = NULL, card_text = NULL, fetched_at = NOW()",
        [row[c] for c in cols],
    )


def finish(book_id: str) -> None:
    log(f"keyword index sync: {search_index.sync(log=lambda m: None)}")
    log(f"language: {retrieval.detect_book_languages([book_id])}")
    retrieval.invalidate_catalogue()
    built = retrieval.build_profiles([book_id])
    log(f"routing profile built: {built['built']}/{built['total']}")
    log(f"recommendation card: {recommend.build_cards()}")
    log(f"stored summaries dropped: {summary_cache.drop_books([book_id])}")
    book_facts.invalidate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("book_id")
    ap.add_argument("--source", choices=["api", "pdf"], required=True)
    ap.add_argument("--pdf", nargs="*", default=[], help="the book's PDFs, in reading order")
    ap.add_argument("--replace", action="store_true", help="overwrite a book that already has chunks")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dump", help="write the final page-marked text here")
    args = ap.parse_args()
    book_id = args.book_id.strip()
    if not retrieval.is_library_book(book_id):
        raise SystemExit(f"{book_id!r} is not a library book id")
    if args.source == "pdf" and not args.pdf:
        raise SystemExit("--source pdf needs --pdf files")

    started = time.time()
    en, ar = entity(book_id, 2), entity(book_id, 1)
    total = int(en.get("totalpages") or 0)
    log(f"book {book_id}: {en.get('name')!r} by {en.get('author')!r}, {total} pages, {en.get('languageName')}")
    text = api_text(book_id, total)
    if args.source == "pdf":
        words = pdf_words(args.pdf)
        word_page, stats = align(words, api_pages(text))
        log(f"alignment: {stats}")
        if stats["api_pages_marked"] < 0.9 * stats["api_pages"]:
            raise SystemExit("the PDFs do not line up with the API pages; nothing written")
        text = pdf_text(words, word_page)
    if args.dump:
        open(args.dump, "w", encoding="utf-8").write(text)

    chunks = split(text)
    log(f"{len(text)} chars -> {len(chunks)} chunks")
    if args.dry_run:
        log("dry run: nothing written")
        return
    vectors = embed(chunks)
    replaced = write_chunks(book_id, chunks, vectors, args.replace)
    log(f"books: {len(chunks)} chunks written ({replaced} replaced)")
    write_metadata(book_id, en, ar)
    log("alwaraq_books / alwaraq_book_facts written")
    retrieval.invalidate_catalogue()
    finish(book_id)
    log(f"book {book_id} done in {int(time.time() - started)}s")


if __name__ == "__main__":
    sys.exit(main())
