"""
Passages from ONE book for a spoken question.

Reads the existing `books` table (bookid, text_content, embedding_vector), always
filtered by a single bookid. The distance is computed over that book's rows only
(MATERIALIZED), so the search is exact: the table's ivfflat index is built over
the whole library and, used with a bookid filter, can return too few rows.
"""

import sys
import threading
import time
from dataclasses import dataclass

from loguru import logger

from alwaraq_voice import config, db

_model = None
_model_lock = threading.Lock()

# The main app already loads this same model when it starts (module name, name of
# its model-name variable, name of its model variable). Running in that process,
# voice uses that copy instead of loading another ~1 GB one. Only modules that are
# already imported are looked at: nothing is imported from here.
_LOADED_ELSEWHERE = (
    ("app.langchain.chroma_store", "embedding_model", "sentence_transformer_ef"),
    ("app.langchain.batuta_books", "embedding_model", "sentence_transformer_ef"),
    ("app.langchain.alwaraq_lib.retrieval", "EMBEDDING_MODEL", "_model"),
)


def _already_loaded_model():
    for module_name, name_attr, model_attr in _LOADED_ELSEWHERE:
        module = sys.modules.get(module_name)
        if module is None or getattr(module, name_attr, None) != config.EMBEDDING_MODEL:
            continue
        model = getattr(module, model_attr, None)
        if model is not None and callable(getattr(model, "encode", None)):
            return module_name, model
    return None


@dataclass(frozen=True)
class BookInfo:
    book_id: str
    title: str | None
    author: str | None


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    text: str
    score: float


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                found = _already_loaded_model()
                if found:
                    logger.info(f"[alwaraq-voice] using the embedding model already loaded by {found[0]}")
                    _model = found[1]
                else:
                    from sentence_transformers import SentenceTransformer

                    _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def warm_up() -> None:
    """Load the embedding model now, so the first question of the first call does not wait for it."""
    _get_model().encode(["warm up"])


def embed(text: str) -> list[float]:
    return [float(x) for x in _get_model().encode([text])[0]]


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


_SEARCH_SQL = """
    WITH d AS MATERIALIZED (
        SELECT id, embedding_vector <=> %s::vector AS dist
        FROM books
        WHERE bookid = %s
    ),
    top AS (SELECT id, dist FROM d ORDER BY dist LIMIT %s)
    SELECT b.id, b.text_content, top.dist
    FROM top JOIN books b ON b.id = top.id
    ORDER BY top.dist
"""


def search(book_id: str, query: str, top_k: int | None = None) -> list[Passage]:
    """The `top_k` passages of `book_id` closest in meaning to `query`."""
    query = (query or "").strip()
    if not query:
        return []
    k = top_k or config.TOP_K
    started = time.perf_counter()
    vector = _vector_literal(embed(query))
    embedded = time.perf_counter()
    rows = db.fetch_all(_SEARCH_SQL, (vector, book_id, k))
    logger.debug(
        f"[alwaraq-voice] search {book_id}: embed {1000 * (embedded - started):.0f} ms, "
        f"db {1000 * (time.perf_counter() - embedded):.0f} ms"
    )
    return [
        Passage(
            chunk_id=int(r["id"]),
            text=(r["text_content"] or "").strip()[: config.PASSAGE_MAX_CHARS],
            score=1.0 - float(r["dist"]),
        )
        for r in rows
        if (r["text_content"] or "").strip()
    ]


def prewarm(book_id: str, hint: str | None = None) -> None:
    """
    Run one search on the book, so its rows are in the database cache before the
    first question (a cold first search took ~3.5 s, a warm one ~0.3 s).
    """
    try:
        search(book_id, hint or "مقدمة الكتاب", top_k=1)
    except Exception:
        pass  # only a speed-up: the real search reports its own errors


def book_exists(book_id: str) -> bool:
    return db.fetch_one("SELECT 1 AS ok FROM books WHERE bookid = %s LIMIT 1", (book_id,)) is not None


def book_info(book_id: str) -> BookInfo:
    """Title and author from `alwaraq_books` where known; either may be None."""
    try:
        row = db.fetch_one(
            """
            SELECT title_ar, title_en, author_ar, author_en
            FROM alwaraq_books
            WHERE legacy_bookid = %s OR book_id = %s
            LIMIT 1
            """,
            (book_id, book_id),
        )
    except Exception:
        row = None  # table missing or unreadable: the client's title is used instead
    row = row or {}
    return BookInfo(
        book_id=book_id,
        title=row.get("title_ar") or row.get("title_en"),
        author=row.get("author_ar") or row.get("author_en"),
    )
