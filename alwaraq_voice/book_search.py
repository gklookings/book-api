"""
Passages from ONE book for a spoken question.

Reads the existing `books` table (bookid, text_content, embedding_vector), the
window vectors in `alwaraq_chunk_windows` and the keyword index
`alwaraq_chunk_text`, always filtered by a single bookid. Distances are computed
over that book's rows only (MATERIALIZED), so the search is exact: the table's
ivfflat index is built over the whole library and, used with a bookid filter,
can return too few rows.

Why windows: `books` chunks are 512 tokens but the embedding model reads only
the first 128, so a chunk vector says nothing about the rest of the chunk.
A "prepared" book (v2 upload) also has OpenAI pieces (`alwaraq_chunk_pieces`):
the question is then embedded with OpenAI too, and that list joins the merge.
"""

import sys
import threading
import time
from dataclasses import dataclass

from loguru import logger

from psycopg2 import errors as pg_errors

from alwaraq_voice import config, db
from voice_core import arabic_terms
from voice_core.passages import Passage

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


# ── OpenAI pieces ("prepared" books) ──────────────────────────────────────────

_openai_client = None
_pool = None
_pool_lock = threading.Lock()
_has_pieces: dict[str, tuple[bool, float]] = {}


def _openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI

        _openai_client = OpenAI(api_key=config.OPENAI_API_KEY, timeout=config.PIECES_EMBED_TIMEOUT_S, max_retries=0)
    return _openai_client


def _executor():
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                from concurrent.futures import ThreadPoolExecutor

                _pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="voice-openai-embed")
    return _pool


def embed_openai(text: str) -> list[float]:
    """The question's vector for alwaraq_chunk_pieces (same model and size as chunk_pieces.py)."""
    reply = _openai().embeddings.create(model=config.PIECES_MODEL, input=[text], dimensions=config.PIECES_DIMS)
    return list(reply.data[0].embedding)


def has_pieces(book_id: str) -> bool:
    """Whether the book has OpenAI pieces; remembered for PIECES_CACHE_S. False on any error."""
    now = time.monotonic()
    cached = _has_pieces.get(book_id)
    if cached and now - cached[1] < config.PIECES_CACHE_S:
        return cached[0]
    try:
        found = db.fetch_one("SELECT 1 AS ok FROM alwaraq_chunk_pieces WHERE bookid = %s LIMIT 1", (book_id,)) is not None
    except Exception:
        found = False  # table missing or unreadable: search as before
    _has_pieces[book_id] = (found, now)
    return found


def _pieces_wanted(book_id: str) -> bool:
    return config.PIECES_WEIGHT > 0 and bool(config.OPENAI_API_KEY) and has_pieces(book_id)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


# Today's search: the chunk vectors in `books`, which describe only the first
# 128 tokens of each chunk. Used alone when the hybrid search cannot run (its
# tables are missing), and by scripts/alwaraq_voice_search_eval.py.
_CHUNK_SQL = """
    WITH d AS MATERIALIZED (
        SELECT id, embedding_vector <=> %s::vector AS dist
        FROM books
        WHERE bookid = %s
    )
    SELECT id, dist FROM d ORDER BY dist LIMIT %s
"""

_TEXT_SQL = "SELECT id, text_content FROM books WHERE id = ANY(%s)"


def _hybrid_sql(patterns: list[tuple[str, str]], pieces: bool = False) -> str:
    """
    ONE statement (one round trip) returning, for one book, the candidates of
    each ranked list with their rank in it and the chunk's text:
      w: window vectors (alwaraq_chunk_windows): the best window of each chunk,
         with the span of the chunk that window covers;
      c: chunk vectors (`books`), only when %(chunk)s is true or the book has no
         windows, so a book without windows is still searched by meaning;
      k: keyword hits (alwaraq_chunk_text), scored by IDF within the book: a term
         found in most chunks counts for little, a rare one (a name) for a lot;
      p: with `pieces`, OpenAI vectors (alwaraq_chunk_pieces, %(pv)s): the best
         piece of each chunk, for a "prepared" book.
    `patterns`: (regex operator, pattern) per search term; may be empty.
    The lists are merged in the statement by weighted reciprocal rank
    (sum of weight / (rrf + rank)), and only the best %(top)s chunks' text is
    sent back. Windows and pieces of chunks no longer in `books` are ignored.
    The span returned is the best window's (120 tokens), else the best piece's.
    """
    keyword_ctes, keyword_hits = "", ""
    if patterns:
        match_cols = ", ".join(
            f"(text_normalized {op} %(p{i})s)::int AS m{i}" for i, (op, _) in enumerate(patterns)
        )
        df_cols = ", ".join(f"SUM(m{i}) AS d{i}" for i in range(len(patterns)))
        score = " + ".join(f"f.m{i} * LN((d.n + 1.0) / (d.d{i} + 1.0))" for i in range(len(patterns)))
        any_match = " + ".join(f"f.m{i}" for i in range(len(patterns)))
        keyword_ctes = f"""
        f AS MATERIALIZED (
            SELECT id, {match_cols} FROM alwaraq_chunk_text
            WHERE bookid = %(b)s
              -- Books over the size cap skip keyword matching (it grows with the
              -- book: ~0.9 s for 30,244 chunks); reads at most kmax index entries.
              AND NOT EXISTS (
                  SELECT 1 FROM alwaraq_chunk_text x WHERE x.bookid = %(b)s OFFSET %(kmax)s
              )
        ),
        d AS (SELECT COUNT(*) AS n, {df_cols} FROM f),
        ktop AS (
            SELECT f.id, row_number() OVER (ORDER BY ({score}) DESC, f.id) AS rk
            FROM f, d WHERE ({any_match}) > 0
            ORDER BY rk LIMIT %(n)s
        ),"""
        keyword_hits = "UNION ALL SELECT 'k', id, rk, NULL, NULL FROM ktop"
    piece_ctes, piece_hits = "", ""
    if pieces:
        piece_ctes = """
        pc AS MATERIALIZED (
            SELECT p.chunk_id, p.start_char, p.end_char, p.embedding <=> %(pv)s::vector AS dist
            FROM alwaraq_chunk_pieces p JOIN books b ON b.id = p.chunk_id
            WHERE p.bookid = %(b)s
        ),
        pbest AS (
            SELECT DISTINCT ON (chunk_id) chunk_id, start_char, end_char, dist
            FROM pc ORDER BY chunk_id, dist
        ),
        ptop AS (
            SELECT chunk_id AS id, start_char, end_char, row_number() OVER (ORDER BY dist) AS rk
            FROM pbest ORDER BY rk LIMIT %(n)s
        ),"""
        piece_hits = "UNION ALL SELECT 'p', id, rk, start_char, end_char FROM ptop"
    return f"""
        WITH w AS MATERIALIZED (
            -- Only windows of chunks that still exist: after a re-upload, stale
            -- windows must not hide the chunk vectors (has_windows stays false).
            SELECT w.chunk_id, w.start_char, w.end_char, w.embedding <=> %(v)s::vector AS dist
            FROM alwaraq_chunk_windows w JOIN books b ON b.id = w.chunk_id
            WHERE w.bookid = %(b)s
        ),
        wbest AS (
            SELECT DISTINCT ON (chunk_id) chunk_id, start_char, end_char, dist
            FROM w ORDER BY chunk_id, dist
        ),
        wtop AS (
            SELECT chunk_id AS id, start_char, end_char, row_number() OVER (ORDER BY dist) AS rk
            FROM wbest ORDER BY rk LIMIT %(n)s
        ),
        c AS MATERIALIZED (
            SELECT id, embedding_vector <=> %(v)s::vector AS dist
            FROM books
            WHERE bookid = %(b)s AND (%(chunk)s OR NOT EXISTS (SELECT 1 FROM wtop))
        ),
        ctop AS (SELECT id, row_number() OVER (ORDER BY dist) AS rk FROM c ORDER BY rk LIMIT %(n)s),{keyword_ctes}{piece_ctes}
        hits AS (
            SELECT 'w' AS src, id, rk, start_char, end_char FROM wtop
            UNION ALL SELECT 'c', id, rk, NULL, NULL FROM ctop
            {keyword_hits}
            {piece_hits}
        ),
        fused AS (
            SELECT h.id,
                   json_object_agg(h.src, h.rk) AS ranks,
                   SUM(CASE h.src WHEN 'w' THEN %(ww)s
                                  WHEN 'k' THEN %(wk)s
                                  WHEN 'p' THEN %(wp)s
                                  ELSE CASE WHEN EXISTS (SELECT 1 FROM wtop) THEN %(wc)s ELSE 1.0 END
                       END / (%(rrf)s + h.rk)) AS score,
                   COALESCE(MAX(h.start_char) FILTER (WHERE h.src = 'w'), MAX(h.start_char)) AS start_char,
                   COALESCE(MAX(h.end_char) FILTER (WHERE h.src = 'w'), MAX(h.end_char)) AS end_char
            FROM hits h
            GROUP BY h.id
        ),
        best AS (SELECT * FROM fused WHERE score > 0 ORDER BY score DESC, id LIMIT %(top)s)
        SELECT p.id, p.ranks, p.score, p.start_char, p.end_char, b.text_content,
               EXISTS (SELECT 1 FROM wtop) AS has_windows
        FROM best p JOIN books b ON b.id = p.id
        ORDER BY p.score DESC, p.id
    """


def candidates(book_id: str, vector: str, query: str, n: int, top: int,
               piece_vector: str | None = None) -> list[dict] | None:
    """
    The `top` chunks of the hybrid search (see _hybrid_sql), best first: id,
    `ranks` in each list ({"w": 3, "k": 1, "p": 2}), fused `score`, the best
    window's span, the text and `has_windows`. `piece_vector`: the question's
    OpenAI vector, for a book with pieces. None when the windows or keyword
    tables do not exist.
    """
    terms = arabic_terms.question_terms(query, config.KEYWORD_MAX_TERMS) if config.KEYWORD_WEIGHT > 0 else []
    patterns = [("~*" if arabic_terms.is_cased(t) else "~", arabic_terms.pattern(t)) for t in terms]
    if terms and config.KEYWORD_PHRASES > 0:
        patterns += [("~", p) for p in arabic_terms.question_phrases(query, config.KEYWORD_PHRASES)]
    params = {
        "v": vector, "b": book_id, "n": n, "top": top,
        "chunk": config.CHUNK_VECTOR_WEIGHT > 0,
        "ww": config.WINDOW_WEIGHT, "wc": config.CHUNK_VECTOR_WEIGHT, "wk": config.KEYWORD_WEIGHT,
        "wp": config.PIECES_WEIGHT, "pv": piece_vector,
        "rrf": config.RRF_K, "kmax": config.KEYWORD_MAX_CHUNKS,
    }
    params.update({f"p{i}": p for i, (_, p) in enumerate(patterns)})
    try:
        return db.fetch_all(_hybrid_sql(patterns, pieces=piece_vector is not None), params)
    except pg_errors.UndefinedTable:
        if piece_vector is not None:  # pieces table missing (migration 013 not applied): search without it
            return candidates(book_id, vector, query, n, top)
        return None


def chunk_hits(book_id: str, vector: str, n: int) -> list[dict]:
    return db.fetch_all(_CHUNK_SQL, (vector, book_id, n))


def clip(text: str, max_chars: int, span: tuple[int, int] | None = None) -> str:
    """
    At most `max_chars` of a chunk. When the chunk is longer and the matching
    window's span is known, the part kept is centred on that window, so a match
    near the end of a long chunk is not cut off.
    """
    if len(text) <= max_chars:
        return text
    if not span:
        return text[:max_chars]
    middle = (span[0] + span[1]) // 2
    start = max(0, min(middle - max_chars // 2, len(text) - max_chars))
    return text[start: start + max_chars]


def _old_search(book_id: str, vector: str, k: int) -> list[Passage]:
    rows = chunk_hits(book_id, vector, k)
    texts = {r["id"]: r["text_content"] for r in db.fetch_all(_TEXT_SQL, ([r["id"] for r in rows],))} if rows else {}
    out = []
    for r in rows:
        text = (texts.get(r["id"]) or "").strip()
        if text:
            out.append(Passage(chunk_id=int(r["id"]), text=text[: config.PASSAGE_MAX_CHARS], score=1.0 - float(r["dist"])))
    return out


def search(book_id: str, query: str, top_k: int | None = None, *, clip_text: bool = True) -> list[Passage]:
    """
    The `top_k` passages of `book_id` that best answer `query`: window vectors
    (the whole chunk), keyword hits and, for a prepared book, OpenAI pieces,
    merged by reciprocal rank. A book with no windows is searched with its
    chunk vectors instead.
    """
    query = (query or "").strip()
    if not query:
        return []
    k = top_k or config.TOP_K
    started = time.perf_counter()
    # A prepared book: the OpenAI vector is fetched while the local model runs.
    remote = _executor().submit(embed_openai, query) if _pieces_wanted(book_id) else None
    vector = _vector_literal(embed(query))
    piece_vector = None
    if remote is not None:
        try:
            piece_vector = _vector_literal(remote.result(timeout=config.PIECES_EMBED_TIMEOUT_S))
        except Exception as e:  # slow or failing OpenAI: the search goes on without the pieces
            logger.warning(f"[alwaraq-voice] search {book_id}: OpenAI question embedding failed "
                           f"({type(e).__name__}); searching without pieces")
    embedded = time.perf_counter()

    # A few spare rows: a chunk with empty text is skipped.
    rows = candidates(book_id, vector, query, max(config.SEARCH_CANDIDATES, k), k + 2, piece_vector)
    if rows is None:
        logger.warning(f"[alwaraq-voice] search {book_id}: hybrid tables missing, chunk vectors only")
        return _old_search(book_id, vector, k)

    passages = []
    for row in rows:
        text = (row["text_content"] or "").strip()
        if not text:
            continue
        span = (row["start_char"], row["end_char"]) if row["start_char"] is not None else None
        if clip_text:
            text = clip(text, config.PASSAGE_MAX_CHARS, span)
        passages.append(Passage(chunk_id=int(row["id"]), text=text, score=float(row["score"])))
        if len(passages) >= k:
            break
    has_windows = bool(rows and rows[0]["has_windows"])
    logger.debug(
        f"[alwaraq-voice] search {book_id}: embed {1000 * (embedded - started):.0f} ms, "
        f"db {1000 * (time.perf_counter() - embedded):.0f} ms, "
        f"top ranks {[r['ranks'] for r in rows[:k]]}"
        + ("" if has_windows else " (no windows: chunk vectors)")
        + (" +pieces" if piece_vector else "")
    )
    return passages


_multi_pool = None


def _multi_executor():
    """Separate from _executor(): each search submits its OpenAI embedding there and waits for it."""
    global _multi_pool
    if _multi_pool is None:
        with _pool_lock:
            if _multi_pool is None:
                from concurrent.futures import ThreadPoolExecutor

                _multi_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="voice-multi-search")
    return _multi_pool


def search_many(book_id: str, queries: list[str], top_k: int | None = None) -> list[Passage]:
    """
    One search per wording of the question (what was heard, and its rewrites: see
    query_rewrite.py), run in parallel and merged by reciprocal rank: a passage
    found by several wordings, or ranked high by one, comes first. Any single
    wording can miss (a misheard name, a follow-up such as "yes", a language
    the book does not use); together they rarely do.
    """
    seen, wordings = set(), []
    for q in queries:
        q = " ".join((q or "").split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            wordings.append(q)
    k = top_k or config.TOP_K
    if len(wordings) <= 1:
        return search(book_id, wordings[0], k) if wordings else []
    per_query = max(2 * k, config.MULTI_SEARCH_PER_QUERY)
    futures = [_multi_executor().submit(search, book_id, q, per_query) for q in wordings]
    scores: dict[int, float] = {}
    first: dict[int, Passage] = {}
    for f in futures:
        try:
            found = f.result()
        except Exception as e:  # one failed wording: the others still count
            logger.warning(f"[alwaraq-voice] search {book_id}: one wording failed ({type(e).__name__})")
            continue
        for rank, p in enumerate(found, 1):
            scores[p.chunk_id] = scores.get(p.chunk_id, 0.0) + 1.0 / (config.RRF_K + rank)
            first.setdefault(p.chunk_id, p)
    best = sorted(scores, key=lambda c: (-scores[c], c))[:k]
    return [Passage(chunk_id=c, text=first[c].text, score=scores[c]) for c in best]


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
