"""
Window embeddings: the whole of each chunk made searchable by meaning.

`books` chunks are 512 tokens, but the embedding model reads only the first 128
and drops the rest, so `books.embedding_vector` describes only the start of each
chunk. Here each chunk is cut into overlapping windows short enough for the
model to read in full (WINDOW_TOKENS, every STRIDE_TOKENS), and each window is
embedded with the SAME model as `books` (queries need no new embedding).
The rows go to `alwaraq_chunk_windows` (migrations/012); searches take the best
window per chunk and return the chunk.

Building is per book, in one transaction. Chunks that already have windows keep
them, so a rerun (or a backfill stopped half way) only embeds what is missing;
after a re-upload, windows of unchanged text are copied to the new chunk ids.
`books` is only read.
"""

import hashlib
import time

import psycopg2.extras

from app.langchain.alwaraq_lib import db

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
# The model reads 128 tokens including its two special tokens. A window cut at
# 120 tokens of the chunk re-tokenizes to about the same count, so nothing is
# dropped. Measured on book 2226: a 60-token step (~8 windows per chunk) found
# the test proverb at rank 1; a 96-token step cut it across two windows and
# lost it (ranks 10-18).
WINDOW_TOKENS = 120
STRIDE_TOKENS = 60
ENCODE_BATCH = 64
INSERT_PAGE = 500


def window_spans(
    offsets: list[tuple[int, int]], window: int = WINDOW_TOKENS, stride: int = STRIDE_TOKENS
) -> list[tuple[int, int]]:
    """
    Character spans (start, end) of overlapping windows over a chunk, from its
    tokens' character offsets. The last window always reaches the chunk's end.
    """
    n = len(offsets)
    if n == 0:
        return []
    spans = []
    start = 0
    while True:
        end = min(start + window, n)
        spans.append((offsets[start][0], offsets[end - 1][1]))
        if end >= n:
            return spans
        start += stride


def _model():
    from app.langchain import shared_models

    return shared_models.sentence_model(EMBEDDING_MODEL)


def chunk_windows(text: str, tokenizer) -> list[tuple[int, int, str]]:
    """(start_char, end_char, window_text) for one chunk."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(a, b, text[a:b]) for a, b in window_spans(enc["offset_mapping"]) if text[a:b].strip()]


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def snapshot(document_id: str) -> dict[str, int]:
    """
    {md5 of chunk text: chunk id} for the book's chunks that HAVE windows. Taken
    before a re-upload replaces the chunks, so build_book can copy the windows of
    unchanged text instead of embedding them again. Empty when the book has none.
    """
    rows = _safe_fetch(
        """
        SELECT b.id, md5(b.text_content) AS h
        FROM books b
        WHERE b.bookid = %s
          AND EXISTS (SELECT 1 FROM alwaraq_chunk_windows w WHERE w.chunk_id = b.id)
        """,
        (document_id,),
    )
    return {r["h"]: r["id"] for r in rows}


def has_windows(document_id: str) -> bool:
    return bool(_safe_fetch("SELECT 1 AS ok FROM alwaraq_chunk_windows WHERE bookid = %s LIMIT 1", (document_id,)))


def _read(sql: str, params) -> list[dict]:
    """
    fetch_all without the usual statement timeout: a large book read from a cold
    cache (3,893 chunks of book 94) took longer than 30 s. Building is a batch
    job, never on a request's path.
    """
    with db.get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SET LOCAL statement_timeout = 0")
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


def _safe_fetch(sql: str, params) -> list[dict]:
    """_read that treats a missing alwaraq_chunk_windows table as no rows."""
    from psycopg2 import errors as pg_errors

    try:
        return _read(sql, params)
    except pg_errors.UndefinedTable:
        return []


def _default_encode(texts: list[str]):
    return _model().encode(texts, batch_size=ENCODE_BATCH)


def build_book(
    document_id: str,
    dry_run: bool = False,
    log=print,
    *,
    reuse_by_hash: dict[str, int] | None = None,
    force: bool = False,
    encode=None,
) -> dict:
    """
    Make the book's windows match its current chunks, in one transaction.

    A chunk keeps its windows when it already has them (same chunk id = same
    text), or gets a copy of the windows of an old chunk with the same text
    (`reuse_by_hash`, from snapshot() before a re-upload); only the rest are cut
    and embedded. Windows of chunks no longer in the book are removed.
    `force` re-embeds every chunk. `encode(texts) -> vectors` lets a caller
    batch, pace and report progress (the upload job). With dry_run, nothing is written.
    """
    started = time.time()
    chunks = _read(
        "SELECT id, text_content FROM books WHERE bookid = %s AND text_content IS NOT NULL ORDER BY id",
        (document_id,),
    )
    if not chunks:
        return {"document_id": document_id, "status": "no_chunks"}

    have = set() if force else {
        r["chunk_id"] for r in _safe_fetch(
            "SELECT DISTINCT chunk_id FROM alwaraq_chunk_windows WHERE bookid = %s", (document_id,)
        )
    }
    reuse_by_hash = {} if force else (reuse_by_hash or {})
    keep, copy, todo = [], [], []  # chunk ids kept as they are; (new id, old id) copied; chunks to embed
    for c in chunks:
        old = reuse_by_hash.get(_md5(c["text_content"])) if c["id"] not in have else None
        if c["id"] in have:
            keep.append(c["id"])
        elif old is not None and old != c["id"]:
            copy.append((c["id"], old))
        else:
            todo.append(c)

    rows = []  # (chunk_id, window_no, start, end, text)
    model = _model() if todo else None  # nothing to embed: no need to load the model
    for c in todo:
        for no, (a, b, text) in enumerate(chunk_windows(c["text_content"], model.tokenizer)):
            rows.append((c["id"], no, a, b, text))
    log(f"[windows] book {document_id}: {len(chunks)} chunks ({len(keep)} kept, {len(copy)} copied, "
        f"{len(todo)} to embed -> {len(rows)} windows)")

    t = time.time()
    vectors = (encode or _default_encode)([r[4] for r in rows]) if rows else []
    embed_s = time.time() - t

    result = {
        "document_id": document_id,
        "status": "dry_run" if dry_run else "done",
        "chunks": len(chunks),
        "kept": len(keep),
        "copied": len(copy),
        "embedded_chunks": len(todo),
        "windows_embedded": len(rows),
        "embed_seconds": round(embed_s, 1),
    }
    if not dry_run:
        values = [
            (chunk_id, document_id, no, a, b, db.to_vector_literal(v))
            for (chunk_id, no, a, b, _), v in zip(rows, vectors)
        ]
        live = keep + [new for new, _ in copy]
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = 0")
                if copy:
                    cur.execute(
                        """
                        INSERT INTO alwaraq_chunk_windows
                            (chunk_id, bookid, window_no, start_char, end_char, embedding)
                        SELECT m.new_id, %s, w.window_no, w.start_char, w.end_char, w.embedding
                        FROM unnest(%s::bigint[], %s::bigint[]) AS m(new_id, old_id)
                        JOIN alwaraq_chunk_windows w ON w.chunk_id = m.old_id
                        """,
                        (document_id, [n for n, _ in copy], [o for _, o in copy]),
                    )
                # Everything of this book that is not a kept or just-copied chunk's: old
                # chunks' windows, and (with force) the windows being re-embedded.
                cur.execute(
                    "DELETE FROM alwaraq_chunk_windows WHERE bookid = %s AND NOT (chunk_id = ANY(%s::bigint[]))",
                    (document_id, live),
                )
                result["removed"] = cur.rowcount
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO alwaraq_chunk_windows
                        (chunk_id, bookid, window_no, start_char, end_char, embedding)
                    VALUES %s
                    """,
                    values,
                    template="(%s, %s, %s, %s, %s, %s::vector)",
                    page_size=INSERT_PAGE,
                )
    result["seconds"] = round(time.time() - started, 1)
    log(f"[windows] {result}")
    return result


def status(document_id: str) -> dict:
    """Chunks in `books`, windows built, and how many windows still match a live chunk."""
    row = db.fetch_one(
        """
        SELECT (SELECT COUNT(*) FROM books WHERE bookid = %(b)s) AS chunks,
               (SELECT COUNT(*) FROM alwaraq_chunk_windows WHERE bookid = %(b)s) AS windows,
               (SELECT COUNT(DISTINCT w.chunk_id) FROM alwaraq_chunk_windows w
                  JOIN books b ON b.id = w.chunk_id WHERE w.bookid = %(b)s) AS chunks_covered
        """,
        {"b": document_id},
    )
    return {"document_id": document_id, **(row or {})}
