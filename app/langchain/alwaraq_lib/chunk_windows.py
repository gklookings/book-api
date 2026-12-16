"""
Window embeddings: the whole of each chunk made searchable by meaning.

`books` chunks are 512 tokens, but the embedding model reads only the first 128
and drops the rest, so `books.embedding_vector` describes only the start of each
chunk. Here each chunk is cut into overlapping windows short enough for the
model to read in full (WINDOW_TOKENS, every STRIDE_TOKENS), and each window is
embedded with the SAME model as `books` (queries need no new embedding).
The rows go to `alwaraq_chunk_windows` (migrations/012); searches take the best
window per chunk and return the chunk.

Building is per book and replaces that book's windows in one transaction.
`books` is only read.
"""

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


def build_book(document_id: str, dry_run: bool = False, log=print) -> dict:
    """
    Cut, embed and store the windows of every chunk of `document_id`, replacing
    the book's previous windows. With dry_run, nothing is written.
    """
    started = time.time()
    chunks = db.fetch_all(
        "SELECT id, text_content FROM books WHERE bookid = %s AND text_content IS NOT NULL ORDER BY id",
        (document_id,),
    )
    if not chunks:
        return {"document_id": document_id, "status": "no_chunks"}

    model = _model()
    rows = []  # (chunk_id, window_no, start, end, text)
    for c in chunks:
        for no, (a, b, text) in enumerate(chunk_windows(c["text_content"], model.tokenizer)):
            rows.append((c["id"], no, a, b, text))
    log(f"[windows] book {document_id}: {len(chunks)} chunks -> {len(rows)} windows, embedding...")

    t = time.time()
    vectors = model.encode([r[4] for r in rows], batch_size=ENCODE_BATCH)
    embed_s = time.time() - t

    result = {
        "document_id": document_id,
        "status": "dry_run" if dry_run else "done",
        "chunks": len(chunks),
        "windows": len(rows),
        "embed_seconds": round(embed_s, 1),
    }
    if not dry_run:
        values = [
            (chunk_id, document_id, no, a, b, db.to_vector_literal(v))
            for (chunk_id, no, a, b, _), v in zip(rows, vectors)
        ]
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = 0")
                cur.execute("DELETE FROM alwaraq_chunk_windows WHERE bookid = %s", (document_id,))
                result["replaced"] = cur.rowcount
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
