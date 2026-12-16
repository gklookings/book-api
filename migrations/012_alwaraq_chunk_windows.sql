-- Migration: 012_alwaraq_chunk_windows.sql
-- Purpose: make the WHOLE of each chunk searchable by meaning.
--
-- `books` chunks are cut at 512 tokens, but the embedding model
-- (paraphrase-multilingual-mpnet-base-v2) reads only the first 128 tokens and
-- silently drops the rest: each stored embedding_vector describes only the
-- first quarter of its chunk. Measured on book 2226: a proverb at token 184 of
-- its chunk ranked 68th-177th of 295 for every phrasing of the question.
--
-- This NEW table holds overlapping 120-token windows of each chunk (60-token
-- step, so ~8 per 512-token chunk), each with its own embedding and the
-- character span of the chunk it covers. A search takes the best window per
-- chunk and returns the chunk. `books` itself is not altered; it is only read.
--
-- Filled per book by app/langchain/alwaraq_lib/chunk_windows.py
-- (venv/bin/python -m scripts.alwaraq_build_windows <bookid> ...).
-- A book with no rows here is searched exactly as before.
-- Rows whose chunk no longer exists in `books` (a book re-uploaded) are ignored
-- by every search (they join back to books.id) and are replaced the next time
-- the book's windows are built.
--
-- No foreign key to books: that would add triggers to `books`, which this
-- module treats as read-only (same choice as alwaraq_chunk_text).
--
-- Size: 768 float4 = ~3 KB per window. Every search is filtered by one bookid
-- and exact (no ANN index), like the other per-book searches.
--
-- Undo: DROP TABLE IF EXISTS alwaraq_chunk_windows;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS alwaraq_chunk_windows (
    id          BIGSERIAL PRIMARY KEY,
    chunk_id    BIGINT   NOT NULL,      -- = books.id
    bookid      TEXT     NOT NULL,      -- = books.bookid
    window_no   SMALLINT NOT NULL,      -- 0, 1, ... within the chunk
    start_char  INTEGER  NOT NULL,      -- span of books.text_content this window covers
    end_char    INTEGER  NOT NULL,
    embedding   vector(768) NOT NULL,
    built_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (chunk_id, window_no)
);
CREATE INDEX IF NOT EXISTS idx_alwaraq_chunk_windows_bookid ON alwaraq_chunk_windows (bookid);
