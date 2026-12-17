-- Migration: 013_alwaraq_chunk_pieces.sql
-- Purpose: OpenAI embeddings of each chunk ("prepared" books), for the voice search.
--
-- The local model (migrations/012, alwaraq_chunk_windows) finds passages that
-- use the question's words or close ones; it misses paraphrases, synonyms and
-- questions asked in another language. OpenAI text-embedding-3-large handles
-- those. Measured on 6 books / 74 questions (right passage in the top 4):
-- windows + keywords 49, windows + OpenAI pieces + keywords 58.
--
-- Each chunk of `books` is cut into overlapping pieces of 250 tokens (a new
-- piece every 200 tokens, so ~3 per 512-token chunk), each embedded with
-- text-embedding-3-large shortened to 1024 dimensions (the API's `dimensions`
-- parameter). A search takes the best piece per chunk and returns the chunk.
-- `books` itself is not altered; it is only read.
--
-- Filled per book by app/langchain/alwaraq_lib/chunk_pieces.py: by the v2
-- upload (every new or re-uploaded book) or
-- venv/bin/python -m scripts.alwaraq_build_windows <bookid> --pieces.
-- A book with no rows here is searched exactly as before.
-- Rows whose chunk no longer exists in `books` are ignored by every search
-- (they join back to books.id) and are replaced when the book is prepared again;
-- pieces of unchanged text are copied, so a re-upload pays only for new text.
--
-- Changing the model or the size means re-embedding every prepared book (the
-- query is embedded with the same model): keep chunk_pieces.MODEL / DIMS and
-- alwaraq_voice config ALWARAQ_VOICE_PIECES_MODEL / _DIMS the same.
--
-- No foreign key to books (same choice as alwaraq_chunk_windows).
-- Size: 1024 float4 = ~4 KB per piece (~12 KB per chunk). Searches are filtered
-- by one bookid and exact (no ANN index).
--
-- Undo: DROP TABLE IF EXISTS alwaraq_chunk_pieces;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS alwaraq_chunk_pieces (
    id          BIGSERIAL PRIMARY KEY,
    chunk_id    BIGINT   NOT NULL,      -- = books.id
    bookid      TEXT     NOT NULL,      -- = books.bookid
    window_no   SMALLINT NOT NULL,      -- piece 0, 1, ... within the chunk
    start_char  INTEGER  NOT NULL,      -- span of books.text_content this piece covers
    end_char    INTEGER  NOT NULL,
    embedding   vector(1024) NOT NULL,
    built_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (chunk_id, window_no)
);
CREATE INDEX IF NOT EXISTS idx_alwaraq_chunk_pieces_bookid ON alwaraq_chunk_pieces (bookid);
