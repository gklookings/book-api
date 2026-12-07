-- Migration: 010_answer_cache.sql
-- Purpose: Ask Alwaraq v2 stores the first good summary of each book ("summary
--          of this book", "what is this book about?", "ملخص الكتاب") and gives it
--          again to the next reader who asks, instead of running the ~15 s deep
--          pipeline every time. See app/langchain/alwaraq_lib/summary_cache.py.
--
-- Safety:
--   - One new table. Nothing existing is changed; v1 does not read it.
--   - Until this is applied, v2 simply finds nothing stored and answers as before.
--   - A row is removed on a thumbs down (on the summary or on a reply given
--     from it), when the book's text is refilled, and is ignored after
--     ALWARAQ_V2_SUMMARY_CACHE_DAYS (30 by default).
--
-- Undo:
--   DROP TABLE IF EXISTS alwaraq_answer_cache;

CREATE TABLE IF NOT EXISTS alwaraq_answer_cache (
    book_id          TEXT        NOT NULL,
    kind             TEXT        NOT NULL,          -- 'summary'
    language         TEXT        NOT NULL,          -- language of the reply: 'en' | 'ar'
    question         TEXT,                          -- the question that produced it
    reply            JSONB       NOT NULL,          -- answer, sources, follow_ups, books_searched, answer_mode
    source_query_id  UUID,                          -- alwaraq_query_log.id of that answer
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    hits             INTEGER     NOT NULL DEFAULT 0,
    last_hit_at      TIMESTAMPTZ,
    PRIMARY KEY (book_id, kind, language)
);

CREATE INDEX IF NOT EXISTS alwaraq_answer_cache_source_idx ON alwaraq_answer_cache (source_query_id);
