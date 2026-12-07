-- Migration: 008_book_facts.sql
-- Purpose: basic facts about each book in the collection (publisher, publication
--          date, page count, translator, editor, ...), taken from the Alwaraq
--          book list (json_booklist.php, 20 books per page). Ask Alwaraq v2
--          answers "who wrote this book?" / "how many pages?" from here in
--          well under a second, with no search and no AI call.
--
-- Safety:
--   - A NEW table. alwaraq_books (titles, authors, genre, language) is not
--     touched, so v1 and routing are unchanged.
--   - Only books already in alwaraq_books are stored (no new books).
--   - The sync inserts with ON CONFLICT DO NOTHING: facts already stored for a
--     book are left as they are.
--
-- Undo: DROP TABLE IF EXISTS alwaraq_book_facts;

CREATE TABLE IF NOT EXISTS alwaraq_book_facts (
    legacy_bookid      VARCHAR(255) PRIMARY KEY,   -- = books.bookid = document_id
    title              TEXT,
    author             TEXT,                       -- as the English book list gives it
    author_ar          TEXT,                       -- from the Arabic book list (language=1)
    author_id          INTEGER,
    publisher          TEXT,
    publisher_address  TEXT,
    publishing_date    TEXT,                       -- as given upstream, e.g. 1857-07-23
    edition            TEXT,
    translator         TEXT,
    researcher         TEXT,                       -- editor / muhaqqiq
    subject            TEXT,
    subject_ar         TEXT,
    language_name      TEXT,
    period_id          TEXT,
    isbn               TEXT,
    total_pages        INTEGER,
    description        TEXT,
    location_name      TEXT,
    raw                JSONB,                      -- the upstream entry, for later use
    fetched_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Added after the first run (same day): Arabic names from the Arabic book list.
ALTER TABLE alwaraq_book_facts ADD COLUMN IF NOT EXISTS author_ar TEXT;
ALTER TABLE alwaraq_book_facts ADD COLUMN IF NOT EXISTS subject_ar TEXT;
