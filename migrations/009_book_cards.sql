-- Migration: 009_book_cards.sql
-- Purpose: a "card" for each book (title, author, subject, language and the
--          book list's description), embedded with the same model as the book
--          text. Ask Alwaraq v2 recommends books from these cards ("suggest a
--          thriller", "a book for a 10 year old girl") instead of searching
--          passages of the books' text. See app/langchain/alwaraq_lib/recommend.py.
--
-- Safety:
--   - Three new nullable columns on alwaraq_book_facts (migration 008). No
--     existing column or table is changed; v1 and the deep pipeline do not
--     read them.
--   - Filled by recommend.build_cards() (POST /alwaraq/admin/book-cards/build).
--     A book without a card is simply not recommended.
--   - 2,114 rows: no vector index is needed.
--
-- Undo:
--   ALTER TABLE alwaraq_book_facts DROP COLUMN IF EXISTS card_text,
--     DROP COLUMN IF EXISTS card_embedding, DROP COLUMN IF EXISTS card_built_at;

ALTER TABLE alwaraq_book_facts ADD COLUMN IF NOT EXISTS card_text TEXT;
ALTER TABLE alwaraq_book_facts ADD COLUMN IF NOT EXISTS card_embedding vector(768);
ALTER TABLE alwaraq_book_facts ADD COLUMN IF NOT EXISTS card_built_at TIMESTAMPTZ;
