"""
Book summaries, made once and reused.

"summary of this book" is 11% of the questions asked, the same few books again
and again, and each ask costs the full deep pipeline (~15 s). The first good
summary of a book is stored and given again to the next reader who asks the
same plain question:

  book_for()   the book a plain summary question is about, or None
  get()        a stored summary reply (alwaraq_answer_cache, migration 010)
  put()        store one, after the pipeline answered it from that book alone
  drop_for_feedback() / drop_books()   thumbs down, refilled text

Only the plain question is cached. "summary in two lines", "a hook for a teen
girl", "summary of the first chapter" are different requests: any word outside
the vocabulary below sends the question to the pipeline, as before.
"""

import json
import re

from psycopg2 import errors as pg_errors

from app.langchain.alwaraq_lib import catalogue_router as cr
from app.langchain.alwaraq_lib import db

KIND = "summary"
MAX_WORDS = 12

# A word that makes it a summary question
_TRIGGERS = cr._words(
    "summary summarize summarise synopsis overview",
    "ملخص ملخصا لخص لخصي تلخيص نبذة موضوع الموضوع يتحدث تتحدث يدور",
)
# "about" only in "what is X about?" / "tell me about X", not "what about this book?"
_ABOUT = cr._words("about")
_ABOUT_WITH = cr._words("is s was tell")
# Words that point at the book on screen
_THIS_BOOK = cr._words("this that book novel", "هذا هذه ذلك الكتاب كتاب بالكتاب للكتاب")
# Every other word allowed in a plain summary question
_ALLOWED = _TRIGGERS | _ABOUT | _ABOUT_WITH | _THIS_BOOK | cr._words(
    "what whats the a an of for please give me can could would you provide i want need write do does on work",
    "ما ماذا هو هي عن عما حول في لي اعطني اريد من فضلك اكتب الاساسي الرئيسي عنه",
)


def _qualifies(rest: str) -> tuple[bool, bool]:
    """(is a plain summary question, names the book on screen) for the words left once titles are taken out."""
    words = [w[1:] if w.startswith("و") and w[1:] in _ALLOWED else w for w in rest.split()]
    if not words or len(words) > MAX_WORDS or any(w not in _ALLOWED for w in words):
        return False, False
    left = set(words)
    asked = bool(left & _TRIGGERS) or bool(left & _ABOUT and left & _ABOUT_WITH)
    return asked, bool(left & _THIS_BOOK)


def book_for(question: str, document_id: str | None, context_book_id: str | None,
             in_conversation: bool = False) -> str | None:
    """
    The book a plain summary question is about: a title it names, else the
    chosen book, else the open one when the question says "this book".
    None when it is not one, or the book is not clear.
    in_conversation: a bare "summarize" after other turns may mean the last
    answer, so the question must name the book or say "this book".
    """
    q = cr._norm(question)
    if not q:
        return None
    index = cr._index()
    if cr._asks_about_a_line(question, index["title_set"]):
        return None
    # Words that are all generic name no title, even when one is one ("الكتاب" is Sibawayh's)
    books = []
    ok, this_book = _qualifies(q)
    if not ok:
        rest, books, _ = cr._take_titles(f" {q} ", index)
        ok, this_book = _qualifies(rest)
        if not ok or not books:
            return None
    if in_conversation and not (books or this_book):
        return None
    if books:
        if len(set(books)) != 1 or (document_id and books[0] != document_id):
            return None  # two books, or a book other than the one chosen
        return books[0]
    if document_id:
        return document_id
    if context_book_id and this_book:
        return context_book_id
    return None


def get(book_id: str, language: str, ttl_days: int) -> dict | None:
    """The stored reply, or None (none, expired, or migration 010 not applied)."""
    try:
        row = db.fetch_one(
            """SELECT reply, source_query_id FROM alwaraq_answer_cache
               WHERE book_id = %s AND kind = %s AND language = %s
                 AND created_at > NOW() - make_interval(days => %s)""",
            (book_id, KIND, language, ttl_days),
        )
    except pg_errors.UndefinedTable:
        return None
    if not row:
        return None
    reply = row["reply"] if isinstance(row["reply"], dict) else json.loads(row["reply"])
    return {**reply, "source_query_id": str(row["source_query_id"]) if row["source_query_id"] else None}


def put(book_id: str, language: str, question: str, reply: dict, query_id: str) -> None:
    try:
        db.execute(
            """INSERT INTO alwaraq_answer_cache (book_id, kind, language, question, reply, source_query_id)
               VALUES (%s, %s, %s, %s, %s::jsonb, %s::uuid)
               ON CONFLICT (book_id, kind, language) DO UPDATE
               SET question = EXCLUDED.question, reply = EXCLUDED.reply,
                   source_query_id = EXCLUDED.source_query_id, created_at = NOW(), hits = 0""",
            (book_id, KIND, language, question, json.dumps(reply, ensure_ascii=False, default=str), query_id),
        )
    except pg_errors.UndefinedTable:
        pass


def count_hit(book_id: str, language: str) -> None:
    try:
        db.execute(
            "UPDATE alwaraq_answer_cache SET hits = hits + 1, last_hit_at = NOW() "
            "WHERE book_id = %s AND kind = %s AND language = %s",
            (book_id, KIND, language),
        )
    except pg_errors.UndefinedTable:
        pass


def drop_for_feedback(query_id: str) -> int:
    """
    A thumbs down on a stored summary, or on a reply given from it: the next
    reader gets a fresh one. A reply from the store names its source in the
    query log (answer.cached_from).
    """
    try:
        return db.execute(
            """DELETE FROM alwaraq_answer_cache
               WHERE source_query_id = %s::uuid
                  OR source_query_id = (SELECT (answer->>'cached_from')::uuid FROM alwaraq_query_log
                                        WHERE id = %s::uuid AND answer->>'cached_from' IS NOT NULL)""",
            (query_id, query_id),
        )
    except (pg_errors.UndefinedTable, pg_errors.InvalidTextRepresentation):
        return 0


def drop_books(book_ids: list[str] | None = None) -> int:
    """Forget the summaries of these books (all books with None): their text changed."""
    try:
        if book_ids is None:
            return db.execute("DELETE FROM alwaraq_answer_cache")
        if not book_ids:
            return 0
        return db.execute("DELETE FROM alwaraq_answer_cache WHERE book_id = ANY(%s)", (list(book_ids),))
    except pg_errors.UndefinedTable:
        return 0
