"""
One standalone search query per spoken turn.

The book search sees only text. Spoken follow-ups lose their topic ("Yes.",
"What are those tribes' names?"), and speech recognition mishears the book's
names ("Injug book" for Jaghbub, "order" for author). A small, fast LLM call
reads the last few messages and writes the query the listener means, in the
book's language (most books are Arabic: Arabic queries also reach the keyword
index), with the names spelled as the book likely spells them.

Used by BookContextInjector; on any failure or delay the injector searches with
the plain text instead (voice_core.context.KnowledgeContextInjector).
"""

import re

from loguru import logger

from alwaraq_voice import config
from voice_core.context import message_text

_ARABIC = re.compile(r"[؀-ۿ]")
_client = None

_INSTRUCTIONS = """You write search queries for a voice assistant that answers questions about ONE book: {book}.
You get the last messages of a spoken conversation (speech recognition text: words, and especially names, may be misheard).
Write a short search query (5 to 15 words) for the passage of the book that answers the listener's latest message.

- Make it standalone: replace "yes", "that", "he", "those tribes", "the man" etc. with what they refer to in the conversation.
- Fix misheard words to what the listener most likely meant in this book (place and person names; "order" may be "author").
- Keep the specific people, places, events and things asked about. Call the author "the author"; do not add the book's \
title, the author's name, or "in the book".
- Output exactly two lines and nothing else (no answer, no explanation, no quotes, no labels):
  line 1: the query in the language the listener used;
  line 2: the same query in {book_language}."""


def _openai():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(api_key=config.OPENAI_API_KEY, timeout=config.REWRITE_TIMEOUT_S, max_retries=0)
    return _client


def _transcript(messages: list) -> str:
    lines = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("user", "assistant"):
            continue
        text = " ".join(message_text(m).split())
        if not text:
            continue
        if role == "assistant":
            text = text[: config.REWRITE_ASSISTANT_CHARS]
        lines.append(f"{'Listener' if role == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines[-config.REWRITE_HISTORY_MESSAGES:])


def instructions(title: str | None, author: str | None) -> str:
    book = f"«{title}»" + (f" by {author}" if author else "") if title else "a book of the Alwaraq library"
    arabic = not title or bool(_ARABIC.search(title))  # Alwaraq books are Arabic unless the title says otherwise
    return _INSTRUCTIONS.format(
        book=book,
        book_language="Arabic (Modern Standard Arabic, names in their usual Arabic spelling)" if arabic
        else "the language of the book's title",
    )


def make_rewriter(title: str | None, author: str | None, book_id: str):
    """messages -> standalone search queries for this book (two wordings), or None."""
    state = {"title": title, "author": author, "loaded": bool(title)}

    def rewrite(messages: list) -> str | None:
        if not state["loaded"]:  # the client sent no title: read it once
            from alwaraq_voice import book_search

            try:
                info = book_search.book_info(book_id)
                state.update(title=info.title, author=state["author"] or info.author)
            except Exception:
                pass
            state["loaded"] = True
        transcript = _transcript(messages)
        if not transcript:
            return None
        reply = _openai().chat.completions.create(
            model=config.REWRITE_MODEL,
            messages=[
                {"role": "system", "content": instructions(state["title"], state["author"])},
                {"role": "user", "content": transcript},
            ],
            max_tokens=120,
            temperature=0,
        )
        lines = [" ".join(line.split()).strip("\"'«» ") for line in (reply.choices[0].message.content or "").splitlines()]
        queries = [q for q in lines if q][:2]
        logger.debug(f"[alwaraq-voice] rewrite {book_id}: {queries}")
        return queries or None

    return rewrite
