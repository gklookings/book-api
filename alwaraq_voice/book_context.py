"""
Puts passages from the book in front of the LLM for every question.

The work is done by `voice_core.context.KnowledgeContextInjector`; this binds it
to one book and to Alwaraq Voice's prompts and settings.
"""

from collections.abc import Awaitable, Callable

from alwaraq_voice import book_search, config, prompts
from voice_core import context as _core
from voice_core.passages import Passage

SearchFn = Callable[[str, str], list[Passage]]

message_text = _core.message_text
search_text = _core.search_text


def build_messages(messages: list, passages: list[Passage], max_history: int) -> list:
    """Recent history + a passages message placed just before the latest user message."""
    return _core.build_messages(messages, prompts.passages_message(passages), max_history)


class BookContextInjector(_core.KnowledgeContextInjector):
    def __init__(
        self,
        book_id: str,
        *,
        search: SearchFn | None = None,
        on_search: Callable[[str, list[Passage], float], Awaitable[None]] | None = None,
        rewrite=None,
        **kwargs,
    ):
        book_search_fn = search or (lambda book_id, query: book_search.search(book_id, query))
        super().__init__(
            lambda query: book_search_fn(book_id, query),
            passages_message=prompts.passages_message,
            previous_turns=config.SEARCH_PREVIOUS_TURNS,
            max_history=config.MAX_HISTORY_MESSAGES,
            label=f"[alwaraq-voice] book {book_id}",
            on_search=on_search,
            rewrite=rewrite,
            search_many=(lambda queries: book_search.search_many(book_id, queries)) if rewrite else None,
            rewrite_timeout=config.REWRITE_TIMEOUT_S,
            **kwargs,
        )
