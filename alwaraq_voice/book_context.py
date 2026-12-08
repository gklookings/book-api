"""
Puts passages from the book in front of the LLM for every question.

Sits between the user context aggregator and the LLM. For each LLMContextFrame
that ends with a user message it searches the book and sends the LLM a COPY of
the context: recent history, then the passages, then the question. The stored
conversation is never changed, so passages from earlier turns do not pile up in
it (Pipecat's own speculative inference works on a copy the same way).
"""

import asyncio
import time
from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from alwaraq_voice import book_search, config, prompts
from alwaraq_voice.book_search import Passage

SearchFn = Callable[[str, str], list[Passage]]


def message_text(message) -> str:
    """The plain text of a context message (string content or text parts)."""
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _is_user(message) -> bool:
    return isinstance(message, dict) and message.get("role") == "user"


def search_text(messages: list, previous_turns: int) -> str:
    """The latest user message, preceded by up to `previous_turns` earlier user messages."""
    user_texts = [message_text(m).strip() for m in messages if _is_user(m)]
    user_texts = [t for t in user_texts if t]
    return "\n".join(user_texts[-(previous_turns + 1):])


def build_messages(messages: list, passages: list[Passage], max_history: int) -> list:
    """Recent history + a passages message placed just before the latest user message."""
    history, question = list(messages[:-1]), messages[-1]
    if max_history > 0:
        history = history[-max_history:]
    note = {"role": "developer", "content": prompts.passages_message(passages)}
    return [*history, note, question]


class BookContextInjector(FrameProcessor):
    def __init__(
        self,
        book_id: str,
        *,
        search: SearchFn | None = None,
        on_search: Callable[[str, list[Passage], float], Awaitable[None]] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._book_id = book_id
        self._search = search or (lambda book_id, query: book_search.search(book_id, query))
        self._on_search = on_search
        # The last search, reused when a speculative inference and the confirmed
        # turn ask the same thing.
        self._last: tuple[str, list[Passage]] | None = None

    async def _passages_for(self, query: str) -> list[Passage]:
        if self._last and self._last[0] == query:
            return self._last[1]
        started = time.perf_counter()
        try:
            passages = await asyncio.to_thread(self._search, self._book_id, query)
        except Exception as e:
            logger.error(f"[alwaraq-voice] book search failed for {self._book_id}: {e}")
            passages = []
        elapsed = time.perf_counter() - started
        logger.info(f"[alwaraq-voice] book {self._book_id}: {len(passages)} passages in {elapsed:.2f}s")
        self._last = (query, passages)
        if self._on_search:
            await self._on_search(query, passages, elapsed)
        return passages

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if not isinstance(frame, LLMContextFrame) or direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        messages = list(frame.context.get_messages())
        if not messages or not _is_user(messages[-1]):
            # e.g. the greeting, run from a developer instruction: nothing to look up.
            await self.push_frame(frame, direction)
            return

        query = search_text(messages, config.SEARCH_PREVIOUS_TURNS)
        passages = await self._passages_for(query)
        context = LLMContext(
            messages=build_messages(messages, passages, config.MAX_HISTORY_MESSAGES),
            tools=frame.context.tools,
            tool_choice=frame.context.tool_choice,
        )
        await self.push_frame(LLMContextFrame(context=context, speculation=frame.speculation), direction)
