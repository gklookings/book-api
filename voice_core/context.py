"""
Puts passages from the knowledge source in front of the LLM for every question.

Sits between the user context aggregator and the LLM. For each LLMContextFrame
that ends with a user message it runs the search and sends the LLM a COPY of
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

from voice_core.passages import Passage

SearchFn = Callable[[str], list[Passage]]
OnSearch = Callable[[str, list[Passage], float], Awaitable[None]]
# messages -> standalone search queries (or None to search the plain text only)
RewriteFn = Callable[[list], "list[str] | str | None"]
# several wordings of one question -> passages (searched together, merged)
SearchManyFn = Callable[[list[str]], list[Passage]]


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


def is_user(message) -> bool:
    return isinstance(message, dict) and message.get("role") == "user"


def last_assistant_text(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            return message_text(m).strip()
    return ""


def search_text(messages: list, previous_turns: int) -> str:
    """The latest user message, preceded by up to `previous_turns` earlier user messages."""
    user_texts = [message_text(m).strip() for m in messages if is_user(m)]
    user_texts = [t for t in user_texts if t]
    return "\n".join(user_texts[-(previous_turns + 1):])


def build_messages(messages: list, note: str, max_history: int) -> list:
    """Recent history + the passages `note` placed just before the latest user message."""
    history, question = list(messages[:-1]), messages[-1]
    if max_history > 0:
        history = history[-max_history:]
    return [*history, {"role": "developer", "content": note}, question]


class KnowledgeContextInjector(FrameProcessor):
    def __init__(
        self,
        search: SearchFn,
        *,
        passages_message: Callable[[list[Passage]], str],
        previous_turns: int,
        max_history: int,
        label: str,
        on_search: OnSearch | None = None,
        rewrite: RewriteFn | None = None,
        rewrite_timeout: float = 2.0,
        search_many: SearchManyFn | None = None,
        **kwargs,
    ):
        """
        `label` prefixes the log lines, e.g. "[alwaraq-voice] book 603".
        `previous_turns`: earlier user turns folded into the search text.
        `max_history`: conversation messages sent to the LLM.
        `rewrite`: optional; turns the conversation into standalone search queries
        (follow-ups such as "yes" or "those tribes", misheard names). If it fails, returns
        nothing or takes longer than `rewrite_timeout` seconds, the plain search text is used.
        `search_many`: searches the plain text and the rewrites together (merged); without it,
        only the first rewrite is searched.
        """
        super().__init__(**kwargs)
        self._search = search
        self._passages_message = passages_message
        self._previous_turns = previous_turns
        self._max_history = max_history
        self._label = label
        self._on_search = on_search
        # The last search, reused when a speculative inference and the confirmed
        # turn ask the same thing.
        self._last: tuple[str, list[Passage]] | None = None
        self._rewrite = rewrite
        self._rewrite_timeout = rewrite_timeout
        self._search_many = search_many
        self._last_rewrite: tuple[tuple[str, str], list[str]] | None = None

    async def _queries_for(self, messages: list, plain: str) -> list[str]:
        """The wordings to search: the plain text first, then the rewrites (if any)."""
        if self._rewrite is None:
            return [plain]
        key = (plain, last_assistant_text(messages))
        if self._last_rewrite and self._last_rewrite[0] == key:
            return self._last_rewrite[1]
        started = time.perf_counter()
        try:
            rewritten = await asyncio.wait_for(asyncio.to_thread(self._rewrite, messages), self._rewrite_timeout)
        except Exception as e:  # slow or failing rewrite: search with what was said
            logger.warning(f"{self._label}: query rewrite failed ({type(e).__name__}); using the plain text")
            rewritten = None
        if isinstance(rewritten, str):
            rewritten = [rewritten]
        rewritten = [q.strip() for q in (rewritten or []) if q and q.strip()]
        queries = [plain, *rewritten] if self._search_many else (rewritten[:1] or [plain])
        logger.info(f"{self._label}: search wordings in {time.perf_counter() - started:.2f}s: {queries}")
        self._last_rewrite = (key, queries)
        return queries

    async def _passages_for(self, queries: list[str]) -> list[Passage]:
        query = "\n".join(queries)
        if self._last and self._last[0] == query:
            return self._last[1]
        started = time.perf_counter()
        try:
            if len(queries) > 1 and self._search_many:
                passages = await asyncio.to_thread(self._search_many, queries)
            else:
                passages = await asyncio.to_thread(self._search, queries[0])
        except Exception as e:
            logger.error(f"{self._label}: search failed: {e}")
            passages = []
        elapsed = time.perf_counter() - started
        logger.info(f"{self._label}: {len(passages)} passages in {elapsed:.2f}s")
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
        if not messages or not is_user(messages[-1]):
            # e.g. the greeting, run from a developer instruction: nothing to look up.
            await self.push_frame(frame, direction)
            return

        queries = await self._queries_for(messages, search_text(messages, self._previous_turns))
        passages = await self._passages_for(queries)
        context = LLMContext(
            messages=build_messages(messages, self._passages_message(passages), self._max_history),
            tools=frame.context.tools,
            tool_choice=frame.context.tool_choice,
        )
        await self.push_frame(LLMContextFrame(context=context, speculation=frame.speculation), direction)
