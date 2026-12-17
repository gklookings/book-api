"""
One voice call about one book.

The pipeline itself is `voice_core.call.run_call`; this fills in what is
Alwaraq's: the book, its prompts, the passages search and the settings.
"""

from dataclasses import dataclass

from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from alwaraq_voice import book_search, config, prompts, query_rewrite
from alwaraq_voice.book_context import BookContextInjector
from voice_core.call import STOP_SPEAKING, CallSpec, VoiceSettings
from voice_core.call import run_call as _run_core_call

__all__ = ["STOP_SPEAKING", "CallSettings", "run_call"]


@dataclass(frozen=True)
class CallSettings:
    session_id: str
    book_id: str
    title: str | None
    author: str | None
    language: str  # "ar" | "en" | "auto"
    # False: no spoken greeting; the bot stays silent until the listener speaks.
    greeting: bool = True


def voice_settings() -> VoiceSettings:
    return VoiceSettings(
        openai_api_key=config.OPENAI_API_KEY,
        llm_model=config.LLM_MODEL,
        llm_max_tokens=config.LLM_MAX_TOKENS,
        llm_reasoning_effort=config.LLM_REASONING_EFFORT,
        stt_model=config.STT_MODEL,
        stt_preroll_secs=config.STT_PREROLL_SECS,
        tts_model=config.TTS_MODEL,
        tts_voice=config.TTS_VOICE,
        tts_instructions=config.TTS_INSTRUCTIONS,
        idle_timeout_secs=config.IDLE_TIMEOUT_SECS,
    )


def call_spec(call: CallSettings) -> CallSpec:
    return CallSpec(
        session_id=call.session_id,
        language=call.language,
        greeting=call.greeting,
        settings=voice_settings(),
        system_instruction=prompts.system_instruction(
            call.title, call.author, call.book_id, call.language, greeting=call.greeting
        ),
        greeting_instruction=prompts.greeting_instruction(call.title, call.author, call.book_id),
        session_message={
            "type": "session",
            "sessionId": call.session_id,
            "bookId": call.book_id,
            "title": call.title,
            "author": call.author,
            "greeting": call.greeting,
        },
        make_context_injector=lambda on_search: BookContextInjector(
            call.book_id,
            on_search=on_search,
            rewrite=(query_rewrite.make_rewriter(call.title or None, call.author or None, call.book_id)
                     if config.QUERY_REWRITE else None),
        ),
        search_event="book-search",
        log_tag="[alwaraq-voice]",
        log_extra={"book": call.book_id},
        # Warm the book's rows in the database while the greeting is spoken.
        prewarm=lambda: book_search.prewarm(call.book_id, call.title),
    )


async def run_call(connection: SmallWebRTCConnection, call: CallSettings) -> None:
    await _run_core_call(connection, call_spec(call))
