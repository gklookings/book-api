"""One voice call with al-Mutanabbi about the Dairalaqool diaries (pipeline: `voice_core.call`)."""

from dataclasses import dataclass

from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from dairalaqool_voice import config, prompts, search
from voice_core.call import CallSpec, VoiceSettings
from voice_core.call import run_call as _run_core_call
from voice_core.context import KnowledgeContextInjector


@dataclass(frozen=True)
class CallSettings:
    session_id: str
    language: str  # "ar" | "en" | "auto"
    # False: no spoken greeting; the bot stays silent until the listener speaks.
    greeting: bool = True


def voice_settings() -> VoiceSettings:
    return VoiceSettings(
        openai_api_key=config.OPENAI_API_KEY,
        llm_model=config.LLM_MODEL,
        llm_max_tokens=config.LLM_MAX_TOKENS,
        stt_model=config.STT_MODEL,
        stt_preroll_secs=config.STT_PREROLL_SECS,
        tts_model=config.TTS_MODEL,
        tts_voice=config.TTS_VOICE,
        tts_instructions=config.TTS_INSTRUCTIONS,
        idle_timeout_secs=config.IDLE_TIMEOUT_SECS,
    )


def context_injector(on_search=None, *, search_fn=None) -> KnowledgeContextInjector:
    return KnowledgeContextInjector(
        search_fn or (lambda query: search.search(query)),
        passages_message=prompts.passages_message,
        previous_turns=config.SEARCH_PREVIOUS_TURNS,
        max_history=config.MAX_HISTORY_MESSAGES,
        label="[dairalaqool-voice] diaries",
        on_search=on_search,
    )


def call_spec(call: CallSettings) -> CallSpec:
    return CallSpec(
        session_id=call.session_id,
        language=call.language,
        greeting=call.greeting,
        settings=voice_settings(),
        system_instruction=prompts.system_instruction(call.language, greeting=call.greeting),
        greeting_instruction=prompts.greeting_instruction(),
        session_message={
            "type": "session",
            "sessionId": call.session_id,
            "title": config.TITLE,
            "narrator": config.NARRATOR,
            "greeting": call.greeting,
        },
        make_context_injector=context_injector,
        search_event="search",
        log_tag="[dairalaqool-voice]",
    )


async def run_call(connection: SmallWebRTCConnection, call: CallSettings) -> None:
    await _run_core_call(connection, call_spec(call))
