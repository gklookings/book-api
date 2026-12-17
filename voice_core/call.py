"""
One voice call.

    WebRTC in -> OpenAI streaming STT -> user context -> passages -> OpenAI LLM (streamed)
        -> OpenAI streaming TTS (sentence by sentence) -> WebRTC out -> assistant context

Silero VAD decides when the listener has stopped speaking; speaking over the bot
interrupts it. Transcripts reach the client over the RTVI data channel
(user-transcription / bot-output events), alongside the product's own server
messages. What is specific to a product (prompts, search, settings, the
`session` message) comes in a CallSpec.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from voice_core.passages import Passage
from voice_core.stt import SpeechOnlyRealtimeSTTService

# Client -> server RTVI message that stops the bot mid-answer ("Stop narrator" button).
STOP_SPEAKING = "stop-speaking"

_LANGUAGES = {"ar": Language.AR, "en": Language.EN}

OnSearch = Callable[[str, list[Passage], float], Awaitable[None]]


@dataclass(frozen=True)
class VoiceSettings:
    """The models and voice for a call, from the product's config."""

    openai_api_key: str
    llm_model: str
    llm_max_tokens: int
    stt_model: str  # empty = Pipecat's default
    stt_preroll_secs: float
    tts_model: str  # empty = Pipecat's default
    tts_voice: str
    tts_instructions: str
    idle_timeout_secs: int
    llm_temperature: float = 0.3
    # Reasoning models (gpt-5*, o*): how long they think before answering. "none"
    # starts speaking soonest. Empty = not sent. Ignored for other models.
    llm_reasoning_effort: str = "none"


@dataclass(frozen=True)
class CallSpec:
    session_id: str
    language: str  # "ar" | "en" | "auto"
    greeting: bool  # False: the bot stays silent until the listener speaks
    settings: VoiceSettings
    system_instruction: str
    greeting_instruction: str
    # Sent as an RTVI server message once the client is ready.
    session_message: dict
    # Builds the processor that adds passages before each answer; it is given
    # the callback that reports each search to the client.
    make_context_injector: Callable[[OnSearch], FrameProcessor]
    # The `type` of the server message sent after each search.
    search_event: str
    log_tag: str  # e.g. "[alwaraq-voice]"
    log_extra: dict = field(default_factory=dict)  # bound to every log line of the call
    # Run in a thread when the call starts (e.g. warm the database cache).
    prewarm: Callable[[], None] | None = None


def _stt(spec: CallSpec) -> SpeechOnlyRealtimeSTTService:
    s = spec.settings
    settings = OpenAIRealtimeSTTService.Settings(
        language=_LANGUAGES.get(spec.language),  # None = the model detects the language
        noise_reduction="near_field",
    )
    if s.stt_model:
        settings.model = s.stt_model
    return SpeechOnlyRealtimeSTTService(
        api_key=s.openai_api_key, settings=settings, preroll_secs=s.stt_preroll_secs
    )


def _tts(spec: CallSpec) -> OpenAIRealtimeTTSService:
    s = spec.settings
    settings = OpenAIRealtimeTTSService.Settings(voice=s.tts_voice, instructions=s.tts_instructions)
    if s.tts_model:
        settings.model = s.tts_model
    return OpenAIRealtimeTTSService(api_key=s.openai_api_key, settings=settings)


def is_reasoning_model(model: str) -> bool:
    """gpt-5*, gpt-6* and o-series: max_completion_tokens instead of max_tokens, and a reasoning effort."""
    m = (model or "").lower()
    return m.startswith(("gpt-5", "gpt-6")) or (len(m) > 1 and m[0] == "o" and m[1].isdigit())


def _llm(spec: CallSpec) -> OpenAILLMService:
    s = spec.settings
    if is_reasoning_model(s.llm_model):
        settings = OpenAILLMService.Settings(
            model=s.llm_model,
            system_instruction=spec.system_instruction,
            temperature=s.llm_temperature,
            max_completion_tokens=s.llm_max_tokens,  # these models reject max_tokens
            extra={"reasoning_effort": s.llm_reasoning_effort} if s.llm_reasoning_effort else {},
        )
    else:
        settings = OpenAILLMService.Settings(
            model=s.llm_model,
            system_instruction=spec.system_instruction,
            temperature=s.llm_temperature,
            max_tokens=s.llm_max_tokens,
        )
    return OpenAILLMService(api_key=s.openai_api_key, settings=settings)


async def run_call(connection: SmallWebRTCConnection, spec: CallSpec) -> None:
    tag = spec.log_tag
    log = logger.bind(session=spec.session_id, **spec.log_extra)
    log.info(f"{tag} call started (language={spec.language}, greeting={spec.greeting})")

    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    worker: PipelineWorker | None = None

    async def on_search(query: str, passages: list[Passage], elapsed: float) -> None:
        if worker is not None:
            await worker.rtvi.send_server_message(
                {"type": spec.search_event, "passages": len(passages), "ms": round(elapsed * 1000)}
            )

    stt = _stt(spec)
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            spec.make_context_injector(on_search),
            _llm(spec),
            _tts(spec),
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=spec.settings.idle_timeout_secs,
        # If STT, the LLM or TTS stops working for good (bad key, no credit,
        # provider outage), end the call instead of leaving the listener in
        # silence. The server then hangs up the WebRTC connection.
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=False)

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        await rtvi.send_server_message(spec.session_message)
        if not spec.greeting:
            # The listener speaks first. VAD, STT and interruptions already run
            # from the start of the pipeline, so the first question is heard
            # and answered like any other turn.
            return
        context.add_message({"role": "developer", "content": spec.greeting_instruction})
        await worker.queue_frames([LLMRunFrame()])

    @worker.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        if message.type == STOP_SPEAKING:
            log.info(f"{tag} stop requested by the client")
            await rtvi.interrupt_bot()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        log.info(f"{tag} client disconnected")
        await runner.cancel()

    await runner.add_workers(worker)
    # E.g. warm the database cache while the greeting is spoken.
    prewarm = asyncio.create_task(asyncio.to_thread(spec.prewarm)) if spec.prewarm else None
    try:
        await runner.run()
    finally:
        if prewarm:
            prewarm.cancel()
        log.info(f"{tag} call ended; speech sent to STT: {stt.sent_audio_secs:.1f}s")
