"""
One voice call about one book.

    WebRTC in -> OpenAI streaming STT -> user context -> book passages -> OpenAI LLM (streamed)
        -> OpenAI streaming TTS (sentence by sentence) -> WebRTC out -> assistant context

Silero VAD decides when the listener has stopped speaking; speaking over the bot
interrupts it. Transcripts reach the client over the RTVI data channel
(user-transcription / bot-output events), alongside our own server messages.
"""

import asyncio
from dataclasses import dataclass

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
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from alwaraq_voice import book_search, config, prompts
from alwaraq_voice.book_context import BookContextInjector
from alwaraq_voice.stt import SpeechOnlyRealtimeSTTService

# Client -> server RTVI message that stops the bot mid-answer ("Stop narrator" button).
STOP_SPEAKING = "stop-speaking"

_LANGUAGES = {"ar": Language.AR, "en": Language.EN}


@dataclass(frozen=True)
class CallSettings:
    session_id: str
    book_id: str
    title: str | None
    author: str | None
    language: str  # "ar" | "en" | "auto"
    # False: no spoken greeting; the bot stays silent until the listener speaks.
    greeting: bool = True


def _stt(language: str) -> SpeechOnlyRealtimeSTTService:
    settings = OpenAIRealtimeSTTService.Settings(
        language=_LANGUAGES.get(language),  # None = the model detects the language
        noise_reduction="near_field",
    )
    if config.STT_MODEL:
        settings.model = config.STT_MODEL
    return SpeechOnlyRealtimeSTTService(
        api_key=config.OPENAI_API_KEY, settings=settings, preroll_secs=config.STT_PREROLL_SECS
    )


def _tts() -> OpenAIRealtimeTTSService:
    settings = OpenAIRealtimeTTSService.Settings(
        voice=config.TTS_VOICE,
        instructions=config.TTS_INSTRUCTIONS,
    )
    if config.TTS_MODEL:
        settings.model = config.TTS_MODEL
    return OpenAIRealtimeTTSService(api_key=config.OPENAI_API_KEY, settings=settings)


def _llm(call: CallSettings) -> OpenAILLMService:
    return OpenAILLMService(
        api_key=config.OPENAI_API_KEY,
        settings=OpenAILLMService.Settings(
            model=config.LLM_MODEL,
            system_instruction=prompts.system_instruction(
                call.title, call.author, call.book_id, call.language, greeting=call.greeting
            ),
            temperature=0.3,
            max_tokens=config.LLM_MAX_TOKENS,
        ),
    )


async def run_call(connection: SmallWebRTCConnection, call: CallSettings) -> None:
    log = logger.bind(session=call.session_id, book=call.book_id)
    log.info(f"[alwaraq-voice] call started (language={call.language}, greeting={call.greeting})")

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

    async def on_search(query: str, passages, elapsed: float) -> None:
        if worker is not None:
            await worker.rtvi.send_server_message(
                {
                    "type": "book-search",
                    "passages": len(passages),
                    "ms": round(elapsed * 1000),
                }
            )

    stt = _stt(call.language)
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            BookContextInjector(call.book_id, on_search=on_search),
            _llm(call),
            _tts(),
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=config.IDLE_TIMEOUT_SECS,
        # If STT, the LLM or TTS stops working for good (bad key, no credit,
        # provider outage), end the call instead of leaving the listener in
        # silence. The server then hangs up the WebRTC connection.
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=False)

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        await rtvi.send_server_message(
            {
                "type": "session",
                "sessionId": call.session_id,
                "bookId": call.book_id,
                "title": call.title,
                "author": call.author,
                "greeting": call.greeting,
            }
        )
        if not call.greeting:
            # The listener speaks first. VAD, STT and interruptions already run
            # from the start of the pipeline, so the first question is heard
            # and answered like any other turn.
            return
        context.add_message(
            {"role": "developer", "content": prompts.greeting_instruction(call.title, call.author, call.book_id)}
        )
        await worker.queue_frames([LLMRunFrame()])

    @worker.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        if message.type == STOP_SPEAKING:
            log.info("[alwaraq-voice] stop requested by the client")
            await rtvi.interrupt_bot()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        log.info("[alwaraq-voice] client disconnected")
        await runner.cancel()

    await runner.add_workers(worker)
    # Warm the book's rows in the database while the greeting is spoken.
    prewarm = asyncio.create_task(asyncio.to_thread(book_search.prewarm, call.book_id, call.title))
    try:
        await runner.run()
    finally:
        prewarm.cancel()
        log.info(f"[alwaraq-voice] call ended; speech sent to STT: {stt.sent_audio_secs:.1f}s")
