"""
Speech-to-text that only sends the listener's speech to OpenAI.

Pipecat's OpenAIRealtimeSTTService streams every microphone frame, and on each
end of speech it commits (and OpenAI transcribes and bills) everything sent
since the last commit, including the silence while the bot was talking. In a
test call 3 s of speech was billed as 34 s of audio.

This subclass holds audio back while nobody speaks, keeping only the last
`preroll_secs` of it. When the VAD reports that the listener started speaking it
sends that pre-roll (the VAD confirms speech ~0.2 s after it begins, and the
event reaches this service a little later still, so the first word would
otherwise be clipped), then streams live until the listener stops. The parent
class commits the buffer at that point, exactly as before.
"""

from collections import deque

from pipecat.frames.frames import Frame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.stt import OpenAIRealtimeSTTService

_BYTES_PER_SAMPLE = 2  # 16-bit mono PCM


class SpeechOnlyRealtimeSTTService(OpenAIRealtimeSTTService):
    def __init__(self, *, preroll_secs: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self._preroll_secs = preroll_secs
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._speaking = False
        self._sent_bytes = 0

    @property
    def sent_audio_secs(self) -> float:
        """Seconds of audio actually sent to OpenAI in this call (what transcription is billed on)."""
        return self._sent_bytes / (self.send_sample_rate * _BYTES_PER_SAMPLE)

    def _preroll_limit(self) -> int:
        return int(self.send_sample_rate * _BYTES_PER_SAMPLE * self._preroll_secs)

    def _hold(self, audio: bytes) -> None:
        self._preroll.append(audio)
        self._preroll_bytes += len(audio)
        limit = self._preroll_limit()
        while self._preroll and self._preroll_bytes - len(self._preroll[0]) >= limit:
            self._preroll_bytes -= len(self._preroll.popleft())

    async def _send(self, audio: bytes) -> None:
        if audio:
            self._sent_bytes += len(audio)
            await self._send_audio(audio)

    async def _on_speech_started(self) -> None:
        if self._speaking:
            return
        self._speaking = True
        held = b"".join(self._preroll)
        self._preroll.clear()
        self._preroll_bytes = 0
        await self._send(held)

    def _on_speech_stopped(self) -> None:
        self._speaking = False

    async def run_stt(self, audio: bytes):
        if self._speaking:
            await self._send(audio)
        else:
            self._hold(audio)
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # Open the gate before the parent sees the frame, so the pre-roll goes
        # out ahead of anything the parent does for the start of speech.
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self._on_speech_started()
        await super().process_frame(frame, direction)
        # The parent has committed the buffer by now; stop sending.
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._on_speech_stopped()
