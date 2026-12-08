"""SpeechOnlyRealtimeSTTService: only speech (plus a short pre-roll) is sent to OpenAI."""

import pytest

pytest.importorskip("pipecat")  # skipped when run from the main book-api venv

from alwaraq_voice.stt import SpeechOnlyRealtimeSTTService  # noqa: E402

RATE = 24000  # the rate audio reaches run_stt at (send_sample_rate)
CHUNK = b"\x01\x00" * (RATE // 50)  # 20 ms of 16-bit mono


def _service(preroll_secs: float = 0.1) -> tuple[SpeechOnlyRealtimeSTTService, list[bytes]]:
    svc = SpeechOnlyRealtimeSTTService(api_key="sk-test", preroll_secs=preroll_secs)
    sent: list[bytes] = []

    async def record(audio: bytes) -> None:
        sent.append(audio)

    svc._send_audio = record
    return svc, sent


async def _feed(svc, chunks: int) -> None:
    for _ in range(chunks):
        async for _ in svc.run_stt(CHUNK):
            pass


@pytest.mark.asyncio
async def test_silence_is_not_sent():
    svc, sent = _service()
    await _feed(svc, 100)  # 2 s of silence
    assert sent == []
    assert svc.sent_audio_secs == 0


@pytest.mark.asyncio
async def test_speech_start_sends_only_the_preroll_then_streams():
    svc, sent = _service(preroll_secs=0.1)
    await _feed(svc, 100)  # 2 s before speech
    await svc._on_speech_started()
    # only ~0.1 s of the 2 s held back goes out with the start of speech
    assert len(sent) == 1 and 0.1 <= len(sent[0]) / (RATE * 2) < 0.1 + 0.02
    await _feed(svc, 50)  # 1 s of speech, streamed live
    assert len(sent) == 51
    assert svc.sent_audio_secs == pytest.approx(1.1, abs=0.03)


@pytest.mark.asyncio
async def test_stop_closes_the_gate_and_next_speech_starts_fresh():
    svc, sent = _service(preroll_secs=0.1)
    await svc._on_speech_started()
    await _feed(svc, 25)
    svc._on_speech_stopped()
    before = len(sent)
    await _feed(svc, 200)  # 4 s while the bot talks: held, not sent
    assert len(sent) == before
    await svc._on_speech_started()
    assert len(sent[-1]) / (RATE * 2) == pytest.approx(0.1, abs=0.02)


@pytest.mark.asyncio
async def test_repeated_start_does_not_resend_preroll():
    svc, sent = _service()
    await _feed(svc, 10)
    await svc._on_speech_started()
    await svc._on_speech_started()
    assert len(sent) == 1
