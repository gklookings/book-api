"""
Manual end-to-end check of a voice call with a real WebRTC client (aiortc), mainly
for the `greeting` flag. Not collected by pytest; it makes a real, paid call.

usage: venv/bin/python alwaraq_voice/tests/e2e_call.py <base_url> <book_id> <language> <greeting: true|false|omit> <question.wav>
  e.g. venv/bin/python alwaraq_voice/tests/e2e_call.py http://127.0.0.1:6000/alwaraq-voice 331 ar false q_ar.wav

The question must be a 48 kHz mono 16-bit WAV. On macOS:
  say -v Majed -o q_ar.aiff "من بنى الكعبة؟" && afconvert -f WAVE -d LEI16@48000 -c 1 q_ar.aiff q_ar.wav
  say -v Samantha -o q_en.aiff "Who built the Kaaba?" && afconvert -f WAVE -d LEI16@48000 -c 1 q_en.aiff q_en.wav

- Sends the offer with requestData, then `client-ready` over the RTVI data channel.
- greeting=false: waits QUIET_SECS after bot-ready and checks the bot said nothing, then speaks.
- otherwise: waits for the greeting to finish, then speaks.
- Prints the event timeline and a PASS/FAIL line; exits 1 on FAIL.
"""

import asyncio
import fractions
import json
import sys
import time
import uuid
import wave

import aiohttp
import av
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription

RATE = 48000
FRAME = 960  # 20 ms
QUIET_SECS = 6.0
ANSWER_TIMEOUT = 40.0


class SpeakerTrack(MediaStreamTrack):
    """Mic stand-in: silence, plus whatever PCM is queued with say()."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._pending = np.zeros(0, dtype=np.int16)
        self._pts = 0
        self._start = None

    def say(self, pcm: np.ndarray):
        self._pending = np.concatenate([self._pending, pcm])

    async def recv(self):
        if self._start is None:
            self._start = time.time()
        wait = self._start + self._pts / RATE - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        chunk, self._pending = self._pending[:FRAME], self._pending[FRAME:]
        if len(chunk) < FRAME:
            chunk = np.concatenate([chunk, np.zeros(FRAME - len(chunk), dtype=np.int16)])
        frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        self._pts += FRAME
        return frame


def load_wav(path: str) -> np.ndarray:
    with wave.open(path) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


async def main(base, book_id, language, greeting_arg, wav_path):
    t0 = time.time()
    events: list[tuple[float, str, str]] = []
    got = {k: asyncio.Event() for k in ("ready", "bot_stopped", "user_final")}
    bot_text: list[str] = []
    user_text: list[str] = []
    session_msg = {}

    def log(kind, detail=""):
        events.append((time.time() - t0, kind, detail))
        print(f"  {time.time() - t0:6.2f}s  {kind:28s} {detail}", flush=True)

    pc = RTCPeerConnection()
    track = SpeakerTrack()
    pc.addTrack(track)
    pc.addTransceiver("video", direction="recvonly")
    dc = pc.createDataChannel("chat", ordered=True)

    @pc.on("track")
    def on_track(remote):
        async def drain():
            try:
                while True:
                    await remote.recv()
            except Exception:
                pass

        asyncio.ensure_future(drain())

    @dc.on("message")
    def on_message(raw):
        if isinstance(raw, str) and raw.startswith("ping"):
            return
        msg = json.loads(raw)
        if msg.get("label") != "rtvi-ai":
            return
        t, data = msg.get("type"), msg.get("data") or {}
        if t == "bot-ready":
            log(t)
            got["ready"].set()
        elif t in ("bot-started-speaking", "user-started-speaking", "user-stopped-speaking"):
            log(t)
        elif t == "bot-stopped-speaking":
            log(t)
            got["bot_stopped"].set()
        elif t == "user-transcription":
            if data.get("final"):
                log("user-transcription (final)", data.get("text", ""))
                user_text.append(data.get("text", ""))
                got["user_final"].set()
        elif t in ("bot-output", "bot-transcription"):
            if t == "bot-output" and data.get("spoken") is False:
                return
            if t == "bot-output":
                bot_text.append(data.get("text", ""))
        elif t == "server-message":
            log("server-message", json.dumps(data, ensure_ascii=False))
            if data.get("type") == "session":
                session_msg.update(data)
        elif t == "error":
            log("error", json.dumps(data, ensure_ascii=False))

    async def pinger():
        while True:
            await asyncio.sleep(1)
            if dc.readyState == "open":
                dc.send(f"ping: {int(time.time() * 1000)}")

    @dc.on("open")
    def on_open():
        dc.send(json.dumps({
            "label": "rtvi-ai", "type": "client-ready", "id": str(uuid.uuid4()),
            "data": {"version": "2.4.0", "about": {"library": "greeting-e2e"}},
        }))
        asyncio.ensure_future(pinger())

    request_data = {"bookId": book_id, "language": language, "title": "", "author": ""}
    if greeting_arg != "omit":
        request_data["greeting"] = {"true": True, "false": False}.get(greeting_arg, greeting_arg)

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as http:
        async with http.post(f"{base}/api/offer", json={
            "sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
            "pc_id": None, "restart_pc": False, "requestData": request_data,
        }) as r:
            assert r.status == 200, f"offer -> {r.status} {await r.text()}"
            answer = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    print(f"requestData={json.dumps(request_data, ensure_ascii=False)}  pc_id={answer['pc_id']}")

    failures = []
    try:
        await asyncio.wait_for(got["ready"].wait(), 20)
        expect_greeting = request_data.get("greeting") is not False

        if expect_greeting:
            await asyncio.wait_for(got["bot_stopped"].wait(), 30)
            greeting_text = "".join(bot_text)
            print(f"  greeting: {greeting_text!r}")
            if not greeting_text:
                failures.append("no greeting text")
            await asyncio.sleep(1.0)
        else:
            await asyncio.sleep(QUIET_SECS)
            if any(k == "bot-started-speaking" for _, k, _ in events) or bot_text:
                failures.append("bot spoke before the user did")
            else:
                print(f"  ok: no bot-started-speaking in {QUIET_SECS:.0f}s after bot-ready")
        if session_msg.get("greeting") is not expect_greeting:
            failures.append(f"session.greeting={session_msg.get('greeting')!r}, expected {expect_greeting}")

        bot_text.clear()
        got["bot_stopped"].clear()
        log("client speaks question", wav_path.rsplit("/", 1)[-1])
        asked_at = time.time()
        track.say(load_wav(wav_path))
        await asyncio.wait_for(got["user_final"].wait(), ANSWER_TIMEOUT)
        await asyncio.wait_for(got["bot_stopped"].wait(), ANSWER_TIMEOUT)
        first_bot = next((t for t, k, _ in events if k == "bot-started-speaking" and t + t0 > asked_at), None)
        answer_text = "".join(bot_text)
        print(f"  answer: {answer_text!r}")
        if first_bot is not None:
            print(f"  first answer audio {first_bot - (asked_at - t0):.2f}s after the question started")
        if not answer_text:
            failures.append("no answer text")
    except asyncio.TimeoutError:
        failures.append("timed out waiting for an event")
    finally:
        await pc.close()

    await asyncio.sleep(3)
    async with aiohttp.ClientSession() as http:
        async with http.get(f"{base}/health") as r:
            health = await r.json()
    print(f"  health after close: {health}")
    if health.get("activeCalls") != 0:
        failures.append(f"activeCalls={health.get('activeCalls')} after close")

    print(("PASS" if not failures else "FAIL: " + "; ".join(failures)), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(*sys.argv[1:6])))
