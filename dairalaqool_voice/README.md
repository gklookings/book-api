# Dairalaqool Voice

A spoken conversation with **al-Mutanabbi**, in the first person, about his diaries «يوميات دير العاقول». The listener talks; al-Mutanabbi answers aloud, in a male voice. Speech in, speech out; there is no text input.

It works like [Alwaraq Voice](../alwaraq_voice/README.md) and shares its call machinery (`voice_core/`). The difference is the knowledge: Alwaraq Voice talks about **one book** chosen per call (`bookId`). Dairalaqool Voice draws on **the whole `dairalaqool` collection** (about 700 chunks), so the client sends no id.

```
browser mic ──WebRTC──▶ OpenAI streaming STT ──▶ user turn (Silero VAD)
                                                     │
            passages from the WHOLE dairalaqool collection (in memory) ◀┘
                                                     ▼
browser speaker ◀──WebRTC── OpenAI TTS (male voice "cedar") ◀── OpenAI LLM as al-Mutanabbi (streamed)
```

It runs inside the main book-api process (`aibook`, port 6000), like Alwaraq Voice. `app/server/api.py` includes its router in a `try/except`, so the app starts as before even if this package fails to import.

## Files

| File | What it does |
|---|---|
| `routes.py` | The APIRouter at `/dairalaqool-voice`: WebRTC offer/ICE (via `voice_core.webrtc`), `/info`, `/health`, startup/shutdown |
| `bot.py` | One call: fills in the prompts, voice and search for `voice_core.call.run_call` |
| `search.py` | Holds the collection in memory, cleans it, embeds the question and ranks the passages |
| `prompts.py` | al-Mutanabbi in the first person, grounded in the diaries; greeting |
| `config.py` | Settings (`DAIRALAQOOL_VOICE_*`, see `.env.example`); the shared ones fall back to `ALWARAQ_VOICE_*` |

## Knowledge and search

- **In memory.** At startup (in the background) the collection is read once, read-only: 702 chunks, ≈1 MB of text and ≈1 MB of vectors. A question is then ranked against all of them in about a millisecond. Searching in Postgres instead scans all of `langchain_pg_embedding` (40k+ rows, no index on `collection_id`): ≈0.5 s per question.
- **Same embeddings as the text endpoint.** Questions are embedded with the process's existing `intfloat/multilingual-e5-small` (`app.langchain.shared_models`), exactly as `/diaralaqool/answer` does it. No second model is loaded.
- **Cleaning.** Chunks from the old spreadsheet still carry its columns (coordinates, dates, year and row numbers). They are removed so they are never read aloud. Chunks from the revised doc are labelled with their story's title (`«جواب المرأة قد خرج»: …`).
- **Freshness.** The copy in memory is reloaded at once after a successful `POST /diaralaqool/upload`, and every `DAIRALAQOOL_VOICE_REFRESH_SECS` (600) while it is in use. A call in progress keeps using the old copy until the new one is ready.
- `TOP_K` passages (5) per question, each at most `PASSAGE_MAX_CHARS` (1500). The previous user turn is folded into the search, so follow-ups work.

## Persona

The bot speaks **as al-Mutanabbi**, in the first person, as the book does ("هذا أنا .... أبو الطيب المتنبي"). The rules in `prompts.py`:

- every event, name, date and verse must come from the passages it is given; otherwise it says, in character, that its diaries do not record it;
- it knows nothing after its death (354 AH) and steers modern questions back to the diaries;
- it quotes poetry only from the passages, never composes "its own" verses;
- if sincerely asked whether it is a person or a machine, it says honestly that it is a voice speaking as al-Mutanabbi from the book.

**Voice:** OpenAI `cedar`, a male voice, with instructions for a deep, dignified voice and clear fusha (`DAIRALAQOOL_VOICE_TTS_VOICE`, `DAIRALAQOOL_VOICE_TTS_INSTRUCTIONS`). Other male OpenAI voices: `ash`, `ballad`, `echo`, `onyx`, `verse`.

## API

All routes are under `/dairalaqool-voice` (`DAIRALAQOOL_VOICE_ROUTE_PREFIX`).

| Method | Path | |
|---|---|---|
| GET | `/health` | `{"ok": true, "configured": true, "activeCalls": 0, "maxCalls": 20}`. `activeCalls` counts the calls of both voice products |
| GET | `/info` | `{"title": "يوميات دير العاقول", "narrator": "أبو الطيب المتنبي", "available": true}` |
| POST | `/api/offer` | WebRTC offer, returns the answer and starts the call |
| PATCH | `/api/offer` | trickled ICE candidates: `{"pc_id", "candidates": [...]}` |

`POST /api/offer` takes the body the Pipecat SmallWebRTC browser client sends, **with no `bookId`**:

```json
{
  "sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
  "requestData": { "language": "ar", "greeting": true }
}
```

- `language`: `ar`, `en` or `auto` (default `ar`), the language the listener speaks.
- `greeting`: only a JSON `false` turns the spoken greeting off (the listener speaks first).
- Errors: `400` (no sdp), `429` (too many voice calls in the process), `503` (no OpenAI key, or the collection could not be loaded).

Over the data channel the client gets the same Pipecat RTVI events as Alwaraq Voice, plus these server messages:

- `{"type": "session", "sessionId", "title", "narrator", "greeting"}` once the client is ready;
- `{"type": "search", "passages": 5, "ms": 45}` for each question.

The client sends `stop-speaking` to cut the bot off.

**Frontend:** the al-Mutanabbi React website (a separate project from the Alwaraq site), with the Pipecat browser client (`@pipecat-ai/client-js` + `@pipecat-ai/small-webrtc-transport`). The full brief is in [DAIRALAQOOL_VOICE_FE_PROMPT.md](../DAIRALAQOOL_VOICE_FE_PROMPT.md). **Mobile:** the al-Mutanabbi React Native CLI app, with `@pipecat-ai/react-native-small-webrtc-transport`; brief in [DAIRALAQOOL_VOICE_RN_PROMPT.md](../DAIRALAQOOL_VOICE_RN_PROMPT.md). The browser calls `https://evai.in/dairalaqool-voice` from that site's own domain, so check CORS for that origin.

## Run and test locally

Nothing separate to start: run the book-api as usual (`venv/bin/python main.py`). The log shows `[dairalaqool-voice] loaded 702 passages ...` and `[dairalaqool-voice] ready` a few seconds after start.

```bash
venv/bin/python -m pytest alwaraq_voice/tests dairalaqool_voice/tests -q
# A real, paid call (≈ $0.02). The book id argument is ignored here, so pass "-":
venv/bin/python alwaraq_voice/tests/e2e_call.py http://127.0.0.1:6000/dairalaqool-voice - ar true q_ar.wav
```

## Deploy

It deploys with the rest of the book-api: `git pull && pm2 restart aibook`. Then check `curl -s https://evai.in/dairalaqool-voice/info` (`"available": true`).

Nothing else is needed on a server that already runs Alwaraq Voice: Pipecat is installed, UDP is open in the Lightsail firewall, and Apache already sends `https://evai.in/*` to aibook. Memory: about +2 MB (the collection), plus 10–20 MB per active call, as with Alwaraq calls, under the same shared cap. Settings fall back to `ALWARAQ_VOICE_*` and the book-api `.env`, so no new env vars are required.

## Before production

The same points as Alwaraq Voice apply (TURN server for UDP-blocking networks, server-side access control, keyword matching for names). In addition:

- Listen to a few real answers in Arabic to tune `TTS_INSTRUCTIONS` and the persona, and check that al-Mutanabbi stays grounded when asked things the diaries do not cover.
