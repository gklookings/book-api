# Alwaraq Voice (prototype)

A spoken conversation about **one book**: the listener talks, the assistant answers aloud. Speech in, speech out; there is no text input.

It is a separate service from the main book-api. It has its own virtualenv, process, port and database pool. It imports nothing from `app/` and does not change any existing module, including Ask Alwaraq v2. It only **reads** the shared `books` table (the per-book chunks and embeddings behind `/chromadb/answer`) and, for the title and author, `alwaraq_books`.

```
browser mic ──WebRTC──▶ OpenAI streaming STT ──▶ user turn (Silero VAD)
                                                     │
                     book passages (pgvector, this bookid only) ◀┘
                                                     ▼
browser speaker ◀──WebRTC── OpenAI streaming TTS ◀── OpenAI LLM (streamed, sentence by sentence)
```

Built on [Pipecat](https://github.com/pipecat-ai/pipecat) 1.18 with SmallWebRTC, the same stack as the Electronic Village live-chat demo. Talking over the bot interrupts it, and a "stop" button can interrupt it too.

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI app: the WebRTC offer/ICE endpoints, a book check, health |
| `bot.py` | One call: the Pipecat pipeline, greeting, stop button, hang-up |
| `book_context.py` | Before each LLM call, searches the book and hands the LLM a copy of the context with the passages |
| `book_search.py` | Embeds the question and runs an exact vector search over one book's chunks |
| `stt.py` | OpenAI streaming speech-to-text that sends only the listener's speech, not the silence |
| `prompts.py` | System prompt (short spoken answers, grounded in the book, one book only), greeting |
| `db.py` | Its own read-only connection pool |
| `config.py` | All settings (env vars `ALWARAQ_VOICE_*`, see `.env.example`) |

## Run locally

```bash
cd book-api
/path/to/python3.12 -m venv alwaraq_voice/.venv
alwaraq_voice/.venv/bin/pip install -r alwaraq_voice/requirements.txt
cp alwaraq_voice/.env.example alwaraq_voice/.env   # set OPENAI_API_KEY
alwaraq_voice/.venv/bin/python -m alwaraq_voice.server   # http://localhost:6100/alwaraq-voice
```

The database credentials come from the book-api `.env` (`POSTGRES_USER` / `POSTGRES_PASSWORD`). Startup takes about 15 s while the embedding model loads.

Tests (in the voice venv; the main venv's `unittest` discovery does not pick them up):

```bash
alwaraq_voice/.venv/bin/python -m pytest alwaraq_voice/tests -q
```

## API

All routes are under `/alwaraq-voice` (`ALWARAQ_VOICE_ROUTE_PREFIX`).

| Method | Path | |
|---|---|---|
| GET | `/health` | `{"ok": true, "activeCalls": 0, "maxCalls": 20}` |
| GET | `/books/{bookId}` | `200 {"bookId", "title", "author", "available": true}` or `404` if the book has no indexed text |
| POST | `/api/offer` | WebRTC offer, returns the answer and starts the call (see below) |
| PATCH | `/api/offer` | trickled ICE candidates: `{"pc_id", "candidates": [{"candidate", "sdp_mid", "sdp_mline_index"}]}` |

`POST /api/offer` takes the body the Pipecat SmallWebRTC browser client sends:

```json
{
  "sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
  "requestData": { "bookId": "603", "language": "ar", "title": "…", "author": "…" }
}
```

- `bookId` is required and is the same id `/chromadb/answer` takes as `document_id`.
- `language` is `ar`, `en` or `auto` (default `ar`). It is the language the listener speaks, and the bot replies in it.
- `title` and `author` are optional fallbacks for books with no title in `alwaraq_books`.
- The errors are `400` (no or invalid bookId, no sdp), `404` (book not available) and `429` (too many calls).

Over the WebRTC data channel (RTVI protocol), the client receives Pipecat's standard events: `bot-ready`, `user-transcription` (interim and final), `bot-output` / `bot-transcription`, `user-started-speaking`, `bot-started-speaking`, `bot-stopped-speaking` and `metrics`. It also receives these server messages:

- `{"type": "session", "sessionId", "bookId", "title", "author"}` once the client is ready.
- `{"type": "book-search", "passages": 4, "ms": 210}` for each question.

The client sends the client message `stop-speaking` to cut the bot off.

## Latency

Measured from a laptop to the RDS database (round trip about 0.14 s):

- Question embedding: 20–45 ms, on CPU.
- Book search: 0.16–0.47 s. This was the largest book (30k chunks) and is faster from a server near the database. The first search of a call is pre-warmed while the greeting plays; a cold first search took about 3.5 s.
- With a real key, a spoken question on book 331 took about 2.4 s from the end of speech to the first spoken word. The steps were: transcript about 1.0 s, book search 0.23 s, LLM first token 0.57 s, TTS first audio 0.83 s. That was measured from a laptop; expect less from a server near the database. Each call reports its own figures in the `metrics` events.

## Cost

Only the listener's speech is sent to speech-to-text ([stt.py](stt.py)). Pipecat's stock service streams every microphone frame, and each commit is then billed for all audio since the last one, including the silence while the bot talks. In a test, 3 s of speech was billed as 34 s. The service holds audio back until the voice-activity detector reports speech. It then sends the last `ALWARAQ_VOICE_STT_PREROLL_SECS` (default 1.0 s) of held audio, so the first word isn't clipped, and streams until the listener stops. Each call logs `speech sent to STT: N s` when it ends.

Rough cost of a 5-minute call with about 10 questions (prices from third-party listings; check OpenAI's pricing page):

| Part | Cost |
|---|---|
| STT: listener's speech only, about 1.5 min at $0.017/min | about $0.03 |
| TTS: about 3 min of bot speech | about $0.07 |
| LLM: about 2.5k input and 70 output tokens per question, `gpt-4.1-mini` | about $0.01 |

That's about $0.11 per call (about $0.02 per minute).

## When OpenAI fails

If speech-to-text, the LLM or text-to-speech stops working for good (bad key, no credit left, an outage), the call ends instead of leaving the listener in silence. The server then hangs up the WebRTC connection, so the browser sees the call end within seconds. `/health` reports `"configured": false` and the server refuses new calls with a 503 while no key is set. Settings are read once at startup, so restart the service after changing a `.env`.

## Before production

1. **Networking for WebRTC.** The audio flows over UDP between the browser and this server, not through Apache. See steps 6 and 8 of "Deploy on evai.in" below. Without them, listeners connect but hear nothing.
2. **Reverse proxy.** See step 5 below.
3. **Access.** Like `/chromadb/answer`, this has no auth. The frontend gates it (signed in and subscribed); add a server-side check before a public launch, because every call costs OpenAI usage.
4. **Answer quality.** Search is by meaning only. Ask Alwaraq v2 also matches keywords, such as exact names and places, through `alwaraq_chunk_text`. Adding that here, with the same Arabic normalization, is the main quality step left.
5. **Voice.** Try other OpenAI voices (`ALWARAQ_VOICE_TTS_VOICE`) and `TTS_INSTRUCTIONS` on real Arabic answers, or plug in a dedicated Arabic TTS (Pipecat supports ElevenLabs, Azure, Google and others) by changing `_tts()` in `bot.py`.
6. **One process, many calls.** Each call holds a few OpenAI WebSockets and a WebRTC peer. `ALWARAQ_VOICE_MAX_SESSIONS` (default 20) caps them; scale out with more processes behind sticky routing. The ICE PATCH must reach the same process as its offer.

## Deploy on evai.in (AWS Lightsail, Bitnami Apache, PM2)

Alwaraq Voice runs on the same Lightsail server as the main book-api, behind the same `https://evai.in` domain. It is a **second PM2 process** with its own virtualenv: the main app (`aibook`, port 6000) and its packages are not touched. Apache sends `/alwaraq-voice/*` to port 6100 and everything else to port 6000, as before.

```
https://evai.in/alwaraq-voice/*  ──Apache──▶ 127.0.0.1:6100  (pm2: alwaraq-voice)
https://evai.in/*                ──Apache──▶ 127.0.0.1:6000  (pm2: aibook, unchanged)
browser ◀════ UDP audio (WebRTC) ════▶ server, directly, not through Apache
```

### 1. Check the server

```bash
python3 --version   # Pipecat needs 3.11 or newer
free -h             # the voice process uses about 2 GB (PyTorch + embedding model), on top of aibook
df -h ~             # the virtualenv is about 1.5 GB with CPU-only PyTorch
```

If the server's Python is older than 3.11, install a newer one just for this module. The system Python and `aibook` stay as they are:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv into ~/.local/bin
~/.local/bin/uv python install 3.12
```

If `free -h` shows less than about 2.5 GB available with `aibook` running, move to a bigger Lightsail plan first. The process gets killed for lack of memory otherwise.

### 2. Install

```bash
cd ev-ai/book-api
git pull

# With Python 3.11+ on the server:
python3 -m venv alwaraq_voice/.venv
# or, with uv's Python:
# ~/.local/bin/uv venv --seed --python 3.12 alwaraq_voice/.venv

# CPU-only PyTorch FIRST. Without this, pip pulls the CUDA build (several GB) on Linux.
alwaraq_voice/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
alwaraq_voice/.venv/bin/pip install -r alwaraq_voice/requirements.txt
```

### 3. Configure

`OPENAI_API_KEY`, `POSTGRES_USER` and `POSTGRES_PASSWORD` are read from the existing `book-api/.env`, so nothing has to be copied. Create `alwaraq_voice/.env` for the voice-only settings:

```bash
cat > alwaraq_voice/.env <<'CONF'
# Only Apache needs to reach the HTTP port.
ALWARAQ_VOICE_HOST=127.0.0.1
ALWARAQ_VOICE_PORT=6100
# Leave empty if Apache already adds CORS headers for evai.in (see step 5).
ALWARAQ_VOICE_CORS_ORIGINS=
CONF
```

### 4. Start it with PM2

```bash
cd ev-ai/book-api
pm2 start alwaraq_voice/.venv/bin/python --name alwaraq-voice --interpreter none --cwd "$PWD" \
    -- -m alwaraq_voice.server
pm2 save            # keep it across reboots, together with aibook

pm2 logs alwaraq-voice   # wait for "[alwaraq-voice] ready" (about 15-20 s: embedding model load)
curl -s http://127.0.0.1:6100/alwaraq-voice/health
# {"ok":true,"configured":true,"activeCalls":0,"maxCalls":20}
```

`--interpreter none` makes PM2 run the virtualenv's Python directly, not the system `python3`.

### 5. Apache: route `/alwaraq-voice` to port 6100

Find the file that holds the existing proxy rule for port 6000:

```bash
sudo grep -rn "6000" /opt/bitnami/apache/conf/
```

It is usually in `vhosts/*-https-vhost.conf` (and `*-vhost.conf` for plain HTTP), or `bitnami/bitnami-ssl.conf`. In **each** virtual host that has the port 6000 rule, add these two lines **above** it. Apache uses the first `ProxyPass` that matches, so the more specific path must come first:

```apache
ProxyPass        /alwaraq-voice http://127.0.0.1:6100/alwaraq-voice
ProxyPassReverse /alwaraq-voice http://127.0.0.1:6100/alwaraq-voice
```

Then check and restart Apache. `aibook` is not restarted:

```bash
sudo /opt/bitnami/apache/bin/apachectl -t      # must print "Syntax OK"
sudo /opt/bitnami/ctlscript.sh restart apache
curl -s https://evai.in/alwaraq-voice/health
```

**CORS.** The main app's CORS middleware is commented out, yet www.alwaraq.net already calls evai.in. So the CORS headers most likely come from Apache (`Header set Access-Control-Allow-Origin ...`). Check what a browser preflight to the voice service gets:

```bash
curl -si -X OPTIONS https://evai.in/alwaraq-voice/api/offer \
  -H "Origin: https://www.alwaraq.net" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type" | grep -i -E "^HTTP|access-control"
```

- **One** `Access-Control-Allow-Origin` header and a `200`/`204`: Apache handles CORS. Keep `ALWARAQ_VOICE_CORS_ORIGINS` empty.
- **No** CORS headers, or a `405`: set `ALWARAQ_VOICE_CORS_ORIGINS=https://www.alwaraq.net,https://alwaraq.net`, plus any Amplify preview origins, in `alwaraq_voice/.env`. Then run `pm2 restart alwaraq-voice`.
- **Two** `Access-Control-Allow-Origin` headers: both are set, and browsers reject that. Empty `ALWARAQ_VOICE_CORS_ORIGINS` and restart.

### 6. Lightsail firewall: open UDP for the audio

The audio does not go through Apache. Each call's WebRTC connection uses a random UDP port from the Linux ephemeral range on the server, which the library cannot narrow. Check the range:

```bash
cat /proc/sys/net/ipv4/ip_local_port_range    # usually: 32768  60999
```

In the Lightsail console, open the instance, then **Networking**, **IPv4 firewall**, **Add rule**:

| Application | Protocol | Port range |
|---|---|---|
| Custom | UDP | 32768–60999 (the range printed above) |

Do the same under IPv6 if the instance has IPv6 enabled. Nothing else is listening on those ports, so opening them exposes only the call audio. TCP 6100 does **not** need opening, because Apache reaches it locally.

### 7. Check it end to end

```bash
curl -s https://evai.in/alwaraq-voice/books/331
# {"bookId":"331","title":"تاريخ مكة المشرفة والمسجد الحرام",...,"available":true}
```

Then make one call from the React app, built with `VITE_AI_VOICE_ENABLED=true`. Use a book page whose book has `isAiEnabled`. In `pm2 logs alwaraq-voice` you should see `call started`, a `book ...: 4 passages in ...s` line per question, and on hang-up `call ended; speech sent to STT: N s`.

| Symptom | Likely cause |
|---|---|
| Browser can't connect, offer request fails with a CORS error | Step 5 CORS |
| Offer returns 503 | `OPENAI_API_KEY` not found; check `book-api/.env` and `pm2 restart alwaraq-voice` |
| Call shows "connected" but there is no greeting audio, or the connection fails after about 30 s | UDP blocked: step 6, or the listener's network blocks UDP (step 8) |
| Call ends by itself after a few seconds | OpenAI rejected the calls (credit, key); the log shows the OpenAI error |

### 8. TURN server (before a public launch)

Some networks block UDP altogether: corporate Wi-Fi, some hotels and mobile carriers. Listeners on those networks connect but hear nothing, even with step 6 done. A TURN server relays the audio over a port those networks allow (TCP/TLS 443). Use a managed TURN service (Cloudflare, Twilio, Metered) or run coturn. Put it in `ALWARAQ_VOICE_ICE_SERVERS` and in the frontend's `iceServers`. Use short-lived TURN credentials for the browser, issued by the backend; don't ship a fixed password in the site's JavaScript.

### Updating and switching off

```bash
cd ev-ai/book-api && git pull
alwaraq_voice/.venv/bin/pip install -r alwaraq_voice/requirements.txt   # only if it changed
pm2 restart alwaraq-voice
```

Restarting `alwaraq-voice` drops calls in progress and nothing else. Deploying or restarting `aibook` does not affect voice calls. Settings in `.env` files are read at startup, so restart after changing one.

To switch the feature off: `pm2 stop alwaraq-voice` (and `pm2 save`), and turn off `VITE_AI_VOICE_ENABLED` in the frontend build. The Apache lines can stay; they just return 503 while the process is stopped.
