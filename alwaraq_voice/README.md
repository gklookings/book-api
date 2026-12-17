# Alwaraq Voice (prototype)

A spoken conversation about **one book**: the listener talks, the assistant answers aloud. Speech in, speech out; there is no text input.

It runs **inside the main book-api process**, on the same port (6000) and the same `https://evai.in` domain as the other AI modules. `app/server/api.py` includes its router. The code lives in its own package, `alwaraq_voice/`, and has its own read-only database pool. It imports nothing from `app/` and does not change any existing module, including Ask Alwaraq v2. It only **reads** the shared `books` table (the per-book chunks and embeddings behind `/chromadb/answer`) and, for the title and author, `alwaraq_books`.

The call machinery (WebRTC handshake, speech-only STT, the Pipecat pipeline, putting passages before each answer, the read-only pool) lives in `voice_core/`, shared with [Dairalaqool Voice](../dairalaqool_voice/README.md). This package holds only what is Alwaraq's: the book search, the prompts, the settings and the routes. Both products share one registry of active calls, so `ALWARAQ_VOICE_MAX_SESSIONS` and `activeCalls` in `/health` count the calls of both.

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
| `routes.py` | The APIRouter mounted at `/alwaraq-voice`: WebRTC offer/ICE endpoints (via `voice_core.webrtc`), a book check, health, startup/shutdown |
| `bot.py` | One call about one book: fills in the book, prompts and settings for `voice_core.call.run_call` (the Pipecat pipeline, greeting, stop button, hang-up) |
| `book_context.py` | Binds `voice_core.context.KnowledgeContextInjector` to one book: before each LLM call it searches the book and hands the LLM a copy of the context with the passages |
| `book_search.py` | Embeds the question and searches one book: window vectors plus keywords, merged by rank, in one query (see [Book search](#book-search)) |
| `stt.py` | Re-exports `voice_core.stt`: OpenAI streaming speech-to-text that sends only the listener's speech, not the silence |
| `prompts.py` | System prompt (short spoken answers, grounded in the book, one book only), greeting |
| `db.py` | Its own read-only connection pool (`voice_core.db.ReadOnlyPool`) |
| `config.py` | All settings (env vars `ALWARAQ_VOICE_*`, see `.env.example`) |

## Run locally

Nothing separate to start: run the book-api as usual.

```bash
cd book-api
venv/bin/pip install "pipecat-ai[webrtc,openai,silero]==1.18.0"   # once; Python 3.11+
venv/bin/python main.py                      # http://localhost:6000/alwaraq-voice/health
```

`OPENAI_API_KEY`, `POSTGRES_USER` and `POSTGRES_PASSWORD` come from the book-api `.env`. Voice-only settings can go in `alwaraq_voice/.env` (see `.env.example`); none are required. The voice routes answer at once; the embedding model loads in the background in about 15 s. Settings are read at startup, so restart after changing a `.env`.

Tests:

```bash
venv/bin/python -m pytest alwaraq_voice/tests dairalaqool_voice/tests -q   # voice (pytest)
venv/bin/python -m unittest discover -s tests -t .            # the existing suite, unchanged
```

## API

All routes are under `/alwaraq-voice` (`ALWARAQ_VOICE_ROUTE_PREFIX`).

| Method | Path | |
|---|---|---|
| GET | `/health` | `{"ok": true, "configured": true, "activeCalls": 0, "maxCalls": 20}` |
| GET | `/books/{bookId}` | `200 {"bookId", "title", "author", "available": true}` or `404` if the book has no indexed text |
| POST | `/api/offer` | WebRTC offer, returns the answer and starts the call (see below) |
| PATCH | `/api/offer` | trickled ICE candidates: `{"pc_id", "candidates": [{"candidate", "sdp_mid", "sdp_mline_index"}]}` |

`POST /api/offer` takes the body the Pipecat SmallWebRTC browser client sends:

```json
{
  "sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
  "requestData": { "bookId": "603", "language": "ar", "title": "…", "author": "…", "greeting": true }
}
```

- `bookId` is required and is the same id `/chromadb/answer` takes as `document_id`.
- `language` is `ar`, `en` or `auto` (default `ar`). It is the language the listener speaks, and the bot replies in it.
- `title` and `author` are optional fallbacks for books with no title in `alwaraq_books`.
- `greeting` is optional. Only a JSON `false` turns the spoken greeting off: the bot then says nothing until the listener has spoken, and answers the first question like any other (the mobile app uses this). Missing, `true` or any non-boolean such as `"false"` keeps the greeting (the web app does not send it).
- The errors are `400` (no or invalid bookId, no sdp), `404` (book not available), `429` (too many calls) and `503` (no OpenAI key).

Over the WebRTC data channel (RTVI protocol), the client receives Pipecat's standard events: `bot-ready`, `user-transcription` (interim and final), `bot-output` / `bot-transcription`, `user-started-speaking`, `bot-started-speaking`, `bot-stopped-speaking` and `metrics`. It also receives these server messages:

- `{"type": "session", "sessionId", "bookId", "title", "author", "greeting"}` once the client is ready. `greeting` is the value the call runs with.
- `{"type": "book-search", "passages": 4, "ms": 210}` for each question.

The client sends the client message `stop-speaking` to cut the bot off.

## Book search

Each chunk in `books` is 512 tokens long, but the embedding model reads only the first 128 and drops the rest. So the chunk vectors in `books` describe only the first quarter of each chunk. On book 2226, a proverb at token 184 of its chunk ranked 68th–177th of 295 for every wording of the question, and the bot never saw it.

The search therefore combines, in one database round trip:

- **Windows** (`alwaraq_chunk_windows`, [migrations/012](../migrations/012_alwaraq_chunk_windows.sql)): overlapping 120-token windows of every chunk (every 60 tokens, about 8 per chunk), embedded with the same model. A chunk scores by its best window. When a chunk is longer than `ALWARAQ_VOICE_PASSAGE_MAX_CHARS`, the passage is cut around that window.
- **Keywords** (`alwaraq_chunk_text`, the chat's keyword index): the question's content words, without question words, «ال» or attached pronouns. A three-letter stem also matches its plurals (قبر → قبور، مقابر), and up to three pairs of adjacent words are searched as phrases, which is what singles out a name such as «وادي موسى» in a book where each word is common ([voice_core/arabic_terms.py](../voice_core/arabic_terms.py)). A term is weighted by how rare it is in the book. Keyword matching reads every chunk of the book, so books with more than `ALWARAQ_VOICE_KEYWORD_MAX_CHUNKS` (5,000) chunks skip it: on the 15,000–30,000-chunk dictionaries it added 0.6–2.3 s per question.

- **OpenAI pieces** (`alwaraq_chunk_pieces`, [migrations/013](../migrations/013_alwaraq_chunk_pieces.sql)), for a *prepared* book only: 250-token pieces of every chunk (every 200 tokens, about 3 per chunk), embedded once with OpenAI `text-embedding-3-large` at 1,024 dimensions. For such a book the question is also embedded with OpenAI, at the same time as the local model runs. This list catches paraphrases, synonyms and questions in another language than the book's. If OpenAI takes longer than `ALWARAQ_VOICE_PIECES_EMBED_TIMEOUT_S` (2.5 s) or fails, the search goes on without it.

The lists are merged by weighted reciprocal rank. A book with no windows yet is searched with its chunk vectors and keywords. The chunk vectors are left out when windows exist (`ALWARAQ_VOICE_CHUNK_VECTOR_WEIGHT=0`). On 2226, giving them weight 0.5 moved the proverb questions down to ranks 3–18, and weight 1.0 dropped the score from 18 to 12 of 22 questions in the top 4.

Build a book's windows (local model, no OpenAI calls). Chunks that already have windows are skipped, so a stopped run can simply be started again; `--force` re-embeds everything:

```bash
venv/bin/python -m scripts.alwaraq_build_windows 2226 [more ids] [--dry-run] [--force]
```

### Follow-up questions and misheard names

The text searched used to be only what speech recognition heard (plus the previous question). Follow-ups such as "Yes." or "What are those tribes' names?" lost their topic, and misheard names ("Injug book" for Jaghbub, "order" for author) found nothing. Now a small LLM call (`ALWARAQ_VOICE_REWRITE_MODEL`, gpt-4.1-mini, about 1.1 s) reads the last few messages and writes the question as a standalone search, once in the listener's language and once in Arabic ([query_rewrite.py](query_rewrite.py)). The heard text and both rewrites are searched in parallel and merged by reciprocal rank (`book_search.search_many`), so one bad wording cannot hide the passage. If the rewrite fails or takes longer than `ALWARAQ_VOICE_REWRITE_TIMEOUT_S` (2 s), the heard text alone is searched.

On a real 12-turn English conversation about book 2226 (follow-ups, misheard names, a correction), the right passage reached the bot on 3 of 10 answerable turns before and on 9 of 10 with the rewrite (the one miss was found when the listener rephrased on the next turn).

### Preparing books (v2 upload)

Every v2 upload (`POST /chromadb/v2/upload`) prepares the book for this search: a new book, a re-upload, and a re-upload whose text did not change (state `unchanged`) all go through the step `prepare` (step 9 of 10, after `write`). It builds the OpenAI pieces first (seconds to a few minutes), then the windows (the long part on the server's single core: about 8 windows per chunk). Text that already has vectors is never embedded or paid for again: chunks keep theirs, and after a re-upload unchanged text gets a copy of its old ones. Vectors are saved in batches, so a run that stops keeps what it finished and the next upload does only the rest. A failed part is a warning in the report (`report.prepare`); the book is then searched with what it has.

Switches: `ALWARAQ_UPLOAD_PIECES` and `ALWARAQ_UPLOAD_WINDOWS`, each `all` (default), `existing` (only books that already had it) or `off`. The pieces also need `OPENAI_API_KEY`. A dry run (`dry_run=true`) calls nothing and reports the OpenAI cost in `report.prepare_estimate`.

`GET /chromadb/v2/upload/status?job_id=…` or `?document_id=…` returns the job, plus `preparation`, read live from the database:

```json
"preparation": {
  "state": "ready",
  "chunks": 295,
  "keywords": {"chunks_done": 295, "percent": 100.0, "complete": true},
  "windows":  {"chunks_done": 295, "percent": 100.0, "complete": true},
  "openai":   {"chunks_done": 295, "percent": 100.0, "complete": true, "model": "text-embedding-3-large:1024"}
}
```

When the job finishes, the same response carries what it spent on OpenAI (counted from OpenAI's own replies; for a dry run, the estimate with `"estimate": true`):

```json
"openai_cost": {"tokens": 366411, "cost_usd": 0.0476, "pieces_embedded": 883, "chunks_reused": 0,
                "status": "done", "model": "text-embedding-3-large:1024"}
```

A re-upload pays only for changed text (`chunks_reused` counts the rest); a re-upload of an already prepared book costs $0.

`preparation.state` is `preparing` (a job for the book is queued or running), `ready`, `partial`, `not_prepared` or `no_book`. A book that was never uploaded through v2 has no job: `?document_id=` still returns its `preparation`, with the job fields empty.

Cost of the OpenAI part: about 1,230 tokens per chunk (each piece is sent whole, so the overlaps are paid twice), at $0.13 per million tokens: about $0.05 for a 300-chunk book and $0.61 for book 94 (3,893 chunks). Each question adds a few tokens. From the command line:

```bash
venv/bin/python -m scripts.alwaraq_build_windows 2226 --pieces --estimate   # cost only, no calls
venv/bin/python -m scripts.alwaraq_build_windows 2226 --pieces              # spends tokens
venv/bin/python -m scripts.alwaraq_build_windows 2226 --status
```

Check retrieval with no LLM (the rank of the passage that holds each answer, old search and new):

```bash
venv/bin/python -m scripts.alwaraq_voice_search_eval scripts/alwaraq_voice_search_golden.jsonl
```

Seven books, 86 questions (MSA, dialect and English, some vague), the right passage among the 4 the bot reads:

| Book | Chunks / windows | Questions | Old search | New | New, top 6 | New, top 10 |
|---|---|---|---|---|---|---|
| 2226 في صحراء ليبيا (travel) | 295 / 2,354 | 22 | 4 | **19** | 20 | 21 |
| 94 معجم البلدان (place dictionary) | 3,893 / 31,137 | 12 | 0 | **5** | 7 | 7 |
| 12 مجمع الأمثال (proverbs) | 864 / 6,905 | 12 | 1 | **4** | 7 | 9 |
| 805 أخبار المتنبي (poetry, criticism) | 290 / 2,316 | 10 | 1 | **5** | 5 | 6 |
| 3087 الإلياذة (translated epic) | 579 / 4,630 | 10 | 1 | **6** | 6 | 7 |
| 90167 The Three Musketeers (English) | 702 / 5,613 | 10 | 2 | **7** | 7 | 7 |
| 19 الرسالة (legal theory) | 166 / 1,327 | 10 | 1 | **8** | 8 | 8 |
| **Total** | | **86** | **10** | **54** | **60** | **65** |

Two questions did better with the old search (their answer is at the very start of a chunk); giving the chunk vectors weight 0.25 to recover them lowered the total from 54 to 52. Of the 9 questions still not in the top 50, the embedding model itself does not connect the question with the passage (the right chunk's best window ranks 38th–269th): a paraphrased idiom, English questions about an Arabic book (3 of the 9), or different words for the same thing. Windows cannot fix those; a second search in the book's own words or a reranker would.

Database time per question, warm cache: about 30 ms for 2226 and 470–720 ms for 94.

Building took 40 s for 2226 and 8.5 min for 94 on a laptop (about 60 windows/s). The database time grows with the book's size: for 94 about 265 ms comparing the question with 31,137 windows and 175 ms of keyword matching. Book 94 is a dictionary of places, with several short entries per chunk, which is harder than a narrative book. Windows are not yet suited to the largest books (15,000–30,000 chunks, 120,000–240,000 windows): the comparison alone would take 1–2 s per question.

## Latency

A spoken question on book 331 took about 2.4–2.7 s from the end of speech to the first spoken word. The steps were: transcript about 1.0 s, book search 0.23 s, LLM first token 0.6–1.0 s, TTS first audio 0.6–0.8 s. That was measured from a laptop; expect less from a server near the database. Each call reports its own figures in the `metrics` events.

## Cost

Only the listener's speech is sent to speech-to-text ([stt.py](stt.py)). Pipecat's stock service streams every microphone frame, and each commit is then billed for all audio since the last one, including the silence while the bot talks. In a test, 3 s of speech was billed as 34 s. The service holds audio back until the voice-activity detector reports speech. It then sends the last `ALWARAQ_VOICE_STT_PREROLL_SECS` (default 1.0 s) of held audio, so the first word isn't clipped, and streams until the listener stops. Each call logs `speech sent to STT: N s` when it ends.

Rough cost of a 5-minute call with about 10 questions (prices from third-party listings; check OpenAI's pricing page):

| Part | Cost |
|---|---|
| STT: listener's speech only, about 1.5 min at $0.017/min | about $0.03 |
| TTS: about 3 min of bot speech | about $0.07 |
| LLM: about 3.1k input and 120 output tokens per question, `gpt-5.1` (reasoning effort none) | about $0.05 |
| Query rewrite: about 400 tokens per question, `gpt-4.1-mini` | about $0.003 |
| OpenAI question embedding (prepared books only) | under $0.001 |

That's about $0.15 per call (about $0.03 per minute).

Answer model, compared on a replayed 12-turn conversation about 2226 (same passages for each; GPT-5 models at reasoning effort none): gpt-5.1 made no mistakes, about $0.005 per answer, 1.19 s median to the first word. gpt-4.1 ($0.007, 1.07 s) agreed with a listener's wrong tribe name; gpt-5.5 was as careful but $0.018 and 1.45 s; gpt-5.2 and gpt-5.4-mini invented a reason for an earlier mistake; gpt-4.1-mini invented names and stories when the passages lacked the answer. Set another with `ALWARAQ_VOICE_LLM_MODEL`.

## When OpenAI fails

If speech-to-text, the LLM or text-to-speech stops working for good (bad key, no credit left, an outage), the call ends instead of leaving the listener in silence, and the WebRTC connection is closed, so the browser sees the call end within seconds. `/alwaraq-voice/health` reports `"configured": false` and new calls are refused with a 503 while no key is set.

## Before production

1. **Networking for WebRTC.** The audio flows over UDP between the browser and the server, not through Apache. See steps 3 and 5 of "Deploy on evai.in" below. Without them, listeners connect but hear nothing.
2. **Access.** Like `/chromadb/answer`, this has no auth. The frontend gates it (signed in and subscribed); add a server-side check before a public launch, because every call costs OpenAI usage.
3. **Answer quality.** Search is by meaning only. Ask Alwaraq v2 also matches keywords, such as exact names and places, through `alwaraq_chunk_text`. Adding that here, with the same Arabic normalization, is the main quality step left.
4. **Voice.** Try other OpenAI voices (`ALWARAQ_VOICE_TTS_VOICE`) and `TTS_INSTRUCTIONS` on real Arabic answers, or plug in a dedicated Arabic TTS (Pipecat supports ElevenLabs, Azure, Google and others) by changing `_tts()` in `voice_core/call.py` (used by both voice products).
5. **Load.** Every call runs inside the book-api process: voice detection on each 20 ms of audio, resampling, WebRTC. `ALWARAQ_VOICE_MAX_SESSIONS` (default 20) caps concurrent calls, counting Dairalaqool Voice calls too; watch CPU on the instance as usage grows, and lower the cap if the text APIs slow down. The process must stay a single worker: a call's ICE PATCH has to reach the process that took its offer.

## Deploy on evai.in (AWS Lightsail, Bitnami Apache, PM2)

Voice is part of `aibook`, the existing PM2 process on port 6000. Apache already sends `https://evai.in/*` there, so **no new process and no Apache change** are needed. What is new is the UDP audio path and the server's Python version.

```
https://evai.in/alwaraq-voice/*  ──Apache (existing rule)──▶ 127.0.0.1:6000  (pm2: aibook)
browser ◀════ UDP audio (WebRTC) ════▶ server, directly, not through Apache
```

**Short version.** The pulled code is safe on its own: until `pipecat-ai` is installed, `app/server/api.py` skips the voice routes and everything else runs as before. On the server:

```bash
cd ~/ev-ai/book-api && git pull && bash alwaraq_voice/deploy_lightsail.sh
```

The script does steps 1, 2 and 4 below. It checks Python, memory and disk first, and changes nothing if a check fails. Then it backs up the package list, installs the voice packages, restarts aibook and checks the voice routes. Step 3, opening UDP in the Lightsail firewall, is done in the AWS console. The steps below are the same thing by hand.

### 1. Check the server

```bash
python3 --version   # Pipecat needs 3.11 or newer; this now applies to the whole book-api
free -h             # voice adds about 150 MB to aibook, plus about 10-20 MB per active call
```

If the server runs aibook on Python older than 3.11, aibook itself has to move to a newer Python first: create a new venv with 3.11+ (for example with `uv python install 3.12`), install `requirements.txt` into it, and point the `aibook` PM2 process at it. Test that before deploying voice.

Voice uses the copy of `paraphrase-multilingual-mpnet-base-v2` that aibook already loads at startup (`app/langchain/chroma_store.py`), so it does not load a second ~1 GB one. If `free -h` shows less than about 500 MB available with aibook running, move to a bigger Lightsail plan first.

### 2. Install and restart

```bash
cd ev-ai/book-api
git pull
# Use the same pip/python that runs aibook (its venv, if it has one).
pip freeze > ~/aibook-freeze-before-voice.txt          # to roll back the packages if needed
# Hold the existing app's packages: same major for openai/numpy, protobuf<6, and the
# ML/LangChain stack pinned at its installed versions (the script builds this from the freeze).
pip install -c constraints.txt "pipecat-ai[webrtc,openai,silero]==1.18.0"
pip check
pm2 restart aibook
pm2 logs aibook          # look for "[alwaraq-voice] ready" (about 15-20 s after start)
curl -s https://evai.in/alwaraq-voice/health
# {"ok":true,"configured":true,"activeCalls":0,"maxCalls":20}
```

Prefer `deploy_lightsail.sh`, which does all of this. Never install Pipecat without constraints: the server's packages are older than a fresh environment, and an unconstrained install upgrades openai to 3.x (langchain-openai 0.3.8 needs <2), numpy to 2.x (chromadb 0.5.5 needs <2) and protobuf to 6.x (the Google client libraries need <6). Pipecat itself only needs openai ≥1.74, numpy ≥1.26.4, protobuf ≥5.29.6 and pydantic ≥2.10.6, so a constrained install resolves to openai 1.109, numpy 1.26.4 and protobuf 5.29.6. Voice reuses the sentence-transformers already installed for the existing app; do not upgrade it (sentence-transformers 5 pulls a transformers that needs torch ≥2.4, and with an older torch every `import sentence_transformers` fails with `NameError: name 'nn' is not defined`, which also stops the existing app from starting).

Do not use `pip install -r requirements.txt` on the server: that file could not be resolved from scratch even before voice was added (its tiktoken, certifi and pgvector pins conflict with langchain-openai and langchain-postgres).

To roll the packages back: `grep -vE '^-e | @ ' ~/aibook-freeze-before-voice-<time>.txt > ~/restore.txt && pip install --no-deps -r ~/restore.txt && pip uninstall -y pipecat-ai`. The script does this by itself when the install breaks an import. With Pipecat gone the voice routes are skipped and the rest of the API runs as before.

### 3. Lightsail firewall: open UDP for the audio

The audio does not go through Apache. Each call's WebRTC connection uses a random UDP port from the Linux ephemeral range on the server, which the library cannot narrow. Check the range:

```bash
cat /proc/sys/net/ipv4/ip_local_port_range    # usually: 32768  60999
```

In the Lightsail console, open the instance, then **Networking**, **IPv4 firewall**, **Add rule**:

| Application | Protocol | Port range |
|---|---|---|
| Custom | UDP | 32768–60999 (the range printed above) |

Do the same under IPv6 if the instance has IPv6 enabled. Nothing else is listening on those ports, so opening them exposes only the call audio.

### 4. Check it end to end

```bash
curl -s https://evai.in/alwaraq-voice/books/331
# {"bookId":"331","title":"تاريخ مكة المشرفة والمسجد الحرام",...,"available":true}
```

Then make one call from the React app, built with `VITE_AI_VOICE_ENABLED=true`. Use a book page whose book has `isAiEnabled`. In `pm2 logs aibook` you should see `call started`, a `book ...: 4 passages in ...s` line per question, and on hang-up `call ended; speech sent to STT: N s`.

CORS works as it does for the other evai.in routes (the browser calls them from www.alwaraq.net already). The voice offer is a JSON `POST`, so the browser sends a preflight `OPTIONS` first; if the call fails with a CORS error, check that preflight:

```bash
curl -si -X OPTIONS https://evai.in/alwaraq-voice/api/offer \
  -H "Origin: https://www.alwaraq.net" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type" | grep -i -E "^HTTP|access-control"
```

| Symptom | Likely cause |
|---|---|
| Offer request fails with a CORS error | The preflight above does not return exactly one `Access-Control-Allow-Origin` |
| Offer returns 503 | `OPENAI_API_KEY` not found in `book-api/.env`; fix it and `pm2 restart aibook` |
| Call shows "connected" but there is no greeting audio, or the connection fails after about 30 s | UDP blocked: step 3, or the listener's network blocks UDP (step 5) |
| Call ends by itself after a few seconds | OpenAI rejected the calls (credit, key); the log shows the OpenAI error |

### 5. TURN server (before a public launch)

Some networks block UDP altogether: corporate Wi-Fi, some hotels and mobile carriers. Listeners on those networks connect but hear nothing, even with step 3 done. A TURN server relays the audio over a port those networks allow (TCP/TLS 443). Use a managed TURN service (Cloudflare, Twilio, Metered) or run coturn. Put it in `ALWARAQ_VOICE_ICE_SERVERS` and in the frontend's `iceServers`. Use short-lived TURN credentials for the browser, issued by the backend; don't ship a fixed password in the site's JavaScript.

### Updating and switching off

Voice deploys with the rest of the book-api (`git pull`, `pm2 restart aibook`). Restarting aibook drops voice calls in progress.

To switch voice off without a code change, turn off `VITE_AI_VOICE_ENABLED` in the frontend build. To remove it from the backend, delete the two `alwaraq_voice` lines in `app/server/api.py`.
