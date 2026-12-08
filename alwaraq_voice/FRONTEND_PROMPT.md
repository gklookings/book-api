# Prompt: add "Talk with this book" (voice prototype) to the Alwaraq React app

Paste everything below the line into a Claude Code session opened in `alwaraq_re_2026`.

---

Add a prototype **voice conversation about one book** to the book page. The listener presses a button, speaks, and hears the AI answer aloud. They can talk over it to interrupt, or press Stop. The conversation is about that one book only. Input and output are speech only: no text box. A live transcript is shown for reference.

Read `CLAUDE.md` and `EV_CLIENT_PLAYBOOK.md` first and follow them:
- Component → Hook → Service.
- SCSS Modules and theme tokens; no inline styles.
- Strict TS with no `any`.
- EN + AR strings (`ar.ts` typed as `typeof en`) with RTL.
- All four async states.
- No hardcoded hosts.
- `npm run typecheck` and `npm run build` must be clean.

Do not change the existing text AI (`BookAskPanel`, `ai.service.ts` answer/stream code). This is a separate feature behind its own flag.

## Backend (live in production)

The base URL is `${AI_ORIGIN}/alwaraq-voice`: the same evai.in backend (and the same `VITE_AI_HOST` setting) as the existing AI calls. It is **live at `https://evai.in/alwaraq-voice`** and has been tested end to end there (connect, greeting, Arabic question, spoken answer about 2 s after the question). CORS is open to the app's origins, as for the other evai.in routes, so the app can develop and test against production directly with the default `VITE_AI_HOST`; no local backend is needed. A local backend (`http://localhost:6000` through the existing `/ai-local` dev proxy) works the same way.

- Health check: `GET https://evai.in/alwaraq-voice/health` → `{"ok":true,"configured":true,"activeCalls":0,"maxCalls":20}`.
- Known-good test book: id `331` (تاريخ مكة المشرفة والمسجد الحرام). Ask "من بنى الكعبة؟".
- Every call uses paid OpenAI speech and model time while it is open. The backend ends a call after 180 s of silence, but the app must hang up as soon as the panel closes or the page changes.

- `GET  /alwaraq-voice/books/{bookId}`: `200 {"bookId","title","author","available":true}`, or `404` if this book can't be talked about. Use it to decide whether to show the button.
- `POST /alwaraq-voice/api/offer` and `PATCH /alwaraq-voice/api/offer`: the standard Pipecat SmallWebRTC signalling. The Pipecat client SDK sends these for you.
- **Request data** for the offer (`requestData`):

  ```json
  { "bookId": "<book.id>", "language": "ar" | "en", "title": "<book.name>", "author": "<book.author>" }
  ```

  `bookId` is the same id the app already sends to `/chromadb/answer`.
- **Errors on connect:** `400` (bad bookId), `404` (book not available), `429` (too many calls right now; show a "busy, try again shortly" message).
- **Events** on the RTVI data channel: `bot-ready`, user transcripts (interim and final), bot output text as it is spoken, user/bot started/stopped speaking, and `metrics`.
- **Server messages:**
  - `{"type":"session","sessionId","bookId","title","author"}` once the call is ready.
  - `{"type":"book-search","passages":n,"ms":n}` for each question. Log it in dev only.
- **Client → server:** the client message `stop-speaking` interrupts the bot.

## Use the official Pipecat client SDK

Don't hand-roll WebRTC. Install:

```
npm i @pipecat-ai/client-js@~1.18.0 @pipecat-ai/small-webrtc-transport@~1.11.4
```

(`small-webrtc-transport` 1.11.x has a peer dependency on `client-js ~1.18.0`.) The backend is Pipecat 1.18. Check every API below against the installed `.d.ts` files before you use it; don't rely on memory.

- **Create the client:**

  ```ts
  new PipecatClient({ transport: new SmallWebRTCTransport({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] }), enableMic: true, enableCam: false, callbacks: { ... } })
  ```
- **Connect:**

  ```ts
  client.connect({ webrtcRequestParams: { endpoint: `${AI_VOICE_BASE}/api/offer`, requestData: { bookId, language, title, author } } })
  ```

  The transport sends `requestData` in the offer body and PATCHes ICE candidates to the same endpoint.
- **Callbacks to use:**
  - `onBotReady`, `onDisconnected`, `onError`.
  - `onUserTranscript`, which has `final`. Show interim text greyed, then replace it with the final text.
  - `onBotOutput`: append the bot's text as it arrives. Join the pieces exactly as they come, with no trimming.
  - `onUserStartedSpeaking`, which starts a new bot bubble.
  - `onBotStartedSpeaking` / `onBotStoppedSpeaking`, which drive the speaking animation.
  - `onServerMessage`, for the `session` message.
- **Audio:** the bot's audio must play. Attach the remote audio track to an `<audio autoPlay>` element, using `client.tracks().bot.audio` or the track-started callback.
- **Stop:** `client.sendClientMessage('stop-speaking')`.
- **Hang up:** `client.disconnect()`. Also disconnect on unmount and on route change.

## Where it goes

- On `src/pages/BookDetail`, next to `BookAskPanel`: a new `BookVoicePanel` in `src/pages/BookDetail/components/`.
- Show it only when **all** of these are true:
  - `AI_VOICE_ENABLED` is on.
  - `book.isAiEnabled` is true.
  - `GET /books/{id}` returned `available`. Check it lazily; if it fails, hide the panel rather than showing an error.
- **Gate:** same as `BookAskPanel`. When not signed in, go to sign-in with `returnUrl`; when not subscribed, go to `/subscribe`.

## Files to add or change

- **`src/constants/config.ts`:**
  - `AI_VOICE_BASE = \`${AI_ORIGIN}/alwaraq-voice\``, built from the same `AI_ORIGIN` (`VITE_AI_HOST`, default `https://evai.in`) as the existing `AI_HOSTS`. Voice is served by the same backend as the other AI routes, so there is no separate host setting.
  - `AI_VOICE_ENABLED = env.VITE_AI_VOICE_ENABLED === 'true'`, off by default.
- **`.env.example`:** document `VITE_AI_VOICE_ENABLED`. For local dev the existing `VITE_AI_HOST=/ai-local` and its `vite.config.ts` proxy (to `http://localhost:6000`) already cover the voice HTTP calls; do not add another proxy. The proxy only carries the signalling; the audio itself is WebRTC and goes directly between the browser and the backend.
- **`src/services/aiVoice.service.ts`:** `getVoiceBookAvailability(bookId, signal)` using plain axios, as the other evai.in calls do, returning the usual `ApiResponse`. Also the request-data builder.
- **`src/hooks/useBookVoiceCall.ts`:** owns the `PipecatClient`. It exposes:
  - `status`: `'idle' | 'requesting-mic' | 'connecting' | 'live' | 'ended' | 'error'`.
  - `errorKind`: `'mic-denied' | 'no-mic' | 'busy' | 'unavailable' | 'network' | 'insecure-context'`.
  - `turns`: `{ role: 'user' | 'assistant', text, interim? }[]`.
  - `botSpeaking`, `userSpeaking`.
  - `start()`, `stop()` (interrupt), `hangUp()`.

  It must disconnect on unmount. Map `429` to `busy` and `404` to `unavailable`. Check `window.isSecureContext` and `navigator.mediaDevices` before starting.
- **`src/pages/BookDetail/components/BookVoicePanel.tsx`** and its `.module.scss`:
  - One large round mic/call button: start the call, or end it while live.
  - A Stop button, visible while the bot speaks.
  - A status line.
  - A speaking indicator (pulse on the bot while it talks, a subtle ring when the user talks).
  - The transcript list. RTL-aware, so assistant and user align by reading direction.
  - Arabic text in the app's reader font.
  - An error state with a retry button.
- **i18n:** a `book.voice.*` block in `en.ts` and `ar.ts`, covering the title, start, end call, stop, connecting, listening, speaking, every error message above, and the "speech only" hint.

## iOS / Safari rules (this is where these features usually break)

- Call `client.connect()` (which requests the mic) **directly in the click handler**, with nothing awaited before it. iOS otherwise doesn't show the mic prompt.
- Start audio playback from within the same user-gesture flow.
- Mic constraints: echo cancellation **on**. Noise suppression and auto-gain are optional; the backend already does speech detection.
- The page must be HTTPS. On `http://` LAN dev URLs `navigator.mediaDevices` is undefined; show the `insecure-context` message.

## Done when

- `npm run typecheck` and `npm run build` are clean, and the flag off hides everything.
- With `VITE_AI_VOICE_ENABLED=true` (against production, or a local backend with `VITE_AI_HOST=/ai-local`) you can test this on a book page with `isAiEnabled`, for example book `331`. Pressing the button prompts for the mic, and the bot greets you by the book's name. Asking a question in Arabic gets a spoken answer within about 2–3 s, with the transcript filling in. Talking over the bot cuts it off, Stop cuts it off, and End call or leaving the page closes the connection (the backend `/alwaraq-voice/health` shows `activeCalls` back to 0).
- Arabic and English UIs both look right, RTL included.
