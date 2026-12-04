# Alwaraq Faster Answers – Implementation Plan

2026-12-04

## In one minute

Ask Alwaraq answers questions in one go: the reader stares at a spinner until the whole answer is finished, then everything appears at once. We will make answers start appearing within about 2 seconds (target, to be confirmed by measurement), the way a person starts talking before they have finished thinking.

We do it in three moves:

1. **Tidy the engine** — remove repeated and waiting-in-line work on the server. Every app benefits, nothing visible changes.
2. **Add a new "streaming" answer format** — the answer is sent word by word as it is written. Only apps that ask for it get it, by sending the key `response_version=2`.
3. **Teach the website and the mobile app to ask for it** — using the two READMEs in this doc.

**The promise:** any app that does not send `response_version=2` gets exactly the answer it gets today, in the same format. Websites and app versions already in people's hands keep working without any update.

## Why answers are slow today

Our answers are slow because seven jobs run strictly one after another, and the reader sees nothing until the last one ends. Think of a librarian who reads your question, picks shelves, pulls books, skims them, writes a full essay, fact-checks it, files a copy, and only then turns around to speak.

| Step | What the librarian does | Why it costs time |
| --- | --- | --- |
| 1. Understand | Re-reads your question and rewrites it | A full AI call, even for a simple first question |
| 2. Choose books | Picks which of thousands of books to open | Several big database searches across the whole library |
| 3. Find passages | Pulls candidate pages from those books | Converts the question to numbers twice; scans every page of up to 8 books |
| 4. Grade passages | Scores 30 pages for relevance | A second AI call reading roughly 50,000 characters |
| 5. Write | Writes the full answer with citations | The slowest step: our biggest AI model writes a long structured answer |
| 6. Fact-check | Checks every quote against the pages | Fast; runs in code |
| 7. File it | Saves the log and chat memory | Database writes that happen before the reader gets the answer |

The actual seconds per step are not measured yet; Phase 0 below measures them before we change anything.

### What the Electronic Village voice app does differently

[Their app](https://testlivechat.electronicvillage.org/app) is a voice storyteller. It feels fast for three reasons we can see in its page code:

- **It talks while it thinks.** The answer is spoken sentence by sentence as the AI writes it, so the first words arrive in about a second.
- **The reader picks one book first.** It never has to search the whole library to decide where to look.
- **It does less per question.** There is no sign of the grading, rewriting or quote-checking steps we run. That makes it faster, but it cannot promise the checked citations we give.

We will copy the first idea fully, offer the second as an option, and keep our fact-checking.

## The safety rule: a version key

The new behaviour is switched on per request by one key, `response_version=2`, added to the existing address `GET /alwaraq/answer`. No key means version 1, which is today's behaviour, unchanged.

| Request | What the server does | Who uses it |
| --- | --- | --- |
| No key, or `response_version=1` | Today's full pipeline; one JSON reply, same fields as now | Every live website and every installed app version |
| `response_version=2` | Lighter pipeline; the answer is streamed as it is written, then the same JSON arrives at the end as a final event | New website and app releases only |
| `response_version=2` while the server switch is off | Today's full pipeline, sent as a stream with only the final event | Lets us turn v2 off instantly without breaking new apps |

Three rules keep live products safe:

1. **Version 1 is never changed in shape.** Phase 1 only makes it faster: same fields, same meaning.
2. **Version 1 is never removed** while any installed app version still uses it. Old phones may never update.
3. **Version 2 has two off switches:** a server setting (`ALWARAQ_V2_FAST=false`) and an app setting the FE teams control (`alwaraqStreaming`). Either one puts users back on today's behaviour.

## The plan, phase by phase

Six phases. Phases 0–3 are backend work. The website and app teams can start Phase 4 as soon as Phase 2 reaches staging. Effort figures are rough estimates for one developer.

| Phase | What changes, in plain words | Who | What users notice | Risk to live products | Rough effort |
| --- | --- | --- | --- | --- | --- |
| 0. Measure | Record how long each step takes for real questions, so we know where the time goes | Backend | Nothing | None | 1 day |
| 1. Tidy the engine | Stop doing the same work twice, run independent searches side by side, load the AI tools at startup, save logs after replying | Backend | Answers arrive somewhat sooner; content identical | Very low: same answers, checked against a test set | 2–3 days |
| 2. Streaming format (v2) | New answer format, only for requests with `response_version=2`: words appear as they are written | Backend | Nothing yet: no app asks for it | None: old apps never send the key | 3–4 days |
| 3. Lighter thinking (v2 only) | For v2 requests, skip steps that are not needed (e.g. rewriting a first question) and use a quicker AI model to write | Backend + a content reviewer | Nothing yet | None: v2 only, quality-checked first | 2–3 days + review |
| 4. Website and app adopt v2 | Website (React) and app (React Native) ask for `response_version=2` and show words as they arrive | FE web, FE app | Answers start appearing within about 2 s (target) | Low: each app has an off switch; old app versions untouched | 2–3 days each, plus app-store review |
| 5. Optional: chat with one book | A "talk to this book" mode like the Electronic Village app, skipping the library-wide search | Product + all | Even faster answers inside a chosen book | None: a new mode | To be scoped |

Version 1 stays switched on indefinitely. We retire it only when analytics show no traffic from old app versions.

## Backend technical spec

For the backend developer. All code is in `app/langchain/alwaraq.py`, `app/langchain/alwaraq_lib/` and `app/server/alwaraq_routes.py`.

### API contract

Same endpoint, same query parameters and `Sessiontoken` header as today, plus one new parameter:

| Parameter | Values | Default | Effect |
| --- | --- | --- | --- |
| `response_version` | `1`, `2` | `1` | `1` = today's JSON reply. `2` = `text/event-stream` reply with the events below |

v2 response headers: `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`. Any value other than `2` is treated as `1`.

| Event | When | `data` (one-line JSON) |
| --- | --- | --- |
| `meta` | Once, after books are chosen | `{"response_version":2,"scope":"book","document_id":"628","answer_mode":"evidence","language":"ar","books_searched":[{"bookId":"628","bookName":"…"}]}` |
| `progress` | At each step start | `{"stage":"understanding" \| "searching" \| "reading" \| "writing" \| "checking"}` |
| `delta` | Many times while writing | `{"text":"…next few words, may contain [P3] markers…"}` |
| `reset` | Rarely, between `delta`s | `{"reason":"searching_library"}`: throw away the text streamed so far. A follow-up was first answered from the previous answer's books, the answer had no evidence, and the server now searches the whole library and writes again. More `progress` and `delta` events follow. |
| `final` | Once, last | Exactly today's v1 JSON body (`status`, `query_id`, `answer`, `sources`, `follow_ups`, `hasMemory`, `timings_ms`, …) plus `"response_version":2` |
| `failure` | Instead of `final`, on error | `{"error":"…","status_code":404}` |

The stream always ends with exactly one `final` or one `failure`. The error event is named `failure`, not `error`, because browser and React Native EventSource libraries reserve `error` for connection problems. `final.answer.summary` is the checked text and replaces the streamed text: a streamed sentence can be dropped by verification. A client that ignores `reset` still ends right, because `final` replaces the text, but until then it shows the first attempt's "not found" text with the second attempt's text appended.

```text
event: meta
data: {"response_version":2,"scope":"book","document_id":"628","language":"ar",...}

event: progress
data: {"stage":"writing"}

event: delta
data: {"text":"ذكر المؤلف أن "}

event: final
data: {"status":"ok","query_id":"...","answer":{...},"sources":{...},"response_version":2,...}
```

### Phase 0 — measure

- Migration `006_query_log_timings.sql`: add nullable columns `timings jsonb` and `response_version smallint` to `alwaraq_query_log`. Additive only; existing rows and reads are unaffected.
- Write `timings` (already computed in `answer_question`) into the log. Add `time_to_first_token_ms` for v2.
- Pull p50 and p90 per step for library and single-book questions. That becomes the baseline table in this doc.

### Phase 1 — tidy the engine (v1 and v2)

1. Embed the standalone question once in `answer_question` and pass the vector to both `route_books` and `retrieve` (today `retrieve` embeds it again).
2. Load the embedding model at app startup (call `retrieval._get_model()` in a FastAPI startup hook) so the first request does not pay for it.
3. In `route_books`, submit the two `_profile_route` calls to the existing thread pool rather than running them in sequence.
4. In `retrieve`, run the library-wide `vector_search_passages` calls inside the thread pool too.
5. Move `_log_query` and `memory_service.save_exchange` to a background thread. Pre-generate `query_id` as a UUID in Python so it can still be returned immediately.
6. Acceptance: the 30-question test set (see Testing) gives the same `sources` and `status` before and after.

### Phase 2 — streaming (v2 only)

1. In `alwaraq_routes.py`, read `response_version`. If it is not `2`, run today's code path untouched.
2. For `2`, return a `StreamingResponse`. Run the pipeline in a worker thread that pushes events onto a queue; an async generator reads the queue and yields SSE lines.
3. Add an `on_event` callback argument (default `None`) to `answer_question`; v1 never passes it, so v1 behaviour is unchanged.
4. New `COMPOSE_STREAM_PROMPT` for v2: the model writes the readable answer with `[P#]` markers first, then a line `<<<CITATIONS>>>`, then the JSON (`sections`, `disagreements`, `follow_ups`). Stream only the text before the marker as `delta` events. No `response_format=json_object` on this call.
5. After the stream ends, parse the JSON part, run `verify_answer` as today, build the v1-shaped body, and send it as `final`.
6. Infrastructure: whatever sits in front of the API (nginx, load balancer, CDN) must not buffer `text/event-stream` and must allow at least 60 s idle time.

### Phase 3 — lighter thinking (v2 only, behind `ALWARAQ_V2_FAST`)

| Change | Setting | Default |
| --- | --- | --- |
| Skip the Understand AI call when there is no chat history and a `document_id` is given; use the rule-based language and keyword detection instead. Off: in testing it lost passages the rewrite step finds with its own knowledge | `ALWARAQ_V2_SKIP_UNDERSTAND` | `false` |
| Grade shorter passages, cut around the question's keywords (pool kept at v1's 30 after testing) | `ALWARAQ_V2_RERANK_CANDIDATES`, `ALWARAQ_V2_RERANK_CHARS` | `30`, `600` |
| Model that writes the answer (`gpt-4o-mini` tested faster but less accurate) | `ALWARAQ_V2_COMPOSE_MODEL` | `gpt-4o` (same as v1) |
| Cap sub-queries | `ALWARAQ_V2_MAX_QUERIES` | `3` |
| Whole-library questions always include the 2 books that best match the question's meaning, even when books named in the question fill the list (e.g. "When did Ibn Sina die?" names Ibn Sina, whose own books would push out the biographies that hold the date) | `ALWARAQ_V2_KEEP_VECTOR_BOOKS` | `2` |
| Questions about when or where a person died, was born or is buried also search the biographical dictionaries (الأعلام, وفيات الأعيان, تاريخ الإسلام, عيون الأنباء), follow-ups included. Empty value turns it off | `ALWARAQ_V2_BIOGRAPHY_BOOKS` | `511,102,141,79` |
| Follow-ups stay in the previous answer's books, but go to the whole library when no passage there answers directly, or when the written answer turns out to have no evidence (then the stream sends `reset`). The widened search leaves out the books that already failed | `ALWARAQ_V2_WIDEN_FOLLOW_UPS` | `true` |
| Master switch: `false` runs the full v1 pipeline and sends only `final` | `ALWARAQ_V2_FAST` | `true` |

## README for the website team (React)

Your current chat calls `GET /alwaraq/answer` and renders the JSON. Keep that code: in v2 the very same JSON arrives as the `final` event, so your existing answer renderer is reused unchanged. What is new is showing text while it is written.

### What changes for you

1. Add `response_version=2` to the request.
2. Read the reply as a stream with `fetch` (not `EventSource`: it cannot send the `Sessiontoken` header).
3. While `delta` events arrive, show the growing text in a plain "typing" bubble.
4. On `final`, replace the bubble with your existing answer component, fed with `final` exactly as you feed today's JSON.
5. Keep the old call behind a feature flag (`alwaraqStreaming`) so you can switch back without a release.

### Step 1 — the stream client (`alwaraqStream.ts`)

If the server has not been upgraded yet, it answers with plain JSON. The client spots that and calls `onFinal` with it, so the website can ship before the backend.

```ts
export type AlwaraqParams = {
  query: string;
  document_id?: string;
  context_book_id?: string;
  lang?: "ar" | "en";
  max_sources?: number;
};

export type AlwaraqHandlers = {
  onMeta?: (meta: any) => void;
  onProgress?: (stage: string) => void;
  onDelta?: (text: string) => void;
  onReset?: () => void; // drop the text streamed so far: a second attempt follows
  onFinal: (data: any) => void; // same shape as today's /alwaraq/answer JSON
  onFailure: (err: { error: string; status_code: number }) => void;
};

export async function askAlwaraqStream(
  baseUrl: string,
  params: AlwaraqParams,
  sessionToken: string | undefined,
  h: AlwaraqHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const qs = new URLSearchParams({ response_version: "2" });
  Object.entries(params).forEach(([k, v]) => v != null && v !== "" && qs.set(k, String(v)));

  let res: Response;
  try {
    res = await fetch(`${baseUrl}/alwaraq/answer?${qs}`, {
      headers: {
        Accept: "text/event-stream",
        ...(sessionToken ? { Sessiontoken: sessionToken } : {}),
      },
      signal,
    });
  } catch (e: any) {
    if (e?.name !== "AbortError") h.onFailure({ error: "Network error", status_code: 0 });
    return;
  }

  // Old server (or v2 switched off): plain JSON, handled like today.
  const type = res.headers.get("content-type") || "";
  if (!type.includes("text/event-stream") || !res.body) {
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}`, status_code: res.status }));
    data.status_code === 200 ? h.onFinal(data) : h.onFailure(data);
    return;
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let finished = false;
  while (true) {
    let chunk: ReadableStreamReadResult<string>;
    try {
      chunk = await reader.read();
    } catch (e: any) {
      if (e?.name !== "AbortError") h.onFailure({ error: "Connection lost", status_code: 0 });
      return; // aborted by the user or a newer question
    }
    const { value, done } = chunk;
    if (done) break;
    buffer += value;
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (event === "meta") h.onMeta?.(payload);
      else if (event === "progress") h.onProgress?.(payload.stage);
      else if (event === "delta") h.onDelta?.(payload.text);
      else if (event === "reset") h.onReset?.();
      else if (event === "final") { finished = true; h.onFinal(payload); }
      else if (event === "failure") { finished = true; h.onFailure(payload); }
    }
  }
  if (!finished) h.onFailure({ error: "Connection closed early", status_code: 0 });
}
```

### Step 2 — a hook for the chat screen (`useAlwaraqAnswer.ts`)

```tsx
import { useCallback, useRef, useState } from "react";
import { askAlwaraqStream, AlwaraqParams } from "./alwaraqStream";

export function useAlwaraqAnswer(baseUrl: string, sessionToken?: string) {
  const [streamText, setStreamText] = useState("");
  const [stage, setStage] = useState<string | null>(null);
  const [final, setFinal] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const ask = useCallback((params: AlwaraqParams) => {
    abortRef.current?.abort(); // a new question cancels the previous one
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStreamText(""); setFinal(null); setError(null); setStage("understanding");

    askAlwaraqStream(baseUrl, params, sessionToken, {
      onProgress: setStage,
      onDelta: (t) => setStreamText((prev) => prev + t),
      onReset: () => setStreamText(""),
      onFinal: (data) => { setFinal(data); setStage(null); },
      onFailure: (e) => { setError(e.error); setStage(null); },
    }, ctrl.signal);
  }, [baseUrl, sessionToken]);

  const stop = useCallback(() => abortRef.current?.abort(), []);
  return { ask, stop, streamText, stage, final, error };
}
```

### Step 3 — render it

```tsx
const { ask, streamText, stage, final, error } = useAlwaraqAnswer(API_URL, sessionToken);

{final ? (
  <AlwaraqAnswer data={final} />           // your EXISTING component, unchanged
) : streamText ? (
  <p dir="auto" className="typing">{stripMarkers(streamText)}</p>
) : stage ? (
  <Progress stage={stage} />              // e.g. "Searching the books…"
) : null}
{error && <ErrorBanner text={error} />}

// [P3] markers are linked to sources only in `final`; hide them while typing.
// Removes complete markers, and a half-arrived one at the very end ("[", "[P", "[P1").
const stripMarkers = (s: string) => s.replace(/\s*\[P\d+\]/g, "").replace(/\s*\[P?\d*$/, "");
```

### Things to know

- **The streamed text is a draft.** Always swap it for `final` when it arrives; fact-checking may remove a sentence.
- **Text is Arabic or English.** Keep `dir="auto"` on the typing bubble, as on your answer bubble.
- **Feature flag.** `if (flags.alwaraqStreaming) useAlwaraqAnswer(...) else` your current call. Turning the flag off restores today's behaviour with no deploy.
- **Browser support.** `TextDecoderStream` needs Chrome 71+, Safari 14.1+ or Firefox 105+. For older browsers, fall back to the current call.
- **Feedback, history and memory** endpoints are unchanged; use `final.query_id` exactly as you use `query_id` today.

## README for the app team (React Native)

Same idea as the website: ask with `response_version=2`, show text while it arrives, then hand `final` to your existing answer component. The difference: React Native's built-in `fetch` cannot read a reply while it is still arriving, so we use the small library [react-native-sse](https://github.com/binaryminds/react-native-sse), which can also send the `Sessiontoken` header.

App versions already installed never send the key and keep working exactly as today. Nothing needs to happen for them.

### Step 1 — install

```bash
npm install react-native-sse
# iOS
cd ios && pod install
```

### Step 2 — the stream client (`alwaraqStream.ts`)

If the stream fails or ends before `final`, the client calls your existing v1 function, so the user still gets an answer.

```ts
import EventSource from "react-native-sse";
import { askAlwaraqV1 } from "./alwaraqApi"; // your CURRENT function that calls /alwaraq/answer

type AlwaraqEvent = "meta" | "progress" | "delta" | "reset" | "final" | "failure";

export type AlwaraqParams = {
  query: string;
  document_id?: string;
  context_book_id?: string;
  lang?: "ar" | "en";
  max_sources?: number;
};

export type AlwaraqHandlers = {
  onProgress?: (stage: string) => void;
  onDelta?: (text: string) => void;
  onReset?: () => void; // drop the text streamed so far: a second attempt follows
  onFinal: (data: any) => void; // same shape as today's /alwaraq/answer JSON
  onFailure: (err: { error: string; status_code: number }) => void;
};

// RN's URLSearchParams is incomplete on older versions: build the query by hand.
const toQuery = (o: Record<string, unknown>) =>
  Object.entries(o)
    .filter(([, v]) => v != null && v !== "")
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join("&");

export function askAlwaraqStream(
  baseUrl: string,
  params: AlwaraqParams,
  sessionToken: string | undefined,
  h: AlwaraqHandlers,
): () => void {
  let done = false;
  const url = `${baseUrl}/alwaraq/answer?${toQuery({ ...params, response_version: 2 })}`;
  const es = new EventSource<AlwaraqEvent>(url, {
    headers: sessionToken ? { Sessiontoken: sessionToken } : {},
    pollingInterval: 0, // one question = one stream; never auto-reconnect
  });

  // Safety net: a stream that stalls without `final` falls back after 90 s.
  const timer = setTimeout(() => fallbackToV1(), 90_000);
  const finish = () => { done = true; clearTimeout(timer); es.removeAllEventListeners(); es.close(); };
  const fallbackToV1 = async () => {
    if (done) return;
    finish();
    try {
      const data = await askAlwaraqV1(params, sessionToken);
      data.status_code === 200 ? h.onFinal(data) : h.onFailure(data);
    } catch {
      h.onFailure({ error: "Network error", status_code: 0 });
    }
  };

  es.addEventListener("progress", (e) => h.onProgress?.(JSON.parse(e.data!).stage));
  es.addEventListener("delta", (e) => h.onDelta?.(JSON.parse(e.data!).text));
  es.addEventListener("reset", () => h.onReset?.());
  es.addEventListener("final", (e) => { h.onFinal(JSON.parse(e.data!)); finish(); });
  es.addEventListener("failure", (e) => { h.onFailure(JSON.parse(e.data!)); finish(); });
  // Connection-level problems (old server, proxy, timeout): answer the v1 way.
  es.addEventListener("error", fallbackToV1);
  es.addEventListener("close", fallbackToV1);

  return () => { if (!done) finish(); }; // call to cancel (screen closed, new question)
}
```

### Step 3 — use it in the chat screen

```tsx
const [streamText, setStreamText] = useState("");
const [stage, setStage] = useState<string | null>(null);
const [final, setFinal] = useState<any>(null);
const cancelRef = useRef<() => void>();

useEffect(() => () => cancelRef.current?.(), []); // cancel when the screen unmounts

const ask = (query: string) => {
  cancelRef.current?.();
  setStreamText(""); setFinal(null); setStage("understanding");
  const send = remoteConfig.alwaraqStreaming ? askAlwaraqStream : askViaV1Wrapper;
  cancelRef.current = send(API_URL, { query, document_id: bookId }, sessionToken, {
    onProgress: setStage,
    onDelta: (t) => setStreamText((p) => p + t),
    onReset: () => setStreamText(""),
    onFinal: (d) => { setFinal(d); setStage(null); },
    onFailure: (e) => { showError(e.error); setStage(null); },
  });
};

return final ? (
  <AlwaraqAnswer data={final} />                       // your EXISTING component
) : streamText ? (
  <Text style={{ writingDirection: "auto" }}>{stripMarkers(streamText)}</Text>
) : stage ? (
  <ProgressLabel stage={stage} />
) : null;
```

`stripMarkers` is the same helper as in the website README. `askViaV1Wrapper` is your current call wrapped to the same handler shape, so the remote flag can switch between them.

### Things to know

- **Ship order.** Release the app after v2 is live on the production API. The v1 fallback covers you if it is not, but the user then waits for a failed stream first.
- **Remote switch.** Read `alwaraqStreaming` from remote config (Firebase Remote Config or our own settings endpoint). App-store releases take days; a remote switch takes minutes.
- **Test on a release build.** Debug network inspectors (such as Flipper's network plugin) can hold the stream back and make all text arrive at once.
- **Long Arabic answers.** Append to state at most every ~50 ms if the screen stutters on older Android phones (collect deltas in a ref, flush on a timer).
- **Feedback, history and memory** endpoints are unchanged; use `final.query_id` as today.

## Testing, rollout and rollback

Each phase goes live only when its checks pass, and every step can be undone in minutes.

### Before any change

- [ ] Build a test set of 30 real questions: Arabic and English, single book and whole library, first questions and follow-ups, one "write me a blurb" request.
- [ ] Save today's v1 answers to that set as the reference.
- [ ] Record baseline timings (Phase 0).

### Phase 1 (affects everyone, so the strictest check)

- [ ] Same `status` and the same cited sources as the reference for all 30 questions.
- [ ] A current website and a current app build, unchanged, work against staging.
- [ ] Deploy; compare p50 and p90 timings with the baseline after one day.

### Phases 2–3 (v2 only)

- [ ] A request without `response_version` returns exactly the v1 JSON (automated test).
- [ ] A v2 stream always ends in one `final` or one `failure`, including on errors and empty results.
- [ ] A follow-up the last books cannot answer ("Who was Ibn Sina?" then "When did he die?") streams a `reset`, then an answer from the whole library; the app clears the first text.
- [ ] With `ALWARAQ_V2_FAST=false`, v2 returns only a `final` event built from the full v1 pipeline.
- [ ] A content reviewer compares v2 and v1 answers on the test set and signs off on quality.
- [ ] Streaming works through the real production proxy (no buffering).

### Phase 4 (website and app)

- [ ] Website: flag on for staff only, then 10% of users, then everyone.
- [ ] App: release with the remote switch off; turn it on for staff, then everyone.
- [ ] Watch time to first word, error rate and thumbs-down rate for one week.

### If something goes wrong

| Problem | Undo | Time |
| --- | --- | --- |
| v2 answers look worse | Set `ALWARAQ_V2_FAST=false` on the server | Minutes |
| Streaming breaks on website or app | Turn off `alwaraqStreaming` | Minutes |
| Phase 1 changed v1 answers | Redeploy the previous backend version | Minutes |

## Housekeeping: secrets in the code

`app/langchain/chatmodel.py` contains the production database password and a Groq API key written directly in the code. Anyone with access to the repository, or its history, can read them. This is separate from the speed work, but it should be fixed first.

- [ ] Change the database password for the `aibook` user on the RDS instance.
- [ ] Revoke the Groq key in the Groq console (it is commented out, but still valid until revoked).
- [ ] Read both from environment variables, as `alwaraq_lib/db.py` already does.
- [ ] Note: removing them from the file does not remove them from git history; changing the password and revoking the key is what makes them useless.
