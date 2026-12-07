"""
Ask Alwaraq — cited research answers over the Alwaraq library.

Independent of chroma_store.py (/chromadb/answer) and every other domain
module. It READS the same `books` vector table, and writes only to its own
`alwaraq_*` tables and to the shared memory tables via app.memory.service.

Pipeline (see implementionPlan.md §5):
  1. understand  – rewrite follow-ups using history, sub-queries, keywords
  2. scope       – one book (document_id) or route to top-N books (library)
  3. retrieve    – hybrid vector + keyword search, RRF fusion
  4. rerank      – LLM relevance grading, per-book cap in library scope
  5. compose     – JSON answer where every claim cites passage ids
  6. verify      – drop unsupported quotes/claims, assign confidence
  7. log/memory  – alwaraq_query_log + session memory (Sessiontoken), written
                   after the reply is built, on a background writer thread

response_version=2 runs the same pipeline with
`fast=True`: lighter settings, and the answer streamed as it is written through
`on_event`. Without it (every live client) nothing here changes shape.
"""

import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from psycopg2 import errors as pg_errors

from app.langchain.alwaraq_lib import (
    book_facts,
    book_names,
    catalogue_router,
    db,
    prompts,
    recommend,
    retrieval,
    search_index,
    summary_cache,
)
from app.langchain.alwaraq_lib.normalize import (
    detect_language,
    literal_terms,
    is_life_event_question,
    question_keywords,
    requested_content_language,
)
from app.langchain.alwaraq_lib.verify import (
    strip_unknown_markers,
    verify_answer,
    verify_composition,
)
from app.memory import repository as memory_repository
from app.memory import service as memory_service

MEMORY_DOMAIN = "alwaraq"

# Questions that ask to be written for, not cited to. These are answered in
# "composed" mode: the library's own books are the material, the piece is ours.
GENERATIVE_INTENTS = {"compose", "reading_plan"}
INTENTS = {"fact", "trace", "compare", "reading_plan", "earliest_use", "define", "compose", "other"}

MAIN_MODEL = os.getenv("ALWARAQ_MAIN_MODEL", "gpt-4o")
FAST_MODEL = os.getenv("ALWARAQ_FAST_MODEL", "gpt-4o-mini")
MAX_PASSAGES = int(os.getenv("ALWARAQ_MAX_PASSAGES", "12"))
ROUTE_TOP_BOOKS = int(os.getenv("ALWARAQ_ROUTE_TOP_BOOKS", "8"))
RERANK_CANDIDATES = int(os.getenv("ALWARAQ_RERANK_CANDIDATES", "30"))
PER_BOOK_CAP = 4
PERMALINK_TEMPLATE = os.getenv("ALWARAQ_PERMALINK_TEMPLATE", "")  # e.g. https://…?bookId={book_id}&page={page}
# How many of the session's previous library answers contribute pinned books.
SESSION_BOOK_LOOKBACK = int(os.getenv("ALWARAQ_SESSION_BOOK_LOOKBACK", "3"))
# How many of them a follow-up question is narrowed to.
FOLLOW_UP_BOOKS_MAX = int(os.getenv("ALWARAQ_FOLLOW_UP_BOOKS", "3"))
# Seconds an answer waits for the names of the books it searched. The upstream
# endpoint builds the whole book before sending a byte (~7s to first byte), so
# waiting is a poor trade and the default is not to: the lookups still start,
# in parallel, and land within seconds — in time for the next question. Fill the
# catalogue ahead of time instead (backfill_book_names) and none of this runs.
NAME_BUDGET_S = float(os.getenv("ALWARAQ_NAME_BUDGET_S", "0"))

# ── response_version=2 ("fast") settings ──────────────────────────────────────
# Master switch. Off: a v2 request runs the v1 pipeline and gets only `final`.
V2_FAST = os.getenv("ALWARAQ_V2_FAST", "true").lower() not in ("0", "false", "no")
# No history + a chosen book: skip the rewrite call (~3–4 s). Off by default:
# measured on book 67, "مدينة الزيتون" was then searched without the rewrite's
# knowledge that it is in China, and the right passage was never found.
V2_SKIP_UNDERSTAND = os.getenv("ALWARAQ_V2_SKIP_UNDERSTAND", "false").lower() in ("1", "true", "yes")
# Grading pool and writing model are the same as v1's: with 15 passages and
# gpt-4o-mini, a 16-question test gave narrower answers and one confidently
# wrong date taken from a passage about someone else (2026-12-04).
V2_RERANK_CANDIDATES = int(os.getenv("ALWARAQ_V2_RERANK_CANDIDATES", str(RERANK_CANDIDATES)))
V2_RERANK_CHARS = int(os.getenv("ALWARAQ_V2_RERANK_CHARS", "600"))
V2_COMPOSE_MODEL = os.getenv("ALWARAQ_V2_COMPOSE_MODEL", MAIN_MODEL)
V2_MAX_QUERIES = int(os.getenv("ALWARAQ_V2_MAX_QUERIES", "3"))
# A follow-up searches only the books of the previous answer. When none of
# their passages directly answers it (none graded 3), search the whole library
# instead, those books kept in. "Who was Ibn Sina?" -> "When did he die?" had
# only al-Qanun (his medical book, no biography) to search, and found nothing.
# Library routing in v2 always keeps this many of the best vector-routed books.
V2_KEEP_VECTOR_BOOKS = int(os.getenv("ALWARAQ_V2_KEEP_VECTOR_BOOKS", "2"))
# Biographical dictionaries searched as well, in v2, when a question asks when or
# where a person died, was born or is buried: الأعلام, وفيات الأعيان,
# تاريخ الإسلام, عيون الأنباء. Empty turns it off.
V2_BIOGRAPHY_BOOKS = [b.strip() for b in os.getenv("ALWARAQ_V2_BIOGRAPHY_BOOKS", "511,102,141,79").split(",") if b.strip()]
# "Who wrote this book?", "how many pages?": answered in v2 from the book list's
# facts (alwaraq_book_facts) with no search and no AI call.
V2_BOOK_FACTS = os.getenv("ALWARAQ_V2_BOOK_FACTS", "true").lower() not in ("0", "false", "no")
# Questions answered from the book list or with no search at all, before the
# deep pipeline (catalogue_router.py): "hi", "do you have لسان العرب?",
# "books by al-Jahiz", "how many books are in the library?".
V2_CATALOGUE_ROUTER = os.getenv("ALWARAQ_V2_CATALOGUE_ROUTER", "true").lower() not in ("0", "false", "no")
# "Suggest a thriller", "a book for a 10 year old girl": picked from book cards
# (migration 009, recommend.py) by the fast model, instead of searching passages.
V2_RECOMMEND = os.getenv("ALWARAQ_V2_RECOMMEND", "true").lower() not in ("0", "false", "no")
V2_RECOMMEND_MODEL = os.getenv("ALWARAQ_V2_RECOMMEND_MODEL", FAST_MODEL)
# Layer 2: after the understand step, its standalone question ("Which books did
# Ibn Battuta write?" for "Which books did he write?") gets the same book-list
# answers before any search.
V2_CATALOGUE_AFTER_UNDERSTAND = os.getenv("ALWARAQ_V2_CATALOGUE_AFTER_UNDERSTAND", "true").lower() not in (
    "0", "false", "no")
# "summary of this book" (11% of questions): the first good summary of a book is
# stored (migration 010, summary_cache.py) and given again, instead of the deep
# pipeline each time. Plain summary questions only; kept for _DAYS days.
V2_SUMMARY_CACHE = os.getenv("ALWARAQ_V2_SUMMARY_CACHE", "true").lower() not in ("0", "false", "no")
V2_SUMMARY_CACHE_DAYS = int(os.getenv("ALWARAQ_V2_SUMMARY_CACHE_DAYS", "30"))
V2_WIDEN_FOLLOW_UPS = os.getenv("ALWARAQ_V2_WIDEN_FOLLOW_UPS", "true").lower() not in ("0", "false", "no")
V1_MAX_QUERIES = 5

_llms: dict = {}
_stream_llms: dict = {}
_llm_lock = threading.Lock()

# Log and memory writes happen after the reply is ready. One worker keeps them
# in the order the answers were given.
_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alwaraq-writer")
# A session's turn still being saved. Its next question waits for it, or a quick
# follow-up (a tapped suggestion) would be answered without the turn before it.
# Saving can take seconds: past 10 messages it asks the LLM for a summary.
_pending: dict = {}
_pending_lock = threading.Lock()
PENDING_WAIT_S = float(os.getenv("ALWARAQ_PENDING_WAIT_S", "8"))


class AlwaraqError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class AlwaraqCancelled(Exception):
    """The streaming client went away; stop spending tokens on it."""


def _after_reply(fn, *args, session_token: str | None = None) -> None:
    def _run():
        try:
            fn(*args)
        except Exception as e:  # a failed write must never surface to a reader
            print(f"[alwaraq] Background write failed: {e}")

    future = _writer.submit(_run)
    if session_token:
        with _pending_lock:
            _pending[session_token] = future

        def _forget(done, token=session_token):
            with _pending_lock:
                if _pending.get(token) is done:
                    del _pending[token]

        future.add_done_callback(_forget)


def _wait_for_previous_turn(session_token: str | None) -> None:
    """Let this session's last turn finish saving before its history is read."""
    if not session_token:
        return
    with _pending_lock:
        future = _pending.get(session_token)
    if future is None or future.done():
        return
    started = time.time()
    try:
        future.result(timeout=PENDING_WAIT_S)
        print(f"[alwaraq] Waited {int((time.time() - started) * 1000)}ms for the previous turn to be saved")
    except Exception:
        print(f"[alwaraq] Previous turn still saving after {PENDING_WAIT_S}s; answering with the history so far")


def _new_query_id() -> str:
    return str(uuid.uuid4())


def warm_up() -> None:
    """Load the embedding model ahead of the first question."""
    try:
        retrieval.warm_up()
        print("[alwaraq] Embedding model loaded")
    except Exception as e:
        print(f"[alwaraq] Warm-up failed (first question will load it): {e}")


# ── LLM helpers ───────────────────────────────────────────────────────────────


def _get_llm(model: str):
    if model not in _llms:
        with _llm_lock:
            if model not in _llms:
                from langchain_openai import ChatOpenAI

                _llms[model] = ChatOpenAI(model=model, temperature=0).bind(
                    response_format={"type": "json_object"}
                )
    return _llms[model]


def _get_stream_llm(model: str):
    if model not in _stream_llms:
        with _llm_lock:
            if model not in _stream_llms:
                from langchain_openai import ChatOpenAI

                _stream_llms[model] = ChatOpenAI(model=model, temperature=0, stream_usage=True)
    return _stream_llms[model]


def _parse_json(content: str) -> dict:
    content = (content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(content[start : end + 1])


def _stream_two_part(model: str, prompt: str, usage: dict, on_delta, cancelled=None) -> dict:
    """
    Run a *_STREAM_PROMPT: prose, STREAM_DELIMITER, JSON.

    The prose is passed to `on_delta` piece by piece as it is written; nothing
    after the delimiter is. Returns the JSON part with the prose as "summary",
    the same dict the JSON-only prompts return.
    """
    delimiter = prompts.STREAM_DELIMITER
    hold = len(delimiter) - 1  # a delimiter split across chunks must not leak out
    full, sent, prose_end = "", 0, None
    for chunk in _get_stream_llm(model).stream(prompt):
        if cancelled is not None and cancelled.is_set():
            raise AlwaraqCancelled()
        meta = getattr(chunk, "usage_metadata", None) or {}
        usage["tokens_in"] += int(meta.get("input_tokens", 0) or 0)
        usage["tokens_out"] += int(meta.get("output_tokens", 0) or 0)
        piece = chunk.content if isinstance(chunk.content, str) else ""
        if not piece:
            continue
        full += piece
        if prose_end is not None:
            continue
        idx = full.find(delimiter)
        if idx >= 0:
            prose_end = idx
            upto = idx
        else:
            upto = max(sent, len(full) - hold)
        if upto > sent:
            on_delta(full[sent:upto])
            sent = upto

    if prose_end is None:  # the model never wrote the delimiter: all of it is prose
        if len(full) > sent:
            on_delta(full[sent:])
        print("[alwaraq] Streamed reply had no citations part")
        return {"summary": full.strip(), "sections": [], "disagreements": [], "follow_ups": []}

    try:
        data = _parse_json(full[prose_end + len(delimiter) :])
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[alwaraq] Streamed citations part did not parse: {e}")
        data = {}
    data["summary"] = full[:prose_end].strip()
    return data


def _invoke_json(model: str, prompt: str, usage: dict) -> dict:
    response = _get_llm(model).invoke(prompt)
    meta = getattr(response, "usage_metadata", None) or {}
    usage["tokens_in"] += int(meta.get("input_tokens", 0) or 0)
    usage["tokens_out"] += int(meta.get("output_tokens", 0) or 0)
    content = (response.content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()
    return json.loads(content)


# ── Steps ────────────────────────────────────────────────────────────────────


def _default_understanding(question: str) -> dict:
    """What the pipeline works with when the rewrite step is skipped or fails."""
    return {
        "standalone_question": question,
        "language": detect_language(question),
        "intent": "other",
        "entities": [],
        "time_range_ah": None,
        "sub_queries": [question],
        "keywords": [],
        "candidate_books": [],
        "content_language": None,
        "about_open_book": False,
        "about_previous_answer": False,
    }


def _understand(
    question: str, history: str, library_scope: bool, usage: dict, open_book_title: str | None = None
) -> dict:
    fallback = _default_understanding(question)
    prompt = prompts.UNDERSTAND_PROMPT.format(
        history_block=prompts.history_block(history),
        open_book_block=prompts.open_book_block(open_book_title),
        question=question,
        scope_description=(
            "the whole library (books must be chosen)" if library_scope else "a single book chosen by the user"
        ),
        candidate_books_instruction=(
            prompts.CANDIDATE_BOOKS_LIBRARY if library_scope else prompts.CANDIDATE_BOOKS_BOOK
        ),
    )
    try:
        data = _invoke_json(FAST_MODEL, prompt, usage)
    except Exception as e:
        print(f"[alwaraq] Understand step failed, using raw question: {e}")
        return fallback

    out = dict(fallback)
    for key in fallback:
        if data.get(key) not in (None, "", []):
            out[key] = data[key]
    out["standalone_question"] = str(out["standalone_question"]).strip() or question
    out["language"] = out["language"] if out["language"] in ("ar", "en") else fallback["language"]
    out["intent"] = out["intent"] if out["intent"] in INTENTS else "other"
    out["about_open_book"] = bool(out["about_open_book"]) and bool(open_book_title)
    out["about_previous_answer"] = bool(out["about_previous_answer"]) and bool(history)
    out["content_language"] = out["content_language"] if out["content_language"] in ("ar", "en") else None
    for key in ("entities", "sub_queries", "keywords", "candidate_books"):
        out[key] = [str(x) for x in out[key] if str(x).strip()] if isinstance(out[key], list) else []
    return out


def _rerank(
    question: str, candidates: list[dict], usage: dict, max_chars: int = 1800, focus_terms: list[str] | None = None
) -> list[dict]:
    """
    Adds 'relevance' (0–3) to each candidate. On failure keeps RRF order with relevance=None.
    focus_terms: show the grader the part of each long passage around these words.
    """
    for i, p in enumerate(candidates):
        p["rerank_id"] = f"C{i + 1}"
    prompt = prompts.RERANK_PROMPT.format(
        question=question,
        passages=prompts.format_passages(
            candidates, label_key="rerank_id", max_chars=max_chars, focus_terms=focus_terms
        ),
    )
    try:
        scores = _invoke_json(FAST_MODEL, prompt, usage).get("scores") or {}
    except Exception as e:
        print(f"[alwaraq] Rerank failed, keeping fusion order: {e}")
        for p in candidates:
            p["relevance"] = None
        return candidates
    for p in candidates:
        try:
            p["relevance"] = int(scores.get(p["rerank_id"], 0))
        except (TypeError, ValueError):
            p["relevance"] = 0
    return candidates


def select_passages(candidates: list[dict], max_sources: int, per_book_cap: int | None) -> list[dict]:
    """Keep relevance >= 2 (or all, if rerank failed), best first, with an optional per-book cap."""
    if any(p.get("relevance") is not None for p in candidates):
        pool = [p for p in candidates if (p.get("relevance") or 0) >= 2]
        pool.sort(key=lambda p: (-(p.get("relevance") or 0), -p.get("rrf", 0)))
    else:
        pool = list(candidates)
    selected, per_book = [], {}
    for p in pool:
        doc = p["document_id"]
        if per_book_cap and per_book.get(doc, 0) >= per_book_cap:
            continue
        per_book[doc] = per_book.get(doc, 0) + 1
        selected.append(p)
        if len(selected) >= max_sources:
            break
    return selected


def _compose(
    question: str, history: str, language: str, passages: list[dict], usage: dict,
    on_delta=None, cancelled=None,
) -> dict:
    """With `on_delta` (v2), the answer is streamed and written by V2_COMPOSE_MODEL."""
    template = prompts.COMPOSE_STREAM_PROMPT if on_delta else prompts.COMPOSE_PROMPT
    prompt = template.format(
        answer_language_name=prompts.LANGUAGE_NAMES.get(language, "Arabic"),
        history_block=prompts.history_block(history),
        question=question,
        passages=prompts.format_passages(passages, label_key="label", max_chars=2500),
    )
    if on_delta:
        return _stream_two_part(V2_COMPOSE_MODEL, prompt, usage, on_delta, cancelled)
    return _invoke_json(MAIN_MODEL, prompt, usage)


def _compose_piece(
    question: str, history: str, language: str, passages: list[dict], books: list[dict], usage: dict,
    on_delta=None, cancelled=None,
) -> dict:
    """Write what the reader asked for, out of the library's own books."""
    template = prompts.COMPOSITION_STREAM_PROMPT if on_delta else prompts.COMPOSITION_PROMPT
    prompt = template.format(
        answer_language_name=prompts.LANGUAGE_NAMES.get(language, "Arabic"),
        history_block=prompts.history_block(history),
        question=question,
        books_block=prompts.books_block(books),
        passages=prompts.format_passages(passages, label_key="label", max_chars=2500),
    )
    if on_delta:
        return _stream_two_part(V2_COMPOSE_MODEL, prompt, usage, on_delta, cancelled)
    return _invoke_json(MAIN_MODEL, prompt, usage)


# ── Formatting ───────────────────────────────────────────────────────────────


def _book_meta(document_id: str, language: str) -> dict:
    info = retrieval.get_book_info(document_id) or {}
    if language == "en":
        title = info.get("title_en") or info.get("title_ar")
        author = info.get("author_en") or info.get("author_ar")
    else:
        title = info.get("title_ar") or info.get("title_en")
        author = info.get("author_ar") or info.get("author_en")
    return {"book_id": info.get("book_id") or document_id, "book": title or document_id, "author": author}


def _book_name(document_id: str, language: str) -> str | None:
    info = retrieval.get_book_info(document_id)
    if not info:
        return None
    if language == "en":
        return info.get("title_en") or info.get("title_ar")
    return info.get("title_ar") or info.get("title_en")


def ensure_book_names(document_ids: list[str], language: str) -> None:
    """
    Start the lookup for any of these books whose name is not in the catalogue.

    They are fetched in parallel and, with the default budget of 0, nothing is
    waited for: this answer still shows the bare ids, the next one shows names.
    Raise ALWARAQ_NAME_BUDGET_S to let the answer wait (about 10s covers a
    library-scope set of 8), or fill the catalogue in advance instead.
    """
    missing = [d for d in dict.fromkeys(document_ids) if not _book_name(d, language)]
    if not missing:
        return
    saved = book_names.ensure_names(missing, NAME_BUDGET_S, retrieval.invalidate_catalogue)
    retrieval.invalidate_catalogue()
    print(f"[alwaraq] Book names: {len(missing)} missing, {saved} resolved within {NAME_BUDGET_S}s")


def _book_refs(document_ids: list[str], language: str) -> list[dict]:
    """[{"bookId", "bookName"}]; a name still missing is looked up in the background."""
    refs, missing = [], []
    for doc_id in document_ids:
        name = _book_name(doc_id, language)
        if not name:
            missing.append(doc_id)
        refs.append({"bookId": doc_id, "bookName": name})
    if missing:
        book_names.request_names(missing, on_saved=retrieval.invalidate_catalogue)
    return refs


def _permalink(book_id: str, page) -> str | None:
    if not PERMALINK_TEMPLATE or page is None:
        return None
    return PERMALINK_TEMPLATE.format(book_id=book_id, page=page)


def _source_entry(p: dict, language: str, quotes: list[dict] | None) -> dict:
    meta = _book_meta(p["document_id"], language)
    first = (quotes or [None])[0] or {}
    page = retrieval.page_at(p, first.get("text"))
    return {
        "document_id": p["document_id"],
        "book_id": meta["book_id"],
        "book": meta["book"],
        "author": meta["author"],
        "volume": p.get("volume"),
        "page": page,
        "chapter": p.get("chapter"),
        "citation_level": p["citation_level"],
        "quote": first.get("text"),
        "quote_verbatim": first.get("verbatim"),
        "context_before": first.get("context_before", ""),
        "context_after": first.get("context_after", ""),
        "quotes": [q["text"] for q in quotes or []],
        "text": p["text"],
        "passage_id": p.get("passage_id"),
        "permalink": _permalink(meta["book_id"], page),
    }


def _compact_for_memory(summary: str, sources: dict) -> str:
    """Short answer + source line saved to memory (not the full JSON)."""
    refs = []
    for s in sources.values():
        ref = s["book"]
        if s.get("page") is not None:
            ref += f" ج{s.get('volume') or '-'} ص{s['page']}"
        refs.append(ref)
    refs = list(dict.fromkeys(refs))
    text = re.sub(r"\s*\[P\d+\]", "", summary or "").strip()
    return f"{text}\nSources: {'; '.join(refs)}" if refs else text


def recent_session_books(session_token: str | None) -> list[str]:
    """
    Books that answered this session's recent library questions.

    Routing otherwise starts from scratch every turn, so a follow-up ("who
    wrote it?") can be routed away from the very book that supplied the quote
    it is asking about. These books are kept in the routed set.
    """
    if not session_token:
        return []
    try:
        rows = db.fetch_all(
            """
            SELECT answer -> 'books_cited' AS books
            FROM alwaraq_query_log
            WHERE session_token = %s AND document_id IS NULL
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (session_token, SESSION_BOOK_LOOKBACK),
        )
    except Exception as e:  # a cold log table must not stop an answer
        print(f"[alwaraq] Recent-session books unavailable: {e}")
        return []
    out: list[str] = []
    for row in rows:
        for book in row.get("books") or []:
            if isinstance(book, str) and book and book not in out:
                out.append(book)
    return out


# ── Logging ──────────────────────────────────────────────────────────────────


_LOG_COLUMNS = (
    "id, session_token, endpoint, question, document_id, retrieved_ids, answer, "
    "confidence, latency_ms, tokens_in, tokens_out"
)
_LOG_VALUES = "%s::uuid, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s"


def _log_query(entry: dict) -> str | None:
    """
    Insert one row with the id the reply already carries (entry["id"]).
    The timings and response_version columns come with migration 006; until it
    is applied the row is written without them.
    """
    params = (
        entry["id"],
        entry.get("session_token"),
        entry["endpoint"],
        entry["question"],
        entry.get("document_id"),
        json.dumps(entry.get("retrieved_ids") or [], ensure_ascii=False),
        json.dumps(entry.get("answer") or {}, ensure_ascii=False, default=str),
        entry.get("confidence"),
        entry.get("latency_ms"),
        entry.get("tokens_in"),
        entry.get("tokens_out"),
    )
    try:
        try:
            db.execute(
                f"INSERT INTO alwaraq_query_log ({_LOG_COLUMNS}, timings, response_version) "
                f"VALUES ({_LOG_VALUES}, %s::jsonb, %s)",
                params + (json.dumps(entry.get("timings") or {}), entry.get("response_version") or 1),
            )
        except pg_errors.UndefinedColumn:
            db.execute(f"INSERT INTO alwaraq_query_log ({_LOG_COLUMNS}) VALUES ({_LOG_VALUES})", params)
        return entry["id"]
    except Exception as e:
        print(f"[alwaraq] Query log write failed (answer still returned): {e}")
        return None


# ── Public API ───────────────────────────────────────────────────────────────


def answer_question(
    query: str,
    document_id: str | None = None,
    session_token: str | None = None,
    lang: str | None = None,
    max_sources: int | None = None,
    context_book_id: str | None = None,
    response_version: int = 1,
    fast: bool = False,
    on_event=None,
    cancelled: threading.Event | None = None,
) -> tuple[dict, int]:
    """
    The reply is the same dict for every response_version. The v2 extras:
      response_version  recorded in the query log
      fast              the lighter V2_* settings
      on_event          callback(event, data) for "meta", "progress" and "delta";
                        with it the answer is streamed by the composer as written
      cancelled         set by the caller when the streaming client has gone
    """
    started = time.time()
    usage = {"tokens_in": 0, "tokens_out": 0}
    timings: dict[str, int] = {}
    mark = [time.time()]

    def _lap(stage: str):
        now = time.time()
        timings[stage] = timings.get(stage, 0) + int((now - mark[0]) * 1000)  # a widened search runs twice
        mark[0] = now

    def _emit(event: str, data: dict):
        if on_event is None:
            return
        if cancelled is not None and cancelled.is_set():
            raise AlwaraqCancelled()
        on_event(event, data)

    def _on_delta(text: str):
        if "first_token" not in timings:
            timings["first_token"] = int((time.time() - started) * 1000)
        _emit("delta", {"text": text})

    stream_answer = _on_delta if on_event is not None else None

    query = (query or "").strip()
    document_id = (document_id or "").strip() or None
    # The book the reader has open, even when they are searching the whole
    # library. Without it "this novel" has no referent at all.
    context_book_id = (context_book_id or "").strip() or None
    max_sources = max(1, min(int(max_sources or MAX_PASSAGES), 20))
    library_scope = document_id is None

    if not query:
        return {"error": "query is required"}, 400

    try:
        # ── Memory: load ──────────────────────────────────────────────────────
        history = ""
        if session_token:
            _wait_for_previous_turn(session_token)
            try:
                history = memory_service.load_context(session_token=session_token, domain=MEMORY_DOMAIN)
            except Exception as e:
                print(f"[alwaraq] Memory load failed, answering statelessly: {e}")

        # ── 0. Book list (v2): what needs no search of the books ──────────────
        if fast and (V2_BOOK_FACTS or V2_CATALOGUE_ROUTER):
            # With history, "who wrote it?" may mean the last answer's book, not
            # the one on screen: only a named or chosen book is taken as given.
            reply = _answer_from_catalogue(
                query, lang, document_id, None if history else context_book_id,
                session_token, response_version, started, _emit, _on_delta,
                timings=timings, defer_follow_ups=bool(history),
            )
            if reply is not None:
                return reply, 200

        # ── 0b. A stored book summary (v2) ────────────────────────────────────
        summary_key = None  # (book, language) of a summary question to store the answer to
        if fast and V2_SUMMARY_CACHE:
            reply, summary_key = _answer_from_summary_cache(
                query, lang, document_id, None if history else context_book_id,
                session_token, response_version, started, _emit, _on_delta,
                timings=timings, in_conversation=bool(history),
            )
            if reply is not None:
                return reply, 200

        # ── 1. Understand ─────────────────────────────────────────────────────
        _emit("progress", {"stage": "understanding"})
        # A first question about a chosen book has nothing to resolve: no
        # pronouns from history, no scope to pick. v2 skips the rewrite call.
        skip_understand = fast and V2_SKIP_UNDERSTAND and not history and document_id is not None
        if skip_understand:
            understanding = _default_understanding(query)
            # The rewrite step's keywords are what find names and places
            # literally; without it, take the question's own content words.
            understanding["keywords"] = question_keywords(query)
        else:
            open_book_title = (
                _book_meta(context_book_id, detect_language(query))["book"] if context_book_id else None
            )
            understanding = _understand(query, history, library_scope, usage, open_book_title)
        _lap("understand")
        standalone = understanding["standalone_question"]
        # Detected in code: the LLM is unreliable at reporting the question's language.
        language = lang if lang in ("ar", "en") else detect_language(query)
        # Asking to be written for ("a two-line hook for this novel") is not asking
        # what a text says: composed mode writes from the books instead of citing them.
        mode = "composed" if understanding["intent"] in GENERATIVE_INTENTS else "evidence"
        # "a good book in english" is about the language of the BOOKS, not the answer.
        # Read in code as well: the rewrite step drops it more often than not.
        content_language = understanding["content_language"] or requested_content_language(query)
        # "this novel" means the book on the reader's screen, whatever the scope toggle says.
        scope_book = document_id or (context_book_id if understanding["about_open_book"] else None)
        # A question that follows on from the last answer is about the books that
        # answer came from. Merely nudging routing towards them is not enough: they
        # lose a 30-slot pool to seven other books, which is how a question about
        # the David Copperfield just recommended was answered from Arabic ethics
        # treatises. A follow-up searches those books and no others.
        previous_books = recent_session_books(session_token) if scope_book is None else []
        follow_up_books = (
            previous_books[:FOLLOW_UP_BOOKS_MAX]
            if scope_book is None and understanding["about_previous_answer"]
            else []
        )
        library_scope = scope_book is None and not follow_up_books
        # "When did Ibn Sina die?" routes by name to the books Ibn Sina WROTE;
        # the date is in the biographical dictionaries. Search them too.
        biography_books = (
            [b for b in V2_BIOGRAPHY_BOOKS if retrieval.get_book_info(b)]
            if fast and mode == "evidence" and scope_book is None and content_language in (None, "ar")
            and understanding["entities"] and is_life_event_question(f"{standalone} {query}")
            else []
        )
        if biography_books:
            print(f"[alwaraq] Life-event question: also searching biographies {biography_books}")
        print(f"[alwaraq] Standalone question: {standalone!r} | scope={'library' if library_scope else scope_book}"
              f" | intent={understanding['intent']} | mode={mode}"
              f"{f' | books in {content_language}' if content_language else ''}")

        # ── 1b. Book list, second chance (v2): the standalone question ────────
        # "Which books did he write?" is a book-list question once the rewrite
        # has put the name in; "my niece loves animals, anything for her?" once
        # the rewrite step has seen a reader asking what to read.
        reading_plan = understanding["intent"] == "reading_plan"
        if (fast and V2_CATALOGUE_ROUTER and V2_CATALOGUE_AFTER_UNDERSTAND and not skip_understand
                and (reading_plan or standalone.strip() != query.strip())):
            reply = _answer_from_catalogue(
                standalone, lang, document_id, context_book_id if understanding["about_open_book"] else None,
                session_token, response_version, started, _emit, _on_delta,
                asked=query, usage=usage, timings=timings, assume_recommend=reading_plan,
                content_language=content_language, layer=2,
            )
            if reply is not None:
                return reply, 200
        # "what is it about?" once the rewrite has named the book
        if (fast and V2_SUMMARY_CACHE and not skip_understand and summary_key is None
                and standalone.strip() != query.strip()):
            reply, summary_key = _answer_from_summary_cache(
                standalone, lang, document_id, context_book_id if understanding["about_open_book"] else None,
                session_token, response_version, started, _emit, _on_delta,
                asked=query, usage=usage, timings=timings, layer=2,
            )
            if reply is not None:
                return reply, 200

        # ── 2. Scope ─────────────────────────────────────────────────────────
        _emit("progress", {"stage": "searching"})
        search_index.maybe_sync_in_background()
        # Titles and names exactly as the reader typed them. The rewrite step
        # translates a title ("Three Essays On America" -> "ثلاث مقالات عن
        # أمريكا") and the one string that occurs verbatim in the text is lost,
        # so it is carried to search and routing separately — and first, since
        # it is the most distinctive term available.
        literals = literal_terms(query)
        if literals:
            print(f"[alwaraq] Literal terms from the question: {literals}")
        # The search phrasings, embedded once (in one batch) for routing and
        # retrieval alike. The first is always the standalone question.
        # English phrasings go straight after the standalone question: the
        # rewrite step writes its sub-queries in Arabic, and appended last the
        # reader's own English words were cut by the cap — an English book was
        # then searched in Arabic only, and answered "no evidence".
        english = [query] if language == "en" or detect_language(query) == "en" else []
        queries = [standalone] + english + understanding["sub_queries"]
        queries = retrieval.prepare_queries(queries, V2_MAX_QUERIES if fast else V1_MAX_QUERIES)
        if scope_book and retrieval.book_language(scope_book) == "en":
            # The rewrite step's keywords are Arabic ("سيكول"); an English book
            # needs the English words of the question.
            understanding["keywords"] = list(dict.fromkeys(
                question_keywords(standalone) + question_keywords(query) + understanding["keywords"]))
        vectors = None

        def _embed_queries() -> list[str]:
            return [db.to_vector_literal(v) for v in retrieval.embed(queries)]

        def _route_library() -> list[str]:
            nonlocal vectors
            if vectors is None:
                vectors = _embed_queries()
            return retrieval.route_books(
                vectors[:1],
                names=understanding["candidate_books"] + understanding["entities"] + literals,
                keywords=understanding["keywords"],
                top_n=ROUTE_TOP_BOOKS,
                entities=understanding["entities"] + literals,
                # the open book first: a library-wide question asked while reading
                # something is usually still partly about what is on the screen
                pinned=([context_book_id] if context_book_id else []) + biography_books + previous_books,
                content_language=content_language,
                keep_vector_top=V2_KEEP_VECTOR_BOOKS if fast else 0,
            )

        if library_scope:
            books_searched = _route_library()
            if not books_searched:
                raise AlwaraqError("No books could be selected for this question.", 404)
        elif follow_up_books:
            books_searched = list(dict.fromkeys(follow_up_books + biography_books))
            print(f"[alwaraq] Following on from the last answer: {books_searched}")
        else:
            if not retrieval.book_exists(scope_book):
                raise AlwaraqError(f"No content found for document_id={scope_book}.", 404)
            books_searched = [scope_book]
        ensure_book_names(books_searched, language)
        _lap("scope")
        print(f"[alwaraq] Books searched: {books_searched}")
        if on_event is not None:
            _emit("meta", {
                "response_version": response_version,
                "scope": "library" if library_scope else "book",
                "document_id": scope_book,
                "answer_mode": mode,
                "language": language,
                "books_searched": _book_refs(books_searched, language),
            })

        # ── 3. Retrieve & 4. Rerank ─────────────────────────────────────────
        def _retrieve_and_grade(books: list[str], library_wide: bool) -> list[dict]:
            nonlocal vectors
            if vectors is None:
                vectors = _embed_queries()
            found = retrieval.retrieve(
                books,
                queries,
                literals + understanding["keywords"] + understanding["entities"],
                per_query_limit=40 if not library_wide else 20,
                include_global_passages=library_wide,
                limit=V2_RERANK_CANDIDATES if fast else RERANK_CANDIDATES,
                vectors=vectors,
            )
            _lap("retrieve")
            _emit("progress", {"stage": "reading"})
            # Relevance grading asks "does this passage answer the question", which
            # nothing does when the question is "write me a hook": in composed mode
            # the best-fused passages are the material, ungraded.
            if found and mode == "evidence":
                if fast:
                    _rerank(standalone, found, usage, max_chars=V2_RERANK_CHARS,
                            focus_terms=literals + understanding["keywords"] + understanding["entities"])
                else:
                    _rerank(standalone, found, usage)
            _lap("rerank")
            return found

        candidates = _retrieve_and_grade(books_searched, library_scope)
        widened = False

        def _widen() -> bool:
            """Search the whole library for a follow-up its last books could not answer."""
            nonlocal books_searched, library_scope, candidates, widened
            widened = True
            print(f"[alwaraq] Follow-up not answered by {books_searched}; searching the library")
            _emit("progress", {"stage": "searching"})
            # The last answer's books were searched already and did not answer.
            routed = [b for b in _route_library() if b not in follow_up_books]
            if not routed:
                return False
            books_searched, library_scope = routed, True
            ensure_book_names(books_searched, language)
            _lap("widen")
            candidates = _retrieve_and_grade(books_searched, True)
            return True

        can_widen = fast and V2_WIDEN_FOLLOW_UPS and bool(follow_up_books) and mode == "evidence"
        if can_widen and not any(p.get("relevance") == 3 for p in candidates):
            # Nothing in the previous answer's books answers this follow-up:
            # widen before anything is written.
            _widen()

        def _select_and_write():
            chosen = []
            if candidates:
                chosen = select_passages(candidates, max_sources, PER_BOOK_CAP if library_scope else None)
                chosen = retrieval.expand_neighbours(chosen)
            labelled = {}
            for i, p in enumerate(chosen):
                p["label"] = f"P{i + 1}"
                p["book_title"] = _book_meta(p["document_id"], language)["book"]
                labelled[p["label"]] = p

            # ── 5. Compose & 6. Verify ───────────────────────────────────────
            checked = {"sections": [], "disagreements": [], "cited_labels": [], "quote_info": {},
                       "dropped": {}, "has_evidence": False}
            written = {}
            if chosen:
                _emit("progress", {"stage": "writing"})
            if chosen and mode == "composed":
                books = [_book_meta(doc, language) for doc in dict.fromkeys(p["document_id"] for p in chosen)]
                written = _compose_piece(standalone, history, language, chosen, books, usage,
                                         on_delta=stream_answer, cancelled=cancelled)
                _emit("progress", {"stage": "checking"})
                checked = verify_composition(written, labelled)
            elif chosen:
                written = _compose(standalone, history, language, chosen, usage,
                                   on_delta=stream_answer, cancelled=cancelled)
                _emit("progress", {"stage": "checking"})
                checked = verify_answer(written, labelled)
            _lap("compose")
            return chosen, labelled, written, checked

        selected, passages_by_label, composed, verified = _select_and_write()

        if can_widen and not widened and not verified["has_evidence"]:
            # The grader trusted a passage that did not hold the answer after all.
            # Tell the client to drop the text it has shown, and try the library.
            _emit("reset", {"reason": "searching_library"})
            timings.pop("first_token", None)
            if _widen():
                selected, passages_by_label, composed, verified = _select_and_write()

        if verified["has_evidence"]:
            status = "ok"
            known = set(verified["cited_labels"])
            summary = strip_unknown_markers(str(composed.get("summary") or ""), known)
            retrieval.assign_pages([passages_by_label[label] for label in verified["cited_labels"]])
            sources = {
                label: _source_entry(passages_by_label[label], language, verified["quote_info"].get(label))
                for label in verified["cited_labels"]
            }
            confidences = [c["confidence"] for s in verified["sections"] for c in s["claims"]]
            if mode == "composed":
                overall = None  # our own writing, not a graded claim about a text
            else:
                overall = "confirmed" if confidences and all(c == "confirmed" for c in confidences) else (
                    "probable" if "confirmed" in confidences or "probable" in confidences else "uncertain"
                )
            follow_ups = [str(f) for f in (composed.get("follow_ups") or [])][:3]
        else:
            status = "no_evidence"
            messages = prompts.NO_MATERIAL_MESSAGE if mode == "composed" else prompts.NO_EVIDENCE_MESSAGE
            summary = messages.get(language, messages["ar"])
            if composed.get("no_evidence") and composed.get("summary"):
                summary = f"{summary} {strip_unknown_markers(str(composed['summary']), set())}"
            # Show the closest passages found so the reader can judge for themselves.
            closest = selected[:3] or candidates[:3]
            retrieval.assign_pages(closest)
            sources = {}
            for i, p in enumerate(closest):
                label = p.get("label") or f"P{i + 1}"
                p["label"] = label
                sources[label] = _source_entry(p, language, None)
            overall = None
            follow_ups = []

        answer = {
            "summary": summary,
            "sections": verified["sections"],
            "disagreements": verified["disagreements"],
            "confidence": overall,
        }
        # Only books that actually answered; "closest passages" from a no-evidence
        # turn must not steer the next turn.
        books_cited = (
            list(dict.fromkeys(s["document_id"] for s in sources.values())) if status == "ok" else []
        )
        latency_ms = int((time.time() - started) * 1000)
        print(f"[alwaraq] status={status} sources={len(sources)} dropped={verified.get('dropped')} "
              f"latency={latency_ms}ms timings={timings} tokens={usage}")

        # ── 7. Log & memory (after the reply, on the writer thread) ─────────
        query_id = _new_query_id()
        log_entry = {
            "id": query_id,
            "session_token": session_token,
            "endpoint": "answer",
            "question": query,
            "document_id": scope_book,
            "retrieved_ids": [p["key"] for p in candidates],
            "answer": {
                "status": status,
                "answer": answer,
                "sources": list(sources),
                "books_cited": books_cited,
            },
            "confidence": overall,
            "latency_ms": latency_ms,
            "timings": {**timings, "total": latency_ms},
            "response_version": response_version,
            **usage,
        }
        exchange = None
        if session_token:
            exchange = dict(
                session_token=session_token,
                domain=MEMORY_DOMAIN,
                question=query,
                answer=_compact_for_memory(summary, sources),
                # The prose of an answer cannot say which books it came from
                # in a form the next turn can act on. This can.
                metadata={
                    "query_id": query_id,
                    "status": status,
                    "answer_mode": mode,
                    "document_id": scope_book,
                    "books_cited": books_cited,
                    "sources": list(sources),
                },
            )
        _after_reply(_save_turn, log_entry, exchange, session_token=session_token)
        has_memory = bool(session_token)
        # A summary made from the book itself, and only from it, is kept for the next reader.
        if (summary_key and status == "ok" and scope_book == summary_key[0] and not widened
                and books_cited == [scope_book]):
            _after_reply(summary_cache.put, summary_key[0], summary_key[1], query, {
                "answer": answer, "sources": sources, "follow_ups": follow_ups, "answer_mode": mode,
                "books_searched": _book_refs(books_searched, language),
            }, query_id)

        return {
            "status": status,
            "query_id": query_id,
            "document_id": scope_book,
            "scope": "library" if library_scope else "book",
            "answer_mode": mode,
            "books_searched": _book_refs(books_searched, language),
            "question": query,
            "standalone_question": standalone,
            "language": language,
            "answer": answer,
            "sources": sources,
            "follow_ups": follow_ups,
            "hasMemory": has_memory,
            "timings_ms": {**timings, "total": latency_ms},
        }, 200

    except AlwaraqError as e:
        return {"error": str(e)}, e.status_code
    except AlwaraqCancelled:
        print("[alwaraq] Streaming client went away; answer abandoned")
        return {"error": "cancelled"}, 499
    except Exception as e:
        print(f"[alwaraq] Error answering question: {e}")
        return {"error": str(e)}, 500


def _answer_from_catalogue(query, lang, document_id, context_book_id, session_token, response_version,
                           started, emit, on_delta, asked=None, usage=None, timings=None,
                           assume_recommend=False, content_language=None, layer=1,
                           defer_follow_ups=False) -> dict | None:
    """
    The v1-shaped reply for a question the book list answers, or None to run the pipeline.

    Layer 1 passes the reader's question as `query`; layer 2 passes the
    understand step's standalone question, with the reader's own in `asked`,
    and the pipeline's usage and timings so far.
    defer_follow_ups: "suggest another book" in a conversation needs the
    rewrite step to carry the last request's terms ("another thriller"), so
    layer 1 leaves it to layer 2.
    """
    asked = asked or query
    t0 = time.time()
    language = lang if lang in ("ar", "en") else detect_language(asked)
    try:
        found = catalogue_router.route(query, language, document_id, context_book_id,
                                       facts=V2_BOOK_FACTS, router=V2_CATALOGUE_ROUTER, recommend=V2_RECOMMEND,
                                       assume_recommend=assume_recommend)
        if found and found["kind"] == "recommend":
            if defer_follow_ups and recommend.wants_another(query):
                return None
            found = _shortlist_recommendation(query, language, document_id, session_token, content_language, asked)
    except Exception as e:  # never let the shortcut fail a question
        print(f"[alwaraq] Book list lookup failed, searching instead: {e}")
        return None
    if not found:
        return None
    usage = usage if usage is not None else {"tokens_in": 0, "tokens_out": 0}
    pipeline_timings = timings if timings is not None else {}  # first_token lands here as the text streams
    timings = {}
    recommending = found["kind"] == "recommend"
    considered = [c["book_id"] for c in found["shortlist"]] if recommending else [it["book_id"] for it in found["items"]]
    print(f"[alwaraq] Answered from the book list (layer {layer}): {found['kind']}"
          f"{' ' + str(found['asked']) if found.get('asked') else ''} for {considered}")
    emit("meta", {
        "response_version": response_version, "scope": "book" if document_id else "library",
        "document_id": document_id, "answer_mode": "catalogue", "language": language,
        "books_searched": _book_refs(considered, language),
    })

    if recommending:
        timings["shortlist"] = int((time.time() - t0) * 1000)
        summary, items, follow_ups = _write_recommendation(query, language, found, usage, emit, on_delta, timings, t0)
        labelled = items  # labels kept from the shortlist, so the markers in the text match
    else:
        summary, follow_ups = found["summary"], found["follow_ups"]
        labelled = [{**it, "label": f"P{i + 1}"} for i, it in enumerate(found["items"])]
        on_delta(summary)
    books = [it["book_id"] for it in labelled]
    sources = {}
    for it in labelled:
        meta = _book_meta(it["book_id"], language)
        sources[it["label"]] = {
            "document_id": it["book_id"], "book_id": meta["book_id"], "book": it["title"], "author": it["author"],
            "volume": None, "page": None, "chapter": None, "citation_level": "catalogue",
            "quote": None, "quote_verbatim": None, "context_before": "", "context_after": "", "quotes": [],
            "text": it.get("text") or it["title"], "passage_id": None, "permalink": None,
        }
    latency_ms = int((time.time() - started) * 1000)
    if recommending:
        timings = {**pipeline_timings, **timings, "total": latency_ms}
    else:
        timings = {**pipeline_timings, "facts": int((time.time() - t0) * 1000), "total": latency_ms}
    answer = {"summary": summary, "sections": [], "disagreements": [], "confidence": None}
    query_id = _new_query_id()
    log_entry = {
        "id": query_id, "session_token": session_token, "endpoint": "answer", "question": asked,
        "document_id": document_id, "retrieved_ids": [],
        "answer": {"status": "ok", "answer": answer, "sources": list(sources), "books_cited": books,
                   "route": found["kind"], "layer": layer, "standalone_question": query},
        "confidence": None, "latency_ms": latency_ms, "timings": timings,
        "response_version": response_version, **usage,
    }
    exchange = None
    if session_token:
        exchange = dict(
            session_token=session_token, domain=MEMORY_DOMAIN, question=asked,
            answer=_compact_for_memory(summary, sources),
            metadata={"query_id": query_id, "status": "ok", "answer_mode": "catalogue",
                      "document_id": document_id, "books_cited": books, "sources": list(sources)},
        )
    _after_reply(_save_turn, log_entry, exchange, session_token=session_token)
    return {
        "status": "ok",
        "query_id": query_id,
        "document_id": document_id,
        "scope": "book" if document_id else "library",
        "answer_mode": "catalogue",
        "books_searched": _book_refs(considered, language),
        "question": asked,
        "standalone_question": query,
        "language": language,
        "answer": answer,
        "sources": sources,
        "follow_ups": follow_ups,
        "hasMemory": bool(session_token),
        "timings_ms": timings,
    }


def _answer_from_summary_cache(query, lang, document_id, context_book_id, session_token, response_version,
                               started, emit, on_delta, asked=None, usage=None, timings=None, layer=1,
                               in_conversation=False) -> tuple[dict | None, tuple[str, str] | None]:
    """
    (the stored summary reply, None), or (None, (book, language)) for a plain
    summary question nothing is stored for yet (the pipeline answers it and
    stores it), or (None, None) for any other question.
    """
    asked = asked or query
    t0 = time.time()
    language = lang if lang in ("ar", "en") else detect_language(asked)
    try:
        book_id = summary_cache.book_for(query, document_id, context_book_id, in_conversation=in_conversation)
        if not book_id:
            return None, None
        stored = summary_cache.get(book_id, language, V2_SUMMARY_CACHE_DAYS)
    except Exception as e:  # never let the shortcut fail a question
        print(f"[alwaraq] Summary store lookup failed, searching instead: {e}")
        return None, None
    if not stored:
        print(f"[alwaraq] Summary question for {book_id} ({language}): none stored yet")
        return None, (book_id, language)

    print(f"[alwaraq] Answered from the summary store (layer {layer}) for {book_id} ({language})")
    usage = usage if usage is not None else {"tokens_in": 0, "tokens_out": 0}
    answer, sources = stored["answer"], stored["sources"]
    emit("meta", {
        "response_version": response_version, "scope": "book", "document_id": book_id,
        "answer_mode": stored.get("answer_mode") or "evidence", "language": language,
        "books_searched": stored.get("books_searched") or [],
    })
    on_delta(answer.get("summary") or "")
    latency_ms = int((time.time() - started) * 1000)
    timings = {**(timings or {}), "summary_cache": int((time.time() - t0) * 1000), "total": latency_ms}
    query_id = _new_query_id()
    log_entry = {
        "id": query_id, "session_token": session_token, "endpoint": "answer", "question": asked,
        "document_id": book_id, "retrieved_ids": [],
        "answer": {"status": "ok", "answer": answer, "sources": list(sources), "books_cited": [book_id],
                   "route": "summary_cache", "layer": layer, "standalone_question": query,
                   "cached_from": stored.get("source_query_id")},
        "confidence": answer.get("confidence"), "latency_ms": latency_ms, "timings": timings,
        "response_version": response_version, **usage,
    }
    exchange = None
    if session_token:
        exchange = dict(
            session_token=session_token, domain=MEMORY_DOMAIN, question=asked,
            answer=_compact_for_memory(answer.get("summary") or "", sources),
            metadata={"query_id": query_id, "status": "ok", "answer_mode": stored.get("answer_mode") or "evidence",
                      "document_id": book_id, "books_cited": [book_id], "sources": list(sources)},
        )
    _after_reply(_save_turn, log_entry, exchange, session_token=session_token)
    _after_reply(summary_cache.count_hit, book_id, language)
    return {
        "status": "ok",
        "query_id": query_id,
        "document_id": book_id,
        "scope": "book",
        "answer_mode": stored.get("answer_mode") or "evidence",
        "books_searched": stored.get("books_searched") or [],
        "question": asked,
        "standalone_question": query,
        "language": language,
        "answer": answer,
        "sources": sources,
        "follow_ups": stored.get("follow_ups") or [],
        "hasMemory": bool(session_token),
        "timings_ms": timings,
    }, None


def _shortlist_recommendation(query, language, document_id, session_token, content_language=None,
                              asked=None) -> dict | None:
    """{"kind": "recommend", "shortlist": [cards with labels], "parsed"}, or None (no cards yet)."""
    exclude = [document_id] if document_id else []
    if recommend.wants_another(query):  # "suggest another book": not the ones just recommended
        exclude += recent_session_books(session_token)
    cards, parsed = recommend.shortlist(query, language, exclude, content_language=content_language,
                                        asked=asked if asked != query else None)
    if not cards:
        return None
    for i, c in enumerate(cards):
        c["label"] = f"P{i + 1}"
    return {"kind": "recommend", "shortlist": cards, "parsed": parsed}


def _write_recommendation(query, language, found, usage, emit, on_delta, timings, started):
    """(summary, cited cards as items, follow-ups): the fast model picks from the shortlist, streamed."""
    cards = found["shortlist"]
    by_label = {c["label"]: c for c in cards}
    prompt = prompts.RECOMMEND_PROMPT.format(
        question=query, reader=prompts.recommend_reader_block(found["parsed"]),
        language=prompts.LANGUAGE_NAMES.get(language, "Arabic"),
        books=prompts.recommend_books_block(cards, language),
        cite_example=prompts.RECOMMEND_CITE_EXAMPLE["en" if language == "en" else "ar"],
        young_rule=prompts.RECOMMEND_YOUNG_RULE if found["parsed"].get("young") else "",
    )
    text, sent = "", False
    try:
        for chunk in _get_stream_llm(V2_RECOMMEND_MODEL).stream(prompt):
            meta = getattr(chunk, "usage_metadata", None) or {}
            usage["tokens_in"] += int(meta.get("input_tokens", 0) or 0)
            usage["tokens_out"] += int(meta.get("output_tokens", 0) or 0)
            piece = chunk.content if isinstance(chunk.content, str) else ""
            if piece:
                text += piece
                sent = True
                on_delta(piece)
    except AlwaraqCancelled:
        raise
    except Exception as e:
        print(f"[alwaraq] Recommendation writer failed, listing the shortlist: {e}")
        if sent:
            emit("reset", {"reason": "retry"})
        top = cards[:3]
        en = language == "en"
        lines = [f"“{c['title']}”" + (f" by {c['author']}" if en and c.get("author") else "") + f" [{c['label']}]"
                 if en else f"«{c['title']}»" + (f" ({c.get('author_ar') or c['author']})" if c.get("author") else "")
                 + f" [{c['label']}]" for c in top]
        text = (("Some books from the library you may like: " + "; ".join(lines) + ".") if en
                else ("كتب من المكتبة قد تعجبك: " + "؛ ".join(lines) + "."))
        on_delta(text)
    timings["write"] = int((time.time() - started) * 1000) - timings.get("shortlist", 0)
    cited = list(dict.fromkeys(m for m in re.findall(r"\[(P\d+)\]", text) if m in by_label))
    summary = strip_unknown_markers(text.strip(), set(cited))
    items = []
    for label in cited:
        c = by_label[label]
        author = (c.get("author") or c.get("author_ar")) if language == "en" else (c.get("author_ar") or c.get("author"))
        items.append({"book_id": c["book_id"], "title": c["title"], "author": author, "label": label,
                      "text": c.get("intro") or c["title"]})
    first = items[0]["title"] if items else None
    if language == "en":
        follow_ups = ([f"What is “{first}” about?"] if first else []) + ["Suggest another book"]
    else:
        follow_ups = ([f"ما موضوع كتاب «{first}»؟"] if first else []) + ["اقترح كتاباً آخر"]
    return summary, items, follow_ups


def _save_turn(log_entry: dict, exchange: dict | None) -> None:
    """Query log first (the next turn's routing reads it), then session memory."""
    _log_query(log_entry)
    if exchange:
        try:
            memory_service.save_exchange(**exchange)
        except Exception as e:
            print(f"[alwaraq] Memory save failed (answer still returned): {e}")


# ── Memory / history ─────────────────────────────────────────────────────────


def clear_memory(session_token: str) -> dict:
    # A turn still being saved would otherwise land after the clear and bring
    # the conversation back.
    _wait_for_previous_turn(session_token)
    return memory_service.clear_session(session_token=session_token, domain=MEMORY_DOMAIN)


def get_history(session_token: str, limit: int = 50, offset: int = 0) -> list[dict]:
    _wait_for_previous_turn(session_token)  # include the answer just given
    rows = memory_repository.get_chat_history(session_token, MEMORY_DOMAIN, limit=limit, offset=offset)
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "metadata": r.get("metadata") or {},
            "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
        }
        for r in rows
    ]


# ── Feedback ─────────────────────────────────────────────────────────────────


def record_feedback(query_id: str, feedback: int) -> bool:
    try:
        saved = db.execute(
            "UPDATE alwaraq_query_log SET feedback = %s WHERE id = %s::uuid", (feedback, query_id)
        ) > 0
    except (pg_errors.InvalidTextRepresentation, pg_errors.UndefinedTable):
        return False
    if saved and feedback < 0:
        # A summary a reader marked down is not given to the next one.
        try:
            if summary_cache.drop_for_feedback(query_id):
                print(f"[alwaraq] Stored summary dropped after a thumbs down on {query_id}")
        except Exception as e:
            print(f"[alwaraq] Could not drop a stored summary: {e}")
    return saved


# ── Catalogue ────────────────────────────────────────────────────────────────


def list_books(q: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
    # A book may hold a catalogue row for its language alone, before anyone has
    # looked its name up. Those are not entries a reader can be shown.
    rows = [r for r in retrieval.get_catalogue() if r.get("title_ar") or r.get("title_en")]
    if q:
        from app.langchain.alwaraq_lib.normalize import normalize_arabic

        needle = normalize_arabic(q).lower()
        rows = [
            r for r in rows
            if needle in normalize_arabic(
                " ".join(str(r.get(f) or "") for f in ("title_ar", "title_en", "author_ar", "author_en"))
            ).lower()
        ]
    rows = sorted(rows, key=lambda r: (r.get("title_ar") or r.get("title_en") or ""))
    out = []
    for r in rows[offset : offset + limit]:
        item = {k: v for k, v in r.items() if k != "page_indexed_at"}
        item["document_id"] = r.get("legacy_bookid")
        item["page_indexed"] = bool(r.get("page_indexed_at"))
        out.append(item)
    return out


def register_books(books: list[dict]) -> int:
    count = 0
    for b in books:
        db.execute(
            """
            INSERT INTO alwaraq_books
                (book_id, legacy_bookid, title_ar, title_en, author_ar, author_en,
                 author_death_ah, genre, edition_info, description, language, is_pilot)
            VALUES (%(book_id)s, %(legacy_bookid)s, %(title_ar)s, %(title_en)s, %(author_ar)s,
                    %(author_en)s, %(author_death_ah)s, %(genre)s, %(edition_info)s,
                    %(description)s, %(language)s, %(is_pilot)s)
            ON CONFLICT (book_id) DO UPDATE SET
                legacy_bookid = EXCLUDED.legacy_bookid,
                title_ar = EXCLUDED.title_ar,
                title_en = EXCLUDED.title_en,
                author_ar = EXCLUDED.author_ar,
                author_en = EXCLUDED.author_en,
                author_death_ah = EXCLUDED.author_death_ah,
                genre = EXCLUDED.genre,
                edition_info = EXCLUDED.edition_info,
                description = EXCLUDED.description,
                language = EXCLUDED.language,
                is_pilot = EXCLUDED.is_pilot
            """,
            b,
        )
        count += 1
    retrieval.invalidate_catalogue()
    return count


def build_profiles(document_ids: list[str] | None = None) -> dict:
    return retrieval.build_profiles(document_ids)


def detect_book_languages(document_ids: list[str] | None = None) -> dict:
    return retrieval.detect_book_languages(document_ids)


def backfill_book_names(limit: int | None = None) -> dict:
    """
    Give every Alwaraq book in `books` its name, author and subject.

    Walks the upstream catalogue listing (20 books a page, pages fetched in
    parallel) and writes the entries whose id we actually hold. Anything the
    listing does not cover falls back to the per-book endpoint, which is far
    slower — `limit` caps how many of those are attempted.

    Reads `books`; writes only to alwaraq_books.
    """
    rows = db.fetch_all("SELECT DISTINCT bookid FROM books")
    all_books = [r["bookid"] for r in rows if retrieval.is_library_book(r["bookid"])]
    result = book_names.sync_catalogue(all_books)
    retrieval.invalidate_catalogue()

    still_missing = [b for b in all_books if not (_book_name(b, "ar") or _book_name(b, "en"))]
    if still_missing:
        attempts = still_missing if limit is None else still_missing[:limit]
        print(f"[alwaraq] {len(still_missing)} book(s) not in the listing; looking up {len(attempts)} one by one")
        result["named_one_by_one"] = book_names.ensure_names(attempts, budget_s=None)
        retrieval.invalidate_catalogue()
    result["still_unnamed"] = sum(
        1 for b in all_books if not (_book_name(b, "ar") or _book_name(b, "en"))
    )
    print(f"[alwaraq] Book name backfill done: {result}")
    return result


# ── Keyword search index ─────────────────────────────────────────────────────


def sync_search_index() -> dict:
    return search_index.sync()


def search_index_status() -> dict:
    return search_index.status()
