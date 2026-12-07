"""
Ask Alwaraq endpoints (/alwaraq/*).

Independent of /chromadb/* — see implementionPlan.md.
"""

import asyncio
import json
import os
import queue
import threading

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordBearer

from app.langchain import alwaraq
from app.models.alwaraq_schemas import (
    AlwaraqBuildProfilesRequest,
    AlwaraqFeedbackRequest,
    AlwaraqRegisterBooksRequest,
)
from app.server.auth import verify_token

router = APIRouter(prefix="/alwaraq", tags=["alwaraq"])

_oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Seconds between SSE comment lines while the answer is still being prepared,
# so proxies and load balancers do not close an idle-looking stream.
STREAM_KEEPALIVE_S = float(os.getenv("ALWARAQ_STREAM_KEEPALIVE_S", "10"))
_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.on_event("startup")
def _warm_up_alwaraq():
    """Load the embedding model in the background so the first question doesn't pay for it."""
    if os.getenv("ALWARAQ_WARMUP", "true").lower() in ("0", "false", "no"):
        return
    threading.Thread(target=alwaraq.warm_up, daemon=True).start()


def require_admin(token: str = Depends(_oauth2_scheme)) -> str:
    username = verify_token(token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return username


@router.get("/answer")
async def alwaraq_answer(
    query: str,
    document_id: str | None = None,
    context_book_id: str | None = None,
    lang: str | None = None,
    max_sources: int | None = None,
    response_version: str | None = None,
    sessiontoken: str | None = Header(default=None),
):
    """
    Ask Alwaraq: a cited answer from the library.

    Query params:
        query:        the question (Arabic or English)            [required]
        document_id:  books.bookid to search one book; omit to search the whole library
        context_book_id: books.bookid of the book the reader has open, sent even when
                      searching the whole library. It resolves "this book"/"this novel"
                      (which then narrows the search to it) and is otherwise kept in the
                      routed set. Without it such a question has no referent at all.
        lang:         "ar" | "en" answer language (default: language of the query)
        max_sources:  max passages cited (default 12, max 20)
        response_version: "2" streams the answer as Server-Sent Events:
                      meta, progress, delta, then one
                      final (this endpoint's usual JSON body) or one failure.
                      Anything else, or nothing: the usual JSON reply, unchanged.

    Response:
        answer_mode:  "evidence" — every claim cited to a passage (the default), or
                      "composed" — the reader asked to be written for (a hook, a blurb,
                      a recommendation), so the answer is Alwaraq's own writing, made
                      only from the library's books. Label it as such in the UI.

    Headers:
        Sessiontoken: optional. When present, chat history is loaded and used to
                      understand follow-up questions, and this exchange is saved.
                      Clear it with DELETE /alwaraq/memory.
    """
    kwargs = dict(
        query=query,
        document_id=document_id,
        context_book_id=context_book_id,
        session_token=sessiontoken,
        lang=lang,
        max_sources=max_sources,
    )
    if (response_version or "").strip() == "2":
        return StreamingResponse(
            _stream_answer(kwargs), media_type="text/event-stream", headers=_SSE_HEADERS
        )

    data, status_code = await run_in_threadpool(alwaraq.answer_question, **kwargs)
    if status_code != 200:
        return {"error": data.get("error", "An error occurred"), "status_code": status_code}
    return {**data, "status_code": status_code}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _stream_answer(kwargs: dict):
    """
    response_version=2. The pipeline runs on its own thread and hands events to
    this generator through a queue. The stream always ends with exactly one
    `final` (the same body as the JSON reply, plus response_version) or one
    `failure` ({error, status_code}, as the JSON reply's error body).
    With ALWARAQ_V2_FAST off, the v1 pipeline runs and only `final` is sent.
    """
    events: queue.Queue = queue.Queue()
    cancelled = threading.Event()
    fast = alwaraq.V2_FAST

    def _run():
        try:
            data, status_code = alwaraq.answer_question(
                **kwargs,
                response_version=2,
                fast=fast,
                on_event=(lambda event, data: events.put((event, data))) if fast else None,
                cancelled=cancelled,
            )
        except Exception as e:  # answer_question catches its own; this is a last guard
            data, status_code = {"error": str(e)}, 500
        if status_code == 200:
            events.put(("final", {**data, "status_code": 200, "response_version": 2}))
        else:
            events.put(("failure", {"error": data.get("error", "An error occurred"), "status_code": status_code}))
        events.put(None)

    threading.Thread(target=_run, daemon=True, name="alwaraq-stream").start()
    try:
        while True:
            try:
                item = events.get(timeout=STREAM_KEEPALIVE_S)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is None:
                return
            yield _sse(*item)
    finally:
        cancelled.set()  # client gone (or stream done): stop the writer early


@router.delete("/memory")
async def alwaraq_clear_memory(sessiontoken: str | None = Header(default=None)):
    """Clear Ask Alwaraq chat history for this session (same as DELETE /memory?domain=alwaraq)."""
    if not sessiontoken:
        raise HTTPException(status_code=400, detail="Sessiontoken header is required to clear memory.")
    try:
        result = await run_in_threadpool(alwaraq.clear_memory, sessiontoken)
        return {
            "status": "cleared",
            "session_token": sessiontoken,
            "domain": alwaraq.MEMORY_DOMAIN,
            "memory_deleted": result["memory_deleted"],
            "history_deleted": result["history_deleted"],
        }
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.get("/history")
async def alwaraq_history(
    limit: int = 50,
    offset: int = 0,
    sessiontoken: str | None = Header(default=None),
):
    """Past Ask Alwaraq messages for this session, newest first."""
    if not sessiontoken:
        raise HTTPException(status_code=400, detail="Sessiontoken header is required.")
    try:
        messages = await run_in_threadpool(
            alwaraq.get_history, sessiontoken, max(1, min(limit, 200)), max(0, offset)
        )
        return {"messages": messages, "domain": alwaraq.MEMORY_DOMAIN, "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.get("/books")
async def alwaraq_books(q: str | None = None, limit: int = 50, offset: int = 0):
    """Catalogue of registered books. document_id in each item is the value to pass to /alwaraq/answer."""
    try:
        books = await run_in_threadpool(alwaraq.list_books, q, max(1, min(limit, 500)), max(0, offset))
        return {"books": books, "count": len(books), "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.post("/feedback")
async def alwaraq_feedback(request: AlwaraqFeedbackRequest):
    """Thumbs up (1) / down (-1) for an answer, using query_id from /alwaraq/answer."""
    ok = await run_in_threadpool(alwaraq.record_feedback, request.query_id, request.feedback)
    if not ok:
        return {"error": "Unknown query_id", "status_code": 404}
    return {"status": "saved", "status_code": 200}


# ── Admin (JWT from POST /token) ─────────────────────────────────────────────


@router.post("/admin/books")
async def alwaraq_register_books(
    request: AlwaraqRegisterBooksRequest,
    _: str = Depends(require_admin),
):
    """
    Register or update catalogue entries (optional). Library-wide search works
    without this; registering adds book titles/authors to answers and lets
    questions that name a book or author route straight to it.
    """
    books = []
    for b in request.books:
        row = b.model_dump()
        row["legacy_bookid"] = row["legacy_bookid"] or row["book_id"]
        books.append(row)
    try:
        count = await run_in_threadpool(alwaraq.register_books, books)
    except Exception as e:
        return {"error": str(e), "status_code": 500}

    if request.build_profiles:
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, alwaraq.build_profiles, [b["legacy_bookid"] for b in books])

    return {
        "status": "registered",
        "count": count,
        "profiles": "building in background" if request.build_profiles else "skipped",
        "status_code": 200,
    }


@router.post("/admin/books/names")
async def alwaraq_backfill_book_names(
    limit: int | None = None,
    _: str = Depends(require_admin),
):
    """
    Give every Alwaraq book its name, author and subject, in the background.

    Answers name the books they searched; a book with no catalogue entry shows a
    bare id. Walks the upstream catalogue listing (20 books a page, in parallel)
    and writes the ids this library holds — about a minute for the whole library.
    `limit` caps the slow per-book fallback used for books the listing omits.
    Reads `books`; never writes to it.
    """
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, alwaraq.backfill_book_names, limit)
    return {
        "status": "processing",
        "message": "Book names are being filled in. Check the server console for the summary.",
        "status_code": 202,
    }


@router.post("/admin/books/languages")
async def alwaraq_detect_book_languages(_: str = Depends(require_admin)):
    """
    Record which language each book is written in, in the background.

    Roughly half this library is English, and until this has run nothing knows
    which half — so "suggest a good book in english" is routed by passage
    similarity alone. Reads `books`; writes only alwaraq_books.language.
    Re-run after uploading new books.
    """
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, alwaraq.detect_book_languages, None)
    return {
        "status": "processing",
        "message": "Book languages are being detected. Check the server console for the summary.",
        "status_code": 202,
    }


@router.post("/admin/profiles/build")
async def alwaraq_build_profiles(
    request: AlwaraqBuildProfilesRequest,
    _: str = Depends(require_admin),
):
    """(Re)build library-search routing profiles in the background. Reads `books`; never writes to it."""
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, alwaraq.build_profiles, request.document_ids)
    return {
        "status": "processing",
        "message": "Routing profiles are being built in the background. Check the server console for the summary.",
        "status_code": 202,
    }


@router.post("/admin/search-index/sync")
async def alwaraq_sync_search_index(_: str = Depends(require_admin)):
    """
    Build / refresh the keyword search index (alwaraq_chunk_text) in the background.
    First run copies every Alwaraq chunk and builds the trigram index (several minutes);
    later runs only copy new chunks and drop removed ones. Reads `books`; never writes to it.
    """
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, alwaraq.sync_search_index)
    return {
        "status": "processing",
        "message": "Search index sync started. Check GET /alwaraq/admin/search-index/status.",
        "status_code": 202,
    }


@router.get("/admin/search-index/status")
async def alwaraq_search_index_status(_: str = Depends(require_admin)):
    try:
        return {**(await run_in_threadpool(alwaraq.search_index_status)), "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.post("/admin/book-facts/sync")
async def alwaraq_sync_book_facts(_: str = Depends(require_admin)):
    """
    Store basic facts (publisher, date, pages, translator, ...) from the Alwaraq
    book list for collection books that have none yet. Existing facts are kept.
    About a minute; v2 answers "who wrote this book?" from them.
    """
    from app.langchain.alwaraq_lib import book_facts, recommend

    def _sync():
        result = book_facts.sync()
        result["cards"] = recommend.build_cards()  # the new books' recommendation cards
        return result

    try:
        return {**(await run_in_threadpool(_sync)), "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.delete("/admin/summary-cache")
async def alwaraq_clear_summary_cache(book_id: list[str] | None = Query(None), _: str = Depends(require_admin)):
    """
    Forget stored book summaries (v2, migration 010): of the given book_id(s),
    or of every book when none is given. The next ask makes a fresh one.
    """
    from app.langchain.alwaraq_lib import summary_cache

    try:
        dropped = await run_in_threadpool(summary_cache.drop_books, book_id)
        return {"dropped": dropped, "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}


@router.post("/admin/book-cards/build")
async def alwaraq_build_book_cards(force: bool = False, _: str = Depends(require_admin)):
    """
    Embed a recommendation card (title, author, subject, language, description)
    for each book in alwaraq_book_facts that has none; force=true rebuilds all.
    About a minute for the whole collection, no AI cost. v2 recommends from them.
    """
    from app.langchain.alwaraq_lib import recommend

    try:
        return {**(await run_in_threadpool(recommend.build_cards, force)), "status_code": 200}
    except Exception as e:
        return {"error": str(e), "status_code": 500}
