"""
HTTP side of Alwaraq Voice: the WebRTC handshake and a book check.

An APIRouter included by the main book-api app (`app/server/api.py`), so voice
runs in the same process and on the same port as the other AI modules. The
offer / ICE handling is shared with Dairalaqool Voice (`voice_core.webrtc`),
and so is the registry of active calls: the call limit counts calls of both.

Routes (under ALWARAQ_VOICE_ROUTE_PREFIX, default /alwaraq-voice):
    GET   /health                 voice is up (and has an OpenAI key)
    GET   /books/{book_id}        can this book be talked about? (+ title/author if known)
    POST  /api/offer              WebRTC offer -> answer; starts the call
    PATCH /api/offer              trickled ICE candidates

POST /api/offer takes the body the Pipecat SmallWebRTC client sends:
    {"sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
     "requestData": {"bookId": "603", "language": "ar", "title": "...", "author": "...",
                     "greeting": false}}
`request_data` (snake_case) is accepted too. bookId is required for a new call.
`greeting` is optional: only a JSON `false` turns the spoken greeting off (the
listener speaks first); anything else, or leaving it out, keeps the greeting.
"""

import asyncio
import re
import threading
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from loguru import logger
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from alwaraq_voice import book_search, config, db
from alwaraq_voice.bot import CallSettings, run_call
from voice_core import webrtc

router = APIRouter(prefix=config.ROUTE_PREFIX, tags=["alwaraq-voice"])

_BOOK_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_LANGUAGES = {"ar", "en", "auto"}

_handler = webrtc.make_handler(config.ICE_SERVERS)
# Every voice call in the process, Alwaraq's and Dairalaqool's (one shared dict).
_active_calls = webrtc.ACTIVE_CALLS

_clean = webrtc.clean_text
parse_greeting = webrtc.parse_greeting


def _warm_up() -> None:
    logger.info("[alwaraq-voice] loading the embedding model and opening the database pool")
    try:
        book_search.warm_up()
        book_search.book_exists("1")
        logger.info("[alwaraq-voice] ready")
    except Exception as e:
        logger.error(f"[alwaraq-voice] warm-up failed (calls will retry on demand): {e}")


@router.on_event("startup")
def _on_startup() -> None:
    if not config.OPENAI_API_KEY:
        logger.warning("[alwaraq-voice] OPENAI_API_KEY is not set: voice calls will be refused")
    # In the background, like the Alwaraq text routes: the rest of the app
    # starts serving immediately instead of waiting ~15 s for the model.
    threading.Thread(target=_warm_up, daemon=True).start()


@router.on_event("shutdown")
async def _on_shutdown() -> None:
    await _handler.close()
    db.close()


def _valid_book_id(book_id) -> str:
    book_id = str(book_id or "").strip()
    if not _BOOK_ID.match(book_id):
        raise HTTPException(status_code=400, detail="bookId is required")
    return book_id


async def _book_or_404(book_id: str) -> book_search.BookInfo:
    if not await asyncio.to_thread(book_search.book_exists, book_id):
        raise HTTPException(status_code=404, detail="This book is not available for voice conversation")
    return await asyncio.to_thread(book_search.book_info, book_id)


@router.get("/health")
async def health():
    return {
        "ok": True,
        "configured": bool(config.OPENAI_API_KEY),
        "activeCalls": len(_active_calls),
        "maxCalls": config.MAX_SESSIONS,
    }


@router.get("/books/{book_id}")
async def book(book_id: str):
    info = await _book_or_404(_valid_book_id(book_id))
    return {"bookId": info.book_id, "title": info.title, "author": info.author, "available": True}


async def _prepare_call(data: dict) -> CallSettings:
    book_id = _valid_book_id(data.get("bookId") or data.get("book_id"))
    info = await _book_or_404(book_id)
    return CallSettings(
        session_id=str(uuid.uuid4()),
        book_id=book_id,
        # The catalogue title wins; the client's is the fallback (many books have none stored).
        title=info.title or _clean(data.get("title")),
        author=info.author or _clean(data.get("author")),
        language=webrtc.parse_language(data, config.DEFAULT_LANGUAGE, _LANGUAGES),
        greeting=parse_greeting(data),
    )


@router.post("/api/offer")
async def offer(request: Request, background_tasks: BackgroundTasks):
    # Module globals are looked up per request, so they can be replaced in tests.
    return await webrtc.accept_offer(
        await request.json(),
        handler=_handler,
        openai_api_key=config.OPENAI_API_KEY,
        max_sessions=config.MAX_SESSIONS,
        prepare_call=_prepare_call,
        run_tracked=_run_tracked,
        background_tasks=background_tasks,
        active_calls=_active_calls,
    )


async def _run_tracked(connection: SmallWebRTCConnection, call: CallSettings) -> None:
    await webrtc.run_tracked(
        connection,
        lambda conn: run_call(conn, call),
        log_tag="[alwaraq-voice]",
        session_id=call.session_id,
        active_calls=_active_calls,
    )


@router.patch("/api/offer")
async def ice_candidate(request: Request):
    return await webrtc.ice_patch(await request.json(), _handler)
