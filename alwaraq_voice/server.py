"""
HTTP side of Alwaraq Voice: the WebRTC handshake and a book check.

Routes (all under ALWARAQ_VOICE_ROUTE_PREFIX, default /alwaraq-voice):
    GET   /health                 service is up
    GET   /books/{book_id}        can this book be talked about? (+ title/author if known)
    POST  /api/offer              WebRTC offer -> answer; starts the call
    PATCH /api/offer              trickled ICE candidates

POST /api/offer takes the body the Pipecat SmallWebRTC client sends:
    {"sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
     "requestData": {"bookId": "603", "language": "ar", "title": "...", "author": "..."}}
`request_data` (snake_case) is accepted too. bookId is required for a new call.

Run from the book-api folder:
    alwaraq_voice/.venv/bin/python -m alwaraq_voice.server
"""

import asyncio
import re
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from alwaraq_voice import book_search, config, db
from alwaraq_voice.bot import CallSettings, run_call

_BOOK_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_LANGUAGES = {"ar", "en", "auto"}

_handler = SmallWebRTCRequestHandler(ice_servers=[IceServer(**s) for s in config.ICE_SERVERS])
_active_calls: dict[str, asyncio.Task | None] = {}


def _clean(value, limit: int = 300) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())[:limit]
    return value or None


def _valid_book_id(book_id) -> str:
    book_id = str(book_id or "").strip()
    if not _BOOK_ID.match(book_id):
        raise HTTPException(status_code=400, detail="bookId is required")
    return book_id


async def _book_or_404(book_id: str) -> book_search.BookInfo:
    if not await asyncio.to_thread(book_search.book_exists, book_id):
        raise HTTPException(status_code=404, detail="This book is not available for voice conversation")
    return await asyncio.to_thread(book_search.book_info, book_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not config.OPENAI_API_KEY:
        logger.warning("[alwaraq-voice] OPENAI_API_KEY is not set: calls will fail")
    logger.info("[alwaraq-voice] loading the embedding model and opening the database pool")
    await asyncio.to_thread(book_search.warm_up)
    try:
        await asyncio.to_thread(book_search.book_exists, "1")
    except Exception as e:
        logger.error(f"[alwaraq-voice] database not reachable at startup: {e}")
    logger.info("[alwaraq-voice] ready")
    yield
    await _handler.close()
    db.close()


app = FastAPI(title="Alwaraq Voice", lifespan=lifespan)
if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["*"],
    )

P = config.ROUTE_PREFIX


@app.get(f"{P}/health")
async def health():
    return {
        "ok": True,
        "configured": bool(config.OPENAI_API_KEY),
        "activeCalls": len(_active_calls),
        "maxCalls": config.MAX_SESSIONS,
    }


@app.get(f"{P}/books/{{book_id}}")
async def book(book_id: str):
    info = await _book_or_404(_valid_book_id(book_id))
    return {"bookId": info.book_id, "title": info.title, "author": info.author, "available": True}


@app.post(f"{P}/api/offer")
async def offer(request: Request, background_tasks: BackgroundTasks):
    body = await request.json()
    if not isinstance(body, dict) or not body.get("sdp") or not body.get("type"):
        raise HTTPException(status_code=400, detail="sdp and type are required")
    webrtc_request = SmallWebRTCRequest.from_dict(
        {k: body[k] for k in ("sdp", "type", "pc_id", "restart_pc", "request_data", "requestData") if k in body}
    )

    # A renegotiation of a call already running: no new bot.
    if webrtc_request.pc_id and webrtc_request.pc_id in _active_calls:
        return await _handler.handle_web_request(webrtc_request, _no_new_call)

    if not config.OPENAI_API_KEY:
        # Refuse before WebRTC starts: accepting the call and then failing leaves
        # the browser waiting for a bot that never comes until it times out.
        raise HTTPException(
            status_code=503,
            detail="Voice service is not configured (OPENAI_API_KEY missing); set it and restart the service",
        )

    if len(_active_calls) >= config.MAX_SESSIONS:
        raise HTTPException(status_code=429, detail="Too many voice calls right now, try again shortly")

    data = webrtc_request.request_data if isinstance(webrtc_request.request_data, dict) else {}
    book_id = _valid_book_id(data.get("bookId") or data.get("book_id"))
    info = await _book_or_404(book_id)
    language = str(data.get("language") or config.DEFAULT_LANGUAGE).lower()
    call = CallSettings(
        session_id=str(uuid.uuid4()),
        book_id=book_id,
        # The catalogue title wins; the client's is the fallback (many books have none stored).
        title=info.title or _clean(data.get("title")),
        author=info.author or _clean(data.get("author")),
        language=language if language in _LANGUAGES else config.DEFAULT_LANGUAGE,
    )

    async def start_call(connection: SmallWebRTCConnection):
        background_tasks.add_task(_run_tracked, connection, call)

    answer = await _handler.handle_web_request(webrtc_request, start_call)
    if answer:
        _active_calls.setdefault(answer["pc_id"], None)
    return answer


async def _no_new_call(connection: SmallWebRTCConnection) -> None:
    return None


async def _run_tracked(connection: SmallWebRTCConnection, call: CallSettings) -> None:
    pc_id = connection.pc_id
    _active_calls[pc_id] = asyncio.current_task()
    try:
        await run_call(connection, call)
    except Exception:
        logger.exception(f"[alwaraq-voice] call {call.session_id} failed")
    finally:
        _active_calls.pop(pc_id, None)
        # However the call ended (failure, a service that stopped working, idle
        # timeout), hang up so the browser sees it end now instead of sitting in
        # a silent call. Nothing to do when the listener already hung up.
        try:
            if connection.is_connected():
                await connection.disconnect()
        except Exception as e:
            logger.warning(f"[alwaraq-voice] disconnect after call end: {e}")


@app.patch(f"{P}/api/offer")
async def ice_candidate(request: Request):
    body = await request.json()
    try:
        patch = SmallWebRTCPatchRequest(
            pc_id=body["pc_id"],
            candidates=[IceCandidate(**c) for c in body.get("candidates", [])],
        )
    except (KeyError, TypeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid ICE patch: {e}")
    await _handler.handle_patch_request(patch)
    return {"status": "success"}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT)
