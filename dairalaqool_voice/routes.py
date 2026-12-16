"""
HTTP side of Dairalaqool Voice: the WebRTC handshake and an availability check.

An APIRouter included by the main book-api app (`app/server/api.py`). The
offer / ICE handling and the registry of active calls are shared with Alwaraq
Voice (`voice_core.webrtc`), so the call limit counts calls of both products.

Routes (under DAIRALAQOOL_VOICE_ROUTE_PREFIX, default /dairalaqool-voice):
    GET   /health        voice is up (and has an OpenAI key)
    GET   /info          title, narrator, whether the collection has passages
    POST  /api/offer     WebRTC offer -> answer; starts the call
    PATCH /api/offer     trickled ICE candidates

POST /api/offer takes the body the Pipecat SmallWebRTC client sends. There is
no book id: the knowledge is the whole Dairalaqool collection.
    {"sdp": "...", "type": "offer", "pc_id": null, "restart_pc": false,
     "requestData": {"language": "ar", "greeting": true}}
"""

import asyncio
import threading
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from loguru import logger
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from dairalaqool_voice import config, search
from dairalaqool_voice.bot import CallSettings, run_call
from voice_core import webrtc

router = APIRouter(prefix=config.ROUTE_PREFIX, tags=["dairalaqool-voice"])

_handler = webrtc.make_handler(config.ICE_SERVERS)
# Every voice call in the process, Alwaraq's and Dairalaqool's (one shared dict).
_active_calls = webrtc.ACTIVE_CALLS


def _warm_up() -> None:
    logger.info("[dairalaqool-voice] loading the embedding model and the collection")
    try:
        search.warm_up()
        logger.info("[dairalaqool-voice] ready")
    except Exception as e:
        logger.error(f"[dairalaqool-voice] warm-up failed (calls will retry on demand): {e}")


@router.on_event("startup")
def _on_startup() -> None:
    if not config.OPENAI_API_KEY:
        logger.warning("[dairalaqool-voice] OPENAI_API_KEY is not set: voice calls will be refused")
    threading.Thread(target=_warm_up, daemon=True).start()


@router.on_event("shutdown")
async def _on_shutdown() -> None:
    await _handler.close()
    search.close()


async def _available() -> bool:
    try:
        return await asyncio.to_thread(search.available)
    except Exception as e:
        logger.error(f"[dairalaqool-voice] could not load the collection: {e}")
        return False


@router.get("/health")
async def health():
    return {
        "ok": True,
        "configured": bool(config.OPENAI_API_KEY),
        "activeCalls": len(_active_calls),
        "maxCalls": config.MAX_SESSIONS,
    }


@router.get("/info")
async def info():
    return {"title": config.TITLE, "narrator": config.NARRATOR, "available": await _available()}


async def _prepare_call(data: dict) -> CallSettings:
    if not await _available():
        raise HTTPException(status_code=503, detail="The Dairalaqool diaries are not available right now")
    return CallSettings(
        session_id=str(uuid.uuid4()),
        language=webrtc.parse_language(data, config.DEFAULT_LANGUAGE),
        greeting=webrtc.parse_greeting(data),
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
        log_tag="[dairalaqool-voice]",
        session_id=call.session_id,
        active_calls=_active_calls,
    )


@router.patch("/api/offer")
async def ice_candidate(request: Request):
    return await webrtc.ice_patch(await request.json(), _handler)
