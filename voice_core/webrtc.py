"""
The WebRTC handshake shared by every voice product, and the process-wide call registry.

All voice calls in this process share ACTIVE_CALLS, so a product's MAX_SESSIONS
cap counts every call, whichever product it is for: the cap protects the CPU of
the one process they all run in. Each product keeps its own
SmallWebRTCRequestHandler; a call's ICE PATCH goes to the same route prefix
that took its offer. The process must run as a single worker.
"""

import asyncio
from collections.abc import Awaitable, Callable

from fastapi import BackgroundTasks, HTTPException
from loguru import logger
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

# pc_id -> the task running the call (None between the answer and the bot starting).
ACTIVE_CALLS: dict[str, asyncio.Task | None] = {}


def make_handler(ice_servers: list[dict]) -> SmallWebRTCRequestHandler:
    return SmallWebRTCRequestHandler(ice_servers=[IceServer(**s) for s in ice_servers])


def clean_text(value, limit: int = 300) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())[:limit]
    return value or None


def parse_greeting(data: dict) -> bool:
    """Whether the bot greets first. Only a real boolean counts; anything else keeps the greeting."""
    value = data.get("greeting")
    return value if isinstance(value, bool) else True


def parse_language(data: dict, default: str, allowed=frozenset({"ar", "en", "auto"})) -> str:
    language = str(data.get("language") or default).lower()
    return language if language in allowed else default


async def _no_new_call(connection: SmallWebRTCConnection) -> None:
    return None


async def accept_offer(
    body,
    *,
    handler: SmallWebRTCRequestHandler,
    openai_api_key: str,
    max_sessions: int,
    prepare_call: Callable[[dict], Awaitable[object]],
    run_tracked: Callable[[SmallWebRTCConnection, object], Awaitable[None]],
    background_tasks: BackgroundTasks,
    active_calls: dict = ACTIVE_CALLS,
):
    """
    POST /api/offer. `prepare_call(requestData)` checks the product's own inputs
    (raising HTTPException on bad ones) and returns what `run_tracked` needs to
    run the call.
    """
    if not isinstance(body, dict) or not body.get("sdp") or not body.get("type"):
        raise HTTPException(status_code=400, detail="sdp and type are required")
    webrtc_request = SmallWebRTCRequest.from_dict(
        {k: body[k] for k in ("sdp", "type", "pc_id", "restart_pc", "request_data", "requestData") if k in body}
    )

    # A renegotiation of a call already running: no new bot.
    if webrtc_request.pc_id and webrtc_request.pc_id in active_calls:
        return await handler.handle_web_request(webrtc_request, _no_new_call)

    if not openai_api_key:
        # Refuse before WebRTC starts: accepting the call and then failing leaves
        # the browser waiting for a bot that never comes until it times out.
        raise HTTPException(
            status_code=503,
            detail="Voice service is not configured (OPENAI_API_KEY missing); set it and restart the service",
        )

    if len(active_calls) >= max_sessions:
        raise HTTPException(status_code=429, detail="Too many voice calls right now, try again shortly")

    data = webrtc_request.request_data if isinstance(webrtc_request.request_data, dict) else {}
    call = await prepare_call(data)

    async def start_call(connection: SmallWebRTCConnection):
        background_tasks.add_task(run_tracked, connection, call)

    answer = await handler.handle_web_request(webrtc_request, start_call)
    if answer:
        active_calls.setdefault(answer["pc_id"], None)
    return answer


async def run_tracked(
    connection: SmallWebRTCConnection,
    run: Callable[[SmallWebRTCConnection], Awaitable[None]],
    *,
    log_tag: str,
    session_id: str,
    active_calls: dict = ACTIVE_CALLS,
) -> None:
    """Runs one call, registered in `active_calls` while it lasts, and hangs up when it ends."""
    pc_id = connection.pc_id
    active_calls[pc_id] = asyncio.current_task()
    try:
        await run(connection)
    except Exception:
        logger.exception(f"{log_tag} call {session_id} failed")
    finally:
        active_calls.pop(pc_id, None)
        # However the call ended (failure, a service that stopped working, idle
        # timeout), hang up so the browser sees it end now instead of sitting in
        # a silent call. Nothing to do when the listener already hung up.
        try:
            if connection.is_connected():
                await connection.disconnect()
        except Exception as e:
            logger.warning(f"{log_tag} disconnect after call end: {e}")


async def ice_patch(body, handler: SmallWebRTCRequestHandler) -> dict:
    """PATCH /api/offer: trickled ICE candidates."""
    try:
        patch = SmallWebRTCPatchRequest(
            pc_id=body["pc_id"],
            candidates=[IceCandidate(**c) for c in body.get("candidates", [])],
        )
    except (KeyError, TypeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid ICE patch: {e}")
    await handler.handle_patch_request(patch)
    return {"status": "success"}
