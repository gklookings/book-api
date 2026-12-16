"""HTTP checks before any WebRTC: no book id needed, availability, the call cap shared with Alwaraq Voice."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from dairalaqool_voice import config, search  # noqa: E402
from dairalaqool_voice import routes as server  # noqa: E402
from voice_core import webrtc  # noqa: E402

OFFER = {"sdp": "v=0", "type": "offer"}
P = config.ROUTE_PREFIX


@pytest.fixture
def state(monkeypatch):
    s = {"available": True}
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(search, "warm_up", lambda: None)
    monkeypatch.setattr(search, "available", lambda: s["available"])
    return s


@pytest.fixture
def client(state):
    webrtc.ACTIVE_CALLS.clear()
    app = FastAPI()
    app.include_router(server.router)
    with TestClient(app) as c:
        yield c
    webrtc.ACTIVE_CALLS.clear()


@pytest.fixture
def started(monkeypatch):
    """Replaces WebRTC: the offer 'connects' at once and the call is recorded, not run."""
    calls = []

    class FakeHandler:
        async def handle_web_request(self, request, on_connection):
            await on_connection(object())
            return {"pc_id": "pc-test", "sdp": "v=0", "type": "answer"}

        async def close(self):
            pass

    async def fake_run_tracked(connection, call):
        calls.append(call)

    monkeypatch.setattr(server, "_handler", FakeHandler())
    monkeypatch.setattr(server, "_run_tracked", fake_run_tracked)
    return calls


def test_health(client):
    body = client.get(f"{P}/health").json()
    assert body["ok"] is True and body["configured"] is True


def test_info(client, state):
    assert client.get(f"{P}/info").json() == {
        "title": "يوميات دير العاقول", "narrator": "أبو الطيب المتنبي", "available": True,
    }
    state["available"] = False
    assert client.get(f"{P}/info").json()["available"] is False


def test_offer_needs_sdp(client):
    assert client.post(f"{P}/api/offer", json={"requestData": {}}).status_code == 400


def test_offer_needs_no_book_id(client, started):
    r = client.post(f"{P}/api/offer", json=OFFER)
    assert r.status_code == 200
    assert len(started) == 1
    assert started[0].language == config.DEFAULT_LANGUAGE and started[0].greeting is True


@pytest.mark.parametrize(
    "data, language, greeting",
    [
        ({"language": "en", "greeting": False}, "en", False),
        ({"language": "AUTO"}, "auto", True),
        ({"language": "fr", "greeting": "false"}, config.DEFAULT_LANGUAGE, True),
    ],
)
def test_offer_reads_language_and_greeting(client, started, data, language, greeting):
    r = client.post(f"{P}/api/offer", json={**OFFER, "requestData": data})
    assert r.status_code == 200
    assert (started[0].language, started[0].greeting) == (language, greeting)


def test_offer_when_the_diaries_are_unavailable(client, state, started):
    state["available"] = False
    assert client.post(f"{P}/api/offer", json=OFFER).status_code == 503
    assert started == []


def test_offer_refused_without_openai_key(client, monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    assert client.post(f"{P}/api/offer", json=OFFER).status_code == 503
    assert client.get(f"{P}/health").json()["configured"] is False


def test_call_cap_counts_alwaraq_calls_too(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_SESSIONS", 1)
    # A call running on Alwaraq Voice fills the shared registry.
    from alwaraq_voice import routes as alwaraq_routes

    alwaraq_routes._active_calls["alwaraq-call"] = None
    assert client.post(f"{P}/api/offer", json=OFFER).status_code == 429
    assert client.get(f"{P}/health").json()["activeCalls"] == 1


def test_ice_patch_unknown_peer(client):
    assert client.patch(f"{P}/api/offer", json={"pc_id": "nope", "candidates": []}).status_code == 404


def test_ice_patch_malformed(client):
    assert client.patch(f"{P}/api/offer", json={"candidates": []}).status_code == 400
