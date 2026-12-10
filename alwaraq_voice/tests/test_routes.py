"""HTTP checks that run before any WebRTC: book id, book availability, call limit."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from alwaraq_voice import book_search, config  # noqa: E402
from alwaraq_voice import routes as server  # noqa: E402

OFFER = {"sdp": "v=0", "type": "offer"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(book_search, "warm_up", lambda: None)
    monkeypatch.setattr(book_search, "book_exists", lambda book_id: book_id == "603")
    monkeypatch.setattr(
        book_search, "book_info", lambda book_id: book_search.BookInfo(book_id, "ديوان المتنبي", None)
    )
    server._active_calls.clear()
    app = FastAPI()
    app.include_router(server.router)
    with TestClient(app) as c:
        yield c
    server._active_calls.clear()


P = config.ROUTE_PREFIX


def test_health(client):
    assert client.get(f"{P}/health").json()["ok"] is True


def test_book_known(client):
    body = client.get(f"{P}/books/603").json()
    assert body == {"bookId": "603", "title": "ديوان المتنبي", "author": None, "available": True}


def test_book_unknown(client):
    assert client.get(f"{P}/books/999999").status_code == 404


def test_offer_needs_sdp(client):
    assert client.post(f"{P}/api/offer", json={"requestData": {"bookId": "603"}}).status_code == 400


def test_offer_needs_book_id(client):
    assert client.post(f"{P}/api/offer", json=OFFER).status_code == 400
    bad = {**OFFER, "requestData": {"bookId": "603; drop table"}}
    assert client.post(f"{P}/api/offer", json=bad).status_code == 400


def test_offer_unknown_book(client):
    r = client.post(f"{P}/api/offer", json={**OFFER, "requestData": {"bookId": "999999"}})
    assert r.status_code == 404


def test_offer_snake_case_request_data_is_read(client):
    r = client.post(f"{P}/api/offer", json={**OFFER, "request_data": {"book_id": "999999"}})
    assert r.status_code == 404  # reached the book check, so book_id was read


def test_offer_call_limit(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_SESSIONS", 1)
    server._active_calls["busy"] = None
    r = client.post(f"{P}/api/offer", json={**OFFER, "requestData": {"bookId": "603"}})
    assert r.status_code == 429


def test_offer_refused_without_openai_key(client, monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    r = client.post(f"{P}/api/offer", json={**OFFER, "requestData": {"bookId": "603"}})
    assert r.status_code == 503
    assert client.get(f"{P}/health").json()["configured"] is False


def test_ice_patch_unknown_peer(client):
    r = client.patch(f"{P}/api/offer", json={"pc_id": "nope", "candidates": []})
    assert r.status_code == 404


def test_ice_patch_malformed(client):
    assert client.patch(f"{P}/api/offer", json={"candidates": []}).status_code == 400


@pytest.mark.parametrize(
    "data, expected",
    [
        ({"greeting": True}, True),
        ({"greeting": False}, False),
        ({}, True),  # the web client does not send it
        ({"greeting": "false"}, True),  # only a real JSON boolean counts
        ({"greeting": 0}, True),
        ({"greeting": None}, True),
    ],
)
def test_parse_greeting(data, expected):
    assert server.parse_greeting({"bookId": "603", **data}) is expected


@pytest.mark.parametrize("greeting, expected", [(False, False), (True, True), ("false", True), (None, True)])
def test_offer_passes_greeting_to_the_call(client, monkeypatch, greeting, expected):
    started = []

    class FakeHandler:
        async def handle_web_request(self, request, on_connection):
            await on_connection(object())
            return {"pc_id": "pc-test", "sdp": "v=0", "type": "answer"}

        async def close(self):  # called on app shutdown
            pass

    async def fake_run_tracked(connection, call):
        started.append(call)

    monkeypatch.setattr(server, "_handler", FakeHandler())
    monkeypatch.setattr(server, "_run_tracked", fake_run_tracked)
    data = {"bookId": "603", "language": "en"}
    if greeting is not None:
        data["greeting"] = greeting
    r = client.post(f"{P}/api/offer", json={**OFFER, "requestData": data})
    assert r.status_code == 200
    assert [c.greeting for c in started] == [expected]
