"""Voice search on a prepared book: OpenAI pieces join the merge; OpenAI trouble never breaks a search."""

import time

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from psycopg2 import errors as pg_errors  # noqa: E402

from alwaraq_voice import book_search, config  # noqa: E402


def _row(cid, text, ranks):
    return {"id": cid, "ranks": ranks, "score": 0.03, "start_char": 0, "end_char": 4,
            "text_content": text, "has_windows": True}


@pytest.fixture
def prepared(monkeypatch):
    monkeypatch.setattr(book_search, "embed", lambda text: [0.0, 1.0])
    monkeypatch.setattr(book_search, "has_pieces", lambda book_id: True)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config, "PIECES_WEIGHT", 1.0)


def test_sql_has_the_pieces_list_only_when_asked():
    assert "alwaraq_chunk_pieces" not in book_search._hybrid_sql([])
    sql = book_search._hybrid_sql([], pieces=True)
    assert "alwaraq_chunk_pieces" in sql and "%(pv)s" in sql and "WHEN 'p' THEN %(wp)s" in sql
    assert "JOIN books b ON b.id = p.chunk_id" in sql  # stale pieces after a re-upload are ignored


def test_prepared_book_sends_the_openai_vector(monkeypatch, prepared):
    monkeypatch.setattr(book_search, "embed_openai", lambda text: [0.5, 0.25])
    captured = {}

    def fake_fetch_all(sql, params):
        captured.update(params, sql=sql)
        return [_row(7, "the proverb", {"w": 3, "p": 1})]

    monkeypatch.setattr(book_search.db, "fetch_all", fake_fetch_all)
    passages = book_search.search("2226", "a question")
    assert [p.chunk_id for p in passages] == [7]
    assert captured["pv"] == "[0.5,0.25]" and captured["wp"] == 1.0
    assert "alwaraq_chunk_pieces" in captured["sql"]


def test_openai_failure_searches_without_pieces(monkeypatch, prepared):
    def boom(text):
        raise RuntimeError("quota")

    monkeypatch.setattr(book_search, "embed_openai", boom)
    captured = {}
    monkeypatch.setattr(book_search.db, "fetch_all",
                        lambda sql, params: captured.update(params, sql=sql) or [_row(7, "x", {"w": 1})])
    assert [p.chunk_id for p in book_search.search("2226", "a question")] == [7]
    assert captured["pv"] is None and "alwaraq_chunk_pieces" not in captured["sql"]


def test_slow_openai_is_not_waited_for(monkeypatch, prepared):
    monkeypatch.setattr(config, "PIECES_EMBED_TIMEOUT_S", 0.05)
    monkeypatch.setattr(book_search, "embed_openai", lambda text: time.sleep(1) or [1.0])
    captured = {}
    monkeypatch.setattr(book_search.db, "fetch_all", lambda sql, params: captured.update(params) or [])
    started = time.perf_counter()
    book_search.search("2226", "a question")
    assert time.perf_counter() - started < 0.5
    assert captured["pv"] is None


def test_no_key_or_zero_weight_never_calls_openai(monkeypatch, prepared):
    monkeypatch.setattr(book_search, "embed_openai", lambda text: pytest.fail("no OpenAI call expected"))
    monkeypatch.setattr(book_search.db, "fetch_all", lambda sql, params: [])
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    book_search.search("2226", "a question")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config, "PIECES_WEIGHT", 0.0)
    book_search.search("2226", "a question")


def test_missing_pieces_table_retries_without_it(monkeypatch, prepared):
    monkeypatch.setattr(book_search, "embed_openai", lambda text: [1.0])
    sqls = []

    def fake_fetch_all(sql, params):
        sqls.append(sql)
        if "alwaraq_chunk_pieces" in sql:
            raise pg_errors.UndefinedTable()
        return [_row(7, "x", {"w": 1})]

    monkeypatch.setattr(book_search.db, "fetch_all", fake_fetch_all)
    assert [p.chunk_id for p in book_search.search("2226", "a question")] == [7]
    assert len(sqls) == 2 and "alwaraq_chunk_pieces" not in sqls[1]


def test_has_pieces_is_cached_and_safe(monkeypatch):
    book_search._has_pieces.clear()
    calls = []
    monkeypatch.setattr(book_search.db, "fetch_one", lambda sql, params: calls.append(params) or {"ok": 1})
    assert book_search.has_pieces("12") and book_search.has_pieces("12")
    assert len(calls) == 1

    def down(sql, params):
        raise pg_errors.UndefinedTable()

    monkeypatch.setattr(book_search.db, "fetch_one", down)
    assert book_search.has_pieces("13") is False
    book_search._has_pieces.clear()
