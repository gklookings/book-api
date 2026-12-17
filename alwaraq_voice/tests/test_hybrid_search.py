"""Hybrid book search: window vectors + keywords, merged by reciprocal rank (no database)."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from psycopg2 import errors as pg_errors  # noqa: E402

from alwaraq_voice import book_search, config  # noqa: E402
from voice_core import arabic_terms  # noqa: E402

@pytest.fixture(autouse=True)
def _no_pieces(monkeypatch):
    """These tests are about books without OpenAI pieces (see test_pieces_search.py)."""
    monkeypatch.setattr(book_search, "has_pieces", lambda book_id: False)


PROVERB_Q = "هناك مثل في الكتاب معناه أنني أفضل أن يأكل الطير صديقي على أن أراه في القبر، ما هو هذا المثل؟"


# ── Search terms ────────────────────────────────────────────────────────────


def test_terms_drop_question_words_and_keep_content():
    terms = arabic_terms.question_terms(PROVERB_Q)
    assert "طير" in terms and "قبر" in terms and "صديق" in terms
    for filler in ("هناك", "معناه", "انني", "الكتاب"):
        assert filler not in terms


def test_stem_strips_article_and_pronoun():
    assert arabic_terms.stem("القبر") == "قبر"
    assert arabic_terms.stem("والطيور") == "طيور"
    assert arabic_terms.stem("صديقي") == "صديق"
    assert arabic_terms.stem("قبر") == "قبر"  # too short to strip anything


def test_three_letter_stem_matches_its_plural():
    import re

    p = re.compile(arabic_terms.pattern("قبر"))
    for word in ("القبر", "القبور", "المقابر"):
        assert p.search(arabic_terms.normalize(word))
    assert not p.search("قريب")
    assert arabic_terms.pattern("لوزيم") == "لوزيم"


def test_normalize_matches_the_keyword_index():
    assert arabic_terms.normalize("أَفضّلُ إلى آخِرة") == "افضل الي اخره"


def test_folding_is_the_same_as_the_chat_keyword_index():
    # alwaraq_chunk_text.text_normalized was filled with the chat's folding; the
    # voice copy must not drift from it, or spoken terms stop matching.
    normalize = pytest.importorskip("app.langchain.alwaraq_lib.normalize")
    assert arabic_terms.REMOVED_CHARS == normalize.REMOVED_CHARS
    assert arabic_terms.FOLD_FROM == normalize.FOLD_FROM
    assert arabic_terms.FOLD_TO == normalize.FOLD_TO


def test_english_terms_are_case_insensitive():
    assert arabic_terms.is_cased("proverb") and not arabic_terms.is_cased("قبر")


# ── Clipping ────────────────────────────────────────────────────────────────


def test_clip_keeps_short_text():
    assert book_search.clip("abc", 10, (0, 3)) == "abc"


def test_clip_centres_on_the_matching_window():
    text = "a" * 1000 + "MATCH" + "b" * 1000
    out = book_search.clip(text, 100, (1000, 1005))
    assert "MATCH" in out and len(out) == 100


def test_clip_without_span_keeps_the_start():
    assert book_search.clip("x" * 50 + "y" * 50, 50) == "x" * 50


# ── SQL and search ──────────────────────────────────────────────────────────


def test_sql_has_keyword_list_only_with_terms():
    assert "alwaraq_chunk_text" not in book_search._hybrid_sql([])
    sql = book_search._hybrid_sql([("~", "x"), ("~*", "y")])
    assert "%(p0)s" in sql and "%(p1)s" in sql and "~* %(p1)s" in sql


def _row(cid, text, score, span=(0, 4), has_windows=True):
    return {"id": cid, "ranks": {"w": 1}, "score": score, "start_char": span[0], "end_char": span[1],
            "text_content": text, "has_windows": has_windows}


@pytest.fixture
def fake_embed(monkeypatch):
    monkeypatch.setattr(book_search, "embed", lambda text: [0.0, 1.0])


def test_search_returns_rows_in_order(monkeypatch, fake_embed):
    captured = {}

    def fake_fetch_all(sql, params):
        captured.update(params)
        return [_row(7, "first", 0.03), _row(8, "  ", 0.02), _row(9, "second", 0.01)]

    monkeypatch.setattr(book_search.db, "fetch_all", fake_fetch_all)
    passages = book_search.search("2226", PROVERB_Q, top_k=2)
    assert [p.chunk_id for p in passages] == [7, 9]  # empty text skipped
    assert captured["b"] == "2226" and captured["top"] == 4
    assert captured["chunk"] is (config.CHUNK_VECTOR_WEIGHT > 0)
    assert any(arabic_terms.pattern("قبر") == v for k, v in captured.items() if k.startswith("p"))


def test_search_falls_back_when_tables_are_missing(monkeypatch, fake_embed):
    calls = []

    def fake_fetch_all(sql, params):
        calls.append(sql)
        if "alwaraq_chunk_windows" in sql:
            raise pg_errors.UndefinedTable()
        if "embedding_vector <=>" in sql:
            return [{"id": 5, "dist": 0.2}]
        return [{"id": 5, "text_content": "old text"}]

    monkeypatch.setattr(book_search.db, "fetch_all", fake_fetch_all)
    passages = book_search.search("2226", "سؤال")
    assert [(p.chunk_id, p.text) for p in passages] == [(5, "old text")]
    assert passages[0].score == pytest.approx(0.8)


def test_empty_query_searches_nothing(monkeypatch):
    monkeypatch.setattr(book_search.db, "fetch_all", lambda *a: pytest.fail("no query expected"))
    assert book_search.search("2226", "  ") == []


# ── Phrases and the size cap ────────────────────────────────────────────────


def test_phrases_join_adjacent_content_words():
    import re

    phrases = arabic_terms.question_phrases("لماذا سمي وادي موسى بهذا الاسم؟")
    assert len(phrases) == 1  # «سمي» and «بهذا» are stopwords
    assert re.search(phrases[0], arabic_terms.normalize("وادي مُوسى: منسوب إلى موسى"))
    assert re.search(arabic_terms.question_phrases("عقبة الطائف")[0], arabic_terms.normalize("عقبة الطائف"))


def test_no_phrases_from_english_or_short_words():
    assert arabic_terms.question_phrases("Where is the island of Duhl located?") == []


def test_keyword_list_is_capped_by_book_size():
    sql = book_search._hybrid_sql([("~", "x")])
    assert "OFFSET %(kmax)s" in sql


def test_phrases_and_cap_are_sent(monkeypatch, fake_embed):
    captured = {}
    monkeypatch.setattr(book_search.db, "fetch_all", lambda sql, params: captured.update(params) or [])
    book_search.search("94", "لماذا سمي وادي موسى بهذا الاسم؟")
    assert captured["kmax"] == config.KEYWORD_MAX_CHUNKS
    assert any("موسي" in v for k, v in captured.items() if k.startswith("p") and "\\s+" in str(v))


def test_taa_marbuta_word_matches_its_form_with_an_ending():
    import re

    # «الناقة» in the question, «كناقتك» in the book (2226: «صديقك كناقتك تعطيك اليوم لبناً»)
    text = arabic_terms.normalize("صديقك كناقتك تعطيك اليوم لبناً")
    q = "ما المثل البدوي عن الصديق والناقة؟"
    assert re.search(arabic_terms.pattern("ناقه"), text)
    assert any(re.search(p, text) for p in arabic_terms.question_phrases(q, 3))
    assert re.search(arabic_terms.pattern("ناقه"), arabic_terms.normalize("ركب الناقة"))  # plain form still matches
    assert arabic_terms.pattern("وجه") == "و[اوي]?ج[اوي]?ه"  # 3-letter stems unchanged
