"""In-memory search over the collection, and cleaning of the old spreadsheet columns."""

import json

import numpy as np
import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from dairalaqool_voice import config, search  # noqa: E402

# Real chunks from the collection (legacy spreadsheet rows).
LEGACY = [
    (
        "قطع الله يده ويشتت شمله. ابن شنبوذ المقرئ 33.322496 بغداد 44.388885 934 ميلادية "
        "2020-05-26 322 934 ميلادية 3 أطالع بين الأوراق قصيدة",
        ["ابن شنبوذ المقرئ", "بغداد", "أطالع بين الأوراق"],
    ),
    (
        "فسملوا عينيه حتى سالتا على خديه. سمل القاهر بالله 33.319914 بغداد 44.390945 ... 2020-06-16 9 لمّا اشتهر أمري",
        ["سمل القاهر بالله", "بغداد لمّا اشتهر أمري"],
    ),
    (
        "لَحُثُّ راحِلَتَيَّ الفَقرَ وَالأَدَبا راحلتا الفقر والأدب 33.311737 44.3894 325 2020-05-29 303 915 8 بلغني اليوم",
        ["راحلتا الفقر والأدب", "بلغني اليوم"],
    ),
]


@pytest.mark.parametrize("raw, kept", LEGACY)
def test_legacy_columns_are_removed(raw, kept):
    out = search.clean_legacy_text(raw)
    assert not any(ch.isdigit() for ch in out), out
    assert "..." not in out
    for words in kept:
        assert words in out


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("يلادي 199 كان كافور الإخشيدي ينشد دائماً", "كان كافور الإخشيدي ينشد دائماً"),
        ("هجريّة 226 هكذا انتهى قتلة الحلاّج", "هكذا انتهى قتلة الحلاّج"),
        ("350 هحريّة 211 علمت انّ أبي فراس", "علمت انّ أبي فراس"),
        ("153 حضرت مجلس أبي أحمد", "حضرت مجلس أبي أحمد"),
        ("320هجريّة 249 حدثني ابن خالويه", "حدثني ابن خالويه"),
    ],
)
def test_a_chunk_starting_inside_the_previous_rows_columns(raw, expected):
    assert search.clean_legacy_text(raw) == expected


def test_numbers_in_the_story_are_kept():
    text = "في سنة 322 هـ عُزل الوزير، وأخذ منه ثلاثين ألف دينار"
    assert search.clean_legacy_text(text) == text


def test_spreadsheet_header_and_row_id_are_removed():
    out = search.clean_legacy_text(
        "story_id content title latitude locationName longitude storyRealDate audio_binary_data "
        "display_date storyYearHijari storyYearMiladi 2 بلغني وأنا في حبس يوسف"
    )
    assert out == "بلغني وأنا في حبس يوسف"


def test_doc_chunks_keep_their_text_and_get_their_story_title():
    meta = {"source": "نسخة خاضعة للتعديل.docx", "title": "جواب المرأة قد خرج", "story_index": 2}
    first = search.passage_text("جواب المرأة قد خرج\nسنة 312 هـــ:\nهذه هي أيام", meta)
    assert first == "جواب المرأة قد خرج سنة 312 هـــ: هذه هي أيام"  # title already there
    later = search.passage_text("فوقف وانتبه إليها، فقالت:", meta)
    assert later == "«جواب المرأة قد خرج»: فوقف وانتبه إليها، فقالت:"


def _row(i, vec, text="نص", meta=None):
    return {"id": f"id{i}", "document": text, "meta": json.dumps(meta or {}), "vec": json.dumps(vec)}


def test_rank_orders_by_similarity_and_caps_top_k():
    corpus = search.build_corpus(
        [_row(0, [1, 0, 0], "أ"), _row(1, [0, 1, 0], "ب"), _row(2, [0.9, 0.1, 0], "ج")]
    )
    got = search.rank(corpus, np.array([1, 0, 0], dtype=np.float32), top_k=2)
    assert [p.chunk_id for p in got] == ["id0", "id2"]
    assert got[0].score == pytest.approx(1.0)
    assert len(search.rank(corpus, np.array([1, 0, 0], dtype=np.float32), top_k=10)) == 3


def test_passages_are_cut_to_the_configured_length(monkeypatch):
    monkeypatch.setattr(config, "PASSAGE_MAX_CHARS", 5)
    corpus = search.build_corpus([_row(0, [1, 0], "كلمات كثيرة جدا")])
    assert search.rank(corpus, np.array([1, 0], dtype=np.float32), 1)[0].text == "كلمات"


def test_empty_collection():
    corpus = search.build_corpus([])
    assert len(corpus) == 0
    assert search.rank(corpus, np.array([1.0], dtype=np.float32), 5) == []


@pytest.fixture
def loaded(monkeypatch):
    """search.corpus() backed by a fake loader that counts its loads."""
    loads = []

    def fake_load():
        loads.append(1)
        return search.build_corpus([_row(len(loads), [1, 0])])

    monkeypatch.setattr(search, "load_corpus", fake_load)
    monkeypatch.setattr(search, "_corpus", None)
    monkeypatch.setattr(search, "_stale", False)
    monkeypatch.setattr(search, "_reload_in_background", lambda: loads.append("bg"))
    return loads


def test_collection_is_loaded_once_and_reused(loaded):
    first = search.corpus()
    assert search.corpus() is first
    assert loaded == [1]


def test_invalidate_triggers_a_reload_but_serves_the_old_copy_meanwhile(loaded):
    first = search.corpus()
    search.invalidate()
    assert search.corpus() is first
    assert loaded == [1, "bg"]


def test_search_embeds_the_question_and_ranks(monkeypatch, loaded):
    monkeypatch.setattr(search, "embed", lambda text: np.array([1, 0], dtype=np.float32))
    got = search.search("من هو ابن الفرات؟")
    assert [p.chunk_id for p in got] == ["id1"]
    assert search.search("   ") == []
