"""Query rewrite + multi-wording search: follow-ups and misheard names still reach the right passage."""

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from pipecat.frames.frames import LLMContextFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402

from alwaraq_voice import book_search, query_rewrite  # noqa: E402
from voice_core.context import KnowledgeContextInjector  # noqa: E402
from voice_core.passages import Passage  # noqa: E402

CONVERSATION = [
    {"role": "user", "content": "Why was Sayyid Ali not successful?"},
    {"role": "assistant", "content": "The tribes controlling the route did not allow outsiders to take their camels."},
    {"role": "user", "content": "Yes."},
]


def _injector(search, search_many=None, rewrite=None, timeout=1.0):
    return KnowledgeContextInjector(
        search, passages_message=lambda ps: "P:" + "|".join(p.text for p in ps), previous_turns=1,
        max_history=12, label="test", rewrite=rewrite, rewrite_timeout=timeout, search_many=search_many,
    )


async def _run(injector, messages):
    down, _ = await run_test(injector, frames_to_send=[LLMContextFrame(context=LLMContext(messages=list(messages)))],
                             expected_down_frames=[LLMContextFrame])
    return down[0].context.get_messages()


@pytest.mark.asyncio
async def test_plain_text_and_rewrites_are_searched_together():
    seen = []

    def many(queries):
        seen.append(queries)
        return [Passage(chunk_id=1, text="Zuwaya and Majabra", score=1.0)]

    rewrite = lambda messages: ["names of the tribes that blocked Sayyid Ali's camels", "أسماء القبائل"]
    sent = await _run(_injector(lambda q: pytest.fail("single search not expected"), many, rewrite), CONVERSATION)
    assert seen == [["Why was Sayyid Ali not successful?\nYes.",
                     "names of the tribes that blocked Sayyid Ali's camels", "أسماء القبائل"]]
    assert "Majabra" in sent[-2]["content"]


@pytest.mark.asyncio
async def test_failing_or_slow_rewrite_falls_back_to_the_plain_text():
    seen = []
    search = lambda q: seen.append(q) or []

    def boom(messages):
        raise RuntimeError("quota")

    await _run(_injector(search, None, boom), CONVERSATION)
    await _run(_injector(search, None, lambda m: time.sleep(0.5) or ["late"], timeout=0.05), CONVERSATION)
    assert seen == ["Why was Sayyid Ali not successful?\nYes."] * 2


@pytest.mark.asyncio
async def test_no_rewrite_keeps_the_old_behaviour():
    seen = []
    await _run(_injector(lambda q: seen.append(q) or []), CONVERSATION)
    assert seen == ["Why was Sayyid Ali not successful?\nYes."]


def test_search_many_merges_by_rank_and_keeps_one_copy(monkeypatch):
    lists = {
        "plain": [Passage(1, "a", 1), Passage(2, "b", 1)],
        "rewrite": [Passage(3, "c", 1), Passage(2, "b", 1)],
    }
    monkeypatch.setattr(book_search, "search", lambda book_id, q, k=None: lists[q])
    out = book_search.search_many("1", ["plain", "rewrite", " plain "], top_k=2)
    assert [p.chunk_id for p in out] == [2, 1]  # found by both wordings beats rank 1 in one


def test_search_many_survives_one_failed_wording(monkeypatch):
    def search(book_id, q, k=None):
        if q == "bad":
            raise RuntimeError("db")
        return [Passage(5, "x", 1)]

    monkeypatch.setattr(book_search, "search", search)
    assert [p.chunk_id for p in book_search.search_many("1", ["good", "bad"])] == [5]


def test_rewriter_returns_two_wordings_and_sends_a_short_transcript(monkeypatch):
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='"names of the tribes near Jaghbub"\nأسماء القبائل قرب الجغبوب\n'))])

    monkeypatch.setattr(query_rewrite, "_openai", lambda: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    rewrite = query_rewrite.make_rewriter("في صحراء ليبيا", "Hassanein", "2226")
    messages = [{"role": "system", "content": "secret prompt"}, {"role": "developer", "content": "P: passages"},
                *CONVERSATION]
    assert rewrite(messages) == ["names of the tribes near Jaghbub", "أسماء القبائل قرب الجغبوب"]
    sent = calls[0]["messages"][1]["content"]
    assert "secret prompt" not in sent and "passages" not in sent
    assert sent.splitlines()[-1] == "Listener: Yes."
    assert "Arabic" in calls[0]["messages"][0]["content"]
