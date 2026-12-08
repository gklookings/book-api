"""BookContextInjector: passages reach the LLM, the stored conversation stays clean."""

import pytest

pytest.importorskip("pipecat")  # skipped when run from the main book-api venv

from pipecat.frames.frames import LLMContextFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402

from alwaraq_voice.book_context import (  # noqa: E402
    BookContextInjector,
    build_messages,
    message_text,
    search_text,
)
from alwaraq_voice.book_search import Passage  # noqa: E402


def _passage(text: str) -> Passage:
    return Passage(chunk_id=1, text=text, score=0.9)


def test_message_text_reads_string_and_parts():
    assert message_text({"role": "user", "content": "مرحبا"}) == "مرحبا"
    parts = {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]}
    assert message_text(parts) == "a b"
    assert message_text("not a message") == ""


def test_search_text_adds_previous_user_turn_only():
    messages = [
        {"role": "user", "content": "من هو المتنبي؟"},
        {"role": "assistant", "content": "شاعر عربي."},
        {"role": "user", "content": "أين ولد؟"},
    ]
    assert search_text(messages, previous_turns=1) == "من هو المتنبي؟\nأين ولد؟"
    assert search_text(messages, previous_turns=0) == "أين ولد؟"


def test_build_messages_puts_passages_before_question_and_trims_history():
    history = [{"role": "user", "content": f"q{i}"} for i in range(5)]
    out = build_messages(history, [_passage("نص")], max_history=2)
    assert [m["content"] for m in out[:2]] == ["q2", "q3"]
    assert out[2]["role"] == "developer" and "نص" in out[2]["content"]
    assert out[3] == {"role": "user", "content": "q4"}


@pytest.mark.asyncio
async def test_injector_sends_copy_with_passages_and_leaves_context_alone():
    calls = []

    def fake_search(book_id, query):
        calls.append((book_id, query))
        return [_passage("ولد المتنبي في الكوفة")]

    context = LLMContext(messages=[{"role": "user", "content": "أين ولد المتنبي؟"}])
    down, _ = await run_test(
        BookContextInjector("603", search=fake_search),
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )

    assert calls == [("603", "أين ولد المتنبي؟")]
    sent = down[0].context.get_messages()
    assert sent[-1] == {"role": "user", "content": "أين ولد المتنبي؟"}
    assert "الكوفة" in sent[-2]["content"]
    # The real conversation was not touched.
    assert context.get_messages() == [{"role": "user", "content": "أين ولد المتنبي؟"}]


@pytest.mark.asyncio
async def test_injector_passes_greeting_through_without_search():
    def fail_search(book_id, query):
        raise AssertionError("no search expected")

    context = LLMContext(messages=[{"role": "developer", "content": "Greet the listener."}])
    down, _ = await run_test(
        BookContextInjector("603", search=fail_search),
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    assert down[0].context is context


@pytest.mark.asyncio
async def test_injector_survives_search_failure():
    def broken_search(book_id, query):
        raise RuntimeError("db down")

    context = LLMContext(messages=[{"role": "user", "content": "سؤال"}])
    down, _ = await run_test(
        BookContextInjector("603", search=broken_search),
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    note = down[0].context.get_messages()[-2]
    assert note["role"] == "developer" and "none were found" in note["content"]


@pytest.mark.asyncio
async def test_injector_reuses_search_for_same_question():
    calls = []

    def fake_search(book_id, query):
        calls.append(query)
        return [_passage("x")]

    messages = [{"role": "user", "content": "سؤال"}]
    await run_test(
        BookContextInjector("603", search=fake_search),
        frames_to_send=[
            LLMContextFrame(context=LLMContext(messages=list(messages)), speculation=True),
            LLMContextFrame(context=LLMContext(messages=list(messages))),
        ],
        expected_down_frames=[LLMContextFrame, LLMContextFrame],
    )
    assert calls == ["سؤال"]
