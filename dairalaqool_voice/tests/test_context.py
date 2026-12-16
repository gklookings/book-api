"""The diaries' passages reach the LLM; the stored conversation stays clean."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from pipecat.frames.frames import LLMContextFrame  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402

from dairalaqool_voice import bot  # noqa: E402
from voice_core.passages import Passage  # noqa: E402


@pytest.mark.asyncio
async def test_whole_collection_is_searched_with_the_question():
    calls = []

    def fake_search(query):
        calls.append(query)
        return [Passage("x", "«جواب المرأة قد خرج»: فقالت المرأة: إني تركتك أيها الوزير", 0.9)]

    question = {"role": "user", "content": "ما قصة المرأة مع ابن الفرات؟"}
    context = LLMContext(messages=[question])
    down, _ = await run_test(
        bot.context_injector(search_fn=fake_search),
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[LLMContextFrame],
    )
    assert calls == ["ما قصة المرأة مع ابن الفرات؟"]  # no book id: the question alone
    sent = down[0].context.get_messages()
    assert sent[-1] == question
    assert sent[-2]["role"] == "developer" and "your diaries" in sent[-2]["content"]
    assert context.get_messages() == [question]


def test_call_spec_uses_the_male_voice_and_session_message():
    spec = bot.call_spec(bot.CallSettings(session_id="s1", language="ar", greeting=False))
    assert spec.settings.tts_voice == "cedar"
    assert spec.session_message == {
        "type": "session", "sessionId": "s1", "title": "يوميات دير العاقول",
        "narrator": "أبو الطيب المتنبي", "greeting": False,
    }
    assert spec.search_event == "search"
    assert "The listener speaks first" in spec.system_instruction
