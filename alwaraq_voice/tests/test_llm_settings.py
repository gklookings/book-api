"""The answer model's request settings: GPT-5 / o-series need max_completion_tokens and a reasoning effort."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from alwaraq_voice import bot, config  # noqa: E402
from voice_core import call  # noqa: E402


def _spec(model, effort="none"):
    settings = bot.voice_settings()
    settings = call.VoiceSettings(**{**settings.__dict__, "openai_api_key": "sk-test", "llm_model": model,
                                     "llm_reasoning_effort": effort})
    return call.CallSpec(session_id="s", language="en", greeting=False, settings=settings,
                         system_instruction="sys", greeting_instruction="hi", session_message={},
                         make_context_injector=lambda on_search: None, search_event="e", log_tag="t")


def _params(model, effort="none"):
    llm = call._llm(_spec(model, effort))
    return llm.build_chat_completion_params({"messages": []})


def test_default_is_gpt_5_1_without_thinking():
    assert config.LLM_MODEL == "gpt-5.1" and config.LLM_REASONING_EFFORT == "none"


def test_gpt5_sends_max_completion_tokens_and_reasoning_effort():
    p = _params("gpt-5.1")
    assert p["model"] == "gpt-5.1" and p["reasoning_effort"] == "none"
    assert p["max_completion_tokens"] == config.LLM_MAX_TOKENS
    assert "max_tokens" not in p or not isinstance(p["max_tokens"], int)


def test_gpt4_keeps_max_tokens_and_no_reasoning_effort():
    p = _params("gpt-4.1-mini")
    assert p["max_tokens"] == config.LLM_MAX_TOKENS and "reasoning_effort" not in p


def test_empty_effort_is_not_sent():
    assert "reasoning_effort" not in _params("gpt-5.1", effort="")


def test_reasoning_model_names():
    assert call.is_reasoning_model("gpt-5.1") and call.is_reasoning_model("o4-mini")
    assert call.is_reasoning_model("gpt-6-luna") and call.is_reasoning_model("gpt-6.2-sol")
    assert not call.is_reasoning_model("gpt-4.1") and not call.is_reasoning_model("omni")
