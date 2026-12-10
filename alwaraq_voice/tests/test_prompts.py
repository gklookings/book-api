"""The system prompt with and without the spoken greeting."""

from alwaraq_voice import prompts

ARGS = ("تاريخ مكة المشرفة والمسجد الحرام", None, "331")


def test_greeting_prompt_is_unchanged_by_default():
    for language in ("ar", "en", "auto"):
        default = prompts.system_instruction(*ARGS, language)
        assert prompts.system_instruction(*ARGS, language, greeting=True) == default
        assert "speaks first" not in default


def test_no_greeting_prompt_lets_the_first_answer_stand_alone():
    for language in ("ar", "en"):
        base = prompts.system_instruction(*ARGS, language)
        no_greeting = prompts.system_instruction(*ARGS, language, greeting=False)
        assert no_greeting.startswith(base)
        assert "The listener speaks first" in no_greeting
