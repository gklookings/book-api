"""al-Mutanabbi's prompts: first person, grounded in the diaries, greeting on/off."""

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from dairalaqool_voice import prompts  # noqa: E402
from voice_core.passages import Passage  # noqa: E402


@pytest.mark.parametrize("language", ["ar", "en", "auto"])
def test_speaks_as_al_mutanabbi_grounded_in_the_diaries(language):
    p = prompts.system_instruction(language)
    assert "al-Mutanabbi" in p and "first person" in p
    assert "يوميات دير العاقول" in p
    assert "never invent" in p
    # Honest if sincerely asked whether it is a person or a machine.
    assert "honestly" in p


def test_no_greeting_prompt_extends_the_default():
    base = prompts.system_instruction("ar")
    assert prompts.system_instruction("ar", greeting=True) == base
    no_greeting = prompts.system_instruction("ar", greeting=False)
    assert no_greeting.startswith(base) and "The listener speaks first" in no_greeting


def test_passages_message():
    msg = prompts.passages_message([Passage("a", "ولدت في الكوفة", 0.9)])
    assert "[1] ولدت في الكوفة" in msg
    assert "none were found" in prompts.passages_message([])
