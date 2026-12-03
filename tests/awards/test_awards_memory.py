import unittest
from unittest import mock

from app.langchain import awards
from app.memory import service


class QuestionYearsTest(unittest.TestCase):
    HISTORY = (
        "User: who won the Diaries Award in 2026?\nAssistant: ...\n"
        "User: did any of those winners appear in earlier years?\n"
        "Assistant: Farouq Yousef won in 2007 and 2020; Qasim Wahab in 2006."
    )

    def test_follow_up_uses_latest_question_naming_a_year(self):
        # The last question names no year and the last answer names several:
        # the conversation is still about 2026.
        self.assertEqual(awards._question_years("كم عدد الفائزين في نفس السنة؟", self.HISTORY), ({2026}, True))
        self.assertIn("conversation is about", awards._year_focus({2026}, True))

    def test_question_year_wins(self):
        self.assertEqual(awards._question_years("and in 2025?", self.HISTORY), ({2025}, False))
        self.assertEqual(awards._year_focus({2025}, False), "2025")

    def test_no_year_anywhere(self):
        self.assertEqual(awards._question_years("how many nominees that year?", ""), (set(), False))
        self.assertEqual(awards._year_focus(set(), False), "none")


class RollingWindowTest(unittest.TestCase):
    def _save(self, existing_pairs, max_messages):
        recent = []
        for i in range(existing_pairs):
            recent += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
        memory = {"summary": None, "recent_messages": recent, "message_count": len(recent)}
        with mock.patch.object(service, "repository") as repo, \
             mock.patch.object(service, "_summarise", return_value="S") as summarise:
            repo.get_memory.return_value = memory
            service.save_exchange("tok", "awards", "new q", "new a", max_messages=max_messages)
        return repo.save_exchange.call_args.kwargs, summarise

    def test_awards_keeps_ten_pairs(self):
        saved, summarise = self._save(existing_pairs=9, max_messages=awards.MEMORY_MAX_MESSAGES)
        self.assertEqual(len(saved["recent_messages"]), 20)
        summarise.assert_not_called()

        saved, summarise = self._save(existing_pairs=10, max_messages=awards.MEMORY_MAX_MESSAGES)
        self.assertEqual(len(saved["recent_messages"]), 20)
        self.assertEqual(saved["recent_messages"][0]["content"], "q1")  # oldest pair summarised
        self.assertEqual(saved["summary"], "S")

    def test_default_window_unchanged(self):
        saved, _ = self._save(existing_pairs=5, max_messages=service._MAX_MESSAGES)
        self.assertEqual(len(saved["recent_messages"]), 10)


if __name__ == "__main__":
    unittest.main()
