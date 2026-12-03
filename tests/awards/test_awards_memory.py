import unittest
from unittest import mock

from app.langchain import awards
from app.memory import service


class QuestionYearsTest(unittest.TestCase):
    def test_follow_up_keeps_previous_years(self):
        history = "User: who won in 2026?\nAssistant: In 2025 and 2026 ...\nUser: list the winners of 2024\nAssistant: ..."
        self.assertEqual(awards._question_years("how many nominees that year?", history), {2024})
        self.assertEqual(awards._question_years("and in 2025?", history), {2025})
        self.assertEqual(awards._question_years("how many nominees that year?", ""), set())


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
        return repo.upsert_memory.call_args.kwargs, summarise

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
