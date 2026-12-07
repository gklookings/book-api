"""Layer 2: the book list answers the understand step's standalone question."""

import unittest
from unittest import mock

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import recommend
from tests.alwaraq.test_catalogue_router import _RouterBase
from tests.alwaraq.test_recommend import CARDS, _Chunk


class Layer2Test(_RouterBase):
    def setUp(self):
        super().setUp()
        for name, value in (("_after_reply", mock.Mock()), ("_new_query_id", mock.Mock(return_value="q1")),
                            ("recent_session_books", mock.Mock(return_value=["90068"]))):
            p = mock.patch.object(alwaraq, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(alwaraq.memory_service, "load_context",
                              return_value="User: suggest a thriller book\nAssistant: Try “Oliver Twist” [P1].")
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(recommend, "shortlist", side_effect=lambda q, lang, ex, **kw: (
            [dict(c) for c in CARDS], {"language": None, "subjects": [], "like_books": [], "author_books": [],
                                       "author": None, "young": False, "topic": "x"}))
        self.shortlist = p.start()
        self.addCleanup(p.stop)

    def ask(self, question, standalone, intent="other", content_language=None, **kwargs):
        def understand(query, history, library_scope, usage, open_book_title):
            usage["tokens_in"] += 500
            return {**alwaraq._default_understanding(query), "standalone_question": standalone, "intent": intent,
                    "content_language": content_language}

        llm = mock.Mock()
        llm.stream.side_effect = lambda prompt: iter([_Chunk("Try “David Copperfield” [P2].")])
        events = []
        with mock.patch.object(alwaraq, "_understand", side_effect=understand) as und, \
             mock.patch.object(alwaraq, "_get_stream_llm", return_value=llm), \
             mock.patch.object(alwaraq.search_index, "maybe_sync_in_background",
                               side_effect=RuntimeError("deep pipeline ran")) as route:
            # the first step of the deep pipeline after layer 2
            data, status = alwaraq.answer_question(question, fast=True, session_token="tok",
                                                   on_event=lambda e, d: events.append(e), **kwargs)
        return data, events, und, route

    def test_follow_up_resolved_by_the_rewrite_is_answered_from_the_book_list(self):
        data, events, und, route = self.ask("Which books did he write?", "Which books did Charles Dickens write?")
        und.assert_called_once()
        route.assert_not_called()  # no search
        self.assertEqual(data["answer_mode"], "catalogue")
        self.assertEqual(data["question"], "Which books did he write?")
        self.assertEqual(data["standalone_question"], "Which books did Charles Dickens write?")
        self.assertEqual({s["document_id"] for s in data["sources"].values()}, {"90051", "90068"})
        self.assertIn("understand", data["timings_ms"])
        logged = alwaraq._after_reply.call_args[0][1]
        self.assertEqual((logged["answer"]["route"], logged["answer"]["layer"]), ("author_books", 2))
        self.assertEqual(logged["question"], "Which books did he write?")
        self.assertEqual(logged["tokens_in"], 500)  # the understand call is counted

    def test_unusual_phrasing_the_rewrite_reads_as_a_reading_request(self):
        data, events, _, route = self.ask("my niece loves animals, anything she would enjoy?",
                                          "Recommend a book about animals for a young girl", intent="reading_plan")
        route.assert_not_called()
        self.assertEqual(data["answer_mode"], "catalogue")
        self.assertEqual(self.shortlist.call_args[0][0], "Recommend a book about animals for a young girl")
        self.assertEqual(list(data["sources"]), ["P2"])

    def test_a_young_reader_in_the_readers_own_words_counts(self):
        self.ask("my niece loves animals, anything she would enjoy?",
                 "هل هناك كتب عن الحيوانات يمكن أن تستمتع بها؟", intent="reading_plan")
        self.assertEqual(self.shortlist.call_args[1]["asked"], "my niece loves animals, anything she would enjoy?")

    def test_reading_plan_without_recommendation_words_still_recommends(self):
        data, _, _, route = self.ask("anything for a long flight?", "anything for a long flight?", intent="reading_plan")
        route.assert_not_called()
        self.assertEqual(data["answer_mode"], "catalogue")

    def test_a_reading_order_is_not_a_recommendation(self):
        data, _, _, route = self.ask("In what order should I read Ibn Khaldun?",
                                     "In what order should I read Ibn Khaldun's works?", intent="reading_plan")
        self.shortlist.assert_not_called()
        route.assert_called()  # the deep pipeline

    def test_another_keeps_the_last_request_and_skips_its_books(self):
        data, _, und, route = self.ask("Suggest another book", "Suggest another thriller book")
        und.assert_called_once()  # layer 1 left it to the rewrite
        route.assert_not_called()
        self.assertEqual(self.shortlist.call_args[0][0], "Suggest another thriller book")
        self.assertIn("90068", self.shortlist.call_args[0][2])

    def test_book_language_from_the_rewrite_reaches_the_shortlist(self):
        self.ask("in english please", "Suggest a thriller book in English", content_language="en")
        self.assertEqual(self.shortlist.call_args[1]["content_language"], "en")

    def test_a_line_question_stays_deep_after_the_rewrite(self):
        data, _, _, route = self.ask("which book is it from?",
                                     "Which book contains the line 'please sir I want some more'?")
        route.assert_called()
        self.shortlist.assert_not_called()

    def test_a_question_about_the_text_stays_deep(self):
        data, _, _, route = self.ask("what did he say about London?", "What did Charles Dickens say about London?")
        route.assert_called()

    def test_unchanged_question_is_not_tried_twice(self):
        with mock.patch.object(alwaraq, "_answer_from_catalogue", wraps=alwaraq._answer_from_catalogue) as cat:
            self.ask("What did Dickens say about London?", "What did Dickens say about London?")
        self.assertEqual(cat.call_count, 1)  # layer 1 only

    def test_setting_off(self):
        with mock.patch.object(alwaraq, "V2_CATALOGUE_AFTER_UNDERSTAND", False):
            data, _, _, route = self.ask("Which books did he write?", "Which books did Charles Dickens write?")
        route.assert_called()

    def test_v1_unchanged(self):
        def understand(query, history, library_scope, usage, open_book_title):
            return {**alwaraq._default_understanding(query), "standalone_question": "Which books did Charles Dickens write?"}

        with mock.patch.object(alwaraq, "_understand", side_effect=understand), \
             mock.patch.object(alwaraq.search_index, "maybe_sync_in_background",
                               side_effect=RuntimeError("deep pipeline ran")) as route:
            alwaraq.answer_question("Which books did he write?", session_token="tok")
        route.assert_called()


if __name__ == "__main__":
    unittest.main()
