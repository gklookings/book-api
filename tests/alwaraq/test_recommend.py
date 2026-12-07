import unittest
from unittest import mock

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import book_facts, recommend, retrieval
from app.langchain.alwaraq_lib import catalogue_router as cr
from tests.alwaraq.test_catalogue_router import CATALOGUE, _RouterBase


class AudienceTest(unittest.TestCase):
    def test_young_readers(self):
        for q in ("suggest a book for 10 year old girl", "a book for my daughter", "suggest a book for kids",
                  "good book for a 15 year old", "اقترح كتابا لطفل", "كتاب مناسب لابنتي", "كتاب لطفل عمره 8 سنوات",
                  "my niece loves animals", "كتاب تستمتع به ابنة أخي", "كتاب لحفيدتي"):
            self.assertTrue(recommend.is_young(q), q)

    def test_adults(self):
        for q in ("best english book for 20 year old girl", "suggest a thriller book", "اقترح كتابا جيدا"):
            self.assertFalse(recommend.is_young(q), q)

    def test_another(self):
        self.assertTrue(recommend.wants_another("Suggest another book"))
        self.assertTrue(recommend.wants_another("اقترح كتاباً آخر"))
        self.assertFalse(recommend.wants_another("suggest a good book"))


class ParseTest(_RouterBase):
    def test_what_the_request_asks_for(self):
        p = recommend.parse("Recommend a good book in English about travel")
        self.assertEqual((p["language"], p["subjects"], p["topic"]), ("English", ["Travels"], ""))
        p = recommend.parse("suggest a thriller book")
        self.assertEqual(p["topic"], "thriller")
        p = recommend.parse("suggest a book like Oliver Twist")
        self.assertEqual((p["like_books"], p["topic"]), (["90068"], ""))
        p = recommend.parse("suggest a book by al-Jahiz")
        self.assertEqual(sorted(p["author_books"]), ["16", "65"])
        p = recommend.parse("اقترح علي كتابا عن الشعر")
        self.assertIn("Poetic Anthology", p["subjects"])


class ShortlistQueryTest(_RouterBase):
    """The SQL the shortlist runs: filters, and similarity or popularity."""

    def run_shortlist(self, question, language="en", exclude=None, rows=None):
        calls = []
        cr._index()  # the catalogue is loaded through the same db module: load it first

        def fake_fetch(sql, params=None, settings=None):
            calls.append((sql, params))
            return [dict(r) for r in (rows or [])]

        with mock.patch.object(recommend.db, "fetch_all", side_effect=fake_fetch), \
             mock.patch.object(recommend.retrieval, "embed", return_value=[[0.0] * 768]) as embed:
            cards, parsed = recommend.shortlist(question, language, exclude)
        return calls, cards, parsed, embed

    def test_young_reader_gets_only_child_safe_subjects(self):
        calls, _, _, embed = self.run_shortlist("suggest a book for 10 year old girl")
        sql, params = calls[0]
        self.assertIn("subject = ANY(%s)", sql)
        self.assertIn(sorted(recommend._FOR_YOUNG), params)
        self.assertIn("children", embed.call_args[0][0][0])  # the match is steered to children's books

    def test_language_and_exclusions(self):
        calls, _, _, _ = self.run_shortlist("suggest a thriller book in French", exclude=["91662"])
        sql, params = calls[0]
        self.assertIn("language_name = %s", sql)
        self.assertIn("French", params)
        self.assertIn(["91662"], params)

    def test_a_book_like_another_uses_that_books_card_and_skips_it(self):
        calls, _, _, embed = self.run_shortlist("suggest a book like Oliver Twist")
        sql, params = calls[0]
        self.assertIn("WHERE legacy_bookid = %s", sql)
        embed.assert_not_called()
        self.assertIn(["90068"], params)

    def test_no_topic_ranks_by_readers_in_both_languages(self):
        rows = [{"book_id": "a", "title": "A", "author": "X", "author_ar": None, "subject": "Stories",
                 "subject_ar": None, "language_name": "English", "total_pages": 10, "intro": "", "visits": 5}]
        calls, cards, _, embed = self.run_shortlist("suggest a good book", rows=rows)
        embed.assert_not_called()
        self.assertEqual(len(calls), 2)  # the reader's language, then the others
        self.assertIn("ORDER BY visits DESC", calls[0][0])
        self.assertIn("English", calls[0][1])

    def test_reference_works_are_left_out_unless_asked_for(self):
        calls, _, _, _ = self.run_shortlist("suggest a good book")
        banned = next(p for p in calls[0][1] if isinstance(p, list) and "Bibliography" in p)
        self.assertIn("Language dictionaries", banned)
        calls, _, _, _ = self.run_shortlist("recommend a good dictionary")
        banned = next(p for p in calls[0][1] if isinstance(p, list) and "Bibliography" in p)
        self.assertNotIn("Language dictionaries", banned)


CARDS = [
    {"book_id": "90068", "title": "Oliver Twist", "author": "Charles Dickens", "author_ar": "تشارلز ديكنز",
     "subject": "Literature Origins", "subject_ar": "أصول الأدب", "language_name": "English", "total_pages": 368,
     "intro": "Young Oliver asks for more.", "visits": 10},
    {"book_id": "90051", "title": "David Copperfield", "author": "Charles Dickens", "author_ar": "تشارلز ديكنز",
     "subject": "Literature Origins", "subject_ar": "أصول الأدب", "language_name": "English", "total_pages": 900,
     "intro": "David grows up.", "visits": 20},
]


class _Chunk:
    def __init__(self, text):
        self.content = text
        self.usage_metadata = {"input_tokens": 100, "output_tokens": 10}


class PipelineTest(_RouterBase):
    def setUp(self):
        super().setUp()
        for name, value in (("_after_reply", mock.Mock()), ("_new_query_id", mock.Mock(return_value="q1"))):
            p = mock.patch.object(alwaraq, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(recommend, "shortlist", side_effect=lambda q, lang, ex, **kw: ([dict(c) for c in CARDS], {
            "language": None, "subjects": [], "like_books": [], "author_books": [], "author": None,
            "young": False, "topic": "x"}))
        self.shortlist = p.start()
        self.addCleanup(p.stop)

    def ask(self, question, stream=None, **kwargs):
        events = []
        llm = mock.Mock()
        llm.stream.side_effect = stream or (lambda prompt: iter(
            [_Chunk("The library has no thrillers. Try “David Copperfield” by Charles Dickens "), _Chunk("[P2].")]))
        with mock.patch.object(alwaraq, "_get_stream_llm", return_value=llm), \
             mock.patch.object(alwaraq, "_invoke_json") as json_llm, \
             mock.patch.object(retrieval, "retrieve") as search:
            data, status = alwaraq.answer_question(question, fast=True, on_event=lambda e, d: events.append((e, d)),
                                                   **kwargs)
        json_llm.assert_not_called()  # no understand / rerank / compose
        search.assert_not_called()  # no search of book text
        return data, events, llm

    def test_streams_the_pick_and_cites_only_what_it_recommends(self):
        data, events, llm = self.ask("suggest a thriller book")
        self.assertEqual(data["answer_mode"], "catalogue")
        self.assertEqual(list(data["sources"]), ["P2"])  # the label from the shortlist, matching the text
        self.assertEqual(data["sources"]["P2"]["document_id"], "90051")
        self.assertIn("[P2]", data["answer"]["summary"])
        self.assertEqual([e for e, _ in events], ["meta", "delta", "delta"])
        self.assertEqual(len(events[0][1]["books_searched"]), 2)
        self.assertEqual(data["follow_ups"][0], "What is “David Copperfield” about?")
        prompt = llm.stream.call_args[0][0]
        self.assertIn("[P1] “Oliver Twist” by Charles Dickens", prompt)
        self.assertNotIn("child or teenager", prompt)  # only for young readers
        logged = alwaraq._after_reply.call_args[0][1]
        self.assertEqual((logged["answer"]["route"], logged["tokens_in"]), ("recommend", 200))

    def test_a_label_not_in_the_list_is_dropped(self):
        data, _, _ = self.ask("suggest a thriller book", stream=lambda p: iter([_Chunk("Try “X” [P9] or [P1].")]))
        self.assertEqual(list(data["sources"]), ["P1"])
        self.assertNotIn("[P9]", data["answer"]["summary"])

    def test_writer_failure_lists_the_shortlist(self):
        def broken(prompt):
            yield _Chunk("Half a sent")
            raise RuntimeError("timeout")

        data, events, _ = self.ask("suggest a thriller book", stream=broken)
        self.assertIn(("reset", {"reason": "retry"}), events)
        self.assertEqual(list(data["sources"]), ["P1", "P2"])
        self.assertTrue(data["answer"]["summary"].startswith("Some books from the library"))

    def test_open_book_is_not_recommended(self):
        self.ask("suggest a good book", document_id="90068")
        self.assertEqual(self.shortlist.call_args[0][2], ["90068"])

    def test_another_skips_the_books_just_recommended(self):
        with mock.patch.object(alwaraq, "recent_session_books", return_value=["90051"]), \
             mock.patch.object(alwaraq.memory_service, "load_context", return_value=""):
            self.ask("Suggest another book", session_token="tok")
        self.assertIn("90051", self.shortlist.call_args[0][2])

    def test_no_cards_yet_runs_the_deep_pipeline(self):
        self.shortlist.side_effect = lambda q, lang, ex, **kw: ([], {})
        with mock.patch.object(alwaraq, "_understand", side_effect=RuntimeError("deep pipeline ran")):
            data, status = alwaraq.answer_question("suggest a thriller book", fast=True)
        self.assertNotEqual(data.get("answer_mode"), "catalogue")

    def test_setting_off_runs_the_deep_pipeline(self):
        with mock.patch.object(alwaraq, "V2_RECOMMEND", False), \
             mock.patch.object(alwaraq, "_understand", side_effect=RuntimeError("deep pipeline ran")):
            data, status = alwaraq.answer_question("suggest a thriller book", fast=True)
        self.assertNotEqual(data.get("answer_mode"), "catalogue")


class CardTextTest(unittest.TestCase):
    def test_card_holds_what_the_book_is(self):
        text = recommend.card_text({"title": "الحيوان", "author": "Amr ibn Bahr al-Jahiz",
                                    "author_ar": "عمرو بن بحر الجاحظ", "subject": "Animal", "subject_ar": "الحيوان",
                                    "language_name": "Arabic", "intro": "عن الأفعى"})
        for part in ("الحيوان", "al-Jahiz", "الجاحظ", "Animal", "Arabic", "عن الأفعى"):
            self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main()
