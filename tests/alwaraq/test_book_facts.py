import unittest
from unittest import mock

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import book_facts, retrieval

FACTS = {
    "90648": {"legacy_bookid": "90648", "title": "Wonderful Adventures of Mrs. Seacole in Many Lands",
              "author": "Mary Seacole", "publisher": "Alwaraq", "publishing_date": "1857-07-23",
              "total_pages": 161, "translator": None, "researcher": None, "edition": None, "isbn": None,
              "language_name": "English"},
    "89": {"legacy_bookid": "89", "title": "لسان العرب", "author": "Ibn Manzur", "publisher": "Alwaraq",
           "publishing_date": "2000-01-01", "total_pages": 6411, "translator": None, "researcher": None,
           "edition": None, "isbn": None, "language_name": "Arabic"},
}
CATALOGUE = [
    {"legacy_bookid": "90648", "title_en": "Wonderful Adventures of Mrs. Seacole in Many Lands", "author_en": "Mary Seacole"},
    {"legacy_bookid": "89", "title_ar": "لسان العرب", "author_en": "Ibn Manzur"},
]


class _FactsBase(unittest.TestCase):
    def setUp(self):
        book_facts.invalidate()
        patches = [
            mock.patch.object(book_facts.db, "fetch_all", return_value=list(FACTS.values())),
            mock.patch.object(retrieval, "get_catalogue", return_value=CATALOGUE),
            mock.patch.object(retrieval, "get_book_info",
                              side_effect=lambda b: next((c for c in CATALOGUE if c["legacy_bookid"] == b), None)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(book_facts.invalidate)


class AskedFactsTest(unittest.TestCase):
    def test_fact_questions(self):
        cases = {
            "Who is the author of this book?": ["author"],
            "من هو مؤلف هذا الكتاب؟": ["author"],
            "كم عدد صفحات الكتاب؟": ["pages"],
            "When was this book published?": ["published"],
            "من ترجم هذا الكتاب؟": ["translator"],
            "Who published it and how many pages?": ["publisher", "pages"],
        }
        for q, keys in cases.items():
            self.assertEqual(book_facts.asked_facts(q), keys, q)

    def test_questions_about_the_text_are_not_fact_questions(self):
        for q in ("What does the author of this book say about Jamaica?", "ماذا قال مؤلف الكتاب عن بغداد؟",
                  "who wrote about cholera?", "summary of this book", "What are some key events in her life?"):
            self.assertEqual(book_facts.asked_facts(q), [], q)


class TryAnswerTest(_FactsBase):
    def test_chosen_book(self):
        out = book_facts.try_answer("Who is the author of this book?", "en", "90648", None)
        self.assertEqual(out["books"], ["90648"])
        self.assertIn("Mary Seacole", out["summary"])

    def test_book_named_in_a_library_question(self):
        out = book_facts.try_answer("من مؤلف لسان العرب؟", "ar", None, None)
        self.assertEqual(out["books"], ["89"])
        self.assertIn("Ibn Manzur", out["summary"])

    def test_placeholder_date_is_not_an_answer(self):
        # 2000-01-01 is the digital edition placeholder, not when the book appeared
        self.assertIsNone(book_facts.try_answer("When was لسان العرب published?", "en", None, None))
        self.assertIn("1857", book_facts.try_answer("When was this book published?", "en", "90648", None)["summary"])

    def test_a_year_only_date_is_a_date(self):
        # "Hawkins’s Voyages" is 1878-01-01 in the book list; it went to the 15 s search
        book_facts._load()
        with mock.patch.dict(book_facts._cache["facts"]["90648"], {"publishing_date": "1878-01-01"}):
            out = book_facts.try_answer("who is the author of this book and publishing date too", "en", "90648", None)
        self.assertIn("Mary Seacole", out["summary"])
        self.assertIn("1878", out["summary"])
        self.assertIsNone(book_facts._year("0001-01-01"))
        self.assertIsNone(book_facts._year("2000-01-01"))

    def test_missing_fact_falls_back_to_search(self):
        self.assertIsNone(book_facts.try_answer("Who translated this book?", "en", "90648", None))

    def test_no_book_no_answer(self):
        self.assertIsNone(book_facts.try_answer("Who is the author?", "en", None, None))

    def test_open_book_is_used_when_nothing_is_named(self):
        self.assertEqual(book_facts.try_answer("How many pages?", "en", None, "89")["books"], ["89"])


class PipelineShortcutTest(_FactsBase):
    def setUp(self):
        super().setUp()
        for name, value in (("_after_reply", mock.Mock()), ("_new_query_id", mock.Mock(return_value="q1"))):
            p = mock.patch.object(alwaraq, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_v2_answers_without_any_ai_call(self):
        events = []
        with mock.patch.object(alwaraq, "_invoke_json") as llm, mock.patch.object(retrieval, "retrieve") as search:
            data, status = alwaraq.answer_question("Who is the author of this book?", document_id="90648", fast=True,
                                                   on_event=lambda e, d: events.append(e))
        llm.assert_not_called()
        search.assert_not_called()
        self.assertEqual(status, 200)
        self.assertEqual(data["answer_mode"], "catalogue")
        self.assertIn("Mary Seacole", data["answer"]["summary"])
        self.assertEqual(data["sources"]["P1"]["citation_level"], "catalogue")
        self.assertEqual(events, ["meta", "delta"])

    def test_v1_is_unchanged(self):
        with mock.patch.object(alwaraq, "_invoke_json", side_effect=RuntimeError("pipeline ran")):
            data, status = alwaraq.answer_question("Who is the author of this book?", document_id="90648")
        self.assertNotEqual(data.get("answer_mode"), "catalogue")
