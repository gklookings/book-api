"""Stored book summaries: which questions qualify, the store, and the pipeline around it."""

import json
import os
import unittest
from unittest import mock

from psycopg2 import errors as pg_errors

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import catalogue_router as cr
from app.langchain.alwaraq_lib import retrieval, summary_cache
from app.langchain.alwaraq_lib import book_facts
from tests.alwaraq.test_catalogue_router import CATALOGUE, FACTS, _book, _RouterBase
from tests.alwaraq.test_pipeline import _PipelineBase, fake_llm
from tests.alwaraq.test_streaming import CITATIONS, DELIM, PROSE, _chunks, _fake_stream_llm


class DetectTest(_RouterBase):
    def book(self, question, document_id=None, context_book_id=None, in_conversation=False):
        return summary_cache.book_for(question, document_id, context_book_id, in_conversation=in_conversation)

    def test_plain_summary_questions_about_the_chosen_book(self):
        for q in ["summary", "summary of this book", "summary of this book?", "give me summary",
                  "What's the summary of this book?", "What's a summary of this book?", "what's this book about?",
                  "tell me about this book", "ملخص", "ملخص الكتاب", "ما موضوع هذا الكتاب؟", "الموضوع الأساسي بالكتاب",
                  "عن ماذا يتحدث هذا الكتاب", "نبذة عن الكتاب", "لخّص لي الكتاب"]:
            self.assertEqual(self.book(q, document_id="67"), "67", q)

    def test_anything_more_than_the_plain_question_is_left_to_the_pipeline(self):
        for q in ["summary of this book in two line", "make a small summary in 4 lines", "short summary",
                  "make it in single word", "What are the main themes discussed in the book?",
                  "ملخص الفصل الأول", "ملخص أول عشرة صفح", "اكتب نبذة تشويقية من سطرين عن هذا الكتاب",
                  "What does the author of this book say about Jamaica?", "Who is the author and what is this book about?",
                  "what about this book?", "summary of Valencia", "what is it about?",
                  "Which book contains the line 'summary of this book'?"]:
            self.assertIsNone(self.book(q, document_id="67"), q)

    def test_a_named_title(self):
        self.assertEqual(self.book("What is “Oliver Twist” about?"), "90068")
        self.assertEqual(self.book("summary of Oliver Twist"), "90068")
        self.assertEqual(self.book("What is “Oliver Twist” about?", in_conversation=True), "90068")
        # a title other than the chosen book: the reader means something else
        self.assertIsNone(self.book("summary of Oliver Twist", document_id="67"))

    def test_the_open_book_only_when_the_question_says_this_book(self):
        self.assertEqual(self.book("summary of this book", context_book_id="67"), "67")
        self.assertIsNone(self.book("summary", context_book_id="67"))
        self.assertIsNone(self.book("summary of this book"))  # no book at all

    def test_in_a_conversation_a_bare_summarize_may_mean_the_last_answer(self):
        self.assertIsNone(self.book("summary", document_id="67", in_conversation=True))
        self.assertIsNone(self.book("لخص", document_id="67", in_conversation=True))
        self.assertEqual(self.book("summary of this book", document_id="67", in_conversation=True), "67")

    def test_generic_words_are_not_read_as_a_title(self):
        cr.invalidate()
        book_facts.invalidate()
        kitab = _book("33", "الكتاب", "سيبويه", 40, "Grammar", "النحو", "Arabic")
        with mock.patch.object(book_facts.db, "fetch_all", return_value=FACTS + [kitab[1]]), \
             mock.patch.object(retrieval, "get_catalogue", return_value=CATALOGUE + [kitab[0]]):
            self.assertIn("الكتاب", " ".join(cr._index()["title_set"]))
            self.assertIsNone(self.book("ملخص الكتاب"))
            self.assertEqual(self.book("ملخص الكتاب", document_id="67"), "67")

    def test_no_question_labelled_deep_in_the_log_is_taken_for_a_summary(self):
        path = os.path.join(os.path.dirname(__file__), "fixtures", "router_questions.json")
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        taken = 0
        for r in rows:
            book = self.book(r["question"], document_id=r["document_id"])
            if r["label"] != "book_summary":
                self.assertIsNone(book, r["question"])
            taken += bool(book)
        self.assertGreaterEqual(taken, 12)


class StoreTest(unittest.TestCase):
    def test_a_missing_table_is_an_empty_store(self):
        with mock.patch.object(summary_cache.db, "fetch_one", side_effect=pg_errors.UndefinedTable()):
            self.assertIsNone(summary_cache.get("67", "en", 30))
        with mock.patch.object(summary_cache.db, "execute", side_effect=pg_errors.UndefinedTable()):
            summary_cache.put("67", "en", "summary", {"answer": {}}, "q1")
            self.assertEqual(summary_cache.drop_books(["67"]), 0)
            self.assertEqual(summary_cache.drop_for_feedback("q1"), 0)

    def test_get_reads_one_unexpired_row(self):
        row = {"reply": {"answer": {"summary": "s"}}, "source_query_id": "q0"}
        with mock.patch.object(summary_cache.db, "fetch_one", return_value=row) as fetch:
            got = summary_cache.get("67", "en", 30)
        self.assertEqual(got, {"answer": {"summary": "s"}, "source_query_id": "q0"})
        self.assertEqual(fetch.call_args[0][1], ("67", "summary", "en", 30))

    def test_drop_books(self):
        with mock.patch.object(summary_cache.db, "execute", return_value=2) as ex:
            self.assertEqual(summary_cache.drop_books(["67", "89"]), 2)
            self.assertEqual(ex.call_args[0][1], (["67", "89"],))
            self.assertEqual(summary_cache.drop_books([]), 2 * 0)
            summary_cache.drop_books(None)
            self.assertEqual(ex.call_args[0][0], "DELETE FROM alwaraq_answer_cache")


STORED = {
    "answer": {"summary": "رحلة ابن بطوطة في البلاد [P1].", "sections": [], "disagreements": [], "confidence": "confirmed"},
    "sources": {"P1": {"document_id": "ib", "book": "تحفة النظار", "page": 12}},
    "follow_ups": ["ماذا قال عن الهند؟"],
    "answer_mode": "evidence",
    "books_searched": [{"bookId": "ib", "bookName": "تحفة النظار"}],
    "source_query_id": "q-first",
}


class PipelineTest(_PipelineBase):
    def setUp(self):
        super().setUp()
        for name in ("V2_BOOK_FACTS", "V2_CATALOGUE_ROUTER"):
            mock.patch.object(alwaraq, name, False).start()
        self.book_for = mock.patch.object(summary_cache, "book_for", return_value="ib").start()
        self.get = mock.patch.object(summary_cache, "get", return_value=None).start()
        self.put = mock.patch.object(summary_cache, "put").start()
        self.hit = mock.patch.object(summary_cache, "count_hit").start()
        mock.patch.object(alwaraq, "recent_session_books", return_value=[]).start()
        mock.patch.object(retrieval, "route_books", return_value=["ib", "ms"]).start()

    def ask(self, question="ملخص الكتاب", fast=True, history="", understanding=None, composed=None, **kwargs):
        self.memory.load_context.return_value = history
        invoke, calls = fake_llm(understanding=understanding, composed=composed)
        events = []
        reply = PROSE + "\n" + DELIM + "\n" + json.dumps(composed or CITATIONS, ensure_ascii=False)
        with mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm", return_value=_fake_stream_llm(_chunks(reply))):
            data, status = alwaraq.answer_question(
                question, response_version=2 if fast else 1, fast=fast,
                on_event=(lambda e, d: events.append((e, d))) if fast else None, **kwargs)
        return data, events, calls

    def test_a_stored_summary_is_given_without_the_pipeline(self):
        self.get.return_value = dict(STORED)
        data, events, calls = self.ask(document_id="ib", session_token="tok")
        self.assertEqual(calls, [])  # no model call at all
        self.assertEqual([e for e, _ in events], ["meta", "delta"])
        self.assertEqual(events[1][1]["text"], STORED["answer"]["summary"])
        self.assertEqual(data["answer"], STORED["answer"])
        self.assertEqual(data["sources"], STORED["sources"])
        self.assertEqual((data["document_id"], data["scope"], data["query_id"]), ("ib", "book", "qid-1"))
        self.assertIn("summary_cache", data["timings_ms"])
        self.get.assert_called_once_with("ib", "ar", alwaraq.V2_SUMMARY_CACHE_DAYS)
        logged = alwaraq._log_query.call_args.args[0]
        self.assertEqual(logged["answer"]["route"], "summary_cache")
        self.assertEqual(logged["answer"]["cached_from"], "q-first")
        self.hit.assert_called_once_with("ib", "ar")
        self.memory.save_exchange.assert_called_once()
        self.put.assert_not_called()

    def test_the_first_ask_runs_the_pipeline_and_stores_the_answer(self):
        data, _, calls = self.ask(document_id="ib")
        self.assertTrue(calls)
        self.assertEqual(data["status"], "ok")
        self.put.assert_called_once()
        book, language, question, reply, query_id = self.put.call_args[0]
        self.assertEqual((book, language, question, query_id), ("ib", "ar", "ملخص الكتاب", "qid-1"))
        self.assertEqual(reply["answer"], data["answer"])
        self.assertEqual(reply["sources"], data["sources"])
        self.assertEqual(reply["books_searched"], data["books_searched"])

    def test_no_evidence_is_not_stored(self):
        self.ask(document_id="ib", composed={"no_evidence": True, "summary": "", "sections": [],
                                              "disagreements": [], "follow_ups": []})
        self.put.assert_not_called()

    def test_an_answer_from_other_books_is_not_stored(self):
        self.book_for.return_value = "ib"  # named, but the pipeline searched the library
        data, _, _ = self.ask()
        self.assertEqual((data["status"], data["scope"]), ("ok", "library"))
        self.put.assert_not_called()

    def test_other_questions_never_touch_the_store(self):
        self.book_for.return_value = None
        self.ask("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        self.get.assert_not_called()
        self.put.assert_not_called()

    def test_a_conversation_is_passed_on(self):
        self.ask(document_id="ib", session_token="tok", history="User: hi\nAssistant: hello")
        self.assertTrue(self.book_for.call_args_list[0][1]["in_conversation"])

    def test_after_the_rewrite_names_the_book(self):
        self.get.return_value = dict(STORED)
        self.book_for.side_effect = lambda q, doc, ctx, in_conversation=False: "ib" if q == "ملخص كتاب تحفة النظار" else None
        understanding = {"standalone_question": "ملخص كتاب تحفة النظار", "language": "ar", "sub_queries": [],
                         "keywords": [], "entities": [], "candidate_books": []}
        data, _, calls = self.ask("ما موضوعه؟", session_token="tok", history="User: ...", understanding=understanding)
        self.assertEqual(len(calls), 1)  # the rewrite only
        self.assertEqual((data["question"], data["standalone_question"]), ("ما موضوعه؟", "ملخص كتاب تحفة النظار"))
        self.assertEqual(alwaraq._log_query.call_args.args[0]["answer"]["layer"], 2)
        self.assertIn("understand", data["timings_ms"])

    def test_setting_off(self):
        with mock.patch.object(alwaraq, "V2_SUMMARY_CACHE", False):
            self.ask(document_id="ib")
        self.book_for.assert_not_called()
        self.put.assert_not_called()

    def test_v1_unchanged(self):
        self.get.return_value = dict(STORED)
        _, _, calls = self.ask(document_id="ib", fast=False)
        self.assertTrue(calls)
        self.book_for.assert_not_called()
        self.put.assert_not_called()


class FeedbackTest(unittest.TestCase):
    def test_thumbs_down_drops_the_stored_summary(self):
        with mock.patch.object(alwaraq.db, "execute", return_value=1), \
             mock.patch.object(summary_cache, "drop_for_feedback", return_value=1) as drop:
            self.assertTrue(alwaraq.record_feedback("q1", -1))
            drop.assert_called_once_with("q1")
            drop.reset_mock()
            alwaraq.record_feedback("q1", 1)
            drop.assert_not_called()

    def test_unknown_query_drops_nothing(self):
        with mock.patch.object(alwaraq.db, "execute", return_value=0), \
             mock.patch.object(summary_cache, "drop_for_feedback") as drop:
            self.assertFalse(alwaraq.record_feedback("q1", -1))
        drop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
