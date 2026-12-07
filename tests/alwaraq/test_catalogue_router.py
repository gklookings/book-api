import json
import os
import unittest
from unittest import mock

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import book_facts, retrieval
from app.langchain.alwaraq_lib import catalogue_router as cr


def _book(book_id, title, author, author_id, subject, subject_ar, language, author_ar=None, pages=100,
          visits=0, title_field="title_ar"):
    catalogue = {"legacy_bookid": book_id, title_field: title, "author_en": author,
                 "language": "ar" if language == "Arabic" else "en"}
    facts = {"legacy_bookid": book_id, "title": title, "author": author, "author_ar": author_ar or author,
             "author_id": author_id, "subject": subject, "subject_ar": subject_ar, "language_name": language,
             "total_pages": pages, "publishing_date": "2000-01-01", "publisher": "Alwaraq", "translator": None,
             "researcher": None, "edition": None, "isbn": None, "raw": {"visits": visits}}
    return catalogue, facts


# Authors and titles that the logged questions name, so the log test means something.
_BOOKS = [
    _book("16", "الحيوان", "Amr ibn Bahr al-Jahiz", 10, "Animal", "الحيوان", "Arabic", "عمرو بن بحر الجاحظ", visits=50),
    _book("65", "البيان والتبيين", "Amr ibn Bahr al-Jahiz", 10, "Literature Origins", "أصول الأدب", "Arabic",
          "عمرو بن بحر الجاحظ", visits=40),
    _book("67", "رحلة ابن بطوطة", "Ibn Battuta", 11, "Travels", "الرحلات", "Arabic", "ابن بطوطة", visits=90),
    _book("91662", "The Travels of Ibn Battuta : Vol -1", "Ibn Battuta", 11, "Travels", "الرحلات", "English",
          "ابن بطوطة", title_field="title_en"),
    _book("89", "لسان العرب", "Ibn Manzur", 12, "Language dictionaries", "معاجم اللغة", "Arabic", "ابن منظور",
          pages=6411, visits=80),
    _book("276", "القاموس المحيط", "الفيروزآبادي", 13, "Language dictionaries", "معاجم اللغة", "Arabic"),
    _book("284", "تاريخ بغداد", "الخطيب البغدادي", 14, "Especially Tarajam", "تراجم خاصة", "Arabic"),
    _book("3170", "ريحانة الألبّا و زهرة الحياة الدنيا", "الشهاب الخفاجي", 15, "Biography of Poets",
          "تراجم الشعراء", "Arabic", pages=123),
    _book("19", "الرسالة", "الشافعي", 16, "Usul al-Fiqh", "أصول الفقه", "Arabic"),
    _book("90068", "Oliver Twist", "Charles Dickens", 17, "Literature Origins", "أصول الأدب", "English",
          "تشارلز ديكنز", title_field="title_en", visits=30),
    _book("90051", "David Copperfield", "Charles Dickens", 17, "Literature Origins", "أصول الأدب", "English",
          "تشارلز ديكنز", title_field="title_en", visits=60),
    _book("90648", "Wonderful Adventures of Mrs. Seacole in Many Lands", "Mary Seacole", 18, "Travels",
          "الرحلات", "English", title_field="title_en", pages=161),
    _book("500", "Le Tour du Monde", "Édouard Charton", 19, "Travels", "الرحلات", "French", title_field="title_en"),
    _book("9000", "كتاب مجهول", "Unknown Author", 20, "Diverse topics", "مواضيع متنوعة", "Arabic", "المؤلف مجهول"),
    _book("701", "Egypt", "Ahmad Amin", 21, "Historiography", "التاريخ", "English", title_field="title_en"),
    _book("702", "Poems", "Ahmad Shawqi", 22, "Poetic Anthology", "مختارات شعرية", "English", title_field="title_en"),
    _book("511", "الأعلام", "الزركلي", 23, "General Tarajam", "تراجم عامة", "Arabic"),
    _book("102", "وفيات الأعيان", "ابن خلكان", 24, "General Tarajam", "تراجم عامة", "Arabic"),
    _book("3001", "ديوان المتنبي", "المتنبي", 25, "Poetic Anthology", "مختارات شعرية", "Arabic"),
    _book("3002", "القانون في الطب", "ابن سينا", 26, "Medicine", "الطب", "Arabic"),
    _book("4000", "تراث الإنسانية - المجلد الأول", "عباس محمود العقاد", 27, "The Legacy of humanity",
          "تراث الإنسانية", "Arabic"),
]
CATALOGUE = [c for c, _ in _BOOKS]
FACTS = [f for _, f in _BOOKS]


class _RouterBase(unittest.TestCase):
    def setUp(self):
        book_facts.invalidate()
        cr.invalidate()
        patches = [
            mock.patch.object(book_facts.db, "fetch_all", return_value=FACTS),
            mock.patch.object(retrieval, "get_catalogue", return_value=CATALOGUE),
            mock.patch.object(retrieval, "get_book_info",
                              side_effect=lambda b: next((c for c in CATALOGUE if c["legacy_bookid"] == b), None)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(book_facts.invalidate)
        self.addCleanup(cr.invalidate)

    def kind(self, question, document_id=None, language=None):
        d = cr.decide(question, language or ("en" if question.isascii() else "ar"), document_id, None)
        return d["kind"] if d else "deep"


class LoggedQuestionsTest(_RouterBase):
    """The 232 real questions in the query log, labelled by hand."""

    def setUp(self):
        super().setUp()
        path = os.path.join(os.path.dirname(__file__), "fixtures", "router_questions.json")
        self.rows = json.load(open(path, encoding="utf-8"))

    def test_no_question_about_the_text_gets_a_book_list_answer(self):
        for r in self.rows:
            if r["label"] in ("deep", "book_summary"):
                self.assertEqual(self.kind(r["question"], r["document_id"]), "deep", r["question"])

    def test_not_a_question(self):
        for r in self.rows:
            if r["label"] == "not_a_question":
                self.assertEqual(self.kind(r["question"], r["document_id"]), "not_a_question", r["question"])

    def test_most_recommendations_are_recognised(self):
        recs = [r for r in self.rows if r["label"] == "recommend"]
        found = [r for r in recs if self.kind(r["question"], r["document_id"]) == "recommend"]
        self.assertGreaterEqual(len(found) / len(recs), 0.85)


class WhichBookHasThisLineTest(_RouterBase):
    """A line, phrase or quotation is found by searching the text: always the deep pipeline."""

    def test_line_and_phrase_questions_go_deep(self):
        for q in (
            "which book has the line 'the camel is patient and strong'?",
            "Which book contains this phrase: knowledge is light",
            "which book says that knowledge is light",
            "in which book is the story of the two brothers",
            "who said 'patience is the key to relief'?",
            "where is Damascus mentioned?",
            'who wrote "to be or not to be"?',
            "في أي كتاب ورد بيت الخيل والليل والبيداء تعرفني؟",
            "أي كتاب ذكر قصة البخيل؟",
            "أين أجد عبارة روسيا المقدسة",
            "من القائل: على قدر أهل العزم تأتي العزائم",
            "لمن هذا البيت: على قدر أهل العزم تأتي العزائم",
            "في أي صفحة ورد ذكر الكعبة؟",
        ):
            self.assertEqual(self.kind(q), "deep", q)

    def test_even_when_the_line_names_a_book_or_author(self):
        for q in ("which book has the line 'لسان العرب is the best dictionary'?",
                  "في أي كتاب ورد قول الجاحظ عن الحيوان؟",
                  "who wrote this line in Oliver Twist: 'please sir I want some more'"):
            self.assertEqual(self.kind(q), "deep", q)

    def test_even_inside_an_open_book(self):
        # "who wrote" would otherwise be the open book's author
        self.assertEqual(self.kind("who wrote this line: 'please sir I want some more'", document_id="90068"), "deep")

    def test_a_quoted_title_is_not_a_quotation(self):
        self.assertEqual(self.kind("Who wrote 'Oliver Twist'?"), "book_fact")


class AuthorBooksTest(_RouterBase):
    def test_author_books(self):
        for q in ("books by al-Jahiz", "كتاب الجاحظ", "كتب الجاحظ", "ماذا كتب الجاحظ؟", "ما هي الكتب التي كتبها الجاحظ؟",
                  "Which books did Charles Dickens write?", "ما كتب ابن بطوطة الموجودة في المكتبة؟"):
            self.assertEqual(self.kind(q), "author_books", q)

    def test_anything_more_goes_deep(self):
        for q in ("books by al-Jahiz about animals", "ماذا كتب الجاحظ عن البخلاء؟", "من هو الجاحظ؟",
                  "متى توفي المتنبي؟", "Which books did he write?", "الجاحظ"):
            self.assertEqual(self.kind(q), "deep", q)

    def test_a_name_many_authors_share_names_nobody(self):
        self.assertEqual(self.kind("books by Ahmad"), "deep")
        self.assertEqual(self.kind("books by Ahmad Shawqi"), "author_books")

    def test_unknown_author_is_not_a_name(self):
        self.assertEqual(self.kind("author of this book", document_id="9999"), "deep")

    def test_answer_lists_the_books_most_read_first(self):
        out = cr.route("Which books did Charles Dickens write?", "en", None, None)
        self.assertEqual([it["book_id"] for it in out["items"]], ["90051", "90068"])
        self.assertIn("2 books by Charles Dickens", out["summary"])
        self.assertIn("[P1]", out["summary"])


class BookLookupTest(_RouterBase):
    def test_lookups(self):
        for q in ("do you have لسان العرب?", "هل يتوفر لسان العرب؟", "هل يوجد كتاب تاريخ بغداد؟", "Oliver Twist",
                  "كتاب /ريحانة الألبا وزهرة الحياة الدنيا", "is David Copperfield available?"):
            self.assertEqual(self.kind(q), "book_lookup", q)

    def test_not_lookups(self):
        for q in ("مجلة الرسالة",  # a magazine, not the book الرسالة
                  "الرسالة",  # one word alone may be a topic
                  "هل يتوفر معجم الوسيط او لسان العرب ؟",  # a second title we do not have
                  "what is لسان العرب about?",
                  "تاريخ بغداد ماذا قال عن دجلة"):
            self.assertEqual(self.kind(q), "deep", q)

    def test_answer(self):
        out = cr.route("do you have لسان العرب?", "ar", None, None)
        self.assertEqual(out["items"][0]["book_id"], "89")
        self.assertIn("ابن منظور", out["summary"])
        self.assertIn("6411", out["summary"])


class ListingTest(_RouterBase):
    def test_listing(self):
        for q in ("how many books are there in the library?", "كم كتابا في المكتبة؟", "do you have French books?",
                  "هل توجد قواميس و معاجم؟", "what travel books do you have in english?",
                  "اعطيني قائمه الكتب الموجوده في الوراق"):
            self.assertEqual(self.kind(q), "listing", q)

    def test_a_question_about_one_book_is_not_a_listing(self):
        # "What is this book about?" was answered with the library's counts
        for q in ("What is this book about?", "what is this travel book about?", "what is that book",
                  "ما هذا الكتاب", "ما الكتاب هذا", "what book is this"):
            self.assertNotEqual(self.kind(q, document_id="90648"), "listing", q)
            self.assertNotEqual(self.kind(q), "listing", q)

    def test_topics_that_are_not_subjects_go_deep(self):
        for q in ("كم كتابا في المكتبة حول المعرفة الحسية والعقلية؟", "history", "how many books about cats and dogs"):
            self.assertEqual(self.kind(q), "deep", q)

    def test_counts_use_the_book_list_languages(self):
        out = cr.route("how many books are there in the library?", "en", None, None)
        self.assertIn(f"{len(CATALOGUE)} books", out["summary"])
        self.assertIn("1 in French", out["summary"])
        out = cr.route("what travel books do you have in english?", "en", None, None)
        self.assertEqual([it["book_id"] for it in out["items"]], ["91662", "90648"])  # not the French one


class NotAQuestionTest(_RouterBase):
    def test_kinds(self):
        for q, reply in (("hi", "greeting"), ("السلام عليكم", "greeting"), ("thanks", "thanks"), ("شكرا", "thanks"),
                         ("وداعا", "bye"), ("tanura@electronicvillage.org", "noise"), ("ffffff", "noise"),
                         ("?? ??", "noise"), ("هل هناك مشكلة عندكم", "complaint")):
            d = cr.decide(q, "en", None, None)
            self.assertEqual((d or {}).get("reply"), reply, q)

    def test_real_words_are_questions(self):
        for q in ("هرة", "search", "hi, who was Ibn Battuta?", "Firuzabadi"):
            self.assertNotEqual(self.kind(q), "not_a_question", q)

    def test_reply_has_examples(self):
        out = cr.route("hi", "en", None, None)
        self.assertTrue(out["summary"].startswith("Hello"))
        self.assertEqual(len(out["follow_ups"]), 3)


class RecommendationTest(_RouterBase):
    def test_recognised_and_handed_to_the_recommender(self):
        for q in ("suggest a thriller book", "suggest a book for 10 year old girl", "اقترح علي كتابا", "ماذا أقرأ؟"):
            self.assertEqual(self.kind(q), "recommend", q)
            self.assertEqual(cr.route(q, "en", None, None), {"kind": "recommend"})
            self.assertIsNone(cr.route(q, "en", None, None, recommend=False))


class SettingsTest(_RouterBase):
    def test_router_off_keeps_book_facts_only(self):
        self.assertIsNone(cr.route("hi", "en", None, None, router=False))
        self.assertIsNone(cr.route("books by al-Jahiz", "en", None, None, router=False))
        self.assertEqual(cr.route("Who wrote Oliver Twist?", "en", None, None, router=False)["kind"], "book_fact")


class PipelineTest(_RouterBase):
    def setUp(self):
        super().setUp()
        for name, value in (("_after_reply", mock.Mock()), ("_new_query_id", mock.Mock(return_value="q1"))):
            p = mock.patch.object(alwaraq, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_v2_answers_from_the_book_list_without_ai_or_search(self):
        events = []
        with mock.patch.object(alwaraq, "_invoke_json") as llm, mock.patch.object(retrieval, "retrieve") as search:
            data, status = alwaraq.answer_question("كتاب الجاحظ", fast=True, on_event=lambda e, d: events.append(e))
        llm.assert_not_called()
        search.assert_not_called()
        self.assertEqual(status, 200)
        self.assertEqual(data["answer_mode"], "catalogue")
        self.assertEqual({s["document_id"] for s in data["sources"].values()}, {"16", "65"})
        self.assertEqual(data["sources"]["P1"]["citation_level"], "catalogue")
        self.assertEqual(events, ["meta", "delta"])
        logged = alwaraq._after_reply.call_args[0][1]
        self.assertEqual(logged["answer"]["route"], "author_books")

    def test_greeting_has_no_sources(self):
        data, status = alwaraq.answer_question("hi", fast=True)
        self.assertEqual(data["sources"], {})
        self.assertEqual(len(data["follow_ups"]), 3)

    def test_line_question_runs_the_deep_pipeline(self):
        with mock.patch.object(alwaraq, "_understand", side_effect=RuntimeError("deep pipeline ran")):
            data, status = alwaraq.answer_question("في أي كتاب ورد بيت الخيل والليل والبيداء تعرفني؟", fast=True)
        self.assertNotEqual(data.get("answer_mode"), "catalogue")

    def test_v1_is_unchanged(self):
        with mock.patch.object(alwaraq, "_understand", side_effect=RuntimeError("deep pipeline ran")):
            data, status = alwaraq.answer_question("كتاب الجاحظ")
        self.assertNotEqual(data.get("answer_mode"), "catalogue")


if __name__ == "__main__":
    unittest.main()
