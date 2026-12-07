"""response_version=2: streamed answers, the lighter pipeline, and the guarantee that v1 is untouched."""

import json
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg2 import errors as pg_errors

from app.langchain import alwaraq
from app.langchain.alwaraq_lib import prompts, retrieval
from app.server import alwaraq_routes
from tests.alwaraq.test_pipeline import CHINA, _PipelineBase, fake_llm

DELIM = prompts.STREAM_DELIMITER
CITATIONS = {
    "no_evidence": False,
    "sections": [{
        "heading": "الصين",
        "claims": [{
            "text": "الزيتون من أعظم مدن الصين [P1]",
            "citations": ["P1"],
            "quotes": [{"passage": "P1", "text": "وهي من أعظم المدن وأكبرها في بلاد الصين"}],
        }],
    }],
    "disagreements": [],
    "follow_ups": ["ماذا قال عن الهند؟"],
}
PROSE = "وصف ابن بطوطة مدن الصين بالعظمة [P1]."


def _chunks(*pieces, usage=None):
    out = [SimpleNamespace(content=p, usage_metadata=None) for p in pieces]
    if usage:
        out.append(SimpleNamespace(content="", usage_metadata=usage))
    return out


def _fake_stream_llm(chunks):
    llm = mock.Mock()
    llm.stream.return_value = iter(chunks)
    return llm


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        event, data = None, ""
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if event:
            events.append((event, json.loads(data)))
    return events


class StreamTwoPartTest(unittest.TestCase):
    def _run(self, chunks, cancelled=None):
        deltas, usage = [], {"tokens_in": 0, "tokens_out": 0}
        with mock.patch.object(alwaraq, "_get_stream_llm", return_value=_fake_stream_llm(chunks)):
            data = alwaraq._stream_two_part("m", "prompt", usage, deltas.append, cancelled)
        return data, deltas, usage

    def test_prose_is_streamed_and_citations_are_parsed(self):
        reply = PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False)
        pieces = [reply[i : i + 7] for i in range(0, len(reply), 7)]  # the delimiter lands split
        data, deltas, usage = self._run(_chunks(*pieces, usage={"input_tokens": 100, "output_tokens": 40}))
        self.assertEqual("".join(deltas).strip(), PROSE)
        self.assertNotIn("<<<", "".join(deltas))
        self.assertNotIn("sections", "".join(deltas))
        self.assertEqual(data["summary"], PROSE)
        self.assertEqual(data["sections"], CITATIONS["sections"])
        self.assertEqual(usage, {"tokens_in": 100, "tokens_out": 40})

    def test_text_arrives_before_the_reply_ends(self):
        long_prose = "كلمة " * 50
        _, deltas, _ = self._run(_chunks(long_prose, DELIM, "{}"))
        self.assertTrue(deltas and deltas[0])

    def test_no_delimiter_means_all_prose_and_no_sections(self):
        data, deltas, _ = self._run(_chunks("جواب بلا شواهد"))
        self.assertEqual("".join(deltas), "جواب بلا شواهد")
        self.assertEqual(data["sections"], [])

    def test_unparseable_citations_keep_the_prose(self):
        data, _, _ = self._run(_chunks(PROSE, "\n" + DELIM + "\n", "{not json"))
        self.assertEqual(data["summary"], PROSE)
        self.assertNotIn("sections", data)

    def test_fenced_json_is_accepted(self):
        data, _, _ = self._run(_chunks(PROSE, DELIM, "```json\n" + json.dumps(CITATIONS) + "\n```"))
        self.assertEqual(data["follow_ups"], CITATIONS["follow_ups"])

    def test_cancel_stops_the_stream(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(alwaraq.AlwaraqCancelled):
            self._run(_chunks(PROSE), cancelled)


class FastPipelineTest(_PipelineBase):
    def _ask(self, *args, stream_reply=None, **kwargs):
        invoke, calls = fake_llm()
        events = []
        reply = stream_reply or (PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False))
        with mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm", return_value=_fake_stream_llm(_chunks(reply))):
            data, status = alwaraq.answer_question(
                *args, response_version=2, fast=True,
                on_event=lambda e, d: events.append((e, d)), **kwargs,
            )
        return data, status, events, calls

    def test_streams_then_returns_the_v1_shaped_answer(self):
        data, status, events, _ = self._ask("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        self.assertEqual(status, 200)
        names = [e for e, _ in events]
        self.assertEqual(names[0], "progress")
        self.assertIn("meta", names)
        self.assertIn("delta", names)
        self.assertLess(names.index("meta"), names.index("delta"))
        meta = dict(events)["meta"]
        self.assertEqual(meta["response_version"], 2)
        self.assertEqual(meta["books_searched"], [{"bookId": "ib", "bookName": "تحفة النظار"}])
        self.assertEqual("".join(d["text"] for e, d in events if e == "delta").strip(), PROSE)
        # the final reply carries the same fields a v1 reply does
        self.assertEqual(data["status"], "ok")
        self.assertEqual(list(data["sources"]), ["P1"])
        self.assertEqual(data["answer"]["sections"][0]["claims"][0]["confidence"], "confirmed")
        self.assertIn("first_token", data["timings_ms"])
        logged = alwaraq._log_query.call_args.args[0]
        self.assertEqual(logged["response_version"], 2)

    def test_the_rewrite_call_is_kept_by_default(self):
        _, _, _, calls = self._ask("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        self.assertTrue(any("query-analysis step" in c for c in calls))

    def test_skipping_the_rewrite_searches_the_questions_own_words(self):
        with mock.patch.object(alwaraq, "V2_SKIP_UNDERSTAND", True):
            _, _, _, calls = self._ask("ماذا قال ابن بطوطة عن مدينة الزيتون؟", document_id="ib")
        self.assertFalse(any("query-analysis step" in c for c in calls))
        self.assertIn("الزيتون", self.retrieve.call_args.args[2])

    def test_a_follow_up_is_rewritten_even_when_skipping_is_on(self):
        self.memory.load_context.return_value = "User: سؤال\nAssistant: جواب"
        with mock.patch.object(alwaraq, "V2_SKIP_UNDERSTAND", True):
            _, _, _, calls = self._ask("وماذا عن مرساها؟", document_id="ib", session_token="tok")
        self.assertTrue(any("query-analysis step" in c for c in calls))

    def test_library_questions_are_rewritten_even_when_skipping_is_on(self):
        with mock.patch.object(retrieval, "route_books", return_value=["ib"]), \
             mock.patch.object(alwaraq, "V2_SKIP_UNDERSTAND", True):
            _, _, _, calls = self._ask("ماذا كتب ابن بطوطة عن الصين؟")
        self.assertTrue(any("query-analysis step" in c for c in calls))

    def test_the_grader_is_shown_the_part_of_a_long_passage_near_the_keywords(self):
        far = "تمهيد " * 300 + CHINA
        self.retrieve.return_value = [dict(self.retrieve.return_value[0], text=far)]
        _, _, _, calls = self._ask("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        grading = next(c for c in calls if "grading passages" in c)
        self.assertIn("بلاد الصين", grading)

    def test_lighter_search_settings(self):
        self._ask("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        self.assertEqual(self.retrieve.call_args.kwargs["limit"], alwaraq.V2_RERANK_CANDIDATES)
        self.assertLessEqual(len(self.retrieve.call_args.args[1]), alwaraq.V2_MAX_QUERIES)

    def test_a_streamed_sentence_without_evidence_is_not_kept(self):
        empty = PROSE + "\n" + DELIM + "\n" + json.dumps({"no_evidence": False, "sections": []})
        data, _, events, _ = self._ask("سؤال", document_id="ib", stream_reply=empty)
        self.assertIn("delta", [e for e, _ in events])
        self.assertEqual(data["status"], "no_evidence")

    def test_a_cancelled_stream_is_abandoned_and_not_logged(self):
        cancelled = threading.Event()
        cancelled.set()
        invoke, _ = fake_llm()
        with mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke):
            data, status = alwaraq.answer_question(
                "سؤال", document_id="ib", fast=True, on_event=lambda e, d: None, cancelled=cancelled
            )
        self.assertEqual(status, 499)
        alwaraq._log_query.assert_not_called()


class V1UnchangedTest(_PipelineBase):
    def test_v1_settings_and_no_events(self):
        invoke, calls = fake_llm()
        with mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm") as stream_llm:
            data, status = alwaraq.answer_question("ماذا كتب ابن بطوطة عن الصين؟", document_id="ib")
        self.assertEqual(status, 200)
        stream_llm.assert_not_called()
        self.assertTrue(any("query-analysis step" in c for c in calls))
        self.assertEqual(self.retrieve.call_args.kwargs["limit"], alwaraq.RERANK_CANDIDATES)
        self.assertNotIn("first_token", data["timings_ms"])
        self.assertEqual(alwaraq._log_query.call_args.args[0]["response_version"], 1)

    def test_questions_are_embedded_once_for_routing_and_retrieval(self):
        invoke, _ = fake_llm()
        with mock.patch.object(retrieval, "route_books", return_value=["ib"]) as route, \
             mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke):
            alwaraq.answer_question("ماذا كتب ابن بطوطة عن الصين؟")
        retrieval.embed.assert_called_once()
        self.assertEqual(len(route.call_args.args[0]), 1)  # routing uses the standalone question
        self.assertIsNotNone(self.retrieve.call_args.kwargs["vectors"])


class LogQueryTest(unittest.TestCase):
    ENTRY = {"id": "8b7c1a52-8f53-4e0f-9b39-2a1e6e1f0c11", "endpoint": "answer", "question": "q",
             "timings": {"total": 5}, "response_version": 2}

    def test_writes_timings_and_version(self):
        with mock.patch.object(alwaraq.db, "execute") as ex:
            self.assertEqual(alwaraq._log_query(self.ENTRY), self.ENTRY["id"])
        sql, params = ex.call_args.args
        self.assertIn("timings, response_version", sql)
        self.assertEqual(params[-1], 2)

    def test_before_migration_006_the_row_is_still_written(self):
        with mock.patch.object(alwaraq.db, "execute", side_effect=[pg_errors.UndefinedColumn(), 1]) as ex:
            self.assertEqual(alwaraq._log_query(self.ENTRY), self.ENTRY["id"])
        self.assertEqual(ex.call_count, 2)
        self.assertNotIn("timings", ex.call_args.args[0])


def _client():
    app = FastAPI()
    app.include_router(alwaraq_routes.router)
    return TestClient(app)


class StreamRouteTest(unittest.TestCase):
    OK = {"status": "ok", "query_id": "qid", "answer": {"summary": "s"}, "sources": {}}

    def _fake_answer(self, **kwargs):
        if kwargs.get("on_event"):
            kwargs["on_event"]("progress", {"stage": "writing"})
            kwargs["on_event"]("delta", {"text": "ذكر "})
        return self.OK, 200

    def test_without_the_key_the_reply_is_plain_json(self):
        with mock.patch.object(alwaraq, "answer_question", side_effect=self._fake_answer) as ans:
            resp = _client().get("/alwaraq/answer", params={"query": "q"})
        self.assertEqual(resp.headers["content-type"], "application/json")
        self.assertEqual(resp.json(), {**self.OK, "status_code": 200})
        self.assertNotIn("on_event", ans.call_args.kwargs)

    def test_an_unknown_version_is_treated_as_v1(self):
        with mock.patch.object(alwaraq, "answer_question", side_effect=self._fake_answer):
            resp = _client().get("/alwaraq/answer", params={"query": "q", "response_version": "abc"})
        self.assertEqual(resp.json(), {**self.OK, "status_code": 200})

    def test_v2_streams_events_and_ends_with_the_v1_body(self):
        with mock.patch.object(alwaraq, "answer_question", side_effect=self._fake_answer), \
             mock.patch.object(alwaraq, "V2_FAST", True):
            resp = _client().get(
                "/alwaraq/answer", params={"query": "q", "response_version": "2"}, headers={"Sessiontoken": "t"}
            )
        self.assertTrue(resp.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(resp.headers["x-accel-buffering"], "no")
        events = _parse_sse(resp.text)
        self.assertEqual([e for e, _ in events], ["progress", "delta", "final"])
        self.assertEqual(events[-1][1], {**self.OK, "status_code": 200, "response_version": 2})

    def test_v2_errors_end_with_one_failure(self):
        with mock.patch.object(alwaraq, "answer_question", return_value=({"error": "No content"}, 404)):
            resp = _client().get("/alwaraq/answer", params={"query": "q", "response_version": "2"})
        self.assertEqual(_parse_sse(resp.text), [("failure", {"error": "No content", "status_code": 404})])

    def test_switched_off_v2_runs_the_v1_pipeline_and_sends_only_final(self):
        with mock.patch.object(alwaraq, "answer_question", side_effect=self._fake_answer) as ans, \
             mock.patch.object(alwaraq, "V2_FAST", False):
            resp = _client().get("/alwaraq/answer", params={"query": "q", "response_version": "2"})
        self.assertEqual([e for e, _ in _parse_sse(resp.text)], ["final"])
        self.assertFalse(ans.call_args.kwargs["fast"])
        self.assertIsNone(ans.call_args.kwargs["on_event"])


if __name__ == "__main__":
    unittest.main()


class PendingTurnTest(unittest.TestCase):
    """A session's next question must see the turn before it, even though saving happens after the reply."""

    def test_next_question_waits_for_the_previous_save(self):
        release, saved = threading.Event(), []

        def slow_save():
            release.wait(2)
            saved.append("turn 1")

        alwaraq._after_reply(slow_save, session_token="sess-wait")
        threading.Timer(0.2, release.set).start()
        alwaraq._wait_for_previous_turn("sess-wait")
        self.assertEqual(saved, ["turn 1"])

    def test_other_sessions_do_not_wait(self):
        release = threading.Event()
        alwaraq._after_reply(lambda: release.wait(2), session_token="sess-busy")
        try:
            with mock.patch.object(alwaraq, "PENDING_WAIT_S", 0.01):
                alwaraq._wait_for_previous_turn("sess-other")  # returns at once
                self.assertIn("sess-busy", alwaraq._pending)
        finally:
            release.set()

    def test_a_stuck_save_does_not_block_forever(self):
        release = threading.Event()
        alwaraq._after_reply(lambda: release.wait(2), session_token="sess-stuck")
        try:
            with mock.patch.object(alwaraq, "PENDING_WAIT_S", 0.05):
                alwaraq._wait_for_previous_turn("sess-stuck")  # gives up, no exception
        finally:
            release.set()

    def test_finished_saves_are_forgotten(self):
        done = threading.Event()
        alwaraq._after_reply(done.set, session_token="sess-done")
        done.wait(1)
        alwaraq._writer.submit(lambda: None).result(1)  # let the done-callback run
        self.assertNotIn("sess-done", alwaraq._pending)


class HistoryAndClearWaitTest(unittest.TestCase):
    def test_clear_waits_so_a_late_save_cannot_bring_the_chat_back(self):
        order = []
        release = threading.Event()
        alwaraq._after_reply(lambda: (release.wait(2), order.append("save")), session_token="sess-clear")
        threading.Timer(0.1, release.set).start()
        with mock.patch.object(alwaraq.memory_service, "clear_session", side_effect=lambda **kw: order.append("clear")):
            alwaraq.clear_memory("sess-clear")
        self.assertEqual(order, ["save", "clear"])

    def test_history_includes_the_answer_just_given(self):
        order = []
        release = threading.Event()
        alwaraq._after_reply(lambda: (release.wait(2), order.append("save")), session_token="sess-hist")
        threading.Timer(0.1, release.set).start()
        with mock.patch.object(alwaraq.memory_repository, "get_chat_history",
                               side_effect=lambda *a, **kw: order.append("read") or []):
            alwaraq.get_history("sess-hist")
        self.assertEqual(order, ["save", "read"])


class FollowUpWideningTest(_PipelineBase):
    """A follow-up the previous answer's books cannot answer is searched library-wide (v2)."""

    HISTORY = "User: Who was Ibn Sina?\nAssistant: ..."
    FOLLOW_UP = {
        "standalone_question": "متى توفي ابن سينا؟", "language": "ar", "about_previous_answer": True,
        "sub_queries": ["وفاة ابن سينا"], "keywords": ["ابن سينا"], "entities": ["ابن سينا"],
    }

    def setUp(self):
        super().setUp()
        # the biography books are covered by their own tests below
        patcher = mock.patch.object(alwaraq, "V2_BIOGRAPHY_BOOKS", [])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _ask(self, scores, fast=True, replies=None):
        self.memory.load_context.return_value = self.HISTORY
        invoke, _ = fake_llm(understanding=self.FOLLOW_UP, scores=scores)
        good = PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False)
        llms = [_fake_stream_llm(_chunks(r)) for r in (replies or [good])]
        self.events = []
        with mock.patch.object(alwaraq, "recent_session_books", return_value=["qanun"]), \
             mock.patch.object(retrieval, "route_books", return_value=["qanun", "wafayat"]) as route, \
             mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm", side_effect=llms):
            data, status = alwaraq.answer_question(
                "ومتى توفي؟", session_token="tok", fast=fast,
                on_event=(lambda e, d: self.events.append(e)) if fast else None,
            )
        return data, route

    NOT_FOUND = "لم أجد الجواب في هذه النصوص.\n" + DELIM + "\n" + json.dumps(
        {"no_evidence": True, "sections": [], "disagreements": [], "follow_ups": []})

    def test_an_answer_without_evidence_is_retried_on_the_library(self):
        good = PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False)
        data, route = self._ask(scores={"C1": 3, "C2": 1}, replies=[self.NOT_FOUND, good])
        route.assert_called_once()
        self.assertEqual(len(self.retrieve.call_args_list), 2)
        self.assertIn("reset", self.events)
        # the reset comes after the first answer was streamed, before the second one
        first_delta = self.events.index("delta")
        self.assertLess(first_delta, self.events.index("reset"))
        self.assertIn("delta", self.events[self.events.index("reset"):])
        self.assertEqual(data["scope"], "library")
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["sources"])

    def test_no_second_retry_after_widening(self):
        data, route = self._ask(scores={"C1": 2, "C2": 1}, replies=[self.NOT_FOUND])
        route.assert_called_once()                    # widened before writing
        self.assertNotIn("reset", self.events)        # ...so no reset afterwards
        self.assertEqual(len(self.retrieve.call_args_list), 2)

    def test_v1_answer_without_evidence_is_not_retried(self):
        data, route = self._ask(scores={"C1": 3, "C2": 1}, fast=False, replies=[self.NOT_FOUND])
        route.assert_not_called()
        self.retrieve.assert_called_once()

    def test_no_direct_answer_in_the_last_books_searches_the_library(self):
        data, route = self._ask(scores={"C1": 2, "C2": 1})
        route.assert_called_once()
        self.assertIn("qanun", route.call_args.kwargs["pinned"])  # the last books stay in
        # the widened search leaves out the books that already failed
        self.assertEqual([c.args[0] for c in self.retrieve.call_args_list], [["qanun"], ["wafayat"]])
        self.assertEqual(data["scope"], "library")
        self.assertEqual([b["bookId"] for b in data["books_searched"]], ["wafayat"])

    def test_a_direct_answer_in_the_last_books_stays_there(self):
        data, route = self._ask(scores={"C1": 3, "C2": 1})
        route.assert_not_called()
        self.retrieve.assert_called_once()
        self.assertEqual(data["scope"], "book")

    def test_v1_follow_ups_are_not_widened(self):
        data, route = self._ask(scores={"C1": 2, "C2": 1}, fast=False)
        route.assert_not_called()
        self.retrieve.assert_called_once()


class BiographyBooksTest(_PipelineBase):
    """"When did X die?" also searches the biographical dictionaries (v2 only)."""

    def _ask(self, understanding, fast=True, query="متى توفي ابن سينا؟"):
        invoke, _ = fake_llm(understanding=understanding, scores={"C1": 3, "C2": 1})
        reply = PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False)
        with mock.patch.object(alwaraq, "V2_BIOGRAPHY_BOOKS", ["511", "102"]), \
             mock.patch.object(retrieval, "get_book_info", side_effect=lambda b: {"legacy_bookid": b}), \
             mock.patch.object(retrieval, "route_books", return_value=["30", "511", "102"]) as route, \
             mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm", return_value=_fake_stream_llm(_chunks(reply))):
            alwaraq.answer_question(query, session_token="tok", fast=fast,
                                    on_event=(lambda e, d: None) if fast else None)
        return route

    DEATH = {"standalone_question": "متى توفي ابن سينا؟", "language": "ar",
             "sub_queries": [], "keywords": ["ابن سينا"], "entities": ["ابن سينا"]}

    def test_a_death_question_pins_the_biographies(self):
        route = self._ask(self.DEATH)
        self.assertEqual(route.call_args.kwargs["pinned"][:2], ["511", "102"])

    def test_other_questions_do_not(self):
        route = self._ask({**self.DEATH, "standalone_question": "ما رأي ابن سينا في النبض؟"},
                          query="ما رأي ابن سينا في النبض؟")
        self.assertNotIn("511", route.call_args.kwargs["pinned"])

    def test_v1_does_not(self):
        route = self._ask(self.DEATH, fast=False)
        self.assertNotIn("511", route.call_args.kwargs["pinned"])

    def test_a_death_follow_up_searches_the_last_books_and_the_biographies(self):
        self.memory.load_context.return_value = "User: Who was Ibn Sina?\nAssistant: ..."
        with mock.patch.object(alwaraq, "recent_session_books", return_value=["30"]):
            route = self._ask({**self.DEATH, "about_previous_answer": True}, query="ومتى توفي؟")
        route.assert_not_called()
        self.assertEqual(self.retrieve.call_args_list[0].args[0], ["30", "511", "102"])


class EnglishQuestionTest(_PipelineBase):
    """The reader's English words survive the query cap (the rewrite step writes Arabic sub-queries)."""

    def test_english_question_is_searched_in_english(self):
        understanding = {"standalone_question": "أين ولدت ماري سيكول؟", "language": "en",
                         "sub_queries": ["مولد سيكول", "ولادة ماري", "نشأة سيكول"], "keywords": ["سيكول"]}
        invoke, _ = fake_llm(understanding=understanding, scores={"C1": 3, "C2": 1})
        reply = PROSE + "\n" + DELIM + "\n" + json.dumps(CITATIONS, ensure_ascii=False)
        with mock.patch.object(retrieval, "book_language", return_value="en"), \
             mock.patch.object(alwaraq, "_invoke_json", side_effect=invoke), \
             mock.patch.object(alwaraq, "_get_stream_llm", return_value=_fake_stream_llm(_chunks(reply))):
            alwaraq.answer_question("Where was Mary Seacole born?", document_id="ib", fast=True,
                                    on_event=lambda e, d: None)
        args = self.retrieve.call_args
        queries, keywords = args.args[1], args.args[2]
        self.assertEqual(queries[1], "Where was Mary Seacole born?")
        self.assertEqual(len(queries), 3)
        self.assertIn("seacole", keywords)
