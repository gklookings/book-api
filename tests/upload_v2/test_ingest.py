"""v2 pipeline decisions in ingest.py (chromadbUploadPlan.md §5.7–5.9). No network, no model, no DB."""

import datetime
import os
import unittest
from unittest import mock

import numpy as np

from app.langchain.alwaraq_lib import ingest
from app.langchain.alwaraq_lib.ingest_types import IngestError


def _prepared(hash_="h1", chunks=("Page Number : 1 a", "Page Number : 2 b")):
    return {
        "title": "Book", "en": {"name": "Book"}, "ar": {}, "chunks": list(chunks), "text_hash": hash_,
        "checks": [(1, "a")], "report": {"warnings": [], "sources": []},
    }


class FinishTest(unittest.TestCase):
    def setUp(self):
        self.jobs = mock.MagicMock()
        self.jobs.last_finished.return_value = None
        patches = [
            mock.patch.object(ingest, "upload_jobs", self.jobs),
            mock.patch.object(ingest, "_vectors", return_value=(["[0]", "[1]"], 0)),
            mock.patch.object(ingest, "_write_chunks", return_value=(10, 11)),
            mock.patch.object(ingest, "_write_book_details"),
            mock.patch.object(ingest, "_after_write", return_value={}),
            mock.patch.object(ingest, "_self_check", return_value={
                "counts_ok": True, "retrieval_ok": True, "retrieval_check": "1/1"}),
            mock.patch.object(ingest, "_current_book_rows", return_value={"n": 2, "lo": 10, "hi": 11}),
            mock.patch.object(ingest, "_windows_before", return_value=(True, {"h": 5})),
            mock.patch.object(ingest, "_rebuild_windows", return_value={"status": "done"}),
        ]
        self.m = {p.attribute: p.start() for p in patches}
        for p in patches:
            self.addCleanup(p.stop)
        self.job = {"job_id": "j1", "document_id": "91966", "files": [], "dry_run": False}

    def _finished(self):
        args, kwargs = self.jobs.finish.call_args
        return args[1], kwargs

    def test_normal_run_writes_and_reports(self):
        ingest.finish(self.job, _prepared(), 0)
        state, kw = self._finished()
        self.assertEqual(state, "done")
        self.assertEqual((kw["chunk_count"], kw["chunk_id_min"], kw["chunk_id_max"]), (2, 10, 11))
        self.m["_write_chunks"].assert_called_once()
        self.assertEqual(kw["report"]["retrieval_check"], "1/1")

    def test_windows_snapshot_before_write_and_rebuild_before_self_check(self):
        order = []
        self.m["_windows_before"].side_effect = lambda *a: order.append("snapshot") or (True, {"h": 5})
        self.m["_write_chunks"].side_effect = lambda *a: order.append("write") or (10, 11)
        self.m["_rebuild_windows"].side_effect = lambda *a: order.append("windows") or {"status": "done"}
        self.m["_self_check"].side_effect = lambda *a: order.append("check") or {
            "counts_ok": True, "retrieval_ok": True, "retrieval_check": "1/1"}
        ingest.finish(self.job, _prepared(), 0)
        self.assertEqual(order, ["snapshot", "write", "windows", "check"])
        args = self.m["_rebuild_windows"].call_args[0]
        self.assertEqual(args[:3], ("91966", True, {"h": 5}))
        self.assertEqual(self._finished()[1]["report"]["windows"], {"status": "done"})

    def test_dry_run_writes_nothing(self):
        ingest.finish(dict(self.job, dry_run=True), _prepared(), 0)
        state, kw = self._finished()
        self.assertEqual(state, "done")
        self.assertTrue(kw["report"]["dry_run"])
        self.m["_write_chunks"].assert_not_called()
        self.m["_vectors"].assert_not_called()
        self.m["_rebuild_windows"].assert_not_called()

    def test_unchanged_when_hash_and_rows_match_last_run(self):
        self.jobs.last_finished.return_value = {"job_id": "j0", "text_hash": "h1", "chunk_count": 2,
                                                "chunk_id_min": 10, "chunk_id_max": 11, "files": []}
        ingest.finish(self.job, _prepared(), 0)
        state, _ = self._finished()
        self.assertEqual(state, "unchanged")
        self.m["_write_chunks"].assert_not_called()

    def test_not_unchanged_when_book_was_replaced_since(self):
        # same text hash, but v1 (or anything else) replaced the rows after the last v2 job
        self.jobs.last_finished.return_value = {"job_id": "j0", "text_hash": "h1", "chunk_count": 2,
                                                "chunk_id_min": 1, "chunk_id_max": 2, "files": []}
        ingest.finish(self.job, _prepared(), 0)
        self.assertEqual(self._finished()[0], "done")
        self.m["_write_chunks"].assert_called_once()

    def test_warns_when_previous_run_had_an_extra_file(self):
        self.jobs.last_finished.return_value = {
            "job_id": "j0", "text_hash": "old", "files": [{"name": "notes.docx"}],
            "finished_at": datetime.datetime(2026, 12, 20)}
        ingest.finish(self.job, _prepared(), 0)
        warnings = self._finished()[1]["report"]["warnings"]
        self.assertTrue(any("notes.docx" in w and "2026-12-20" in w for w in warnings))

    def test_extra_files_listed_without_paths(self):
        job = dict(self.job, files=[{"name": "n.pdf", "path": "/tmp/x/n.pdf", "size": 3, "sha256": "ab"}])
        ingest.finish(job, _prepared(), 0)
        report = self._finished()[1]["report"]
        self.assertEqual(report["extra_files"], [{"name": "n.pdf", "size": 3, "sha256": "ab"}])
        self.assertNotIn("/tmp/x", str(report))

    def test_failed_self_check_is_a_warning_not_a_failure(self):
        self.m["_self_check"].return_value = {"counts_ok": False, "retrieval_ok": False, "retrieval_check": "3/10"}
        ingest.finish(self.job, _prepared(), 0)
        state, kw = self._finished()
        self.assertEqual(state, "done")
        self.assertTrue(any("3/10" in w for w in kw["report"]["warnings"]))


class VectorsTest(unittest.TestCase):
    def test_identical_chunks_reuse_stored_vectors(self):
        chunks = ["same text", "new text"]
        fake_db = mock.MagicMock()
        fake_db.fetch_all.side_effect = [
            [{"id": 5, "h": ingest._md5("same text")}, {"id": 6, "h": ingest._md5("gone")}],
            [{"id": 5, "v": "[0.5]"}],
        ]
        fake_db.to_vector_literal.side_effect = lambda v: f"[{v[0]}]"
        model = mock.MagicMock()
        model.encode.side_effect = lambda texts, batch_size: [np.array([9.0]) for _ in texts]
        retrieval = mock.MagicMock(_get_model=lambda: model)
        with \
                mock.patch("app.langchain.alwaraq_lib.db", fake_db, create=True), \
                mock.patch("app.langchain.alwaraq_lib.retrieval", retrieval, create=True), \
                mock.patch.object(ingest, "EMBED_PAUSE_S", 0):
            vectors, reused = ingest._vectors("1", chunks, lambda *a, **k: None)
        self.assertEqual(vectors, ["[0.5]", "[9.0]"])
        self.assertEqual(reused, 1)
        model.encode.assert_called_once()
        self.assertEqual(model.encode.call_args.args[0], ["new text"])

    def test_embeds_on_one_torch_thread_and_restores_it(self):
        import torch

        before = torch.get_num_threads()
        seen = []
        fake_db = mock.MagicMock()
        fake_db.fetch_all.return_value = []
        model = mock.MagicMock()
        model.encode.side_effect = lambda texts, batch_size: seen.append(torch.get_num_threads()) or [np.array([1.0]) for _ in texts]
        retrieval = mock.MagicMock(_get_model=lambda: model)
        with \
                mock.patch("app.langchain.alwaraq_lib.db", fake_db, create=True), \
                mock.patch("app.langchain.alwaraq_lib.retrieval", retrieval, create=True), \
                mock.patch.object(ingest, "EMBED_PAUSE_S", 0):
            ingest._vectors("1", ["a", "b"], lambda *a, **k: None)
        self.assertEqual(seen, [1])
        self.assertEqual(torch.get_num_threads(), before)


class ReportTest(unittest.TestCase):
    def test_words_left_out_counts_used_files_only(self):
        used = mock.MagicMock(used=True, words_left_out=5)
        rejected = mock.MagicMock(used=False, words_left_out=371366)  # 91966's other translation
        self.assertEqual(ingest._words_left_out([used, rejected]), 5)


class _FakeFuture:
    def __init__(self, outcome):
        self.outcome = outcome

    def result(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class _FakePool:
    def __init__(self, outcome):
        self.outcome, self.closed = outcome, False

    def submit(self, fn, *args):
        return _FakeFuture(self.outcome)

    def shutdown(self, **kwargs):
        self.closed = True


class WorkerTest(unittest.TestCase):
    """Each job runs in a fresh worker process (a pool kept between jobs broke on Python 3.11)."""

    def _run(self, outcomes, quick_s=30):
        from concurrent.futures.process import BrokenProcessPool

        pools = [_FakePool(BrokenProcessPool("gone") if o == "broken" else o) for o in outcomes]
        made, created = iter(pools), []

        def new_pool():
            created.append(next(made))
            return created[-1]

        with mock.patch.object(ingest, "_new_pool", side_effect=new_pool), \
                mock.patch.object(ingest, "QUICK_FAILURE_S", quick_s):
            try:
                return ingest._prepare_in_worker(("j", "1", [], False)), created
            finally:
                self.assertTrue(created and all(p.closed for p in created))  # every worker is closed
                self.assertIsNone(ingest._pool)

    def test_a_fresh_worker_per_job_closed_afterwards(self):
        first, pools1 = self._run([{"n": 1}])
        second, pools2 = self._run([{"n": 2}])
        self.assertEqual((first, second), ({"n": 1}, {"n": 2}))
        self.assertIsNot(pools1[0], pools2[0])

    def test_worker_breaking_at_once_is_retried(self):
        result, pools = self._run(["broken", {"ok": True}])
        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(pools), 2)

    def test_worker_breaking_twice_fails_the_job(self):
        with self.assertRaisesRegex(IngestError, "worker stopped unexpectedly"):
            self._run(["broken", "broken"])

    def test_late_break_is_not_retried(self):
        # e.g. out of memory halfway through a huge book: retrying would only double the wait
        with self.assertRaisesRegex(IngestError, "worker stopped unexpectedly"):
            self._run(["broken", {"ok": True}], quick_s=0)


def _worker_pid(*args):
    """Runs in the real worker process (WorkerProcessTest)."""
    return {"pid": os.getpid(), "args": list(args)}


class WorkerProcessTest(unittest.TestCase):
    def test_two_jobs_in_a_row_each_get_a_fresh_process(self):
        first = ingest._prepare_in_worker(("j1", "1", [], True), fn=_worker_pid)
        second = ingest._prepare_in_worker(("j2", "1", [], True), fn=_worker_pid)
        self.assertEqual(first["args"], ["j1", "1", [], True])
        self.assertNotIn(first["pid"], (os.getpid(), second["pid"]))
        self.assertIsNone(ingest._pool)


class RunJobTest(unittest.TestCase):
    def test_in_process_runs_prepare_then_finish(self):
        job = {"job_id": "j", "document_id": "1", "files": [], "dry_run": True}
        with mock.patch.object(ingest, "prepare", return_value=_prepared()) as prep, \
                mock.patch.object(ingest, "finish") as fin:
            ingest.run_job(job, in_process=True)
        prep.assert_called_once_with("j", "1", [], True)
        fin.assert_called_once()

    def test_plain_language_errors_pass_through(self):
        job = {"job_id": "j", "document_id": "1"}
        with mock.patch.object(ingest, "prepare", side_effect=IngestError("Book 1 is not on Alwaraq")):
            with self.assertRaisesRegex(IngestError, "not on Alwaraq"):
                ingest.run_job(job, in_process=True)

    def test_progress_percent_is_monotonic_across_steps(self):
        values = [ingest._percent(s, f) for s in ingest.STEPS for f in (0, 0.5, 1)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], 100)


class CheckQueriesTest(unittest.TestCase):
    def test_spread_and_length(self):
        pages = {p: " ".join(f"w{p}_{i}" for i in range(60)) for p in range(1, 101)}
        checks = ingest._check_queries(pages)
        self.assertEqual(len(checks), 10)
        self.assertTrue(all(len(q.split()) == 16 and q.startswith(f"w{p}_") for p, q in checks))
        self.assertGreater(checks[-1][0] - checks[0][0], 80)


if __name__ == "__main__":
    unittest.main()


class RebuildWindowsPolicyTest(unittest.TestCase):
    def _run(self, policy, had, build=None):
        from app.langchain.alwaraq_lib import chunk_windows

        warnings = []
        build = build or mock.Mock(return_value={"status": "done"})
        with mock.patch.object(ingest, "UPLOAD_WINDOWS", policy), \
                mock.patch.object(chunk_windows, "build_book", build):
            out = ingest._rebuild_windows("7", had, {"h": 1}, mock.Mock(), warnings)
        return out, build, warnings

    def test_existing_policy_skips_a_book_without_windows(self):
        out, build, _ = self._run("existing", had=False)
        self.assertEqual(out["status"], "skipped")
        build.assert_not_called()

    def test_existing_policy_rebuilds_a_book_with_windows_reusing_unchanged_text(self):
        out, build, _ = self._run("existing", had=True)
        self.assertEqual(out["status"], "done")
        self.assertEqual(build.call_args.kwargs["reuse_by_hash"], {"h": 1})

    def test_all_policy_builds_new_books(self):
        _, build, _ = self._run("all", had=False)
        build.assert_called_once()

    def test_off(self):
        out, build, _ = self._run("off", had=True)
        self.assertEqual(out["status"], "skipped")
        build.assert_not_called()

    def test_failure_is_a_warning(self):
        out, _, warnings = self._run("existing", had=True, build=mock.Mock(side_effect=RuntimeError("boom")))
        self.assertEqual(out["status"], "failed")
        self.assertIn("windows step failed", warnings[0])
