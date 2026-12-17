"""
v2 upload jobs and routes (chromadbUploadPlan.md §4, §5.1, §6.2, §8 "v2 route and jobs").

No database, model or network is touched: the job functions are replaced by an
in-memory store, the SQL-level helpers run against a fake connection, and
ingest / ingest_sources are fakes.
"""

import contextlib
import hashlib
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.langchain.alwaraq_lib as alwaraq_lib
from app.langchain.alwaraq_lib import db, upload_jobs
from app.langchain.alwaraq_lib.ingest_types import STEPS, IngestError
from app.server import upload_v2_routes

SOURCES_MODULE = "app.langchain.alwaraq_lib.ingest_sources"
INGEST_MODULE = "app.langchain.alwaraq_lib.ingest"


class FakeJobs:
    """In-memory stand-in for the alwaraq_upload_jobs table (same rules as the SQL)."""

    def __init__(self):
        self.rows = {}
        self.lock = threading.Lock()
        self.clock = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)

    def _tick(self):
        self.clock += timedelta(seconds=1)
        return self.clock

    def _active(self, document_id):
        active = [r for r in self.rows.values() if r["document_id"] == document_id and r["state"] in ("queued", "running")]
        return max(active, key=lambda r: r["created_at"]) if active else None

    def _new(self, job_id, document_id, files, dry_run, detail):
        row = {
            "job_id": job_id, "document_id": document_id, "state": "queued", "step": None, "step_no": None,
            "steps": len(STEPS), "percent": 0, "detail": detail, "title": None, "dry_run": dry_run,
            "files": list(files), "text_hash": None, "chunk_count": None, "chunk_id_min": None,
            "chunk_id_max": None, "report": None, "error": None, "created_at": self._tick(),
            "started_at": None, "finished_at": None, "updated_at": self.clock,
        }
        self.rows[job_id] = row
        return dict(row)

    def create_job(self, job_id, document_id, files, dry_run=False):
        with self.lock:
            active = self._active(document_id)
            return self._new(job_id, document_id, files, dry_run, f"waiting for job {active['job_id']}" if active else None)

    def create_or_get(self, document_id, dry_run=False):
        with self.lock:
            active = self._active(document_id)
            if active:
                return dict(active), False
            return self._new(upload_jobs.new_job_id(document_id), document_id, [], dry_run, None), True

    def get(self, job_id):
        row = self.rows.get(job_id)
        return dict(row) if row else None

    def latest(self, document_id):
        rows = [r for r in self.rows.values() if r["document_id"] == document_id]
        return dict(max(rows, key=lambda r: r["created_at"])) if rows else None

    def claim_next(self):
        with self.lock:
            running = {r["document_id"] for r in self.rows.values() if r["state"] == "running"}
            queued = sorted((r for r in self.rows.values() if r["state"] == "queued" and r["document_id"] not in running),
                            key=lambda r: r["created_at"])
            if not queued:
                return None
            row = queued[0]
            row.update(state="running", started_at=self._tick(), detail=None)
            return dict(row)

    def finish(self, job_id, state, report=None, error=None, **fields):
        self.rows[job_id].update(state=state, report=report, error=error, finished_at=self._tick(), **fields)
        return 1

    def patches(self):
        return [
            mock.patch.object(upload_jobs, name, getattr(self, name))
            for name in ("create_job", "create_or_get", "get", "latest", "claim_next", "finish")
        ] + [mock.patch.object(upload_jobs, "ensure_table", lambda: None)]


def _fake_sources(check):
    module = types.ModuleType(SOURCES_MODULE)
    module.check_upload_type = check
    return module


def _default_check(filename, head):
    if filename.lower().endswith(".doc"):
        return "file type .doc is not supported; save it as .docx or PDF"
    if filename.lower().endswith(".pdf") and not head.startswith(b"%PDF"):
        return "the file named .pdf is not a PDF"
    return None


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="upload_v2_test_")
        self.jobs = FakeJobs()
        self.check = mock.Mock(side_effect=_default_check)
        self.wake = mock.Mock()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(mock.patch.object(upload_jobs, "UPLOAD_DIR", self.tmp))
        self._stack.enter_context(mock.patch.dict(sys.modules, {SOURCES_MODULE: _fake_sources(self.check)}))
        self._stack.enter_context(mock.patch.object(upload_jobs, "wake", self.wake))
        for p in self.jobs.patches():
            self._stack.enter_context(p)
        from app.langchain.alwaraq_lib import book_prep

        self.prep = mock.Mock(side_effect=lambda document_id, job_state=None: {
            "state": "preparing" if job_state in ("queued", "running") else "no_book", "chunks": 0})
        self._stack.enter_context(mock.patch.object(book_prep, "status", self.prep))
        app = FastAPI()
        app.include_router(upload_v2_routes.router)
        self.client = TestClient(app)

    def tearDown(self):
        self._stack.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def post_files(self, document_id="91966", files=(), **data):
        return self.client.post(
            "/chromadb/v2/upload",
            data={"document_id": document_id, **data},
            files=[("file", f) for f in files] or None,
        )


class UploadRouteTest(_Base):
    def test_new_job_202(self):
        resp = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"})
        self.assertEqual(resp.status_code, 202)
        body = resp.json()
        self.assertRegex(body["job_id"], r"^u_\d{8}_91966_[0-9a-f]{4}$")
        self.assertEqual(body["document_id"], "91966")
        self.assertEqual(body["state"], "queued")
        self.assertIsNone(body["detail"])
        self.assertEqual(body["status_url"], f"/chromadb/v2/upload/status?job_id={body['job_id']}")
        self.assertEqual(set(body), {"job_id", "document_id", "state", "detail", "status_url"})
        self.wake.assert_called()

    def test_same_book_without_file_returns_same_job_200(self):
        first = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"}).json()
        resp = self.client.post("/chromadb/v2/upload", json={"document_id": "91966"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["job_id"], first["job_id"])
        self.assertEqual(len(self.jobs.rows), 1)

    def test_same_book_while_running_without_file_returns_running_job(self):
        first = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"}).json()
        self.jobs.claim_next()
        resp = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["job_id"], first["job_id"])
        self.assertEqual(resp.json()["state"], "running")

    def test_file_while_active_queues_new_job(self):
        first = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"}).json()
        self.jobs.claim_next()
        resp = self.post_files(files=[("notes.txt", b"extra text", "text/plain")])
        self.assertEqual(resp.status_code, 202)
        body = resp.json()
        self.assertNotEqual(body["job_id"], first["job_id"])
        self.assertEqual(body["state"], "queued")
        self.assertEqual(body["detail"], f"waiting for job {first['job_id']}")
        # it starts only after the first job ends, and then carries its file
        self.assertIsNone(self.jobs.claim_next())
        self.jobs.finish(first["job_id"], "done")
        claimed = self.jobs.claim_next()
        self.assertEqual(claimed["job_id"], body["job_id"])
        self.assertEqual([f["name"] for f in claimed["files"]], ["notes.txt"])

    def test_non_digit_id_400(self):
        for bad in ("abc", "91966a", "", " ", "٩١٩٦٦", "-5", "1.5"):
            resp = self.client.post("/chromadb/v2/upload", data={"document_id": bad})
            self.assertEqual(resp.status_code, 400, bad)
            self.assertEqual(resp.json(), {"error": "document_id must be an Alwaraq book ID (digits)"})
        self.assertEqual(self.client.post("/chromadb/v2/upload", data={}).status_code, 400)
        self.assertEqual(self.client.post("/chromadb/v2/upload", json={"document_id": True}).status_code, 400)
        self.assertEqual(self.client.post("/chromadb/v2/upload", content=b"not json",
                                          headers={"content-type": "application/json"}).status_code, 400)
        self.assertEqual(self.jobs.rows, {})

    def test_doc_file_400_message_passthrough(self):
        resp = self.post_files(files=[("old.doc", b"\xd0\xcf\x11\xe0 old word", "application/msword")])
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json(), {"error": "file type .doc is not supported; save it as .docx or PDF"})
        self.assertEqual(self.jobs.rows, {})
        self.assertEqual(os.listdir(self.tmp), [])

    def test_fake_pdf_400_and_head_is_first_4096_bytes(self):
        content = b"not a pdf" + b"x" * 10000
        resp = self.post_files(files=[("book.pdf", content, "application/pdf")])
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json(), {"error": "the file named .pdf is not a PDF"})
        filename, head = self.check.call_args.args
        self.assertEqual(filename, "book.pdf")
        self.assertEqual(head, content[:4096])

    def test_too_large_413_and_folder_removed(self):
        with mock.patch.object(upload_v2_routes, "MAX_FILE_BYTES", 1000), \
                mock.patch.object(upload_v2_routes, "PIECE_BYTES", 256):
            resp = self.post_files(files=[("big.txt", b"a" * 1001, "text/plain")])
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.json(), {"error": "file is larger than 300 MB"})
        self.assertEqual(self.jobs.rows, {})
        self.assertEqual(os.listdir(self.tmp), [])

    def test_exactly_at_limit_is_accepted(self):
        with mock.patch.object(upload_v2_routes, "MAX_FILE_BYTES", 1000), \
                mock.patch.object(upload_v2_routes, "PIECE_BYTES", 256):
            resp = self.post_files(files=[("ok.txt", b"a" * 1000, "text/plain")])
        self.assertEqual(resp.status_code, 202)

    def test_files_saved_with_sha256_and_size(self):
        pdf = b"%PDF-1.7\n" + os.urandom(3 * 1024 * 1024 + 17)   # > 1 MB pieces
        txt = "نص عربي".encode("utf-8")
        resp = self.post_files(files=[
            ("كتاب.pdf", pdf, "application/pdf"),
            ("../../etc/notes.txt", txt, "text/plain"),
            ("notes.txt", b"second", "text/plain"),
        ], dry_run="true")
        self.assertEqual(resp.status_code, 202)
        job = self.jobs.rows[resp.json()["job_id"]]
        self.assertTrue(job["dry_run"])
        files = job["files"]
        self.assertEqual([f["name"] for f in files], ["كتاب.pdf", "notes.txt", "notes.txt"])
        folder = os.path.join(self.tmp, job["job_id"], "files")
        paths = [f["path"] for f in files]
        self.assertEqual(len(set(paths)), 3)
        for f, content in zip(files, (pdf, txt, b"second")):
            self.assertEqual(os.path.dirname(f["path"]), folder)
            self.assertEqual(f["size"], len(content))
            self.assertEqual(f["sha256"], hashlib.sha256(content).hexdigest())
            with open(f["path"], "rb") as fh:
                self.assertEqual(fh.read(), content)
        self.assertTrue(paths[0].endswith(".pdf"))
        self.assertEqual(self.check.call_count, 3)

    def test_empty_file_field_is_ignored(self):
        resp = self.post_files(files=[("", b"", "application/octet-stream")])
        self.assertEqual(resp.status_code, 202)
        self.assertEqual(self.jobs.rows[resp.json()["job_id"]]["files"], [])

    def test_json_body(self):
        resp = self.client.post("/chromadb/v2/upload", json={"document_id": "91966", "dry_run": True})
        self.assertEqual(resp.status_code, 202)
        self.assertTrue(self.jobs.rows[resp.json()["job_id"]]["dry_run"])
        resp = self.client.post("/chromadb/v2/upload", json={"document_id": 12345})
        self.assertEqual(resp.status_code, 202)
        self.assertFalse(self.jobs.rows[resp.json()["job_id"]]["dry_run"])

    def test_create_failure_removes_folder_500(self):
        with mock.patch.object(upload_jobs, "create_job", side_effect=RuntimeError("db down")):
            resp = self.post_files(files=[("notes.txt", b"x", "text/plain")])
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn("db down", resp.text)
        self.assertEqual(os.listdir(self.tmp), [])


class StatusRouteTest(_Base):
    def test_by_job_id_and_document_id(self):
        a = self.client.post("/chromadb/v2/upload", data={"document_id": "91966"}).json()
        self.jobs.claim_next()
        self.jobs.finish(a["job_id"], "done", report={"chunks": 172})
        b = self.post_files(files=[("notes.txt", b"x", "text/plain")]).json()

        resp = self.client.get("/chromadb/v2/upload/status", params={"job_id": a["job_id"]})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["state"], "done")
        self.assertEqual(body["report"], {"chunks": 172})
        self.assertRegex(body["started_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertIsInstance(body["elapsed_s"], int)

        resp = self.client.get("/chromadb/v2/upload/status", params={"document_id": "91966"})
        self.assertEqual(resp.json()["job_id"], b["job_id"])
        self.assertEqual(resp.json()["state"], "queued")
        self.assertEqual(resp.json()["preparation"]["state"], "preparing")
        self.prep.assert_called_with("91966", "queued")
        self.assertNotIn(self.tmp, resp.text)
        self.assertNotIn("path", resp.text)

    def test_404_and_400(self):
        resp = self.client.get("/chromadb/v2/upload/status", params={"job_id": "u_20261215_1_abcd"})
        self.assertEqual((resp.status_code, resp.json()), (404, {"error": "no upload job found"}))
        resp = self.client.get("/chromadb/v2/upload/status", params={"document_id": "1"})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(self.client.get("/chromadb/v2/upload/status").status_code, 400)
        resp = self.client.get("/chromadb/v2/upload/status", params={"document_id": "../1"})
        self.assertEqual(resp.status_code, 400)

    def test_book_without_a_job_still_reports_its_preparation(self):
        ready = {"state": "ready", "chunks": 295, "openai": {"chunks_done": 295, "complete": True}}
        self.prep.side_effect = None
        self.prep.return_value = ready
        resp = self.client.get("/chromadb/v2/upload/status", params={"document_id": "2226"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIsNone(body["job_id"])
        self.assertIsNone(body["state"])
        self.assertEqual((body["document_id"], body["preparation"]), ("2226", ready))

    def test_preparation_error_does_not_hide_the_job(self):
        a = self.post_files().json()
        self.prep.side_effect = RuntimeError("db down")
        resp = self.client.get("/chromadb/v2/upload/status", params={"job_id": a["job_id"]})
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.json()["preparation"])


class PublicStatusTest(unittest.TestCase):
    def test_shape_and_no_paths(self):
        started = datetime(2026, 12, 14, 15, 6, 1, tzinfo=timezone.utc)
        job = {
            "job_id": "u_20261214_91966_3f2a", "document_id": "91966", "title": "Andersen's Fairy Tales",
            "state": "done", "step": "check", "step_no": 9, "steps": 9, "percent": 100, "detail": None,
            "dry_run": False, "files": [{"name": "a.pdf", "path": "/tmp/alwaraq_uploads/x/files/a.pdf",
                                         "size": 1, "sha256": "ab"}],
            "text_hash": "h", "chunk_count": 172, "chunk_id_min": 1, "chunk_id_max": 172,
            "report": {"verdict": "same book"}, "error": None, "created_at": started,
            "started_at": started, "finished_at": started + timedelta(seconds=31), "updated_at": started,
        }
        status = upload_jobs.public_status(job)
        self.assertEqual(list(status), ["job_id", "document_id", "title", "state", "step", "step_no", "steps",
                                        "percent", "detail", "started_at", "elapsed_s", "report", "error",
                                        "openai_cost"])
        self.assertEqual(status["started_at"], "2026-12-14T15:06:01Z")
        self.assertEqual(status["elapsed_s"], 31)
        self.assertNotIn("/tmp", repr(status))
        self.assertNotIn("path", repr(status))

    def test_openai_cost_comes_from_the_finished_report(self):
        cost = {"tokens": 366411, "cost_usd": 0.0476}
        self.assertEqual(upload_jobs.public_status({"report": {"openai_cost": cost}})["openai_cost"], cost)
        self.assertIsNone(upload_jobs.public_status({"state": "running", "report": None})["openai_cost"])

    def test_queued_has_no_start(self):
        status = upload_jobs.public_status({"job_id": "u_1", "document_id": "1", "state": "queued"})
        self.assertIsNone(status["started_at"])
        self.assertIsNone(status["elapsed_s"])
        self.assertEqual(status["steps"], len(STEPS))
        self.assertEqual(status["percent"], 0)


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((" ".join(sql.split()), params))
        self._result = self.conn.results.pop(0) if self.conn.results else None

    def fetchone(self):
        return self._result


class FakeConn:
    def __init__(self, results):
        self.results = list(results)
        self.executed = []

    def cursor(self, cursor_factory=None):
        return FakeCursor(self)


def _fake_get_conn(conn):
    @contextlib.contextmanager
    def get_conn():
        yield conn
    return get_conn


class JobsSqlTest(unittest.TestCase):
    """The SQL-level helpers, against a fake connection (never the real database)."""

    def test_new_job_id(self):
        job_id = upload_jobs.new_job_id("91966")
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        self.assertRegex(job_id, rf"^u_{day}_91966_[0-9a-f]{{4}}$")

    def test_create_job_locks_book_and_waits_behind_active(self):
        conn = FakeConn([None, {"job_id": "u_1_91966_aaaa"}, {"job_id": "u_2_91966_bbbb", "state": "queued"}])
        with mock.patch.object(db, "get_conn", _fake_get_conn(conn)):
            row = upload_jobs.create_job("u_2_91966_bbbb", "91966", [{"name": "a.txt"}], True)
        self.assertEqual(row["job_id"], "u_2_91966_bbbb")
        lock_sql, lock_params = conn.executed[0]
        self.assertIn("pg_advisory_xact_lock(hashtext(%s))", lock_sql)
        self.assertEqual(lock_params, ("alwaraq_upload:91966",))
        insert_sql, params = conn.executed[2]
        self.assertTrue(insert_sql.startswith("INSERT INTO alwaraq_upload_jobs"))
        self.assertEqual(params[2], "waiting for job u_1_91966_aaaa")
        self.assertTrue(params[3])
        self.assertEqual(params[4].adapted, [{"name": "a.txt"}])

    def test_create_or_get_returns_active(self):
        conn = FakeConn([None, {"job_id": "u_1_91966_aaaa", "state": "running"}])
        with mock.patch.object(db, "get_conn", _fake_get_conn(conn)):
            row, created = upload_jobs.create_or_get("91966")
        self.assertFalse(created)
        self.assertEqual(row["job_id"], "u_1_91966_aaaa")
        self.assertEqual(len(conn.executed), 2)   # lock + lookup, no insert

    def test_create_or_get_creates(self):
        conn = FakeConn([None, None, {"job_id": "u_new", "state": "queued"}])
        with mock.patch.object(db, "get_conn", _fake_get_conn(conn)):
            row, created = upload_jobs.create_or_get("91966", dry_run=False)
        self.assertTrue(created)
        self.assertIn("pg_advisory_xact_lock", conn.executed[0][0])
        self.assertIsNone(conn.executed[2][1][2])   # no "waiting for" detail

    def test_claim_next_sql(self):
        conn = FakeConn([None, {"job_id": "u_1", "state": "running"}])
        with mock.patch.object(db, "get_conn", _fake_get_conn(conn)):
            row = upload_jobs.claim_next()
        self.assertEqual(row["state"], "running")
        sql = conn.executed[1][0]
        self.assertIn("FOR UPDATE SKIP LOCKED", sql)
        self.assertIn("r.state = 'running'", sql)
        self.assertIn("ORDER BY j.created_at", sql)

    def test_progress_computes_step_no(self):
        with mock.patch.object(db, "execute", return_value=1) as ex:
            upload_jobs.progress("u_1", "embed", 72, "embedding 124/172 chunks")
        sql, params = ex.call_args.args
        self.assertIn("UPDATE alwaraq_upload_jobs SET step = %s, step_no = %s, steps = %s", sql)
        self.assertEqual(params, ("embed", STEPS.index("embed") + 1, len(STEPS), 72, "embedding 124/172 chunks", "u_1"))
        self.assertEqual(params[1], 7)
        with mock.patch.object(db, "execute", return_value=1) as ex:
            upload_jobs.progress("u_1", "intake", 150)
        self.assertEqual(ex.call_args.args[1][1:4], (1, len(STEPS), 100))

    def test_update_whitelist_and_json(self):
        with mock.patch.object(db, "execute", return_value=1) as ex:
            upload_jobs.update("u_1", title="T", report={"a": 1})
        sql, params = ex.call_args.args
        self.assertIn("title = %s", sql)
        self.assertIn("updated_at = NOW()", sql)
        self.assertEqual(params[0], "T")
        self.assertEqual(params[1].adapted, {"a": 1})
        self.assertEqual(params[-1], "u_1")
        with self.assertRaises(ValueError):
            upload_jobs.update("u_1", created_at="x")
        with self.assertRaises(ValueError):
            upload_jobs.update("u_1", **{"state = 'done'; --": 1})

    def test_finish(self):
        with mock.patch.object(db, "execute", return_value=1) as ex:
            upload_jobs.finish("u_1", "done", report={"ok": True}, chunk_count=172)
        sql, params = ex.call_args.args
        self.assertIn("finished_at = NOW()", sql)
        self.assertIn("percent = %s", sql)
        self.assertIn("chunk_count = %s", sql)
        with self.assertRaises(ValueError):
            upload_jobs.finish("u_1", "running")

    def test_mark_interrupted(self):
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.object(upload_jobs, "UPLOAD_DIR", tmp), \
                    mock.patch.object(db, "fetch_all", return_value=[{"job_id": "u_a"}, {"job_id": "u_b"}]) as fa:
                os.makedirs(os.path.join(tmp, "u_a", "files"))
                os.makedirs(os.path.join(tmp, "u_keep"))
                self.assertEqual(upload_jobs.mark_interrupted(), 2)
                self.assertEqual(os.listdir(tmp), ["u_keep"])
            sql, params = fa.call_args.args
            self.assertIn("SET state = 'failed'", sql)
            self.assertIn("WHERE state = 'running'", sql)
            self.assertEqual(params, ("The server restarted during the upload; start it again.",))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_job_dir_rejects_traversal(self):
        for bad in ("../x", "a/b", "", "u_1/.."):
            with self.assertRaises(ValueError):
                upload_jobs.job_dir(bad)
        upload_jobs.remove_job_dir("../../etc")   # never raises, removes nothing

    def test_ensure_table_runs_once(self):
        with mock.patch.object(upload_jobs, "_table_ready", False), \
                mock.patch.object(db, "execute", return_value=0) as ex:
            upload_jobs.ensure_table()
            upload_jobs.ensure_table()
        self.assertEqual(ex.call_count, 1)
        sql = ex.call_args.args[0]
        self.assertIn("CREATE TABLE IF NOT EXISTS alwaraq_upload_jobs", sql)
        self.assertIn("WHERE state IN ('queued', 'running')", sql)
        self.assertNotIn("DROP TABLE", sql)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="upload_v2_runner_")
        self.jobs = FakeJobs()
        self.run_job = mock.Mock()
        fake_ingest = types.ModuleType(INGEST_MODULE)
        fake_ingest.run_job = self.run_job
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(mock.patch.object(upload_jobs, "UPLOAD_DIR", self.tmp))
        self._stack.enter_context(mock.patch.dict(sys.modules, {INGEST_MODULE: fake_ingest}))
        self._stack.enter_context(mock.patch.object(alwaraq_lib, "ingest", fake_ingest, create=True))
        self._stack.enter_context(mock.patch.object(upload_jobs, "_table_ready", True))
        self._stack.enter_context(mock.patch.object(upload_jobs, "_interrupted_checked", True))
        self._stack.enter_context(mock.patch.object(upload_jobs, "ERROR_BACKOFF_S", 0.01))
        self._stack.enter_context(mock.patch.dict(os.environ, {"ALWARAQ_KEEP_UPLOAD_FILES": "0"}))
        for p in self.jobs.patches():
            self._stack.enter_context(p)

    def tearDown(self):
        upload_jobs.stop_runner()
        self._stack.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _queued(self, document_id="91966"):
        job = self.jobs.create_or_get(document_id)[0]
        os.makedirs(os.path.join(self.tmp, job["job_id"], "files"))
        return job["job_id"]

    def _wait(self, cond, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def test_runs_job_and_removes_folder(self):
        def run_job(job):
            self.assertEqual(job["state"], "running")
            self.jobs.finish(job["job_id"], "done", report={"ok": 1})
        self.run_job.side_effect = run_job
        job_id = self._queued()
        upload_jobs._run_one(self.jobs.claim_next())
        self.assertEqual(self.jobs.rows[job_id]["state"], "done")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, job_id)))

    def test_ingest_error_failed_with_message(self):
        self.run_job.side_effect = IngestError("Book 12345 is not on Alwaraq")
        job_id = self._queued("12345")
        upload_jobs._run_one(self.jobs.claim_next())
        row = self.jobs.rows[job_id]
        self.assertEqual((row["state"], row["error"]), ("failed", "Book 12345 is not on Alwaraq"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, job_id)))

    def test_other_exception_generic_message(self):
        self.run_job.side_effect = KeyError("secret internals")
        job_id = self._queued()
        with self.assertLogs(upload_jobs.log, "ERROR"):
            upload_jobs._run_one(self.jobs.claim_next())
        row = self.jobs.rows[job_id]
        self.assertEqual(row["state"], "failed")
        self.assertEqual(row["error"], "Internal error while adding the book; see the server log")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, job_id)))

    def test_job_left_running_is_failed(self):
        job_id = self._queued()
        with self.assertLogs(upload_jobs.log, "ERROR"):
            upload_jobs._run_one(self.jobs.claim_next())
        self.assertEqual(self.jobs.rows[job_id]["state"], "failed")

    def test_keep_files_env(self):
        self.run_job.side_effect = lambda job: self.jobs.finish(job["job_id"], "unchanged")
        job_id = self._queued()
        with mock.patch.dict(os.environ, {"ALWARAQ_KEEP_UPLOAD_FILES": "1"}):
            upload_jobs._run_one(self.jobs.claim_next())
        self.assertTrue(os.path.exists(os.path.join(self.tmp, job_id)))

    def test_loop_claims_and_survives_errors(self):
        done = []

        def run_job(job):
            if job["document_id"] == "1":
                raise RuntimeError("boom")
            self.jobs.finish(job["job_id"], "done")
            done.append(job["job_id"])

        self.run_job.side_effect = run_job
        real_claim = self.jobs.claim_next
        calls = {"n": 0}

        def flaky_claim():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("db down")
            return real_claim()

        first = self._queued("1")
        second = self._queued("2")
        with mock.patch.object(upload_jobs, "claim_next", flaky_claim), \
                self.assertLogs(upload_jobs.log, "ERROR") as logs:
            upload_jobs.start_runner()
            self.assertTrue(self._wait(lambda: done == [second]))
            # a job queued later is picked up after wake()
            third = self._queued("3")
            upload_jobs.wake()
            self.assertTrue(self._wait(lambda: done == [second, third]))
            upload_jobs.stop_runner()
        self.assertEqual(self.jobs.rows[first]["state"], "failed")
        self.assertEqual(self.jobs.rows[first]["error"], upload_jobs.INTERNAL_ERROR)
        self.assertTrue(any("db down" in line for line in logs.output))
        self.assertEqual(os.listdir(self.tmp), [])

    def test_loop_retries_ensure_table(self):
        attempts = []

        def ensure():
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("db down")
            upload_jobs._table_ready = True

        with mock.patch.object(upload_jobs, "_table_ready", False), \
                mock.patch.object(upload_jobs, "ensure_table", ensure), \
                self.assertLogs(upload_jobs.log, "ERROR"):
            job_id = self._queued()
            self.run_job.side_effect = lambda job: self.jobs.finish(job["job_id"], "done")
            upload_jobs.start_runner()
            self.assertTrue(self._wait(lambda: self.jobs.rows[job_id]["state"] == "done"))
            upload_jobs.stop_runner()
        self.assertEqual(len(attempts), 3)


if __name__ == "__main__":
    unittest.main()
