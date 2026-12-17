"""
v2 book upload jobs (chromadbUploadPlan.md §4, §5.1, §6.2).

    table   alwaraq_upload_jobs (migrations/011_upload_jobs.sql): one row per job,
            also the per-book lock (one job per book runs at a time)
    files   extra uploaded files live in UPLOAD_DIR/<job_id>/files/ and are deleted
            when the job ends; the row keeps their names, sizes and sha256
    runner  one daemon thread in the API process: claims the oldest queued job and
            hands it to ingest.run_job, which sets progress and finishes the job

Only `db` is used for the database, so `progress` can be called from the worker
process as well.
"""

import logging
import os
import re
import secrets
import shutil
import threading
import time
from datetime import datetime, timezone

import psycopg2.extras

from app.langchain.alwaraq_lib import db
from app.langchain.alwaraq_lib.ingest_types import STEPS, IngestError

log = logging.getLogger(__name__)

UPLOAD_DIR = os.getenv("ALWARAQ_UPLOAD_DIR", "/tmp/alwaraq_uploads")

STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_UNCHANGED = "unchanged"
STATE_FAILED = "failed"
ACTIVE_STATES = (STATE_QUEUED, STATE_RUNNING)
FINISHED_STATES = (STATE_DONE, STATE_UNCHANGED, STATE_FAILED)
_FINISHED_DETAIL = {
    STATE_DONE: "finished",
    STATE_UNCHANGED: "nothing to do: the book is already stored with this text",
    STATE_FAILED: "stopped: see error",
}

INTERRUPTED_ERROR = "The server restarted during the upload; start it again."
INTERNAL_ERROR = "Internal error while adding the book; see the server log"

IDLE_WAIT_S = 2.0          # how long the runner sleeps when nothing is queued (wake() cuts it short)
ERROR_BACKOFF_S = 5.0      # pause after a database error in the runner loop

_MIGRATION = os.path.join(os.path.dirname(__file__), "..", "..", "..", "migrations", "011_upload_jobs.sql")

# Columns `update` / `finish` may set. JSONB columns are wrapped with psycopg2 Json.
_UPDATABLE = {
    "state", "step", "step_no", "steps", "percent", "detail", "title", "dry_run", "files",
    "text_hash", "chunk_count", "chunk_id_min", "chunk_id_max", "report", "error",
    "started_at", "finished_at",
}
_JSONB = {"files", "report"}

_JOB_ID_RE = re.compile(r"[A-Za-z0-9_]+")


# ---------------------------------------------------------------- table

_table_ready = False
_table_lock = threading.Lock()


def _table_sql() -> str:
    with open(_MIGRATION, encoding="utf-8") as f:
        return "\n".join(line for line in f if not line.lstrip().startswith("--"))


def ensure_table() -> None:
    """Create the jobs table and its indexes if missing. Runs the SQL once per process."""
    global _table_ready
    if _table_ready:
        return
    with _table_lock:
        if _table_ready:
            return
        db.execute(_table_sql())
        _table_ready = True


# ---------------------------------------------------------------- job folder

def job_dir(job_id: str) -> str:
    if not job_id or not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError(f"Bad job id: {job_id!r}")
    return os.path.join(UPLOAD_DIR, job_id)


def remove_job_dir(job_id: str) -> None:
    """Delete the job's folder (extra files, downloads). Never raises."""
    try:
        shutil.rmtree(job_dir(job_id), ignore_errors=True)
    except Exception:
        log.exception("could not remove the folder of upload job %s", job_id)


# ---------------------------------------------------------------- jobs

def new_job_id(document_id: str) -> str:
    """u_<UTC date>_<book>_<4 hex>, e.g. u_20261215_91966_3f2a."""
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"u_{day}_{document_id}_{secrets.token_hex(2)}"


def _lock_book(cur, document_id: str) -> None:
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("alwaraq_upload:" + str(document_id),))


def _active_job(cur, document_id: str) -> dict | None:
    """The newest queued/running job of the book (the one a new job waits behind)."""
    cur.execute(
        "SELECT * FROM alwaraq_upload_jobs WHERE document_id = %s AND state IN ('queued', 'running') "
        "ORDER BY created_at DESC LIMIT 1",
        (str(document_id),),
    )
    row = cur.fetchone()
    return dict(row) if row else None


def _insert(cur, job_id: str, document_id: str, files: list, dry_run: bool, detail: str | None) -> dict | None:
    cur.execute(
        "INSERT INTO alwaraq_upload_jobs (job_id, document_id, state, percent, detail, dry_run, files, steps) "
        "VALUES (%s, %s, 'queued', 0, %s, %s, %s, %s) ON CONFLICT (job_id) DO NOTHING RETURNING *",
        (job_id, str(document_id), detail, bool(dry_run), psycopg2.extras.Json(list(files or [])), len(STEPS)),
    )
    row = cur.fetchone()
    return dict(row) if row else None


def create_job(job_id: str, document_id: str, files: list, dry_run: bool = False) -> dict:
    """Queue a job (used when files come with the request). If the book already has an
    active job, the new one waits behind it: detail = "waiting for job <id>"."""
    with db.get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            _lock_book(cur, document_id)
            active = _active_job(cur, document_id)
            detail = f"waiting for job {active['job_id']}" if active else None
            row = _insert(cur, job_id, document_id, files, dry_run, detail)
            if row is None:
                raise ValueError(f"Upload job {job_id} already exists")
            return row


def create_or_get(document_id: str, dry_run: bool = False) -> tuple[dict, bool]:
    """Without files: the book's queued/running job if there is one (created=False),
    else a new queued job (created=True)."""
    with db.get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            _lock_book(cur, document_id)
            active = _active_job(cur, document_id)
            if active:
                return active, False
            for _ in range(5):
                row = _insert(cur, new_job_id(document_id), document_id, [], dry_run, None)
                if row:
                    return row, True
            raise RuntimeError("Could not pick a free upload job id")


def get(job_id: str) -> dict | None:
    return db.fetch_one("SELECT * FROM alwaraq_upload_jobs WHERE job_id = %s", (job_id,))


def latest(document_id: str) -> dict | None:
    return db.fetch_one(
        "SELECT * FROM alwaraq_upload_jobs WHERE document_id = %s ORDER BY created_at DESC LIMIT 1",
        (str(document_id),),
    )


def last_finished(document_id: str) -> dict | None:
    """The book's latest job that ended done or unchanged."""
    return db.fetch_one(
        "SELECT * FROM alwaraq_upload_jobs WHERE document_id = %s AND state IN ('done', 'unchanged') "
        "ORDER BY finished_at DESC NULLS LAST LIMIT 1",
        (str(document_id),),
    )


def _set_clause(fields: dict) -> tuple[list[str], list]:
    unknown = set(fields) - _UPDATABLE
    if unknown:
        raise ValueError(f"Not an upload job column: {', '.join(sorted(unknown))}")
    parts, params = [], []
    for name, value in fields.items():
        parts.append(f"{name} = %s")
        params.append(psycopg2.extras.Json(value) if name in _JSONB and value is not None else value)
    return parts, params


def update(job_id: str, **fields) -> int:
    """Set whitelisted columns (and updated_at). Returns the number of rows changed."""
    parts, params = _set_clause(fields)
    parts.append("updated_at = NOW()")
    return db.execute(
        f"UPDATE alwaraq_upload_jobs SET {', '.join(parts)} WHERE job_id = %s",
        (*params, job_id),
    )


def progress(job_id: str, step: str, percent: int, detail: str | None = None) -> int:
    """Shown on the status link. One cheap UPDATE; safe to call from the worker process."""
    step_no = STEPS.index(step) + 1 if step in STEPS else None
    percent = max(0, min(100, int(percent or 0)))
    return db.execute(
        "UPDATE alwaraq_upload_jobs SET step = %s, step_no = %s, steps = %s, percent = %s, detail = %s, "
        "updated_at = NOW() WHERE job_id = %s",
        (step, step_no, len(STEPS), percent, detail, job_id),
    )


def finish(job_id: str, state: str, report=None, error: str | None = None, **fields) -> int:
    """End the job: done, unchanged or failed."""
    if state not in FINISHED_STATES:
        raise ValueError(f"Not a finished state: {state}")
    values = {"state": state, "report": report, "error": error, **fields}
    # The last progress line ("cutting the text into chunks", ...) must not outlive the job.
    values.setdefault("detail", _FINISHED_DETAIL[state])
    if state in (STATE_DONE, STATE_UNCHANGED):
        values.setdefault("percent", 100)
    parts, params = _set_clause(values)
    parts += ["finished_at = NOW()", "updated_at = NOW()"]
    return db.execute(
        f"UPDATE alwaraq_upload_jobs SET {', '.join(parts)} WHERE job_id = %s",
        (*params, job_id),
    )


def claim_next() -> dict | None:
    """Atomically move the oldest queued job to running, skipping books that already
    have a running job. Claims are serialised with an advisory lock so two runners
    (e.g. two API processes) never start two jobs of the same book."""
    with db.get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('alwaraq_upload:claim'))")
            cur.execute(
                """
                UPDATE alwaraq_upload_jobs
                   SET state = 'running', started_at = NOW(), updated_at = NOW(), detail = NULL
                 WHERE job_id = (
                        SELECT j.job_id FROM alwaraq_upload_jobs j
                         WHERE j.state = 'queued'
                           AND NOT EXISTS (
                                SELECT 1 FROM alwaraq_upload_jobs r
                                 WHERE r.document_id = j.document_id AND r.state = 'running')
                         ORDER BY j.created_at, j.job_id
                         LIMIT 1
                         FOR UPDATE SKIP LOCKED)
                   AND state = 'queued'
                RETURNING *
                """
            )
            row = cur.fetchone()
            return dict(row) if row else None


def claim(job_id: str) -> dict | None:
    """Move this one queued job to running (for scripts that run a job themselves).
    None if it is no longer queued (e.g. a server runner took it) or its book has a running job."""
    with db.get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('alwaraq_upload:claim'))")
            cur.execute(
                """
                UPDATE alwaraq_upload_jobs j
                   SET state = 'running', started_at = NOW(), updated_at = NOW(), detail = NULL
                 WHERE j.job_id = %s AND j.state = 'queued'
                   AND NOT EXISTS (
                        SELECT 1 FROM alwaraq_upload_jobs r
                         WHERE r.document_id = j.document_id AND r.state = 'running')
                RETURNING *
                """,
                (job_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else None


_interrupted_checked = False


def mark_interrupted() -> int:
    """At start-up: jobs left running by a previous server are failed, their folders removed."""
    global _interrupted_checked
    rows = db.fetch_all(
        "UPDATE alwaraq_upload_jobs SET state = 'failed', error = %s, finished_at = NOW(), updated_at = NOW() "
        "WHERE state = 'running' RETURNING job_id",
        (INTERRUPTED_ERROR,),
    )
    for r in rows:
        remove_job_dir(r["job_id"])
    _interrupted_checked = True
    return len(rows)


# ---------------------------------------------------------------- status link

def _utc(value) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def public_status(job: dict) -> dict:
    """The §4.2 status shape. Ids, steps and numbers only: no file paths, no book text."""
    started = _utc(job.get("started_at"))
    finished = _utc(job.get("finished_at"))
    elapsed = None
    if started:
        elapsed = max(0, int(((finished or datetime.now(timezone.utc)) - started).total_seconds()))
    return {
        "job_id": job.get("job_id"),
        "document_id": job.get("document_id"),
        "title": job.get("title"),
        "state": job.get("state"),
        "step": job.get("step"),
        "step_no": job.get("step_no"),
        "steps": job.get("steps") or len(STEPS),
        "percent": job.get("percent") or 0,
        "detail": job.get("detail"),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ") if started else None,
        "elapsed_s": elapsed,
        "report": job.get("report"),
        "error": job.get("error"),
        # What the upload spent on OpenAI (or, for a dry run, would spend); set when the job finishes.
        "openai_cost": (job.get("report") or {}).get("openai_cost") if isinstance(job.get("report"), dict) else None,
    }


# ---------------------------------------------------------------- runner

_runner_thread: threading.Thread | None = None
_runner_lock = threading.Lock()
_stop = threading.Event()
_wake = threading.Event()


def wake() -> None:
    """Tell the runner a job was queued, so it does not wait for its next poll."""
    _wake.set()


def start_runner() -> None:
    global _runner_thread
    with _runner_lock:
        if _runner_thread is not None and _runner_thread.is_alive():
            return
        _stop.clear()
        _runner_thread = threading.Thread(target=_loop, name="alwaraq-upload-runner", daemon=True)
        _runner_thread.start()


def stop_runner(timeout: float = 5.0) -> None:
    """Ask the runner to stop after the current job; waits up to `timeout` seconds."""
    global _runner_thread
    _stop.set()
    _wake.set()
    thread = _runner_thread
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout)
    _runner_thread = None


def _keep_files() -> bool:
    return os.getenv("ALWARAQ_KEEP_UPLOAD_FILES") == "1"


def _safe_finish(job_id: str, state: str, error: str) -> None:
    for attempt in range(3):
        try:
            finish(job_id, state, error=error)
            return
        except Exception:
            log.exception("could not mark upload job %s %s (attempt %d)", job_id, state, attempt + 1)
            if _stop.wait(ERROR_BACKOFF_S):
                return


def _run_one(job: dict) -> None:
    job_id = job["job_id"]
    try:
        from app.langchain.alwaraq_lib import ingest
        ingest.run_job(job)
    except IngestError as e:
        _safe_finish(job_id, STATE_FAILED, str(e))
    except Exception:
        log.exception("upload job %s (book %s) crashed", job_id, job.get("document_id"))
        _safe_finish(job_id, STATE_FAILED, INTERNAL_ERROR)
    else:
        # run_job finishes the job itself; never leave one stuck in "running".
        try:
            row = get(job_id)
            if row and row.get("state") in ACTIVE_STATES:
                log.error("upload job %s returned without finishing", job_id)
                _safe_finish(job_id, STATE_FAILED, INTERNAL_ERROR)
        except Exception:
            log.exception("could not read upload job %s after it ran", job_id)
    finally:
        if not _keep_files():
            remove_job_dir(job_id)


def _prepare() -> None:
    """Retried by the loop until it succeeds (e.g. the DB was down at start-up)."""
    if not _table_ready:
        ensure_table()
    if not _interrupted_checked:
        mark_interrupted()


def _loop() -> None:
    while not _stop.is_set():
        try:
            _prepare()
            _wake.clear()
            job = claim_next()
        except Exception:
            log.exception("upload runner: database error; retrying in %ss", ERROR_BACKOFF_S)
            _stop.wait(ERROR_BACKOFF_S)
            continue
        if job is None:
            _wake.wait(IDLE_WAIT_S)
            continue
        try:
            _run_one(job)
        except BaseException:  # the loop must never die
            log.exception("upload runner: unexpected error after job %s", job.get("job_id"))
            time.sleep(1)
