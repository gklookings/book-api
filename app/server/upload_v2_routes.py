"""
v2 book upload (/chromadb/v2/*), chromadbUploadPlan.md §4.

The route only checks the request, saves any extra files to the job folder and
creates the job (or returns the book's active one). The work runs in the
background runner (upload_jobs). Nothing blocking runs on the event loop.
v1 (/chromadb/upload in api.py) is separate and unchanged.
"""

import hashlib
import importlib
import logging
import os
import re

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from app.langchain.alwaraq_lib import upload_jobs

log = logging.getLogger(__name__)

router = APIRouter(prefix="/chromadb/v2", tags=["upload-v2"])

MAX_FILE_BYTES = 300 * 1024 * 1024
PIECE_BYTES = 1024 * 1024
HEAD_BYTES = 4096

BAD_ID = "document_id must be an Alwaraq book ID (digits)"
TOO_LARGE = "file is larger than 300 MB"
CREATE_FAILED = "could not create the upload job; try again"

_DIGITS = re.compile(r"[0-9]+")
_UNSAFE = re.compile(r"[^\w.\-]+")


class _TooLarge(Exception):
    pass


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _check_upload_type(filename: str, head: bytes) -> str | None:
    """ingest_sources.check_upload_type: an error message, or None when the file is accepted."""
    ingest_sources = importlib.import_module("app.langchain.alwaraq_lib.ingest_sources")
    return ingest_sources.check_upload_type(filename, head)


def _display_name(filename: str | None) -> str:
    return os.path.basename((filename or "").replace("\\", "/")).strip() or "file"


def _safe_name(filename: str, used: set) -> str:
    """A file-system safe, unique name that keeps the extension (letters of any script are kept)."""
    name = _UNSAFE.sub("_", _display_name(filename)).lstrip(".") or "file"
    stem, ext = os.path.splitext(name)
    stem, ext = (stem or "file")[:100], ext[:16]
    candidate, n = stem + ext, 2
    while candidate.lower() in used:
        candidate, n = f"{stem}-{n}{ext}", n + 1
    used.add(candidate.lower())
    return candidate


def _save_files(job_id: str, uploads: list[UploadFile]) -> list[dict]:
    """Copy the uploads to <job folder>/files in 1 MB pieces; sha256 and size of each."""
    folder = os.path.join(upload_jobs.job_dir(job_id), "files")
    os.makedirs(folder, exist_ok=True)
    saved, used = [], set()
    for up in uploads:
        path = os.path.join(folder, _safe_name(up.filename, used))
        digest, size = hashlib.sha256(), 0
        up.file.seek(0)
        with open(path, "wb") as out:
            while True:
                piece = up.file.read(PIECE_BYTES)
                if not piece:
                    break
                size += len(piece)
                if size > MAX_FILE_BYTES:
                    raise _TooLarge()
                digest.update(piece)
                out.write(piece)
        saved.append({"name": _display_name(up.filename), "path": path, "size": size, "sha256": digest.hexdigest()})
    return saved


def _reply(job: dict) -> dict:
    return {
        "job_id": job["job_id"],
        "document_id": job["document_id"],
        "state": job["state"],
        "detail": job.get("detail"),
        "status_url": f"/chromadb/v2/upload/status?job_id={job['job_id']}",
    }


async def _read_request(request: Request):
    """(document_id, dry_run, uploads, form) from multipart/form-data or a JSON body."""
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form()
        uploads = [
            f for f in form.getlist("file")
            if isinstance(f, UploadFile) and (f.filename or (f.size or 0) > 0)
        ]
        return form.get("document_id"), _truthy(form.get("dry_run")), uploads, form
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict):
        return None, False, [], None
    return body.get("document_id"), _truthy(body.get("dry_run")), [], None


def _clean_id(value) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    return text if _DIGITS.fullmatch(text) else None


@router.post("/upload")
async def upload(request: Request):
    form = None
    try:
        raw_id, dry_run, uploads, form = await _read_request(request)
        document_id = _clean_id(raw_id)
        if document_id is None:
            return _error(400, BAD_ID)

        for up in uploads:
            head = await up.read(HEAD_BYTES)
            await up.seek(0)
            message = await run_in_threadpool(_check_upload_type, _display_name(up.filename), head)
            if message:
                return _error(400, message)

        if uploads:
            job_id = upload_jobs.new_job_id(document_id)
            try:
                files = await run_in_threadpool(_save_files, job_id, uploads)
            except _TooLarge:
                await run_in_threadpool(upload_jobs.remove_job_dir, job_id)
                return _error(413, TOO_LARGE)
            except Exception:
                log.exception("could not save the files of upload job %s", job_id)
                await run_in_threadpool(upload_jobs.remove_job_dir, job_id)
                return _error(500, CREATE_FAILED)
            try:
                await run_in_threadpool(upload_jobs.ensure_table)
                job = await run_in_threadpool(upload_jobs.create_job, job_id, document_id, files, dry_run)
            except Exception:
                log.exception("could not create upload job %s", job_id)
                await run_in_threadpool(upload_jobs.remove_job_dir, job_id)
                return _error(500, CREATE_FAILED)
            created = True
        else:
            try:
                await run_in_threadpool(upload_jobs.ensure_table)
                job, created = await run_in_threadpool(upload_jobs.create_or_get, document_id, dry_run)
            except Exception:
                log.exception("could not create an upload job for book %s", document_id)
                return _error(500, CREATE_FAILED)

        upload_jobs.wake()
        return JSONResponse(_reply(job), status_code=202 if created else 200)
    finally:
        if form is not None:
            await form.close()


def _preparation(document_id: str, job_state: str | None) -> dict | None:
    """book_prep.status, or None when it cannot be read (the job status is still returned)."""
    from app.langchain.alwaraq_lib import book_prep

    try:
        return book_prep.status(document_id, job_state)
    except Exception:
        log.exception("could not read the preparation of book %s", document_id)
        return None


@router.get("/upload/status")
async def upload_status(job_id: str | None = None, document_id: str | None = None):
    """
    The job's progress (by job_id, or the book's latest job by document_id), plus
    `preparation`: the book's voice-search preparation as stored now (keywords,
    windows, OpenAI pieces; state preparing | ready | partial | not_prepared | no_book).
    A book never uploaded through v2 has no job: by document_id it still gets its
    `preparation`, with the job fields empty.
    """
    job_id = (job_id or "").strip()
    document_id = (document_id or "").strip()
    if not job_id and not document_id:
        return _error(400, "give job_id or document_id")
    if document_id and not job_id and _clean_id(document_id) is None:
        return _error(400, BAD_ID)
    try:
        await run_in_threadpool(upload_jobs.ensure_table)
        if job_id:
            job = await run_in_threadpool(upload_jobs.get, job_id)
        else:
            job = await run_in_threadpool(upload_jobs.latest, document_id)
    except Exception:
        log.exception("could not read the upload status (job_id=%s, document_id=%s)", job_id, document_id)
        return _error(500, "could not read the upload status; try again")
    if job is None and job_id:
        return _error(404, "no upload job found")
    if job is None:
        preparation = await run_in_threadpool(_preparation, document_id, None)
        if not preparation or preparation["state"] == "no_book":
            return _error(404, "no upload job found")
        status = {key: None for key in upload_jobs.public_status({})}
        status.update({"document_id": document_id, "preparation": preparation})
        return status
    status = upload_jobs.public_status(job)
    status["preparation"] = await run_in_threadpool(_preparation, str(job["document_id"]), job.get("state"))
    return status
