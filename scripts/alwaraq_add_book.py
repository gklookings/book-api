"""
Add (or re-add) one Alwaraq book from the command line, with the same v2 pipeline as
POST /chromadb/v2/upload (chromadbUploadPlan.md): the server's code path, run here
in this process.

The text comes from Alwaraq's all-pages API, the PDFs from the book's Alwaraq PDF
list; extra files that are not on alwaraq.net can be added with --file. The text and
the files are compared page by page and the cleaner text wins; page numbers always
follow the Alwaraq reader. Everything the library keeps per book is filled in (book
list, facts, keyword index, language, routing profile, card), cached summaries are
dropped, and the result is checked. No OpenAI call is made.

The job is recorded in alwaraq_upload_jobs like an upload, so the status link
(/chromadb/v2/upload/status?document_id=<id>) shows it too.

Usage (from the repo root, DB credentials in the environment / .env):
    PYTHONPATH=. venv/bin/python -m scripts.alwaraq_add_book 91966 --dry-run   # compare and report, write nothing
    PYTHONPATH=. venv/bin/python -m scripts.alwaraq_add_book 91966
    PYTHONPATH=. venv/bin/python -m scripts.alwaraq_add_book 91966 --file ../notes.docx

Note: a server that is running keeps its in-memory caches (catalogue up to 5 min,
book facts up to 1 h); uploads through the server refresh them at once.
"""

import argparse
import hashlib
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv(".env")

from app.langchain.alwaraq_lib import ingest, ingest_sources, upload_jobs  # noqa: E402
from app.langchain.alwaraq_lib.ingest_types import IngestError  # noqa: E402


def _file_entry(path: str) -> dict:
    path = os.path.abspath(path)
    with open(path, "rb") as f:
        head = f.read(4096)
    problem = ingest_sources.check_upload_type(os.path.basename(path), head)
    if problem:
        raise SystemExit(f"{path}: {problem}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return {"name": os.path.basename(path), "path": path, "size": os.path.getsize(path), "sha256": digest.hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("book_id")
    ap.add_argument("--file", action="append", default=[], help="an extra file not on alwaraq.net (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="compare and report only; write nothing to the books")
    args = ap.parse_args()
    book_id = args.book_id.strip()
    if not book_id.isdigit():
        raise SystemExit("book_id must be an Alwaraq book ID (digits)")
    files = [_file_entry(p) for p in args.file]

    upload_jobs.ensure_table()
    queued = upload_jobs.create_job(upload_jobs.new_job_id(book_id), book_id, files, args.dry_run)
    job = upload_jobs.claim(queued["job_id"])
    if not job:
        raise SystemExit(
            f"job {queued['job_id']} was not started here: this book already has an upload running, or the "
            f"server picked the job up. Follow it at /chromadb/v2/upload/status?job_id={queued['job_id']}"
        )
    print(f"job {job['job_id']}: book {book_id}{' (dry run)' if args.dry_run else ''}")
    try:
        ingest.run_job(job, in_process=True)
    except IngestError as e:
        upload_jobs.finish(job["job_id"], "failed", error=str(e))
    except BaseException as e:
        upload_jobs.finish(job["job_id"], "failed", error=f"stopped: {type(e).__name__}")
        raise
    finally:
        # Downloaded Alwaraq PDFs are used once (the --file paths are the caller's own and are left alone).
        if not upload_jobs._keep_files():
            upload_jobs.remove_job_dir(job["job_id"])
    status = upload_jobs.public_status(upload_jobs.get(job["job_id"]))
    print(json.dumps(status, ensure_ascii=False, indent=2, default=str))
    return 0 if status["state"] in ("done", "unchanged") else 1


if __name__ == "__main__":
    sys.exit(main())
