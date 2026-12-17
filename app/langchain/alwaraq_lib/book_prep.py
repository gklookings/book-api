"""
"Preparing" a book for the voice search, after its chunks are saved:

    keywords      alwaraq_chunk_text, written with the chunks (nothing to do here)
    windows       local-model vectors of the whole of each chunk (chunk_windows.py)
    openai        OpenAI text-embedding-3-large pieces of each chunk (chunk_pieces.py)

Used by the v2 upload (ingest.finish: every new or re-uploaded book) and by the
upload status link (status()). Text already prepared is never embedded or paid
for again: a chunk keeps its vectors, and after a re-upload unchanged text gets
a copy of its old vectors.

Switches (env):
    ALWARAQ_UPLOAD_WINDOWS  all (default) | existing (only books that had windows) | off
    ALWARAQ_UPLOAD_PIECES   all (default) | existing | off   (needs OPENAI_API_KEY)
"""

import os
import threading
from pathlib import Path

from app.langchain.alwaraq_lib import chunk_pieces, chunk_windows

PARTS = ("windows", "openai")
_TABLE = {"windows": chunk_windows.TABLE, "openai": chunk_pieces.TABLE}
_ENV = {"windows": "ALWARAQ_UPLOAD_WINDOWS", "openai": "ALWARAQ_UPLOAD_PIECES"}
_MIGRATIONS = [Path(__file__).resolve().parents[3] / "migrations" / name
               for name in ("012_alwaraq_chunk_windows.sql", "013_alwaraq_chunk_pieces.sql")]
_tables_ready = False
_tables_lock = threading.Lock()


def ensure_tables() -> None:
    """Create the windows and pieces tables if missing (CREATE ... IF NOT EXISTS), once per process."""
    global _tables_ready
    if _tables_ready:
        return
    from app.langchain.alwaraq_lib import db

    with _tables_lock:
        if _tables_ready:
            return
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                for path in _MIGRATIONS:
                    cur.execute(path.read_text(encoding="utf-8"))
        _tables_ready = True


def policy(part: str) -> str:
    value = os.getenv(_ENV[part], "all").strip().lower()
    return value if value in ("all", "existing", "off") else "all"


def snapshot(document_id: str) -> dict:
    """
    Before a re-upload replaces the chunks: for each part, whether the book had
    it and {md5 of chunk text: chunk id} of the text that has it (for reuse).
    """
    out = {}
    for part in PARTS:
        if policy(part) == "off":
            out[part] = {"had": False, "reuse": {}}
            continue
        out[part] = {
            "had": chunk_windows.has_windows(document_id, _TABLE[part]),
            "reuse": chunk_windows.snapshot(document_id, _TABLE[part]),
        }
    return out


def wanted(part: str, had: bool) -> tuple[bool, str | None]:
    """(run it?, why not) for one part under its switch."""
    p = policy(part)
    if p == "off":
        return False, "switched off"
    if p == "existing" and not had:
        return False, "only books that already had it (ALWARAQ_UPLOAD_* = existing)"
    if part == "openai" and not chunk_pieces.api_key():
        return False, "OPENAI_API_KEY is not set"
    return True, None


def status(document_id: str, job_state: str | None = None) -> dict:
    """
    The book's preparation as stored now: chunks, keyword rows, and how many
    chunks have windows / OpenAI pieces. `state`:
        preparing     an upload job for the book is queued or running
        ready         every chunk has keywords, windows and OpenAI pieces
        partial       some of it is missing (e.g. a run stopped, or a part switched off)
        not_prepared  the book has chunks but no windows and no pieces
        no_book       no chunks in `books`
    """
    from app.langchain.alwaraq_lib import db

    row = db.fetch_one(
        """
        SELECT (SELECT COUNT(*) FROM books WHERE bookid = %(b)s) AS chunks,
               (SELECT COUNT(*) FROM alwaraq_chunk_text WHERE bookid = %(b)s) AS keyword_rows
        """,
        {"b": document_id},
    ) or {}
    chunks = int(row.get("chunks") or 0)
    keyword_rows = int(row.get("keyword_rows") or 0)
    covered = {part: chunk_windows.coverage(document_id, _TABLE[part]) if chunks else 0 for part in PARTS}

    def part(n: int) -> dict:
        return {"chunks_done": n, "percent": round(100.0 * n / chunks, 1) if chunks else 0.0,
                "complete": bool(chunks) and n >= chunks}

    out = {
        "chunks": chunks,
        "keywords": part(min(keyword_rows, chunks)),
        "windows": part(covered["windows"]),
        "openai": {**part(covered["openai"]), "model": f"{chunk_pieces.MODEL}:{chunk_pieces.DIMS}"},
    }
    if job_state in ("queued", "running"):
        state = "preparing"
    elif not chunks:
        state = "no_book"
    elif all(out[p]["complete"] for p in ("keywords", "windows", "openai")):
        state = "ready"
    elif not covered["windows"] and not covered["openai"]:
        state = "not_prepared"
    else:
        state = "partial"
    return {"state": state, **out}
