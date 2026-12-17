"""
The v2 book upload pipeline (chromadbUploadPlan.md §5–§6).

    run_job(job)    called by the upload_jobs runner thread in the API process.
      prepare()     steps 1–6 in a spawned worker process with no model loaded:
                    book details, Alwaraq text, PDFs and extra files, same-book check,
                    alignment, "cleaner source wins" merge, chunks, size check.
      finish()      steps 7–9 back in the API process: embedding with the model the
                    server already holds (no second copy), one write transaction,
                    book details / profile / card / caches, self-check, report.

No OpenAI call anywhere.
"""

import concurrent.futures
import contextlib
import hashlib
import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures.process import BrokenProcessPool

from app.langchain.alwaraq_lib import ingest_align, ingest_chunk, ingest_sources, upload_jobs
from app.langchain.alwaraq_lib.ingest_types import (
    KIND_UPLOAD,
    STEPS,
    IngestError,
)

log = logging.getLogger(__name__)

EMBED_BATCH = int(os.getenv("ALWARAQ_UPLOAD_EMBED_BATCH", "16"))
EMBED_PAUSE_S = float(os.getenv("ALWARAQ_UPLOAD_EMBED_PAUSE_S", "0.02"))  # lets waiting chat requests in
EMBED_TORCH_THREADS = int(os.getenv("ALWARAQ_UPLOAD_EMBED_THREADS", "1"))  # §6.2: leave a core for chat
QUICK_FAILURE_S = 30  # a worker that breaks this soon after starting is retried once
# Windows and OpenAI pieces after the chunks are saved: book_prep.py (ALWARAQ_UPLOAD_WINDOWS / _PIECES).

INSERT_BATCH = 500
REUSE_FETCH_BATCH = 500
SELF_CHECK_PAGES = 10
SELF_CHECK_PASS = 0.9
WRITE_TIMEOUT_MS = 900_000

# Share of the progress bar for each step (sums to 100).
# "prepare" embeds ~8 windows per chunk on one core: the longest step of a new book.
_STEP_WEIGHT = {"intake": 2, "alwaraq_text": 8, "files": 8, "compare": 6, "merge": 2, "chunk": 4,
                "embed": 15, "write": 6, "prepare": 46, "check": 3}
_STEP_START = {}
_acc = 0
for _s in STEPS:
    _STEP_START[_s] = _acc
    _acc += _STEP_WEIGHT[_s]


def _percent(step: str, fraction: float) -> int:
    fraction = min(max(fraction, 0.0), 1.0)
    return int(_STEP_START[step] + _STEP_WEIGHT[step] * fraction)


class _Progress:
    """Writes progress to the job row at most once a second (it is read by the status link)."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self._last = 0.0

    def __call__(self, step: str, fraction: float, detail: str, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last < 1.0:
            return
        self._last = now
        try:
            upload_jobs.progress(self.job_id, step, _percent(step, fraction), detail)
        except Exception as e:  # progress is a nicety; never fail a job for it
            print(f"[upload-v2] progress update failed: {e}")

    def sub(self, step: str):
        """A `progress(percent, detail)` callback for the helper modules."""
        return lambda percent, detail: self(step, (percent or 0) / 100.0, detail)


# ── Worker process ───────────────────────────────────────────────────────────

_pool = None
_pool_lock = threading.Lock()


def _child_init() -> None:
    try:
        os.nice(10)  # chat and voice get the CPU first
    except (AttributeError, OSError):
        pass
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _new_pool() -> concurrent.futures.ProcessPoolExecutor:
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_child_init)


def _reset_pool() -> None:
    """Close the running job's worker pool, if any (server shutdown)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def _prepare_in_worker(args: tuple, fn=None) -> dict:
    """Steps 1-6 in a fresh worker process of their own, closed when they end.

    Each job gets a new process, so its memory goes back to the server and no idle worker
    waits between jobs. (A pool kept between jobs with max_tasks_per_child=1 broke on the
    server, Python 3.11: the job after an idle gap failed at once with BrokenProcessPool.)
    A worker that breaks in its first seconds is retried once; a later break (e.g. out of
    memory on a huge book) is not, so the wait is not doubled.
    """
    global _pool
    for attempt in (1, 2):
        pool = _new_pool()
        with _pool_lock:
            _pool = pool
        started = time.monotonic()
        try:
            return pool.submit(fn or prepare, *args).result()
        except BrokenProcessPool:
            quick = time.monotonic() - started < QUICK_FAILURE_S
            log.warning("upload worker stopped (job %s, attempt %d, after %.0f s)",
                        args[0], attempt, time.monotonic() - started)
            if attempt == 2 or not quick:
                raise IngestError("The upload worker stopped unexpectedly (possibly out of memory); try again")
        finally:
            with _pool_lock:
                if _pool is pool:
                    _pool = None
            pool.shutdown(wait=False, cancel_futures=True)
    raise AssertionError("unreachable")


def shutdown() -> None:
    _reset_pool()


# ── Steps 1–6: prepare (worker process) ──────────────────────────────────────


def _alwaraq_report(w, merged) -> dict:
    with_text = sum(1 for t in w.pages.values() if t.strip())
    return {
        "name": ingest_align.W_NAME,
        "kind": "alwaraq_text",
        "pages": w.total_pages,
        "pages_with_text": with_text,
        "via": w.via,
        "seconds": round(w.seconds, 1),
        "fetched_one_by_one": len(w.fetched_per_page),
        "quality_avg": round(merged.quality[ingest_align.W_NAME], 3) if ingest_align.W_NAME in merged.quality else None,
        "pages_chosen": sum(1 for c in merged.choice.values() if c == ingest_align.W_NAME),
    }


def _source_report(source, alignment, merged) -> dict:
    entry = {
        "name": source.name,
        "kind": source.kind,
        "status": source.status,
        "pages": len(source.pages) if source.paginated else None,
        "size_bytes": source.size_bytes,
    }
    if source.note:
        entry["note"] = source.note
    if alignment is not None:
        entry.update({
            "verdict": alignment.verdict,
            "coverage": round(alignment.coverage, 3),
            "containment": round(alignment.containment, 3),
            "shingle_size": alignment.shingle_size,
            "words_left_out": alignment.words_left_out,
        })
    if source.name in merged.quality:
        entry["quality_avg"] = round(merged.quality[source.name], 3)
    entry["pages_chosen"] = sum(1 for c in merged.choice.values() if c == source.name)
    return entry


def _check_queries(pages: dict[int, str], count: int = SELF_CHECK_PAGES) -> list[tuple[int, str]]:
    """Up to `count` (page, 16-word passage) pairs spread across the book, for the self-check."""
    usable = [p for p in sorted(pages) if len(pages[p].split()) >= 40]
    if not usable:
        return []
    step = max(1, len(usable) // count)
    picked = usable[::step][:count]
    out = []
    for p in picked:
        words = pages[p].split()
        start = len(words) // 3
        out.append((p, " ".join(words[start:start + 16])))
    return out


def prepare(job_id: str, document_id: str, files: list[dict], dry_run: bool = False) -> dict:
    """Steps 1–6. Runs in the worker process; returns a picklable dict for finish()."""
    progress = _Progress(job_id)
    started = time.time()

    # 1. intake
    progress("intake", 0.0, "checking the book on Alwaraq", force=True)
    en = ingest_sources.book_entity(document_id, 2)
    try:
        ar = ingest_sources.book_entity(document_id, 1)
    except IngestError:
        ar = {}
    title = str(en.get("name") or "").strip() or None
    total_pages = int(en.get("totalpages") or 0)
    try:
        upload_jobs.update(job_id, title=title)
    except Exception:
        pass

    # 2. Alwaraq text
    progress("alwaraq_text", 0.0, f"getting the text of {total_pages:,} pages from Alwaraq", force=True)
    w = ingest_sources.fetch_alwaraq_text(document_id, total_pages, progress=progress.sub("alwaraq_text"))
    total_pages = max(total_pages, w.total_pages)

    # 3. PDFs and extra files
    folder = os.path.join(upload_jobs.job_dir(job_id), "alwaraq_pdfs")
    os.makedirs(folder, exist_ok=True)
    progress("files", 0.0, f"downloading {len(w.pdf_urls)} PDF(s) from Alwaraq", force=True)
    sources = ingest_sources.fetch_alwaraq_pdfs(w.pdf_urls, folder, progress=progress.sub("files"))
    for f in files or []:
        progress("files", 0.9, f"reading {f.get('name')}", force=True)
        sources.append(ingest_sources.read_file(f["path"], f"upload: {f.get('name')}", KIND_UPLOAD))
    sources = ingest_sources.dedupe_sources(sources)
    usable = [s for s in sources if s.usable]

    # 4. compare  5. merge
    alignments = {}
    if w.has_text:
        for n, s in enumerate(usable):
            progress("compare", n / max(1, len(usable)), f"comparing {s.name} with the Alwaraq text", force=True)
            alignments[s.name] = ingest_align.align_source(w.pages, s)
        progress("merge", 0.0, "choosing the cleaner text for each page", force=True)
        merged = ingest_align.merge(w.pages, list(alignments.values()))
    else:
        progress("merge", 0.0, "Alwaraq has no text for this book; using the files", force=True)
        merged = ingest_align.merge_without_reference(usable, total_pages)
    if not any((t or "").strip() for t in merged.pages.values()):
        raise IngestError("Alwaraq returned no text and no usable PDF or file for this book")

    # 6. chunk
    progress("chunk", 0.0, "cutting the text into chunks", force=True)
    final_text, _ = ingest_chunk.build_text(merged.pages)
    chunks = ingest_chunk.chunk_pages(merged.pages)
    alwaraq_chars = len(ingest_chunk.build_text(w.pages)[0]) if w.has_text else 0
    pages_with_text = sum(1 for t in merged.pages.values() if (t or "").strip())
    problem = ingest_chunk.size_problem(len(final_text), alwaraq_chars, len(chunks), max(total_pages, pages_with_text))
    if problem:
        raise IngestError(problem)

    warnings = list(w.warnings) + list(merged.warnings)
    for s in sources:
        if s.status != "ok" and s.note:
            warnings.append(f"{s.name}: {s.note}")
    report = {
        "pages": total_pages,
        "pages_with_text": pages_with_text,
        "chunks": len(chunks),
        "text_source": f"json_bookallpages ({w.via}, {w.seconds:.1f} s)" if w.has_text else "none: pages come from the files",
        "sources": [_alwaraq_report(w, merged)] + [_source_report(s, alignments.get(s.name), merged) for s in sources],
        "page_choice": _count_choices(merged.choice),
        "pdf_words_left_out": _words_left_out(alignments.values()),
        "gap_filled_pages": merged.gap_filled_pages[:50],
        "duplicate_pages": merged.duplicate_pages[:20],
        "warnings": warnings,
        "prepare_seconds": round(time.time() - started, 1),
    }
    return {
        "title": title,
        "en": en,
        "ar": ar,
        "chunks": chunks,
        "text_hash": hashlib.sha256(final_text.encode("utf-8")).hexdigest(),
        "checks": _check_queries(merged.pages),
        "report": report,
    }


def _words_left_out(alignments) -> int:
    """Words of the PDFs and files that were used but match no Alwaraq page. A rejected file is
    left out whole; its own entry in the report's "sources" says so, so it is not counted here."""
    return sum(a.words_left_out for a in alignments if a.used)


def _count_choices(choice: dict[int, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in choice.values():
        out[name] = out.get(name, 0) + 1
    return out


# ── Steps 7–9: finish (API process) ──────────────────────────────────────────


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _vectors(document_id: str, chunks: list[str], progress: _Progress) -> tuple[list[str], int]:
    """A pgvector literal per chunk: reused from the stored book when the text is identical (§5.7)."""
    from app.langchain.alwaraq_lib import db, retrieval

    stored = db.fetch_all("SELECT id, md5(text_content) AS h FROM books WHERE bookid = %s", (document_id,))
    id_by_hash = {r["h"]: r["id"] for r in stored}
    wanted = {}
    for i, c in enumerate(chunks):
        stored_id = id_by_hash.get(_md5(c))
        if stored_id is not None:
            wanted[i] = stored_id
    vectors: list[str | None] = [None] * len(chunks)
    ids = sorted(set(wanted.values()))
    found = {}
    for k in range(0, len(ids), REUSE_FETCH_BATCH):
        part = ids[k:k + REUSE_FETCH_BATCH]
        for r in db.fetch_all("SELECT id, embedding_vector::text AS v FROM books WHERE id = ANY(%s)", (part,)):
            if r["v"]:
                found[r["id"]] = r["v"]
    for i, stored_id in wanted.items():
        vectors[i] = found.get(stored_id)
    reused = sum(1 for v in vectors if v is not None)

    todo = [i for i, v in enumerate(vectors) if v is None]
    if not todo:
        return vectors, reused
    model = retrieval._get_model()
    done = 0
    with _one_torch_thread():
        for k in range(0, len(todo), EMBED_BATCH):
            batch = todo[k:k + EMBED_BATCH]
            for i, vec in zip(batch, model.encode([chunks[i] for i in batch], batch_size=EMBED_BATCH)):
                vectors[i] = db.to_vector_literal(vec)
            done += len(batch)
            progress("embed", done / max(1, len(todo)), f"embedding {done:,}/{len(todo):,} chunks"
                     + (f" ({reused:,} reused)" if reused else ""))
            if EMBED_PAUSE_S:
                time.sleep(EMBED_PAUSE_S)
    return vectors, reused


@contextlib.contextmanager
def _one_torch_thread():
    """§6.2: embed on one core so the other stays free for chat and voice.
    torch's thread count is per process, so it is lowered for the job and put back after it."""
    try:
        import torch
    except ImportError:
        yield
        return
    before = torch.get_num_threads()
    torch.set_num_threads(EMBED_TORCH_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _write_chunks(document_id: str, chunks: list[str], vectors: list[str]) -> tuple[int, int]:
    """Old chunks out, new chunks and their keyword-index rows in: ONE transaction (§5.8)."""
    from psycopg2 import extras

    from app.langchain.alwaraq_lib import db
    from app.langchain.alwaraq_lib.normalize import FOLD_FROM, FOLD_TO, REMOVED_CHARS

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL statement_timeout = {WRITE_TIMEOUT_MS}")
            cur.execute("DELETE FROM books WHERE bookid = %s", (document_id,))
            ids = extras.execute_values(
                cur,
                "INSERT INTO books (bookid, text_content, embedding_vector) VALUES %s RETURNING id",
                [(document_id, c, v) for c, v in zip(chunks, vectors)],
                template="(%s, %s, %s::vector)",
                page_size=INSERT_BATCH,
                fetch=True,
            )
            cur.execute("DELETE FROM alwaraq_chunk_text WHERE bookid = %s", (document_id,))
            cur.execute(
                """
                INSERT INTO alwaraq_chunk_text (id, bookid, text_normalized)
                SELECT id, bookid, translate(text_content, %s, %s) FROM books WHERE bookid = %s
                """,
                (FOLD_FROM + REMOVED_CHARS, FOLD_TO, document_id),
            )
    id_list = [r[0] for r in ids]
    return min(id_list), max(id_list)


def _write_book_details(document_id: str, en: dict, ar: dict) -> None:
    """alwaraq_books (name, author, genre) and alwaraq_book_facts, as scripts/alwaraq_add_book.py did."""
    from app.langchain.alwaraq_lib import book_facts, book_names, db

    book_names.save_entries([{
        "book_id": document_id,
        "name": str(en.get("name") or "").strip(),
        "author": str(en.get("author") or "").strip() or None,
        "genre": str(en.get("subjectName") or "").strip() or None,
    }])
    book_facts.ensure_table()
    row = book_facts._row(en)
    row["author_ar"] = book_facts._clean(ar.get("author"))
    row["subject_ar"] = book_facts._clean(ar.get("subjectName"))
    cols = list(row)
    db.execute(
        f"INSERT INTO alwaraq_book_facts ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
        "ON CONFLICT (legacy_bookid) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "legacy_bookid")
        + ", card_embedding = NULL, card_text = NULL, fetched_at = NOW()",
        [row[c] for c in cols],
    )


def _after_write(document_id: str, warnings: list[str]) -> dict:
    """Language, routing profile, card, cached summaries and caches. A failure here is a warning:
    the book's text is already saved."""
    from app.langchain.alwaraq_lib import book_facts, recommend, retrieval, summary_cache

    done = {}
    steps = (
        ("language", lambda: retrieval.detect_book_languages([document_id])),
        ("catalogue", retrieval.invalidate_catalogue),
        ("profile", lambda: retrieval.build_profiles([document_id])),
        ("card", recommend.build_cards),
        ("summaries_dropped", lambda: summary_cache.drop_books([document_id])),
        ("facts_cache", book_facts.invalidate),
    )
    for name, fn in steps:
        try:
            result = fn()
            done[name] = result if isinstance(result, (int, str, dict)) else "ok"
        except Exception as e:
            warnings.append(f"{name} step failed: {type(e).__name__}: {e}"[:300])
    return done


def _prep_before(document_id: str, warnings: list[str]) -> dict:
    """Before the write: which chunk text already has windows / OpenAI pieces (book_prep.snapshot)."""
    from app.langchain.alwaraq_lib import book_prep

    try:
        book_prep.ensure_tables()
        return book_prep.snapshot(document_id)
    except Exception as e:
        warnings.append(f"preparation snapshot failed: {type(e).__name__}: {e}"[:300])
        return {}


def _prepare_book(document_id: str, before: dict, progress: _Progress, warnings: list[str]) -> dict:
    """
    Step "prepare": bring the book's OpenAI pieces, then its windows, in line with
    its chunks. Unchanged text keeps (or gets a copy of) its vectors; only the
    rest is embedded. Windows run like the chunk embedding: one core, in batches,
    with pauses. A failed part is a warning: the voice search then uses what the
    book has (chunk vectors and keywords at least).
    """
    from app.langchain.alwaraq_lib import book_prep, chunk_pieces, chunk_windows

    out = {}
    try:
        book_prep.ensure_tables()
    except Exception as e:
        warnings.append(f"prepare step failed: {type(e).__name__}: {e}"[:300])
        return {"status": "failed"}

    # OpenAI first: quick (seconds to a few minutes), and the bigger gain.
    span = {"openai": (0.0, 0.2), "windows": (0.2, 1.0)}
    for part in ("openai", "windows"):
        info = before.get(part) or {}
        run, why = book_prep.wanted(part, bool(info.get("had")))
        if not run:
            out[part] = {"status": "skipped", "reason": why}
            continue
        lo, hi = span[part]
        name = "OpenAI pieces" if part == "openai" else "search windows"
        progress("prepare", lo, f"preparing {name}", force=True)
        embedded = [0]
        total = [0]

        embedder = None
        if part == "openai":
            def encode(texts):
                nonlocal embedder
                embedder = embedder or chunk_pieces.OpenAIEmbedder()  # only when there is text to embed
                vectors = embedder(texts)
                embedded[0] += len(texts)
                progress("prepare", lo + (hi - lo) * embedded[0] / max(total[0], 1),
                         f"OpenAI pieces {embedded[0]:,}/{total[0]:,}")
                return vectors
        else:
            def encode(texts):
                model = chunk_windows._model()
                vectors = []
                with _one_torch_thread():
                    for k in range(0, len(texts), EMBED_BATCH):
                        vectors.extend(model.encode(texts[k:k + EMBED_BATCH], batch_size=EMBED_BATCH))
                        embedded[0] += min(EMBED_BATCH, len(texts) - k)
                        progress("prepare", lo + (hi - lo) * embedded[0] / max(total[0], 1),
                                 f"search windows {embedded[0]:,}/{total[0]:,}")
                        if EMBED_PAUSE_S:
                            time.sleep(EMBED_PAUSE_S)
                return vectors

        module = chunk_pieces if part == "openai" else chunk_windows
        try:
            result = module.build_book(document_id, log=log.info, reuse_by_hash=info.get("reuse") or {},
                                       encode=encode, on_plan=lambda n, total=total: total.__setitem__(0, n))
        except Exception as e:
            warnings.append(f"prepare ({part}) failed after {embedded[0]:,} vectors: {type(e).__name__}: {e}"[:300])
            result = {"status": "failed", "embedded_before_failure": embedded[0]}
        if embedder is not None:
            result.update({"tokens": embedder.tokens, "cost_usd": embedder.cost_usd,
                           "model": f"{chunk_pieces.MODEL}:{chunk_pieces.DIMS}"})
        out[part] = result
    progress("prepare", 1.0, "preparation finished", force=True)
    return out


def _openai_cost(prepare: dict | None) -> dict:
    """
    What the job spent on OpenAI (shown as `openai_cost` on the status link):
    tokens and dollars actually billed (counted from OpenAI's replies, also when a
    run failed half way), pieces embedded, and chunks whose pieces were reused for free.
    """
    part = (prepare or {}).get("openai") if isinstance(prepare, dict) else None
    part = part if isinstance(part, dict) else {}
    from app.langchain.alwaraq_lib import chunk_pieces

    return {
        "tokens": int(part.get("tokens") or 0),
        "cost_usd": float(part.get("cost_usd") or 0.0),
        "pieces_embedded": int(part.get("pieces_embedded") or 0),
        "chunks_reused": int(part.get("kept") or 0) + int(part.get("copied") or 0),
        "status": part.get("status", "skipped"),
        "model": f"{chunk_pieces.MODEL}:{chunk_pieces.DIMS}",
    }


def _prepare_estimate(document_id: str, chunks: list[str], before: dict, warnings: list[str]) -> dict | None:
    """Dry run: what the OpenAI part would embed and cost for this text."""
    from app.langchain.alwaraq_lib import book_prep, chunk_pieces

    run, why = book_prep.wanted("openai", bool((before.get("openai") or {}).get("had")))
    if not run:
        return {"openai": {"status": "skipped", "reason": why}}
    try:
        prepared = set((before.get("openai") or {}).get("reuse") or {})
        return {"openai": chunk_pieces.estimate(chunks, prepared)}
    except Exception as e:
        warnings.append(f"preparation estimate failed: {type(e).__name__}: {e}"[:300])
        return None


def _self_check(document_id: str, chunk_count: int, checks: list[tuple[int, str]]) -> dict:
    from app.langchain.alwaraq_lib import db, retrieval
    from app.langchain.alwaraq_lib.normalize import question_keywords

    counts = db.fetch_one(
        """
        SELECT (SELECT COUNT(*) FROM books WHERE bookid = %(b)s) AS chunks,
               (SELECT COUNT(*) FROM alwaraq_chunk_text WHERE bookid = %(b)s) AS keyword_rows,
               EXISTS (SELECT 1 FROM alwaraq_books WHERE legacy_bookid = %(b)s) AS book_row,
               EXISTS (SELECT 1 FROM alwaraq_book_facts WHERE legacy_bookid = %(b)s) AS facts_row,
               EXISTS (SELECT 1 FROM alwaraq_book_profiles WHERE legacy_bookid = %(b)s) AS profile_row,
               EXISTS (SELECT 1 FROM alwaraq_book_facts WHERE legacy_bookid = %(b)s AND card_embedding IS NOT NULL) AS card
        """,
        {"b": document_id},
    ) or {}
    hits, tried, misses = 0, 0, []
    for page, query in checks:
        try:
            found = retrieval.retrieve([document_id], [query], question_keywords(query), limit=3)
            retrieval.assign_pages(found)
        except Exception as e:
            misses.append({"page": page, "error": f"{type(e).__name__}"})
            tried += 1
            continue
        tried += 1
        covered = set()
        for p in found[:3]:
            covered |= ingest_chunk.chunk_pages_covered(p.get("text") or "", p.get("page_start"))
        if page in covered:
            hits += 1
        else:
            misses.append({"page": page})
    counts_ok = (counts.get("chunks") == chunk_count and counts.get("keyword_rows") == chunk_count
                 and counts.get("book_row") and counts.get("facts_row"))
    return {
        "counts": counts,
        "counts_ok": bool(counts_ok),
        "retrieval_check": f"{hits}/{tried}",
        "retrieval_ok": tried == 0 or hits >= SELF_CHECK_PASS * tried,
        "retrieval_misses": misses[:10],
    }


def _current_book_rows(document_id: str) -> dict:
    from app.langchain.alwaraq_lib import db

    return db.fetch_one(
        "SELECT COUNT(*) AS n, MIN(id) AS lo, MAX(id) AS hi FROM books WHERE bookid = %s", (document_id,)
    ) or {}


def finish(job: dict, prepared: dict, started: float) -> None:
    job_id, document_id = job["job_id"], str(job["document_id"])
    dry_run = bool(job.get("dry_run"))
    progress = _Progress(job_id)
    report = prepared["report"]
    warnings = report["warnings"]
    chunks = prepared["chunks"]
    current_files = job.get("files") or []
    report["extra_files"] = [{"name": f.get("name"), "size": f.get("size"), "sha256": f.get("sha256")} for f in current_files]

    previous = upload_jobs.last_finished(document_id)
    if previous and (previous.get("files") or []) and not current_files:
        names = ", ".join(f"`{f.get('name')}`" for f in previous["files"])
        when = previous.get("finished_at")
        warnings.append(
            f"The previous run (job {previous['job_id']}"
            + (f", {when:%Y-%m-%d}" if hasattr(when, "strftime") else "")
            + f") used the extra file {names}; this run doesn't, so pages that came from it now come from "
            "the Alwaraq text or PDFs."
        )

    unchanged = False
    if previous and previous.get("text_hash") == prepared["text_hash"]:
        rows = _current_book_rows(document_id)
        unchanged = (rows.get("n") == previous.get("chunk_count") and rows.get("lo") == previous.get("chunk_id_min")
                     and rows.get("hi") == previous.get("chunk_id_max"))

    prep_before = _prep_before(document_id, warnings)
    if dry_run:
        report["prepare_estimate"] = _prepare_estimate(document_id, chunks, prep_before, warnings)
        est = ((report["prepare_estimate"] or {}).get("openai") or {})
        report["openai_cost"] = {"estimate": True, "tokens": est.get("tokens_estimate", 0),
                                 "cost_usd": est.get("cost_usd_estimate", 0.0),
                                 "pieces_to_embed": est.get("pieces", 0), "chunks_reused": est.get("chunks_reused", 0),
                                 "model": est.get("model")}
        report.update({"dry_run": True, "would_be_unchanged": unchanged, "seconds": round(time.time() - started, 1)})
        upload_jobs.finish(job_id, "done", report=report, text_hash=prepared["text_hash"],
                           detail="dry run finished: nothing was written")
        return
    if unchanged:
        # Same text, same chunks: only the preparation may be missing (a book stored
        # before it existed, or a run that stopped): do what is left of it.
        report["prepare"] = _prepare_book(document_id, prep_before, progress, warnings)
        report["openai_cost"] = _openai_cost(report["prepare"])
        report.update({"unchanged": True, "seconds": round(time.time() - started, 1)})
        worked = any(isinstance(r, dict) and (r.get("embedded_chunks") or r.get("copied"))
                     for r in report["prepare"].values())
        extra = {"detail": "the book's text is unchanged; its voice-search preparation was completed"} if worked else {}
        upload_jobs.finish(job_id, "unchanged", report=report, text_hash=prepared["text_hash"], **extra,
                           chunk_count=previous.get("chunk_count"), chunk_id_min=previous.get("chunk_id_min"),
                           chunk_id_max=previous.get("chunk_id_max"))
        return

    # 7. embed
    progress("embed", 0.0, f"embedding {len(chunks):,} chunks", force=True)
    vectors, reused = _vectors(document_id, chunks, progress)
    report["chunks_embedding_reused"] = reused

    # 8. write
    progress("write", 0.0, "saving the book", force=True)
    lo, hi = _write_chunks(document_id, chunks, vectors)
    progress("write", 0.4, "saving the book details", force=True)
    try:
        _write_book_details(document_id, prepared["en"], prepared["ar"])
    except Exception as e:
        warnings.append(f"book details step failed: {type(e).__name__}: {e}"[:300])
    progress("write", 0.6, "updating the book's profile, card and caches", force=True)
    report["after_write"] = _after_write(document_id, warnings)

    # 9. prepare (before the self-check, so it tests the search the book is served with)
    report["prepare"] = _prepare_book(document_id, prep_before, progress, warnings)
    report["openai_cost"] = _openai_cost(report["prepare"])

    # 10. self-check
    progress("check", 0.0, "checking the result", force=True)
    check = _self_check(document_id, len(chunks), prepared["checks"])
    report["self_check"] = check
    if not check["counts_ok"]:
        warnings.append("self-check: the stored rows do not match what was written; see self_check.counts")
    if not check["retrieval_ok"]:
        warnings.append(f"self-check: search found the right page for only {check['retrieval_check']} test passages")
    report["retrieval_check"] = check["retrieval_check"]
    report["seconds"] = round(time.time() - started, 1)
    upload_jobs.finish(job_id, "done", report=report, text_hash=prepared["text_hash"],
                       chunk_count=len(chunks), chunk_id_min=lo, chunk_id_max=hi)


def run_job(job: dict, in_process: bool = False) -> None:
    """Called by the runner thread. Finishes the job itself; raises IngestError for a plain-language failure."""
    started = time.time()
    args = (job["job_id"], str(job["document_id"]), job.get("files") or [], bool(job.get("dry_run")))
    if in_process:
        prepared = prepare(*args)
    else:
        prepared = _prepare_in_worker(args)
    finish(job, prepared, started)
