-- Migration: 011_upload_jobs.sql
-- Purpose: the v2 book upload (POST /chromadb/v2/upload) runs each book as a
--          background job. This table holds one row per job: its state, the
--          step it is on, the percent shown on the status link, the report or
--          error at the end, and the names, sizes and sha256 of any extra files
--          uploaded with it. It is also the per-book lock: one job per book runs
--          at a time. See chromadbUploadPlan.md §4, §5.1 and §6.2, and
--          app/langchain/alwaraq_lib/upload_jobs.py.
--
-- Safety:
--   - One new table. Nothing existing is changed; v1 (/chromadb/upload) does not read it.
--   - The API also creates it at start-up (upload_jobs.ensure_table) with this same
--     SQL, so applying it by hand is optional and can be done at any time.
--   - Holds no book text: ids, steps, numbers, the report and file names only.
--     Extra files themselves live in ALWARAQ_UPLOAD_DIR and are deleted when the job ends.
--
-- Undo:
--   DROP TABLE IF EXISTS alwaraq_upload_jobs;

CREATE TABLE IF NOT EXISTS alwaraq_upload_jobs (
    job_id        TEXT        PRIMARY KEY,                -- u_20261215_91966_3f2a
    document_id   TEXT        NOT NULL,                   -- Alwaraq book ID (digits)
    state         TEXT        NOT NULL,                   -- queued | running | done | unchanged | failed
    step          TEXT,                                   -- one of ingest_types.STEPS
    step_no       INT,
    steps         INT,
    percent       INT         NOT NULL DEFAULT 0,
    detail        TEXT,                                   -- e.g. "embedding 124/172 chunks"
    title         TEXT,
    dry_run       BOOLEAN     NOT NULL DEFAULT FALSE,
    files         JSONB       NOT NULL DEFAULT '[]',      -- [{"name","path","size","sha256"}]; paths are deleted after the job
    text_hash     TEXT,
    chunk_count   INT,
    chunk_id_min  BIGINT,
    chunk_id_max  BIGINT,
    report        JSONB,
    error         TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS alwaraq_upload_jobs_document_idx
    ON alwaraq_upload_jobs (document_id, created_at DESC);

CREATE INDEX IF NOT EXISTS alwaraq_upload_jobs_active_idx
    ON alwaraq_upload_jobs (state, created_at)
    WHERE state IN ('queued', 'running');
