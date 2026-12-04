-- Migration: 006_query_log_timings.sql
-- Purpose: record where each answer's time went, and which response format
--          asked for it (alwaraqFasterAnswersPlan.md, Phase 0).
--          Additive and nullable: existing rows and readers are unaffected, and
--          the app writes rows without these columns until this is applied.

ALTER TABLE alwaraq_query_log ADD COLUMN IF NOT EXISTS timings JSONB;
ALTER TABLE alwaraq_query_log ADD COLUMN IF NOT EXISTS response_version SMALLINT;

-- Baseline per step, last 7 days (run by hand):
--   SELECT response_version, (document_id IS NULL) AS library_scope, COUNT(*) AS n,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'understand')::int)  AS understand_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'scope')::int)       AS scope_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'retrieve')::int)    AS retrieve_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'rerank')::int)      AS rerank_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'compose')::int)     AS compose_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY (timings->>'first_token')::int) AS first_token_p50,
--          percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)                     AS total_p50,
--          percentile_cont(0.9) WITHIN GROUP (ORDER BY latency_ms)                     AS total_p90
--   FROM alwaraq_query_log
--   WHERE created_at > now() - interval '7 days' AND timings IS NOT NULL
--   GROUP BY 1, 2;
