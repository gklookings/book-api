"""
Read-only diagnosis of where a library-scope Ask Alwaraq question spends its
database time. Changes nothing: only SELECT, EXPLAIN ANALYZE (which runs the
SELECT) and catalogue lookups.

Usage (in a shell that has the app's DB environment, e.g. the server's terminal):
    venv/bin/python -m scripts.alwaraq_db_diagnose
    venv/bin/python -m scripts.alwaraq_db_diagnose "ماذا قيل عن مدينة بغداد في الكتب؟"

Output: table sizes, the indexes that exist, search-index status, then each
routing / retrieval step timed, with the query plans of the slow ones.
"""

import sys
import time

from dotenv import load_dotenv

load_dotenv()

from app.langchain.alwaraq_lib import db, retrieval, search_index  # noqa: E402
from app.langchain.alwaraq_lib.normalize import normalize_arabic, question_keywords, spelling_variants  # noqa: E402

TABLES = ("books", "alwaraq_chunk_text", "alwaraq_book_profiles", "alwaraq_passages", "alwaraq_books")
DEFAULT_QUESTION = "ماذا قيل عن مدينة بغداد في الكتب؟"


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 70 - len(title)))


def timed(label: str, fn, *args, **kwargs):
    started = time.time()
    try:
        result = fn(*args, **kwargs)
        ms = int((time.time() - started) * 1000)
        size = len(result) if hasattr(result, "__len__") else "-"
        print(f"{ms:>7} ms  {label}  (results: {size})")
        return result
    except Exception as e:
        ms = int((time.time() - started) * 1000)
        print(f"{ms:>7} ms  {label}  FAILED: {type(e).__name__}: {e}")
        return None


def explain(label: str, sql: str, params, settings: dict | None = None) -> None:
    print(f"\n--- plan: {label}")
    try:
        rows = db.fetch_all("EXPLAIN (ANALYZE, BUFFERS) " + sql, params, settings=settings)
        for r in rows:
            print("   ", r["QUERY PLAN"])
    except Exception as e:
        print(f"    FAILED: {type(e).__name__}: {e}")


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION

    section("Server")
    print(db.fetch_one("SELECT version() AS v")["v"])
    for r in db.fetch_all("SELECT extname, extversion FROM pg_extension ORDER BY 1"):
        print(f"  extension {r['extname']} {r['extversion']}")

    section("Tables (estimated rows, total size)")
    for t in TABLES:
        row = db.fetch_one(
            """
            SELECT c.reltuples::bigint AS rows, pg_size_pretty(pg_total_relation_size(c.oid)) AS size
            FROM pg_class c WHERE c.relname = %s AND c.relkind = 'r'
            """,
            (t,),
        )
        print(f"  {t:<24} {('rows≈' + str(row['rows'])) if row else 'missing':<18} {row['size'] if row else ''}")

    section("Indexes")
    for r in db.fetch_all(
        """
        SELECT t.relname AS table, i.relname AS index, ix.indisvalid AS valid,
               pg_size_pretty(pg_relation_size(i.oid)) AS size, pg_get_indexdef(i.oid) AS def
        FROM pg_index ix
        JOIN pg_class i ON i.oid = ix.indexrelid
        JOIN pg_class t ON t.oid = ix.indrelid
        WHERE t.relname = ANY(%s)
        ORDER BY t.relname, i.relname
        """,
        (list(TABLES),),
    ):
        print(f"  [{r['table']}] {r['index']} valid={r['valid']} {r['size']}\n      {r['def']}")

    section("Keyword search index (alwaraq_chunk_text)")
    print(" ", search_index.status())

    section(f"Question: {question}")
    keywords = question_keywords(question)
    print("  keywords used here (the live pipeline gets them from the rewrite step):", keywords)
    vec = timed("embed question (CPU, local model)", retrieval.embed, [question])
    vec_literal = db.to_vector_literal(vec[0])

    section("Library routing, step by step (route_books runs these in parallel)")
    by_vector = timed("vector_route: nearest 200 chunks in `books` (ivfflat)", retrieval.vector_route, [vec_literal])
    timed("keyword_route: books containing the keywords", retrieval.keyword_route, keywords)
    timed("profile route: profile_embedding", retrieval._profile_route, vec_literal, "profile_embedding", 24)
    timed("profile route: centroid_embedding", retrieval._profile_route, vec_literal, "centroid_embedding", 24)
    routed = timed(
        "route_books (all of the above together)",
        retrieval.route_books, [vec_literal], names=[], keywords=keywords, top_n=8, entities=[],
    ) or (by_vector or [])[:8]

    section("Retrieval over the routed books")
    timed(f"vector_search_books: {len(routed)} books x 1 query", retrieval.vector_search_books, routed, [vec_literal], 20)
    timed(f"vector_search_books: {len(routed)} books x 3 queries",
          retrieval.vector_search_books, routed, [vec_literal] * 3, 20)
    timed("keyword_search_books", retrieval.keyword_search_books, routed, keywords, 20)
    timed("vector_search_passages (library-wide, hnsw)", retrieval.vector_search_passages, None, vec_literal, 20)

    section("Query plans")
    explain(
        "vector_route",
        "SELECT bookid FROM books ORDER BY embedding_vector <-> %s::vector LIMIT %s",
        (vec_literal, retrieval.VECTOR_ROUTE_HITS),
        settings={"ivfflat.probes": retrieval.IVFFLAT_PROBES},
    )
    if keywords and search_index.is_ready():
        term = normalize_arabic(keywords[0])
        variants = spelling_variants(term)
        any_like = " OR ".join(["text_normalized ILIKE %s"] * len(variants))
        explain(
            f"keyword_route term '{term}'",
            f"SELECT bookid, COUNT(*) AS hits FROM (SELECT bookid FROM alwaraq_chunk_text WHERE {any_like} LIMIT %s) s GROUP BY bookid",
            tuple(f"%{v}%" for v in variants) + (retrieval.KEYWORD_ROUTE_TERM_CAP + 1,),
        )
    explain(
        "profile route",
        "SELECT legacy_bookid FROM alwaraq_book_profiles WHERE profile_embedding IS NOT NULL "
        "ORDER BY profile_embedding <=> %s::vector LIMIT 24",
        (vec_literal,),
    )
    if routed:
        explain(
            "vector_search_books (1 query)",
            """
            WITH d AS (SELECT id, bookid, embedding_vector <=> %s::vector AS d0 FROM books WHERE bookid = ANY(%s)),
                 r AS (SELECT id, bookid, d0, row_number() OVER (PARTITION BY bookid ORDER BY d0) AS r0 FROM d)
            SELECT r.*, b.text_content FROM r JOIN books b ON b.id = r.id WHERE r.r0 <= 20
            """,
            (vec_literal, list(routed)),
        )


if __name__ == "__main__":
    main()
