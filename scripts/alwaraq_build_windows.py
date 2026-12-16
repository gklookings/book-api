"""
Build the window embeddings of one or more books (alwaraq_chunk_windows).

Usage (from the repo root):
    venv/bin/python -m scripts.alwaraq_build_windows 2226 [more ids] [--dry-run] [--force]

Applies migrations/012 if needed (CREATE ... IF NOT EXISTS), then for each book
cuts every chunk into overlapping windows, embeds them with the local model and
updates the book's windows in one transaction. Chunks that already have windows
are skipped (use --force to re-embed them). No OpenAI calls. Safe to re-run.
"""

import argparse
from pathlib import Path

from app.langchain.alwaraq_lib import chunk_windows, db

MIGRATION = Path(__file__).resolve().parent.parent / "migrations" / "012_alwaraq_chunk_windows.sql"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bookids", nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="cut and embed, but write nothing")
    parser.add_argument("--force", action="store_true", help="re-embed chunks that already have windows")
    args = parser.parse_args()

    if not args.dry_run:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(MIGRATION.read_text(encoding="utf-8"))
        print(f"Applied {MIGRATION.name}")

    for bookid in args.bookids:
        chunk_windows.build_book(bookid, dry_run=args.dry_run, force=args.force)
        if not args.dry_run:
            print(chunk_windows.status(bookid))


if __name__ == "__main__":
    main()
