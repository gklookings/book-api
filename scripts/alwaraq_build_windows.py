"""
Prepare books for the voice search from the command line: window embeddings
(alwaraq_chunk_windows, local model) and, with --pieces, OpenAI pieces
(alwaraq_chunk_pieces). The v2 upload does the same for every uploaded book.

Usage (from the repo root):
    venv/bin/python -m scripts.alwaraq_build_windows 2226 [more ids] [--dry-run] [--force]
    venv/bin/python -m scripts.alwaraq_build_windows 2226 --pieces --estimate   # OpenAI cost, no calls
    venv/bin/python -m scripts.alwaraq_build_windows 2226 --pieces              # spends OpenAI tokens
    venv/bin/python -m scripts.alwaraq_build_windows 2226 --status

Applies migrations/012 and 013 if needed (CREATE ... IF NOT EXISTS). Chunks
that already have vectors are skipped (use --force to re-embed them). Safe to re-run.
"""

import argparse

from app.langchain.alwaraq_lib import book_prep, chunk_pieces, chunk_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bookids", nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="cut (and embed windows), but write nothing")
    parser.add_argument("--force", action="store_true", help="re-embed chunks that already have vectors")
    parser.add_argument("--pieces", action="store_true", help="OpenAI pieces instead of windows (costs tokens)")
    parser.add_argument("--estimate", action="store_true", help="with --pieces: the OpenAI cost, no calls")
    parser.add_argument("--status", action="store_true", help="print each book's preparation and stop")
    args = parser.parse_args()

    book_prep.ensure_tables()
    total = 0.0
    for bookid in args.bookids:
        if args.status:
            print(bookid, book_prep.status(bookid))
            continue
        if args.pieces and args.estimate:
            rows = chunk_windows._read(
                "SELECT text_content FROM books WHERE bookid = %s AND text_content IS NOT NULL ORDER BY id", (bookid,)
            )
            prepared = set() if args.force else set(chunk_windows.snapshot(bookid, chunk_pieces.TABLE))
            est = chunk_pieces.estimate([r["text_content"] for r in rows], prepared)
            total += est["cost_usd_estimate"]
            print(bookid, est)
            continue
        module = chunk_pieces if args.pieces else chunk_windows
        result = module.build_book(bookid, dry_run=args.dry_run, force=args.force)
        total += result.get("cost_usd") or 0.0
        if not args.dry_run:
            print(bookid, book_prep.status(bookid))
    if args.pieces:
        print(f"OpenAI: ${total:.2f}" + (" (estimate)" if args.estimate else ""))


if __name__ == "__main__":
    main()
