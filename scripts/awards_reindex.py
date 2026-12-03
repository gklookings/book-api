"""
Rebuild the "awards" collection from the text it already holds.

Uploads made before the awards parser stored one document per PDF page:
Arabic as presentation-form glyphs, every word separated by blank lines, and
no structure for counting. This reads those pages back, repairs the text,
splits it into one document per award entry and replaces the collection — no
need for the original PDF.

Usage (from the repo root; needs POSTGRES_USER and POSTGRES_PASSWORD):
    venv/bin/python -m scripts.awards_reindex BACKUP.json           # dry run
    venv/bin/python -m scripts.awards_reindex BACKUP.json --apply   # replace

The current contents are written to BACKUP.json before anything changes. The
script refuses to run on a collection that already holds parsed entries, so
running it twice is harmless.
"""

import json
import sys
from collections import Counter

from app.langchain import awards
from app.langchain.components import awards_parser


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    apply = "--apply" in sys.argv
    if len(args) != 1:
        sys.exit(__doc__)
    backup_path = args[0]

    store = awards.get_vector_store()
    stored = awards.load_stored_documents(store)
    print(f"Collection '{awards.COLLECTION_NAME}': {len(stored)} documents")
    if not stored:
        sys.exit("Nothing to reindex.")
    if any(d.metadata.get("type") == awards_parser.ENTRY_TYPE for d in stored):
        sys.exit("Collection already holds parsed award entries; nothing to do.")

    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(
            [{"page_content": d.page_content, "metadata": d.metadata} for d in stored],
            f,
            ensure_ascii=False,
        )
    print(f"Backup written to {backup_path}")

    pages = sorted(stored, key=lambda d: d.metadata.get("page", 0))
    documents = awards_parser.build_documents([p.page_content for p in pages], awards.text_splitter)
    types = Counter(d.metadata.get("type") for d in documents)
    print(f"Rebuilt: {dict(types)}")
    entries = [awards_parser.entry_from_metadata(d.metadata) for d in documents]
    print(awards_parser.summarize([e for e in entries if e]))

    if not apply:
        print("\nDry run: pass --apply to replace the collection.")
        return
    awards.replace_collection(store, documents)
    print(f"\nReplaced: collection now holds {len(awards.load_stored_documents(store))} documents.")


if __name__ == "__main__":
    main()
