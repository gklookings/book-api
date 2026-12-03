"""
Turn the awards document into one clean record per book.

The awards file is a list of sentences of the form

    The book <title> written by <author>, won the Ibn Batuta award for the
    category <category> in the year <year>.

("was nominated for" instead of "won" for nominees). Text extracted from the
PDF needs repair before it is usable:

* every word is separated by " \\n \\n";
* Arabic comes out as presentation-form glyphs (U+FB50–U+FEFF), which no
  Arabic query matches, and partly as Persian letters (ی ھ ک);
* the lam of every lam-alef ligature is lost: "الأقاليم" becomes "اأقاليم";
* a title can land before its "The book" (right-to-left reordering).

This module is pure (no database, no LLM) so the upload route, the reindex
script and the tests share it.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from langchain.docstore.document import Document

ENTRY_TYPE = "award_entry"
TEXT_TYPE = "award_text"

_PERSIAN_TO_ARABIC = str.maketrans(
    {
        "ی": "ي",  # ی -> ي
        "ھ": "ه",  # ھ -> ه
        "ہ": "ه",  # ہ -> ه
        "ک": "ك",  # ک -> ك
    }
)

# Lost lam before an alef form: "اأ" / "اإ" / "اآ" / "اا" never occur in Arabic.
_LOST_LAM_ALEF = re.compile("ا([أإآا])")
# A lone "ا" word is a "لا" whose lam was lost.
_LONE_ALEF = re.compile(r"(?<!\S)ا(?!\S)")
# A lone "ه" word is "الله" whose ligature glyph lost all but its last letter.
_LONE_HEH = re.compile(r"(?<!\S)ه(?!\S)")
# Words where a mid-word "لا" lost its lam; only forms that are not themselves words.
_LOST_LAM_WORDS = {
    "رحات": "رحلات",
    "الرحات": "الرحلات",
    "ثاث": "ثلاث",
    "الإسام": "الإسلام",
    "الإسامي": "الإسلامي",
    "الإسامية": "الإسلامية",
}
_LOST_LAM_WORD = re.compile(
    r"(?<![؀-ۿ])(?:"
    + "|".join(sorted(map(re.escape, _LOST_LAM_WORDS), key=len, reverse=True))
    + r")(?![؀-ۿ])"
)

_ENTRY = re.compile(
    r"The book\b\s*(?P<title>.*?)\s*"
    r"(?:written by\s*(?P<author>.*?)\s*)?,?\s*"
    r"(?P<status>won|was nominated for)\s+the\s+(?P<award>.+?)\s+award\s+"
    r"for the category\s+(?P<category>.+?)\s+in the year\s+(?P<year>\d{4})\.?",
    re.IGNORECASE | re.DOTALL,
)


def clean_text(text: str) -> str:
    """Repair PDF-extracted awards text: glyphs, lost lams and whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_PERSIAN_TO_ARABIC)
    text = re.sub(r"\s+", " ", text).strip()
    text = _LOST_LAM_ALEF.sub("ال\\1", text)
    text = _LONE_ALEF.sub("لا", text)
    text = _LONE_HEH.sub("الله", text)
    return _LOST_LAM_WORD.sub(lambda m: _LOST_LAM_WORDS[m.group(0)], text)


def _clean_author(author: str) -> str:
    # "Eisa Bakhit,i" / "Alkhamesa Allaw ,y": a letter split off by a stray comma.
    author = re.sub(r"\s*,\s*(\w{1,2})$", r"\1", author.strip())
    return author.strip(" ,.")


def parse_entries(text: str) -> Tuple[List[Dict], str]:
    """
    Every award sentence in cleaned text, in document order, and the text that
    belongs to none of them (headings, notes), whitespace-collapsed.
    """
    entries = []
    leftover = []
    previous_end = 0
    for match in _ENTRY.finditer(text):
        title = match.group("title").strip(" ,.")
        author = match.group("author") or ""
        # A title the PDF moved in front of "The book" sits between the last
        # entry and this one; it belongs to this entry when it has no title.
        stray = text[previous_end : match.start()].strip(" ,.")
        if stray and not title:
            title = stray
            if not author.strip() and "written by" in stray:
                # Right-to-left reordering: "<author> written by <title>".
                author, title = (p.strip(" ,.") for p in stray.split("written by", 1))
        elif stray:
            leftover.append(stray)
        entries.append(
            {
                "title": title,
                "author": _clean_author(author),
                "status": "winner" if match.group("status").lower() == "won" else "nominee",
                "award": match.group("award").strip(),
                "category": match.group("category").strip(),
                "year": int(match.group("year")),
            }
        )
        previous_end = match.end()
    leftover.append(text[previous_end:])
    return entries, re.sub(r"\s+", " ", " ".join(leftover)).strip()


IBN_BATUTA = "Ibn Batuta"
_OPTIONAL_KEYS = ("author_ar", "category_ar", "award_id", "book_id")


def _text(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def entity_to_entry(entity: Dict) -> Optional[Dict]:
    """
    An entry from one record of the admin API's awards list
    (ad_json_ibAwards_list.php), or None when it has no usable year or title.
    """
    try:
        year = int(entity.get("year"))
    except (TypeError, ValueError):
        return None
    title = _text(entity.get("bookName"))
    if not title:
        return None
    author_ar = _text(entity.get("authorName_1"))
    category_ar = _text(entity.get("category_1"))
    return {
        "title": title,
        "author": _text(entity.get("authorName_2")) or author_ar,
        "status": "winner" if entity.get("isWinner") is True else "nominee",
        "award": IBN_BATUTA,
        "category": _text(entity.get("category_2")) or category_ar,
        "year": year,
        "author_ar": author_ar,
        "category_ar": category_ar,
        "award_id": entity.get("awardId"),
        "book_id": entity.get("bookId"),
    }


def entry_to_text(entry: Dict) -> str:
    status = "Winner" if entry["status"] == "winner" else "Nominee"
    category = entry["category"]
    if entry.get("category_ar") and entry["category_ar"] != category:
        category = f"{category} ({entry['category_ar']})"
    author = entry["author"] or "unknown"
    if entry.get("author_ar") and entry["author_ar"] != entry["author"]:
        author = f"{author} ({entry['author_ar']})"
    return (
        f"{status} | {entry['year']} | {entry['award']} Award | "
        f"Category: {category} | "
        f"Book: {entry['title'] or 'untitled'} | "
        f"Author: {author}"
    )


def entry_to_document(entry: Dict) -> Document:
    return Document(
        page_content=entry_to_text(entry),
        metadata={"type": ENTRY_TYPE, **entry},
    )


def build_documents(pages: List[str], text_splitter=None) -> List[Document]:
    """
    Documents to store for an awards file: one per award entry, plus chunks of
    any other text. Pages are joined first so an entry split across a page
    break is still one entry.
    """
    entries, rest = parse_entries(clean_text(" ".join(pages)))
    documents = [entry_to_document(e) for e in entries]

    if len(rest) > 200 or (rest and not documents):
        chunks = text_splitter.split_text(rest) if text_splitter else [rest]
        documents += [
            Document(page_content=chunk, metadata={"type": TEXT_TYPE}) for chunk in chunks
        ]
    return documents


def author_key(entry: Dict) -> str:
    """The same author across entries: the API spells each author one way."""
    name = entry.get("author") or entry.get("author_ar") or ""
    return re.sub(r"\s+", " ", name).strip(" .,").lower()


def _authors(entries: List[Dict]) -> Dict[str, List[Dict]]:
    by_author = defaultdict(list)
    for e in entries:
        if author_key(e):
            by_author[author_key(e)].append(e)
    return by_author


def author_index(entries: List[Dict]) -> str:
    """
    Every author with more than one entry and all of their entries, so
    cross-year questions ("did any 2026 winner win before?") need no scan
    of the whole list.
    """
    lines = []
    for group in _authors(entries).values():
        if len(group) < 2:
            continue
        group = sorted(group, key=lambda e: e["year"])
        first = group[0]
        name = (first["author"] or first.get("author_ar") or "").strip()
        if first.get("author_ar") and first["author_ar"] != name:
            name = f"{name} ({first['author_ar']})"
        wins = sum(e["status"] == "winner" for e in group)
        items = "; ".join(
            f"{e['year']} {'Winner' if e['status'] == 'winner' else 'Nominee'}, "
            f"{e['category']}: {e['title'] or 'untitled'}"
            for e in group
        )
        lines.append(f"- {name}: {len(group)} entries, {wins} wins. {items}")
    if not lines:
        return "Every author has exactly one entry."
    return "\n".join(sorted(lines)) + "\nAuthors not listed here have exactly one entry in the data."


def summarize(entries: List[Dict]) -> str:
    """Exact counts the LLM should quote instead of counting entries itself."""
    if not entries:
        return "No award entries are stored."

    winners = [e for e in entries if e["status"] == "winner"]
    nominees = [e for e in entries if e["status"] == "nominee"]
    years = sorted({e["year"] for e in entries})
    awards = sorted({e["award"] for e in entries})
    missing_years = [y for y in range(years[0], years[-1]) if y not in years]

    by_year = defaultdict(Counter)
    by_category = defaultdict(Counter)
    for e in entries:
        by_year[e["year"]][e["status"]] += 1
        by_category[e["category"]][e["status"]] += 1

    winning_authors = {author_key(e) for e in winners if author_key(e)}
    repeat_winners = sorted(
        group[0]["author"] or group[0].get("author_ar") or ""
        for group in _authors(winners).values()
        if len(group) > 1
    )

    lines = [
        f"Award(s): {', '.join(awards)}",
        f"Years covered: {years[0]} to {years[-1]} (latest year in the data: {years[-1]}; "
        f"years with no entries in between: {', '.join(map(str, missing_years)) or 'none'})",
        f"Total entries: {len(entries)}",
        f"Total winners (books that won): {len(winners)}",
        f"Total nominees (nominated, did not win): {len(nominees)}",
        f"Distinct winning authors: {len(winning_authors)}",
        f"Authors who won more than once: {len(repeat_winners)}"
        + (f" ({', '.join(repeat_winners)})" if repeat_winners else ""),
        "",
        "Per year (winners / nominees):",
    ]
    lines += [
        f"- {y}: {by_year[y]['winner']} winners / {by_year[y]['nominee']} nominees"
        for y in years
    ]
    lines += ["", "Per category, all years (winners / nominees):"]
    lines += [
        f"- {c}: {n['winner']} winners / {n['nominee']} nominees"
        for c, n in sorted(by_category.items())
    ]
    return "\n".join(lines)


_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def years_in(question: str) -> List[int]:
    """Four-digit years (1900–2099) named in a question, Arabic digits included."""
    found = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question.translate(_ARABIC_DIGITS))
    return sorted({int(y) for y in found})


def entry_from_metadata(metadata: Optional[Dict]) -> Optional[Dict]:
    if not metadata or metadata.get("type") != ENTRY_TYPE:
        return None
    entry = {k: metadata.get(k) for k in ("title", "author", "status", "award", "category", "year")}
    entry.update({k: metadata[k] for k in _OPTIONAL_KEYS if metadata.get(k) is not None})
    return entry
