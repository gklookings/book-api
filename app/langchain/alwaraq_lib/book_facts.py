"""
Basic facts about each book (author, publisher, publication date, pages,
translator, editor, ...) and the fast answers built from them.

"Who wrote this book?" needs no search: the answer is in the Alwaraq book list.
Asked through the full pipeline it costs four AI calls and 10-15 s, and can
still miss (a title page is not always among the passages found). Here it is
a dictionary lookup.

  sync()        fill alwaraq_book_facts from the book list (json_booklist.php,
                20 books per page), for books already in the collection only;
                facts already stored are left as they are
  try_answer()  the facts asked for, in the reader's language, or None when
                the question is not a plain fact question, the book is not
                known, or a fact asked for is missing (the pipeline then
                answers as usual)
"""

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from app.langchain.alwaraq_lib import db, retrieval
from app.langchain.alwaraq_lib.normalize import normalize_for_match

LIST_URL = os.getenv("ALWARAQ_BOOKLIST_URL", "https://alwaraqapi.electronicvillage.org/json_booklist.php")
SYNC_WORKERS = int(os.getenv("ALWARAQ_BOOK_FACTS_WORKERS", "6"))
MAX_LIST_PAGES = 1000
CACHE_TTL_S = 3600
# A fact question is short. A longer one ("who wrote this book and what does
# he say about Jamaica?") asks for more than the facts can give.
MAX_QUESTION_WORDS = 12
MIN_TITLE_CHARS = 4

_cache: dict = {"at": 0.0, "facts": {}, "titles": []}
_cache_lock = threading.Lock()


# ── Sync from the book list ──────────────────────────────────────────────────

_PLACEHOLDERS = {"", "na", "n/a", "null", "none", "-", "0", "0001-01-01", "0000-00-00"}


def _clean(value) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\\'", "'").replace('\\"', '"').strip().strip("'").strip()
    return None if text.lower() in _PLACEHOLDERS else text


def _row(entity: dict) -> dict:
    pages = entity.get("totalpages")
    return {
        "legacy_bookid": str(entity.get("bookId")),
        "title": _clean(entity.get("name")),
        "author": _clean(entity.get("author")),
        "author_id": entity.get("authorId") or None,
        "publisher": _clean(entity.get("publisher")),
        "publisher_address": _clean(entity.get("publisheraddr")),
        "publishing_date": _clean(entity.get("publishingdate")),
        "edition": _clean(entity.get("editionnum")),
        "translator": _clean(entity.get("translator")),
        "researcher": _clean(entity.get("researcher")),
        "subject": _clean(entity.get("subjectName")),
        "language_name": _clean(entity.get("languageName")),
        "period_id": _clean(entity.get("periodId")),
        "isbn": _clean(entity.get("isbn")),
        "total_pages": int(pages) if str(pages or "").isdigit() and int(pages) > 0 else None,
        "description": _clean(entity.get("additionalInfo")),
        "location_name": _clean(entity.get("locationName")),
        "raw": json.dumps({k: v for k, v in entity.items() if not isinstance(v, (list, dict))}, ensure_ascii=False),
    }


def _list_page(page: int, language: int = 2) -> tuple[list[dict], bool, int]:
    """(books on the page, is it the last page, books upstream). language 1 = Arabic names."""
    for attempt in range(3):
        try:
            data = requests.get(LIST_URL, params={"page": page, "language": language}, timeout=120).json()
            return data.get("entities") or [], bool(data.get("isLastPage")), int(data.get("total") or 0)
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"book list page {page} could not be fetched")


def ensure_table() -> None:
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "migrations", "008_book_facts.sql")
    sql = "\n".join(line for line in open(path, encoding="utf-8") if not line.lstrip().startswith("--"))
    db.execute(sql)


def _whole_list(language: int) -> list[dict]:
    first, last, total = _list_page(1, language)
    entities = list(first)
    if first and not last:
        pages = range(2, min(MAX_LIST_PAGES, -(-total // len(first))) + 1)
        with ThreadPoolExecutor(SYNC_WORKERS) as pool:
            for got, _, _ in pool.map(lambda p: _list_page(p, language), pages):
                entities.extend(got)
    return entities


def sync(log=print) -> dict:
    """Store facts for every collection book that has none yet. Returns counts."""
    started = time.time()
    ensure_table()
    collection = {r["legacy_bookid"] for r in retrieval.get_catalogue(force=True) if r.get("legacy_bookid")}
    have = {r["legacy_bookid"] for r in db.fetch_all("SELECT legacy_bookid FROM alwaraq_book_facts")}

    entities = _whole_list(2)
    rows = {}
    for e in entities:
        book_id = str(e.get("bookId") or "")
        if book_id in collection and book_id not in have:
            rows[book_id] = _row(e)
    if rows:
        cols = list(next(iter(rows.values())))
        values = ", ".join("(" + ", ".join(["%s"] * len(cols)) + ")" for _ in rows)
        params = [r[c] for r in rows.values() for c in cols]
        db.execute(
            f"INSERT INTO alwaraq_book_facts ({', '.join(cols)}) VALUES {values} "
            "ON CONFLICT (legacy_bookid) DO NOTHING",
            params,
        )

    # Arabic names, only where none is stored yet
    missing_ar = {
        r["legacy_bookid"] for r in db.fetch_all(
            "SELECT legacy_bookid FROM alwaraq_book_facts WHERE author_ar IS NULL OR subject_ar IS NULL")
    }
    arabic = 0
    if missing_ar:
        names = {
            str(e.get("bookId")): (_clean(e.get("author")), _clean(e.get("subjectName")))
            for e in _whole_list(1) if str(e.get("bookId") or "") in missing_ar
        }
        if names:  # one statement: row-by-row updates cost a network round trip each
            values = ", ".join(["(%s, %s, %s)"] * len(names))
            params = [x for book_id, (author, subject) in names.items() for x in (book_id, author, subject)]
            arabic = db.execute(
                f"""
                UPDATE alwaraq_book_facts f
                SET author_ar = COALESCE(f.author_ar, v.author_ar), subject_ar = COALESCE(f.subject_ar, v.subject_ar)
                FROM (VALUES {values}) AS v (legacy_bookid, author_ar, subject_ar)
                WHERE f.legacy_bookid = v.legacy_bookid
                """,
                params,
            )
    invalidate()
    listed = {str(e.get("bookId")) for e in entities}
    result = {
        "listed_upstream": len(listed),
        "collection_books": len(collection),
        "already_had_facts": len(have),
        "added": len(rows),
        "arabic_names_added": arabic,
        "collection_books_not_listed": len(collection - listed - have),
        "seconds": int(time.time() - started),
    }
    log(f"[alwaraq] book facts sync: {result}")
    return result


# ── Lookup ───────────────────────────────────────────────────────────────────


def invalidate() -> None:
    _cache["at"] = 0.0


def _load() -> dict:
    if time.time() - _cache["at"] < CACHE_TTL_S:
        return _cache
    with _cache_lock:
        if time.time() - _cache["at"] < CACHE_TTL_S:
            return _cache
        try:
            facts = {r["legacy_bookid"]: r for r in db.fetch_all("SELECT * FROM alwaraq_book_facts")}
        except Exception as e:  # table not created yet: no fast answers, nothing breaks
            print(f"[alwaraq] Book facts unavailable: {e}")
            facts = {}
        titles = []
        for c in retrieval.get_catalogue():
            book_id = c.get("legacy_bookid")
            if not book_id:
                continue
            for t in {c.get("title_ar"), c.get("title_en"), (facts.get(book_id) or {}).get("title")}:
                norm = normalize_for_match(t or "")
                if len(norm) >= MIN_TITLE_CHARS:
                    titles.append((norm, book_id))
        titles.sort(key=lambda x: -len(x[0]))  # longest first
        _cache.update(at=time.time(), facts=facts, titles=titles)
    return _cache


def facts_for(book_id: str) -> dict | None:
    return _load()["facts"].get(book_id)


# ── Which fact is asked for ─────────────────────────────────────────────────

# Matched against normalize_for_match(question): lower case, no punctuation,
# Arabic letter forms folded (مؤلف -> مولف, ة -> ه, ى -> ي).
_FACT_PATTERNS = {
    "author": [
        r"\bwho (is|was) the (author|writer)\b", r"\bwho (wrote|authored)\b(?! about)", r"\b(author|writer) of\b",
        r"\bwho is (this|the|it) book by\b", r"\bwho is it by\b", r"\bwhose book\b",
        r"\bمن (هو )?(مولف|كاتب|صاحب)\b", r"\bمن (الف|صنف)\b", r"\bمن كتب (هذا )?(الكتاب|كتاب)\b",
        r"\b(مولف|كاتب) (هذا )?(الكتاب|كتاب)\b", r"\bلمن (هذا )?الكتاب\b",
    ],
    "published": [
        r"\bwhen (was|is) .{0,40}\b(published|printed|released)\b", r"\b(publication|publishing|release) (date|year)\b",
        r"\bwhat year was .{0,40}\bpublished\b", r"\b(which|what) year\b.{0,40}\bpublished\b",
        r"\bpublished in (which|what) year\b",
        r"\bمتي (نشر|طبع|صدر)", r"\b(تاريخ|سنه) (النشر|نشر|الطبع|طبع|الطباعه|الاصدار|اصدار)\b",
    ],
    "publisher": [
        r"\bwho published\b", r"\bpublisher\b", r"\bpublishing house\b",
        r"\bمن نشر\b", r"\bالناشر\b", r"\bدار (النشر|نشر)\b",
    ],
    "pages": [
        r"\bhow many pages\b", r"\b(number|count) of pages\b", r"\bpage count\b",
        r"\bكم (عدد )?صفح", r"\bعدد (صفحات|الصفحات)\b",
    ],
    "translator": [
        r"\bwho translated\b", r"\btranslator\b", r"\btranslated by\b",
        r"\bمن ترجم\b", r"\bمن (هو )?المترجم\b", r"\bمترجم (هذا )?(الكتاب|كتاب)\b",
    ],
    "researcher": [
        r"\bwho edited\b", r"\beditor of\b", r"\bedited by\b",
        r"\bمن حقق\b", r"\b(المحقق|محقق)\b",
    ],
    "edition": [r"\bwhich edition\b", r"\bedition (number|of)\b", r"\bاي طبعه\b", r"\bرقم الطبعه\b"],
    "isbn": [r"\bisbn\b", r"\bردمك\b"],
    "language": [
        r"\b(what|which) language (is|was) (this|the|it)\b", r"\blanguage of (this|the) book\b",
        r"\bباي لغه\b", r"\bما لغه\b", r"\bلغه (هذا )?الكتاب\b",
    ],
}
_COMPILED = {k: [re.compile(p) for p in ps] for k, ps in _FACT_PATTERNS.items()}
# "What does the author of this book say about Jamaica?" names a fact but asks
# about the text: the pipeline answers that.
_ABOUT_THE_TEXT = re.compile(
    r"\b(say|says|said|think|thinks|thought|describe|describes|described|explain|explains|opinion|views?|"
    r"believe|believes|about|why|يقول|قال|ذكر|يذكر|وصف|يصف|راي|يري|لماذا|كيف|ماذا|عن)\b"
)


def asked_facts(question: str) -> list[str]:
    q = normalize_for_match(question)
    if _ABOUT_THE_TEXT.search(q):
        return []
    return [k for k, ps in _COMPILED.items() if any(p.search(q) for p in ps)]


def _named_books(question_norm: str) -> list[str]:
    padded = f" {question_norm} "
    found, used = [], []
    for title, book_id in _load()["titles"]:
        if f" {title} " in padded and not any(title in u for u in used):
            used.append(title)
            if book_id not in found:
                found.append(book_id)
    return found


def _words_without_titles(question_norm: str, books: list[str]) -> int:
    text = f" {question_norm} "
    for title, book_id in _load()["titles"]:
        if book_id in books:
            text = text.replace(f" {title} ", " ")
    return len(text.split())


# ── The answer ───────────────────────────────────────────────────────────────


_UNKNOWN_DATES = {"2000-01-01", "0001-01-01", "0000-00-00"}


def _year(date: str | None) -> str | None:
    """
    The year of a real publication date. Upstream, 2000-01-01 (873 books) and
    0001-01-01 (418) mean "unknown"; any other YYYY-01-01 is a year-only date
    ("Hawkins’s Voyages": 1878-01-01) and is real.
    """
    if not date or date in _UNKNOWN_DATES:
        return None
    m = re.match(r"(\d{3,4})", date)
    return m.group(1) if m else None


def _title_author(book_id: str, language: str) -> tuple[str, str | None]:
    info = retrieval.get_book_info(book_id) or {}
    facts = facts_for(book_id) or {}
    first, second = ("title_en", "title_ar") if language == "en" else ("title_ar", "title_en")
    title = info.get(first) or info.get(second) or facts.get("title") or book_id
    if language == "en":
        author = info.get("author_en") or facts.get("author") or info.get("author_ar") or facts.get("author_ar")
    else:
        author = info.get("author_ar") or facts.get("author_ar") or info.get("author_en") or facts.get("author")
    return title, author


_ARABIC_LANGUAGE_NAMES = {
    "arabic": "العربية", "english": "الإنجليزية", "french": "الفرنسية", "german": "الألمانية",
    "spanish": "الإسبانية", "italian": "الإيطالية", "dutch": "الهولندية", "portuguese": "البرتغالية",
    "russian": "الروسية", "turkish": "التركية", "persian": "الفارسية", "latin": "اللاتينية",
}


def _sentence(key: str, title: str, author: str | None, f: dict, language: str) -> str | None:
    en = language == "en"
    if key == "author":
        return (f"“{title}” is by {author}." if en else f"كتاب «{title}» من تأليف {author}.") if author else None
    if key == "published":
        year = _year(f.get("publishing_date"))
        if not year:
            return None
        return f"“{title}” was published in {year}." if en else f"نُشر كتاب «{title}» سنة {year}."
    if key == "publisher":
        p = f.get("publisher")
        return (f"“{title}” is published by {p}." if en else f"ناشر كتاب «{title}»: {p}.") if p else None
    if key == "pages":
        n = f.get("total_pages")
        return (f"“{title}” has {n} pages in the Alwaraq edition." if en
                else f"عدد صفحات كتاب «{title}» في نسخة الوراق: {n} صفحة.") if n else None
    if key == "translator":
        t = f.get("translator")
        return (f"“{title}” was translated by {t}." if en else f"ترجم كتاب «{title}»: {t}.") if t else None
    if key == "researcher":
        r = f.get("researcher")
        return (f"“{title}” was edited by {r}." if en else f"حقق كتاب «{title}»: {r}.") if r else None
    if key == "edition":
        e = f.get("edition")
        return (f"This is edition {e} of “{title}”." if en else f"الطبعة: {e} من كتاب «{title}».") if e else None
    if key == "isbn":
        i = f.get("isbn")
        return (f"The ISBN of “{title}” is {i}." if en else f"ردمك كتاب «{title}»: {i}.") if i else None
    if key == "language":
        lang = f.get("language_name")
        if lang and not en:
            lang = _ARABIC_LANGUAGE_NAMES.get(lang.lower(), lang)
        return (f"“{title}” is written in {lang}." if en else f"كتاب «{title}» مكتوب باللغة {lang}.") if lang else None
    return None


def try_answer(question: str, language: str, document_id: str | None, context_book_id: str | None) -> dict | None:
    """
    {"books": [ids], "summary": text, "facts": [{"book_id", "title", "author", "text"}], "asked": [keys]},
    or None to let the full pipeline answer.
    """
    asked = asked_facts(question)
    if not asked:
        return None
    q = normalize_for_match(question)
    if document_id:
        books = [document_id]
    else:
        books = _named_books(q)[:3] or ([context_book_id] if context_book_id else [])
    if not books or _words_without_titles(q, books) > MAX_QUESTION_WORDS:
        return None
    facts, sentences = [], []
    for book_id in books:
        f = facts_for(book_id) or {}
        title, author = _title_author(book_id, language)
        lines = [_sentence(k, title, author, f, language) for k in asked]
        if any(line is None for line in lines):
            return None  # a fact asked for is not known: the books themselves may say
        text = " ".join(lines)
        sentences.append(text)
        facts.append({"book_id": book_id, "title": title, "author": author, "text": text})
    return {"books": books, "summary": " ".join(sentences), "facts": facts, "asked": asked}
