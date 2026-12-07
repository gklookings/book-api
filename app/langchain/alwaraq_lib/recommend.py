"""
Book recommendations from the book list.

"Suggest a thriller" used to search passages of book text and recommend
whichever book a passage happened to match: a 19th-century biographical
dictionary for a 10-year-old girl, a novel that is only discussed inside
another book. Here the choice is made from what each book is: a "card" with
its title, author, subject, language and the book list's description,
embedded once with the same model as the book text.

  build_cards()   embed a card for each book (alwaraq_book_facts.card_*, migration 009)
  shortlist()     the ~20 books that best fit a request, from the cards
The pipeline (alwaraq.py) then has the fast model pick two or three of them.
"""

import math
import re
import time

from psycopg2 import extras

from app.langchain.alwaraq_lib import catalogue_router as cr
from app.langchain.alwaraq_lib import db, retrieval

SHORTLIST = 20
POOL = 80
PREFERRED_SHARE = 14  # of SHORTLIST, in the question's language when no language is asked for
PER_AUTHOR = 2  # the eight volumes of one work are one recommendation
PER_SUBJECT = 4  # "suggest a good book": not twenty books of one kind
POPULARITY_WEIGHT = 0.005  # log1p(visits) nudges, similarity decides
BUILD_PAGE = 200

# Never a good answer to "suggest a book" unless asked for by subject
_REFERENCE = {"Language dictionaries", "Indexes and proofs", "Bibliography", "Grand Totals", "Uncategorized"}

_YOUNG_RE = re.compile(
    r"\b(child|children|kid|kids|boy|boys|girl|girls|teen|teens|teenager|teenagers|young|youth|student|students|"
    r"school|daughter|son|nephew|niece|grandson|granddaughter|grandchild|grandchildren)\b"
    r"|\b(طفل|طفله|اطفال|الاطفال|للاطفال|لطفل|لطفله|ولد|لولد|بنت|لبنت|بنات|فتاه|لفتاه|فتيات|مراهق|مراهقه|"
    r"المراهقين|للمراهقين|طالب|طلاب|ابني|ابنتي|لابني|لابنتي|صغير|صغيره|الصغار|للصغار|حفيد|حفيدي|حفيده|حفيدتي|لحفيدي|لحفيدتي|لاحفادي|"
    r"احفادي)\b|\b(ابن|ابنه|بنت|لابن|لابنه|لبنت) (اخي|اختي)\b"
)
# Young readers get books from these subjects only. Excluding the scholarly
# ones is not enough: "Diverse topics" and "Literature" hold adult poetry and
# love treatises a passage description does not give away.
_FOR_YOUNG = {
    "Stories", "Animal", "Travels", "Geography", "Literature Origins", "Astronomy", "Phytology",
    "Minerals and stones", "Physics", "Proverbs", "Historiography",
}
_YOUNG_HINT = "children's stories, adventures and animals; قصص ومغامرات للأطفال"
_AGE_RE = re.compile(r"\b(\d{1,2})\s*(year|years|yr|yrs|سنه|سنوات|عام|اعوام)\b|\b(age|aged|عمر|عمره|عمرها)\s*(\d{1,2})\b")
_ANOTHER_RE = re.compile(r"\b(another|other|else|more|different|اخر|اخري|غير|المزيد|ثاني|ثانيه)\b")

# The words of the request itself, left out of the topic
_REQUEST_WORDS = cr._words(
    "suggest suggestion recommend recommendation recommendations good best nice great interesting some any a an the",
    "book books novel read reading should shall could would can i we me my you please give for to of in on about",
    "what which one two three 3 2 is are something worth by like similar suggestions suggest ideas novels",
    "اقترح اقترحي اقتراح رشح رشحي ترشيح انصح انصحني تنصح تنصحني علي لي لنا كتاب كتابا كتب الكتب جيد جيدا جميل "
    "ممتع مفيد افضل احسن اجمل اقرا نقرا يقرا تقرا ماذا ما هو هي اريد ممكن من في عن حول بعض واحد مناسب",
)


def _language_name(language: str) -> str:
    return "English" if language == "en" else "Arabic"


def is_young(question: str) -> bool:
    q = cr._norm(question)
    ages = [int(a or b) for a, _, _, b in _AGE_RE.findall(q)]
    if ages:
        return min(ages) < 18
    return bool(_YOUNG_RE.search(q))


def wants_another(question: str) -> bool:
    return bool(_ANOTHER_RE.search(cr._norm(question)))


def parse(question: str) -> dict:
    """What the request asks for: language, subjects, an author, books it is like, a topic."""
    index = cr._index()
    padded = f" {cr._norm(question)} "
    padded, language = cr._take_language(padded)
    padded, subjects = cr._take_subjects(padded, index)
    padded, author = cr._take_author(padded, index)
    padded, like_books, _ = cr._take_titles(padded, index)
    topic = " ".join(w for w in padded.split() if w not in _REQUEST_WORDS and not (
        w.startswith("و") and w[1:] in _REQUEST_WORDS))
    return {
        "language": language, "subjects": subjects, "like_books": like_books,
        "author_books": index["authors"][author]["books"] if author else [],
        "author": author, "young": is_young(question), "topic": topic,
    }


_CARD_COLUMNS = """legacy_bookid AS book_id, title, author, author_ar, subject, subject_ar, language_name,
    total_pages, raw->>'introText' AS intro, COALESCE(NULLIF(raw->>'visits', '')::bigint, 0) AS visits"""


def shortlist(question: str, language: str, exclude: list[str] | None = None,
              content_language: str | None = None, asked: str | None = None) -> tuple[list[dict], dict]:
    """
    (up to SHORTLIST books that fit the request, what was read from it).
    content_language: "en"/"ar" when the understand step read a book language
    the question's own words do not carry (a follow-up "in english").
    asked: the reader's own words when `question` is the rewritten one; a young
    reader named in either counts ("my niece" can be lost in the rewrite).
    """
    p = parse(question)
    if asked and not p["young"]:
        p["young"] = is_young(asked)
    if not p["language"] and content_language in ("en", "ar"):
        p["language"] = _language_name(content_language)
    where, params = ["card_embedding IS NOT NULL"], []
    excluded = list(dict.fromkeys((exclude or []) + p["like_books"]))
    if excluded:
        where.append("legacy_bookid <> ALL(%s)")
        params.append(excluded)
    if p["language"]:
        where.append("language_name = %s")
        params.append(p["language"])
    if p["author_books"]:
        where.append("legacy_bookid = ANY(%s)")
        params.append(p["author_books"])
    if p["subjects"]:
        where.append("subject = ANY(%s)")
        params.append(p["subjects"])
    if p["young"]:
        where.append("subject = ANY(%s)")
        params.append(sorted(_FOR_YOUNG))
    else:
        where.append("(subject IS NULL OR subject <> ALL(%s))")
        params.append(sorted(_REFERENCE - set(p["subjects"])))
    sql_where = " AND ".join(where)
    preferred_language = None if p["language"] or p["author_books"] else _language_name(language)
    topic = f"{p['topic']} {_YOUNG_HINT}".strip() if p["young"] else p["topic"]

    if p["like_books"] or topic:
        if p["like_books"]:  # "a book like Oliver Twist": close to that book's own card
            target = "(SELECT card_embedding FROM alwaraq_book_facts WHERE legacy_bookid = %s)"
            target_params = [p["like_books"][0]]
        else:
            target = "%s::vector"
            target_params = [db.to_vector_literal(retrieval.embed([topic])[0])]
        rows = db.fetch_all(
            f"""SELECT {_CARD_COLUMNS}, 1 - (card_embedding <=> {target}) AS sim
                FROM alwaraq_book_facts WHERE {sql_where}
                ORDER BY card_embedding <=> {target} LIMIT {POOL}""",
            target_params + params + target_params,
        )
        for r in rows:
            r["score"] = float(r["sim"] or 0) + POPULARITY_WEIGHT * math.log1p(r["visits"])
        rows.sort(key=lambda r: -r["score"])
    else:  # "suggest a good book": the most read, in the reader's language and in the others
        rows = []
        for lang_sql in (["language_name = %s"], ["language_name IS DISTINCT FROM %s"]) if preferred_language else [[]]:
            clause = " AND ".join([sql_where] + lang_sql)
            rows += db.fetch_all(
                f"SELECT {_CARD_COLUMNS} FROM alwaraq_book_facts WHERE {clause} ORDER BY visits DESC LIMIT {POOL}",
                params + ([preferred_language] if lang_sql else []),
            )

    picked, per_author, per_subject = [], {}, {}
    for r in rows:
        author, subject = r["author"] or r["book_id"], r["subject"]
        if not p["author_books"] and per_author.get(author, 0) >= PER_AUTHOR:
            continue
        if not (p["like_books"] or topic or p["subjects"]) and per_subject.get(subject, 0) >= PER_SUBJECT:
            continue
        per_author[author] = per_author.get(author, 0) + 1
        per_subject[subject] = per_subject.get(subject, 0) + 1
        picked.append(r)

    if preferred_language:
        # Asked in English, an English reader: mostly books they can read, a few others
        preferred = [r for r in picked if r["language_name"] == preferred_language]
        others = [r for r in picked if r["language_name"] != preferred_language]
        picked = preferred[:PREFERRED_SHARE] + others[: SHORTLIST - min(len(preferred), PREFERRED_SHARE)]
        picked += [r for r in preferred[PREFERRED_SHARE:] if len(picked) < SHORTLIST]
    return picked[:SHORTLIST], p


# ── Cards ────────────────────────────────────────────────────────────────────


def card_text(row: dict, catalogue_row: dict | None = None) -> str:
    c = catalogue_row or {}
    titles = list(dict.fromkeys(t for t in (row.get("title"), c.get("title_ar"), c.get("title_en")) if t))
    authors = list(dict.fromkeys(a for a in (row.get("author"), row.get("author_ar")) if a))
    subjects = list(dict.fromkeys(s for s in (row.get("subject"), row.get("subject_ar")) if s))
    parts = [" / ".join(titles), " / ".join(authors), " / ".join(subjects), row.get("language_name") or "",
             row.get("intro") or ""]
    return ". ".join(p.strip() for p in parts if p and p.strip())


def build_cards(force: bool = False, log=print) -> dict:
    """Embed a card for every book that has none (all of them with force)."""
    started = time.time()
    rows = db.fetch_all(
        f"""SELECT legacy_bookid, title, author, author_ar, subject, subject_ar, language_name,
                   raw->>'introText' AS intro
            FROM alwaraq_book_facts {'' if force else 'WHERE card_embedding IS NULL'}"""
    )
    if not rows:
        return {"built": 0, "seconds": 0}
    catalogue = {c["legacy_bookid"]: c for c in retrieval.get_catalogue() if c.get("legacy_bookid")}
    texts = [card_text(r, catalogue.get(r["legacy_bookid"])) for r in rows]
    vectors = retrieval._get_model().encode(texts, batch_size=64)
    values = [(r["legacy_bookid"], t, db.to_vector_literal(v)) for r, t, v in zip(rows, texts, vectors)]
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            extras.execute_values(
                cur,
                """UPDATE alwaraq_book_facts f
                   SET card_text = v.card_text, card_embedding = v.card_embedding::vector, card_built_at = NOW()
                   FROM (VALUES %s) AS v (legacy_bookid, card_text, card_embedding)
                   WHERE f.legacy_bookid = v.legacy_bookid""",
                values,
                page_size=BUILD_PAGE,
            )
    result = {"built": len(values), "seconds": int(time.time() - started)}
    log(f"[alwaraq] book cards: {result}")
    return result
