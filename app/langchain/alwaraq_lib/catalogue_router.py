"""
Questions answered without searching the books: layers 0 and 1 of the
question router (layer 2, the rewritten question, is in alwaraq.py).

  Layer 0  not a question: a greeting, thanks, goodbye, an email address,
           keyboard noise, "is something wrong?"
  Layer 1  a question the book list answers:
             book_fact     "who wrote this book?" (book_facts)
             book_lookup   "do you have لسان العرب?", or just a title
             author_books  "books by al-Jahiz", "كتاب الجاحظ"
             listing       "how many books are in the library?",
                           "do you have dictionaries?"
             recommend     "suggest a thriller": the pipeline recommends from
                           book cards (recommend.py), not from book text

Every rule passes a question on rather than risk a wrong answer. A layer 1
answer needs all of:
  - nothing in the question asks about the text. Above all, "which book has
    this line / phrase / verse", a quoted passage, "where is X mentioned": only
    the deep search can find a line in the books, so those always go there;
  - the book, author or subject it names is found in the catalogue;
  - every word left once that name is taken out is a word the question's shape
    allows ("do you have", "books by", "how many"). "books by al-Jahiz about
    animals" leaves "about animals", and goes to the deep search.

  decide(question, ...)  the kind of question and what it names, or None (deep)
  route(question, ...)   the answer, or None to run the deep pipeline
"""

import json
import re
import threading
import time

from app.langchain.alwaraq_lib import book_facts, retrieval
from app.langchain.alwaraq_lib.normalize import normalize_for_match

CACHE_TTL_S = 3600
MAX_QUESTION_WORDS = 20
MAX_LISTED = 8
MIN_TITLE_CHARS = 4
MIN_AUTHOR_KEY_CHARS = 4

_cache: dict = {"at": 0.0, "index": None}
_cache_lock = threading.Lock()

_CONJ_RE = re.compile(r"(?<!\S)و (?=\S)")


def _norm(text: str | None) -> str:
    """normalize_for_match, and "و زهرة" written as "وزهرة" (titles are typed both ways)."""
    return _CONJ_RE.sub("و", normalize_for_match(text or ""))


def _words(*phrases: str) -> set[str]:
    return {w for p in phrases for w in _norm(p).split()}


# ── Layer 0: not a question ──────────────────────────────────────────────────

_GREETING = _words("hi hii hiii hello helo hey hai yo salam salaam good morning evening afternoon",
                   "السلام عليكم مرحبا اهلا أهلا هلا سلام صباح مساء الخير النور")
_THANKS = _words("thanks thank you thx ty much great nice ok okay cool",
                 "شكرا شكراً جزيلا مشكور يعطيك العافية تمام اوكي حلو ممتاز")
_BYE = _words("bye goodbye see you later", "وداعا مع السلامة الى اللقاء إلى")
_TEST = _words("test testing", "تجربة اختبار")
_SMALL_TALK = _GREETING | _THANKS | _BYE | _TEST
_EMAIL_RE = re.compile(r"^\S+@\S+\.\S+$")
_URL_RE = re.compile(r"^(https?://|www\.)\S+$", re.IGNORECASE)
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_COMPLAINT_RE = re.compile(
    r"\b(مشكله|خلل|عطل)\b|\b(not working|is (something|anything) wrong|broken|doesnt work|does not work)\b")
_COMPLAINT_WORDS = _words("هل عل هناك في يوجد توجد عندكم لديكم البحث بالبحث الموقع التطبيق مشكلة خلل عطل",
                          "is something anything wrong broken not working search the site app doesnt does work")


def _not_a_question(question: str) -> str | None:
    raw = question.strip()
    if not _LETTER_RE.search(raw) or _EMAIL_RE.match(raw) or _URL_RE.match(raw):
        return "noise"
    words = _norm(raw).split()
    if len(words) == 1 and ((len(words[0]) >= 3 and len(set(words[0])) == 1)
                            or (len(words[0]) >= 5 and len(set(words[0])) <= 2)):
        return "noise"  # "ffffff", "هههه", "asasas" (not "هرة": a real word)
    if len(words) <= 5 and set(words) <= _SMALL_TALK:
        if set(words) & _BYE:
            return "bye"
        if set(words) & _THANKS:
            return "thanks"
        return "greeting"
    if len(words) <= 7 and _COMPLAINT_RE.search(" ".join(words)) and set(words) <= _COMPLAINT_WORDS:
        return "complaint"
    return None


_REPLIES = {
    "greeting": ("Hello! Ask me about the books in the Alwaraq library: an author, a book, or what a book says.",
                 "أهلاً! اسألني عن كتب مكتبة الوراق: عن مؤلف أو كتاب أو عمّا يقوله كتاب ما."),
    "thanks": ("You're welcome! Ask me anything else about the library's books.",
               "عفواً! اسألني عن أي شيء آخر في كتب المكتبة."),
    "bye": ("Goodbye! Come back any time with a question about the library's books.",
            "مع السلامة! عُد متى شئت بسؤال عن كتب المكتبة."),
    "complaint": ("Sorry for the trouble. Please ask your question again; naming the book or the person you mean "
                  "helps me find the answer.",
                  "نعتذر عن ذلك. أعد طرح سؤالك من فضلك؛ ذِكر الكتاب أو الشخص المقصود يساعدني على إيجاد الجواب."),
    "noise": ("I didn't catch a question there. Ask me about a book, an author or a topic in the Alwaraq library.",
              "لم أفهم السؤال. اسألني عن كتاب أو مؤلف أو موضوع في مكتبة الوراق."),
}
_EXAMPLES = (
    ["Who was Ibn Battuta?", "What books by al-Jahiz are in the library?", "How many books are in the library?"],
    ["من هو ابن بطوطة؟", "ما كتب الجاحظ الموجودة في المكتبة؟", "كم كتاباً في المكتبة؟"],
)


# ── Questions only the books can answer ──────────────────────────────────────
# Asked for a line, a phrase, a quotation or where something is mentioned:
# the deep search finds it in the text. Checked before every other rule.

_ABOUT_A_LINE_RE = re.compile("|".join([
    r"\b(which|what) (book|books|work|works|text|texts|source|sources) (has|have|contains?|containing|includes?|"
    r"including|mentions?|mentioning|says?|said|uses?|quotes?|talks?|discuss(es)?|is (this|that|it|the) (from|in))\b",
    r"\bin (which|what) (book|books|work|text|source)s?\b",
    r"\bwhere (is|was|are|does|did|do|can|could)\b",
    r"\bwho said\b",
    r"\b(line|lines|phrase|phrases|quote|quotes|quotation|quotations|verse|verses|sentence|sentences|passage|"
    r"passages|saying|sayings|paragraph|couplet|excerpt|words|mention|mentions|mentioned)\b",
    r"\b(which|what) page\b",
    r"\bفي (اي|ايه) (كتاب|كتب|الكتب|مصدر|مرجع|صفحه)\b",
    r"\bاي (كتاب|الكتب|كتب|مصدر) (فيه|فيها|يحتوي|تحتوي|ورد|وردت|ذكر|ذكرت|يذكر|تذكر|جاء|جاءت|يتحدث|تتحدث|"
    r"يتناول|تتناول|قال|قيل)\b",
    r"\b(اين|وين) (اجد|نجد|يوجد|توجد|ورد|وردت|ذكر|ذكرت|جاء|جاءت|قيل)\b",
    r"\bمن (القائل|قائل|قال)\b",
    r"\b(عباره|العباره|جمله|الجمله|بيت|البيت|ابيات|الابيات|نص|النص|اقتباس|اقتباسات|مقوله|المقوله|قول|سطر|"
    r"فقره|الفقره|كلمه|كلمات|قصيده|القصيده|شطر|ورد|وردت|ذكر|ذكرت)\b",
]))
# A quotation mark opens after a space or the start, and closes before a space,
# punctuation or the end: the apostrophes in "What's" and "author's" are not quotes.
_QUOTED_RE = re.compile(
    r"(?:^|(?<=[\s(\[:،,]))[\"“”«»„‘’']([^\"“”«»„‘’']+?)[\"“”«»„‘’'](?=$|[\s.,!?؟،:;)\]])")


def _asks_about_a_line(question: str, titles: set[str]) -> bool:
    if _ABOUT_A_LINE_RE.search(_norm(question)):
        return True
    for span in _QUOTED_RE.findall(question):  # a quoted passage, unless it is a title
        if len(_norm(span).split()) >= 3 and _norm(span) not in titles:
            return True
    return False


# ── What each kind of question may contain besides the name ─────────────────

_FILLER = _words("the a an of in on is are there any some all please me i we you your this that these those",
                 "do does did have has can could would show give tell list find get",
                 "هل في من لي لنا اريد أريد ابغى ابغي ممكن عندكم لديكم عندك لديك يا رجاء فضلك الى إلى هذا هذه ال")
_LIBRARY = _words("library alwaraq collection here your", "المكتبة مكتبة الوراق الورق مكتبتكم")
_LOOKUP_VERBS = _words("have got available exist exists", "يتوفر متوفر متوفرة يوجد توجد موجود موجودة عندكم لديكم")
_BOOK_WORD = _words("book", "كتاب الكتاب مجلد")
_LOOKUP_WORDS = _FILLER | _LIBRARY | _LOOKUP_VERBS | _BOOK_WORD | _words("called named titled", "بعنوان اسمه")

_AUTHOR_BOOK_WORDS = _words("books book works work writings written wrote write writes authored",
                            "كتب كتاب الكتب مولفات مؤلفات مولفاته مصنفات اعمال أعمال كتابات الف ألف صنف")
_AUTHOR_WORDS = (_FILLER | _LIBRARY | _AUTHOR_BOOK_WORDS
                 | _words("by other else what which how many number list available that he she has",
                          "ما هي اهم أهم ابرز أبرز جميع كل قائمة ماذا كم عدد الموجودة المتوفرة التي الذي له لها "
                          "كتبها كتبه ألفها الفها ألفه الفه صنفها صنفه"))

_COUNT_WORDS = _words("how many number count total", "كم عدد")
_OVERVIEW_WORDS = _words("list what which kinds types subjects topics categories genres",
                         "قائمة قائمه ما انواع أنواع مواضيع المواضيع اقسام أقسام الاقسام")
_LISTING_BOOK_WORDS = _words("books book titles", "كتب الكتب كتاب كتابا كتاباً")
_PLURAL_BOOK_WORDS = _words("books titles", "كتب الكتب")
# "What is this book about?" is about one book, never a list of the library
_ONE_BOOK_RE = re.compile(r"\b(this|that) (\w+ )?(book|novel|work)\b|\b(هذا|ذلك) (ال)?كتاب\b|\bالكتاب (هذا|ذلك)\b")
_LISTING_WORDS = (_FILLER | _LIBRARY | _COUNT_WORDS | _OVERVIEW_WORDS | _LISTING_BOOK_WORDS | _LOOKUP_VERBS
                  | _words("much about on available", "عن حول الموجودة موجودة المتوفرة متوفرة المتاحة متاحة "
                           "اعطني اعطيني أعطني اعرض"))

# The book list's language names ("English", "French", ...): the catalogue's
# own `language` only tells Arabic from everything else.
_LANGUAGE_KEYS = {
    "English": ["english", "in english", "بالانجليزيه", "الانجليزيه", "انجليزي", "انجليزيه", "باللغه الانجليزيه"],
    "Arabic": ["arabic", "in arabic", "بالعربيه", "العربيه", "عربي", "عربيه", "باللغه العربيه"],
    "French": ["french", "in french", "بالفرنسيه", "الفرنسيه", "فرنسي", "فرنسيه"],
    "German": ["german", "in german", "بالالمانيه", "الالمانيه", "الماني", "المانيه"],
    "Spanish": ["spanish", "in spanish", "بالاسبانيه", "الاسبانيه", "اسباني", "اسبانيه"],
    "Italian": ["italian", "in italian", "بالايطاليه", "الايطاليه", "ايطالي", "ايطاليه"],
    "Chinese": ["chinese", "in chinese", "بالصينيه", "الصينيه", "صيني", "صينيه"],
    "Japanese": ["japanese", "in japanese", "باليابانيه", "اليابانيه", "ياباني", "يابانيه"],
}
_ARABIC_LANGUAGE_NAMES = {**book_facts._ARABIC_LANGUAGE_NAMES, "chinese": "الصينية", "japanese": "اليابانية"}

# Subject words readers use, for the book list's subjects. Only safe ones:
# "novels" is not mapped to "Stories", whose 24 books are not the library's novels.
_SUBJECT_SYNONYMS = {
    "Travels": ["travel", "travels", "travel books", "travel writing", "رحلات", "الرحلات", "ادب الرحلات"],
    "Language dictionaries": ["dictionary", "dictionaries", "lexicon", "lexicons", "قاموس", "قواميس", "القواميس",
                              "معجم", "معاجم", "المعاجم"],
    "Poetic Anthology": ["poetry", "poems", "شعر", "الشعر", "قصائد", "دواوين"],
    "Studies in poetry": ["poetry", "شعر", "الشعر"],
    "Poetry&Poets": ["poetry", "poets", "الشعر", "الشعراء"],
    "Historiography": ["history", "تاريخ", "التاريخ"],
    "Philosophy": ["philosophy", "فلسفه", "الفلسفه"],
    "Stories": ["stories", "tales", "قصص", "القصص", "حكايات"],
    "Animal": ["animals", "animal", "حيوان", "حيوانات", "الحيوانات"],
    "Geography": ["geography", "جغرافيا", "الجغرافيا"],
    "Medicine": ["medicine", "طب", "الطب"],
    "Astronomy": ["astronomy", "فلك", "الفلك"],
    "Biography of the Prophet": ["seerah", "sira", "السيره", "السيره النبويه"],
    "Sufism/Islamic mysticism": ["sufism", "تصوف", "التصوف"],
    "Proverbs": ["proverbs", "امثال", "الامثال"],
    "Rhetoric": ["rhetoric", "بلاغه", "البلاغه"],
    "Politics": ["politics", "سياسه", "السياسه"],
    "Genealogy": ["genealogy", "انساب", "الانساب"],
    "Jurisprudence": ["fiqh", "jurisprudence", "فقه", "الفقه"],
}
_NOT_A_SUBJECT = {"Uncategorized", "Diverse topics", "Other topics", "Grand Totals"}
_AUTHOR_KEY_STOP = _words("unknown anonymous various alwaraq ibn abu al bin", "مجهول الوراق ابن ابو بن ال عبد")
# "Unknown Author", "المؤلف مجهول": not a person anyone asks for by name
_NO_AUTHOR_RE = re.compile(r"\b(unknown|anonymous|various|مجهول|مجهولة|متعددون|عدة)\b")

# "In what order should I read Ibn Khaldun?" is a reading plan, not a recommendation
_READING_ORDER_RE = re.compile(r"\b(order|sequence|first|start with|begin with|ترتيب|بالترتيب|ابدا|اولا)\b")
_RECOMMEND_RE = re.compile(
    r"\b(suggest|recommend|recommendation|recommendations)\b|\bwhat (should|shall|can|could) (i|we|she|he|they) read\b"
    r"|\b(good|best|nice|interesting|great) (english |arabic )?books?\b|\bbooks? for (a|an|my)?\s?\w+\b"
    r"|\b(اقترح|اقترحي|اقتراح|رشح|رشحي|ترشيح|انصح|انصحني|تنصح|تنصحني)\b|\bماذا (اقرا|نقرا|يقرا|تقرا)\b"
    r"|\b(افضل|احسن|اجمل) (كتاب|الكتب|كتب)\b|\bكتاب (مناسب|جيد|جميل|ممتع)\b"
)


# ── The catalogue index ──────────────────────────────────────────────────────


def build_index(catalogue: list[dict], facts: dict[str, dict]) -> dict:
    """Titles, authors and subjects of the collection, normalized for matching."""
    titles: list[tuple[str, str]] = []
    authors: dict[str, dict] = {}
    subjects: dict[str, dict] = {}
    books: dict[str, dict] = {}
    for c in catalogue:
        book_id = c.get("legacy_bookid")
        if not book_id:
            continue
        f = facts.get(book_id) or {}
        raw = f.get("raw") or {}
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = {}
        for t in {c.get("title_ar"), c.get("title_en"), f.get("title")}:
            n = _norm(t)
            if len(n) >= MIN_TITLE_CHARS:
                titles.append((n, book_id))
        names = [x for x in (c.get("author_en"), c.get("author_ar"), f.get("author"), f.get("author_ar")) if x]
        if names:
            identity = f"id:{f['author_id']}" if f.get("author_id") else f"name:{_norm(names[0])}"
            a = authors.setdefault(identity, {"names": set(), "books": []})
            a["names"].update(names)
            a["books"].append(book_id)
        subject = f.get("subject")
        if subject and subject not in _NOT_A_SUBJECT:
            s = subjects.setdefault(subject, {"en": subject, "ar": f.get("subject_ar"), "books": []})
            s["books"].append(book_id)
        try:
            visits = int(raw.get("visits") or 0)
        except (TypeError, ValueError):
            visits = 0
        lang_name = f.get("language_name") or {"ar": "Arabic", "en": "English"}.get(c.get("language") or "")
        books[book_id] = {"language": lang_name, "subject": subject, "visits": visits}
    titles = sorted(set(titles), key=lambda x: -len(x[0]))

    authors = {i: a for i, a in authors.items() if not any(_NO_AUTHOR_RE.search(_norm(n)) for n in a["names"])}
    # Who uses each word and pair of words anywhere in their name: a short
    # name is only taken when nobody else's name contains it ("الجاحظ" is
    # al-Jahiz; "احمد" or "abbas" is a dozen people, and names nobody).
    word_owners: dict[str, set[str]] = {}
    for identity, a in authors.items():
        for name in a["names"]:
            toks = _norm(name).split()
            for part in toks + [" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)]:
                word_owners.setdefault(part, set()).add(identity)
    key_owners: dict[str, set[str]] = {}
    for identity, a in authors.items():
        for name in a["names"]:
            n = _norm(name)
            toks = n.split()
            keys = {n} if len(n) >= MIN_AUTHOR_KEY_CHARS else set()
            if len(toks) >= 2 and len(word_owners.get(" ".join(toks[-2:]), ())) == 1:
                keys.add(" ".join(toks[-2:]))
            if (toks and len(toks[-1]) >= MIN_AUTHOR_KEY_CHARS and toks[-1] not in _AUTHOR_KEY_STOP
                    and len(word_owners.get(toks[-1], ())) == 1):
                keys.add(toks[-1])
            for k in keys:
                key_owners.setdefault(k, set()).add(identity)
    # a word the question shapes use ("book") is never a name
    vocab = _LOOKUP_WORDS | _AUTHOR_WORDS | _LISTING_WORDS
    author_keys = {k: next(iter(v)) for k, v in key_owners.items() if len(v) == 1 and k not in vocab}

    subject_keys: dict[str, set[str]] = {}
    for subject, s in subjects.items():
        for k in [s["en"], s["ar"], *_SUBJECT_SYNONYMS.get(subject, [])]:
            n = _norm(k)
            if n:
                subject_keys.setdefault(n, set()).add(subject)

    return {
        "titles": titles, "title_set": {t for t, _ in titles},
        "authors": authors, "author_keys": sorted(author_keys.items(), key=lambda x: -len(x[0])),
        "subjects": subjects, "subject_keys": sorted(subject_keys.items(), key=lambda x: -len(x[0])),
        "books": books, "total": len(books),
    }


def invalidate() -> None:
    _cache["at"] = 0.0


def _index() -> dict:
    if _cache["index"] is not None and time.time() - _cache["at"] < CACHE_TTL_S:
        return _cache["index"]
    with _cache_lock:
        if _cache["index"] is None or time.time() - _cache["at"] >= CACHE_TTL_S:
            _cache["index"] = build_index(retrieval.get_catalogue(), book_facts._load()["facts"])
            _cache["at"] = time.time()
    return _cache["index"]


# ── Finding names in a question ─────────────────────────────────────────────


def _take(padded: str, key: str) -> tuple[str, bool]:
    """Remove `key` (or "و" + key) from " question " as a whole phrase."""
    for form in (f" {key} ", f" و{key} "):
        if form in padded:
            return padded.replace(form, " ", 1), True
    return padded, False


def _take_titles(padded: str, index: dict) -> tuple[str, list[str], list[str]]:
    found_books, found_titles = [], []
    for title, book_id in index["titles"]:
        if title in found_titles:  # the same title held by several books (volumes)
            found_books.append(book_id)
            continue
        padded2, hit = _take(padded, title)
        if hit:
            padded = padded2
            found_titles.append(title)
            found_books.append(book_id)
    return padded, list(dict.fromkeys(found_books)), found_titles


def _take_author(padded: str, index: dict) -> tuple[str, str | None]:
    for key, identity in index["author_keys"]:
        padded2, hit = _take(padded, key)
        if hit:
            return padded2, identity
    return padded, None


def _take_subjects(padded: str, index: dict) -> tuple[str, list[str]]:
    found: list[str] = []
    for key, subjects in index["subject_keys"]:
        padded2, hit = _take(padded, key)
        if hit:
            padded = padded2
            found += [s for s in sorted(subjects) if s not in found]
    return padded, found


def _take_language(padded: str) -> tuple[str, str | None]:
    for lang, keys in _LANGUAGE_KEYS.items():
        for k in sorted(keys, key=len, reverse=True):
            padded2, hit = _take(padded, _norm(k))
            if hit:
                return padded2, lang
    return padded, None


def _only(padded: str, allowed: set[str]) -> bool:
    """Every word left is allowed (a leading "و" — "and" — ignored)."""
    for w in padded.split():
        if w not in allowed and not (w.startswith("و") and w[1:] in allowed):
            return False
    return True


# ── Deciding ─────────────────────────────────────────────────────────────────


def decide(question: str, language: str, document_id: str | None, context_book_id: str | None,
           facts: bool = True, router: bool = True, assume_recommend: bool = False) -> dict | None:
    """
    {"kind": ..., ...what it names} or None for the deep pipeline.
    kind: not_a_question | book_fact | book_lookup | author_books | listing | recommend
    assume_recommend: the understand step found the reader asking what to read
    (layer 2), so no recommendation wording is needed; the other rules still apply.
    """
    question = (question or "").strip()
    if not question:
        return None
    if router:
        kind = _not_a_question(question)
        if kind:
            return {"kind": "not_a_question", "reply": kind}
    index = _index()
    if _asks_about_a_line(question, index["title_set"]):
        return None
    if facts:
        found = book_facts.try_answer(question, language, document_id, context_book_id)
        if found:
            return {"kind": "book_fact", "facts": found}
    if not router:
        return None

    q = _norm(question)
    if len(q.split()) > MAX_QUESTION_WORDS:
        return None
    if _RECOMMEND_RE.search(q) or (assume_recommend and not _READING_ORDER_RE.search(q)):
        return {"kind": "recommend"}
    padded = f" {q} "

    # an author's books: "books by al-Jahiz", "كتاب الجاحظ", "ماذا كتب الجاحظ"
    rest, author = _take_author(padded, index)
    if author and _only(rest, _AUTHOR_WORDS) and set(rest.split()) & _AUTHOR_BOOK_WORDS:
        rest2, lang = _take_language(rest)
        return {"kind": "author_books", "author": author, "language": lang}

    # is a book in the library: "do you have لسان العرب?", or a title alone
    rest, books, titles = _take_titles(padded, index)
    if books and _only(rest, _LOOKUP_WORDS):
        left = set(rest.split())
        asked = bool(left & _LOOKUP_VERBS)
        bare = not asked and (left <= _BOOK_WORD | _FILLER) and (
            bool(left & _BOOK_WORD) or all(len(t.split()) >= 2 for t in titles))
        if asked or bare:
            return {"kind": "book_lookup", "books": books[:MAX_LISTED]}

    # what the library holds: counts, subjects, a list
    if _ONE_BOOK_RE.search(q):
        return None
    rest, lang = _take_language(padded)
    rest, subjects = _take_subjects(rest, index)
    if not _only(rest, _LISTING_WORDS):
        return None
    left = set(rest.split())
    if subjects:
        if left & (_LISTING_BOOK_WORDS | _LOOKUP_VERBS | _COUNT_WORDS | _OVERVIEW_WORDS):
            return {"kind": "listing", "subjects": subjects, "language": lang}
        return None
    if left & _COUNT_WORDS and left & _LISTING_BOOK_WORDS:
        return {"kind": "listing", "subjects": [], "language": lang, "count_only": True}
    if lang and left & _PLURAL_BOOK_WORDS:  # "do you have French books?"
        return {"kind": "listing", "subjects": [], "language": lang}
    if left & _PLURAL_BOOK_WORDS and left & (_OVERVIEW_WORDS | _LIBRARY):
        return {"kind": "listing", "subjects": [], "language": lang}
    return None


# ── Answers ──────────────────────────────────────────────────────────────────


def _ranked(book_ids: list[str], index: dict, language: str | None = None) -> list[str]:
    books = index["books"]
    ids = [b for b in dict.fromkeys(book_ids) if b in books and (language is None or books[b]["language"] == language)]
    return sorted(ids, key=lambda b: -books[b]["visits"])


def _item(book_id: str, language: str) -> dict:
    title, author = book_facts._title_author(book_id, language)
    return {"book_id": book_id, "title": title, "author": author}


def _quoted(title: str, en: bool) -> str:
    return f"“{title}”" if en else f"«{title}»"


def _book_list(items: list[dict], en: bool, start: int = 1) -> str:
    parts = []
    for i, it in enumerate(items, start):
        by = (f" by {it['author']}" if en else f" ({it['author']})") if it.get("author") else ""
        parts.append(f"{_quoted(it['title'], en)}{by} [P{i}]")
    return ("; " if en else "؛ ").join(parts)


def _subject_name(subject: str, index: dict, en: bool) -> str:
    s = index["subjects"].get(subject) or {}
    return s.get("en") if en else (s.get("ar") or s.get("en"))


def _language_name(lang: str | None, en: bool) -> str:
    if not lang:
        return ""
    return lang if en else _ARABIC_LANGUAGE_NAMES.get(lang.lower(), lang)


def _answer_lookup(d: dict, index: dict, language: str) -> dict:
    en = language == "en"
    items = [_item(b, language) for b in d["books"]]
    for it in items:
        f = book_facts.facts_for(it["book_id"]) or {}
        subject = _subject_name(index["books"].get(it["book_id"], {}).get("subject") or "", index, en)
        details = [x for x in (subject, (f"{f['total_pages']} pages" if en else f"{f['total_pages']} صفحة")
                                if f.get("total_pages") else None) if x]
        it["details"] = details
    if len(items) == 1:
        it = items[0]
        by = (f" by {it['author']}" if en else f" تأليف {it['author']}") if it["author"] else ""
        extra = f" ({(', ' if en else '، ').join(it['details'])})" if it["details"] else ""
        summary = (f"Yes, the library has {_quoted(it['title'], True)}{by}{extra}. [P1]" if en
                   else f"نعم، كتاب {_quoted(it['title'], False)}{by} موجود في المكتبة{extra}. [P1]")
        follow = (["What is this book about?", "How many pages does this book have?"] if en
                  else ["ما موضوع هذا الكتاب؟", "كم عدد صفحات هذا الكتاب؟"])
    else:
        summary = (f"Yes, the library has {len(items)} matching books: {_book_list(items, True)}." if en
                   else f"نعم، في المكتبة {len(items)} كتب بهذا العنوان: {_book_list(items, False)}.")
        follow = []
    return {"summary": summary, "items": items, "follow_ups": follow}


def _answer_author_books(d: dict, index: dict, language: str) -> dict | None:
    en = language == "en"
    a = index["authors"][d["author"]]
    ids = _ranked(a["books"], index, d.get("language"))
    if not ids:
        return None  # nothing by them in that language: let the books answer
    items = [_item(b, language) for b in ids[:MAX_LISTED]]
    name = next((it["author"] for it in items if it["author"]), None) or sorted(a["names"])[0]
    more = len(ids) - len(items)
    lang = _language_name(d.get("language"), en)
    if en:
        head = f"The library has {len(ids)} {lang + ' ' if lang else ''}book{'s' if len(ids) != 1 else ''} by {name}"
        summary = f"{head}: {_book_list(items, True)}" + (f", and {more} more." if more else ".")
        follow = [f"Who was {name}?", f"What is {_quoted(items[0]['title'], True)} about?"]
    else:
        head = f"عدد كتب {name} في المكتبة{(' باللغة ' + lang) if lang else ''}: {len(ids)}"
        summary = f"{head}، وهي: {_book_list(items, False)}" + (f"، و{more} غيرها." if more else ".")
        follow = [f"من هو {name}؟", f"ما موضوع كتاب {_quoted(items[0]['title'], False)}؟"]
    # the list names each book with its author; drop the repeated name
    for it in items:
        it["author"] = it["author"] or name
    summary = summary.replace(f" by {name} [P", " [P").replace(f" ({name}) [P", " [P")
    return {"summary": summary, "items": items, "follow_ups": follow}


def _answer_listing(d: dict, index: dict, language: str) -> dict:
    en = language == "en"
    lang = d.get("language")
    lang_name = _language_name(lang, en)
    books = index["books"]
    if d["subjects"]:
        ids = _ranked([b for s in d["subjects"] for b in index["subjects"][s]["books"]], index, lang)
        names = ", ".join(_subject_name(s, index, en) for s in d["subjects"]) if en else \
            "، ".join(_subject_name(s, index, en) for s in d["subjects"])
        if not ids:
            summary = (f"The library has no {lang_name + ' ' if lang_name else ''}books listed under {names}." if en
                       else f"لا توجد في المكتبة كتب{(' باللغة ' + lang_name) if lang_name else ''} مصنفة تحت {names}.")
            return {"summary": summary, "items": [], "follow_ups": []}
        items = [_item(b, language) for b in ids[:MAX_LISTED]]
        if en:
            summary = (f"The library has {len(ids)} {lang_name + ' ' if lang_name else ''}book"
                       f"{'s' if len(ids) != 1 else ''} under {names}, for example: {_book_list(items, True)}.")
            follow = [f"Suggest a good book about {names.split(',')[0].lower()}"]
        else:
            summary = (f"في المكتبة {len(ids)} من الكتب{(' باللغة ' + lang_name) if lang_name else ''} "
                       f"في {names}، منها: {_book_list(items, False)}.")
            follow = [f"اقترح كتاباً جيداً في {names.split('، ')[0]}"]
        return {"summary": summary, "items": items, "follow_ups": follow}

    ids = [b for b in books if lang is None or books[b]["language"] == lang]
    if lang:
        summary = (f"The library has {len(ids)} books in {lang_name}." if en
                   else f"في المكتبة {len(ids)} كتاباً باللغة {lang_name}.")
        if not d.get("count_only") and ids:
            items = [_item(b, language) for b in _ranked(ids, index)[:MAX_LISTED]]
            summary = summary[:-1] + (f", for example: {_book_list(items, True)}." if en
                                      else f"، منها: {_book_list(items, False)}.")
            return {"summary": summary, "items": items, "follow_ups": []}
    else:
        counts: dict[str, int] = {}
        for b in books.values():
            if b["language"]:
                counts[b["language"]] = counts.get(b["language"], 0) + 1
        top = sorted(counts.items(), key=lambda x: -x[1])[:6]
        parts = [f"{n} in {name}" if en else f"{n} ب{_language_name(name, False)}" for name, n in top]
        summary = (f"The library has {len(ids)} books: {', '.join(parts)}." if en
                   else f"في المكتبة {len(ids)} كتاباً: {'، '.join(parts)}.")
    if not d.get("count_only"):
        top = sorted(((s, len([b for b in v["books"] if b in ids])) for s, v in index["subjects"].items()),
                     key=lambda x: -x[1])[:6]
        listed = [f"{_subject_name(s, index, en)} ({n})" for s, n in top if n]
        if listed:
            summary += (f" The largest subjects are {', '.join(listed)}." if en
                        else f" أكبر موضوعاتها: {'، '.join(listed)}.")
    follow = (["What travel books are in the library?", "Do you have dictionaries?"] if en
              else ["ما كتب الرحلات الموجودة في المكتبة؟", "هل توجد معاجم؟"])
    return {"summary": summary, "items": [], "follow_ups": follow}


def route(question: str, language: str, document_id: str | None, context_book_id: str | None,
          facts: bool = True, router: bool = True, recommend: bool = True,
          assume_recommend: bool = False) -> dict | None:
    """
    {"kind", "summary" (with [P#] markers), "items": [{"book_id", "title", "author"}],
     "follow_ups"} — or None for the deep pipeline. For a recommendation only
    {"kind": "recommend"}: the pipeline shortlists and writes it.
    """
    d = decide(question, language, document_id, context_book_id, facts=facts, router=router,
               assume_recommend=assume_recommend)
    if d is None:
        return None
    en = language == "en"
    kind = d["kind"]
    if kind == "not_a_question":
        return {"kind": kind, "summary": _REPLIES[d["reply"]][0 if en else 1], "items": [],
                "follow_ups": _EXAMPLES[0 if en else 1]}
    if kind == "book_fact":
        found = d["facts"]
        follow = (["What is this book about?"] if en else ["ما موضوع هذا الكتاب؟"]) if len(found["books"]) == 1 else []
        return {"kind": kind, "summary": " ".join(f"{f['text']} [P{i + 1}]" for i, f in enumerate(found["facts"])),
                "items": found["facts"], "follow_ups": follow, "asked": found["asked"]}
    index = _index()
    if kind == "book_lookup":
        out = _answer_lookup(d, index, language)
    elif kind == "author_books":
        out = _answer_author_books(d, index, language)
    elif kind == "listing":
        out = _answer_listing(d, index, language)
    else:  # recommend
        return {"kind": kind} if recommend else None
    return {"kind": kind, **out} if out else None
