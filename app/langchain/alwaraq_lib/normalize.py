"""
Arabic text normalization for Ask Alwaraq.

Used for keyword search and quote verification only.
The original text is never modified or stored in normalized form in `books`.
"""

import re

# Tashkeel (harakat, tanween, shadda, sukun), superscript alef and
# Quranic annotation marks.
TASHKEEL_CHARS = (
    "ؘؙؚؐؑؒؓؔؕؖؗ"
    "ًٌٍَُِّْٕٓٔ"
    "ٰٖٜٟٗ٘ٙٚٛٝٞ"
    "ۖۗۘۙۚۛۜ۟۠ۡۢ"
    "ۣ۪ۭۤۧۨ۫۬"
)
TATWEEL = "ـ"

# Characters removed before comparison (tashkeel + tatweel).
REMOVED_CHARS = TASHKEEL_CHARS + TATWEEL

# Letter-form folding: source chars -> target chars (same length, used by
# both str.translate here and SQL translate() in retrieval.py).
FOLD_FROM = "أإآٱىةؤئ"
FOLD_TO = "اااايهوي"

_ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

_TRANSLATION = str.maketrans(
    {
        **{c: None for c in REMOVED_CHARS},
        **{f: t for f, t in zip(FOLD_FROM, FOLD_TO)},
        **{d: str(i) for i, d in enumerate(_ARABIC_INDIC_DIGITS)},
        **{d: str(i) for i, d in enumerate(_PERSIAN_DIGITS)},
    }
)

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_ARABIC_LETTER_RE = re.compile(r"[ء-ي]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def normalize_arabic(text: str) -> str:
    """Strip diacritics/tatweel, fold letter variants, unify digits and spaces."""
    if not text:
        return ""
    text = text.translate(_TRANSLATION)
    return _SPACE_RE.sub(" ", text).strip()


def normalize_for_match(text: str) -> str:
    """normalize_arabic + punctuation removal + lowercase; for quote matching."""
    text = normalize_arabic(text)
    text = _PUNCT_RE.sub(" ", text).replace("_", " ")
    return _SPACE_RE.sub(" ", text).strip().lower()


def tokens(text: str) -> list[str]:
    return normalize_for_match(text).split()


def detect_language(text: str) -> str:
    """'ar' when Arabic letters dominate, else 'en'."""
    if not text:
        return "ar"
    ar = len(_ARABIC_LETTER_RE.findall(text))
    en = len(_LATIN_LETTER_RE.findall(text))
    return "ar" if ar >= en else "en"


# ── Spelling variants (keyword search) ───────────────────────────────────────
#
# Folding letter forms is not enough for foreign names: the library's older
# translations write "أميركة" / "فرنسة" where a reader's question writes
# "أمريكا" / "فرنسا". `translate()` cannot fix that — the letters differ in
# order, not in form — so the query side expands each keyword into the handful
# of spellings the corpus actually uses, and the search matches any of them.

# Applied in both directions, on already-normalized text.
_SWAP_RULES = (
    ("امريك", "اميرك"),      # أمريكا / أميركا
    ("انكلتر", "انجلتر"),    # إنكلترة / إنجلترا
    ("اوربا", "اوروبا"),     # أوربا / أوروبا
)
MAX_VARIANTS = 4


def _swap_variants(term: str) -> set[str]:
    out = {term}
    for a, b in _SWAP_RULES:
        for src, dst in ((a, b), (b, a)):
            out |= {t.replace(src, dst) for t in out if src in t}
    return out


def _final_alef_variants(term: str) -> set[str]:
    """
    أميركا / أميركة — a name ending in ا and the same name ending in ة (folded
    to ه) are one name. Only the term's last word is varied: that is where the
    foreign name sits ("ثلاث مقالات عن أمريكا"), and varying every word would
    multiply out into patterns that cost search time without adding recall.
    """
    head, _, last = term.rpartition(" ")
    out = {term}
    for ending, other in (("ا", "ه"), ("ه", "ا")):
        if last.endswith(ending):
            swapped = last[:-1] + other
            out.add(f"{head} {swapped}".strip() if head else swapped)
    return out


def spelling_variants(term: str, max_variants: int = MAX_VARIANTS) -> list[str]:
    """
    Spellings of `term` (already normalized) that the corpus may use instead.
    The term itself always comes first; at most `max_variants` are returned.
    """
    term = normalize_arabic(term)
    if not term or not _ARABIC_LETTER_RE.search(term):
        return [term] if term else []
    variants = set()
    for swapped in _swap_variants(term):
        variants |= _final_alef_variants(swapped)
    variants.discard(term)
    return [term] + sorted(variants)[: max(0, max_variants - 1)]


# ── What language a piece of book text is in ─────────────────────────────────

_MARKUP_RE = re.compile(r"<[^>]{1,200}>|&[a-z#0-9]{2,8};", re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(r"Page Number\s*:?\s*\d*|رقم صفحة الكتاب الورقي\s*:?\s*\d*")
MIN_SAMPLE_LETTERS = 20


def sample_language(text: str, min_letters: int = MIN_SAMPLE_LETTERS) -> str | None:
    """
    'ar' / 'en' for a chunk of a book, or None when there is too little to tell.

    Page markers and HTML markup are Latin whatever the book is written in, and
    54 books in this store hold a single chunk reading "undefined" — counting
    those as English is how Arabic dictionaries ended up in an English reading
    list. Both are stripped, and a sample with almost no letters gets no vote.
    """
    cleaned = _PAGE_MARKER_RE.sub(" ", _MARKUP_RE.sub(" ", text or ""))
    ar = len(_ARABIC_LETTER_RE.findall(cleaned))
    en = len(_LATIN_LETTER_RE.findall(cleaned))
    if ar + en < min_letters:
        return None
    return "ar" if ar >= en else "en"


# ── The language the reader wants the BOOKS in ───────────────────────────────

# Not the language of the answer: "suggest a good book in english" asks for an
# English book, and about half this library is English.
_CONTENT_LANGUAGE_RES = (
    ("en", re.compile(r"\bin\s+english\b|بالانجليزي|بالإنجليزي|بالانكليزي|بالإنكليزي", re.IGNORECASE)),
    ("ar", re.compile(r"\bin\s+arabic\b|بالعربي(?:ة)?\b", re.IGNORECASE)),
)


def requested_content_language(text: str) -> str | None:
    """'en' / 'ar' when the question asks for books in that language, else None."""
    for language, pattern in _CONTENT_LANGUAGE_RES:
        if pattern.search(text or ""):
            return language
    return None


# ── Literal terms lifted straight out of the question ────────────────────────

# A quoted span, in any script and any of the quote marks readers actually type.
_QUOTED_RE = re.compile(r"[\"«“”']([^\"«»“”']{2,80})[\"»“”']")
_CONNECTORS = r"of|on|in|at|and|or|the|a|an|for|to|de|del|van|von|du|le|la|el|al|bin|ibn"
# A Title Case run of two or more words: an English work or name as typed,
# e.g. "Three Essays On America", "The Ordeal of Mark Twain", "Van Wyck Brooks".
_TITLE_RUN_RE = re.compile(
    rf"\b[A-Z][\w'’\-]+(?:\s+(?:{_CONNECTORS})\b|\s+[A-Z][\w'’\-]+)+", re.UNICODE
)
_TRAILING_CONNECTOR_RE = re.compile(rf"\s+(?:{_CONNECTORS})$", re.IGNORECASE)


def literal_terms(text: str, max_terms: int = 3) -> list[str]:
    """
    Distinctive phrases to search for exactly as the reader wrote them.

    The rewrite/translation steps are what usually lose a title: a question
    about "Three Essays On America" comes back as "ثلاث مقالات عن أمريكا", and
    the English title — often the one string that appears verbatim in the text
    — is never searched. These terms keep it in the query.
    """
    found: list[str] = []
    for match in _QUOTED_RE.findall(text or ""):
        phrase = " ".join(match.split())
        if len(phrase) > 2:
            found.append(phrase)
    for match in _TITLE_RUN_RE.findall(text or ""):
        phrase = _TRAILING_CONNECTOR_RE.sub("", " ".join(match.split()))
        if len(phrase.split()) >= 2:
            found.append(phrase)
    return list(dict.fromkeys(found))[:max_terms]


# Question words, particles and verbs of saying that occur in almost every
# question and say nothing about what is being asked. Written normalized
# (letter forms folded) because they are compared with tokens().
_QUESTION_STOPWORDS = set(
    normalize_for_match(
        """
        ماذا ما من في عن على الى إلى هل كيف لماذا لم متى اين أين أي اي كم
        قال قالت يقول ذكر يذكر كتب يكتب وصف يصف تحدث يتحدث حدثني اخبرني أخبرني
        هذا هذه ذلك تلك التي الذي الذين هو هي هم هن انا أنا انت أنت نحن
        و او أو ثم مع كان كانت يكون عند بين لا قد لقد كل بعض غير حول
        الكتاب كتاب المؤلف الكاتب
        what who whom whose how when where why which did does do is are was were be
        the a an of in on at about to and or with from by for into tell me say said
        write wrote describe book author this that these those he she it they his her
        """
    ).split()
)


def question_keywords(text: str, max_terms: int = 6) -> list[str]:
    """
    Content words of a question, for keyword search without an LLM call.

    The rewrite step normally supplies keywords; when it is skipped (a first
    question about a chosen book, response_version=2) these stand in for them,
    so names and places ("الزيتون") are still searched for literally.
    """
    out = [t for t in tokens(text) if len(t) >= 3 and t not in _QUESTION_STOPWORDS and not t.isdigit()]
    return list(dict.fromkeys(out))[:max_terms]


# A person's death, birth, burial or lifespan. Such facts sit in the library's
# biographical dictionaries (وفيات الأعيان, الأعلام, ...) more than in the
# person's own books, which is where routing by name sends the question.
_LIFE_EVENT_WORDS = set(
    normalize_for_match(
        """
        توفي توفى توفيت وفاة وفاته الوفاة مات ماتت موته هلك استشهد قتل
        ولد ولدت مولد مولده المولد ميلاد ميلاده دفن دفنت مدفن مدفنه قبر قبره عاش عمره
        die died dies death born birth buried burial grave tomb lifetime lived
        """
    ).split()
)


def is_life_event_question(text: str) -> bool:
    """True for "when did X die?", "أين دفن؟", "متى ولد ...؟" and the like."""
    for t in tokens(text):
        if t in _LIFE_EVENT_WORDS:
            return True
        # one clitic: وتوفي، فمات، وأين دفن
        if len(t) > 3 and t[0] in "وف" and t[1:] in _LIFE_EVENT_WORDS:
            return True
    return False
