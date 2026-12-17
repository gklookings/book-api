"""
Search terms from a spoken question, for keyword search without an LLM call.

Matched against `alwaraq_chunk_text.text_normalized`, which holds each chunk's
text with diacritics removed and letter forms folded. The folding here MUST
match app/langchain/alwaraq_lib/normalize.py (FOLD_FROM / FOLD_TO /
REMOVED_CHARS), which filled that column; it is copied, not imported, because
the voice packages import nothing from app/.

Spoken questions rarely use the book's exact word forms: «الطير» for the book's
«الطيور», «القبر» for «القبور». So each word loses its article and attached
pronoun, and a three-letter stem becomes a pattern that allows a long vowel
between its letters (قبر → ق[اوي]?ب[اوي]?ر matches قبر, قبور, مقابر).
"""

import re

# ── Normalization (same as app/langchain/alwaraq_lib/normalize.py) ───────────
TASHKEEL_CHARS = (
    "ؘؙؚؐؑؒؓؔؕؖؗ"
    "ًٌٍَُِّْٕٓٔ"
    "ٰٖٜٟٗ٘ٙٚٛٝٞ"
    "ۖۗۘۙۚۛۜ۟۠ۡۢ"
    "ۣ۪ۭۤۧۨ۫۬"
)
REMOVED_CHARS = TASHKEEL_CHARS + "ـ"
FOLD_FROM = "أإآٱىةؤئ"
FOLD_TO = "اااايهوي"

_TRANSLATION = str.maketrans({**{c: None for c in REMOVED_CHARS}, **dict(zip(FOLD_FROM, FOLD_TO))})
_NON_WORD_RE = re.compile(r"[^\w\s]|_", re.UNICODE)
_ARABIC_ONLY_RE = re.compile(r"^[ء-ي]+$")
_CASED_RE = re.compile(r"[A-Za-z]")


def normalize(text: str) -> str:
    """Diacritics removed, letter forms folded, punctuation dropped, single spaces."""
    text = (text or "").translate(_TRANSLATION)
    return " ".join(_NON_WORD_RE.sub(" ", text).split())


# Question words, particles, verbs of saying and spoken fillers: they occur in
# almost every question and say nothing about what is asked. Normalized forms.
STOPWORDS = set(
    normalize(
        """
        ماذا ما من في عن على الى إلى هل كيف لماذا لم متى اين أين أي اي كم
        قال قالت يقول ذكر يذكر كتب يكتب وصف يصف تحدث يتحدث حدثني اخبرني أخبرني
        هذا هذه ذلك تلك التي الذي الذين هو هي هم هن انا أنا انت أنت نحن
        و او أو ثم مع كان كانت يكون عند بين لا قد لقد كل بعض غير حول
        الكتاب كتاب المؤلف الكاتب
        هناك هنالك يعني معناه معنى عبارة شيء شي اريد أريد ممكن لو سمحت تقول تعرف
        انني إنني اني إني انه إنه انها إنها ان أن إن لكن بل اذا إذا حتى ايضا أيضا
        فيه فيها منه منها عليه عليها له لها به بها الذي اللي شو ايش وش ولا الا إلا مش
        بهذا لهذا وهذا فهذا بهذه لهذه وهذه اسم الاسم اسمه سمي سميت يسمى تسمى
        لمن لما عندما بينما يقال قيل بيقول بتقول يحكي بيحكي حكى عنده عندها عندهم وهو وهي وهم
        ليش ليه وين امتى مين كيفاش علاش اللي يلي هاد هاذا هذي هيك كمان بس اي ايه
        can could will should may might two one between among than then also just very
        what who whom whose how when where why which did does do is are was were be
        the a an of in on at about to and or with from by for into tell me say said
        write wrote describe book author this that these those he she it they his her
        there means mean meaning would rather than i my
        """
    ).split()
)

# Article with an optional leading conjunction/preposition: وال، فال، بال، كال، لل، ال
_ARTICLE_RE = re.compile(r"^(?:[وفبك]?ال|لل)")
# Attached pronouns, longest first. Stripped only when a stem of 3+ letters remains.
_SUFFIXES = ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ه", "ي", "ك")
_LONG_VOWELS = "[اوي]?"


def stem(word: str) -> str:
    """The word without its article and one attached pronoun (Arabic only)."""
    if not _ARABIC_ONLY_RE.match(word):
        return word
    # A lone leading و/ف is left alone: it may be a root letter (وصل، فتح).
    w = _ARTICLE_RE.sub("", word) if len(word) > 4 else word
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            return w[: -len(suffix)]
    return w


def _escape(term: str) -> str:
    """
    re.escape, except that a final ه of a 4+-letter Arabic word also matches ت:
    a word ending in ة (folded to ه) writes it ت when an ending is attached
    («ناقة» → «كناقتك»، «مدينة» → «مدينتهم»).
    """
    if _ARABIC_ONLY_RE.match(term) and len(term) >= 4 and term.endswith("ه"):
        return re.escape(term[:-1]) + "[هت]"
    return re.escape(term)


def pattern(term: str) -> str:
    """POSIX regex for `term`: a 3-letter Arabic stem also matches its plural forms."""
    if _ARABIC_ONLY_RE.match(term) and len(term) == 3:
        return _LONG_VOWELS.join(term)
    return _escape(term)


def is_cased(term: str) -> bool:
    return bool(_CASED_RE.search(term))


def question_terms(text: str, max_terms: int = 8) -> list[str]:
    """Distinct content-word stems of a question, in the order spoken."""
    out = []
    for word in normalize(text).lower().split():
        if word in STOPWORDS or word.isdigit():
            continue
        s = stem(word)
        if len(s) >= 3 and s not in STOPWORDS and s not in out:
            out.append(s)
        if len(out) >= max_terms:
            break
    return out


# Between the two words of a phrase: an attached pronoun or ending on the first
# word, then a clitic and/or the article on the second («دير عمان»، «وادي موسى»،
# «عقبة الطائف» → «عقبه الطايف»).
_PHRASE_JOIN = r"\S{0,3}\s+(?:[وفبكل]?ال|لل|[وفبكل])?"


def question_phrases(text: str, max_phrases: int = 3) -> list[str]:
    """
    Regex patterns for pairs of ADJACENT content words, e.g. a place or person's
    name. In a book where each word is common (a dictionary of places, where
    «حلب» or «عمان» is in hundreds of chunks) the pair is what points to the
    right entry. Only pairs of Arabic words of 3+ letters, in the order spoken.
    """
    words = normalize(text).lower().split()
    out = []
    for a, b in zip(words, words[1:]):
        if a in STOPWORDS or b in STOPWORDS:
            continue
        sa, sb = stem(a), stem(b)
        if not (_ARABIC_ONLY_RE.match(sa) and _ARABIC_ONLY_RE.match(sb)) or min(len(sa), len(sb)) < 3:
            continue
        p = _escape(sa) + _PHRASE_JOIN + _escape(sb)
        if p not in out:
            out.append(p)
        if len(out) >= max_phrases:
            break
    return out

