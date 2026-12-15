"""
Same-book check, page alignment, quality score and page merge for the v2 upload
(chromadbUploadPlan.md §5.3–§5.5).

Runs in the spawned worker process: stdlib, numpy (1.26 on the server) and the
two alwaraq_lib modules below only.

    align_source(w_pages, source)            -> Alignment   (§5.4)
    merge(w_pages, alignments)               -> MergeResult (§5.5)
    merge_without_reference(sources, pages)  -> MergeResult (§5.4 "When W has no text")
    quality(text, vocab, longest_len)        -> float       (§5.5 table; vocab from vocab_tokens,
                                                             longest_len from text_length)

The alignment generalises `align()` in scripts/alwaraq_add_book.py: unique
4-word shingles of the Alwaraq text (W) vote for a W page, 30-word windows of
the source take the majority page, the longest non-decreasing run of windows is
"in order", and out-of-order runs of 3+ agreeing windows keep their own page
(end notes). Shingles are 64-bit hashes in sorted numpy arrays, so a 6,411-page
book indexes in seconds and tens of MB.
"""

import bisect
import re
import string
from collections import Counter
from itertools import groupby

import numpy as np

from app.langchain.alwaraq_lib.ingest_types import (
    USED_VERDICTS,
    VERDICT_DIFFERENT,
    VERDICT_EXTRA,
    VERDICT_PART,
    VERDICT_SAME,
    VERDICT_UNCLEAR,
    Alignment,
    MergeResult,
    Source,
)
from app.langchain.alwaraq_lib.normalize import detect_language, normalize_arabic, normalize_for_match

W_NAME = "alwaraq text"

SHINGLE = 4                 # words per shingle
SHINGLE_RETRY = 3           # retry size when few shingles hit (OCR'd text, §5.4 step 8)
LOW_HIT_RATE = 0.30
WINDOW = 30                 # source words per window
MIN_OWN_RUN = 3             # out-of-order windows kept with their own page when this many agree in a row
OWN_RUN_STEP = 2            # ... and neighbouring windows' pages differ by at most this much
PAGE_COVERED = 0.5          # a W page is covered when in-order windows hold >= 50% of its words
COVERAGE_MIN = 0.5
CONTAINMENT_MIN = 0.6
CONTAINMENT_DIFFERENT = 0.2
GAP_MIN_WORDS = 60          # a gap inside / next to one page is kept up to max(60, 0.5 x page words)
GAP_PAGE_SHARE = 0.5
GAP_FILL_FACTOR = 3.0       # text for empty W pages: at most 3 x the average page length
W_MARGIN = 0.02             # W wins when within this of the best quality
AGREE_MIN = 0.6             # a file may replace a page only if >= 60% of its 4-word sequences are in the page
                            # and >= 60% of the page's are in it (both ways): the same text, cleaner, never
                            # different wording. 91966: same book 0.96-1.0, other translation 0.02-0.27.
AGREE_MIN_SHINGLES = 8      # pages shorter than this keep the reference text
DUPLICATE_SHARE = 0.9       # W pages sharing >= 90% of their 4-shingles (Jaccard) are reported
PAGE_COUNT_SLACK = 2        # no W text: a PDF within +-2 pages of the reader maps 1:1
PSEUDO_PAGE_WORDS = 350     # no W text and no paginated file: pseudo-pages of ~350 words

WEIGHTS = {"glue": 0.25, "junk": 0.20, "broken": 0.15, "vocabulary": 0.25, "completeness": 0.15}
# goodness = max(0, 1 - SLOPE x rate). Glue is steeper than the others: at 10, a page of
# 450 words with 2-4 joined words loses less than the 0.02 W margin, so W's joined words
# (91966: "TalesHans", "looms.The") never lost to a clean PDF. At 25, one joined word per
# page is tolerated and two or more lose to a clean PDF.
GLUE_SLOPE = 25
JUNK_SLOPE = 10
BROKEN_SLOPE = 10

_MULT = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


# ── Hashing ──────────────────────────────────────────────────────────────────


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser (uint64, wraps)."""
    with np.errstate(over="ignore"):
        h = h ^ (h >> _S30)
        h = h * _MIX1
        h = h ^ (h >> _S27)
        h = h * _MIX2
        return h ^ (h >> _S31)


def _shingle_hashes(ids: np.ndarray, size: int) -> np.ndarray:
    """64-bit hash of every run of `size` token ids (ids: uint64, 0 = unknown token)."""
    n = len(ids) - size + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(size):
            h ^= ids[k:k + n]
            h *= _MULT
    return _mix(h)


# ── W index (cached: several sources are aligned against the same W) ──────────


class _WIndex:
    def __init__(self, w_pages: dict[int, str]):
        self.pages = sorted(w_pages)
        self.page_words = {p: len((w_pages[p] or "").split()) for p in self.pages}
        with_words = [n for n in self.page_words.values() if n]
        self.avg_words = sum(with_words) / len(with_words) if with_words else 0.0
        self.vocab: dict[str, int] = {}
        vocab = self.vocab
        ids: list[int] = []
        tok_pages, tok_counts = [], []
        sample = []
        for p in self.pages:
            text = w_pages[p] or ""
            if len(sample) < 20 and text.strip():
                sample.append(text[:1000])
            toks = normalize_for_match(text).split()
            if not toks:
                continue
            ids.extend([vocab.setdefault(t, len(vocab) + 1) for t in toks])
            tok_pages.append(p)
            tok_counts.append(len(toks))
        self.lang = detect_language(" ".join(sample)) if sample else None
        self.ids = np.array(ids, dtype=np.uint32)
        del ids
        counts = np.array(tok_counts, dtype=np.int64)
        self.tok_page = np.repeat(np.array(tok_pages, dtype=np.int32), counts)
        self._page_first_tok = np.concatenate(([0], np.cumsum(counts)[:-1])) if len(counts) else counts
        self._page_tok_counts = counts
        self._anchors: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def page_shingles(self, size: int, offsets: bool = False):
        """
        (hash, page[, offset]) of every shingle that does not cross a page boundary, in
        page order; offset = position of its first token inside the page.
        """
        h = _shingle_hashes(self.ids, size)
        if not len(h):
            empty = np.empty(0, dtype=np.int32)
            return (h, empty, empty) if offsets else (h, empty)
        pages = self.tok_page[: len(h)]
        same = pages == self.tok_page[size - 1:]
        if not offsets:
            return h[same], pages[same]
        off = (np.arange(len(self.ids), dtype=np.int64)
               - np.repeat(self._page_first_tok, self._page_tok_counts))[: len(h)].astype(np.int32)
        return h[same], pages[same], off[same]

    def anchors(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sorted hashes of shingles found on exactly one W page, with that page and their first offset in it."""
        if size not in self._anchors:
            h, p, o = self.page_shingles(size, offsets=True)
            if len(h):
                order = np.lexsort((p, h))
                h, p, o = h[order], p[order], o[order]
                distinct = np.ones(len(h), dtype=bool)
                distinct[1:] = (h[1:] != h[:-1]) | (p[1:] != p[:-1])
                h, p, o = h[distinct], p[distinct], o[distinct]
                start = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
                counts = np.diff(np.r_[start, len(h)])
                one = start[counts == 1]
                h, p, o = h[one].copy(), p[one].copy(), o[one].copy()
            self._anchors[size] = (h, p, o)
        return self._anchors[size]

    @property
    def nbytes(self) -> int:
        return self.ids.nbytes + self.tok_page.nbytes + sum(x.nbytes for t in self._anchors.values() for x in t)


_CACHE: list = []   # [(w_pages object, fingerprint, _WIndex)], one entry


def clear_cache() -> None:
    """Drop the cached W index (it keeps a reference to the last W)."""
    _CACHE.clear()


def _fingerprint(w_pages: dict[int, str]) -> tuple:
    return len(w_pages), sum(len(t or "") for t in w_pages.values())


def _w_index(w_pages: dict[int, str]) -> _WIndex:
    fp = _fingerprint(w_pages)
    if _CACHE and _CACHE[0][0] is w_pages and _CACHE[0][1] == fp:
        return _CACHE[0][2]
    _CACHE.clear()
    index = _WIndex(w_pages)
    _CACHE.append((w_pages, fp, index))
    return index


# ── Alignment ────────────────────────────────────────────────────────────────


def _longest_non_decreasing(points: list[tuple[int, int]]) -> set[int]:
    """Window indexes of the longest run of (window, page) points whose pages never go down."""
    tails, tails_at, prev = [], [], [None] * len(points)
    for n, (_, page) in enumerate(points):
        pos = bisect.bisect_right(tails, page)
        if pos == len(tails):
            tails.append(page)
            tails_at.append(n)
        else:
            tails[pos], tails_at[pos] = page, n
        prev[n] = tails_at[pos - 1] if pos else None
    keep, n = set(), (tails_at[-1] if tails_at else None)
    while n is not None:
        keep.add(points[n][0])
        n = prev[n]
    return keep


def _verdict(coverage: float, containment: float) -> str:
    if coverage >= COVERAGE_MIN:
        return VERDICT_SAME if containment >= CONTAINMENT_MIN else VERDICT_EXTRA
    if containment >= CONTAINMENT_MIN:
        return VERDICT_PART
    if containment < CONTAINMENT_DIFFERENT:
        return VERDICT_DIFFERENT
    return VERDICT_UNCLEAR


def _source_tokens(words: list[str], vocab: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Token ids (0 = not in W) and the owning word index of each token."""
    cache: dict[str, tuple[int, ...]] = {}
    ids: list[int] = []
    owner: list[int] = []
    get = vocab.get
    for i, word in enumerate(words):
        t = cache.get(word)
        if t is None:
            t = tuple(get(x, 0) for x in normalize_for_match(word).split())
            cache[word] = t
        if t:
            ids.extend(t)
            owner.extend([i] * len(t))
    return np.array(ids, dtype=np.uint32), np.array(owner, dtype=np.int64)


class _Run:
    """One alignment pass at one shingle size."""

    def __init__(self, index: _WIndex, words: list[str], ids: np.ndarray, owner: np.ndarray, size: int):
        self.size = size
        n_words = len(words)
        self.word_hit = np.full(n_words, -1, dtype=np.int64)      # W page of the first hit starting in the word
        self.page_start = np.full(n_words, -1, dtype=np.int64)    # where that W page starts, by the hit's offset
        self.cover_end = np.full(n_words, -1, dtype=np.int64)     # last word covered by that hit's shingle
        anchors, anchor_page, anchor_off = index.anchors(size)
        h = _shingle_hashes(ids, size)
        n_shingles = len(h)
        hits = 0
        if n_shingles and len(anchors):
            unknown = (ids == 0).astype(np.int64)
            c = np.concatenate(([0], np.cumsum(unknown)))
            known = (c[size:] - c[:-size]) == 0
            pos = np.searchsorted(anchors, h)
            pos_c = np.minimum(pos, len(anchors) - 1)
            match = known & (anchors[pos_c] == h)
            idx = np.flatnonzero(match)
            hits = len(idx)
            if hits:   # the first hit inside a word wins
                rev = idx[::-1]
                at = owner[rev]
                self.word_hit[at] = anchor_page[pos_c[rev]]
                self.page_start[at] = owner[np.maximum(rev - anchor_off[pos_c[rev]], 0)]
                self.cover_end[at] = owner[np.minimum(rev + size - 1, len(ids) - 1)]
        self.hit_rate = hits / n_shingles if n_shingles else 0.0

        n_win = (n_words + WINDOW - 1) // WINDOW
        votes: list[int | None] = [None] * n_win
        hit_at = np.flatnonzero(self.word_hit >= 0)
        for k, group in groupby(zip((hit_at // WINDOW).tolist(), self.word_hit[hit_at].tolist()), key=lambda x: x[0]):
            votes[k] = Counter(p for _, p in group).most_common(1)[0][0]
        self.votes = votes
        voted = [(k, p) for k, p in enumerate(votes) if p is not None]
        self.in_order = _longest_non_decreasing(voted)

        own: set[int] = set()
        k = 0
        while k < n_win:
            if votes[k] is None or k in self.in_order:
                k += 1
                continue
            run = [k]
            while (run[-1] + 1 < n_win and votes[run[-1] + 1] is not None and run[-1] + 1 not in self.in_order
                   and abs(votes[run[-1] + 1] - votes[run[-1]]) <= OWN_RUN_STEP):
                run.append(run[-1] + 1)
            if len(run) >= MIN_OWN_RUN:
                own.update(run)
            k = run[-1] + 1
        self.own = own

        self.containment = len(self.in_order) / n_win if n_win else 0.0
        covered: Counter = Counter()
        for k in self.in_order:
            covered[votes[k]] += min(WINDOW, n_words - k * WINDOW)
        with_words = [p for p in index.pages if index.page_words[p]]
        self.coverage = (
            sum(1 for p in with_words if covered[p] >= PAGE_COVERED * index.page_words[p]) / len(with_words)
            if with_words else 0.0
        )
        self.verdict = _verdict(self.coverage, self.containment)

    @property
    def score(self) -> float:
        return self.coverage + self.containment


def _word_pages(run: _Run, index: _WIndex, n_words: int) -> list[int | None]:
    """The W page of every source word (§5.4 step 5, §5.5 step 4)."""
    word_page: list[int | None] = [None] * n_words
    kept = sorted(run.in_order | run.own)
    if not kept:
        return word_page
    votes, hit = run.votes, run.word_hit

    # Unvoted / rejected windows between two kept windows.
    for a, b in zip(kept, kept[1:]):
        if b - a < 2:
            continue
        start, end = (a + 1) * WINDOW, b * WINDOW
        n = end - start
        pa, pb = votes[a], votes[b]
        between = [q for q in index.pages[bisect.bisect_right(index.pages, pa):bisect.bisect_left(index.pages, pb)]] \
            if pa < pb else []
        if between and all(index.page_words[q] == 0 for q in between):
            if n <= GAP_FILL_FACTOR * index.avg_words:
                m = len(between)
                for j in range(n):
                    word_page[start + j] = between[j * m // n]
            continue
        if n <= max(GAP_MIN_WORDS, GAP_PAGE_SHARE * index.page_words.get(pa, 0)):
            for i in range(start, end):
                word_page[i] = pa

    # Kept windows. Where the page changes, the new page starts where its first anchor
    # says it does (the anchor's offset inside the W page), searched over this window and
    # the end of the one before, and never inside the old page's last anchor.
    for k in kept:
        start, end = k * WINDOW, min((k + 1) * WINDOW, n_words)
        page = votes[k]
        before = word_page[start - 1] if start else None
        if before is None or before == page:
            for i in range(start, end):
                word_page[i] = page
            continue
        lo = start
        while lo > start - WINDOW and lo > 0 and word_page[lo - 1] == before:
            lo -= 1
        last_old = next((i for i in range(end - 1, lo - 1, -1) if hit[i] == before), None)
        floor = int(run.cover_end[last_old]) + 1 if last_old is not None else lo
        first_new = next((i for i in range(max(floor, lo), end) if hit[i] == page), None)
        if first_new is None:
            first_new = next((i for i in range(start, end) if hit[i] == page), start)
            cut = first_new
        else:
            cut = min(max(int(run.page_start[first_new]), floor, lo), first_new)
        for i in range(lo, cut):
            word_page[i] = before
        for i in range(cut, end):
            word_page[i] = page
    return word_page


def _align(w_pages: dict[int, str], source: Source) -> Alignment:
    index = _w_index(w_pages)
    words = " ".join(source.pages).split()
    ids, owner = _source_tokens(words, index.vocab)
    run = _Run(index, words, ids, owner, SHINGLE)
    # The 3-word retry is for OCR'd Arabic (§5.4 step 8). On English it lets a different
    # translation of the same stories pass as the book (91966-1.pdf: coverage 0.41 -> 0.50).
    if run.hit_rate < LOW_HIT_RATE and words and index.lang == "ar" \
            and detect_language(" ".join(words[:3000])) == index.lang:
        retry = _Run(index, words, ids, owner, SHINGLE_RETRY)
        if retry.score > run.score:
            run = retry
    used = run.verdict in USED_VERDICTS
    return Alignment(
        source_name=source.name,
        words=words,
        word_page=_word_pages(run, index, len(words)) if used else [None] * len(words),
        coverage=run.coverage,
        containment=run.containment,
        verdict=run.verdict,
        shingle_size=run.size,
        hit_rate=run.hit_rate,
    )


def align_source(w_pages: dict[int, str], source: Source) -> Alignment:
    """Same-book check and the W page of every word of `source` (§5.4)."""
    return _align(w_pages, source)


# ── Quality score (§5.5) ─────────────────────────────────────────────────────

_AR_LETTER = "\u0621-\u063a\u0641-\u064a\u0671-\u06d3"
_COMBINING = "\u0300-\u036f\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u08d3-\u08ff\u0640"   # marks + tatweel
_LATIN_GLUE_RE = re.compile(
    r"[a-z](?:[A-Z]|[.!?;:,][A-Za-z])"                # lower -> Upper, punctuation between letters
    r"|(?<![A-Za-z])[A-Za-z]{26,}"                   # Latin "word" over 25 letters
)
_ARABIC_GLUE_RE = re.compile(rf"(?<![{_AR_LETTER}])(?:[{_AR_LETTER}][{_COMBINING}]*){{13,}}")  # over 12 letters
_HAS_ARABIC_RE = re.compile(rf"[{_AR_LETTER}]")
_DIGITS_RE = re.compile(r"\d+")
_SPACE_RE = re.compile(r"\s")
_ORDINAL_RE = re.compile(r"\d+(?:st|nd|rd|th|s|'s|’s)", re.IGNORECASE)
_EDGE_PUNCT = string.punctuation + "‘’“”«»—–…،؛؟"

_OK_PUNCT = string.punctuation + "‘’‚‛“”„‟«»‹›–—―‐‑‒…•·°§¶†‡′″،؛؟٪٫٬۔﴾﴿٭\u00ad\u200c\u200d\u200e\u200f"
_JUNK_RE = re.compile(rf"[^\w\s{_COMBINING}{re.escape(_OK_PUNCT)}]")
_SINGLE_RE = re.compile(rf"(?<!\S)[^\w\s]*([^\W\d_])[{_COMBINING}]*[^\w\s]*(?!\S)")
_SINGLE_OK = {"a", "A", "I", "و"}


_WORD_PUNCT_RE = re.compile(r"[^\w\s]|_")


def vocab_tokens(text: str) -> list[str]:
    """
    The vocabulary form of each whitespace word: normalize_for_match, but punctuation
    inside a word is dropped instead of splitting it, so a joined word ("looms.The" ->
    "loomsthe", "TalesHans" -> "taleshans") stays one rare word. Build the `vocab`
    Counter for quality() from this.
    """
    return _WORD_PUNCT_RE.sub("", normalize_arabic(text or "")).lower().split()


def _token_start(text: str, i: int) -> int:
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    return i


def _glued_tokens(text: str) -> int:
    """Number of whitespace tokens with a sign of joined words (ordinals such as 19th, 1990s excepted)."""
    counted = {_token_start(text, m.start()) for m in _LATIN_GLUE_RE.finditer(text)}
    if _HAS_ARABIC_RE.search(text):
        counted.update(_token_start(text, m.start()) for m in _ARABIC_GLUE_RE.finditer(text))
    length = len(text)
    for m in _DIGITS_RE.finditer(text):      # letter <-> digit joins
        i, j = m.start(), m.end()
        if not ((i and text[i - 1].isalpha()) or (j < length and text[j].isalpha())):
            continue
        start = _token_start(text, i)
        if start in counted:
            continue
        end = _SPACE_RE.search(text, j)
        if _ORDINAL_RE.fullmatch(text[start:end.start() if end else length].strip(_EDGE_PUNCT)):
            continue   # 1st, 19th, 1990s
        counted.add(start)
    return len(counted)


def _parts(text: str, toks: list[str], vocab: Counter, longest_len: int) -> dict:
    words = text.split()
    if not words:
        return {**{k: 0.0 for k in WEIGHTS}, "total": 0.0}
    n = len(words)
    chars = len("".join(words))
    glue = max(0.0, 1 - GLUE_SLOPE * _glued_tokens(text) / n)
    junk = max(0.0, 1 - JUNK_SLOPE * len(_JUNK_RE.findall(text)) / chars)
    broken_n = sum(1 for letter in _SINGLE_RE.findall(text) if letter not in _SINGLE_OK)
    broken = max(0.0, 1 - BROKEN_SLOPE * broken_n / n)
    vocabulary = sum(1 for t in toks if vocab[t] >= 2) / len(toks) if toks else 0.0
    ratio = chars / longest_len if longest_len > 0 else 1.0
    completeness = 1.0 if ratio >= 0.9 else max(0.0, (ratio - 0.5) / 0.4)
    parts = {"glue": glue, "junk": junk, "broken": broken, "vocabulary": vocabulary, "completeness": completeness}
    parts["total"] = sum(WEIGHTS[k] * v for k, v in parts.items())
    return parts


def text_length(text: str) -> int:
    """A candidate's length for completeness: characters other than whitespace."""
    return len("".join((text or "").split()))


def quality_parts(text: str, vocab: Counter, longest_len: int) -> dict:
    """Each signal's goodness (0..1) and the weighted total, under 'total'. `vocab`: Counter of vocab_tokens."""
    return _parts(text or "", vocab_tokens(text), vocab, longest_len)


def quality(text: str, vocab: Counter, longest_len: int) -> float:
    """
    Quality score q (0..1) of one page candidate (§5.5 table). `vocab`: Counter of
    vocab_tokens over every source; `longest_len`: text_length of the longest candidate.
    """
    return quality_parts(text, vocab, longest_len)["total"]


# ── Merge (§5.5) ─────────────────────────────────────────────────────────────


def _page_list(pages: list[int]) -> str:
    """'3, 4, 5, 9' shortened to '3-5, 9'."""
    out, run = [], []
    for p in sorted(pages):
        if run and p == run[-1] + 1:
            run.append(p)
            continue
        if run:
            out.append(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [p]
    if run:
        out.append(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


def _duplicate_pages(w_pages: dict[int, str]) -> list[list[int]]:
    """Groups of W pages sharing >= 90% of their 4-shingles (Jaccard), via min-hash buckets."""
    index = _w_index(w_pages)
    h, p = index.page_shingles(SHINGLE)
    if not len(h):
        return []
    order = np.lexsort((h, p))
    h, p = h[order], p[order]
    distinct = np.ones(len(h), dtype=bool)
    distinct[1:] = (h[1:] != h[:-1]) | (p[1:] != p[:-1])
    h, p = h[distinct], p[distinct]
    starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    ends = np.r_[starts[1:], len(h)]
    seg_pages = p[starts].tolist()
    if len(seg_pages) < 2:
        return []

    bands, rows = 4, 4
    sig = np.empty((bands * rows, len(starts)), dtype=np.uint64)
    for k in range(bands * rows):
        sig[k] = np.minimum.reduceat(_mix(h ^ np.uint64(0x5BD1E995 * (k + 1))), starts)

    parent = list(range(len(starts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    checked = set()
    for b in range(bands):
        buckets: dict[bytes, list[int]] = {}
        block = np.ascontiguousarray(sig[b * rows:(b + 1) * rows].T)
        for i in range(len(starts)):
            buckets.setdefault(block[i].tobytes(), []).append(i)
        for members in buckets.values():
            for j in members[1:]:
                i = members[0]
                if (i, j) in checked or find(i) == find(j):
                    continue
                checked.add((i, j))
                a, c = h[starts[i]:ends[i]], h[starts[j]:ends[j]]
                inter = len(np.intersect1d(a, c, assume_unique=True))
                if inter / (len(a) + len(c) - inter) >= DUPLICATE_SHARE:
                    parent[find(j)] = find(i)

    groups: dict[int, list[int]] = {}
    for i in range(len(starts)):
        groups.setdefault(find(i), []).append(seg_pages[i])
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def _merge(ref_pages: dict[int, str], alignments: list[Alignment], ref_name: str) -> MergeResult:
    used = [a for a in alignments if a.used]
    by_source: list[tuple[str, dict[int, str]]] = []
    for a in used:
        per_page: dict[int, list[str]] = {}
        for word, page in zip(a.words, a.word_page):
            if page is not None and page in ref_pages:
                per_page.setdefault(page, []).append(word)
        by_source.append((a.source_name, {p: " ".join(ws) for p, ws in per_page.items()}))

    tok_cache: dict[tuple[str, int], list[str]] = {}
    vocab: Counter = Counter()
    for p, text in ref_pages.items():
        toks = vocab_tokens(text)
        tok_cache[(ref_name, p)] = toks
        vocab.update(toks)
    for name, pages in by_source:
        for p, text in pages.items():
            toks = vocab_tokens(text)
            tok_cache[(name, p)] = toks
            vocab.update(toks)

    out_pages: dict[int, str] = {}
    choice: dict[int, str] = {}
    q_sum: Counter = Counter()
    q_n: Counter = Counter()
    gap_filled: list[int] = []
    disagree: Counter = Counter()
    for p in sorted(ref_pages):
        ref_text = (ref_pages[p] or "").strip()
        cands = [(ref_name, ref_text)] if ref_text else []
        for name, pages in by_source:
            text = pages.get(p, "").strip()
            if not text:
                continue
            if ref_text and not agrees(text, ref_text):
                disagree[name] += 1
                continue
            cands.append((name, text))
        if not cands:
            out_pages[p], choice[p] = "", ref_name
            continue
        longest = max(text_length(t) for _, t in cands)
        scored = []
        for name, text in cands:
            q = _parts(text, tok_cache[(name, p)], vocab, longest)["total"]
            q_sum[name] += q
            q_n[name] += 1
            scored.append((q, name, text))
        best_q = max(q for q, _, _ in scored)
        if ref_text and scored[0][0] >= best_q - W_MARGIN:
            pick = scored[0]
        else:
            pick = next(s for s in scored if s[0] == best_q)
        out_pages[p], choice[p] = pick[2], pick[1]
        if not ref_text:
            gap_filled.append(p)

    warnings = []
    for name, n in disagree.items():
        warnings.append(
            f"{name}: on {n} page(s) its text differs from the {ref_name} (other wording or another part of "
            f"the text), so the {ref_name} was kept there."
        )
    for a in alignments:
        if not a.used:
            warnings.append(
                f"{a.source_name} was not used: {a.verdict} "
                f"(it covers {a.coverage:.0%} of the pages, {a.containment:.0%} of it matches the book)."
            )
            continue
        left = a.words_left_out
        if left:
            what = "extra material that is not in the book" if a.verdict == VERDICT_EXTRA else "text"
            warnings.append(
                f"{left:,} of {len(a.words):,} words in {a.source_name} ({what}) match no page and were left out."
            )
    if gap_filled:
        by = Counter(choice[p] for p in gap_filled)
        warnings.append(
            f"Empty pages filled from the files: {_page_list(gap_filled)} "
            f"({', '.join(f'{n} from {name}' for name, n in by.items())})."
        )
    duplicates = _duplicate_pages(ref_pages)
    for g in duplicates:
        warnings.append(f"Pages {', '.join(map(str, g))} have nearly the same text; all of them are kept.")

    return MergeResult(
        pages=out_pages,
        choice=choice,
        quality={name: q_sum[name] / q_n[name] for name in q_n},
        gap_filled_pages=gap_filled,
        duplicate_pages=duplicates,
        warnings=warnings,
    )


def _shingle_set(text: str, size: int = SHINGLE) -> set:
    toks = normalize_for_match(text).split()
    return {tuple(toks[i:i + size]) for i in range(len(toks) - size + 1)}


def agreement(candidate: str, reference: str) -> tuple[float, float]:
    """(share of the candidate's 4-word sequences found in the reference, and the other way round)."""
    a, b = _shingle_set(candidate), _shingle_set(reference)
    if not a or not b:
        return 0.0, 0.0
    both = len(a & b)
    return both / len(a), both / len(b)


def agrees(candidate: str, reference: str) -> bool:
    """May `candidate` stand in for `reference`? Only when it is the same text (AGREE_MIN both ways)."""
    if len(_shingle_set(reference)) < AGREE_MIN_SHINGLES:
        return False
    to_ref, from_ref = agreement(candidate, reference)
    return to_ref >= AGREE_MIN and from_ref >= AGREE_MIN


def merge(w_pages: dict[int, str], alignments: list[Alignment]) -> MergeResult:
    """One text per Alwaraq page: the cleanest candidate, W on near-ties, never joined (§5.5)."""
    return _merge(w_pages, alignments, W_NAME)


# ── No Alwaraq text (§5.4 "When W has no text") ──────────────────────────────

_SENTENCE_END_RE = re.compile(r"[.!?؟…][\"'”’»)\]]*$")


def _pseudo_pages(text: str, target: int = PSEUDO_PAGE_WORDS) -> list[str]:
    """Split text into pages of about `target` words, cut at a paragraph or sentence end."""
    pages, cur = [], []
    for m in re.finditer(r"(\S+)(\s*)", text):
        word, space = m.group(1), m.group(2)
        cur.append(word)
        boundary = "\n" in space or bool(_SENTENCE_END_RE.search(word))
        if (len(cur) >= target and boundary) or len(cur) >= target * 3 // 2:
            pages.append(" ".join(cur))
            cur = []
    if cur:
        if pages and len(cur) < target // 4:
            pages[-1] += " " + " ".join(cur)
        else:
            pages.append(" ".join(cur))
    return pages


def _word_count(s: Source) -> int:
    return sum(len(p.split()) for p in s.pages)


def merge_without_reference(sources: list[Source], total_pages: int) -> MergeResult:
    """Alwaraq has no text: one file gives the pages, the others are aligned to it and merged."""
    usable = [s for s in sources if s.usable]
    if not usable:
        return MergeResult(pages={}, choice={}, quality={},
                           warnings=["Alwaraq returned no text and no usable PDF or file."])
    warnings = []
    paginated = [s for s in usable if s.paginated]
    matching = [s for s in paginated if total_pages and abs(len(s.pages) - total_pages) <= PAGE_COUNT_SLACK]
    if matching:
        base = min(matching, key=lambda s: (abs(len(s.pages) - total_pages), -_word_count(s)))
        base_pages = {i + 1: t for i, t in enumerate(base.pages)}
    elif paginated:
        base = max(paginated, key=_word_count)
        base_pages = {i + 1: t for i, t in enumerate(base.pages)}
        warnings.append(f"Page numbers come from the PDF ({base.name}) and may differ from the Alwaraq reader.")
    else:
        base = max(usable, key=_word_count)
        base_pages = {i + 1: t for i, t in enumerate(_pseudo_pages("\n\n".join(base.pages)))}
        warnings.append(f"{base.name} has no pages, so page numbers do not match the Alwaraq reader.")

    alignments = [align_source(base_pages, s) for s in usable if s is not base]
    result = _merge(base_pages, alignments, base.name)
    result.warnings = warnings + result.warnings
    return result
