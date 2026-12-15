"""ingest_align: same-book check, page alignment, quality score, merge (chromadbUploadPlan.md §5.4–§5.5)."""

import json
import os
import random
import re
import time
import unicodedata
import unittest
from collections import Counter

import numpy as np

from app.langchain.alwaraq_lib import ingest_align as ia
from app.langchain.alwaraq_lib.ingest_types import (
    KIND_ALWARAQ_PDF,
    KIND_UPLOAD,
    USED_VERDICTS,
    VERDICT_DIFFERENT,
    VERDICT_EXTRA,
    VERDICT_PART,
    VERDICT_SAME,
    VERDICT_UNCLEAR,
    Alignment,
    Source,
)
from app.langchain.alwaraq_lib.normalize import normalize_for_match

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures", "upload_v2")


def _fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return json.load(f)


def w_pages_from_allpages(full: str) -> dict[int, str]:
    parts = re.split(r"Page Number\s*:\s*(\d+)", full)
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def clean_pdf_pages(pages: list[str]) -> list[str]:
    """A small stand-in for the §5.2 clean-up: running lines, control characters, line-end hyphens."""
    def key(line):
        return " ".join(re.sub(r"\d+", "", "".join(c for c in line.lower() if unicodedata.category(c) != "Cc")).split())

    split = [p.splitlines() for p in pages]
    counts = Counter(k for lines in split for k in {key(ln) for ln in lines if len(ln.split()) <= 8})
    running = {k for k, c in counts.items() if c > 0.3 * len(pages)}
    out = []
    for lines in split:
        text = "\n".join(ln for ln in lines if not (len(ln.split()) <= 8 and key(ln) in running))
        text = "".join(" " if unicodedata.category(c) == "Cc" and not c.isspace() else c for c in text)
        text = re.sub(r"(?<=[^\W\d_]) ?-[ \t]*\n[ \t]*(?=[a-z])", "", text)
        out.append(" ".join(text.split()))
    return out


def shingles(text: str, size: int) -> set[tuple[str, ...]]:
    t = normalize_for_match(text).split()
    return {tuple(t[i:i + size]) for i in range(len(t) - size + 1)}


# ── Synthetic books ──────────────────────────────────────────────────────────


def word_list(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rng.choice(letters) for _ in range(rng.randint(3, 9))) for _ in range(n)]


def page_texts(n_pages: int, words_per_page: int, seed: int) -> list[str]:
    words = word_list(n_pages * words_per_page, seed)
    return [" ".join(words[i * words_per_page:(i + 1) * words_per_page]) for i in range(n_pages)]


def source(name, pages, paginated=True, kind=KIND_ALWARAQ_PDF):
    return Source(name=name, kind=kind, pages=pages, paginated=paginated)


# ── Real book: 91966, Andersen's Fairy Tales ─────────────────────────────────


class TestBook91966(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ia.clear_cache()
        cls.w = w_pages_from_allpages(_fixture("91966_allpages.json")["fullBookPages"])
        cls.pdf2 = source("91966-2.pdf", clean_pdf_pages(_fixture("91966-2_pages.json")))
        cls.pdf1 = source("91966-1.pdf", clean_pdf_pages(_fixture("91966-1_pages_first150.json")))
        cls.a2 = ia.align_source(cls.w, cls.pdf2)
        cls.a1 = ia.align_source(cls.w, cls.pdf1)
        cls.merged = ia.merge(cls.w, [cls.a2, cls.a1])

    def test_w_parsed(self):
        self.assertEqual(sorted(self.w), list(range(1, 120)))

    def test_pdf2_is_the_same_book(self):
        a = self.a2
        self.assertEqual(a.verdict, VERDICT_SAME)
        self.assertAlmostEqual(a.coverage, 0.95, delta=0.05)
        self.assertGreaterEqual(a.containment, 0.95)
        self.assertEqual(a.shingle_size, 4)
        self.assertGreater(a.hit_rate, 0.5)
        self.assertEqual(len(a.words), len(a.word_page))
        # Pages assigned to words never go down outside short end-note runs.
        pages = [p for p in a.word_page if p is not None]
        self.assertGreater(len(pages), 0.95 * len(a.words))

    def test_raw_pdf2_is_also_the_same_book(self):
        raw = ia.align_source(self.w, source("raw.pdf", _fixture("91966-2_pages.json")))
        self.assertEqual(raw.verdict, VERDICT_SAME)
        self.assertAlmostEqual(raw.coverage, 0.95, delta=0.05)

    def test_pdf1_subset_is_not_used(self):
        a = self.a1
        self.assertIn(a.verdict, (VERDICT_DIFFERENT, VERDICT_UNCLEAR))
        self.assertFalse(a.used)
        self.assertLess(a.containment, 0.2)
        self.assertTrue(all(p is None for p in a.word_page))
        self.assertEqual(a.words_left_out, len(a.words))

    def test_merge_pages_and_choices(self):
        m = self.merged
        self.assertEqual(sorted(m.pages), list(range(1, 120)))
        self.assertTrue(all(m.pages[p].strip() for p in m.pages))
        for p in range(115, 120):
            self.assertEqual(m.choice[p], ia.W_NAME, p)
            self.assertEqual(m.pages[p], self.w[p].strip())
        from_pdf2 = sum(1 for p in range(1, 115) if m.choice[p] == "91966-2.pdf")
        self.assertGreater(from_pdf2, 57, f"PDF 2 chosen on {from_pdf2}/114 pages")
        self.assertNotIn("91966-1.pdf", set(m.choice.values()))
        self.assertEqual(m.gap_filled_pages, [])
        self.assertIn(ia.W_NAME, m.quality)
        self.assertIn("91966-2.pdf", m.quality)
        self.assertNotIn("91966-1.pdf", m.quality)
        self.assertTrue(any("91966-1.pdf was not used" in w for w in m.warnings))

    def test_merge_never_repeats_text(self):
        size = 12
        def repeated(pages):
            seen, rep = {}, set()
            for p, text in pages.items():
                for s in shingles(text, size):
                    if seen.setdefault(s, p) != p:
                        rep.add(s)
            return rep
        self.assertLessEqual(repeated(self.merged.pages), repeated(self.w))

    def test_page_boundaries_neither_repeat_nor_drop_text(self):
        # Where neighbouring pages come from different sources, the cut must be exact.
        def book(pages):
            return normalize_for_match(" ".join(pages[p] for p in sorted(pages))).split()
        out, w = book(self.merged.pages), book(self.w)
        out10 = Counter(tuple(out[i:i + 10]) for i in range(len(out) - 9))
        w10 = Counter(tuple(w[i:i + 10]) for i in range(len(w) - 9))
        self.assertEqual([s for s, n in out10.items() if n > max(1, w10[s])], [])
        shared = shingles(" ".join(self.w.values()), 6) & shingles(" ".join(self.pdf2.pages), 6)
        self.assertEqual(shared - {tuple(out[i:i + 6]) for i in range(len(out) - 5)}, set())

    def test_nothing_from_pdf1(self):
        w_and_2 = shingles(" ".join(self.w.values()), 8) | shingles(" ".join(self.pdf2.pages), 8)
        only1 = shingles(" ".join(self.pdf1.pages), 8) - w_and_2
        self.assertGreater(len(only1), 1000)
        out = shingles(" ".join(self.merged.pages.values()), 8)
        self.assertFalse(only1 & out)

    def test_joined_words_lose(self):
        # W page 1 has "TalesHans", "AndersenCHAPTER", "1THE": the PDF's text wins.
        self.assertEqual(self.merged.choice[1], "91966-2.pdf")
        self.assertNotIn("TalesHans", self.merged.pages[1])


# ── Synthetic alignment ──────────────────────────────────────────────────────


class TestAlignmentSynthetic(unittest.TestCase):
    def setUp(self):
        ia.clear_cache()

    def test_hashed_anchors_match_tuple_version(self):
        texts = page_texts(6, 200, seed=1)
        texts[2] = texts[2] + " " + " ".join(texts[0].split()[:40])   # shared phrase: not unique
        w = {i + 1: t for i, t in enumerate(texts)}
        owner, first_at = {}, {}
        for p, t in w.items():
            toks = normalize_for_match(t).split()
            for i in range(len(toks) - 3):
                owner.setdefault(tuple(toks[i:i + 4]), set()).add(p)
                first_at.setdefault((tuple(toks[i:i + 4]), p), i)
        expected = {s: next(iter(ps)) for s, ps in owner.items() if len(ps) == 1}

        index = ia._w_index(w)
        anchors, pages, offsets = index.anchors(4)
        self.assertEqual(len(anchors), len(expected))
        for s, p in expected.items():
            ids = np.array([index.vocab[t] for t in s], dtype=np.uint64)
            h = ia._shingle_hashes(ids, 4)[0]
            pos = np.searchsorted(anchors, h)
            self.assertEqual(anchors[pos], h)
            self.assertEqual(pages[pos], p)
            self.assertEqual(offsets[pos], first_at[(s, p)])

    def test_shuffled_and_missing_pages(self):
        texts = page_texts(10, 300, seed=2)
        w = {i + 1: t for i, t in enumerate(texts)}
        # A source with pages 1-8 only, one page moved out of order (single window run would be dropped;
        # a whole page keeps its own page only when within 2 pages of its neighbours).
        a = ia.align_source(w, source("part.pdf", texts[:8]))
        self.assertEqual(a.verdict, VERDICT_SAME)
        self.assertAlmostEqual(a.coverage, 0.8)
        self.assertEqual(a.containment, 1.0)
        self.assertEqual(a.word_page, [i // 300 + 1 for i in range(2400)])

        half = ia.align_source(w, source("half.pdf", texts[:4]))
        self.assertEqual(half.verdict, VERDICT_PART)
        self.assertTrue(half.used)

    def test_extra_material(self):
        texts = page_texts(6, 300, seed=3)
        w = {i + 1: t for i, t in enumerate(texts)}
        extra = page_texts(6, 300, seed=33)
        a = ia.align_source(w, source("collection.pdf", texts + extra))
        self.assertEqual(a.verdict, VERDICT_EXTRA)
        self.assertEqual(a.word_page[:1800], [i // 300 + 1 for i in range(1800)])
        self.assertTrue(all(p is None for p in a.word_page[1800:]))
        self.assertEqual(a.words_left_out, 1800)

    def test_unrelated_book(self):
        w = {i + 1: t for i, t in enumerate(page_texts(6, 300, seed=4))}
        a = ia.align_source(w, source("other.pdf", page_texts(6, 300, seed=44)))
        self.assertEqual(a.verdict, VERDICT_DIFFERENT)
        self.assertEqual(a.hit_rate, 0.0)
        self.assertEqual(a.words_left_out, 1800)

    @staticmethod
    def _arabic_pages(n_pages, words_per_page, seed):
        rnd = random.Random(seed)
        letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
        vocab = ["".join(rnd.choice(letters) for _ in range(rnd.randint(3, 7))) for _ in range(5000)]
        words = [rnd.choice(vocab) for _ in range(n_pages * words_per_page)]
        return [" ".join(words[i * words_per_page:(i + 1) * words_per_page]) for i in range(n_pages)]

    def test_low_hit_rate_retries_with_3_word_shingles_for_arabic(self):
        texts = self._arabic_pages(6, 300, seed=41)
        w = {i + 1: t for i, t in enumerate(texts)}
        # OCR-like: every 4th word misread, so no 4-word shingle survives but 3-word ones do.
        words = " ".join(texts).split()
        ocr = [x + "ق" if i % 4 == 3 else x for i, x in enumerate(words)]
        a = ia.align_source(w, source("ocr.pdf", [" ".join(ocr)]))
        self.assertEqual(a.shingle_size, 3)
        self.assertEqual(a.verdict, VERDICT_SAME)
        self.assertGreater(a.coverage, 0.95)

    def test_no_3_word_retry_for_english(self):
        # On English the retry let a different translation pass as the book (91966-1.pdf).
        texts = page_texts(6, 300, seed=41)
        w = {i + 1: t for i, t in enumerate(texts)}
        words = " ".join(texts).split()
        ocr = [x + "q" if i % 4 == 3 else x for i, x in enumerate(words)]
        a = ia.align_source(w, source("ocr.pdf", [" ".join(ocr)]))
        self.assertEqual(a.shingle_size, 4)

    def test_no_retry_for_another_language(self):
        w = {i + 1: t for i, t in enumerate(page_texts(4, 300, seed=42))}
        arabic = " ".join(["العلم نور يهدي به الله من يشاء"] * 100)
        a = ia.align_source(w, source("ar.pdf", [arabic]))
        self.assertEqual(a.shingle_size, 4)
        self.assertFalse(a.used)

    def test_verdict_table(self):
        v = ia._verdict
        self.assertEqual(v(0.5, 0.6), VERDICT_SAME)
        self.assertEqual(v(0.5, 0.59), VERDICT_EXTRA)
        self.assertEqual(v(0.49, 0.6), VERDICT_PART)
        self.assertEqual(v(0.49, 0.19), VERDICT_DIFFERENT)
        self.assertEqual(v(0.49, 0.2), VERDICT_UNCLEAR)
        self.assertEqual(v(0.49, 0.59), VERDICT_UNCLEAR)
        self.assertEqual(set(USED_VERDICTS), {VERDICT_SAME, VERDICT_EXTRA, VERDICT_PART})

    def test_gap_filling_empty_w_page(self):
        texts = page_texts(6, 300, seed=5)
        w = {i + 1: t for i, t in enumerate(texts)}
        w[4] = ""                                     # Alwaraq has no text for page 4; the PDF does
        a = ia.align_source(w, source("book.pdf", texts))
        self.assertEqual(a.verdict, VERDICT_SAME)
        self.assertEqual(a.word_page[900:1200], [4] * 300)
        self.assertEqual(a.word_page, [i // 300 + 1 for i in range(1800)])

        m = ia.merge(w, [a])
        self.assertEqual(m.gap_filled_pages, [4])
        self.assertEqual(m.choice[4], "book.pdf")
        self.assertEqual(m.pages[4], texts[3])
        self.assertTrue(any("Empty pages filled" in x for x in m.warnings))

    def test_gap_filling_is_capped(self):
        texts = page_texts(6, 300, seed=6)
        w = {i + 1: t for i, t in enumerate(texts)}
        w[4] = ""
        flood = " ".join(word_list(3000, seed=66))     # > 3 x the average page: not filled
        a = ia.align_source(w, source("book.pdf", texts[:3] + [flood] + texts[4:]))
        self.assertTrue(a.used)
        self.assertTrue(all(p is None for p in a.word_page[900:3900]))
        m = ia.merge(w, [a])
        self.assertEqual(m.pages[4], "")
        self.assertEqual(m.gap_filled_pages, [])

    def test_foreign_runs_are_capped(self):
        texts = page_texts(6, 300, seed=7)
        w = {i + 1: t for i, t in enumerate(texts)}
        p2, p3, p4, p5 = (t.split() for t in texts[1:5])
        short = word_list(30, seed=77)     # inside page 2: <= 60 words, kept on page 2
        long = word_list(210, seed=78)     # inside page 3: > max(60, 150), left out
        edge = word_list(210, seed=79)     # between pages 4 and 5: left out
        words = (texts[0].split() + p2[:150] + short + p2[150:] + p3[:150] + long + p3[150:]
                 + p4 + edge + p5 + texts[5].split())
        a = ia.align_source(w, source("book.pdf", [" ".join(words)]))
        self.assertEqual(a.verdict, VERDICT_SAME)
        wp = dict(zip(range(len(words)), a.word_page))
        at = {w_: i for i, w_ in enumerate(words)}
        self.assertTrue(all(wp[at[x]] == 2 for x in short))
        # Whole foreign windows are left out; words sharing a window with the book keep its page.
        long_pages = [wp[at[x]] for x in long]
        self.assertGreaterEqual(long_pages.count(None), 180)
        self.assertTrue(set(long_pages) <= {None, 3})
        edge_pages = [wp[at[x]] for x in edge]
        self.assertGreaterEqual(edge_pages.count(None), 180)
        self.assertTrue(set(edge_pages) <= {None, 4, 5})
        m = ia.merge(w, [a])
        self.assertNotIn(long[100], m.pages[3].split())
        self.assertNotIn(edge[100], " ".join(m.pages.values()).split())

    def test_end_notes_keep_their_page(self):
        texts = page_texts(8, 300, seed=8)
        note = " ".join(word_list(120, seed=88))
        main3 = " ".join(texts[2].split()[:180])
        w = {i + 1: t for i, t in enumerate(texts)}
        w[3] = main3 + " " + note                    # the reader prints the note inline on page 3
        src = texts[:2] + [main3] + texts[3:] + [note]   # the PDF puts it at the end of the book
        a = ia.align_source(w, source("book.pdf", src))
        self.assertEqual(a.verdict, VERDICT_SAME)
        n = len(a.words)
        self.assertEqual(a.word_page[n - 120:], [3] * 120)
        self.assertEqual(a.word_page[600:780], [3] * 180)
        self.assertEqual(a.word_page[780:n - 120], [i // 300 + 4 for i in range(1500)])

    def test_lone_out_of_order_window_is_ignored(self):
        texts = page_texts(6, 300, seed=9)
        w = {i + 1: t for i, t in enumerate(texts)}
        quote = texts[0].split()[:30]                 # a phrase of page 1 repeated on page 5
        words = " ".join(texts[:4]).split() + texts[4].split()[:150] + quote + texts[4].split()[150:] \
            + texts[5].split()
        a = ia.align_source(w, source("book.pdf", [" ".join(words)]))
        self.assertEqual(a.word_page[1350:1380], [5] * 30)   # filled from its neighbours, not page 1

    def test_no_source_words(self):
        w = {1: "one two three four five", 2: "six seven eight nine ten"}
        a = ia.align_source(w, source("empty.pdf", ["", " "]))
        self.assertEqual(a.words, [])
        self.assertFalse(a.used)
        empty = ia.align_source({1: "", 2: ""}, source("x.pdf", ["some words here and there"]))
        self.assertFalse(empty.used)


# ── Quality score ────────────────────────────────────────────────────────────

EN_CLEAN = (
    "Many years ago, there was an Emperor, who was so excessively fond of new clothes, that he spent all "
    "his money in dress. He did not trouble himself in the least about his soldiers; nor did he care to go "
    "either to the theatre or the chase, except for the opportunities then afforded him for displaying his "
    "new clothes. He had a different suit for each hour of the day. One day, two rogues, calling themselves "
    "weavers, made their appearance. They gave out that they knew how to weave stuffs of the most beautiful "
    "colors and elaborate patterns, the clothes manufactured from which should have the wonderful property "
    "of remaining invisible to everyone who was unfit for the office he held. It was the 3rd of May, 1990s style."
)
AR_CLEAN = (
    "قال الشيخ أبو محمد رحمه الله إن العلم نور يهدي به الله من يشاء من عباده، وإن الجهل ظلمة لا يخرج منها "
    "إلا من أراد الله به خيرا. وكان العلماء في ذلك الزمان يجلسون في المساجد ويعلمون الناس أمور دينهم ودنياهم، "
    "ويكتبون الكتب في الفقه واللغة والأدب والتاريخ. وقد روي عن الخليل بن أحمد أنه قال: لا يعرف العلم إلا من "
    "طلبه في صغره وكبره، وسافر إليه في البلدان؛ فإن العلم لا يأتي إلى أحد في بيته. وكتب سنة ١٢٠ للهجرة."
)


def _glue(text: str, every: int = 40) -> str:
    """Join one word in `every` to the next one (as a PDF or an old export drops spaces)."""
    words, out, i = text.split(), [], 0
    while i < len(words):
        if i % every == every - 1 and i + 1 < len(words):
            nxt = words[i + 1]
            out.append(words[i] + (nxt[:1].upper() + nxt[1:] if nxt.isascii() else nxt))
            i += 2
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _ocr(text: str) -> str:
    rng = random.Random(1)
    out = []
    for w in text.split():
        r = rng.random()
        if r < 0.2:
            out.append(" ".join(w))                              # letters spaced out
        elif r < 0.4:
            out.append(w[:len(w) // 2] + rng.choice("~^¤¦�") + w[len(w) // 2:])
        else:
            out.append(w)
    return " ".join(out)


class TestQuality(unittest.TestCase):
    def _order(self, clean):
        glued, junk = _glue(clean), _ocr(clean)
        vocab = Counter()
        for t in (clean, glued, junk, clean):     # W + PDF of the same page
            vocab.update(ia.vocab_tokens(t))
        longest = max(map(ia.text_length, (clean, glued, junk)))
        q = [ia.quality(t, vocab, longest) for t in (clean, glued, junk)]
        self.assertGreater(q[0], q[1], q)
        self.assertGreater(q[1], q[2], q)
        return q

    def test_english(self):
        q = self._order(EN_CLEAN)
        self.assertGreater(q[0], 0.95)

    def test_arabic(self):
        q = self._order(AR_CLEAN)
        self.assertGreater(q[0], 0.95)

    def test_parts(self):
        vocab = Counter(ia.vocab_tokens(EN_CLEAN) * 2)
        parts = ia.quality_parts(EN_CLEAN, vocab, ia.text_length(EN_CLEAN))
        self.assertEqual(set(parts), {"glue", "junk", "broken", "vocabulary", "completeness", "total"})
        self.assertEqual(parts["glue"], 1.0)        # "3rd", "1990s" are not joins
        self.assertEqual(parts["junk"], 1.0)
        self.assertEqual(parts["broken"], 1.0)      # "a" is a word
        self.assertEqual(parts["vocabulary"], 1.0)
        self.assertAlmostEqual(parts["total"], 1.0)
        self.assertEqual(ia.quality("", vocab, 10), 0.0)

    def test_glue_signs(self):
        self.assertEqual(ia._glued_tokens("TalesHans AndersenCHAPTER 1THE looms.The clothes"), 4)
        self.assertEqual(ia._glued_tokens("the 1st and 19th and 2nd, 1990s; 3rd."), 0)
        self.assertEqual(ia._glued_tokens("a" * 26 + " " + "b" * 25), 1)
        self.assertEqual(ia._glued_tokens("والعلماءوالفقهاء العلماء"), 1)
        self.assertEqual(ia._glued_tokens("وَالْعُلَمَاءُ الْفُقَهَاءُ"), 0)   # diacritics do not count as letters

    def test_completeness(self):
        vocab = Counter(ia.vocab_tokens(EN_CLEAN) * 2)
        n = ia.text_length(EN_CLEAN)
        full = ia.quality_parts(EN_CLEAN, vocab, int(n / 0.9))["completeness"]
        half = ia.quality_parts(EN_CLEAN, vocab, n * 2)["completeness"]
        mid = ia.quality_parts(EN_CLEAN, vocab, int(n / 0.7))["completeness"]
        self.assertEqual(full, 1.0)
        self.assertEqual(half, 0.0)
        self.assertAlmostEqual(mid, 0.5, delta=0.01)

    def test_w_wins_within_margin_and_never_joined(self):
        texts = page_texts(4, 300, seed=10)
        w = {i + 1: t for i, t in enumerate(texts)}
        a = ia.align_source(w, source("book.pdf", texts))
        m = ia.merge(w, [a])
        self.assertEqual(set(m.choice.values()), {ia.W_NAME})       # identical text: W wins the tie
        self.assertEqual(m.pages, w)


# ── Merge details ────────────────────────────────────────────────────────────


class TestMerge(unittest.TestCase):
    def setUp(self):
        ia.clear_cache()

    def test_duplicate_w_pages_reported(self):
        texts = page_texts(8, 200, seed=11)
        texts[5] = texts[2]
        texts[6] = " ".join(texts[2].split()[:-2] + ["xx", "yy"])     # near-identical
        w = {i + 1: t for i, t in enumerate(texts)}
        m = ia.merge(w, [])
        self.assertEqual(m.duplicate_pages, [[3, 6, 7]])
        self.assertEqual(m.pages, w)
        self.assertTrue(any("nearly the same text" in x for x in m.warnings))

    def test_empty_w_page_without_candidate(self):
        w = {1: "alpha beta gamma delta", 2: "", 3: "epsilon zeta eta theta"}
        m = ia.merge(w, [])
        self.assertEqual(m.pages[2], "")
        self.assertEqual(m.gap_filled_pages, [])
        self.assertEqual(m.quality, {ia.W_NAME: m.quality[ia.W_NAME]})

    def test_cleaner_source_wins(self):
        texts = page_texts(4, 300, seed=12)
        w = {i + 1: t for i, t in enumerate(texts)}
        words = texts[1].split()
        w[2] = " ".join(words[i] + words[i + 1].capitalize() if i % 20 == 5 else words[i]
                        for i in range(0, len(words)) if i % 20 != 6)   # glued every 20 words
        a = ia.align_source(w, source("clean.pdf", texts))
        self.assertTrue(a.used)
        m = ia.merge(w, [a])
        self.assertEqual(m.choice[2], "clean.pdf")
        self.assertEqual(m.pages[2], texts[1])
        self.assertEqual(m.choice[1], ia.W_NAME)


class TestWithoutReference(unittest.TestCase):
    def setUp(self):
        ia.clear_cache()

    def test_pdf_matching_page_count_maps_one_to_one(self):
        texts = page_texts(10, 200, seed=13)
        pdf = source("a.pdf", texts)
        other = source("b.pdf", texts[:5])
        m = ia.merge_without_reference([pdf, other], total_pages=11)
        self.assertEqual(m.pages, {i + 1: t for i, t in enumerate(texts)})
        self.assertEqual(set(m.choice.values()), {"a.pdf"})
        self.assertFalse(any("Page numbers" in x or "no pages" in x for x in m.warnings))
        self.assertIn("b.pdf", m.quality)

    def test_pdf_with_other_page_count_warns(self):
        texts = page_texts(6, 200, seed=14)
        m = ia.merge_without_reference([source("a.pdf", texts)], total_pages=40)
        self.assertEqual(len(m.pages), 6)
        self.assertTrue(any("may differ from the Alwaraq reader" in x for x in m.warnings))

    def test_file_without_pages_is_split(self):
        sentences = []
        words = word_list(2000, seed=15)
        for i in range(0, 2000, 20):
            sentences.append(" ".join(words[i:i + 20]) + ".")
        doc = source("upload: notes.docx", ["\n".join(sentences)], paginated=False, kind=KIND_UPLOAD)
        m = ia.merge_without_reference([doc], total_pages=0)
        self.assertTrue(any("no pages" in x for x in m.warnings))
        self.assertEqual(" ".join(m.pages[p] for p in sorted(m.pages)).split(), " ".join(sentences).split())
        sizes = [len(t.split()) for t in m.pages.values()]
        self.assertTrue(all(340 <= n <= 525 for n in sizes[:-1]), sizes)
        self.assertTrue(all(m.pages[p].endswith(".") for p in m.pages))

    def test_paginated_beats_file_without_pages(self):
        texts = page_texts(5, 200, seed=16)
        doc = source("upload: book.txt", [" ".join(texts)], paginated=False, kind=KIND_UPLOAD)
        m = ia.merge_without_reference([doc, source("a.pdf", texts)], total_pages=5)
        self.assertEqual(len(m.pages), 5)
        self.assertIn("upload: book.txt", m.quality)

    def test_nothing_usable(self):
        bad = source("scan.pdf", ["", ""])
        m = ia.merge_without_reference([bad], total_pages=3)
        self.assertEqual(m.pages, {})
        self.assertTrue(m.warnings)


# ── Size: a 6,411-page book (book 89) ────────────────────────────────────────


class TestLargeBook(unittest.TestCase):
    def test_6411_pages_fast_and_small(self):
        ia.clear_cache()
        rng = np.random.default_rng(89)
        vocab = np.array(word_list(60000, seed=89), dtype=object)
        weights = 1.0 / (np.arange(len(vocab)) + 20.0)
        weights /= weights.sum()
        n_pages, per_page = 6411, 550
        idx = rng.choice(len(vocab), size=n_pages * per_page, p=weights)
        words = vocab[idx]
        w = {p + 1: " ".join(words[p * per_page:(p + 1) * per_page]) for p in range(n_pages)}
        src = source("vol3.pdf", [w[p] for p in range(3000, 3200)])

        started = time.time()
        a = ia.align_source(w, src)
        aligned = time.time() - started
        m = ia.merge(w, [a])
        total = time.time() - started

        index = ia._w_index(w)
        self.assertEqual(len(index.ids), n_pages * per_page)
        self.assertLess(index.nbytes, 150 * 1024 * 1024)
        self.assertEqual(a.verdict, VERDICT_PART)
        self.assertGreater(a.containment, 0.95)
        self.assertEqual(len(m.pages), n_pages)
        self.assertLess(total, 20.0, f"align {aligned:.1f} s, align + merge {total:.1f} s")
        print(f"\n6,411 pages: align {aligned:.1f} s, align + merge {total:.1f} s, index {index.nbytes / 2**20:.0f} MB")
        ia.clear_cache()


if __name__ == "__main__":
    unittest.main()


class AgreementGateTest(unittest.TestCase):
    """A file may only replace a page with the same text (cleaner), never other wording."""

    PAGE = ("Many years ago there was an Emperor who was so excessively fond of new clothes that he spent "
            "all his money in dress and did not trouble himself in the least about his soldiers")

    def test_same_text_with_joined_words_agrees(self):
        glued = self.PAGE.replace("clothes that", "clothesThat").replace("dress and", "dressAnd")
        self.assertTrue(ia.agrees(self.PAGE, glued))

    def test_other_translation_does_not_agree(self):
        other = ("Long ago lived an Emperor who loved fine new garments so much that he spent every coin "
                 "he had on clothing and cared nothing for his army or for going to the theatre")
        self.assertFalse(ia.agrees(other, self.PAGE))

    def test_page_plus_much_extra_does_not_agree(self):
        extra = self.PAGE + " " + " ".join(f"unrelated{i} words{i} here{i}" for i in range(40))
        self.assertFalse(ia.agrees(extra, self.PAGE))

    def test_disagreeing_candidate_never_replaces_the_page(self):
        w = {1: self.PAGE.replace("clothes that", "clothesThat") * 1}
        other = ("Long ago lived an Emperor who loved fine new garments so much that he spent every coin "
                 "he had on clothing and cared nothing for his army or for going to the theatre")
        words = other.split()
        fake = Alignment(source_name="other.pdf", words=words, word_page=[1] * len(words), coverage=1.0,
                         containment=1.0, verdict=VERDICT_SAME, shingle_size=4, hit_rate=1.0)
        result = ia.merge(w, [fake])
        self.assertEqual(result.choice[1], ia.W_NAME)
        self.assertTrue(any("other.pdf" in w and "differs" in w for w in result.warnings))
