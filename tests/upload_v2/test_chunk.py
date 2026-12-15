"""v2 chunker (chromadbUploadPlan.md §5.6): same tokens as v1, whole words, a page marker on every chunk."""

import json
import os
import re
import unittest

from app.langchain.alwaraq_lib import ingest_chunk as ic

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures", "upload_v2")


def _pages_91966() -> dict[int, str]:
    data = json.loads(open(os.path.join(FIXTURES, "91966_allpages.json"), encoding="utf-8").read(), strict=False)
    parts = re.split(r"Page Number\s*:\s*(\d+)", data["fullBookPages"])
    return {int(parts[i]): " ".join(parts[i + 1].split()) for i in range(1, len(parts), 2)}


class BuildTextTest(unittest.TestCase):
    def test_same_format_as_other_books_and_empty_pages_skipped(self):
        text, starts = ic.build_text({2: "second  page", 1: "first", 3: "   "})
        self.assertEqual(text, "Page Number : 1 first Page Number : 2 second page")
        self.assertEqual(starts, [(0, 1), (len("Page Number : 1 first "), 2)])

    def test_empty(self):
        self.assertEqual(ic.chunk_pages({1: "", 2: " "}), [])


class ChunkRealBookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = _pages_91966()
        cls.chunks = ic.chunk_pages(cls.pages)
        cls.tokenizer = ic.get_tokenizer()

    def test_count_matches_v1_for_this_book(self):
        self.assertEqual(len(self.chunks), 172)

    def test_tokenizer_ids_match_v1(self):
        from transformers import AutoTokenizer

        text = ic.build_text(self.pages)[0][:50000]
        v1 = AutoTokenizer.from_pretrained(ic.EMBEDDING_MODEL).encode(text, add_special_tokens=False)
        self.assertEqual(self.tokenizer.encode(text, add_special_tokens=False).ids, v1)

    def test_every_chunk_starts_with_the_right_page_marker(self):
        for chunk in self.chunks:
            m = re.match(r"Page Number : (\d+) ", chunk)
            self.assertIsNotNone(m)
            page = int(m.group(1))
            opening = " ".join(chunk[m.end():].split()[:3])  # the first words after the marker
            self.assertIn(opening, self.pages[page], f"chunk marked page {page} does not start on that page")

    def test_windows_fit_and_no_word_is_cut(self):
        words = set(ic.build_text(self.pages)[0].split())
        for chunk in self.chunks:
            self.assertLessEqual(len(self.tokenizer.encode(chunk, add_special_tokens=False).ids), ic.MAX_TOKENS + 8)
            self.assertIn(chunk.split()[-1], words)
            self.assertIn(re.sub(r"^Page Number : \d+ ", "", chunk).split()[0], words | {"Page"})

    def test_whole_book_is_covered_in_order(self):
        text = ic.build_text(self.pages)[0]
        last = text.split()[-12:]
        self.assertTrue(self.chunks[-1].endswith(" ".join(last)))
        self.assertIn("Many years ago, there was an Emperor", self.chunks[0])

    def test_tokenizing_in_segments_gives_the_same_offsets_and_chunks(self):
        # Big books are tokenized a few pages at a time to keep memory low (book 89: 5.7 GB -> 1.1 GB);
        # that must not change a single token or chunk.
        text, starts = ic.build_text(self.pages)
        full = self.tokenizer.encode(text, add_special_tokens=False).offsets
        tok_start, tok_end = ic._token_offsets(text, [o for o, _ in starts], self.tokenizer)
        self.assertEqual(list(zip(tok_start.tolist(), tok_end.tolist())), [tuple(o) for o in full])
        saved = ic.SEGMENT_CHARS
        try:
            ic.SEGMENT_CHARS = 1000  # a few pages per segment
            self.assertEqual(ic.chunk_pages(self.pages), self.chunks)
            ic.SEGMENT_CHARS = 10**12  # the whole book in one call
            self.assertEqual(ic.chunk_pages(self.pages), self.chunks)
        finally:
            ic.SEGMENT_CHARS = saved


class SizeCheckTest(unittest.TestCase):
    def test_old_91966_upload_is_stopped(self):
        self.assertIsNotNone(ic.size_problem(2_744_503, 298_383, 3127, 119))

    def test_large_vowelled_arabic_book_passes(self):
        # book 89: 6,411 pages, 23,015 chunks, text about the Alwaraq size
        self.assertIsNone(ic.size_problem(20_192_300, 20_192_300, 23_015, 6_411))

    def test_text_much_bigger_than_alwaraq_is_stopped(self):
        self.assertIsNotNone(ic.size_problem(500_000, 300_000, 200, 119))


class CoveredPagesTest(unittest.TestCase):
    def test_markers_and_start_page(self):
        self.assertEqual(ic.chunk_pages_covered("Page Number : 3 a b Page Number : 4 c", None), {3, 4})
        self.assertEqual(ic.chunk_pages_covered("no marker", 7), {7})


if __name__ == "__main__":
    unittest.main()
