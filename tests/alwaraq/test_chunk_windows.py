import os
import unittest
from unittest import mock

from app.langchain.alwaraq_lib import chunk_windows, retrieval


class WindowSpansTest(unittest.TestCase):
    def _offsets(self, n):
        return [(2 * i, 2 * i + 1) for i in range(n)]

    def test_short_chunk_is_one_window(self):
        self.assertEqual(chunk_windows.window_spans(self._offsets(5), window=10, stride=5), [(0, 9)])

    def test_windows_overlap_and_reach_the_end(self):
        spans = chunk_windows.window_spans(self._offsets(25), window=10, stride=5)
        self.assertEqual(spans[0], (0, 19))
        self.assertEqual(spans[1][0], 10)  # token 5 starts at char 10
        self.assertEqual(spans[-1][1], 49)  # last token ends at char 49
        self.assertEqual(len(spans), 4)  # starts 0, 5, 10, 15

    def test_default_512_token_chunk_gives_8_windows(self):
        self.assertEqual(len(chunk_windows.window_spans(self._offsets(512))), 8)

    def test_empty(self):
        self.assertEqual(chunk_windows.window_spans([]), [])


class _Tok:
    """Whitespace tokenizer with character offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        import re

        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


class BuildBookTest(unittest.TestCase):
    def _build(self, chunks, have, reuse=None, force=False):
        model = mock.Mock(tokenizer=_Tok())
        encoded = []

        def encode(texts):
            encoded.extend(texts)
            return [[0.0]] * len(texts)

        def safe_fetch(sql, params):
            return [{"chunk_id": c} for c in have]

        with mock.patch.object(chunk_windows, "_read", return_value=chunks), \
             mock.patch.object(chunk_windows, "_safe_fetch", side_effect=safe_fetch), \
             mock.patch.object(chunk_windows, "_model", return_value=model):
            out = chunk_windows.build_book("7", dry_run=True, log=lambda *a: None,
                                           reuse_by_hash=reuse, force=force, encode=encode)
        return out, encoded

    def test_keeps_chunks_with_windows_copies_unchanged_text_embeds_the_rest(self):
        chunks = [{"id": 1, "text_content": "kept text"},
                  {"id": 2, "text_content": "same as before"},
                  {"id": 3, "text_content": "brand new"}]
        reuse = {chunk_windows._md5("same as before"): 99}
        out, encoded = self._build(chunks, have={1}, reuse=reuse)
        self.assertEqual((out["kept"], out["copied"], out["embedded_chunks"]), (1, 1, 1))
        self.assertEqual(encoded, ["brand new"])

    def test_force_embeds_everything(self):
        chunks = [{"id": 1, "text_content": "kept text"}]
        out, encoded = self._build(chunks, have={1}, reuse={chunk_windows._md5("kept text"): 9}, force=True)
        self.assertEqual((out["kept"], out["copied"], out["embedded_chunks"]), (0, 0, 1))
        self.assertEqual(encoded, ["kept text"])

    def test_nothing_to_embed(self):
        out, encoded = self._build([{"id": 1, "text_content": "x"}], have={1})
        self.assertEqual(out["windows_embedded"], 0)
        self.assertEqual(encoded, [])


def _p(key, doc):
    return {"key": key, "document_id": doc, "text": key}


class WindowSearchInRetrieveTest(unittest.TestCase):
    def _retrieve(self, vector_lists, window_lists):
        with mock.patch.object(retrieval, "get_book_info", return_value=None), \
             mock.patch.object(retrieval, "vector_search_books", return_value=vector_lists), \
             mock.patch.object(retrieval, "window_search_books", return_value=window_lists), \
             mock.patch.object(retrieval, "keyword_search_books", return_value=[]):
            return retrieval.retrieve(["a", "b"], ["q"], [], vectors=["[0]"])

    def test_windows_replace_chunk_vectors_of_the_same_book(self):
        found = self._retrieve([[_p("chunk-a", "a"), _p("chunk-b", "b")]], [[_p("win-a", "a")]])
        keys = {p["key"] for p in found}
        self.assertEqual(keys, {"win-a", "chunk-b"})  # book b has no windows: kept

    def test_no_windows_keeps_todays_search(self):
        found = self._retrieve([[_p("chunk-a", "a")]], [])
        self.assertEqual([p["key"] for p in found], ["chunk-a"])

    def test_switch_off(self):
        with mock.patch.dict(os.environ, {"ALWARAQ_WINDOWS": "off"}), \
             mock.patch.object(retrieval.db, "fetch_all", side_effect=AssertionError("no query")):
            self.assertEqual(retrieval.window_search_books(["a"], ["[0]"], 5), [])

    def test_drop_books(self):
        lists = [[_p("x", "a"), _p("y", "b")]]
        self.assertEqual(retrieval.drop_books(lists, {"a"}), [[_p("y", "b")]])


if __name__ == "__main__":
    unittest.main()
