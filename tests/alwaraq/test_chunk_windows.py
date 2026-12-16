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
