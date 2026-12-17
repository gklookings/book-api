import os
import unittest
from types import SimpleNamespace
from unittest import mock

from app.langchain.alwaraq_lib import book_prep, chunk_pieces, chunk_windows


class _Tok:
    """Whitespace tokenizer with character offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        import re

        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def _words(n):
    return " ".join(f"w{i}" for i in range(n))


class PiecesTest(unittest.TestCase):
    def test_a_512_token_chunk_gives_3_overlapping_pieces(self):
        text = _words(512)
        pieces = chunk_pieces.chunk_pieces(text, _Tok())
        self.assertEqual(len(pieces), 3)  # tokens 0-249, 200-449, 400-511
        self.assertTrue(pieces[0][2].startswith("w0 ") and pieces[0][2].endswith(" w249"))
        self.assertTrue(pieces[1][2].startswith("w200 "))
        self.assertTrue(pieces[2][2].endswith("w511"))

    def test_estimate_skips_prepared_text_and_counts_overlaps(self):
        texts = [_words(512), "already prepared"]
        with mock.patch.object(chunk_pieces, "_openai_token_counter", return_value=None):
            est = chunk_pieces.estimate(texts, {chunk_windows._md5("already prepared")}, tokenizer=_Tok())
        self.assertEqual((est["chunks_to_embed"], est["chunks_reused"], est["pieces"]), (1, 1, 3))
        # 250 + 250 + 112 tokens sent, times the OpenAI/local token ratio
        self.assertEqual(est["tokens_estimate"], int(612 * chunk_pieces.OPENAI_TOKEN_RATIO))
        self.assertGreater(est["cost_usd_estimate"], 0)

    def test_estimate_counts_with_openais_tokenizer_when_present(self):
        with mock.patch.object(chunk_pieces, "_openai_token_counter", return_value=lambda t: 7):
            est = chunk_pieces.estimate([_words(512)], tokenizer=_Tok())
        self.assertEqual(est["tokens_estimate"], 21)  # 3 pieces x 7


class _FakeEmbeddings:
    def __init__(self, fail_first=None):
        self.calls, self.fail_first = [], fail_first

    def create(self, model, input, dimensions):
        self.calls.append((model, list(input), dimensions))
        if self.fail_first:
            e, self.fail_first = self.fail_first, None
            raise e
        data = [SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(total_tokens=10 * len(input)))


class EmbedderTest(unittest.TestCase):
    def _embedder(self, fake):
        with mock.patch("openai.OpenAI", return_value=SimpleNamespace(embeddings=fake)):
            return chunk_pieces.OpenAIEmbedder(key="k")

    def test_batches_keeps_order_and_counts_tokens(self):
        fake = _FakeEmbeddings()
        emb = self._embedder(fake)
        with mock.patch.object(chunk_pieces, "REQUEST_INPUTS", 2):
            out = emb(["a", "bb", "ccc"])
        self.assertEqual(out, [[1.0], [2.0], [3.0]])  # in input order, though the reply was reversed
        self.assertEqual([len(c[1]) for c in fake.calls], [2, 1])
        self.assertEqual({(c[0], c[2]) for c in fake.calls}, {(chunk_pieces.MODEL, chunk_pieces.DIMS)})
        self.assertEqual(emb.tokens, 30)

    def test_rate_limit_is_retried(self):
        import httpx
        import openai

        response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
        fake = _FakeEmbeddings(fail_first=openai.RateLimitError("slow down", response=response, body=None))
        emb = self._embedder(fake)
        with mock.patch.object(chunk_pieces.time, "sleep") as sleep:
            self.assertEqual(emb(["a"]), [[1.0]])
        self.assertEqual(len(fake.calls), 2)
        sleep.assert_called_once()

    def test_spend_limit_is_not_retried(self):
        import httpx
        import openai

        response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
        error = openai.RateLimitError("limit", response=response,
                                      body={"code": "api_key_spend_limit_exceeded", "type": "insufficient_quota"})
        fake = _FakeEmbeddings(fail_first=error)
        emb = self._embedder(fake)
        with mock.patch.object(chunk_pieces.time, "sleep") as sleep, self.assertRaises(openai.RateLimitError):
            emb(["a"])
        self.assertEqual(len(fake.calls), 1)
        sleep.assert_not_called()

    def test_a_bad_request_is_not_retried(self):
        fake = _FakeEmbeddings(fail_first=ValueError("bad input"))
        emb = self._embedder(fake)
        with self.assertRaises(ValueError):
            emb(["a"])
        self.assertEqual(len(fake.calls), 1)


class DryRunTest(unittest.TestCase):
    def test_dry_run_never_calls_openai(self):
        with mock.patch.object(chunk_windows, "_read", return_value=[{"id": 1, "text_content": "new text"}]), \
                mock.patch.object(chunk_windows, "_safe_fetch", return_value=[]), \
                mock.patch.object(chunk_pieces, "_tokenizer", return_value=_Tok()), \
                mock.patch.object(chunk_pieces, "OpenAIEmbedder", side_effect=AssertionError("no OpenAI")):
            out = chunk_pieces.build_book("7", dry_run=True, log=lambda *a: None,
                                          encode=mock.Mock(side_effect=AssertionError("no OpenAI")))
        self.assertEqual((out["status"], out["pieces_embedded"]), ("dry_run", 1))


class _Conn:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.log.append("commit")

    def cursor(self):
        log = self.log

        class Cur:
            rowcount = 0

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def execute(self, sql, params=None):
                if "statement_timeout" not in sql:
                    log.append(sql.split()[0])

        return Cur()


class BatchedWriteTest(unittest.TestCase):
    def test_each_batch_is_committed_after_it_is_embedded(self):
        log = []
        chunks = [{"id": i, "text_content": f"text {i}"} for i in range(5)]

        def encode(texts):
            log.append(f"embed {len(texts)}")
            return [[0.0]] * len(texts)

        with mock.patch.object(chunk_windows, "_read", return_value=chunks), \
                mock.patch.object(chunk_windows, "_safe_fetch", return_value=[]), \
                mock.patch.object(chunk_windows.db, "get_conn", side_effect=lambda: _Conn(log)), \
                mock.patch.object(chunk_windows.psycopg2.extras, "execute_values",
                                  side_effect=lambda cur, sql, values, **k: log.append(f"insert {len(values)}")):
            out = chunk_windows.build_vectors("7", "alwaraq_chunk_pieces", lambda t: [(0, len(t), t)], encode,
                                              log=lambda *a: None, batch=2, label="pieces")
        self.assertEqual(log, ["DELETE", "commit",
                               "embed 2", "insert 2", "commit",
                               "embed 2", "insert 2", "commit",
                               "embed 1", "insert 1", "commit"])
        self.assertEqual(out["pieces_embedded"], 5)


class PrepStatusTest(unittest.TestCase):
    def _status(self, chunks, keywords, windows, pieces, job_state=None):
        cover = {chunk_windows.TABLE: windows, chunk_pieces.TABLE: pieces}
        with mock.patch("app.langchain.alwaraq_lib.db.fetch_one",
                        return_value={"chunks": chunks, "keyword_rows": keywords}), \
                mock.patch.object(chunk_windows, "coverage", side_effect=lambda d, t: cover[t]):
            return book_prep.status("7", job_state)

    def test_states(self):
        self.assertEqual(self._status(10, 10, 10, 10)["state"], "ready")
        self.assertEqual(self._status(10, 10, 10, 4)["state"], "partial")
        self.assertEqual(self._status(10, 10, 0, 0)["state"], "not_prepared")
        self.assertEqual(self._status(0, 0, 0, 0)["state"], "no_book")
        self.assertEqual(self._status(10, 10, 3, 0, job_state="running")["state"], "preparing")

    def test_numbers(self):
        out = self._status(8, 8, 8, 2)
        self.assertEqual(out["openai"]["chunks_done"], 2)
        self.assertEqual(out["openai"]["percent"], 25.0)
        self.assertFalse(out["openai"]["complete"])
        self.assertTrue(out["windows"]["complete"] and out["keywords"]["complete"])

    def test_policy_values(self):
        with mock.patch.dict(os.environ, {"ALWARAQ_UPLOAD_PIECES": "nonsense"}, clear=False):
            self.assertEqual(book_prep.policy("openai"), "all")
        with mock.patch.dict(os.environ, {"ALWARAQ_UPLOAD_WINDOWS": "OFF"}):
            self.assertEqual(book_prep.wanted("windows", True), (False, "switched off"))


if __name__ == "__main__":
    unittest.main()
