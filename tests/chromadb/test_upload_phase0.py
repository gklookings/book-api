"""
Phase 0 of chromadbUploadPlan.md: one copy of each model, the tokenizer loaded once,
chunks unchanged, download timeout, temp files removed, and old chunks replaced in
one transaction. No model, LLM or database is touched: all are faked.
"""

import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from app.langchain import shared_models

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


class FakeModel:
    def encode(self, texts, **kwargs):
        return [np.zeros(768, dtype=np.float32) for _ in texts]


def _import_chroma_store():
    """chroma_store loads the model and builds the LLM at import: fake both."""
    if "app.langchain.chroma_store" in sys.modules:
        return sys.modules["app.langchain.chroma_store"]
    os.environ.setdefault("OPENAI_API_KEY", "test-key")
    with mock.patch.object(shared_models, "sentence_model", return_value=FakeModel()):
        from app.langchain import chroma_store
    return chroma_store


class SharedModelsTest(unittest.TestCase):
    def setUp(self):
        self._saved = (dict(shared_models._sentence_models), dict(shared_models._hf_embeddings))
        shared_models._sentence_models.clear()
        shared_models._hf_embeddings.clear()

    def tearDown(self):
        shared_models._sentence_models.clear()
        shared_models._sentence_models.update(self._saved[0])
        shared_models._hf_embeddings.clear()
        shared_models._hf_embeddings.update(self._saved[1])

    def test_sentence_model_is_loaded_once_and_shared(self):
        loads = []
        fake_module = mock.MagicMock()
        fake_module.SentenceTransformer.side_effect = lambda name: loads.append(name) or object()
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}):
            results = []
            threads = [threading.Thread(target=lambda: results.append(shared_models.sentence_model("m")))
                       for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            other = shared_models.sentence_model("other")
        self.assertEqual(loads, ["m", "other"])
        self.assertTrue(all(r is results[0] for r in results))
        self.assertIsNot(other, results[0])

    def test_hf_embeddings_is_loaded_once_and_shared(self):
        loads = []
        fake_module = mock.MagicMock()
        fake_module.HuggingFaceEmbeddings.side_effect = lambda model_name: loads.append(model_name) or object()
        with mock.patch.dict(sys.modules, {"langchain_huggingface": fake_module}):
            first = shared_models.hf_embeddings("e5")
            second = shared_models.hf_embeddings("e5")
        self.assertIs(first, second)
        self.assertEqual(loads, ["e5"])

    def test_alwaraq_retrieval_uses_the_shared_copy(self):
        from app.langchain.alwaraq_lib import retrieval

        model = FakeModel()
        shared_models._sentence_models[EMBEDDING_MODEL] = model
        with mock.patch.object(retrieval, "_model", None):
            self.assertIs(retrieval._get_model(), model)


class SplitTextTest(unittest.TestCase):
    def setUp(self):
        self.cs = _import_chroma_store()

    @staticmethod
    def _old_split(tokenizer, text, max_tokens=512, overlap=50):
        """The chunker as it was before Phase 0 (minus its printing)."""
        tokens = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(tokens), max_tokens - overlap):
            chunks.append(tokenizer.decode(tokens[i : i + max_tokens], skip_special_tokens=True))
            if i + max_tokens >= len(tokens):
                break
        return chunks

    def test_chunks_are_unchanged(self):
        text = ("Page Number : 1 Many years ago, there was an Emperor, who was so excessively fond of new "
                "clothes. وكان في قديم الزمان ملك يحب الثياب الجديدة حبا شديدا. ") * 120
        tokenizer = self.cs._get_tokenizer(EMBEDDING_MODEL)
        self.assertEqual(self.cs.split_text_into_chunks(text), self._old_split(tokenizer, text))

    def test_tokenizer_is_loaded_once(self):
        with mock.patch.dict(self.cs._tokenizers, clear=True), \
                mock.patch.object(self.cs.AutoTokenizer, "from_pretrained") as load:
            load.return_value.encode.return_value = list(range(10))
            load.return_value.decode.return_value = "x"
            for _ in range(5):
                self.cs.split_text_into_chunks("some text")
        load.assert_called_once()


class ExtractTextTest(unittest.TestCase):
    def setUp(self):
        self.cs = _import_chroma_store()
        self.created = []
        real = tempfile.NamedTemporaryFile

        def tracking(*args, **kwargs):
            f = real(*args, **kwargs)
            self.created.append(f.name)
            return f

        patcher = mock.patch.object(self.cs.tempfile, "NamedTemporaryFile", side_effect=tracking)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_url_download_has_a_timeout_and_temp_file_is_removed(self):
        response = mock.Mock(status_code=200, content=b"hello world from a text file")
        with mock.patch.object(self.cs.requests, "get", return_value=response) as get:
            docs = self.cs.extract_text_from_file("https://example.org/book.txt")
        self.assertEqual(get.call_args.kwargs.get("timeout"), self.cs.DOWNLOAD_TIMEOUT)
        self.assertEqual(docs[0].page_content, "hello world from a text file")
        self.assertTrue(self.created)
        self.assertFalse(any(os.path.exists(p) for p in self.created))

    def test_uploaded_file_temp_file_is_removed(self):
        upload = mock.Mock(filename="book.txt")
        upload.file.read.return_value = b"uploaded text"
        docs = self.cs.extract_text_from_file(upload)
        self.assertEqual(docs[0].page_content, "uploaded text")
        self.assertFalse(any(os.path.exists(p) for p in self.created))

    def test_temp_file_is_removed_when_reading_fails(self):
        upload = mock.Mock(filename="book.pdf")
        upload.file.read.return_value = b"not really a pdf"
        self.assertIsNone(self.cs.extract_text_from_file(upload))
        self.assertTrue(self.created)
        self.assertFalse(any(os.path.exists(p) for p in self.created))


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=None):
        self.conn.events.append(("execute", " ".join(sql.split())[:30]))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConn:
    def __init__(self):
        self.events = []

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.events.append(("commit",))

    def rollback(self):
        self.events.append(("rollback",))

    def close(self):
        self.events.append(("close",))


class StoreDocumentTransactionTest(unittest.TestCase):
    def setUp(self):
        self.cs = _import_chroma_store()
        self.conn = FakeConn()
        for target, value in (("sentence_transformer_ef", FakeModel()),):
            patcher = mock.patch.object(self.cs, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(self.cs.psycopg2, "connect", return_value=self.conn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_delete_and_insert_are_committed_together(self):
        def insert(cur, query, values, page_size):
            self.conn.events.append(("insert", len(values)))

        with mock.patch.object(self.cs.extras, "execute_values", side_effect=insert):
            data, status = self.cs.store_document("91966", None, "some book text " * 50)
        self.assertEqual(status, 200)
        kinds = [e[0] for e in self.conn.events]
        self.assertEqual(kinds, ["execute", "insert", "commit", "close"])
        self.assertTrue(self.conn.events[0][1].startswith("DELETE FROM books"))

    def test_failed_insert_rolls_back_and_keeps_the_old_book(self):
        with mock.patch.object(self.cs.extras, "execute_values", side_effect=RuntimeError("insert failed")):
            data, status = self.cs.store_document("91966", None, "some book text " * 50)
        self.assertEqual(status, 500)
        kinds = [e[0] for e in self.conn.events]
        self.assertNotIn("commit", kinds)
        self.assertEqual(kinds[-2:], ["rollback", "close"])


if __name__ == "__main__":
    unittest.main()
