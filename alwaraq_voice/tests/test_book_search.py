"""Voice reuses the embedding model the main app already loaded."""

import sys
import types

import pytest

pytest.importorskip("pipecat")  # skipped where Pipecat is not installed

from alwaraq_voice import book_search, config  # noqa: E402


class FakeModel:
    def encode(self, texts):
        return [[0.0]]


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(book_search, "_model", None)
    for name, _, _ in book_search._LOADED_ELSEWHERE:
        monkeypatch.delitem(sys.modules, name, raising=False)
    return monkeypatch


def _fake_module(name, model_name, model):
    module = types.ModuleType(name)
    module.embedding_model = model_name
    module.sentence_transformer_ef = model
    return module


def test_reuses_model_loaded_by_the_app(fresh):
    model = FakeModel()
    fresh.setitem(sys.modules, "app.langchain.chroma_store",
                  _fake_module("app.langchain.chroma_store", config.EMBEDDING_MODEL, model))
    assert book_search._get_model() is model


def test_ignores_a_different_model(fresh):
    fresh.setitem(sys.modules, "app.langchain.chroma_store",
                  _fake_module("app.langchain.chroma_store", "some/other-model", FakeModel()))
    assert book_search._already_loaded_model() is None


def test_nothing_loaded_elsewhere(fresh):
    assert book_search._already_loaded_model() is None
