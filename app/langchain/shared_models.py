"""
One copy of each embedding model per process.

Several modules used to load their own copy of the same model: the multilingual
mpnet model three times (chroma_store, batuta_books, alwaraq retrieval) and
multilingual-e5-small four times (articles, diaralaqool, motanabi,
cinemapedia_quiz), plus once more for awards. That was about 5.6 GB of weights
on a 3.8 GB server. They now ask this module, which loads each model once and
hands every caller the same object. Same model, same settings, same vectors:
nothing stored needs to change.

Sharing is safe across threads: inference does not change the model, and the
tokenizer only changes its settings when a call asks for different ones, which
these callers never do.
"""

import threading

_lock = threading.Lock()
_sentence_models: dict[str, object] = {}
_hf_embeddings: dict[str, object] = {}


def sentence_model(name: str):
    """The process's SentenceTransformer for `name`, loaded on the first call."""
    model = _sentence_models.get(name)
    if model is None:
        with _lock:
            model = _sentence_models.get(name)
            if model is None:
                from sentence_transformers import SentenceTransformer

                print(f"[models] Loading embedding model {name}")
                model = SentenceTransformer(name)
                _sentence_models[name] = model
    return model


def hf_embeddings(name: str):
    """The process's LangChain HuggingFaceEmbeddings for `name`, loaded on the first call."""
    embeddings = _hf_embeddings.get(name)
    if embeddings is None:
        with _lock:
            embeddings = _hf_embeddings.get(name)
            if embeddings is None:
                from langchain_huggingface import HuggingFaceEmbeddings

                print(f"[models] Loading embedding model {name} (LangChain)")
                embeddings = HuggingFaceEmbeddings(model_name=name)
                _hf_embeddings[name] = embeddings
    return embeddings
