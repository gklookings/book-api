"""
Passages from the whole Dairalaqool collection for a spoken question.

The collection is small (about 700 chunks, under 1 MB of text), so it is held
in memory: one 384-dimension float32 vector per chunk, about 1 MB. A question
is embedded and scored against all of them in about a millisecond. Searching
in Postgres instead would scan the whole `langchain_pg_embedding` table (40k+
rows, no index on collection_id) on every question.

Questions are embedded exactly as `/diaralaqool/answer` does it: the same
LangChain HuggingFaceEmbeddings object for `intfloat/multilingual-e5-small`,
`embed_query`, no prefix. Inside the book-api the process's existing copy is
used (`app.langchain.shared_models`), so no second model is loaded.
"""

import json
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
from loguru import logger

from dairalaqool_voice import config
from voice_core.db import ReadOnlyPool, connect_kwargs
from voice_core.passages import Passage

_db = ReadOnlyPool(
    lambda: connect_kwargs(
        url=config.DB_URL,
        host=config.DB_HOST,
        database=config.DB_NAME,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        statement_timeout_ms=config.DB_STATEMENT_TIMEOUT_MS,
    ),
    lambda: config.DB_POOL_MAX,
)

_LOAD_SQL = """
    SELECT em.id::text AS id, em.document, em.cmetadata::text AS meta, em.embedding::text AS vec
    FROM langchain_pg_embedding em
    JOIN langchain_pg_collection co ON co.uuid = em.collection_id
    WHERE co.name = %s
"""

# ── Cleaning ─────────────────────────────────────────────────────────────────
# Chunks from the old spreadsheet still carry its columns, e.g.
#   "... بل أتزوجها أنا!! 33.31952 بغداد 44.390259 2020-07-30 7 بلغني ..."
#   "... 934 ميلادية 2020-05-26 322 934 ميلادية 3 أطالع ..."
# Coordinates, dates and runs of bare numbers are removed so they never reach
# the speech. A single number in a sentence ("سنة 322 هـ") is kept.
_HEADER = re.compile(
    r"story_id content title latitude locationName longitude storyRealDate "
    r"audio_binary_data display_date storyYearHijari storyYearMiladi"
)
_COORD = re.compile(r"(?<![\w.])\d{1,3}\.\d{3,}(?![\w.])")
# A date column, with the year / next-row-id numbers that follow it.
_DATE = re.compile(
    r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)(?:\s+(?:\d+م?|ميلادية|ميلادي|هجرية|هجريّة|هحريّة|م)(?=\s|$))*"
)
_ELLIPSIS = re.compile(r"(?<!\S)(?:\.\.\.|…)(?!\S)")
_YEAR_WORD = r"(?:ميلادية|ميلادي|هجرية|هجريّة|هحريّة|م)"
_NUMISH = re.compile(rf"^(?:\d+{_YEAR_WORD}?|{_YEAR_WORD}|هـ|ه)$")
_DIGITS = re.compile(rf"^\d+{_YEAR_WORD}?$")  # also "320هجريّة", written as one word
_LEADING_ID = re.compile(r"^\d{1,4}\s+(?=\D)")


_REMOVED = "\x00"  # marks where a column was cut out


def _drop_number_runs(words: list[str]) -> list[str]:
    """
    Removes runs of number-like words that touch a removed column, or that hold
    two or more bare numbers (the year / id columns of the spreadsheet).
    """
    out: list[str] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and (words[j] == _REMOVED or _NUMISH.match(words[j])):
            j += 1
        if j == i:
            out.append(words[i])
            i += 1
            continue
        run = words[i:j]
        is_column = _REMOVED in run or sum(1 for w in run if _DIGITS.match(w)) >= 2
        if not is_column:
            out.extend(run)
        i = j
    return out


_COLUMN_WORDS = ("ميلادية", "ميلادي", "هجرية", "هجريّة", "هحريّة")


def _drop_leading_columns(words: list[str]) -> list[str]:
    """
    A chunk can start inside the previous row's columns, even mid-word:
    "يلادي 199 كان كافور ..." or "350 هحريّة 211 علمت ...". Drops those leading
    numbers and (pieces of) year words, up to the first word of the story.
    """
    i = 0
    while i < len(words):
        w = words[i]
        if _NUMISH.match(w) or (len(w) >= 2 and any(cw.endswith(w) for cw in _COLUMN_WORDS)):
            i += 1
        else:
            break
    return words[i:] if any(_DIGITS.match(w) for w in words[:i]) else words


def clean_legacy_text(text: str) -> str:
    marker = f" {_REMOVED} "
    for pattern in (_HEADER, _COORD, _DATE, _ELLIPSIS):
        text = pattern.sub(marker, text)
    words = _drop_leading_columns(_drop_number_runs(text.split()))
    text = _LEADING_ID.sub("", " ".join(words))
    return text.strip()


def passage_text(document: str, meta: dict) -> str:
    """The text the LLM sees for one chunk: cleaned, labelled with its story when known."""
    if meta.get("source", "legacy_sheet") == "legacy_sheet" or "title" not in meta:
        text = clean_legacy_text(document)
    else:
        text = " ".join(document.split())
    title = meta.get("title")
    if title and not text.startswith(title):
        text = f"«{title}»: {text}"
    return text


# ── The collection in memory ─────────────────────────────────────────────────
@dataclass(frozen=True)
class Corpus:
    ids: list[str]
    texts: list[str]
    vectors: np.ndarray  # (n, dim) float32, unit length
    loaded_at: float

    def __len__(self) -> int:
        return len(self.ids)


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def build_corpus(rows: list[dict]) -> Corpus:
    ids, texts, vectors = [], [], []
    for r in rows:
        meta = json.loads(r["meta"]) if r.get("meta") else {}
        text = passage_text(r["document"] or "", meta if isinstance(meta, dict) else {})
        if not text:
            continue
        ids.append(r["id"])
        texts.append(text)
        vectors.append(np.asarray(json.loads(r["vec"]), dtype=np.float32))
    matrix = _unit(np.vstack(vectors)) if vectors else np.zeros((0, 0), dtype=np.float32)
    return Corpus(ids=ids, texts=texts, vectors=matrix, loaded_at=time.time())


def load_corpus() -> Corpus:
    started = time.perf_counter()
    corpus = build_corpus(_db.fetch_all(_LOAD_SQL, (config.COLLECTION,)))
    logger.info(
        f"[dairalaqool-voice] loaded {len(corpus)} passages from '{config.COLLECTION}' "
        f"in {time.perf_counter() - started:.2f}s"
    )
    return corpus


_corpus: Corpus | None = None
_stale = False
_lock = threading.Lock()
_reloading = threading.Lock()


def _reload_in_background() -> None:
    if not _reloading.acquire(blocking=False):
        return  # a reload is already running

    def work():
        global _corpus, _stale
        try:
            fresh = load_corpus()
            with _lock:
                _corpus, _stale = fresh, False  # swapped in one step
        except Exception as e:
            logger.error(f"[dairalaqool-voice] reload failed, keeping the passages already loaded: {e}")
        finally:
            _reloading.release()

    threading.Thread(target=work, daemon=True).start()


def corpus() -> Corpus:
    """The collection, loaded on first use. A stale copy is served while a fresh one loads."""
    global _corpus, _stale
    with _lock:
        current = _corpus
    if current is None:
        with _reloading:
            with _lock:
                current = _corpus
            if current is None:
                current = load_corpus()
                with _lock:
                    _corpus, _stale = current, False
        return current
    if _stale or time.time() - current.loaded_at > config.REFRESH_SECS:
        _reload_in_background()
    return current


def invalidate() -> None:
    """The collection changed (e.g. after /diaralaqool/upload): reload it on next use."""
    global _stale
    with _lock:
        _stale = True


# ── Embedding ────────────────────────────────────────────────────────────────
_embeddings = None
_embeddings_lock = threading.Lock()


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        with _embeddings_lock:
            if _embeddings is None:
                try:
                    from app.langchain import shared_models  # the book-api's one copy per process

                    _embeddings = shared_models.hf_embeddings(config.EMBEDDING_MODEL)
                except ImportError:  # running outside the book-api
                    from langchain_huggingface import HuggingFaceEmbeddings

                    _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def embed(text: str) -> np.ndarray:
    return _unit(np.asarray(_get_embeddings().embed_query(text), dtype=np.float32))


def warm_up() -> None:
    """Load the model and the collection now, so the first question does not wait for them."""
    embed("warm up")
    corpus()


# ── Search ───────────────────────────────────────────────────────────────────
def rank(c: Corpus, query_vector: np.ndarray, top_k: int) -> list[Passage]:
    if not len(c):
        return []
    scores = c.vectors @ query_vector
    k = min(top_k, len(c))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [
        Passage(chunk_id=c.ids[i], text=c.texts[i][: config.PASSAGE_MAX_CHARS], score=float(scores[i]))
        for i in top
    ]


def search(query: str, top_k: int | None = None) -> list[Passage]:
    """The `top_k` passages of the collection closest in meaning to `query`."""
    query = (query or "").strip()
    if not query:
        return []
    started = time.perf_counter()
    vector = embed(query)
    embedded = time.perf_counter()
    passages = rank(corpus(), vector, top_k or config.TOP_K)
    logger.debug(
        f"[dairalaqool-voice] search: embed {1000 * (embedded - started):.0f} ms, "
        f"rank {1000 * (time.perf_counter() - embedded):.1f} ms"
    )
    return passages


def available() -> bool:
    return len(corpus()) > 0


def close() -> None:
    _db.close()
