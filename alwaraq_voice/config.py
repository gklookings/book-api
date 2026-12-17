"""
Settings for Alwaraq Voice, read once from the environment.

Each value is the first NON-EMPTY one of: the process environment,
`alwaraq_voice/.env`, the book-api `.env` (shared database credentials and the
OpenAI key). An empty line such as `OPENAI_API_KEY=` therefore never hides a
value set further down. Read once at startup: restart after changing a .env.
"""

import json
import os
from pathlib import Path

from dotenv import dotenv_values

_HERE = Path(__file__).resolve().parent
_ENV_FILES = [dotenv_values(_HERE / ".env"), dotenv_values(_HERE.parent / ".env")]


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    for values in _ENV_FILES:
        if values.get(name):
            return values[name]
    return default


def _int(name: str, default: int) -> int:
    return int(_get(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_get(name, str(default)))


# ── Routes (served by the main book-api app) ────────────────────────────────
ROUTE_PREFIX = _get("ALWARAQ_VOICE_ROUTE_PREFIX", "/alwaraq-voice").rstrip("/")
MAX_SESSIONS = _int("ALWARAQ_VOICE_MAX_SESSIONS", 20)
# A call with no speech in either direction for this long is ended.
IDLE_TIMEOUT_SECS = _int("ALWARAQ_VOICE_IDLE_TIMEOUT_SECS", 180)

# STUN finds the public address; a TURN server is needed when the server or the
# listener is behind a NAT that blocks direct UDP. JSON list of RTCIceServer
# dicts, e.g. [{"urls": "turn:turn.example.org:3478", "username": "u", "credential": "p"}]
ICE_SERVERS: list[dict] = json.loads(
    _get("ALWARAQ_VOICE_ICE_SERVERS", '[{"urls": "stun:stun.l.google.com:19302"}]')
)

# ── Models ───────────────────────────────────────────────────────────────────
OPENAI_API_KEY = _get("OPENAI_API_KEY", "")
# gpt-5.1 (reasoning effort "none"): on a replayed 12-turn 2226 conversation it made no
# mistakes, at a lower token price than gpt-4.1 (which accepted a listener's wrong name)
# and ~0.1 s later to start speaking. gpt-4.1-mini invented names and stories.
LLM_MODEL = _get("ALWARAQ_VOICE_LLM_MODEL", "gpt-5.1")
# For gpt-5* / o* models only: none | minimal | low | medium | high (more = slower to speak).
LLM_REASONING_EFFORT = _get("ALWARAQ_VOICE_LLM_REASONING_EFFORT", "none")
LLM_MAX_TOKENS = _int("ALWARAQ_VOICE_LLM_MAX_TOKENS", 400)
# Empty = Pipecat's default streaming models for OpenAI STT / TTS.
STT_MODEL = _get("ALWARAQ_VOICE_STT_MODEL", "")
TTS_MODEL = _get("ALWARAQ_VOICE_TTS_MODEL", "")
TTS_VOICE = _get("ALWARAQ_VOICE_TTS_VOICE", "marin")
TTS_INSTRUCTIONS = _get(
    "ALWARAQ_VOICE_TTS_INSTRUCTIONS",
    "Speak like a calm, warm storyteller. Pronounce Arabic in clear Modern Standard Arabic.",
)
# Audio kept from just before the listener starts speaking and sent with the
# speech, so the first word is not clipped. Only speech reaches STT (see stt.py).
STT_PREROLL_SECS = float(_get("ALWARAQ_VOICE_STT_PREROLL_SECS", "1.0"))
# Language the listener speaks: "ar", "en", or "auto" (let the model detect it).
# The client may override it per call.
DEFAULT_LANGUAGE = _get("ALWARAQ_VOICE_LANGUAGE", "ar")

# ── Retrieval ────────────────────────────────────────────────────────────────
# Must match the model the `books` table embeddings were built with.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
TOP_K = _int("ALWARAQ_VOICE_TOP_K", 4)
PASSAGE_MAX_CHARS = _int("ALWARAQ_VOICE_PASSAGE_MAX_CHARS", 1500)
# Hybrid search (book_search.py): candidates taken from each ranked list before
# they are merged by reciprocal rank (RRF_K), and each list's weight.
# Windows (alwaraq_chunk_windows) cover the whole chunk; the chunk vectors in
# `books` cover only its first 128 tokens, so with windows they add little and
# are off by default. A book with no windows is searched with its chunk vectors.
SEARCH_CANDIDATES = _int("ALWARAQ_VOICE_SEARCH_CANDIDATES", 20)
RRF_K = _int("ALWARAQ_VOICE_RRF_K", 60)
WINDOW_WEIGHT = _float("ALWARAQ_VOICE_WINDOW_WEIGHT", 1.0)
CHUNK_VECTOR_WEIGHT = _float("ALWARAQ_VOICE_CHUNK_VECTOR_WEIGHT", 0.0)
KEYWORD_WEIGHT = _float("ALWARAQ_VOICE_KEYWORD_WEIGHT", 1.0)
KEYWORD_MAX_TERMS = _int("ALWARAQ_VOICE_KEYWORD_MAX_TERMS", 8)
# Pairs of adjacent words searched as phrases (names: «دير عمان», «وادي موسى»).
KEYWORD_PHRASES = _int("ALWARAQ_VOICE_KEYWORD_PHRASES", 3)
# Keyword matching scans every chunk of the book, so it is skipped for books with
# more chunks than this (about the largest 1%: 0.6-2.3 s extra per question on
# the 15-30k-chunk dictionaries). Book 94 (3,893 chunks) took ~175 ms.
KEYWORD_MAX_CHUNKS = _int("ALWARAQ_VOICE_KEYWORD_MAX_CHUNKS", 5000)
# OpenAI pieces (alwaraq_chunk_pieces, filled by the v2 upload: a "prepared" book).
# For a book that has them, each question is also embedded with OpenAI (same
# model and size as chunk_pieces.py: change both together) and that list joins
# the merge. If OpenAI does not answer within PIECES_EMBED_TIMEOUT_S, the search
# goes on without it. 0 weight = never used.
PIECES_WEIGHT = _float("ALWARAQ_VOICE_PIECES_WEIGHT", 1.0)
PIECES_MODEL = _get("ALWARAQ_PIECES_MODEL", "text-embedding-3-large")
PIECES_DIMS = _int("ALWARAQ_PIECES_DIMS", 1024)
PIECES_EMBED_TIMEOUT_S = _float("ALWARAQ_VOICE_PIECES_EMBED_TIMEOUT_S", 2.5)
# How long "does this book have pieces?" is remembered (a book prepared while
# the server runs is picked up after at most this long).
PIECES_CACHE_S = _int("ALWARAQ_VOICE_PIECES_CACHE_S", 300)
# Query rewrite (query_rewrite.py): before each search, a small LLM call turns the
# conversation into one standalone query in the book's language ("Yes." -> "names of
# the tribes that blocked the camels at Jaghbub"; misheard names fixed). Slower or
# failing than REWRITE_TIMEOUT_S: the plain text below is searched instead.
QUERY_REWRITE = _get("ALWARAQ_VOICE_QUERY_REWRITE", "on").strip().lower() not in ("0", "off", "false", "no")
REWRITE_MODEL = _get("ALWARAQ_VOICE_REWRITE_MODEL", "gpt-4.1-mini")
REWRITE_TIMEOUT_S = _float("ALWARAQ_VOICE_REWRITE_TIMEOUT_S", 2.0)
REWRITE_HISTORY_MESSAGES = _int("ALWARAQ_VOICE_REWRITE_HISTORY_MESSAGES", 6)
REWRITE_ASSISTANT_CHARS = _int("ALWARAQ_VOICE_REWRITE_ASSISTANT_CHARS", 400)
# Results taken from each wording before they are merged (book_search.search_many).
MULTI_SEARCH_PER_QUERY = _int("ALWARAQ_VOICE_MULTI_SEARCH_PER_QUERY", 8)
# Earlier user turns folded into the search text, so a follow-up such as
# "and what happened to him after that?" still finds the right passages.
SEARCH_PREVIOUS_TURNS = _int("ALWARAQ_VOICE_SEARCH_PREVIOUS_TURNS", 1)
# Conversation messages sent to the LLM (the rest of the call stays stored).
MAX_HISTORY_MESSAGES = _int("ALWARAQ_VOICE_MAX_HISTORY_MESSAGES", 12)

# ── Database (read-only) ─────────────────────────────────────────────────────
DB_URL = _get("ALWARAQ_VOICE_DB_URL", "")
DB_HOST = _get(
    "ALWARAQ_VOICE_DB_HOST", "ai-books-instance-1.cncnbuvqyldu.eu-central-1.rds.amazonaws.com"
)
DB_NAME = _get("ALWARAQ_VOICE_DB_NAME", "books")
DB_USER = _get("ALWARAQ_VOICE_DB_USER") or _get("POSTGRES_USER", "")
DB_PASSWORD = _get("ALWARAQ_VOICE_DB_PASSWORD") or _get("POSTGRES_PASSWORD", "")
DB_POOL_MAX = _int("ALWARAQ_VOICE_DB_POOL_MAX", 8)
DB_STATEMENT_TIMEOUT_MS = _int("ALWARAQ_VOICE_DB_STATEMENT_TIMEOUT_MS", 5000)
