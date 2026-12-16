"""
Settings for Dairalaqool Voice, read once at startup (restart after changing a .env).

Each value is the first non-empty one of: the process environment,
`dairalaqool_voice/.env`, `alwaraq_voice/.env`, the book-api `.env`. Settings
that both voice products share (OpenAI key, ICE servers, the call cap, STT and
LLM models) fall back to the ALWARAQ_VOICE_* value, so a deployment that has
configured Alwaraq Voice needs nothing new here.
"""

import json
from pathlib import Path

from voice_core.env import EnvReader

_HERE = Path(__file__).resolve().parent
env = EnvReader(_HERE / ".env", _HERE.parent / "alwaraq_voice" / ".env", _HERE.parent / ".env")


def _get(name: str, default: str = "", *, shared: bool = False) -> str:
    """DAIRALAQOOL_VOICE_<name>, then (if `shared`) ALWARAQ_VOICE_<name>, then `default`."""
    names = [f"DAIRALAQOOL_VOICE_{name}"] + ([f"ALWARAQ_VOICE_{name}"] if shared else [])
    return env.get(*names, default=default)


def _int(name: str, default: int, *, shared: bool = False) -> int:
    return int(_get(name, str(default), shared=shared))


# ── Routes (served by the main book-api app) ────────────────────────────────
ROUTE_PREFIX = _get("ROUTE_PREFIX", "/dairalaqool-voice").rstrip("/")
# Compared with the number of ALL voice calls in the process (Alwaraq's too).
MAX_SESSIONS = _int("MAX_SESSIONS", 20, shared=True)
IDLE_TIMEOUT_SECS = _int("IDLE_TIMEOUT_SECS", 180, shared=True)
ICE_SERVERS: list[dict] = json.loads(
    _get("ICE_SERVERS", '[{"urls": "stun:stun.l.google.com:19302"}]', shared=True)
)

# ── Models ───────────────────────────────────────────────────────────────────
OPENAI_API_KEY = env.get("OPENAI_API_KEY")
LLM_MODEL = _get("LLM_MODEL", "gpt-4.1-mini", shared=True)
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 400, shared=True)
STT_MODEL = _get("STT_MODEL", "", shared=True)  # empty = Pipecat's default
STT_PREROLL_SECS = float(_get("STT_PREROLL_SECS", "1.0", shared=True))
TTS_MODEL = _get("TTS_MODEL", "", shared=True)  # empty = Pipecat's default
# A male voice (Alwaraq Voice uses the female `marin`). Other male OpenAI voices:
# ash, ballad, echo, onyx, verse.
TTS_VOICE = _get("TTS_VOICE", "cedar")
TTS_INSTRUCTIONS = _get(
    "TTS_INSTRUCTIONS",
    "You are the voice of Abu al-Tayyib al-Mutanabbi, the great classical Arabic poet. "
    "Speak with a deep, confident, dignified male voice and a measured, unhurried pace, "
    "with a touch of pride and wit. Pronounce Arabic in clear, eloquent Modern Standard "
    "Arabic (fusha) with full, correct vowels; give verses of poetry their rhythm.",
)
DEFAULT_LANGUAGE = _get("LANGUAGE", "ar")

# ── Knowledge: the whole `dairalaqool` collection ────────────────────────────
COLLECTION = _get("COLLECTION", "dairalaqool")
# Must match the model the collection's embeddings were built with.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TOP_K = _int("TOP_K", 5)
PASSAGE_MAX_CHARS = _int("PASSAGE_MAX_CHARS", 1500)
SEARCH_PREVIOUS_TURNS = _int("SEARCH_PREVIOUS_TURNS", 1)
MAX_HISTORY_MESSAGES = _int("MAX_HISTORY_MESSAGES", 12)
# The collection is held in memory; it is reloaded this often while in use, and
# at once after a /diaralaqool/upload.
REFRESH_SECS = _int("REFRESH_SECS", 600)

# ── Database (read-only) ─────────────────────────────────────────────────────
DB_URL = _get("DB_URL", "", shared=True)
DB_HOST = _get("DB_HOST", "ai-books-instance-1.cncnbuvqyldu.eu-central-1.rds.amazonaws.com", shared=True)
DB_NAME = _get("DB_NAME", "books", shared=True)
DB_USER = _get("DB_USER", shared=True) or env.get("POSTGRES_USER")
DB_PASSWORD = _get("DB_PASSWORD", shared=True) or env.get("POSTGRES_PASSWORD")
DB_POOL_MAX = _int("DB_POOL_MAX", 2)
# Loading the collection scans langchain_pg_embedding (no index on collection_id).
DB_STATEMENT_TIMEOUT_MS = _int("DB_STATEMENT_TIMEOUT_MS", 30000)

# ── What the listener is told ────────────────────────────────────────────────
TITLE = "يوميات دير العاقول"
NARRATOR = "أبو الطيب المتنبي"
