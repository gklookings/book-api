"""
Read-only database access for Alwaraq Voice.

Own connection pool (`voice_core.db.ReadOnlyPool`); shares no connection with the
main book-api. Every session is opened read-only, so nothing here can write to
the shared tables.
"""

from alwaraq_voice import config
from voice_core.db import ReadOnlyPool, connect_kwargs


def _connect_kwargs() -> dict:
    return connect_kwargs(
        url=config.DB_URL,
        host=config.DB_HOST,
        database=config.DB_NAME,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        statement_timeout_ms=config.DB_STATEMENT_TIMEOUT_MS,
    )


_pool = ReadOnlyPool(_connect_kwargs, lambda: config.DB_POOL_MAX)


def fetch_all(sql: str, params=None) -> list[dict]:
    return _pool.fetch_all(sql, params)


def fetch_one(sql: str, params=None) -> dict | None:
    return _pool.fetch_one(sql, params)


def close() -> None:
    _pool.close()
