"""
Read-only database access for Alwaraq Voice.

Own connection pool; shares no connection with the main book-api. Every session
is opened read-only, so nothing here can write to the shared tables.
"""

import threading
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
from psycopg2 import pool

from alwaraq_voice import config

_pool: pool.ThreadedConnectionPool | None = None
_pool_lock = threading.Lock()


def _connect_kwargs() -> dict:
    options = f"-c statement_timeout={config.DB_STATEMENT_TIMEOUT_MS} -c default_transaction_read_only=on"
    if config.DB_URL:
        return {"dsn": config.DB_URL, "options": options}
    return {
        "host": config.DB_HOST,
        "database": config.DB_NAME,
        "user": config.DB_USER,
        "password": config.DB_PASSWORD,
        "connect_timeout": 15,
        "options": options,
    }


def _get_pool() -> pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = pool.ThreadedConnectionPool(1, config.DB_POOL_MAX, **_connect_kwargs())
    return _pool


@contextmanager
def _cursor():
    p = _get_pool()
    conn = p.getconn()
    # Autocommit: one network round trip per query, no BEGIN/ROLLBACK around it.
    # The session is still read-only (default_transaction_read_only=on).
    if not conn.autocommit:
        conn.autocommit = True
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            yield cur
    finally:
        p.putconn(conn)


def fetch_all(sql: str, params=None) -> list[dict]:
    with _cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


def fetch_one(sql: str, params=None) -> dict | None:
    with _cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        return dict(row) if row else None


def close() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.closeall()
            _pool = None
