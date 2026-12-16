"""
A read-only Postgres connection pool.

Each product opens its own pool and shares no connection with the main
book-api. Every session is opened read-only, so nothing here can write to the
shared tables.
"""

import threading
from collections.abc import Callable
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
from psycopg2 import pool


def connect_kwargs(
    *, url: str, host: str, database: str, user: str, password: str, statement_timeout_ms: int
) -> dict:
    options = f"-c statement_timeout={statement_timeout_ms} -c default_transaction_read_only=on"
    if url:
        return {"dsn": url, "options": options}
    return {
        "host": host,
        "database": database,
        "user": user,
        "password": password,
        "connect_timeout": 15,
        "options": options,
    }


class ReadOnlyPool:
    """Opened on first use. `kwargs_fn` is called then, so settings changed in tests are seen."""

    def __init__(self, kwargs_fn: Callable[[], dict], max_connections: Callable[[], int]):
        self._kwargs_fn = kwargs_fn
        self._max_connections = max_connections
        self._pool: pool.ThreadedConnectionPool | None = None
        self._lock = threading.Lock()

    def _get_pool(self) -> pool.ThreadedConnectionPool:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = pool.ThreadedConnectionPool(1, self._max_connections(), **self._kwargs_fn())
        return self._pool

    @contextmanager
    def cursor(self):
        p = self._get_pool()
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

    def fetch_all(self, sql: str, params=None) -> list[dict]:
        with self.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def fetch_one(self, sql: str, params=None) -> dict | None:
        with self.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row else None

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.closeall()
                self._pool = None
