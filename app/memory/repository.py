"""
app/memory/repository.py

Low-level database CRUD for user_memory and chat_history tables.
Uses raw psycopg2 (matching the existing project pattern).

Connections come from a small per-process pool: opening one to the RDS
instance costs about 1.1–1.3 s (TCP + TLS + auth), and a memory-backed answer
used to open five. A pooled connection idle for longer than
_IDLE_CHECK_SECONDS is pinged before use and replaced if the server dropped it.
"""

import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from psycopg2 import pool

load_dotenv()

# ── Connection pool ──────────────────────────────────────────────────────────

_DB_URL = os.getenv(
    "POSTGRES_MEMORY_URL",
    "postgresql://aibook:evaibooks_12@ai-books-instance-1.cncnbuvqyldu.eu-central-1.rds.amazonaws.com/books",
)
_POOL_MAX = int(os.getenv("MEMORY_DB_POOL_MAX", "5"))
_IDLE_CHECK_SECONDS = 60
_CONNECT_KWARGS = {
    "connect_timeout": 10,
    # TCP keepalives so idle pooled connections are not silently dropped.
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
}

_pool = None
_pool_lock = threading.Lock()
_last_used: dict = {}  # id(connection) -> time.monotonic() when returned


def _get_pool():
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = pool.ThreadedConnectionPool(1, _POOL_MAX, _DB_URL, **_CONNECT_KWARGS)
    return _pool


def _discard(p, conn) -> None:
    _last_used.pop(id(conn), None)
    p.putconn(conn, close=True)


def _checkout(p):
    """A live connection: one idle for long is pinged, and replaced if dead."""
    for _ in range(_POOL_MAX + 1):
        conn = p.getconn()
        last = _last_used.get(id(conn))
        if conn.closed:
            _discard(p, conn)
            continue
        if last is None or time.monotonic() - last < _IDLE_CHECK_SECONDS:
            return conn
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")  # opens the transaction the caller continues
            return conn
        except (psycopg2.OperationalError, psycopg2.InterfaceError):
            _discard(p, conn)
    return p.getconn()


@contextmanager
def _conn():
    """Borrow a pooled connection. Commits on success, rolls back on error."""
    p = _get_pool()
    conn = _checkout(p)
    broken = False
    try:
        yield conn
        conn.commit()
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        broken = True
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        if broken or conn.closed:
            _discard(p, conn)
        else:
            _last_used[id(conn)] = time.monotonic()
            p.putconn(conn)


# ── user_memory ──────────────────────────────────────────────────────────────


def get_memory(session_token: str, domain: str) -> Optional[dict]:
    """
    Load the user_memory row for (session_token, domain).
    Returns a dict or None if not found.
    """
    sql = """
        SELECT id, session_token, domain, summary, recent_messages,
               message_count, created_at, updated_at
        FROM user_memory
        WHERE session_token = %s AND domain = %s
    """
    with _conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (session_token, domain))
            row = cur.fetchone()
            if row is None:
                return None
            row = dict(row)
            # psycopg2 returns JSONB as str in some configs; normalise to list
            msgs = row["recent_messages"]
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            row["recent_messages"] = msgs
            return row


def upsert_memory(
    session_token: str,
    domain: str,
    recent_messages: list,
    message_count: int,
    summary: Optional[str] = None,
) -> None:
    """
    INSERT or UPDATE the user_memory row for (session_token, domain).
    """
    sql = """
        INSERT INTO user_memory
            (session_token, domain, summary, recent_messages, message_count, updated_at)
        VALUES
            (%s, %s, %s, %s::jsonb, %s, NOW())
        ON CONFLICT (session_token, domain)
        DO UPDATE SET
            summary          = EXCLUDED.summary,
            recent_messages  = EXCLUDED.recent_messages,
            message_count    = EXCLUDED.message_count,
            updated_at       = NOW()
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    session_token,
                    domain,
                    summary,
                    json.dumps(recent_messages, ensure_ascii=False),
                    message_count,
                ),
            )


def delete_memory(session_token: str, domain: str) -> int:
    """Delete user_memory row. Returns number of rows deleted."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM user_memory WHERE session_token = %s AND domain = %s",
                (session_token, domain),
            )
            deleted = cur.rowcount
        return deleted


# ── chat_history ─────────────────────────────────────────────────────────────


def append_chat_history(
    session_token: str,
    domain: str,
    role: str,
    content: str,
    metadata: Optional[dict] = None,
) -> None:
    """Append a single message to the full chat_history log."""
    sql = """
        INSERT INTO chat_history (session_token, domain, role, content, metadata)
        VALUES (%s, %s, %s, %s, %s::jsonb)
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    session_token,
                    domain,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )


def get_chat_history(
    session_token: str,
    domain: str,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Return paginated chat history rows, newest-first."""
    sql = """
        SELECT id, session_token, domain, role, content, metadata, created_at
        FROM chat_history
        WHERE session_token = %s AND domain = %s
        ORDER BY created_at DESC
        LIMIT %s OFFSET %s
    """
    with _conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (session_token, domain, limit, offset))
            rows = cur.fetchall()
            return [dict(r) for r in rows]


def delete_chat_history(session_token: str, domain: str) -> int:
    """Delete all chat_history rows for a session+domain. Returns count."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chat_history WHERE session_token = %s AND domain = %s",
                (session_token, domain),
            )
            deleted = cur.rowcount
        return deleted


# ── one exchange, one transaction ────────────────────────────────────────────


def save_exchange(
    session_token: str,
    domain: str,
    recent_messages: list,
    message_count: int,
    summary: Optional[str],
    history_rows: list,
) -> None:
    """
    upsert_memory plus append_chat_history for each (role, content, metadata)
    in `history_rows`, in one transaction and three round trips.
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_memory
                    (session_token, domain, summary, recent_messages, message_count, updated_at)
                VALUES
                    (%s, %s, %s, %s::jsonb, %s, NOW())
                ON CONFLICT (session_token, domain)
                DO UPDATE SET
                    summary          = EXCLUDED.summary,
                    recent_messages  = EXCLUDED.recent_messages,
                    message_count    = EXCLUDED.message_count,
                    updated_at       = NOW()
                """,
                (
                    session_token,
                    domain,
                    summary,
                    json.dumps(recent_messages, ensure_ascii=False),
                    message_count,
                ),
            )
            if history_rows:
                # Rows of one transaction would share NOW() and lose their
                # order under ORDER BY created_at; 1 µs apart keeps it.
                psycopg2.extras.execute_values(
                    cur,
                    "INSERT INTO chat_history"
                    " (session_token, domain, role, content, metadata, created_at) VALUES %s",
                    [
                        (session_token, domain, role, content,
                         json.dumps(metadata or {}, ensure_ascii=False), position)
                        for position, (role, content, metadata) in enumerate(history_rows)
                    ],
                    template="(%s, %s, %s, %s, %s::jsonb, NOW() + %s * INTERVAL '1 microsecond')",
                )
