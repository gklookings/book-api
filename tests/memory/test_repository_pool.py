import time
import unittest
from unittest import mock

import psycopg2

from app.memory import repository


class FakeConn:
    def __init__(self, alive=True):
        self.closed = 0
        self.alive = alive
        self.pinged = False

    def cursor(self):
        conn = self

        class Cur:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql):
                conn.pinged = True
                if not conn.alive:
                    raise psycopg2.OperationalError("server closed the connection unexpectedly")

        return Cur()


class CheckoutTest(unittest.TestCase):
    def setUp(self):
        repository._last_used.clear()

    def test_recent_connection_is_not_pinged(self):
        conn = FakeConn()
        repository._last_used[id(conn)] = time.monotonic()
        pool = mock.Mock(getconn=mock.Mock(return_value=conn))
        self.assertIs(repository._checkout(pool), conn)
        self.assertFalse(conn.pinged)

    def test_idle_dead_connection_is_replaced(self):
        dead, fresh = FakeConn(alive=False), FakeConn()
        repository._last_used[id(dead)] = time.monotonic() - repository._IDLE_CHECK_SECONDS - 1
        pool = mock.Mock(getconn=mock.Mock(side_effect=[dead, fresh]))
        self.assertIs(repository._checkout(pool), fresh)
        pool.putconn.assert_called_once_with(dead, close=True)

    def test_idle_live_connection_is_reused(self):
        conn = FakeConn()
        repository._last_used[id(conn)] = time.monotonic() - repository._IDLE_CHECK_SECONDS - 1
        pool = mock.Mock(getconn=mock.Mock(return_value=conn))
        self.assertIs(repository._checkout(pool), conn)
        self.assertTrue(conn.pinged)
        pool.putconn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
