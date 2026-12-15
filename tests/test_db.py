import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from llm_gateway.db import get_connection, init_db


class TestDatabaseSchema(unittest.TestCase):
    def test_init_db_creates_request_logs_table_with_expected_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            init_db(db_path)

            with closing(get_connection(db_path)) as conn:
                columns = conn.execute("PRAGMA table_info(request_logs)").fetchall()

        expected = [
            ("id", "INTEGER", 1),
            ("timestamp", "TEXT", 0),
            ("model", "TEXT", 0),
            ("prompt_tokens", "INTEGER", 0),
            ("completion_tokens", "INTEGER", 0),
            ("latency_ms", "INTEGER", 0),
            ("cost", "REAL", 0),
            ("status", "TEXT", 0),
            ("route_reason", "TEXT", 0),
        ]
        actual = [(row["name"], row["type"], row["pk"]) for row in columns]
        self.assertEqual(actual, expected)

    def test_init_db_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            init_db(db_path)
            init_db(db_path)

            with closing(sqlite3.connect(db_path)) as conn:
                tables = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='request_logs'"
                ).fetchall()
        self.assertEqual(len(tables), 1)


if __name__ == "__main__":
    unittest.main()
