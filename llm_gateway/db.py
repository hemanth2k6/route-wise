"""SQLite database schema and connection helpers using the standard library."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB_PATH = Path("llm_gateway.db")

CREATE_REQUEST_LOGS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms INTEGER,
    cost REAL,
    status TEXT,
    route_reason TEXT
);
""".strip()


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-like row access."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Initialize the SQLite database schema."""
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(CREATE_REQUEST_LOGS_TABLE_SQL)


def log_request(
    *,
    timestamp: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    cost: float,
    status: str,
    route_reason: str = "default",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Insert one request log row into request_logs."""
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    timestamp,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    cost,
                    status,
                    route_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    cost,
                    status,
                    route_reason,
                ),
            )
