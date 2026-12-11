"""SQLite database layer for logging transactions and querying risk analytics."""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

DB_PATH = "risk_engine.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the transactions table if it does not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                amount REAL NOT NULL,
                hour_of_day INTEGER NOT NULL,
                is_new_device INTEGER NOT NULL,
                is_international INTEGER NOT NULL,
                txns_last_hour INTEGER NOT NULL,
                account_age_days INTEGER NOT NULL,
                rule_score INTEGER NOT NULL,
                ml_score INTEGER NOT NULL,
                final_risk_score INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reason_codes TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_transaction(record: dict[str, Any]) -> int:
    """Insert a scored transaction into SQLite and return its row ID."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO transactions (
                user_id, amount, hour_of_day, is_new_device, is_international,
                txns_last_hour, account_age_days, rule_score, ml_score,
                final_risk_score, decision, reason_codes, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["user_id"],
                record["amount"],
                record["hour_of_day"],
                int(record["is_new_device"]),
                int(record["is_international"]),
                record["txns_last_hour"],
                record["account_age_days"],
                record["rule_score"],
                record["ml_score"],
                record["final_risk_score"],
                record["decision"],
                json.dumps(record["reason_codes"]),
                record["latency_ms"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_recent_transactions(limit: int = 50) -> list[dict[str, Any]]:
    """Fetch the most recent scored transactions."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM transactions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["reason_codes"] = json.loads(item["reason_codes"])
        results.append(item)
    return results


def get_summary_stats() -> dict[str, Any]:
    """Compute aggregate risk and latency metrics using SQL."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN decision = 'APPROVE' THEN 1 ELSE 0 END) AS approved_count,
                SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) AS review_count,
                SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) AS blocked_count,
                ROUND(AVG(final_risk_score), 2) AS avg_risk_score,
                ROUND(AVG(latency_ms), 2) AS avg_latency_ms
            FROM transactions
            """
        ).fetchone()

    return dict(row) if row else {}
