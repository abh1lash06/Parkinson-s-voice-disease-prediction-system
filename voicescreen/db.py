"""SQLite database helpers with strict per-user data isolation."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from flask import current_app, g
from werkzeug.security import check_password_hash, generate_password_hash


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        db_path = current_app.config["DATABASE"]
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(e: Optional[BaseException] = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(db_path: Optional[str] = None) -> None:
    if db_path is None:
        db = get_db()
        close_after = False
    else:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        db = sqlite3.connect(db_path)
        db.execute("PRAGMA foreign_keys = ON;")
        close_after = True

    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            age INTEGER,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS screening_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            result_code TEXT UNIQUE,
            user_id INTEGER NOT NULL,
            test_type TEXT NOT NULL CHECK(test_type IN ('vowel', 'reading')),
            prompt_text TEXT NOT NULL DEFAULT '',
            input_source TEXT NOT NULL DEFAULT 'upload',
            raw_duration_sec REAL NOT NULL,
            trimmed_duration_sec REAL NOT NULL,
            likelihood_pct REAL NOT NULL,
            confidence_pct REAL NOT NULL,
            risk_band TEXT NOT NULL CHECK(risk_band IN ('Low', 'Moderate', 'High')),
            features_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_results_user_created
            ON screening_results (user_id, created_at DESC);
        """
    )
    db.commit()
    if close_after:
        db.close()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def create_user(
    email: str,
    full_name: str,
    password: str,
    age: Optional[int] = None,
    notes: str = "",
) -> int:
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO users (email, full_name, password_hash, age, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            email.strip().lower(),
            full_name.strip(),
            generate_password_hash(password),
            age,
            notes.strip(),
            _utc_now_iso(),
        ),
    )
    db.commit()
    return int(cur.lastrowid)


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    db = get_db()
    row = db.execute(
        "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
    ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    db = get_db()
    row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def verify_user_credentials(email: str, password: str) -> Optional[Dict[str, Any]]:
    user = get_user_by_email(email)
    if user and check_password_hash(user["password_hash"], password):
        return user
    return None


def update_user_profile(
    user_id: int,
    full_name: str,
    age: Optional[int],
    notes: str,
    new_password: Optional[str] = None,
) -> None:
    db = get_db()
    if new_password:
        db.execute(
            """
            UPDATE users
            SET full_name = ?, age = ?, notes = ?, password_hash = ?
            WHERE id = ?
            """,
            (
                full_name.strip(),
                age,
                notes.strip(),
                generate_password_hash(new_password),
                user_id,
            ),
        )
    else:
        db.execute(
            """
            UPDATE users
            SET full_name = ?, age = ?, notes = ?
            WHERE id = ?
            """,
            (full_name.strip(), age, notes.strip(), user_id),
        )
    db.commit()


def create_screening_result(
    user_id: int,
    test_type: str,
    prompt_text: str,
    input_source: str,
    raw_duration_sec: float,
    trimmed_duration_sec: float,
    likelihood_pct: float,
    confidence_pct: float,
    risk_band: str,
    features: Dict[str, float],
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    db = get_db()
    ts = created_at or _utc_now_iso()
    cur = db.execute(
        """
        INSERT INTO screening_results (
            user_id, test_type, prompt_text, input_source,
            raw_duration_sec, trimmed_duration_sec,
            likelihood_pct, confidence_pct, risk_band,
            features_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            test_type,
            prompt_text,
            input_source,
            round(raw_duration_sec, 2),
            round(trimmed_duration_sec, 2),
            round(likelihood_pct, 1),
            round(confidence_pct, 1),
            risk_band,
            json.dumps(features),
            ts,
        ),
    )
    row_id = int(cur.lastrowid)
    result_code = f"VS-{row_id:06d}"
    db.execute(
        "UPDATE screening_results SET result_code = ? WHERE id = ?",
        (result_code, row_id),
    )
    db.commit()
    return get_screening_result_for_user(row_id, user_id)  # type: ignore[return-value]


def _hydrate_result(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["features"] = json.loads(d.pop("features_json"))
    return d


def get_screening_result_for_user(
    result_id: int, user_id: int
) -> Optional[Dict[str, Any]]:
    """Strict per-user isolation: returns None if result belongs to another user."""
    db = get_db()
    row = db.execute(
        "SELECT * FROM screening_results WHERE id = ? AND user_id = ?",
        (result_id, user_id),
    ).fetchone()
    return _hydrate_result(row) if row else None


def list_results_for_user(
    user_id: int, limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    db = get_db()
    if limit is not None:
        rows = db.execute(
            """
            SELECT * FROM screening_results
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT * FROM screening_results
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return [_hydrate_result(r) for r in rows]


def delete_result_for_user(result_id: int, user_id: int) -> bool:
    """Delete a result only if it belongs to user_id."""
    db = get_db()
    cur = db.execute(
        "DELETE FROM screening_results WHERE id = ? AND user_id = ?",
        (result_id, user_id),
    )
    db.commit()
    return cur.rowcount > 0


def delete_all_results_for_user(user_id: int) -> int:
    """Delete all screening results belonging to user_id."""
    db = get_db()
    cur = db.execute(
        "DELETE FROM screening_results WHERE user_id = ?",
        (user_id,),
    )
    db.commit()
    return cur.rowcount
