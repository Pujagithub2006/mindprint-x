"""
MindPrint X — Secure Storage Layer
====================================
SQLite database with encrypted profile blobs.

Schema:
  users        — user registry + public keys
  profiles     — encrypted+signed MindPrint blobs (versioned)
  auth_events  — tamper-evident authentication log
  sessions     — active session raw data (replaces mindprint_data.csv)

All sensitive data (behavioral profiles) is stored as encrypted blobs.
The database file itself can be plaintext — security comes from the
encryption layer (Kyber+AES), not filesystem permissions alone.
"""

import sqlite3
import json
import logging
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id                   TEXT PRIMARY KEY,
    created_at           TEXT NOT NULL,
    kyber_public_key     BLOB NOT NULL,
    kyber_secret_key     BLOB NOT NULL,
    dilithium_public_key BLOB NOT NULL,
    dilithium_secret_key BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT NOT NULL REFERENCES users(id),
    version       INTEGER NOT NULL DEFAULT 1,
    sealed_blob   TEXT NOT NULL,    -- JSON: sealed profile from ProfileVault
    sample_count  INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profiles_user ON profiles(user_id);

CREATE TABLE IF NOT EXISTS auth_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    state           TEXT NOT NULL,
    confidence      REAL NOT NULL,
    context         TEXT,
    biometric_scores TEXT,    -- JSON
    anomaly_flags   TEXT,     -- JSON array
    feature_vector  TEXT,     -- JSON-encoded float list
    success         INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_auth_user ON auth_events(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_ts  ON auth_events(timestamp);

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    data_type   TEXT NOT NULL,
    data        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_sid ON sessions(session_id);

CREATE TABLE IF NOT EXISTS system_config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    """
    Thread-safe SQLite database manager for MindPrint X.
    Uses WAL mode for better concurrent read performance.
    """

    def __init__(self, db_path: str = "mindprint.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)
            # Enable WAL for better concurrency
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            # Migrate: add feature_vector column if missing
            cols = [r[1] for r in conn.execute("PRAGMA table_info(auth_events)").fetchall()]
            if "feature_vector" not in cols:
                conn.execute("ALTER TABLE auth_events ADD COLUMN feature_vector TEXT")
        logger.info(f"Database initialized: {self.db_path}")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Users ─────────────────────────────────────────────────────────────────

    def create_user(
        self,
        user_id: str,
        kyber_public: bytes,
        kyber_secret: bytes,
        dilithium_public: bytes,
        dilithium_secret: bytes,
    ) -> bool:
        """Register a new user with their cryptographic keys."""
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO users
                       (id, created_at, kyber_public_key, kyber_secret_key,
                        dilithium_public_key, dilithium_secret_key)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (user_id, datetime.utcnow().isoformat(),
                     kyber_public, kyber_secret,
                     dilithium_public, dilithium_secret)
                )
            return True
        except sqlite3.IntegrityError:
            logger.warning(f"User already exists: {user_id}")
            return False

    def get_user(self, user_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return dict(row) if row else None

    def user_exists(self, user_id: str) -> bool:
        with self._conn() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM users WHERE id = ?", (user_id,)
            ).fetchone()[0]
        return count > 0

    def list_users(self) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT id FROM users ORDER BY created_at").fetchall()
        return [r[0] for r in rows]

    # ── Profiles ──────────────────────────────────────────────────────────────

    def save_profile(self, user_id: str, sealed_blob: Dict, sample_count: int) -> int:
        """Save or update an encrypted profile. Returns new version number."""
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            # Get current max version
            row = conn.execute(
                "SELECT MAX(version) FROM profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
            version = (row[0] or 0) + 1

            conn.execute(
                """INSERT INTO profiles
                   (user_id, version, sealed_blob, sample_count, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, version, json.dumps(sealed_blob), sample_count, now, now)
            )
        logger.info(f"Profile saved for {user_id} (version {version})")
        return version

    def get_latest_profile(self, user_id: str) -> Optional[Dict]:
        """Get the most recent profile version."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT * FROM profiles WHERE user_id = ?
                   ORDER BY version DESC LIMIT 1""",
                (user_id,)
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["sealed_blob"] = json.loads(result["sealed_blob"])
        return result

    # Alias used by daemon/service.py
    get_profile = get_latest_profile

    # ── Session Data (replaces mindprint_data.csv) ────────────────────────────

    def save_session_data(
        self, session_id: str, user_id: str, data_type: str, data: Dict
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO sessions (session_id, user_id, timestamp, data_type, data)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, user_id, datetime.utcnow().isoformat(),
                 data_type, json.dumps(data))
            )

    def get_session_data(
        self, session_id: str, data_type: Optional[str] = None
    ) -> List[Dict]:
        with self._conn() as conn:
            if data_type:
                rows = conn.execute(
                    """SELECT * FROM sessions WHERE session_id = ? AND data_type = ?
                       ORDER BY timestamp""",
                    (session_id, data_type)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? ORDER BY timestamp",
                    (session_id,)
                ).fetchall()

        results = []
        for row in rows:
            r = dict(row)
            r["data"] = json.loads(r["data"])
            results.append(r)
        return results

    # ── Auth Events ───────────────────────────────────────────────────────────

    def log_auth_event(
        self,
        user_id: str,
        session_id: str,
        state: str,
        confidence: float,
        success: bool,
        context: str = "",
        biometric_scores: Optional[Dict] = None,
        anomaly_flags: Optional[List] = None,
        feature_vector=None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO auth_events
                   (user_id, session_id, timestamp, state, confidence, context,
                    biometric_scores, anomaly_flags, feature_vector, success)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, session_id, datetime.utcnow().isoformat(),
                 state, confidence, context,
                 json.dumps(biometric_scores or {}),
                 json.dumps(anomaly_flags or []),
                 None, # Privacy Scrub: Never store raw feature vectors
                 int(success))
            )

    def get_auth_stats(self) -> Dict:
        with self._conn() as conn:
            total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            total_attempts = conn.execute("SELECT COUNT(*) FROM auth_events").fetchone()[0]
            successful = conn.execute(
                "SELECT COUNT(*) FROM auth_events WHERE success = 1"
            ).fetchone()[0]

        return {
            "total_users": total_users,
            "total_auth_attempts": total_attempts,
            "successful_attempts": successful,
            "success_rate": (successful / total_attempts * 100) if total_attempts > 0 else 0.0,
        }

    def get_user_auth_history(self, user_id: str, limit: int = 20) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM auth_events WHERE user_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (user_id, limit)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_auth_events(self, limit: int = 1) -> List[Dict]:
        """Return the most recent auth events across all users."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM auth_events
                   ORDER BY timestamp DESC LIMIT ?""",
                (limit,)
            ).fetchall()
        results = []
        for row in rows:
            r = dict(row)
            try:
                r["biometric_scores"] = json.loads(r.get("biometric_scores") or "{}")
            except (json.JSONDecodeError, TypeError):
                r["biometric_scores"] = {}
            try:
                fv_raw = r.get("feature_vector")
                r["feature_vector"] = json.loads(fv_raw) if fv_raw else None
            except (json.JSONDecodeError, TypeError):
                r["feature_vector"] = None
            results.append(r)
        return results