import sqlite3
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "db" / "career_pilot.db"



SESSION_TTL_SECONDS = 2 * 60 * 60  # Auto-expire idle session DBs after 2 hours


def _cleanup_stale_session_dbs(sess_dir: Path, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
    """Remove expired ephemeral SQLite session files to keep container /tmp storage clean."""
    import time

    now = time.time()
    try:
        for f in sess_dir.glob("session_*.db*"):
            try:
                if (now - f.stat().st_mtime) > ttl_seconds:
                    f.unlink(missing_ok=True)
            except Exception:
                pass
    except Exception:
        pass


def get_session_db_dir() -> Path:
    import tempfile

    base = Path(tempfile.gettempdir()) / "career_pilot_sessions"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _resolve_active_db_path(db_path=None):
    if db_path is not None and Path(db_path) != Path(DEFAULT_DB_PATH):
        return Path(db_path)
    try:
        import os
        import uuid
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if os.environ.get("CAREER_PILOT_SHARED_LOCAL_DB") == "1":
            return Path(DEFAULT_DB_PATH)

        if get_script_run_ctx() is not None:
            sess_dir = get_session_db_dir()
            if "isolated_session_id" not in st.session_state:
                st.session_state["isolated_session_id"] = uuid.uuid4().hex[:16]
                _cleanup_stale_session_dbs(sess_dir)
            sess_db = sess_dir / f"session_{st.session_state['isolated_session_id']}.db"
            if not sess_db.exists():
                init_db(sess_db)
            return sess_db
    except Exception:
        pass
    return Path(db_path) if db_path else Path(DEFAULT_DB_PATH)


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = _resolve_active_db_path(db_path)
    """Create parent directory if needed and return a SQLite connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize required tables for Career-Pilot."""
    db_path = _resolve_active_db_path(db_path)
    schema_sql = """
    CREATE TABLE IF NOT EXISTS jobs (
        job_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        company TEXT NOT NULL,
        source_url TEXT UNIQUE,
        raw_description TEXT,
        fit_score REAL DEFAULT 0.0,
        status TEXT DEFAULT 'discovered',
                profile_key TEXT DEFAULT 'default',
        discovered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        file_name TEXT NOT NULL,
        doc_type TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        content TEXT NOT NULL,
        embedding_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS applications (
        app_id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id INTEGER NOT NULL,
        resume_path TEXT,
        cover_letter_path TEXT,
        critic_feedback TEXT,
        status TEXT DEFAULT 'draft',
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
    );
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
        conn.commit()


def execute_query(
    query: str, params: tuple[Any, ...] = (), db_path: Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Run a SELECT query and return rows as dictionaries."""
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def execute_write(
    query: str, params: tuple[Any, ...] = (), db_path: Path = DEFAULT_DB_PATH
) -> Optional[int]:
    """Run an INSERT/UPDATE/DELETE query and return lastrowid if applicable."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(query, params)
        conn.commit()
        return cursor.lastrowid