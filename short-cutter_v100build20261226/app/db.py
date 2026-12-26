"""SQLite-хранилище (одна машина, один канал — SQLite более чем достаточно)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    duration REAL,
    width INTEGER,
    height INTEGER,
    fps REAL,
    language TEXT,
    backend TEXT,
    clip_mode TEXT NOT NULL DEFAULT 'auto',
    clip_limit INTEGER,
    status TEXT NOT NULL DEFAULT 'queued',
    progress TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    analyzed_at TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    start REAL NOT NULL,
    "end" REAL NOT NULL,
    duration REAL NOT NULL,
    text TEXT,
    title TEXT,
    hashtags TEXT,
    description TEXT,
    score REAL,
    heuristic_score REAL,
    ml_score REAL,
    llm_score REAL,
    factors TEXT,
    reasons TEXT,
    features TEXT,
    words_json TEXT,
    subtitles_json TEXT,
    preview_path TEXT,
    preview_pending INTEGER NOT NULL DEFAULT 0,
    render_path TEXT,
    export_path TEXT,
    render_mode TEXT,
    status TEXT NOT NULL DEFAULT 'candidate',
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publications (
    candidate_id INTEGER PRIMARY KEY REFERENCES candidates(id) ON DELETE CASCADE,
    published_at TEXT,
    url TEXT,
    views INTEGER,
    avg_view_pct REAL,
    likes INTEGER,
    comments INTEGER,
    shares INTEGER,
    subs_gained INTEGER,
    stats_updated_at TEXT
);

CREATE TABLE IF NOT EXISTS project_archives (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER,
    include_source INTEGER NOT NULL DEFAULT 0,
    candidates_count INTEGER NOT NULL DEFAULT 0,
    clips_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    ref_id INTEGER,
    status TEXT NOT NULL DEFAULT 'queued',
    progress TEXT,
    error TEXT,
    result TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS ranker_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    n_samples INTEGER,
    cv_spearman REAL,
    meta TEXT,
    active INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_candidates_source ON candidates(source_id);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_archives_source ON project_archives(source_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    config.ensure_dirs()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Мягкие миграции существующей базы: новые колонки sources и candidates."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(sources)")}
    if "clip_mode" not in cols:
        conn.execute("ALTER TABLE sources ADD COLUMN clip_mode TEXT NOT NULL DEFAULT 'auto'")
    if "clip_limit" not in cols:
        conn.execute("ALTER TABLE sources ADD COLUMN clip_limit INTEGER")
    cand_cols = {row[1] for row in conn.execute("PRAGMA table_info(candidates)")}
    if cand_cols and "subtitles_json" not in cand_cols:
        conn.execute("ALTER TABLE candidates ADD COLUMN subtitles_json TEXT")


def init_db() -> None:
    with db() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        # после рестарта сервера незавершённые задачи помечаем ошибкой
        conn.execute(
            "UPDATE jobs SET status='error', error='сервер был перезапущен', finished_at=? "
            "WHERE status IN ('queued','running')",
            (now(),),
        )
        conn.execute("UPDATE candidates SET preview_pending=0 WHERE preview_pending=1")
        # источник, анализ которого прервался из-за закрытия приложения/перезапуска, не должен висеть в queued/processing
        conn.execute(
            "UPDATE sources SET status='error', error='анализ был прерван (приложение перезапущено)', progress=NULL "
            "WHERE status IN ('queued','processing')"
        )


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def loads(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def get_setting(key: str, default: str | None = None) -> str | None:
    with db() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str | None) -> None:
    with db() as conn:
        if value is None:
            conn.execute("DELETE FROM settings WHERE key=?", (key,))
        else:
            conn.execute(
                "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
