"""SQLite layer – documents, chunks, query history."""
import sqlite3
import json
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ── Connection ────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    Path(config.SQLITE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.SQLITE_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ── Schema ────────────────────────────────────────────────────────────────────

def init_db() -> None:
    conn = get_connection()
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id      TEXT    UNIQUE NOT NULL,
            filename    TEXT    NOT NULL,
            filepath    TEXT    NOT NULL,
            category    TEXT    DEFAULT 'General',
            file_size   INTEGER,
            chunk_count INTEGER DEFAULT 0,
            upload_date TEXT    NOT NULL,
            status      TEXT    DEFAULT 'processing'
        );

        CREATE TABLE IF NOT EXISTS query_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            query           TEXT    NOT NULL,
            response        TEXT,
            sources         TEXT,
            category_filter TEXT,
            response_time   REAL,
            timestamp       TEXT    NOT NULL,
            feedback        INTEGER DEFAULT 0
        );
    """)
    conn.commit()
    conn.close()


# ── Documents ─────────────────────────────────────────────────────────────────

def add_document(filename: str, filepath: str, category: str,
                 file_size: int, doc_id: str) -> None:
    conn = get_connection()
    conn.execute(
        "INSERT INTO documents (doc_id, filename, filepath, category, file_size, upload_date, status) "
        "VALUES (?, ?, ?, ?, ?, ?, 'processing')",
        (doc_id, filename, filepath, category, file_size, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def update_document_status(doc_id: str, status: str, chunk_count: int = None) -> None:
    conn = get_connection()
    if chunk_count is not None:
        conn.execute(
            "UPDATE documents SET status=?, chunk_count=? WHERE doc_id=?",
            (status, chunk_count, doc_id)
        )
    else:
        conn.execute("UPDATE documents SET status=? WHERE doc_id=?", (status, doc_id))
    conn.commit()
    conn.close()


def get_all_documents() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM documents ORDER BY upload_date DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_document(doc_id: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
    conn.commit()
    conn.close()


# ── Query history ─────────────────────────────────────────────────────────────

def save_query(query: str, response: str, sources: list,
               category_filter: str, response_time: float) -> None:
    conn = get_connection()
    conn.execute(
        "INSERT INTO query_history (query, response, sources, category_filter, response_time, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (query, response, json.dumps(sources), category_filter,
         response_time, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_query_history(limit: int = 100) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM query_history ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_stats() -> dict:
    conn = get_connection()
    c = conn.cursor()

    doc_count = c.execute(
        "SELECT COUNT(*) FROM documents WHERE status='indexed'"
    ).fetchone()[0]

    chunk_count = c.execute(
        "SELECT COALESCE(SUM(chunk_count), 0) FROM documents WHERE status='indexed'"
    ).fetchone()[0]

    query_count = c.execute("SELECT COUNT(*) FROM query_history").fetchone()[0]

    avg_rt = c.execute(
        "SELECT AVG(response_time) FROM query_history"
    ).fetchone()[0] or 0.0

    conn.close()
    return {
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "query_count": query_count,
        "avg_response_time": avg_rt,
    }
