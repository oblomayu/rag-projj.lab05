"""Слой 1: неизменяемое хранилище оригиналов + таблица метаданных (SQLite).

Оригиналы можно только ДОБАВИТЬ или УДАЛИТЬ. Функции «изменить содержимое файла» нет,
а сами файлы сохраняются с правами «только чтение».
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,           -- первые 12 символов SHA-256 содержимого
    filename      TEXT NOT NULL,              -- исходное имя файла
    rel_path      TEXT NOT NULL,              -- путь внутри data/ (например 2_security/02_policy.txt)
    stored_name   TEXT NOT NULL,              -- имя в static/raw/
    file_type     TEXT,
    uploaded_at   TEXT,
    author        TEXT,
    doc_date      TEXT,                       -- YYYY-MM-DD
    access_level  TEXT DEFAULT 'public',
    section       TEXT,                       -- тематический раздел / кластер
    version_group TEXT,                       -- общий ключ у редакций одного документа
    status        TEXT DEFAULT 'active',      -- active | outdated
    n_chunks      INTEGER DEFAULT 0,
    indexed       INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS query_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT,
    user      TEXT,
    role      TEXT,
    question  TEXT,
    answer    TEXT,
    status    TEXT,
    sources   TEXT,                           -- JSON: что найдено и что процитировано
    rules     TEXT
);
"""

EDITABLE_FIELDS = {"author", "doc_date", "access_level", "section", "version_group", "status"}


@contextmanager
def connect():
    """Открывает БД, коммитит при успехе и всегда закрывает соединение."""
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE)


def add_document(src: Path, *, rel_path: str | None = None, author: str = "", doc_date: str = "",
                 access_level: str = "public", section: str = "", version_group: str = "",
                 status: str = "active") -> tuple[str, bool]:
    """Копирует оригинал в хранилище и пишет метаданные. Возвращает (doc_id, создан_ли_новый)."""
    src = Path(src)
    doc_id = _file_hash(src)[:12]
    with connect() as conn:
        if conn.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)).fetchone():
            return doc_id, False                       # такой файл уже загружен
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        stored_name = f"{doc_id}_{_safe_name(src.name)}"
        dst = config.RAW_DIR / stored_name
        shutil.copy2(src, dst)
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)   # read-only: оригинал неизменяем
        conn.execute(
            "INSERT INTO documents (doc_id, filename, rel_path, stored_name, file_type, uploaded_at, author,"
            " doc_date, access_level, section, version_group, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (doc_id, src.name, rel_path or src.name, stored_name, src.suffix.lower().lstrip("."),
             datetime.now().isoformat(timespec="seconds"), author, doc_date, access_level or "public",
             section, version_group, status or "active"),
        )
    recompute_versions()
    return doc_id, True


def delete_document(doc_id: str) -> bool:
    with connect() as conn:
        row = conn.execute("SELECT stored_name FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if not row:
            return False
        path = config.RAW_DIR / row["stored_name"]
        if path.exists():
            os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)   # на Windows read-only файл иначе не удалить
            path.unlink()
        conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
    recompute_versions()
    return True


def update_metadata(doc_id: str, **fields) -> None:
    """Меняет только метаданные (не файл). Содержимое оригинала остаётся неизменным."""
    bad = set(fields) - EDITABLE_FIELDS
    if bad:
        raise ValueError(f"Нельзя менять поля: {sorted(bad)}")
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as conn:
        conn.execute(f"UPDATE documents SET {sets} WHERE doc_id=?", (*fields.values(), doc_id))
    recompute_versions()


def recompute_versions() -> None:
    """В каждой version_group актуальной остаётся редакция с самой поздней doc_date, остальные — outdated."""
    with connect() as conn:
        groups = conn.execute(
            "SELECT DISTINCT version_group FROM documents WHERE version_group IS NOT NULL AND version_group != ''"
        ).fetchall()
        for g in groups:
            rows = conn.execute(
                "SELECT doc_id, doc_date FROM documents WHERE version_group=?", (g["version_group"],)
            ).fetchall()
            newest = max((r["doc_date"] or "" for r in rows))
            for r in rows:
                status = "active" if (r["doc_date"] or "") == newest else "outdated"
                conn.execute("UPDATE documents SET status=? WHERE doc_id=?", (status, r["doc_id"]))


def mark_indexed(doc_id: str, n_chunks: int) -> None:
    with connect() as conn:
        conn.execute("UPDATE documents SET indexed=1, n_chunks=? WHERE doc_id=?", (n_chunks, doc_id))


def reset_indexed() -> None:
    with connect() as conn:
        conn.execute("UPDATE documents SET indexed=0, n_chunks=0")


def get_document(doc_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY section, rel_path").fetchall()
    return [dict(r) for r in rows]


def allowed_doc_ids(allow_access: set[str], exclude_status: set[str]) -> list[str]:
    """Pre-filter по метаданным: какие документы вообще можно искать."""
    ids = []
    for d in list_documents():
        if "*" not in allow_access and d["access_level"] not in allow_access:
            continue
        if d["status"] in exclude_status:
            continue
        ids.append(d["doc_id"])
    return ids


def log_query(user: str, role: str, question: str, answer: str, status: str, sources: list, rules: list) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO query_log (ts, user, role, question, answer, status, sources, rules) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), user, role, question, answer, status,
             json.dumps(sources, ensure_ascii=False), json.dumps(rules, ensure_ascii=False)),
        )


def recent_queries(limit: int = 100) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
