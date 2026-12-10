"""SQLite-хранилище аккаунтов, сеансов, приглашений и снимков заданий."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock


class Store:
    def __init__(self, path):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # FastAPI выполняет синхронные проверки доступа в рабочих потоках.
        self.lock = RLock()
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, login TEXT UNIQUE,
                password TEXT, role TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('admin', 'user'))
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                role TEXT NOT NULL, expires REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS invites (
                id TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL, created REAL NOT NULL,
                expires REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0,
                used_by TEXT REFERENCES users(id) ON DELETE SET NULL, used_at REAL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
                snapshot TEXT NOT NULL
            );
        """)
        self.connection.commit()

    @contextmanager
    def transaction(self):
        # BEGIN IMMEDIATE делает выдачу первого admin и использование инвайта атомарными.
        with self.lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                yield self.connection
                self.connection.commit()
            except Exception:
                self.connection.rollback()
                raise

    def rows(self, query, parameters=()):
        with self.lock:
            return [dict(row) for row in self.connection.execute(query, parameters)]

    def execute(self, query, parameters=()):
        with self.lock, self.connection:
            return self.connection.execute(query, parameters)

    def save_job(self, job):
        snapshot = job.snapshot()
        snapshot["parameters"] = job.request.model_dump()
        self.execute(
            "INSERT INTO jobs(id, user_id, snapshot) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET user_id=excluded.user_id, snapshot=excluded.snapshot",
            (job.job_id, job.request.user_id, json.dumps(snapshot)),
        )

    def history(self, user_id=None, limit=100):
        condition = "WHERE user_id = ?" if user_id is not None else ""
        parameters = (user_id, limit) if user_id is not None else (limit,)
        return [json.loads(row["snapshot"]) for row in self.rows(
            f"SELECT snapshot FROM jobs {condition} ORDER BY rowid DESC LIMIT ?", parameters,
        )]

    def close(self):
        with self.lock:
            self.connection.close()
