"""Persistent memory system using SQLite."""

import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class Fact:
    """A stored fact."""

    id: int
    subject: str
    fact: str
    created_at: float
    relevance: float = 0.0


class MemoryStore:
    """SQLite-based persistent memory for facts about people and topics."""

    def __init__(self, config: Config) -> None:
        self._db_path = config.db_path
        self._db: Optional[sqlite3.Connection] = None

    def start(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                fact TEXT NOT NULL,
                created_at REAL NOT NULL
            )"""
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject)"
        )
        self._db.commit()
        logger.info("Memory store initialized.")

    def stop(self) -> None:
        if self._db:
            self._db.close()
            self._db = None

    def store_fact(self, subject: str, fact: str) -> int:
        if not self._db:
            raise RuntimeError("Memory store not started.")
        cursor = self._db.execute(
            "INSERT INTO facts (subject, fact, created_at) VALUES (?, ?, ?)",
            (subject.lower().strip(), fact.strip(), time.time()),
        )
        self._db.commit()
        fact_id = cursor.lastrowid or 0
        logger.debug(f"Stored fact #{fact_id}: [{subject}] {fact}")
        return fact_id

    def get_facts_about(self, subject: str, limit: int = 20) -> list[Fact]:
        if not self._db:
            return []
        cursor = self._db.execute(
            "SELECT id, subject, fact, created_at FROM facts "
            "WHERE subject = ? ORDER BY created_at DESC LIMIT ?",
            (subject.lower().strip(), limit),
        )
        return [Fact(id=r[0], subject=r[1], fact=r[2], created_at=r[3]) for r in cursor]

    def search_facts(self, query: str, limit: int = 10) -> list[Fact]:
        if not self._db:
            return []
        words = query.lower().strip().split()
        if not words:
            return []
        conditions = []
        params: list[str | int] = []
        for word in words:
            conditions.append("(subject LIKE ? OR fact LIKE ?)")
            params.extend([f"%{word}%", f"%{word}%"])
        sql = (
            f"SELECT id, subject, fact, created_at FROM facts "
            f"WHERE {' OR '.join(conditions)} ORDER BY created_at DESC LIMIT ?"
        )
        params.append(limit)
        cursor = self._db.execute(sql, params)
        results = []
        for r in cursor:
            text = f"{r[1]} {r[2]}".lower()
            score = sum(1 for w in words if w in text) / len(words)
            results.append(
                Fact(id=r[0], subject=r[1], fact=r[2], created_at=r[3], relevance=score)
            )
        results.sort(key=lambda f: f.relevance, reverse=True)
        return results

    def get_recent_facts(self, limit: int = 10) -> list[Fact]:
        if not self._db:
            return []
        cursor = self._db.execute(
            "SELECT id, subject, fact, created_at FROM facts "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [Fact(id=r[0], subject=r[1], fact=r[2], created_at=r[3]) for r in cursor]

    def delete_fact(self, fact_id: int) -> bool:
        if not self._db:
            return False
        self._db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self._db.commit()
        return True

    def count_facts(self) -> int:
        if not self._db:
            return 0
        cursor = self._db.execute("SELECT COUNT(*) FROM facts")
        row = cursor.fetchone()
        return row[0] if row else 0
