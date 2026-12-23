# backend/event_logger.py
"""Keeps a log of what the system did (streams, cycles, emergencies) in SQLite."""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Union


class EventLogger:
    def __init__(self, db_path: Union[str, Path] = "data/events.db", max_events: int = 5000):
        self.max_events = max_events
        self._lock = threading.Lock()
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, "
                "type TEXT NOT NULL, data TEXT NOT NULL)"
            )

    def log(self, event: Dict):
        """Save one event. `type` is required, `ts` defaults to now."""
        row = (event.get("ts", time.time()), event["type"], json.dumps(event))
        with self._lock, self._db:
            cursor = self._db.execute("INSERT INTO events (ts, type, data) VALUES (?, ?, ?)", row)
            self._db.execute("DELETE FROM events WHERE id <= ?", (cursor.lastrowid - self.max_events,))

    def query_recent(self, limit: int = 50) -> List[Dict]:
        """Newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, data FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"ts": ts, **json.loads(data)} for ts, data in rows]

    def close(self):
        with self._lock:
            self._db.close()
