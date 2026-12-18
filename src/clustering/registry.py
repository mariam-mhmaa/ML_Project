"""Central append-only experiment history backed by SQLite transactions."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


TERMINAL = {"completed", "failed", "interrupted"}
TRANSITIONS = {"running": TERMINAL, "completed": {"invalidated"},
               "failed": {"invalidated"}, "interrupted": {"invalidated"}, "invalidated": set()}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ExperimentRegistry:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    configuration_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    recorded_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS run_events ON events (run_id, event_id);
            """)

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _event(conn, run_id, status, detail):
        conn.execute("INSERT INTO events(run_id, recorded_at, status, detail_json) VALUES (?, ?, ?, ?)",
                     (run_id, _now(), status, _json(detail)))

    def start(self, configuration):
        run_id = uuid4().hex
        with closing(self._connect()) as conn, conn:
            redo = configuration.get("rerun_of")
            if redo and conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (redo,)).fetchone() is None:
                raise ValueError("Replacement references an unknown run")
            conn.execute("INSERT INTO runs VALUES (?, ?, ?)", (run_id, _now(), _json(configuration)))
            self._event(conn, run_id, "running", {})
        return run_id

    def transition(self, run_id, status, detail):
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            latest = conn.execute("SELECT status FROM events WHERE run_id = ? ORDER BY event_id DESC LIMIT 1",
                                  (run_id,)).fetchone()
            if latest is None or status not in TRANSITIONS[latest[0]]:
                raise ValueError(f"Invalid run state transition to {status}")
            if status == "invalidated" and not detail.get("reason"):
                raise ValueError("Invalidation requires an explanation")
            replacement = detail.get("replacement_run_id")
            if replacement and (replacement == run_id or conn.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (replacement,)).fetchone() is None):
                raise ValueError("Invalid replacement run link")
            self._event(conn, run_id, status, detail)

    def history(self, run_id):
        with closing(self._connect()) as conn:
            head = conn.execute("SELECT created_at, configuration_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if head is None:
                raise KeyError(run_id)
            events = conn.execute(
                "SELECT recorded_at, status, detail_json FROM events WHERE run_id = ? ORDER BY event_id",
                (run_id,)).fetchall()
        return {"run_id": run_id, "created_at": head[0], "configuration": json.loads(head[1]),
                "events": [{"recorded_at": at, "status": status, "detail": json.loads(detail)} for at, status, detail in events]}

    def run_ids(self):
        with closing(self._connect()) as conn:
            return [record[0] for record in conn.execute("SELECT run_id FROM runs ORDER BY rowid")]
