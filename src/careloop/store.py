"""SQLite persistence. Small, synchronous and guarded by a lock: every query is sub-millisecond."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from careloop.models import Escalation, Finding, Tier

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  id TEXT PRIMARY KEY,
  patient_id TEXT NOT NULL,
  patient_name TEXT NOT NULL,
  category TEXT NOT NULL,
  day INTEGER NOT NULL,
  direction TEXT NOT NULL,           -- inbound | outbound | seed | sim
  caller_hash TEXT,                  -- salted hash of the caller number, never the number itself
  call_sid TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  phase TEXT NOT NULL DEFAULT 'identity',
  risk INTEGER NOT NULL DEFAULT 0,
  top_tier INTEGER NOT NULL DEFAULT 0,
  summary TEXT,
  started_at REAL NOT NULL,
  ended_at REAL,
  retry_at REAL,
  meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_calls_started ON calls(started_at);
CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  call_id TEXT NOT NULL,
  role TEXT NOT NULL,
  text TEXT NOT NULL,
  latency_ms REAL,
  ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_call ON turns(call_id);
CREATE TABLE IF NOT EXISTS findings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  call_id TEXT NOT NULL,
  topic TEXT NOT NULL,
  summary TEXT NOT NULL,
  severity TEXT NOT NULL,
  value REAL,
  unit TEXT,
  quote TEXT,
  source TEXT,
  ts REAL NOT NULL,
  UNIQUE(call_id, topic) ON CONFLICT REPLACE
);
CREATE TABLE IF NOT EXISTS escalations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  call_id TEXT NOT NULL,
  tier INTEGER NOT NULL,
  category TEXT NOT NULL,
  reason TEXT NOT NULL,
  source TEXT NOT NULL,
  quote TEXT,
  notify_status TEXT,
  ts REAL NOT NULL,
  UNIQUE(call_id, category)
);
CREATE TABLE IF NOT EXISTS callme (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  number_hash TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  ts REAL NOT NULL
);
"""


def hash_value(value: str, salt: str) -> str:
    return hashlib.sha256((salt + "|" + value).encode()).hexdigest()[:24]


class Store:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, args)

    def _all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # ------------------------------------------------------------ calls

    def create_call(self, *, patient_id: str, patient_name: str, category: str, day: int, direction: str,
                    caller_hash: str | None = None, meta: dict[str, Any] | None = None,
                    started_at: float | None = None, call_id: str | None = None) -> str:
        cid = call_id or uuid.uuid4().hex[:16]
        self._exec(
            "INSERT INTO calls (id, patient_id, patient_name, category, day, direction, caller_hash, started_at, meta)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (cid, patient_id, patient_name, category, day, direction, caller_hash,
             started_at or time.time(), json.dumps(meta or {})),
        )
        return cid

    def update_call(self, call_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self._exec(f"UPDATE calls SET {cols} WHERE id=?", (*fields.values(), call_id))

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM calls WHERE id=?", (call_id,))
        return rows[0] if rows else None

    def find_call_by_sid(self, call_sid: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM calls WHERE call_sid=?", (call_sid,))
        return rows[0] if rows else None

    def last_completed_call(self, patient_id: str, caller_hash: str, within_s: float) -> dict[str, Any] | None:
        rows = self._all(
            "SELECT * FROM calls WHERE patient_id=? AND caller_hash=? AND status IN ('completed','escalated')"
            " AND started_at>? ORDER BY started_at DESC LIMIT 1",
            (patient_id, caller_hash, time.time() - within_s),
        )
        return rows[0] if rows else None

    def queue(self, limit: int = 100) -> list[dict[str, Any]]:
        """Most recent call per patient, ordered for nurse review: risk first, then recency."""
        return self._all(
            """
            SELECT c.*, (SELECT COUNT(*) FROM escalations e WHERE e.call_id=c.id) AS n_escalations
            FROM calls c
            WHERE c.direction != 'sim' AND c.started_at = (
              SELECT MAX(c2.started_at) FROM calls c2 WHERE c2.patient_id=c.patient_id
                AND COALESCE(c2.caller_hash,'')=COALESCE(c.caller_hash,'') AND c2.direction != 'sim')
            ORDER BY c.top_tier DESC, c.risk DESC, c.started_at DESC LIMIT ?
            """,
            (limit,),
        )

    def active_calls(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM calls WHERE status='in_progress' AND started_at>? ORDER BY started_at DESC",
                         (time.time() - 3600,))

    # ------------------------------------------------------------ call content

    def add_turn(self, call_id: str, role: str, text: str, latency_ms: float | None = None) -> None:
        self._exec("INSERT INTO turns (call_id, role, text, latency_ms, ts) VALUES (?,?,?,?,?)",
                   (call_id, role, text, latency_ms, time.time()))

    def turns(self, call_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM turns WHERE call_id=? ORDER BY id", (call_id,))

    def add_finding(self, call_id: str, f: Finding) -> None:
        self._exec(
            "INSERT INTO findings (call_id, topic, summary, severity, value, unit, quote, source, ts)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (call_id, f.topic, f.summary, f.severity, f.value, f.unit, f.quote, f.source, time.time()),
        )

    def findings(self, call_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM findings WHERE call_id=? ORDER BY id", (call_id,))

    def add_escalation(self, call_id: str, e: Escalation) -> bool:
        """Insert or upgrade an escalation. Returns True if it is new or higher tier (i.e. notify)."""
        with self._lock:
            row = self._db.execute("SELECT tier FROM escalations WHERE call_id=? AND category=?",
                                   (call_id, e.category)).fetchone()
            if row and row["tier"] >= int(e.tier):
                return False
            self._db.execute(
                "INSERT INTO escalations (call_id, tier, category, reason, source, quote, ts) VALUES (?,?,?,?,?,?,?)"
                " ON CONFLICT(call_id, category) DO UPDATE SET tier=excluded.tier, reason=excluded.reason,"
                " source=excluded.source, quote=excluded.quote, ts=excluded.ts",
                (call_id, int(e.tier), e.category, e.reason, e.source, e.quote, time.time()),
            )
            return True

    def set_notify_status(self, call_id: str, category: str, status: str) -> None:
        self._exec("UPDATE escalations SET notify_status=? WHERE call_id=? AND category=?", (status, call_id, category))

    def escalations(self, call_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM escalations WHERE call_id=? ORDER BY tier DESC, ts", (call_id,))

    def recent_escalations(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._all(
            "SELECT e.*, c.patient_name, c.category AS patient_category FROM escalations e"
            " JOIN calls c ON c.id=e.call_id WHERE c.direction != 'sim' ORDER BY e.ts DESC LIMIT ?", (limit,))

    def latency_stats(self, since_s: float = 7 * 86400) -> dict[str, float]:
        rows = self._all("SELECT latency_ms FROM turns WHERE latency_ms IS NOT NULL AND ts>? ORDER BY latency_ms",
                         (time.time() - since_s,))
        vals = [r["latency_ms"] for r in rows]
        if not vals:
            return {}
        def pct(p: float) -> float:
            return vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))]
        return {"n": len(vals), "p50": pct(0.5), "p90": pct(0.9), "p95": pct(0.95)}

    # ------------------------------------------------------------ abuse protection

    def callme_counts(self, number_hash: str, ip_hash: str) -> dict[str, int]:
        now = time.time()
        with self._lock:
            day = self._db.execute("SELECT COUNT(*) FROM callme WHERE ts>?", (now - 86400,)).fetchone()[0]
            ip = self._db.execute("SELECT COUNT(*) FROM callme WHERE ip_hash=? AND ts>?", (ip_hash, now - 3600)).fetchone()[0]
            num = self._db.execute("SELECT COUNT(*) FROM callme WHERE number_hash=? AND ts>?",
                                   (number_hash, now - 86400)).fetchone()[0]
        return {"day": day, "ip_hour": ip, "number_day": num}

    def record_callme(self, number_hash: str, ip_hash: str) -> None:
        self._exec("INSERT INTO callme (number_hash, ip_hash, ts) VALUES (?,?,?)", (number_hash, ip_hash, time.time()))

    # ------------------------------------------------------------ seed

    def seed_if_empty(self) -> None:
        from careloop.agent.risk import risk_score
        from careloop.synthetic import seed_queue

        if self._all("SELECT id FROM calls WHERE direction='seed' LIMIT 1"):
            return
        now = time.time()
        for s in seed_queue():
            tier: Tier = s["tier"]
            escs = [Escalation(tier, s["esc_category"], s["finding"].summary, "llm")] if tier else []
            cid = self.create_call(patient_id=s["patient_id"], patient_name=s["name"], category=s["category"],
                                   day=s["day"], direction="seed", started_at=now - s["minutes_ago"] * 60)
            self.add_finding(cid, s["finding"])
            for e in escs:
                self.add_escalation(cid, e)
            self.update_call(cid, status="completed", phase="done", top_tier=int(tier),
                             risk=risk_score([s["finding"]], escs), summary=s["finding"].summary,
                             ended_at=now - s["minutes_ago"] * 60 + 240)
