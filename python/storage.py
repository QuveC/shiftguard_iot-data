import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    source TEXT,
    model_version TEXT,
    mode TEXT NOT NULL DEFAULT 'live',
    step_s REAL NOT NULL DEFAULT 1.0
);
CREATE TABLE IF NOT EXISTS windows (
    session_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    ear_rel_mean REAL,
    perclos REAL,
    longest_closure_s REAL,
    mar_max REAL,
    pitch_delta_max REAL,
    blink_count INTEGER,
    yawn INTEGER,
    face_ratio REAL,
    temp REAL,
    hum REAL,
    ldr REAL,
    p_safe REAL,
    p_lelah REAL,
    p_bahaya REAL,
    pred INTEGER,
    state INTEGER,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS windows_session_ts ON windows(session_id, ts);
CREATE TABLE IF NOT EXISTS events (
    session_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS events_session_ts ON events(session_id, ts);
CREATE TABLE IF NOT EXISTS commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    payload TEXT,
    status TEXT NOT NULL DEFAULT 'baru'
);
CREATE TABLE IF NOT EXISTS readiness (
    user TEXT NOT NULL,
    ts TEXT NOT NULL,
    verdict TEXT NOT NULL,
    safe_pct REAL,
    lelah_pct REAL,
    bahaya_pct REAL,
    perclos REAL,
    blink_rate REAL
);
CREATE TABLE IF NOT EXISTS engine_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    ts TEXT NOT NULL,
    mode TEXT NOT NULL,
    user TEXT,
    session_id INTEGER,
    camera INTEGER,
    serial INTEGER,
    model_version TEXT,
    stream_url TEXT,
    simulated INTEGER NOT NULL DEFAULT 0,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS heartbeat (
    session_id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    camera INTEGER,
    serial INTEGER
);
"""

WINDOW_FIELDS = (
    "ts", "ear_rel_mean", "perclos", "longest_closure_s", "mar_max", "pitch_delta_max",
    "blink_count", "yawn", "face_ratio", "temp", "hum", "ldr",
    "p_safe", "p_lelah", "p_bahaya", "pred", "state", "reason",
)
ENGINE_FIELDS = ("mode", "user", "session_id", "camera", "serial", "model_version", "stream_url", "simulated", "detail")
READINESS_FIELDS = ("verdict", "safe_pct", "lelah_pct", "bahaya_pct", "perclos", "blink_rate")


def now():
    return datetime.now().isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.executescript(SCHEMA)

    def write(self, sql, params=()):
        with self.lock, self.db:
            return self.db.execute(sql, params)

    def write_many(self, sql, rows):
        with self.lock, self.db:
            self.db.executemany(sql, rows)

    def query(self, sql, params=()):
        with self.lock:
            return pd.read_sql_query(sql, self.db, params=params)

    def row(self, sql, params=()):
        frame = self.query(sql, params)
        return None if frame.empty else frame.iloc[0].to_dict()

    def start_session(self, user, source, model_version, mode="live", step_s=1.0, started_at=None):
        cursor = self.write(
            "INSERT INTO sessions (user, started_at, source, model_version, mode, step_s) VALUES (?, ?, ?, ?, ?, ?)",
            (user, started_at or now(), source, model_version, mode, step_s),
        )
        return cursor.lastrowid

    def end_session(self, session_id, ended_at=None):
        self.write("UPDATE sessions SET ended_at = ? WHERE id = ?", (ended_at or now(), session_id))

    def add_windows(self, session_id, windows):
        placeholders = ", ".join("?" * (len(WINDOW_FIELDS) + 1))
        rows = [(session_id, w.get("ts") or now(), *(w.get(f) for f in WINDOW_FIELDS[1:])) for w in windows]
        self.write_many(f"INSERT INTO windows (session_id, {', '.join(WINDOW_FIELDS)}) VALUES ({placeholders})", rows)

    def add_window(self, session_id, window):
        self.add_windows(session_id, [window])

    def add_event(self, session_id, kind, detail="", ts=None):
        self.write("INSERT INTO events (session_id, ts, type, detail) VALUES (?, ?, ?, ?)", (session_id, ts or now(), kind, detail))

    def beat(self, session_id, camera, serial, ts=None):
        self.write(
            "INSERT OR REPLACE INTO heartbeat (session_id, ts, camera, serial) VALUES (?, ?, ?, ?)",
            (session_id, ts or now(), int(camera), int(serial)),
        )

    def set_engine_state(self, mode, ts=None, **fields):
        values = {name: fields.get(name) for name in ENGINE_FIELDS if name != "mode"}
        values["detail"] = json.dumps(values["detail"] or {}, ensure_ascii=False)
        values["simulated"] = int(bool(values["simulated"]))
        for name in ("camera", "serial"):
            values[name] = None if values[name] is None else int(bool(values[name]))
        columns = ", ".join(ENGINE_FIELDS)
        self.write(
            f"INSERT OR REPLACE INTO engine_state (id, ts, {columns}) VALUES (1, ?, ?, {', '.join('?' * (len(ENGINE_FIELDS) - 1))})",
            (ts or now(), mode, *(values[name] for name in ENGINE_FIELDS[1:])),
        )

    def engine_state(self):
        row = self.row("SELECT * FROM engine_state WHERE id = 1")
        if row is None:
            return None
        row["detail"] = json.loads(row["detail"] or "{}")
        if row["session_id"] is not None and not pd.isna(row["session_id"]):
            row["session_id"] = int(row["session_id"])
        else:
            row["session_id"] = None
        return row

    def add_command(self, kind, payload=None):
        cursor = self.write(
            "INSERT INTO commands (ts, type, payload) VALUES (?, ?, ?)",
            (now(), kind, json.dumps(payload or {}, ensure_ascii=False)),
        )
        return cursor.lastrowid

    def pending_commands(self):
        frame = self.query("SELECT id, ts, type, payload FROM commands WHERE status = 'baru' ORDER BY id")
        return [{**row, "payload": json.loads(row["payload"] or "{}")} for row in frame.to_dict("records")]

    def expire_commands(self):
        return self.write("UPDATE commands SET status = 'kedaluwarsa' WHERE status IN ('baru', 'berjalan')").rowcount

    def set_command(self, command_id, status):
        self.write("UPDATE commands SET status = ? WHERE id = ?", (status, command_id))

    def command(self, command_id):
        return self.row("SELECT id, ts, type, payload, status FROM commands WHERE id = ?", (command_id,))

    def add_readiness(self, user, result, ts=None):
        self.write(
            f"INSERT INTO readiness (user, ts, {', '.join(READINESS_FIELDS)}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user, ts or now(), *(result.get(f) for f in READINESS_FIELDS)),
        )

    def sessions(self, user=None, modes=None):
        sql, params = "SELECT * FROM sessions WHERE 1 = 1", []
        if user is not None:
            sql += " AND user = ?"
            params.append(user)
        if modes:
            sql += f" AND mode IN ({', '.join('?' * len(modes))})"
            params.extend(modes)
        return self.query(sql + " ORDER BY started_at DESC, id DESC", params)

    def session(self, session_id):
        return self.row("SELECT * FROM sessions WHERE id = ?", (int(session_id),))

    def latest_session(self, exclude_modes=("riwayat",)):
        marks = ", ".join("?" * len(exclude_modes)) or "''"
        return self.row(f"SELECT * FROM sessions WHERE mode NOT IN ({marks}) ORDER BY id DESC LIMIT 1", exclude_modes)

    def windows(self, session_id):
        return self.query("SELECT * FROM windows WHERE session_id = ? ORDER BY ts", (int(session_id),))

    def tail_windows(self, session_id, limit):
        return self.query(
            "SELECT * FROM (SELECT * FROM windows WHERE session_id = ? ORDER BY ts DESC LIMIT ?) ORDER BY ts",
            (int(session_id), int(limit)),
        )

    def yawns(self, session_id):
        return self.query("SELECT yawn FROM windows WHERE session_id = ? ORDER BY ts", (int(session_id),))["yawn"]

    def last_window(self, session_id):
        return self.row("SELECT * FROM windows WHERE session_id = ? ORDER BY ts DESC LIMIT 1", (int(session_id),))

    def events(self, session_id):
        return self.query("SELECT * FROM events WHERE session_id = ? ORDER BY ts", (int(session_id),))

    def heartbeat(self, session_id):
        return self.row("SELECT * FROM heartbeat WHERE session_id = ?", (int(session_id),))

    def readiness(self, user):
        return self.query("SELECT * FROM readiness WHERE user = ? ORDER BY ts", (user,))

    def users(self):
        frame = self.query("SELECT user FROM sessions UNION SELECT user FROM readiness ORDER BY user")
        return frame["user"].tolist()

    def user_windows(self, user, modes):
        marks = ", ".join("?" * len(modes))
        return self.query(
            "SELECT w.*, s.started_at, s.step_s, s.mode FROM windows w JOIN sessions s ON s.id = w.session_id "
            f"WHERE s.user = ? AND s.mode IN ({marks}) ORDER BY w.session_id, w.ts",
            (user, *modes),
        )

    def user_events(self, user, modes, kinds):
        mode_marks, kind_marks = ", ".join("?" * len(modes)), ", ".join("?" * len(kinds))
        return self.query(
            "SELECT e.*, s.mode FROM events e JOIN sessions s ON s.id = e.session_id "
            f"WHERE s.user = ? AND s.mode IN ({mode_marks}) AND e.type IN ({kind_marks}) ORDER BY e.ts",
            (user, *modes, *kinds),
        )

    def delete_sessions(self, user, mode=None):
        sql, params = "SELECT id FROM sessions WHERE user = ?", [user]
        if mode is not None:
            sql += " AND mode = ?"
            params.append(mode)
        ids = self.query(sql, params)["id"].tolist()
        if ids:
            marks = ", ".join("?" * len(ids))
            with self.lock, self.db:
                for table in ("windows", "events", "heartbeat"):
                    self.db.execute(f"DELETE FROM {table} WHERE session_id IN ({marks})", ids)
                self.db.execute(f"DELETE FROM sessions WHERE id IN ({marks})", ids)
        return len(ids)

    def delete_readiness(self, user):
        self.write("DELETE FROM readiness WHERE user = ?", (user,))

    def delete_user(self, user):
        count = self.delete_sessions(user)
        self.delete_readiness(user)
        return count

    def close(self):
        with self.lock:
            self.db.close()
