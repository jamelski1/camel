"""Persistent session history for the CAMEL Playground (SENG 691 Phase 2, Enhancement 1).

Phase 1 kept a session only in Gradio memory: restarting the app lost the task,
the roles, the transcript, and the model settings. This module stores them in a
small SQLite database (Python standard library only, no new dependency), using
the schema the team proposed in the Phase 1 ER diagram: a session row (the
AGENT_SESSION entity, with the task and model configuration fields it points
to), one row per transcript message (MESSAGE), and one row per human guidance
note (GUIDANCE).

The Playground writes through to this store as a session runs, so what is on
disk is always the current session, and any saved session can be reopened after
a restart with its task, roles, transcript, guidance, model configuration, turn
count, turn limit, and completion status intact.

Phase 3, Feature 1 adds the team configuration to the session row: the agents
the user defined on the team panel (name, role, and model each, in run order),
saved as JSON in `team_config`. With `max_turns` it is everything a reopened
session needs to rebuild its team. Sessions saved before Phase 3 have an empty
`team_config` and reopen as the two-agent team their role columns describe.

Phase 3, Feature 2 adds one small field, `run_group`: the tag the two sessions
of one comparison run share (evaluation.comparison_tag), '' for every other
session. It is migrated in place the same way. A comparison run that fails is
saved with the status 'error', a fourth value beside 'in_progress', 'done',
and 'stopped'; the status column itself is unchanged.

The correctness screen (Phase 3, Feature 2) adds two more columns, migrated
in place the same way: `correctness_checks`, the checks written from the task
before the run, and `correctness_results`, what checking the deliverable
found. Both are JSON written by correctness.py and '' when there is none; a
session saved before the columns existed has no checks and shows none.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

try:
    from team_config import team_from_json
except ImportError:  # session_store.py used on its own: the raw JSON is still returned
    team_from_json = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    task_original  TEXT NOT NULL,
    specified_task TEXT NOT NULL DEFAULT '',
    assistant_role TEXT NOT NULL,
    user_role      TEXT NOT NULL,
    platform       TEXT NOT NULL DEFAULT '',
    model_name     TEXT NOT NULL DEFAULT '',
    mode           TEXT NOT NULL DEFAULT '',
    concise        INTEGER NOT NULL DEFAULT 1,
    turn           INTEGER NOT NULL DEFAULT 0,
    max_turns      INTEGER NOT NULL DEFAULT 12,
    status         TEXT NOT NULL DEFAULT 'in_progress',
    team_config    TEXT NOT NULL DEFAULT '',
    run_group      TEXT NOT NULL DEFAULT '',
    correctness_checks  TEXT NOT NULL DEFAULT '',
    correctness_results TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS messages (
    session_id INTEGER NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    speaker    TEXT NOT NULL,
    text       TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE TABLE IF NOT EXISTS guidance (
    session_id INTEGER NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    turn       INTEGER NOT NULL,
    text       TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
"""

# Session fields a reopen is expected to restore. The Phase 2 evidence metric
# for this enhancement counts how many of these come back exactly.
RESTORED_FIELDS = (
    "task_original", "specified_task", "assistant_role", "user_role",
    "platform", "model_name", "mode", "concise", "turn", "max_turns", "status",
)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class SessionStore:
    """A tiny write-through store for Playground sessions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        # Migrations, each adding one column in place; existing rows keep the
        # default. max_turns: databases created before the turn limit was
        # saved with the session. team_config (Phase 3): '' reopens as the
        # two-agent team of the row's role columns. run_group (Phase 3,
        # Feature 2): the comparison-run tag. correctness_checks and
        # correctness_results: the correctness screen's checks and results.
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(sessions)")}
        for name, definition in (("max_turns", "INTEGER NOT NULL DEFAULT 12"),
                                 ("team_config", "TEXT NOT NULL DEFAULT ''"),
                                 ("run_group", "TEXT NOT NULL DEFAULT ''"),
                                 ("correctness_checks", "TEXT NOT NULL DEFAULT ''"),
                                 ("correctness_results", "TEXT NOT NULL DEFAULT ''")):
            if name not in cols:
                self._add_column(name, definition)
        self.db.commit()

    def _add_column(self, name: str, definition: str) -> None:
        """Add a column to sessions. Two stores opened at the same moment on
        an older database (the app loads its sidebar and its dashboard
        together) can both find the column missing; the one that comes second
        finds it already added, which is the result it wanted."""
        try:
            self.db.execute(f"ALTER TABLE sessions ADD COLUMN {name} {definition}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    def close(self) -> None:
        self.db.close()

    # ----- writing -----------------------------------------------------------
    def create_session(self, *, task_original: str, specified_task: str,
                       assistant_role: str, user_role: str, platform: str,
                       model_name: str, mode: str, concise: bool,
                       max_turns: int = 12, team_config: str = "",
                       run_group: str = "") -> int:
        """`team_config` is the team as JSON (team_config.team_to_json);
        `run_group` tags the two sessions of one comparison run."""
        now = _now()
        cur = self.db.execute(
            "INSERT INTO sessions (created_at, updated_at, task_original,"
            " specified_task, assistant_role, user_role, platform, model_name,"
            " mode, concise, max_turns, team_config, run_group)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now, now, task_original, specified_task, assistant_role, user_role,
             platform, model_name, mode, 1 if concise else 0, int(max_turns),
             team_config or "", run_group or ""),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def append_message(self, session_id: int, speaker: str, text: str) -> None:
        seq = self.db.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        self.db.execute(
            "INSERT INTO messages (session_id, seq, speaker, text) VALUES (?, ?, ?, ?)",
            (session_id, seq, speaker, text),
        )
        self._touch(session_id)

    def add_guidance(self, session_id: int, turn: int, text: str) -> None:
        seq = self.db.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 FROM guidance WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        self.db.execute(
            "INSERT INTO guidance (session_id, seq, turn, text) VALUES (?, ?, ?, ?)",
            (session_id, seq, turn, text),
        )
        self._touch(session_id)

    def update_state(self, session_id: int, *, turn: int | None = None,
                     status: str | None = None) -> None:
        sets, values = [], []
        if turn is not None:
            sets.append("turn = ?")
            values.append(turn)
        if status is not None:
            sets.append("status = ?")
            values.append(status)
        if not sets:
            return
        values.append(session_id)
        self.db.execute(
            f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", values
        )
        self._touch(session_id)

    def set_correctness(self, session_id: int, *, checks: str | None = None,
                        results: str | None = None) -> None:
        """Save the session's correctness checks and / or results, each as
        the JSON correctness.py writes ('' clears it; None leaves it as it is)."""
        sets, values = [], []
        if checks is not None:
            sets.append("correctness_checks = ?")
            values.append(checks)
        if results is not None:
            sets.append("correctness_results = ?")
            values.append(results)
        if not sets:
            return
        values.append(session_id)
        self.db.execute(
            f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", values
        )
        self.db.commit()

    def _touch(self, session_id: int) -> None:
        self.db.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (_now(), session_id),
        )
        self.db.commit()

    # ----- reading -------------------------------------------------------------
    def get_session(self, session_id: int) -> dict | None:
        row = self.db.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["concise"] = bool(data["concise"])
        # The saved team as AgentSpecs, in run order; [] for a pre-Phase 3 row.
        data["team"] = (team_from_json(data.get("team_config") or "")
                        if team_from_json is not None else [])
        data["messages"] = [
            (r["speaker"], r["text"])
            for r in self.db.execute(
                "SELECT speaker, text FROM messages WHERE session_id = ? ORDER BY seq",
                (session_id,),
            )
        ]
        data["guidance"] = [
            dict(r)
            for r in self.db.execute(
                "SELECT seq, turn, text FROM guidance WHERE session_id = ? ORDER BY seq",
                (session_id,),
            )
        ]
        return data

    def list_sessions(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT session_id, created_at, updated_at, task_original,"
            " assistant_role, user_role, turn, status, mode FROM sessions"
            " ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def all_sessions(self, limit: int = 200) -> list[dict]:
        """The newest `limit` sessions in full (as get_session returns them),
        newest first: what the evaluation dashboard computes its metrics from."""
        ids = [r[0] for r in self.db.execute(
            "SELECT session_id FROM sessions ORDER BY session_id DESC LIMIT ?", (limit,))]
        return [self.get_session(i) for i in ids]

    def delete_session(self, session_id: int) -> None:
        self.db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        self.db.execute("DELETE FROM guidance WHERE session_id = ?", (session_id,))
        self.db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        self.db.commit()
