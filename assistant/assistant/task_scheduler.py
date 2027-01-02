"""Task scheduler — SQLite-persisted scheduled prompts.

Supports two schedule types:
  once  — fires at a specific ISO datetime, then deactivates
  cron  — fires on a cron expression (requires pip install croniter)

Due tasks are placed into a queue.Queue so the main loop can inject
them as autonomous agent turns without blocking input().

Usage:
    q = queue.Queue()
    sched = TaskScheduler(db_path, q)
    sched.start()
    # main loop calls q.get_nowait() before each input()
"""

import logging
import queue
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt      TEXT    NOT NULL,
    type        TEXT    NOT NULL DEFAULT 'once',
    cron_expr   TEXT,
    next_run    TEXT    NOT NULL,
    last_run    TEXT,
    active      INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS agent_heartbeat (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    last_seen   TEXT    NOT NULL
);
"""

# Values of scheduled_tasks.active. Held tasks came due while the agent was off.
_DONE, _ACTIVE, _HELD = 0, 1, 2
_STATUS = {_DONE: "done", _ACTIVE: "active", _HELD: "on hold"}

_CHECK_INTERVAL = 30  # seconds between due-task checks
_BEAT_EVERY = 10  # checks between heartbeat writes (~5 min, to spare SD cards)
_DT_FMT = "%Y-%m-%d %H:%M"


def _now_str() -> str:
    return datetime.now().strftime(_DT_FMT)


def _cron_next(expr: str, after: datetime) -> str | None:
    """Return next run time for a cron expression, or None if croniter unavailable."""
    try:
        from croniter import croniter
        return croniter(expr, after).get_next(datetime).strftime(_DT_FMT)
    except ImportError:
        return None


class TaskScheduler:
    """Background scheduler that injects due prompts into a queue."""

    def __init__(self, db_path, prompt_queue: queue.Queue,
                 wake_after_hours: float = 6) -> None:
        self._db = str(db_path)
        self._wake_after = timedelta(hours=wake_after_hours)
        self._queue = prompt_queue
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------
    # Public API (called from tools)
    # ------------------------------------------------------------------

    def schedule_once(self, prompt: str, when_iso: str) -> str:
        """Schedule a one-shot task. when_iso: 'YYYY-MM-DD HH:MM'."""
        try:
            dt = datetime.strptime(when_iso.strip(), _DT_FMT)
        except ValueError:
            return f"Invalid datetime format. Use YYYY-MM-DD HH:MM (got: {when_iso!r})"
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO scheduled_tasks (prompt, type, next_run) VALUES (?, 'once', ?)",
                (prompt, dt.strftime(_DT_FMT)),
            )
        return f"Scheduled task #{cur.lastrowid} for {dt.strftime(_DT_FMT)}."

    def schedule_cron(self, prompt: str, cron_expr: str) -> str:
        """Schedule a recurring task via cron expression. Requires croniter."""
        next_run = _cron_next(cron_expr, datetime.now())
        if next_run is None:
            return (
                "Cron scheduling requires: pip install croniter\n"
                "For one-shot tasks use when= with a datetime string."
            )
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO scheduled_tasks (prompt, type, cron_expr, next_run) "
                "VALUES (?, 'cron', ?, ?)",
                (prompt, cron_expr, next_run),
            )
        return f"Recurring task #{cur.lastrowid} scheduled (next: {next_run})."

    def edit_task(self, task_id: int, prompt: str = "", when: str = "",
                  cron: str = "") -> str:
        """Change the prompt and/or the time of an active or held task."""
        if not (prompt or when or cron):
            raise ValueError("Nothing to change: give a prompt, when or cron.")
        if when and cron:
            raise ValueError("Give either when or cron, not both.")
        changes: dict = {}
        if prompt:
            changes["prompt"] = prompt
        if when:
            try:
                dt = datetime.strptime(when.strip(), _DT_FMT)
            except ValueError:
                raise ValueError(f"Use YYYY-MM-DD HH:MM for when (got: {when!r})") from None
            changes.update(type="once", cron_expr=None, next_run=dt.strftime(_DT_FMT))
        if cron:
            next_run = _cron_next(cron, datetime.now())
            if next_run is None:
                raise ValueError("Cron scheduling requires: pip install croniter")
            changes.update(type="cron", cron_expr=cron, next_run=next_run)
        if when or cron:
            changes["active"] = _ACTIVE  # a held task with a new time is due again
        columns = ", ".join(f"{name}=?" for name in changes)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE scheduled_tasks SET {columns} WHERE id=? AND active IN (?, ?)",
                (*changes.values(), task_id, _ACTIVE, _HELD))
            if cur.rowcount == 0:
                raise ValueError(f"No active or held task #{task_id}.")
        return "Updated.\n" + self.show_task(task_id)

    def show_task(self, task_id: int) -> str:
        """One task with its whole prompt."""
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM scheduled_tasks WHERE id=?", (task_id,)).fetchone()
        if r is None:
            raise ValueError(f"Task #{task_id} not found.")
        repeats = f", repeats: {r['cron_expr']}" if r["cron_expr"] else ""
        return (f"#{r['id']} [{_STATUS.get(r['active'], 'active')}] next: {r['next_run']}"
                f"{repeats}\n{r['prompt']}")

    def list_tasks(self) -> str:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, type, prompt, cron_expr, next_run, last_run, active "
                "FROM scheduled_tasks ORDER BY active DESC, next_run"
            ).fetchall()
        if not rows:
            return "No scheduled tasks."
        lines = []
        for r in rows:
            status = _STATUS.get(r["active"], "active")
            sched = r["cron_expr"] if r["cron_expr"] else r["next_run"]
            prompt_preview = r["prompt"][:60] + ("..." if len(r["prompt"]) > 60 else "")
            lines.append(f"#{r['id']} [{status}] [{r['type']}] {sched} — {prompt_preview}")
        return "\n".join(lines)

    def cancel_task(self, task_id: int) -> str:
        with self._conn() as conn:
            conn.execute(
                "UPDATE scheduled_tasks SET active=0 WHERE id=?", (task_id,)
            )
            if conn.total_changes == 0:
                return f"Task #{task_id} not found."
        return f"Task #{task_id} cancelled."

    def run_held(self, task_id: int) -> str:
        """Run a task that was put on hold while the agent was off."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT prompt FROM scheduled_tasks WHERE id=? AND active=?",
                (task_id, _HELD)).fetchone()
            if row is None:
                raise ValueError(f"Task #{task_id} is not on hold.")
            conn.execute("UPDATE scheduled_tasks SET active=?, last_run=? WHERE id=?",
                         (_DONE, _now_str(), task_id))
        self._queue.put(row["prompt"])
        return f"Task #{task_id} is queued and will start on its own after this turn."

    # ------------------------------------------------------------------
    # Waking up
    # ------------------------------------------------------------------

    def last_seen(self) -> datetime | None:
        with self._conn() as conn:
            row = conn.execute("SELECT last_seen FROM agent_heartbeat").fetchone()
        return datetime.strptime(row["last_seen"], _DT_FMT) if row else None

    def hold_overdue(self) -> tuple[list[dict], list[dict]]:
        """Put overdue one-off tasks on hold and skip missed recurring runs.

        Returns (held, skipped); skipped tasks carry their new next_run.
        """
        now = _now_str()
        held, skipped = [], []
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, prompt, cron_expr, next_run FROM scheduled_tasks "
                "WHERE active=? AND next_run <= ? ORDER BY next_run", (_ACTIVE, now)).fetchall()
            for row in map(dict, rows):
                next_run = _cron_next(row["cron_expr"], datetime.now()) if row["cron_expr"] else None
                if next_run:
                    conn.execute("UPDATE scheduled_tasks SET next_run=? WHERE id=?",
                                 (next_run, row["id"]))
                    skipped.append({**row, "next_run": next_run})
                else:
                    conn.execute("UPDATE scheduled_tasks SET active=? WHERE id=?",
                                 (_HELD, row["id"]))
                    held.append(row)
        return held, skipped

    def _beat(self) -> None:
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO agent_heartbeat (id, last_seen) VALUES (1, ?)",
                         (_now_str(),))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._beat()
        self._thread = threading.Thread(target=self._run, daemon=True, name="task-scheduler")
        self._thread.start()
        log.info("TaskScheduler started")

    def stop(self) -> None:
        self._stop.set()
        self._beat()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _run(self) -> None:
        last_check = datetime.now()
        checks = 0
        while not self._stop.wait(_CHECK_INTERVAL):
            try:
                self._check(last_check)
                checks += 1
                if checks % _BEAT_EVERY == 0:
                    self._beat()
            except sqlite3.Error:
                log.exception("TaskScheduler: check failed; will retry")
            last_check = datetime.now()

    def _check(self, last_check: datetime) -> None:
        """Run due tasks, unless the clock jumped: the machine slept, or a board
        without a battery-backed clock started before its time was set."""
        now = datetime.now()
        if self._wake_after and now - last_check >= self._wake_after:
            from assistant.wakeup import DECIDE_PROMPT, _open_todos, briefing
            held, skipped = self.hold_overdue()
            log.info("TaskScheduler: clock jumped from %s; %d task(s) held", last_check, len(held))
            if held or skipped:
                self._queue.put(briefing(last_check, now, held, skipped,
                                         _open_todos(self._db)) + DECIDE_PROMPT)
            return
        self._check_due()

    def _check_due(self) -> None:
        now = _now_str()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, prompt, type, cron_expr FROM scheduled_tasks "
                "WHERE active=1 AND next_run <= ?",
                (now,),
            ).fetchall()

            for row in rows:
                self._queue.put(row["prompt"])
                log.info("TaskScheduler: queued task #%d", row["id"])

                if row["type"] == "cron" and row["cron_expr"]:
                    next_run = _cron_next(row["cron_expr"], datetime.now())
                    if next_run:
                        conn.execute(
                            "UPDATE scheduled_tasks SET last_run=?, next_run=? WHERE id=?",
                            (now, next_run, row["id"]),
                        )
                    else:
                        conn.execute(
                            "UPDATE scheduled_tasks SET active=0, last_run=? WHERE id=?",
                            (now, row["id"]),
                        )
                else:
                    conn.execute(
                        "UPDATE scheduled_tasks SET active=0, last_run=? WHERE id=?",
                        (now, row["id"]),
                    )
