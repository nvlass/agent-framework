"""Wake-up briefing — tell an agent it has been off, and let it choose what to resume.

Without this an agent only sees the current date: after a long shutdown it finds
a pile of overdue work, every missed task fires at once, and it has to guess why
nothing got done. Here overdue one-off tasks are held, missed recurring runs are
skipped, and the agent gets a short factual account of the gap.
"""

import sqlite3
from datetime import datetime, timedelta

_FMT = "%Y-%m-%d %H:%M"
_MAX_LISTED = 15

DECIDE_PROMPT = (
    "\n\nDecide what still matters. For each held task: run it, cancel it, or leave it "
    "held if you need to ask first. Drop todos that no longer make sense. Don't try to "
    "catch up on everything. Finish with a short journal entry on what you decided."
)


def _duration(gap: timedelta) -> str:
    hours = gap.total_seconds() / 3600
    amount, unit = (round(hours / 24), "day") if hours >= 48 else (round(hours), "hour")
    return f"{amount} {unit}{'' if amount == 1 else 's'}"


def _last_activity(data_db) -> datetime | None:
    """Best guess for databases from before the heartbeat existed."""
    latest = None
    conn = sqlite3.connect(str(data_db))
    try:
        for query in ("SELECT MAX(created_at) FROM journal_entries",
                      "SELECT MAX(last_run) FROM scheduled_tasks"):
            try:
                value = conn.execute(query).fetchone()[0]
            except sqlite3.OperationalError:
                continue
            if value:
                seen = datetime.strptime(value[:16], _FMT)
                latest = max(latest, seen) if latest else seen
    finally:
        conn.close()
    return latest


def _open_todos(data_db) -> int:
    conn = sqlite3.connect(str(data_db))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM todos WHERE status IN ('pending', 'in_progress')"
        ).fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


def _task_lines(tasks: list[dict], when: str) -> str:
    lines = [f"- #{t['id']} ({when} {t['next_run']}): {t['prompt'][:200]}"
             for t in tasks[:_MAX_LISTED]]
    if len(tasks) > _MAX_LISTED:
        lines.append(f"- ...and {len(tasks) - _MAX_LISTED} more (list_scheduled_tasks)")
    return "\n".join(lines)


def briefing(last_seen: datetime | None, now: datetime, held: list[dict],
             skipped: list[dict], open_todos: int, note: str = "") -> str:
    parts = []
    if last_seen:
        parts.append(f"[Waking up] You were switched off for about {_duration(now - last_seen)}, "
                     f"from {last_seen.strftime(_FMT)} to {now.strftime(_FMT)}.")
    else:
        parts.append(f"[Waking up] You were started at {now.strftime(_FMT)}.")
    parts.append(f"Note from the user: {note}" if note
                 else "The reason wasn't recorded; you can ask.")
    parts.append("Being off was not a failure, and no work was expected of you meanwhile. "
                 "Things may have changed, so check before relying on older memories or plans.")
    if held:
        parts.append("One-off tasks that came due while you were off. They are on hold and "
                     "won't run unless you choose (run_held_task, cancel_scheduled_task):\n"
                     + _task_lines(held, "was due"))
    if skipped:
        parts.append("Recurring tasks. Missed runs were skipped and they continue on "
                     "schedule; cancel any that no longer make sense:\n"
                     + _task_lines(skipped, "next"))
    if open_todos:
        parts.append(f"You have {open_todos} open todo(s) from before. Being old doesn't make "
                     "them urgent; dropping one with a reason (todo_drop) is a good outcome.")
    return "\n\n".join(parts)


def wake_up(scheduler, data_db, after_hours: float = 6, note: str = "") -> str | None:
    """Hold overdue work and return a briefing if the agent was off long enough.

    Call before ``scheduler.start()``. Returns None after a short restart, when
    due tasks simply run as usual. A note always produces a briefing.
    """
    now = datetime.now()
    last_seen = scheduler.last_seen() or _last_activity(data_db)
    long_gap = bool(after_hours and last_seen
                    and now - last_seen >= timedelta(hours=after_hours))
    if not long_gap and not note:
        return None
    held, skipped = scheduler.hold_overdue() if long_gap else ([], [])
    return briefing(last_seen, now, held, skipped, _open_todos(data_db), note)
