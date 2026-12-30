import os
import queue
import sys
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.conversation import ConversationBuffer
from assistant.journal import Journal
from assistant.task_scheduler import TaskScheduler
from assistant.todo import TodoDB
from assistant.wakeup import wake_up


def _ago(**kw):
    return (datetime.now() - timedelta(**kw)).strftime("%Y-%m-%d %H:%M")


@pytest.fixture
def db(tmp_path):
    return tmp_path / "data.db"


@pytest.fixture
def scheduler(db):
    return TaskScheduler(db, queue.Queue())


def _seen(scheduler, when):
    with scheduler._conn() as conn:
        conn.execute("INSERT OR REPLACE INTO agent_heartbeat VALUES (1, ?)", (when,))


def _add_cron(scheduler, next_run):
    with scheduler._conn() as conn:
        conn.execute("INSERT INTO scheduled_tasks (prompt, type, cron_expr, next_run) "
                     "VALUES ('daily digest', 'cron', '0 8 * * *', ?)", (next_run,))


def test_long_gap_holds_overdue_work(db, scheduler):
    pytest.importorskip("croniter")
    TodoDB(db).add("apply for a job")
    scheduler.schedule_once("search for jobs", _ago(days=60))
    scheduler.schedule_once("future task", _ago(days=-5))
    _add_cron(scheduler, _ago(days=89))
    _seen(scheduler, _ago(days=90))

    text = wake_up(scheduler, db, note="ran out of credits")

    assert "about 90 days" in text and "ran out of credits" in text
    assert "search for jobs" in text and "daily digest" in text
    assert "future task" not in text
    assert "1 open todo" in text
    scheduler._check_due()
    assert scheduler._queue.empty()
    assert "[on hold]" in scheduler.list_tasks()


def test_held_task_runs_only_when_chosen(db, scheduler):
    scheduler.schedule_once("search for jobs", _ago(days=60))
    _seen(scheduler, _ago(days=90))
    wake_up(scheduler, db)
    scheduler.run_held(1)
    assert scheduler._queue.get_nowait() == "search for jobs"
    with pytest.raises(ValueError):
        scheduler.run_held(1)


def test_short_restart_runs_due_tasks_as_usual(db, scheduler):
    scheduler.schedule_once("due", _ago(minutes=5))
    _seen(scheduler, _ago(minutes=10))
    assert wake_up(scheduler, db) is None
    scheduler._check_due()
    assert scheduler._queue.get_nowait() == "due"


def test_can_be_disabled(db, scheduler):
    _seen(scheduler, _ago(days=90))
    assert wake_up(scheduler, db, after_hours=0) is None


def test_first_start_and_databases_without_heartbeat(db, scheduler):
    assert wake_up(scheduler, db) is None
    journal = Journal(db)
    journal.add_entry("last words")
    with journal._conn() as conn:
        conn.execute("UPDATE journal_entries SET created_at = ?", (_ago(days=30) + ":00",))
    assert "about 30 days" in wake_up(scheduler, db)


def test_clock_jump_while_running_holds_instead_of_firing(db, scheduler):
    scheduler.schedule_once("search for jobs", _ago(days=3))
    scheduler._check(last_check=datetime.now() - timedelta(days=10))
    prompt = scheduler._queue.get_nowait()
    assert prompt.startswith("[Waking up]") and "search for jobs" in prompt
    assert scheduler._queue.empty()


def test_start_and_stop_record_heartbeat(scheduler):
    scheduler.start()
    scheduler.stop()
    assert datetime.now() - scheduler.last_seen() < timedelta(minutes=2)


def test_briefing_reaches_the_prompt():
    buffer = ConversationBuffer()
    buffer.set_wakeup("[Waking up] ...")
    buffer.add_user("hi")
    assert "[Waking up]" in buffer.messages_for_llm("SOUL")[0]["content"]


def test_dropping_a_todo_keeps_the_reason(db):
    todos = TodoDB(db)
    todos.add("old plan")
    todos.drop(1, "no longer needed")
    assert "Dropped: no longer needed" in todos.list_todos("cancelled")
    with pytest.raises(ValueError):
        todos.drop(99, "missing")
