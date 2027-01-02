import os
import queue
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.task_scheduler import TaskScheduler


@pytest.fixture
def scheduler(tmp_path):
    s = TaskScheduler(tmp_path / "d.db", queue.Queue())
    s.schedule_once("scan the boards, " * 10, "2099-01-01 09:00")
    return s


def test_edit_prompt_keeps_the_time(scheduler):
    out = scheduler.edit_task(1, prompt="new prompt")
    assert "2099-01-01 09:00" in out and out.endswith("new prompt")


def test_once_becomes_recurring_and_back(scheduler):
    pytest.importorskip("croniter")
    assert "repeats: 0 9 * * 1" in scheduler.edit_task(1, cron="0 9 * * 1")
    out = scheduler.edit_task(1, when="2099-02-01 10:00")
    assert "repeats" not in out and "2099-02-01 10:00" in out


def test_held_task_with_a_new_time_is_active_again(scheduler):
    scheduler.edit_task(1, when="2020-01-01 09:00")
    scheduler.hold_overdue()
    assert "on hold" in scheduler.edit_task(1, prompt="still held")
    assert "[active]" in scheduler.edit_task(1, when="2099-01-01 09:00")


def test_show_task_gives_the_whole_prompt(scheduler):
    assert scheduler.show_task(1).count("scan the boards") == 10


def test_bad_edits_are_refused(scheduler):
    for kwargs in ({}, {"when": "tomorrow"}, {"when": "2099-01-01 09:00", "cron": "* * * * *"}):
        with pytest.raises(ValueError):
            scheduler.edit_task(1, **kwargs)
    scheduler.cancel_task(1)
    for task_id in (1, 99):
        with pytest.raises(ValueError, match="No active"):
            scheduler.edit_task(task_id, prompt="x")
