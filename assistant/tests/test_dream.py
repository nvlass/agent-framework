import json
import os
import sqlite3
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.lite_memory import LiteMemory
from assistant.work_cycle import WorkCycle

EELS = "Deep-sea eels migrate thousands of kilometres to spawn."
RADIO = "Lighthouse radio operators logged ghost signals in 1931."


def _cycle(memory):
    return WorkCycle(llm=None, executor=SimpleNamespace(registry=SimpleNamespace(
        list_tools=lambda: [], to_schemas=lambda: [])), memory_tools=memory)


@pytest.fixture
def lite(tmp_path):
    return LiteMemory(tmp_path / "m.db")


def test_lite_memory_can_dream(lite):
    lite.store_memory("c", "a", EELS, tags=["research", "ocean"])
    lite.store_memory("c", "a", RADIO, tags=["research", "radio"])
    goal = _cycle(lite)._goal_from_dream()
    assert EELS in goal and RADIO in goal and "(tags: ocean)" in goal


def test_no_dream_from_related_or_thin_memories(lite):
    lite.store_memory("c", "a", EELS, tags=["ocean"])
    lite.store_memory("c", "a", EELS + " Slowly.", tags=["ocean", "eels"])
    lite.store_memory("c", "a", "Too short.", tags=["radio"])
    assert _cycle(lite)._goal_from_dream() is None


def test_empty_memory_has_no_dream(lite):
    assert _cycle(lite)._goal_from_dream() is None


def test_full_memory_still_dreams():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE episodes (context, action, outcome, tags)")
    conn.executemany("INSERT INTO episodes VALUES ('c', 'a', ?, ?)",
                     [(EELS, json.dumps(["ocean"])), (RADIO, json.dumps(["radio"]))])
    goal = _cycle(SimpleNamespace(store=SimpleNamespace(conn=conn)))._goal_from_dream()
    assert EELS in goal and RADIO in goal


def test_memory_without_sampling_is_skipped():
    assert _cycle(SimpleNamespace())._goal_from_dream() is None
