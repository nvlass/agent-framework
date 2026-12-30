import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.lite_memory import LiteMemory
from import_to_lite import import_memories

_SCHEMA = Path(__file__).resolve().parents[2] / "mem" / "agent_memory" / "schema.sql"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "full.db"
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA.read_text())
    episode = "INSERT INTO episodes (context, action, outcome, tags, timestamp) VALUES (?, ?, ?, ?, ?)"
    conn.execute(episode, ("x-files", "note", "The truth is out there", '["atom", "mulder"]', "2026-08-02 10:00:00"))
    conn.execute(episode, ("x-files", "note", "The truth is out there", "[]", "2026-08-03 10:00:00"))
    conn.execute(episode, ("chat", "no outcome", None, "[]", "2026-08-01 10:00:00"))
    conn.execute("INSERT INTO reflections (reflection_type, insight, actionable_takeaway) "
                 "VALUES ('pattern_discovery', 'Seams recur', 'Look for seams')")
    conn.commit()
    conn.close()
    return path


def test_imported_memories_are_recallable(source, tmp_path):
    dest = tmp_path / "lite.db"
    before = source.read_bytes()
    assert import_memories(source, dest) == (3, 1)
    assert source.read_bytes() == before

    memory = LiteMemory(dest)
    (found,) = memory.recall_similar("truth").data["memories"]
    assert found["tags"] == "atom mulder"
    assert found["created_at"].startswith("2026-08-02")
    (insight,) = memory.recall_similar("seams recur").data["memories"]
    assert "Look for seams" in insight["outcome"]


def test_rerun_adds_nothing_and_keeps_new_memories(source, tmp_path):
    dest = tmp_path / "lite.db"
    import_memories(source, dest)
    LiteMemory(dest).store_memory("pi", "boot", "Awake again")
    assert import_memories(source, dest) == (0, 4)
    assert LiteMemory(dest).recall_similar("awake").data["count"] == 1


def test_dry_run_writes_nothing(source, tmp_path):
    dest = tmp_path / "lite.db"
    assert import_memories(source, dest, dry_run=True) == (3, 1)
    assert not dest.exists()


def test_rejects_wrong_source_and_same_file(source, tmp_path):
    with pytest.raises(ValueError):
        import_memories(source, source)
    lite = tmp_path / "lite.db"
    LiteMemory(lite)
    with pytest.raises(ValueError):
        import_memories(lite, tmp_path / "other.db")
