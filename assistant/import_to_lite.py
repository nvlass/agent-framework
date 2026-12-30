#!/usr/bin/env python3
"""Copy a full agent-memory database into LiteMemory's format.

LiteMemory (used where agent-memory can't be installed, e.g. a Pi Zero) keeps
its own table, so opening a full database with it finds no memories. This
copies episodes and reflections into a separate database it can read.

The source is opened read-only. Memories already in the destination are
skipped, so it is safe to re-run. Doesn't need agent-memory itself.

Usage:
    python import_to_lite.py backup/agent_memory.db agent_memory_lite.db --dry-run
    python import_to_lite.py backup/agent_memory.db agent_memory_lite.db
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant.lite_memory import LiteMemory

# agent-memory stores UTC; LiteMemory stores local time.
_EPISODES = """
    SELECT context, action, COALESCE(outcome, '') AS outcome, tags,
           COALESCE(datetime(timestamp, 'localtime'), timestamp) AS created_at
    FROM episodes ORDER BY timestamp, id
"""
_REFLECTIONS = """
    SELECT reflection_type, insight, COALESCE(actionable_takeaway, '') AS takeaway,
           COALESCE(datetime(created_at, 'localtime'), created_at) AS created_at
    FROM reflections ORDER BY created_at, id
"""


def _tags_text(raw: str | None) -> str:
    try:
        tags = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return raw or ""
    return " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)


def read_memories(source: Path) -> list[tuple[str, str, str, str, str]]:
    """Return (context, action, outcome, tags, created_at) rows, oldest first."""
    conn = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "episodes" not in tables:
            raise ValueError(f"{source} has no 'episodes' table — not a full agent-memory database")
        rows = [
            (r["context"], r["action"], r["outcome"], _tags_text(r["tags"]), r["created_at"])
            for r in conn.execute(_EPISODES)
        ]
        if "reflections" in tables:
            for r in conn.execute(_REFLECTIONS):
                outcome = r["insight"]
                if r["takeaway"]:
                    outcome += f"\nTakeaway: {r['takeaway']}"
                rows.append(("reflection", r["reflection_type"], outcome,
                             f"reflection {r['reflection_type']}", r["created_at"]))
    finally:
        conn.close()
    return sorted(rows, key=lambda row: row[4] or "")


def import_memories(source: Path, dest: Path, dry_run: bool = False) -> tuple[int, int]:
    """Copy memories from source to dest. Returns (imported, skipped)."""
    if source.resolve() == dest.resolve():
        raise ValueError("source and destination must be different files")
    rows = read_memories(source)

    seen: set[tuple[str, str, str]] = set()
    if dest.exists() or not dry_run:
        if not dry_run:
            LiteMemory(dest)  # creates the table
        conn = sqlite3.connect(dest)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'lite_memories'").fetchone():
                seen.update(conn.execute("SELECT context, action, outcome FROM lite_memories"))
        finally:
            conn.close()

    new = []
    for row in rows:
        if row[:3] not in seen:
            seen.add(row[:3])
            new.append(row)

    if new and not dry_run:
        conn = sqlite3.connect(dest)
        try:
            with conn:
                conn.executemany(
                    "INSERT INTO lite_memories (context, action, outcome, tags, created_at) "
                    "VALUES (?, ?, ?, ?, ?)", new)
        finally:
            conn.close()
    return len(new), len(rows) - len(new)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy a full agent-memory database into LiteMemory's format.")
    parser.add_argument("source", type=Path, help="full memory database (opened read-only)")
    parser.add_argument("dest", type=Path, help="LiteMemory database to create or add to")
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = parser.parse_args()

    if not args.source.is_file():
        sys.exit(f"Error: {args.source} not found")
    try:
        imported, skipped = import_memories(args.source, args.dest, args.dry_run)
    except (ValueError, sqlite3.Error) as exc:
        sys.exit(f"Error: {exc}")
    verb = "Would import" if args.dry_run else "Imported"
    print(f"{verb} {imported} memories; skipped {skipped} duplicates.")


if __name__ == "__main__":
    main()
