import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.lite_memory import LiteMemory


@pytest.fixture
def memory(tmp_path):
    m = LiteMemory(tmp_path / "lite.db")
    m.store_memory("debate with Smith", "note",
                   "Free will may be an illusion of the global workspace")
    m.store_memory("kitchen", "note", "The kettle is free of limescale")
    m.store_memory("weather", "note", "It was raining in the forest")
    return m


def _outcomes(memory, query, limit=5):
    return [m["outcome"] for m in memory.recall_similar(query, limit).data["memories"]]


@pytest.mark.parametrize("query", [
    "free will",
    "free will workspace",
    "what did Smith say about free will?",
    'workspace AND "NEAR(',
])
def test_best_match_first(memory, query):
    assert _outcomes(memory, query)[0].startswith("Free will")


def test_exact_phrase_outranks_scattered_words(tmp_path):
    m = LiteMemory(tmp_path / "lite.db")
    m.store_memory("a", "note", "workspace is global")
    m.store_memory("b", "note", "global workspace is")
    assert _outcomes(m, "global workspace")[0] == "global workspace is"


def test_common_words_alone_do_not_match(memory):
    assert _outcomes(memory, "what is the capital of Peru") == []


def test_greek_and_empty_queries(memory):
    memory.store_memory("γλώσσα", "note", "Η αλήθεια είναι εκεί έξω")
    assert _outcomes(memory, "πού είναι η αλήθεια;") == ["Η αλήθεια είναι εκεί έξω"]
    assert memory.recall_similar("?!").success
