import random
import subprocess

import pytest

import bar as b
from assistant.lite_memory import LiteMemory


class FakeLLM:
    """Answers from a list, then with ever-new lines."""

    def __init__(self, *replies):
        self.replies, self.seen, self._n = list(replies), [], 0

    def call_raw(self, messages, **kwargs):
        self.seen.append(messages)
        self._n += 1
        reply = self.replies.pop(0) if self.replies else f"{self._n} " * 5 + chr(96 + self._n % 26) * 9
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}


def evening(*guests, topics=("maps", "rain", "ice"), **kw):
    kw.setdefault("max_turns", 8)
    bar = b.Bar(list(guests), list(topics), ["gin"], emit=lambda line: None,
                rng=random.Random(1), **kw)
    bar.run()
    return bar


def lines(bar, name):
    return [t for s, t in bar.said if s == name]


def test_evening_ends_after_last_orders_and_turns_are_shared():
    bar = evening(b.Guest("Ann", "", FakeLLM()), b.Guest("Bo", "", FakeLLM()))
    assert len(lines(bar, "Ann")) == len(lines(bar, "Bo")) == 4
    assert [i for i, (_, t) in enumerate(bar.said) if "Last orders" in t] == [7]


def test_history_only_grows_and_roles_alternate():
    ann = FakeLLM("PASS")
    evening(b.Guest("Ann", "soul", ann), b.Guest("Bo", "", FakeLLM("PASS")))
    for before, after in zip(ann.seen[:-1], ann.seen[1:]):
        assert after[:len(before) - 1] == before[:-1]
        assert after[len(before) - 1]["content"].startswith(before[-1]["content"])
    for messages in ann.seen:
        roles = [m["role"] for m in messages]
        assert roles[:2] == ["system", "user"] and roles[-1] == "user"
        assert all(x != y for x, y in zip(roles, roles[1:]))


def test_leaving_closes_a_table_for_two():
    bar = evening(b.Guest("Ann", "", FakeLLM("Night.\nLEAVE")), b.Guest("Bo", "", FakeLLM()))
    assert lines(bar, "Ann") == ["Night.", "*leaves*"]
    assert len(lines(bar, "Bo")) <= 1


def test_repeating_changes_the_subject_then_ends_the_night():
    same = "I have always said that the sea is a kind of clock."
    bar = evening(b.Guest("Ann", "", FakeLLM(*[same] * 5)), b.Guest("Bo", "", FakeLLM()),
                  max_turns=20)
    said = lines(bar, "Barman")
    assert any("New one:" in t for t in said) and any("Go home" in t for t in said)
    assert len(lines(bar, "Ann")) == 3


def test_silent_table_runs_out_of_topics_and_closes():
    quiet = lambda: FakeLLM(*["PASS"] * 40)  # noqa: E731
    bar = evening(b.Guest("Ann", "", quiet()), b.Guest("Bo", "", quiet()), max_turns=40)
    assert sum("New one:" in t for t in lines(bar, "Barman")) == 2
    assert len(bar.said) < 14


def test_failed_model_is_not_retried():
    ann = FakeLLM(RuntimeError("402"), RuntimeError("402"))
    evening(b.Guest("Ann", "", ann), b.Guest("Bo", "", FakeLLM()))
    assert len(ann.seen) == 1


def test_named_guest_answers_but_nobody_is_left_out():
    ann = b.Guest("Ann", "", FakeLLM(*[f"Bo, what about {w}?" for w in "abcdefgh"]))
    bo = b.Guest("Bo", "", FakeLLM(*[f"Ann, {w * 9} is why." for w in "abcdefgh"]))
    bar = evening(ann, bo, b.Guest("Cy", "", FakeLLM()), max_turns=15)
    assert len(lines(bar, "Cy")) >= 2


@pytest.mark.parametrize("reply, expected", [
    ("**Ann:** Hello.", ("Hello.", False)),
    ("Hello.\n\nBo: Hi Ann!\nAnn: Ha.", ("Hello.", False)),
    ("PASS", ("", False)),
    ("I'll pass on that.", ("I'll pass on that.", False)),
    ("Good night.\n\nLEAVE", ("Good night.", True)),
    ("Never leave", ("Never leave", False)),
])
def test_parse(reply, expected):
    assert b._parse(reply, "Ann", ["Ann", "Bo", "Barman"]) == expected


@pytest.mark.parametrize("remember", [False, True])
def test_agent_config_guest(tmp_path, monkeypatch, remember):
    memory = LiteMemory(tmp_path / "m.db")
    memory.store_memory("x", "y", "Maps are promises.")
    (tmp_path / "soul.txt").write_text("I am Ann.")
    (tmp_path / "soul_learned.txt").write_text("Be brief.")
    (tmp_path / "ann.yaml").write_text(
        "name: agent_ann\nsoul: soul.txt\ndb: m.db\nmemory_backend: lite\n")
    llm = FakeLLM("One.", "Bo said a good thing.")
    monkeypatch.setattr(b, "_make_task_llm", lambda model, cfg: llm)
    ann = b.seat({"config": "ann.yaml"}, tmp_path, "m")
    assert ann.name == "Agent Ann"
    bar = evening(ann, b.Guest("Bo", "", FakeLLM()), topics=["maps"], max_turns=2,
                  remember=remember)
    system = llm.seen[0][0]["content"]
    assert "I am Ann." in system and "Be brief." in system and "Maps are promises." in system
    assert ann.keepsake == "Bo said a good thing."
    assert all("good thing" not in t for _, t in bar.said)
    saved = [m["outcome"] for m in memory.random_memories()]
    assert ("Bo said a good thing." in saved) is remember


def test_transcripts_are_git_ignored():
    done = subprocess.run(["git", "check-ignore", "-q", "nights/2026-12-31_2200_transcript.md"],
                          cwd=b._HERE)
    assert done.returncode == 0
