"""The prompt must keep a stable prefix, or provider prompt caching misses."""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant import conversation, work_cycle
from assistant.conversation import ConversationBuffer


class _Clock:
    now_value = "2026-01-01 10:00"

    @classmethod
    def now(cls):
        return SimpleNamespace(strftime=lambda fmt: cls.now_value)


def test_history_prefix_survives_time_and_context_changes(monkeypatch):
    monkeypatch.setattr(conversation, "datetime", _Clock)
    buf = ConversationBuffer()
    buf.add_user("first")
    buf.add_assistant("reply")
    buf.add_user("second")
    before = buf.messages_for_llm("SOUL")

    monkeypatch.setattr(_Clock, "now_value", "2026-01-01 11:30")
    buf.add_background_note("a finding")
    buf.set_workspace("WORKSPACE")
    buf.add_assistant("another reply")
    buf.add_user("third")
    after = buf.messages_for_llm("SOUL")

    assert after[: len(before)] == before
    assert "11:30" in after[-1]["content"]
    assert "a finding" in after[-1]["content"]
    assert "WORKSPACE" in after[-1]["content"]


def test_rendering_does_not_leak_or_mutate():
    buf = ConversationBuffer()
    buf.add_user("hello")
    buf.add_background_note("note")
    first = buf.messages_for_llm("SOUL")
    assert buf.messages_for_llm("SOUL") == first
    assert all("_sent_at" not in m for m in first)
    assert buf.recent_turns_text() == "USER: hello"


def test_context_still_reaches_model_without_user_turn():
    buf = ConversationBuffer()
    buf.add_background_note("note")
    (system,) = buf.messages_for_llm("SOUL")
    assert "note" in system["content"]
    assert "Current date and time" in system["content"]


def test_work_cycle_workspace_follows_observations(monkeypatch):
    sent = []

    def fake_call(llm, messages, **kwargs):
        sent.append(messages)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(work_cycle, "_call_llm_raw", fake_call)
    reasoner = work_cycle.LLMReasoner(
        None, "soul", workspace=SimpleNamespace(render=lambda: "WORKSPACE"))
    reasoner.reason(SimpleNamespace(description="goal"), ["obs"], [])
    system, user = sent[0]
    assert "WORKSPACE" not in system["content"]
    assert user["content"].index("obs") < user["content"].index("WORKSPACE")
