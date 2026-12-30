import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant import work_cycle
from assistant.conversation import ConversationBuffer

GOAL = SimpleNamespace(description="find it")


def _call(name, args, reasoning=None, call_id="c1"):
    msg = {"content": None, "tool_calls": [
        {"id": call_id, "type": "function",
         "function": {"name": name, "arguments": args}}]}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return {"choices": [{"message": msg}]}


def _answer(text="done", **choice):
    return {"choices": [{"message": {"content": text}, **choice}]}


@pytest.fixture
def make(monkeypatch):
    def _make(*replies, **kwargs):
        sent, script = [], list(replies)

        def fake(llm, messages, **kw):
            sent.append(json.loads(json.dumps(messages)))
            return script.pop(0)

        monkeypatch.setattr(work_cycle, "_call_llm_raw", fake)
        return work_cycle.LLMReasoner(None, "soul", **kwargs), sent
    return _make


def test_chat_keeps_reasoning_during_a_task_then_drops_it():
    buf = ConversationBuffer()
    buf.add_user("look")
    buf.add_assistant(None, [{"id": "c1"}], reasoning="because")
    buf.add_tool_result("c1", "search", "found")
    assert buf.messages_for_llm("S")[2]["reasoning_content"] == "because"
    buf.add_user("next")
    assert all("reasoning_content" not in m for m in buf.messages_for_llm("S"))


def test_work_cycle_step_sees_reasoning_arguments_and_result(make):
    reasoner, sent = make(_call("search", '{"q": "x"}', "I suspect x"), _answer())
    obs = []
    reasoner.reason(GOAL, obs, [])
    obs.append("search: 3 hits")
    assert reasoner.reason(GOAL, obs, []).answer == "done"
    first, second = sent
    assert second[:len(first)] == first
    turn, result = second[len(first):]
    assert turn["reasoning_content"] == "I suspect x"
    assert json.loads(turn["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    assert result["tool_call_id"] == "c1" and result["content"] == "search: 3 hits"


def test_each_run_starts_fresh(make):
    reasoner, sent = make(_call("a", "{}"), _call("b", "{}"), _answer(), _answer())
    reasoner.reason(GOAL, [], [])
    obs = ["known fact"]
    reasoner.reason(GOAL, obs, [])
    assert len(sent[1]) == 2 and "known fact" in sent[1][1]["content"]
    obs.append("b: ok")
    reasoner.reason(GOAL, obs, [])
    reasoner.reason(GOAL, obs, [])
    assert len(sent[3]) == 2


def test_workspace_goes_last_and_is_not_kept(make):
    views = iter(["VIEW1", "VIEW2"])
    reasoner, sent = make(_call("a", "{}"), _answer(),
                          workspace=SimpleNamespace(render=lambda: next(views)))
    obs = []
    reasoner.reason(GOAL, obs, [])
    obs.append("a: ok")
    reasoner.reason(GOAL, obs, [])
    assert "VIEW1" not in json.dumps(sent[1])
    assert sent[1][-1]["role"] == "tool" and sent[1][-1]["content"].endswith("VIEW2")


def test_malformed_arguments_are_not_sent_back(make):
    reasoner, sent = make(_call("a", '{"q": '), _answer())
    obs = []
    assert reasoner.reason(GOAL, obs, []).action_args == {}
    obs.append("a FAILED: missing q")
    reasoner.reason(GOAL, obs, [])
    assert sent[1][2]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_running_out_of_output_is_not_a_success(make):
    reasoner, _ = make(_answer("", finish_reason="length"))
    with pytest.raises(RuntimeError, match="output limit"):
        reasoner.reason(GOAL, [], [])
