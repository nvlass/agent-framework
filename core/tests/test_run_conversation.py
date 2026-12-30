"""A run is kept as a conversation, through LLMReasoner and through spawn."""

import json

import pytest

from agent_core.agent import AgentInstance, AgentRole
from agent_core.llm import MockChatLLM
from agent_core.reasoner import LLMReasoner
from agent_core.spawn import SpawnRegistry, SpawnRole
from agent_mind.goals.model import Goal
from agent_tools.core.definition import PermissionLevel, ToolDefinition, ToolParameter
from agent_tools.core.registry import ToolRegistry

TOOLS = [{"name": "search", "description": "x"}]


class RawLLM(MockChatLLM):
    """Scripted backend with call_raw(), like the real ones."""

    def __init__(self, *replies):
        super().__init__([])
        self.sent, self._script = [], list(replies)

    def call_raw(self, messages, max_tokens=0, temperature=0.7, tools=None):
        self.sent.append(json.loads(json.dumps(messages)))
        reply = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [reply]}


def call(args='{"q": "x"}', reasoning="I suspect x"):
    return {"message": {"content": None, "reasoning_content": reasoning, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search", "arguments": args}}]}}


def text(content, **extra):
    return {"message": {"content": content}, **extra}


def test_next_step_sees_reasoning_arguments_and_result():
    llm = RawLLM(call(), text("found it"))
    reasoner, goal, obs = LLMReasoner(llm), Goal(description="g"), []
    assert reasoner.reason(goal, obs, TOOLS).action_args == {"q": "x"}
    obs.append("search: 3 hits")
    assert reasoner.reason(goal, obs, TOOLS).answer == "found it"
    first, second = llm.sent
    assert second[:len(first)] == first
    turn, result = second[len(first):]
    assert turn["reasoning_content"] == "I suspect x"
    assert json.loads(turn["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    assert result == {"role": "tool", "tool_call_id": "c1", "name": "search",
                      "content": "search: 3 hits"}


def test_action_written_as_text_is_kept_too():
    llm = RawLLM(text('Thought: hm\nAction: search\nAction Args: {"q": "x"}'),
                 text("Thought: ok\nAnswer: yes"))
    reasoner, goal, obs = LLMReasoner(llm), Goal(description="g"), []
    assert reasoner.reason(goal, obs, TOOLS).action == "search"
    obs.append("search: 3 hits")
    assert reasoner.reason(goal, obs, TOOLS).answer == "yes"
    assert [m["role"] for m in llm.sent[1]] == ["system", "user", "assistant", "user"]
    assert "3 hits" in llm.sent[1][-1]["content"]


def test_failed_call_is_retried_with_the_same_history():
    llm = RawLLM(call(), RuntimeError("boom"), text("done"))
    reasoner, goal, obs = LLMReasoner(llm), Goal(description="g"), []
    reasoner.reason(goal, obs, TOOLS)
    obs.append("search: 3 hits")
    failed = reasoner.reason(goal, obs, TOOLS)
    assert failed.action is None and failed.answer is None and "boom" in failed.thought
    assert reasoner.reason(goal, obs, TOOLS).answer == "done"
    assert llm.sent[1] == llm.sent[2]


def test_new_run_starts_fresh():
    llm = RawLLM(call(), text("done"))
    reasoner = LLMReasoner(llm)
    reasoner.reason(Goal(description="one"), [], TOOLS)
    reasoner.reason(Goal(description="two"), ["known"], TOOLS)
    assert len(llm.sent[1]) == 2 and "known" in llm.sent[1][1]["content"]


def test_running_out_of_output_is_an_error():
    llm = RawLLM(text("", finish_reason="length"))
    with pytest.raises(RuntimeError, match="output limit"):
        LLMReasoner(llm).reason(Goal(description="g"), [], TOOLS)


def _parent(child_llm):
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="search", description="x", returns="string", permission=PermissionLevel.SAFE,
        parameters=[ToolParameter(name="q", type="string", description="q")],
        execute=lambda q: f"hits for {q}"))
    roles = SpawnRegistry({"scout": SpawnRole("scout", "SCOUT SOUL", ["search"], child_llm)})
    return AgentInstance(AgentRole(name="parent", soul=""), MockChatLLM([]),
                         registry=registry, spawn_registry=roles)


def test_spawned_child_keeps_its_reasoning():
    llm = RawLLM(call(), text("the answer"))
    assert _parent(llm).spawn("scout", "find x") == "the answer"
    system, _, turn, result = llm.sent[1]
    assert "SCOUT SOUL" in system["content"]
    assert turn["reasoning_content"] == "I suspect x"
    assert "hits for x" in result["content"]


def test_parent_learns_why_a_child_gave_up():
    outcome = _parent(RawLLM(call())).spawn("scout", "find x")
    assert "without an answer after" in outcome
