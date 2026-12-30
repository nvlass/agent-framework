import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_core.conversation import ConversationBus
from agent_mind.goals.model import Goal
from agent_patterns.context import SharedContext
from agent_patterns.react import MockReasoner, ReactLoop, ReasoningResult
from agent_tools.core.executor import ToolExecutor

from assistant.conversation import ConversationBuffer
from assistant.tools import build_assistant_tools


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "bus.db"
    smith, ada = ConversationBus(db, "smith"), ConversationBus(db, "ada")
    conversation = smith.open(peer="ada", message="Free will?", max_turns=6)
    registry = build_assistant_tools(ConversationBuffer(), llm=None, conversation_bus=ada)
    return ToolExecutor(registry, lambda tool: True), ada, conversation["id"]


def _reply(conversation_id):
    return ReasoningResult("reply", action="talk_reply", action_args={
        "conversation_id": conversation_id, "message": "An illusion."})


def test_work_cycle_stops_once_the_reply_is_sent(setup):
    executor, ada, cid = setup
    result = ReactLoop(executor, MockReasoner([_reply(cid)] * 5)).run(
        SharedContext(goal=Goal(description="reply")))
    assert result.success and result.iterations == 1
    assert len(ada.history(cid)) == 2


def test_refused_reply_is_a_failure(setup):
    executor, _, cid = setup
    args = {"conversation_id": cid, "message": "An illusion."}
    assert executor.execute("talk_reply", **args).ends_loop
    refused = executor.execute("talk_reply", **args)
    assert not refused.success
    assert not refused.ends_loop
    assert "Could not reply" in refused.error
