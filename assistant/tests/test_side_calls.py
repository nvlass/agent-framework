import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.conversation import _call_llm_raw

OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}


class FakeLLM:
    def __init__(self, *replies, supports=True):
        self.supports_reasoning_effort = supports
        self.calls, self._replies = [], list(replies)

    def call_raw(self, messages, **kwargs):
        self.calls.append(kwargs)
        reply = self._replies.pop(0) if self._replies else OK
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_side_task_gets_low_effort_and_room_to_reason():
    llm = FakeLLM()
    _call_llm_raw(llm, [], max_tokens=200)
    assert llm.calls[0]["reasoning_effort"] == "low"
    assert llm.calls[0]["max_tokens"] > 4000


def test_main_conversation_keeps_model_defaults():
    llm = FakeLLM()
    _call_llm_raw(llm, [])
    assert llm.calls[0]["max_tokens"] == 0
    assert "reasoning_effort" not in llm.calls[0]


def test_other_backends_are_unchanged():
    llm = FakeLLM(supports=False)
    _call_llm_raw(llm, [], max_tokens=200)
    assert llm.calls[0]["max_tokens"] == 200
    assert "reasoning_effort" not in llm.calls[0]


def test_model_without_reasoning_effort_falls_back_once():
    llm = FakeLLM(RuntimeError("API error 400: reasoning_effort not supported"))
    assert _call_llm_raw(llm, [], max_tokens=200) == OK
    _call_llm_raw(llm, [], max_tokens=200)
    assert [("reasoning_effort" in c) for c in llm.calls] == [True, False, False]
    with pytest.raises(RuntimeError, match="500"):
        _call_llm_raw(FakeLLM(RuntimeError("API error 500")), [], max_tokens=200)


def test_rejected_default_effort_is_dropped_for_the_main_conversation():
    llm = FakeLLM(RuntimeError("API error 400: Invalid reasoning effort: max"))
    llm.reasoning_effort = "max"
    assert _call_llm_raw(llm, []) == OK
    assert llm.reasoning_effort is None


def test_cut_off_reply_is_logged(caplog):
    llm = FakeLLM({"choices": [{"message": {"content": None}, "finish_reason": "length"}]})
    with caplog.at_level(logging.WARNING):
        _call_llm_raw(llm, [], max_tokens=200)
    assert "cut off" in caplog.text


def _cut(content=None, args=None):
    message = {"content": content}
    if args is not None:
        message["tool_calls"] = [{"id": "1", "function": {"name": "write_file", "arguments": args}}]
    return {"choices": [{"message": message, "finish_reason": "length"}]}


class RecordingLLM(FakeLLM):
    def call_raw(self, messages, **kwargs):
        self.sent = getattr(self, "sent", []) + [messages]
        return super().call_raw(messages, **kwargs)


@pytest.mark.parametrize("cut", [_cut(), _cut(args='{"path": "story.md", "content": "It was')])
def test_unusable_reply_is_tried_again_with_a_note(cut):
    llm = RecordingLLM(cut)
    messages = [{"role": "user", "content": "write"}]
    assert _call_llm_raw(llm, messages) == OK
    assert llm.calls[1]["reasoning_effort"] == "low"
    assert "output limit" in llm.sent[1][-1]["content"]
    assert messages == [{"role": "user", "content": "write"}]


def test_retry_happens_once_and_only_when_needed():
    llm = RecordingLLM(_cut(), _cut())
    assert _call_llm_raw(llm, [{"role": "user", "content": "x"}]) == _cut()
    assert len(llm.calls) == 2
    llm = RecordingLLM(_cut(content="Half an answ"))
    _call_llm_raw(llm, [{"role": "user", "content": "x"}])
    assert len(llm.calls) == 1


def test_retry_without_reasoning_effort_support():
    llm = RecordingLLM(_cut(), supports=False)
    assert _call_llm_raw(llm, [{"role": "user", "content": "x"}]) == OK
    assert "reasoning_effort" not in llm.calls[1]
