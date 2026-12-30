"""The message history of one ReAct run, kept as a real conversation."""

import json
import logging
from typing import Callable

logger = logging.getLogger(__name__)


class RunConversation:
    """Turns a ReAct loop's observations back into a tool-use conversation.

    A reasoner only receives a growing list of observations. This remembers the
    turns that led to them, so each step sees the model's earlier reasoning, the
    calls it made with their arguments, and the results. ``messages`` only grows
    during a run, which also keeps provider prompt caches valid.
    """

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self._goal = None
        self._observations: list[str] | None = None
        self._seen = 0  # observations already in messages
        self._pending: dict | None = None  # the turn waiting for its result

    def update(self, goal, observations: list[str],
               begin: Callable[[], list[dict]]) -> None:
        """Bring ``messages`` up to date before a model call.

        Each run has its own observations list, so a different list (or goal)
        starts over with the opening messages from ``begin()``. After a failed
        model call nothing is pending, and the same messages are sent again.
        """
        if observations is not self._observations or goal is not self._goal:
            self.messages = begin()
            self._goal, self._observations = goal, observations
            self._seen, self._pending = len(observations), None
            return
        new = "\n".join(observations[self._seen:])
        self._seen = len(observations)
        if self._pending is not None:
            calls = self._pending.get("tool_calls")
            result = new or "(no result recorded)"
            if calls:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": calls[0]["id"],
                    "name": calls[0]["function"]["name"],
                    "content": result,
                })
            else:
                self.messages.append({"role": "user", "content": f"Observation: {result}"})
            self._pending = None
        elif new:
            self.messages.append({"role": "user", "content": f"Observation: {new}"})

    def record_tool_call(self, message: dict) -> tuple[str, dict]:
        """Record the first tool call of a model message; return its name and args.

        Only the first call is run, so only that one is recorded, with the
        arguments actually used: providers reject malformed JSON in the history.
        """
        call = message["tool_calls"][0]
        fn = call.get("function") or {}
        name = fn.get("name", "")
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                logger.warning("Unparseable tool args for %s: %.200s", name, args)
                args = {}
        self._record(message, tool_calls=[{
            "id": call.get("id") or f"call_{len(self.messages)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }])
        return name, args

    def record_text_action(self, message: dict) -> None:
        """Record a turn whose action was written as text, not a tool call."""
        self._record(message)

    def end(self) -> None:
        """Forget the run, so that the next step starts a new one."""
        self._observations = None

    def _record(self, message: dict, **extra) -> None:
        turn = {"role": "assistant",
                "content": (message.get("content") or "").strip() or None, **extra}
        if message.get("reasoning_content"):
            turn["reasoning_content"] = message["reasoning_content"]
        self.messages.append(turn)
        self._pending = turn


def check_not_cut_off(choice: dict) -> None:
    """Raise if the model ran out of output before reaching an action or answer."""
    message = choice.get("message") or {}
    if (choice.get("finish_reason") == "length" and not message.get("tool_calls")
            and not (message.get("content") or "").strip()):
        raise RuntimeError("The model used its whole output limit on reasoning "
                           "and never reached an action or answer")
