"""Autonomous work cycle — self-directed ReAct sessions during idle time.

Unlike CuriosityEngine's fixed search→synthesize→journal pipeline, each cycle
picks a goal (queued scheduled prompts, pending TODOs, research agenda topics,
soul interests) and hands it to a real ReactLoop over the assistant's tool
registry: the agent decides which tools to use and when it is done. Bounded
by max_iterations per cycle.

Tools excluded from autonomous use: compact_context (conversation-level
concern) and decide_soul_proposal (the human's decision — the agent must
never approve its own proposals).
"""

import json
import logging
import queue
import random
import threading
import time

from agent_mind.goals.model import Goal
from agent_patterns.context import SharedContext
from agent_patterns.react import ReactLoop, ReasonerInterface, ReasoningResult
from agent_tools.core.executor import ToolExecutor
from agent_tools.core.registry import ToolRegistry

from assistant.config import TYPE_TAGS
from assistant.conversation import _call_llm_raw
from assistant.curiosity import _parse_interests

log = logging.getLogger(__name__)

_EXCLUDED_TOOLS = {"compact_context", "decide_soul_proposal"}

_SOUL_EXCERPT_CHARS = 2000

_REASONER_SYSTEM = """\
You are working autonomously — no user is present. You have a goal and a set
of tools. Each turn, either call ONE tool that makes concrete progress toward
the goal, or, if the goal is achieved (or genuinely cannot be advanced),
respond with a final summary of what you accomplished and found.

Rules:
- Never ask questions or wait for input; decide and act.
- Prefer depth over breadth: read sources, don't just collect links.
- Record what matters: journal findings, save important facts to memory.
- If a tool fails twice, try a different approach or wrap up with what you have.

{soul}"""

_REASONER_USER = """\
GOAL: {goal}

{observations}Decide your next step: call one tool, or give your final summary if done."""


class LLMReasoner(ReasonerInterface):
    """ReasonerInterface backed by a chat LLM with native function calling.

    Keeps the run as a real conversation: each step sees its earlier reasoning,
    the calls it made with their arguments, and the results.
    """

    def __init__(self, llm, soul_text: str = "", temperature: float = 0.4,
                 max_tokens: int = 0, workspace=None, wakeup: str = "",
                 guidance: str = "", soul_chars: int = _SOUL_EXCERPT_CHARS) -> None:
        self._llm = llm
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._workspace = workspace  # Meta-Mind: what my other contexts are doing
        soul = soul_text.strip()[:soul_chars]
        self._system = _REASONER_SYSTEM.format(
            soul=f"Your identity:\n{soul}" if soul else ""
        ).strip()
        if guidance:
            self._system += f"\n\n{guidance}"
        if wakeup:
            self._system += f"\n\n{wakeup}"
        self._observations: list[str] | None = None  # the current run's list
        self._seen = 0  # how many of them are already in the conversation
        self._messages: list[dict] = []

    def _begin(self, goal, observations: list[str]) -> None:
        earlier = ""
        if observations:
            lines = "\n".join(f"{i}. {o}" for i, o in enumerate(observations, 1))
            earlier = f"What is known so far:\n{lines}\n\n"
        self._observations = observations
        self._seen = len(observations)
        self._messages = [
            {"role": "system", "content": self._system},
            {"role": "user", "content": _REASONER_USER.format(
                goal=goal.description, observations=earlier)},
        ]

    def _add_results(self, observations: list[str]) -> None:
        """Answer the pending tool call with whatever was observed since."""
        new = "\n".join(observations[self._seen:]) or "(no result recorded)"
        self._seen = len(observations)
        call = self._messages[-1]["tool_calls"][0]
        self._messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": new,
        })

    def _prompt(self) -> list[dict]:
        view = self._workspace.render() if self._workspace is not None else ""
        if not view:
            return list(self._messages)
        # On the last message, and not stored: the view changes between steps,
        # and anything following a change misses the provider's prompt cache.
        last = self._messages[-1]
        return [*self._messages[:-1],
                {**last, "content": f"{last['content']}\n\n{view}"}]

    def reason(self, goal, observations: list[str],
               available_tools: list[dict]) -> ReasoningResult:
        # Each run has its own observations list, so a different list is a new run.
        if observations is not self._observations or "tool_calls" not in self._messages[-1]:
            self._begin(goal, observations)
        else:
            self._add_results(observations)
        response = _call_llm_raw(
            self._llm, self._prompt(),
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            tools=available_tools or None,
        )
        choice = response["choices"][0]
        msg = choice["message"]
        thought = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0].get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    log.warning("Unparseable tool args for %s: %.200s", name, args)
                    args = {}
            # Only the first call is run, so only that one is recorded, with the
            # arguments actually used: providers reject malformed JSON here.
            turn = {
                "role": "assistant",
                "content": thought or None,
                "tool_calls": [{
                    "id": tool_calls[0].get("id") or f"call_{len(self._messages)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }],
            }
            if msg.get("reasoning_content"):
                turn["reasoning_content"] = msg["reasoning_content"]
            self._messages.append(turn)
            return ReasoningResult(thought=thought, action=name, action_args=args)
        self._observations = None
        if not thought and choice.get("finish_reason") == "length":
            raise RuntimeError("The model used its whole output limit on reasoning "
                               "and never reached an action or answer")
        return ReasoningResult(thought=thought,
                               answer=thought or "(no output)")


class WorkCycle:
    """Background thread running bounded autonomous ReAct sessions."""

    def __init__(
        self,
        llm,
        executor,
        soul_text: str = "",
        journal=None,
        todo_db=None,
        research_agenda=None,
        memory_tools=None,
        conversation_bus=None,
        interval_seconds: int = 3600,
        max_iterations: int = 8,
        on_cycle=None,
        use_queue: bool = False,
        tick_seconds: float = 5.0,
        workspace=None,
        wakeup: str = "",
        guidance: str = "",
        soul_chars: int = _SOUL_EXCERPT_CHARS,
    ) -> None:
        """
        Args:
            llm:              LLM used by the reasoner.
            executor:         ToolExecutor over the full assistant registry —
                              a restricted copy is built internally.
            soul_text:        Full soul text (identity excerpt + interests).
            journal:          Optional Journal — cycle outcomes logged here.
            todo_db:          Optional TodoDB — pending TODOs become goals.
            research_agenda:  Optional ResearchAgenda — focused topics become goals.
            memory_tools:     Optional MemoryTools — enables dream/replay cycles
                              (sampling memory pairs for associative synthesis).
            interval_seconds: Seconds between background cycles.
            max_iterations:   Max ReAct steps per cycle.
            on_cycle:         Callback(source, outcome, summary) after each cycle.
            use_queue:        Route work through the unified two-tier queue.
            tick_seconds:     Poll cadence — the max latency before a pending
                              conversation turn / scheduled prompt is noticed.
            wakeup:           Briefing after a long time switched off, if any.
            guidance:         How much effort to spend (see effort: in the config).
            soul_chars:       How much of the soul text a work session sees.
        """
        sub_registry = ToolRegistry()
        for tool in executor.registry.list_tools():
            if tool.name not in _EXCLUDED_TOOLS:
                sub_registry.register(tool)
        self._executor = ToolExecutor(sub_registry, permission_checker=lambda _: True)
        self._workspace = workspace  # Meta-Mind global workspace (opt-in)
        self._reasoner = LLMReasoner(llm, soul_text=soul_text, workspace=workspace,
                                     wakeup=wakeup, guidance=guidance,
                                     soul_chars=soul_chars)
        self._soul = soul_text
        self._journal = journal
        self._todos = todo_db
        self._agenda = research_agenda
        self._memory = memory_tools
        self._conversations = conversation_bus
        self._interval = interval_seconds
        self._max_iterations = max_iterations
        self._on_cycle = on_cycle
        self._goal_queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source_cursor = 0
        self._interest_cursor = 0
        # Unified-queue path (opt-in; the default rotation loop is unchanged).
        self._use_queue = use_queue
        self._sched_seq = 0  # unique keys for scheduled items (never deduped)
        self._rng = random.Random()  # background weighted-lottery draws
        self._tick = tick_seconds    # poll cadence: max latency to notice urgent work

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="work-cycle")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def enqueue_goal(self, description: str) -> None:
        """Queue an externally supplied goal (e.g. a scheduled task prompt).

        Runs ahead of the normal source rotation, within ~5s.
        """
        self._goal_queue.put(description)

    def _run(self) -> None:
        if self._use_queue:
            self._run_queued()
        else:
            self._run_rotation()

    def _run_rotation(self) -> None:
        next_cycle = time.time() + self._interval
        while not self._stop.is_set():
            self._stop.wait(self._tick)
            if self._stop.is_set():
                break
            goal_desc = source = None
            try:
                prompt = self._goal_queue.get_nowait()
                goal_desc = (
                    f"Complete this scheduled task: {prompt}\n"
                    "Use your tools as needed, then summarize the outcome."
                )
                source = "scheduled"
            except queue.Empty:
                # A peer waiting on our turn preempts the normal rotation.
                # (Closed-conversation outcomes are surfaced/acked through the
                # normal attention path — not silently consumed here.)
                conv_goal = self._goal_from_conversations()
                if conv_goal:
                    goal_desc, source = conv_goal, "conversation"
                elif time.time() >= next_cycle:
                    goal_desc, source = self._pick_goal()
                    next_cycle = time.time() + self._interval
            if goal_desc:
                try:
                    self.run_cycle(goal_desc, source)
                except Exception:
                    log.exception("Work cycle failed (source=%s)", source)

    # ------------------------------------------------------------------
    # Unified-queue loop (opt-in via use_queue). Same cadence as the rotation:
    # urgent work (scheduled + conversation your-turn) is routed through the
    # WorkQueue and served every ~5s tick, strict-priority + deduped; background
    # work (todos/research/interests/dream) runs at most ONCE per interval,
    # chosen by significance-weighted lottery — matching the rotation's
    # one-cycle-per-interval pacing (not a burst). Only the chosen kind's
    # generator is called, preserving its cursor/agenda state. See
    # docs/work-queue-design.md.
    # ------------------------------------------------------------------

    _URGENT_PRIORITY = {"scheduled": 20, "conversation": 30}
    _BACKGROUND_WEIGHTS = {"todos": 3.0, "research": 1.5, "interests": 1.0, "dream": 0.5}

    def _run_queued(self) -> None:
        from assistant.work_queue import WorkQueue
        q = WorkQueue()  # urgent tier; background is paced separately, below
        next_bg = time.time() + self._interval
        while not self._stop.is_set():
            self._stop.wait(self._tick)
            if self._stop.is_set():
                break
            self._enqueue_urgent(q)
            item = q.get()
            if item is not None:
                self._dispatch_item(q, item)              # urgent, every tick
            elif time.time() >= next_bg:
                self._run_one_background()                 # ONE per interval
                next_bg = time.time() + self._interval

    def _enqueue_urgent(self, q) -> None:
        """Drain scheduled prompts and pending conversation turns as urgent items."""
        from assistant.work_queue import WorkItem
        while True:
            try:
                prompt = self._goal_queue.get_nowait()
            except queue.Empty:
                break
            goal = (f"Complete this scheduled task: {prompt}\n"
                    "Use your tools as needed, then summarize the outcome.")
            self._sched_seq += 1
            q.put_urgent(WorkItem("scheduled", payload=goal,
                                  key=f"scheduled:{self._sched_seq}"),
                         priority=self._URGENT_PRIORITY["scheduled"])
        if self._conversations:
            for c in self._conversations.needs_attention(limit=5):
                if c["attention"] == "your_turn":
                    q.put_urgent(WorkItem("conversation", payload=c["id"],
                                          key=f"conversation:{c['id']}"),
                                 priority=self._URGENT_PRIORITY["conversation"])

    def _run_one_background(self) -> None:
        """Run ONE background source, chosen by weighted lottery (interval-paced).

        Matches the rotation's one-autonomous-cycle-per-interval cadence, but
        selects by significance weight instead of round-robin. Only ONE runs per
        interval — no draining of all sources in a burst. A generator is only
        called for the kind actually chosen, preserving its cursor/agenda state.
        """
        available = {
            "todos": self._todos is not None,
            "research": self._agenda is not None,
            "interests": True,
            "dream": self._memory is not None,
        }
        kinds, weights = [], []
        for kind, weight in self._BACKGROUND_WEIGHTS.items():
            if available.get(kind):
                kinds.append(kind)
                weights.append(weight)
        if not kinds:
            return
        kind = self._rng.choices(kinds, weights=weights, k=1)[0]
        goal = getattr(self, f"_goal_from_{kind}")()
        if goal:
            try:
                self.run_cycle(goal, kind)
            except Exception:
                log.exception("Queued background cycle failed (kind=%s)", kind)

    def _dispatch_item(self, q, item) -> None:
        """Run a selected urgent item (scheduled or conversation). Releases its key."""
        key = item.dedup_key()
        try:
            if item.kind == "scheduled":
                self.run_cycle(item.payload, "scheduled")
            elif item.kind == "conversation":
                goal = self._conversation_goal_by_id(item.payload)
                if goal:
                    self.run_cycle(goal, "conversation")
        except Exception:
            log.exception("Queued work cycle failed (kind=%s)", item.kind)
        finally:
            q.done(key)

    # ------------------------------------------------------------------
    # goal selection
    # ------------------------------------------------------------------

    def _pick_goal(self) -> tuple[str | None, str | None]:
        """Rotate over available goal sources: todos → research → interests → dream."""
        sources = ("todos", "research", "interests", "dream")
        for offset in range(len(sources)):
            source = sources[(self._source_cursor + offset) % len(sources)]
            goal_desc = getattr(self, f"_goal_from_{source}")()
            if goal_desc:
                self._source_cursor = (self._source_cursor + offset + 1) % len(sources)
                return goal_desc, source
        return None, None

    def _goal_from_conversations(self) -> str | None:
        """A pending conversation turn becomes a high-priority goal.

        A peer agent is blocked waiting on our reply, so this runs ahead of the
        normal source rotation (checked every tick, not interval-gated).
        """
        if not self._conversations:
            return None
        pending = [c for c in self._conversations.needs_attention(limit=5)
                   if c["attention"] == "your_turn"]
        if not pending:
            return None
        return self._conversation_goal(pending[0])

    def _conversation_goal_by_id(self, conversation_id) -> str | None:
        """Goal for a SPECIFIC conversation (queued path), if it's still our turn."""
        if not self._conversations:
            return None
        for c in self._conversations.needs_attention(limit=10):
            if c["id"] == conversation_id and c["attention"] == "your_turn":
                return self._conversation_goal(c)
        return None  # peer already got a reply, or it closed — nothing to do

    def _conversation_goal(self, c) -> str:
        hist = self._conversations.history(c["id"])
        transcript = "\n".join(
            f"  {t['turn_no']}. {t['from_agent']}: {t['message']}" for t in hist)
        topic = f" about {c['topic']}" if c["topic"] else ""
        return (
            f"You are in a conversation (#{c['id']}) with {c['last_from']}{topic} "
            f"and it is your turn (turn {c['turn_count']}/{c['max_turns']}). "
            f"The conversation so far:\n{transcript}\n\n"
            f"Reply using the talk_reply tool with conversation_id={c['id']}. "
            "Advance the discussion substantively; if it has reached a natural "
            "conclusion or the turn limit is close, set done=true to close it. "
            "Do any research or note-taking first: this session ends once your "
            "reply is sent. A peer agent is waiting on it — do not ignore it."
        )

    def _goal_from_todos(self) -> str | None:
        if not self._todos:
            return None
        listing = self._todos.list_todos("pending")
        if listing.startswith("No "):
            return None
        return (
            "Review your pending TODO list and make concrete progress on ONE "
            "item — pick the most urgent or most actionable:\n\n"
            f"{listing}\n\n"
            "Use your tools to actually do the work, not just plan it. "
            "Record what you did with todo_note, and call todo_done ONLY if "
            "the item is fully complete. Finish with a summary of what you "
            "accomplished."
        )

    def _goal_from_research(self) -> str | None:
        if not self._agenda:
            return None
        topic = self._agenda.get_next_topic()
        if not topic:
            return None
        goal_line = f" Goal: {topic['goal']}" if topic.get("goal") else ""
        self._pending_topic_id = topic["id"]
        return (
            f"Advance your research on '{topic['topic']}'.{goal_line}\n"
            "Search for sources, read at least one in depth with "
            "fetch_readable, and record concrete findings with journal_add "
            f"(tags: research,{topic['topic']}). Prefer new angles over "
            "repeating what your journal already covers — check with "
            "journal_search first. Finish with a summary of what is new."
        )

    def _goal_from_interests(self) -> str | None:
        interests = _parse_interests(self._soul)
        if not interests:
            return None
        topic = interests[self._interest_cursor % len(interests)]
        self._interest_cursor += 1
        return (
            f"Explore something new about one of your core interests: {topic}.\n"
            "Search, read at least one source in depth, and journal concrete "
            "findings (tags: research). Check journal_search first so you "
            "build on prior findings instead of repeating them. Finish with "
            "a summary of what is new."
        )

    def _goal_from_dream(self) -> str | None:
        """Dream/replay: sample two memories from disjoint topics and ask
        whether a meaningful connection exists between them."""
        pair = self._sample_disjoint_memories()
        if not pair:
            return None
        (tags_a, text_a), (tags_b, text_b) = pair
        return (
            "Memory replay: here are two unrelated memories from your "
            "long-term store.\n\n"
            f"Memory A (tags: {tags_a or 'none'}): {text_a}\n\n"
            f"Memory B (tags: {tags_b or 'none'}): {text_b}\n\n"
            "Consider whether there is a genuinely meaningful connection "
            "between them — a shared structure, a way one informs the other, "
            "or a question their combination raises. You may use recall or "
            "web_search to test a suspected connection. If you find a real "
            "one, record it with save_note (tags: association) and finish by "
            "stating it. If they are simply unrelated, say so and finish — "
            "'no connection' is a perfectly good outcome; never force one."
        )

    def _sample_disjoint_memories(self):
        """Pick two random episodes whose topic tags don't overlap."""
        store = getattr(self._memory, "store", None)
        if store is None:
            return None
        try:
            rows = store.conn.execute(
                "SELECT context, action, outcome, tags FROM episodes "
                "ORDER BY RANDOM() LIMIT 40"
            ).fetchall()
        except Exception:
            log.debug("Dream sampling failed", exc_info=True)
            return None
        candidates = []
        for context, action, outcome, tags_json in rows:
            text = (outcome or context or "").strip()
            if len(text) < 30:  # too thin to dream about
                continue
            try:
                tags = {str(t).lower() for t in json.loads(tags_json or "[]")}
            except (json.JSONDecodeError, TypeError):
                tags = set()
            topics = tags - TYPE_TAGS
            candidates.append((topics, ", ".join(sorted(topics)), text[:400]))
        for i, (topics_a, label_a, text_a) in enumerate(candidates):
            for topics_b, label_b, text_b in candidates[i + 1:]:
                if topics_a.isdisjoint(topics_b) and text_a != text_b:
                    return (label_a, text_a), (label_b, text_b)
        return None

    # ------------------------------------------------------------------
    # cycle execution
    # ------------------------------------------------------------------

    def run_cycle(self, goal_desc: str, source: str) -> str:
        """Run one bounded ReAct session. Returns the outcome summary."""
        log.info("Work cycle starting (source=%s): %.120s", source, goal_desc)
        if self._workspace is not None:
            self._workspace.publish("activity", f"{source}: {goal_desc[:100]}",
                                    source="work-cycle")
        context = SharedContext(goal=Goal(description=goal_desc))
        loop = ReactLoop(self._executor, self._reasoner,
                         max_iterations=self._max_iterations)
        result = loop.run(context)

        if result.success:
            outcome = "completed"
        elif result.reflection_triggered:
            outcome = f"stopped ({result.reflection_triggered.reason})"
        else:
            outcome = "hit iteration limit"
        summary = result.summary.strip() if result.summary else ""
        if not summary and context.observations:
            summary = f"last step: {context.observations[-1][:300]}"

        if source == "research" and getattr(self, "_pending_topic_id", None) is not None:
            self._agenda.increment_cycles(self._pending_topic_id)
            self._pending_topic_id = None

        if self._journal:
            self._journal.add_entry(
                f"[work-cycle/{source}] {outcome} after {result.iterations} "
                f"steps. {summary}",
                tags=f"work-cycle,{source}",
                author="agent",
            )
        log.info("Work cycle %s after %d steps (source=%s)",
                 outcome, result.iterations, source)
        if self._workspace is not None:
            self._workspace.note(f"{source} {outcome}: {summary[:160]}"
                                 if summary else f"{source} {outcome}",
                                 source="work-cycle")
            self._workspace.clear_slot("activity")  # cycle done — no longer busy
        if self._on_cycle:
            try:
                self._on_cycle(source, outcome, summary)
            except Exception:
                log.exception("on_cycle callback failed")
        return summary
