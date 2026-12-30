# agent-patterns

Reusable agent execution patterns — the loop layer that wires thinking (agent-mind) to acting (agent-tools).

## Status

**Phase:** Phase 2 (composite patterns)
**Location:** `./patterns/`

## Overview

agent-patterns owns the *execution* side. agent-mind owns the *cognitive* side.
The planner thinks, the executor acts.

**Core components:**
- **EventBus** — sync pub/sub for mind↔patterns communication
- **SharedContext** — mutable state shared between mind and pattern layers
- **PlanExecutor** — runs Plan steps via ToolExecutor with DAG scheduling
- **ReactLoop** — Reason → Act → Observe → Repeat
- **PlanAndExecute** — creates plan via PlannerInterface, executes via PlanExecutor, replans on failure
- **ReflexionLoop** — runs an inner pattern, reflects on failure, retries with the reflection

## Architecture

```
agent_patterns/
├── events/
│   ├── __init__.py
│   └── types.py        # Event dataclasses + EventBus
├── base.py              # Pattern ABC + PatternResult
├── context.py           # SharedContext
├── executor.py          # PlanExecutor
├── plan_and_execute.py  # PlanAndExecute (plan → execute → replan)
├── react.py             # ReAct loop + ReasonerInterface
└── reflexion.py         # ReflexionLoop (attempt → reflect → retry)
```

## Event Types

**Patterns → Mind (observation):**
- `ActionCompleted(action, result, classification)`
- `StepFailed(step_id, reason)`
- `Stuck(attempts, last_actions)`
- `PatternComplete(goal_id, success, summary)`

**Mind → Patterns (control):**
- `Reflect(trigger)` — pause for reflection
- `Replan(reason)` — request new plan
- `Abort(reason)` — stop execution

## Development Phases

### Phase 1: Foundation ✅
- [x] Event system (types + EventBus)
- [x] SharedContext
- [x] PlanExecutor (DAG scheduling, monitor, events)
- [x] ReactLoop (reason→act→observe, MockReasoner)

### Phase 2: Composite Patterns (one left)
- [x] Plan-and-Execute (planner + executor + replan on failure)
- [x] Reflexion (reflections live for one run; not saved to memory)
- [ ] Goal-Oriented pattern

**Deferred for Plan-and-Execute:**
- Replan-tail: keep completed steps, revise only remaining from failure point
- Retry-step: retry a single failed step with backoff or different args
- Step-as-Pattern: failing step gets expanded into a sub-pattern (needs `pattern: Pattern` on PlanStep)

### Phase 3: Pattern Selection
- [ ] Heuristic-based pattern selection
- [ ] Learned pattern selection

### Future: Composability
- [x] Pattern nesting (ReflexionLoop wraps any inner Pattern)
- [ ] Pattern combinators

---

## Running Tests

```bash
cd patterns && python -m pytest tests/ -v
```

---

**Last Updated:** 2026-12-30
**Status:** ReAct, Plan-and-Execute and Reflexion done; goal-oriented pattern open — 97 tests
**Developers:** Nikos & Claude
