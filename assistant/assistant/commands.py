"""Tools defined in the YAML config: fixed commands with checked parameters.

The config fixes the program and its arguments. The agent can only fill in the
declared {slots}, and every value must match a pattern or a list of choices.
Commands run without a shell and without the assistant's environment.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

from agent_tools.core.definition import ToolDefinition, ToolParameter
from agent_tools.tools.shell import create_command_tool

_MAX_OUTPUT_CHARS = 10_000
_INTERPRETERS = re.compile(r"(python|pypy|node|ruby|perl|php|lua|bash|dash|zsh|ksh|fish|sh|env)[\d.]*$")
_KNOWN_KEYS = {"description", "run", "parameters", "timeout", "max_per_day"}


def build_command_tools(cfg: dict) -> list[ToolDefinition]:
    """Build one tool per entry of the ``commands:`` section.

    Raises ValueError for anything unsafe or misspelt, so that a mistake shows at
    startup and not when the agent first needs the tool.
    """
    writable = [Path(d).expanduser().resolve() for d in
                (cfg.get("work_dir"), (cfg.get("sandbox") or {}).get("work_dir")) if d]
    return [_build(name, spec or {}, writable)
            for name, spec in (cfg.get("commands") or {}).items()]


def _build(name: str, spec: dict, writable: list[Path]) -> ToolDefinition:
    def check(ok, problem: str) -> None:
        if not ok:
            raise ValueError(f"commands.{name}: {problem}")

    check(re.fullmatch(r"[a-zA-Z_]\w{0,63}", str(name)), "use letters, digits and _ in the name")
    unknown = set(spec) - _KNOWN_KEYS
    check(not unknown, f"unknown setting(s): {', '.join(sorted(unknown))}")
    run = spec.get("run")
    check(isinstance(run, list) and run, "run must be a list, e.g. [/path/to/script, \"{case}\"]")
    run = [str(part) for part in run]
    check(spec.get("description"), "a description is required; it is how the agent knows the tool")

    slots = {m[1] for part in run if (m := re.fullmatch(r"\{(\w+)\}", part))}
    check("{" not in run[0], "the program itself can't be a parameter")
    stray = [part for part in run if re.search(r"\{\w+\}", part) and part[1:-1] not in slots]
    check(not stray, f"a parameter must be a whole argument, not part of one: {stray}")

    run[0] = _find_program(run[0], check)
    _check_not_writable(run, writable, check)

    parameters, patterns = [], {}
    for pname, p in (spec.get("parameters") or {}).items():
        p = p or {}
        check(p.get("pattern") or p.get("choices"),
              f"parameter {pname} needs a pattern or choices")
        check(pname in slots, f"parameter {pname} is not used in run")
        if p.get("pattern"):
            patterns[pname] = re.compile(str(p["pattern"]))
        choices = [str(c) for c in p["choices"]] if p.get("choices") else None
        parameters.append(ToolParameter(pname, "string", str(p.get("description", pname)),
                                        enum=choices))
    missing = slots - {p.name for p in parameters}
    check(not missing, f"undeclared parameter(s) in run: {', '.join(sorted(missing))}")

    timeout = int(spec.get("timeout", 60))
    limit = int(spec.get("max_per_day", 0))
    tool = create_command_tool(name, run, parameters, str(spec["description"]).strip(),
                               timeout_seconds=timeout, env=_clean_env())
    command, calls = tool.execute, {"day": None, "count": 0}

    def execute(**kwargs) -> str:
        for param in parameters:
            value = str(kwargs.get(param.name, ""))
            pattern = patterns.get(param.name)
            if pattern and not pattern.fullmatch(value):
                raise ValueError(f"{param.name} must match {pattern.pattern} (got {value!r})")
            if param.enum and value not in param.enum:
                raise ValueError(f"{param.name} must be one of {param.enum} (got {value!r})")
        if calls["day"] != date.today():
            calls.update(day=date.today(), count=0)
        if limit and calls["count"] >= limit:
            raise RuntimeError(f"Daily limit reached ({limit} per day).")
        calls["count"] += 1
        try:
            out = command(**kwargs).strip()
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Timed out after {timeout}s.") from None
        if len(out) > _MAX_OUTPUT_CHARS:
            out = f"{out[:_MAX_OUTPUT_CHARS]}\n[... output cut: {len(out):,} characters in all ...]"
        return out or "Done (no output)."

    tool.execute = execute
    return tool


def _find_program(program: str, check) -> str:
    if "/" in program:
        path = Path(program).expanduser().resolve()
        check(path.is_file() and os.access(path, os.X_OK), f"not an executable file: {path}")
        return str(path)
    found = shutil.which(program)
    check(found, f"program not found: {program}")
    return found


def _check_not_writable(run: list[str], writable: list[Path], check) -> None:
    """A script the agent can rewrite is not a fixed command."""
    code = [run[0]]
    if _INTERPRETERS.match(Path(run[0]).name):
        code += [arg for arg in run[1:] if Path(arg).expanduser().is_file()]
    for item in code:
        path = Path(item).expanduser().resolve()
        inside = [str(d) for d in writable if path.is_relative_to(d)]
        check(not inside, f"{path} is inside {', '.join(inside)}, where the agent can change it")


def _clean_env() -> dict[str, str]:
    """No API keys or other secrets for commands."""
    return {k: v for k, v in os.environ.items()
            if k in ("PATH", "HOME", "LANG", "TZ") or k.startswith("LC_")}
