import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_tools.core.executor import ToolExecutor
from agent_tools.core.registry import ToolRegistry

from assistant.commands import build_command_tools


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "bin" / "publish"
    path.parent.mkdir()
    path.write_text('#!/bin/sh\n[ "$1" = case13 ] && { echo "no ending" >&2; exit 1; }\n'
                    'echo "got $1 key=$FIREWORKS_API_KEY"\n')
    path.chmod(0o755)
    (tmp_path / "work").mkdir()
    return path


def config(tmp_path, run, **spec):
    spec = {"description": "Publish", "run": run,
            "parameters": {"case": {"pattern": "case[0-9]{2}"}}, **spec}
    return {"work_dir": str(tmp_path / "work"), "commands": {"publish": spec}}


def call(cfg, **kwargs):
    registry = ToolRegistry()
    for tool in build_command_tools(cfg):
        registry.register(tool)
    executor = ToolExecutor(registry, permission_checker=lambda _: True)
    return executor.execute("publish", **kwargs)


def test_runs_with_the_value_but_without_secrets(tmp_path, script, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "secret")
    result = call(config(tmp_path, [str(script), "{case}"]), case="case01")
    assert result.success and result.output == "got case01 key="


@pytest.mark.parametrize("value", ["--delete", "case01 x", "case01\n", "../case01", "", "case1"])
def test_values_must_match_entirely(tmp_path, script, value):
    result = call(config(tmp_path, [str(script), "{case}"]), case=value)
    assert not result.success and "must match" in result.error


def test_failure_is_reported_with_its_reason(tmp_path, script):
    result = call(config(tmp_path, [str(script), "{case}"]), case="case13")
    assert not result.success and "no ending" in result.error


def test_choices_and_daily_limit(tmp_path, script):
    cfg = config(tmp_path, [str(script), "{case}"], max_per_day=1,
                 parameters={"case": {"choices": ["case01", "case02"]}})
    tool = build_command_tools(cfg)[0]
    assert tool.to_schema()["parameters"]["properties"]["case"]["enum"] == ["case01", "case02"]
    with pytest.raises(ValueError):
        tool.execute(case="case03")
    assert "case01" in tool.execute(case="case01")
    with pytest.raises(RuntimeError, match="Daily limit"):
        tool.execute(case="case02")


def test_script_the_agent_could_rewrite_is_refused(tmp_path, script):
    inside = tmp_path / "work" / "publish"
    inside.write_text("#!/bin/sh\n")
    inside.chmod(0o755)
    link = tmp_path / "bin" / "link"
    link.symlink_to(inside)
    for run in ([str(inside), "{case}"], [str(link), "{case}"], ["sh", str(inside), "{case}"]):
        with pytest.raises(ValueError, match="the agent can change it"):
            build_command_tools(config(tmp_path, run))
    # Data in the work directory is fine, it is only the code that has to be fixed.
    assert build_command_tools(config(tmp_path, [str(script), str(tmp_path / "work"), "{case}"]))


@pytest.mark.parametrize("change, problem", [
    ({"run": "publish {case}"}, "must be a list"),
    ({"run": ["/nowhere/publish", "{case}"]}, "not an executable"),
    ({"run": ["echo", "--case={case}"]}, "whole argument"),
    ({"run": ["echo"]}, "not used"),
    ({"run": ["echo", "{case}", "{other}"]}, "undeclared"),
    ({"run": ["{case}"]}, "program itself"),
    ({"parameters": {"case": {"description": "x"}}}, "needs a pattern"),
    ({"description": ""}, "description is required"),
    ({"max_perday": 3}, "unknown setting"),
])
def test_mistakes_show_at_startup(tmp_path, change, problem):
    cfg = config(tmp_path, ["echo", "{case}"])
    cfg["commands"]["publish"].update(change)
    with pytest.raises(ValueError, match=problem):
        build_command_tools(cfg)


def test_no_commands_by_default():
    assert build_command_tools({}) == []
