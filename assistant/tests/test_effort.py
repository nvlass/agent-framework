import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant import config, tools, work_cycle
from assistant.conversation import ConversationBuffer
from assistant.file_tools import FileTools


def _load(tmp_path, text):
    path = tmp_path / "a.yaml"
    path.write_text(text)
    return config.load_config(str(path))


def test_unset_changes_nothing(tmp_path):
    cfg = _load(tmp_path, "max_chars: 32000\nwork_cycle: {interval: 60}\n")
    assert cfg == {"max_chars": 32000, "work_cycle": {"interval": 60}}
    assert config.effort_guidance(cfg) == ""


def test_levels_never_shrink():
    for key, row in config.EFFORT_LEVELS.items():
        assert len(row) == 4
        if key != "reasoning_effort":
            assert list(row) == sorted(row), key


def test_level_fills_in_limits(tmp_path):
    cfg = _load(tmp_path, "effort: High\nwork_cycle: {interval: 60}\n")
    assert cfg["max_chars"] == 600_000
    assert cfg["work_cycle"] == {"interval": 60, "max_iterations": 25}
    assert "reasoning_effort" not in cfg
    assert "25 steps" in config.effort_guidance(cfg)
    assert _load(tmp_path, "effort: ultra\n")["reasoning_effort"] == "max"
    assert config.effort_guidance(_load(tmp_path, "effort: low\n")) == ""


def test_own_settings_win_and_are_reported(tmp_path, capsys):
    cfg = _load(tmp_path, "effort: high\nmax_chars: 32000\n"
                          "work_cycle: {interval: 60, max_iterations: 8}\n")
    assert cfg["max_chars"] == 32000 and cfg["work_cycle"]["max_iterations"] == 8
    err = capsys.readouterr().err
    assert "max_chars: 32000" in err and "max_iterations: 8" in err


def test_unknown_level_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        _load(tmp_path, "effort: extreme\n")


def test_ignored_for_local_models(tmp_path):
    cfg = _load(tmp_path, "effort: ultra\nmodel: llamacpp:7788\n")
    assert cfg == {"model": "llamacpp:7788"}


def test_per_task_models_get_the_limits(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "k")
    router = config.build_router(
        {"models": {"curiosity": "accounts/fireworks/models/x"},
         "max_output_tokens": 32_768, "request_timeout": 600, "reasoning_effort": "max"}, None)
    llm = router.for_task("curiosity")
    assert (llm._max_tokens, llm._timeout, llm.reasoning_effort) == (32_768, 600, "max")


def test_guidance_and_full_soul_reach_the_prompts():
    buf = ConversationBuffer()
    buf.set_guidance("GUIDE")
    buf.add_user("hi")
    assert "GUIDE" in buf.messages_for_llm("SOUL")[0]["content"]
    soul = "x" * 5000 + "END"
    assert "END" not in work_cycle.LLMReasoner(None, soul)._system
    full = work_cycle.LLMReasoner(None, soul, guidance="GUIDE", soul_chars=50_000)._system
    assert "END" in full and "GUIDE" in full


def test_read_limits(tmp_path, monkeypatch):
    (tmp_path / "f.txt").write_text("line\n" * 8000)
    assert "NOT the whole file" in FileTools(tmp_path).read_file("f.txt")
    assert "NOT the whole file" not in FileTools(tmp_path, 60_000).read_file("f.txt")
    monkeypatch.setattr(tools, "_fetch_full_text", lambda url: ("y" * 30_000, None))
    assert "truncated" in tools._fetch_readable("u")
    assert "truncated" not in tools._fetch_readable("u", 60_000)


def test_pdf_text_is_not_cut_before_digest(monkeypatch):
    fake = SimpleNamespace(extract_text=lambda f: "z" * 30_000)
    monkeypatch.setitem(sys.modules, "pdfminer", SimpleNamespace(high_level=fake))
    monkeypatch.setitem(sys.modules, "pdfminer.high_level", fake)
    assert len(tools._extract_pdf_text(b"")) == 30_000
