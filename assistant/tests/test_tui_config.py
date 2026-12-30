import os
import sys

import pytest

pytest.importorskip("textual")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tui


def test_every_yaml_setting_reaches_the_app(tmp_path, monkeypatch):
    config = tmp_path / "agent.yaml"
    config.write_text("meta_mind: true\nmodels: {compaction: m}\nsome_new_key: 1\nmax_chars: 5\n")
    received = {}

    class FakeApp:
        def __init__(self, cfg):
            received.update(cfg)

        def run(self):
            pass

    monkeypatch.setattr(tui, "AssistantApp", FakeApp)
    monkeypatch.setattr(sys, "argv", ["tui.py", "--config", str(config), "--max-chars", "7"])
    tui.main()
    assert received["meta_mind"] is True
    assert received["models"] == {"compaction": "m"}
    assert received["some_new_key"] == 1
    assert received["max_chars"] == 7
