import asyncio
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PROMPT = "First line\n\n- second [bold]\n- third"


def run_tui(monkeypatch, steps):
    pytest.importorskip("textual")
    import tui
    monkeypatch.setattr(tui.AssistantApp, "_agent_loop", lambda self: None)

    async def session():
        app = tui.AssistantApp({})
        async with app.run_test(size=(100, 40)) as pilot:
            await steps(app, pilot)
            await pilot.pause()
            sent = []
            while not app._input_queue.empty():
                sent.append(app._input_queue.get())
            return sent
    return asyncio.run(session())


def test_tui_paste_is_one_message(monkeypatch):
    from textual import events

    async def steps(app, pilot):
        box = app.query_one("#input-bar")
        app.post_message(events.Paste(PROMPT))  # where the terminal delivers it
        await pilot.pause()
        assert box.size.height >= 4, "the box grows with its text"
        await pilot.press("enter")
        await pilot.pause()
        assert box.text == ""

    assert run_tui(monkeypatch, steps) == [PROMPT]


def test_tui_enter_sends_and_ctrl_j_breaks_the_line(monkeypatch):
    async def steps(app, pilot):
        await pilot.press("a", "ctrl+j", "b", "enter", "enter", "c", "enter")

    assert run_tui(monkeypatch, steps) == ["a\nb", "c"]


@pytest.fixture
def terminal(monkeypatch):
    pty = pytest.importorskip("pty")
    import main
    master, slave = pty.openpty()
    stdin = os.fdopen(slave, "r")
    monkeypatch.setattr(sys, "stdin", stdin)
    yield main, lambda text: os.write(master, text.encode())
    stdin.close()
    os.close(master)


def test_console_typed_line_is_sent_at_once(terminal):
    main, type_ = terminal
    type_("hello\n")
    assert main._input("You: ", timeout=2) == "hello"


@pytest.mark.parametrize("ending, enters", [("", 2), ("\n", 1)])
def test_console_paste_is_one_message(terminal, ending, enters):
    main, type_ = terminal

    def user():
        type_(PROMPT + ending)
        for _ in range(enters):
            time.sleep(0.4)
            type_("\n")

    thread = threading.Thread(target=user)
    thread.start()
    assert main._input("You: ", timeout=2) == PROMPT
    thread.join()
