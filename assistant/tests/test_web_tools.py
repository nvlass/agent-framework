import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant import tools
from assistant.file_tools import FileTools

JOBS = {"jobCount": 40, "jobs": [{"id": i, "title": f"Engineer {i}", "text": "x\n\ny " * 100}
                                 for i in range(40)]}
PAGES = {
    "/jobs": ("application/json", json.dumps(JOBS)),
    "/page": ("text/html", "<h1>Hello</h1>" + "<p>word</p>" * 3000),
}


@pytest.fixture(scope="module")
def site():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, body = PAGES[self.path]
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


class FakeLLM:
    supports_reasoning_effort = False

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def call_raw(self, messages, **kwargs):
        self.prompts.append(messages[-1]["content"])
        reply = self.answer(len(self.prompts)) if callable(self.answer) else self.answer
        if isinstance(reply, Exception):
            raise reply
        text, reason = reply
        return {"choices": [{"message": {"content": text}, "finish_reason": reason}]}


def test_digest_never_cuts_a_json_record_in_half(site):
    llm = FakeLLM(("found", "stop"))
    tools._digest(f"{site}/jobs", "jobs?", llm)
    parts = [p for p in llm.prompts if "Part " in p]
    assert len(parts) > 1
    records = [json.loads(line) for p in parts for line in p.splitlines()
               if line.startswith('{"id"')]
    assert [r["id"] for r in records] == list(range(40))


def test_digest_says_when_output_was_cut_off():
    assert "INCOMPLETE" in tools._digest("short text", "q", FakeLLM(("| a | b", "length")))
    assert "INCOMPLETE" not in tools._digest("short text", "q", FakeLLM(("fine", "stop")))


def test_digest_reports_unread_parts():
    text = "\n\n".join("p" * 5000 for _ in range(3))
    flaky = FakeLLM(lambda n: RuntimeError("503") if n == 2 else ("NOTHING RELEVANT", "stop"))
    assert "1 of 3 section(s) could not be read" in tools._digest(text, "q", flaky)
    dead = tools._digest(text, "q", FakeLLM(RuntimeError("402")))
    assert "FAILED" in dead and "nothing in" not in dead


def test_digest_keeps_the_cap_note():
    text = "\n\n".join("p" * 5000 for _ in range(15))
    out = tools._digest(text, "q", FakeLLM(("NOTHING RELEVANT", "stop")))
    assert "exceeded the 12-chunk cap; the last 3 section(s) were not scanned" in out


def test_long_paragraph_is_split_between_words():
    text = "word " * 5000
    chunks = tools._chunk_text(text, 1000)
    assert all(len(c) <= 1000 and set(c.split()) == {"word"} for c in chunks)
    assert sum(len(c.split()) for c in chunks) == 5000


def test_fetch_can_be_continued(site):
    pytest.importorskip("html2text")
    full, _ = tools._fetch_full_text(f"{site}/page")
    first = tools._fetch_readable(f"{site}/page", 10_000)
    assert f"of {len(full):,}" in first
    start = int(first.rsplit("start=", 1)[1].split()[0])
    second = tools._fetch_readable(f"{site}/page", 10_000, start)
    assert first.split("\n\n[...")[0] + second.split("\n\n[...")[0] == full
    assert "Nothing there" in tools._fetch_readable(f"{site}/page", 10_000, 10**6)


def test_save_page(site, tmp_path):
    pytest.importorskip("html2text")
    files = FileTools(tmp_path)
    assert "Source: http" in tools._save_page(files, f"{site}/jobs", "feeds/jobs.json")
    assert json.loads((tmp_path / "feeds/jobs.json").read_text()) == JOBS
    tools._save_page(files, f"{site}/page", "page.md")
    assert (tmp_path / "page.md").read_text().startswith("# Hello")
    tools._save_page(files, f"{site}/page", "page.html", raw=True)
    assert (tmp_path / "page.html").read_text().startswith("<h1>")
    with pytest.raises(ValueError):
        tools._save_page(files, f"{site}/page", "../out.md")


def test_local_files_cannot_be_fetched(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    assert "only http" in tools._fetch_readable(secret.as_uri())
    with pytest.raises(ValueError, match="only http"):
        tools._save_page(FileTools(tmp_path), secret.as_uri(), "x.txt")
