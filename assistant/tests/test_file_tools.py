import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant.file_tools import _KEEP_BACKUPS, FileTools


@pytest.fixture
def files(tmp_path):
    return FileTools(tmp_path / "work")


def _text(files, path):
    return (files.work_dir / path).read_bytes().decode()


def test_edit_keeps_text_beyond_the_read_limit(files):
    body = "".join(f"line {i} padding padding\n" for i in range(3000))
    files.write_file("long.md", body)
    assert "NOT the whole file" in files.read_file("long.md")
    files.edit_file("long.md", "line 2 padding", "line two padding")
    assert _text(files, "long.md") == body.replace("line 2 padding", "line two padding", 1)


def test_long_file_can_be_read_completely(files):
    lines = [f"row {i} {'x' * 40}" for i in range(2000)]
    files.write_file("long.md", "\n".join(lines))
    seen, start = [], 1
    while True:
        chunk = files.read_file("long.md", start_line=start)
        body, _, footer = chunk.rpartition("\n\n[Lines ")
        seen += body.splitlines()
        if "continue with start_line=" not in footer:
            break
        start = int(footer.split("start_line=")[1].split(".")[0])
    assert seen == lines


def test_short_file_reads_back_unchanged(files):
    files.write_file("a.md", "one\ntwo\n")
    assert files.read_file("a.md") == "one\ntwo\n"
    assert files.read_file("a.md", start_line=2).startswith("two\n")
    files.write_file("empty.md", "")
    assert files.read_file("empty.md") == ""


@pytest.mark.parametrize("old, message", [
    ("missing", "not found"), ("a", "appears 2 times"), ("", "empty")])
def test_bad_edits_raise_and_change_nothing(files, old, message):
    files.write_file("f.md", "a b a")
    with pytest.raises(ValueError, match=message):
        files.edit_file("f.md", old, "z")
    assert _text(files, "f.md") == "a b a"


def test_replace_all_and_crlf(files):
    files.write_file("f.md", "a b a")
    files.edit_file("f.md", "a", "z", replace_all=True)
    assert _text(files, "f.md") == "z b z"
    files.write_file("dos.txt", "one\r\ntwo\r\nthree")
    files.edit_file("dos.txt", "one\ntwo", "1\n2")
    assert _text(files, "dos.txt") == "1\r\n2\r\nthree"


def test_restore_undoes_and_redoes(files):
    files.write_file("sub/f.md", "good")
    files.write_file("sub/f.md", "bad")
    files.restore_file("sub/f.md")
    assert _text(files, "sub/f.md") == "good"
    files.restore_file("sub/f.md")
    assert _text(files, "sub/f.md") == "bad"
    with pytest.raises(ValueError, match="No earlier version"):
        files.restore_file("other.md")


def test_backups_are_limited_and_hidden(files):
    for i in range(_KEEP_BACKUPS + 4):
        files.write_file("f.md", f"version {i}")
    assert len(list((files.work_dir / ".backups" / "f.md").iterdir())) == _KEEP_BACKUPS
    assert ".backups" not in files.list_files()
    assert "version 3" not in files.search_files("version")
    with pytest.raises(ValueError, match="restore_file"):
        files.write_file(".backups/f.md/x", "tamper")


def test_search(files, tmp_path):
    files.write_file("a.md", "Alpha\nthe TRUTH is out there")
    files.write_file("sub/b.md", "no truth here")
    (files.work_dir / "bin").write_bytes(b"truth\0")
    (tmp_path / "secret.txt").write_text("truth outside")
    (files.work_dir / "link.txt").symlink_to(tmp_path / "secret.txt")
    found = files.search_files("truth")
    assert "a.md:2: the TRUTH is out there" in found
    assert "sub/b.md:1:" in found
    assert "outside" not in found
    assert "1 binary" in found
    assert "No matches" in files.search_files("Alpha", "sub")


@pytest.mark.parametrize("path", ["/etc/passwd", "../x"])
def test_paths_stay_inside_work_dir(files, path):
    for call in (lambda: files.read_file(path), lambda: files.edit_file(path, "a", "b"),
                 lambda: files.search_files("a", path), lambda: files.restore_file(path)):
        with pytest.raises(ValueError):
            call()
