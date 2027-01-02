import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assistant import sandbox


def mounts(cmd):
    """(kind, destination) of each mount, in the order bwrap applies them."""
    out = []
    for i, arg in enumerate(cmd[:cmd.index("--")]):
        if arg in ("--bind", "--ro-bind", "--ro-bind-try"):
            out.append((arg, Path(cmd[i + 2])))
        elif arg == "--tmpfs":
            out.append((arg, Path(cmd[i + 1])))
    return out


@pytest.mark.parametrize("work_dir", ["/home/ada/work", "/root/work", "/tmp/work", "/srv/work"])
def test_work_dir_is_not_hidden_by_a_later_mount(work_dir):
    work = Path(work_dir)
    cmd = sandbox._bwrap_cmd(work, f"{work_dir}/run.py")
    covering = [kind for kind, dest in mounts(cmd) if dest == work or dest in work.parents]
    assert covering[-1] == "--bind"
    assert cmd[cmd.index("--chdir") + 1] == work_dir


def test_secrets_are_not_passed_on(tmp_path, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "secret")
    monkeypatch.setattr(sandbox, "_resolve_backend", lambda *a: "bwrap")
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    assert sandbox.run_python("print(1)", tmp_path)["stdout"] == "ok"
    assert "FIREWORKS_API_KEY" not in seen and "PATH" in seen


@pytest.mark.skipif(not sandbox.bwrap_available(), reason="needs bubblewrap (Linux)")
def test_real_bwrap_runs_a_script_and_its_subprocess():
    import tempfile
    with tempfile.TemporaryDirectory(dir=Path.home()) as work:
        Path(work, "child.py").write_text("print('child ran')")
        result = sandbox.run_python(
            "import subprocess, sys; subprocess.run([sys.executable, 'child.py'], check=True)",
            work, backend="bwrap")
    assert "child ran" in result["stdout"], result
