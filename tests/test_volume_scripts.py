"""Unit tests for the volume/ entry scripts: failure reporting in run.py and partial-file cleanup in fetch_binance.py.
No network and no subprocesses: both are stubbed."""
import importlib.util
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"volume_{name}", ROOT / "volume" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def run():
    return load("run")


@pytest.fixture
def fetch():
    return load("fetch_binance")


def fake_subprocess(calls, fail=None, stderr=""):
    def _run(cmd, **kw):
        script = Path(cmd[1]).name
        calls.append(script)
        bad = fail is not None and script == fail
        return types.SimpleNamespace(returncode=3 if bad else 0, stderr=stderr if bad else "", stdout="")
    return _run


def setup_dirs(tmp_path, names):
    data = tmp_path / "data"
    data.mkdir()
    for n in names:
        (data / f"{n}.parquet").write_bytes(b"")
    return str(data), str(tmp_path / "out")


def test_last_line(run):
    assert run.last_line("Traceback...\nValueError: boom\n", 1) == "ValueError: boom"
    assert run.last_line("", 3) == "exit code 3"
    assert run.last_line("  \n", 2) == "exit code 2"
    assert run.last_line(None, -9) == "exit code -9"


def test_run_all_ok_exits_zero(run, tmp_path, monkeypatch, capsys):
    calls = []
    data, out = setup_dirs(tmp_path, ["nq", "spy", "spyfwd"])
    monkeypatch.setattr(run.subprocess, "run", fake_subprocess(calls))
    monkeypatch.setattr(run.sys, "argv", ["run.py", data, out])
    assert run.main() == 0
    assert "analyze3.py" in calls
    assert "RESULTS_ROUND3.md: ok" in capsys.readouterr().out


def test_run_failed_step_with_empty_stderr_exits_nonzero(run, tmp_path, monkeypatch, capsys):
    calls = []
    data, out = setup_dirs(tmp_path, ["nq", "spy", "spyfwd"])
    monkeypatch.setattr(run.subprocess, "run", fake_subprocess(calls, fail="analyze2.py", stderr=""))
    monkeypatch.setattr(run.sys, "argv", ["run.py", data, out])
    assert run.main() == 1
    printed = capsys.readouterr().out
    assert "RESULTS_ROUND2.md: failed: exit code 3" in printed
    assert "RESULTS_ROUND5.md: ok" in printed          # later rounds still run
    assert calls[-1] == "lit.py"


def test_run_failed_step_reports_last_stderr_line(run, tmp_path, monkeypatch, capsys):
    data, out = setup_dirs(tmp_path, ["nq"])
    monkeypatch.setattr(run.subprocess, "run", fake_subprocess([], fail="lit.py", stderr="Traceback\nKeyError: 'x'\n"))
    monkeypatch.setattr(run.sys, "argv", ["run.py", data, out])
    assert run.main() == 1
    assert "RESULTS_ROUND5.md: failed: KeyError: 'x'" in capsys.readouterr().out


def test_run_skips_round3_without_forward_files(run, tmp_path, monkeypatch, capsys):
    calls = []
    data, out = setup_dirs(tmp_path, ["nq", "spy"])
    monkeypatch.setattr(run.subprocess, "run", fake_subprocess(calls))
    monkeypatch.setattr(run.sys, "argv", ["run.py", data, out])
    assert run.main() == 0
    assert "analyze3.py" not in calls
    assert "RESULTS_ROUND3.md: skipped" in capsys.readouterr().out


class _Resp:
    def __init__(self, body=None, exc=None):
        self.body, self.exc = body, exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        if self.exc:
            raise self.exc
        return self.body


def test_fetch_get_writes_file_and_leaves_no_part(fetch, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda url, timeout=None: _Resp(b"zipbytes"))
    path = tmp_path / "x.zip"
    assert fetch.get("https://example.invalid/x.zip", str(path)) is True
    assert path.read_bytes() == b"zipbytes"
    assert not (tmp_path / "x.zip.part").exists()


def test_fetch_get_removes_part_when_download_breaks(fetch, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda url, timeout=None: _Resp(exc=ConnectionResetError("reset")))
    path = tmp_path / "x.zip"
    assert fetch.get("https://example.invalid/x.zip", str(path)) is False
    assert list(tmp_path.iterdir()) == []


def test_fetch_get_skips_existing_file(fetch, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not download")
    monkeypatch.setattr(fetch.urllib.request, "urlopen", boom)
    path = tmp_path / "x.zip"
    path.write_bytes(b"old")
    assert fetch.get("https://example.invalid/x.zip", str(path)) is True
    assert path.read_bytes() == b"old"
