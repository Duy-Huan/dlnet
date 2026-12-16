"""The shared fakes of tests/conftest.py (v2.9.0 item 7): no test reaches a real podman, dnf, gh,
claude, codex or agy, or a real HTTP service; every call is recorded for the assertions."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import urllib.error
import urllib.request

import pytest

EXTERNAL = ("podman", "docker", "dnf", "gh", "claude", "codex", "agy")


@pytest.fixture
def planted():
    """An executable of that name on PATH that is NOT one of the fakes (a stand-in for a real one).
    It lives outside the temp dir: scripts under the temp dir count as test stand-ins (chat tests)."""
    import shutil
    import tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp(dir=Path(__file__).parent, prefix=".real_"))

    def make(name):
        exe = d / name
        exe.write_text("#!/bin/sh\necho REAL\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        return d

    yield make
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("name", EXTERNAL)
def test_a_real_external_binary_is_never_started(planted, monkeypatch, name):
    monkeypatch.setenv("PATH", f"{planted(name)}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(FileNotFoundError, match=name):
        subprocess.run([name, "--version"], capture_output=True, check=False)


def test_a_path_to_a_real_external_binary_is_refused_too(planted):
    exe = planted("gh") / "gh"
    with pytest.raises(FileNotFoundError):
        subprocess.Popen([str(exe)])


def test_other_programs_still_run():
    r = subprocess.run(["sh", "-c", "echo ok"], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "ok"


@pytest.mark.parametrize("name", EXTERNAL)
def test_fake_bins_record_the_arguments_and_answer_as_scripted(fake_bins, name):
    fake_bins.script(name, stdout=f"{name} 9.9\n", stderr="warn\n", code=3)
    r = subprocess.run([name, "--version", "x y"], capture_output=True, text=True, check=False)
    assert (r.stdout, r.stderr, r.returncode) == (f"{name} 9.9\n", "warn\n", 3)
    assert fake_bins.calls(name) == [["--version", "x y"]]


def test_fake_bins_default_to_success_without_output(fake_bins):
    r = subprocess.run(["podman", "ps"], capture_output=True, text=True, check=True)
    assert r.stdout == "" and fake_bins.calls("podman") == [["ps"]]
    assert fake_bins.calls("gh") == []  # never called


def test_fake_bins_read_stdin_and_answer_by_arguments(fake_bins):
    fake_bins.script("claude", stdout="plain\n")
    fake_bins.script("claude", args=["--json"], stdout=json.dumps({"ok": True}))
    r = subprocess.run(
        ["claude", "--json"], input="hello", capture_output=True, text=True, check=False
    )
    assert json.loads(r.stdout) == {"ok": True}
    assert (
        subprocess.run(["claude"], capture_output=True, text=True, check=False).stdout == "plain\n"
    )
    assert fake_bins.stdin("claude") == ["hello", ""]


def test_a_fake_http_service_answers_and_records(fake_http):
    fake_http.route("GET", "/v1/ping", {"pong": 1})
    fake_http.route("POST", "/v1/echo", {"said": "hi"}, status=201)
    with urllib.request.urlopen(f"{fake_http.url}/v1/ping", timeout=5) as r:
        assert json.loads(r.read()) == {"pong": 1}
    req = urllib.request.Request(f"{fake_http.url}/v1/echo", b'{"a": 1}', {"X-K": "v"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 201 and json.loads(r.read()) == {"said": "hi"}
    assert [(m, p) for m, p, *_ in fake_http.requests] == [
        ("GET", "/v1/ping"),
        ("POST", "/v1/echo"),
    ]
    assert fake_http.requests[1][2] == b'{"a": 1}' and fake_http.requests[1][3]["X-K"] == "v"


def test_a_fake_http_service_answers_404_for_an_unknown_route(fake_http):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"{fake_http.url}/nope", timeout=5)
    assert e.value.code == 404
