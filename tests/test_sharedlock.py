"""`dlnet/sharedlock.py`: one writer over the threads and the processes on a workspace (BUG-072)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from dlnet import service, sharedlock, study, sweep


def _other_process(path):
    """Another process that holds the lock until its stdin is closed."""
    code = (
        "import sys\nfrom dlnet.sharedlock import SharedLock\n"
        f"with SharedLock({str(path)!r}, 'x'):\n    print('held', flush=True)\n    sys.stdin.read()\n"
    )
    p = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert p.stdout.readline().strip() == b"held"
    return p


def test_it_is_re_entrant_and_waits_for_another_process(tmp_path):
    path = tmp_path / "jobs" / ".x.lock"
    lock = sharedlock.SharedLock(path, "the list", wait=0.2)
    with lock, lock:
        pass
    other = _other_process(path)
    try:
        with pytest.raises(sharedlock.Busy, match="the list is busy"), lock:
            raise AssertionError("not reached")
    finally:
        other.communicate()
    with lock:  # the other process has ended: free, and the failed try left nothing locked
        pass


def test_the_threads_of_one_process_take_turns(tmp_path):
    lock = sharedlock.SharedLock(tmp_path / ".x.lock", "x", wait=5)
    inside, most = [], []

    def work():
        with lock:
            inside.append(1)
            most.append(len(inside))
            inside.pop()

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == [1] * 8


def test_a_folder_that_cannot_be_made_leaves_nothing_locked(tmp_path):
    (tmp_path / "file").write_text("x")
    lock = sharedlock.SharedLock(tmp_path / "file" / ".x.lock", "x")
    for _ in range(2):
        with pytest.raises(OSError), lock:
            raise AssertionError("not reached")


def test_a_reader_gets_the_stored_state_while_another_server_works(tmp_path):
    trials = SimpleNamespace(ws=service.Workspace(tmp_path))
    sid = "sw-261225-000000-abcd"
    for folder, name in ((f"sweeps/{sid}", "sweep.json"), ("studies/st", "state.json")):
        (tmp_path / folder).mkdir(parents=True)
        stored = {"id": folder.split("/")[-1], "status": "running", "items": ["kept"]}
        (tmp_path / folder / name).write_text(json.dumps(stored))
    for server, record in ((sweep.Sweeps(trials), sid), (study.Studies(trials), "st")):
        server.lock.wait = 0.1
        other = _other_process(server.lock.path)
        try:
            assert server.advance(record) == {"id": record, "status": "running", "items": ["kept"]}
        finally:
            other.communicate()
