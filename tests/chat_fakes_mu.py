"""Helpers for the chat model/usage tests: fake agent CLIs as scripts on PATH, fixtures."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data" / "chat"


def fixture_text(name: str) -> str:
    return (DATA / name).read_text(encoding="utf-8")


def fixture_json(name: str) -> Any:
    return json.loads(fixture_text(name))


def fake_cli(bin_dir: Path, name: str, body: str) -> Path:
    """Write an executable python script `name` into `bin_dir` (a PATH entry)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text(f"#!{sys.executable}\nimport json, sys\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    __import__("conftest")._EXTRA_FAKE_DIRS.add(bin_dir)  # the guard of conftest.py lets it run
    return path


def only_path(monkeypatch: Any, *dirs: Path) -> None:
    """PATH holds only `dirs`: the real claude/codex/agy of the machine are invisible."""
    monkeypatch.setenv("PATH", ":".join(str(d) for d in dirs))
