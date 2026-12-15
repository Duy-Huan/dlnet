"""The repository is English only: no tracked text file contains Vietnamese (diacritics)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIETNAMESE = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.IGNORECASE
)
TEXT = {".py", ".md", ".js", ".html", ".css", ".json", ".yml", ".yaml", ".toml", ".txt", ".sh",
        ".ps1", ".spec", ".iss", ".container", ".volume", ".cfg", ".svg", ".tex"}  # fmt: skip
# third-party code and papers, user data and generated example outputs are not ours to translate
SKIP = (
    "ref/",
    "papers/",
    "examples/",
    "tests/test_english_only.py",
    "tests/test_ui.py",
)  # these two hold the pattern itself


def _tracked() -> list[Path]:
    """The tracked files; when git cannot answer (a sibling worktree is changing the shared .git),
    every file outside .git and the usual build folders."""
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False)
    if r.returncode == 0:
        names = r.stdout.splitlines()
    else:  # pragma: no cover - only when git is briefly unavailable
        names = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file() and not {".git", "__pycache__", ".venv", "dist", "build"} & set(p.parts)
        ]
    return [ROOT / f for f in names if not f.startswith(SKIP)]


def test_no_vietnamese_in_tracked_text_files():
    bad = []
    for f in _tracked():
        if f.suffix not in TEXT and f.name not in {"Containerfile", "compose.yaml", "control"}:
            continue
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits = [i + 1 for i, line in enumerate(text.splitlines()) if VIETNAMESE.search(line)]
        if hits:
            bad.append(f"{f.relative_to(ROOT)}: lines {hits[:5]}")
    assert not bad, "Vietnamese text found (the repo is English only):\n" + "\n".join(bad)
