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
    "dlnet/notebook/check.py",
)  # these hold the pattern itself (check.py: `dlnet example check` reuses it)


# Unaccented Vietnamese ("khong tim thay"): whole-word markers that are not English words or identifiers.
UNACCENTED = re.compile(
    r"\b(khong|duoc|nhung|thieu|nhieu|chay|tren|voi|lenh|nhanh|phien ban|thu muc|ngan sach|"
    r"moi truong|kiem tra|goi cai|da co|chua co|nguoi dung|tu dong|xanh)\b",
    re.IGNORECASE,
)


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


def _text_files() -> list[Path]:
    return [
        f
        for f in _tracked()
        if (f.suffix in TEXT or f.name in {"Containerfile", "compose.yaml", "control"})
        and f.is_file()
    ]


def _scan(pattern: re.Pattern[str]) -> list[str]:
    bad = []
    for f in _text_files():
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits = [i + 1 for i, line in enumerate(text.splitlines()) if pattern.search(line)]
        if hits:
            bad.append(f"{f.relative_to(ROOT)}: lines {hits[:5]}")
    return bad


def test_no_vietnamese_in_tracked_text_files():
    bad = _scan(VIETNAMESE)
    assert not bad, "Vietnamese text found (the repo is English only):\n" + "\n".join(bad)


def test_no_unaccented_vietnamese_in_tracked_text_files():
    bad = _scan(UNACCENTED)
    assert not bad, "Unaccented Vietnamese found (the repo is English only):\n" + "\n".join(bad)
