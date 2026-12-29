"""Project health check: secrets scan, GitHub size limits, misplaced data, LFS hints, .gitignore."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from .repo import repo_root, run_git

GITHUB_MAX_BYTES = 100 * 1024 * 1024
GITHUB_WARN_BYTES = 50 * 1024 * 1024
SECRET_SCAN_MAX_BYTES = 1024 * 1024

DATA_EXTS = frozenset(
    {
        ".mat",
        ".h5",
        ".hdf5",
        ".tif",
        ".tiff",
        ".npz",
        ".npy",
        ".parquet",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".bin",
        ".zip",
        ".tar",
        ".gz",
    }
)

REQUIRED_GITIGNORE = (
    ".dlnet/worktree/",
    "data/",
    "runs/",
    "__pycache__/",
    ".env",
)

# `data/*` (with `!data/README.md` exceptions) protects the data folder as well as `data/` does.
_EQUIVALENT_IGNORES = {"data/": ("data/", "data/*")}

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
)


def _lfs_patterns(root: Path) -> list[str]:
    """Read file glob patterns tracked by Git LFS from `.gitattributes`."""
    attrs = root / ".gitattributes"
    if not attrs.is_file():
        return []
    pats: list[str] = []
    for raw in attrs.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and "filter=lfs" in parts[1:]:
            pats.append(parts[0])
    return pats


def _is_lfs_tracked(rel_path: str, patterns: list[str]) -> bool:
    name = Path(rel_path).name
    return any(fnmatch.fnmatch(rel_path, p) or fnmatch.fnmatch(name, p) for p in patterns)


def _stored_size(root: Path, rel_path: str) -> int:
    """Bytes git holds for a staged or committed file (0 when it is neither): the small pointer when
    Git LFS took it, the whole file when it was added without Git LFS installed."""
    res = run_git(root, ["cat-file", "-s", f":0:{rel_path}"], check=False)
    return int(res.stdout) if res.returncode == 0 else 0


def _scan_secrets(path: Path, rel_path: str) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return []
    text = raw.decode("utf-8", errors="replace")
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in SECRET_PATTERNS:
            if pat.search(line):
                hits.append({"kind": "secret", "path": rel_path, "pattern": name, "line": lineno})
    return hits


def _missing_gitignore(root: Path) -> list[str]:
    gi = root / ".gitignore"
    existing = (
        {ln.strip() for ln in gi.read_text(encoding="utf-8", errors="replace").splitlines()}
        if gi.is_file()
        else set()
    )
    return [
        entry
        for entry in REQUIRED_GITIGNORE
        if not any(alt in existing for alt in _EQUIVALENT_IGNORES.get(entry, (entry,)))
    ]


def check_project(
    repo: Path | str,
    *,
    max_bytes: int = GITHUB_MAX_BYTES,
    warn_bytes: int = GITHUB_WARN_BYTES,
) -> dict[str, Any]:
    """Check repository for secrets, oversized files, misplaced data, LFS hints, and `.gitignore`."""
    root = repo_root(repo)
    out = run_git(root, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]).stdout
    rel_files = [name for name in out.split("\0") if name]
    lfs_pats = _lfs_patterns(root)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    lfs_hints: list[str] = []

    for rel in rel_files:
        full = root / rel
        if full.is_symlink() or not full.is_file():  # git stores a link, not what it points to
            continue
        size = full.stat().st_size
        in_lfs = _is_lfs_tracked(rel, lfs_pats)
        if in_lfs and size > warn_bytes:
            stored = _stored_size(root, rel)
            if stored > max_bytes:
                errors.append(
                    {"kind": "too_large", "path": rel, "size": stored, "limit": max_bytes}
                )
                lfs_hints.append(
                    f"{rel} was added without Git LFS: run `git lfs install`, then "
                    "`git add --renormalize` on it."
                )
        elif size > max_bytes:
            errors.append({"kind": "too_large", "path": rel, "size": size, "limit": max_bytes})
            lfs_hints.append(f"Track {rel} with Git LFS or move it into data/ (gitignored).")
        elif size > warn_bytes:
            warnings.append({"kind": "large_file", "path": rel, "size": size, "limit": warn_bytes})
            lfs_hints.append(f"Consider Git LFS for large file {rel}.")

        ext = full.suffix.lower()
        if ext in DATA_EXTS and not in_lfs:
            warnings.append({"kind": "misplaced_data", "path": rel, "ext": ext})
            lfs_hints.append(f"Move {rel} into data/ or track *{ext} with Git LFS.")

        if size <= SECRET_SCAN_MAX_BYTES:
            errors.extend(_scan_secrets(full, rel))

    for entry in _missing_gitignore(root):
        warnings.append({"kind": "missing_gitignore", "entry": entry})

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "lfs_hints": lfs_hints,
        "checked_files": len(rel_files),
    }
