"""`data/manifest.json`: the sha256 of every data file, so a number can be tied to its data.

Standard library only; copied into generated projects as `lib/manifest.py`. Command line:
`python -m <pkg>.lib.manifest update|verify|digest [--root DIR]`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST = "data/manifest.json"
SKIP = frozenset({"README.md", "manifest.json"})


def sha256_file(path: Path | str) -> str:
    """Hex sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_digests(**files: Path | str | None) -> dict[str, str]:
    """`{name: sha256}` of the data files a run read; a folder, a name of a built-in data set or a
    file that is not there has none."""
    return {k: sha256_file(p) for k, p in files.items() if p and Path(p).is_file()}


def scan(root: Path | str) -> dict[str, dict[str, Any]]:
    """`{relative path: {sha256, bytes}}` of every data file under `<root>/data`."""
    base = Path(root) / "data"
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(base.rglob("*")) if base.is_dir() else []:
        if not path.is_file() or path.name in SKIP or path.name.startswith("."):
            continue
        rel = path.relative_to(base).as_posix()
        out[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return out


def load(root: Path | str) -> dict[str, dict[str, Any]] | None:
    """The `files` table of the manifest, or `None` when the manifest is missing."""
    path = Path(root) / MANIFEST
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")).get("files", {}))


def write(root: Path | str) -> dict[str, dict[str, Any]]:
    """Hash the data folder and write the manifest; returns the files table."""
    files = scan(root)
    path = Path(root) / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": 1, "files": files}
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return files


def digest(root: Path | str) -> str:
    """One sha256 for the whole manifest (what the `data` column of the log shortens)."""
    files = load(root) or {}
    text = "\n".join(f"{rel}:{files[rel]['sha256']}" for rel in sorted(files))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify(root: Path | str) -> list[dict[str, str]]:
    """Problems found: `manifest_missing`, `data_missing`, `data_hash_mismatch`, `data_unlisted`."""
    files = load(root)
    if files is None:
        return [{"kind": "manifest_missing", "path": MANIFEST}]
    problems: list[dict[str, str]] = []
    base = Path(root) / "data"
    for rel, meta in sorted(files.items()):
        path = base / rel
        if not path.is_file():
            problems.append({"kind": "data_missing", "path": f"data/{rel}"})
        elif sha256_file(path) != meta.get("sha256"):
            problems.append({"kind": "data_hash_mismatch", "path": f"data/{rel}"})
    problems.extend(
        {"kind": "data_unlisted", "path": f"data/{rel}"} for rel in scan(root) if rel not in files
    )
    return problems


def main(argv: list[str] | None = None) -> int:
    """`update` rewrites the manifest, `verify` exits 1 on a problem, `digest` prints the hash."""
    ap = argparse.ArgumentParser(prog="manifest", description=main.__doc__)
    ap.add_argument("action", choices=["update", "verify", "digest"])
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    args = ap.parse_args(argv)
    if args.action == "update":
        print(f"{len(write(args.root))} file(s) listed in {MANIFEST}")
        return 0
    if args.action == "digest":
        print(digest(args.root))
        return 0
    problems = verify(args.root)
    for p in problems:
        print(f"{p['kind']}: {p['path']}")
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
