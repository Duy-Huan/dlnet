"""`dlnet project promote <lab-dir>`: bring a lab (from `dlnet example open`) into the project.

The lab's files are copied to `notebooks/<name>/` and the lab becomes experiment `E0NN`. Running it
again changes nothing but files that changed in the lab; the experiment is not created twice. A file
of the user (there before, or a copy edited in the project) is never overwritten, and another lab with
the same name is refused: `PROMOTED.json` keeps a hash of the lab's folder (never the path itself: the
file is committed) next to the hash of every copy.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..cli_util import ascii_letters
from ..gitops import project as gitproject
from ..gitops.check import DATA_EXTS
from . import experiments

MARKER = "PROMOTED.json"
SKIP_FILES = frozenset(
    {"dlnet.project.yaml", "AGENTS.md", "CLAUDE.md", ".gitignore", ".gitattributes", MARKER}
)


def _slug(root: Path, name: str) -> str:
    before, slug = (
        re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") for text in (name, ascii_letters(name))
    )
    if before and (root / "notebooks" / before / MARKER).is_file():
        return before  # promoted when accented letters were still dropped: the same folder again
    if not slug:
        raise ValueError(f"cannot make a folder name from {name!r}")
    return slug


def _lab_files(lab: Path) -> list[Path]:
    return sorted(
        p
        for p in lab.iterdir()
        if p.is_file() and p.name not in SKIP_FILES and p.suffix.lower() not in DATA_EXTS
    )


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_source(state: dict[str, Any], files: dict[str, bytes], source: str, slug: str) -> None:
    """Refuse another lab with the same name. A lab that was moved is still the same one: its files
    are what was copied. (A marker written before 2.19.2 names no source: the hashes of the copies
    still protect edits.)"""
    if state.get("source", source) == source:
        return
    if all(state["files"].get(name) == _digest(data) for name, data in files.items()):
        return
    raise ValueError(
        f"notebooks/{slug} was already promoted from another lab folder: give this lab another "
        f"`name` in its dlnet.project.yaml. If it is the same lab, moved and changed, delete the "
        f'line "source" from notebooks/{slug}/{MARKER}'
    )


def _check_copies(state: dict[str, Any], files: dict[str, bytes], dest: Path) -> None:
    """Refuse before anything is written when a file to write holds work of the user."""
    kept = []
    for name, data in files.items():
        have = _digest((dest / name).read_bytes()) if (dest / name).is_file() else None
        old = state["files"].get(name)
        if old != _digest(data) and have not in (None, old, _digest(data)):
            kept.append(name)
    if kept:
        raise ValueError(
            f"{', '.join(kept)} in {dest} already exists and was not written by promote, or was "
            "edited locally since; nothing was changed. Move the file or bring the edit into the "
            "lab, then promote again"
        )


def promote_lab(root: Path | str, lab_dir: Path | str) -> dict[str, Any]:
    """Copy the lab into `notebooks/` and tie it to one experiment; safe to repeat."""
    root, lab = Path(root).resolve(), Path(lab_dir).expanduser().resolve()
    experiments.log_path(root)
    if not (lab / "example.py").is_file():
        raise ValueError(f"{lab} is not a lab folder: example.py is missing")
    cfg = gitproject.read_config(lab)
    slug = _slug(root, str(cfg.get("name") or lab.name))
    dest = root / "notebooks" / slug
    marker = dest / MARKER
    created = not marker.is_file()
    files = {p.name: p.read_bytes() for p in _lab_files(lab)}
    source = _digest(str(lab).encode("utf-8", "surrogateescape"))
    state: dict[str, Any] = {"files": {}}
    if not created:
        state = json.loads(marker.read_text(encoding="utf-8"))
        _check_source(state, files, source, slug)
    _check_copies(state, files, dest)
    state["source"] = source
    if created:
        hyp = f"Baseline from lab {slug}" + (
            f" (example {cfg['example_id']})" if cfg.get("example_id") else ""
        )
        exp = experiments.new_experiment(root, hyp, lab=f"notebooks/{slug}")
        state["experiment"] = exp["id"]
    updated: list[str] = []
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        if state["files"].get(name) != _digest(data) or not (dest / name).is_file():
            (dest / name).write_bytes(data)
            state["files"][name] = _digest(data)
            updated.append(name)
    marker.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "id": state["experiment"],
        "folder": f"notebooks/{slug}",
        "created": created,
        "updated": updated,
    }
