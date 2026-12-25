"""`dlnet project promote <lab-dir>`: bring a lab (from `dlnet example open`) into the project.

The lab's files are copied to `notebooks/<name>/` and the lab becomes experiment `E0NN`. Running it
again changes nothing but files that changed in the lab; the experiment is not created twice.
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
    if created:
        hyp = f"Baseline from lab {slug}" + (
            f" (example {cfg['example_id']})" if cfg.get("example_id") else ""
        )
        exp = experiments.new_experiment(root, hyp, lab=f"notebooks/{slug}")
        state: dict[str, Any] = {"experiment": exp["id"], "files": {}}
    else:
        state = json.loads(marker.read_text(encoding="utf-8"))
    updated: list[str] = []
    dest.mkdir(parents=True, exist_ok=True)
    for src in _lab_files(lab):
        data = src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if state["files"].get(src.name) != digest or not (dest / src.name).is_file():
            (dest / src.name).write_bytes(data)
            state["files"][src.name] = digest
            updated.append(src.name)
    marker.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "id": state["experiment"],
        "folder": f"notebooks/{slug}",
        "created": created,
        "updated": updated,
    }
