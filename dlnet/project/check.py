"""`dlnet project check` for a research project: the rules that tie a result to its inputs.

Runs on top of `dlnet.gitops.check.check_project` (secrets, sizes, `.gitignore`): configs of every
experiment ID are committed, data hashes match the manifest, splits are fixed, the lock file is
there, and runs were made from a clean commit.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..gitops import check as base_check
from ..gitops.repo import literal, repo_root, run_git
from . import explog, manifest
from .runinfo import LOG

COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
NOT_RUN = ("planned", "abandoned")


def is_research_project(root: Path | str) -> bool:
    """True when `root` has the experiment log of the research template."""
    return (Path(root) / LOG).is_file()


def _committed(root: Path, rel: str) -> str:
    """`""` when `rel` is tracked and unchanged, else `untracked` or `modified`."""
    name = literal(rel)
    if run_git(root, ["ls-files", "--error-unmatch", "--", name], check=False).returncode != 0:
        return "untracked"
    return "modified" if run_git(root, ["status", "--porcelain", "--", name]).stdout.strip() else ""


def _whole(values: Any, count: int) -> bool:
    return isinstance(values, list) and len(values) == count and all(type(v) is int for v in values)


def _protocol_ok(spec: dict[str, Any]) -> bool:
    """The split file of the template `hsi-sr`: a scale and, for every scene, two fixed regions."""
    scenes = spec["scenes"]
    return bool(scenes) and _whole([spec["scale"], spec["patch"]], 2) and all(
        _whole(s[k], 4) for s in scenes.values() for k in ("test_region", "val_region")
    )  # fmt: skip


def _splits(root: Path, errors: list[dict[str, Any]]) -> None:
    folder = root / "splits"
    spec_path = folder / "splits.json"
    if not spec_path.is_file():
        errors.append({"kind": "splits_missing", "path": "splits/splits.json"})
        return
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        ok = isinstance(spec["seed"], int)
        if spec.get("kind") == "hsi_sr":
            ok = ok and _protocol_ok(spec)
        elif spec.get("indices"):  # the stored split is used and the fractions are not
            ok = ok and all(isinstance(part, list) for part in spec["indices"].values())
        else:
            ok = ok and abs(sum(spec["fractions"].values()) - 1) < 1e-6
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        errors.append({"kind": "splits_invalid", "path": "splits/splits.json"})
    elif spec.get("indices"):
        canon = json.dumps(spec["indices"], sort_keys=True)
        if spec.get("indices_sha256") != hashlib.sha256(canon.encode("utf-8")).hexdigest():
            errors.append({"kind": "splits_hash_mismatch", "path": "splits/splits.json"})
    for path in sorted(folder.iterdir()):
        rel = f"splits/{path.name}"
        state = "" if path.name.startswith(".") else _committed(root, rel)
        if state:
            errors.append({"kind": "splits_not_committed", "path": rel, "state": state})


def _data(root: Path, out: dict[str, list[dict[str, Any]]]) -> str | None:
    """Report the data problems; the digest of the manifest, None when it cannot be read."""
    try:
        problems, digest = manifest.verify(root), manifest.digest(root)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        out["errors"].append(
            {"kind": "manifest_malformed", "path": manifest.MANIFEST, "message": str(exc)}
        )
        return None
    for problem in problems:
        bucket = "warnings" if problem["kind"] == "data_unlisted" else "errors"
        out[bucket].append(problem)
    return digest


def _runs(root: Path, errors: list[dict[str, Any]]) -> None:
    for info in sorted((root / "runs").glob("E*/**/run.json")):
        exp_id = info.relative_to(root / "runs").parts[0]
        try:
            dirty = json.loads(info.read_text(encoding="utf-8")).get("dirty")
        except (ValueError, AttributeError) as exc:  # cut off, or not an object
            errors.append(
                {"kind": "run_malformed", "id": exp_id, "path": str(info), "message": str(exc)}
            )
            continue
        if dirty:
            errors.append({"kind": "run_dirty", "id": exp_id, "path": str(info)})


def _row(
    root: Path, row: dict[str, str], digest: str | None, out: dict[str, list[dict[str, Any]]]
) -> None:
    exp_id, cfg = row["ID"], row["config"]
    if not (root / cfg).is_file():
        out["errors"].append({"kind": "config_missing", "id": exp_id, "path": cfg})
    else:
        state = _committed(root, cfg)
        if state:
            out["errors"].append(
                {"kind": "config_not_committed", "id": exp_id, "path": cfg, "state": state}
            )
    if row["status"] not in explog.STATUSES:
        out["errors"].append({"kind": "log_bad_status", "id": exp_id, "status": row["status"]})
    if row["status"] in NOT_RUN:
        return
    commit = row["commit"]
    if commit.endswith("+dirty"):
        out["errors"].append({"kind": "run_dirty", "id": exp_id, "commit": commit})
    elif not COMMIT_RE.match(commit):
        out["errors"].append({"kind": "run_commit_missing", "id": exp_id, "commit": commit})
    elif run_git(root, ["cat-file", "-e", f"{commit}^{{commit}}"], check=False).returncode != 0:
        out["errors"].append({"kind": "run_commit_unknown", "id": exp_id, "commit": commit})
    if digest is not None and row["data"] != digest[:12]:
        out["warnings"].append({"kind": "data_changed", "id": exp_id, "logged": row["data"]})


def check_research(repo: Path | str) -> dict[str, Any]:
    """Research-project rules; the result has the shape of `gitops.check.check_project`."""
    root = repo_root(repo)
    out: dict[str, list[dict[str, Any]]] = {"errors": [], "warnings": []}
    if not (root / "requirements.lock").is_file():
        out["errors"].append({"kind": "lock_missing", "path": "requirements.lock"})
    digest = _data(root, out)
    _splits(root, out["errors"])
    rows: list[dict[str, str]] = []
    try:
        rows = explog.read_rows(root / LOG)
    except (ValueError, OSError) as exc:
        out["errors"].append({"kind": "log_malformed", "path": LOG, "message": str(exc)})
    seen: set[str] = set()
    for row in rows:
        if row["ID"] in seen:
            out["errors"].append({"kind": "log_duplicate_id", "id": row["ID"]})
        seen.add(row["ID"])
        _row(root, row, digest, out)
    for cfg in sorted((root / "configs" / "exp").glob("E*.yaml")):
        if cfg.stem not in seen:
            out["warnings"].append(
                {"kind": "config_without_row", "path": f"configs/exp/{cfg.name}"}
            )
    _runs(root, out["errors"])
    return {**out, "ok": not out["errors"], "experiments": len(rows)}


def render(rep: dict[str, Any]) -> str:
    """The report in words: a summary line, then one line per error and warning (what, where)."""
    counts = f"{len(rep['errors'])} errors, {len(rep['warnings'])} warnings"
    lines = [f"project check: {'OK' if rep['ok'] else 'FAILED'} ({counts})"]
    for word, items in (("error", rep["errors"]), ("warning", rep["warnings"])):
        for item in items:
            where = [str(item[k]) for k in ("id", "path") if item.get(k)]
            rest = [f"{k} {v}" for k, v in item.items() if k not in ("kind", "id", "path")]
            lines.append(f"  {word}: {item['kind']}: {', '.join([*where, *rest])}")
    return "\n".join(lines)


def check_all(repo: Path | str) -> dict[str, Any]:
    """The generic project check and the research rules, merged into one report."""
    rep = base_check.check_project(repo)
    if not is_research_project(repo_root(repo)):
        return rep
    extra = check_research(repo)
    return {
        **rep,
        "ok": rep["ok"] and extra["ok"],
        "errors": [*rep["errors"], *extra["errors"]],
        "warnings": [*rep["warnings"], *extra["warnings"]],
        "experiments": extra["experiments"],
    }
