"""Per-hunk and per-file merge conflict resolution (mine, theirs, both, both-reversed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import guard
from .repo import GitError, git_dir, repo_root, run_git

CHOICES = ("mine", "theirs", "both", "both-reversed")


def list_conflicts(repo: Path | str) -> list[str]:
    """Return paths of currently unmerged (conflicted) files."""
    root = repo_root(repo)
    out = run_git(root, ["diff", "--name-only", "--diff-filter=U"]).stdout
    return [ln for ln in out.splitlines() if ln]


def _scan_hunks(text: str) -> list[dict[str, Any]]:
    """Parse git conflict markers into hunk records with line offsets."""
    lines = text.splitlines(keepends=True)
    hunks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("<<<<<<<"):
            start = i
            ours_label = lines[i][7:].strip()
            i += 1
            ours: list[str] = []
            theirs: list[str] = []
            state = "ours"
            theirs_label = ""
            while i < len(lines):
                line = lines[i]
                if state == "ours" and line.startswith("|||||||"):
                    state = "base"
                elif state in ("ours", "base") and line.startswith("======="):
                    state = "theirs"
                elif state == "theirs" and line.startswith(">>>>>>>"):
                    theirs_label = line[7:].strip()
                    hunks.append(
                        {
                            "index": len(hunks),
                            "start_line": start,
                            "end_line": i + 1,
                            "ours_label": ours_label,
                            "theirs_label": theirs_label,
                            "ours": "".join(ours),
                            "theirs": "".join(theirs),
                        }
                    )
                    i += 1
                    break
                elif state == "ours":
                    ours.append(line)
                elif state == "theirs":
                    theirs.append(line)
                i += 1
        else:
            i += 1
    return hunks


def parse_hunks(text: str) -> list[dict[str, Any]]:
    """Parse git conflict hunks in `text`."""
    return _scan_hunks(text)


def _pick_replacement(hunk: dict[str, Any], choice: str) -> str:
    if choice == "mine":
        return str(hunk["ours"])
    if choice == "theirs":
        return str(hunk["theirs"])
    if choice == "both":
        return str(hunk["ours"]) + str(hunk["theirs"])
    return str(hunk["theirs"]) + str(hunk["ours"])


def apply_hunk_choices(text: str, choices: dict[int, str]) -> str:
    """Apply `{hunk_index: choice}` to `text`, leaving unchosen hunks untouched."""
    hunks = _scan_hunks(text)
    for idx, choice in choices.items():
        if choice not in CHOICES:
            raise ValueError(f"invalid conflict choice {choice!r}; expected one of {CHOICES}")
        if idx < 0 or idx >= len(hunks):
            raise IndexError(f"hunk index {idx} out of range (found {len(hunks)} hunk(s))")
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    for h in hunks:
        start, end = int(h["start_line"]), int(h["end_line"])
        out.extend(lines[pos:start])
        idx = int(h["index"])
        if idx in choices:
            out.append(_pick_replacement(h, choices[idx]))
        else:
            out.extend(lines[start:end])
        pos = end
    out.extend(lines[pos:])
    return "".join(out)


def _resolve_repo_file(root: Path, rel_path: str) -> Path:
    full = (root / rel_path).resolve()
    if root not in full.parents:
        raise GitError(f"path {rel_path!r} is outside repository {root}")
    return full


def file_hunks(repo: Path | str, rel_path: str) -> list[dict[str, Any]]:
    """Return parsed conflict hunks for `rel_path` inside `repo`."""
    root = repo_root(repo)
    full = _resolve_repo_file(root, rel_path)
    return parse_hunks(full.read_text(encoding="utf-8", errors="replace"))


def resolve_hunk(
    repo: Path | str,
    rel_path: str,
    hunk_index: int,
    choice: str,
) -> dict[str, Any]:
    """Resolve a single conflict hunk. Stages `rel_path` only when 0 hunks remain; never commits."""
    root = repo_root(repo)
    guard.check_agent_write(root, "resolve conflicts")
    full = _resolve_repo_file(root, rel_path)
    text = full.read_text(encoding="utf-8", errors="replace")
    updated = apply_hunk_choices(text, {hunk_index: choice})
    full.write_text(updated, encoding="utf-8")
    remaining = len(parse_hunks(updated))
    staged = False
    if remaining == 0:
        run_git(root, ["add", "--", rel_path])
        staged = True
    return {"path": rel_path, "remaining_hunks": remaining, "staged": staged}


def resolve_file(repo: Path | str, rel_path: str, choice: str) -> dict[str, Any]:
    """Resolve every conflict hunk in `rel_path` with `choice` and stage it (never commits)."""
    if choice not in CHOICES:
        raise ValueError(f"invalid conflict choice {choice!r}; expected one of {CHOICES}")
    root = repo_root(repo)
    guard.check_agent_write(root, "resolve conflicts")
    full = _resolve_repo_file(root, rel_path)
    text = full.read_text(encoding="utf-8", errors="replace")
    hunks = parse_hunks(text)
    if hunks:
        updated = apply_hunk_choices(text, {int(h["index"]): choice for h in hunks})
        full.write_text(updated, encoding="utf-8")
    run_git(root, ["add", "--", rel_path])
    return {
        "path": rel_path,
        "resolved_hunks": len(hunks),
        "remaining_hunks": 0,
        "staged": True,
    }


def complete_merge(repo: Path | str, message: str | None = None) -> dict[str, Any]:
    """Commit an in-progress merge once every conflicted file has been resolved and staged."""
    root = repo_root(repo)
    guard.check_agent_write(root, "commit a merge")
    if not (git_dir(root) / "MERGE_HEAD").exists():
        raise GitError("no merge is in progress")
    unresolved = list_conflicts(root)
    if unresolved:
        raise GitError(
            f"cannot complete merge: unresolved conflict(s) remain in {', '.join(unresolved)}"
        )
    args = ["commit", "-m", message] if message else ["commit", "--no-edit"]
    run_git(root, args)
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    subj = run_git(root, ["log", "-1", "--format=%s"]).stdout.strip()
    return {"committed": True, "hash": sha, "short": sha[:7], "message": subj}
