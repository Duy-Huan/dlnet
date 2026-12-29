"""Per-hunk and per-file merge conflict resolution (mine, theirs, both, both-reversed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import guard
from .repo import GitError, git_dir, literal, repo_root, run_git

CHOICES = ("mine", "theirs", "both", "both-reversed")


def list_conflicts(repo: Path | str) -> list[str]:
    """Return paths of currently unmerged (conflicted) files."""
    root = repo_root(repo)
    out = run_git(root, ["diff", "--name-only", "--diff-filter=U", "-z"]).stdout
    return [name for name in out.split("\0") if name]


Sides = tuple[str, str]  # the whole file on my side and on theirs, as git has them


def _marks(line: str, char: str) -> bool:
    """True for a conflict marker of git: exactly seven `char`, then a label or the end of the line
    (a heading underlined with `========` is text)."""
    return line.startswith(char * 7) and line[7:8] in ("", " ", "\r", "\n")


def _separator(body: list[str], base: int | None, sides: Sides | None) -> tuple[int, bool]:
    """`(index of the line between the two sides, is it sure)`. A side can hold a line `=======` of
    its own (a heading of seven letters): then the right one is where both halves are text that git
    has on that side; without `sides`, or when that names not exactly one, it is a guess."""
    found = [
        i for i, line in enumerate(body) if line.rstrip("\r\n") == "=======" and i > (base or -1)
    ]
    if len(found) < 2 or sides is None:
        return (found[0] if found else -1), len(found) < 2
    fit = [
        i
        for i in found
        if _plain(body[: i if base is None else base]) in sides[0]
        and _plain(body[i + 1 :]) in sides[1]
    ]
    return (fit or found)[0], len(fit) == 1


def _plain(lines: list[str]) -> str:
    return "".join(lines).replace("\r\n", "\n")


def _scan_hunks(text: str, sides: Sides | None = None) -> list[dict[str, Any]]:
    """Parse git conflict markers into hunk records with line offsets; a record has `ambiguous` when
    the line between the two sides could not be told from a line of the file."""
    lines = text.splitlines(keepends=True)
    hunks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        start = i
        i += 1
        if not _marks(lines[start], "<"):
            continue
        end = next((j for j in range(i, len(lines)) if _marks(lines[j], ">")), None)
        if end is None:
            continue
        body = lines[i:end]
        base = next((j for j, line in enumerate(body) if _marks(line, "|")), None)
        cut, sure = _separator(body, base, sides)
        if cut < 0:
            continue
        hunks.append(
            {
                "index": len(hunks),
                "start_line": start,
                "end_line": end + 1,
                "ours_label": lines[start][7:].strip(),
                "theirs_label": lines[end][7:].strip(),
                "ours": "".join(body[: cut if base is None else base]),
                "theirs": "".join(body[cut + 1 :]),
                **({} if sure else {"ambiguous": True}),
            }
        )
        i = end + 1
    return hunks


def parse_hunks(text: str, sides: Sides | None = None) -> list[dict[str, Any]]:
    """Parse git conflict hunks in `text` (`sides`: see `_separator`)."""
    return _scan_hunks(text, sides)


def _pick_replacement(hunk: dict[str, Any], choice: str) -> str:
    if choice == "mine":
        return str(hunk["ours"])
    if choice == "theirs":
        return str(hunk["theirs"])
    if choice == "both":
        return str(hunk["ours"]) + str(hunk["theirs"])
    return str(hunk["theirs"]) + str(hunk["ours"])


def apply_hunk_choices(text: str, choices: dict[int, str], sides: Sides | None = None) -> str:
    """Apply `{hunk_index: choice}` to `text`, leaving unchosen hunks untouched."""
    hunks = _scan_hunks(text, sides)
    for idx, choice in choices.items():
        if choice not in CHOICES:
            raise ValueError(f"invalid conflict choice {choice!r}; expected one of {CHOICES}")
        if idx < 0 or idx >= len(hunks):
            raise IndexError(f"hunk index {idx} out of range (found {len(hunks)} hunk(s))")
        if hunks[idx].get("ambiguous"):
            raise ValueError(
                f"hunk {idx} has a line `=======` of its own, so where one side ends is not clear: "
                "edit the file by hand (remove the markers), then resolve it with any choice"
            )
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


def _read(full: Path) -> str:
    """The file with every byte kept: `_write` gives back the same line ends and the same encoding."""
    return full.read_bytes().decode("utf-8", "surrogateescape")


def _write(full: Path, text: str) -> None:
    full.write_bytes(text.encode("utf-8", "surrogateescape"))


def _stages(root: Path, rel_path: str) -> set[int]:
    """The sides git has of an unmerged file: 2 = mine, 3 = theirs (a missing one deleted it)."""
    out = run_git(root, ["ls-files", "-u", "-z", "--", literal(rel_path)]).stdout
    return {int(entry.split("\t")[0].split()[2]) for entry in out.split("\0") if entry}


def _sides(root: Path, rel_path: str) -> Sides:
    """The file on my side and on theirs (`""` for a side that deleted it)."""
    mine, theirs = (
        run_git(root, ["show", f":{stage}:{rel_path}"], check=False).stdout for stage in (2, 3)
    )
    return mine, theirs


def kind_of(repo: Path | str, rel_path: str) -> str:
    """How a conflict can be ended: `text` (hunk by hunk), `whole` (a binary file, or one side deleted
    it: git put no markers, one side is taken whole) or `edited` (the markers are gone already)."""
    root = repo_root(repo)
    full = _resolve_repo_file(root, rel_path)
    raw = full.read_bytes() if full.is_file() else b""
    stages = _stages(root, rel_path)
    if stages and (b"\0" in raw or not stages >= {2, 3}):
        return "whole"
    return "text" if parse_hunks(raw.decode("utf-8", "surrogateescape")) else "edited"


def _take_side(root: Path, rel_path: str, choice: str) -> None:
    if choice not in ("mine", "theirs"):
        raise GitError(
            f"{rel_path} is a binary file or was deleted on one side: choose mine or theirs"
        )
    stage, name = (2 if choice == "mine" else 3), literal(rel_path)
    if stage in _stages(root, rel_path):
        run_git(root, ["checkout", "--ours" if stage == 2 else "--theirs", "--", name])
        run_git(root, ["add", "--", name])
    else:
        run_git(root, ["rm", "-q", "-f", "--", name])


def file_hunks(repo: Path | str, rel_path: str) -> list[dict[str, Any]]:
    """Return parsed conflict hunks for `rel_path` inside `repo`."""
    root = repo_root(repo)
    full = _resolve_repo_file(root, rel_path)
    if not full.is_file():  # deleted on both sides, or on mine
        return []
    text = full.read_bytes().decode("utf-8", "replace")
    return parse_hunks(text.replace("\r\n", "\n"), _sides(root, rel_path))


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
    updated = apply_hunk_choices(_read(full), {hunk_index: choice}, _sides(root, rel_path))
    _write(full, updated)
    remaining = len(parse_hunks(updated))
    staged = False
    if remaining == 0:
        run_git(root, ["add", "--", literal(rel_path)])
        staged = True
    return {"path": rel_path, "remaining_hunks": remaining, "staged": staged}


def resolve_file(repo: Path | str, rel_path: str, choice: str) -> dict[str, Any]:
    """End the conflict of `rel_path` with `choice` and stage it (never commits): every hunk of a text,
    one whole side of a file without hunks (`kind_of`); a file fixed by hand is staged as it is."""
    if choice not in CHOICES:
        raise ValueError(f"invalid conflict choice {choice!r}; expected one of {CHOICES}")
    root = repo_root(repo)
    guard.check_agent_write(root, "resolve conflicts")
    full = _resolve_repo_file(root, rel_path)
    hunks: list[dict[str, Any]] = []
    if kind_of(root, rel_path) == "whole":
        _take_side(root, rel_path, choice)
    else:
        text = _read(full) if full.is_file() else ""  # deleted by hand: that is staged
        hunks = parse_hunks(text)
        if hunks:
            picks = {int(h["index"]): choice for h in hunks}
            _write(full, apply_hunk_choices(text, picks, _sides(root, rel_path)))
        run_git(root, ["add", "--", literal(rel_path)])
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
