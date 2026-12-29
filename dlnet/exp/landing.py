"""`exp merge` and `exp close`: the two commands that write on `main` (see `gate.py` for the gate).

Both hold `main_lock` for the whole change, run only for a user (an agent session needs the
permission level `full`, `guard.agent_denied`), and are all-or-nothing for `main`: the merge commit
is written as an object first, `main` moves in ONE compare-and-swap `update-ref`, and if anything
after that point fails (the checkout of `main`, the registry) `main` is put back to the commit it
was at. The LOG row of the experiment is part of that commit, so there is no second step that could
be missing. A failure or a refusal also puts the archive of the runs back; a kill half way leaves at
most one more copy of them.

Runs live in the worktree and are ignored by git, so removing the worktree would delete them. Both
commands therefore COPY `runs/<ID>` to `<project>/runs/archive/<ID>` (plain copies, never hard
links: training that goes on in the worktree must not change the archive) before anything is
removed; the baseline lookup of later experiments reads that folder. It appears there in one rename,
so half a copy is never taken for the archive, and it always holds the runs that were judged. An
archive that is there already with other files (of a `close` that was refused, killed or older than
2.19.2) is moved aside to `<ID>.old-<time>`, never deleted; what was trained on after the merge goes
aside the same way when the merged experiment is closed. `close --discard-runs` skips the copy on
purpose.
"""

from __future__ import annotations

import filecmp
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from ..cli_util import command_line
from ..gitops import guard, repo
from ..project import explog
from ..project.runinfo import LOG
from . import lifecycle, mergetree, registry, verdict
from .agents import blocking, describe
from .errors import ExpError
from .gate import Options, run_gate
from .locks import main_lock
from .paths import ARCHIVE_PREFIX, project_root

LOCK_TIMEOUT = 600.0


def _files(folder: Path) -> set[Path]:
    return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}


def _holds(folder: Path, source: Path) -> bool:
    """Every file of `source` is in `folder` with the same content."""
    return all(
        (folder / f).is_file() and filecmp.cmp(source / f, folder / f) for f in _files(source)
    )


def _aside(root: Path, exp_id: str) -> Path:
    """A free name next to the archive for runs that differ from it."""
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    return verdict.archive_dir(root, exp_id).with_name(f"{exp_id}.old-{stamp}")


def _staged(target: Path) -> Path:
    return target.with_name(f".{target.name}.new")


def _copy_runs(source: Path, target: Path) -> None:
    """Copy `source` to `target`, which does not exist: complete, or not there."""
    staged = _staged(target)
    shutil.rmtree(staged, ignore_errors=True)  # half a copy of a run that was killed
    for path in [source, *sorted(source.rglob("*"))]:
        dest = staged / path.relative_to(source)
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            shutil.copy2(path, dest)
    staged.rename(target)


def archive_runs(
    root: Path, wt: Path, exp_id: str, aside: Path | None = None
) -> tuple[Path | None, bool]:
    """Make `<project>/runs/archive/<ID>` a copy of `runs/<ID>` of the worktree; `(folder, created)`,
    `(None, False)` when there is nothing to keep. An archive with other files moves to `aside`;
    `restore_archive` is the way back. The caller holds `main_lock`."""
    source = wt / "runs" / exp_id
    if not source.is_dir() or not _files(source):
        return None, False
    target = verdict.archive_dir(root, exp_id)
    had = target.exists()
    if had and _holds(target, source) and _holds(source, target):
        return target, False
    aside = aside or _aside(root, exp_id)
    if had:
        target.rename(aside)
    try:
        _copy_runs(source, target)
    except BaseException:
        if had:
            aside.rename(target)
        raise
    return target, True


def restore_archive(target: Path, aside: Path) -> None:
    """Undo an `archive_runs` that created `target`: the archive is what it was before."""
    staged = _staged(target)
    target.rename(staged)
    if aside.exists():
        aside.rename(target)
    shutil.rmtree(staged, ignore_errors=True)


def _agent_gate(action: str, via_agent: bool, level: str | None) -> None:
    denied = guard.agent_denied(action, via_agent=via_agent, level=level)
    if denied:
        raise ExpError(denied)


def _repair_checkout(root: Path, exp_id: str, target: str, tip: str, head: str) -> str | None:
    """The merge moved `target` and the process died before its checkout followed (the index still
    holds the OLD tree, so `git status` would show the inverse of the merge as staged work).
    Bring the checkout to `tip` when it holds the old tree (edits that do not collide stay);
    return its path when it was repaired, None when there is nothing to repair; `ExpError` saying
    what to do otherwise (never "commit" or "stash": that would write the inverse of the merge)."""
    folder = mergetree.checkout_of(root, target)
    if folder is None:
        return None
    lines = mergetree.git(root, "rev-list", "--first-parent", "--parents", tip).splitlines()
    old = next((p[1] for p in map(str.split, lines) if len(p) == 3 and p[2] == head), f"{tip}^1")
    # stuck = the index still differs from `tip` in the files the merge changed (a checkout that
    # was repaired, or that is the user's own state, has the merged files and is left alone)
    touched = mergetree.git(root, "diff", "--name-only", old, tip).splitlines()
    stuck = bool(mergetree.git(folder, "diff", "--cached", "--name-only", tip, "--", *touched))
    if not stuck:
        return None
    # the index holds the old tree: the two-way read-tree keeps edits to files the merge does not
    # touch and refuses, before it writes anything, when an edit collides with it
    if mergetree.git(folder, "write-tree") == mergetree.git(root, "rev-parse", f"{old}^{{tree}}"):
        try:
            mergetree.sync_checkout(folder, old, tip)
        except ExpError:
            pass
        else:
            return str(folder)
    git = command_line("git", "-C", folder)
    patch = command_line(folder / "my-edits.patch")
    raise ExpError(
        f"{target} already holds the merge of {exp_id}, but its checkout {folder} still shows the "
        "files from before it and your edits there collide with the merge, so nothing was "
        "touched. Do NOT commit or stash there: a commit would write the inverse of the merge. "
        "Save only your edits (copy aside any untracked file that collides), then follow the "
        "merge and run the merge command again:\n"
        f"  {git} diff {old} --binary > {patch}\n"
        f"  {git} reset --hard {target}\n"
        f"  {git} apply -3 {patch}\n"
        f"  dlnet exp merge {exp_id}"
    )


def _recovered(
    root: Path, exp_id: str, entry: dict[str, Any], target: str
) -> dict[str, Any] | None:
    """A merge that moved `main` but died before its checkout or the registry caught up: repair
    the checkout (when that is safe) and finish the bookkeeping."""
    tip = mergetree.rev(root, f"refs/heads/{target}")
    head = mergetree.rev(root, f"refs/heads/{entry['branch']}")
    if not (tip and head and mergetree.is_ancestor(root, head, tip)):
        return None
    text = mergetree.blob_text(root, tip, LOG)
    rows = explog.split(text)[1] if text else []
    row = next((r for r in rows if r["ID"] == exp_id), None)
    if row is None or row["status"] != "merged":
        return None
    repaired = _repair_checkout(root, exp_id, target, tip, head)

    def change(items: registry.Entries) -> None:
        items[exp_id].update(state="merged", merged_sha=tip, merged_at=_now())

    registry.update(root, change)
    return {"id": exp_id, "ok": True, "merged": True, "already": True, "sha": tip, "steps": [],
            "checkout_repaired": repaired}  # fmt: skip


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _expected(root: Path, entry: dict[str, Any], target: str, opts: Options) -> None:
    """Refuse when the branch or `main` is not where the user allowed the merge (`expect_*`)."""
    if opts.expect_head:
        head = mergetree.rev(root, f"refs/heads/{entry['branch']}") or ""
        if head != opts.expect_head:
            raise ExpError(
                f"the branch of {entry['id']} moved since the merge was allowed "
                f"({opts.expect_head[:12]} -> {head[:12] or 'gone'}): ask again, so the user sees "
                "what changed"
            )
    if opts.expect_target:
        tip = mergetree.rev(root, f"refs/heads/{target}") or ""
        if tip != opts.expect_target:
            raise ExpError(
                f"{target} moved since the merge was allowed ({opts.expect_target[:12]} -> "
                f"{tip[:12] or 'gone'}): ask again, so the user sees what changed"
            )


def merge(
    path: Path | str,
    exp_id: str,
    options: Options | None = None,
    *,
    lock_timeout: float = LOCK_TIMEOUT,
    via_agent: bool = False,
    level: str | None = None,
) -> dict[str, Any]:
    """Run the gate under the main lock and, when every step passes, land the experiment on main.

    Returns the gate report plus `merged` (bool), `sha` (the merge commit), `tag`, `archived_runs`,
    `runs_aside` (where other runs that were in the archive went, or None)
    and `already` (the merge had landed before and only the bookkeeping was finished). When a step
    fails nothing is changed and `merged` is False. `ExpError` for a refused call (an agent below
    permission `full`, the lock busy, a bad option, `main` moved by someone else while the gate
    ran): in every case `main` is exactly as it was. The MCP tool and the dashboard pass
    `via_agent=True` and the caller's permission `level` (anything but `full` is refused)."""
    _agent_gate("merge an experiment into main", via_agent, level)
    opts = options or Options()
    opts.check()
    root = project_root(path)
    entry = registry.require(root, exp_id)
    target = guard.default_branch(root)
    with main_lock(root, f"merge {exp_id}", timeout=lock_timeout):
        _expected(root, entry, target, opts)
        done = _recovered(root, exp_id, entry, target) if entry["state"] == "active" else None
        if done is not None:
            return done
        report, ctx = run_gate(root, exp_id, opts)
        out: dict[str, Any] = {**report, "merged": False, "sha": None, "archived_runs": None,
                               "runs_aside": None}  # fmt: skip
        if not report["ok"]:
            return out
        wt = root / entry["path"]
        old, new = ctx["target_tip"], ctx["commit"]
        archive, created, tagged, moved = None, False, False, False
        aside = _aside(root, exp_id)
        try:
            archive, created = archive_runs(root, wt, exp_id, aside)
            if opts.tag:
                # a plain tag, also when the user's git signs tags (that needs a message: an editor)
                mergetree.git(root, "-c", "tag.gpgSign=false", "tag", f"exp/{exp_id}", new)
                tagged = True
            mergetree.advance(root, target, old, new, f"dlnet exp merge {exp_id}")
            moved = True
            registry.update(root, lambda e: e[exp_id].update(
                state="merged", merged_sha=new, merged_at=_now(),
                validations=ctx["count"]))  # fmt: skip
        except BaseException:
            if moved:
                mergetree.put_back(root, target, old, new)
            if tagged:
                repo.run_git(root, ["tag", "-d", f"exp/{exp_id}"], check=False)
            if created and archive is not None:
                restore_archive(archive, aside)
            raise
        out.update(merged=True, sha=new, archived_runs=str(archive) if archive else None,
                   runs_aside=str(aside) if aside.exists() else None)  # fmt: skip
        return out


# ------------------------------------------------------------------------------------ close


def _numbers(runs: list[dict[str, Any]]) -> str:
    done = [r for r in runs if r["status"] == "done"]
    if not done:
        return "no finished runs"
    keys = sorted({k for r in done for k, v in r["metrics"].items() if isinstance(v, (int, float))})
    parts = []
    for key in keys:
        vals = [
            float(r["metrics"][key])
            for r in done
            if isinstance(r["metrics"].get(key), (int, float))
        ]
        parts.append(f"{key}={sum(vals) / len(vals):.4f}")
    return "; ".join(parts) + f" (n={len(done)} runs)"


def _refusals(root: Path, entry: dict[str, Any], discard_uncommitted: bool) -> None:
    exp_id = entry["id"]
    wt = root / entry["path"]
    busy = blocking(root, exp_id, idle=True)
    if busy:
        raise ExpError(
            f"something runs in {wt} ({describe(busy)}): stop it before closing {exp_id}, the "
            "folder is removed"
        )
    if not wt.is_dir():
        return
    st = repo.status(wt)
    if st["merging"]:
        finish = command_line("dlnet", "git", "resolve", "--repo", wt)
        raise ExpError(
            f"a merge is open in {wt}: finish it (`{finish}`) or abort it "
            f"(`{command_line('git', '-C', wt, 'merge', '--abort')}`) first"
        )
    if st["changed"] and not discard_uncommitted:
        files = ", ".join(f["path"] for f in st["changed"][:6])
        raise ExpError(
            f"{exp_id} has uncommitted work in {wt} ({files}): commit it, or pass "
            "--discard-uncommitted to throw it away"
        )
    if st["detached"] and not mergetree.git(
        wt,
        "for-each-ref",
        "--count=1",
        "--contains",
        "HEAD",
        "refs/heads",
        "refs/remotes",
        "refs/tags",
    ):
        keep = command_line("git", "-C", wt, "branch", f"{exp_id}-detached")
        raise ExpError(
            f"{wt} is on no branch (a detached HEAD) and has commits that no branch holds: they "
            f"would be lost with the folder. Give them a branch first: `{keep}`"
        )


def _reject_row(
    root: Path, entry: dict[str, Any], reason: str, runs: list[dict[str, Any]], count: int
) -> tuple[str, dict[str, str]]:
    """`(branch tip, cells of the rejected row)`."""
    exp_id = entry["id"]
    tip = mergetree.rev(root, f"refs/heads/{entry['branch']}")
    if tip is None:
        raise ExpError(f"the branch {entry['branch']} is gone: nothing to record")
    text = mergetree.blob_text(root, tip, LOG) or ""
    row = next((r for r in explog.split(text)[1] if r["ID"] == exp_id), None)
    if row is None:
        raise ExpError(f"{exp_id} has no row in the log of its branch")
    data = next((r["data"] for r in runs if r["data"]), "")
    cells = dict(row)
    cells.update(
        commit=tip[:12], status="rejected", data=data[:12] or row["data"],
        result=f"{_numbers(runs)}; rejected: {reason}; validated {count}x",
    )  # fmt: skip
    return tip, cells


def close(
    path: Path | str,
    exp_id: str,
    reason: str = "",
    *,
    delete_branch: bool = False,
    discard_runs: bool = False,
    discard_uncommitted: bool = False,
    lock_timeout: float = LOCK_TIMEOUT,
    via_agent: bool = False,
    level: str | None = None,
) -> dict[str, Any]:
    """Close an experiment: record it as `rejected` on main, remove its worktree, keep its branch.

    The record is ONE commit on main that adds the row (and the experiment's config file, which
    `project check` expects for every logged row) built without a checkout, so it is a log-only
    change to the project: no code, data or split moves. Its text names the reason and the numbers
    (the mean of every metric over the finished runs, the count of validations). Then the
    worktree is removed and the branch renamed to `dlnet/archive/E012` (`delete_branch` removes it:
    its commits are then only reachable until git collects them). A merged experiment can be
    closed too (clean-up: no log change, `reason` optional).

    Refused, with nothing changed: an agent session below permission `full`, anything running in
    the worktree, uncommitted work (unless `discard_uncommitted`), an open merge, commits on a
    detached HEAD that no branch holds, a dirty checkout of main, an archive branch that exists
    already. Runs are copied to `runs/archive/<ID>` of the project before main moves (`discard_runs`
    skips that); a merged experiment keeps the archive of its merge, and other runs in its worktree go
    to `runs_aside`. Safe to repeat after a failure half way. `via_agent` and
    `level` are as in `merge`."""
    _agent_gate("close an experiment", via_agent, level)
    root = project_root(path)
    entry = registry.require(root, exp_id)
    merged = entry["state"] == "merged"
    why = " ".join(reason.split())
    if not why and not merged:
        raise ExpError('closing needs a reason: --reason "what the numbers showed"')
    target = guard.default_branch(root)
    _refusals(root, entry, discard_uncommitted)
    archive_branch = f"{ARCHIVE_PREFIX}{exp_id}"
    if entry["branch"] != archive_branch and mergetree.rev(root, f"refs/heads/{archive_branch}"):
        raise ExpError(f"the branch {archive_branch} exists already: rename or delete it first")
    wt = root / entry["path"]
    out: dict[str, Any] = {"id": exp_id, "state": "merged" if merged else "rejected",
                           "logged": False, "sha": None, "archived_runs": None,
                           "runs_aside": None, "runs": 0, "branch": None, "worktree_removed": False}  # fmt: skip
    source, aside = wt / "runs" / exp_id, _aside(root, exp_id)
    with main_lock(root, f"close {exp_id}", timeout=lock_timeout):
        runs = lifecycle.read_runs(source, wt)
        out["runs"] = len(runs)
        # every refusal comes first: a refused close must not leave its runs in the archive
        tip, new = (None, None) if merged else _rejection(root, entry, target, why, runs)

        def change(items: registry.Entries) -> None:
            items[exp_id].update(state=out["state"], closed_at=_now(), reason=why)

        archive, created = None, False
        judged = verdict.archive_dir(root, exp_id)
        try:
            if discard_runs:
                pass
            elif merged and judged.is_dir():  # the archive of the merge is what later ones read
                archive = judged
                if not _holds(judged, source):
                    _copy_runs(source, aside)
            else:
                archive, created = archive_runs(root, wt, exp_id, aside)
            if new is not None:
                mergetree.advance(root, target, str(tip), new, f"dlnet exp close {exp_id}")
            registry.update(root, change)
        except BaseException:
            if created and archive is not None:
                restore_archive(archive, aside)
            raise
        out.update(logged=new is not None, sha=new or tip,
                   archived_runs=str(archive) if archive else None,
                   runs_aside=str(aside) if aside.exists() else None)  # fmt: skip
    if wt.is_dir():
        mergetree.git(root, "worktree", "remove", "--force", str(wt))
    out["worktree_removed"] = True
    if mergetree.rev(root, f"refs/heads/{entry['branch']}"):
        if delete_branch:
            mergetree.git(root, "branch", "-D", entry["branch"])
        elif entry["branch"] != archive_branch:
            mergetree.git(root, "branch", "-m", entry["branch"], archive_branch)
            out["branch"] = archive_branch
            registry.update(root, lambda e: e[exp_id].update(branch=archive_branch))
        else:
            out["branch"] = archive_branch
    return out


def _rejection(
    root: Path, entry: dict[str, Any], target: str, reason: str, runs: list[dict[str, Any]]
) -> tuple[str, str | None]:
    """`(tip of main, commit that records the rejection)`, the commit written as an object only (no
    ref moves), None when main has the record already. Raises every refusal that concerns main."""
    exp_id = entry["id"]
    tip = mergetree.rev(root, f"refs/heads/{target}")
    if tip is None:
        raise ExpError(f"the branch {target!r} does not exist")
    main_text = mergetree.blob_text(root, tip, LOG) or ""
    existing = next((r for r in explog.split(main_text)[1] if r["ID"] == exp_id), None)
    if existing is not None and existing["status"] == "merged":
        raise ExpError(f"{exp_id} is merged on {target}: it cannot be rejected")
    if existing is not None and existing["status"] == "rejected":
        return tip, None
    checkout = mergetree.checkout_of(root, target)
    if checkout is not None:
        st = repo.status(checkout)
        if st["changed"] or st["merging"]:
            raise ExpError(
                f"{target} is checked out in {checkout} with uncommitted changes or an open "
                "merge: commit or discard them first"
            )
    count = int(entry.get("validations", 0))
    head, cells = _reject_row(root, entry, reason, runs, count)
    if existing and existing["status"] != "planned" and existing["hypothesis"] != cells["hypothesis"]:  # fmt: skip
        raise ExpError(
            f"{exp_id} on {target} is another experiment ({existing['hypothesis']!r}, "
            f"{existing['status']}): its row is not overwritten. Start your idea again under a free "
            "ID (`dlnet exp start`), then remove this worktree with "
            f"`{command_line('git', 'worktree', 'remove', '--force', root / entry['path'])}`"
        )
    files = {LOG: mergetree.replace_row(main_text, exp_id, cells)}
    config = mergetree.blob_text(root, head, cells["config"])
    if config is not None:
        files[cells["config"]] = config
    tree = mergetree.tree_with(root, f"{tip}^{{tree}}", files)
    message = (
        f"exp({exp_id}): rejected: {reason} | {_numbers(runs)}\n\n"
        f"log-only commit: the row of {exp_id} (and its config) recorded as rejected; "
        f"its branch is kept as {ARCHIVE_PREFIX}{exp_id} unless it was deleted\n"
    )
    return tip, mergetree.commit_of(root, tree, [tip], message)
