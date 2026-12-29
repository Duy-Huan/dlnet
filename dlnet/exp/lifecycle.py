"""start, list, status and update of experiment worktrees (see `dlnet/exp/__init__.py`)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..cli_util import command_line
from ..gitops import guard, worktrees
from ..gitops import project as gitproject
from ..gitops.repo import GitError, changed_files, is_repo, run_git, status
from ..project import experiments, explog
from ..project.runinfo import LOG
from . import registry
from .agents import blocking, describe, running_in, scan_processes
from .data import link_data
from .errors import ExpError
from .paths import (
    ARCHIVE_PREFIX,
    BRANCH_PREFIX,
    WORKTREES_REL,
    branch_name,
    check_id,
    ensure_excluded,
    is_experiment_branch,
    project_root,
    worktree_path,
)

AGENTS = ("claude", "codex", "agy")
LEGACY_REL = Path(".dlnet") / "worktree"


def _git(root: Path, *args: str, check: bool = True) -> str:
    try:
        return run_git(root, list(args), check=check).stdout.strip()
    except GitError as exc:
        raise ExpError(str(exc)) from None


def _branch_sha(root: Path, branch: str) -> str | None:
    res = run_git(
        root, ["rev-parse", "--verify", "-q", f"refs/heads/{branch}^{{commit}}"], check=False
    )
    return res.stdout.strip() if res.returncode == 0 else None


def _log_text(root: Path, ref: str) -> str | None:
    res = run_git(root, ["show", f"{ref}:{LOG}"], check=False)
    return res.stdout if res.returncode == 0 else None


def log_rows(path: Path | str, ref: str | None = None) -> list[dict[str, str]]:
    """The rows of `experiments/LOG.md` as committed at `ref` (default: the project's default
    branch), read from git without a checkout. The merge gate reads its baseline here."""
    root = project_root(path)
    ref = ref or guard.default_branch(root)
    text = _log_text(root, ref)
    if text is None:
        raise ExpError(f"no experiment log at {ref!r}: {LOG} is not committed there")
    try:
        return explog.split(text)[1]
    except explog.LogError as exc:
        raise ExpError(f"{LOG} at {ref!r}: {exc}") from None


def rows_elsewhere(root: Path) -> list[tuple[str, dict[str, str]]]:
    """`(place, row)` of the log of every branch, then of the primary checkout as it is on disk
    (place `""`: maybe not committed). Branches people work on come before remote ones and the
    branches of experiments. A line that is no row is left out: another branch may be broken."""
    refs = _git(root, "for-each-ref", "--format=%(refname:short)", "refs/heads", "refs/remotes")
    names = sorted(refs.splitlines(), key=lambda r: (is_experiment_branch(r), "/" in r))
    found: list[tuple[str, str]] = []
    if names:
        text = _git(root, "grep", "--no-color", "--no-line-number", "--no-column", "-E",
                    r"^\| *E[0-9]{3,} *\|", *names, "--", LOG, check=False)  # fmt: skip
        by_ref: dict[str, list[str]] = {}
        for line in text.splitlines():  # <branch>:experiments/LOG.md:| E001 | ...
            ref, _, row_text = line.split(":", 2)
            by_ref.setdefault(ref, []).append(row_text)
        found = [(ref, line) for ref in names for line in by_ref.get(ref, [])]
    log = root / LOG
    if log.is_file():
        found += [("", line) for line in log.read_text(encoding="utf-8").splitlines()]
    return [(place, row) for place, line in found if (row := explog.parse_row(line))]


def free_id(path: Path | str, rows: list[dict[str, str]]) -> str:
    """The next ID that neither `rows` (the log the caller writes to), nor a branch, nor an
    experiment that runs in its worktree uses. Without a git repository only `rows` count."""
    if not is_repo(path):
        return explog.next_id(rows)
    root = project_root(path)
    return explog.next_id(_taken_ids(root, rows, registry.entries(root)))


def _taken_ids(
    root: Path, rows: list[dict[str, str]], items: registry.Entries
) -> list[dict[str, str]]:
    """Rows for `explog.next_id`: the log, the log of every other branch and of the checkout, and
    every ID a registry entry or an experiment branch already uses."""
    ids = {r["ID"] for r in rows} | set(items) | {r["ID"] for _, r in rows_elsewhere(root)}
    refs = _git(root, "for-each-ref", "--format=%(refname:short)", f"refs/heads/{BRANCH_PREFIX}",
                f"refs/heads/{ARCHIVE_PREFIX}")  # fmt: skip
    for ref in refs.splitlines():
        found = ref.removeprefix(BRANCH_PREFIX).removeprefix(ARCHIVE_PREFIX).split("-")[0]
        if explog.ID_RE.match(found):
            ids.add(found)
    return [{"ID": i} for i in ids]


def bring(place: str, base: str) -> str:
    """How a row of the log at `place` (a name `rows_elsewhere` gives) gets to branch `base`."""
    if place:
        return f"`git switch {base}`, then `git merge {place}`"
    return f"commit {LOG} on {base}"


def _id_in_use(root: Path, exp_id: str, items: registry.Entries) -> bool:
    if exp_id in items or worktree_path(root, exp_id).exists():
        return True
    patterns = (f"refs/heads/{BRANCH_PREFIX}{exp_id}-*", f"refs/heads/{ARCHIVE_PREFIX}{exp_id}")
    return bool(_git(root, "for-each-ref", "--format=%(refname)", *patterns))


def _check_base_clean(root: Path, base: str) -> None:
    """Refuse when the base branch is checked out somewhere with uncommitted changes."""
    for wt in worktrees.list_worktrees(root):
        if wt["branch"] == base and wt["dirty"]:
            files = ", ".join(f["path"] for f in changed_files(wt["path"])[:5])
            raise ExpError(
                f"{base} has uncommitted changes ({files}) in {wt['path']}: commit or stash "
                "them first, so the experiment starts from what you see"
            )


def _plan(
    root: Path, exp_id: str | None, hypothesis: str | None, base: str, items: registry.Entries
) -> tuple[str, str, bool]:
    """`(id, hypothesis, adopt)`: the ID and text to use, and whether the log row already exists."""
    text = " ".join((hypothesis or "").split())
    if hypothesis is not None and not text:
        raise ExpError("the hypothesis is empty: say what you expect and why")
    rows = explog.split(_log_text(root, base) or "")[1] if _log_text(root, base) else []
    if exp_id is None:
        if not text:
            raise ExpError('an experiment needs a hypothesis: dlnet exp start "what you expect"')
        return explog.next_id(_taken_ids(root, rows, items)), text, False
    check_id(exp_id)
    if _id_in_use(root, exp_id, items):
        raise ExpError(
            f"{exp_id} already exists (a worktree, branch or registry entry): pick another ID"
        )
    row = next((r for r in rows if r["ID"] == exp_id), None)
    if row is None:
        places = [place for place, r in rows_elsewhere(root) if r["ID"] == exp_id]
        if places:
            raise ExpError(
                f"{exp_id} is in the log of {places[0] or 'the working copy'}, not of {base!r}: "
                + bring(places[0], base)
                + ", then start it; or pick another ID"
            )
        if not text:
            raise ExpError(
                f'{exp_id} is not in the log and needs a hypothesis: dlnet exp start {exp_id} "..."'
            )
        return exp_id, text, False
    if text:
        raise ExpError(f"{exp_id} is already in the log: omit the hypothesis to start that row")
    if row["status"] != "planned":
        raise ExpError(
            f"{exp_id} is not planned (status {row['status']}): only a planned row can start"
        )
    return exp_id, row["hypothesis"], True


def _project_name(root: Path) -> str:
    return str(gitproject.read_config(root).get("name") or root.name)


def start(
    path: Path | str,
    hypothesis: str | None = None,
    exp_id: str | None = None,
    *,
    base: str | None = None,
    agent: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Create the worktree of an experiment and return its registry entry (plus `abs_path`).

    Creates the LOG row and `configs/exp/<ID>.yaml` (through `project.experiments.new_experiment`)
    and commits them as the first commit of branch `dlnet/exp/<ID>-<slug>`, a `git worktree` at
    `.dlnet/worktrees/<ID>`, links the project's data and registers everything. `exp_id` None takes
    the next free number; a given ID with no hypothesis starts that `planned` row of the log.
    `base` is the branch to start from (default: the project's default branch). `ExpError` when the
    project is not a git research project, the base is dirty, the ID is taken or the agent unknown.
    Safe to call from several processes at once."""
    if agent is not None and agent not in AGENTS:
        raise ExpError(f"unknown agent {agent!r}: one of {', '.join(AGENTS)}")
    root = project_root(path)
    base = base or guard.default_branch(root)
    base_sha = _branch_sha(root, base)
    if base_sha is None:
        raise ExpError(f"base {base!r} is not a branch of this repository: use --from <branch>")
    if _log_text(root, base) is None:
        raise ExpError(
            f"not a research project: {LOG} is not committed on {base!r} (dlnet project new)"
        )
    ensure_excluded(root)
    with registry.locked(root):
        items = registry.entries(root)
        _check_base_clean(root, base)
        exp_id, text, adopt = _plan(root, exp_id, hypothesis, base, items)
        branch = branch_name(exp_id, text)
        wt = worktree_path(root, exp_id)
        wt.parent.mkdir(parents=True, exist_ok=True)
        _git(root, "worktree", "add", "-b", branch, str(wt), base_sha)
        try:
            link_data(root, wt)
            if not adopt:
                experiments.new_experiment(wt, text, exp_id=exp_id)
                _git(wt, "add", "--", LOG, f"configs/exp/{exp_id}.yaml")
                _git(wt, "commit", "-q", "-m", f"exp({exp_id}): plan: {text}")
            entry = {
                "id": exp_id, "hypothesis": text, "branch": branch,
                "path": f"{WORKTREES_REL}/{exp_id}", "base": base, "base_sha": base_sha,
                "agent": agent or "", "model": model or "", "state": "active",
                "mlflow_experiment": f"{_project_name(root)}/{exp_id}",
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "agents": [],
            }  # fmt: skip
            registry.update(root, lambda e: e.__setitem__(exp_id, entry), hold=False)
        except BaseException:
            run_git(root, ["worktree", "remove", "--force", str(wt)], check=False)
            run_git(root, ["branch", "-D", branch], check=False)
            raise
    return {**entry, "abs_path": str(wt.resolve())}


# ------------------------------------------------------------------------------------ reading


def get(path: Path | str, exp_id: str) -> dict[str, Any]:
    """The registry entry of `exp_id` plus `abs_path`; `ExpError` when there is none."""
    root = project_root(path)
    entry = registry.require(root, exp_id)
    return {**entry, "abs_path": str((root / entry["path"]).resolve())}


def read_runs(folder: Path, relative_to: Path) -> list[dict[str, Any]]:
    """Every `run.json` under `folder` as a run record (paths relative to `relative_to`)."""
    out: list[dict[str, Any]] = []
    for file in sorted(folder.rglob("run.json")) if folder.is_dir() else []:
        try:
            info = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(info, dict):
                raise TypeError("not a JSON object")
            metrics = info.get("metrics")
        except (ValueError, TypeError) as exc:  # a run that cannot be read is listed, never skipped
            out.append({
                "path": file.relative_to(relative_to).as_posix(), "id": folder.name, "commit": "",
                "dirty": False, "seed": None, "status": "unreadable", "metrics": {}, "exp": "",
                "branch": "", "data": "", "epochs": None, "split_sha256": "", "error": str(exc),
            })  # fmt: skip
            continue
        out.append({
            "path": file.relative_to(relative_to).as_posix(), "id": info.get("id", folder.name),
            "commit": info.get("commit", ""), "dirty": bool(info.get("dirty", False)),
            "seed": info.get("seed"), "status": info.get("status", ""),
            "metrics": metrics if isinstance(metrics, dict) else {}, "exp": info.get("exp", ""),
            "branch": info.get("branch", ""), "data": info.get("data", ""),
            "epochs": info.get("epochs"), "split_sha256": info.get("split_sha256", ""),
        })  # fmt: skip
    return out


def _runs(wt: Path, exp_id: str) -> list[dict[str, Any]]:
    return read_runs(wt / "runs" / exp_id, wt)


def runs(path: Path | str, exp_id: str) -> list[dict[str, Any]]:
    """Every run of the experiment (`runs/<ID>/run.json` and `runs/<ID>/**/run.json` in its
    worktree): `path, id, commit, dirty, seed, status, metrics, exp, branch, data, epochs,
    split_sha256`, sorted by path. The merge gate checks `commit` (clean, on the branch), `seed`,
    and `data`, `epochs`, `split_sha256` against the baseline's runs."""
    root = project_root(path)
    return _runs((root / registry.require(root, exp_id)["path"]), exp_id)


def _view(root: Path, entry: dict[str, Any], procs: list[dict[str, Any]]) -> dict[str, Any]:
    wt = root / entry["path"]
    view: dict[str, Any] = {**entry, "abs_path": str(wt.resolve()), "exists": wt.is_dir()}
    view.update(head="", detached=False, dirty=False, changed=0, merging=False, conflicts=[])
    tip = _branch_sha(root, entry["base"]) or ""
    view.update(base_tip=tip, ahead=0, behind=0, merge_base="")
    view["running"] = running_in(root, entry["id"], procs=procs)
    if not view["exists"]:
        return view
    st = status(wt)
    view.update(
        head=_git(wt, "rev-parse", "HEAD"), detached=st["detached"], dirty=not st["clean"],
        changed=len(st["changed"]), merging=st["merging"], conflicts=st["conflicts"],
    )  # fmt: skip
    if tip:
        counts = _git(wt, "rev-list", "--left-right", "--count", f"HEAD...{tip}").split()
        view.update(ahead=int(counts[0]), behind=int(counts[1]))
        view["merge_base"] = _git(wt, "merge-base", "HEAD", tip, check=False)
    return view


def status_of(path: Path | str, exp_id: str) -> dict[str, Any]:
    """Everything about one experiment: the registry entry, `abs_path`, `exists`, `head`,
    `detached`, `dirty`, `changed`, `merging`, `conflicts`, `base_tip` (where the base branch is
    now), `ahead`/`behind` it, `merge_base`, `running` (see `running_in`), `log` (its row on the
    experiment's branch) and `runs`."""
    root = project_root(path)
    view = _view(root, registry.require(root, exp_id), scan_processes())
    wt = Path(view["abs_path"])
    view["log"] = None
    if view["exists"]:
        try:
            view["log"] = next((r for r in explog.read_rows(wt / LOG) if r["ID"] == exp_id), None)
        except (OSError, ValueError):
            view["log"] = None
    view["runs"] = _runs(wt, exp_id) if view["exists"] else []
    return view


def list_experiments(path: Path | str) -> list[dict[str, Any]]:
    """Every registered experiment, as in `status` without `log` and `runs`; `running` is the
    number of things running there. Sorted by ID."""
    root = project_root(path)
    procs = scan_processes()
    rows = []
    for exp_id, entry in sorted(registry.entries(root).items()):
        view = _view(root, entry, procs)
        view["running"] = len(view["running"])
        rows.append(view)
    return rows


def other_worktrees(path: Path | str) -> list[dict[str, Any]]:
    """The worktrees of `dlnet worktree add` (`.dlnet/worktree/<name>`, singular): listed, never
    experiments."""
    root = project_root(path)
    legacy = str((root / LEGACY_REL).resolve())
    return [w for w in worktrees.list_worktrees(root) if w["path"].startswith(legacy + os.sep)]


# ------------------------------------------------------------------------------------ update


def _restore(root: Path, entry: dict[str, Any]) -> None:
    wt = root / entry["path"]
    if _branch_sha(root, entry["branch"]) is None:
        raise ExpError(f"branch {entry['branch']} is gone: the experiment cannot be restored")
    _git(root, "worktree", "prune")
    _git(root, "worktree", "add", str(wt), entry["branch"])


def _union_log(wt: Path) -> bool:
    """Resolve a conflict in `experiments/LOG.md` by row (union by ID) and stage it; False when
    both sides changed the same row, in which case the conflict stays for the user. No other file
    is ever resolved here."""
    stages = [run_git(wt, ["show", f":{n}:{LOG}"], check=False) for n in (1, 2, 3)]
    if stages[1].returncode or stages[2].returncode:
        return False
    base = stages[0].stdout if stages[0].returncode == 0 else None
    try:
        text = explog.merge_text(base, stages[1].stdout, stages[2].stdout)
    except explog.LogError:
        return False
    (wt / LOG).write_text(text, encoding="utf-8")
    _git(wt, "add", "--", LOG)
    return True


def update(path: Path | str, exp_id: str) -> dict[str, Any]:
    """Merge the base branch into the experiment (`git merge --no-ff`), after restoring a worktree
    whose folder was deleted by hand.

    Returns `{id, ok, merged, restored, conflicts, merging, path, synced_sha, log_union}`. The one
    file resolved for you is `experiments/LOG.md`, by row (union by ID, `explog.merge_text`;
    `log_union` says it was needed) when the two sides changed different IDs. Any other conflict,
    and the same ID changed on both sides, is never resolved: `ok` is False, `conflicts` lists the
    files and the merge stays open in the worktree for `dlnet git resolve --repo <path>`. `ExpError` when the tree has uncommitted changes, HEAD
    is detached, a merge is already open, the base branch is gone or something runs in the worktree."""
    root = project_root(path)
    entry = registry.require(root, exp_id)
    wt = root / entry["path"]
    restored = not wt.is_dir()
    if restored:
        _restore(root, entry)
    st = status(wt)
    if st["merging"]:
        raise ExpError(
            f"{exp_id} has a merge in progress: finish it "
            f"({command_line('dlnet', 'git', 'resolve', '--repo', wt)}) first"
        )
    if st["detached"]:
        raise ExpError(
            f"{exp_id} is on a detached HEAD: `git checkout {entry['branch']}` in {wt} first"
        )
    if not st["clean"]:
        raise ExpError(f"{exp_id} has uncommitted changes: commit them first")
    busy = blocking(root, exp_id)
    if busy:
        raise ExpError(f"something runs in {wt} ({describe(busy)}): stop it, then update")
    tip = _branch_sha(root, entry["base"])
    if tip is None:
        raise ExpError(f"base {entry['base']!r} is not a branch of this repository any more")
    link_data(root, wt)
    res = run_git(wt, ["merge", "--no-ff", "--no-edit", entry["base"]], check=False)
    after = status(wt)
    union = False
    if res.returncode != 0 and LOG in after["conflicts"]:
        union = _union_log(wt)
        after = status(wt)
        if union and after["merging"] and not after["conflicts"]:
            res = run_git(wt, ["commit", "--no-edit"], check=False)
            after = status(wt)
    ok = res.returncode == 0
    out = {"id": exp_id, "ok": ok, "merged": False, "restored": restored,
           "conflicts": after["conflicts"], "merging": after["merging"], "path": str(wt),
           "synced_sha": "", "log_union": union}  # fmt: skip
    if ok:
        out["merged"] = union or "Already up to date" not in res.stdout
        out["synced_sha"] = tip
        registry.update(root, lambda e: e[exp_id].__setitem__("synced_sha", tip))
    elif not after["merging"]:
        raise ExpError((res.stderr or res.stdout).strip() or "git merge failed")
    return out
