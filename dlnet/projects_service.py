"""Service layer under the Projects pages of the dashboard (`/api/projects/*`).

It calls `dlnet.gitops` (the same code as `dlnet project|git|worktree|github|version`) and adds only
what a page needs: the registered-projects check, input validation, the lane layout of the commit
graph, hunk-level diff and revert, and a JSON shape per page. The safety rules stay in gitops and are
never loosened here:

- only registered projects are served (`open_project` is the explicit way to add one);
- there is no force push and no way to delete a remote repository or branch from here: a `force` field
  in a request is ignored, so a push that is behind is refused;
- destructive actions (revert, drop a stash, delete a branch) need `confirm: true`; removing a dirty
  worktree needs its typed name; changing or choosing a repository visibility needs the visibility
  typed back (`confirm_visibility`), so the confirmation names it.

Functions taking a `body` are the POST routes; the others take the project path (GET routes).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .gitops import branch as gbranch
from .gitops import check as gcheck
from .gitops import commit as gcommit
from .gitops import github as ggh
from .gitops import guard as gguard
from .gitops import project, repo
from .gitops import resolve as gres
from .gitops import versions as gver
from .gitops import worktrees as gwt
from .project import template as ptemplate
from .service import ServiceError

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_STASH_RE = re.compile(r"^stash@\{\d+\}$")
_GITHUB_RE = re.compile(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$")
MAX_DIFF_BYTES = 200_000
MAX_DIFF_LINES = 2000
VISIBILITIES = ("public", "private")

_TEMPLATE_README = """# {name}

DLNet project ({kind}).

```bash
dlnet design --data data/{data} --budget 10m --out runs/first
```

Put raw data under `data/` (git-ignored) and keep notebooks and code in this repository.
"""
TEMPLATES = {"empty": ("", ""), "tabular": ("tabular", "table.csv"), "image": ("image", "images.npz"),
             "hsi": ("hsi", "scene.mat"), "hsi-sr": ("", "")}  # fmt: skip


def guard(fn: Callable[..., Any]) -> Callable[..., Any]:
    """gitops failures (a refused push, a git error, no `gh`) become `ServiceError`s the page can show."""

    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        try:
            return fn(*a, **k)
        except (repo.GitError, ggh.GhError) as e:
            raise repo.as_service_error(e) from None

    return wrapper


def _registered() -> set[str]:
    return {str(Path(i["path"]).resolve()) for i in project._load_registry(project.registry_path())}


def project_path(raw: Any) -> Path:
    """The folder of a registered project, or `ServiceError`."""
    if not raw:
        raise ServiceError("missing project path", error_id="E-ARGS-INVALID")
    p = Path(str(raw)).expanduser().resolve()
    if str(p) not in _registered():
        raise ServiceError(
            f"{p} is not a registered project: open it first", error_id="E-PATH-REFUSED"
        )
    return p


def _rel(file: Any) -> str:
    f = str(file or "")
    if not f or Path(f).is_absolute() or ".." in Path(f).parts:
        raise ServiceError("the file must be a path inside the project", error_id="E-PATH-REFUSED")
    return Path(f).as_posix()


def _branch_name(root: Path, name: Any) -> str:
    n = str(name or "").strip()
    if not n or n.startswith("-"):
        raise ServiceError("give a valid branch name", error_id="E-ARGS-INVALID")
    if repo.run_git(root, ["check-ref-format", "--branch", n], check=False).returncode != 0:
        raise ServiceError(f"{n!r} is not a valid branch name", error_id="E-ARGS-INVALID")
    return n


def _need_confirm(body: dict, what: str) -> None:
    if body.get("confirm") is not True:
        raise ServiceError(f"{what} needs confirm: true", error_id="E-ARGS-INVALID")


def github_slug(remotes: dict[str, str]) -> tuple[str, str]:
    """`(owner/repo, https url)` of the GitHub remote (origin first), or `("", "")`."""
    for name in sorted(remotes, key=lambda n: n != "origin"):
        m = _GITHUB_RE.search(remotes[name])
        if m:
            slug = f"{m.group(1)}/{m.group(2)}"
            return slug, f"https://github.com/{slug}"
    return "", ""


# ---------------------------------------------------------------------------- list, new, open


def _sync_state(st: dict[str, Any] | None, exists: bool) -> str:
    if not exists:
        return "missing"
    if st is None:
        return "no_git"
    if st["ahead"] and st["behind"]:
        return "diverged"
    return "ahead" if st["ahead"] else "behind" if st["behind"] else "up_to_date"


@guard
def list_projects() -> dict[str, Any]:
    rows = []
    for item in project._load_registry(project.registry_path()):
        pdir = Path(item["path"])
        exists = pdir.is_dir()
        st = repo.status(pdir) if exists and repo.is_repo(pdir) else None
        slug, url = github_slug(repo.remotes(pdir)) if st else ("", "")
        rows.append({
            "name": item["name"], "path": item["path"], "exists": exists,
            "branch": st["branch"] if st else "", "changed_count": len(st["changed"]) if st else 0,
            "ahead": st["ahead"] if st else 0, "behind": st["behind"] if st else 0,
            "github": slug, "github_url": url, "state": _sync_state(st, exists),
        })  # fmt: skip
    return {"projects": rows}


@guard
def open_project(body: dict) -> dict[str, Any]:
    raw = str(body.get("path") or "").strip()
    if not raw:
        raise ServiceError("choose a folder", error_id="E-ARGS-INVALID")
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise ServiceError(f"{p} is not a folder", error_id="E-PATH-REFUSED")
    return {"project": project.open_project(p)}


def _template_files(name: str, template: str) -> dict[str, str]:
    kind, data = TEMPLATES[template]
    return (
        {} if not kind else {"README.md": _TEMPLATE_README.format(name=name, kind=kind, data=data)}
    )


def _sr_project(target: Path, body: dict, git_init: bool) -> dict[str, Any]:
    """The template `hsi-sr`: the layout of `dlnet project new --template hsi-sr`, with the user's scene."""
    text = {k: str(body.get(k) or "").strip() for k in ("data", "cube_key", "scale")}
    if text["scale"] and not text["scale"].isdecimal():
        raise ServiceError(
            f"the scale is a whole number such as 4, not {text['scale']!r}",
            error_id="E-ARGS-INVALID",
        )
    try:
        made = ptemplate.create_project(
            target.name, target.parent, git=git_init, template="hsi-sr", data=text["data"] or None,
            cube_key=text["cube_key"] or None, scale=int(text["scale"]) if text["scale"] else None,
        )  # fmt: skip
    except ValueError as e:
        raise ServiceError(str(e), error_id="E-ARGS-INVALID") from None
    return {"name": made["name"], "path": made["path"], "data": made["data"],
            "branch": made["git"]["branch"] if made["git"] else ""}  # fmt: skip


@guard
def new_project(body: dict) -> dict[str, Any]:
    """The wizard: folder, template, git init (main + dev), agent memory, LFS, GitHub none|public|private."""
    name = str(body.get("name") or "").strip()
    folder = str(body.get("folder") or "").strip()
    if not NAME_RE.match(name):
        raise ServiceError(
            "the project name uses letters, digits, '.', '_' and '-'", error_id="E-ARGS-INVALID"
        )
    if not folder:
        raise ServiceError(
            "choose the folder that will hold the project", error_id="E-ARGS-INVALID"
        )
    template = str(body.get("template") or "empty")
    if template not in TEMPLATES:
        raise ServiceError(
            f"unknown template {template!r}; use {', '.join(TEMPLATES)}", error_id="E-ARGS-INVALID"
        )
    if body.get("data") and template != "hsi-sr":
        raise ServiceError(
            "a data file is taken by the super-resolution template only", error_id="E-ARGS-INVALID"
        )
    vis = str(body.get("github") or "none")
    if vis != "none" and vis not in VISIBILITIES:
        raise ServiceError("github must be none, public or private", error_id="E-ARGS-INVALID")
    git_init = body.get("git", True) is not False
    if vis != "none":
        if not git_init:
            raise ServiceError(
                "a GitHub repository needs git init: turn it on", error_id="E-ARGS-INVALID"
            )
        if body.get("confirm_visibility") != vis:
            raise ServiceError(
                f"type {vis!r} to confirm that the new GitHub repository is {vis}",
                error_id="E-ARGS-INVALID",
            )
    target = Path(folder).expanduser().resolve() / name
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ServiceError(f"{target} exists and is not empty", error_id="E-PATH-REFUSED")
    made = _sr_project(target, body, git_init) if template == "hsi-sr" else project.new_project(
        target, name=name, git_init=git_init,
        agent_memory=body.get("agent_memory", True) is not False,
        lfs=body.get("lfs", True) is not False,
        extra_files=_template_files(name, template),
    )  # fmt: skip
    out: dict[str, Any] = {"project": made, "github": None, "github_error": None}
    if vis != "none":
        try:
            out["github"] = ggh.create_repo(target, name, private=vis == "private", push=True)
        except ggh.GhError as e:
            out["github_error"] = str(e)  # the local project stays; the page says what failed
    return out


# ----------------------------------------------------------------------------------- the graph


def graph_lanes(commits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lane layout of a commit list (children before parents), one dict per commit:
    `col` (its lane), `into` (lanes that end at it: lines from above), `through` (lanes passing by),
    `out` (lanes its parents continue in: lines to below), `lanes` (width of the row)."""
    lanes: list[str | None] = []
    rows = []
    for c in commits:
        h = c["hash"]
        into = [i for i, x in enumerate(lanes) if x == h]
        if into:
            col = into[0]
        else:
            col = next((i for i, x in enumerate(lanes) if x is None), len(lanes))
            if col == len(lanes):
                lanes.append(None)
        through = [i for i, x in enumerate(lanes) if x is not None and x != h]
        for i in into:
            lanes[i] = None
        out = []
        for n, parent in enumerate(c["parents"]):
            joined = next((i for i, x in enumerate(lanes) if x == parent), None)
            if joined is None:
                joined = (
                    col
                    if n == 0
                    else next((i for i, x in enumerate(lanes) if x is None), len(lanes))
                )
                if joined == len(lanes):
                    lanes.append(None)
                lanes[joined] = parent
            out.append(joined)
        rows.append({"col": col, "into": into, "through": through, "out": out,
                     "lanes": max([col, *into, *through, *out]) + 1})  # fmt: skip
    return rows


@guard
def git_state(path: Any, limit: int = 40) -> dict[str, Any]:
    """Everything the Git and Sync page shows, in one request."""
    root = project_path(path)
    st = repo.status(root)
    log = repo.log_graph(root, limit=max(1, min(int(limit), 500)))
    lanes = graph_lanes(log)
    remotes = repo.remotes(root)
    slug, url = github_slug(remotes)
    return {
        **st, "path": str(root), "name": project.read_config(root).get("name") or root.name,
        "uncommitted": len(st["changed"]), "remotes": remotes, "github": slug, "github_url": url,
        "branches": gbranch.list_branches(root), "stashes": gbranch.stash_list(root),
        "versions": gver.list_versions(root),
        "log": [c | lane for c, lane in zip(log, lanes, strict=True)],
        "lane_count": max((x["lanes"] for x in lanes), default=1),
    }  # fmt: skip


@guard
def commit_files(path: Any, rev: Any) -> dict[str, Any]:
    root = project_path(path)
    r = str(rev or "").strip()
    if not r or r.startswith("-"):
        raise ServiceError("give a commit", error_id="E-ARGS-INVALID")
    show = ["show", "--name-status", "-z", "--format=", "-m", "--first-parent"]
    parts = iter(repo.run_git(root, [*show, "--end-of-options", r]).stdout.split("\0"))
    files = []
    for state in parts:
        if state:
            name = next(parts)  # a renamed or copied file has its old name first
            files.append({"status": state[:1], "path": next(parts) if state[0] in "RC" else name})
    return {"rev": r, "files": files, "diff": repo.diff(root, rev=r)[:MAX_DIFF_BYTES]}


def diff_of(path: Any, file: Any, rev: Any) -> dict[str, Any]:
    """The diff route: one commit (`rev`) or one changed file (`file`)."""
    if rev:
        return commit_files(path, rev)
    return file_diff(path, file)


# ------------------------------------------------------------------------------ diff and revert


def _hunks(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Split a unified diff of one file into its header lines and hunks (`@@` blocks)."""
    head: list[str] = []
    hunks: list[dict[str, Any]] = []
    for ln in text.removesuffix("\n").split("\n"):  # only there: a line may hold a form feed
        if ln.startswith("@@ "):
            hunks.append({"index": len(hunks), "header": ln, "lines": []})
        elif hunks:
            hunks[-1]["lines"].append(ln)
        else:
            head.append(ln)
    return head, hunks


def _patch(head: list[str], hunk: dict[str, Any]) -> str:
    return "\n".join([*head, hunk["header"], *hunk["lines"]]) + "\n"


def _tracked(root: Path, rel: str) -> bool:
    return (
        repo.run_git(
            root, ["ls-files", "--error-unmatch", "--", repo.literal(rel)], check=False
        ).returncode
        == 0
    )


def _in_head(root: Path, rel: str) -> bool:
    """False for a file that was only staged so far, and in a repository without a commit."""
    return repo.run_git(root, ["cat-file", "-e", f"HEAD:{rel}"], check=False).returncode == 0


def _tracked_diff(root: Path, rel: str) -> tuple[str, bool]:
    """The unstaged diff of a tracked file, else the staged one; `(text, staged)`."""
    text = repo.diff(root, path=rel)
    if text:
        return text, False
    return repo.diff(root, path=rel, staged=True), True


@guard
def file_diff(path: Any, file: Any) -> dict[str, Any]:
    root = project_path(path)
    rel = _rel(file)
    base = {"file": rel, "binary": False, "untracked": False, "revertable": False, "hunks": []}
    if not _tracked(root, rel):
        full = root / rel
        if not full.is_file():
            return base
        size = full.stat().st_size
        with full.open("rb") as fh:
            raw = fh.read(MAX_DIFF_BYTES)
        if b"\x00" in raw:
            return base | {"binary": True, "untracked": True}
        lines = ["+" + x for x in raw.decode("utf-8", errors="replace").splitlines()]
        if size > MAX_DIFF_BYTES or len(lines) > MAX_DIFF_LINES:
            lines = [*lines[:MAX_DIFF_LINES], f"... truncated ({size} bytes in all)"]
        hunk = {"index": 0, "header": "@@ new file @@", "lines": lines}
        return base | {"untracked": True, "hunks": [hunk]}
    text, _ = _tracked_diff(root, rel)
    _, hunks = _hunks(text)
    for h in hunks:
        if len(h["lines"]) > MAX_DIFF_LINES:
            h["lines"] = [*h["lines"][:MAX_DIFF_LINES], "... truncated"]
    binary = not hunks and "Binary files" in text
    return base | {"binary": binary, "revertable": True, "hunks": hunks}


@guard
def revert(body: dict) -> dict[str, Any]:
    """Throw away the changes of one hunk, or of the whole file (staged and unstaged). A file that is
    in no commit yet has nothing to go back to: it is unstaged and stays on disk."""
    root = project_path(body.get("path"))
    rel = _rel(body.get("file"))
    _need_confirm(body, "reverting changes")
    gguard.check_agent_write(root, "revert changes")
    if not _tracked(root, rel):
        raise ServiceError(
            "an untracked file cannot be reverted: delete it in Files", error_id="E-ARGS-INVALID"
        )
    name = repo.literal(rel)
    if body.get("hunk") is None:
        if _in_head(root, rel):
            repo.run_git(root, ["restore", "--source=HEAD", "--staged", "--worktree", "--", name])
        else:
            repo.run_git(root, ["reset", "-q", "--", name])
        return {"file": rel, "reverted": "file"}
    _, staged = _tracked_diff(root, rel)
    args = ["diff", *repo.PLAIN_DIFF, *(["--staged"] if staged else []), "--", name]
    head, hunks = _hunks(repo.git_bytes(root, args).stdout.decode("latin-1"))  # one letter per byte
    idx = int(body["hunk"])
    if not 0 <= idx < len(hunks):
        raise ServiceError(f"no such hunk: {idx}", error_id="E-ARGS-INVALID")
    args = ["apply", "-R", "--recount", *(["--index"] if staged else []), "-"]
    repo.git_bytes(root, args, _patch(head, hunks[idx]).encode("latin-1"))
    return {"file": rel, "reverted": "hunk", "hunk": idx}


# ------------------------------------------------------------------- commit, push, pull, resolve


@guard
def commit(body: dict) -> dict[str, Any]:
    """Commit the ticked files; with `push: true` push too (the push can be refused: the commit stays)."""
    root = project_path(body.get("path"))
    files = [_rel(f) for f in body.get("files") or []]
    if not files:
        raise ServiceError("select at least one file to commit", error_id="E-ARGS-INVALID")
    made = gcommit.commit(root, str(body.get("message") or ""), files=files)
    out: dict[str, Any] = {"commit": made, "push": None, "push_error": None}
    if body.get("push"):
        try:
            out["push"] = gcommit.push(
                root, override_reason=str(body.get("override_reason") or "") or None
            )
        except repo.GitError as e:
            out["push_error"] = str(e)
    return out


@guard
def push(body: dict) -> dict[str, Any]:
    """Push the current branch. Never forced: a `force` field is ignored, a push that is behind is refused."""
    root = project_path(body.get("path"))
    return gcommit.push(root, override_reason=str(body.get("override_reason") or "") or None)


@guard
def pull(body: dict) -> dict[str, Any]:
    return gcommit.pull(project_path(body.get("path")))


@guard
def conflicts(path: Any) -> dict[str, Any]:
    root = project_path(path)
    files = []
    for rel in gres.list_conflicts(root):
        hunks = [{k: h[k] for k in ("index", "ours_label", "theirs_label", "ours", "theirs")}
                 for h in gres.file_hunks(root, rel)]  # fmt: skip
        files.append({"path": rel, "kind": gres.kind_of(root, rel), "hunks": hunks})
    return {"merging": repo.status(root)["merging"], "files": files}


@guard
def resolve(body: dict) -> dict[str, Any]:
    root = project_path(body.get("path"))
    if body.get("complete"):
        return gres.complete_merge(root, message=str(body.get("message") or "") or None)
    rel = _rel(body.get("file"))
    choice = str(body.get("choice") or "")
    if choice not in gres.CHOICES:
        raise ServiceError(
            f"choice must be one of {', '.join(gres.CHOICES)}", error_id="E-ARGS-INVALID"
        )
    if body.get("hunk") is None:
        return gres.resolve_file(root, rel, choice)
    return gres.resolve_hunk(root, rel, int(body["hunk"]), choice)


# --------------------------------------------------------------- branches, stash, versions


@guard
def branch(body: dict) -> dict[str, Any]:
    root = project_path(body.get("path"))
    op = str(body.get("op") or "")
    if op not in ("create", "switch", "delete"):
        raise ServiceError(f"unknown branch operation {op!r}", error_id="E-ARGS-INVALID")
    name = _branch_name(root, body.get("name"))
    if op == "create":
        return gbranch.create_branch(root, name)
    if op == "switch":
        return gbranch.switch_branch(root, name, stash=bool(body.get("stash")))
    _need_confirm(body, "deleting a branch")
    return gbranch.delete_branch(root, name)  # `git branch -d`: only a merged branch goes


@guard
def stash(body: dict) -> dict[str, Any]:
    root = project_path(body.get("path"))
    op = str(body.get("op") or "")
    if op not in ("save", "apply", "drop"):
        raise ServiceError(f"unknown stash operation {op!r}", error_id="E-ARGS-INVALID")
    if op == "save":
        return gbranch.stash_save(root, str(body.get("message") or "") or None)
    ref = str(body.get("ref") or "stash@{0}")
    if not _STASH_RE.match(ref):
        raise ServiceError(
            f"{ref!r} is not a stash reference (stash@{{0}})", error_id="E-ARGS-INVALID"
        )
    if op == "apply":
        return gbranch.stash_apply(root, ref)
    _need_confirm(body, "dropping a stash")
    return gbranch.stash_drop(root, ref)


@guard
def version(body: dict) -> dict[str, Any]:
    root = project_path(body.get("path"))
    op = str(body.get("op") or "")
    tag = str(body.get("tag") or "")
    if op == "create":
        return gver.create_version(root, tag, str(body.get("message") or ""))
    if (
        op == "restore"
    ):  # a new commit with that version's files; uncommitted work is backed up first
        return gver.restore_version(root, tag)
    raise ServiceError(f"unknown version operation {op!r}", error_id="E-ARGS-INVALID")


# -------------------------------------------------------------------------------- worktrees


@guard
def worktrees(path: Any) -> dict[str, Any]:
    return {"worktrees": gwt.list_worktrees(project_path(path))}


@guard
def worktree(body: dict) -> dict[str, Any]:
    root = project_path(body.get("path"))
    op = str(body.get("op") or "")
    name = str(body.get("name") or "")
    if op == "add":
        return gwt.add_worktree(
            root,
            name,
            branch=str(body.get("branch") or "") or None,
            base=str(body.get("base") or "") or None,
        )
    if op == "remove":
        force = bool(body.get("force"))
        if force and body.get("confirm_name") != name:
            raise ServiceError(
                f"type the worktree name {name!r} to remove it with its changes",
                error_id="E-ARGS-INVALID",
            )
        return gwt.remove_worktree(root, name, force=force)
    raise ServiceError(f"unknown worktree operation {op!r}", error_id="E-ARGS-INVALID")


# ---------------------------------------------------------------------------- GitHub, health


@guard
def github(path: Any) -> dict[str, Any]:
    """Sign-in state, the repository as GitHub reports it now, and issues / PRs / releases (read only)."""
    root = project_path(path)
    slug, url = github_slug(repo.remotes(root))
    out: dict[str, Any] = {"slug": slug, "url": url, "linked": False, "repo": None, "repo_error": "",
                           "issues": [], "prs": [], "releases": [], "errors": []}  # fmt: skip
    try:
        out["auth"] = ggh.auth_status(root) | {"missing": False}
    except ggh.GhError as e:
        out["auth"] = {"authenticated": False, "account": None, "raw": str(e), "missing": True}
    if not slug or not out["auth"]["authenticated"]:
        return out
    try:
        out["repo"] = ggh.check_visibility(root)
        out["linked"] = True
    except ggh.GhError as e:
        out["repo_error"] = str(e)
        return out
    for key, fn in (
        ("issues", ggh.list_issues),
        ("prs", ggh.list_prs),
        ("releases", ggh.list_releases),
    ):
        try:
            out[key] = fn(root)
        except ggh.GhError as e:
            out["errors"].append(f"{key}: {e}")
    return out


@guard
def visibility(body: dict) -> dict[str, Any]:
    """Make the repository public or private. The visibility must be typed back (`confirm_visibility`)."""
    root = project_path(body.get("path"))
    vis = str(body.get("visibility") or "")
    if vis not in VISIBILITIES:
        raise ServiceError("visibility must be public or private", error_id="E-ARGS-INVALID")
    if body.get("confirm_visibility") != vis:
        raise ServiceError(
            f"type {vis!r} to confirm making the repository {vis}", error_id="E-ARGS-INVALID"
        )
    return ggh.set_visibility(root, vis, confirm=True)


@guard
def health(path: Any) -> dict[str, Any]:
    root = project_path(path)
    return {
        "path": str(root),
        "check": gcheck.check_project(root),
        "config": project.read_config(root),
    }
