"""CLI for `dlnet project|git|worktree|github|version` (registered in `dlnet/cli.py`).

Commands:
    dlnet project new|open|list|check|config|promote|exp
    dlnet git status|diff|log|commit|push|pull|branch|stash|resolve
    dlnet worktree list|add|remove
    dlnet github auth|repo|visibility|issue|pr|release
    dlnet version create|restore|release
"""

from __future__ import annotations

import json
from typing import Any

from ..cli_util import EXIT_FAIL, CliError, command_line
from ..project import check as research_check
from ..project import experiments, promote, template
from . import branch, commit, github, project, repo, resolve, versions, worktrees

COMMANDS = ("project", "git", "worktree", "github", "version")


def _add_common(p: Any) -> None:
    p.add_argument("--repo", default=".", help="project or git repository folder (default: .)")
    p.add_argument("--json", action="store_true", help="print JSON output")


def add_parsers(sub: Any) -> None:
    """Register `project`, `git`, `worktree`, `github`, and `version` on `build_parser()`."""
    # dlnet project
    pp = sub.add_parser(
        "project",
        help="create (research template or plain repository), open, list, check, configure, "
        "promote a lab, or add an experiment",
    )
    pp.add_argument(
        "action",
        choices=["new", "open", "list", "check", "config", "promote", "exp"],
        help="project action",
    )
    pp.add_argument(
        "target",
        nargs="?",
        help="new: project name (research) or folder (bare); open: folder; "
        "promote: lab folder; exp: `new`",
    )
    pp.add_argument("hypothesis", nargs="?", help='exp new: the hypothesis, quoted ("...")')
    pp.add_argument(
        "--template",
        choices=["research", "hsi-sr", "bare"],
        default="research",
        help="new: research = the long-running layout (default); "
        "hsi-sr = the same layout for hyperspectral super-resolution, with the data protocol, metrics, "
        "classical methods and a first network; "
        "bare = dlnet.project.yaml, AGENTS.md and git branches only",
    )
    pp.add_argument(
        "--data",
        help="new --template hsi-sr: the scene (.mat, .npz or .npy, rows x columns x bands); it is "
        "copied into the project's data/ (default: a small synthetic scene to start with)",
    )
    pp.add_argument(
        "--cube-key",
        help="new --template hsi-sr: name of the array in --data, when it holds several",
    )
    pp.add_argument(
        "--scale", type=int, help="new --template hsi-sr: upsampling factor (default: 4)"
    )
    pp.add_argument("--dest", help="new (not bare): parent folder of the project (default: .)")
    pp.add_argument("--git", action="store_true", help="new (not bare): git init, first commit")
    pp.add_argument(
        "--github",
        help="new (not bare): `create` a GitHub repository (your gh) or link `owner/name`",
    )
    pp.add_argument(
        "--visibility",
        choices=["public", "private"],
        default="public",
        help="new --github create: repository visibility",
    )
    pp.add_argument("--name", help="new (bare): project name (default: folder name)")
    pp.add_argument("--no-git", action="store_true", help="new: skip git init")
    pp.add_argument("--default-branch", default="main", help="new: initial default branch")
    pp.add_argument("--work-branch", default="dev", help="new: working branch created after init")
    pp.add_argument("--set", action="append", default=[], help="config: key=value pair to update")
    _add_common(pp)

    # dlnet git
    gp = sub.add_parser(
        "git",
        help="repository operations: status, diff, log, commit, push, pull, branch, stash, resolve",
    )
    gp.add_argument(
        "action",
        choices=["status", "diff", "log", "commit", "push", "pull", "branch", "stash", "resolve"],
        help="git action",
    )
    gp.add_argument("targets", nargs="*", default=[], help="commit: file paths; resolve: file path")
    gp.add_argument("-m", "--message", default="", help="commit/stash/resolve: message")
    gp.add_argument("--all", action="store_true", help="commit: stage all changes")
    gp.add_argument("--path", help="diff: limit diff to a path")
    gp.add_argument("--staged", action="store_true", help="diff: show staged changes")
    gp.add_argument("--rev", help="diff: show diff for a commit revision")
    gp.add_argument("--limit", type=int, default=30, help="log: maximum commits to show")
    gp.add_argument("--remote", default="origin", help="push/pull: remote name")
    gp.add_argument("--branch", help="push/pull: branch name")
    gp.add_argument(
        "--force", action="store_true", help="push: force push (requires --confirm-force)"
    )
    gp.add_argument(
        "--confirm-force",
        help="push --force: typed confirmation `force-push:<branch>`",
    )
    gp.add_argument(
        "--override-reason", help="push: reason to override first-push project check errors"
    )
    gp.add_argument("--no-backup", action="store_true", help="pull: skip safety backup commit")
    gp.add_argument(
        "--op",
        default="list",
        help="branch: list|create|switch|delete|compare; stash: list|save|apply|pop|drop",
    )
    gp.add_argument("--name", help="branch: branch name; stash: stash ref (e.g. stash@{0})")
    gp.add_argument("--base", default="main", help="branch compare: base branch")
    gp.add_argument("--stash", action="store_true", help="branch switch: auto-stash dirty changes")
    gp.add_argument("--choice", choices=list(resolve.CHOICES), help="resolve: conflict choice")
    gp.add_argument(
        "--hunk", type=int, help="resolve: 0-based hunk index (omit to resolve whole file)"
    )
    gp.add_argument("--complete", action="store_true", help="resolve: commit the resolved merge")
    _add_common(gp)

    # dlnet worktree
    wp = sub.add_parser(
        "worktree",
        help="manage git worktrees under <repo>/.dlnet/worktree/<name>",
    )
    wp.add_argument("action", choices=["list", "add", "remove"], help="worktree action")
    wp.add_argument("name", nargs="?", help="add/remove: worktree name (or path for remove)")
    wp.add_argument("--branch", help="add: branch name to create or check out")
    wp.add_argument("--base", help="add: base commit or branch for a new branch")
    wp.add_argument("--force", action="store_true", help="remove: force removal with dirty files")
    _add_common(wp)

    # dlnet github
    ghp = sub.add_parser(
        "github",
        help="GitHub operations via the user's `gh` CLI: auth, repo, visibility, issue, pr, release",
    )
    ghp.add_argument(
        "action",
        choices=["auth", "repo", "visibility", "issue", "pr", "release"],
        help="GitHub action",
    )
    ghp.add_argument("target", nargs="?", help="repo: name or owner/repo; release: tag name")
    ghp.add_argument(
        "--op",
        default="view",
        help="repo: view|create|delete; release: list|create",
    )
    ghp.add_argument(
        "--private",
        action="store_true",
        help="repo create: make repository private (default: public)",
    )
    ghp.add_argument("--description", default="", help="repo create: repository description")
    ghp.add_argument(
        "--push", action="store_true", help="repo create: push current branch after creating"
    )
    ghp.add_argument(
        "--set", dest="set_vis", choices=["public", "private"], help="visibility: target visibility"
    )
    ghp.add_argument(
        "--confirm", action="store_true", help="visibility --set: explicit confirmation"
    )
    ghp.add_argument("--confirm-delete", help="repo delete: typed confirmation matching owner/repo")
    ghp.add_argument("--state", default="open", help="issue/pr: open|closed|all")
    ghp.add_argument("--limit", type=int, default=30, help="issue/pr/release: maximum items")
    ghp.add_argument("--title", default="", help="release create: release title")
    ghp.add_argument("--notes", default="", help="release create: release notes")
    _add_common(ghp)

    # dlnet version
    vp = sub.add_parser(
        "version",
        help="version tags: create, restore as a new commit, or publish a GitHub release",
    )
    vp.add_argument("action", choices=["create", "restore", "release"], help="version action")
    vp.add_argument("tag", help="version tag name (e.g. v1.0)")
    vp.add_argument("-m", "--message", default="", help="create: tag message; release: notes")
    vp.add_argument("--title", default="", help="release: release title")
    vp.add_argument("--no-backup", action="store_true", help="restore: skip safety backup commit")
    vp.add_argument(
        "--no-push", action="store_true", help="release: do not push tag before release"
    )
    _add_common(vp)


def _emit(args: Any, payload: Any, text: str) -> None:
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(text)


def _need(val: str | None, what: str) -> str:
    if not val:
        raise CliError(f"missing required argument: {what}", error_id="E-ARGS-INVALID")
    return val


def _run_project(args: Any) -> int:
    act = args.action
    of_sr = (args.data, args.cube_key, args.scale) != (None, None, None)
    if act == "new" and of_sr and args.template != "hsi-sr":
        raise CliError(
            "--data, --cube-key and --scale belong to --template hsi-sr", error_id="E-ARGS-INVALID"
        )
    if act == "new" and args.template != "bare":
        res = template.create_project(
            _need(args.target, "project name"),
            args.dest,
            git=args.git,
            github=args.github,
            visibility=args.visibility,
            template=args.template,
            data=args.data,
            cube_key=args.cube_key,
            scale=args.scale,
        )
        start = 'dlnet project exp new "..."'
        if args.template == "hsi-sr":
            start = "python scripts/train.py E001"
        _emit(
            args,
            res,
            f"created {args.template} project {res['name']} at {res['path']} (package {res['package']})\n"
            + (f"data: {res['data']}\n" if "data" in res else "")
            + f"next: {command_line('cd', res['path'])} && "
            + ("" if res["git"] else 'git init -b main && git add -A && git commit -m "start" && ')
            + f"pip install -e . && {start}",
        )
        return 0
    if act == "promote":
        res = promote.promote_lab(args.repo, _need(args.target, "lab folder"))
        verb = "promoted" if res["created"] else "already promoted"
        _emit(args, res, f"{verb} {res['folder']} as {res['id']} ({len(res['updated'])} file(s))")
        return 0
    if act == "exp":
        if args.target != "new":
            raise CliError("project exp: the only action is `new`", error_id="E-ARGS-INVALID")
        res = experiments.new_experiment(args.repo, _need(args.hypothesis, "hypothesis"))
        _emit(args, res, f"{res['id']}: {res['config']} (commit it before training)")
        return 0
    if act == "new":
        target = _need(args.target, "folder path")
        res = project.new_project(
            target,
            name=args.name,
            git_init=not args.no_git,
            default_branch=args.default_branch,
            work_branch=args.work_branch,
        )
        _emit(
            args,
            res,
            f"created project {res['name']} at {res['path']} (branch {res['branch'] or 'none'})",
        )
        return 0
    if act == "open":
        target = _need(args.target, "folder path")
        res = project.open_project(target)
        _emit(args, res, f"opened project {res['name']} at {res['path']}")
        return 0
    if act == "list":
        rows = project.list_projects()
        lines = [f"{r['name']}  {r['branch'] or '-'}  {r['path']}" for r in rows]
        _emit(args, rows, "\n".join(lines) or "no registered projects")
        return 0
    if act == "check":
        rep = research_check.check_all(args.repo)
        _emit(args, rep, research_check.render(rep))
        return 0 if rep["ok"] else EXIT_FAIL
    # config
    if args.set:
        updates: dict[str, Any] = {}
        for pair in args.set:
            if "=" not in pair:
                raise CliError(
                    f"invalid --set {pair!r}; expected key=value", error_id="E-ARGS-INVALID"
                )
            k, v = pair.split("=", 1)
            updates[k.strip()] = v.strip()
        cfg = project.update_config(args.repo, updates)
    else:
        cfg = project.read_config(args.repo)
    _emit(args, cfg, "\n".join(f"{k}: {v}" for k, v in cfg.items()) or "no config entries")
    return 0


def _run_git_branch(args: Any) -> int:
    op = args.op
    if op == "list":
        rows = branch.list_branches(args.repo)
        _emit(args, rows, "\n".join(f"{'*' if b['current'] else ' '} {b['name']}" for b in rows))
    elif op == "create":
        res = branch.create_branch(args.repo, _need(args.name, "--name"))
        _emit(args, res, f"created branch {res['branch']}")
    elif op == "switch":
        res = branch.switch_branch(args.repo, _need(args.name, "--name"), stash=args.stash)
        _emit(args, res, f"switched to {res['branch']}")
    elif op == "delete":
        res = branch.delete_branch(args.repo, _need(args.name, "--name"))
        _emit(args, res, f"deleted branch {res['deleted']}")
    elif op == "compare":
        res = branch.compare_branches(args.repo, args.base, args.name or "HEAD")
        _emit(
            args,
            res,
            f"{res['head']} vs {res['base']}: +{res['ahead']}/-{res['behind']} ({len(res['files'])} files)",
        )
    else:
        raise CliError(f"unknown branch --op {op!r}", error_id="E-ARGS-INVALID")
    return 0


def _run_git_stash(args: Any) -> int:
    op = args.op
    ref = args.name or "stash@{0}"
    if op == "list":
        rows = branch.stash_list(args.repo)
        _emit(args, rows, "\n".join(f"{r['ref']}: {r['message']}" for r in rows) or "no stashes")
    elif op == "save":
        res = branch.stash_save(args.repo, args.message or None)
        _emit(args, res, res["output"] or "stashed")
    elif op in ("apply", "pop"):
        res = branch.stash_apply(args.repo, ref, pop=(op == "pop"))
        _emit(args, res, f"{op} {ref}")
    elif op == "drop":
        res = branch.stash_drop(args.repo, ref)
        _emit(args, res, f"dropped {ref}")
    else:
        raise CliError(f"unknown stash --op {op!r}", error_id="E-ARGS-INVALID")
    return 0


def _run_git_resolve(args: Any) -> int:
    if args.complete:
        res = resolve.complete_merge(args.repo, message=args.message or None)
        _emit(args, res, f"merge committed ({res['short']})")
        return 0
    if not args.targets:
        conflicts = resolve.list_conflicts(args.repo)
        _emit(args, {"conflicts": conflicts}, "\n".join(conflicts) or "no conflicts")
        return 0
    rel = args.targets[0]
    if not args.choice:
        hunks = resolve.file_hunks(args.repo, rel)
        kind = resolve.kind_of(args.repo, rel)
        say = f"{rel}: {len(hunks)} conflict hunk(s)"
        if kind == "whole":
            say = (f"{rel}: a binary file, or deleted on one side: take one side with "
                   "--choice mine or --choice theirs")  # fmt: skip
        _emit(args, {"path": rel, "kind": kind, "hunks": hunks}, say)
        return 0
    if args.hunk is not None:
        res = resolve.resolve_hunk(args.repo, rel, args.hunk, args.choice)
    else:
        res = resolve.resolve_file(args.repo, rel, args.choice)
    _emit(
        args,
        res,
        f"resolved {rel} (remaining hunks: {res['remaining_hunks']}, staged: {res['staged']})",
    )
    return 0


def _run_git(args: Any) -> int:
    act = args.action
    if act == "status":
        st = repo.status(args.repo)
        state = "clean" if st["clean"] else f"{len(st['changed'])} changed"
        _emit(args, st, f"branch {st['branch']} ({state})")
        return 0
    if act == "diff":
        text = repo.diff(args.repo, path=args.path, staged=args.staged, rev=args.rev)
        _emit(args, {"diff": text}, text)
        return 0
    if act == "log":
        rows = repo.log_graph(args.repo, limit=args.limit)
        _emit(args, rows, "\n".join(f"{r['short']} {r['subject']}" for r in rows))
        return 0
    if act == "commit":
        res = commit.commit(args.repo, args.message, files=args.targets or None, all_files=args.all)
        _emit(args, res, f"committed {res['short']}: {res['message']}")
        return 0
    if act == "push":
        res = commit.push(
            args.repo,
            remote=args.remote,
            branch=args.branch,
            force=args.force,
            confirm_force=args.confirm_force,
            override_reason=args.override_reason,
        )
        _emit(args, res, f"pushed {res['branch']} to {res['remote']}")
        return 0
    if act == "pull":
        res = commit.pull(
            args.repo, remote=args.remote, branch=args.branch, backup=not args.no_backup
        )
        msg = (
            "pulled cleanly" if res["ok"] else f"pull has conflicts: {', '.join(res['conflicts'])}"
        )
        _emit(args, res, msg)
        return 0 if res["ok"] else EXIT_FAIL
    if act == "branch":
        return _run_git_branch(args)
    if act == "stash":
        return _run_git_stash(args)
    return _run_git_resolve(args)


def _run_worktree(args: Any) -> int:
    act = args.action
    if act == "list":
        rows = worktrees.list_worktrees(args.repo)
        _emit(args, rows, "\n".join(f"{r['branch']}  {r['path']}" for r in rows))
        return 0
    if act == "add":
        res = worktrees.add_worktree(
            args.repo, _need(args.name, "worktree name"), branch=args.branch, base=args.base
        )
        _emit(args, res, f"added worktree {res['name']} at {res['path']} (branch {res['branch']})")
        return 0
    res = worktrees.remove_worktree(
        args.repo, _need(args.name, "worktree name or path"), force=args.force
    )
    _emit(args, res, f"removed worktree {res['removed']}")
    return 0


def _run_github(args: Any) -> int:
    act = args.action
    if act == "auth":
        res = github.auth_status(args.repo)
        _emit(
            args,
            res,
            f"authenticated as {res['account']}" if res["authenticated"] else "not authenticated",
        )
        return 0 if res["authenticated"] else EXIT_FAIL
    if act == "repo":
        op = args.op
        if op == "view":
            res = github.repo_info(args.repo)
            _emit(args, res, f"{res.get('nameWithOwner', '')} ({res.get('visibility', '')})")
        elif op == "create":
            res = github.create_repo(
                args.repo,
                _need(args.target, "repository name"),
                private=args.private,
                description=args.description,
                push=args.push,
            )
            _emit(args, res, f"created {res['visibility']} repo {res['name']}")
        elif op == "delete":
            res = github.delete_repo(
                _need(args.target, "owner/repo"), confirm_delete=args.confirm_delete, cwd=args.repo
            )
            _emit(args, res, f"deleted repo {res['repo']}")
        else:
            raise CliError(f"unknown github repo --op {op!r}", error_id="E-ARGS-INVALID")
        return 0
    if act == "visibility":
        if args.set_vis:
            res = github.set_visibility(args.repo, args.set_vis, confirm=args.confirm)
            _emit(args, res, f"visibility set to {res['visibility']}")
        else:
            res = github.check_visibility(args.repo)
            _emit(args, res, f"{res['repo']}: {res['visibility']} (forks: {res['fork_count']})")
        return 0
    if act == "issue":
        rows = github.list_issues(args.repo, state=args.state, limit=args.limit)
        _emit(args, rows, "\n".join(f"#{r['number']} {r['title']}" for r in rows) or "no issues")
        return 0
    if act == "pr":
        rows = github.list_prs(args.repo, state=args.state, limit=args.limit)
        _emit(
            args,
            rows,
            "\n".join(f"#{r['number']} {r['title']}" for r in rows) or "no pull requests",
        )
        return 0
    # release
    if args.op == "create":
        res = github.create_release(
            args.repo, _need(args.target, "tag"), title=args.title, notes=args.notes
        )
        _emit(args, res, f"created release {res['tag']}")
    else:
        rows = github.list_releases(args.repo, limit=args.limit)
        _emit(
            args,
            rows,
            "\n".join(f"{r['tagName']} {r.get('name', '')}" for r in rows) or "no releases",
        )
    return 0


def _run_version(args: Any) -> int:
    act = args.action
    if act == "create":
        res = versions.create_version(args.repo, args.tag, args.message)
        _emit(args, res, f"created version {res['tag']} ({res['short']})")
        return 0
    if act == "restore":
        res = versions.restore_version(args.repo, args.tag, backup=not args.no_backup)
        _emit(args, res, f"restored version {res['tag']} as commit {res['short']}")
        return 0
    res = versions.release_version(
        args.repo, args.tag, title=args.title, notes=args.message, push_tag=not args.no_push
    )
    _emit(args, res, f"released version {res['tag']}")
    return 0


def run(args: Any) -> int:
    """Dispatch `project`, `git`, `worktree`, `github`, and `version` subcommands."""
    try:
        if args.cmd == "project":
            return _run_project(args)
        if args.cmd == "git":
            return _run_git(args)
        if args.cmd == "worktree":
            return _run_worktree(args)
        if args.cmd == "github":
            return _run_github(args)
        return _run_version(args)
    except (repo.GitError, github.GhError, ValueError, IndexError) as exc:
        raise repo.as_cli_error(exc) from None
