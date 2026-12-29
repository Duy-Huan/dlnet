"""Repository inspection: status, changed files, diff, log graph, branches, remotes."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..cli_util import child_env, os_family


def git_install_hint() -> str:
    """How to install git on this machine (the package manager of the distribution)."""
    return {
        "windows": "winget install --id Git.Git -e",
        "macos": "xcode-select --install",
        "fedora": "sudo dnf install git",
        "debian": "sudo apt install git",
    }.get(os_family(), "install the git package with your package manager")


class GitError(RuntimeError):
    """Raised when a `git` command fails or a safety check refuses an operation."""

    def __init__(
        self,
        message: str,
        *,
        cmd: Sequence[str] = (),
        returncode: int = 1,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.cmd = tuple(cmd)
        self.returncode = returncode
        self.stderr = stderr


class GitNotInstalled(GitError):
    """`git` is not on this machine (BUG-026): the message says how to install it."""

    def __init__(self, cmd: Sequence[str] = ()) -> None:
        super().__init__(git_missing_message(), cmd=cmd, returncode=127)


def git_missing_message() -> str:
    return (
        "git is not installed, and this command needs it. Install it (" + git_install_hint() + ") "
        "and run the command again."
    )


def as_cli_error(exc: Exception) -> Any:
    """The `CliError` of a gitops failure: its own id when git is missing, else E-GITOPS."""
    from ..cli_util import CliError

    if isinstance(exc, GitNotInstalled):
        return CliError(str(exc), error_id="E-GIT-MISSING")
    return CliError(str(exc), error_id="E-GITOPS")


def as_service_error(exc: Exception) -> Any:
    """The `ServiceError` (dashboard, MCP) of a gitops failure, same ids as the command line."""
    from ..service import ServiceError

    if isinstance(exc, GitNotInstalled):
        return ServiceError(str(exc), error_id="E-GIT-MISSING")
    return ServiceError(str(exc), error_id="E-GITOPS")


def git_env() -> dict[str, str]:
    """`child_env()` for git: no question on the terminal, and paths as they are. By default git writes
    a name with a letter outside ASCII in quotes with escapes ("th\\303\\255 nghi..."), and no file has
    that name: checks skipped it and commits failed. And a folder is a repository only by its `.git`:
    plain files `HEAD`, `config`, `objects/`, `refs/`, which a client of the server can write, would make
    it a bare one whose `config` names commands that git runs (BUG-323). Settings the user passes this
    way stay."""
    env = child_env()
    n = int(env.get("GIT_CONFIG_COUNT") or 0)
    for key, value in (("core.quotePath", "false"), ("safe.bareRepository", "explicit")):
        env[f"GIT_CONFIG_KEY_{n}"], env[f"GIT_CONFIG_VALUE_{n}"] = key, value
        n += 1
    env["GIT_CONFIG_COUNT"], env["GIT_TERMINAL_PROMPT"] = str(n), "0"
    return env


def run_git(
    repo: Path | str,
    args: Sequence[str],
    *,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `git <args>` in `repo`; the output as text with `\\n` line ends (bytes that are not UTF-8
    become a replacement character: `git_bytes` keeps them)."""
    data = None if input_text is None else input_text.encode("utf-8", "surrogateescape")
    res = git_bytes(repo, args, data, check=check)
    return subprocess.CompletedProcess(
        res.args, res.returncode, _as_text(res.stdout), _as_text(res.stderr)
    )


def _as_text(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")


def git_bytes(
    repo: Path | str, args: Sequence[str], data: bytes | None = None, *, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    """Run `git <args>` in `repo` with `data` as its input; input and output are not changed."""
    env = git_env()
    cmd = ["git", *args]
    try:
        res = subprocess.run(
            cmd, cwd=str(repo), env=env, input=data, capture_output=True, check=False
        )
    except FileNotFoundError:
        # on Windows the error has no filename: ask the PATH the child had
        if shutil.which("git", path=env.get("PATH")) is not None:  # a missing folder, not git
            raise
        raise GitNotInstalled(cmd) from None
    if check and res.returncode != 0:
        err = _as_text(res.stderr)
        msg = (err or _as_text(res.stdout)).strip() or f"git {' '.join(args)} failed"
        raise GitError(msg, cmd=cmd, returncode=res.returncode, stderr=err)
    return res


def check_ref(value: str, what: str = "ref") -> str:
    """`value` when git cannot read it as an option; `GitError` for a leading `-` (BUG-219).

    Callers also pass `--end-of-options` where git takes it. `git checkout`, `git stash` and
    `git rev-parse` do not in every version we support, so this check stands alone there."""
    if value.startswith("-"):
        raise GitError(f"{value!r} is not a valid {what}: it must not start with '-'")
    return value


def literal(path: str) -> str:
    """The pathspec of exactly this file: git reads `[`, `*`, `?` and a leading `:` as a pattern
    otherwise, and an operation on one file reaches others (BUG-220)."""
    return f":(literal){path}"


def repo_root(path: Path | str) -> Path:
    """Return the resolved top-level directory of the git repository containing `path`."""
    res = run_git(path, ["rev-parse", "--show-toplevel"], check=False)
    if res.returncode == 0:
        return Path(res.stdout.strip()).resolve()
    folder = Path(path).resolve()
    if not any((d / ".git").exists() for d in (folder, *folder.parents)):
        raise GitError(
            f"{folder} is not a git repository, and this command needs one; make it one with "
            '`git init -b main && git add -A && git commit -m "start"` in that folder',
            returncode=res.returncode,
            stderr=res.stderr,
        )
    raise GitError(
        (res.stderr or res.stdout).strip(), returncode=res.returncode, stderr=res.stderr
    )  # a repository git refuses (ownership, a damaged .git): its own words say why


def is_repo(path: Path | str) -> bool:
    """Return True if `path` is inside a git working tree."""
    p = Path(path)
    if not p.exists():
        return False
    res = run_git(p, ["rev-parse", "--is-inside-work-tree"], check=False)
    return res.returncode == 0 and res.stdout.strip() == "true"


def git_dir(repo: Path | str) -> Path:
    """Return the resolved `.git` directory for `repo` (works in worktrees too)."""
    out = run_git(repo, ["rev-parse", "--git-dir"]).stdout.strip()
    p = Path(out)
    return p.resolve() if p.is_absolute() else (Path(repo) / p).resolve()


def common_git_dir(repo: Path | str) -> Path:
    """The `.git` directory shared by every worktree of the repository (`info/exclude` lives here)."""
    out = run_git(repo, ["rev-parse", "--git-common-dir"]).stdout.strip()
    p = Path(out)
    return p.resolve() if p.is_absolute() else (Path(repo) / p).resolve()


def current_branch(repo: Path | str) -> str:
    """Current branch name, or `'HEAD'` when detached. A repository without a commit yet has a
    branch too (`rev-parse --abbrev-ref HEAD` fails there), so `symbolic-ref` is asked first."""
    res = run_git(repo, ["symbolic-ref", "--short", "-q", "HEAD"], check=False)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()


def has_upstream(repo: Path | str, branch: str = "") -> bool:
    """Return True when `branch` (default: the current one) tracks an upstream branch."""
    args = ["rev-parse", "--abbrev-ref", "--symbolic-full-name", f"{branch}@{{u}}"]
    res = run_git(repo, args, check=False)
    return res.returncode == 0


def ahead_behind(repo: Path | str, upstream: str = "@{u}", branch: str = "HEAD") -> tuple[int, int]:
    """Return `(ahead, behind)` commit counts of `branch` relative to `upstream` (or `(0, 0)` if
    none)."""
    args = ["rev-list", "--left-right", "--count", f"{branch}...{upstream}"]
    res = run_git(repo, args, check=False)
    if res.returncode != 0:
        return (0, 0)
    parts = res.stdout.strip().split()
    return (int(parts[0]), int(parts[1]))


def changed_files(repo: Path | str) -> list[dict[str, str]]:
    """List modified, staged, untracked, and conflicted files from `git status --porcelain`; a renamed
    file has its old name in `from`."""
    entries = iter(run_git(repo, ["status", "--porcelain=v1", "-z", "-uall"]).stdout.split("\0"))
    rows: list[dict[str, str]] = []
    for entry in entries:
        if entry:
            row = {"path": entry[3:], "index": entry[0], "worktree": entry[1], "status": entry[:2]}
            if "R" in entry[:2] or "C" in entry[:2]:
                row["from"] = next(entries)
            rows.append(row)
    return rows


def status(repo: Path | str) -> dict[str, Any]:
    """Full repository status snapshot."""
    root = repo_root(repo)
    br = current_branch(root)
    up = has_upstream(root)
    ahead, behind = ahead_behind(root) if up else (0, 0)
    files = changed_files(root)
    conflicts = [f["path"] for f in files if "U" in f["status"] or f["status"] in ("AA", "DD")]
    merging = (git_dir(root) / "MERGE_HEAD").exists()
    return {
        "root": str(root),
        "branch": br,
        "detached": br == "HEAD",
        "upstream": up,
        "ahead": ahead,
        "behind": behind,
        "merging": merging,
        "conflicts": conflicts,
        "changed": files,
        "clean": len(files) == 0,
    }


# whatever the user has set for their own reading (a diff program, colours, no a/ b/ prefixes)
PLAIN_DIFF = ("--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/")


def diff(
    repo: Path | str,
    *,
    path: str | None = None,
    staged: bool = False,
    rev: str | None = None,
) -> str:
    """Return unified diff for working tree, staged changes, or a specific commit `rev` (a merge
    commit: what it brought into its first parent)."""
    if rev:
        args = ["show", "--format=", "--patch", "-m", "--first-parent", *PLAIN_DIFF]
        args += ["--end-of-options", check_ref(rev, "revision")]
    else:
        args = ["diff", *PLAIN_DIFF, *(["--staged"] if staged else [])]
    if path:
        args += ["--", literal(path)]
    return run_git(repo, args).stdout


def _parse_refs(raw: str) -> tuple[list[str], list[str], list[str]]:
    """Split a git `%D` ref list into `(all_refs, branches, tags)`."""
    refs: list[str] = []
    brs: list[str] = []
    tags: list[str] = []
    for item in [s.strip() for s in raw.split(",") if s.strip()]:
        refs.append(item)
        if item.startswith("tag: "):
            tags.append(item.removeprefix("tag: ").strip())
        elif " -> " in item:
            brs.append(item.split(" -> ", 1)[1].strip())
        else:
            brs.append(item)
    return refs, brs, tags


def log_graph(
    repo: Path | str,
    *,
    limit: int = 30,
    all_refs: bool = True,
) -> list[dict[str, Any]]:
    """Return structured commit graph entries with parents, branches, and tags."""
    fmt = "%H%x1f%h%x1f%P%x1f%an%x1f%aI%x1f%s%x1f%D"
    args = ["log", f"-n{limit}", f"--format={fmt}", "--decorate=short", "--topo-order"]
    if all_refs:
        args.append("--all")
    res = run_git(repo, args, check=False)
    if res.returncode != 0:
        return []
    commits: list[dict[str, Any]] = []
    for line in res.stdout.splitlines():
        parts = line.split("\x1f")
        refs, brs, tags = _parse_refs(parts[6])
        commits.append(
            {
                "hash": parts[0],
                "short": parts[1],
                "parents": parts[2].split() if parts[2] else [],
                "author": parts[3],
                "date": parts[4],
                "subject": parts[5],
                "refs": refs,
                "branches": brs,
                "tags": tags,
            }
        )
    return commits


def branches(repo: Path | str) -> list[dict[str, Any]]:
    """List local branches with current flag, hash, upstream, and tracking state."""
    fmt = "%(HEAD)\x1f%(refname:short)\x1f%(objectname:short)\x1f%(upstream:short)\x1f%(upstream:track)"
    out = run_git(repo, ["branch", f"--format={fmt}"]).stdout
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        head, name, sha, up, track = line.split("\x1f")
        rows.append(
            {
                "name": name,
                "current": head == "*",
                "hash": sha,
                "upstream": up,
                "track": track,
            }
        )
    return rows


# `name<TAB>url (fetch)`; the url may be a folder with spaces, a partial clone adds ` [blob:none]`
_FETCH_REMOTE = re.compile(r"^([^\t]+)\t(.+) \(fetch\)(?: \[.*\])?$")


def remotes(repo: Path | str) -> dict[str, str]:
    """Return `{name: fetch_url}` for configured git remotes."""
    out = run_git(repo, ["remote", "-v"]).stdout
    return {m[1]: m[2] for line in out.splitlines() if (m := _FETCH_REMOTE.match(line))}
