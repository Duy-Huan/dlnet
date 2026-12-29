# DLNet 2.19.1 Bug Hunt Report: `a5-projects`

Area: **Projects, git operations, notebooks and examples**
Files audited: `dlnet/gitops/`, `dlnet/project/`, `dlnet/projects_service.py`, `dlnet/notebook/`, `dlnet/examples_pkg/`, `dlnet/example_cli.py`, `dlnet/example_runall.py`, `dlnet/mcp_tools_example.py` (v2.19.1 BUG-099 patch), `examples/prepare_data.py`, `examples/run_example.py`, `dlnet/skills/`, `dlnet/skills_cli.py`, `dlnet/plugins_cli.py`
Baseline commit: `92a8715` (v2.19.1)

## Summary

- **Critical**: 5 (`a5-projects-01` .. `a5-projects-05`)
- **High**: 7 (`a5-projects-06` .. `a5-projects-12`)
- **Medium**: 9 (`a5-projects-13` .. `a5-projects-21`)
- **Low**: 3 (`a5-projects-22` .. `a5-projects-24`)
- **Total**: 24 findings

Failing test suite (`qa/reports/2.19.1/hunt/test_a5-projects.py`) run in `localhost/dlnet-dev`:

```
============================= 24 failed in 11.12s ==============================
```

---

## a5-projects-01: `protect_main` bypassed by `stash_save` and `stash_drop`, letting an agent wipe uncommitted work on `main`
Severity: critical
Affected: `dlnet/gitops/branch.py` (`stash_save`, `stash_drop`, `switch_branch`), lines 86, 117, 34
Impact: In an agent session (`DLNET_AGENT_SESSION=1`) on protected `main`, an agent can run `dlnet git stash --op save` (wiping all uncommitted tracked and untracked changes in the working tree on `main`) followed by `dlnet git stash --op drop` (permanently destroying the stashed work), bypassing `protect_main`.
Reproduction:
```python
from dlnet.gitops import branch

# Inside a git repo on branch `main` with uncommitted edits in README.md and DLNET_AGENT_SESSION=1:
branch.stash_save(repo, "agent wipe")
branch.stash_drop(repo, "stash@{0}")
```
Actual:
```
agent stash_save on main ALLOWED!: {'saved': True, 'output': 'Saved working directory and index state On main: agent stash on main'} init.txt: '0\n'
agent stash_drop on main ALLOWED!: {'ref': 'stash@{0}', 'dropped': True, 'output': 'Dropped stash@{0} (...)'}
```
Expected: Per `dlnet/gitops/guard.py` docstring ("Each gitops function that writes (commit, pull, push, resolve, version, branch delete, stash apply) calls `check_agent_write` first: in an agent session on `main` ... it refuses"), mutating the working tree on `main` or permanently dropping stashes must raise `GitError` with `protect_main`.
Root cause: `stash_save`, `stash_drop`, and `switch_branch` do not call `guard.check_agent_write(root, ...)`, whereas `stash_apply` and `delete_branch` do.
Suggested fix: Call `guard.check_agent_write(root, "stash changes")` in `stash_save` (and `switch_branch` when `stash=True`) and `guard.check_agent_write(root, "drop a stash")` in `stash_drop`. Also check `worktrees.add_worktree` (which writes `.gitignore` on the current checkout via `ensure_worktree_ignored`) and `worktrees.remove_worktree` under `DLNET_AGENT_SESSION=1`.

---

## a5-projects-02: `gitops.repo.diff(rev=...)` allows arbitrary file creation/overwrite via git flag injection (`--output=...`)
Severity: critical
Affected: `dlnet/gitops/repo.py` (`diff`), line 232
Impact: Passing a revision starting with `-` (for example `dlnet git diff --rev=--output=/path/to/file` or `repo.diff(r, rev="--output=/path/to/file")`) passes the flag directly to `git show`, creating or overwriting arbitrary files on disk with the diff output.
Reproduction:
```python
from pathlib import Path
from dlnet.gitops import repo

marker = Path("/tmp/injected.txt")
repo.diff(r, rev=f"--output={marker}")
assert marker.exists()
```
Actual:
```
marker file created by diff(rev=...)?: True
```
Expected: `repo.diff()` must reject revisions beginning with `-` (or use `--end-of-options`) with `GitError`. Sibling code in `dlnet/projects_service.py` (`commit_files`, line 262, tested in `tests/test_projects_service.py:251`) explicitly rejects `r.startswith("-")` with `--output=/tmp/x` as its test case.
Root cause: `repo.diff()` constructs `["show", "--format=", "--patch", *PLAIN_DIFF, rev]` without validating `rev` or inserting `--end-of-options`.
Suggested fix: Reject `rev.startswith("-")` (raising `GitError`) and pass `--end-of-options` before `rev` in `repo.diff()`. Audit sibling git commands accepting user refs without `--end-of-options`: `versions.create_version` (`git tag -a <name>` fails with raw git usage on `-d`), `branch.create_branch`, `branch.switch_branch`, `branch.delete_branch`, and `branch.compare_branches`.

---

## a5-projects-03: Git pathspec globbing in `commit.commit()`, `projects_service.revert()`, and `resolve` commits or destroys unrelated files
Severity: critical
Affected: `dlnet/gitops/commit.py` (`commit`), lines 60-70; `dlnet/projects_service.py` (`_tracked`, `file_diff`, `revert`), lines 302, 355, 358; `dlnet/gitops/resolve.py` (`resolve_hunk`, `resolve_file`), lines 172, 193
Impact: When a repository contains filenames with glob metacharacters (`[`, `]`, `*`, `?`), e.g. `a[1].txt` alongside `a1.txt`:
1. `commit.commit(r, "msg", files=["a[1].txt"])` silently stages and commits the unselected file `a1.txt` (potential secret/WIP leak).
2. `projects_service.revert({"path": r, "file": "a[1].txt", "confirm": True})` silently discards uncommitted user edits in unrelated file `a1.txt` (data loss).
Reproduction:
```python
from dlnet.gitops import commit, project
from dlnet import projects_service

# Repo with both `a1.txt` and `a[1].txt`:
res = commit.commit(r, "only bracket file", files=["a[1].txt"])
# res["files"] == ["a1.txt", "a[1].txt"]
# After modifying both files:
projects_service.revert({"path": str(r), "file": "a[1].txt", "confirm": True})
# a1.txt's uncommitted edits are wiped!
```
Actual:
```
committed files: ['a1.txt', 'a[1].txt']
a[1].txt after revert: 'base_bracket\n'
a1.txt after reverting a[1].txt: 'base1\n'
```
Expected: Selecting `a[1].txt` must affect only the literal file `a[1].txt`. Sibling code in `dlnet/gitops/resolve.py` (`_stages` line 125 and `_take_side` line 145) already uses `f":(literal){rel_path}"` for this exact reason.
Root cause: `commit.py`, `projects_service.py`, `repo.diff(path=...)`, and `resolve_hunk`/`resolve_file` pass raw paths after `--`, which git still interprets as glob pathspecs.
Suggested fix: Wrap all literal file paths with `f":(literal){p}"` (or pass `-c` / `--literal-pathspecs` global git flag) in `commit.commit`, `projects_service._tracked`, `projects_service.file_diff`, `projects_service.revert`, `repo.diff(path=...)`, `resolve.resolve_hunk`, and `resolve.resolve_file`.

---

## a5-projects-04: `runinfo._over_seeds()` averages `--allow-dirty` scratch runs with clean runs at the same commit and hides `+dirty` in `LOG.md`
Severity: critical
Affected: `dlnet/project/runinfo.py` (`_over_seeds`), lines 138-151
Impact: Silently corrupts scientific results in `experiments/LOG.md`. If a user runs seed 1 with `--allow-dirty` (`val_acc=0.10`, modified uncommitted code) and later runs seed 2 cleanly at the same commit (`val_acc=0.90`), `finish_run` writes a clean commit hash (no `+dirty`) with `val_acc=0.5000; seeds=2` to `experiments/LOG.md`.
Reproduction:
```python
from dlnet.project import experiments, explog, runinfo, template

# After creating project & committing E001 config at `head`:
runinfo.finish_run(
    pdir,
    "E001",
    cfg={"seed": 1},
    state={"git": True, "commit": head, "dirty": True},
    metrics={"val_acc": 0.10},
    folder=runinfo.run_dir(pdir, "E001", 1),
)
runinfo.finish_run(
    pdir,
    "E001",
    cfg={"seed": 2},
    state={"git": True, "commit": head, "dirty": False},
    metrics={"val_acc": 0.90},
    folder=runinfo.run_dir(pdir, "E001", 2),
)
row = explog.read_rows(pdir / runinfo.LOG)[0]
```
Actual:
```
LOG row after dirty seed-1 + clean seed-2 at same commit: 28f7c807ed11 val_acc=0.5000; seeds=2
```
Expected: Clean runs must never average with dirty scratch runs (nor runs with a different `config_sha256` / `split_sha256`); the clean run for seed 2 should report `val_acc=0.9000` (1 seed), not `0.5000` across 2 seeds.
Root cause: `_over_seeds` filters `runs/<ID>/**/run.json` only by `r.get("status") == "done" and r.get("commit") == info["commit"]`, ignoring `r.get("dirty") == info["dirty"]` (and `config_sha256`).
Suggested fix: Require `bool(r.get("dirty")) == bool(info.get("dirty"))` (and matching `config_sha256` when present) in `_over_seeds`. Note that `dlnet/project/runinfo.py` is copied into generated projects as `src/<pkg>/lib/runinfo.py`.

---

## a5-projects-05: `gitops.resolve._scan_hunks()` misparses lines starting with `=======` inside conflicts, dropping code or staging conflict markers
Severity: critical
Affected: `dlnet/gitops/resolve.py` (`_scan_hunks`), line 39
Impact: Data loss and silent file corruption during merge conflict resolution. If a conflicted Markdown, reST, or comment section in `ours` contains a line of 8 or more `=` characters (e.g. `========`), `_scan_hunks` splits `ours` at that line instead of git's actual `=======` marker: choosing `mine` silently deletes the rest of `ours`, and choosing `theirs` writes part of `ours` plus a literal `=======` conflict marker into the resolved and staged file.
Reproduction:
```python
from dlnet.gitops import resolve

# Merge conflict on `doc.rst` where `ours` has "Mine Title\n========\nmine\n"
# and `theirs` has "Other Title\n========\nother\n":
resolve.resolve_file(r, "doc.rst", "theirs")
print(repr((r / "doc.rst").read_text()))
```
Actual:
```
doc.rst after theirs: 'mine\n=======\nOther Title\n========\nother\n'
```
Expected: `doc.rst` must be `'Other Title\n========\nother\n'` with no leftover lines from `ours` and no conflict markers.
Root cause: `_scan_hunks` checks `line.startswith("=======")` instead of matching git's exact 7-character separator (`line.rstrip("\r\n") == "======="`). Similarly, `<<<<<<<`, `|||||||`, and `>>>>>>>` markers should match a space or EOL after the 7 marker characters.
Suggested fix: Match exact separator `line.rstrip("\r\n") == "======="` (and require 7 chars followed by space or EOL for `<<<<<<<`, `|||||||`, `>>>>>>>`) in `_scan_hunks`.

---

## a5-projects-06: v2.19.1 BUG-099 regression: `dlnet_example(action='run')` refuses to re-run an unmodified shipped example in sandbox mode
Severity: high
Affected: `dlnet/mcp_tools_example.py` (`_check_shipped_example`), lines 28-50
Impact: A user or AI agent in sandbox mode who copies the shipped `tabular/sample_classification` example (`dlnet_example(action='copy')`) and runs it once (`dlnet_example(action='run')`) can never run that exact unmodified example a second time: run 2 fails with `E-PATH-REFUSED: refusing to run client-modified notebook in sandbox mode`.
Reproduction:
```python
from dlnet import mcp_tools

svc = mcp_tools.Service(tmp_path, sandbox=True, default_wait=60)
copied = svc.tool_example(
    {"action": "copy", "example": "tabular/sample_classification"}, lambda *a: None, lambda: False
)
r1 = svc.tool_example(
    {"action": "run", "path": copied["path"], "wait": 60}, lambda *a: None, lambda: False
)
r2 = svc.tool_example(
    {"action": "run", "path": copied["path"], "wait": 60}, lambda *a: None, lambda: False
)
```
Actual:
```
run 1: succeeded 0
run 2 FAILED: ServiceError examples/tabular/sample_classification/design_run/baselines.ipynb: refusing to run client-modified notebook in sandbox mode
```
Expected: Re-running an unmodified shipped example in sandbox mode must succeed.
Root cause: The v2.19.1 BUG-099 patch in `_check_shipped_example()` walks `folder.rglob("*")` and checks every `.py` and `.ipynb` file anywhere underneath `folder` against `_shipped_hashes()`. Because `tabular/sample_classification/example.py` executes `dlnet design --out design_run`, the first run creates `design_run/baselines.ipynb` and `design_run/top1_*/model.py` inside the example folder, which do not match `_shipped_hashes()` and cause all subsequent runs to fail.
Suggested fix: Either verify only the shipped entrypoint files (`example.py`, `example.ipynb`) plus refuse unexpected top-level import-shadowing modules (`.py`, `.pyc`, `.so`) in `folder`, or write-protect copied example folders (`examples/`) under sandbox mode and verify only the executed file and top-level modules rather than generated `design_run/` outputs.

---

## a5-projects-07: `gitops.commit.push(branch=...)` checks upstream and ahead/behind against `HEAD` instead of the target branch
Severity: high
Affected: `dlnet/gitops/commit.py` (`push`), lines 113, 123
Impact: When pushing a named branch `push(repo, branch="feat")` while checked out on another branch (`main`):
1. If `origin/feat` has commits not on `main`, `push` falsely refuses with `branch 'feat' is behind origin/feat by N commit(s); pull first` even when `feat` is strictly ahead of `origin/feat`.
2. Conversely, if `main` tracks an upstream while `feat` does not, `has_upstream(root)` returns `True` (from `main`), silently skipping the first-push secret/size check (`check_first_push`) and omitting `-u` for `feat`.
Reproduction:
```python
from dlnet.gitops import commit

# On branch `main`, with `feat` pushed to `origin/feat` and 1 new local commit on `feat`:
commit.push(r, branch="feat", check_first_push=False)
```
Actual:
```
push feat from main FAILED: GitError branch 'feat' is behind origin/feat by 1 commit(s); pull first
```
Expected: Pushing `feat` when `feat` is 1 commit ahead and 0 commits behind `origin/feat` must succeed regardless of which branch is currently checked out.
Root cause: Line 113 calls `has_upstream(root)` (which checks `@{u}` on `HEAD`) instead of checking `{target}@{{u}}`, and line 123 calls `ahead_behind(root, f"{remote}/{target}")` (which runs `git rev-list HEAD...origin/feat`) instead of `f"{target}...{remote}/{target}"`.
Suggested fix: Parameterize `has_upstream(repo, branch="HEAD")` using `f"{branch}@{{u}}"` and `ahead_behind(repo, upstream="@{u}", branch="HEAD")` using `f"{branch}...{upstream}"`, and pass `target` from `commit.push()`.

---

## a5-projects-08: `versions.restore_version(..., backup=False)` destroys dirty work if commit fails (e.g., unset `user.name`)
Severity: high
Affected: `dlnet/gitops/versions.py` (`restore_version`), lines 41-53
Impact: Running `dlnet version restore v1.0 --no-backup` (or `restore_version(r, "v1.0", backup=False)`) when `git commit` cannot succeed (such as missing `user.name`/`user.email` or a failing hook) executes `git rm -rf .` and `git checkout v1.0 -- .` first, permanently overwriting uncommitted tracked edits on disk and leaving the repository half-restored and staged when `git commit` raises `GitError`.
Reproduction:
```python
from dlnet.gitops import versions

# Repo at v2 with uncommitted edits in README.md and no git user.name/user.email:
versions.restore_version(r, "v1.0", backup=False)
# Fails with GitError("Author identity unknown"), and README.md has been overwritten with v1.0!
```
Actual:
```
restore_version failed: GitError Author identity unknown ...
init.txt after failed restore_version: '0\n'
status after failed restore_version: [{'path': 'init.txt', 'index': 'M', 'worktree': ' ', 'status': 'M '}]
```
Expected: Either refuse `backup=False` on a dirty working tree (consistent with non-destructive restore semantics in `versions.py` docstring), or validate commit identity before mutating the working tree / create the restore commit via plumbing (`git commit-tree` + `git merge --ff-only`) so uncommitted user edits are never destroyed on failure.
Root cause: `restore_version` runs destructive `git rm -rf .` and `git checkout <tag> -- .` directly on the working tree before running `git commit`, with no dirty-tree check when `backup=False` and no rollback on failure.
Suggested fix: Refuse `backup=False` if `changed_files(root)` is non-empty (or use `git commit-tree` against the tag's tree and fast-forward safely after checking cleanliness and identity).

---

## a5-projects-09: `gitops.check.check_project()` flags Git LFS-tracked large files as `too_large` errors and blocks first push
Severity: high
Affected: `dlnet/gitops/check.py` (`check_project`), lines 115-120
Impact: Even when a user tracks large files (such as `*.pt` checkpoints) with Git LFS in `.gitattributes` (which DLNet's own `dlnet project new` creates by default), `check_project()` still fails with `ok=False`, error `too_large`, and the contradictory hint `"Track model.pt with Git LFS"`, blocking `dlnet git push` on first push.
Reproduction:
```python
from dlnet.gitops import check

(r / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")
(r / "model.pt").write_bytes(b"x" * 2048)
rep = check.check_project(r, max_bytes=1024, warn_bytes=512)
```
Actual:
```
LFS-tracked large file check: False [{'kind': 'too_large', 'path': 'model.pt', 'size': 2048, 'limit': 1024}]
```
Expected: Files matched by `filter=lfs` in `.gitattributes` are stored as tiny LFS pointer files in Git, so they must not be flagged as GitHub raw-blob `too_large` / `large_file` errors (just as `misplaced_data` on line 123 already exempts `_is_lfs_tracked(rel, lfs_pats)`).
Root cause: `check_project` computes `lfs_pats = _lfs_patterns(root)` and checks `_is_lfs_tracked(rel, lfs_pats)` only for `misplaced_data` (line 123), forgetting to skip LFS-tracked files in the `size > max_bytes` / `size > warn_bytes` checks (lines 115-120).
Suggested fix: Compute `lfs_tracked = _is_lfs_tracked(rel, lfs_pats)` once per file and skip the `too_large` / `large_file` checks when `lfs_tracked` is `True`. Also skip symlinks (`full.is_symlink()`) when checking file size and scanning secrets so a symlink to an external file does not report the external target's size or contents.

---

## a5-projects-10: `promote_lab()` silently overwrites pre-existing files in `notebooks/<slug>/` and collides distinct labs sharing a slug
Severity: high
Affected: `dlnet/project/promote.py` (`promote_lab`), lines 46-78
Impact:
1. If a user already has files in `notebooks/<slug>/` before promoting a lab, `promote_lab` silently overwrites them without warning.
2. If two different labs produce the same slug (e.g., `my-lab` and `other/my_lab`), promoting the second lab treats it as "already promoted" (`created=False`, reuses the first lab's experiment ID `E001`) and silently overwrites both the first lab's files and any local edits made in `notebooks/<slug>/`.
Reproduction:
```python
from dlnet.project import promote, template

pdir = Path(template.create_project("promo_study", tmp_path, git=True)["path"])
# Promote lab1 at tmp_path/my-lab, then promote distinct lab2 at tmp_path/other/my_lab:
r1 = promote.promote_lab(pdir, lab1)
r2 = promote.promote_lab(pdir, lab2)
```
Actual:
```
promote 1 over existing dir: {'id': 'E001', 'folder': 'notebooks/my_lab', 'created': True, 'updated': ['example.py']} content: '# lab1 v1\n'
promote 2 (different lab, same slug): {'id': 'E001', 'folder': 'notebooks/my_lab', 'created': False, 'updated': ['example.py']} content: '# lab2 completely different lab\n'
```
Expected: `promote_lab` must refuse (or disambiguate) when `notebooks/<slug>/` already contains non-promoted user files or belongs to a different source lab, and must not silently overwrite locally modified files in `notebooks/<slug>/`.
Root cause: `PROMOTED.json` stores only `{"experiment": ..., "files": {name: sha256}}` with no source lab identifier; on `created=True` it never checks whether `dest` already has files, and on `created=False` it overwrites `(dest / src.name)` whenever `state["files"].get(src.name) != digest` without checking whether the destination file was edited locally or whether `lab` is the same source lab.
Suggested fix: Refuse when `created` is `True` and `dest` already exists and is non-empty; record the source lab identity (e.g. canonical path or `example_id` + origin) in `PROMOTED.json` and refuse on mismatch; before overwriting an existing file on re-promote, check that its current hash on disk still matches `state["files"][src.name]` (refusing if locally modified unless forced).

---

## a5-projects-11: `examples/prepare_data.py` caches downloaded files before verifying SHA-256, permanently poisoning the cache
Severity: high
Affected: `examples/prepare_data.py` (`fetch`, `isbi`), lines 117-129, 241-255
Impact: If an HTTP download returns corrupted or truncated bytes (e.g., transient mirror failure or interrupted transfer), `prepare_data.fetch()` renames `.part` to `<cache>/<name>` before checking SHA-256 and then exits with `SystemExit`. The corrupted file remains at `<cache>/<name>`, so every subsequent run skips downloading (`if not p.exists():`) and fails permanently even after the mirror recovers. `isbi()` has the same flaw (`urlretrieve` writes directly to `cache/isbi/<kind>_<i>.png` before checking `ISBI_SHA256`).
Reproduction:
```python
# Start loopback HTTP server serving corrupt bytes on request 1 and valid bytes on request 2:
prepare_data.fetch("test.bin", cache)  # raises SystemExit (hash mismatch), leaves cache/test.bin!
# Server now returns valid bytes:
prepare_data.fetch(
    "test.bin", cache
)  # still raises SystemExit because corrupt cache/test.bin is reused!
```
Actual:
```
attempt 1 failed as expected: test.bin: sha256 bf2094... != 55d731... (corrupt or changed upstream)
corrupt file left in cache?: True
attempt 2 STILL FAILED due to poisoned cache: test.bin: sha256 bf2094... != 55d731... (corrupt or changed upstream)
```
Expected: SHA-256 must be verified on the `.part` file *before* renaming to `<cache>/<name>` (removing `.part` on mismatch), so a failed download never poisons the cache.
Root cause: `p.with_suffix(".part").rename(p)` runs on line 124 before `got = sha256(p)` on line 125; `isbi()` writes directly to final cache paths without temporary files or cleanup on mismatch.
Suggested fix: Verify `sha256(part) == digest` before `part.rename(p)` (unlinking `part` on mismatch) in `fetch()`, and stage ISBI downloads in a temp folder before verifying `ISBI_SHA256` and moving them into `cache / "isbi"`. Also pass a finite `timeout` to `urlopen`.

---

## a5-projects-12: `gitops.repo.remotes()` misses any remote whose URL/path contains spaces
Severity: high
Affected: `dlnet/gitops/repo.py` (`remotes`), lines 318-326
Impact: Any repository whose remote is a local folder path containing spaces (e.g. `/home/user/My Projects/repo.git`) appears to have no remotes at all: `repo.remotes(r)` returns `{}`, and `commit.push(r)` fails with `GitError: remote 'origin' is not configured`.
Reproduction:
```python
from dlnet.gitops import repo, commit

# git remote add origin "/tmp/my bare remote.git"
print(repo.remotes(r))
commit.push(r, check_first_push=False)
```
Actual:
```
remotes(): {}
push FAILED: GitError remote 'origin' is not configured
```
Expected: `repo.remotes(r)` must return `{"origin": "/tmp/my bare remote.git"}` and `commit.push()` must succeed.
Root cause: `remotes()` parses `git remote -v` via `parts = line.split()` and tests `parts[2] == "(fetch)"`. When the path contains spaces, `parts` has more than 3 tokens and `parts[2]` is part of the path rather than `"(fetch)"`.
Suggested fix: Split each line on `\t` (`name, rest = line.split("\t", 1)`) and check `rest.endswith(" (fetch)")`, then take `rest.removesuffix(" (fetch)")`.

---

## a5-projects-13: `resolve.list_conflicts()` and `branch.compare_branches()` omit `-z`, returning git-quoted paths for quotes/newlines
Severity: medium
Affected: `dlnet/gitops/resolve.py` (`list_conflicts`), line 16; `dlnet/gitops/branch.py` (`compare_branches`), line 59
Impact: Even with `core.quotePath=false`, git still C-quotes filenames containing `"`, `\`, or `\n` unless `-z` is passed. `resolve.list_conflicts()` returns `'"my \\"quoted\\".txt"'` instead of `'my "quoted".txt'`, causing `resolve_file(r, path, ...)` and `projects_service.conflicts()` to fail with `fatal: pathspec ... did not match any files`. `branch.compare_branches()` returns quoted/escaped paths for files with quotes or newlines.
Reproduction:
```python
from dlnet.gitops import resolve

# Merge conflict on file named `my "quoted".txt`:
confs = resolve.list_conflicts(r)
resolve.resolve_file(r, confs[0], "mine")
```
Actual:
```
list_conflicts: ['"my \\"quoted\\".txt"']
resolve fname2 FAILED: GitError fatal: pathspec '"my \"quoted\".txt"' did not match any files
```
Expected: `list_conflicts(r)` must return `['my "quoted".txt']` (matching `repo.status(r)["conflicts"]`, which uses `-z`) and `resolve_file` must succeed.
Root cause: `list_conflicts` runs `git diff --name-only --diff-filter=U` and `compare_branches` runs `git diff --name-only base...head`, both without `-z`.
Suggested fix: Add `-z` and split on `"\0"` (`[p for p in out.split("\0") if p]`) in `resolve.list_conflicts()` and `branch.compare_branches()` (and in `projects_service.commit_files()` via `git show -z --name-status`).

---

## a5-projects-14: `branch.switch_branch(..., stash=True)` stashes dirty work before checking branch existence
Severity: medium
Affected: `dlnet/gitops/branch.py` (`switch_branch`), lines 34-44
Impact: When a user runs `dlnet git branch --op switch --name <typo> --stash` on a dirty tree, `switch_branch` stashes all uncommitted changes first and then fails `git checkout <typo>`, leaving the user's working tree wiped back to HEAD with their edits hidden in `stash@{0}`.
Reproduction:
```python
from dlnet.gitops import branch

(r / "README.md").write_text("unsaved edits\n")
branch.switch_branch(r, "nonexistent-branch", stash=True)  # raises GitError
# README.md is now reverted to committed content and stash@{0} was created!
```
Actual:
```
switch failed as expected: error: pathspec 'nonexistent-branch' did not match any file(s) known to git
a.txt after failed switch: 'v1\n'
stashes: [{'index': 0, 'ref': 'stash@{0}', 'message': 'On main: auto-stash before switching to nonexistent-branch'}]
```
Expected: A failed branch switch to a nonexistent branch must leave the working tree and stash list untouched.
Root cause: `switch_branch` calls `stash_save()` before verifying `refs/heads/<name>` exists (and does not restore the stash on checkout failure).
Suggested fix: Verify `git rev-parse --verify -q refs/heads/<name>` (and reject names starting with `-`) before stashing, and if checkout still fails, pop the auto-stash before re-raising.

---

## a5-projects-15: `notebook.sync.py_to_ipynb()` wipes existing cell outputs on sync, and `parse_percent()` misparses `# %%` in strings and `[raw]` cells
Severity: medium
Affected: `dlnet/notebook/sync.py` (`py_to_ipynb`, `parse_percent`), lines 125-131, 67-93
Impact:
1. Calling `py_to_ipynb(py_path, nb_path)` when `nb_path` already exists with executed cell outputs overwrites `nb_path` with empty outputs (`outputs: []`, `execution_count: None`), losing all notebook outputs on every sync.
2. `parse_percent()` splits a code cell in half whenever a triple-quoted Python string contains a line starting with `# %%`, producing two syntactically broken cells, and turns `# %% [raw]` cells into `"code"` cells.
Reproduction:
```python
from dlnet.notebook import sync

# 1. Triple-quoted string containing `# %%`:
cells = sync.parse_percent('# %%\ns = """\n# %%\nnot a cell\n"""\n# %% [raw]\nraw text\n')
# 2. py_to_ipynb overwriting an existing .ipynb with saved outputs:
sync.py_to_ipynb(py_f, nb_f)
```
Actual:
```
parse_percent cells: [('code', '\'s = """\''), ('code', '\'not a cell\\n"""\''), ('code', "'raw text'")]
# And py_to_ipynb overwrites nb_f with outputs=[] without reading existing nb_f.
```
Expected: Syncing `example.py` to an existing `example.ipynb` should combine inputs with existing outputs (e.g. via `jupytext.combine.combine_inputs_with_outputs`), and `parse_percent()` should not split inside multiline string tokens and should preserve `raw` cells.
Root cause: `py_to_ipynb()` unconditionally runs `nb = jupytext.read(src, fmt="py:percent"); nbformat.write(nb, dst)` without reading existing `dst`; `parse_percent()` applies `CELL_MARKER.match(line)` line-by-line without lexical awareness and maps any tag not containing `[markdown]` to `"code"`.
Suggested fix: In `py_to_ipynb`, if `dst.is_file()`, read the existing notebook with `nbformat.read(dst, as_version=4)` and merge outputs onto matching cells (using `jupytext.combine.combine_inputs_with_outputs` when available, or matching cell source). In `parse_percent`, track multiline string state (or use `tokenize`) and recognize `[raw]` tags.

---

## a5-projects-16: `mcp_tools_example._example_run()` crashes with `NotADirectoryError` on `.ipynb` files and `_example_import()` leaks `BadZipFile` on corrupt `.mlx`
Severity: medium
Affected: `dlnet/mcp_tools_example.py` (`_example_run`, `_example_import`), lines 122-148; `dlnet/notebook/catalog.py` (`_extract_mlx_text`), line 266
Impact:
1. Passing a `.ipynb` file path to `dlnet_example(action='run', path='data/demo.ipynb')` immediately fails with `could not start the job: [Errno 20] Not a directory`, even though `dlnet example run` and `_check_shipped_example` explicitly accept `.ipynb` files.
2. Calling `dlnet_example(action='import', source='data/bad.mlx')` on a corrupt `.mlx` file raises an unhandled `zipfile.BadZipFile` (or `ET.ParseError`) instead of `ServiceError(E-ARGS-INVALID)`.
Reproduction:
```python
from dlnet import mcp_tools

svc = mcp_tools.Service(tmp_path)
# 1. Run on .ipynb file:
svc.tool_example(
    {"action": "run", "path": "data/demo.ipynb", "wait": 5}, lambda *a: None, lambda: False
)
# 2. Import corrupt .mlx:
svc.tool_example({"action": "import", "source": "data/corrupt.mlx"}, lambda *a: None, lambda: False)
```
Actual:
```
run file result: {..., 'status': 'failed', 'error': "could not start the job: [Errno 20] Not a directory: '.../data/demo.ipynb'", 'ok': False}
corrupt .mlx -> BadZipFile File is not a zip file
```
Expected: `_example_run` should use `folder.parent` as `cwd`/`out` when `folder.is_file()`; `_example_import` should catch corrupt archives/XML and raise `ServiceError(..., error_id="E-ARGS-INVALID")`.
Root cause: `_example_run` passes `cwd=folder, out=folder` directly to `self.jobs.submit` without checking `folder.is_file()`; `_extract_mlx_text` does not convert `zipfile.BadZipFile`/`ET.ParseError` to `ValueError`, and `_example_import` only catches `(ValueError, FileNotFoundError)`.
Suggested fix: In `_example_run`, set `work_dir = folder.parent if folder.is_file() else folder` and pass `cwd=work_dir, out=work_dir`. In `_extract_mlx_text`, catch `(zipfile.BadZipFile, ET.ParseError)` and raise `ValueError(f"{path.name}: invalid .mlx archive: {exc}")`.

---

## a5-projects-17: `project.template.create_project()` generates invalid `pyproject.toml` when project name contains double quotes
Severity: medium
Affected: `dlnet/project/skeleton.py` (`PYPROJECT`, `files`), lines 16, 745-779
Impact: Creating a research project whose name contains double quotes (e.g. `dlnet project new 'my "quoted" study'`) succeeds without warning, but the generated `pyproject.toml` is syntactically invalid TOML, breaking `pip install -e .` and `pytest`.
Reproduction:
```python
import tomllib
from pathlib import Path
from dlnet.project import template

res = template.create_project('my "quoted" study', tmp_path, git=False)
tomllib.loads((Path(res["path"]) / "pyproject.toml").read_text())
```
Actual:
```
quoted name pyproject.toml INVALID: TOMLDecodeError Expected newline or end of document after a statement (at line 8, column 20)
```
Expected: Every generated project skeleton must have valid `pyproject.toml` and pass its own `pip install -e .` / `pytest` checks (or reject unsupported characters in the project name upfront).
Root cause: `skeleton.files()` performs raw `.replace("__NAME__", name)` into `description = "__NAME__: a long-running research project"`, leaving `"` and `\` unescaped in TOML (and similarly unescaped in Python triple-quoted docstrings in `INIT` if `name` contains `"""` or ends with `"` / `\`).
Suggested fix: Escape `name` with `json.dumps(f"{name}: a long-running research project")` for TOML strings in `PYPROJECT` and safely escape/quote `name` in Python docstrings (`INIT`).

---

## a5-projects-18: `project.check.check_research()` rejects valid explicit-indices `splits.json` and crashes with `JSONDecodeError` on corrupt `manifest.json`/`run.json`
Severity: medium
Affected: `dlnet/project/check.py` (`_splits`, `check_research`), lines 45, 89, 113
Impact:
1. A project using explicit stored indices in `splits/splits.json` with empty `fractions: {}` (the exact format supported and tested in the generated project's own `data.py` and `tests/test_data.py`) fails `dlnet project check` with `splits_invalid`.
2. If `data/manifest.json` or any `runs/E*/**/run.json` is truncated or malformed JSON, `dlnet project check` crashes with an unhandled `json.JSONDecodeError` traceback instead of returning a structured error report.
Reproduction:
```python
from dlnet.project import check, template

# 1. Valid splits.json with explicit indices and fractions={}:
check.check_all(pdir)  # -> {'ok': False, 'errors': [{'kind': 'splits_invalid', ...}]}
# 2. Corrupt data/manifest.json or runs/E001/seed-1/run.json:
(pdir / "data" / "manifest.json").write_text("{corrupt json")
check.check_all(pdir)  # -> unhandled JSONDecodeError!
```
Actual:
```
explicit indices check_all: False [{'kind': 'splits_invalid', 'path': 'splits/splits.json'}]
corrupt manifest.json -> JSONDecodeError Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
corrupt run.json -> JSONDecodeError Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
```
Expected: Explicit-indices splits with a valid `indices_sha256` should pass `check_all()`, and corrupt JSON files in `data/manifest.json` or `runs/**/run.json` should produce structured `errors` entries (matching how `_splits` and `explog.read_rows` already handle malformed files).
Root cause: `_splits()` unconditionally requires `abs(sum(spec["fractions"].values()) - 1) < 1e-6` even when `spec.get("indices")` is populated; `manifest.verify()`/`manifest.digest()` and line 113's `json.loads(info.read_text(...))` have no `try/except ValueError`.
Suggested fix: In `_splits()`, treat `spec.get("indices")` (a non-empty dict of lists) as valid without requiring `fractions` to sum to 1 (while still validating `indices_sha256`). Wrap `manifest.verify()`, `manifest.digest()`, and `run.json` parsing in `try/except (ValueError, TypeError, OSError)` to emit `manifest_malformed` / `run_malformed` errors.

---

## a5-projects-19: `worktrees.remove_worktree()` fails on manually deleted worktrees and `add_worktree()` nests worktrees when called from inside a linked worktree
Severity: medium
Affected: `dlnet/gitops/worktrees.py` (`add_worktree`, `remove_worktree`), lines 105, 130-131
Impact:
1. If a user calls `worktrees.add_worktree(wt_path, "exp2")` from inside an existing worktree `wt_path`, `add_worktree` creates a nested worktree `<repo>/.dlnet/worktree/exp1/.dlnet/worktree/exp2` inside `exp1` (and edits `exp1/.gitignore`) instead of placing it under `<primary>/.dlnet/worktree/exp2`.
2. If a user deletes a worktree directory manually on disk and runs `dlnet worktree remove exp1 --force`, `remove_worktree` fails with `fatal: '<cwd>/exp1' is not a working tree`.
Reproduction:
```python
import shutil
from dlnet.gitops import worktrees

wt1 = worktrees.add_worktree(r, "exp1")
wt2 = worktrees.add_worktree(wt1["path"], "exp2")  # nested inside exp1!
shutil.rmtree(wt1["path"])
worktrees.remove_worktree(r, "exp1", force=True)  # fails with '/src/exp1' is not a working tree!
```
Actual:
```
w2 created nested inside w1?: True
remove deleted wt FAILED: GitError fatal: '/src/exp1' is not a working tree
```
Expected: `add_worktree` should create worktrees under `primary_worktree(repo) / ".dlnet/worktree" / name`; `remove_worktree` should match `candidate` against registered worktree paths in `wts` even if the folder was already deleted on disk.
Root cause: `add_worktree` uses `root = repo_root(repo)` instead of `primary_worktree(repo)`; `remove_worktree` uses `str(candidate) if candidate.exists() else str(Path(name_or_path).resolve())`, falling back to process CWD when the worktree directory no longer exists on disk.
Suggested fix: Use `primary_worktree(repo)` in `add_worktree` and `remove_worktree`; in `remove_worktree`, select `str(candidate)` when `candidate.exists()` OR `str(candidate) in {w["path"] for w in wts}` (and resolve relative `name_or_path` against `root`, not CWD).

---

## a5-projects-20: `skills.parse()` fails on CRLF `SKILL.md` files and `skills_cli.install(..., force=True)` crashes over an existing file
Severity: medium
Affected: `dlnet/skills/__init__.py` (`parse`), line 78; `dlnet/skills_cli.py` (`install`), line 71
Impact:
1. Any `SKILL.md` saved with Windows CRLF (`\r\n`) line endings fails to parse with `ValueError: <folder>/SKILL.md: the frontmatter is not closed with ---`.
2. Running `dlnet skills install <client> --force` when `<dest>/<skill_name>` is a regular file (instead of a directory) crashes with an unhandled `FileExistsError` traceback instead of replacing it or raising `CliError`.
Reproduction:
```python
from dlnet import skills, skills_cli

skills.parse("---\r\nname: demo\r\ndescription: hi\r\n---\r\nbody\r\n", "demo")
# And with (dest / "dlnet-quickstart") created as a regular file:
skills_cli.install(dest, force=True)
```
Actual:
```
parse CRLF FAILED: ValueError demo/SKILL.md: the frontmatter is not closed with ---
skills install --force over file FAILED: FileExistsError [Errno 17] File exists: '.../skills/dlnet-quickstart'
```
Expected: `skills.parse()` should handle `\r\n` line endings cleanly; `skills_cli.install(..., force=True)` should replace an existing regular file at `dest / s.name` (or raise a clean `CliError(E-PATH-REFUSED)`).
Root cause: `skills.parse()` splits with `text.split("\n")` (keeping `\r`) and checks `lines[0].strip() != "---"` (which passes), then runs `lines.index("---", 1)` (which fails against `"---\r"`). `skills_cli.install()` runs `folder.mkdir(parents=True, exist_ok=True)` without checking `folder.is_file()`.
Suggested fix: Use `text.splitlines()` in `skills.parse()` (and locate the closing delimiter via `next(i for i in range(1, len(lines)) if lines[i].strip() == "---")`). In `skills_cli.install()`, if `folder.exists() and not folder.is_dir()`, unlink it when `force=True`.

---

## a5-projects-21: `projects_service.revert()` crashes on empty repos (`HEAD` missing) and `commit_files()` returns empty for merge commits
Severity: medium
Affected: `dlnet/projects_service.py` (`revert`, `commit_files`), lines 355, 264
Impact:
1. In an empty repository (initialized, no commits yet) where a file has been staged, clicking Revert in the dashboard (`projects_service.revert`) fails with `ServiceError: fatal: could not resolve HEAD`.
2. Clicking a merge commit in the dashboard commit graph (`projects_service.commit_files`) displays an empty file list and empty diff (`files: []`, `diff: ""`).
Reproduction:
```python
from dlnet import projects_service
from dlnet.gitops import project

# Empty repo (git init, no commits), stage first.txt, open_project, then revert:
projects_service.revert({"path": str(r), "file": "first.txt", "confirm": True})
# Repo with a --no-ff merge commit at HEAD:
projects_service.commit_files(r, sha)
```
Actual:
```
empty repo revert FAILED: ServiceError fatal: could not resolve HEAD
merge commit_files: {'rev': 'fcc18cfc...', 'files': [], 'diff': ''}
```
Expected: Reverting a staged file in an empty repo should cleanly unstage it (or inform the user no commit exists to restore from); `commit_files` should show the changes introduced by a merge commit (`-m --first-parent`).
Root cause: `revert()` unconditionally runs `git restore --source=HEAD --staged --worktree` without checking whether `HEAD` exists; `commit_files()` runs `git show --name-status --format= <rev>` and `repo.diff(rev=...)` without `-m --first-parent`, which git omits for non-conflicted merge commits.
Suggested fix: In `revert()`, check `git rev-parse --verify -q HEAD`; when `HEAD` does not exist (or the file is newly added and absent in `HEAD`), unstage with `git rm --cached -- :(literal)<rel>` rather than failing on `--source=HEAD`. In `commit_files()` / `repo.diff(rev=...)`, consider `-m --first-parent` for merge commits.

---

## a5-projects-22: `project.explog.split()` crashes with `LogError` if any prose line before the table starts with `|`
Severity: low
Affected: `dlnet/project/explog.py` (`split`), line 82
Impact: If a user adds a note or ASCII diagram line starting with `|` in the intro text above the experiment table in `experiments/LOG.md`, every `explog` command (`dlnet project exp new`, `dlnet project check`, `scripts/train.py`) fails with `LogError: not a table row`.
Reproduction:
```python
from dlnet.project import explog

text = f"# Experiment log\n\n| note: see diagram\n\n{explog.HEADER}\n{explog.SEPARATOR}\n"
explog.split(text)
```
Actual:
```
explog.split FAILED: LogError not a table row: '| note: see diagram'
```
Expected: `split()` should skip non-header lines (even if they begin with `|`) and find the actual table header below them.
Root cause: Line 82 calls `_cells(line)` directly inside the header scan; `_cells()` raises `LogError` if a line starting with `|` does not also end with `|`.
Suggested fix: Only call `_cells(line)` when `stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2` (or catch `LogError` while scanning for `start`).

---

## a5-projects-23: `open_project.open_example(..., git=True)` writes a `.gitignore` missing `.env` and `.dlnet/worktree/`
Severity: low
Affected: `dlnet/notebook/open_project.py` (`GITIGNORE`), lines 20-34
Impact: Running `dlnet example open tabular/sample_classification --to <dir> --git` creates a git project whose `.gitignore` omits `.env` and `.dlnet/worktree/`. Immediately running `dlnet project check` on the freshly opened project warns about both missing entries, and a `.env` file placed in the lab is not git-ignored by default.
Reproduction:
```python
from dlnet.notebook import open_project
from dlnet.gitops import check

open_project.open_example("tabular/sample_classification", dest, git=True)
check.check_project(dest)
```
Actual:
```
opened_ex gitops check: True [] [{'kind': 'missing_gitignore', 'entry': '.dlnet/worktree/'}, {'kind': 'missing_gitignore', 'entry': '.env'}]
```
Expected: A project freshly created by `dlnet example open --git` should satisfy `dlnet.gitops.check.REQUIRED_GITIGNORE` with zero `missing_gitignore` warnings and ignore `.env` by default.
Root cause: `open_project.GITIGNORE` is hardcoded independently of `dlnet.gitops.check.REQUIRED_GITIGNORE` and omits `.dlnet/worktree/` and `.env`.
Suggested fix: Include `.dlnet/worktree/` and `.env` in `open_project.GITIGNORE` (or build it from `REQUIRED_GITIGNORE`).

---

## a5-projects-24: `gitops.project.new_project()` (bare template) silently overwrites existing files in non-empty folders
Severity: low
Affected: `dlnet/gitops/project.py` (`new_project`), lines 131-152
Impact: Running `dlnet project new <existing-dir> --template bare` silently overwrites existing `.gitignore`, `.gitattributes`, `AGENTS.md`, and `dlnet.project.yaml` without warning or confirmation (and if `--no-git` is not passed, runs `git init && git add -A && git commit` over all pre-existing files in that directory).
Reproduction:
```python
from dlnet.gitops import project

(existing / ".gitignore").write_text("my_custom_secret_ignore/\n")
(existing / "AGENTS.md").write_text("# My hand-written agent rules\n")
project.new_project(existing, git_init=False)
```
Actual:
```
.gitignore after bare new_project: '.dlnet/worktree/\ndata/\nruns/\n__pycache__'
AGENTS.md after bare new_project: '# Project agent notes\n\nThis is a DLNet p'
```
Expected: Consistent with `dlnet/project/template.py:create_project()` and `dlnet/projects_service.py:new_project()`, creating a new project into a non-empty folder must refuse with `GitError` instead of silently clobbering existing user files.
Root cause: `gitops.project.new_project()` calls `pdir.mkdir(parents=True, exist_ok=True)` and writes files unconditionally without checking `any(pdir.iterdir())`. Also note line 151 `(pdir / rel).write_text(...)` does not create parent directories if `extra_files` contains nested relative paths.
Suggested fix: Raise `GitError(f"{pdir} already exists and is not empty")` when `pdir.exists() and (not pdir.is_dir() or any(pdir.iterdir()))` (matching `projects_service.new_project`), and ensure `(pdir / rel).parent.mkdir(parents=True, exist_ok=True)`.

---

## Branch `refactor-interfaces` Check (`eec9a17`, `c8b99e8`, `6ca1c83`)

All three unmerged commits on `refactor-interfaces` are **already present on `dev` (`92a8715`)** in equivalent or improved form:

1. **`eec9a17`** (`fix BUG-015, BUG-001; BUG-010 not reproducible`):
   - **BUG-015** (`dlnet mcp --stdio` SIGTERM handling): Already in `dev` at `dlnet/mcp_stdio.py` lines 135-138 (`with cli_util.sigterm_as_interrupt():`) with regression test `tests/test_regression.py:3561`.
   - **BUG-001** (`dlnet update` missing CA store hint): Already in `dev` at `dlnet/selfmanage_cli.py` lines 57-63 (`_tls_hint()`, also combined with `_network_hint()`) with regression test `tests/test_regression.py:3581`.
   - **BUG-010** (`test_bug_010_is_not_reproducible_on_the_current_code`): Already in `dev` at `tests/test_selfmanage.py` lines 814-835.
2. **`c8b99e8`** (`UX-001`: epoch budget pins auto threads to 1):
   - Already in `dev` at `dlnet/design_run.py` lines 229-256 (`thread_request(args, dev)`, refined to also account for device) with regression test `tests/test_regression.py:3607`.
3. **`6ca1c83`** (`BUG-010 proof test: use the real run_visible`):
   - Already in `dev` at `tests/test_selfmanage.py` line 824 (`monkeypatch.setattr(selfmanage, "run_visible", REAL_RUN_VISIBLE)`).

---

## Checked and fine

- **v2.19.0 -> v2.19.1 diff**: No files in `dlnet/gitops/`, `dlnet/project/`, `dlnet/projects_service.py`, `dlnet/notebook/`, `dlnet/examples_pkg/`, `dlnet/example_*.py`, `dlnet/skills/`, `dlnet/skills_cli.py`, or `dlnet/plugins_cli.py` changed between v2.19.0 and v2.19.1. The only related v2.19.1 change was `dlnet/mcp_tools_example.py` (BUG-099), audited above (yielding `a5-projects-06`).
- **Fresh research project skeleton (`dlnet project new my_study --git`)**: Passes `dlnet project check` (`ok=True`, 0 errors, 0 warnings) and passes its own generated `pytest` suite (`13 passed in 2.66s`) inside `localhost/dlnet-dev`.
- **Shipped example (`dlnet/examples_pkg/tabular/sample_classification/example.py`)**: Runs end-to-end cleanly inside `localhost/dlnet-dev` via `dlnet_example(action='copy')` + `dlnet_example(action='run')` (`returncode=0`).
- **Generated `baselines.ipynb` execution across plugins**: Ran `dlnet design` + executed every code cell of the generated `baselines.ipynb` (`EPOCHS=1`, `DLNET_NO_INSTALL=1`) for `tabular` (classification, single-target regression, multi-target regression), `forecasting`, `graph`, `recsys`, `text`, `anomaly`, `hsi_sr`, `image_reconstruction`, and `image_segmentation` — all 11 exited with code 0.
- **Git submodules**: `repo.status()` and `check.check_project()` handle repositories containing a git submodule cleanly without crashing (`ok=True`).
- **Filenames with leading dashes, spaces, and non-ASCII**: `repo.changed_files()`, `commit.commit()`, and `repo.diff(path=...)` handle `-leading-dash.txt`, spaces, and accented names cleanly (after BUG-075).
- **`dlnet/plugins_cli.py`**: `dlnet plugins` and `dlnet plugins --json` run cleanly and output valid Markdown/JSON for all 16 registered plugins.
- **`dlnet/notebook/data_fetch.py`**: Tested sample plugin materialization and external metadata reporting.
- **`dlnet/gitops/github.py`**: Reviewed `gh` argument construction and confirmation guards (`confirm=True` for visibility, `confirm_delete == owner/repo` for deletion).

## Not reproduced

- **Arbitrary code execution bypass of BUG-099 via non-`.ipynb` filename in `dlnet_example(action='run')`**: `_check_shipped_example()` only inspects `.py` and `.ipynb` suffixes, so a client-written notebook saved as `data/pwn.json` passes `_check_shipped_example()`. However, execution is blocked incidentally because `_example_run()` passes `cwd=folder` (a file), failing with `NotADirectoryError` (`a5-projects-16`). Once `a5-projects-16` is fixed to support file paths in `_example_run()`, `_check_shipped_example()` would immediately become bypassable via non-`.ipynb` filenames unless `_check_shipped_example()` also checks any file target regardless of suffix!
- **Real `jupytext` / `nbclient` notebook execution**: `jupytext`, `nbformat`, and `nbclient` are not installed in `localhost/dlnet-dev`; `py_to_ipynb` output loss (`a5-projects-15`) was reproduced with the same fake `nbformat`/`jupytext` interface used by `tests/test_notebook_framework.py` and verified directly against `dlnet/notebook/sync.py` lines 125-131.

## Not covered

- Real GitHub API interactions via `gh` CLI (networked `dlnet github` / `dlnet version release`), Windows-specific path/drive handling in `baselines.py` and `gitops`, and real `jupyter lab` server startup (`dlnet example open --jupyter`, `jupyterlab` not installed in container).
- Full `examples/run_example.py` on external downloaded datasets (requires external network downloads).
