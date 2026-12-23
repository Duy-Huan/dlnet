"""Experiment worktrees: one git worktree, one branch and one agent per experiment (v2.11.0).

`dlnet exp start|list|status|update` is the command line of this API. The packages exp-merge-gate
(validate, merge, close) and exp-ui-mcp (MCP tool, dashboard) call it; they must not read the
registry file or run `git worktree` themselves.

Layout (all of `.dlnet/` is in `<git-common-dir>/info/exclude`, so `git status` stays clean):

    <project>/.dlnet/worktrees/E012            worktree of experiment E012
    <project>/.dlnet/registry/worktrees.json   id, branch, base, base_sha, agent, model, state,
                                               mlflow_experiment, hypothesis, agents (claims)
    branch dlnet/exp/E012-<slug>               never pushed (`dlnet git push` refuses it)

Every function takes `path`: any folder of the project or of one of its experiment worktrees; the
primary worktree is found from it. Errors are `ExpError` (error id `E-EXP`).

Lifecycle
    start(path, hypothesis=None, exp_id=None, *, base=None, agent=None, model=None) -> entry
    list_experiments(path) -> [view]       other_worktrees(path) -> the older `dlnet worktree add`
    status(path, exp_id) -> view           get(path, exp_id) -> entry
    update(path, exp_id) -> {ok, merged, restored, conflicts, merging, path, synced_sha}

For the merge gate
    status(...)["base_sha"], ["merge_base"], ["base_tip"], ["ahead"], ["behind"], ["dirty"]
    log_rows(path, ref)       rows of experiments/LOG.md committed at `ref` (the baseline lives
                              in the log of main; no checkout needed)
    runs(path, exp_id)        every run with `commit`, `dirty`, `seed`, `status`, `metrics`,
                              `exp`, `branch`
    main_lock(path, what)     exclusive lock for any change to main; hold it for the whole merge
    running_in(path, exp_id)  live agents and processes in the worktree; `exp close` refuses while
                              it is not empty
    registry.update(path, fn) change entries (`state`: active, merged, rejected) under the lock

For agents (chat, MCP)
    claim_agent / release_agent   one writer per worktree; a second session gets role "reader"
    agent_env(path, exp_id)       the environment of a pinned agent session
    protect_main(path), set_protect_main(path, on), check_agent_write(path, action),
    protected_reason(path)        agents cannot write on main (`gitops.guard`)

`status(...)` keys: the entry, plus `abs_path`, `exists`, `head`, `detached`, `dirty`, `changed`,
`merging`, `conflicts`, `base_tip`, `ahead`, `behind`, `merge_base`, `running`, `log`, `runs`.
"""

from __future__ import annotations

from ..gitops.guard import check_agent_write, protected_reason
from . import registry
from .agents import agent_env, claim_agent, release_agent, running_in
from .errors import ExpError
from .lifecycle import (
    AGENTS,
    get,
    list_experiments,
    log_rows,
    other_worktrees,
    runs,
    start,
    update,
)
from .lifecycle import status_of as status
from .locks import main_lock
from .paths import project_root
from .protect import protect_main, set_protect_main

__all__ = [
    "AGENTS",
    "ExpError",
    "agent_env",
    "check_agent_write",
    "claim_agent",
    "get",
    "list_experiments",
    "log_rows",
    "main_lock",
    "other_worktrees",
    "project_root",
    "protect_main",
    "protected_reason",
    "registry",
    "release_agent",
    "running_in",
    "runs",
    "set_protect_main",
    "start",
    "status",
    "update",
]
