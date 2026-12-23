"""`dlnet exp start|list|status|update`: the command line of `dlnet.exp` (registered in `dlnet/cli.py`).

    dlnet exp start [E012] "hypothesis" [--from main] [--agent claude|codex|agy] [--model M]
    dlnet exp list | status E012 | update E012      (--json on all of them)

`start` reuses `dlnet project exp new` for the log row and the config; `update` merges the base
branch into the experiment and lists conflicts instead of resolving them.
"""

from __future__ import annotations

import json
from typing import Any

from ..cli_util import EXIT_FAIL, CliError
from ..project import explog
from . import lifecycle
from .errors import ExpError

ACTIONS = ("start", "list", "status", "update")


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "exp",
        help="experiment worktrees: start one (worktree + branch + agent), list, status, update "
        "from main",
    )
    p.add_argument("action", choices=ACTIONS, help="exp action")
    p.add_argument(
        "exp_id",
        nargs="?",
        help="start: the experiment ID (E012; default: the next free one) or the hypothesis; "
        "status, update: the ID",
    )
    p.add_argument("hypothesis", nargs="?", help='start: the hypothesis, quoted ("...")')
    p.add_argument("--repo", default=".", help="project folder (default: .)")
    p.add_argument(
        "--from", dest="base", help="start: the branch to start from (default: the project's main)"
    )
    p.add_argument(
        "--agent", choices=lifecycle.AGENTS, help="start: the agent CLI of this experiment"
    )
    p.add_argument("--model", help="start: the model the agent asks for")
    p.add_argument("--json", action="store_true", help="print JSON output")
    return p


def _emit(args: Any, payload: Any, text: str) -> None:
    print(json.dumps(payload, indent=2) if args.json else text)


def _need_id(args: Any) -> str:
    if not args.exp_id:
        raise CliError(
            f"exp {args.action} needs the experiment ID (E012)", error_id="E-ARGS-INVALID"
        )
    return str(args.exp_id)


def _start(args: Any) -> int:
    exp_id, text = args.exp_id, args.hypothesis
    if exp_id and not explog.ID_RE.match(exp_id) and text is None:
        exp_id, text = None, exp_id  # `dlnet exp start "hypothesis"`
    res = lifecycle.start(
        args.repo, text, exp_id, base=args.base, agent=args.agent, model=args.model
    )
    _emit(
        args,
        res,
        f"{res['id']}: worktree {res['abs_path']} (branch {res['branch']})\n"
        f"next: dlnet chat --exp {res['id']} --project {args.repo}   (the agent works in that folder)",
    )
    return 0


def _row_text(r: dict[str, Any]) -> str:
    folder = "ok" if r["exists"] else "MISSING"
    dirty = " dirty" if r["dirty"] else ""
    running = " running:" + str(r["running"]) if r["running"] else ""
    return (
        f"{r['id']}  {r['state']:<8} {folder:<7} +{r['ahead']}/-{r['behind']}{dirty}{running}  "
        f"{r['branch']}"
    )


def _list(args: Any) -> int:
    rows = lifecycle.list_experiments(args.repo)
    others = lifecycle.other_worktrees(args.repo)
    lines = [_row_text(r) for r in rows] or ['no experiments (dlnet exp start "hypothesis")']
    lines += [f"{w['branch']}  {w['path']}  (dlnet worktree, not an experiment)" for w in others]
    _emit(args, {"experiments": rows, "other_worktrees": others}, "\n".join(lines))
    return 0


def _status(args: Any) -> int:
    st = lifecycle.status_of(args.repo, _need_id(args))
    lines = [
        f"{st['id']}: {st['hypothesis']}",
        f"branch {st['branch']}  base {st['base']} ({st['base_sha'][:7]})  state {st['state']}",
        f"worktree {st['abs_path']}"
        + ("" if st["exists"] else "  (folder missing: dlnet exp update restores it)"),
        f"agent {st['agent'] or '-'}  model {st['model'] or '-'}  mlflow {st['mlflow_experiment']}",
        f"ahead {st['ahead']}, behind {st['behind']}; "
        + ("uncommitted changes" if st["dirty"] else "clean")
        + (", detached HEAD" if st["detached"] else "")
        + (f", merge in progress: {', '.join(st['conflicts'])}" if st["merging"] else ""),
        f"runs {len(st['runs'])}; running now {len(st['running'])}",
    ]
    _emit(args, st, "\n".join(lines))
    return 0


def _update(args: Any) -> int:
    exp_id = _need_id(args)
    res = lifecycle.update(args.repo, exp_id)
    if res["ok"]:
        text = f"{exp_id}: " + ("merged the base branch" if res["merged"] else "up to date")
        text += " (worktree restored)" if res["restored"] else ""
    else:
        text = (
            f"{exp_id}: conflicts, nothing was resolved:\n  "
            + "\n  ".join(res["conflicts"])
            + f"\nresolve them with `dlnet git resolve --repo {res['path']}`, then "
            "`dlnet git resolve --complete`"
        )
    _emit(args, res, text)
    return 0 if res["ok"] else EXIT_FAIL


def run(args: Any) -> int:
    """Dispatch `dlnet exp ...`."""
    actions = {"start": _start, "list": _list, "status": _status, "update": _update}
    try:
        return actions[args.action](args)
    except ExpError as exc:
        raise CliError(str(exc), error_id="E-EXP") from None
