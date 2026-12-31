"""`dlnet exp start|list|status|update|commit|check|train|validate|merge|close`: the command line of `dlnet.exp`.

    dlnet exp start [E012] "hypothesis" [--from main] [--agent claude|codex|agy] [--model M]
    dlnet exp list | status E012 | update E012      (--json on all of them)
    dlnet exp commit E012 "what changed"     dlnet exp check E012
    dlnet exp train E012 [--seeds 1,2,3] [--device auto]
    dlnet exp validate E012 [--baseline E007] [--metric val_acc] [--accept tie --reason "..."]
    dlnet exp merge E012 [same options] [--tag]
    dlnet exp close E012 --reason "..." [--delete-branch] [--discard-runs] [--discard-uncommitted]

`start` reuses `dlnet project exp new` for the log row and the config; `update` merges the base
branch into the experiment (the log by row) and lists conflicts instead of resolving them;
`commit` and `train` do in the worktree what you would type there (for an agent without a shell);
`check` runs the project's tests and the project check before a training (gate steps 1 to 3);
`validate` runs the merge gate and changes nothing; `merge` runs it under the main lock and lands
the experiment only when every step passes; `close` records a rejected experiment on main.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..cli_util import EXIT_FAIL, CliError, command_line
from ..project import explog
from . import gate, landing, lifecycle, summary, verdict, work
from .errors import ExpError

ACTIONS = (
    "start", "list", "status", "update", "commit", "check", "train", "validate", "merge", "close",
)  # fmt: skip


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "exp",
        help="experiment worktrees: start one (worktree + branch + agent), list, status, update "
        "from main, commit, check (tests and project check before a training), train, validate, "
        "merge into main (the gate), close",
    )
    p.add_argument("action", choices=ACTIONS, help="exp action")
    p.add_argument(
        "exp_id",
        nargs="?",
        help="start: the experiment ID (E012; default: the next free one) or the hypothesis; "
        "every other action: the ID",
    )
    p.add_argument(
        "hypothesis",
        nargs="?",
        help='start: the hypothesis, quoted ("..."); commit: the message, quoted',
    )
    p.add_argument("--repo", default=".", help="project folder (default: .)")
    p.add_argument(
        "--from", dest="base", help="start: the branch to start from (default: the project's main)"
    )
    p.add_argument(
        "--agent", choices=lifecycle.AGENTS, help="start: the agent CLI of this experiment"
    )
    p.add_argument("--model", help="start: the model the agent asks for")
    p.add_argument(
        "--baseline",
        help="validate, merge: baseline experiment (default: from the "
        "log, else the best result on main)",
    )
    p.add_argument(
        "--metric",
        help="validate, merge: the validation metric that decides "
        "(default: `metric` of dlnet.project.yaml, else the first val_* of the runs)",
    )
    p.add_argument(
        "--mode",
        choices=("max", "min"),
        help="validate, merge: higher or lower is better (default: by the metric's name)",
    )
    p.add_argument(
        "--accept",
        choices=("tie", "below-best"),
        action="append",
        help="validate, merge: let a tie, or a result that beats the chosen baseline but not the "
        "best on main, pass (repeatable; needs --reason); a worse result or too few seeds "
        "never passes",
    )
    p.add_argument(
        "--reason",
        help="validate, merge: why a tie or below-best result is accepted; close: why the experiment is rejected",
    )
    p.add_argument("--seeds", help="train: seeds, 1,2,3 (default: `seeds` of the config)")
    p.add_argument(
        "--device", help="train: auto | cpu | cuda | cuda:1 (default: `train.device` of the config)"
    )
    p.add_argument("--tag", action="store_true", help="merge: tag the merge commit exp/<ID>")
    p.add_argument(
        "--python",
        help="check, validate, merge: the python that runs the project's pytest (default: test_python of dlnet.project.yaml, the project's .venv, then the python that runs dlnet)",
    )
    p.add_argument(
        "--test-timeout",
        type=float,
        default=gate.PYTEST_TIMEOUT,
        help="check, validate, merge: seconds the project's tests may take (default: 3600)",
    )
    p.add_argument(
        "--lock-timeout",
        type=float,
        default=landing.LOCK_TIMEOUT,
        help="merge, close: seconds to wait for another change to main (default: 600)",
    )
    p.add_argument(
        "--delete-branch",
        action="store_true",
        help="close: delete the branch instead of keeping it as dlnet/archive/<ID>",
    )
    p.add_argument(
        "--discard-runs",
        action="store_true",
        help="close: do not copy the runs to runs/archive/<ID> before the worktree is removed",
    )
    p.add_argument(
        "--discard-uncommitted",
        action="store_true",
        help="close: remove the worktree although it has uncommitted changes",
    )
    p.add_argument(
        "--expect-head",
        help="merge: refuse unless the experiment's branch is still at this commit "
        "(what the user allowed)",
    )
    p.add_argument(
        "--expect-target",
        help="merge: refuse unless main is still at this commit (what the user allowed)",
    )
    p.add_argument(
        "--report",
        help="check, train, validate, merge: also write the report as JSON to this file (the dashboard reads it)",
    )
    p.add_argument(
        "--progress",
        action="store_true",
        help="check, validate, merge: print a line when each gate step starts (what a job log shows)",
    )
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
    res = verdict.with_note(args.repo, res)
    chat = command_line("dlnet", "chat", "--exp", res["id"], "--project", args.repo,
                        "--permission", "accept_edits")  # fmt: skip
    _emit(
        args,
        res,
        f"{res['id']}: worktree {res['abs_path']} (branch {res['branch']})\n"
        f"next: {chat}   "
        "(the agent works in that folder: it edits, commits, trains and validates there)\n"
        f"  or: {command_line('cd', res['abs_path'])} && python scripts/train.py {res['id']}   (after your change is committed)"
        + (f"\nnote: {res['note']}" if "note" in res else ""),
    )
    return 0


def _row_text(r: dict[str, Any]) -> str:
    folder = "ok" if r["exists"] else ("gone" if r["state"] != "active" else "MISSING")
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
    st["provisional"] = summary.provisional(args.repo, st["id"])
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
        f"verdict {st['provisional']['text']}",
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
            + f"\nresolve them with `{command_line('dlnet', 'git', 'resolve', '--repo', res['path'])}`, then "
            f"`{command_line('dlnet', 'git', 'resolve', '--complete', '--repo', res['path'])}`"
        )
    _emit(args, res, text)
    return 0 if res["ok"] else EXIT_FAIL


def _commit(args: Any) -> int:
    res = work.commit(args.repo, _need_id(args), args.hypothesis or "")
    count = f"{len(res['files'])} file{'s' if len(res['files']) != 1 else ''}"
    _emit(args, res, f"{res['id']}: {res['sha'][:12]} on {res['branch']} ({count})")
    return 0


def _train(args: Any) -> int:
    res = work.train(
        args.repo, _need_id(args), seeds=args.seeds, device=args.device, to_stderr=args.json
    )
    _write_report(args, res)
    _emit(args, res, f"next: {res['next']}")
    return 0 if res["ok"] else EXIT_FAIL


def _options(args: Any) -> gate.Options:
    return gate.Options(
        baseline=args.baseline, metric=args.metric, mode=args.mode, accept=args.accept,
        reason=args.reason, tag=args.tag, python=args.python, test_timeout=args.test_timeout,
        progress=_progress if args.progress else None,
        expect_head=args.expect_head, expect_target=args.expect_target,
    )  # fmt: skip


def _progress(line: str) -> None:
    print(line, flush=True)


def _write_report(args: Any, report: dict[str, Any]) -> None:
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")


def _validate(args: Any) -> int:
    report = gate.validate(args.repo, _need_id(args), _options(args))
    _write_report(args, report)
    _emit(args, report, gate.render(report))
    return 0 if report["ok"] else EXIT_FAIL


def _check(args: Any) -> int:
    report = gate.check(args.repo, _need_id(args), _options(args))
    _write_report(args, report)
    _emit(args, report, gate.render(report))
    return 0 if report["ok"] else EXIT_FAIL


def _aside_line(res: dict[str, Any]) -> str:
    aside = res.get("runs_aside")
    return f"\nother runs than the archived ones were kept in {aside}" if aside else ""


def _merge(args: Any) -> int:
    res = landing.merge(args.repo, _need_id(args), _options(args), lock_timeout=args.lock_timeout)
    _write_report(args, res)
    if res["merged"]:
        text = f"{res['id']}: merged into {res.get('target', 'main')} as {str(res['sha'])[:12]}"
        text += " (the bookkeeping of an earlier merge was finished)" if res.get("already") else ""
        text += _aside_line(res)
    else:
        text = gate.render(res) + f"\nnothing was merged; {res.get('target', 'main')} is unchanged"
    _emit(args, res, text)
    return 0 if res["merged"] else EXIT_FAIL


def _close(args: Any) -> int:
    res = landing.close(
        args.repo, _need_id(args), args.reason or "", delete_branch=args.delete_branch,
        discard_runs=args.discard_runs, discard_uncommitted=args.discard_uncommitted,
        lock_timeout=args.lock_timeout,
    )  # fmt: skip
    lines = [f"{res['id']}: {res['state']}" + (" (log commit on main)" if res["logged"] else "")]
    if res["archived_runs"]:
        lines.append(f"runs copied to {res['archived_runs']}")
    if res["branch"]:
        lines.append(f"branch kept as {res['branch']}")
    _emit(args, res, "\n".join(lines) + _aside_line(res))
    return 0


def run(args: Any) -> int:
    """Dispatch `dlnet exp ...`."""
    actions = {"start": _start, "list": _list, "status": _status, "update": _update,
               "commit": _commit, "check": _check, "train": _train, "validate": _validate, "merge": _merge, "close": _close}  # fmt: skip
    try:
        return actions[args.action](args)
    except ExpError as exc:
        raise CliError(str(exc), error_id="E-EXP") from None
