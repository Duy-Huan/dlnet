"""`dlnet update` and `dlnet uninstall`: keep DLNet current, and remove it cleanly.

    dlnet update [--check] [--json] [--via github|npm] [--yes] [--dir DIR]
    dlnet uninstall [--dry-run] [--yes] [--purge-env] [--purge-workspace PATH] [--keep-clients] [--json]

`update --check` exits 0 when up to date, 1 when a newer release exists, 2 when the lookup failed.
Without `--yes` both commands only print their plan. Details: doc/install.md.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import ssl
import sys

from . import doctor, selfmanage
from .cli_util import logs_to_stderr


def add_parser(sub):
    u = sub.add_parser(
        "update",
        help="update DLNet the way it was installed (GitHub release package or npm); "
        "prints the plan, `--yes` applies it",
    )
    u.add_argument("--check", action="store_true", help="only look: exit 0 = up to date, 1 = a newer release exists, 2 = lookup failed")  # fmt: skip
    u.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    u.add_argument("--via", choices=selfmanage.VIA, help="force the channel instead of detecting it: github (release packages) or npm (@winxkin/dlnet)")  # fmt: skip
    u.add_argument("--yes", action="store_true", help="download, verify and apply (packages: run the install command)")  # fmt: skip
    n = sub.add_parser(
        "uninstall",
        help="remove DLNet's user-level traces (servers, MCP client entries, state, optional env), "
        "then print or run the package-removal command; plan only without --yes",
    )
    n.add_argument("--dry-run", action="store_true", help="only print what would be removed (the default without --yes)")  # fmt: skip
    n.add_argument("--yes", action="store_true", help="carry the plan out, then run the package-removal command (never for a container)")  # fmt: skip
    n.add_argument("--purge-env", action="store_true", help="also delete the torch environment folder (only if DLNet made it)")  # fmt: skip
    n.add_argument("--purge-workspace", metavar="PATH", help="also delete the workspace; PATH must equal the workspace folder exactly")  # fmt: skip
    n.add_argument("--keep-clients", action="store_true", help="leave the entries in AI clients' configuration files alone")  # fmt: skip
    n.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    return u, n


def run(args) -> int:
    return run_update(args) if args.cmd == "update" else run_uninstall(args)


def _cmds(cmds) -> str:
    return " && ".join(shlex.join(c) for c in cmds)


def _code(out: dict, yes: bool) -> int:
    """1 when `--yes` had something to apply and did not (a print-only kind, a failed command)."""
    return 0 if out["status"] != "newer" or out["applied"] or not yes or not out["commands"] else 1


def _tls_hint(e: Exception) -> str:
    """A certificate failure said in plain words ("" for any other error)."""
    reason = getattr(e, "reason", e)
    if not isinstance(reason, ssl.SSLError):
        return ""
    return (f"the TLS certificate of the release server could not be verified ({reason}). "
            f"{doctor.CA_FIX}; `dlnet doctor` shows whether a CA store was found")  # fmt: skip


def _network_hint(e: Exception) -> str:
    """A release server that does not answer, with what to do ("" for any other error)."""
    why = selfmanage.reason_of(e)
    if not why:
        return ""
    return (f"the release server cannot be reached ({why}); this version keeps working. What to do: check "
            "the network (proxies are not used), then run the command again; or download the package "
            f"on another computer from {selfmanage.GITHUB_PAGE} and install it")  # fmt: skip


def run_update(args) -> int:
    try:
        if args.check:
            info = selfmanage.check(args.via)
            info.pop("release")
            code = 1 if info["status"] == "newer" else 0
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                print(f"DLNet {info['current']} ({info['install']['kind']}); latest {info['latest']}: "
                      + {"newer": "an update exists", "current": "up to date",
                         "ahead": "newer than the latest release, nothing to do"}[info["status"]])  # fmt: skip
            return code
        with logs_to_stderr() if args.json else contextlib.nullcontext():
            out = selfmanage.update(args.via, args.yes, log=lambda m: print(m, file=sys.stderr))
    except (selfmanage.SelfManageError, OSError, ValueError, KeyError) as e:
        print(f"dlnet update: {_tls_hint(e) or _network_hint(e) or e}", file=sys.stderr)
        return 2
    out.pop("release", None)
    if args.json:
        print(json.dumps(out, indent=2))
        return _code(out, args.yes)
    if out["status"] != "newer":
        print(f"DLNet {out['current']} is {'up to date' if out['status'] == 'current' else 'newer than the latest release'}.")  # fmt: skip
        return 0
    print(f"DLNet {out['current']} -> {out['latest']} ({out['install']['kind']})")
    if out.get("warning"):
        print("warning: " + out["warning"])
    if out["commands"]:
        label = "ran" if out["applied"] else "run" if args.yes else "would run"
        print(f"{label}: " + (_cmds(out["commands"])))  # fmt: skip
    if out.get("hint"):
        print(out["hint"])
    if out["applied"]:
        print(
            "updated. If you use a GPU, run `dlnet env setup` to update the GPU environment to this version "
            "(until then the bundled CPU program runs); `dlnet env status` shows what torch is used."
        )
    elif not args.yes:
        print("nothing was changed; add --yes to apply" + ("" if out["install"]["can_self_update"] else " (this install kind prints the command only: run it yourself)"))  # fmt: skip
    return _code(out, args.yes)


def run_uninstall(args) -> int:
    yes = args.yes and not args.dry_run
    with logs_to_stderr() if args.json else contextlib.nullcontext():
        out = selfmanage.uninstall(yes, args.purge_env, args.purge_workspace, args.keep_clients)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(("Uninstall" if yes else "Uninstall plan (nothing changed; add --yes)") + f", install kind: {out['install']['kind']}")  # fmt: skip
        for s in out["steps"]:
            mark = "done " if s["done"] else "error" if s.get("error") else "     "
            print(f"  [{mark}] {s['action']}: {s['target']}" + (f"  ({s.get('error') or s.get('note')})" if s.get("error") or s.get("note") else ""))  # fmt: skip
        for b in out["backups"]:
            print(f"  left alone (your config as it was before DLNet): {b}")
        for h in out["hand_made"]:
            print(f"  not removed, you added it by hand: {h['name']!r} in {h['file']}")
        p = out["package"]
        if p["commands"]:
            print(
                ("  ran: " if p["run"] else "  next, remove the package: ") + _cmds(p["commands"])
            )
        if p["note"]:
            print("  " + p["note"])
    failed = any(s.get("error") for s in out["steps"]) or out["package"].get("done") is False
    return 1 if yes and failed else 0
