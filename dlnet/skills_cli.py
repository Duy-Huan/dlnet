"""`dlnet skills`: the user skills of DLNet (see `dlnet/skills/__init__.py`).

    dlnet skills list [--json]
    dlnet skills show NAME
    dlnet skills install <claude|codex|agy> [--dest DIR] [--force]
    dlnet skills uninstall <claude|codex|agy> [--dest DIR]

`install` copies each skill folder to the client's skill folder (or `--dest`) and marks it; it
replaces only folders it made itself unless `--force` is given. `uninstall` removes only marked ones.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import skills
from .cli_util import CliError


def add_parser(sub) -> None:
    p = sub.add_parser(
        "skills",
        help="the DLNet skills for AI agents: list, show, install into claude / codex / agy",
    )
    p.add_argument(
        "action",
        choices=["list", "show", "install", "uninstall"],
        help="list the skills, show one, install them into a client's skill folder, or remove them again",
    )
    p.add_argument(
        "target", nargs="?", help="show: the skill name; install, uninstall: claude, codex or agy"
    )
    p.add_argument("--dest", help="install, uninstall: a skills folder instead of the client's own")
    p.add_argument(
        "--force",
        action="store_true",
        help="install: also replace a skill folder DLNet did not write",
    )
    p.add_argument("--json", action="store_true", help="list: print JSON (for scripts and AI)")


def _need(args, what: str) -> str:
    if not args.target:
        raise CliError(f"skills {args.action} needs {what}", error_id="E-ARGS-INVALID")
    return args.target


def _dest(args) -> Path:
    client = _need(args, "a client: " + ", ".join(skills.CLIENTS))
    if client not in skills.CLIENTS:
        raise CliError(
            f"client {client!r}: one of {', '.join(skills.CLIENTS)}", error_id="E-ARGS-INVALID"
        )
    return Path(args.dest) if args.dest else skills.client_dir(client)


def install(dest: Path, force: bool = False) -> list[str]:
    """Copy every skill into `dest`/<name>/; returns the names. Nothing is written when one is refused."""
    if dest.exists() and not dest.is_dir():
        raise CliError(f"{dest} is not a folder", error_id="E-PATH-REFUSED")
    found = skills.load_all()
    clash = [
        s.name
        for s in found
        if os.path.lexists(dest / s.name) and not (dest / s.name / skills.MARKER).exists()
    ]
    if clash and not force:
        raise CliError(
            f"{', '.join(clash)} already exist{'s' if len(clash) == 1 else ''} in {dest} and were not written by "
            "DLNet; nothing was installed. Use --force to replace them",
            error_id="E-EXISTS",
        )
    for s in found:
        folder = dest / s.name
        if not folder.is_dir():  # with --force: a file, or a link that leads nowhere
            folder.unlink(missing_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(s.text, encoding="utf-8")
        (folder / skills.MARKER).write_text(
            "installed by `dlnet skills install`\n", encoding="utf-8"
        )
    return [s.name for s in found]


def uninstall(dest: Path) -> tuple[list[str], list[str]]:
    """Remove the skill folders `install` made; returns (removed, kept because they are not marked)."""
    removed, kept = [], []
    for s in skills.load_all():
        folder = dest / s.name
        if not folder.is_dir():
            continue
        if (folder / skills.MARKER).exists():
            shutil.rmtree(folder)
            removed.append(s.name)
        else:
            kept.append(s.name)
    return removed, kept


def run(args) -> int:
    if args.action == "list":
        found = skills.load_all()
        if args.json:
            print(json.dumps([s.summary() for s in found], indent=2))
        else:
            for s in found:
                print(f"{s.name:32} {s.description}")
        return 0
    if args.action == "show":
        name = _need(args, "a skill name")
        try:
            print(skills.get(name).text, end="")
        except KeyError:
            names = ", ".join(s.name for s in skills.load_all())
            raise CliError(
                f"no skill {name!r}; the skills are: {names}", error_id="E-NOT-FOUND"
            ) from None
        return 0
    dest = _dest(args)
    if args.action == "install":
        done = install(dest, args.force)
        print(f"installed {len(done)} skills into {dest}")
        return 0
    removed, kept = uninstall(dest)
    print(f"removed {len(removed)} skills from {dest}")
    if kept:
        print(f"kept (not written by DLNet): {', '.join(kept)}")
    return 0
