"""Hash manifest of an exported package: a package that was changed after the export is not run.

`design` (and the gan / unfold runs) write `MANIFEST.sha256.json` next to the package files: the
SHA-256 of every Python file (train.py, model.py, predict.py, core.py, zoo/, ...) and of
config.yaml. `dlnet_train`, `dlnet_predict`, trials and sweeps call `verify` before they start a
package's own code, so a train.py edited through the file API (or by anything else with write
access to the workspace) is refused with a message instead of executed.

Not covered, because they are written later by training: model.pt, preprocess.json,
predictions.*, report.md, best_hparams.json and tests/. The manifest stops accidental or
remote edits of the code; it is not a signature (whoever can write the manifest too can
re-seal), so keep `runs/` write protected (it is, for the file API).

An older package without a manifest: `python -m dlnet.manifest seal <package>` after you read its
code, or set DLNET_ALLOW_UNSEALED=1 to accept packages without one (a modified package is still
refused when a manifest exists).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

NAME = "MANIFEST.sha256.json"
SKIP_DIRS = {"__pycache__", "tests"}


def _files(pkg: Path) -> list[Path]:
    found = [pkg / "config.yaml"]
    for p in sorted(pkg.rglob("*.py")):
        rel = p.relative_to(pkg)
        if not (SKIP_DIRS & set(rel.parts[:-1])) and p.is_file():
            found.append(p)
    return [p for p in found if p.is_file()]


def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(pkg) -> dict:
    """Write the manifest of `pkg` (call it when the package files are complete)."""
    pkg = Path(pkg)
    files = {p.relative_to(pkg).as_posix(): _digest(p) for p in _files(pkg)}
    (pkg / NAME).write_text(
        json.dumps({"version": 1, "sha256": files}, indent=2, sort_keys=True), encoding="utf-8"
    )
    return files


def _diff(root: Path, have: dict[str, Path]) -> list[str]:
    """Modified, missing and added files of `have` (relative name -> file) against the manifest."""
    try:
        want = json.loads((root / NAME).read_text(encoding="utf-8"))["sha256"]
        assert isinstance(want, dict)
    except (OSError, ValueError, KeyError, AssertionError):
        return [f"{NAME} is missing or unreadable"]
    out = [f"{n} was modified" for n, h in want.items() if n in have and _digest(have[n]) != h]
    out += [f"{n} is missing" for n in want if n not in have]
    out += [f"{n} was added" for n in have if n not in want]
    return out


def problems(pkg) -> list[str]:
    """What differs from the manifest: modified, missing and added files (empty list: intact)."""
    pkg = Path(pkg)
    return _diff(pkg, {p.relative_to(pkg).as_posix(): p for p in _files(pkg)})


def seal_tree(root) -> dict:
    """The same manifest for EVERY file under `root` (a research pack, `dlnet pack`), written as
    `<root>/MANIFEST.sha256.json`; The manifest itself is left out."""
    root = Path(root)
    files = {
        p.relative_to(root).as_posix(): _digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).as_posix() != NAME
    }
    (root / NAME).write_text(
        json.dumps({"version": 1, "sha256": files}, indent=2, sort_keys=True), encoding="utf-8"
    )
    return files


def tree_problems(root) -> list[str]:
    """What differs from the manifest of `seal_tree`: modified, missing and added files."""
    root = Path(root)
    return _diff(
        root,
        {
            p.relative_to(root).as_posix(): p
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() != NAME
        },
    )


def verify(pkg) -> None:
    """Raise ServiceError unless `pkg` still equals what the export wrote."""
    pkg = Path(pkg)
    if not (pkg / NAME).exists() and os.environ.get("DLNET_ALLOW_UNSEALED") == "1":
        return
    bad = problems(pkg)
    if bad:
        from .service import ServiceError

        raise ServiceError(
            f"{pkg.name} does not match its export manifest ({'; '.join(bad[:5])}): refusing to run "
            "it. Export the package again (dlnet design), or, if you have read the code and trust "
            f"it, run `python -m dlnet.manifest seal <package folder>` (DLNET_ALLOW_UNSEALED=1 "
            "accepts packages that have no manifest at all)",
            error_id="E-PACKAGE-INVALID",
        )


def main(argv: list[str] | None = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 2 or a[0] not in ("seal", "verify"):
        print("usage: python -m dlnet.manifest seal|verify <package folder>", file=sys.stderr)
        return 2
    if a[0] == "seal":
        print(f"sealed {len(seal(a[1]))} files in {a[1]}")
        return 0
    bad = problems(a[1])
    print("\n".join(bad) if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":  # pragma: no cover - thin wrapper around main()
    raise SystemExit(main())
