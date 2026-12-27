"""Prove that a black-box check is RED on a release that had the bug and GREEN on one that fixed it.

    python qa/regression_prove.py --rpm DLNet-2.12.0-linux-x64.rpm --label 2.12.0 [--select RB-BUG-049,RB-BUG-051]

It is the matrix runner (`qa/matrix/run_matrix.py --target container`: a throwaway Fedora container
with that rpm, removed afterwards) on the `RB-BUG-*` rows, and it merges the outcome into
`qa/regression_proof.json`: `{"BUG-049": {"2.12.0": "RED", "2.15.0": "GREEN"}}`. `qa/regression.md`
shows it. It never touches an installed product and never uses the Toolbx container.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROOF = HERE / "regression_proof.json"
WORDS = {
    "PASS": "GREEN",
    "FAIL": "RED",
    "SKIPPED": "skipped",
    "NOT RUN": "not run",
    "BLOCKED": "blocked",
}


def merge(proof: dict, label: str, rows: list[dict]) -> dict:
    """Add the rows of one run (`results.json` rows) to the proof under `label`."""
    for r in rows:
        if r["id"].startswith("RB-BUG-"):
            bug = r["id"].removeprefix("RB-")
            proof.setdefault(bug, {})[label] = WORDS.get(r["state"], r["state"].lower())
    return proof


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rpm", type=Path, required=True)
    ap.add_argument("--label", required=True, help="the release the rpm is, e.g. 2.12.0")
    ap.add_argument("--select", help="comma-separated RB-BUG ids (default: all)")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rows.json"
        cmd = [sys.executable, str(HERE / "matrix" / "run_matrix.py"), "--target", "container",
               "--rpm", str(args.rpm), "--jobs", str(args.jobs), "--results-json", str(out),
               "--report-dir", str(Path(tmp) / "report"), "--group" if not args.select else "--select",
               args.select or "RB"]  # fmt: skip
        rc = subprocess.run(cmd, check=False).returncode
        if not out.is_file():
            print(f"the matrix runner wrote no rows (exit {rc})", file=sys.stderr)
            return 2
        rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    proof = json.loads(PROOF.read_text(encoding="utf-8")) if PROOF.is_file() else {}
    PROOF.write_text(
        json.dumps(merge(proof, args.label, rows), indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"proof updated for {args.label}: "
        + ", ".join(f"{r['id']} {WORDS.get(r['state'], r['state'])}" for r in rows)
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry
    sys.exit(main())
