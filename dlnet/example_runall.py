"""Run several opened example folders one after the other as ONE job (the dashboard's "Run all").

Each folder's `example.py` (a percent-format script that writes `results.json` next to itself) runs
as `python example.py` with the folder as the working directory; its output goes straight to the job
log, framed by one header and one status line per example. The exit code is 1 when any example
failed. Started by `dlnet.ui_examples`; no network, no notebook extra needed.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from .service import package_python


def main(paths: list[str]) -> int:
    failed = 0
    for raw in paths:
        folder = Path(raw)
        print(f"== {folder}", flush=True)
        if not (folder / "example.py").is_file():
            print(f"== {folder}: FAILED (missing example.py)", flush=True)
            failed += 1
            continue
        t0 = time.monotonic()
        code = subprocess.run([*package_python(), "example.py"], cwd=folder, check=False).returncode
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        failed += code != 0
        print(f"== {folder}: {status} in {time.monotonic() - t0:.1f}s", flush=True)
    print(f"{len(paths) - failed}/{len(paths)} examples passed", flush=True)
    return 1 if failed else 0
