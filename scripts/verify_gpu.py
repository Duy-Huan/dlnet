"""Train one epoch of every network family of every plugin on the real GPU of this machine.

    python scripts/verify_gpu.py                       # every plugin, two configurations per family
    python scripts/verify_gpu.py --plugin hsi hsi_sr   # some plugins
    python scripts/verify_gpu.py --zoo 6               # also N networks of the module zoo per plugin

CI has no GPU, so a network that only fails on CUDA (BUG-024: a 5-D weight and channels_last) is
invisible there: `dlnet design` drops it with a warning and ranks the rest. Run this script on a
machine with a GPU before a version is called stable. It uses the small synthetic datasets of
tests/test_plugin_conformance.py and the same Trainer as a design run (device, precision, memory
format, losses), prints one line per family, and exits with 1 when any candidate raises or gives a
loss that is not finite.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def check_case(case: str, per_family: int, n_zoo: int, seed: int = 0) -> list[dict]:
    """One row per candidate of a conformance case: {case, family, seconds, error}."""
    import test_plugin_conformance as conf

    from dlnet import plugins, search

    plugin = plugins.get_plugin(case.split(":")[0])
    rows = []
    with tempfile.TemporaryDirectory(prefix="dlnet-gpu-") as tmp:
        path, extra = conf.DATASETS[case](Path(tmp), False)
        data = plugin.prepare(conf._args(case, path, extra))
        prof = plugin.profile(data)
        cands = plugin.generate(prof, per_family, seed)
        cands += plugin.generate_zoo(data, prof, n_zoo, seed)
        for cfg in cands:
            t0, error = time.time(), ""
            try:
                trainer = search._new_trainer(cfg, data, seed, plugin.build_model)
                trainer.fit(1)
                trainer.evaluate("va")
                if not math.isfinite(trainer.last_train_loss):
                    error = "the loss is not finite"
            except Exception as e:  # noqa: BLE001 - the point is to list what fails, whatever it is
                error = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
            rows.append({"case": case, "family": cfg.get("family", "zoo"),
                         "seconds": time.time() - t0, "error": error})  # fmt: skip
    return rows


def report(rows: list[dict]) -> int:
    """Print a line per (case, family) and return the number of candidates that failed."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["case"], r["family"]].append(r)
    for (case, family), rs in groups.items():
        bad = [r["error"] for r in rs if r["error"]]
        took = sum(r["seconds"] for r in rs) / len(rs)
        print(f"{'FAIL' if bad else 'ok  '} {case:32s} {family:18s} {len(rs) - len(bad)}/{len(rs)} "
              f"{took:6.2f} s{'  ' + bad[0] if bad else ''}")  # fmt: skip
    return sum(bool(r["error"]) for r in rows)


def main(argv: list[str] | None = None) -> int:
    import test_plugin_conformance as conf
    import torch

    from dlnet import core

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plugin", nargs="+", help="plugin names (default: all)")
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--zoo", type=int, default=0, help="networks of the module zoo per plugin")
    ap.add_argument("--device", default="cuda", help="`cpu` only checks the script itself")
    args = ap.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("no CUDA GPU here (torch.cuda.is_available() is False)", file=sys.stderr)
        return 2
    core.DEVICE = args.device
    cases = [c for c in conf.CASES if not args.plugin or c.split(":")[0] in args.plugin]
    if not cases:
        print(f"no such plugin: {' '.join(args.plugin)}", file=sys.stderr)
        return 2
    rows = []
    for case in cases:
        rows += check_case(case, args.per_family, args.zoo)
    failed = report(rows)
    print(f"{len(rows) - failed} of {len(rows)} candidates trained on {args.device}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
