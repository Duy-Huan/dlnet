"""The time of a training step of a package (`dlnet benchmark suite check`).

`bm.preflight(..., timed=True)` copies this file into a throwaway copy of the package and runs it instead of
`train.py`, with the same arguments. It runs that very `train.py` up to the preflight of its `core.py`
(DLNET_PREFLIGHT=1), then takes a few steps of the real Trainer on one batch (the median, without the
first, which pays for warming up), and one pass over the validation split, which every epoch ends with. The
line `DLNET_STEP {json}` holds `steps` per epoch, `step_s`, `eval_s` and `start_s` (the start-up: imports, data and
network). Self-contained: it runs inside a package."""

from __future__ import annotations

import json
import math
import runpy
import statistics
import sys
import time
from pathlib import Path

MAX_STEPS, MAX_SECONDS = 8, 3.0  # one step alone was up to 4 times off on a busy processor


def measure(tr) -> dict:
    """The seconds of a real step (forward, backward, optimizer) and of one validation pass."""
    import torch

    n = len(tr.data["Xtr"])
    idx = torch.arange(min(tr.batch, n))
    full = tr.data
    # one batch as the whole training set: `fit(1)` is then one step; the copies on the device stay out
    small = {k: v for k, v in full.items() if k not in ("_on_device", "_start_images")}
    tr.data = {**small, "Xtr": full["Xtr"][idx], "ytr": full["ytr"][idx]}
    took: list[float] = []
    while len(took) < 2 or (len(took) < MAX_STEPS and sum(took) < MAX_SECONDS):
        t0 = time.perf_counter()
        tr.fit(1)
        took.append(time.perf_counter() - t0)
    tr.data = full
    t0 = time.perf_counter()
    tr.evaluate("va")
    return {
        "steps": math.ceil(n / tr.batch),
        "step_s": statistics.median(took[1:]),
        "eval_s": time.perf_counter() - t0,
    }


def timed(core, started: float):
    """`core.preflight` followed by the measurement."""
    first = core.preflight

    def preflight(tr, model):
        start = time.time() - started
        try:
            first(tr, model)
        except SystemExit as e:
            if e.code:
                raise
        print("DLNET_STEP " + json.dumps({"start_s": start, **measure(tr)}), flush=True)
        raise SystemExit(0)

    return preflight


if __name__ == "__main__":  # pragma: no cover - runs inside a package (tested in a subprocess)
    began = time.time()
    here = Path(__file__).resolve().parent
    import core as package_core  # type: ignore[import-not-found]

    package_core.preflight = timed(package_core, began)
    sys.argv[0] = str(here / "train.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
