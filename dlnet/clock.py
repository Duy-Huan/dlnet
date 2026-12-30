"""The budget clock of `dlnet design`: wall-clock seconds, or training epochs.

`--budget 10m` measures seconds (the result depends on the machine's speed). `--budget 400ep`
measures WORK: every epoch any candidate trains costs one unit, and the steps that do not train
(profiling, references, proxies) cost nothing. A work budget makes a run reproducible: the same
command gives the same candidates, the same training and the same leaderboard on a fast and on a
slow machine (when its memory is large enough for the networks, and up to floating-point
non-determinism of the BLAS library). Stage fractions of the budget (search, evolution,
hyperparameters) are the same in both modes; the stages before the search (candidates, their costs,
proxies) are cut short on a seconds budget only (`stage_deadline`).

`stage(name)` marks where the run is; `breakdown()` returns the seconds and epochs every stage
used, so a run that overshoots its budget says where the time went (leaderboard "budget").

`report_to(log, budget)` makes every training of the run show that it goes on: after a minute
without a progress line the next finished epoch writes one, whatever stage trains (BUG-058).
"""

from __future__ import annotations

import time

_mode = "time"
_spent = 0.0  # epochs trained since start(); counted in both modes
_stages: list[list] = []  # [name, wall start, epochs at start, wall end, epochs at end]

EVERY = 60.0  # seconds without a progress line after which a training says that it goes on
_log = None  # where progress lines go; None: nobody asked
_budget = 0.0  # what `now()` may grow to: seconds, or epochs in work mode
_began = _said = 0.0  # monotonic times of start() and of the last progress line


def start(mode: str) -> float:
    """Select the mode ("time" or "work"), reset the counters and return now()."""
    global _mode, _spent, _log, _began
    if mode not in ("time", "work"):
        raise ValueError(f"unknown clock mode {mode!r}")
    _mode, _spent = mode, 0.0
    _stages.clear()
    _log, _began = None, time.monotonic()
    return now()


def report_to(log, budget: float) -> None:
    """Send one progress line a minute to `log` while a training goes on and nothing else is said;
    `budget` is the whole budget in the unit of the mode. `start()` ends it."""
    global _log, _budget
    _log, _budget = log, budget
    said()


def said() -> None:
    """A progress line was just written: the next one is due a minute from now."""
    global _said
    _said = time.monotonic()


def due() -> bool:
    """True when nothing was said for a minute."""
    return time.monotonic() - _said >= EVERY


def _progress() -> str:
    stage_name, minutes = _stages[-1][0] if _stages else "start", (time.monotonic() - _began) / 60
    if _mode == "work":
        return f"[progress] {stage_name}: {_spent:.0f} of {_budget:.0f} epochs, {minutes:.0f} min"
    return (
        f"[progress] {stage_name}: {_spent:.0f} epochs trained so far, "
        f"{minutes:.0f} of {_budget / 60:.0f} min"
    )


def mode() -> str:
    return _mode


def now() -> float:
    return time.time() if _mode == "time" else _spent


def epochs() -> float:
    return _spent


def spend(n: float) -> None:
    """Called by the trainer after every epoch."""
    global _spent
    _spent += n
    if _log is not None and due():
        said()
        _log(_progress())


def stage(name: str) -> None:
    """Close the current stage and open `name`; a repeated name accumulates."""
    t = time.time()
    if _stages and _stages[-1][3] is None:
        _stages[-1][3:] = [t, _spent]
    _stages.append([name, t, _spent, None, None])


def breakdown() -> list[dict]:
    """Seconds and epochs per stage, in first-seen order (the open stage is measured up to now)."""
    out: dict[str, dict] = {}
    for name, t0, e0, t1, e1 in _stages:
        t1, e1 = (time.time(), _spent) if t1 is None else (t1, e1)
        d = out.setdefault(name, {"stage": name, "seconds": 0.0, "epochs": 0.0})
        d["seconds"] += t1 - t0
        d["epochs"] += e1 - e0
    return [{**d, "seconds": round(d["seconds"], 2)} for d in out.values()]


def stage_deadline(share: float, budget: float) -> float:
    """The `now()` at which a stage that may use `share` of the budget has to stop. An epoch budget
    has none: what such a stage does must not depend on the speed of the machine."""
    return now() + share * budget if _mode == "time" else float("inf")


def fits(cost: float, deadline: float) -> bool:
    """True when work estimated at `cost` (seconds, or epochs in work mode) ends by `deadline`."""
    return now() + cost <= deadline
