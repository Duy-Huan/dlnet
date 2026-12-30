#!/usr/bin/env python3
"""How often the paired interval of a verdict (`dlnet.paired.compare`) is wrong, and how often it finds a real
difference: the simulation behind doc/algorithms.md, "Is one model better than another?".

    python scripts/verify_paired_verdict.py                      # the table, some minutes on 4 processes
    python scripts/verify_paired_verdict.py --trials 200 --units 10 38

Every trial draws a data set and what two models did on it. `false win`: the share of trials without a true
difference in which the lower limit is above 0 (2.5 % is the aim, one side of a 95 % interval). `found`: the
share of trials with a true difference in which it is above 0. `one-score rule`: the same share under the rule
of DLNet before 2.20.0, a difference beyond the sampling error of one score.

Images: the error of an image is its difficulty (log-normal, sd 1: a factor of 2.7 between images) times what
the model makes of it, 5 bands; the difference of two models varies by 0.2 dB between images, as measured
between a network and bicubic interpolation on PaviaU x4. Labels: the two models disagree on 10 % of the samples (accuracy) or
of every class (balanced accuracy, 6 classes, the rarest 3 % of the samples). Clusters: 8 images
or 20 pixels that share the difficulty and most of what separates the two models.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")  # every process has one core
import numpy as np

from dlnet import paired, search

DIFFER = 0.10  # share of the samples on which exactly one of the two models is right
RARE = (0.194,) * 5 + (0.03,)
GAINS = {"psnr": (0.05, 0.2), "accuracy": (0.01, 0.04), "balanced_accuracy": (0.01, 0.04)}
SIZE = {"psnr": 8, "accuracy": 20, "balanced_accuracy": 20}  # samples in a cluster


def _record(kind: str, unit, **rows) -> dict:
    return {"kind": kind, "truth": "sim", "units": unit, "unit": "cluster" if unit is not None else "sample", **rows}  # fmt: skip


def _mixed(rng, group, share: float):
    """Standard normal numbers; samples of one group share the part `share` of the variance."""
    n = int(group.max()) + 1
    return share**0.5 * rng.normal(size=n)[group] + (1 - share) ** 0.5 * rng.normal(size=len(group))


def draw(rng, kind: str, units: int, gain: float, clustered: bool) -> tuple[dict, dict]:
    """What two models did on one data set of `units` independent units; the first is better by `gain`
    (dB, or a share of the samples of every class)."""
    group = np.repeat(np.arange(units), SIZE[kind] if clustered else 1)
    n, ids = len(group), group if clustered else None
    if kind == "psnr":
        level = np.exp(rng.normal(size=units))[group]
        se = [
            level * np.exp(0.03 * _mixed(rng, group, 0.8 if clustered else 0.0)) for _ in range(2)
        ]
        bands = [s[:, None] * rng.gamma(500, 1 / 500, (n, 5)) * 1e-3 for s in se]
        return _record(kind, ids, se=bands[0] * 10 ** (-gain / 10)), _record(kind, ids, se=bands[1])
    from scipy.stats import norm

    differ = rng.random(n) < DIFFER
    first = _mixed(rng, group, 0.5 if clustered else 0.0) < norm.ppf(0.5 + gain / (2 * DIFFER))
    both = rng.random(n) < 0.9
    label = rng.choice(len(RARE), n, p=RARE)
    a, b = np.where(differ, first, both), np.where(differ, ~first, both)
    return tuple(_record(kind, ids, **{"class": label, "hit": h.astype(np.int8)}) for h in (a, b))  # type: ignore[return-value]


def old_rule(a: dict, b: dict) -> bool:
    """The rule before 2.20.0: the margin beyond the sampling error of the better model's score."""
    n, labels = len(paired.samples(a)), a.get("class")
    s = paired.score(a)
    return s - paired.score(b) > search.sampling_noise(s, a["kind"], n, labels)


def rates(kind: str, units: int, gain: float, clustered: bool, trials: int, seed: int = 0) -> dict:
    """Share of the trials in which the better model wins, with the paired rule (every number of units
    counts here, also those below `MIN_UNITS`) and with the old one."""
    rng = np.random.default_rng(
        [seed, units, clustered, int(gain * 1000), sorted(GAINS).index(kind)]
    )
    won = old = 0
    for _ in range(trials):
        a, b = draw(rng, kind, units, gain, clustered)
        res = paired.compare([(a, b)])
        won += res["low"] is not None and res["low"] > 0
        old += old_rule(a, b)
    return {"paired": won / trials, "old": old / trials}


def _job(job):
    return job, rates(*job)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--units", type=int, nargs="+", default=[5, 10, 38, 200, 5000])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    jobs = [
        (kind, n, gain, clustered, max(1, args.trials // (4 if n > 1000 else 1)))
        for kind, gains in GAINS.items()
        for clustered in (False, True)
        for n in args.units
        for gain in (0.0, *gains)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        got = dict(pool.map(_job, sorted(jobs, key=lambda j: -j[1])))
    print("metric | units | clustered | false win | " + "found (small, large difference) | one-score rule: false win, found")  # fmt: skip
    for kind, gains in GAINS.items():
        for clustered in (False, True):
            for n in args.units:
                row = [next(v for j, v in got.items() if j[:4] == (kind, n, g, clustered)) for g in (0.0, *gains)]  # fmt: skip
                p, o = ([f"{100 * r[k]:.1f}" for r in row] for k in ("paired", "old"))
                print(f"{kind} | {n} | {'yes' if clustered else 'no'} | {p[0]} | {p[1]}, {p[2]} | {o[0]}, {o[1]}, {o[2]}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
