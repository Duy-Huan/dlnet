"""Is one model better than another on the samples at hand? The paired comparison of DLNet.

Two models scored on the same samples share the easy and the hard ones, so the error of their
DIFFERENCE is what decides, not the error of either score (`search.sampling_noise`): on PaviaU x4 one
PSNR is uncertain by 1 dB, the difference between a network and bicubic by 0.03 dB (BUG-329).

Method: the paired bootstrap (Efron and Tibshirani, An Introduction to the Bootstrap, 1993, ch. 8) of the
difference of the PRIMARY metric. The independent units are drawn with replacement, both models are
scored on every draw, and the interval holds the middle 95 % of the differences. Units are the samples,
or whole groups of samples that depend on each other (the recording, the time block, the spatial
block, the cube: `core.sample_units`), i.e. the cluster bootstrap (Davison and Hinkley 1997, sec. 3.8).

Few units: a percentile interval is too short by the factor sqrt((n - 1) / n) and by the normal
instead of the t quantile. The quantiles are therefore those of Hesterberg's expanded percentile
interval (The American Statistician 69(4), 2015, sec. 4.1): level Phi(sqrt(n / (n - 1)) t_{0.025, n - 1})
instead of 0.025. In simulation (tests/test_paired.py, doc/algorithms.md) the lower limit is above 0
without a difference in at most about 5 % of the cases from 10 units on. Below `MIN_UNITS` = 10 the units
say too little about their own spread (a single odd one decides): the interval is reported as not
reliable and nothing is declared.

Several runs: run i of one model is paired with run i of the other (same split, same seed). Every draw
is applied to all runs, and the difference is the mean over the runs, exactly the difference of the
mean scores the tables show. A sample that is in several splits (they share the test set) is one
unit, drawn once for all of them: three splits do not make three times as many samples.

What the interval does not say: how much another training (another seed) would change the result.
That is the spread over the runs, a separate condition of every verdict.

The seed is fixed, so the same numbers give the same words.
"""

from __future__ import annotations

import math
import zipfile
import zlib

import numpy as np

LEVEL = 0.95
MIN_UNITS = 10
RESAMPLES = 2000
SEED = 0
CHUNK = 2**19  # drawn weights held at a time: they stay in the cache of the processor
TIE = 1e-12  # relative to the scores: a smaller difference is rounding (dlnet/stats.py)
ROWS = ("se", "label", "value", "both", "any", "size", "hit", "union", "class")


def load(path, depth: int = 1) -> dict:
    """`{"va": statistics, "te": ...}` as `core.save_samples` wrote them (`depth` 2: `{"0": {"va": ...}}`,
    the references of a run); {} when there is no such file or it cannot be read (a training of an
    older version, a file that broke off)."""
    out: dict = {}
    try:
        with np.load(path) as z:
            for name in z.files:
                *where, key = name.split(".")
                part = out
                for w in where:
                    part = part.setdefault(w, {})
                a = z[name]
                part[key] = a if a.ndim else a.item()
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
        return {}
    for part in out.values() if depth > 1 else [out]:
        for st in part.values():
            st.setdefault("units", None)
    return out


# ------------------------------------------------------------------ the metric of a resample


def _table(st: dict, take=slice(None)) -> dict:
    """The columns that are summed over the samples `take` of one model."""
    kind = st["kind"]
    if kind in ("neg_rmse", "neg_mse", "psnr"):
        se = np.asarray(st["se"], dtype=np.float64)
        return {"se": se.reshape(len(se), -1)[take]}
    if kind == "mean":
        return {"value": np.asarray(st["value"], dtype=np.float64)[take, None]}
    if kind == "f1_macro":
        return {k: np.asarray(st[k], dtype=np.float64)[take] for k in ("both", "any")}
    if "class" in st:
        c, hit = np.asarray(st["class"]), np.asarray(st["hit"], dtype=np.float64)[take]
        if kind == "accuracy":
            return {"hit": hit[:, None], "size": np.ones((len(hit), 1))}
        one = np.unique(c)[None, :] == c[take][:, None]
        return {"hit": one * hit[:, None], "size": one.astype(np.float64)}
    keys = ("size", "hit", "union") if kind == "miou" else ("size", "hit")
    t = {k: np.asarray(st[k], dtype=np.float64)[take] for k in keys}
    return {k: v.sum(1, keepdims=True) for k, v in t.items()} if kind == "accuracy" else t


def _ratio(a, b):
    """Mean over the columns of a / b, over the columns with b > 0 only."""
    has = b > 0
    q = np.divide(a, b, out=np.zeros_like(a), where=has)
    return q.sum(1) / np.maximum(has.sum(1), 1)


def _metric(kind: str, s: dict, weight: np.ndarray) -> np.ndarray:
    """The metric of every draw from the sums of the draw (one row per draw)."""
    if kind == "f1_macro":  # a label that occurs nowhere counts 0, as in core.compute_metrics
        return (s["both"] / np.maximum(s["any"], 1)).mean(1)
    if kind in ("accuracy", "balanced_accuracy"):
        return _ratio(s["hit"], s["size"])
    if kind == "miou":
        q = np.where(s["size"] > 0, s["hit"] / np.maximum(s["union"], 1), 0.0)
        return q.sum(1) / np.maximum((s["size"] > 0).sum(1), 1)
    if kind == "mean":
        return s["value"][:, 0] / np.maximum(weight, 1)
    mean = s["se"] / np.maximum(weight, 1)[:, None]
    if kind == "psnr":
        return (10 * np.log10(1.0 / np.maximum(mean, 1e-12))).mean(1)
    return -np.sqrt(mean[:, 0]) if kind == "neg_rmse" else -mean[:, 0]


def _ranked(st: dict, code: np.ndarray):
    """AUROC or average precision as a function of the draws: the metric is computed again from the
    stored scores with the number of times each unit was drawn. Equal scores count together."""
    order = np.argsort(-np.asarray(st["value"]), kind="stable")
    v, pos = np.asarray(st["value"])[order], np.asarray(st["label"])[order] > 0
    first, at = np.flatnonzero(np.r_[True, v[1:] != v[:-1]]), code[order]
    up, down = pos.astype(np.float64), (~pos).astype(np.float64)

    def metric(w):
        w = w[:, at]
        hits, miss = (np.add.reduceat(w * x, first, axis=1) for x in (up, down))
        n1, n0 = hits.sum(1), miss.sum(1)
        if st["kind"] == "auroc":  # pairs (anomaly, normal): the anomaly scores higher, ties half
            below = n0[:, None] - np.cumsum(miss, 1) + miss / 2
            return np.where(
                (n1 > 0) & (n0 > 0), (hits * below).sum(1) / np.maximum(n1 * n0, 1), np.nan
            )
        precision = np.cumsum(hits, 1) / np.maximum(np.cumsum(hits + miss, 1), 1)
        return np.where(n1 > 0, (precision * hits).sum(1) / np.maximum(n1, 1), np.nan)

    return metric


def score(st: dict) -> float:
    """The metric on the whole split (the `score` of `core.compute_metrics`)."""
    n = len(samples(st))
    return float(_scorer(st, np.zeros(n, dtype=np.int64), slice(None), 1)(np.ones((1, 1)))[0])


def samples(st: dict) -> np.ndarray:
    """One array with a row per sample."""
    return next(st[k] for k in ROWS if k in st)


def _sum_units(x: np.ndarray, code: np.ndarray, n_units: int) -> np.ndarray:
    """The sums of the columns of `x` over the samples of each unit."""
    order = np.argsort(code, kind="stable")
    first = np.flatnonzero(np.diff(code[order], prepend=-1))
    out = np.zeros((n_units, x.shape[1]))
    out[code[order][first]] = np.add.reduceat(x[order], first, axis=0)
    return out


def _scorer(st: dict, code: np.ndarray, take, n_units: int):
    """The metric of one model as a function of the draws (`w`: draws x units). `code`: the unit of every
    sample in `take`. The sums over the samples of a unit are made once."""
    if st["kind"] in ("auroc", "average_precision"):
        return _ranked(st, code)
    unit = {k: _sum_units(x, code, n_units) for k, x in _table(st, take).items()}
    size = np.bincount(code, minlength=n_units).astype(np.float64)
    return lambda w: _metric(st["kind"], {k: w @ x for k, x in unit.items()}, w @ size)


# ------------------------------------------------------------------ units and draws


def _same_samples(a: dict, b: dict) -> bool:
    return a["kind"] == b["kind"] and len(samples(a)) == len(samples(b)) and str(a["truth"]) == str(b["truth"])  # fmt: skip


def _unit_codes(pairs: list) -> tuple[list[np.ndarray], int]:
    """The unit of every sample of every run as 0 .. U - 1, over all runs: the same id is the same unit.
    Samples without an id are the same units in runs with the same targets (one split, or splits that
    share the test set)."""
    known = [a["units"] if a["units"] is not None else b["units"] for a, b in pairs]
    ids: list[np.ndarray] = []
    if any(u is None for u in known):
        first: dict[str, int] = {}
        used = 0
        for a, _ in pairs:
            n, key = len(samples(a)), str(a["truth"])
            if key not in first:
                first[key], used = used, used + n
            ids.append(first[key] + np.arange(n))
    else:
        ids = [np.asarray(u) for u in known]
    _, flat = np.unique(np.concatenate(ids), return_inverse=True)
    cuts = np.cumsum([len(u) for u in ids])[:-1]
    return np.split(flat.reshape(-1), cuts), int(np.max(flat)) + 1


def _patterns(pairs: list, codes: list, n_units: int):
    """Labels with one class per sample: samples on which every model of every run did the same are
    interchangeable, so the draw is a multinomial over the few patterns instead of 40000 pixels (the
    same distribution, exactly). `(weights of the patterns, codes, takes)` or None."""
    single = all("class" in a for a, _ in pairs) and all(len(np.unique(c)) == len(c) for c in codes)
    if not single:
        return None
    key = np.zeros(n_units, dtype=np.int64)
    for (a, b), c in zip(pairs, codes, strict=True):
        mark = np.zeros(n_units, dtype=np.int64)
        did = 2 * np.asarray(a["hit"], dtype=np.int64) + np.asarray(b["hit"], dtype=np.int64)
        mark[c] = 1 + 4 * np.asarray(a["class"], dtype=np.int64) + did
        both = key * (int(np.max(mark)) + 1) + mark
        key = np.unique(both, return_inverse=True)[1].reshape(-1)
    size = np.bincount(key)
    new, takes = [], []
    for c in codes:
        got, at = np.unique(key[c], return_index=True)
        new.append(got)
        takes.append(at)
    return size, new, takes


def _draws(rng, n_units: int, size: np.ndarray, resamples: int, width: int):
    """The number of times each unit (or pattern of `size` units) is drawn, a block of draws at a time
    (`width`: the most numbers one draw needs)."""
    k = len(size)
    step = max(1, CHUNK // max(k, width))
    for i in range(0, resamples, step):
        m = min(step, resamples - i)
        if k < n_units:
            yield rng.multinomial(n_units, size / n_units, size=m).astype(np.float64)
        else:
            at = rng.integers(0, k, size=(m, k), dtype=np.int64)
            at += np.arange(m)[:, None] * k
            yield np.bincount(at.ravel(), minlength=m * k).reshape(m, k).astype(np.float64)


def quantiles(units: int, level: float = LEVEL) -> tuple[float, float]:
    """The two quantiles of the bootstrap differences that limit the interval (Hesterberg 2015)."""
    from scipy import stats

    t = stats.t.ppf((1 - level) / 2, max(units - 1, 1))
    low = float(stats.norm.cdf(math.sqrt(units / max(units - 1, 1)) * t))
    return low, 1 - low


# ------------------------------------------------------------------ the comparison


def per_sample(st: dict) -> np.ndarray | None:
    """One number per sample, higher is better: the PSNR of an image, minus the squared error, the
    share of right labels; None for a metric that says nothing about one sample (AUROC)."""
    kind = st["kind"]
    if kind == "psnr":
        return np.mean(
            -10 * np.log10(np.maximum(np.asarray(st["se"], dtype=np.float64), 1e-12)), axis=1
        )
    if kind == "mean":
        return np.asarray(st["value"], dtype=np.float64)
    if "se" in st:
        return -np.asarray(st["se"], dtype=np.float64)
    if kind == "f1_macro":  # wrong labels of the sample
        return (np.asarray(st["both"], dtype=np.float64) - st["any"]).sum(1)
    if "class" in st:
        return np.asarray(st["hit"], dtype=np.float64)
    if "hit" in st:
        return st["hit"].sum(1) / np.maximum(st["size"].sum(1), 1)
    return None


def _counts(pairs: list) -> dict:
    """On how many samples a was better, worse or equal in one run (the mean over the runs, rounded). The
    runs are counted one by one: three networks averaged against one reference would be "worse" on
    every sample that a single one of them got wrong."""
    got = []
    for a, b in pairs:
        x, y = per_sample(a), per_sample(b)
        if x is None or y is None:
            none = dict.fromkeys(("better_on", "worse_on", "equal_on"))
            return {"samples": len(samples(a)), **none}
        d = np.where(np.abs(x - y) <= TIE * np.maximum(np.abs(x), np.abs(y)), 0.0, x - y)
        got.append((len(d), int((d > 0).sum()), int((d < 0).sum())))
    n, more, less = (round(float(v)) for v in np.mean(got, axis=0))
    return {"samples": n, "better_on": more, "worse_on": less, "equal_on": max(n - more - less, 0)}


def compare(
    pairs: list, resamples: int = RESAMPLES, seed: int = SEED, level: float = LEVEL
) -> dict | None:
    """The difference a - b of the primary metric with its interval.

    `pairs`: one `(statistics of a, statistics of b)` per run (`core.sample_stats` with the units).
    None when a run has no statistics or the two were not scored on the same samples. Keys: `diff`
    (mean over the runs), `low`, `high`, `level`, `units`, `unit` (the word), `samples`,
    `better_on`, `worse_on`, `equal_on` (samples; None for AUROC and average precision), `resamples`, `reliable` (at least `MIN_UNITS` units and finite scores)."""
    if not pairs or any(a is None or b is None or not _same_samples(a, b) for a, b in pairs):
        return None
    codes, n_units = _unit_codes(pairs)
    word = pairs[0][0]["unit"]
    size, takes = np.ones(n_units, dtype=np.int64), [np.arange(len(c)) for c in codes]
    drawn = codes
    if (found := _patterns(pairs, codes, n_units)) is not None:
        size, drawn, takes = found
    # what one draw needs: its weights, or the weight of every sample when the metric is ranked again
    width = max(map(len, takes)) if pairs[0][0]["kind"] in ("auroc", "average_precision") else 1

    made: dict = {}  # one reference stands against every seed: it is scored once per draw
    keys = []
    for (a, b), c, take in zip(pairs, drawn, takes, strict=True):
        keys.append([(id(st), c.tobytes()) for st in (a, b)])
        for st, key in zip((a, b), keys[-1], strict=True):
            if key not in made:
                made[key] = _scorer(st, c, take, len(size))

    def diffs(w):
        got = {key: scorer(w) for key, scorer in made.items()}
        return np.mean([got[a] - got[b] for a, b in keys], axis=0)

    diff = float(np.mean([score(a) - score(b) for a, b in pairs]))
    rng = np.random.default_rng(seed)
    draws = np.concatenate([diffs(w) for w in _draws(rng, n_units, size, resamples, width)])
    draws = draws[np.isfinite(draws)]  # a draw without an anomaly has no AUROC
    out = {"diff": diff, "low": None, "high": None, "level": level, "units": n_units, "unit": word,
           **_counts(pairs), "resamples": resamples, "reliable": False}  # fmt: skip
    if n_units < 2 or len(draws) < resamples / 2 or not math.isfinite(diff):
        return out
    low, high = (float(q) for q in np.quantile(draws, quantiles(n_units, level)))
    tie = TIE * max(abs(score(st)) for a, b in pairs for st in (a, b))
    out.update(low=0.0 if abs(low) <= tie else low, high=0.0 if abs(high) <= tie else high,
               diff=0.0 if abs(diff) <= tie else diff, reliable=n_units >= MIN_UNITS)  # fmt: skip
    return out


def side(res: dict | None) -> str:
    """`better`, `worse`, `unclear` (0 is inside the interval), `too few units`, or `no record`."""
    if res is None:
        return "no record"
    if not res["reliable"]:
        return "too few units"
    return "better" if res["low"] > 0 else "worse" if res["high"] < 0 else "unclear"


def noise(margin: float, spread: float, res: dict) -> float:
    """What `margin` must exceed: the larger of the spread over the runs and the distance from the
    difference to the limit of its interval on the side of 0. So `margin > noise` holds exactly when the
    margin is beyond the runs AND the interval is above 0 (and `-margin > noise` for a loss)."""
    reach = margin - res["low"] if margin >= 0 else res["high"] - margin
    return max(spread, reach, 0.0)


def plural(word: str, n: int = 2) -> str:
    """The word of a unit for `n` of them: `region tiles`, `time blocks of 8 windows`."""
    if n == 1:
        return word
    head, sep, rest = word.partition(" of ")
    return f"{head}s{sep}{rest}" if not head.endswith("windows") else head


def words(res: dict | None, digits: int = 4) -> str:
    """The comparison as a reader reads it: `+0.46 (95 % interval +0.40 to +0.52; better on 38 of
    38 samples)`."""
    if res is None:
        return "no per-sample record, so no paired comparison"
    text = f"{res['diff']:+.{digits}f}"
    if res["low"] is not None:
        text += f" ({100 * res['level']:.0f} % interval {res['low']:+.{digits}f} to {res['high']:+.{digits}f}"
        text += ")" if res["better_on"] is None else "; " + on_samples(res) + ")"
    if not res["reliable"]:
        text += f"; not reliable: only {res['units']} independent {plural(res['unit'], res['units'])}, at least {MIN_UNITS} are needed"  # fmt: skip
    return text


def verdict_lines(v: dict, digits: int = 4) -> list[str]:
    """The comparisons of a verdict (`export.verdict`) in words, one line each: validation against the best
    reference, test against every reference. [] for a verdict without them (older runs)."""
    pairs = v.get("paired")
    if not pairs:
        return []
    out = [f"validation, top1 minus {pairs['val']['reference']}: {words(pairs['val'], digits)}"]
    return out + [f"test, top1 minus {p['reference']}: {words(p, digits)}" for p in pairs["test"]]


def on_samples(res: dict) -> str:
    n = res["samples"]
    text = f"better on {res['better_on']} of {n} samples, worse on {res['worse_on']}"
    clustered = res["units"] < n
    return text + (f", in {res['units']} independent {plural(res['unit'])}" if clustered else "")


def tidy(res: dict | None) -> dict | None:
    """The result for a JSON file: rounded like every score."""
    from . import jsonsafe

    if res is None:
        return None
    return {k: jsonsafe.tidy(v) if k in ("diff", "low", "high") and v is not None else v
            for k, v in res.items()}  # fmt: skip


# ------------------------------------------------------------------ results of the search


def between(a: dict, b: dict, part: str) -> dict | None:
    """Two results of the search (`search.summarize`) on `part` ("va", "te"), over the runs both have."""
    ra, rb = (_by_run(r) for r in (a, b))
    both = sorted(set(ra) & set(rb))
    return compare([((ra[i][1] or {}).get(part), (rb[i][1] or {}).get(part)) for i in both])


def _by_run(r: dict) -> dict:
    runs = r.get("runs") or {}
    return {i: (s, x) for i, s, x in zip(runs.get("run", ()), runs.get("split", ()),
                                         r.get("samples") or (), strict=False)}  # fmt: skip


def against(top: dict, ref: dict, part: str) -> dict | None:
    """A result of the search against a classical reference: every run meets the reference as it was
    fitted on the split of the run."""
    per_split = (
        [s.get("samples") for s in ref["splits"]] if ref.get("splits") else [ref.get("samples")]
    )
    pairs = []
    for split, x in _by_run(top).values():
        other = per_split[split] if split < len(per_split) else None
        pairs.append(((x or {}).get(part), (other or {}).get(part)))
    return compare(pairs)
