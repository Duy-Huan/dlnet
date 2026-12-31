"""Search and rank: successive halving, then multi-seed evaluation of the survivors."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import clock, jsonsafe, paired, sr_start, view_keep
from .cli_util import EXIT_NO_CANDIDATE, CliError
from .core import make_trainer, sample_units, samples_of, save_samples
from .objectives import BOUNDED


def _new_trainer(cfg, data, seed, build_fn):
    torch.manual_seed(seed)  # the seed must control the weight init too, not only the batch order
    m = build_fn(cfg, data["in_dim"], data["out_dim"])
    return make_trainer(cfg, m, data, seed, fresh=True)


class Heartbeat:
    """At most one progress line a minute for a loop that says nothing until it ends: the first
    rung of a two-hour search trains for a quarter of an hour (BUG-049). The minute is shared with
    the line that the training itself writes (`clock.report_to`)."""

    def __init__(self, log, what: str, total: int) -> None:
        self.log, self.what, self.total = log, what, total
        self.done, self.best = 0, -math.inf
        clock.said()

    def tick(self, val: float) -> None:
        """One more candidate has the validation score `val`."""
        self.done, self.best = self.done + 1, max(self.best, val)
        if clock.due():
            clock.said()
            self.log(
                f"{self.what}: {self.done}/{self.total} trained; best val={jsonsafe.score_text(self.best)}"
            )


class Pace:
    """Predicts what training a candidate for some epochs will cost on the budget clock.

    Work mode: the number of epochs (exact). Time mode: seconds per epoch measured on this
    trainer, or, for an untrained candidate, one timed training step times the steps of an
    epoch (Trainer.probe_epoch_seconds; FLOPs alone missed Python-loop families by 10-100x,
    agent.md 9.10). A run is only started when it is predicted to end before its deadline
    (agent.md 9.2: budgets were overrun by runs started a moment before the deadline).
    """

    def __init__(self):
        self.per_epoch, self.per_flop = [], []

    def record(self, tr, cfg):
        if tr.epochs_done:
            sec = tr.seconds / tr.epochs_done
            self.per_epoch.append(sec)
            if cfg.get("flops"):
                self.per_flop.append(sec / cfg["flops"])

    def cost(self, cfg, epochs, tr=None) -> float:
        """Predicted cost of `epochs` more epochs and the evaluation after them (a diffusion model
        is scored by sampling: steps x forward over the split, `Trainer.eval_cost`)."""
        if epochs <= 0:
            return 0.0
        return self._train_cost(cfg, epochs, tr) + (tr.eval_cost() if tr is not None else 0.0)

    def _train_cost(self, cfg, epochs, tr) -> float:
        if clock.mode() == "work":
            return float(epochs)
        if tr is not None and tr.epochs_done:
            return epochs * tr.seconds / tr.epochs_done
        if tr is not None and hasattr(tr, "probe_epoch_seconds"):
            if not hasattr(tr, "probed"):
                try:
                    tr.probed = tr.probe_epoch_seconds()
                except Exception:  # noqa: BLE001  a broken candidate fails (and is recorded) in _train_step
                    tr.probed = 0.0
            return epochs * tr.probed
        if cfg.get("flops") and self.per_flop:
            return epochs * float(np.median(self.per_flop)) * cfg["flops"]
        return epochs * float(np.median(self.per_epoch)) if self.per_epoch else 0.0


def _open(a, data, build_fn, failures, log=print) -> bool:
    """Build the candidate's model and trainer on first use; False if it cannot be built.

    Candidates are built one at a time, when their turn comes: building all of them before the
    search (as until v1.0.1) kept every model in memory and let ONE model that cannot be allocated
    end the whole run (segmentation at 256x256: an attention block asked for 60 GB; agent.md 9.10).
    """
    if a.get("tr") is not None:
        return True
    if a.get("dead"):
        return False
    try:
        a["tr"] = _new_trainer(a["cfg"], data, 0, build_fn)
    except Exception as e:  # noqa: BLE001  one candidate that cannot be built must not end the run
        a["dead"] = True
        failures.append(
            {"candidate": _label(a["cfg"]), "error": f"{type(e).__name__}: {str(e)[:200]}"}
        )
        log(f"[search] {_label(a['cfg'])} could not be built: {failures[-1]['error']}")
        return False
    return True


def _label(cfg) -> str:
    return f"{sr_start.name(cfg)} ({cfg.get('origin', 'family')})"


def _train_step(a, epochs, failures, log=print) -> bool:
    """Train candidate `a` for `epochs` more epochs and score it on validation.

    A candidate that raises (shape bug, out of memory, ...) or ends with a non-finite validation
    score (diverged) is dropped and recorded in `failures` instead of ending the whole run; a NaN
    score would also corrupt every later sort (agent.md 9.4, audit R9)."""
    try:
        a["tr"].fit(epochs)
        v = a["tr"].evaluate("va")["score"]
        a["tr"].last_pred = None  # only the score is used: a prediction is as large as the data
    except Exception as e:  # noqa: BLE001  one broken candidate must not end the run
        failures.append(
            {"candidate": _label(a["cfg"]), "error": f"{type(e).__name__}: {str(e)[:200]}"}
        )
        log(f"[search] {_label(a['cfg'])} failed: {failures[-1]['error']}")
        return False
    if not math.isfinite(v):
        failures.append(
            {"candidate": _label(a["cfg"]), "error": f"non-finite validation score ({v})"}
        )
        log(f"[search] {_label(a['cfg'])} diverged (validation score {v}); dropped")
        return False
    a["val0"] = v
    return True


def _class_noise(p: float, primary: str, y) -> float | None:
    """`sampling_noise` of the metrics whose error is set by the size of the classes, from the labels
    `y`; None when the labels do not have the classes (or the shape) the formula needs."""
    y = np.asarray(y)
    if primary == "balanced_accuracy" and y.ndim == 1:
        c = np.unique(y, return_counts=True)[1]
        return float((p * (1 - p) * np.sum(1 / c)) ** 0.5 / len(c))
    if primary in ("auroc", "average_precision"):
        pos = int((y > 0).sum())
        neg = y.size - pos
        if not pos or not neg:
            return None
        if primary == "average_precision":
            return float((p * (1 - p) / pos) ** 0.5)
        q1, q2 = p / (2 - p), 2 * p * p / (1 + p)
        var = p * (1 - p) + (pos - 1) * (q1 - p * p) + (neg - 1) * (q2 - p * p)
        return float((var / (pos * neg)) ** 0.5)
    if primary == "f1_macro" and y.ndim == 2:
        c = (y > 0).sum(0)
        c = c[c > 0]  # a label that never occurs always adds 0 to the mean
        if len(c):
            f = min(p * y.shape[1] / len(c), 0.99)
            return float((f * (1 - f) * (2 - f) * np.sum(1 / (2 * c))) ** 0.5 / y.shape[1])
    return None


def sampling_noise(score: float, primary: str, n: int, y=None) -> float:
    """Standard error of ONE validation score caused by the finite validation set: how far the score of
    this model on another set of n samples would be from this one.

    It is NOT the error of the difference between two models scored on the same samples: those share
    the easy and the hard samples, and their difference is usually known much better (PSNR on PaviaU
    x4: 1.0 dB against 0.03 dB, BUG-329). Two models are compared with `paired.compare`; this number
    is the +/- of a single score, and the stand-in when no per-sample record exists.

    `y`: the labels the score was measured on. The error of a metric that weighs the classes equally
    is set by the rare class, not by the n samples (BUG-128), so with `y`:

    * balanced accuracy: the mean of K independent binomial recalls, sqrt(sum_c p (1 - p) / n_c) / K
      (stratified sampling). Only the mean recall is known here, so it stands for the recall of
      every class; with equal classes this is the formula of the accuracy.
    * AUROC: Hanley and McNeil (Radiology 143(1), 1982), with Q1 = A / (2 - A), Q2 = 2 A^2 / (1 + A).
    * average precision: the binomial interval of Boyd, Eng and Page (ECML PKDD 2013),
      sqrt(p (1 - p) / n_pos): n_pos bounds the number of distinct recall values.
    * macro F1 of a multilabel target: the variance of one F1 in Takahashi et al. (Applied
      Intelligence 52, 2022, Sec. 3.2, the diagonal terms) with as many false positives as false
      negatives, F (1 - F) (2 - F) / (2 n_pos); the labels count as independent. Only the mean F1 is
      known, so it stands for every label that occurs.

    Without `y`, and for the other metrics in [0, 1]: binomial sqrt(p (1 - p) / n); RMSE:
    RMSE / sqrt(2 n) and MSE: MSE sqrt(2 / n) (normal errors, delta method). With a single run
    per model this is the only noise estimate there is: reporting +/- 0 would claim a precision the data does not have
    (audit S4). n = number of validation samples (images for dense tasks: pixels are correlated).
    """
    n = max(int(n), 1)
    if primary in BOUNDED:
        p = min(max(score, 0.01), 0.99)
        noise = None if y is None else _class_noise(p, primary, y)
        return float((p * (1 - p) / n) ** 0.5) if noise is None else noise
    if primary == "neg_rmse":
        return float(abs(score) / (2 * n) ** 0.5)
    if primary == "neg_mse":
        return float(abs(score) * (2 / n) ** 0.5)
    if primary == "psnr":  # PSNR = -10 log10 MSE: the MSE error above through the logarithm
        return float(10 / math.log(10) * (2 / n) ** 0.5)
    return 0.0


def annotate_noise(results, data):
    """r["val_noise"] = the larger of the seed/split std and the validation sampling error."""
    n, primary = len(data["yva"]), data["primary"]
    labels = data.get("y_raw", {}).get("va")
    for r in results:
        sn = sampling_noise(r["val_mean"], primary, n, labels)
        r["val_noise"] = max(r["val_std"], sn)
        r["noise_source"] = (
            "runs" if r["n_seeds"] > 1 and r["val_std"] >= sn else "validation sampling"
        )
    return results


RUNG_SCORES = ("val", "tse", "val+tse")


def tse(tr) -> float:
    """Training speed estimate (Ru et al., NeurIPS 2021, arXiv:2006.04492): the sum of the mean
    training losses of every epoch so far, negated so that higher is better. As in the authors'
    rank_correlation_comparison.py (rubinxin/TSE@5f55142, method `TSE`, E=None: the sum over all
    epochs). Only comparable between candidates trained the same number of epochs on the same data
    (a rung of successive halving)."""
    losses = [x for x in tr.epoch_losses if math.isfinite(x)]
    return -float(sum(losses)) if len(losses) == len(tr.epoch_losses) and losses else -math.inf


def _rank_points(values) -> np.ndarray:
    """0 for the worst ... n - 1 for the best; ties share the mean of their points."""
    a = np.asarray(values, float)
    a = np.where(np.isfinite(a), a, -np.inf)
    pts = np.empty(len(a))
    pts[np.argsort(a, kind="stable")] = np.arange(len(a), dtype=float)
    for v in np.unique(a):
        m = a == v
        pts[m] = pts[m].mean()
    return pts


def _ranked(items, rank=None, score="val"):
    """Order trained candidates of ONE rung best first.

    score "val": by validation score; "tse": by the training speed estimate; "val+tse": Borda
    count of the two (ties broken by validation). `rank` (an objective other than accuracy, see
    dlnet/objectives.py) is applied to [(cfg, val), ...] and then decides alone: its trade-offs
    are written in validation units."""
    if rank is not None:
        return [items[i] for i in rank([(a["cfg"], a["val0"]) for a in items])]
    if score not in RUNG_SCORES:
        raise ValueError(f"rung score {score!r}: one of {RUNG_SCORES}")
    if score == "val" or len(items) < 2:
        return sorted(items, key=lambda a: -a["val0"])
    t = [tse(a["tr"]) for a in items]
    if score == "tse":
        key = _rank_points(t)
    else:
        key = _rank_points([a["val0"] for a in items]) + _rank_points(t)
    for a, k in zip(items, key, strict=True):
        a["rung_score"] = float(k)
    order = sorted(range(len(items)), key=lambda i: (-key[i], -items[i]["val0"]))
    return [items[i] for i in order]


def interleave(cands):
    """Round-robin by family, so a budget that ends inside rung 1 does not favour the first families."""
    by: dict[str, list] = {}
    for c in cands:
        by.setdefault(c["family"], []).append(c)
    out = []
    for i in range(max(map(len, by.values()))):
        out += [v[i] for v in by.values() if i < len(v)]
    return out


def _digest(h, a) -> None:
    """Feed an array, a tensor or a lazy store (hsi_data.PatchStore: the tensors it cuts from) to `h`."""
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    if not isinstance(a, np.ndarray):
        for name, part in sorted(vars(a).items()):
            h.update(name.encode())
            _digest(h, np.asarray(part) if np.isscalar(part) else part)
        return
    h.update(f"{a.dtype}{a.shape}".encode())
    flat = np.ascontiguousarray(a).reshape(-1)
    for i in range(0, len(flat), 2**24):  # in pieces: no second copy of a large image set
        h.update(flat[i : i + 2**24].tobytes())


class RunCache:
    """On-disk cache of from-scratch runs, so a repeated or interrupted command resumes.

    Key = DLNet version + config + fingerprint of the split (what the network reads and is scored on
    in train, validation and test, BUG-126) + seed + epochs +
    everything the Trainer reads from globals (recipe, AMP, device), so a re-run with another
    --recipe / --amp / --device trains again instead of returning old scores.
    Only stage-2 runs and the hyperparameter check use it; successive halving keeps its trainers
    in memory and is repeated on a re-run.

    What a run did on every sample (`core.sample_stats`) is in a file of its own next to the scores
    (`SAMPLES`/<key>.npz), so the scores stay a small JSON file.

    With an epoch budget a run stored by an EARLIER command still counts its epochs, once
    (`owed`): it saves the time, but the later stages must not get more budget than they had the
    first time, or the same command would give another leaderboard (BUG-129).
    """

    SAMPLES = ".dlnet_cache_samples"

    def __init__(self, path):
        self.path, self.hits = Path(path), 0
        self.folder = self.path.with_name(self.SAMPLES)
        try:
            self.d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.d = {}
        self.earlier = set(self.d)
        self.loaded = len(self.d)  # entries of an earlier run of this folder (`dlnet pack` asks)

    @staticmethod
    def key(cfg, data, seed, epochs) -> str:
        from . import __version__, core

        if "_fingerprint" not in data:
            h = hashlib.sha1()
            for k in ("tr", "va", "te"):
                for a in (data.get("X" + k), data.get("y" + k), data.get("y_raw", {}).get(k)):
                    if a is not None:
                        _digest(h, a)
            h.update(repr([data.get(k) for k in ("task", "primary", "y_mean", "y_std")]).encode())
            data["_fingerprint"] = h.hexdigest()
        env = [core.RECIPE, core.AMP, core.DEVICE, "adamw"]  # what Trainer reads from globals
        blob = json.dumps(
            [__version__, cfg, data["_fingerprint"], seed, epochs, env], sort_keys=True
        )
        return hashlib.sha1(blob.encode()).hexdigest()

    def get(self, key):
        if key in self.d:
            self.hits += 1
        return self.d.get(key)

    def owed(self, key, epochs) -> float:
        """Budget epochs of the stored run `key`: 0 on a time budget and for a run of this command."""
        if clock.mode() != "work" or key not in self.earlier:
            return 0.0
        return float(self.d[key].get("spent", epochs))

    def paid(self, key) -> None:
        self.earlier.discard(key)

    def samples(self, key) -> dict | None:
        """What the stored run did on every sample; None when it was stored without."""
        return paired.load(self.folder / f"{key}.npz") or None

    def put_samples(self, key, samples: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        save_samples(self.folder / f"{key}.npz", samples)

    def _picture(self, key, view) -> Path:
        return self.folder / f"{key}.{view.tag()}.view.npz"

    def picture(self, key, view) -> np.ndarray | None:
        """What the stored run made of the test region (dlnet/view_keep.py)."""
        try:
            with np.load(self._picture(key, view)) as z:
                return z["values"]
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            return None

    def put_picture(self, key, view, values) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        view_keep._save(self._picture(key, view), values=values)

    def keep_pictures(self, keys) -> None:
        """Remove the pictures of every other run: only those of the Top-K are needed again."""
        for p in self.folder.glob("*.view.npz"):
            if p.name.split(".")[0] not in keys:
                p.unlink()

    def put(self, key, value):
        self.d[key] = value
        self.paid(key)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(jsonsafe.dumps(self.d), encoding="utf-8")
        tmp.replace(self.path)


def _note_failure(failed, run, error) -> None:
    if failed is not None:
        failed.append({"run": run, "error": error})


def eval_runs(
    cfg,
    folds,
    build_fn,
    epochs,
    n_runs,
    deadline,
    first=None,
    cache=None,
    run_cost=0.0,
    failed=None,
    ran=None,
    samples=None,
    pictures=None,
):
    """Train `cfg` n_runs times: run i uses seed i on split folds[i % len(folds)].

    With one fold this is plain multi-seed evaluation; with several folds (repeated splits) the
    spread also contains the split noise, which seed std alone misses (agent.md sec. 9 item 7).
    `first` is an already trained seed-0 trainer on folds[0], reused as run 0.
    `cache` (RunCache) returns stored results of identical runs instead of training again.
    `run_cost`: predicted cost of one run on the budget clock; a run that would end after
    `deadline` is not started (cached runs cost nothing, except `RunCache.owed`).
    Runs that raise or end with a non-finite validation score are skipped; each is appended to
    `failed` (a list, when given) as {"run", "error"}, so the caller can report it. `ran` (a list,
    when given) gets the index of every run that is in the scores: a skipped run leaves a gap.
    `samples` (a list, when given) gets what each of these runs did on every sample, `{"va", "te"}`
    (`core.sample_stats`), for the paired comparison; None for a run that keeps no predictions.
    `pictures` (a list, when given) gets what run 0 made of the test region, `{"values", "scores"}`, or None.
    Returns (val scores, test metric dicts, seconds, number of distinct splits used).
    """
    vals, tests, secs = [], [], 0.0
    ran = [] if ran is None else ran
    samples = [] if samples is None else samples
    for i in range(n_runs):
        t = first if i == 0 and first is not None else None
        fold = folds[i % len(folds)]
        key = cache and RunCache.key(cfg, fold, i, epochs)
        hit = cache.get(key) if cache and t is None else None
        owed = cache.owed(key, epochs) if hit is not None else 0.0
        if (hit is None or owed) and vals and not clock.fits(0.0 if t else run_cost, deadline):
            break
        if owed:
            clock.spend(owed)
            cache.paid(key)
        kept = cache.samples(key) if hit is not None else None
        if hit is None:
            try:
                if t is None:
                    t = _new_trainer(cfg, fold, i, build_fn)
                    t.fit(epochs)
                before = clock.epochs()  # scoring costs something for a diffusion model
                val = t.evaluate("va")["score"]
                kept = {"va": samples_of(t, "va")}
                hit = {"val": val, "test": t.evaluate("te"), "secs": t.seconds}
                kept["te"] = samples_of(t, "te")
                hit["spent"] = epochs + clock.epochs() - before
                shown = _picture_of(t, fold) if i == 0 and pictures is not None else None
                t.last_pred = None
            except Exception as e:  # noqa: BLE001  a failed run is skipped and recorded (audit R9)
                _note_failure(failed, i, f"{type(e).__name__}: {str(e)[:200]}")
                continue
            if not math.isfinite(hit["val"]):
                _note_failure(failed, i, f"non-finite validation score ({hit['val']})")
                continue
            if cache:
                cache.put_samples(key, kept)
                if (
                    shown is not None and first is None
                ):  # a trainer of stage 1 is trained again anyway
                    cache.put_picture(key, fold["view"], shown)
                cache.put(key, hit)
        elif i == 0 and pictures is not None:
            shown = cache.picture(key, fold["view"]) if fold.get("view") else None
        if i == 0 and pictures is not None:
            pictures.append(None if shown is None else {"values": shown, "scores": hit["test"]})
        vals.append(hit["val"])
        samples.append(_with_units(kept, fold))
        tests.append(hit["test"])
        ran.append(i)
        secs += hit["secs"]
    return vals, tests, secs, len({i % len(folds) for i in ran})


def _picture_of(t, fold: dict) -> np.ndarray | None:
    """The part of the test prediction that is kept to be looked at (dlnet/view_keep.py)."""
    view, pred = fold.get("view"), getattr(t, "last_pred", None)
    return None if view is None or pred is None else view.keep(pred)


def _with_units(kept: dict | None, fold: dict) -> dict | None:
    """The per-sample record with the units of `fold`: a stored one gets those of today's data."""
    if kept is None:
        return None
    return {sp: None if st is None else {**st, **sample_units(fold, sp)} for sp, st in kept.items()}


def summarize(vals, tests, ran=None, n_folds: int = 1, samples=None, pictures=None) -> dict:
    """Mean and spread of the runs of one model; `ran` = the run indices of `eval_runs` (default:
    0, 1, ...), `n_folds` = the number of splits (run i is seed i on split i % n_folds), `samples` =
    what each run did on every sample (`eval_runs`; kept in memory for the finalists only), `pictures` = what run 0
    made of the test region (`eval_runs`)."""
    ran = list(ran or range(len(vals)))
    return {
        "n_seeds": len(vals),
        "val_mean": float(np.mean(vals)),
        "val_std": float(np.std(vals)),
        "test": {k: float(np.mean([t[k] for t in tests])) for k in tests[0]},
        "test_std": float(np.std([t["score"] for t in tests])),
        # per run (run i = seed i on split i): paired comparisons between networks (dlnet/stats.py)
        "runs": {
            "run": ran,
            "split": [i % n_folds for i in ran],
            "val": [float(v) for v in vals],
            "test": [float(t["score"]) for t in tests],
        },
        **({} if samples is None else {"samples": samples}),
        # None when run 0 failed: the picture of an earlier result must not stay
        **({} if pictures is None else {"picture": pictures[0] if pictures else None}),
    }


def splits_of(r) -> list[int] | None:
    """The split of every run of a result (a split that was run twice is there twice); None when the
    result does not say."""
    return (r.get("runs") or {}).get("split")


def same_split_scores(results) -> list[float]:
    """One validation score per result that can be compared although the budget let some of them run
    on fewer splits than others. A split can be much easier than another (block splits of Indian
    Pines: 0.34, 0.25 and 0.23 for the same SVM), so a mean over split 0 only is no match for a mean
    over splits 0, 1 and 2.

    Every result on the same splits: the plain means. Otherwise the population marginal means of
    the additive two-way model score = model + split (least squares; Searle, Speed and Milliken,
    The American Statistician 34(4), 1980): what each model would have on average over all splits.
    The plain means when a result does not name its splits, or when the results have no split that
    links them (the effect of a split cannot be estimated then)."""
    plain = [r["val_mean"] for r in results]
    splits = [s for s in map(splits_of, results) if s is not None]
    if len(splits) < len(results) or len({tuple(sorted(s)) for s in splits}) < 2:
        return plain
    names = sorted({s for ss in splits for s in ss})
    rows, y = [], []
    for m, r in enumerate(results):
        for s, v in zip(splits[m], r["runs"]["val"], strict=True):
            row = np.zeros(len(results) + len(names))
            row[m] = row[len(results) + names.index(s)] = 1.0
            rows.append(row)
            y.append(v)
    A = np.array(rows)
    if np.linalg.matrix_rank(A) < len(results) + len(names) - 1:
        return plain
    beta = np.linalg.lstsq(A, np.array(y), rcond=None)[0]
    split_mean = float(np.mean(beta[len(results) :]))
    return [float(b) + split_mean for b in beta[: len(results)]]


def _train_rung(alive, r, ep, rung_deadline, pace, data, build_fn, failures, log) -> list:
    """Train every candidate that fits the rung's deadline up to `ep` epochs; return the finished."""
    finished, tried = [], set()
    beat = Heartbeat(log, f"[search] rung {r + 1} ({ep} ep)", len(alive))
    for a in alive:
        if clock.now() > rung_deadline:
            break
        if not _open(a, data, build_fn, failures, log):
            continue
        cost = pace.cost(a["cfg"], ep - a["tr"].epochs_done, a["tr"])
        if not clock.fits(cost, rung_deadline):
            if r == 0:  # keep the price, free the model (rebuilt if nothing else fits)
                a["cost"], a["tr"] = cost, None
            continue  # would end after the deadline; a cheaper candidate may still fit
        tried.add(id(a))
        if _train_step(a, ep - a["tr"].epochs_done, failures, log):
            pace.record(a["tr"], a["cfg"])
            finished.append(a)
            beat.tick(a["val0"])
    # Nothing fitted rung 1: train the cheapest candidates (predicted) until one has a score,
    # so even a spent budget yields a result without starting with the slowest one.
    if r == 0 and not finished:
        untried = [a for a in alive if id(a) not in tried and not a.get("dead")]
        for a in sorted(untried, key=lambda a: a.get("cost", math.inf)):
            if not _open(a, data, build_fn, failures, log):
                continue
            if _train_step(a, ep - a["tr"].epochs_done, failures, log):
                pace.record(a["tr"], a["cfg"])
                finished.append(a)
                break
    return finished


def _finalists(by_rung, topk) -> list:
    """The most-trained survivors first; when fewer than the Top-K reached the last rung, the best
    of earlier rungs fill it (ranked apart by final_order, flagged in the leaderboard)."""
    n_final, finalists = max(topk * 2, topk + 2), []
    for ep, ranked in reversed(by_rung):
        finalists += [a for a in ranked if a["tr"].epochs_done == ep and a not in finalists]
    return finalists[:n_final]


def run_search(
    data, cands, deadline, topk, build_fn, rungs=(4, 12, 30), eta=3, seeds=3, log=print, folds=None,
    cache=None, trace=None, rank=None, rung_score="val", promote=None,
):  # fmt: skip
    """`folds`: optional list of data dicts (repeated splits, folds[0] is `data`) for stage 2.

    `promote`: optional (finished, rung index, epochs) -> the same candidates, best first; it
    replaces `_ranked` before a cut (--dse lc / qd, dlnet/dse.py). None = the present search.

    `rung_score`: how the candidates of a rung are ranked before the cut ("val", "tse",
    "val+tse"; see `_ranked`). The finalists are always compared on validation (stage 2).

    `trace`: optional dict; receives "rung1" = [(cfg, val score)] of every candidate that finished
    the first rung (the real training signal zero-cost proxies are compared with).
    """
    folds = folds or [data]
    # --- stage 1: successive halving (resumable trainers, seed 0)
    if not cands:
        raise ValueError("no candidates to search")
    cands = interleave(cands)
    alive = [{"cfg": c, "tr": None} for c in cands]  # built lazily, see _open
    log(f"[search] {len(alive)} candidates, rungs={rungs}")
    pace, failures = Pace(), (trace if trace is not None else {}).setdefault("failed", [])
    # Successive halving gives every rung the same share of the budget (Jamieson & Talwalkar 2016,
    # Algorithm 1: B / ceil(log_eta n) per round); unused time carries over to the next rung. Before
    # v0.21 rung 1 could take the whole budget, so top-1 was often trained only 4 epochs (audit A9).
    start, by_rung = clock.now(), []
    for r, ep in enumerate(rungs):
        rung_deadline = start + (r + 1) / len(rungs) * (deadline - start)
        finished = _train_rung(alive, r, ep, rung_deadline, pace, data, build_fn, failures, log)
        if r == 0 and not finished:
            raise CliError(f"every candidate failed to train ({len(failures)} failures, first: "
                             f"{failures[0]['error'] if failures else '-'})", EXIT_NO_CANDIDATE, error_id="E-ALL-FAILED")  # fmt: skip
        if not finished:  # budget spent before this rung started: rank what the last rung left
            log("[search] time budget reached; ranking with what is done")
            break
        if r == 0 and trace is not None:
            trace["rung1"], trace["rung1_epochs"] = [(a["cfg"], a["val0"]) for a in finished], ep
        if trace is not None:  # what every rung measured: the results store and the search report
            trace.setdefault("by_rung", []).append(
                (ep, [(a["cfg"], a["val0"], list(a["tr"].epoch_losses[:ep])) for a in finished])
            )
        # Only candidates that completed THIS rung compete: never rank different epoch counts.
        alive = _ranked(finished, rank, rung_score)
        if promote is not None and r < len(rungs) - 1:
            alive = promote(alive, r, ep)
        by_rung.append((ep, alive))
        keep = max(math.ceil(len(alive) / eta), min(len(alive), topk * 2))
        if r < len(rungs) - 1:
            alive = alive[:keep]
        log(
            f"[search] rung {r + 1} ({ep} ep): kept {len(alive)}; best val={jsonsafe.score_text(alive[0]['val0'])}"
        )
        if clock.now() > deadline:
            log("[search] time budget reached; ranking with what is done")
            break
    return stage2(_finalists(by_rung, topk), folds, build_fn, seeds, deadline, cache, log)


def stage2(finalists, folds, build_fn, seeds, deadline, cache=None, log=print):
    """Finalists on several seeds (and splits); run 0 reuses the stage-1 trainer."""
    results = []
    n_runs = max(seeds, len(folds))
    beat = Heartbeat(log, f"[search] finalists on {n_runs} runs", len(finalists))
    for a in finalists:
        cfg, ep = a["cfg"], a["tr"].epochs_done
        cost = float(ep) if clock.mode() == "work" else a["tr"].seconds
        failed: list = []
        ran: list = []
        kept: list = []
        shown: list = []
        vals, tests, secs, n_splits = eval_runs(
            cfg, folds, build_fn, ep, n_runs, deadline, first=a["tr"], cache=cache, run_cost=cost,
            failed=failed, ran=ran, samples=kept,
            pictures=shown,
        )  # fmt: skip
        if not vals:  # its stage-1 run failed on test or every run diverged
            continue
        results.append(
            {
                "cfg": cfg,
                **summarize(vals, tests, ran, len(folds), kept, shown),
                "n_splits": n_splits,
                "train_seconds": round(secs, 1),
                "epochs": ep,
                "failed_runs": failed,  # runs that raised or diverged: n_seeds counts only the rest
                "trainer": a["tr"],  # seed-0 trained model, used by hparams.estimate (not exported)
            }
        )
        beat.tick(results[-1]["val_mean"])
    return assign_groups(results)


def hyperband_brackets(R: int, eta: int = 3, unit: int = 4) -> list[list[tuple[int, int]]]:
    """Brackets of Hyperband (Li et al., JMLR 2018, arXiv:1603.06560, Algorithm 1).

    Resource = epochs, counted in units of `unit` epochs: R_units = R / unit, s_max =
    floor(log_eta(R_units)), B = (s_max + 1) R_units. Bracket s starts n = ceil(B / R_units *
    eta^s / (s + 1)) configurations at r = R_units eta^-s units; rung i has n_i = floor(n eta^-i)
    configurations trained to r_i = r eta^i units. Returns, per bracket, [(n_i, epochs_i), ...].

    This is Algorithm 1 as written. Table 1 of the paper (R = 81, eta = 3) lists different bracket
    sizes for s = 3, 2, 1 (27, 9, 6 instead of 34, 15, 8): the table matches
    floor((s_max + 1) / (s + 1)) * eta^s, not the ceil of line 2. DLNet follows the algorithm.
    """
    Ru = max(R // unit, 1)
    s_max = math.floor(math.log(Ru, eta) + 1e-9)
    B = (s_max + 1) * Ru
    out = []
    for s in range(s_max, -1, -1):
        n = math.ceil(B / Ru * eta**s / (s + 1))
        r = Ru * eta ** (-s)
        out.append([(int(n * eta ** (-i)), round(r * eta**i * unit)) for i in range(s + 1)])
    return out


def _bracket_rungs(alive, rungs, unit, deadline, done, first_rung, pace, failures, rank,
                   rung_score, log, observe=None) -> list:  # fmt: skip
    """Run one Hyperband bracket's rungs (train, rank, keep the best of the next rung's size).

    `first_rung` collects (cfg, val) after `unit` epochs; `done` is only read: a budget that is
    already spent still lets the first candidate through."""
    for i, (n_i, ep) in enumerate(rungs):
        if i and clock.now() > deadline:  # budget spent: keep what the last rung gave
            break
        finished: list = []
        beat = Heartbeat(log, f"[hyperband] rung {i + 1} ({ep} ep)", min(len(alive), max(n_i, 1)))
        for a in alive[: max(n_i, 1)]:
            if clock.now() > deadline and (done or finished):
                break
            left = ep - a["tr"].epochs_done
            if (done or finished) and not clock.fits(pace.cost(a["cfg"], left, a["tr"]), deadline):
                continue
            if _train_step(a, left, failures, log):
                pace.record(a["tr"], a["cfg"])
                finished.append(a)
                beat.tick(a["val0"])
                if observe is not None:
                    observe(a["cfg"], ep, a["val0"])
        if not finished:
            break
        if ep == unit:
            first_rung += [(a["cfg"], a["val0"]) for a in finished]
        alive = _ranked(finished, rank, rung_score)
        if i < len(rungs) - 1:
            alive = alive[: max(rungs[i + 1][0], 1)]
    return alive


HYPERBAND_RUNGS = (4, 12, 36)  # the epochs of the most aggressive bracket (R=36, eta=3, unit=4)


def run_hyperband(
    data, cands, deadline, topk, build_fn, R=36, eta=3, unit=4, seeds=3, log=print, folds=None,
    cache=None, trace=None, rank=None, rung_score="val", order=None, observe=None,
):  # fmt: skip
    """Hyperband over a FIXED, ordered candidate pool, then the multi-seed stage of `run_search`.

    Hyperband samples fresh random configurations per bracket; here bracket after bracket takes
    the next unused candidates of the pool (the seed selector's order), and the whole schedule is
    repeated while candidates and time remain ("we recommend repeating it indefinitely", Sec. 3).
    Only configurations that reached the full resource R compete in the final ranking (the same
    number of epochs). `trace["rung1"]` holds (cfg, val) of the configurations of the most
    aggressive bracket after `unit` epochs (the signal proxies and meta-learning are compared with).

    `order(pool, n)` (optional) reorders the unused candidates before a bracket takes its first n
    and `observe(cfg, epochs, val)` sees every finished training step: the model-based Hyperband
    of `--dse bohb` (BOHB, Falkner et al. 2018). Both None = the present search.
    """
    folds = folds or [data]
    if not cands:
        raise ValueError("no candidates to search")
    pool = list(cands)
    brackets = hyperband_brackets(R, eta, unit)
    log(f"[hyperband] {len(pool)} candidates; brackets (n, epochs): {brackets}")
    done, first_rung, it, pace = [], [], 0, Pace()
    failures = (trace if trace is not None else {}).setdefault("failed", [])
    while pool and (clock.now() < deadline or not done):  # a spent budget still yields one result
        it += 1
        for b, rungs in enumerate(brackets):
            if not pool or (clock.now() >= deadline and done):  # >=: a work budget ends exactly
                break
            if order is not None:
                pool = order(pool, rungs[0][0])
            take, pool = pool[: rungs[0][0]], pool[rungs[0][0] :]
            alive = [{"cfg": c, "tr": None} for c in take]
            alive = [a for a in alive if _open(a, data, build_fn, failures, log)]
            alive = _bracket_rungs(
                alive,
                rungs,
                unit,
                deadline,
                done,
                first_rung,
                pace,
                failures,
                rank,
                rung_score,
                log,
                observe,
            )
            alive = [
                a for a in alive if "val0" in a
            ]  # a bracket may train nobody (budget, failures)
            if not alive:
                continue
            full = [a for a in alive if a["tr"].epochs_done >= R]
            done += full or alive[:1]
            log(f"[hyperband] iteration {it} bracket {b + 1}: {len(take)} configs -> "
                f"{len(full)} at {R} epochs; best val={jsonsafe.score_text(alive[0]['val0'])}")  # fmt: skip
    if trace is not None:
        trace["rung1"], trace["rung1_epochs"] = first_rung, unit
    if not done:
        raise CliError(
            f"every candidate failed to train ({len(failures)} failures)",
            EXIT_NO_CANDIDATE,
            error_id="E-ALL-FAILED",
        )
    pool_final = []  # most-trained first; lower epochs only fill the Top-K (final_order ranks apart)
    for ep in sorted({a["tr"].epochs_done for a in done}, reverse=True):
        pool_final += _ranked([a for a in done if a["tr"].epochs_done == ep], rank, rung_score)
    finalists = pool_final[: max(topk * 2, topk + 2)]
    return stage2(finalists, folds, build_fn, seeds, deadline, cache, log)


def final_order(results, rank=None):
    """Order results for the leaderboard: models trained for more epochs first, then by `rank`
    (an objective, dlnet/objectives.py) or by validation inside each epoch group, on one scale when
    the models of the group did not all run on the same splits (`same_split_scores`; that score is
    stored as `val_adjusted`).

    A model trained 4 epochs and one trained 12 cannot be compared on their scores (the principle
    of successive halving); results of the first generation and of evolution can differ in epochs
    when the budget ran out (audit S3). `equalize` first tries to bring them to the same epochs."""
    by: dict[int, list] = {}
    for r in results:
        by.setdefault(r["epochs"], []).append(r)
    out = []
    for ep in sorted(by, reverse=True):
        g = by[ep]
        scores = same_split_scores(g)
        adjusted = scores != [r["val_mean"] for r in g]
        for r, s in zip(g, scores, strict=True):
            r.pop("val_adjusted", None)
            if adjusted:
                r["val_adjusted"] = s
        out += (
            [g[i] for i in rank([(r["cfg"], s) for r, s in zip(g, scores, strict=True)])]
            if rank
            else sorted(g, key=_score)
        )
    return out


def _score(r) -> float:
    """Sort key of one epoch group, best first."""
    return -r.get("val_adjusted", r["val_mean"])


def equalize(results, folds, build_fn, deadline, cache=None, log=print):
    """Train results with fewer epochs on to the largest epoch count, while the budget allows
    (best first), re-running their seeds/splits; the others keep their epochs and are ranked
    after (final_order). Needs the stage-1 trainer of each result (r["trainer"])."""
    if not results:
        return results
    target = max(r["epochs"] for r in results)
    for r in sorted(results, key=lambda r: -r["val_mean"]):
        tr = r.get("trainer")
        if r["epochs"] >= target or tr is None or not tr.epochs_done:
            continue
        per_epoch = 1.0 if clock.mode() == "work" else tr.seconds / tr.epochs_done
        cost = per_epoch * ((target - r["epochs"]) + (r["n_seeds"] - 1) * target)
        cost += r["n_seeds"] * 2 * tr.eval_cost()  # scoring on validation and test, per run
        if not clock.fits(cost, deadline):
            continue
        try:
            tr.fit(target - tr.epochs_done)
        except Exception as e:  # noqa: BLE001  keep the shorter result rather than lose the model
            # the trainer stopped part-way: its epochs no longer match r["epochs"], so it must not
            # become run 0 of more_runs
            r["trainer"] = None
            r.setdefault("failed_runs", []).append(
                {
                    "run": 0,
                    "error": f"equalize to {target} epochs: {type(e).__name__}: {str(e)[:200]}",
                }
            )
            continue
        failed: list = []
        ran: list = []
        kept: list = []
        shown: list = []
        vals, tests, secs, n_splits = eval_runs(
            r["cfg"], folds, build_fn, target, r["n_seeds"], deadline, first=tr, cache=cache,
            run_cost=per_epoch * target + 2 * tr.eval_cost(), failed=failed, ran=ran, samples=kept,
            pictures=shown,
        )  # fmt: skip
        if vals:
            r.update(summarize(vals, tests, ran, len(folds), kept, shown), epochs=target, n_splits=n_splits,
                     train_seconds=round(secs, 1), failed_runs=failed)  # fmt: skip
            log(
                f"[equalize] {r['cfg']['family']}: trained on to {target} epochs, val={jsonsafe.score_text(r['val_mean'])}"
            )
        else:  # trained on, but no run could be scored: the trainer is at `target`, r is not
            r["trainer"] = None
    return results


def more_runs(results, folds, build_fn, deadline, runs=3, top=6, cache=None, log=print):
    """Repeat the best single-run results (other seeds / splits) while the budget allows, so their
    spread is measured instead of estimated, and noise-aware choices (groups, hyperparameters) have
    data (audit R4, R11). Best first; a result keeps its single run when the next run does not fit."""
    for r in sorted(results, key=lambda r: (-r["epochs"], -r["val_mean"]))[:top]:
        tr = r.get("trainer")
        if r["n_seeds"] >= runs or tr is None or not tr.epochs_done:
            continue
        per_epoch = 1.0 if clock.mode() == "work" else tr.seconds / tr.epochs_done
        if not clock.fits(per_epoch * r["epochs"] + 2 * tr.eval_cost(), deadline):
            continue
        failed: list = []
        ran: list = []
        kept: list = []
        shown: list = []
        vals, tests, secs, n_splits = eval_runs(
            r["cfg"], folds, build_fn, r["epochs"], runs, deadline, first=tr, cache=cache,
            run_cost=per_epoch * r["epochs"] + 2 * tr.eval_cost(), failed=failed, ran=ran, samples=kept,
            pictures=shown,
        )  # fmt: skip
        if len(vals) > r["n_seeds"]:
            r.update(summarize(vals, tests, ran, len(folds), kept, shown), n_splits=n_splits, train_seconds=round(secs, 1),
                     failed_runs=failed)  # fmt: skip
        elif failed:
            r["failed_runs"] = failed
            log(
                f"[runs] {r['cfg']['family']}: {r['n_seeds']} runs, val={jsonsafe.score_text(r['val_mean'])} +/- {jsonsafe.score_text(r['val_std'])}"
            )
    return results


COMPARE_KEYS = ("psnr", "sam", "ssim", "ergas")


def _stat(rows, key) -> dict:
    v = [float(r[key]) for r in rows]
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": v}


def compare_diffusion(results, trace, folds, build_fn, deadline, runs=3, cache=None, log=print):
    """Conditional diffusion against the best non-diffusion model of the SAME run (skill
    evaluate-honestly): same data split(s), same epochs, same seeds (run i = seed i), both scored on
    the held-out split with their own predictions (the diffusion model on DDIM samples, never on the
    one-step noise loss). Win only when the difference is beyond the seed spread and its paired interval
    over the tiles is above 0 (`paired.compare`), on validation and on test, with at least 3 runs
    each; otherwise "no difference" or "baseline better". The numbers are reported whichever way they go. Returns None when the run
    had no diffusion candidates at all, else a dict with `status`."""
    pool = [(r["cfg"], r["epochs"], r["val_mean"]) for r in results if r["cfg"].get("diffusion")]
    if not pool and not any(c.get("diffusion") for c, _ in trace.get("rung1", [])):
        return None
    base = max((r for r in results if not r["cfg"].get("diffusion")),
               key=lambda r: (r["epochs"], r["val_mean"]), default=None)  # fmt: skip
    if base is None:
        return {"status": "skipped", "reason": "every finalist is a diffusion model: no baseline"}
    if pool:
        dcfg = max(pool, key=lambda p: (p[1], p[2]))[0]
    else:  # trained in rung 1 only: the best of those
        dcfg = max((cv for cv in trace["rung1"] if cv[0].get("diffusion")), key=lambda cv: cv[1])[0]
    epochs = base["epochs"]
    probe = _new_trainer(dcfg, folds[0], 0, build_fn)
    run_cost = Pace().cost(dcfg, epochs, probe) + probe.eval_cost("te")  # val + test scoring
    if not clock.fits(run_cost, deadline):
        return {"status": "skipped", "reason": "budget: one diffusion run of "
                f"{epochs} epochs does not fit the time left", "epochs": epochs}  # fmt: skip
    out = {"status": "compared", "epochs": epochs, "steps": int(dcfg["diffusion"]["steps"])}
    scored = {}
    for name, cfg in (("diffusion", dcfg), ("baseline", base["cfg"])):
        failed: list = []
        ran: list[int] = []
        kept: list = []
        vals, tests, secs, _ = eval_runs(cfg, folds, build_fn, epochs, runs, deadline, cache=cache,
                                         run_cost=run_cost if name == "diffusion" else 0.0,
                                         failed=failed, ran=ran, samples=kept)  # fmt: skip
        if not vals:
            return {**out, "status": "skipped", "reason": f"{name}: no run finished ({failed})"}
        scored[name] = {"tests": tests, "samples": kept,
                        "runs": {"run": ran, "split": [i % len(folds) for i in ran]}}  # fmt: skip
        out[name] = {"family": cfg["family"], "params": cfg.get("params"), "runs": len(vals),
                     "seconds": round(secs, 1), "val": _stat([{"s": v} for v in vals], "s"),
                     "test": {k: _stat(tests, k) for k in COMPARE_KEYS}}  # fmt: skip
    td_by, tb_by = (dict(zip(scored[k]["runs"]["run"], scored[k]["tests"], strict=True))
                    for k in ("diffusion", "baseline"))  # fmt: skip
    common = [i for i in td_by if i in tb_by]
    n = len(common)
    n_val, n_test = len(folds[0]["yva"]), len(folds[0]["yte"])
    d_val, d_test = out["diffusion"]["val"], out["diffusion"]["test"]["psnr"]
    b_val, b_test = out["baseline"]["val"], out["baseline"]["test"]["psnr"]
    dv, dt = d_val["mean"] - b_val["mean"], d_test["mean"] - b_test["mean"]
    pair = {sp: paired.between(scored["diffusion"], scored["baseline"], sp) for sp in ("va", "te")}

    def noise_of(sp, margin, a, b, size):
        if pair[sp] is None or pair[sp]["low"] is None:  # the error of one score stands in
            return max(a["std"], b["std"], sampling_noise(b["mean"], "psnr", size))
        return paired.noise(margin, max(a["std"], b["std"]), pair[sp])

    nv = noise_of("va", dv, d_val, b_val, n_val)
    nt = noise_of("te", dt, d_test, b_test, n_test)
    few = [p for p in pair.values() if p is not None and not p["reliable"]]
    from . import stats

    out.update(paired={"val": paired.tidy(pair["va"]), "test": paired.tidy(pair["te"])}, runs=n, psnr_val_diff=round(dv, 4), psnr_test_diff=round(dt, 4),
               noise_val=round(nv, 4), noise_test=round(nt, 4),
               sam_test_diff=round(out["diffusion"]["test"]["sam"]["mean"] - out["baseline"]["test"]["sam"]["mean"], 4),
               paired_test_psnr=stats.paired([td_by[i]["psnr"] for i in common], [tb_by[i]["psnr"] for i in common]))  # fmt: skip
    if n < 3:
        verdict = "indicative only: fewer than 3 runs"
    elif not math.isfinite(dv + dt):
        verdict = "not reliable: a score is not finite"
    elif few:
        verdict = (
            f"not reliable: only {min(p['units'] for p in few)} independent samples in a split"
        )
    elif dv > nv and dt > nt:
        verdict = "diffusion better"
    elif dv < -nv and dt < -nt:
        verdict = "baseline better"
    else:
        verdict = "no difference beyond the noise"
    out["verdict"] = verdict
    log(f"[diffusion] {out['diffusion']['family']} vs {out['baseline']['family']} at {epochs} epochs, "
        f"{n} runs: test PSNR {d_test['mean']:.3f} vs {b_test['mean']:.3f} dB (diff {dt:+.3f}, noise {nt:.3f}) "
        f"-> {verdict}")  # fmt: skip
    return out


def told_apart(q, r) -> bool:
    """Can the validation scores of two results of the same epoch count be told apart?

    Both conditions of the verdict: the gap is larger than the spread over the runs (the larger of the
    two), and 0 is outside the paired interval over the validation samples (dlnet/paired.py). With one
    run the spread over the runs is unknown; the sampling error of one score stands in for it, as in
    `val_noise`. Without a record that stand-in decides alone, as before v2.20."""
    gap, res = abs(_score(q) - _score(r)), paired.between(q, r, "va")
    single = min(q.get("n_seeds", 1), r.get("n_seeds", 1)) < 2
    key = "val_noise" if res is None or single else "val_std"
    beyond = gap > max(q.get(key, q["val_std"]), r.get(key, r["val_std"]), 1e-9)
    return beyond and (res is None or paired.side(res) in ("better", "worse"))


def assign_groups(results, ordered=False):
    """Mark 'indistinguishable' groups: neighbours (in ranking order) of the same epoch count whose
    validation scores cannot be told apart (`told_apart`). `ordered=False` sorts by epochs then val."""
    if not ordered:
        results[:] = final_order(results)
    g = 0
    for i, r in enumerate(results):
        if i:
            q = results[i - 1]
            g += q["epochs"] != r["epochs"] or told_apart(q, r)
        r["group"] = g
    return results


def select_topk(results, k, keep_order=True):
    """Diversity-aware selection: best per family first, then fill by rank; the chosen models keep
    the order of `results` (final_order). Roles: best-small only if smaller than top1, most-stable
    only when every chosen model was run at least twice (one run has no measured spread)."""
    chosen, fams = [], set()
    for r in results:
        if r["cfg"]["family"] not in fams and len(chosen) < k:
            chosen.append(r)
            fams.add(r["cfg"]["family"])
    for r in results:
        if r not in chosen and len(chosen) < k:
            chosen.append(r)
    if keep_order:
        pos = {id(r): i for i, r in enumerate(results)}
        chosen.sort(key=lambda r: pos[id(r)])
    else:
        chosen.sort(key=lambda r: -r["val_mean"])
    top1 = chosen[0]
    roles = {id(top1): ["top1"]}
    rest = chosen[1:]
    if rest:
        smaller = [r for r in rest if r["cfg"]["params"] < top1["cfg"]["params"]]
        if smaller:
            roles.setdefault(id(min(smaller, key=lambda r: r["cfg"]["params"])), []).append(
                "best-small"
            )
        if all(r["n_seeds"] >= 2 for r in chosen):
            roles.setdefault(id(min(chosen, key=lambda r: r["val_std"])), []).append("most-stable")
        diff = [r for r in rest if r["cfg"]["family"] != top1["cfg"]["family"]]
        if diff:
            roles.setdefault(id(diff[0]), []).append("most-different")
    for r in chosen:
        r["roles"] = roles.get(id(r), [])
    return chosen
