"""Hyperparameter sweeps of designed networks: many trials, spread over this machine and Google Colab.

A sweep takes one or several packages (the Top-K of a design run), a data file and a space of values
(`lr`, `wd`, `batch`, `epochs`, ...), makes the trials (grid, or random picks, each repeated for
`seeds` seeds), starts them as slots free up (local machine first, then Colab within the limits of the
Colab settings) and ranks the configurations with the same rule as `design`: mean over seeds, a paired
t-test of every configuration against the best one (seed i with seed i), Holm correction. One seed
means "not tested", never "equal". The best configuration can be written back into its package as
`best_hparams.json`, which later trainings of that package use as their defaults.

Records live in `<workspace>/sweeps/<id>/sweep.json`; the trials are ordinary trials (`trials/`).
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import random
import secrets
import threading
import time
from pathlib import Path

import numpy as np

from . import stats
from .service import ServiceError
from .sharedlock import Busy, SharedLock
from .trials import FINAL, FLAGS, Trials, _read, _write

AMPS = ("auto", "off", "bf16", "fp16")
AXES = ("lr", "wd", "batch", "epochs", "seed", "amp", "target")
MODES = ("grid", "random")
MAX_TRIALS = 200
BEST_FILE = "best_hparams.json"
ENDED = (*FINAL, "deleted")  # a trial that needs no slot and no waiting (see `_trial_safe`)


def parse_space(text: str | dict | None) -> dict[str, list]:
    """`lr=0.001,0.003 wd=0.01` (or a dict) -> {"lr": [0.001, 0.003], "wd": [0.01]}."""
    if not text:
        return {}
    if isinstance(text, dict):
        items = {k: (v if isinstance(v, list) else [v]) for k, v in text.items()}
    else:
        items = {}
        for part in str(text).replace(";", " ").split():
            if "=" not in part:
                raise ServiceError(
                    f"space item {part!r}: write name=v1,v2 (e.g. lr=0.001,0.003)",
                    error_id="E-ARGS-INVALID",
                )
            k, v = part.split("=", 1)
            items[k.strip()] = [x for x in v.split(",") if x != ""]
    out = {}
    for k, vals in items.items():
        if k not in AXES:
            raise ServiceError(
                f"cannot sweep {k!r}: one of {', '.join(AXES)}", error_id="E-ARGS-INVALID"
            )
        if not vals:
            raise ServiceError(f"{k} has no values", error_id="E-ARGS-INVALID")
        out[k] = list(dict.fromkeys(_num(k, v) for v in vals))  # a value given twice runs once
    return out


def _num(k: str, v):
    if k == "target":
        return str(v)
    if k == "amp":
        if v not in AMPS:
            raise ServiceError(
                f"amp: {v!r} is not one of {', '.join(AMPS)}", error_id="E-ARGS-INVALID"
            )
        return v
    try:
        x = float(v)
    except (TypeError, ValueError) as e:
        raise ServiceError(f"{k}: {v!r} is not a number", error_id="E-ARGS-INVALID") from e
    if not math.isfinite(x):
        raise ServiceError(f"{k}: {v!r} must be a finite number", error_id="E-ARGS-INVALID")
    zero = k in ("seed", "wd")  # no weight decay is a setting like any other
    if x < 0 or (x == 0 and not zero):
        rule = "0 or more" if zero else "above 0"
        raise ServiceError(f"{k}: {v!r} must be {rule}", error_id="E-ARGS-INVALID")
    if k in ("batch", "epochs", "seed"):
        if x != int(x):
            raise ServiceError(f"{k}: {v!r} must be a whole number", error_id="E-ARGS-INVALID")
        return int(x)
    return x


class Sweeps:
    """Sweeps over a workspace. `advance()` is the whole scheduler: it is safe to call from anywhere, any
    number of times, so a server that restarted, or a CLI looking at a sweep, picks up where it was."""

    def __init__(self, trials: Trials):
        self.trials, self.ws = trials, trials.ws
        self.dir = self.ws.root / "sweeps"
        self.lock = SharedLock(self.ws.root / "jobs" / ".sweeps.lock", "the list of sweeps")
        self._drivers: dict[str, threading.Thread] = {}
        self.poll = 2.0

    # ------------------------------------------------------------------ plan

    def _default_space(self, packages: list[str]) -> dict[str, list]:
        """Around the searched learning rate of the first package: x0.5, x1, x2."""
        s = self.trials.searched_of(packages[0])
        if not s.get("lr"):
            raise ServiceError(
                "this package has no searched learning rate: give --space lr=...",
                error_id="E-PACKAGE-INVALID",
            )
        return {"lr": [round(s["lr"] * m, 8) for m in (0.5, 1.0, 2.0)]}

    def plan(self, packages: list[str], space=None, mode: str = "grid", n: int = 8, seeds: int = 1,
             base: dict | None = None, rng_seed: int = 0) -> list[dict]:  # fmt: skip
        """The trials a sweep would run: [{"package", "hparams"}], in the order they start."""
        if mode not in MODES:
            raise ServiceError(
                f"unknown mode {mode!r}: one of {', '.join(MODES)}", error_id="E-ARGS-INVALID"
            )
        if not packages:
            raise ServiceError("give at least one package", error_id="E-ARGS-INVALID")
        if seeds < 1 or n < 1:
            raise ServiceError("seeds and n must be at least 1", error_id="E-ARGS-INVALID")
        for p in packages:
            self.ws.path(p, must_exist=True)
        sp = parse_space(space) or self._default_space(packages)
        if "seed" in sp and seeds > 1:
            raise ServiceError(
                "seed is already in the space: leave --seeds at 1", error_id="E-ARGS-INVALID"
            )
        names = sorted(sp)
        if mode == "grid":
            combos = [
                dict(zip(names, c, strict=True)) for c in itertools.product(*(sp[k] for k in names))
            ]
        else:
            rnd = random.Random(rng_seed)
            seen, combos = set(), []
            cap = 1
            for k in names:
                cap *= len(sp[k])
            for _ in range(n * 20):
                c = {k: rnd.choice(sp[k]) for k in names}
                key = json.dumps(c, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    combos.append(c)
                if len(combos) >= min(n, cap):
                    break
        out = []
        for pkg in packages:
            for c in combos:
                for s in range(seeds) if "seed" not in c and seeds > 1 else [None]:
                    hp = {**(base or {}), **c}
                    if s is not None:
                        hp["seed"] = s
                    out.append({"package": pkg, "hparams": hp})
        if len(out) > MAX_TRIALS:
            raise ServiceError(
                f"{len(out)} trials is more than the limit of {MAX_TRIALS}: narrow the space",
                error_id="E-LIMIT",
            )
        return out

    # ------------------------------------------------------------------ start / records

    def path(self, sweep_id: str) -> Path:
        import re

        if not re.match(r"^sw-\d{6}-\d{6}-[0-9a-f]{4}$", str(sweep_id)):
            raise ServiceError(
                f"{sweep_id!r} is not a sweep id (sw-YYMMDD-HHMMSS-xxxx, see `dlnet sweep list`)",
                error_id="E-PATH-REFUSED",
            )
        d = self.dir / sweep_id
        if not (d / "sweep.json").exists():
            raise ServiceError(f"unknown sweep {sweep_id!r}", error_id="E-NOT-FOUND")
        return d

    def _record(self, d: Path) -> dict:
        s = _read(d / "sweep.json")
        if not isinstance(s, dict) or s.get("id") != d.name:
            raise ServiceError(
                f"sweep.json of {d.name} cannot be read: restore it, or remove the folder {self.ws.rel(d)}",
                error_id="E-PACKAGE-INVALID",
            )
        return s

    def _save(self, d: Path, s: dict) -> None:
        _write(d / "sweep.json", s)

    def start(self, packages: list[str], data: str, space=None, mode: str = "grid", n: int = 8, seeds: int = 1,
              hparams: dict | None = None, backends=("local",), colab_gpu: str = "T4", hours_each: float = 0.25,
              local_slots: int = 1, promote_best: bool = False, title: str | None = None,
              driver: bool = True) -> dict:  # fmt: skip
        backends = [backends] if isinstance(backends, str) else list(backends)
        bad = [b for b in backends if b not in ("local", "colab")]
        if not backends or bad:
            raise ServiceError("backends: local, colab or both", error_id="E-ARGS-INVALID")
        self.ws.path(data, must_exist=True)
        items = self.plan(packages, space, mode, n, seeds, hparams)
        est = None
        if "colab" in backends:
            colab_trials = len(items) if backends == ["colab"] else -(-len(items) // len(backends))
            if self.trials.colab is None:
                raise ServiceError("this process has no Colab service", error_id="E-COLAB")
            est = {**self.trials.colab.estimate(colab_trials, hours_each), "trials": colab_trials, "hours_each": hours_each}  # fmt: skip
            if est["enough"] is False:
                raise ServiceError(
                    f"the sweep would use about {est['units']} Colab compute units and the balance is "
                    f"{est['balance']}: run it on this machine, shrink it, or lower --hours-each",
                    error_id="E-COLAB",
                )
        sid = f"sw-{time.strftime('%y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        d = self.dir / sid
        d.mkdir(parents=True)
        s = {"id": sid, "title": title or f"sweep of {len(items)} trials", "created": time.time(),
             "packages": list(packages), "data": data, "mode": mode, "space": parse_space(space) or self._default_space(packages),
             "seeds": seeds, "base": hparams or {}, "backends": backends, "colab_gpu": colab_gpu,
             "hours_each": hours_each, "local_slots": max(1, int(local_slots)), "promote_best": bool(promote_best),
             "estimate": est, "status": "running", "error": None, "finished": None, "promoted": None,
             "any_folder": self.trials.any_folder,
             "items": [{**i, "trial": None, "backend": None, "error": None} for i in items]}  # fmt: skip
        self._save(d, s)
        self.advance(sid)
        if driver:
            self._drive(sid)
        return self.get(sid)

    def _drive(self, sid: str) -> None:
        with self.lock:
            t = self._drivers.get(sid)
            if t and t.is_alive():
                return

            def loop():
                while True:
                    try:
                        if self.advance(sid)["status"] != "running":
                            return
                    except ServiceError:
                        return
                    except Exception as e:  # noqa: BLE001 - the driver must not die silently: say why the sweep stopped
                        self._fail(sid, e)
                        return
                    time.sleep(self.poll)

            self._drivers[sid] = threading.Thread(target=loop, daemon=True, name=f"sweep-{sid}")
            self._drivers[sid].start()

    def _fail(self, sid: str, e: Exception) -> None:
        """Mark a running sweep failed with the reason (its driver thread hit an unexpected error)."""
        with self.lock, contextlib.suppress(Exception):
            d = self.path(sid)
            s = _read(d / "sweep.json")
            if s and s.get("status") == "running":
                s.update(status="failed", finished=time.time(),
                         error=f"the sweep driver stopped: {type(e).__name__}: {e}")  # fmt: skip
                self._save(d, s)

    # ------------------------------------------------------------------ the scheduler

    def advance(self, sid: str) -> dict:
        """Start what can start, notice what ended, finish the sweep when nothing is left."""
        try:
            with self.lock:
                return self._advance(sid)
        except Busy:  # another server moves the sweeps on right now: what it wrote last
            return self._record(self.path(sid))

    def _trial_safe(self, tid: str) -> dict:
        try:
            return self.trials.get(tid)
        except ServiceError:
            return {"status": "deleted"}

    def _advance(self, sid: str) -> dict:
        d = self.path(sid)
        s = self._record(d)
        if s["status"] != "running":
            return s
        states = {
            it["trial"]: self._trial_safe(it["trial"])["status"] for it in s["items"] if it["trial"]
        }
        run_local = sum(
            1 for i in s["items"] if i["backend"] == "local" and states.get(i["trial"]) not in ENDED
        )
        run_colab = sum(
            1 for i in s["items"] if i["backend"] == "colab" and states.get(i["trial"]) not in ENDED
        )
        s["waiting"] = None
        for it in s["items"]:
            if it["trial"] or it["error"]:
                continue
            b = self._free_backend(s, run_local, run_colab)
            if b is None:
                break
            hp = {k: v for k, v in it["hparams"].items() if k in FLAGS}
            try:
                g = self.trials.start(it["package"], s["data"], hp, b, title=f"{s['id']} · {it['package'].split('/')[-1]}",
                                      options={"gpu": s["colab_gpu"]} if b == "colab" else None)  # fmt: skip
            except ServiceError as e:
                if s.get("any_folder") and not self.trials.any_folder and e.error_id == "E-PATH-REFUSED":  # fmt: skip
                    s["waiting"] = str(e)  # only the command line that started it may train these
                    break
                if b == "local":
                    it["error"] = str(e)  # this trial cannot run; the others go on
                    continue
                if run_colab == 0 and run_local == 0 and s["backends"] == ["colab"]:
                    s["status"], s["error"], s["finished"] = "failed", str(e), time.time()
                else:
                    s["waiting"] = str(
                        e
                    )  # Colab refuses for now (balance, sessions): ask again later
                break
            it["trial"], it["backend"] = g["id"], b
            run_local, run_colab = run_local + (b == "local"), run_colab + (b == "colab")
        launched = [i["trial"] for i in s["items"] if i["trial"]]
        if (
            s["status"] == "running"
            and all(i["trial"] or i["error"] for i in s["items"])
            and all(self._trial_safe(t)["status"] in ENDED for t in launched)
        ):
            s["status"], s["finished"] = "done", time.time()
            ok = sum(1 for t in launched if self._trial_safe(t)["status"] == "succeeded")
            if not ok:  # every trial failed (or was cancelled): that is not a finished sweep
                s["status"] = "failed"
                why = next((i["error"] for i in s["items"] if i["error"]), "see their logs")
                s["error"] = f"none of the {len(s['items'])} trials succeeded: {why}"
            if s["promote_best"] and ok:
                # a reader must not see "done" before the promotion is written
                self._save(d, {**s, "status": "running", "finished": None})
                err = None
                try:
                    self.promote(sid)
                except ServiceError as e:
                    err = str(e)
                s = {
                    **_read(d / "sweep.json"),
                    "status": "done",
                    "finished": s["finished"],
                    "error": err,
                }
            else:
                self._save(d, s)
        self._save(d, s)
        return s

    def _free_backend(self, s: dict, run_local: int, run_colab: int) -> str | None:
        if "local" in s["backends"] and run_local < s["local_slots"]:
            return "local"
        if "colab" in s["backends"] and run_colab < self.trials.colab.settings()["max_sessions"]:
            return "colab"
        return None

    # ------------------------------------------------------------------ reading

    def get(self, sid: str, *, advance: bool = True) -> dict:
        s = self._record(self.path(sid))
        if advance and s["status"] == "running":
            s = self.advance(sid)
        rows = []
        for it in s["items"]:
            tr = self._trial_safe(it["trial"]) if it["trial"] else None
            rows.append({**it, "status": (tr or {}).get("status") or ("failed" if it["error"] else "pending"),
                         "best_val": (tr or {}).get("best_val"), "epochs_done": (tr or {}).get("epochs_done"),
                         "units": (tr or {}).get("colab_units")})  # fmt: skip
        done = sum(1 for r in rows if r["status"] in ENDED)
        units = [r["units"] for r in rows if r["units"] is not None]
        return {**s, "items": rows, "done": done, "total": len(rows), "ranking": self.rank(rows),
                "unranked": self.unranked(rows), "colab_units": round(sum(units), 2) if units else None}  # fmt: skip

    def listing(self, *, advance: bool = True) -> list[dict]:
        out = []
        for f in sorted(self.dir.glob("sw-*/sweep.json"), reverse=True):
            s = _read(f)
            if isinstance(s, dict) and s.get("id") == f.parent.name:
                g = self.get(s["id"], advance=advance)
                out.append({k: g[k] for k in ("id", "title", "created", "status", "done", "total", "backends", "mode", "packages", "data")}
                           | {"best": (g["ranking"] or [{}])[0].get("mean")})  # fmt: skip
        return out

    @staticmethod
    def rank(rows: list[dict]) -> list[dict]:
        """Configurations best first, among the comparable ones (see `groups`)."""
        return Sweeps.groups(rows)[0]

    @staticmethod
    def unranked(rows: list[dict]) -> list[dict]:
        """Configurations left out of the ranking, each with the reason."""
        return Sweeps.groups(rows)[1]

    @staticmethod
    def groups(rows: list[dict]) -> tuple[list[dict], list[dict]]:
        """(ranked, unranked). Group = package + hyperparameters except the seed; value of a seed =
        the best validation score of its trial. Paired t-test of each against the best (seed with seed), Holm.
        Only groups with the same number of successful seeds AND the same epochs are comparable (a mean of
        one lucky seed must not beat a mean of three, and 5 epochs must not be ranked against 50): the
        cohort with the most seeds, then the most groups, is ranked; the others are listed as unranked."""
        groups: dict[str, dict] = {}
        for r in rows:
            if r["status"] != "succeeded" or r["best_val"] is None:
                continue
            hp = {k: v for k, v in r["hparams"].items() if k != "seed"}
            key = json.dumps([r["package"], hp], sort_keys=True)
            g = groups.setdefault(
                key, {"package": r["package"], "hparams": hp, "seeds": {}, "trials": []}
            )
            g["seeds"][r["hparams"].get("seed", 0)] = r["best_val"]
            g["trials"].append(r["trial"])
        if not groups:
            return [], []
        cohorts: dict[tuple, list] = {}
        for g in groups.values():
            cohorts.setdefault((len(g["seeds"]), g["hparams"].get("epochs")), []).append(g)
        pick = max(cohorts, key=lambda c: (c[0], len(cohorts[c]), c[1] or 0))
        out = sorted(cohorts[pick], key=lambda g: -float(np.mean(list(g["seeds"].values()))))
        left = []
        for c, gs in cohorts.items():
            if c != pick:
                left += [{"package": g["package"], "hparams": g["hparams"], "trials": g["trials"], "n": c[0],
                          "mean": float(np.mean(list(g["seeds"].values()))),
                          "reason": f"not comparable with the ranked groups ({pick[0]} seed(s), epochs {pick[1]}): "
                                    f"it has {c[0]} successful seed(s), epochs {c[1]}"} for g in gs]  # fmt: skip
        best = out[0]
        pv: list = []
        diffs: list = []
        for g in out:
            common = sorted(set(g["seeds"]) & set(best["seeds"]))
            if g is best or not common:
                pv.append(None)
                diffs.append(None if g is not best else 0.0)
                continue
            p = stats.paired([g["seeds"][c] for c in common], [best["seeds"][c] for c in common])
            pv.append(p["p"])
            diffs.append(p["diff"])
        adj = stats.holm(pv)
        for i, g in enumerate(out):
            vals = list(g["seeds"].values())
            g.update(rank=i + 1, n=len(vals), mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                     diff=diffs[i], p_adj=adj[i], verdict="best" if i == 0 else stats.verdict(diffs[i], adj[i]))  # fmt: skip
            g["seeds"] = {str(k): v for k, v in g["seeds"].items()}
        return out, left

    # ------------------------------------------------------------------ control

    def cancel(self, sid: str) -> dict:
        with self.lock:
            d = self.path(sid)
            s = self._record(d)
            if s["status"] == "running":
                s["status"], s["finished"] = "cancelled", time.time()
                self._save(d, s)
            errors = []  # one trial that cannot be stopped must not leave the others training
            for it in s["items"]:
                if it["trial"] and self._trial_safe(it["trial"])["status"] not in ENDED:
                    try:
                        self.trials.cancel(it["trial"])
                    except ServiceError as e:
                        errors.append(e)
        if errors:
            raise ServiceError("; ".join(map(str, errors)), error_id=errors[0].error_id)
        return {"cancelled": sid}

    def promote(self, sid: str) -> dict:
        """Write the best configuration into its package (`best_hparams.json`) and give the package the
        weights of that configuration's best trial."""
        with self.lock:
            return self._promote(sid)

    def _promote(self, sid: str) -> dict:
        d = self.path(sid)
        s = self._record(d)
        ranking = self.rank(self._rows(s))
        if not ranking:
            raise ServiceError("no trial of this sweep succeeded yet", error_id="E-PACKAGE-INVALID")
        best = ranking[0]
        pkg = self.ws.path(best["package"], must_exist=True)
        hp = {
            k: v for k, v in best["hparams"].items() if k in ("lr", "wd", "batch", "epochs", "amp")
        }
        vals = {t: self.trials.get(t)["best_val"] for t in best["trials"]}
        top = max(vals, key=lambda t: vals[t])
        self.trials.check_same_design(top)  # before the package gets anything of this sweep
        (pkg / BEST_FILE).write_text(json.dumps({"sweep": sid, "hparams": hp, "mean_val": best["mean"]}, indent=1), encoding="utf-8")  # fmt: skip
        res = self.trials.promote(top, force=False)
        s["promoted"] = {
            "package": best["package"],
            "hparams": hp,
            "trial": top,
            "weights": "copied" if res.get("promoted") else res.get("skipped"),
        }
        self._save(d, s)
        return s["promoted"]

    def _rows(self, s: dict) -> list[dict]:
        rows = []
        for it in s["items"]:
            tr = self._trial_safe(it["trial"]) if it["trial"] else None
            rows.append(
                {
                    **it,
                    "status": (tr or {}).get("status") or "pending",
                    "best_val": (tr or {}).get("best_val"),
                }
            )
        return rows

    def delete(self, sid: str) -> dict:
        import shutil

        d = self.path(sid)
        if self._record(d)["status"] == "running":
            raise ServiceError(f"sweep {sid} is running: cancel it first", error_id="E-JOB-BUSY")
        shutil.rmtree(d)
        return {"deleted": sid}
