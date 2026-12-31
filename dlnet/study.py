"""Design studies: take a designed network apart and say, with statistics, what happens (v2.15.0).

`dlnet study ablate` takes a package (or the run folder of `dlnet design`, its top-K package), makes
one package per variant (`study_variants.py`: remove a module, replace it by the plain op of the
same kind and shape, shrink it) and trains the original and every variant for the same number of
epochs, with the recipe (lr, wd, batch), data, split and seeds of the original, as ordinary trials
(`trials.py`: the training loop is `train.py` of the package, nothing new). The numbers, the verdict
and the tables are `study_stats.py`.

    <workspace>/studies/<name>/state.json      the scheduler state: what is planned, which trial is which
    <workspace>/studies/<name>/variants/<id>/  the package of the original (`original`) and of each variant
    <workspace>/studies/<name>/study.json|md|tex   the results, written when the study ends and by `export`

A study is resumable: the name is made from the package, the data and every setting, so the same
command finds its folder and goes on. A trial that was running when the process stopped is resumed
from its checkpoint (`last.pt`), or trained again when it has none; a trial that finished is never
trained twice. A variant that crashes is listed `failed`; when the ORIGINAL does not train the study
stops at once (there is nothing to compare with). An ablation shows what happens when the part is
gone in this network; the texts it writes claim nothing more (`study_stats.notes`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path

from . import jsonsafe, manifest, standalone, study_stats, study_variants
from .project.manifest import file_digests
from .service import NAME, ServiceError
from .sharedlock import Busy, SharedLock
from .study_motifs import package_in
from .trials import ENDED, IGNORE, Trials, _read, _write
from .zoo import core, cost

DIR = "studies"
MIN_SEEDS = study_stats.MIN_SEEDS
DEFAULT_SEEDS = 5
DEFAULT_MAX_VARIANTS = 24
MAX_TRIALS = 400  # trainings one study may ask for (a larger one: fewer seeds or --max-variants)
MAX_ATTEMPTS = 3  # a trial that was lost this many times is given up
# train.py flags a study passes on to every trial (the seed is the study's own, lr / wd / batch only
# when the caller asks: the default is the recipe the design searched, which every package carries)
HP_KEYS = ("target", "x_key", "y_key", "cube_key", "gt_key", "gt", "epochs", "device", "amp", "lr", "wd", "batch")  # fmt: skip
METRIC = "validation score (higher is better)"


def _bad(text: str, error_id: str = "E-ARGS-INVALID") -> ServiceError:
    return ServiceError(text, error_id=error_id)


def deleted_note(g: dict) -> str:
    """A line below the result of `Studies.get` when it comes from the file written at its end."""
    n = len(g["deleted"]) if g["status"] == "done" else 0
    return f"\n{n} of its trainings were deleted: the numbers are those written when it ended." if n else ""  # fmt: skip


def _sha1(doc) -> str:
    return hashlib.sha1(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


def package_digest(pkg: Path, leave: tuple[str, ...] = ()) -> str:
    """One sha256 over everything of a package that decides its training: its code and config.yaml
    (learning rate, split seed, data recipe: the files of its manifest) and the hyperparameters a
    sweep promoted; without the files `leave`."""
    files = {
        n: h
        for n, h in (
            (p.relative_to(pkg).as_posix(), manifest._digest(p)) for p in manifest._files(pkg)
        )
        if n not in leave
    }
    promoted = pkg / "best_hparams.json"
    if promoted.is_file() and promoted.name not in leave:
        files[promoted.name] = hashlib.sha256(promoted.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


class Studies:
    """The studies of a workspace. Like `Sweeps`, `advance()` is the whole scheduler: safe to call
    from anywhere, any number of times, so a CLI, a server or a restarted process picks up the same
    study."""

    REPORT = "study.json"  # the result, written when the study ends

    def __init__(self, trials: Trials):
        self.trials, self.ws = trials, trials.ws
        self.dir = self.ws.root / DIR
        what = "the list of studies and benchmarks"
        self.lock = SharedLock(self.ws.root / "jobs" / ".studies.lock", what)
        self._drivers: dict[str, threading.Thread] = {}
        self.poll = 2.0

    # ------------------------------------------------------------------ the package and the plan

    def source(self, path: str, rank: int = 1) -> tuple[Path, dict]:
        """`(package folder, its config)` of a package, or of the package `rank` of a run folder."""
        p = self.ws.path(path, must_exist=True)
        if not (p / "config.yaml").exists() and (p / "leaderboard.json").exists():
            rows = (_read(p / "leaderboard.json") or {}).get("top_k") or []
            hit = next((r for r in rows if r.get("rank") == rank), None)
            if hit is None:
                raise _bad(
                    f"{self.ws.rel(p)}/leaderboard.json has no package of rank {rank}",
                    "E-PACKAGE-INVALID",
                )
            p = self.ws.path(str(package_in(p, hit["name"])), must_exist=True)
        cfg = _read(p / "config.yaml")
        if cfg is None or not (p / "train.py").exists():
            raise _bad(
                f"{self.ws.rel(p)} is not a package or a run folder (a package has config.yaml and "
                "train.py, a run folder has leaderboard.json)", "E-PACKAGE-INVALID")  # fmt: skip
        if not (cfg.get("arch") or {}).get("spec"):
            raise _bad(
                f"{self.ws.rel(p)} has no zoo spec (arch.spec in config.yaml): only a network made of "
                "zoo modules can be taken apart", "E-PACKAGE-INVALID")  # fmt: skip
        return p, cfg

    def _strict(self) -> bool:
        """False for a person at a terminal, who may use a package of any folder (`any_folder`)."""
        return self.ws.sandbox and not getattr(self.trials, "any_folder", False)

    def _protected(self, p: Path, what: str) -> None:
        """Refuse a package that a client of the server could have written."""
        if self._strict() and not self.ws.write_protected(p):
            raise _bad(
                f"{self.ws.rel(p)}: {what} must be in a write-protected folder (runs/)",
                "E-PATH-REFUSED",
            )

    def _unchanged(self, p: Path) -> None:
        """Refuse a package that was changed after its export."""
        if self._strict() or (p / manifest.NAME).exists():
            manifest.verify(p)

    @staticmethod
    def _epochs(cfg: dict, hparams: dict) -> int:
        return int(hparams.get("epochs") or (cfg.get("recipe") or {}).get("epochs") or 100)

    @staticmethod
    def _cost(cfg: dict, spec) -> dict:
        arch = {**cfg["arch"], "spec": spec}
        inp = arch["input"]
        return cost.estimate(
            core.build_model, arch, cfg["in_dim"], cfg["out_dim"], inp["dims"], kind=inp["kind"]
        )

    def variants(self, cfg: dict, max_variants: int, only) -> list[dict]:
        arch = cfg["arch"]
        vs = study_variants.limit(
            study_variants.variants(arch["spec"], arch["input"]["kind"], arch["input"]["dims"]),
            max_variants, only)  # fmt: skip
        for v in vs:
            c = self._cost(cfg, v["spec"]) if v["status"] == "ok" else {}
            v["params"], v["flops"] = c.get("params"), c.get("flops")
        return vs

    def plan(self, package: str, hparams: dict | None = None, seeds: int = DEFAULT_SEEDS,
             max_variants: int = DEFAULT_MAX_VARIANTS, only=None, rank: int = 1) -> dict:  # fmt: skip
        """What a study would do, without training: the variants (with the reason of those that do not
        build), the seeds and the number of trials."""
        if seeds < MIN_SEEDS:
            raise _bad(f"a paired test needs at least {MIN_SEEDS} seeds, not {seeds}")
        pkg, cfg = self.source(package, rank)
        hp = dict(hparams or {})
        vs = self.variants(cfg, max_variants, only)
        base = self._cost(cfg, cfg["arch"]["spec"])
        n_ok = sum(v["status"] == "ok" for v in vs)
        if (n_ok + 1) * seeds > MAX_TRIALS:
            raise _bad(f"{(n_ok + 1) * seeds} trainings is more than the limit of {MAX_TRIALS}: use fewer "
                       "--seeds, a lower --max-variants, or --only", "E-LIMIT")  # fmt: skip
        ranked = (cfg.get("search_result") or {}).get("epochs_used")
        return {"package": self.ws.rel(pkg), "seeds": list(range(seeds)), "epochs": self._epochs(cfg, hp),
                "ranked_epochs": ranked, "original": {"params": base["params"], "flops": base["flops"]},
                "variants": [{k: v for k, v in x.items() if k != "spec"} for x in vs],
                "trials": (n_ok + 1) * seeds, "min_effect": study_stats.min_effect(seeds, n_ok),
                "weak": study_stats.weak_words(seeds, n_ok)}  # fmt: skip

    # ------------------------------------------------------------------ start / records

    def path(self, name: str) -> Path:
        if not NAME.match(str(name)):
            raise _bad(
                f"{name!r} is not a study name (letters, digits, '.', '_', '-')", "E-PATH-REFUSED"
            )
        d = self.dir / name
        if not (d / "state.json").exists():
            raise _bad(f"unknown study {name!r} (see `dlnet study list`)", "E-NOT-FOUND")
        return d

    def _make_package(self, src: Path, dst: Path, cfg: dict, v: dict | None) -> None:
        """A copy of the package; for a variant its spec, and `model.py` written again from it."""
        shutil.copytree(src, dst, ignore=IGNORE)
        if (dst / manifest.NAME).exists():  # what is sealed below is what was checked
            manifest.verify(dst)
        if v is not None:
            new = json.loads((dst / "config.yaml").read_text(encoding="utf-8"))
            new["arch"].update(spec=v["spec"], flops=v["flops"],
                               study={"variant": v["id"], "change": v["text"]})  # fmt: skip
            new["arch"].pop("params", None)
            (dst / "config.yaml").write_text(jsonsafe.dumps(new, indent=2), encoding="utf-8")
            standalone.convert(dst, log=lambda *_: None)
        manifest.seal(dst)

    def start(self, package: str, data: str, hparams: dict | None = None, seeds: int = DEFAULT_SEEDS,
              max_variants: int = DEFAULT_MAX_VARIANTS, only=None, name: str | None = None, slots: int = 1,
              rank: int = 1, driver: bool = True) -> dict:  # fmt: skip
        """Make the study (or find it, when this call was made before) and start training. Returns
        the study as `get` does."""
        plan = self.plan(package, hparams, seeds, max_variants, only, rank)
        src, cfg = self.source(package, rank)
        self._protected(src, "the package of a study")
        self._unchanged(src)
        data_rel = self.ws.rel(self.ws.path(data, must_exist=True))
        hp = {k: v for k, v in (hparams or {}).items() if k in HP_KEYS and v not in (None, "")}
        hp["epochs"] = plan["epochs"]
        asked = {"spec": core.signature(cfg["arch"]["spec"]), "data": data_rel, "hp": hp, "seeds": seeds,
                 "max": max_variants, "only": sorted(only or [])}  # fmt: skip
        first_key = _sha1(
            asked
        )  # until 2.19.1: of two designs with one spec only the first was seen
        key = _sha1({**asked, "package": self.ws.rel(src), "files": package_digest(src)})
        stem = f"ab-{re.sub(r'[^A-Za-z0-9._-]', '_', src.name)[:60]}"
        if name is None or name == "":
            name = f"{stem}-{key[:8]}"
            before = _read(self.dir / f"{stem}-{first_key[:8]}" / "state.json")
            if before is not None and self._made_of(before, src):
                name = before["id"]  # a study of 2.19.1 or older of this very package goes on
        if not NAME.match(name):
            raise _bad(
                "a study name is 1-100 characters of letters, digits, '.', '_' and '-'",
                "E-PATH-REFUSED",
            )
        d = self.dir / name
        digests = self._digests(data_rel, hp)
        with self.lock:
            old = _read(d / "state.json")
            if old is not None:
                if old["key"] == first_key and not self._made_of(old, src):
                    raise _bad(f"study {name!r} was made of another package, or of {self.ws.rel(src)} before it "
                               "changed; its results are kept as they are. Choose another --name, or leave "
                               "--name out to get a study of this package", "E-EXISTS")  # fmt: skip
                if old["key"] not in (key, first_key):
                    raise _bad(f"study {name!r} was made with other settings: choose another --name, or "
                               "leave --name out to get a study of these settings", "E-EXISTS")  # fmt: skip
                self._same_data(old, digests, "--name")
                self._retry(d, old)
            else:
                self._create(
                    d,
                    name,
                    key,
                    src,
                    cfg,
                    plan,
                    data_rel,
                    hp,
                    seeds,
                    max_variants,
                    only,
                    slots,
                    digests,
                )
        if driver:
            self._drive(name)
        return self.get(name)

    def _made_of(self, old: dict, src: Path) -> bool:
        """True when a study without the package in its key (2.19.1 or older) was made of the package
        `src` as it is now: the copy the study keeps says so."""
        copy = self.dir / old["id"] / "variants" / "original"
        return old["package"] == self.ws.rel(src) and package_digest(copy) == package_digest(src)

    def _digests(self, data_rel: str, hp: dict) -> dict:
        """The sha256 of the data file and of the ground-truth file of a study."""
        gt = hp.get("gt")
        return file_digests(data=self.ws.path(data_rel), gt=self.ws.path(gt) if gt else None)

    @staticmethod
    def _same_data(old: dict, digests: dict, flag: str) -> None:
        """Refuse to go on with (or to show again) results that were made on another version of the data."""
        before = old.get("data_sha256") or {}
        changed = [k for k in digests if k in before and before[k] != digests[k]]
        if changed:
            names = " and ".join(
                old["data"] if k == "data" else old["hparams"]["gt"] for k in changed
            )
            raise _bad(f"{names} changed since {old['id']!r} started (its results are those of the old file). "
                       f"Old and new results are never mixed: choose another {flag}", "E-EXISTS")  # fmt: skip

    def _retry(self, d: Path, s: dict) -> None:
        """The same command after a failure or a cancel, so on purpose: what did not finish is tried
        again (the cause may have passed: a full disk, a busy GPU); what finished is kept. A study
        that is `done` has such trainings too when a variant or a baseline did not train."""
        # the learning rate of a benchmark's network is not searched a second time once it is chosen
        chosen = {n["id"] for n in s.get("nets", []) if n.get("lr") is not None}
        items = [
            it for it in s["items"] if it.get("phase") != "tune" or it["variant"] not in chosen
        ]
        lost = [
            it
            for it in items
            if it["error"] or (it["trial"] and self._seen(it["trial"])["status"] == "failed")
        ]
        if s["status"] not in ("failed", "cancelled") and not (s["status"] == "done" and lost):
            return
        for it in items:
            if it["trial"] and self._seen(it["trial"])["status"] == "failed":
                it.update(trial=None, error=None, attempts=0)
            elif it["error"] or (it["trial"] and s["status"] == "cancelled"):
                it.update(error=None, attempts=0)
        for n in s.get("nets", []):  # a benchmark: "no learning rate of the grid trained"
            if n["kind"] != "reference":
                n.pop("error", None)
        s.update(status="running", error=None, finished=None)
        _write(d / "state.json", s)

    def _create(self, d, name, key, src, cfg, plan, data_rel, hp, seeds, max_variants, only, slots,
                digests):  # fmt: skip
        shutil.rmtree(
            d, ignore_errors=True
        )  # a folder without state.json is a build that was cut short
        vs = self.variants(cfg, max_variants, only)
        (d / "variants").mkdir(parents=True)
        self._make_package(src, d / "variants" / "original", cfg, None)
        for v in vs:
            if v["status"] == "ok":
                self._make_package(src, d / "variants" / v["id"], cfg, v)
        ids = ["original", *(v["id"] for v in vs if v["status"] == "ok")]
        items = [{"variant": i, "seed": s, "trial": None, "error": None, "attempts": 0}
                 for s in range(seeds) for i in ids]  # fmt: skip
        state = {"id": name, "kind": "ablate", "key": key, "created": time.time(), "status": "running",
                 "error": None, "finished": None, "package": plan["package"], "data": data_rel,
                 "data_sha256": digests, "hparams": hp, "seeds": plan["seeds"], "slots": max(1, int(slots)),
                 "epochs": plan["epochs"], "ranked_epochs": plan["ranked_epochs"],
                 "original": plan["original"], "max_variants": max_variants, "only": sorted(only or []),
                 "variants": [{k: v for k, v in x.items() if k != "spec"} for x in vs], "items": items}  # fmt: skip
        _write(d / "state.json", state)

    # ------------------------------------------------------------------ the scheduler

    def _drive(self, name: str) -> None:
        with self.lock:
            t = self._drivers.get(name)
            if t and t.is_alive():
                return

            def loop():
                while True:
                    try:
                        if self.advance(name)["status"] != "running":
                            return
                    except ServiceError:
                        return
                    except Exception as e:  # noqa: BLE001 - say why the study stopped, never die silently
                        self._stop(
                            name, "failed", f"the study driver stopped: {type(e).__name__}: {e}"
                        )
                        return
                    time.sleep(self.poll)

            self._drivers[name] = threading.Thread(target=loop, daemon=True, name=f"study-{name}")
            self._drivers[name].start()

    def _stop(self, name: str, status: str, error: str | None) -> None:
        with self.lock, contextlib.suppress(Exception):
            d = self.path(name)
            s = _read(d / "state.json")
            if s and s["status"] == "running":
                s.update(status=status, error=error, finished=time.time())
                _write(d / "state.json", s)

    def _begin(self, d: Path, s: dict, it: dict, hp: dict) -> bool:
        """Start the trial of one item; False when it cannot start (the item carries the error)."""
        try:
            t = self.trials.start(
                f"{DIR}/{s['id']}/variants/{it['variant']}", s["data"], {**hp, "seed": it["seed"]},
                title=f"{s['id']} - {it['variant']} - seed {it['seed']}", view={"mb": 0})  # fmt: skip
        except ServiceError as e:
            it["error"] = str(e)
            return False
        it["trial"] = t["id"]
        return True

    def advance(self, name: str) -> dict:
        """Start what can start, resume what was lost, notice what ended, finish the study."""
        try:
            with self.lock:
                return self._advance(name)
        except Busy:  # another server moves the studies on right now: what it wrote last
            return _read(self.path(name) / "state.json")

    def _advance(self, name: str) -> dict:
        d = self.path(name)
        s = _read(d / "state.json")
        if s["status"] != "running":
            return s
        hp = {k: v for k, v in s["hparams"].items() if k in HP_KEYS}
        live = 0
        for it in s["items"]:
            if not it["trial"]:
                continue
            t = self._seen(it["trial"])
            if t["status"] not in ENDED:
                live += 1
            elif t["status"] in ("lost", "cancelled", "deleted"):
                it["attempts"] += 1
                if it["attempts"] >= MAX_ATTEMPTS:
                    it["error"] = f"the trial was stopped {it['attempts']} times"
                elif t["status"] != "deleted" and (self.trials.path(it["trial"]) / "last.pt").exists():  # fmt: skip
                    self.trials.resume(it["trial"])
                    live += 1
                else:
                    it["trial"] = None  # no checkpoint: it is trained again from the start
        for it in s["items"]:
            if live >= s["slots"]:
                break
            if not it["trial"] and not it["error"]:
                live += self._begin(d, s, it, hp)
        self._settle(s)
        _write(d / "state.json", s)
        if s["status"] != "running":
            self.export(name)
        return s

    def _settle(self, s: dict) -> None:
        """Fail the study when the original cannot train; finish it when every item is decided."""
        states = {
            id(it): (self._seen(it["trial"])["status"] if it["trial"] else None)
            for it in s["items"]
        }
        for it in s["items"]:
            if it["variant"] == "original" and (it["error"] or states[id(it)] == "failed"):
                why = it["error"] or self._seen(it["trial"])["error"] or "see the log of its trial"
                for o in s["items"]:
                    if o["trial"] and states[id(o)] not in ENDED:
                        self.trials.cancel(o["trial"])
                s.update(status="failed", finished=time.time(),
                         error=f"the original did not train (seed {it['seed']}): {why}; there is nothing to compare with")  # fmt: skip
                return
        if all(it["error"] or states[id(it)] in ENDED for it in s["items"]):
            s.update(status="done", finished=time.time())

    def cancel(self, name: str) -> dict:
        with self.lock:
            d = self.path(name)
            s = _read(d / "state.json")
            if s["status"] == "running":
                s.update(status="cancelled", finished=time.time())
                _write(d / "state.json", s)
                for it in s["items"]:
                    if it["trial"] and self._seen(it["trial"])["status"] not in ENDED:
                        self.trials.cancel(it["trial"])
            return self.get(name)

    # ------------------------------------------------------------------ reading

    def _seen(self, trial_id: str) -> dict:
        """The record of a training. One that was deleted, or cannot be read, is `deleted` with the reason: it
        keeps nobody from the other trainings, studies and benchmarks."""
        try:
            return self.trials.get(trial_id)
        except ServiceError as e:
            gone = e.error_id == "E-NOT-FOUND"
            return {"id": trial_id, "status": "deleted", "error": f"its training {trial_id} was deleted" if gone else str(e)}  # fmt: skip

    def _deleted(self, s: dict) -> list[str]:
        tried = [it["trial"] for it in s["items"] if it["trial"]]
        return [t for t in tried if self._seen(t)["status"] == "deleted"]

    def _kept(self, d: Path, s: dict, deleted: list[str]) -> dict | None:
        """The analysis written when the study ended, for one whose trainings were deleted since."""
        report = _read(d / self.REPORT) if deleted and s["status"] == "done" else None
        return report["analysis"] if report and report["status"] == "done" else None

    def _runs(self, s: dict) -> tuple[dict, dict, int]:
        """`(runs, failed, finished)`: the scores of the trials that succeeded, the reasons of those
        that did not, and how many items are decided."""
        runs: dict = {}
        failed: dict = {}
        decided = 0
        for it in s["items"]:
            t = self._seen(it["trial"]) if it["trial"] else None
            status = t["status"] if t else None
            fin = (t or {}).get("final") or {}
            val = (fin.get("val") or {}).get("score", (t or {}).get("best_val"))
            if status == "succeeded" and val is not None:
                runs.setdefault(it["variant"], {})[it["seed"]] = {
                    "val": float(val),
                    "test": (fin.get("test") or {}).get("score"),
                }
            elif status == "succeeded":
                failed.setdefault(it["variant"], {})[it["seed"]] = (
                    "the training ended without a validation score"
                )
            elif it["error"] or status in ("failed", "deleted"):
                msg = it["error"] or (t or {}).get("error") or "the training failed"
                failed.setdefault(it["variant"], {})[it["seed"]] = msg
            else:
                continue
            decided += 1
        return runs, failed, decided

    def get(self, name: str) -> dict:
        d = self.path(name)
        s = (
            self.advance(name)
            if (_read(d / "state.json") or {}).get("status") == "running"
            else _read(d / "state.json")
        )
        runs, failed, decided = self._runs(s)
        deleted = self._deleted(s)
        res = self._kept(d, s, deleted) or study_stats.analyze(s["variants"], runs, failed, s["seeds"])  # fmt: skip
        return {**s, "deleted": deleted, "progress": {"decided": decided, "total": len(s["items"])}, "study": self._meta(s),
                "analysis": res}  # fmt: skip

    @staticmethod
    def _meta(s: dict) -> dict:
        return {"package": s["package"], "data": s["data"], "epochs": s["epochs"], "ranked_epochs": s["ranked_epochs"],
                "metric": METRIC, "params": s["original"]["params"], "flops": s["original"]["flops"]}  # fmt: skip

    def listing(self) -> list[dict]:
        out = []
        for f in sorted(self.dir.glob("*/state.json"), reverse=True):
            s = _read(f)
            if isinstance(s, dict) and s.get("id") == f.parent.name:
                _, _, decided = self._runs(s)
                out.append({"id": s["id"], "status": s["status"], "package": s["package"], "data": s["data"],
                            "created": s["created"], "decided": decided, "total": len(s["items"])})  # fmt: skip
        return out

    def export(self, name: str) -> dict:
        """Write study.json, study.md and study.tex into the study folder; returns their paths."""
        d = self.path(name)
        g = self.get(name)
        res = g["analysis"]
        keep = ("id", "status", "error", "created", "finished", "package", "data", "hparams", "seeds", "epochs",
                "ranked_epochs", "original", "study")  # fmt: skip
        (d / self.REPORT).write_text(jsonsafe.dumps({**{k: g[k] for k in keep}, "analysis": res}, indent=2), encoding="utf-8")  # fmt: skip
        (d / "study.md").write_text(study_stats.markdown(g["study"], res), encoding="utf-8")
        (d / "study.tex").write_text(study_stats.latex_table(g["study"], res, label=f"tab:{re.sub(r'[^A-Za-z0-9]', '', name)}"), encoding="utf-8")  # fmt: skip
        return {k: self.ws.rel(d / f"study.{k}") for k in ("json", "md", "tex")}
