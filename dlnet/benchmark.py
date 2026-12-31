"""Benchmark of the user's own network against the baselines of a run (`dlnet benchmark`, v2.19.0).

    <workspace>/benchmarks/<name>/state.json     the scheduler state: the networks, what is planned, which trial is which
    <workspace>/benchmarks/<name>/nets/<id>/     one package per network: `original` is yours (`model.py` = benchmark_wrapper.py
                                                 and your file as `user_model.py`), `b1`... are the baselines of the run
    <workspace>/benchmarks/<name>/benchmark.json|md|tex   the table, written when the benchmark ends and by `export`

There is no second training loop and no second scheduler: every network is a package, every training
an ordinary trial (`trials.py`, the `train.py` of the package with the ONE Trainer of `core.py`, which
is copied into every package so that all networks train with the same code), and the scheduler is
the one of `study.Studies` (resumable, a lost trial goes on from its checkpoint). Differences from a
study: the first stage trains every network at each learning rate of one grid on a tuning seed that
is not an evaluation seed (validation score only), the second stage trains `--seeds` seeds at the
learning rate each network chose. The numbers and words are `benchmark_stats.py`.

The user's file runs only in the trial process. The package keeps a copy of it and its sha256
(config.yaml, arch.user); a resumed benchmark whose file changed since refuses to go on and says so,
so old and new results are never mixed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

from . import benchmark_model as bm
from . import benchmark_stats, core, jsonsafe, sr_start, study, view
from .export import reference_samples
from .service import NAME, ServiceError
from .study_motifs import package_in
from .trials import ENDED, _read, _write

DIR = "benchmarks"
MIN_SEEDS = study.MIN_SEEDS
DEFAULT_SEEDS = 5
TUNE_SEED = 1000  # the seed of the learning-rate search: never one of the evaluation seeds 0..n-1
LR_GRID = (0.0003, 0.001, 0.003)
HP_KEYS = tuple(k for k in study.HP_KEYS if k != "lr")  # the learning rate is decided per network
# files of a baseline a benchmark does not train with: its own core.py takes their place
# (`bm.make_baseline_package`), and a promoted sweep is not the recipe of the design (`bm.SKIP`)
NOT_USED = ("core.py", "view_keep.py", "mlflow_log.py", "bench_measure.py", "best_hparams.json")
KEYED = "baselines_in_key"  # in the state of a benchmark whose key holds the files of its baselines
SAMPLES = "samples"  # folder with what the classical references (<id>.npz) did on every sample
METRIC = "validation score (higher is better)"


def _bad(text: str, error_id: str = "E-ARGS-INVALID") -> ServiceError:
    return ServiceError(text, error_id=error_id)


def _splits_of_references(run: Path) -> dict:
    """`{name: number of splits its stored score is the mean of}` of the references of a run."""
    rows = _read(run / "reference" / "results.json")
    return {r["name"]: r.get("n_splits", 1) for r in rows} if isinstance(rows, list) else {}


def _reference(r: dict, n_splits: int, other_data: bool) -> dict:
    """One classical reference of a leaderboard as a benchmark can use it: its score on the split of
    the packages (the first one), because every network here is trained on that split."""
    if r.get("splits"):
        r = {**r, **r["splits"][0]}
    elif n_splits > 1:
        return {"name": r["name"], "val": None, "test": None,
                "error": f"its stored score is the mean over {n_splits} splits and this benchmark trains on one of "
                "them; the run was made before DLNet 2.19.0, which stores the score of every split: run "
                "`dlnet design` again to compare with it"}  # fmt: skip
    if other_data:
        return {"name": r["name"], "val": None, "test": None,
                "error": "it was scored on another file than the data of this benchmark (the sha256 differs from "
                "the one the design stored): run `dlnet design` on this file to compare with it"}  # fmt: skip
    test = r.get("test")
    return {
        "name": r["name"],
        "val": float(r["val"]),
        "test": test.get("score") if isinstance(test, dict) else test,
    }


def _hold_samples(folder: Path, nets: list[dict], classical: list[dict]) -> None:
    """Keep what each classical reference did on every sample: the run may be gone later."""
    refs = [n for n in nets if n["kind"] == "reference"]
    for n, c in zip(refs, classical, strict=True):
        if c.get("samples") and n["val"] is not None:
            (folder / SAMPLES).mkdir(exist_ok=True)
            core.save_samples(folder / SAMPLES / f"{n['id']}.npz", c["samples"])


def _pictures_of(s: dict, it: dict) -> dict:
    """The pictures an item keeps: the evaluation with seed 0 its own, with one truth and one input for the
    whole benchmark; a benchmark is many trainings, so the others keep none."""
    first = it["phase"] == "eval" and it["seed"] == 0
    return {"shared": f"{DIR}/{s['id']}/{view.FOLDER}"} if first else {"mb": 0}


class Benchmarks(study.Studies):
    REPORT = "benchmark.json"

    def __init__(self, trials):
        super().__init__(trials)
        self.dir = self.ws.root / DIR

    def path(self, name: str) -> Path:
        if not NAME.match(str(name)):
            raise _bad(
                f"{name!r} is not a benchmark name (letters, digits, '.', '_', '-')",
                "E-PATH-REFUSED",
            )
        d = self.dir / name
        if not (d / "state.json").exists():
            raise _bad(f"unknown benchmark {name!r} (see `dlnet benchmark list`)", "E-NOT-FOUND")
        return d

    # ------------------------------------------------------------------ what to compare with

    def baselines(
        self, against: list[str], digests: dict | None = None
    ) -> tuple[list[tuple[Path, dict]], list[dict]]:
        """`([(package, config)], classical references)` of `--against`: each entry is a package
        folder or a run folder of `dlnet design` (its exported packages and its classical references).
        Every package must have the data recipe of the first one: the same split and preprocessing.
        `digests`: the sha256 of the data of this benchmark (`file_digests`); a reference that was
        scored on another file, or whose score on the split of the packages is not stored, has no
        `val` and says why in `error`."""
        if not against:
            raise _bad("--against needs a run folder of `dlnet design` or a package (preset names: "
                       "build them with `dlnet design`, then give its run folder)")  # fmt: skip
        pkgs: list[tuple[Path, dict]] = []
        classical: list[dict] = []
        for a in against:
            p = self.ws.path(a, must_exist=True)
            board = _read(p / "leaderboard.json") if not (p / "config.yaml").exists() else None
            if board is not None:
                for row in board.get("top_k") or []:
                    pkgs.append(
                        self._package(
                            self.ws.path(str(package_in(p, row["name"])), must_exist=True)
                        )
                    )
                made_on = (board.get("replay_info") or {}).get("data_sha256") or {}
                other = any(made_on.get(k, v) != v for k, v in (digests or {}).items())
                averaged, kept = _splits_of_references(p), reference_samples(p)
                for r in board.get("reference") or []:
                    if r.get("val") is not None and all(c["name"] != r["name"] for c in classical):
                        ref = _reference(r, averaged.get(r["name"], 1), other)
                        did = kept.get(r["name"])
                        classical.append({**ref, "samples": did} if did else ref)
            else:
                pkgs.append(self._package(p))
        if not pkgs:
            raise _bad(f"{against} holds no package (a package has config.yaml and train.py; a run folder has leaderboard.json)", "E-PACKAGE-INVALID")  # fmt: skip
        first = pkgs[0][1]
        for p, cfg in pkgs[1:]:
            for k in ("plugin", "task", "data", "split_seed", "in_dim", "out_dim"):
                if cfg.get(k) != first.get(k):
                    raise _bad(f"{self.ws.rel(p)} was designed on another data recipe ({k}: {cfg.get(k)!r} against "
                               f"{first.get(k)!r}): a benchmark compares networks on one split and one preprocessing",
                               "E-PACKAGE-INVALID")  # fmt: skip
        for p, _ in pkgs:
            self._unchanged(p)
        return pkgs, classical

    def _package(self, p: Path) -> tuple[Path, dict]:
        cfg = _read(p / "config.yaml")
        if cfg is None or not (p / "train.py").exists():
            raise _bad(
                f"{self.ws.rel(p)} is not a package (config.yaml and train.py)", "E-PACKAGE-INVALID"
            )
        self._protected(p, "benchmark baselines")
        return p, cfg

    # ------------------------------------------------------------------ start

    def _absolute(self, hp: dict) -> dict:
        """The data flags for a script that runs in another folder: the ground-truth file as a full path."""
        return {**hp, "gt": str(self.ws.path(hp["gt"], must_exist=True))} if hp.get("gt") else hp

    def check(self, models: list[str], against: list[str], data: str, hparams: dict | None = None,
              model_args: list[str] | None = None, sr_base: str | None = None) -> list[dict]:  # fmt: skip
        """The preflight only: build each network of yours and run one forward and backward pass on a
        real batch of `data`. Returns one result per `--model`; raises with what to change."""
        pkgs, _ = self.baselines(against)
        files = [bm.parse_ref(m, self.ws.root) for m in models]
        args = bm.parse_model_args(model_args, [n for _, n in files])
        data_path = self.ws.path(data, must_exist=True)
        from . import importers

        data_path = importers.resolve_path(data_path, workspace=self.ws.root, options=hparams)
        hp = {k: v for k, v in (hparams or {}).items() if k in HP_KEYS and v not in (None, "")}
        base = sr_start.of_benchmark([c for _, c in pkgs], data_path, sr_base, hp)
        out = []
        with tempfile.TemporaryDirectory(prefix="dlnet-bench-check-") as tmp:
            for i, (f, n) in enumerate(files):
                pkg = Path(tmp) / f"m{i}"
                fmap = bm.local_files(f, bm.reserved_names(pkgs[0][0]))
                bm.make_package(pkgs[0][0], pkg, f, n, args[n], f"{f.name}:{n}", fmap, base)
                name = f"{f.name}:{n}"
                res = bm.preflight(pkg, data_path, self._absolute(hp), name=name)
                out.append({"model": name, **res})
        return out

    def start(  # type: ignore[override]
        self, models: list[str], against: list[str], data: str, hparams: dict | None = None,
              seeds: int = DEFAULT_SEEDS, model_args: list[str] | None = None, lr: float | None = None,
              tune: bool = True, grid=LR_GRID, name: str | None = None, slots: int = 1,
              driver: bool = True, min_seeds: int = MIN_SEEDS, sr_base: str | None = None,
              own_base: dict | None = None) -> dict:  # fmt: skip
        """Make the benchmark (or find it, when this call was made before) and start training. A cell of a
        suite may have `min_seeds` = 2: it gets its scores and their spread, and no verdict. `sr_base`: the
        image every super-resolution network starts from (None: the baselines as they are, yours like
        the first one); `own_base`: that of yours alone, as the `base` of a config (a cell of a suite)."""
        if seeds < min_seeds:
            raise _bad(f"a paired test needs at least {min_seeds} seeds, not {seeds}")
        if not models:
            raise _bad(
                "--model FILE.py:Name is needed (print a working file with --template tabular|image|series|hsi)"
            )
        data_path = self.ws.path(data, must_exist=True)
        from . import importers

        data_path = importers.resolve_path(data_path, workspace=self.ws.root, options=hparams)
        data_rel = self.ws.rel(data_path)
        digests = self._digests(data_rel, hparams or {})
        pkgs, classical = self.baselines(against, digests)
        files = [bm.parse_ref(m, self.ws.root) for m in models]
        args = bm.parse_model_args(model_args, [n for _, n in files])
        _ref_pkg, ref_cfg = pkgs[0]
        hp = {k: v for k, v in (hparams or {}).items() if k in HP_KEYS and v not in (None, "")}
        if hp.get("gt"):
            hp["gt"] = self.ws.rel(self.ws.path(hp["gt"], must_exist=True))
        hp["epochs"] = int(hp.get("epochs") or (ref_cfg.get("recipe") or {}).get("epochs") or 100)
        grid = tuple(float(x) for x in grid)
        n_nets = len(files) + len(pkgs)
        searched = n_nets - (len(files) if lr is not None else 0)
        n_trials = n_nets * seeds + searched * len(grid) * (bool(tune) and len(grid) > 1)
        if n_trials > study.MAX_TRIALS:
            raise _bad(f"{n_trials} trainings is more than the limit of {study.MAX_TRIALS}: use fewer --seeds, "
                       "fewer baselines or a smaller --lr-grid", "E-LIMIT")  # fmt: skip
        spec = {"models": [(f.name, n, args[n]) for f, n in files],
                "against": [(self.ws.rel(p), study.package_digest(p, NOT_USED)) for p, c in pkgs],
                "classical": [c["name"] for c in classical], "data": data_rel, "hp": hp, "seeds": seeds,
                "lr": lr, "tune": bool(tune), "grid": grid}  # fmt: skip
        base = sr_start.of_benchmark([c for _, c in pkgs], data_path, sr_base, hp)
        for k, v in (("base", base), ("own_base", own_base)):
            if v is not None:
                spec[k] = v
        # until 2.19.1: the split and the preprocessing of the baselines were not in the key
        first = {**spec, "against": [(self.ws.rel(p), json.dumps(c.get("arch"), sort_keys=True)) for p, c in pkgs]}  # fmt: skip
        key_nosha, first_nosha = study._sha1(spec), study._sha1(first)
        fmaps = [bm.local_files(f, bm.reserved_names(_ref_pkg)) for f, _ in files]
        shas = [bm.digest(m) for m in fmaps]
        key, first_key = (
            hashlib.sha1((k + "".join(shas)).encode()).hexdigest() for k in (key_nosha, first_nosha)
        )
        if not name:
            stem = f"bm-{re.sub(r'[^A-Za-z0-9._-]', '_', files[0][0].stem)[:40]}"
            name = f"{stem}-{key_nosha[:8]}"
            before = _read(self.dir / f"{stem}-{first_nosha[:8]}" / "state.json")
            if before is not None and self._made_against(before, pkgs):
                name = before[
                    "id"
                ]  # a benchmark of 2.19.1 or older of these very baselines goes on
        if not NAME.match(name):
            raise _bad(
                "a benchmark name is 1-100 characters of letters, digits, '.', '_' and '-'",
                "E-PATH-REFUSED",
            )
        d = self.dir / name
        with self.lock:
            old = _read(d / "state.json")
            if old is not None:
                self._same_data(old, digests, "--run-name (MCP: `name`)")
                if KEYED not in old:  # made by 2.19.1 or older
                    if not self._made_against(old, pkgs):
                        raise _bad(f"benchmark {name!r} was made against other baselines, or against these before "
                                   "they changed (split, preprocessing or recipe); its results are kept as they "
                                   "are. Choose another --run-name (MCP: `name`)", "E-EXISTS")  # fmt: skip
                    key = first_key
                self._resume(d, old, key, name, fmaps)
            else:
                self._create(d, name, key, key_nosha, files, fmaps, args, pkgs, classical, data_path, data_rel, hp,
                             seeds, lr, tune, grid, slots, digests, base, own_base)  # fmt: skip
        if driver:
            self._drive(name)
        return self.get(name)

    def _made_against(self, old: dict, pkgs: list) -> bool:
        """True when a benchmark without the data recipe in its key (2.19.1 or older) was made against
        the baselines `pkgs` as they are now: the copies the benchmark keeps say so."""
        nets = [n for n in old["nets"] if n["kind"] == "baseline"]
        copies = self.dir / old["id"] / "nets"
        return [n["source"] for n in nets] == [self.ws.rel(p) for p, _ in pkgs] and all(
            study.package_digest(copies / n["id"], NOT_USED) == study.package_digest(p, NOT_USED)
            for n, (p, _) in zip(nets, pkgs, strict=True)
        )

    def _resume(self, d: Path, old: dict, key: str, name: str, fmaps: list[dict]) -> None:
        if old["key"] != key:
            changed: list[str] = []
            for fmap, net in zip(
                fmaps, [n for n in old["nets"] if n["kind"] == "yours"], strict=False
            ):
                before = (net.get("user") or {}).get("files") or {}
                now = {rel: bm.sha256(p) for rel, p in fmap.items()}
                changed += [
                    f"{rel} (changed)" for rel in now if rel in before and before[rel] != now[rel]
                ]
                changed += [f"{rel} (new)" for rel in now if rel not in before]
                changed += [f"{rel} (removed)" for rel in before if rel not in now]
            why = (
                f"{', '.join(changed)}: your network's files changed since this benchmark started (its "
                "results are those of the old files)"
                if changed
                else "it was made with other settings"
            )
            raise _bad(f"benchmark {name!r}: {why}. Old and new results are never mixed: choose another --run-name "
                       "(MCP: `name`) or remove the folder benchmarks/" + name + " to benchmark the new version", "E-EXISTS")  # fmt: skip
        for n in old[
            "nets"
        ]:  # copies made by 2.19.1 or older train with what a sweep promoted: say so
            best = (_read(d / "nets" / n["id"] / "best_hparams.json") or {}).get("hparams") or {}
            used = {k: best[k] for k in ("wd", "batch") if k in best and k not in old["hparams"]}
            if used:
                n.update(used)
                _write(d / "state.json", old)
        self._retry(d, old)

    def _create(self, d, name, key, key_nosha, files, fmaps, args, pkgs, classical, data_path, data_rel, hp, seeds, lr,
                tune, grid, slots, digests, base=None, own_base=None):  # fmt: skip
        shutil.rmtree(
            d, ignore_errors=True
        )  # a folder without state.json is a build that was cut short
        ref_pkg, ref_cfg = pkgs[0]
        arch = ref_cfg.get("arch") or {}
        one = tune and len(grid) == 1  # one rate is no search: nothing is trained to choose it
        nets: list[dict] = []
        try:
            for i, (f, n) in enumerate(files):
                nid = "original" if i == 0 else f"m{i + 1}"
                pkg = d / "nets" / nid
                user = bm.make_package(ref_pkg, pkg, f, n, args[n], f"{f.name}:{n}", fmaps[i],
                                       base if own_base is None else own_base)  # fmt: skip
                nets.append({"id": nid, "kind": "yours", "name": f"{f.name}:{n}", "package": self.ws.rel(pkg),
                             "sha256": user["sha256"], "args": args[n], "lr": lr, "lr_how": "fixed (--lr)" if lr else None,
                             "wd": hp.get("wd", arch.get("wd")), "batch": hp.get("batch", arch.get("batch")),
                             "user": user})  # fmt: skip
            for i, (src, cfg) in enumerate(pkgs, 1):
                pkg = d / "nets" / f"b{i}"
                bm.make_baseline_package(src, pkg, base)
                a = cfg.get("arch") or {}
                nets.append({"id": f"b{i}", "kind": "baseline", "name": sr_start.renamed(src.name, base), "package": self.ws.rel(pkg),
                             "source": self.ws.rel(src), "lr": None, "lr_how": None,
                             "wd": hp.get("wd", a.get("wd")), "batch": hp.get("batch", a.get("batch")),
                             "recipe_lr": a.get("lr")})  # fmt: skip
            for n in nets:
                if n["kind"] == "yours" and n["lr"] is None and not tune:
                    n["lr"], n["lr_how"] = arch.get("lr"), f"recipe of {pkgs[0][0].name}"
                if n["kind"] == "baseline" and not tune:
                    n["lr"], n["lr_how"] = n.pop("recipe_lr"), "recipe of its design"
                if one and n["lr"] is None:
                    n["lr"], n["lr_how"] = grid[0], "the only rate given"
                n.pop("recipe_lr", None)
                if n["kind"] == "yours":
                    n["preflight"] = bm.preflight(
                        d / "nets" / n["id"], data_path, self._absolute(hp), name=n["name"]
                    )
                m = bm.measure(d / "nets" / n["id"])
                n["params"], n["flops"] = m["params"], m["flops"]
            for i, c in enumerate(classical, 1):
                nets.append({"id": f"r{i}", "kind": "reference", "name": c["name"], "val": c["val"],
                             "test": c["test"], "lr": None, "lr_how": None, "wd": None, "batch": None,
                             **({"error": c["error"]} if "error" in c else {})})  # fmt: skip
            _hold_samples(d, nets, classical)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        items = []
        for n in nets:
            if n["kind"] == "reference":
                continue
            if n["lr"] is None:
                items += [{"variant": n["id"], "seed": TUNE_SEED, "phase": "tune", "lr": g, "trial": None,
                           "error": None, "attempts": 0} for g in grid]  # fmt: skip
            else:
                items += self._eval_items(n["id"], seeds, n["lr"])
        state = {"id": name, "kind": "benchmark", "key": key, KEYED: True, "created": time.time(), "status": "running",
                 "error": None, "finished": None, "plugin": ref_cfg.get("plugin"), "task": ref_cfg.get("task"),
                 "env": self._env(ref_cfg), "package": self.ws.rel(ref_pkg), "data": data_rel, "data_sha256": digests, "hparams": hp, "seeds": list(range(seeds)),
                 "slots": max(1, int(slots)), "epochs": hp["epochs"], "grid": list(grid), "tune": tune and not one,
                 "reference": {"name": ref_pkg.name, "package": self.ws.rel(ref_pkg)}, "nets": nets, "items": items,
                 "lr_note": self._lr_note(tune, grid, lr, nets[0]), "metric": METRIC,
                 **({} if base is None else {"sr_base": base}),
                 "ranked_epochs": None, "original": {"params": nets[0]["params"], "flops": nets[0]["flops"]}}  # fmt: skip
        _write(d / "state.json", state)

    @staticmethod
    def _env(cfg: dict) -> dict:
        """What a reader needs to repeat the table (agent.md 12.2): versions, the split and its recipe."""
        import platform

        import torch

        from . import __version__

        return {"dlnet": __version__, "torch": torch.__version__, "python": platform.python_version(),
                "split_seed": cfg.get("split_seed"), "data_recipe": cfg.get("data")}  # fmt: skip

    @staticmethod
    def _eval_items(net: str, seeds: int, lr: float) -> list[dict]:
        return [{"variant": net, "seed": s, "phase": "eval", "lr": lr, "trial": None, "error": None, "attempts": 0}
                for s in range(seeds)]  # fmt: skip

    @staticmethod
    def _lr_note(tune: bool, grid, lr, yours: dict) -> str:
        grid_txt = ", ".join(f"{g:g}" for g in grid)
        if not tune:
            return (f"no learning-rate search: every baseline used the rate its design searched, yours used "
                    f"{yours['lr']:g} ({yours['lr_how']}).")  # fmt: skip
        if len(grid) == 1:
            mine = grid_txt if lr is None else f"{lr:g}"
            return f"no learning-rate search: yours was trained at {mine} and every baseline at {grid_txt}, the rates given."  # fmt: skip
        base = (f"the same search for every network: each was trained at {grid_txt} on seed {TUNE_SEED} (not one of "
                f"the evaluation seeds, same split, same epochs) and kept the rate with the best validation score; "
                "test took no part.")  # fmt: skip
        if lr is not None:
            return (f"ONE-SIDED: yours was fixed at {lr:g} (--lr) and not searched, while the baselines were searched "
                    f"({grid_txt}, seed {TUNE_SEED}, validation only).")  # fmt: skip
        return base

    # ------------------------------------------------------------------ the scheduler (Studies.advance)

    def _begin(self, d: Path, s: dict, it: dict, hp: dict) -> bool:
        try:
            net = next(n for n in s["nets"] if n["id"] == it["variant"])
            t = self.trials.start(f"{DIR}/{s['id']}/nets/{it['variant']}", s["data"],
                                  {**hp, "seed": it["seed"], "lr": it["lr"]}, view=_pictures_of(s, it),
                                  title=f"{s['id']} - {net['name']} - {it['phase']} seed {it['seed']} lr {it['lr']:g}")  # fmt: skip
        except ServiceError as e:
            it["error"] = str(e)
            return False
        it["trial"] = t["id"]
        return True

    def _val(self, trial_id: str) -> float | None:
        t = self._seen(trial_id)
        if t["status"] != "succeeded":
            return None
        v = ((t.get("final") or {}).get("val") or {}).get("score", t.get("best_val"))
        return None if v is None else float(v)

    def _settle(self, s: dict) -> None:
        """Choose the learning rates, add the evaluation trainings, fail when yours does not train,
        finish when everything is decided."""
        for n in s["nets"]:
            if n["kind"] == "reference" or n["lr"] is not None or n.get("error"):
                continue
            tune = [it for it in s["items"] if it["variant"] == n["id"] and it["phase"] == "tune"]
            if all(
                it["error"] or (it["trial"] and self._seen(it["trial"])["status"] in ENDED)
                for it in tune
            ):
                scores = {it["lr"]: self._val(it["trial"]) if it["trial"] else None for it in tune}
                n["tune"] = {repr(k): v for k, v in scores.items()}  # every digit: `:g` keeps six
                ok = {k: v for k, v in scores.items() if v is not None}
                if not ok:
                    n["error"] = "no learning rate of the grid trained: see the logs of its trials"
                else:
                    best = max(ok, key=lambda k: (ok[k], -k))  # ties: the smaller rate
                    n["lr"] = best
                    n["lr_how"] = f"searched in {', '.join(f'{g:g}' for g in s['grid'])}"
                    s["items"] += self._eval_items(n["id"], len(s["seeds"]), best)
        states = {
            id(it): (self._seen(it["trial"])["status"] if it["trial"] else None)
            for it in s["items"]
        }
        mine = next(n["id"] for n in s["nets"] if n["kind"] == "yours")
        bad = next(
            (
                it
                for it in s["items"]
                if it["variant"] == mine
                and (it["error"] or states[id(it)] == "failed")
                and it["phase"] == "eval"
            ),
            None,
        )
        if bad or next(n for n in s["nets"] if n["id"] == mine).get("error"):
            why = (
                bad and (bad["error"] or self._seen(bad["trial"])["error"])
            ) or "see the logs of its trials"
            for o in s["items"]:
                if o["trial"] and states[id(o)] not in ENDED:
                    self.trials.cancel(o["trial"])
            s.update(status="failed", finished=time.time(),
                     error=f"your network did not train ({why}); there is nothing to compare")  # fmt: skip
            return
        if all(
            n["kind"] == "reference" or n["lr"] is not None or n.get("error") for n in s["nets"]
        ) and all(it["error"] or states[id(it)] in ENDED for it in s["items"]):
            s.update(status="done", finished=time.time())

    # ------------------------------------------------------------------ reading

    def _runs(self, s: dict):
        """The scores of the evaluation seeds only; `decided` counts the learning-rate trainings too."""
        runs, failed, _ = super()._runs(
            {**s, "items": [it for it in s["items"] if it["phase"] == "eval"]}
        )
        decided = sum(
            bool(it["error"] or (it["trial"] and self._seen(it["trial"])["status"] in ENDED))
            for it in s["items"]
        )
        return runs, failed, decided

    def _extras(self, s: dict) -> dict:
        """`{net: {seed: every metric}}` from the trainings, and from `benchmark.json` for one that was deleted."""
        out: dict = {}
        kept: dict | None = None
        for it in s["items"]:
            if it["phase"] != "eval" or not it["trial"]:
                continue
            t = self._seen(it["trial"])
            if t["status"] == "deleted":
                if kept is None:
                    kept = (_read(self.dir / s["id"] / self.REPORT) or {}).get("scores") or {}
                if had := kept.get(it["variant"], {}).get(str(it["seed"])):
                    out.setdefault(it["variant"], {})[it["seed"]] = had
                continue
            fin = t.get("final") or {}
            if t["status"] == "succeeded" and fin:
                out.setdefault(it["variant"], {})[it["seed"]] = {
                    "val": fin.get("val"), "test": fin.get("test"), "per_class": fin.get("per_class"),
                    "sec_per_epoch": t["seconds"] / t["epochs_done"] if t.get("epochs_done") else None}  # fmt: skip
        return out

    def _samples(self, d: Path, s: dict, runs: dict) -> dict:
        """`{net: {seed: (file, when it was written)}}`, the per-sample records of the seeds in `runs`:
        `samples/<trial>.npz` in the folder `d` of the benchmark (a pack), else `samples.npz` of the
        trial. A classical reference has one record for every seed; a training without one is left out."""
        out: dict = {}

        def add(net, seeds, *files):
            hit = next((f for f in files if f.is_file()), None)
            if hit is not None:
                found = (str(hit), hit.stat().st_mtime_ns)
                out.setdefault(net, {}).update(dict.fromkeys(seeds, found))

        for it in s["items"]:
            if it["phase"] == "eval" and it["seed"] in runs.get(it["variant"], {}):
                add(it["variant"], [it["seed"]], d / SAMPLES / f"{it['trial']}.npz",
                    self.ws.root / "trials" / it["trial"] / core.SAMPLES)  # fmt: skip
        for n in s["nets"]:
            if n["kind"] == "reference":
                add(n["id"], s["seeds"], d / SAMPLES / f"{n['id']}.npz")
        return out

    def get(self, name: str) -> dict:
        d = self.path(name)
        s = (
            self.advance(name)
            if (_read(d / "state.json") or {}).get("status") == "running"
            else _read(d / "state.json")
        )
        runs, failed, decided = self._runs(s)
        deleted = self._deleted(s)
        res = self._kept(d, s, deleted) or benchmark_stats.analyze(
            s, runs, failed, self._extras(s), self._samples(d, s, runs)
        )
        for n in s["nets"]:
            for row in res["table"]:
                if row["id"] == n["id"]:
                    row["tune"] = n.get("tune")
        return {**s, "deleted": deleted, "progress": {"decided": decided, "total": len(s["items"])}, "analysis": res}  # fmt: skip

    def export(self, name: str) -> dict:
        d = self.path(name)
        g = self.get(name)
        res = g["analysis"]
        keep = ("id", "status", "error", "created", "finished", "plugin", "task", "package", "data", "hparams",
                "seeds", "epochs", "grid", "tune", "reference", "lr_note", "env", "nets")  # fmt: skip
        report = {**{k: g[k] for k in keep}, "analysis": res, "scores": self._extras(g)}
        (d / self.REPORT).write_text(jsonsafe.dumps(report, indent=2), encoding="utf-8")
        (d / "benchmark.md").write_text(benchmark_stats.markdown(g, res), encoding="utf-8")
        label = f"tab:{re.sub(r'[^A-Za-z0-9]', '', name)}"
        (d / "benchmark.tex").write_text(
            benchmark_stats.latex_table(g, res, label), encoding="utf-8"
        )
        return {k: self.ws.rel(d / f"benchmark.{k}") for k in ("json", "md", "tex")}
