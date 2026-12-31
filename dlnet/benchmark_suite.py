"""A benchmark over many scenes and conditions (`dlnet benchmark suite`, v2.20.0).

    <workspace>/benchmarks/<suite>/suite.json                 the checked suite file and the state of every cell
    <workspace>/benchmarks/<suite>/given.yaml|json            the file as it was given
    <workspace>/benchmarks/<suite>/scenes/<scene>.npz         a scene that had to be read as signed numbers
    <workspace>/benchmarks/<suite>/cells/<scene>.<condition>/ the baselines and classical references of a cell, laid
                                                              out like a run folder of `dlnet design`, and `result.json`
    <workspace>/benchmarks/<suite>.<scene>.<condition>/       the ordinary benchmark of the cell

A cell (scene x condition) IS a `dlnet benchmark`: its trainings, resume, frozen copy of your file, sha256
of the data, statistics and pack are those of `benchmark.py`. The suite only makes what such a benchmark
needs (`benchmark_suite_baselines.py`), runs the cells one after the other and joins their results
(`benchmark_suite_stats.py`, `benchmark_suite_view.py`). One network is trained per scene and condition; a
network trained on one scene and tested on another is not part of a suite.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import (
    benchmark,
    benchmark_suite_baselines,
    benchmark_suite_source,
    benchmark_suite_spec,
    core,
    export,
    jsonsafe,
    sr_start,
    view,
    view_keep,
)
from . import benchmark_suite_stats as suite_stats
from .cli_util import CliError
from .exp.verdict import MIN_SEEDS as JUDGED_SEEDS
from .project.manifest import file_digests, sha256_file
from .service import ServiceError
from .sharedlock import Busy, SharedLock
from .trials import _read, _write

bad = benchmark_suite_spec.bad
STATE = "suite.json"
RESULT = "result.json"
SKIP_METRICS = ("score",)  # the metric that decides, under its own name already
FAILURES = (CliError, ValueError, RuntimeError, OSError)  # ServiceError is a ValueError


def cells_of(spec: dict) -> list[tuple[dict, str, str]]:
    """`(scene, condition, name)` of every cell, scene by scene."""
    return [(s, c, f"{s['name']}.{c}") for s in spec["scenes"] for c in spec["conditions"]]


def signed(path: Path, key: str | None, out: Path) -> None:
    """The scene with its unsigned 16-bit cube read as signed numbers, every other array as it is: some
    files (KSC) store small negative reflectances as 65535 for -1, 65534 for -2..."""
    import numpy as np

    from .hsi_sr_data import _arrays

    arrays = _arrays(str(path))
    cubes = [k for k, v in arrays.items() if v.ndim in (3, 4)]
    name = key or (cubes[0] if len(cubes) == 1 else None)
    if name not in arrays:
        raise ValueError(f"dtype int16: {path.name} has the arrays {sorted(arrays)}: name the cube with cube_key")  # fmt: skip
    cube = arrays[name]
    if cube.dtype not in (np.uint16, np.int16):
        raise ValueError(f"dtype int16 reads unsigned 16-bit numbers as signed; {name} of {path.name} holds "
                         f"{cube.dtype}: leave dtype out")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{out.name}")
    with open(part, "wb") as f:
        np.savez(f, **{**arrays, name: cube.astype(np.int16)})  # type: ignore[arg-type]
    part.replace(out)


class Suites:
    def __init__(self, bench: benchmark.Benchmarks, say=lambda line: None):
        self.bench, self.ws, self.say = bench, bench.ws, say
        self.dir = bench.dir

    def path(self, name: str) -> Path:
        benchmark_suite_spec._named([str(name)], "suite")
        d = self.dir / name
        if not (d / STATE).exists():
            raise bad(f"unknown suite {name!r} (see `dlnet benchmark suite list`)", "E-NOT-FOUND")
        return d

    def listing(self) -> list[dict]:
        out = []
        for f in sorted(self.dir.glob(f"*/{STATE}"), reverse=True):
            s = _read(f)
            if isinstance(s, dict) and s.get("id") == f.parent.name:
                got = [c["status"] for c in s["cells"].values()]
                out.append({"id": s["id"], "plugin": s["spec"]["plugin"], "created": s["created"],
                            "scenes": len(s["spec"]["scenes"]), "conditions": len(s["spec"]["conditions"]),
                            "done": got.count("done"), "failed": got.count("failed"), "total": len(got)})  # fmt: skip
        return out

    # ------------------------------------------------------------------ the data and packages of a cell

    def _digests(self, scene: dict) -> dict:
        return file_digests(data=self.ws.path(scene["file"], must_exist=True),
                            gt=self.ws.path(scene["gt"], must_exist=True) if scene.get("gt") else None)  # fmt: skip

    def _data(self, scene: dict, folder: Path) -> Path:
        """The file the trainings of a scene read: the user's, or its signed copy in `folder`."""
        path = self.ws.path(scene["file"], must_exist=True)
        if not scene.get("dtype"):
            return path
        out = folder / "scenes" / f"{scene['name']}.npz"
        source = out.with_suffix(".json")
        made_of = {"file": scene["file"], "cube_key": scene.get("cube_key"), "sha256": sha256_file(path)}  # fmt: skip
        if not out.exists() or _read(source) != made_of:
            signed(path, scene.get("cube_key"), out)
            _write(source, made_of)
        return out

    def _prepare(self, spec: dict, scene: dict, condition: str, path: Path):
        """`(plugin, data)` as `dlnet design` prepares them for this scene and these options."""
        from . import plugins
        from .design_run import prepare_data

        plugin = plugins.get_plugin(spec["plugin"])
        args = benchmark_suite_spec.arguments(spec, scene, condition, path, self.ws)
        with contextlib.redirect_stdout(sys.stderr):  # stdout is the report (or its JSON)
            return plugin, prepare_data(plugin, args)

    def _build(self, spec: dict, scene: dict, condition: str, path: Path, out: Path, references: bool) -> dict:  # fmt: skip
        """The run folder `out` of a cell: one package per baseline and, with `references`, the scores of
        the classical references of the plugin. Returns what the report says about the data."""
        plugin, data = self._prepare(spec, scene, condition, path)
        out.mkdir(parents=True)
        for b in spec["baselines"]:
            benchmark_suite_baselines.write(out / b["name"], b, plugin, data, spec["split_seed"], spec["epochs"])  # fmt: skip
        started, lines = self._starts(spec, plugin, data)
        refs = plugin.reference(data) if references else []
        if references:
            view.start(data, [refs], 0, view_keep.limit())
            view.write(out, data, [], [])
        (out / "reference").mkdir()
        kept = {f"{i}.{sp}": st for i, r in enumerate(refs) for sp, st in (r.get("samples") or {}).items()}  # fmt: skip
        core.save_samples(out / export.REFERENCE_SAMPLES, kept)
        rows = [export._numbers(r) for r in refs]
        (out / "reference" / "results.json").write_text(jsonsafe.dumps(rows, indent=2), encoding="utf-8")  # fmt: skip
        board = {
            "task": data["task"], "metric": data["primary"],
            "top_k": [{"rank": i, "name": b["name"]} for i, b in enumerate(spec["baselines"], 1)],
            "reference": [{"name": r["name"], "val": r["va"]["score"], "test": r["te"]} for r in refs],
            "replay_info": {"data_sha256": file_digests(data=path)},
        }  # fmt: skip
        (out / "leaderboard.json").write_text(jsonsafe.dumps(board, indent=2), encoding="utf-8")
        i = data["info"]
        return {**started, "protocol": lines, "warnings": data.get("warnings") or [],
                "primary": data["primary"], "n": [i["n_train"], i["n_val"], i["n_test"]]}  # fmt: skip

    @staticmethod
    def _starts(spec: dict, plugin, data: dict) -> tuple[dict, list[str]]:
        """`{"base": the start of your networks}` when a network of the cell starts from back-projection, and the
        conditions of the cell with a line that names those networks."""
        lines = list(data.get("conditions") or data.get("protocol") or [])
        rows = {
            b["name"]: benchmark_suite_baselines.start(b, plugin, data) for b in spec["baselines"]
        }
        own = benchmark_suite_baselines.start({}, plugin, data)
        with_it = [n for n, b in rows.items() if b]
        if own:
            with_it.append("your networks that take `base`")
        if not with_it:
            return {}, lines
        used = own or next(b for b in rows.values() if b)
        text = f"Start of the networks: {', '.join(with_it)} add a correction to {sr_start.text(used)}; the others to bicubic interpolation."
        return {"base": own}, [*lines, text]

    def _designs(self, spec: dict, scene: dict, cell: Path) -> list[str]:
        """The packages of `against` that were designed on the data recipe of this cell; a design of another
        condition belongs to another cell."""
        mine = _read(cell / spec["baselines"][0]["name"] / "config.yaml")
        same = lambda cfg: all(cfg.get(k) == mine.get(k) for k in
                               ("plugin", "task", "data", "split_seed", "in_dim", "out_dim"))  # fmt: skip
        out = []
        for a in scene["against"]:
            pkgs, _ = self.bench.baselines([a])
            if all(same(cfg) for _, cfg in pkgs):
                out += [self.ws.rel(p) for p, _ in pkgs]
        return out

    def _hparams(self, spec: dict, scene: dict) -> dict:
        hp = {k: spec[k] for k in ("epochs", "device", "amp", "wd", "batch")}
        hp["cube_key"] = scene.get("cube_key")
        if spec["plugin"] == "hsi":
            hp.update(gt=scene.get("gt"), gt_key=scene.get("gt_key"))
        return {k: v for k, v in hp.items() if v is not None}

    @staticmethod
    def _model_args(spec: dict) -> list[str]:
        return [f"{m['file'].rpartition(':')[2]}:{k}={v!r}" for m in spec["models"] for k, v in m["args"].items()]  # fmt: skip

    # ------------------------------------------------------------------ check

    def check(self, spec: dict) -> dict:
        """Read every scene, build every network of every cell and time a few steps of it; train nothing and
        keep nothing. `{cells: [{cell, nets: [{name, step_s, seconds...}], error}], seconds, problems}`."""
        cells: list[dict] = []
        self._files(spec)  # every file exists and may be run
        with tempfile.TemporaryDirectory(prefix="dlnet-suite-check-") as tmp:
            for scene, condition, name in cells_of(spec):
                self.say(f"{name}: reading the scene, a few steps of every network")
                row: dict = {"cell": name, "nets": [], "error": None}
                cells.append(row)
                try:
                    path = self._data(scene, Path(tmp))
                    row.update(self._build(spec, scene, condition, path, Path(tmp) / name, False))
                    row["nets"] = self._time_nets(spec, scene, path, Path(tmp) / name, row.pop("base", None))  # fmt: skip
                except FAILURES as e:
                    row["error"] = str(e)
        problems = [f"{c['cell']}: {c['error']}" for c in cells if c["error"]]
        used = {n["name"] for c in cells for n in c["nets"]}
        for s in spec["scenes"] if not problems else ():
            problems += [f"scene {s['name']}: {a} was designed on none of the conditions of this suite (other options of "
                         "`dlnet design` or another --seed), so it is in no table" for a in s["against"]
                         if not used & {p.name for p, _ in self.bench.baselines([a])[0]}]  # fmt: skip
        problems += [
            f"{c['cell']}: {n['error']}" for c in cells for n in c["nets"] if n.get("error")
        ]
        total = sum(n.get("seconds") or 0 for c in cells for n in c["nets"])
        trainings = sum(n["trainings"] for c in cells for n in c["nets"])
        return {"suite": spec["name"], "cells": cells, "trainings": trainings, "seconds": total, "problems": problems}  # fmt: skip

    def _time_nets(self, spec: dict, scene: dict, path: Path, cell: Path, base: dict | None = None) -> list[dict]:  # fmt: skip
        hp = self.bench._absolute(self._hparams(spec, scene))
        first = cell / spec["baselines"][0]["name"]
        rates = 0 if spec["lr"] == "recipe" else len(spec["lr"])
        runs = spec["seeds"] + (rates if rates > 1 else 0)  # one rate is no search
        jobs: list[tuple[str, Path, Any]] = []
        files = [benchmark.bm.parse_ref(m["file"], self.ws.root) for m in spec["models"]]
        for m, (f, n) in zip(spec["models"], files, strict=True):
            jobs.append((f"{f.name}:{n}", cell / f"yours-{n}", (f, n, m["args"])))
        jobs += [(b["name"], cell / b["name"], None) for b in spec["baselines"]]
        jobs += [(Path(a).name, self.ws.path(a), None) for a in self._designs(spec, scene, cell)]
        out = []
        for name, pkg, own in jobs:
            row: dict = {"name": name, "trainings": runs, "error": None}
            out.append(row)
            try:
                if own:
                    benchmark.bm.make_package(first, pkg, own[0], own[1], own[2], name, base=base)
                res = benchmark.bm.preflight(pkg, path, hp, name=name, timed=True)
            except ServiceError as e:
                row["error"] = str(e)
                continue
            epoch = res["steps"] * res["step_s"] + res["eval_s"]
            row.update({k: res[k] for k in ("steps", "step_s", "eval_s", "start_s", "warnings")},
                       epoch_s=epoch, seconds=runs * (res["start_s"] + spec["epochs"] * epoch))  # fmt: skip
        return out

    # ------------------------------------------------------------------ run

    def _key(self, spec: dict, scene: dict, condition: str) -> str:
        """What decides the numbers of a cell; the files of your networks and the data are checked by the
        benchmark of the cell (their sha256)."""
        shared = {k: spec[k] for k in spec if k not in ("name", "scenes", "conditions")}
        doc = {**shared, "scene": scene, "condition": spec["conditions"][condition]}
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def freeze(self, file: str) -> tuple[dict, Path]:
        """Read the suite file and keep it, with its state, in `benchmarks/<name>/`; returns `(spec, folder)`.

        More scenes or conditions extend a suite. A cell that has started keeps its settings, its scene
        and the files of your networks: when one of them changed the call is refused and nothing is touched."""
        source = self.ws.path(file, must_exist=True)
        spec = self.load(file)
        d = self.dir / spec["name"]
        if (d / "state.json").exists():
            raise bad(f"{spec['name']!r} is the name of a benchmark already: give the suite another `name`", "E-EXISTS")  # fmt: skip
        files = self._files(spec)
        keys = {name: self._key(spec, s, c) for s, c, name in cells_of(spec)}
        old = _read(d / STATE) or {"id": spec["name"], "created": time.time(), "cells": {}}
        started = [
            n for n in old["cells"] if (self.dir / f"{spec['name']}.{n}" / "state.json").exists()
        ]
        changed = [f"the settings of {n}" for n in started if n in keys and old["cells"][n]["key"] != keys[n]]  # fmt: skip
        seen = {f"scene {s['name']}" for s, _, n in cells_of(spec) if n in started}
        for k, sha in files.items() if started else ():
            before = old.get("files", {}).get(k)
            if before not in (None, sha) and (k in seen or not k.startswith("scene ")):
                changed.append(k)
        if changed:
            raise bad(f"suite {spec['name']!r}: {', '.join(changed)} changed since the training started. Old and new "
                      "results are never mixed: give the changed suite another `name`, or remove the folders "
                      f"benchmarks/{spec['name']} and benchmarks/{spec['name']}.* to start again", "E-EXISTS")  # fmt: skip
        d.mkdir(parents=True, exist_ok=True)
        blank = {"status": "waiting", "error": None}
        cells = {n: {**blank, **old["cells"].get(n, {}), "key": k} for n, k in keys.items()}
        _write(d / STATE, {**old, "spec": spec, "cells": cells, "files": files})
        text = source.read_bytes()
        for f in d.glob("given.*"):
            f.unlink()
        (d / f"given{source.suffix.lower()}").write_bytes(text)
        return spec, d

    def load(self, file: str) -> dict:
        return benchmark_suite_spec.load(self.ws.path(file, must_exist=True))

    def _files(self, spec: dict) -> dict:
        """`{what: sha256}` of the scenes and of your networks (each with the files it imports). A job of
        the server runs your files, so there they must be where a client cannot write."""
        out = {}
        for m in spec["models"]:
            path, _ = benchmark.bm.parse_ref(m["file"], self.ws.root)
            used = benchmark.bm.local_files(path)
            for f in used.values() if self.bench._strict() else ():
                if not self.ws.write_protected(f):
                    raise bad(f"{self.ws.rel(f)}: a suite started by the dashboard or the MCP server runs your network's "
                              "files, so they must be in models/ (a folder a client cannot write): put them there "
                              "and name the file as models/FILE.py:Name", "E-PATH-REFUSED")  # fmt: skip
            out[f"the network {m['file']}"] = benchmark.bm.digest(used)
        for a in (a for s in spec["scenes"] for a in s["against"]):
            self.bench._protected(self.ws.path(a, must_exist=True), "a package of `against`")
        for s in spec["scenes"]:
            out[f"scene {s['name']}"] = hashlib.sha256(json.dumps(self._digests(s), sort_keys=True).encode()).hexdigest()  # fmt: skip
        return out

    def run(self, file: str, jobs: int = 1) -> dict:
        """Train what is not trained yet, cell by cell; returns what `get` returns. A cell that fails is
        reported and the others go on."""
        spec, d = self.freeze(file)
        slots = jobs if core.pick_device(spec["device"]).type == "cpu" else 1
        if slots < jobs:
            self.say("one training at a time: they share the GPU")
        with SharedLock(d / ".run.lock", f"suite {spec['name']!r} (another process runs it)", wait=1.0):  # fmt: skip
            todo = cells_of(spec)
            for i, (scene, condition, name) in enumerate(todo, 1):
                state = _read(d / STATE)
                if state["cells"][name]["status"] == "done":
                    self.say(f"{name} ({i}/{len(todo)}): done before")
                    continue
                self.say(f"{name} ({i}/{len(todo)})")
                self._set(d, name, status="running", error=None)
                try:
                    status, error = self._run_cell(spec, d, scene, condition, name, slots)
                except KeyboardInterrupt:
                    self._set(d, name, status="waiting")
                    raise
                except FAILURES as e:
                    status, error = "failed", str(e)
                self._set(d, name, status=status, error=error)
                if error:
                    self.say(f"{name}: {error}")
        return self.get(spec["name"])

    def _set(self, d: Path, cell: str, **kw) -> None:
        s = _read(d / STATE)
        s["cells"][cell].update(kw)
        _write(d / STATE, s)

    def _run_cell(self, spec, d, scene, condition, name, slots) -> tuple[str, str | None]:
        """`(status, error)` of one cell: its folder, its benchmark, its `result.json`."""
        path, cell = self._data(scene, d), d / "cells" / name
        made_of = {"key": self._key(spec, scene, condition), "data": self._digests(scene)}
        about = _read(cell / "cell.json") or {}
        bench_name = f"{spec['name']}.{name}"
        started = (self.dir / bench_name / "state.json").exists()
        if about.get("made_of") != made_of and not started:
            shutil.rmtree(cell, ignore_errors=True)
            building = cell.with_name(f".{name}")
            shutil.rmtree(building, ignore_errors=True)
            about = self._build(spec, scene, condition, path, building, True)
            about["made_of"] = made_of
            _write(building / "cell.json", about)
            building.rename(cell)
        tune = spec["lr"] != "recipe"
        g = self.bench.start(
            [m["file"] for m in spec["models"]], [self.ws.rel(cell), *self._designs(spec, scene, cell)],
            self.ws.rel(path), self._hparams(spec, scene), spec["seeds"], self._model_args(spec), None, tune,
            spec["lr"] if tune else benchmark.LR_GRID, bench_name, slots, driver=False,
            min_seeds=benchmark_suite_spec.MIN_SEEDS, own_base=about.get("base"),
        )  # fmt: skip
        self._set(d, name, benchmark=bench_name)
        g = self._follow(g, name)
        self.bench.export(bench_name)
        if g["status"] != "done":
            return "failed", g["error"] or f"the benchmark {bench_name} was {g['status']}"
        _write(cell / RESULT, self._result(g, cell, about))
        lost = {r["name"]: str(next(iter(r["failed"].values()))) for r in g["analysis"]["table"] if r["failed"]}  # fmt: skip
        if lost:
            text = "; ".join(f"{n}: {why}" for n, why in lost.items())
            return (
                "incomplete",
                f"some trainings failed ({text}); the same command tries them again",
            )
        return "done", None

    def _follow(self, g: dict, name: str) -> dict:
        last = None
        try:
            while g["status"] == "running":
                if g["progress"] != last:
                    last = g["progress"]
                    self.say(f"{name}: {last['decided']}/{last['total']} trainings decided")
                time.sleep(self.bench.poll)
                g = self.bench.get(g["id"])
        except KeyboardInterrupt:
            self.bench.cancel(g["id"])
            raise
        return g

    # ------------------------------------------------------------------ results

    def _result(self, g: dict, cell: Path, about: dict) -> dict:
        """What the tables need of a finished cell, kept so that they do not depend on the trial folders."""
        refs = {r["name"]: r for r in _read(cell / "reference" / "results.json") or []}
        return {"benchmark": g["id"], "methods": methods_of(self.bench, g, refs), "headline": g["analysis"]["headline"],
                "lr_note": g["lr_note"], "env": {k: v for k, v in g["env"].items() if k != "data_recipe"},
                "data_sha256": g["data_sha256"], "about": about, "device": device_of(self.bench, g)}  # fmt: skip

    @staticmethod
    def _running(d: Path) -> bool:
        """A process holds the lock of the suite; a killed one holds nothing, whatever the state says."""
        try:
            with SharedLock(d / ".run.lock", "suite", wait=0.0):
                return False
        except Busy:
            return True

    def get(self, name: str) -> dict:
        """The suite with everything its report says (`benchmark_suite_view.py` writes it)."""
        d = self.path(name)
        s = _read(d / STATE)
        spec = s["spec"]
        cells = []
        alive = self._running(d)
        for scene, condition, cell in cells_of(spec):
            st = s["cells"][cell]
            if st["status"] == "running" and not alive:
                st = {
                    **st,
                    "status": "waiting",
                    "error": "the run was stopped; the same command goes on",
                }
            res = (
                _read(d / "cells" / cell / RESULT)
                if st["status"] in ("done", "incomplete")
                else None
            )
            cells.append({"cell": cell, "scene": scene["name"], "condition": condition,
                          "status": st["status"], "error": st["error"], "benchmark": st.get("benchmark"),
                          "result": res})  # fmt: skip
        today = benchmark_suite_source.of_suite(self, spec, cells)
        return {"id": name, "created": s["created"], "spec": spec, "cells": cells, "today": today, **summary(cells)}  # fmt: skip

    def export(self, name: str, by: str = "metric") -> dict:
        """The folder `benchmarks/<name>/export/` for a paper: the report, the tables as CSV and LaTeX, the
        numbers as JSON, the suite file, and `provenance.json` (sha256 of the data and of your files, the
        environment). Returns the paths."""
        from . import benchmark_suite_view as view

        g = self.get(name)
        d = self.path(name)
        out = d / "export"
        out.mkdir(exist_ok=True)
        kept = next(d.glob("given.*"))
        texts = {"suite.md": view.markdown(g, by), "suite.csv": view.csv_text(g), "suite.tex": view.latex_text(g, by),
                 "results.json": jsonsafe.dumps(g, indent=1), "provenance.json": jsonsafe.dumps(self._provenance(g), indent=1)}  # fmt: skip
        for file, text in texts.items():
            (out / file).write_text(text, encoding="utf-8")
        copy = out / ("suite_file" + kept.suffix)
        shutil.copyfile(kept, copy)
        return {"folder": self.ws.rel(out), "files": [self.ws.rel(out / f) for f in (*texts, copy.name)]}  # fmt: skip

    def _provenance(self, g: dict) -> dict:
        """Which data, which code, which programs: read from what was trained, not from the files of today."""
        code: dict = {}
        cells: dict = {}
        for c in g["cells"]:
            state = (
                _read(self.dir / (c["benchmark"] or "") / "state.json") if c["benchmark"] else None
            )
            if state is None:
                continue
            for n in state["nets"]:
                if n["kind"] == "yours":
                    code[n["name"]] = {"sha256": n["sha256"], "files": n["user"]["files"], "args": n["args"]}  # fmt: skip
            cells[c["cell"]] = {"benchmark": c["benchmark"], "data": state["data"], "data_sha256": state["data_sha256"],
                                "env": {k: v for k, v in state["env"].items() if k != "data_recipe"},
                                "device": (c["result"] or {}).get("device"),
                                "source": (((c["result"] or {}).get("about") or {}).get("made_of") or {}).get("data")}  # fmt: skip
        return {"suite": g["id"], "your_files": code, "cells": cells}


# ---------------------------------------------------------------------- joining the cells


def methods_of(bench: benchmark.Benchmarks, g: dict, refs: dict) -> list[dict]:
    """The rows of a finished benchmark with every metric; `refs`: `{name: {va, te}}` of the classical references."""
    extras = bench._extras(g)
    rows = {r["id"]: r for r in g["analysis"]["rows"]}
    methods = []
    for t in g["analysis"]["table"]:
        seeds = extras.get(t["id"], {})
        if t["kind"] == "reference":
            r = refs.get(t["name"]) or {}
            per = {"val": [r["va"]] if "va" in r else [], "test": [r["te"]] if "te" in r else []}
        else:
            per = {
                part: [e[part] for e in seeds.values() if e.get(part)] for part in ("val", "test")
            }
        # a benchmark of an older version whose trainings were deleted: the score that decides is what is left
        only = {part: {"score": t[part]} for part in per} if g.get("deleted") and not seeds and t["kind"] != "reference" else None  # fmt: skip
        ran = sorted(seeds) or (t["seeds"] if only else [])
        whole = t["kind"] == "reference" or len(ran) == len(g["seeds"])
        methods.append({
            **{k: t[k] for k in ("id", "name", "kind", "lr", "lr_how", "wd", "batch", "params", "flops", "sec_per_epoch")},
            "complete": whole and bool(per["val"] or only), "seeds": ran,
            **(only or {part: _spreads(per[part]) for part in per}),
            "failed": {str(k): v for k, v in t["failed"].items()}, "versus": _versus(rows.get(t["id"])),
        })  # fmt: skip
    return methods


def device_of(bench: benchmark.Benchmarks, g: dict) -> str | None:
    """The name of the processor or GPU the first training of a benchmark ran on."""
    tid = next((it["trial"] for it in g["items"] if it["trial"]), None)
    fin = (bench._seen(tid).get("final") or {}) if tid else {}
    env = fin.get("env") or {}
    return env.get("gpu") or env.get("device")


def _spreads(rows: list[dict]) -> dict:
    """`{metric: {mean, sd, n}}` over the seeds of one network."""
    import math

    from .benchmark_stats import _spread

    out = {}
    for k in rows[0] if rows else ():
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        if k not in SKIP_METRICS and len(vals) == len(rows):
            out[k] = _spread([float(v) for v in vals])
    out["score"] = _spread([float(r["score"]) for r in rows if r.get("score") is not None])
    return out


def _versus(row: dict | None) -> dict | None:
    """Your first network against this one in a cell. A win or a loss is the verdict of the benchmark and
    needs the paired interval over the samples; without a judgement the outcome is None and `why` says so."""
    if row is None:
        return None
    from . import paired

    side = paired.side(row["val_interval"])
    outcome = None
    if side not in ("no record", "too few units"):
        outcome = {"better": "win", "worse": "loss", "not distinguishable": "tie", "identical scores": "tie"}.get(row["verdict"])  # fmt: skip
    why = None
    if outcome is None:
        why = {"no record": "no record per sample", "too few units": "too few independent samples"}.get(side, row["verdict"])  # fmt: skip
    return {"outcome": outcome, "why": why, "verdict": row["verdict"], "p_adj": row["p_adj"],
            "val": row["val_interval"], "test": row["test_interval"]}  # fmt: skip


def summary(cells: list[dict]) -> dict:
    """What the cells say together. `methods`: every method in table order; `common`: those of every
    finished cell (a package of `against` belongs to its scene), which are ranked; `val` decides, `test`
    is the same for the test scores; `versus` counts the wins, ties and losses of the first network."""
    done = [c for c in cells if c["result"]]
    methods: dict[str, dict] = {}
    for c in done:
        for m in c["result"]["methods"]:
            methods.setdefault(m["name"], {"name": m["name"], "kind": m["kind"], "cells": 0})["cells"] += 1  # fmt: skip
    order = {"yours": 0, "baseline": 1, "reference": 2}
    names = sorted(methods.values(), key=lambda m: order[m["kind"]])  # stable: as in the cells
    common = [m["name"] for m in names if m["cells"] == len(done)]
    out: dict = {"methods": names, "common": common, "done": len(done), "total": len(cells)}
    for part in ("val", "test"):
        scores = {
            (c["scene"], c["condition"]): {
                m["name"]: m[part]["score"]["mean"] if m["complete"] else None
                for m in (c["result"] or {"methods": []})["methods"]
            }
            for c in cells
        }
        out[part] = suite_stats.over_scenes(scores, common)
    out["versus"] = {}
    for m in names[1:]:
        got = [x["versus"] for c in done for x in c["result"]["methods"] if x["name"] == m["name"] and x["versus"]]  # fmt: skip
        by = [v["outcome"] for v in got]
        out["versus"][m["name"]] = {"wins": by.count("win"), "ties": by.count("tie"), "losses": by.count("loss"),
                                    "not_judged": by.count(None), "why": sorted({v["why"] for v in got if v["why"]})}  # fmt: skip
    seeds = max((len(m["seeds"]) for c in done for m in c["result"]["methods"]), default=0)
    out["few_seeds"] = bool(done) and seeds < JUDGED_SEEDS
    return out
