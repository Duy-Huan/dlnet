"""The tools of the DLNet MCP server (`dlnet serve`).

`Service.call(name, arguments, progress, cancelled)` runs one tool and returns a JSON-able dict;
problems the caller can fix raise `ServiceError` (reported as a tool error, `isError: true`, so
the model can correct itself: MCP 2025-11-25, "input validation errors are tool execution
errors"). Tool definitions (`TOOLS`) carry JSON Schema 2020-12 input schemas and the standard
annotations (readOnlyHint, destructiveHint, idempotentHint, openWorldHint).

Typical session of an AI client:
    dlnet_info -> dlnet_files -> dlnet_profile -> (dlnet_zoo, dlnet_check_spec: write own specs)
    -> dlnet_design (extra_specs / papers) -> dlnet_job (poll) -> dlnet_leaderboard
    -> dlnet_read_file (report.md, model.py) -> dlnet_train -> dlnet_predict -> dlnet_archive
"""

from __future__ import annotations

import io
import json
import os
import secrets
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from . import service, trials
from .gitops import guard
from .mcp_schema import (  # noqa: F401 - the declarative half lives in mcp_schema; names kept for callers
    DIAGRAM_LIMIT,
    INSTRUCTIONS,
    MAX_EPOCHS,
    OUTPUTS,
    PROMPTS,
    RESOURCE_FILES,
    SR_OPTIONS,
    SR_SENSORS,
    TOOLS,
    prompt_text,
)
from .mcp_tools_example import ExampleTools
from .mcp_tools_exp import ExpTools
from .mcp_tools_explore import ExploreTools
from .mcp_tools_files import FileTools, _open  # noqa: F401 - _open: tests patch it on mcp_tools_files
from .mcp_tools_lab import LabTools
from .mcp_tools_skills import SkillTools
from .mcp_tools_toolbox import ToolboxTools
from .mcp_util import _bound, _budget, _pm, _seconds  # noqa: F401 - names kept for callers
from .netutil import (  # noqa: F401 - the SSRF-safe opener lives in netutil; names kept for callers
    _fetch_opener,
    _HttpsOnlyRedirect,
    _PublicHTTPSConnection,
    _PublicHTTPSHandler,
)
from .service import ServiceError


class Service(FileTools, LabTools, ExploreTools, SkillTools, ExampleTools, ExpTools, ToolboxTools):
    """Workspace + jobs + the tool handlers. One instance per server."""

    def __init__(self, workspace=None, sandbox: bool = True, max_jobs: int = 1, default_wait: float = 45.0,
                 max_budget: str = "12h", allow_fetch: bool = False, base_url: str | None = None):  # fmt: skip
        self._root = workspace or os.environ.get("DLNET_WORKSPACE") or "dlnet-workspace"
        self.sandbox, self.max_jobs = sandbox, max_jobs
        self.default_wait, self.allow_fetch, self.base_url = default_wait, allow_fetch, base_url
        self.max_budget = max_budget
        self.max_seconds = _seconds(max_budget)
        # the epoch limit: the server's own when it is given in epochs, else a fixed ceiling (an epoch
        # budget has no wall clock, so a wall-clock limit alone would not bound it)
        value, mode = _budget(max_budget)
        self.max_epochs = int(value) if mode == "work" else MAX_EPOCHS
        self._ws: service.Workspace | None = None
        self._jobs: service.Jobs | None = None
        self._trials = None
        self._sweeps = None
        self._studies = None
        self._benchmarks = None
        self._colab = None
        self._lock = threading.Lock()  # workspace / jobs creation
        self._torch = threading.Lock()  # one in-process torch tool at a time
        self.started = time.time()

    # the workspace is created on first use
    @property
    def ws(self) -> service.Workspace:
        with self._lock:
            if self._ws is None:
                self._ws = service.Workspace(self._root, self.sandbox)
            return self._ws

    @property
    def jobs(self) -> service.Jobs:
        ws = self.ws
        with self._lock:
            if self._jobs is None:
                self._jobs = service.Jobs(ws, self.max_jobs)
            return self._jobs

    @property
    def colab(self):
        from .colab import ColabService

        root = self.ws.root
        with self._lock:
            if self._colab is None:
                self._colab = ColabService(root)
            return self._colab

    @property
    def trials(self):
        from .trials import Trials

        ws, jobs, colab = self.ws, self.jobs, self.colab
        with self._lock:
            if self._trials is None:
                self._trials = Trials(ws, jobs, colab)
            return self._trials

    @property
    def sweeps(self):
        from .sweep import Sweeps

        tr = self.trials
        with self._lock:
            if self._sweeps is None:
                self._sweeps = Sweeps(tr)
            return self._sweeps

    @property
    def studies(self):
        from .study import Studies

        tr = self.trials
        with self._lock:
            if self._studies is None:
                self._studies = Studies(tr)
            return self._studies

    @property
    def benchmarks(self):
        from .benchmark import Benchmarks

        tr = self.trials
        with self._lock:
            if self._benchmarks is None:
                self._benchmarks = Benchmarks(tr)
            return self._benchmarks

    def close(self) -> None:
        if self._colab is not None:
            self._colab.close()
        if self._jobs is not None:
            self._jobs.shutdown()

    # ------------------------------------------------------------------ dispatch

    def call(
        self, name: str, a: dict, progress=None, cancelled=None, caller: str | None = None
    ) -> dict:
        fn = (
            getattr(self, "tool_" + name.removeprefix("dlnet_"), None)
            if name.startswith("dlnet_")
            else None
        )
        if fn is None:
            raise KeyError(name)
        if not isinstance(a, dict):
            raise ServiceError("arguments must be an object", error_id="E-ARGS-INVALID")
        spec = next(t for t in TOOLS if t["name"] == name)["inputSchema"]
        unknown = sorted(set(a) - set(spec["properties"]))
        if unknown:
            raise ServiceError(
                f"unknown argument(s) {unknown}; {name} takes {sorted(spec['properties'])}",
                error_id="E-ARGS-INVALID",
            )
        missing = [k for k in spec["required"] if a.get(k) in (None, "")]
        if missing:
            raise ServiceError(f"missing required argument(s) {missing}", error_id="E-ARGS-INVALID")
        self._progress, self._cancelled = progress, cancelled
        with guard.acting_as(caller):  # who calls, not this process's environment, decides
            return fn(a, progress or (lambda *_: None), cancelled or (lambda: False))

    # ------------------------------------------------------------------ small tools

    # ------------------------------------------------------------------ in-process analysis

    def _namespace(self, a: dict):
        data = self.ws.path(a["data"], must_exist=True)
        gt = self.ws.path(a["gt"], must_exist=True) if a.get("gt") else None
        sr = {k: a[k] for k in SR_OPTIONS if a.get(k) not in (None, "")}
        for k in (
            "wavelengths",
            "msi_response",
        ):  # files; a response can also be the name of a sensor
            if k in sr and not (k == "msi_response" and sr[k] in SR_SENSORS):
                sr[k] = str(self.ws.path(sr[k], must_exist=True))
        parts = self.ws.path(a["split_file"], must_exist=True) if a.get("split_file") else None
        return types.SimpleNamespace(
            data=str(data), seed=int(a.get("seed", 0)), x_key=a.get("x_key"), y_key=a.get("y_key"),
            task=a.get("task", "auto"), target=a.get("target"), gt=str(gt) if gt else None,
            cube_key=a.get("cube_key"), gt_key=a.get("gt_key"), split=a.get("split", "auto"), frac=None,
            patch=int(a.get("patch", 9)), pca=int(a.get("pca", 30)), block_size=16,
            train_per_class=a.get("train_per_class"), val_per_class=a.get("val_per_class"),
            small_classes=a.get("small_classes") or "keep-train", split_file=str(parts) if parts else None,
            scale=int(a.get("scale", 2)), sr_patch=int(a.get("sr_patch", 32)), degrade=a.get("degrade", "bicubic"),
            **sr,
        )  # fmt: skip

    def _prepare(self, a: dict):
        from . import plugins

        ns = self._namespace(a)
        from . import importers

        ns.plugin = a.get("plugin") or "auto"  # a folder is read for the plugin that was asked for
        importers.resolve_args(ns, workspace=self.ws.root, allow_slow=False)
        try:
            p = plugins.get_plugin(a["plugin"]) if a.get("plugin") else plugins.route(ns.data)
        except (KeyError, ValueError, SystemExit) as e:
            raise ServiceError(f"plugin: {e}", error_id="E-ARGS-INVALID") from e
        with redirect_stdout(io.StringIO()):
            data = p.prepare(ns)
            prof = p.profile(data)
        card = {"n_train": prof.get("n_train")}
        if data.get("kind") in ("image", "segmentation") and data["Xtr"].dim() == 4:
            from .datacard import image_card

            card = image_card(data)
        return p, data, prof, card

    def tool_profile(self, a, progress, cancelled):
        with self._torch:
            p, data, prof, card = self._prepare(a)
        return {"plugin": p.name, "profile": _bound(prof), "data_card": _bound(card),
                "warnings": list(data.get("warnings") or [])}  # fmt: skip

    def tool_candidates(self, a, progress, cancelled):
        from . import advisor, seeds

        with self._torch:
            p, data, prof, card = self._prepare(a)
            with redirect_stdout(io.StringIO()):
                cands = p.generate(prof, int(a.get("per_family", 2)), 0) + p.generate_zoo(
                    data, prof, int(a.get("zoo", 24)), 0, True, 16
                )
                cands, _ = seeds.select(cands, card, 0, a.get("context", ""))
        table = advisor.candidate_table(cands)[: int(a.get("limit", 40))]
        for row, c in zip(table, cands, strict=False):
            row["spec"] = c.get("spec")
        inp = p.zoo_input(data)
        return {"plugin": p.name, "input": {"kind": inp[0], "dims": list(inp[1])} if inp else None,
                "data_card": card, "candidates": table}  # fmt: skip

    def tool_zoo(self, a, progress, cancelled):
        from .advisor import ops_catalogue
        from .zoo import KINDS, OPS

        kind = a.get("kind")
        if kind:
            if kind not in KINDS:
                raise ServiceError(
                    f"kind {kind!r}: one of {list(KINDS)}", error_id="E-ARGS-INVALID"
                )
            rows = ops_catalogue(kind)
        else:
            rows = [{"op": n, "kinds": list(o.kin), "params": o.space, "tags": sorted(o.tags),
                     "source": o.source} for n, o in OPS.items()]  # fmt: skip
        off, lim = max(int(a.get("offset", 0)), 0), max(1, min(int(a.get("limit", 40)), 200))
        more = off + lim < len(rows)
        return {"ops": rows[off : off + lim], "total": len(rows), "offset": off,
                "next_offset": off + lim if more else None, "more": more}  # fmt: skip

    def tool_check_spec(self, a, progress, cancelled):
        from . import zoo

        try:
            with self._torch:
                info = zoo.check(a["spec"], a["kind"], tuple(a["dims"]))
        except (ValueError, KeyError, TypeError) as e:
            return {"valid": False, "error": str(e)}
        out = {
            "valid": True,
            **{k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()},
        }
        if a.get("diagram"):
            from . import diagram

            cfg = {
                "spec": a["spec"],
                "input": {"kind": a["kind"], "dims": list(a["dims"])},
                "head": "none",
            }
            try:
                svg = diagram.svg(cfg)
                if len(svg) > DIAGRAM_LIMIT:
                    out["diagram_truncated"] = True
                    out["diagram_error"] = (f"the diagram is {len(svg):,} characters, over the {DIAGRAM_LIMIT:,} "
                                            "limit: left out (check a smaller spec)")  # fmt: skip
                else:
                    out["diagram_svg"] = svg
            except (ValueError, KeyError, TypeError) as e:
                out["diagram_error"] = str(e)
        return out

    # ------------------------------------------------------------------ jobs

    def _wait(self, job, a, progress, cancelled) -> dict:
        """Wait up to `wait` seconds for the job, reporting progress; then the job's description
        with its result when it has ended."""
        wait = a.get("wait")
        wait = self.default_wait if wait is None else float(wait)
        t0, last = time.time(), None
        while not job.done.is_set() and time.time() - t0 < wait and not cancelled():
            job.done.wait(min(2.0, max(wait - (time.time() - t0), 0.05)))
            tail = self.jobs.log_tail(job, 1)
            line = tail[0] if tail else job.status
            if line != last:
                last = line
            progress(round(time.time() - t0, 1), None, f"[{job.status}] {line}"[:300])
        return self._result(job, int(a.get("log_lines", 20)))

    def _result(self, job, log_lines: int = 20) -> dict:
        d = self.jobs.describe(job, log_lines)
        d["ok"] = job.status == "succeeded" if job.status in service.FINAL else None
        if job.kind.startswith("exp-") and job.status in service.FINAL:
            from . import exp_service

            d["report"] = exp_service.report_of(job)  # a gate that said no still has a report
        if job.status not in service.FINAL:
            d["next"] = (
                f"still {job.status}: call dlnet_job with job_id {job.id!r} (wait up to your tool timeout)"
            )
            return d
        if job.status == "succeeded":
            try:
                d.update(self._outcome(job))
            except (OSError, ValueError, KeyError) as e:
                d["ok"] = False
                d["result_error"] = f"the job ended but its result could not be read: {e}"
        return d

    def _outcome(self, job) -> dict:
        ws = self.ws
        if job.kind == "design":
            return self._board(ws.path(job.out))
        if job.kind == "plan":
            return {"plan": json.loads(ws.path(job.extra["plan"]).read_text(encoding="utf-8"))}
        if job.kind == "train":
            return {"package": job.extra.get("package"), **self._train_result(job)}
        log = (
            (self.jobs.log_path(job).read_text(errors="replace", encoding="utf-8"))
            if self.jobs.log_path(job).exists()
            else ""
        )
        if job.kind == "export":
            p = ws.path(job.extra["export"])
            return {"format": job.extra["format"], "path": ws.rel(p),
                    "bytes": p.stat().st_size if p.exists() else None, **self._link(p)}  # fmt: skip
        if job.kind == "predict":
            p = ws.path(job.extra["out"])
            return {"predictions": ws.rel(p), "bytes": p.stat().st_size if p.exists() else None,
                    **self._link(p)}  # fmt: skip
        if job.kind == "paper":
            return {"output": log[-6000:], "run": job.out}
        if job.kind == "pack":
            folder = ws.path(job.extra["pack"])
            if job.extra["verify"]:
                report = json.loads(
                    folder.with_name(folder.name + ".verify.json").read_text(encoding="utf-8")
                )
                return {"pack": job.extra["pack"], "report": report, "ok": report["ok"]}
            doc = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
            return {
                "pack": job.extra["pack"],
                "kind": doc["kind"],
                "files": sum(1 for p in folder.rglob("*") if p.is_file()),
                **self._link(folder.with_name(folder.name + ".zip")),
            }
        return {}

    def _train_result(self, job) -> dict:
        """val / test / params of a finished training: the result.json that train.py writes into the
        trial's folder (core.report_final), else the closing row of its metrics.jsonl."""
        tid = job.extra.get("trial")
        if not tid:
            return {}
        self.trials.get(tid)  # brings an older package's scores from its log into metrics.jsonl
        d = self.trials.path(tid)
        f = d / "result.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        final = trials.read_metrics(d)["final"] or {}
        return {k: final[k] for k in ("val", "test") if k in final}

    def _link(self, p: Path) -> dict:
        if not self.base_url:
            return {}
        return {"url": f"{self.base_url}/files/{urllib.parse.quote(self.ws.rel(p))}"}

    def _board(self, out: Path) -> dict:
        f = out / "leaderboard.json"
        if not f.exists():
            raise ServiceError(f"{self.ws.rel(out)} has no leaderboard.json: not a finished design run "
                               "(see dlnet_jobs / dlnet_files)", error_id="E-PACKAGE-INVALID")  # fmt: skip
        b = json.loads(f.read_text(encoding="utf-8"))
        keys = (
            "rank",
            "name",
            "origin",
            "params",
            "flops",
            "roles",
            "group",
            "val_mean",
            "val_adjusted",
            "val_std",
            "val_noise",
            "noise_source",
            "n_runs",
            "n_splits",
            "epochs",
            "test",
            "test_std",
            "vs_top1",
            "vs_above",
        )
        top = [{k: r.get(k) for k in keys if k in r} for r in b.get("top_k", [])]
        for r in top:
            if (r.get("n_runs") or 0) <= 1:  # one run has no spread: "0" would pass for exact
                r["val_std"] = r["test_std"] = None
                r["single_run"] = True
        for r in top:
            if r.get("name") and (out / r["name"]).is_dir():
                r["package"] = self.ws.rel(out / r["name"])
        md = out / "leaderboard.md"
        return {"run": self.ws.rel(out), "task": b.get("task"), "metric": b.get("metric"),
                "verdict": b.get("verdict"), "top_k": top, "reference": b.get("reference"),
                "papers": b.get("papers"), "warnings": b.get("warnings"), "budget": b.get("budget"),
                "leaderboard_md": md.read_text(encoding="utf-8")[:12000] if md.exists() else None,
                "files": [e["path"] for e in self.ws.listing(self.ws.rel(out), 1, 60)["entries"]]}  # fmt: skip

    def _check_budget(self, budget) -> None:
        """Refuse a design budget over this server's limit. An epoch budget has no wall clock, so it
        is capped in epochs (MAX_EPOCHS, or the server's own epoch limit)."""
        value, mode = _budget(budget)
        if mode == "work":
            self._check_epochs(int(value), budget)
        elif self.max_seconds is not None and value > self.max_seconds:
            raise ServiceError(
                f"budget {budget} is over this server's limit ({self.max_budget})",
                error_id="E-BUDGET-LIMIT",
            )

    def _check_epochs(self, n, label=None) -> None:
        """Refuse an epoch count over the server's limit (`dlnet_train`, trials, sweeps, epoch budgets)."""
        cap = self.max_epochs
        if n > cap:
            raise ServiceError(f"{label or str(n) + ' epochs'} is over this server's limit "
                               f"({cap} epochs; max budget {self.max_budget})", error_id="E-LIMIT")  # fmt: skip

    def _check_hp_epochs(self, hp: dict) -> None:
        if hp.get("epochs") not in (None, ""):
            try:
                n = int(float(hp["epochs"]))
            except (TypeError, ValueError) as e:
                raise ServiceError(
                    f"epochs: {hp['epochs']!r} is not a number", error_id="E-ARGS-INVALID"
                ) from e
            self._check_epochs(n)

    def _design_argv(self, a: dict, cmd: str, out: Path) -> list[str]:
        """`dlnet design` (or `plan`) arguments for the tool arguments `a`."""
        ws = self.ws
        self._check_budget(a.get("budget", "5m"))
        ns = self._namespace(a)
        argv = [*service.python(), cmd, "--data", ns.data, "--out", str(out),
                "--budget", str(a.get("budget", "5m")), "--topk", str(int(a.get("topk", 3)))]  # fmt: skip
        flags = {"objective": "--objective", "goal": "--goal", "context": "--context", "seeds": "--seeds",
                 "target": "--target", "plugin": "--plugin", "device": "--device", "threads": "--threads",
                 "zoo": "--zoo", "evolve": "--evolve", "per_family": "--per-family", "seed": "--seed",
                 "cv_splits": "--cv-splits", "max_params": "--max-params", "rung_score": "--rung-score",
                 "rungs": "--rungs", "dse": "--dse", "task": "--task", "x_key": "--x-key",
                 "y_key": "--y-key", "cube_key": "--cube-key", "gt_key": "--gt-key", "patch": "--patch",
                 "pca": "--pca", "split": "--split", "train_per_class": "--train-per-class",
                 "val_per_class": "--val-per-class", "small_classes": "--small-classes", "scale": "--scale", "sr_patch": "--sr-patch",
                 "degrade": "--degrade"}  # fmt: skip
        for k, flag in flags.items():
            if a.get(k) not in (None, ""):
                argv += [flag, str(a[k])]
        if ns.gt:
            argv += ["--gt", ns.gt]
        for k in (
            SR_OPTIONS
        ):  # after _namespace: files are checked paths; `=` keeps a negative number a value
            if (v := getattr(ns, k, None)) is not None and v is not False:
                flag = "--" + k.replace("_", "-")
                argv.append(flag if v is True else f"{flag}={v}")
        if ns.split_file:
            argv += ["--split-file", ns.split_file]
        if a.get("meta_store"):
            argv += ["--meta-store", str(ws.path(a["meta_store"]))]
        if a.get("papers"):
            argv += ["--papers", *[str(ws.path(p, must_exist=True)) for p in a["papers"]]]
            if a.get("paper_recipe"):
                argv.append("--paper-recipe")
        if a.get("extra_specs"):
            out.parent.mkdir(parents=True, exist_ok=True)
            spec_file = out.parent / f"{out.name}.extra_specs.json"
            spec_file.write_text(json.dumps(a["extra_specs"]), encoding="utf-8")
            argv += ["--extra-specs", str(spec_file)]
        return argv

    def tool_design(self, a, progress, cancelled):
        ws = self.ws
        out = ws.run_dir(a.get("name"))
        try:
            argv = self._design_argv(a, "design", out)
            job = self.jobs.submit(
                "design",
                argv,
                out=out,
                title=f"design {ws.rel(Path(self._namespace(a).data))} ({a.get('budget', '5m')})",
            )
        except BaseException:  # the name was reserved but no job owns it: give it back
            ws.release_run(out)
            raise
        return self._wait(job, a, progress, cancelled)

    def tool_plan(self, a, progress, cancelled):
        ws = self.ws
        a = {k: v for k, v in a.items() if k != "name"}
        tag = f"{time.strftime('%m%d%H%M%S')}-{os.getpid()}-{secrets.token_hex(4)}"
        save = ws.root / "jobs" / f"plan-{tag}.json"
        argv = self._design_argv(a, "plan", ws.root / "runs" / f"_plan-{tag}") + [
            "--save",
            str(save),
        ]
        job = self.jobs.submit(
            "plan", argv, title=f"plan {ws.rel(Path(self._namespace(a).data))} ({a.get('budget', '5m')})",
            extra={"plan": ws.rel(save)},
        )  # fmt: skip
        return self._wait(job, {**a, "wait": a.get("wait", 120)}, progress, cancelled)

    def tool_job(self, a, progress, cancelled):
        job = self.jobs.get(a["job_id"])
        out = self._wait(job, {**a, "wait": a.get("wait", 0)}, progress, cancelled)
        if a.get("offset") is not None:
            out["log_page"] = self.jobs.log_from(job, int(a["offset"]))
        return out

    def tool_jobs(self, a, progress, cancelled):
        return {"jobs": self.jobs.listing(int(a.get("limit", 30)))}

    def tool_cancel(self, a, progress, cancelled):
        return self.jobs.describe(self.jobs.cancel(a["job_id"]), 5)

    def _run_folder(self, name: str) -> Path:
        ws = self.ws
        direct = ws.path(name)
        if (direct / "leaderboard.json").exists() or not service.NAME.match(name):
            return direct
        return ws.root / "runs" / name

    def tool_leaderboard(self, a, progress, cancelled):
        return self._board(self._run_folder(a["run"]))

    def _package(self, p: str, *, execute: bool = False) -> Path:
        pkg = self.ws.path(p, must_exist=True)
        if not (pkg / "config.yaml").exists():
            raise ServiceError(f"{self.ws.rel(pkg)} is not a package (no config.yaml); packages are the "
                               "top<k>_<name> folders of a run, see dlnet_leaderboard", error_id="E-PACKAGE-INVALID")  # fmt: skip
        if execute and self.ws.sandbox and not self.ws.write_protected(pkg):
            raise ServiceError(
                f"{self.ws.rel(pkg)}: packages executed by the server must be in a write-protected folder (runs/)",
                error_id="E-PATH-REFUSED",
            )
        return pkg

    def tool_package(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        cfg = json.loads((pkg / "config.yaml").read_text(encoding="utf-8"))
        report = pkg / "report.md"
        return {"package": self.ws.rel(pkg), "files": sorted(f.name for f in pkg.iterdir()),
                "config": cfg, "trained": (pkg / "model.pt").exists(),
                "report_md": report.read_text(encoding="utf-8")[:8000] if report.exists() else None,
                "model_py": self.ws.rel(pkg / "model.py") if (pkg / "model.py").exists() else None}  # fmt: skip

    # ------------------------------------------------------------------ compare / explain / export

    # ------------------------------------------------------------------ resources
