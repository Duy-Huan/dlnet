"""Training Lab tools: train, trials, sweeps, Colab usage, environment, predict. Mixin of `mcp_tools.Service`."""

from __future__ import annotations

import re
from pathlib import Path

from . import benchmark, envsetup, manifest, service, trials
from .service import ServiceError


class LabTools:
    """Training Lab tools: train, trials, sweeps, Colab usage, environment and predict."""

    def tool_train(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        if not (pkg / "train.py").exists():
            raise ServiceError(f"{self.ws.rel(pkg)} has no train.py", error_id="E-PACKAGE-INVALID")
        ns = self._namespace(a)  # checks the data (and ground truth) paths
        if a.get("backend") == "colab" and a.get("confirm_upload") is not True:
            return self._needs_upload_consent(a, a["data"], 1, 1.0)
        hp = {k: a[k] for k in trials.FLAGS if a.get(k) not in (None, "")}
        self._check_hp_epochs(hp)
        t = self.trials.start(
            self.ws.rel(pkg),
            self.ws.rel(Path(ns.data)),
            hp,
            a.get("backend") or "local",
            promote=a.get("promote", True) is not False,
            options={"gpu": a.get("gpu")},
        )
        out = self._wait(self.jobs.get(t["job_id"]), a, progress, cancelled)
        self.trials.get(
            t["id"]
        )  # the weights of a succeeded trial are copied into the package here
        return {**out, "trial": t["id"]}

    def _needs_upload_consent(self, a, data: str, n_trials: int, hours_each: float) -> dict:
        """Colab copies the dataset to Google and spends compute units: say so and do nothing yet."""
        try:
            est = self.colab.estimate(n_trials, hours_each)
        except Exception as e:  # noqa: BLE001 - no login / no colab program: the estimate is only advice
            est = {"units": None, "error": str(e)}
        return {
            "status": "confirmation_required",
            "started": False,
            "uploads": data,
            "estimate": {**est, "trials": n_trials, "hours_each": hours_each},
            "message": f"backend colab uploads {data!r} to Google Colab and spends compute units; nothing was "
                       "started. Ask the person, then call again with confirm_upload=true",
        }  # fmt: skip

    def tool_colab_usage(self, a, progress, cancelled):
        out = self.colab.summary(fresh=bool(a.get("refresh")))
        if out["balance"] is not None:
            self.colab.record(
                {"balance": out["balance"], "rate": out["rate"], "assignments": out["assignments"]}
            )
        if a.get("estimate_trials"):
            out["estimate"] = self.colab.estimate(
                int(a["estimate_trials"]), float(a.get("estimate_hours") or 1.0)
            )
        return out

    def tool_mlflow(self, a, progress, cancelled):
        from . import mlflow_cli

        if a.get("action", "status") == "sync":
            return mlflow_cli.sync(self.ws.root, [str(i) for i in a.get("trials") or []])
        return mlflow_cli.status(self.ws.root)

    def tool_env(self, a, progress, cancelled):
        act = a.get("action", "status")
        if act == "scan":
            return envsetup.scan()
        if act == "plan":
            return envsetup.plan(envsetup.scan())
        return envsetup.status()

    def tool_trials(self, a, progress, cancelled):
        rows = self.trials.listing(int(a.get("limit", 50)), a.get("status"), a.get("package"))
        return {"trials": rows, "count": len(rows)}

    def tool_trial(self, a, progress, cancelled):
        t = self.trials.get(a["trial"])
        t["recent"] = trials.read_metrics(self.trials.path(a["trial"]))["rows"][-5:]
        return t

    def tool_trial_curve(self, a, progress, cancelled):
        return self.trials.metrics(a["trial"], int(a.get("offset", 0)))

    def tool_trial_report(self, a, progress, cancelled):
        from . import report

        return report.build(self.trials, a["trial"])

    def tool_trial_compare(self, a, progress, cancelled):
        from . import report

        data = self.trials.compare(list(a["trials"]))
        return {**data, "markdown": report.compare_markdown(data)}

    def tool_sweep(self, a, progress, cancelled):
        from .sweep import parse_space

        act, sw = a.get("action", "list"), self.sweeps
        if act in ("plan", "start"):
            base = {k: a[k] for k in ("target", "epochs") if a.get(k) not in (None, "")}
            self._check_hp_epochs(base)
            for n in parse_space(a.get("space")).get("epochs", []):
                self._check_epochs(n)
            pk = a.get("packages") or []
            if act == "plan":
                items = sw.plan(
                    pk,
                    a.get("space"),
                    a.get("mode", "grid"),
                    int(a.get("n", 8)),
                    int(a.get("seeds", 1)),
                    base,
                )
                return {"trials": items, "count": len(items)}
            if not a.get("data"):
                raise ServiceError("start needs `data`", error_id="E-ARGS-INVALID")
            backends = a.get("backends") or ["local"]
            if "colab" in backends and a.get("confirm_upload") is not True:
                n = len(sw.plan(pk, a.get("space"), a.get("mode", "grid"), int(a.get("n", 8)),
                                int(a.get("seeds", 1)), base))  # fmt: skip
                each = float(a.get("hours_each", 0.25))
                return self._needs_upload_consent(a, a["data"], n if backends == ["colab"] else -(-n // len(backends)), each)  # fmt: skip
            return sw.start(pk, a["data"], a.get("space"), a.get("mode", "grid"), int(a.get("n", 8)),
                            int(a.get("seeds", 1)), base, a.get("backends") or ["local"], a.get("gpu") or "T4",
                            float(a.get("hours_each", 0.25)), int(a.get("local_slots", 1)),
                            bool(a.get("promote_best")))  # fmt: skip
        if act == "list":
            return {"sweeps": sw.listing()}
        if not a.get("sweep"):
            raise ServiceError(f"{act} needs `sweep`", error_id="E-ARGS-INVALID")
        sid = a["sweep"]
        return {"show": lambda: sw.get(sid), "rank": lambda: self._rank_of(sw.get(sid)),
                "cancel": lambda: sw.cancel(sid), "promote": lambda: sw.promote(sid),
                "delete": lambda: sw.delete(sid)}[act]()  # fmt: skip

    def tool_study(self, a, progress, cancelled):
        from . import study_motifs, study_stats

        act, st = a.get("action", "list"), self.studies
        if act == "list":
            return {"studies": st.listing()}
        if act == "motifs":
            roots = [str(self.ws.path(r, must_exist=True)) for r in a.get("runs") or []] or [
                str(self.ws.root / "runs")
            ]
            res = study_motifs.analyze(
                study_motifs.scan(roots), int(a.get("min_runs", study_motifs.MIN_RUNS))
            )
            folder = self.ws.root / "studies" / "motifs"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "motifs.md").write_text(
                study_motifs.markdown(res, int(a.get("top", 15))), encoding="utf-8"
            )
            (folder / "motifs.tex").write_text(
                study_motifs.latex_table(res, int(a.get("top", 15))), encoding="utf-8"
            )
            return {**res, "markdown": study_motifs.markdown(res, int(a.get("top", 15)))}
        if act in ("plan", "start"):
            hp = {
                k: a[k]
                for k in ("target", "x_key", "y_key", "epochs")
                if a.get(k) not in (None, "")
            }
            self._check_hp_epochs(hp)
            if not a.get("package"):
                raise ServiceError(f"{act} needs `package`", error_id="E-ARGS-INVALID")
            args = (
                a["package"],
                hp,
                int(a.get("seeds", 5)),
                int(a.get("max_variants", 24)),
                a.get("only") or None,
            )
            if act == "plan":
                return st.plan(*args, rank=int(a.get("rank", 1)))
            if not a.get("data"):
                raise ServiceError("start needs `data`", error_id="E-ARGS-INVALID")
            return st.start(
                args[0], a["data"], *args[1:], name=a.get("name"), rank=int(a.get("rank", 1))
            )
        if not a.get("study"):
            raise ServiceError(f"{act} needs `study`", error_id="E-ARGS-INVALID")
        name = a["study"]
        if act == "show":
            g = st.get(name)
            return {**g, "markdown": study_stats.markdown(g["study"], g["analysis"])}
        return {"export": lambda: st.export(name), "cancel": lambda: st.cancel(name)}[act]()

    def _packs_path(self, text, must_exist: bool = False) -> Path:
        """A folder under `packs/` of the workspace: where packs are written and the only place a
        pack is run from (a client cannot write there, so it cannot plant code to be checked)."""
        folder = self.ws.path(text, must_exist=must_exist)
        if (self.ws.root / "packs") not in folder.parents:
            raise ServiceError(
                f"{self.ws.rel(folder)}: a pack lives in a folder under packs/",
                error_id="E-PATH-REFUSED",
            )
        return folder

    def _pack_target(self, target: str) -> str:
        """What `dlnet pack` is given for `target`: the full path of a study, a benchmark or a run
        folder that a client cannot write (the pack runs its packages), or an experiment id. A plain
        name is one of `studies/` or `benchmarks/`, never a folder that happens to be called so."""
        if service.NAME.match(target):
            for kind in ("studies", "benchmarks"):
                if (self.ws.root / kind / target / "state.json").is_file():
                    return str(self.ws.root / kind / target)
            if re.fullmatch(r"E\d{3,}", target):
                return target
        folder = self.ws.path(target, must_exist=True)
        if self.ws.sandbox and not self.ws.write_protected(folder):
            raise ServiceError(
                f"{self.ws.rel(folder)}: pack target must be in a write-protected folder (runs/, studies/, benchmarks/)",
                error_id="E-PATH-REFUSED",
            )
        return str(folder)

    def tool_pack(self, a, progress, cancelled):
        verify = a.get("action", "build") == "verify"
        if verify and not a.get("pack"):
            raise ServiceError("verify needs `pack`", error_id="E-ARGS-INVALID")
        if not verify and not a.get("target"):
            raise ServiceError("build needs `target`", error_id="E-ARGS-INVALID")
        if verify:
            folder = self._packs_path(a["pack"], must_exist=True)
            argv = [
                *service.python(),
                "pack",
                "verify",
                str(folder),
                "--device",
                a.get("device") or "cpu",
                "--report",
                str(folder.with_name(folder.name + ".verify.json")),
            ]
            argv += ["--quick"] if a.get("quick") else []
        else:
            raw_target = str(a["target"])
            target_arg = self._pack_target(raw_target)
            name = Path(raw_target).name
            folder = self._packs_path(a.get("out") or f"packs/{name}")
            argv = [
                *service.python(),
                "pack",
                target_arg,
                "--out",
                str(folder),
                "--workspace",
                str(self.ws.root),
                "--project",
                str(self.ws.path(a.get("project") or ".")),
            ]
            argv += ["--zip"] * bool(a.get("zip")) + ["--with-data"] * bool(a.get("with_data"))
        for d in a.get("data") or []:
            file = self.ws.path(d, must_exist=True)
            # with_data would put a secret in a folder a client can read; of a folder the pack takes the
            # file with the name the project or the run gives, which a client may have chosen
            if any(self.ws.private(f) for f in (file, *(file.iterdir() if file.is_dir() else ()))):
                raise ServiceError(
                    f"{self.ws.rel(file)} is not a data file or a folder of data",
                    error_id="E-PATH-REFUSED",
                )
            argv += ["--data", str(file)]
        job = self.jobs.submit("pack", argv, cwd=self.ws.root, out=folder,
                               title=f"pack {'verify ' if verify else ''}{self.ws.rel(folder)}",
                               extra={"pack": self.ws.rel(folder), "verify": verify})  # fmt: skip
        return self._wait(job, a, progress, cancelled)

    def tool_benchmark(self, a, progress, cancelled):
        from . import benchmark_model, benchmark_stats

        act, bs = a.get("action", "list"), self.benchmarks
        if act == "list":
            from .benchmark_suite import Suites

            return {"benchmarks": bs.listing(), "suites": Suites(bs).listing()}
        if act.startswith("suite_"):
            return self._benchmark_suite(act.removeprefix("suite_"), a, progress, cancelled)
        if act == "template":
            if not a.get("kind"):
                raise ServiceError(
                    "template needs `kind` (tabular, image, series, hsi or hsi-sr)",
                    error_id="E-ARGS-INVALID",
                )
            head = "".join(f"# {x}".rstrip() + "\n" for x in benchmark_model.INTERFACE.splitlines())
            return {"file": head + "\n" + benchmark_model.template(a["kind"])}
        if act in ("check", "start"):
            models = a.get("model") or []
            if not models:
                raise ServiceError(f"{act} needs `model` (FILE.py:Name)", error_id="E-ARGS-INVALID")
            for m in (
                models
            ):  # your file runs with the rights of this server: a client must not have written it
                path = self.ws.path(m.rpartition(":")[0], must_exist=True)
                # the files it imports from its folder run too
                used = list(benchmark.bm.local_files(path).values()) if self.ws.sandbox else []
                for u in used:
                    if not self.ws.write_protected(u):
                        raise ServiceError(
                            f"{self.ws.rel(u)}: this server runs your network's files, so they must be in "
                            "models/ (a folder a client cannot write): put them there yourself, then name "
                            "the file as models/FILE.py:Name",
                            error_id="E-PATH-REFUSED")  # fmt: skip
            if not a.get("against") or not a.get("data"):
                raise ServiceError(f"{act} needs `against` and `data`", error_id="E-ARGS-INVALID")
            if self.ws.sandbox:
                for ag in a["against"]:
                    ap = self.ws.path(ag, must_exist=True)
                    if not self.ws.write_protected(ap):
                        raise ServiceError(
                            f"{self.ws.rel(ap)}: benchmark baselines must be in a write-protected folder (runs/)",
                            error_id="E-PATH-REFUSED",
                        )
            hp = {k: a[k] for k in benchmark.HP_KEYS if a.get(k) not in (None, "")}
            self._check_hp_epochs(hp)
            if act == "check":
                return {"checks": bs.check(models, a["against"], a["data"], hp, a.get("model_arg"),
                                           sr_base=a.get("sr_base"))}  # fmt: skip
            grid = a.get("lr_grid") or benchmark.LR_GRID
            return bs.start(models, a["against"], a["data"], hp, int(a.get("seeds", benchmark.DEFAULT_SEEDS)),
                            a.get("model_arg"), a.get("lr"), a.get("tune", True) is not False, grid, a.get("name"),
                            sr_base=a.get("sr_base"))  # fmt: skip
        if not a.get("benchmark"):
            raise ServiceError(f"{act} needs `benchmark`", error_id="E-ARGS-INVALID")
        name = a["benchmark"]
        if act == "show":
            g = bs.get(name)
            return {**g, "markdown": benchmark_stats.markdown(g, g["analysis"])}
        return {"export": lambda: bs.export(name), "cancel": lambda: bs.cancel(name)}[act]()

    def _benchmark_suite(self, act: str, a: dict, progress, cancelled) -> dict:
        """`suite_*` of `dlnet_benchmark`: check and run are jobs that run `dlnet benchmark suite`."""
        from . import benchmark_suite, benchmark_suite_spec, benchmark_suite_view

        if act == "template":
            return {"file": benchmark_suite_spec.template(a.get("kind") or "hsi-sr")}
        suites = benchmark_suite.Suites(self.benchmarks)
        if not a.get("suite"):
            what = "the suite file" if act in ("check", "run") else "the name of the suite"
            raise ServiceError(f"suite_{act} needs `suite` ({what})", error_id="E-ARGS-INVALID")
        if act == "show":
            return benchmark_suite_view.page(suites.get(a["suite"]), a.get("tables") or "metric")
        if act == "export":
            return suites.export(a["suite"], a.get("tables") or "metric")
        spec = suites.load(a["suite"])
        self._check_epochs(spec["epochs"])
        argv = [*service.python(), "benchmark", "suite", act, str(self.ws.path(a["suite"])), "--workspace", str(self.ws.root)]  # fmt: skip
        job = self.jobs.submit("suite", argv, cwd=self.ws.root, title=f"suite {act} {spec['name']}", extra={"suite": spec["name"]})  # fmt: skip
        return self._wait(job, a, progress, cancelled)

    @staticmethod
    def _rank_of(g: dict) -> dict:
        return {"ranking": g["ranking"], "unranked": g["unranked"]}

    def tool_trial_control(self, a, progress, cancelled):
        act, tid = a["action"], a["trial"]
        if act == "cancel":
            return self.trials.cancel(tid)
        if act == "resume":
            return self.trials.resume(tid)
        if act == "promote":
            return self.trials.promote(tid)
        if act == "delete":
            return self.trials.delete(tid)
        # clone: a Colab trial re-uploads its data and spends compute units, exactly like dlnet_train,
        # so it needs the same consent before anything is uploaded (BUG-321)
        hp = {k: a[k] for k in trials.FLAGS if a.get(k) not in (None, "")}
        self._check_hp_epochs(hp)
        info = self.trials.get(tid)
        if info["backend"] == "colab" and a.get("confirm_upload") is not True:
            return self._needs_upload_consent(a, info["data"], 1, 1.0)
        return self.trials.clone(tid, hp)

    def tool_predict(self, a, progress, cancelled):
        pkg = self._package(a["package"], execute=True)
        if not (pkg / "model.pt").exists():
            raise ServiceError(
                f"{self.ws.rel(pkg)} has no trained weights (model.pt): run dlnet_train first",
                error_id="E-PACKAGE-INVALID",
            )
        manifest.verify(pkg)  # predict.py / model.py / core.py are the ones the export wrote
        data = self.ws.path(a["data"], must_exist=True)
        out = self.ws.path(a["out"]) if a.get("out") else pkg / "predictions.npy"
        if out.suffix not in (".npy", ".csv") or out == data:
            raise ServiceError(
                f"`out` ({self.ws.rel(out)}) must be a new .npy or .csv file, not the data",
                error_id="E-ARGS-INVALID",
            )
        argv = [
            *service.package_python(),
            str(pkg / "predict.py"),
            "--data",
            str(data),
            "--out",
            str(out),
        ]
        if a.get("device"):
            argv += ["--device", str(a["device"])]
        job = self.jobs.submit("predict", argv, cwd=pkg, out=pkg, title=f"predict {self.ws.rel(pkg)}",
                               extra={"out": self.ws.rel(out)})  # fmt: skip
        return self._wait(job, a, progress, cancelled)
