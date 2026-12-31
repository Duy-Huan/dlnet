"""The `dlnet design` pipeline: load, profile, reference, generate, seed selection, search,
evolution, hyperparameters, export. `cli.py` only parses arguments and dispatches here.
"""

from __future__ import annotations

import copy
import functools
import itertools
import time
from dataclasses import dataclass, field
from typing import Any

from . import jsonsafe
from .cli_util import (
    EXIT_BUDGET,
    EXIT_DATA,
    EXIT_NO_CANDIDATE,
    EXIT_USAGE,
    CliError,
    describe_budget,
    log,
    parse_budget_mode,
)

REPLAY_SKIP = frozenset({"cmd", "out", "json", "func", "save_split"})
REPLAY_FILES = (
    "data",
    "gt",
    "meta_store",
    "extra_specs",
    "msi_response",
    "wavelengths",
    "split_file",
)


# called with (plugin, data, profile, path) as soon as a design has read its data: `dlnet start` says what
# was understood before anything is trained, without reading the data a second time
ON_DATA: list = []


def _shown_path(path) -> str:
    """The data path as reports show it: `~/...` for a file under the home folder, so that a report in a
    public repository does not name the user (the shell reads it all the same)."""
    from pathlib import Path

    try:
        return f"~/{Path(path).relative_to(Path.home()).as_posix()}"
    except ValueError:  # somewhere else, or relative to the current folder
        return str(path)


def replay_of(args) -> dict:
    """The settings of this run as plain JSON (`leaderboard.json` -> `replay`): what `dlnet pack`
    needs to run the same design again. Files are named by their file name only (no folders of
    this machine); `out`, `--json` and `--save-split` are not part of a design."""
    import os

    values = {k: v for k, v in vars(args).items() if k not in REPLAY_SKIP}
    for k in REPLAY_FILES:
        if isinstance(values.get(k), str) and values[k]:
            values[k] = os.path.basename(values[k])
    if values.get("papers"):
        values["papers"] = [os.path.basename(p) for p in values["papers"]]
    return values


def parse_budget(s: str) -> float:
    """Seconds for 90s / 5m / 2h / 1h30m / 300; for 400ep a number of training epochs (dlnet/clock.py)."""
    return parse_budget_mode(s)[0]


def _suggest_budget(text: str) -> str:
    """A budget twice as large, in the unit of `text` (for the hint of exit code 5)."""
    value, mode = parse_budget_mode(text)
    return f"{2 * value:g}ep" if mode == "work" else f"{max(60, round(2 * value / 60) * 60) // 60}m"


def prepare_data(plugin, args) -> dict:
    """plugin.prepare, with unreadable or unusable data turned into exit code 3 and a fix hint."""
    from . import plugins

    try:
        with plugins.readable(args.data):
            return plugin.prepare(args)
    except (ValueError, OSError) as e:
        raise CliError(
            f"cannot use {args.data!r}: {e}. {_data_hint(str(e), plugin.name)}",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        ) from None


def _data_hint(msg: str, plugin: str = "tabular") -> str:
    """What to look at next, in the words of the kind of data."""
    m = msg.lower()
    if "object arrays" in m:
        return "Save numbers or text instead of Python objects, e.g. y.astype(str)."
    if plugin in ("hsi", "hsi_sr"):
        return ("A scene is one cube (height, width, bands) and, for a classification, one ground truth "
                "(height, width) of whole numbers, 0 = unlabelled, in .mat, .npz or .npy files.")  # fmt: skip
    if "too few" in m or "0 sample" in m or "empty" in m:
        return ("Need at least about 30 labelled rows for a train/validation/test split; "
                "add data or check the file is not empty.")  # fmt: skip
    if plugin != "tabular":
        return ("Check the arrays in the file: X and y with one row per sample "
                "(`dlnet plugins` lists the formats).")  # fmt: skip
    return ("Check that the file is complete and has a header row, a numeric or categorical "
            "label column, and consistent rows (`dlnet doctor` checks the installation).")  # fmt: skip


def _budget_report(text, mode, budget, wall, threads) -> dict:
    """Where the budget went: seconds and epochs per stage, and the overrun of a seconds budget."""
    from . import clock

    stages = clock.breakdown()
    from . import core

    rep = {"budget": text, "mode": mode, "threads": threads, "device": core.DEVICE, "amp": core.AMP, "wall_seconds": round(wall, 1),
           "epochs_trained": round(clock.epochs(), 1), "stages": stages,
           "env": core.env_info(core.pick_device(core.DEVICE), threads)}  # fmt: skip
    spent = wall if mode == "time" else clock.epochs()
    rep["overrun_pct"] = round(100 * (spent - budget) / budget, 1) if budget else 0.0
    shown = ", ".join(f"{d['stage']} {d['seconds']:.1f}s/{d['epochs']:.0f}ep" for d in stages)
    log(f"[budget] {shown}")
    if rep["overrun_pct"] > 10:
        log(f"[budget] WARNING: spent {spent:.0f} of a {text} budget (+{rep['overrun_pct']}%)")
    return rep


def _seconds_per_epoch(results) -> float:
    """Budget-clock cost of one epoch: 1 in work mode, else the median measured seconds/epoch."""
    from . import clock

    if clock.mode() == "work":
        return 1.0
    xs = [r["trainer"].seconds / r["trainer"].epochs_done for r in results
          if r.get("trainer") is not None and r["trainer"].epochs_done]  # fmt: skip
    return float(sorted(xs)[len(xs) // 2]) if xs else 0.0


def _same_split(a: dict, b: dict) -> bool:
    import torch

    return all(torch.is_tensor(d.get(k)) for d in (a, b) for k in ("Xtr", "Xva", "Xte")) and all(
        torch.equal(a[k], b[k]) for k in ("Xtr", "Xva", "Xte", "ytr", "yva", "yte")
    )


def _build_folds(plugin, args, data, n_cv):
    """[data, extra splits...] and whether the test numbers are optimistic.

    Extra splits (split seed + i) share ONE held-out test set with fold 0 (core.fixed_test): they
    re-split only the train/validation rows, so no test row ever influences selection. A data type
    whose splitter does not support that keeps independent splits and is flagged optimistic. One that
    ignores the seed (a series is split in time order) has one split: it is not counted again (BUG-290)."""
    from . import core

    folds, optimistic = [data], False
    for i in range(1, n_cv):  # preprocessing is refit on each train split
        a = copy.copy(args)
        a.seed = args.seed + i
        used = core.FIXED_TEST_USED
        try:
            with core.fixed_test(args.seed):
                f = plugin.prepare(a)
        except (ValueError, SystemExit) as e:
            log(f"[cv] split {i} skipped: {e}")
            continue
        if _same_split(f, data):
            note = (f"--cv-splits {n_cv} was not used: these data have one split, which does not depend on "
                    "the seed (a series is split in time order); every score is from that split.")  # fmt: skip
            log(f"[cv] {note}")
            data["warnings"] = [*data.get("warnings", []), note]
            break
        if (f["in_dim"], f["out_dim"]) == (data["in_dim"], data["out_dim"]):
            folds.append(f)
            optimistic = optimistic or core.FIXED_TEST_USED == used
    return folds, optimistic


def _warnings(data, chosen, failed) -> list[str]:
    """Plain-language caveats shown at the top of the leaderboard (audit S3, S4, Q2, R9)."""
    out = list(data.get("warnings", []))
    if any(r["n_seeds"] < 2 for r in chosen):
        out.append("Some models were trained only once: their +/- is the sampling error of the "
                   "validation set, not run-to-run noise. A larger --budget repeats the finalists.")  # fmt: skip
    eps = sorted({r["epochs"] for r in chosen})
    if len(eps) > 1:
        out.append(f"The Top-K mixes models trained {eps} epochs (the budget ended before they could be "
                   "trained to the same length); compare scores only within the same epochs.")  # fmt: skip
    if chosen[0]["epochs"] < 12:
        out.append(f"top1 was trained only {chosen[0]['epochs']} epochs: its rank is a rough early "
                   "estimate. Increase --budget, or reduce --zoo / --per-family.")  # fmt: skip
    for r in chosen:
        if r.get("failed_runs"):
            out.append(f"{r['cfg']['family']}: {len(r['failed_runs'])} extra run(s) failed (out of memory, "
                       f"error or divergence) and are not counted: it has {r['n_seeds']} run(s), "
                       "other models may have more (failed_runs in leaderboard.json).")  # fmt: skip
    if len({r["n_seeds"] for r in chosen}) > 1:
        out.append("The Top-K models have different numbers of runs "
                   f"({sorted({r['n_seeds'] for r in chosen})}): compare their means with care.")  # fmt: skip
    if failed:
        msg = f"{len(failed)} candidate(s) failed or diverged and were dropped (failed_candidates)."
        # an exception is a bug or a limit of the machine, not a bad score: name it (BUG-024)
        errors = [f for f in failed if f.get("error") and not f["error"].startswith("non-finite")]
        if errors:
            fams = list(
                dict.fromkeys(
                    str(f.get("candidate") or f.get("family") or "?").split(" (")[0] for f in errors
                )
            )
            msg += (
                f" {len(errors)} of them raised an error, in {', '.join(fams[:8])}"
                f"{' and more' if len(fams) > 8 else ''}; the first error: {errors[0]['error']}"
            )
        out.append(msg)
    return out


def _limits(args) -> list[str]:
    """The size limits of this run as the user wrote them."""
    return [f"--{k.replace('_', '-')} {getattr(args, k)}" for k in ("max_params", "max_flops", "max_vram")
            if getattr(args, k)]  # fmt: skip


def no_candidate_text(args, generated: list) -> str:
    """Why none of the `generated` candidates is left after the size limits (`design` and `plan`)."""
    limits, n = _limits(args), len(generated)
    smallest = min((c.get("params") or 0 for c in generated), default=0)
    return f"no valid candidate: {n} were generated" + (
        f" but none fits {', '.join(limits)} (the smallest has {smallest:,} parameters); loosen the limit"
        if limits and n else "; raise --per-family / --zoo")  # fmt: skip


def _apply_cost_model(plugin, data, cands, args, until=float("inf"), at_least=0):
    """Measure params / FLOPs / VRAM of every candidate; drop the ones over the limits. Fusion and
    diffusion networks are measured on their own packed input: the plugin's `zoo_input` is the one of
    the free grammar, which fusion does not have (BUG-284). After `until` (budget clock) the rest is
    left out, once `at_least` candidates are measured; the families take turns, so none is cut first."""
    from . import clock, search
    from .zoo import cost

    inp = plugin.zoo_input(data)
    max_flops, max_vram = cost.parse_size(args.max_flops), cost.parse_size(args.max_vram)
    max_params = cost.parse_size(args.max_params) or float("inf")
    kept, dropped = [], 0
    place = {id(c): i for i, c in enumerate(cands)}
    for i, c in enumerate(search.interleave(cands) if cands else []):
        if i >= at_least and clock.now() > until:
            break
        try:
            packed = inp is None or c.get("diffusion")
            kind, dims = (c["input"]["kind"], c["input"]["dims"]) if packed else inp[:2]
            c.update(
                cost.estimate(
                    plugin.build_model, c, data["in_dim"], data["out_dim"], dims, kind=kind
                )
            )
            if c.get(
                "diffusion"
            ):  # one cube = `steps` forward passes: that is what the limit means
                c["flops_sampling"] = c["flops"] * int(c["diffusion"]["steps"])
        except Exception as e:  # noqa: BLE001 - one candidate must not end the design (BUG-057)
            # it still runs: only its cost is unknown
            log(f"[cost] {c['family']}: not costed ({type(e).__name__}: {str(e)[:60]})")
            kept.append(c)
            continue
        if (
            cost.within(
                {**c, "flops": c.get("flops_sampling", c.get("flops"))}, max_flops, max_vram
            )
            and c.get("params", 0) <= max_params
        ):
            kept.append(c)
        else:
            dropped += 1
    kept.sort(key=lambda c: place[id(c)])
    if dropped:
        log(f"[cost] dropped {dropped} candidates over {' / '.join(_limits(args))}")
    if kept and "flops" in kept[0]:
        fl = sorted(c["flops"] for c in kept if "flops" in c)
        log(
            f"[cost] {len(kept)} candidates; FLOPs/sample min {fl[0]:,} median {fl[len(fl) // 2]:,} max {fl[-1]:,}"
        )
    return kept


def thread_request(args, dev) -> tuple[int, bool]:
    """(`--threads` to resolve, pinned). An epoch budget promises the same leaderboard on every
    run, but the arithmetic order of multithreaded CPU kernels follows the thread count, which
    auto mode takes from the machine's load. So auto threads become 1 with an epoch budget on a CPU
    device (UX-001). An explicit `--threads N` is honoured; a time budget keeps the idle-CPU
    default; a GPU is not pinned (its arithmetic is not deterministic anyway)."""
    n = args.threads
    if n == 0 and dev.type == "cpu" and parse_budget_mode(args.budget)[1] == "work":
        return 1, True
    return n, False


def design(args) -> int:
    from . import core, threads
    from .cli_util import apply_device, logs_to_stderr

    as_json = bool(getattr(args, "json", False))
    result: dict = {}
    # always: the library prints its [search] lines, and a stdout that goes to a file is buffered,
    # so they came after the end of the run (BUG-049)
    with logs_to_stderr(), apply_device(args) as (dev, amp):
        saved_recipe, core.RECIPE = core.RECIPE, args.recipe  # every Trainer of this run
        try:
            log(f"[device] {dev}" + (f" ({torch_name(dev)})" if dev.type == "cuda" else "")
                + f", precision {'float32' if amp is None else str(amp).split('.')[-1]} (--device, --amp)")  # fmt: skip
            want, pinned = thread_request(args, dev)
            with threads.limit(threads.resolve(want)) as n:
                log(f"[threads] {n} (of {threads.available_cpus()} CPUs; --threads to change)"
                    + (": an epoch budget on a CPU pins auto threads to 1 so the run repeats exactly" if pinned else ""))  # fmt: skip
                rc = _design(args, n, result)
        finally:
            core.RECIPE = saved_recipe
    if as_json:
        from .jsonsafe import dumps

        print(dumps(result, indent=2))
    return rc


def torch_name(dev) -> str:
    import torch

    return torch.cuda.get_device_name(dev)


@dataclass
class _Run:
    """State one `dlnet design` run carries from stage to stage."""

    args: Any
    n_threads: int
    t_wall: float = field(default_factory=time.time)
    budget: float = 0.0
    clock_mode: str = "time"
    t0: float = 0.0
    deadline: float = 0.0
    search_deadline: float = 0.0
    cache: Any = None
    plugin: Any = None
    data: dict = field(default_factory=dict)
    prof: dict = field(default_factory=dict)
    card: dict = field(default_factory=dict)
    folds: list = field(default_factory=list)
    test_optimistic: bool = False
    ref: list = field(default_factory=list)
    cands: list = field(default_factory=list)
    zoo_cands: list = field(default_factory=list)
    meta_rec: dict | None = None
    zc: dict = field(default_factory=dict)  # zero-cost proxy scores by id(candidate)
    zinp: Any = None
    extra_specs: list = field(default_factory=list)  # the content of --extra-specs
    adv_cmd: str | None = None
    adv: dict | None = None
    adv_log: list = field(default_factory=list)
    port: Any = None
    goal: str = "accuracy"
    seed_report: dict = field(default_factory=dict)
    rank: Any = None
    trace: dict = field(default_factory=dict)
    results: list = field(default_factory=list)
    evolution: list = field(default_factory=list)
    dse: Any = None  # dse_run.Explorer when --dse is on
    dse_report: dict = field(default_factory=dict)
    sampled: list = field(default_factory=list)  # every candidate the search proposed
    diffusion: dict | None = None  # the head-to-head of search.compare_diffusion
    notes: list = field(default_factory=list)  # what was left out before the search, and why


def _check_size_limits(args) -> None:
    from .zoo import cost as _cost

    for k in (
        "max_params",
        "max_flops",
        "max_vram",
        "target_cost",
    ):  # fail before any work, not with a traceback
        try:
            _cost.parse_size(getattr(args, k))
        except (ValueError, KeyError):
            raise CliError(f"bad --{k.replace('_', '-')} {getattr(args, k)!r}: use a number such as "
                             "500k, 50M or 2G", error_id="E-OPTION-VALUE") from None  # fmt: skip


def _read_specs(path) -> list[dict]:
    """The zoo specs of the file --extra-specs."""
    import json
    from pathlib import Path

    try:
        specs = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise CliError(
            f"--extra-specs {path}: not valid JSON ({e})", error_id="E-OPTION-VALUE"
        ) from None
    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        raise CliError(f"--extra-specs {path}: give a JSON list of zoo specs, [{{\"op\": ...}}, ...]",
                       error_id="E-OPTION-VALUE")  # fmt: skip
    return specs


def _start(run: _Run) -> None:
    """Validate the options, start the budget clock and pick the plugin."""
    from pathlib import Path

    from . import clock, export, plugins, search

    args = run.args
    _check_size_limits(args)
    if args.extra_specs:
        run.extra_specs = _read_specs(args.extra_specs)
    run.budget, run.clock_mode = parse_budget_mode(args.budget)
    log(f"[budget] {describe_budget(args.budget)}")
    run.t0 = clock.start(run.clock_mode)
    clock.report_to(log, run.budget)
    clock.stage("load")
    share = getattr(args, "final_share", 0.0)
    if not 0.0 <= share <= 0.5:
        raise CliError(
            f"--final-share must be between 0 and 0.5, got {share}",
            EXIT_USAGE,
            error_id="E-OPTION-VALUE",
        )
    searchable = run.budget * (1.0 - share)  # the rest is kept for the final retrain
    run.deadline = run.t0 + searchable
    # the last 20% goes to hyperparameter estimation; a diffusion design also needs the head-to-head
    # with the best non-diffusion model (several runs of a slow model), so the search ends at 60%
    run.search_deadline = (
        run.t0 + (0.6 if getattr(args, "diffusion_steps", 0) else 0.8) * searchable
    )
    export.check_out_dir(args.out)  # fail before spending the budget, not after
    run.cache = None if args.no_cache else search.RunCache(Path(args.out) / export.CACHE_NAME)
    from . import importers

    importers.resolve_args(args, log_fn=log)
    run.plugin = (
        plugins.route(args.data) if args.plugin == "auto" else plugins.get_plugin(args.plugin)
    )
    log(f"[plugin] {run.plugin.name}  data={args.data}")


def _load_and_profile(run: _Run) -> None:
    """Load the data, profile it and build the CV folds."""
    args, plugin = run.args, run.plugin
    run.data = prepare_data(plugin, args)
    run.data.setdefault("data_path", _shown_path(args.data))
    data = run.data
    log(
        f"[load] task={data['task']} features={data['in_dim']} classes={data['out_dim']} seed={args.seed}"
    )
    if run.extra_specs and plugin.zoo_input(data) is None:
        raise CliError("--extra-specs: these networks take two images (--task fusion); specs of the zoo "
                       "grammar cannot be added to them", error_id="E-OPTION-VALUE")  # fmt: skip
    run.prof = plugin.profile(data)
    shown = {k: v for k, v in run.prof.items() if k not in ("task",)}
    log(f"[profile] {shown}")
    for tell in ON_DATA:
        tell(plugin, data, run.prof, args.data)
    run.card = {"n_train": run.prof.get("n_train", 0)}
    if data.get("kind") in ("image", "segmentation") and data["Xtr"].dim() == 4:
        from . import datacard

        run.card = datacard.image_card(data, seed=args.seed)
        log(f"[datacard] {run.card}")

    n_cv = args.cv_splits or plugin.default_cv_splits(args)
    run.folds, run.test_optimistic = _build_folds(plugin, args, data, n_cv)
    if len(run.folds) > 1:
        log(f"[cv] ranking finalists on {len(run.folds)} different splits")
    if run.test_optimistic and len(run.folds) > 1:
        log(
            "[cv] warning: this data type has no shared test set across splits; test numbers are optimistic"
        )


def _reference(run: _Run) -> None:
    from . import clock, export, view

    args = run.args
    clock.stage("reference")
    log("[reference] classical baselines on the same split(s)")
    rows = [run.plugin.reference(f) for f in run.folds]
    view.start(run.data, rows, args.topk, args.view_mb)
    run.ref = export.mean_reference(rows)
    for r in run.ref:
        log(f"[reference] {r['name']:<26} val={jsonsafe.score_text(r['va']['score'])}")


GENERATE_SHARE = 0.2  # of a seconds budget: making the candidates and measuring their costs
PROXY_SHARE = 0.1
LIGHT_SECONDS = 2.0  # a first rung this short is always worth a try, however little budget is left
PROXY_SECONDS = 3.0  # epoch budget: a network whose proxies would take longer has none


def _make_candidates(run: _Run, until: float) -> list:
    """The candidates of the families and of the zoo. On a seconds budget one candidate per family is
    made first; its time tells how many more of each fit into half of the time that is left (the other
    half measures their costs)."""
    from . import clock
    from .zoo import check, space

    args, plugin, data, prof = run.args, run.plugin, run.data, run.prof
    per_family, n_zoo = args.per_family, args.zoo
    if run.clock_mode == "time" and per_family > 1:
        check({"op": "transformer_block"}, "seq", (4, 8))  # torch loads its shape functions now
        t0 = clock.now()
        cands = plugin.generate(prof, 1, args.seed)
        one = max(clock.now() - t0, 1e-6)
        per_family = min(per_family, max(1, int((until - clock.now()) / 2 / one)))
        if per_family > 1:
            cands = plugin.generate(prof, per_family, args.seed)
    else:
        cands = plugin.generate(prof, per_family, args.seed)
    late = lambda: clock.now() > until  # never with an epoch budget
    if late():
        n_zoo = min(n_zoo, 4)
    # a sample that is not valid costs as much as a valid one: stop at twice the share even with none
    end = until + GENERATE_SHARE * run.budget
    with space.until(lambda made: late() if made >= 4 else clock.now() > end):
        run.zoo_cands = plugin.generate_zoo(
            data, prof, n_zoo, args.seed, not args.no_zoo_presets, args.zoo_width
        )
    if late():  # the rest was not drawn
        n_zoo = min(n_zoo, len(run.zoo_cands))
    cut = [f"{n} instead of {asked} {what}" for n, asked, what in (
        (per_family, args.per_family, "candidates per family"),
        (n_zoo, args.zoo, "networks of the module zoo")) if n < asked]  # fmt: skip
    if cut:
        _note(run, f"The budget ({args.budget}) is short for this data: {' and '.join(cut)} were made. "
              "A larger --budget makes them all.")  # fmt: skip
    return cands + run.zoo_cands


def _note(run: _Run, text: str) -> None:
    """Something was left out before the search: said now, and at the top of the leaderboard."""
    log(f"[generate] {text}")
    run.notes.append(text)


def machine_memory(dev) -> float:
    """Bytes of memory a training on `dev` can have at most: the card, or the RAM of the machine or of
    its container. The total and not what is free now, so the same machine gives the same answer."""
    import os
    from pathlib import Path

    if dev.type == "cuda":
        import torch

        return float(torch.cuda.get_device_properties(dev).total_memory)
    try:
        total = float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):  # Windows
        total = float("inf")
    try:  # a container (cgroup v2); "max" is no limit
        limit = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8")
        return min(total, float(limit.replace("max", "inf")))
    except (OSError, ValueError):
        return total


def _names(cands) -> str:
    fams = list(dict.fromkeys(c["family"] for c in cands))
    return ", ".join(fams[:8]) + (" and more" if len(fams) > 8 else "")


def _trainable(run: _Run, cands: list, seconds: float, keep: int) -> list:
    """`cands` without the ones that cannot be trained here: a training step that needs more memory than
    the machine has would end the whole run, and one whose first `rungs` epochs need more than `seconds`
    is refused by the search anyway, but only after a trial step that can take a minute (BUG-337). The
    `keep` lightest stay, whatever is predicted. An epoch budget has no `seconds`."""
    from . import core, search
    from .zoo import cost

    dev, n = core.pick_device(core.DEVICE), len(run.data["Xtr"])
    memory, gpu = machine_memory(dev), dev.type != "cpu"
    first = (
        search.HYPERBAND_RUNGS if run.args.scheduler == "hyperband" else parse_rungs(run.args.rungs)
    )[0]
    # half of the results: the least that was measured (cost.py), so nothing that fits is left out
    need = lambda c: 0.5e6 * min(c.get("batch", 64), n) * c.get("results_mb", 0.0)
    time_of = lambda c: first * cost.epoch_seconds(c, n, c.get("batch", 64), gpu)
    for value, limit, why in (
        (need, memory, f"need more memory for a training step than the {memory / 1e9:.0f} GB of this machine"),
        (time_of, seconds, f"would need longer for the first {first} epochs than the budget has for them"),
    ):  # fmt: skip
        lightest = {id(c) for c in sorted(cands, key=value)[:keep]}
        out = [c for c in cands if value(c) > limit and id(c) not in lightest]
        if out:
            gone = {id(c) for c in out}
            cands = [c for c in cands if id(c) not in gone]
            _note(run, f"{len(out)} candidate(s) were not tried because they {why}: {_names(out)}. "
                  "Smaller inputs (cut or resample a long series) make them possible.")  # fmt: skip
    return cands


def _first_rung_seconds(run: _Run, until: float, share: float = 1.0) -> float:
    """What the first rung of a search that ends at `until` may take; no limit with an epoch budget."""
    from . import clock, search

    if run.clock_mode == "work":
        return float("inf")
    hyperband = run.args.scheduler == "hyperband"
    rungs = search.HYPERBAND_RUNGS if hyperband else parse_rungs(run.args.rungs)
    return max(share * (until - clock.now()) / len(rungs), LIGHT_SECONDS)


def _generate(run: _Run) -> None:
    """Candidate pool: plugin families + zoo, costed and filtered, reordered by past runs."""
    from . import clock, meta

    args, plugin, data, prof = run.args, run.plugin, run.data, run.prof
    clock.stage("generate")
    until = clock.stage_deadline(GENERATE_SHARE, run.budget)
    generated = _make_candidates(run, until)
    if run.zoo_cands:
        origins = sorted({c["origin"].split(":")[0] for c in run.zoo_cands})
        log(f"[zoo] {len(run.zoo_cands)} architectures from the module zoo ({', '.join(origins)})")
    cands = _apply_cost_model(plugin, data, generated, args, until, max(4 * args.topk, 12))
    if not cands:
        raise CliError(
            no_candidate_text(args, generated),
            EXIT_NO_CANDIDATE,
            error_id="E-NO-CANDIDATE-LIMITS",
        )
    if run.clock_mode == "time" and clock.now() > until and len(cands) < len(generated):
        _note(run, f"{len(cands)} of {len(generated)} candidates are in the search: the budget "
              f"({args.budget}) has no time to measure and train more.")  # fmt: skip
    share = GEN0_SHARE if args.evolve else 1.0
    cands = _trainable(run, cands, _first_rung_seconds(run, run.search_deadline, share), args.topk)
    fams = sorted({c["family"] for c in cands})
    log(f"[generate] {len(cands)} valid candidates from families {fams}")
    if args.meta_store:  # past runs vote on the family ORDER; no family is removed
        run.meta_rec = meta.recommend(meta.load(args.meta_store), plugin.name, meta.features(prof))
        if run.meta_rec:
            cands = meta.reorder(cands, run.meta_rec["family_order"])
            log(
                f"[meta] {run.meta_rec['n_records']} past runs; family order {run.meta_rec['family_order']}"
            )
        else:
            log(f"[meta] fewer than {meta.MIN_RECORDS} past {plugin.name} runs: default order")
    run.cands = cands


def _score_proxies(run: _Run) -> None:
    """Zero-cost proxies of the untrained candidates: measured against real training below; they
    vote in the seed selection only with --seed-proxies (agent.md 16.1). At most 10% of a seconds budget;
    with an epoch budget a network whose proxies would take minutes has none, unless they vote."""
    import torch

    from . import clock, core, proxies
    from .zoo import cost

    args, plugin, data = run.args, run.plugin, run.data
    clock.stage("proxies")
    until = clock.stage_deadline(PROXY_SHARE, run.budget)  # from ITS start
    gpu = core.pick_device(core.DEVICE).type != "cpu"
    n, batches = min(proxies.SAMPLES, len(data["Xtr"])), proxies.PASSES
    for c in run.cands:
        if args.no_proxies or clock.now() > until:
            break
        seconds = cost.epoch_seconds(c, batches * n, n, gpu)
        if run.clock_mode == "time":
            if clock.now() + seconds > until:
                continue  # a lighter one may still fit
        elif seconds > PROXY_SECONDS and not args.seed_proxies:
            continue
        torch.manual_seed(args.seed)
        run.zc[id(c)] = proxies.score(
            plugin.build_model(c, data["in_dim"], data["out_dim"]), data, seed=args.seed
        )


def _add_extra_specs(run: _Run) -> None:
    """User- or AI-written architectures (JSON list of zoo specs) join the pool."""
    import numpy as np

    from .zoo import space

    args, plugin, data, prof, zinp = run.args, run.plugin, run.data, run.prof, run.zinp
    rng_x = np.random.default_rng(args.seed)
    extra = [space._candidate(sp, zinp[0], zinp[1], data["out_dim"], zinp[2], plugin.zoo_train,
                              rng_x, prof["max_params"], "user_spec")
             for sp in run.extra_specs]  # fmt: skip
    extra = plugin.with_start([c for c in extra if c], prof, args.seed)
    extra = _apply_cost_model(plugin, data, extra, args)
    log(f"[extra] {len(extra)} valid architectures from {args.extra_specs}")
    run.cands += extra


def _new_designs(proposals: list, known: set) -> list:
    """The advisor's proposals that are not in `known` (signatures), each once: a design that was trained
    already would be trained again, and the predictor of --dse refuses to predict it (BUG-131)."""
    from . import zoo

    by_signature = {zoo.signature(p["spec"]): p for p in reversed(proposals)}
    return [p for s, p in reversed(by_signature.items()) if s not in known]


def _ask_advisor(run: _Run) -> None:
    """The AI advisor ranks the pool and proposes extra architectures (seed selection)."""
    import numpy as np

    from . import advisor, zoo

    args, plugin, data, prof, zinp = run.args, run.plugin, run.data, run.prof, run.zinp
    run.adv_cmd = advisor.command(args.advisor, args.advisor_cmd)
    if run.adv_cmd and zinp:
        run.adv = advisor.advise(
            run.adv_cmd, run.card, args.context, args.objective, run.cands, zinp[0], zinp[1],
            data["out_dim"], zinp[2], plugin.zoo_train, prof["max_params"],
            np.random.default_rng(args.seed), args.advisor_proposals, timeout=args.advisor_timeout,
        )  # fmt: skip
        if run.adv:
            n0 = len(run.cands)
            known = {zoo.signature(c["spec"]) for c in run.cands if c.get("spec")}
            run.adv["proposals"] = _new_designs(run.adv["proposals"], known)
            run.adv["proposals"] = plugin.with_start(run.adv["proposals"], prof, args.seed)
            run.cands += _apply_cost_model(plugin, data, run.adv["proposals"], args)
            run.adv["scores"] = advisor.scores_from_ranking(
                len(run.cands), run.adv["ranking"] + list(range(n0, len(run.cands)))
            )


def _surrogate_ranking(run: _Run):
    """Zero-shot surrogate (ZAP) learned from past runs, or None."""
    from . import meta

    args = run.args
    if not (len(run.card) > 1 and args.surrogate_weight):
        return None
    from . import surrogate

    name = run.plugin.name
    past = (meta.load(args.meta_store) if args.meta_store else []) + (
        [] if args.no_builtin_meta else surrogate.builtin_records(name)
    )
    sur = surrogate.rank_candidates(past, name, run.card, run.cands)
    n_ds = len(surrogate.datasets_from_records(past, name))
    log(f"[surrogate] ZAP ranking learned from {n_ds} past datasets" if sur
          else "[surrogate] not enough past datasets")  # fmt: skip
    return sur


def _select_seeds(run: _Run) -> None:
    """Seed selection: data card + context prior, past runs, the surrogate, the advisor and
    (optionally) the proxy vote narrow the pool; also builds the objective ranking function."""
    from . import clock, meta, objectives, seeds

    args, data, prof = run.args, run.data, run.prof
    clock.stage("seed_selection")
    run.zinp = run.plugin.zoo_input(data)
    if run.extra_specs:
        _add_extra_specs(run)
    _ask_advisor(run)
    sur = _surrogate_ranking(run)
    zc, adv = run.zc, run.adv
    if args.meta_store:
        run.port = (
            meta.portfolio(meta.load(args.meta_store), run.plugin.name, meta.features(prof)) or None
        )
    use_px = args.seed_proxies and len(zc) == len(run.cands)
    run.goal = args.goal if args.goal != "accuracy" else {
        "params": "small", "flops": "small", "balanced": "balanced"}.get(args.objective, "accuracy")  # fmt: skip
    run.cands, run.seed_report = seeds.select(
        run.cands, run.card, args.seeds, args.context or "", run.goal, run.meta_rec, run.port,
        [zc[id(c)] for c in run.cands] if use_px else None,
        # the hand-written prior ranked real validation NEGATIVELY on 3 image sets (audit A6) and
        # lowered the learned ranking (A7): it only votes when nothing learned is available
        (0.0 if sur is not None and not args.context else 1.0, 1.0, 1.0 if use_px else 0.0),
        order=args.seed_order, seed=args.seed,
        surrogate_scores=sur, surrogate_weight=args.surrogate_weight,
        advice=adv["scores"] if adv else None, advice_weight=args.advisor_weight,
    )  # fmt: skip
    cands, seed_report = run.cands, run.seed_report
    if (
        all(id(c) in zc for c in cands) and len(cands) > 2
    ):  # the vote and the prior are measured like proxies
        from .seeds import proxy_vote

        for c, v in zip(cands, proxy_vote([zc[id(c)] for c in cands]), strict=True):
            zc[id(c)]["vote"] = v
    for c in cands:  # the prior and the parameter count are measured for every candidate
        zc.setdefault(id(c), {"params": float(c.get("params") or 0)})["seed_prior"] = c[
            "seed_prior"
        ]
    for r in seed_report["rules_fired"]:
        log(f"[seeds] {r}")
    log(
        f"[seeds] {seed_report['kept']}/{seed_report['pool']} candidates, rankers {seed_report['rankers']}; "
        f"first: {[t['origin'] if t['origin'] != 'family' else t['family'] for t in seed_report['top'][:5]]}"
    )
    run.rank = functools.partial(
        objectives.order, objective=args.objective, cost=args.cost, tol=args.tolerance,
        primary=data["primary"], target=objectives.parse_target(args.target_cost), weight=args.cost_weight,
    )  # fmt: skip


GEN0_SHARE = 0.55  # of the search budget: the first search, when an evolution follows


def _can_evolve(run: _Run) -> bool:
    """False when a seconds budget cannot train one generation: its share then goes to the first search,
    instead of being kept for children that are never made (BUG-337)."""
    from . import clock, core
    from .zoo import cost

    if run.clock_mode == "work":
        return True
    gpu, n = core.pick_device(core.DEVICE).type != "cpu", len(run.data["Xtr"])
    epoch = sorted(cost.epoch_seconds(c, n, c.get("batch", 64), gpu) for c in run.cands)[len(run.cands) // 2]  # fmt: skip
    share = (1 - GEN0_SHARE) * (run.search_deadline - clock.now())
    if run.args.evolve_pop * 12 * epoch <= share:
        return True
    log(
        "[evolve] off: the budget cannot train a generation of these networks; the search gets its share"
    )
    return False


def _search_and_evolve(run: _Run) -> None:
    """Successive halving / Hyperband over the pool, then aging evolution on what was learned."""
    from . import clock, search, zoo

    args, plugin, data, cands, rank = run.args, run.plugin, run.data, run.cands, run.rank
    folds, cache, trace = run.folds, run.cache, run.trace
    search_deadline = run.search_deadline
    clock.stage("search")
    t_search = clock.now()
    gens = args.evolve if any(c.get("spec") for c in cands) and _can_evolve(run) else 0
    gen0_deadline = t_search + (GEN0_SHARE if gens else 1.0) * (search_deadline - t_search)
    ex = run.dse = _explorer(run)
    run.sampled = list(cands)
    # the children train on the rungs of the first search: their scores meet its scores (BUG-133)
    hyperband = args.scheduler == "hyperband"
    rungs = search.HYPERBAND_RUNGS if hyperband else parse_rungs(args.rungs)
    if hyperband:
        runner, extra = search.run_hyperband, {}
        if ex:
            ex.set_rungs(rungs)
            extra["order"], extra["observe"] = ex.hyperband_hooks()
    else:
        runner, extra = search.run_search, {"rungs": rungs}
        if ex:
            ex.set_rungs(rungs)
            extra["promote"] = ex.promoter()
    run.results = runner(
        data, ex.order_pool(cands) if ex else cands, gen0_deadline, args.topk, plugin.build_model,
        folds=folds, cache=cache, trace=trace, rank=rank, rung_score=args.rung_score, **extra,
    )  # fmt: skip
    seen = {zoo.signature(c["spec"]) for c in cands if c.get("spec")}
    # aging evolution (Real et al. 2019): population = the last P evaluated models, oldest first
    pop_size = args.evolve_population or max(len(trace.get("rung1", [])), 4)
    population = [cv for cv in trace.get("rung1", []) if cv[0].get("spec")][-pop_size:]
    if gens:
        clock.stage("evolution")
    for g in range(1, gens + 1):
        if clock.now() > search_deadline - (5 if run.clock_mode == "time" else 1) or not population:
            break
        # Aging evolution needs many children (Real et al. 2019); children that cannot reach the
        # second rung only add 4-epoch noise (audit A4: lost on test 5/5 at 150 epochs)
        need = args.evolve_pop * 12 * _seconds_per_epoch(run.results)
        if not clock.fits(need, search_deadline):
            log(f"[evolve] skipped: the remaining search budget cannot train {args.evolve_pop} "
                  "children to 12 epochs (raise --budget or lower --evolve-pop)")  # fmt: skip
            break
        if ex:
            ex.sync(population)
        kids, parents = _breed(run, population, seen, g)
        kids = _trainable(run, kids, _first_rung_seconds(run, run.search_deadline), 0)
        if not kids:
            break
        run.sampled += kids
        seen |= {zoo.signature(k["spec"]) for k in kids}
        gen_deadline = clock.now() + (search_deadline - clock.now()) / (gens - g + 1)
        sub = {}
        log(
            f"[evolve] generation {g}: {len(kids)} children of {[p['family'] for p in parents[:3]]}"
        )
        try:
            res = search.run_search(
                data,
                kids,
                gen_deadline,
                args.topk,
                plugin.build_model,
                folds=folds,
                cache=cache,
                trace=sub,
                rank=rank,
                rung_score=args.rung_score,
                rungs=rungs,
                promote=ex.promoter() if ex else None,
            )
        except CliError as e:  # the search before this has its results: go on with them (BUG-048)
            if e.error_id != "E-ALL-FAILED":
                raise
            log(f"[evolve] generation {g}: no child could be trained; going on without them")
            res = []
        run.results = run.results + res
        trace.setdefault("failed", []).extend(sub.get("failed", []))
        trace.setdefault("by_rung", []).extend(sub.get("by_rung", []))
        population = (population + sub.get("rung1", []))[-pop_size:]  # the oldest die
        best = max((v for _, v in sub.get("rung1", [])), default=None)
        run.evolution.append({"generation": g, "children": len(kids), "best_rung1_val": best})


def _explorer(run: _Run):
    """The `--dse` explorer, or None. Past runs come from --meta-store, minus this dataset."""
    from pathlib import Path

    from . import dse, dse_run, meta

    args = run.args
    try:
        flags = dse.parse_flags(args.dse)
    except ValueError as e:
        raise CliError(str(e), EXIT_USAGE, error_id="E-OPTION-VALUE") from None
    if not flags:
        return None
    recs = meta.load(args.meta_store) if args.meta_store else []
    ex = dse_run.Explorer(args, Path(args.data).name, recs, log=log)
    log(f"[dse] on: {', '.join(sorted(flags))}; store: {len(ex.guide.store)} observations from "
        f"other datasets")  # fmt: skip
    return ex


def _breed(run: _Run, population: list, seen: set, g: int):
    """Children of generation `g` (tournament selection, plus advisor proposals), costed and
    filtered like the rest; returns (children, the three best parents)."""
    import numpy as np

    from . import advisor, zoo
    from .zoo import space

    args, plugin, data, prof, zinp = run.args, run.plugin, run.data, run.prof, run.zinp
    ex = run.dse
    S = args.tournament or max(2, len(population) // 4)
    pos = {i: p for p, i in enumerate(run.rank(population))}  # tournament fitness = objective rank
    fit = [(c, -pos[i]) for i, (c, _) in enumerate(population)]
    n_gen = ex.n_generate(args.evolve_pop) if ex else args.evolve_pop
    kids = space.aging_children(
        ex.parents(fit) if ex else fit, n_gen, S, args.seed + g, prof["max_params"], plugin.zoo_train, seen,
    )  # fmt: skip
    if ex:
        kids += ex.motif_kids([c for c, _ in fit[-max(S, 2):]], n_gen, args.seed + g,
                              prof["max_params"], plugin.zoo_train, seen)  # fmt: skip
    parents = sorted(population, key=lambda cv: -cv[1])[:3]
    parents = [p for p, _ in parents]
    n_adv = 0
    if run.adv_cmd and zinp:  # the advisor sees the results so far and may propose children
        res_tab = [{"id": f"c{i}", "val": round(v, 4)} for i, (_, v) in enumerate(population)]
        a2 = advisor.advise(
            run.adv_cmd, run.card, args.context, args.objective, [c for c, _ in population], zinp[0],
            zinp[1], data["out_dim"], zinp[2], plugin.zoo_train, prof["max_params"],
            np.random.default_rng(args.seed + g), args.advisor_proposals, results=res_tab,
            timeout=args.advisor_timeout,
        )  # fmt: skip
        if a2:
            new = _new_designs(a2["proposals"], seen | {zoo.signature(k["spec"]) for k in kids})
            kids += plugin.with_start(new, prof, args.seed + g)
            n_adv = len(new)
            run.adv_log.append({"generation": g, "rationale": a2["rationale"], "proposals": n_adv})
    kids = _apply_cost_model(
        plugin, data, kids, args
    )  # children are costed and filtered like the rest
    if ex:
        kids = ex.choose(kids, args.evolve_pop + n_adv, g)
    return kids, parents


def _refine_finalists(run: _Run) -> list:
    """Equalize epochs, measure the spread of the best models, estimate hyperparameters and order
    the finalists. Raises the exit-4 / exit-5 errors when nothing finished training."""
    from . import clock, hparams, search

    args, plugin, data, folds, cache, trace = (run.args, run.plugin, run.data, run.folds,
                                               run.cache, run.trace)  # fmt: skip
    results = run.results
    if not results:
        failed = trace.get("failed", [])
        if failed:
            raise CliError(f"no valid candidate: all {len(failed)} candidates failed or diverged "
                           "(see the [search] lines above); check the data, or lower --per-family / --zoo",
                           EXIT_NO_CANDIDATE, error_id="E-ALL-FAILED")  # fmt: skip
        raise CliError(f"the budget ({args.budget}) ended before any candidate finished training, so "
                       f"there is no Top-1; raise --budget (try {_suggest_budget(args.budget)}) or "
                       "lower --zoo / --per-family / --seeds", EXIT_BUDGET, error_id="E-BUDGET-EXHAUSTED")  # fmt: skip
    if len({r["epochs"] for r in results}) > 1:  # never rank 4-epoch against 12-epoch models
        clock.stage("equalize")
        results = search.equalize(results, folds, plugin.build_model, run.deadline, cache=cache)
    clock.stage("runs")  # measure the spread of the best models instead of estimating it
    results = search.more_runs(
        results, folds, plugin.build_model, run.deadline, top=2 * args.topk, cache=cache
    )
    if any(c.get("diffusion") for c in run.cands):  # before hparams: the comparison is the claim
        clock.stage("diffusion")
        run.diffusion = search.compare_diffusion(
            results, trace, folds, plugin.build_model, run.deadline, cache=cache, log=log
        )
    clock.stage("hparams")
    log("[hparams] estimating lr / batch size / weight decay for the finalists")
    results = hparams.refine(
        results, data, plugin.build_model, run.deadline, log=log, folds=folds, cache=cache,
        mode=args.hparams,
    )  # fmt: skip
    search.annotate_noise(results, data)
    results = search.final_order(results, run.rank if args.objective != "accuracy" else None)
    search.assign_groups(results, ordered=True)
    return results


def _per_model_epochs(run: _Run, chosen: list) -> int:
    """Epochs of the final retrain each Top-K model can afford from the reserved share."""
    reserved = run.budget * getattr(run.args, "final_share", 0.0) / len(chosen)
    if run.clock_mode == "work":
        return int(reserved)
    slowest = max(r["train_seconds"] / max(r["epochs"] * r["n_seeds"], 1) for r in chosen)
    return int(reserved / max(slowest, 1e-9))


def _final_retrain(run: _Run, chosen: list, per_model_epochs: int, recipe: int) -> None:
    """Retrain the Top-K with the full recipe (warm-up + cosine, best-validation checkpoint) for
    `per_model_epochs` (at most `recipe`) and record validation and test as `final_train`. The
    search numbers, the order and the groups are not touched, and the test split picks nothing:
    it is read once after the training, to report. A model that cannot gain epochs is skipped."""
    import torch

    from . import core

    epochs = min(recipe, per_model_epochs)
    for r in chosen:
        if epochs <= r["epochs"]:
            continue
        cfg = r["cfg"]
        try:
            torch.manual_seed(
                0
            )  # the weights are made from seed 0, as `train.py --seed 0` makes them
            model = run.plugin.build_model(cfg, run.data["in_dim"], run.data["out_dim"])
            tr, _ = core.train_full(
                model,
                run.data,
                cfg["lr"],
                cfg["wd"],
                cfg["batch"],
                epochs,
                seed=0,
                diffusion=cfg.get("diffusion"),
            )
            val, test = tr.evaluate("va")["score"], tr.evaluate("te")
        except Exception as e:  # noqa: BLE001 - a failed retrain leaves the search result as it is
            log(
                f"[final] {cfg['family']}: retrain failed ({type(e).__name__}: {str(e)[:100]}); skipped"
            )
            continue
        r["final_train"] = {"epochs": epochs, "val": jsonsafe.tidy(val),
                            "test": {k: jsonsafe.tidy(x) for k, x in test.items()}}  # fmt: skip
        log(f"[final] {cfg['family']}: {epochs} epochs, val {jsonsafe.score_text(val)}")


def _report_extras(run: _Run, chosen: list, entries: list) -> dict:
    """The `extras` of the leaderboard: warnings, coverage, objective, zoo, meta, advisor, seeds,
    zero-cost-proxy correlation and the budget breakdown."""
    from pathlib import Path

    from . import meta, objectives, proxies, zoo

    args, data, results, trace, folds = run.args, run.data, run.results, run.trace, run.folds
    cands, adv, adv_cmd = run.cands, run.adv, run.adv_cmd
    n_trained = len(trace.get("rung1", []))
    extras = {"warnings": _warnings(data, chosen, trace.get("failed", [])) + run.notes}
    if run.test_optimistic and len(folds) > 1:
        extras["warnings"].append("Optimistic test numbers: the extra splits of this data type re-split all rows, "
                                  "so some test rows were used to select the architecture and epochs. "
                                  "The beats-reference verdict does not use them (needs a single split). "
                                  "Run with --cv-splits 1 for an honest test.")  # fmt: skip
    from . import dse

    extras["search_coverage"] = {"candidates": len(cands), "trained": n_trained,
                                 "top_k_requested": args.topk, "top_k_exported": len(chosen),
                                 "library": dse.coverage(run.sampled or cands,
                                                         run.zinp[0] if run.zinp else None)}  # fmt: skip
    if n_trained < max(3, len(cands) // 4):
        extras["warnings"].append(f"Only {n_trained} of {len(cands)} candidates could be trained within the budget; "
                                  "raise --budget, or lower --zoo / --per-family, or use --seeds N.")  # fmt: skip
    if len(chosen) < args.topk:
        extras["warnings"].append(f"Only {len(chosen)} of the {args.topk} requested models could be exported "
                                  "(too few trained candidates).")  # fmt: skip
    if trace.get("failed"):
        extras["failed_candidates"] = trace["failed"]
    for w in extras["warnings"]:
        log(f"[warning] {w}")
    front = objectives.pareto_front(entries, "flops" if args.objective == "flops" else args.cost)
    extras["objective"] = {
        "objective": args.objective, "cost": args.cost, "tolerance": args.tolerance,
        "target_cost": args.target_cost, "cost_weight": args.cost_weight,
        "pareto_front": sorted(
            ({"family": results[i]["cfg"]["family"], "val_mean": jsonsafe.tidy(results[i]["val_mean"]),
              "params": results[i]["cfg"].get("params"), "flops": results[i]["cfg"].get("flops")}
             for i in front), key=lambda r: r["params"] or 0),
    }  # fmt: skip
    if args.objective != "accuracy":
        log(f"[objective] {args.objective}: top-1 {chosen[0]['cfg']['family']} "
              f"val={jsonsafe.score_text(chosen[0]['val_mean'])} params={chosen[0]['cfg'].get('params'):,}; "
              f"Pareto front has {len(front)} models")  # fmt: skip
    if run.zoo_cands or run.evolution:
        extras["module_zoo"] = {
            "initial_candidates": len(run.zoo_cands),
            "evolution": run.evolution,
            "top_origins": [c["cfg"].get("origin", "legacy family") for c in chosen],
            "ops_registered": len(zoo.OPS),
        }
    if run.diffusion:
        extras["diffusion"] = run.diffusion
    if run.meta_rec:
        extras["meta_recommendation"] = run.meta_rec
    if adv_cmd:  # reported even when a call failed, so the user sees what the advisor did
        extras["ai_advisor"] = {
            "command": adv_cmd.split()[0],
            "seed_selection": None if adv is None else {
                k: adv[k] for k in ("rationale", "dropped_ids", "invalid_proposals")
            } | {"proposals": len(adv["proposals"])},
            "evolution": run.adv_log,
            "top1_from_advisor": chosen[0]["cfg"].get("origin") == "ai_advisor",
        }  # fmt: skip
    extras["seed_selection"] = {**run.seed_report, "data_card": run.card, "context": args.context or "",
                                "goal": run.goal, "portfolio": run.port, "scheduler": args.scheduler}  # fmt: skip
    if run.dse:
        run.dse.budget(trace)
        rep = run.dse.report_json({"pool": len(cands), "sampled": len(run.sampled),
                                   "top1": chosen[0]["cfg"].get("origin", "family")})  # fmt: skip
        run.dse_report = rep
        extras["dse"] = {
            "flags": rep["flags"],
            "notes": rep["notes"],
            "report": "search_report.json",
        }
    if args.meta_store:
        rec = meta.make_record(
            run.plugin.name, run.prof, trace.get("rung1", []), Path(args.data).name,
            card=run.card if len(run.card) > 1 else None, epochs=trace.get("rung1_epochs"),
        )  # fmt: skip
        if rec and run.dse:
            rec["dse"] = run.dse.observations(trace)
        if rec:
            from .novelty import run_id as novelty_run_id

            rec["run"] = novelty_run_id(args.out)  # `dlnet novelty`: a run is not its own neighbour
            meta.append(args.meta_store, rec)
            log(f"[meta] stored this run in {args.meta_store}")
    pairs = [(run.zc[id(c)], val) for c, val in trace.get("rung1", []) if id(c) in run.zc]
    if len(pairs) >= 3:
        rep = proxies.correlation_report(
            *map(list, zip(*pairs, strict=True)), trace["rung1_epochs"]
        )
        extras["zero_cost_proxies"] = rep
        shown = {k: v["spearman"] for k, v in rep["proxies"].items()}
        log(f"[proxies] Spearman with rung-1 validation (n={len(pairs)}): {shown}")
    if run.cache and run.cache.hits:
        log(f"[cache] reused {run.cache.hits} finished runs from {run.cache.path}")
    from . import clock
    from .project.manifest import file_digests

    clock.stage("export")
    extras["replay"] = replay_of(args)
    extras["replay_info"] = {
        "cache_loaded": run.cache.loaded if run.cache else 0,  # of an earlier run
        "data_sha256": file_digests(data=args.data, gt=getattr(args, "gt", None)),
    }
    extras["budget"] = _budget_report(
        args.budget, run.clock_mode, run.budget, time.time() - run.t_wall, run.n_threads
    )
    return extras


def _novelty_blocks(run: _Run, chosen: list) -> list:
    """Is each design known already? Compared after the search (the budget is spent), against the
    library, the paper cards, the meta store and the earlier runs of the workspace."""
    from pathlib import Path

    from . import novelty

    papers = next((p for p in (getattr(run.args, "papers", None) or []) if Path(p).is_dir()), None)
    blocks, info = novelty.blocks_for_run(
        run.args.out, chosen, getattr(run.args, "meta_store", None), papers
    )
    log(f"[novelty] index of known designs: {info['seconds']:.1f} s "
        f"(rebuilt: {', '.join(info['rebuilt']) or 'nothing'}); after the search, outside the budget")  # fmt: skip
    return blocks


def _export_and_extras(run: _Run, chosen: list, extras: dict) -> tuple[dict, dict]:
    """Write the package, then the notebook, the paper comparison and the LaTeX table (the
    conveniences must never fail a finished run). Returns (verdict, artifacts)."""
    from pathlib import Path

    from . import clock, export

    args, plugin, data = run.args, run.plugin, run.data
    artifacts = {"notebook": None, "latex": None}
    blocks = _novelty_blocks(run, chosen)
    v = export.export(
        args.out,
        plugin,
        data,
        run.prof,
        chosen,
        run.ref,
        args.seed,
        extras=extras,
        test_optimistic=run.test_optimistic and len(run.folds) > 1,
        novelty=blocks,
    )
    try:  # notebook + block diagrams: a convenience, must never fail a finished run
        from . import notebook

        src = {k: getattr(args, k, None) for k in ("data", "gt", "target", "cube_key", "gt_key")}
        notebook.write(args.out, src, log=log)
        artifacts["notebook"] = str(Path(args.out) / "baselines.ipynb")
    except Exception as e:  # noqa: BLE001
        log(f"[notebook] not written: {type(e).__name__}: {e}")
    if getattr(args, "papers", None):
        from . import paper

        clock.stage("papers")
        paper.compare(
            args.papers,
            args.out,
            plugin,
            data,
            run.folds,
            chosen,
            args.paper_recipe,
            args.paper_epochs,
        )
    try:  # LaTeX table for the paper: a convenience, must never fail a finished run
        from . import latex

        artifacts["latex"] = str(latex.write(args.out))
        log(f"[latex] {artifacts['latex']}")
    except Exception as e:  # noqa: BLE001
        log(f"[latex] not written: {type(e).__name__}: {e}")
    return v, artifacts


def _design(args, n_threads, result: dict) -> int:
    import json
    from pathlib import Path

    from . import clock, export, search

    run = _Run(args, n_threads)
    _start(run)
    _load_and_profile(run)
    _reference(run)
    _generate(run)
    _score_proxies(run)
    _select_seeds(run)
    _search_and_evolve(run)
    run.results = _refine_finalists(run)
    results = run.results
    top_ep = results[0]["epochs"]
    entries = [(r["cfg"], r["val_mean"]) for r in results if r["epochs"] == top_ep]
    chosen = search.select_topk(results, args.topk)
    if run.cache:
        run.cache.keep_pictures(
            {run.cache.key(r["cfg"], run.folds[0], 0, r["epochs"]) for r in chosen}
        )
    if getattr(args, "final_share", 0.0) > 0:
        clock.stage("final_retrain")
        _final_retrain(run, chosen, _per_model_epochs(run, chosen), export.RECIPE_EPOCHS)
    extras = _report_extras(run, chosen, entries)
    v, artifacts = _export_and_extras(run, chosen, extras)
    if run.dse:  # after the export: it refuses a folder that is not empty
        (Path(args.out) / "search_report.json").write_text(
            json.dumps(run.dse_report, indent=1), encoding="utf-8"
        )
    spent = f"{clock.now() - run.t0:.0f} epochs, " if run.clock_mode == "work" else ""
    log(f"[done] {spent}{time.time() - run.t_wall:.0f}s  -> {args.out}/leaderboard.md")
    log(
        f"[verdict] beats_reference={v['beats_reference']} "
        f"val_margin={v['val_margin']} test_margin={v['test_margin']}"
    )
    board = json.loads((Path(args.out) / "leaderboard.json").read_text(encoding="utf-8"))
    result.update({
        "out": str(args.out), "leaderboard": str(Path(args.out) / "leaderboard.json"),
        "leaderboard_md": str(Path(args.out) / "leaderboard.md"), "top_k": board["top_k"],
        "beats_reference": bool(v["beats_reference"]), "warnings": extras["warnings"],
        "artifacts": artifacts,
    })  # fmt: skip
    from . import mlflow_cli

    rec = mlflow_cli.record_design(
        args.out
    )  # a parent run + one child per Top-K entry, when MLflow is set
    if rec:
        log(f"[mlflow] recorded the design: {rec['url']}")
    return 0


def parse_rungs(text: str) -> tuple[int, ...]:
    """'4,12,30' -> (4, 12, 30): strictly increasing positive epoch counts."""
    try:
        r = tuple(int(x) for x in str(text).split(","))
    except ValueError:
        raise CliError(
            f"--rungs {text!r}: comma-separated epoch counts, e.g. 4,12,30",
            error_id="E-OPTION-VALUE",
        ) from None
    if not r or r[0] < 1 or any(b <= a for a, b in itertools.pairwise(r)):
        raise CliError(
            f"--rungs {text!r}: epoch counts must be positive and increasing",
            error_id="E-OPTION-VALUE",
        )
    return r
