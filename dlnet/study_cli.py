"""`dlnet study`: take a designed network apart (ablation) and read the motifs of the stored designs.

    dlnet study plan   runs/x/top1_resmlp                 the variants and the cost, nothing trained
    dlnet study ablate runs/x --data data/d.csv --target label --seeds 5     train and compare (resumable)
    dlnet study motifs [runs ...] [--min-runs 5]          ops, op pairs and skips of the best designs
    dlnet study show|export|cancel STUDY    dlnet study list

An ablation shows what happens when a part is gone in THIS network (the words of the report claim no
more). Run the same `ablate` command again to go on where a stopped study was. The validation score
decides; test scores are only reported. See doc/user-guide.md and doc/algorithms.md (the statistics).
One flat command (an action and its options), so the dashboard's Commands page draws the same form.
"""

from __future__ import annotations

import json
import sys
import time

from . import service, study, study_motifs, study_stats, trials
from .cli_util import WORKSPACE_HELP, positive_int, workspace_default
from .service import ServiceError

ACTIONS = ("plan", "ablate", "motifs", "show", "export", "cancel", "list")


def add_parser(sub):
    p = sub.add_parser("study", help="take a design apart: ablation with paired statistics, and the motifs "
                       "of the best designs (studies/<name>/ of the workspace; also in the dashboard and as an MCP tool)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="plan = list the variants, train nothing; ablate = train and "
                   "compare (resumable); motifs = recurring ops of the stored runs; show | export | cancel a study; list")  # fmt: skip
    p.add_argument("targets", nargs="*", metavar="target",
                   help="plan / ablate: a package or a run folder of `dlnet design` (its top package); "
                   "motifs: run folders (default: runs/); show | export | cancel: the study name")  # fmt: skip
    p.add_argument("--workspace", default=workspace_default(), help=WORKSPACE_HELP)
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--data", help="ablate: the data file of the workspace")
    p.add_argument("--target", help="ablate: target column of a CSV")
    p.add_argument("--x-key", help="ablate: inputs of a .npz")
    p.add_argument("--y-key", help="ablate: targets of a .npz")
    p.add_argument("--cube-key", help="ablate: variable of the cube in a .mat")
    p.add_argument("--gt-key", help="ablate: variable of the ground truth")
    p.add_argument("--gt", help="ablate: ground-truth file of a hyperspectral cube")
    p.add_argument("--epochs", type=positive_int, help="epochs of EVERY network (default: the recipe of the package)")  # fmt: skip
    p.add_argument("--device", help="auto | cpu | cuda | cuda:1 | mps")
    p.add_argument("--amp", choices=["auto", "off", "bf16", "fp16"], help="precision")
    p.add_argument(
        "--lr", type=float, help="learning rate of every network (default: the searched one)"
    )
    p.add_argument("--wd", type=float, help="weight decay of every network")
    p.add_argument("--batch", type=positive_int, help="batch size of every network")
    p.add_argument("--seeds", type=positive_int, default=study.DEFAULT_SEEDS,
                   help=f"seeds per network, seed i on the split of the design (default {study.DEFAULT_SEEDS}, at least {study.MIN_SEEDS})")  # fmt: skip
    p.add_argument("--max-variants", type=positive_int, default=study.DEFAULT_MAX_VARIANTS,
                   help="train at most this many variants; the others are listed as 'not run'")  # fmt: skip
    p.add_argument(
        "--only", help="train only variants of these ops, comma separated (e.g. se,attn_seq)"
    )
    p.add_argument("--rank", type=positive_int, default=1, help="a run folder: which package of its top-K (default 1)")  # fmt: skip
    p.add_argument("--name", help="study name (default: made from the package and the settings, so the same command goes on)")  # fmt: skip
    p.add_argument("--jobs", type=positive_int, default=1, help="trainings at the same time")
    p.add_argument("--min-runs", type=positive_int, default=study_motifs.MIN_RUNS,
                   help="motifs: fewer runs of a data kind than this say 'too few runs' and rank nothing")  # fmt: skip
    p.add_argument(
        "--top", type=positive_int, default=15, help="motifs: motifs listed per data kind"
    )
    return p


def _hparams(args) -> dict:
    return {k: getattr(args, k) for k in study.HP_KEYS if getattr(args, k, None) not in (None, "")}


def _only(args):
    return [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None


def _out(args, obj, text: str) -> None:
    print(json.dumps(obj, indent=1, default=str) if args.json else text)


def _one(args, what: str) -> str:
    if len(args.targets) != 1:
        raise ServiceError(f"{args.action} needs exactly one {what}", error_id="E-ARGS-INVALID")
    return args.targets[0]


def plan_text(p: dict) -> str:
    lines = [
        f"package {p['package']}: {p['original']['params']:,} parameters, {p['original']['flops']:,} FLOPs"
    ]
    for v in p["variants"]:
        extra = f" ({v['plain_op']}: {v['why']})" if v["plain_op"] else ""
        why = f"  [{v['reason']}]" if v["reason"] else ""
        lines.append(f"  {v['id']}  {v['status']:<12} {v['text']}{extra}{why}")
    n_ok = sum(v["status"] == "ok" for v in p["variants"])
    lines.append(
        f"{n_ok} variants + the original, {len(p['seeds'])} seeds, {p['epochs']} epochs each: {p['trials']} trainings"
    )
    if p["weak"]:
        lines.append("note: " + p["weak"])
    if p["ranked_epochs"] and p["ranked_epochs"] < p["epochs"]:
        lines.append(
            f"note: the design was ranked on {p['ranked_epochs']} epochs; every network here trains {p['epochs']}"
        )
    return "\n".join(lines)


def _follow(st: study.Studies, name: str, out) -> dict:
    last = -1
    g = st.get(name)
    while g["status"] == "running":
        d = g["progress"]["decided"]
        if d != last:
            print(
                f"[study] {name}: {d}/{g['progress']['total']} trainings decided",
                file=out,
                flush=True,
            )
            last = d
        time.sleep(st.poll)
        g = st.get(name)
    return g


def _motifs(args, ws: service.Workspace) -> int:
    roots = [str(ws.path(t, must_exist=True)) for t in args.targets] or [str(ws.root / "runs")]
    res = study_motifs.analyze(study_motifs.scan(roots), args.min_runs)
    folder = ws.root / study.DIR / "motifs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "motifs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (folder / "motifs.md").write_text(study_motifs.markdown(res, args.top), encoding="utf-8")
    (folder / "motifs.tex").write_text(study_motifs.latex_table(res, args.top), encoding="utf-8")
    _out(args, res, study_motifs.markdown(res, args.top))
    return 0


def run(args) -> int:
    ws = service.Workspace(args.workspace)
    jobs = service.Jobs(ws, args.jobs)
    st = study.Studies(trials.Trials(ws, jobs, any_folder=service.at_terminal()))
    st.poll = 1.0
    act = args.action
    try:
        if act == "list":
            rows = st.listing()
            _out(args, {"studies": rows}, "\n".join(f"{r['id']:<40} {r['status']:<9} {r['decided']}/{r['total']}  {r['package']}" for r in rows) or "no studies yet")  # fmt: skip
        elif act == "motifs":
            return _motifs(args, ws)
        elif act == "plan":
            p = st.plan(
                _one(args, "package"),
                _hparams(args),
                args.seeds,
                args.max_variants,
                _only(args),
                args.rank,
            )
            _out(args, p, plan_text(p))
        elif act == "ablate":
            if not args.data:
                raise ServiceError("ablate needs --data", error_id="E-ARGS-INVALID")
            g = st.start(_one(args, "package"), args.data, _hparams(args), args.seeds, args.max_variants,
                         _only(args), args.name, args.jobs, args.rank, driver=False)  # fmt: skip
            if not args.json:
                print(
                    f"[study] {g['id']}: {len(g['items'])} trainings, folder studies/{g['id']}",
                    flush=True,
                )
                n_ok = sum(v["status"] == "ok" for v in g["variants"])
                print("[study] " + study_stats.weak_words(len(g["seeds"]), n_ok), flush=True)
            try:
                g = _follow(st, g["id"], sys.stderr if args.json else sys.stdout)
            except KeyboardInterrupt:
                st.cancel(g["id"])
                print(f"stopped; run the same command again to go on ({g['id']})", file=sys.stderr)
                return 130
            files = st.export(g["id"])
            _out(args, {**g, "files": files}, study_stats.markdown(g["study"], g["analysis"]) + f"\nfiles: {', '.join(files.values())}")  # fmt: skip
            if g["status"] != "done":
                print(f"dlnet study: {g['error']}", file=sys.stderr)
            return 0 if g["status"] == "done" else 1
        else:
            name = _one(args, "study name")
            if act == "show":
                g = st.get(name)
                _out(
                    args, g, study_stats.markdown(g["study"], g["analysis"]) + study.deleted_note(g)
                )
            elif act == "export":
                files = st.export(name)
                _out(args, files, "\n".join(files.values()))
            else:
                g = st.cancel(name)
                _out(args, g, f"{name}: {g['status']}")
        return 0
    except ServiceError as e:
        print(f"dlnet study: {e}", file=sys.stderr)
        return 2
    finally:
        jobs.shutdown()
