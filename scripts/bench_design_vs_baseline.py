"""Does DLNet find designs that beat standard networks? (qa/reports/2.6.0/design-vs-baseline.md)

    python scripts/bench_design_vs_baseline.py [--datasets wine,digits,...] [--seeds 5] [--budget 60ep]
                                               [--out-dir qa/reports/2.6.0] [--quick]

For each dataset (all generated offline: scikit-learn's bundled sets and synthetic generators) and
each seed s, `dlnet design --seed s` runs with a fixed budget; its Top-1 is compared on the same
split with
  (a) the classical baselines of its leaderboard (best on VALIDATION, so no test peeking), and
  (b) standard networks of the same size class (zoo presets: MLP / ResMLP for vectors, small CNN /
      ResNet for maps, 1-D CNN / ResNet-1D for series), trained with search.eval_runs, i.e. the
      same epochs, hyper-parameters, split and run seeds as the Top-1, the best of them chosen on
      validation.
Per dataset the paired differences over the seeds go through dlnet/stats.py (paired t-test, Holm over
the two comparisons). Rule (skills/evaluate-honestly): "win" needs a positive difference that is
significant AND larger than the sampling noise of the test set (search.sampling_noise); "loss" is
the mirror image; everything else is "tie" (not shown either way, with 5 seeds the power is low).
Writes design-vs-baseline.json (raw) and design-vs-baseline.md. No network.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dlnet import cli, plugins, search, stats
from dlnet.zoo import core as zoo_core
from dlnet.zoo import cost, presets, space

ALPHA = 0.05
WIDTHS = (8, 16, 32, 64)
STANDARD = {  # zoo presets used as "a standard network", by input kind
    "vec": ["mlp", "resmlp"],
    "map": ["lenet", "resnet"],
    "ser": ["textcnn", "resnet1d"],
}


# ----------------------------------------------------------------------------- datasets (offline)
def _table(folder: Path, name: str, X, y) -> tuple[Path, list[str]]:
    import pandas as pd

    df = pd.DataFrame(np.asarray(X), columns=[f"f{i}" for i in range(np.asarray(X).shape[1])])
    df["y"] = y
    path = folder / f"{name}.csv"
    df.to_csv(path, index=False)
    return path, ["--target", "y"]


def _sk(loader):
    def build(folder: Path):
        X, y = loader(return_X_y=True)
        return _table(folder, loader.__name__.removeprefix("load_"), X, y)

    return build


def _sklearn_loaders():
    from sklearn import datasets

    return {
        "wine": datasets.load_wine,
        "breast_cancer": datasets.load_breast_cancer,
        "digits": datasets.load_digits,
        "diabetes": datasets.load_diabetes,
    }


def _digits_image(folder: Path):
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    path = folder / "digits_image.npz"
    np.savez(path, X=X.reshape(-1, 8, 8).astype("float32"), y=y)
    return path, []


def _series(folder: Path):
    """3 classes of noisy sinusoids (frequency 2, 3 or 5 cycles, random phase and amplitude)."""
    rng = np.random.default_rng(0)
    n, t = 360, 64
    y = np.repeat(np.arange(3), n // 3)
    freq = np.array([2.0, 3.0, 5.0])[y]
    x = np.arange(t)[None, :] / t
    X = rng.uniform(0.7, 1.3, (n, 1)) * np.sin(
        2 * np.pi * freq[:, None] * x + rng.uniform(0, 6.28, (n, 1))
    )
    X = (X + rng.normal(scale=0.8, size=X.shape)).astype("float32")[..., None]
    path = folder / "series.npz"
    np.savez(path, X=X, y=y)
    return path, []


def _hsi_scene(folder: Path):
    """A synthetic 48 x 48 scene with 4 land-cover blocks, 40 bands (as tests/conftest.py)."""
    rng = np.random.default_rng(0)
    h = w = 48
    gt = np.zeros((h, w), dtype=np.int64)
    gt[: h // 2, : w // 2], gt[: h // 2, w // 2 :] = 1, 2
    gt[h // 2 :, : w // 2], gt[h // 2 :, w // 2 :] = 3, 4
    base = np.cumsum(rng.normal(size=(4, 40)), axis=1)
    cube = (base[gt - 1] + rng.normal(scale=0.8, size=(h, w, 40))).astype("float32")
    path = folder / "hsi_scene.npz"
    np.savez(path, cube=cube, gt=gt)
    return path, ["--split", "block"]  # a pixel split leaks neighbours (skills/evaluate-honestly)


def builders() -> dict:
    out = {name: _sk(fn) for name, fn in _sklearn_loaders().items()}
    out.update({"digits_image": _digits_image, "series": _series, "hsi_scene": _hsi_scene})
    return out


# ----------------------------------------------------------------------------- statistics
def judge(a, b, noise: float) -> dict:
    """a (the Top-1) against b (a baseline) on paired runs: difference, p, and the verdict rule.
    A verdict needs p < ALPHA (after the caller's Holm step) AND |difference| above `noise`."""
    r = stats.paired(a, b)
    return {**r, "noise": float(noise)}


def decide(rows: list[dict]) -> list[dict]:
    """Holm over the comparisons of one dataset, then win / tie / loss for each."""
    adj = stats.holm([r["p"] for r in rows])
    for r, p in zip(rows, adj, strict=True):
        r["p_adj"] = p
        if r["diff"] is None or p is None or p >= ALPHA or abs(r["diff"]) <= r["noise"]:
            r["verdict"] = "tie"
            if r["diff"] is not None and abs(r["diff"]) > r["noise"]:  # not shown, but not small
                r["note"] = "behind, not significant" if r["diff"] < 0 else "ahead, not significant"
        else:
            r["verdict"] = "win" if r["diff"] > 0 else "loss"
    return rows


# ----------------------------------------------------------------------------- one dataset
def _searched(top1: dict) -> dict:
    """lr / wd / batch the Top-1's runs were trained with."""
    hp = top1["hyperparameters"]
    s = (hp.get("source") or {}).get("searched")
    if s:
        return {"lr": s["lr"], "wd": s["wd"], "batch": s["batch"]}
    return {"lr": hp["lr"], "wd": hp["weight_decay"], "batch": hp["batch_size"]}


def standard_networks(plugin, data, top1, log) -> list[dict]:
    """The standard networks for this input, each in the width whose size is closest to the
    Top-1's, trained and scored with search.eval_runs (same protocol as the Top-1's own runs)."""
    kind, dims, head = plugin.zoo_input(data)
    train, rng = _searched(top1), np.random.default_rng(0)
    out = []
    for name in STANDARD.get(kind, []):
        best = None
        for w in WIDTHS:
            spec = presets.presets(kind, dims, head, w).get(name)
            if spec is None:
                continue
            try:
                p = zoo_core.check(spec, kind, dims)["params"]
            except ValueError:
                continue
            gap = abs(math.log(max(p, 1) / max(top1["params"], 1)))
            if best is None or gap < best[0]:
                best = (gap, w, spec)
        if best is None:
            log(f"[bench] preset {name}: does not fit this input")
            continue
        cfg = space._candidate(
            best[2], kind, dims, data["out_dim"], head, {}, rng, 10**12, "standard"
        )
        if cfg is None:
            continue
        cfg.update(train)
        vals, tests, secs, _ = search.eval_runs(
            cfg, [data], plugin.build_model, top1["epochs"], top1["n_runs"], float("inf")
        )
        if not vals:
            log(f"[bench] preset {name}: no run could be scored")
            continue
        c = cost.model_cost(
            plugin.build_model(cfg, data["in_dim"], data["out_dim"]), dims, kind=kind
        )
        out.append({"name": name, "width": best[1], "params": c["params"], "flops": c["flops"],
                    "val": float(np.mean(vals)), "test": float(np.mean([t["score"] for t in tests])),
                    "seconds": round(secs, 1), "n_runs": len(vals)})  # fmt: skip
    return out


def run_one(name, build, seed, workdir: Path, design_args: list[str], log) -> dict:
    """One seed of one dataset: design, then the baselines on the same split."""
    folder = workdir / name
    folder.mkdir(parents=True, exist_ok=True)
    path, extra = build(folder)
    argv = ["--data", str(path), *extra, "--seed", str(seed), "--threads", "1", *design_args]
    out = folder / f"seed{seed}"
    t0 = time.time()
    rc = cli.main(["design", *argv, "--out", str(out)])
    design_s = time.time() - t0
    board = json.loads((out / "leaderboard.json").read_text())
    top1 = board["top_k"][0]
    search_top = {"search_epochs": top1["epochs"], "search_test": top1["test"]["score"],
                  "search_val": top1["val_mean"]}  # fmt: skip
    fin = top1.get("final_train")
    if fin:  # score the Top-1 as retrained; the standard networks then get the same epochs
        top1 = {**top1, "epochs": fin["epochs"], "val_mean": fin["val"], "test": fin["test"]}
        search_top["final_epochs"] = fin["epochs"]
    ref = max(board["reference"], key=lambda r: r["val"])
    parsed = cli.build_parser().parse_args(["design", *argv, "--out", str(out)])
    plugin = (
        plugins.route(str(path)) if parsed.plugin == "auto" else plugins.get_plugin(parsed.plugin)
    )
    data = plugin.prepare(parsed)
    t1 = time.time()
    nets = standard_networks(plugin, data, top1, log)
    best_net = max(nets, key=lambda r: r["val"]) if nets else None
    return {
        "seed": seed, "rc": rc, "metric": board.get("metric"), "primary": data["primary"],
        "n_val": len(data["yva"]), "n_test": len(data["yte"]),
        "top1": {"name": top1["name"], "test": top1["test"]["score"], "val": top1["val_mean"],
                 "params": top1["params"], "flops": top1["flops"], "epochs": top1["epochs"],
                 "n_runs": top1["n_runs"], **search_top},
        "classical": {"name": ref["name"], "val": ref["val"], "test": ref["test"]["score"],
                      "all": {r["name"]: r["test"]["score"] for r in board["reference"]}},
        "standard": nets, "standard_best": best_net,
        "design_beats_reference": bool(board["verdict"]["beats_reference"]),
        "design_seconds": round(design_s, 1), "baseline_seconds": round(time.time() - t1, 1),
    }  # fmt: skip


def summarize(name: str, rows: list[dict]) -> dict:
    """Paired statistics over the seeds of one dataset."""
    top = [r["top1"]["test"] for r in rows]
    cls = [r["classical"]["test"] for r in rows]
    std = [r["standard_best"]["test"] if r["standard_best"] else float("nan") for r in rows]
    noise = float(
        np.mean([search.sampling_noise(r["top1"]["test"], r["primary"], r["n_test"]) for r in rows])
    )
    comps = {"classical": judge(top, cls, noise)}
    if all(r["standard_best"] for r in rows):
        comps["standard"] = judge(top, std, noise)
    decide(list(comps.values()))
    return {
        "dataset": name, "seeds": len(rows), "metric": rows[0]["metric"], "primary": rows[0]["primary"],
        "n_test": rows[0]["n_test"],
        "top1_test_mean": float(np.mean(top)), "top1_test_std": float(np.std(top)),
        "classical_test_mean": float(np.mean(cls)),
        "standard_test_mean": float(np.mean(std)) if "standard" in comps else None,
        "comparisons": comps,
        "top1_params": float(np.mean([r["top1"]["params"] for r in rows])),
        "top1_flops": float(np.mean([r["top1"]["flops"] for r in rows])),
        "standard_params": float(np.mean([r["standard_best"]["params"] for r in rows if r["standard_best"]])) if "standard" in comps else None,
        "standard_flops": float(np.mean([r["standard_best"]["flops"] for r in rows if r["standard_best"]])) if "standard" in comps else None,
        "design_beats_reference": sum(r["design_beats_reference"] for r in rows),
        "design_seconds": float(sum(r["design_seconds"] for r in rows)),
        "baseline_seconds": float(sum(r["baseline_seconds"] for r in rows)),
        "runs": rows,
    }  # fmt: skip


# ----------------------------------------------------------------------------- report
def _fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def _big(x):
    return "-" if x is None else f"{x:,.0f}"


def markdown(results: list[dict], meta: dict) -> str:
    L = ["# Design versus baseline (generated by scripts/bench_design_vs_baseline.py)", ""]
    L.append(f"Budget `{meta['budget']}`, {meta['seeds']} seeds per dataset, `{meta['design_args']}`; "
             f"{meta['platform']}, Python {meta['python']}, DLNet {meta['version']}, torch {meta['torch']}. "
             "Offline data only (scikit-learn bundled sets and synthetic generators).")  # fmt: skip
    L += [
        "",
        (
            "Test score = the dataset's primary metric (higher is better; RMSE is negated). "
            "Win / tie / loss: paired t-test over the seeds, Holm over the two comparisons, and the "
            "difference must exceed the sampling noise of the test set (`search.sampling_noise`). "
            "A tie means the difference is not shown either way."
        ),
        "",
    ]
    L += ["| dataset | metric | DLNet top-1 | classical (best on val) | vs classical | standard net (best on val) | vs standard | params top-1 / standard | FLOPs top-1 / standard | design s | baselines s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in results:
        c, s = r["comparisons"]["classical"], r["comparisons"].get("standard")
        cw = c["verdict"] + (f" ({c['note']})" if c.get("note") else "")
        sw = s and s["verdict"] + (f" ({s['note']})" if s.get("note") else "")
        L.append(
            f"| {r['dataset']} | {r['primary']} | {_fmt(r['top1_test_mean'])} ± {_fmt(r['top1_test_std'])} "
            f"| {_fmt(r['classical_test_mean'])} | **{cw}** (Δ {_fmt(c['diff'])}, p {_fmt(c['p_adj'], 3)}) "
            f"| {_fmt(r['standard_test_mean'])} | " + (f"**{sw}** (Δ {_fmt(s['diff'])}, p {_fmt(s['p_adj'], 3)})" if s else "-")
            + f" | {_big(r['top1_params'])} / {_big(r['standard_params'])} | {_big(r['top1_flops'])} / {_big(r['standard_flops'])} "
            f"| {r['design_seconds']:.0f} | {r['baseline_seconds']:.0f} |"
        )  # fmt: skip
    tally = {
        "classical": {"win": 0, "tie": 0, "loss": 0},
        "standard": {"win": 0, "tie": 0, "loss": 0},
    }
    for r in results:
        for k, v in r["comparisons"].items():
            tally[k][v["verdict"]] += 1
    L += ["", "## Tally (datasets)", "",
          f"- against the classical baselines: {tally['classical']['win']} win, {tally['classical']['tie']} tie, {tally['classical']['loss']} loss",
          f"- against the standard networks: {tally['standard']['win']} win, {tally['standard']['tie']} tie, {tally['standard']['loss']} loss"]  # fmt: skip
    L += ["", "## Where DLNet does not win", ""]
    none = True
    for r in results:
        for k, v in r["comparisons"].items():
            if v["verdict"] != "win":
                none = False
                L.append(f"- **{r['dataset']}** vs {k}: {v['verdict']} (Δ {_fmt(v['diff'])}, noise {_fmt(v['noise'])}, "
                         f"p {_fmt(v['p_adj'], 3)}); design's own rule beat its classical references in "
                         f"{r['design_beats_reference']} of {r['seeds']} seeds.")  # fmt: skip
    if none:
        L.append("- none: every comparison is a win.")
    L += ["", "## Reading the table", ""]
    for r in results:
        eps = sorted(x["top1"]["epochs"] for x in r["runs"])
        sd = r["top1_test_std"]
        L.append(f"- **{r['dataset']}**: top-1 trained {eps[0]}-{eps[-1]} epochs (budget `{meta['budget']}`), "
                 f"seed-to-seed std of its test score {_fmt(sd)}; worst seed {_fmt(min(x['top1']['test'] for x in r['runs']))}, "
                 f"best {_fmt(max(x['top1']['test'] for x in r['runs']))}.")  # fmt: skip
    L += ["", ("A `tie` is the absence of a shown difference, not equality: with 5 seeds the test has little power, "
           "so a large mean gap with a large spread stays a tie (flagged `behind` / `ahead`). Read the per-seed rows."),
          "", "## Per seed", "",
          "| dataset | seed | top-1 | epochs | runs | test | classical (best on val) | test | standard (best on val) | test | design s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in results:
        for x in r["runs"]:
            sb = x["standard_best"]
            L.append(f"| {r['dataset']} | {x['seed']} | {x['top1']['name']} | {x['top1']['epochs']} | {x['top1']['n_runs']} "
                     f"| {_fmt(x['top1']['test'])} | {x['classical']['name']} | {_fmt(x['classical']['test'])} "
                     f"| {sb['name'] if sb else '-'} | {_fmt(sb['test']) if sb else '-'} | {x['design_seconds']:.0f} |")  # fmt: skip
    L += ["", "Raw numbers per seed: `design-vs-baseline.json`."]
    return "\n".join(L) + "\n"


def write(results, meta, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "design-vs-baseline.json").write_text(
        json.dumps({"meta": meta, "datasets": results}, indent=1)
    )
    (out_dir / "design-vs-baseline.md").write_text(markdown(results, meta))


def main(argv=None) -> int:
    import tempfile

    import torch

    from dlnet import __version__

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--datasets", default="all", help="comma separated, or all: " + ", ".join(builders())
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", default="60ep")
    ap.add_argument("--zoo", type=int, default=6)
    ap.add_argument("--per-family", type=int, default=1)
    ap.add_argument("--evolve", type=int, default=0)
    ap.add_argument(
        "--final-share", type=float, default=0.0,
        help="design --final-share: score the Top-1 after the retrain (search numbers kept as search_*)",
    )  # fmt: skip
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "qa" / "reports" / "2.6.0"),
    )
    ap.add_argument(
        "--quick", action="store_true", help="wine only, 2 seeds, 6 epochs (a smoke run)"
    )
    ap.add_argument(
        "--redo-md",
        action="store_true",
        help="rebuild the statistics and the markdown from design-vs-baseline.json (no training)",
    )
    a = ap.parse_args(argv)
    if a.redo_md:
        raw = json.loads((Path(a.out_dir) / "design-vs-baseline.json").read_text())
        write(
            [summarize(d["dataset"], d["runs"]) for d in raw["datasets"]],
            raw["meta"],
            Path(a.out_dir),
        )
        return 0
    if a.quick:
        a.datasets, a.seeds, a.budget, a.zoo = "wine", 2, "40ep" if a.final_share else "6ep", 1
    avail = builders()
    names = list(avail) if a.datasets == "all" else a.datasets.split(",")
    unknown = [n for n in names if n not in avail]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {sorted(avail)}")
    design_args = ["--budget", a.budget, "--topk", "1", "--zoo", str(a.zoo), "--per-family", str(a.per_family),
                   "--evolve", str(a.evolve), "--no-proxies"]  # fmt: skip
    if a.final_share:
        design_args += ["--final-share", str(a.final_share)]
    log = print
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            rows = []
            for s in range(a.seeds):
                log(f"[bench] {name} seed {s}")
                rows.append(run_one(name, avail[name], s, Path(tmp), design_args, log))
            results.append(summarize(name, rows))
            log(f"[bench] {name}: vs classical {results[-1]['comparisons']['classical']['verdict']}, "
                f"vs standard {results[-1]['comparisons'].get('standard', {}).get('verdict', '-')}")  # fmt: skip
    meta = {"budget": a.budget, "seeds": a.seeds, "design_args": " ".join(design_args),
            "platform": platform.platform(), "python": platform.python_version(),
            "version": __version__, "torch": torch.__version__}  # fmt: skip
    write(results, meta, Path(a.out_dir))
    log(f"[bench] wrote {Path(a.out_dir) / 'design-vs-baseline.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
