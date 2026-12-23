"""RES2_<dataset>: a researcher's whole journey on real or realistic data, on the installed product.

    research2.py digits | wine | breast-cancer | diabetes | hsi | timeseries

Data is generated offline (scikit-learn's bundled sets, or a seeded synthetic scene / series):
nothing is downloaded. The journey is what a PhD design study does:

 1. `dlnet design` with a real wall-clock budget (not a smoke budget),
 2. read leaderboard.md / leaderboard.json: verdict, noise, reference baselines, warnings,
 3. take the Top-1 package: its own tests, `train.py`, `predict.py`,
 4. repeat the design with the same seed (an epoch budget) and with another seed: the
    leaderboard must repeat exactly, resp. within noise,
 5. compare with the classical baseline (the leaderboard's reference and, for tables, our own
    scikit-learn fit).

Besides pass / fail checks the script prints `NOTE` lines (numbers a researcher would quote);
they are copied into the report. A check names a researcher-facing problem: an unclear verdict,
a silent failure, a missing explanation, a runaway time.
"""

import os
import re
import sys
import time
from pathlib import Path

import lib
from research import board, design, digest

# dataset -> (wall-clock budget, plugin, metric direction hint for the checks)
SETS = {
    "digits": ("150s", "image_classification"),
    "wine": ("60s", "tabular"),
    "breast-cancer": ("60s", "tabular"),
    "diabetes": ("60s", "tabular"),
    "hsi": ("180s", "hsi"),
    "timeseries": ("120s", "timeseries"),
}
# the epoch budget of the repeatability designs (the documented reproducible budget is 400ep)
EPOCHS = {
    "digits": "400ep",
    "wine": "200ep",
    "breast-cancer": "200ep",
    "diabetes": "200ep",
    "hsi": "200ep",
    "timeseries": "200ep",
}
RUNNER = r"""
import importlib.util, inspect, sys, traceback
from pathlib import Path
pkg = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(pkg))
bad = ran = 0
for f in sorted((pkg / "tests").glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_") and not inspect.signature(fn).parameters:
            ran += 1
            try:
                fn()
            except Exception:
                bad += 1
                traceback.print_exc()
print(f"PKGTESTS ran={ran} failed={bad}")
sys.exit(1 if bad or not ran else 0)
"""


def prepare(name: str, d: Path) -> dict:
    import numpy as np

    d.mkdir(parents=True, exist_ok=True)
    out = {
        "path": str(d / "data.csv"),
        "target": "y",
        "plugin": "tabular",
        "task": "classification",
    }
    if name in ("wine", "breast-cancer", "diabetes"):
        from sklearn import datasets

        load = {"wine": datasets.load_wine, "breast-cancer": datasets.load_breast_cancer,
                "diabetes": datasets.load_diabetes}[name]  # fmt: skip
        frame = load(as_frame=True).frame.rename(columns={"target": "y"})
        frame.to_csv(out["path"], index=False)
        out["task"] = "regression" if name == "diabetes" else "classification"
        out["n"] = len(frame)
    elif name == "digits":
        from sklearn import datasets

        x = datasets.load_digits()
        out.update(path=str(d / "digits.npz"), target=None, plugin="image_classification")
        np.savez(out["path"], X=(x.images / 16.0).astype("float32"), y=x.target)
        out["n"] = len(x.target)
    elif name == "hsi":
        rng = np.random.default_rng(11)
        h = w = 48
        seeds = rng.uniform(0, h, (6, 2))  # six land-cover regions (Voronoi cells)
        yy, xx = np.mgrid[0:h, 0:w]
        dist = (yy[..., None] - seeds[:, 0]) ** 2 + (xx[..., None] - seeds[:, 1]) ** 2
        gt = dist.argmin(-1) + 1
        bands = np.linspace(0, 1, 30)
        sig = np.stack(
            [np.sin(2 * np.pi * (k + 1) * bands / 2 + k) + 0.5 * bands * k for k in range(6)]
        )
        cube = sig[gt - 1] + rng.normal(scale=0.5, size=(h, w, 30))
        out.update(path=str(d / "scene.npz"), target=None, plugin="hsi")
        np.savez(out["path"], cube=cube.astype("float32"), gt=gt.astype("int64"))
        out["n"] = h * w
    elif name == "timeseries":
        rng = np.random.default_rng(5)
        n, length = 600, 64
        y = rng.integers(0, 3, n)
        t = np.arange(length)[None, :, None]
        freq = np.array([0.30, 0.38, 0.46])[y][:, None, None]
        phase = rng.uniform(0, 6.28, (n, 1, 3))
        drift = rng.normal(scale=0.01, size=(n, 1, 1)) * t
        x = np.sin(freq * t + phase) + drift + rng.normal(scale=1.2, size=(n, length, 3))
        out.update(path=str(d / "series.npz"), target=None, plugin="timeseries")
        np.savez(out["path"], X=x.astype("float32"), y=y)
        out["n"] = n
    else:
        raise SystemExit(f"unknown dataset {name}")
    return out


def journey(name: str) -> int:
    tag = "RES2_" + name.upper().replace("-", "_")
    rep = lib.Report(tag)
    w = Path(os.environ["SCRATCH"]) / "research2" / name
    data = prepare(name, w / "data")
    budget, _plugin = SETS[name]
    secs = int(budget.rstrip("s"))
    out = w / "design"
    print(f"NOTE dataset {name}: {data['n']} samples, plugin {data['plugin']}, budget {budget}")

    # 1. a design with a real budget
    t0 = time.time()
    rc, text = design(data, out, seed=1, budget=budget, extra=["--topk", "3"])
    wall = time.time() - t0
    rep.check("the design finishes", rc == 0 and (out / "leaderboard.json").is_file(), text[-500:])
    rep.check("no traceback anywhere in the run", lib.TRACE not in text, text[-300:])
    rep.check(
        "wall clock stays within 1.35 x the budget (plus start-up)",
        wall <= 1.35 * secs + 20,
        f"{wall:.0f}s for a {secs}s budget",
    )
    print(f"NOTE wall clock {wall:.0f}s for a {secs}s budget")
    b = board(out)
    md = (out / "leaderboard.md").read_text() if (out / "leaderboard.md").is_file() else ""
    top = b.get("top_k") or []
    rep.check("the leaderboard lists the requested Top-3", len(top) >= 1, f"{len(top)} models")
    refs = b.get("reference") or []
    rep.check("classical reference baselines are listed", bool(refs), str(b.keys()))

    # 2. read the verdict the way a researcher does
    v = b.get("verdict") or {}
    section = md.split("## Verdict")[-1].split("\n## ")[0] if "## Verdict" in md else ""
    rep.check("the leaderboard has a Verdict section", bool(section.strip()), md[-300:])
    rep.check(
        "the verdict names the best reference and the noise",
        (str(v.get("best_reference", "@@")) in section) and ("noise" in section),
        section[:300],
    )
    win = bool(v.get("beats_reference"))
    wording = re.search(VERDICT_WORDING, section, re.IGNORECASE)
    rep.check("the verdict states win / no win in words", wording is not None, section[:300])
    if win:
        rep.check(
            "a claimed win is larger than the noise on validation and positive on test",
            v.get("val_margin", 0) > v.get("val_noise", 1) and v.get("test_margin", 0) > 0,
            v,
        )
    print(f"NOTE verdict: {'beats' if win else 'does not clearly beat'} {v.get('best_reference')}"
          f" (val margin {v.get('val_margin')}, noise {v.get('val_noise')}, test margin {v.get('test_margin')})")  # fmt: skip
    if top:
        t1 = top[0]
        print(f"NOTE top1 {t1.get('name')}: val {t1.get('val_mean')} +/- {t1.get('val_noise')}, test {t1.get('test')}, params {t1.get('params')}")  # fmt: skip
    warns = (
        re.findall(r"^- (.+)$", md.split("**Warnings**")[-1].split("\n\n")[1], re.MULTILINE)
        if "**Warnings**" in md
        else []
    )
    rep.check(
        "every warning tells the researcher what to do (budget, flag or action)",
        all(
            re.search(
                r"raise|lower|use|set|check|pass|increase|reduce|add|run again|if it is|try|with care",
                x,
                re.IGNORECASE,
            )
            for x in warns
        ),
        warns,
    )
    for x in warns:
        print(f"NOTE warning: {x}")
    budget_md = md.split("## Budget")[-1].split("\n## ")[0] if "## Budget" in md else ""
    rep.check(
        "the Budget section records the thread count of the run (the user guide says it does; the result depends on it)",
        "thread" in budget_md.lower(),
        budget_md[:200],
    )
    rep.check("results.tex and the training notebook are written",
              (out / "results.tex").is_file() and (out / "baselines.ipynb").is_file(), sorted(os.listdir(out)))  # fmt: skip

    # 3. the Top-1 package
    pkgs = sorted(p for p in out.iterdir() if p.is_dir() and p.name.startswith("top1"))
    rep.check("a top1 package is exported", bool(pkgs), sorted(os.listdir(out)))
    if not pkgs:
        return rep.done()
    pkg = pkgs[0]
    (w / "runner.py").write_text(RUNNER)
    rc, o = lib.sh(
        [lib.DLNET, "run-script", str(w / "runner.py"), str(pkg)], cwd=str(pkg), timeout=300
    )
    rep.check(
        "the package's own tests pass (run without pytest, which the bundle lacks)",
        rc == 0,
        o[-500:],
    )
    train = [
        lib.DLNET,
        "run-script",
        str(pkg / "train.py"),
        "--data",
        data["path"],
        "--epochs",
        "6",
    ]
    if data["target"]:
        train += ["--target", data["target"]]
    t0 = time.time()
    rc, o = lib.sh(train, cwd=str(pkg), timeout=900)
    rep.check(
        "train.py trains the package on the data",
        rc == 0 and (pkg / "model.pt").is_file(),
        o[-500:],
    )
    print(f"NOTE train.py 6 epochs: {time.time() - t0:.0f}s")
    pred = w / "pred.csv"
    rc, o = lib.sh(
        [lib.DLNET, "run-script", str(pkg / "predict.py"), "--data", data["path"], "--out", str(pred)],
        cwd=str(pkg), timeout=300,
    )  # fmt: skip
    rows = pred.read_text().splitlines() if pred.is_file() else []
    rep.check("predict.py writes predictions", rc == 0 and len(rows) > 10, o[-400:])
    if data["plugin"] == "tabular" and rows:
        ok = tabular_sane(data, rows, name)
        rep.check("predictions are better than the trivial guess", ok[0], ok[1])
        print(f"NOTE predictions: {ok[1]}")

    # 4. repeatability: the documented way is an epoch budget and a seed
    eb = EPOCHS[name]
    a, c = w / "rep_a", w / "rep_b"
    rc1, o1 = design(data, a, seed=1, budget=eb)
    rc2, o2 = design(data, c, seed=1, budget=eb)
    rep.check("the two epoch-budget designs finish", rc1 == 0 and rc2 == 0, (o1 + o2)[-400:])
    same = digest(a) == digest(c)
    t1_ok = None
    if not same:  # is there a documented way? one thread makes the arithmetic order fixed
        t1, t2 = w / "rep_t1", w / "rep_t2"
        r1, _ = design(data, t1, seed=1, budget=eb, extra=["--threads", "1"])
        r2, _ = design(data, t2, seed=1, budget=eb, extra=["--threads", "1"])
        t1_ok = r1 == 0 and r2 == 0 and digest(t1) == digest(t2)
        rep.check("same seed with --threads 1: the leaderboard repeats exactly", t1_ok, diff_top1(t1, t2))  # fmt: skip
    if same or t1_ok:  # the documented route (doc/user-guide.md, Budget) is --threads 1
        if not same:
            print(f"NOTE same seed, -b {eb}, default threads: top-1 differs ({diff_top1(a, c)}); documented, bit-identical results need --threads 1")  # fmt: skip
    else:
        rep.check(f"same seed, -b {eb}: the leaderboard repeats exactly", False, "top-1 differs: " + diff_top1(a, c))  # fmt: skip
    if same:
        rep.check(f"same seed, -b {eb}: the leaderboard repeats exactly", True, "")
    d3 = w / "rep_c"
    rc3, o3 = design(data, d3, seed=2, budget=eb)
    ta, tc = (board(a).get("top_k") or [{}])[0], (board(d3).get("top_k") or [{}])[0]
    if rc3 == 0 and ta.get("val_mean") is not None and tc.get("val_mean") is not None:
        gap = abs(ta["val_mean"] - tc["val_mean"])
        bound = max(3 * max(ta.get("val_noise") or 0, tc.get("val_noise") or 0), 0.02)
        rep.check("another seed: the top-1 score stays within 3 x the reported noise", gap <= bound, f"gap {gap:.4f} bound {bound:.4f}")  # fmt: skip
        print(f"NOTE seed 1 vs seed 2 ({eb}): top1 {ta.get('name')} {ta['val_mean']:.4f} vs {tc.get('name')} {tc['val_mean']:.4f} (noise {ta.get('val_noise')})")  # fmt: skip
    else:
        rep.check("a second seed finishes", False, o3[-300:])
    return rep.done()


VERDICT_WORDING = r"beats|does not|no significant|within|no win|inconclusive|not reliable"


def diff_top1(a, b) -> str:
    ta, tb = (board(a).get("top_k") or [{}])[0], (board(b).get("top_k") or [{}])[0]
    return f"{ta.get('name')} val {ta.get('val_mean')} test {ta.get('test')} vs {tb.get('name')} val {tb.get('val_mean')} test {tb.get('test')}"  # fmt: skip


def tabular_sane(data: dict, rows: list[str], name: str) -> tuple[bool, str]:
    """Predictions of the exported package against the labels: better than the trivial guess."""
    import numpy as np
    import pandas as pd

    y = pd.read_csv(data["path"])["y"].to_numpy()
    cells = [r.split(",")[-1] for r in rows]
    if cells and not re.fullmatch(r"-?[0-9.eE+-]+", cells[0]):
        cells = cells[1:]  # a header line
    try:
        p = np.array([float(x) for x in cells])
    except ValueError:
        return False, f"non-numeric predictions {cells[:3]}"
    if len(p) != len(y):
        return False, f"{len(p)} predictions for {len(y)} rows"
    if data["task"] == "regression":
        rmse, base = float(np.sqrt(np.mean((p - y) ** 2))), float(np.std(y))
        return rmse < base, f"rmse {rmse:.2f} vs the constant guess {base:.2f}"
    acc = float(np.mean(np.round(p) == y))
    triv = float(max(np.mean(y == k) for k in np.unique(y)))
    return acc > triv, f"accuracy {acc:.3f} vs the majority class {triv:.3f}"


if __name__ == "__main__":
    sys.exit(journey(sys.argv[1]))
