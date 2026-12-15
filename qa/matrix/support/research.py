"""RES_<property>: what a researcher relies on, checked on the installed product.

seed | leakage | package | consistency | verdict | reproducible
Designs use an EPOCH budget (`-b 40ep`), the documented reproducible budget: a wall-clock budget
depends on the machine and is not expected to repeat.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import lib

BUDGET = "40ep"


def design(data, out, seed=1, budget=BUDGET, extra=()):
    argv = lib.design_argv(data, str(out), budget=budget, seed=seed, k=2)
    return lib.sh([*argv, *extra], timeout=800)


def board(out):
    return lib.read_json(Path(out) / "leaderboard.json") or {}


def digest(out):
    """What must repeat: ranking, names, params, every metric, the verdict."""
    b = board(out)
    keep = [{k: m.get(k) for k in ("rank", "name", "params", "val_mean", "val_noise", "test", "epochs", "n_runs")}
            for m in b.get("top_k", [])]  # fmt: skip
    return json.dumps(
        {"top": keep, "ref": b.get("reference"), "verdict": b.get("verdict")}, sort_keys=True
    )


def work():
    d = Path(os.environ["SCRATCH"]) / "research"
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed():
    rep = lib.Report("RES_SEED")
    w = work()
    data = lib.make_data("tab-binary", str(w / "d"))
    rc1, o1 = design(data, w / "a")
    rc2, o2 = design(data, w / "b")
    rep.check("both designs finish", rc1 == 0 and rc2 == 0, (o1 + o2)[-400:])
    rep.check(
        "same seed gives the same ranking and metrics",
        digest(w / "a") == digest(w / "b"),
        "digests differ:\n" + digest(w / "a")[:300] + "\n" + digest(w / "b")[:300],
    )
    rc3, _ = design(data, w / "c", seed=2)
    rep.check("a different seed also finishes", rc3 == 0, "")
    rep.check(
        "the leaderboard has a top-K and a reference",
        bool(board(w / "a").get("top_k")) and bool(board(w / "a").get("reference")),
        "",
    )
    return rep.done()


def leakage():
    rep = lib.Report("RES_LEAKAGE")
    import numpy as np

    w = work()
    rng = np.random.default_rng(3)
    n = 600
    X = rng.random((n, 4))
    y = rng.integers(0, 2, n)  # the label is independent of every feature
    p = w / "canary.csv"
    p.write_text(
        "a,b,c,d,y\n" + "\n".join(",".join(map(str, [*r, yy])) for r, yy in zip(X, y)) + "\n"
    )
    data = {"path": str(p), "target": "y", "plugin": "tabular"}
    rc, out = design(data, w / "o")
    rep.check("the canary design finishes", rc == 0, out[-300:])
    b = board(w / "o")
    top = (b.get("top_k") or [{}])[0]
    te = (top.get("test") or {}).get("accuracy", 1.0)
    rep.check(
        "test accuracy on pure noise stays near chance (<= 0.62)",
        te <= 0.62,
        f"test accuracy {te} on random labels: leakage?",
    )
    rep.check(
        "validation accuracy on pure noise stays near chance (<= 0.62)",
        top.get("val_mean", 1.0) <= 0.62,
        f"val {top.get('val_mean')}",
    )
    for r in b.get("reference", []):
        rep.check(f"reference {r['name']} at chance", r["test"]["accuracy"] <= 0.65, r)
    rep.check(
        "no win is claimed on noise",
        (b.get("verdict") or {}).get("beats_reference") is False,
        b.get("verdict"),
    )
    # the same rows twice (duplicates across the data) must not make the test score look good either
    dup = w / "dup.csv"
    lines = p.read_text().splitlines()
    dup.write_text("\n".join(lines + lines[1:]) + "\n")
    rc, out = design({**data, "path": str(dup)}, w / "o2")
    b2 = board(w / "o2")
    top2 = (b2.get("top_k") or [{}])[0]
    print(
        f"duplicated rows: test accuracy {(top2.get('test') or {}).get('accuracy')} (informational)"
    )
    rep.check("a design on duplicated rows finishes", rc == 0, out[-300:])
    return rep.done()


def package():
    rep = lib.Report("RES_PACKAGE")
    w = work()
    data = lib.make_data("tab-binary", str(w / "d"))
    rc, out = design(data, w / "o", budget="12s")
    pkgs = sorted(p for p in (w / "o").iterdir() if p.name.startswith("top") and p.is_dir())
    rep.check("a package was exported", rc == 0 and pkgs, out[-300:])
    pkg = pkgs[0]
    for f in ("model.py", "config.yaml", "train.py", "predict.py", "report.md", "core.py"):
        rep.check(f"package has {f}", (pkg / f).is_file(), "")
    # the model file is plain PyTorch: it must not import dlnet
    rep.check(
        "model.py does not import dlnet",
        "import dlnet" not in (pkg / "model.py").read_text()
        and "from dlnet" not in (pkg / "model.py").read_text(),
        "",
    )
    man = lib.read_json(pkg / "MANIFEST.sha256.json") or {}
    for name, h in (man.get("sha256") or {}).items():
        rep.check(
            f"manifest hash of {name}",
            hashlib.sha256((pkg / name).read_bytes()).hexdigest() == h,
            "file differs from its recorded hash",
        )
    env = {**os.environ}
    rc, out = lib.sh(
        [
            lib.DLNET,
            "run-script",
            str(pkg / "train.py"),
            "--data",
            data["path"],
            "--target",
            "y",
            "--epochs",
            "3",
        ],
        env=env,
        cwd=str(pkg),
        timeout=400,
    )
    rep.check(
        "the package trains on its own (train.py)",
        rc == 0 and (pkg / "model.pt").is_file(),
        out[-500:],
    )
    rc, out = lib.sh(
        [
            lib.DLNET,
            "run-script",
            str(pkg / "predict.py"),
            "--data",
            data["path"],
            "--out",
            str(w / "pred.csv"),
        ],
        cwd=str(pkg),
        timeout=300,
    )
    rows = (w / "pred.csv").read_text().splitlines() if (w / "pred.csv").is_file() else []
    rep.check(
        "the package predicts on its own (predict.py)", rc == 0 and len(rows) >= 200, out[-500:]
    )
    rc, out = lib.sh([lib.DLNET, "standalone", str(pkg)], timeout=300)
    rep.check("dlnet standalone accepts the package", rc == 0 and lib.TRACE not in out, out[-300:])
    return rep.done()


def consistency():
    rep = lib.Report("RES_CONSISTENCY")
    import re

    w = work()
    for kind in ("tab-binary", "tab-regression"):
        data = lib.make_data(kind, str(w / kind))
        rc, out = design(data, w / kind / "o", budget="30ep")
        b = board(w / kind / "o")
        rep.check(f"{kind}: design finishes", rc == 0 and b.get("top_k"), out[-300:])
        rep.check(
            f"{kind}: reference baselines are in reference/results.json",
            bool(lib.read_json(w / kind / "o" / "reference" / "results.json")),
            "",
        )
        v = b.get("verdict", {})
        rep.check(
            f"{kind}: val margin = top1 - best reference",
            abs(round(v["top1_val"] - v["best_reference_val"], 4) - round(v["val_margin"], 4))
            < 2e-4,
            v,
        )
        rep.check(
            f"{kind}: the best reference named in the verdict exists",
            v["best_reference"] in [r["name"] for r in b["reference"]],
            v,
        )
        for m in b["top_k"]:
            rpt = (w / kind / "o" / m["name"] / "report.md").read_text()
            val = re.search(r"Validation \(.*?\): (-?[0-9.]+)", rpt)
            rep.check(
                f"{kind}: {m['name']} report.md validation equals the leaderboard",
                bool(val) and abs(float(val.group(1)) - m["val_mean"]) < 6e-5,
                (val.group(1) if val else None, m["val_mean"]),
            )
            tst = re.search(r"Test \(mean over runs\): (-?[0-9.]+)", rpt)
            score = m["test"].get("score")
            rep.check(
                f"{kind}: {m['name']} report.md test equals the leaderboard",
                bool(tst)
                and score is not None
                and abs(abs(float(tst.group(1))) - abs(score)) < 6e-5,
                (tst.group(1) if tst else None, score),
            )
            rep.check(
                f"{kind}: {m['name']} params equal the config",
                f"{m['params']:,}" in rpt,
                m["params"],
            )
        md = (w / kind / "o" / "leaderboard.md").read_text()
        for m in b["top_k"]:
            rep.check(f"{kind}: leaderboard.md lists {m['name']}", m["name"] in md, "")
    return rep.done()


def verdict():
    rep = lib.Report("RES_VERDICT")
    w = work()
    for kind in ("tab-binary", "tab-multiclass", "tab-regression", "image"):
        data = lib.make_data(kind, str(w / kind))
        rc, out = design(data, w / kind / "o", budget="30ep")
        b = board(w / kind / "o")
        v = b.get("verdict") or {}
        md = (w / kind / "o" / "leaderboard.md").read_text()
        rep.check(
            f"{kind}: finishes with a verdict", rc == 0 and "beats_reference" in v, out[-300:]
        )
        rep.check(
            f"{kind}: the verdict section names the noise",
            "noise" in md.split("## Verdict")[-1],
            md[-400:],
        )
        if v.get("beats_reference"):
            rep.check(
                f"{kind}: a claimed win is larger than the noise",
                v["val_margin"] > v["val_noise"] and v["test_margin"] > 0,
                v,
            )
        else:
            rep.check(
                f"{kind}: no win is claimed, the text says so",
                "No significant win" in md or "not beat" in md.lower() or "within" in md.lower(),
                md.split("## Verdict")[-1][:300],
            )
        rep.check(
            f"{kind}: noise is positive",
            v.get("val_noise", 0) > 0 and v.get("test_noise", 0) > 0,
            v,
        )
    return rep.done()


def reproducible():
    rep = lib.Report("RES_REPRODUCIBLE")
    w = work()
    data = lib.make_data("tab-binary", str(w / "d"))
    for n in ("a", "b"):
        rc, out = design(data, w / n)
        rep.check(f"design {n} finishes", rc == 0, out[-300:])
    tex = [
        (w / n / "results.tex").read_text() if (w / n / "results.tex").is_file() else None
        for n in "ab"
    ]
    rep.check("results.tex exists", all(tex), "")
    norm = [
        re.sub(r"\\label\{tab:[^}]*\}", "", t or "") for t in tex
    ]  # the label holds the folder name
    rep.check(
        "results.tex is identical for the same seed",
        norm[0] == norm[1],
        "LaTeX table differs between two identical runs",
    )
    rc, ja = lib.sh([lib.DLNET, "latex", str(w / "a"), "--json"])
    rep.check("dlnet latex regenerates the table", rc == 0 and "\\begin" in ja, ja[-200:])
    nb = [json.loads((w / n / "baselines.ipynb").read_text()) for n in "ab"]
    src = [
        [
            ("".join(c["source"]) if isinstance(c["source"], list) else c["source"])
            for c in x["cells"]
        ]
        for x in nb
    ]
    rep.check(
        "the notebook cells are identical for the same seed", src[0] == src[1], "notebook differs"
    )
    rc, out = lib.sh([lib.DLNET, "notebook", str(w / "a"), "--data", data["path"], "--target", "y"])
    rep.check("dlnet notebook regenerates it", rc == 0, out[-200:])
    reports = []
    for n in "ab":
        top = min(p for p in (w / n).iterdir() if p.name.startswith("top1"))
        txt = (top / "report.md").read_text()
        reports.append("\n".join(line for line in txt.splitlines() if "Search time" not in line))
    rep.check(
        "report.md is identical for the same seed (search time aside)",
        reports[0] == reports[1],
        "report differs",
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit(
        {
            "seed": seed,
            "leakage": leakage,
            "package": package,
            "consistency": consistency,
            "verdict": verdict,
            "reproducible": reproducible,
        }[sys.argv[1]]()
    )
