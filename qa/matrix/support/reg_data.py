"""REG_BUG_<nnn> for the data defects of 2.19.0 that a user of the INSTALLED program can see.

    reg_data.py 087 | 089 | 090 | 092 | 093 | 094 | 095 | 096 | 097

Same rules as `reg_checks.py` (which dispatches here): the shortest thing a person types, RED on a
release with the bug, GREEN on the one that fixed it, no GPU, no agent, no network. Fixed data (a
seeded generator), small designs (an epoch budget, one thread, CPU).
"""

import csv
import math
import os
import random
from pathlib import Path

import lib

D = lib.DLNET
FAST = ["--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies", "--threads", "1",
        "--device", "cpu"]  # fmt: skip


def setup(tag: str):
    rep = lib.Report(f"REG_BUG_{tag}")
    w = Path(os.environ["SCRATCH"]) / f"reg{tag}"
    w.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DLNET_WORKSPACE": str(w)}  # data, runs and packages are inside it
    return rep, w, env


def design(rep, w, env, data, target, name="out", extra=(), budget="12ep"):
    """`dlnet design`; returns (package folder or None, output)."""
    out = w / name
    argv = [D, "design", "-d", str(data), "-b", budget, "-k", "1", "-o", str(out), "--seed", "1"]
    if target:
        argv += ["-t", target]
    rc, text = lib.sh([*argv, *FAST, *extra], env=env, cwd=str(w), timeout=900)
    pkgs = sorted(out.glob("**/model.py"))
    rep.check(f"design on {Path(data).name} finishes with a package",
              rc == 0 and bool(pkgs) and lib.TRACE not in text, text[-400:])  # fmt: skip
    return (pkgs[0].parent if pkgs else None), text


def train(rep, w, env, pkg, data, target, epochs=20):
    argv = [D, "run-script", str(pkg / "train.py"), "--data", str(data), "--epochs", str(epochs)]
    if target:
        argv += ["--target", target]
    rc, text = lib.sh(argv, env=env, cwd=str(pkg), timeout=900)
    ok = rc == 0 and (pkg / "model.pt").is_file() and lib.TRACE not in text
    rep.check(f"train.py trains on {Path(data).name}", ok, text[-400:])
    return text


def predict(w, env, pkg, data, out_name="pred.csv", timeout=300):
    out = w / out_name
    rc, text = lib.sh([D, "run-script", str(pkg / "predict.py"), "--data", str(data), "--out",
                       str(out)], env=env, cwd=str(pkg), timeout=timeout)  # fmt: skip
    return rc, text, out


def column(path: Path):
    """The last column of a predictions file as floats (a header line is skipped)."""
    cells = []
    for row in csv.reader(path.read_text(encoding="utf-8").splitlines()):
        if not row:
            continue
        try:
            cells.append(float(row[-1].replace(",", ".")))
        except ValueError:
            continue
    return cells


def b095():
    """BUG-095: a table column that never changes in the training rows (the one-hot column of a rare
    category that fell into validation or test rows) was divided by 1e-6: predictions of thousands."""
    rep, w, env = setup("095")
    rng = random.Random(95)
    sites = [f"s{i:02d}" for i in range(26)]
    common, rare = sites[:6], sites[6:]
    recs = []
    for i in range(800):
        x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1)
        site = rare[i // 2] if i < 40 else rng.choice(common)  # 20 rare sites, two rows each
        recs.append((x1, x2, site, 2 * x1 - x2 + rng.gauss(0, 0.3)))
    rng.shuffle(recs)
    data = w / "sites.csv"
    with data.open("w", encoding="utf-8") as f:
        f.write("x1,x2,site,y\n")
        for x1, x2, site, yy in recs:
            f.write(f"{x1:.4f},{x2:.4f},{site},{yy:.4f}\n")
    truth = [float(line.rsplit(",", 1)[1]) for line in data.read_text().splitlines()[1:]]
    pkg, _ = design(rep, w, env, data, "y")
    if pkg is None:
        return rep.done()
    train(rep, w, env, pkg, data, "y", epochs=30)
    rc, text, pred = predict(w, env, pkg, data)
    got = column(pred) if pred.is_file() else []
    rep.check(
        "predict.py writes one prediction per row", rc == 0 and len(got) == len(truth), text[-300:]
    )
    if len(got) == len(truth):
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(got, truth)) / len(truth))
        lib.say(f"1 NOTE rmse of the predictions on the file: {rmse:.2f} (the noise is 0.3)")
        rep.check(
            "the error is near the noise of the data, not thousands", rmse < 2.0, f"rmse {rmse:.1f}"
        )
    rep.check("predict.py names the columns it leaves out", "left out" in text, text[-300:])
    return rep.done()


def write_table(path: Path, sep: str, decimal: str, encoding="utf-8", n=200):
    rng = random.Random(89)
    lines = [sep.join(["a", "b", "c", "y"])]
    for _ in range(n):
        a, b, c = rng.random(), rng.random(), rng.random()
        y = round(2 * a - b + 0.1 * rng.gauss(0, 1), 4)
        lines.append(sep.join(f"{v:.4f}".replace(".", decimal) for v in (a, b, c, y)))
    path.write_text("\n".join(lines) + "\n", encoding=encoding)


def b089():
    """BUG-089: `.tsv`, `;` with decimal commas (and UTF-16) were read with commas, so the target was
    'not a column'; a file with none of the training columns made the same prediction for each row."""
    rep, w, env = setup("089")
    for name, sep, dec in (("semi.csv", ";", ","), ("table.tsv", "\t", ".")):
        data = w / name
        write_table(data, sep, dec)
        pkg, _ = design(rep, w, env, data, "y", name=f"out-{name}")
        if pkg is None:
            continue
        train(rep, w, env, pkg, data, "y", epochs=8)
        rc, text, pred = predict(w, env, pkg, data, f"pred-{Path(name).stem}.csv")
        got = column(pred) if pred.is_file() else []
        rep.check(
            f"predict.py on {name} gives 200 numbers", rc == 0 and len(got) == 200, text[-300:]
        )
        if pred.is_file() and got:
            rep.check(f"the predictions for {name} are not all one value", max(got) - min(got) > 0.1,
                      f"{min(got)}..{max(got)}")  # fmt: skip
        bad = w / f"wrong-{name}"  # a text table that has none of the training columns
        bad.write_text(sep.join(["p", "q"]) + "\n" + sep.join(["1", "2"]) + "\n")
        rc, text, _ = predict(w, env, pkg, bad, f"pred-bad-{Path(name).stem}.csv")
        rep.check(f"a file with none of the training columns ({name}) gives no traceback",
                  lib.TRACE not in text, text[-300:])  # fmt: skip
    return rep.done()


KINDS = ("image", "timeseries", "segmentation")


def b090():
    """BUG-090: `predict.py` answered files the model was not trained for (NaN, empty, channels,
    garbage): one line and an exit code that is not 0."""
    import numpy as np

    rep, w, env = setup("090")
    for kind in KINDS:
        data = lib.make_data(kind, str(w / f"data-{kind}"))
        pkg, _ = design(rep, w, env, data["path"], None, name=f"out-{kind}",
                        extra=["--plugin", data["plugin"]], budget="8ep")  # fmt: skip
        if pkg is None:
            continue
        train(rep, w, env, pkg, data["path"], None, epochs=4)
        arrays = dict(np.load(data["path"]))
        bad = {}
        nan = dict(arrays)
        nan["X"] = arrays["X"].copy()
        nan["X"].flat[0] = np.nan
        bad["NaN"] = nan
        empty = dict(arrays)
        empty["X"] = arrays["X"][:0]
        bad["empty"] = empty
        if kind == "timeseries":
            one = dict(arrays)
            one["X"] = arrays["X"][..., :1]
            bad["one channel"] = one
        for label, content in bad.items():
            f = w / f"bad-{kind}-{label.replace(' ', '_')}.npz"
            np.savez(f, **content)
            rc, text, _ = predict(w, env, pkg, f, f"pred-{kind}-{label.replace(' ', '_')}")
            rep.check(f"{kind}: a file with {label} is refused with a message",
                      rc != 0 and lib.TRACE not in text and text.strip(), text[-300:])  # fmt: skip
        junk = w / f"junk-{kind}.npz"
        junk.write_text("this is text, not an array file\n")
        rc, text, _ = predict(w, env, pkg, junk, f"pred-junk-{kind}")
        rep.check(f"{kind}: a text file is refused with a message", rc != 0 and lib.TRACE not in text
                  and text.strip(), text[-300:])  # fmt: skip
    return rep.done()


def b093():
    """BUG-093: (N, C, H, W) arrays were read as (N, H, W, C) without a word. The output and
    `dlnet_profile` now ask, with the `transpose` that fixes it."""
    import numpy as np

    rep, w, env = setup("093")
    rng = np.random.default_rng(93)
    data = w / "torch_layout.npz"
    np.savez(
        data, X=rng.normal(size=(120, 3, 16, 16)).astype(np.float32), y=rng.integers(0, 2, 120)
    )
    _rc, text = lib.sh([D, "design", "-d", str(data), "-b", "2ep", "-k", "1", "-o", str(w / "out"),
                       "--seed", "1", *FAST], env=env, cwd=str(w), timeout=600)  # fmt: skip
    rep.check(
        "the design output asks about the layout with `transpose`", "transpose" in text, text[-500:]
    )
    s = lib.Stdio(env=env)
    try:
        s.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "qa", "version": "1"}})  # fmt: skip
        got = lib.tool_text(s.tool("dlnet_profile", {"data": str(data)}))
    finally:
        s.close()
    rep.check("dlnet_profile shows the same question", "transpose" in got, got[-500:])
    return rep.done()


def b092():
    """BUG-092: after `dlnet notebook RUN` the packages were refused by `dlnet trials` (the manifest
    kept the old hashes). A package of the same version cannot show the old hashes, so this row is
    GREEN on older releases too: it guards that notebook, predict.py and trials work together."""
    rep, w, env = setup("092")
    data = w / "t.csv"
    write_table(data, ",", ".")
    pkg, _ = design(rep, w, env, data, "y")
    if pkg is None:
        return rep.done()
    run = pkg.parent
    while run != w and not (run / "leaderboard.json").is_file():
        run = run.parent
    rc, text = lib.sh([D, "notebook", str(run), "--data", str(data), "--target", "y"], env=env,
                      cwd=str(w), timeout=300)  # fmt: skip
    rep.check("dlnet notebook writes the notebook", rc == 0 and lib.TRACE not in text, text[-300:])
    train(rep, w, env, pkg, data, "y", epochs=4)
    rc, text, pred = predict(w, env, pkg, data)
    rep.check("predict.py still works", rc == 0 and len(column(pred)) == 200, text[-300:])
    rc, text = lib.sh([D, "trials", "train", "--package", str(pkg), "--data", str(data), "--target", "y",
                       "--epochs", "2", "--seed", "3", "--device", "cpu", "--json"], env=env,
                      cwd=str(w), timeout=600)  # fmt: skip
    rep.check(
        "dlnet trials still accepts the package",
        rc == 0 and "manifest" not in text.lower(),
        text[-300:],
    )
    return rep.done()


def b094():
    """BUG-094: `dlnet sweep plan` accepted a missing package folder and `amp=maybe`."""
    rep, w, env = setup("094")
    missing = w / "no-such-package"
    rc, text = lib.sh([D, "sweep", "plan", "--package", str(missing), "--space", "lr=0.001,0.003"],
                      env=env, cwd=str(w), timeout=120)  # fmt: skip
    rep.check(
        "a package folder that does not exist is refused",
        rc != 0 and lib.TRACE not in text,
        text[-300:],
    )
    data = w / "t.csv"
    write_table(data, ",", ".", n=120)
    pkg, _ = design(rep, w, env, data, "y")
    if pkg is not None:
        rc, text = lib.sh([D, "sweep", "plan", "--package", str(pkg), "--space", "amp=maybe"],
                          env=env, cwd=str(w), timeout=120)  # fmt: skip
        rep.check(
            "amp=maybe is refused with the allowed values",
            rc != 0 and lib.TRACE not in text and "amp" in text,
            text[-300:],
        )
        rc, text = lib.sh([D, "sweep", "plan", "--package", str(pkg), "--space", "lr=0.001,0.003"],
                          env=env, cwd=str(w), timeout=120)  # fmt: skip
        rep.check("a good plan is still accepted", rc == 0, text[-300:])
    return rep.done()


def b087():
    """BUG-087: letters outside the code page stopped DLNet (on Windows). On Linux the row cannot be
    red; it guards folder and file names with accents through design, train, predict and `--out`."""
    rep, w, env = setup("087")
    folder = w / "th\u01b0 m\u1ee5c d\u1eef li\u1ec7u"
    folder.mkdir()
    data = folder / "b\u1ea3ng s\u1ed1 li\u1ec7u.csv"
    write_table(data, ",", ".", n=120)
    pkg, _ = design(rep, w, env, data, "y", name="k\u1ebft qu\u1ea3")
    if pkg is None:
        return rep.done()
    train(rep, w, env, pkg, data, "y", epochs=4)
    rc, text, pred = predict(w, env, pkg, data, "d\u1ef1 \u0111o\u00e1n.csv")
    rep.check(
        "predict.py writes a file with an accented name",
        rc == 0 and len(column(pred)) == 120,
        text[-300:],
    )
    proj = folder / "d\u1ef1 \u00e1n"
    rc, text = lib.sh([D, "project", "new", str(proj), "--git"], env=env, cwd=str(w), timeout=300)
    rep.check(
        "project new in a folder with an accented name",
        rc == 0 and lib.TRACE not in text,
        text[-300:],
    )
    return rep.done()


def b096():
    """BUG-096: a column in a small unit (1e-9) was invisible to the networks: the same table with one
    column times 1e-9 had a test R2 of 0.04 instead of 0.996."""
    rep, w, env = setup("096")
    rng = random.Random(96)
    rows = []
    for _ in range(300):
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        rows.append((a * 1e-9, b, 2 * a - b + rng.gauss(0, 0.05)))
    data = w / "small_unit.csv"
    data.write_text("a_nm,b,y\n" + "".join(f"{x:.6e},{z:.5f},{y:.5f}\n" for x, z, y in rows))
    pkg, _ = design(rep, w, env, data, "y", budget="20ep")
    if pkg is None:
        return rep.done()
    train(rep, w, env, pkg, data, "y", epochs=40)
    rc, text, pred = predict(w, env, pkg, data)
    got = column(pred) if pred.is_file() else []
    rep.check(
        "predict.py writes one prediction per row", rc == 0 and len(got) == len(rows), text[-300:]
    )
    if len(got) == len(rows):
        ys = [r[2] for r in rows]
        mean = sum(ys) / len(ys)
        ss_res = sum((p - y) ** 2 for p, y in zip(got, ys))
        ss_tot = sum((y - mean) ** 2 for y in ys)
        r2 = 1 - ss_res / ss_tot
        lib.say(f"1 NOTE R2 of the predictions on the file: {r2:.3f}")
        rep.check("a column times 1e-9 is still used (R2 high)", r2 > 0.8, f"R2 {r2:.3f}")
    return rep.done()


def b097():
    """BUG-097: `dlnet run-script` swallowed the text of sys.exit('...'), so a user of the installed
    program (no separate python) saw nothing; a table that cannot be read ended in a traceback."""
    rep, w, env = setup("097")
    data = w / "t.csv"
    write_table(data, ",", ".")
    pkg, _ = design(rep, w, env, data, "y")
    if pkg is None:
        return rep.done()
    train(rep, w, env, pkg, data, "y", epochs=4)
    junk = w / "binary.csv"
    junk.write_bytes(b"\x00\x01\x02 not a table \xff\xfe")
    rc, text, _ = predict(w, env, pkg, junk, "pred-binary.csv")
    lines = [x for x in text.splitlines() if x.strip()]
    rep.check(
        "a table that cannot be read is refused with an exit code that is not 0",
        rc != 0,
        text[-300:],
    )
    rep.check(
        "it ends in one line and no traceback",
        lib.TRACE not in text and 1 <= len(lines) <= 2,
        text[-300:],
    )
    (w / "exit_text.py").write_text("import sys\nsys.exit('QA message of sys.exit')\n")
    rc, text = lib.sh([D, "run-script", str(w / "exit_text.py")], env=env, cwd=str(w), timeout=60)
    rep.check(
        "run-script shows the text of sys.exit",
        rc == 1 and "QA message of sys.exit" in text,
        text[-200:],
    )
    return rep.done()


CHECKS = {
    "087": b087,
    "089": b089,
    "090": b090,
    "092": b092,
    "093": b093,
    "094": b094,
    "095": b095,
    "096": b096,
    "097": b097,
}


def main(argv=None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in CHECKS:
        print("usage: reg_data.py " + " | ".join(CHECKS))
        return 2
    return CHECKS[argv[0]]()


if __name__ == "__main__":
    import sys

    sys.exit(main())
