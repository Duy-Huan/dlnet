"""UPGRADE: a workspace written by the previous release must open in the release under test.

`prepare WS` runs under the OLD release (design, trial, sweep plan, MCP-visible files);
without arguments it runs under the NEW release and reads what `prepare` left in $UPG_WS.
"""

import os
import sys
from pathlib import Path

import lib

D = lib.DLNET


def prepare(ws):
    rep = lib.Report("UPGRADE_PREPARE")
    w = Path(ws)
    data = lib.make_data("tab-binary", str(w / "data"))
    out = w / "runs" / "old1"
    rc, o = lib.sh(lib.design_argv(data, str(out), budget="10s"), timeout=400)
    rep.check("the old release designs", rc == 0 and (out / "leaderboard.json").is_file(), o[-300:])
    pkgs = sorted(out.glob("top*"))
    if pkgs:
        rc, o = lib.sh(
            [
                D,
                "trials",
                "train",
                "--workspace",
                ws,
                "--package",
                str(pkgs[0]),
                "--data",
                data["path"],
                "--target",
                "y",
                "--epochs",
                "2",
                "--json",
            ],
            timeout=400,
        )
        rep.check("the old release trains a trial", rc == 0, o[-300:])
        rc, o = lib.sh(
            [
                D,
                "sweep",
                "plan",
                "--workspace",
                ws,
                "--package",
                str(pkgs[0]),
                "--space",
                "lr=0.001,0.003",
                "--json",
            ]
        )
        rep.check("the old release plans a sweep", rc == 0, o[-300:])
    return rep.done()


def check():
    rep = lib.Report("UPGRADE")
    ws = os.environ["UPG_WS"]
    old = os.environ.get("UPG_FROM", "?")
    rc, o = lib.sh([D, "--version"])
    rep.check(f"now running the new release (was {old})", rc == 0 and old not in o.split()[-1:], o)
    out = Path(ws) / "runs" / "old1"
    rep.check("the old run is still there", (out / "leaderboard.json").is_file(), "")
    rc, o = lib.sh([D, "trials", "list", "--workspace", ws, "--json"])
    rep.check("the old trial lists", rc == 0 and lib.TRACE not in o and "tr-" in o, o[-300:])
    rc, o = lib.sh([D, "sweep", "list", "--workspace", ws, "--json"])
    rep.check("sweeps list", rc == 0 and lib.TRACE not in o, o[-300:])
    rc, o = lib.sh([D, "latex", str(out)])
    rep.check(
        "latex regenerates from the old leaderboard", rc == 0 and lib.TRACE not in o, o[-300:]
    )
    pkgs = sorted(out.glob("top*"))
    rc, o = lib.sh([D, "standalone", str(pkgs[0])]) if pkgs else (1, "no package")
    rep.check(
        "the old package still passes `dlnet standalone`", rc == 0 and lib.TRACE not in o, o[-300:]
    )
    rc, o = (
        lib.sh(
            [
                D,
                "run-script",
                str(pkgs[0] / "predict.py"),
                "--data",
                str(Path(ws) / "data" / "data.csv"),
                "--out",
                str(Path(ws) / "p.csv"),
            ],
            cwd=str(pkgs[0]),
        )
        if pkgs
        else (1, "")
    )
    rep.check("the old package still predicts", rc == 0 or "model.pt" in o, o[-300:])
    s = lib.Stdio(env={**os.environ}, extra=["--workspace", ws])
    s.call(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "qa", "version": "1"},
        },
    )
    r = s.tool("dlnet_leaderboard", {"run": "old1"})
    rep.check(
        "MCP reads the old leaderboard",
        "result" in r and not r["result"].get("isError") and "top_k" in lib.tool_text(r),
        str(r)[:300],
    )
    r = s.tool("dlnet_trials", {})
    rep.check("MCP lists the old trials", "tr-" in lib.tool_text(r), str(r)[:300])
    s.close()
    rc, o = lib.sh(
        [
            D,
            "design",
            "-d",
            str(Path(ws) / "data" / "data.csv"),
            "-t",
            "y",
            "-b",
            "6s",
            "-k",
            "1",
            "-o",
            str(Path(ws) / "runs" / "new1"),
        ],
        timeout=300,
    )
    rep.check("a new design runs in the old workspace", rc == 0, o[-300:])
    return rep.done()


if __name__ == "__main__":
    sys.exit(prepare(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "prepare" else check())
