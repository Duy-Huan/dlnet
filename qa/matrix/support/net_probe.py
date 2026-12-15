"""NET_<name>: every place DLNet itself speaks HTTPS, on the installed (frozen) bundle.

update | fetch | paper-import | advisor | env-plan
BUG-001 was `dlnet update --check` failing CERTIFICATE_VERIFY_FAILED because the frozen bundle had no
usable CA store; each scenario here asserts that no TLS error reaches the user.
"""

import os
import sys
from pathlib import Path

import lib

D = lib.DLNET
TLS = (
    "CERTIFICATE_VERIFY_FAILED",
    "SSL: ",
    "certificate verify failed",
    "unable to get local issuer",
)


def no_tls(rep, name, out):
    return rep.check(f"{name}: no TLS error", not any(t in out for t in TLS), out[-400:])


def update():
    rep = lib.Report("NET_UPDATE")
    rc, out = lib.sh([D, "update", "--check", "--json"], timeout=90)
    no_tls(rep, "update --check", out)
    rep.check(
        "update --check reaches GitHub (exit 0 = current, 1 = newer exists, never 2)",
        rc in (0, 1) and lib.TRACE not in out,
        f"rc={rc} {out[-300:]}",
    )
    env = {**os.environ, "SSL_CERT_FILE": "/etc/pki/tls/certs/ca-bundle.crt"}
    rc, out = lib.sh([D, "update", "--check"], env=env, timeout=90)
    rep.check("update --check honours SSL_CERT_FILE", rc in (0, 1), f"rc={rc} {out[-300:]}")
    return rep.done()


def fetch():
    rep = lib.Report("NET_FETCH")
    ws = os.environ["DLNET_WORKSPACE"]
    s = lib.Stdio(env={**os.environ}, extra=["--workspace", ws, "--allow-fetch"])
    s.call(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "qa", "version": "1"},
        },
    )
    r = s.tool(
        "dlnet_fetch",
        {
            "url": "https://github.com/Duy-Huan/DLNet/releases/download/v2.5.0/SHA256SUMS-linux-x64.txt",
            "name": "sums.txt",
        },
        timeout=120,
    )
    text = lib.tool_text(r) or str(r)
    no_tls(rep, "dlnet_fetch of an https URL", text)
    rep.check(
        "the file arrives in the workspace",
        any("linux-x64" in f.read_text() for f in Path(ws).rglob("sums.txt")),
        text[-300:],
    )
    r = s.tool("dlnet_fetch", {"url": "http://127.0.0.1:9/x.csv", "name": "x.csv"}, timeout=60)
    rep.check(
        "a refused connection is a clean error result",
        lib.TRACE not in (lib.tool_text(r) or str(r)) and "transport_error" not in r,
        str(r)[:300],
    )
    r = s.tool("dlnet_fetch", {"url": "file:///etc/passwd", "name": "p.txt"}, timeout=60)
    rep.check(
        "a file:// URL is refused",
        "root:" not in (lib.tool_text(r) or str(r)) and not list(Path(ws).rglob("p.txt")),
        str(r)[:300],
    )
    s.close()
    s2 = lib.Stdio(env={**os.environ}, extra=["--workspace", ws])
    s2.call(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "qa", "version": "1"},
        },
    )
    r = s2.tool("dlnet_fetch", {"url": "https://github.com/", "name": "g.html"}, timeout=60)
    rep.check(
        "without --allow-fetch the tool refuses", not list(Path(ws).rglob("g.html")), str(r)[:300]
    )
    s2.close()
    return rep.done()


def paper_import():
    rep = lib.Report("NET_PAPER_IMPORT")
    w = Path(os.environ["SCRATCH"]) / "pi"
    w.mkdir()
    rc, out = lib.sh([D, "paper", "import", "--repo", "https://github.com/Duy-Huan/DLNet", "--entry", "dlnet/nothing.py:Nothing",
                      "--kind", "vec", "--dims", "3", "--name", "qa", "--into", str(w)], timeout=180)  # fmt: skip
    no_tls(rep, "paper import clones over HTTPS", out)
    rep.check(
        "a wrong entry is one clean message (the clone itself worked)",
        lib.TRACE not in out and out.strip(),
        out[-400:],
    )
    rc, out = lib.sh(
        [
            D,
            "paper",
            "import",
            "--repo",
            "https://127.0.0.1:9/none.git",
            "--entry",
            "a.py:A",
            "--kind",
            "vec",
            "--dims",
            "3",
            "--name",
            "qa",
        ],
        timeout=120,
    )
    rep.check(
        "an unreachable repository is one clean message",
        rc != 0 and lib.TRACE not in out and out.strip(),
        out[-300:],
    )
    return rep.done()


def advisor():
    rep = lib.Report("NET_ADVISOR")
    w = Path(os.environ["SCRATCH"]) / "adv"
    w.mkdir()
    data = lib.make_data("tab-binary", str(w / "d"))
    probe = w / "agent.sh"
    probe.write_text(
        "#!/bin/sh\ncat >/dev/null\n"
        f"curl -sS -o /dev/null -w '%{{http_code}}' https://github.com > {w}/curl.out 2>&1\n"
        f"env > {w}/agent.env\n"
        'echo \'{"ranking": [], "proposals": []}\'\n'
    )
    probe.chmod(0o755)
    rc, out = lib.sh(
        [
            D,
            "design",
            "-d",
            data["path"],
            "-t",
            "y",
            "-b",
            "8s",
            "-k",
            "1",
            "-o",
            str(w / "o"),
            "--advisor-cmd",
            str(probe),
        ],
        timeout=400,
    )
    rep.check("the design finishes with the agent command", rc == 0, out[-300:])
    res = (
        (w / "curl.out").read_text() if (w / "curl.out").is_file() else "(no output: curl missing?)"
    )
    if "not found" in res:
        rep.check("curl exists in the target (skip)", True, "")
    else:
        no_tls(rep, "an agent command started by dlnet can use HTTPS", res)
        rep.check(
            "curl run by the agent command gets an HTTP answer",
            res.strip()[:3] in ("200", "301", "302"),
            res,
        )
    envs = (w / "agent.env").read_text() if (w / "agent.env").is_file() else ""
    rep.check(
        "the bundle's private library path does not leak into the agent command",
        "/opt/dlnet" not in envs.split("LD_LIBRARY_PATH=")[-1].split("\n")[0]
        if "LD_LIBRARY_PATH=" in envs
        else True,
        [l for l in envs.splitlines() if "dlnet" in l.lower()][:5],
    )
    return rep.done()


def env_plan():
    rep = lib.Report("NET_ENV_PLAN")
    _, out = lib.sh([D, "env", "plan", "--json"], timeout=120)
    no_tls(rep, "env plan", out)
    rep.check("env plan answers", lib.TRACE not in out and out.strip(), out[-300:])
    _, out = lib.sh([D, "env", "setup", "--dry-run", "--wheel", "cpu"], timeout=120)
    no_tls(rep, "env setup --dry-run asks the wheel index", out)
    rep.check(
        "the dry run answers with the wheel it chose",
        ("cpu" in out.lower() or "no pip" in out) and lib.TRACE not in out,
        out[-300:],
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit(
        {
            "update": update,
            "fetch": fetch,
            "paper-import": paper_import,
            "advisor": advisor,
            "env-plan": env_plan,
        }[sys.argv[1]]()
    )
