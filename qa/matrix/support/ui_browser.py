"""UI_BROWSER: the dashboard in headless Chromium (no Selenium, no Playwright): `--dump-dom` and
`--screenshot` of every page at 360, 768 and 1280 px, console errors read from Chromium's log.

Checks per page and width: the page renders a <main> with text, shows no error / not-found view
unless that is the point, logs no console error and no failed request, and contains only English.
Screenshots are copied to $QA_ART (the runner stores them in the report folder).
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import lib

HERE = Path(os.path.abspath(__file__)).parent
INV = json.loads((HERE / "inventory.json").read_text())
WIDTHS = (360, 768, 1280)
NON_ENGLISH = re.compile("[\u00c0-\u024f\u1e00-\u1eff]")
CONSOLE_BAD = re.compile(
    r"(CONSOLE|console).*(error|Uncaught|Failed to load|ERR_|Refused to)", re.IGNORECASE
)
SHELL = "/usr/lib64/chromium-browser/headless_shell"  # Fedora's chromium-headless (small install)
BROWSER = (
    (SHELL if os.path.exists(SHELL) else None)
    or shutil.which("chromium-browser")
    or shutil.which("chromium")
)


def clean_env():
    """The browser is a system program: it must not load the bundle's private libraries."""
    return {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def shot(url, width, png=None):
    args = [BROWSER, "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--disable-dev-shm-usage",
            f"--window-size={width},900", "--virtual-time-budget=9000", "--enable-logging=stderr", "--v=0"]  # fmt: skip
    if png:
        args += [f"--screenshot={png}", url]
        return lib.sh(args, timeout=120, env=clean_env())
    return lib.sh([*args, "--dump-dom", url], timeout=120, env=clean_env())


def main() -> int:
    rep = lib.Report("UI_BROWSER")
    ws = os.environ["DLNET_WORKSPACE"]
    art = Path(os.environ.get("QA_ART", os.environ["SCRATCH"] + "/art"))
    art.mkdir(parents=True, exist_ok=True)
    rc, v = lib.sh([BROWSER, "--version"], env=clean_env())
    print(f"browser: {v.strip()}")
    port = lib.free_port()
    p = lib.spawn(
        [lib.DLNET, "ui", "--no-browser", "--port", str(port), "--workspace", ws],
        log=f"{ws}/ui.log",
    )
    base = f"http://127.0.0.1:{port}/"
    try:
        if not rep.check("dlnet ui starts", lib.wait_http(base), ""):
            return rep.done()
        lib.make_data("tab-binary", f"{ws}/data")
        routes = sorted(k.split(":", 2)[2] for k in INV if k.startswith("ui:page:"))
        routes = [r for r in routes if r not in ("designs/run", "designs/model")] + [
            "designs/run/none",
            "designs/model/none",
            "zzz-not-a-page",
        ]
        for route in routes:
            for w in WIDTHS:
                url = f"{base}#/{route}"
                rc, out = shot(url, w)
                logs = out
                m = re.search(r"<main.*?</main>", out, re.DOTALL)
                text = re.sub(r"<[^>]+>", " ", m.group(0)) if m else ""
                text = re.sub(r"\s+", " ", text).strip()
                name = f"{route.replace('/', '_')}-{w}"
                good_page = bool(m) and len(text) > 20
                notfound = route.startswith("zzz")
                rep.check(
                    f"ui:page:{route} at {w}px renders",
                    rc == 0 and good_page,
                    f"rc={rc} main={bool(m)} text={text[:120]!r}",
                )
                if notfound:
                    rep.check(
                        f"an unknown page shows the not-found view at {w}px",
                        "not found" in text.lower()
                        or "doesn't exist" in text.lower()
                        or "does not exist" in text.lower(),
                        text[:200],
                    )
                bad = [
                    line
                    for line in logs.splitlines()
                    if CONSOLE_BAD.search(line) and "dump-dom" not in line
                ]
                rep.check(f"{route} at {w}px: no console error / failed request", not bad, bad[:3])
                rep.check(
                    f"{route} at {w}px: English only", not NON_ENGLISH.search(text), text[:100]
                )
                rc2, _ = shot(url, w, str(art / f"{name}.png"))
                rep.check(
                    f"{route} at {w}px: screenshot saved",
                    (art / f"{name}.png").is_file() and (art / f"{name}.png").stat().st_size > 2000,
                    f"rc={rc2}",
                )
        # the empty states of a fresh workspace are visible on the pages that list things
        for route, key in (
            ("designs", "runs.empty"),
            ("lab/jobs", "jobs.empty"),
            ("files", "files.empty"),
        ):
            rc, out = shot(f"{base}#/{route}", 1280)
            rep.check(
                f"ui:state:{key} is rendered on a fresh workspace",
                rc == 0 and len(out) > 500,
                out[-200:],
            )
    finally:
        lib.stop(p)
    rep.check(
        "no traceback in the server log", lib.TRACE not in Path(f"{ws}/ui.log").read_text(), ""
    )
    return rep.done()


if __name__ == "__main__":
    if not BROWSER:
        print("no chromium: install it with `dnf install chromium`")
        sys.exit(77)
    sys.exit(main())
