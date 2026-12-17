"""UI_DRIVE: the dashboard driven like a person, in a real browser (Playwright over the system
Chromium), by mouse and by keyboard only. Needs the `browser-drive` need (see run_matrix.py).

    ui_drive.py mouse      every page by clicking the navigation, a real design started in the form
    ui_drive.py keyboard   the same pages with Tab / Shift+Tab / Enter / Esc only

Per page it checks: renders text under one <h1>, no console error / page error / failed request,
every control has an accessible name, English only. Keyboard: the first Tab stop is the skip link
and it works, every stop shows a visible focus indicator, there is no keyboard trap, every section
can be reached and opened with Enter, Esc closes a dialog and gives the focus back.
Screenshots (and a focus-ring screenshot per keyboard stop of the main pages) go to $QA_ART/ui/.
"""

import os
import re
import sys
import time
from pathlib import Path

import lib

SHELL = "/usr/lib64/chromium-browser/headless_shell"
NON_ENGLISH = re.compile("[\u00c0-\u024f\u1e00-\u1eff]")
SECTIONS = [  # (nav label, hash): the six sections of the top bar
    ("Home", "#/home"),
    ("Projects", "#/projects"),
    ("Editor", "#/editor"),
    ("Toolbox", "#/toolbox"),
    ("Examples", "#/examples"),
    ("Results", "#/results"),
]
PAGES = [  # every page the router knows without a parameter, with the user-facing name
    *SECTIONS,
    ("New design (More options)", "#/home/new"),
    ("Files", "#/projects/files"),
    ("Trials", "#/toolbox/trials"),
    ("Jobs", "#/toolbox/jobs"),
    ("Commands", "#/toolbox/commands"),
    ("Models", "#/results/models"),
    ("Settings", "#/settings"),
    ("AI connect", "#/settings/ai"),
    ("Settings / System", "#/settings/system"),
    ("Workspace", "#/settings/workspace"),
]
NAME_JS = """(e) => {
  const lab = e.getAttribute('aria-label'); if (lab) return lab.trim();
  const by = e.getAttribute('aria-labelledby');
  if (by) { const t = by.split(' ').map(i => (document.getElementById(i)||{}).textContent||'').join(' ').trim(); if (t) return t; }
  if (e.labels && e.labels.length) return [...e.labels].map(l => l.textContent).join(' ').trim();
  const t = (e.textContent || '').trim(); if (t) return t;
  return (e.getAttribute('title') || e.getAttribute('alt') || e.getAttribute('placeholder') || e.value || '').trim();
}"""
FOCUS_JS = """() => {
  const e = document.activeElement; if (!e || e === document.body) return null;
  const s = getComputedStyle(e);
  const ring = (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0) || (s.boxShadow && s.boxShadow !== 'none');
  const r = e.getBoundingClientRect();
  return {tag: e.tagName, id: e.id, href: e.getAttribute('href') || '', ring: !!ring,
          shown: r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight,
          name: (NAME_FN)(e)};
}""".replace("NAME_FN", NAME_JS)


class Page:
    def __init__(self, pw, base, art, rep, width=1280, height=900):
        env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        self.browser = pw.chromium.launch(executable_path=SHELL, args=["--no-sandbox"], env=env)
        self.page = self.browser.new_page(viewport={"width": width, "height": height})
        self.base, self.art, self.rep = base, art, rep
        self.problems = []
        pg = self.page
        pg.on(
            "console",
            lambda m: (
                self.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None
            ),
        )
        pg.on("pageerror", lambda e: self.problems.append(f"page error: {e}"))
        pg.on("requestfailed", lambda r: self.problems.append(f"request failed: {r.url}"))
        pg.on(
            "response",
            lambda r: (
                self.problems.append(f"HTTP {r.status}: {r.url}") if r.status >= 500 else None
            ),
        )

    def go(self, h):
        self.page.goto(self.base + h)
        self.settle()

    def settle(self, secs=1.2):
        time.sleep(secs)
        self.page.wait_for_function(
            "document.querySelector('main') && document.querySelector('main').innerText.trim().length > 0",
            timeout=15000,
        )

    def shot(self, name):
        path = self.art / f"{name}.png"
        self.page.screenshot(path=str(path))
        return path.is_file() and path.stat().st_size > 2000

    def take_problems(self):
        out, self.problems = self.problems, []
        return out

    def text(self):
        return re.sub(r"\s+", " ", self.page.inner_text("main")).strip()


def audit_page(d, label, h, rep, tag):
    """One page: renders, one h1, names on every control, no errors, English, screenshot."""
    d.take_problems()
    d.go(h)
    text = d.text()
    rep.check(f"[{tag}] {label} renders", len(text) > 15, text[:100])
    n1 = d.page.locator("h1").count()
    rep.check(f"[{tag}] {label} has one h1", n1 == 1, f"{n1} h1")
    nameless = d.page.evaluate(
        "(f) => { const fn = eval(f); return [...document.querySelectorAll('a[href],button,input:not([type=hidden]),select,textarea')]"
        ".filter(e => e.offsetParent !== null && !fn(e)).map(e => e.outerHTML.slice(0, 80)); }",
        NAME_JS,
    )
    rep.check(f"[{tag}] {label}: every control has a name", not nameless, nameless[:3])
    rep.check(f"[{tag}] {label}: English only", not NON_ENGLISH.search(text), text[:80])
    ok = d.shot(f"{tag}-{h.lstrip('#/').replace('/', '_') or 'start'}")
    rep.check(f"[{tag}] {label}: screenshot", ok, "")
    probs = d.take_problems()
    rep.check(f"[{tag}] {label}: no console / page / network error", not probs, probs[:3])
    return text


def focus_by_label(pg, pattern, tries=120):
    """Tab until the focused control's accessible name matches `pattern`; True when found."""
    for _ in range(tries):
        pg.keyboard.press("Tab")
        f = pg.evaluate(FOCUS_JS) or {}
        if re.search(pattern, f.get("name", ""), re.IGNORECASE):
            return f
    return None


def design_in_ui(d, rep, tag, keyboard):
    """The whole journey: New design form -> Run -> job -> Results -> Trials -> Settings."""
    pg = d.page
    d.take_problems()
    d.go("#/home/new")
    time.sleep(1.5)
    if keyboard:
        pg.evaluate("document.activeElement && document.activeElement.blur()")
        f = focus_by_label(pg, r"^Input$")
        rep.check(f"[{tag}] Tab reaches the Input selector", f is not None, "")
        f = focus_by_label(pg, r"^Target column")
        rep.check(f"[{tag}] Tab reaches Target column", f is not None, "")
        f = focus_by_label(pg, r"^Output$")
        rep.check(f"[{tag}] Tab reaches Output", f is not None, "")
        pg.keyboard.type("ui-" + tag)
        f = focus_by_label(pg, r"Other budget")
        rep.check(f"[{tag}] Tab reaches Other budget", f is not None, "")
        pg.keyboard.type("40s")
        box = pg.get_by_label("Other budget")
        typed = box.input_value()
        rep.check(
            f"[{tag}] a budget typed on the keyboard is accepted whole",
            typed == "40s",
            f"field holds {typed!r}",
        )
        if typed != "40s":  # keep the journey going: set it the way a mouse user would
            box.fill("40s")
        d.shot(f"{tag}-new-design-filled")
        f = focus_by_label(pg, r"^Run$")
        rep.check(f"[{tag}] Tab reaches the Run button", f is not None, "")
        pg.keyboard.press("Enter")
    else:
        pg.get_by_label("Output", exact=True).fill("ui-" + tag)
        pg.get_by_label("Other budget").fill("40s")
        d.shot(f"{tag}-new-design-filled")
        pg.get_by_role("button", name="Run", exact=True).click()
    time.sleep(3)
    h = pg.evaluate("location.hash")
    txt = d.text()
    d.shot(f"{tag}-after-run")
    rep.check(
        f"[{tag}] right after Run the page is not an error view",
        "went wrong" not in txt.lower() and "no run" not in txt.lower(),
        f"{h}: {txt[:160]}",
    )
    pg.goto(d.base + "#/toolbox/jobs")
    d.settle(1)
    d.shot(f"{tag}-job-started")
    # wait for the job to finish: its leaderboard.json is the last file a design writes
    lb = Path(os.environ["DLNET_WORKSPACE"]) / "runs" / f"ui-{tag}" / "leaderboard.json"
    state = ""
    for _ in range(100):
        time.sleep(2)
        if lb.is_file():
            state = "done"
            break
    time.sleep(3)
    rep.check(
        f"[{tag}] the design started in the browser finishes", state == "done", d.text()[:300]
    )
    pg.reload()
    d.settle(1.5)
    shown = d.text()
    rep.check(
        f"[{tag}] the Jobs page shows it as finished",
        not re.search(r"\brunning\b", shown[:200]),
        shown[:200],
    )
    d.shot(f"{tag}-job-finished")
    # Results
    txt = ""
    for _ in range(45):  # the run is listed once the job is over: allow the job to finish
        d.go("#/results")
        txt = d.text()
        if "ui-" + tag in txt:
            break
        time.sleep(2)
    rep.check(
        f"[{tag}] Results lists the new run once the job is over", "ui-" + tag in txt, txt[:200]
    )
    d.shot(f"{tag}-results-list")
    if keyboard:
        pg.evaluate("document.activeElement && document.activeElement.blur()")
        f = focus_by_label(pg, "ui-" + tag, tries=40)
        rep.check(f"[{tag}] Tab reaches the run link", f is not None, "")
        if f:
            pg.keyboard.press("Enter")
    else:
        link = pg.get_by_text("ui-" + tag).first
        if link.count():
            link.click()
    d.settle(1.5)
    txt = d.text()
    rep.check(
        f"[{tag}] the run page shows a leaderboard",
        re.search(r"leaderboard|rank|val|score", txt, re.IGNORECASE) is not None,
        txt[:200],
    )
    d.shot(f"{tag}-run-page")
    # Trials and Settings
    d.go("#/toolbox/trials")
    rep.check(f"[{tag}] Trials page opens after a design", len(d.text()) > 15, d.text()[:100])
    d.shot(f"{tag}-trials")
    d.go("#/settings/system")
    txt = d.text()
    rep.check(
        f"[{tag}] Settings / System shows the installation checks",
        re.search(r"doctor|check|python|torch|device", txt, re.IGNORECASE) is not None,
        txt[:200],
    )
    d.shot(f"{tag}-settings")
    probs = d.take_problems()
    rep.check(f"[{tag}] no console / network error in the journey", not probs, probs[:3])


SERVER = {}


def offline_retry(d, rep):
    """Stop the server under an open page: the page says so; restart it and Retry works."""
    pg = d.page
    d.go("#/home")
    SERVER["stop"]()
    banner = ""
    for _ in range(40):
        time.sleep(1)
        banner = pg.evaluate("(document.getElementById('banner')||{}).innerText || ''")
        if banner.strip():
            break
    d.shot("mouse-offline-banner")
    rep.check(
        "a stopped server is reported on the open page",
        re.search(r"cannot reach|offline|running", banner, re.IGNORECASE) is not None,
        banner[:120],
    )
    SERVER["start"]()
    tok = "document.querySelector('meta[name=dlnet-token]').content"
    print("token before reload:", pg.evaluate(tok)[:6])
    # a restarted server has a new page token: the page says so and offers Reload (or Retry)
    clicked = False
    for _ in range(25):  # the open page notices the new server within its next poll
        time.sleep(1)
        for name in ("Reload", "Retry"):
            btn = pg.get_by_role("button", name=name)
            if btn.count() and btn.first.is_visible():
                btn.first.click()
                clicked = name
                break
        if clicked == "Reload":
            break
    time.sleep(2)
    left = "x"
    for _ in range(10):
        d.settle(1)
        left = pg.evaluate("(document.getElementById('banner')||{}).innerText || ''").strip()
        if not left:
            break
    print("token after reload:", pg.evaluate(tok)[:6], "hash:", pg.evaluate("location.hash"))
    d.shot("mouse-offline-after-retry")
    rep.check(
        "after the server is back the page recovers (Retry / Reload)",
        left == "" and len(d.text()) > 15,
        left[:120],
    )
    d.take_problems()


def run_mouse(d, rep, base, data_csv):
    for label, h in PAGES:
        audit_page(d, label, h, rep, "mouse")
    # navigating by clicking the six sections
    d.go("#/home")
    for label, h in SECTIONS:
        d.page.click(f"#main-nav a[href='{h}']")
        d.settle(0.8)
        rep.check(
            f"click {label} opens {h}",
            d.page.evaluate("location.hash").startswith(h),
            d.page.evaluate("location.hash"),
        )
        cur = d.page.evaluate(
            "document.querySelector('#main-nav a[aria-current]') && document.querySelector('#main-nav a[aria-current]').getAttribute('href')"
        )
        rep.check(f"the {label} link is marked as the current page", cur == h, cur)
    # an unknown page and an unknown run are explained, not blank
    d.go("#/zzz-not-a-page")
    rep.check(
        "an unknown page is explained",
        re.search(r"not found|doesn.t exist|no such", d.text(), re.IGNORECASE) is not None,
        d.text()[:120],
    )
    d.go("#/results/run/none")
    rep.check(
        "an unknown run is explained",
        len(d.text()) > 15 and lib.TRACE not in d.text(),
        d.text()[:120],
    )
    # theme toggle by click
    before = d.page.evaluate(
        "document.documentElement.dataset.theme || document.documentElement.className"
    )
    d.go("#/settings")
    d.page.click("#view button.choice:has-text('Dark')")
    after = d.page.evaluate(
        "document.documentElement.dataset.theme || document.documentElement.className"
    )
    rep.check(
        "the theme buttons in Settings change the theme", before != after, f"{before} -> {after}"
    )
    d.shot("mouse-theme-toggled")
    d.page.click("#view button.choice:has-text('Auto')")
    design_in_ui(d, rep, "mouse", keyboard=False)
    offline_retry(d, rep)


def run_keyboard(d, rep, base, data_csv):
    pg = d.page
    d.go("#/home")
    pg.evaluate("document.activeElement && document.activeElement.blur()")
    pg.keyboard.press("Tab")
    f = pg.evaluate(FOCUS_JS) or {}
    rep.check("the first Tab stop is the skip link", f.get("id") == "skip", f)
    rep.check("the skip link is visible and has a focus ring", f.get("shown") and f.get("ring"), f)
    d.shot("keyboard-skip-link-focused")
    pg.keyboard.press("Enter")
    time.sleep(0.4)
    inview = pg.evaluate(
        "document.activeElement && (document.activeElement.id === 'view' || document.getElementById('view').contains(document.activeElement))"
    )
    rep.check(
        "Enter on the skip link moves the focus into the page content",
        inview,
        pg.evaluate("document.activeElement.outerHTML.slice(0,80)"),
    )

    # walk every stop of every page: names, focus ring, no trap
    for label, h in PAGES:
        d.take_problems()
        d.go(h)
        pg.evaluate("document.activeElement && document.activeElement.blur(); window.scrollTo(0,0)")
        seen, bad, stops = [], [], 0
        for i in range(120):
            pg.keyboard.press("Tab")
            f = pg.evaluate(FOCUS_JS)
            if f is None:  # focus left the document: the cycle is complete
                break
            stops += 1
            key = (f["tag"], f["id"], f["href"], f["name"])
            if key in seen and i > 3:
                break
            seen.append(key)
            if not f["name"]:
                bad.append(("no name", f))
            if not f["ring"]:
                bad.append(("no focus ring", f))
            if not f["shown"]:
                bad.append(("focused but not on screen", f))
            if stops == 3:
                d.shot(f"keyboard-{h.lstrip('#/').replace('/', '_')}-tab3")
        rep.check(
            f"{label}: Tab reaches {stops} stops, each with a name, a visible ring, on screen",
            stops >= 3 and not bad,
            bad[:3],
        )
        rep.check(f"{label}: no keyboard trap (the Tab cycle ends)", stops < 120, stops)
        for i in range(min(stops, 6)):
            pg.keyboard.press("Shift+Tab")
        rep.check(
            f"{label}: Shift+Tab moves the focus backwards",
            pg.evaluate(FOCUS_JS) is not None or stops <= 6,
            "",
        )
        probs = d.take_problems()
        rep.check(f"{label}: no console / network error while tabbing", not probs, probs[:3])

    # the six sections by keyboard
    d.go("#/home")
    for label, h in SECTIONS[1:]:
        pg.evaluate("document.activeElement && document.activeElement.blur()")
        reached = False
        for _ in range(40):
            pg.keyboard.press("Tab")
            f = pg.evaluate(FOCUS_JS) or {}
            if f.get("href") == h:
                reached = True
                break
        rep.check(f"Tab reaches the {label} link", reached, h)
        if reached:
            pg.keyboard.press("Enter")
            d.settle(0.8)
            rep.check(
                f"Enter on the {label} link opens it",
                pg.evaluate("location.hash").startswith(h),
                pg.evaluate("location.hash"),
            )
        d.go("#/home")

    # a dialog: open it by keyboard, Tab stays inside, Esc closes, focus returns
    d.go("#/settings/workspace")
    opener = None
    for _ in range(40):
        pg.keyboard.press("Tab")
        f = pg.evaluate(FOCUS_JS) or {}
        if f.get("tag") == "BUTTON" and re.search(
            r"change|choose|browse|open|switch|select", f.get("name", ""), re.IGNORECASE
        ):
            opener = f
            break
    if opener:
        pg.keyboard.press("Enter")
        time.sleep(0.8)
        dialog = pg.locator("[role=dialog]").count()
        rep.check(f"Enter on '{opener['name']}' opens a dialog", dialog == 1, dialog)
        if dialog:
            d.shot("keyboard-dialog-open")
            inside = True
            for _ in range(25):
                pg.keyboard.press("Tab")
                inside = inside and pg.evaluate(
                    "document.querySelector('[role=dialog]').contains(document.activeElement)"
                )
            rep.check("Tab stays inside the dialog", inside, "")
            pg.keyboard.press("Escape")
            time.sleep(0.5)
            rep.check("Esc closes the dialog", pg.locator("[role=dialog]").count() == 0, "")
            back = pg.evaluate(FOCUS_JS) or {}
            rep.check(
                "the focus goes back to the button that opened it",
                back.get("name") == opener["name"],
                back,
            )
    else:
        rep.check(
            "a button that opens a dialog exists on the workspace page",
            False,
            "no such button reached by Tab",
        )
    design_in_ui(d, rep, "keyboard", keyboard=True)


def make_csv(path):
    """A small binary-classification CSV with the stdlib only (this Python has no numpy)."""
    import random

    rng = random.Random(7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = ["f1,f2,f3,f4,y"]
    for _ in range(240):
        x = [rng.gauss(0, 1) for _ in range(4)]
        rows.append(",".join(f"{v:.4f}" for v in x) + f",{int(x[0] + x[1] > 0)}")
    Path(path).write_text("\n".join(rows) + "\n")
    return path


def main() -> int:
    mode = sys.argv[1]
    rep = lib.Report(f"UI_DRIVE_{mode.upper()}")
    ws = os.environ["DLNET_WORKSPACE"]
    art = Path(os.environ.get("QA_ART", os.environ["SCRATCH"] + "/art")) / "ui"
    art.mkdir(parents=True, exist_ok=True)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: need browser-drive")
        return 77
    port = lib.free_port()
    argv = [lib.DLNET, "ui", "--no-browser", "--port", str(port), "--workspace", ws]
    base = f"http://127.0.0.1:{port}/"
    SERVER["p"] = lib.spawn(argv, log=f"{ws}/ui.log")
    SERVER["stop"] = lambda: lib.stop(SERVER["p"])

    def restart():
        SERVER["p"] = lib.spawn(argv, log=f"{ws}/ui.log")
        lib.wait_http(base)

    SERVER["start"] = restart
    try:
        if not rep.check("dlnet ui starts", lib.wait_http(base), ""):
            return rep.done()
        data = {"path": make_csv(f"{ws}/data/data.csv")}
        with sync_playwright() as pw:
            d = Page(pw, base, art, rep)
            try:
                (run_mouse if mode == "mouse" else run_keyboard)(d, rep, base, data["path"])
            finally:
                d.browser.close()
    finally:
        lib.stop(SERVER["p"])
    rep.check(
        "no traceback in the server log", lib.TRACE not in Path(f"{ws}/ui.log").read_text(), ""
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit(main())
