"""UI_DRIVE: the dashboard driven like a person, in a real browser (Playwright over the system
Chromium), by mouse and by keyboard only. Needs the `browser-drive` need (see run_matrix.py).

    ui_drive.py mouse      every page by clicking the navigation, a real design started in the form
    ui_drive.py keyboard   the same pages with Tab / Shift+Tab / Enter / Esc only

The shell it drives (v2.9.0, doc/ui.md, dlnet/ui/js/router.js): a top bar with Home | Projects |
Editor | Toolbox | Examples | Results, and on the right the Chat toggle (dock), the Jobs popover and
the Settings gear; the tabs under the bar list the pages of the current section.

Toolbox and Examples (v2.10) have their own walk (`toolbox_page`, `examples_page`): the function tree,
the search filter, a plot function with its live SVG preview, the Open dialog with the `--jupyter`
command line shown as text (never started), an example opened into a folder outside the workspace,
My examples and the link to the Editor page; by click and by keyboard only.

Per page it checks: renders text under one <h1>, no console error / page error / failed request,
every control has an accessible name, English only. Keyboard: the first Tab stop is the skip link
and it works, every stop shows a visible focus indicator, there is no keyboard trap, every section
and the Chat / Jobs / Settings controls can be reached and opened with Enter, Esc closes the Chat
dock, the Jobs popover and a dialog and gives the focus back.
Screenshots (and a focus-ring screenshot per keyboard stop of the main pages) go to $QA_ART/ui/.
"""

import os
import re
import sys
import time
from pathlib import Path

import lib

OUT_DIR = Path(
    os.environ.get("DLNET_WORKSPACE", ".")
).parent  # outside the workspace: examples go here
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
MODAL = "[role=dialog][aria-modal=true]"  # a real dialog; the Jobs popover is a non-modal dialog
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
        pg.on(
            "requestfailed",
            lambda r: (  # a poll cut by the page leaving is not a failure
                None
                if "ERR_ABORTED" in (r.failure or "")
                else self.problems.append(f"request failed: {r.url}")
            ),
        )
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


def to_top(pg):
    """Put the keyboard position at the very top of the page: the skip link has the focus, so the
    next Tab goes to the brand link. (A blur alone keeps the position of the last focused element,
    usually <main> after a page change, and Tab would only walk what follows it.)"""
    pg.evaluate("window.scrollTo(0, 0); document.getElementById('skip').focus()")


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
        to_top(pg)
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
        to_top(pg)
        f = focus_by_label(pg, "ui-" + tag, tries=80)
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


def chrome_tools(d, rep, keyboard):
    """The right side of the top bar: Chat dock, Jobs popover, Settings gear."""
    pg = d.page
    tag = "keyboard" if keyboard else "mouse"
    d.take_problems()
    d.go("#/home")

    def open_tool(sel, name):
        """Open a toggle by click, or by Tab + Enter; True when it reports aria-expanded=true."""
        if keyboard:
            to_top(pg)
            found = None
            for _ in range(40):
                pg.keyboard.press("Tab")
                f = pg.evaluate(FOCUS_JS) or {}
                if f.get("id") == sel.lstrip("#"):
                    found = f
                    break
            rep.check(f"[{tag}] Tab reaches the {name} button", found is not None, "")
            if found is None:
                return False
            rep.check(
                f"[{tag}] the {name} button has a name and a focus ring",
                bool(found["name"]) and found["ring"],
                found,
            )
            pg.keyboard.press("Enter")
        else:
            pg.click(sel)
        time.sleep(0.8)
        return pg.get_attribute(sel, "aria-expanded") == "true"

    # Chat dock: opens on the right, Close / Esc shuts it and the focus goes back to the toggle
    opened = open_tool("#chat-toggle", "Chat")
    rep.check(f"[{tag}] the Chat button opens the dock", opened and pg.is_visible("#chat-dock"), "")
    rep.check(
        f"[{tag}] the Chat dock is labelled and has content",
        bool(pg.inner_text("#chat-dock-title").strip()) and len(pg.inner_text("#chat-dock")) > 20,
        pg.inner_text("#chat-dock")[:80],
    )
    d.shot(f"{tag}-chat-dock-open")
    if keyboard:
        pg.keyboard.press("Escape")
    else:
        pg.click("#chat-close")
    time.sleep(0.5)
    rep.check(f"[{tag}] the Chat dock closes", not pg.is_visible("#chat-dock"), "")
    rep.check(
        f"[{tag}] closing the Chat dock gives the focus back to its button",
        pg.evaluate("document.activeElement.id") == "chat-toggle",
        pg.evaluate("document.activeElement.id"),
    )
    # Jobs popover: lists jobs, links to all of them, Esc / outside click closes it
    opened = open_tool("#jobs-toggle", "Jobs")
    rep.check(
        f"[{tag}] the Jobs button opens the popover", opened and pg.is_visible("#jobs-pop"), ""
    )
    pop = pg.inner_text("#jobs-pop") if pg.is_visible("#jobs-pop") else ""
    rep.check(
        f"[{tag}] the Jobs popover is titled and links to all jobs",
        "Jobs" in pop and "All jobs" in pop,
        pop[:80],
    )
    d.shot(f"{tag}-jobs-popover")
    if keyboard:
        pg.keyboard.press("Escape")
        time.sleep(0.4)
        back = pg.evaluate("document.activeElement.id")
        rep.check(
            f"[{tag}] Esc closes the Jobs popover and returns the focus to its button",
            not pg.is_visible("#jobs-pop") and back == "jobs-toggle",
            back,
        )
    else:
        pg.click("#jobs-toggle")
        time.sleep(0.4)
        pg.click("#jobs-toggle")
        time.sleep(0.6)
        pg.mouse.click(5, 600)
        time.sleep(0.4)
        rep.check(
            f"[{tag}] a click outside closes the Jobs popover", not pg.is_visible("#jobs-pop"), ""
        )
        pg.click("#jobs-toggle")
        time.sleep(0.6)
        pg.click("#jobs-pop a[href='#/toolbox/jobs']")
        d.settle(0.8)
        rep.check(
            f"[{tag}] All jobs opens the Jobs page",
            pg.evaluate("location.hash").startswith("#/toolbox/jobs"),
            pg.evaluate("location.hash"),
        )
    # Settings gear
    d.go("#/home")
    if keyboard:
        to_top(pg)
        f = focus_by_label(pg, r"^Settings", tries=40)
        rep.check(f"[{tag}] Tab reaches the Settings gear", f is not None, "")
        if f:
            pg.keyboard.press("Enter")
    else:
        pg.click("#settings-link")
    d.settle(0.8)
    rep.check(
        f"[{tag}] the Settings gear opens Settings",
        pg.evaluate("location.hash").startswith("#/settings"),
        pg.evaluate("location.hash"),
    )
    cur = pg.evaluate("(document.querySelector('#settings-link[aria-current]') || {}).id || ''")
    rep.check(
        f"[{tag}] the Settings gear is marked as the current page", cur == "settings-link", cur
    )
    probs = d.take_problems()
    rep.check(
        f"[{tag}] no console / page / network error from the top-bar tools", not probs, probs[:3]
    )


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
        try:
            d.settle(1)
        except Exception as e:  # noqa: BLE001  # the page stays empty: say what it shows instead of crashing
            d.shot("mouse-offline-stuck")
            left = "page stayed empty: " + pg.evaluate("document.body.innerText").strip()[:200]
            print(left, "|", str(e)[:80], "| url:", pg.url)
            print("ui.log tail:", Path(os.environ["DLNET_WORKSPACE"], "ui.log").read_text()[-400:])
            continue
        left = pg.evaluate("(document.getElementById('banner')||{}).innerText || ''").strip()
        if not left:
            break
    try:
        print("token after reload:", pg.evaluate(tok)[:6], "hash:", pg.evaluate("location.hash"))
    except Exception:  # noqa: BLE001  # an error document has no token: the check below reports it
        print("no page token after reload, url:", pg.url)
    d.shot("mouse-offline-after-retry")
    rep.check(
        "after the server is back the page recovers (Retry / Reload)",
        left == "" and len(d.text()) > 15,
        left[:120],
    )
    d.take_problems()


def tab_to(pg, pred, tries=80):
    """Tab until the focused control satisfies `pred(focus_info)`; returns the info or None."""
    for _ in range(tries):
        pg.keyboard.press("Tab")
        f = pg.evaluate(FOCUS_JS) or {}
        if pred(f):
            return f
    return None


def toolbox_page(d, rep, keyboard):
    """Toolbox > Functions: the tree, the search filter, a function with its detail, a plot with its
    live preview (an inline SVG that holds no script), by click or by keyboard only."""
    pg, tag = d.page, "keyboard" if keyboard else "mouse"
    d.take_problems()
    d.go("#/toolbox")
    n_all = pg.locator("#view [role=treeitem]").count()
    rep.check(f"[{tag}] Toolbox lists functions in a tree", n_all > 5, n_all)
    rep.check(f"[{tag}] Toolbox says how many functions there are",
              re.search(r"\d+ functions", d.text()) is not None, d.text()[:80])  # fmt: skip
    if keyboard:
        to_top(pg)
        rep.check(f"[{tag}] Tab reaches the search box",
                  tab_to(pg, lambda f: f.get("id") == "toolbox-q") is not None, "")  # fmt: skip
        pg.keyboard.type("roc_curve")
    else:
        pg.fill("#toolbox-q", "roc_curve")
    time.sleep(0.8)
    n_roc = pg.locator("#view [role=treeitem][data-fn]").count()
    rep.check(f"[{tag}] the search filters the tree", 0 < n_roc < n_all, f"{n_roc} of {n_all}")
    d.shot(f"{tag}-toolbox-filtered")
    if keyboard:
        pg.keyboard.press("Tab")  # one Tab enters the tree (roving tabindex); the arrows walk it
        found = None
        for _ in range(10):
            cur = pg.evaluate(FOCUS_JS) or {}
            if "roc_curve" in cur.get("name", ""):
                found = cur
                break
            pg.keyboard.press("ArrowDown")
        rep.check(f"[{tag}] the keyboard reaches the roc_curve item", found is not None, "")
        pg.keyboard.press("Enter")
    else:
        pg.click("#view [role=treeitem][data-fn='plot.roc_curve']")
    time.sleep(1.5)
    body = d.text()
    rep.check(f"[{tag}] a function shows signature, example and Copy as code",
              all(w in body for w in ("Signature", "Example", "Copy as code")), body[:120])  # fmt: skip
    rep.check(f"[{tag}] the hash names the function",
              "fn=plot.roc_curve" in pg.evaluate("location.hash"), pg.evaluate("location.hash"))  # fmt: skip
    svg = pg.locator("#view .plot-preview svg").count()
    rep.check(f"[{tag}] a plot function shows its preview (an inline SVG)", svg == 1, svg)
    risky = pg.evaluate(
        "document.querySelectorAll('#view .plot-preview script, #view .plot-preview foreignObject,"
        " #view .plot-preview [onload], #view .plot-preview [onclick]').length"
    )
    rep.check(f"[{tag}] the preview holds no script, foreignObject or handler", risky == 0, risky)
    d.shot(f"{tag}-toolbox-plot-preview")
    if keyboard:
        rep.check(f"[{tag}] Tab reaches Copy as code",
                  tab_to(pg, lambda f: f.get("name") == "Copy as code") is not None, "")  # fmt: skip
        pg.keyboard.press("Enter")
    else:
        pg.click("#view button:has-text('Copy as code')")
    time.sleep(0.4)
    rep.check(f"[{tag}] Copy as code answers with a toast",
              pg.evaluate("document.getElementById('toast').textContent").strip() != "", "")  # fmt: skip
    probs = d.take_problems()
    rep.check(f"[{tag}] Toolbox: no console / page / network error", not probs, probs[:3])


def examples_page(d, rep, keyboard, out_dir):
    """Examples: the gallery, the Open dialog with the Jupyter command shown as text, opening an
    example into a folder, My examples, and the link to the Editor page."""
    pg, tag = d.page, "keyboard" if keyboard else "mouse"
    dest = str(Path(out_dir) / f"example-{tag}-{os.getpid()}")  # a new folder on every run
    d.take_problems()
    d.go("#/examples")
    cards = pg.locator("#view article.ex-card").count()
    rep.check(f"[{tag}] Examples shows a gallery of cards", cards >= 1, cards)
    if keyboard:
        to_top(pg)
        rep.check(f"[{tag}] Tab reaches Open on a card",
                  tab_to(pg, lambda f: f.get("name") == "Open") is not None, "")  # fmt: skip
        pg.keyboard.press("Enter")
    else:
        pg.click("#view article.ex-card button:has-text('Open')")
    time.sleep(0.6)
    rep.check(f"[{tag}] Open shows the dialog", pg.locator(MODAL).count() == 1, "")
    if keyboard:
        rep.check(f"[{tag}] Tab reaches the folder field",
                  tab_to(pg, lambda f: f.get("id") == "ex-dest") is not None, "")  # fmt: skip
        pg.keyboard.type(dest)
    else:
        pg.fill("#ex-dest", dest)
    cmd = pg.evaluate("document.getElementById('ex-cmd').textContent")
    rep.check(f"[{tag}] the dialog shows the --jupyter command line as text",
              cmd.startswith("dlnet example open ") and cmd.endswith("--jupyter") and dest in cmd, cmd)  # fmt: skip
    d.shot(f"{tag}-examples-open-dialog")
    if keyboard:
        rep.check(f"[{tag}] Tab reaches Open example",
                  tab_to(pg, lambda f: f.get("name") == "Open example") is not None, "")  # fmt: skip
        pg.keyboard.press("Enter")
    else:
        pg.click(f"{MODAL} button:has-text('Open example')")
    t0, waited = time.time(), "ok"
    try:  # the notice appears when the copy is done
        pg.wait_for_function(
            "() => document.getElementById('view').innerText.toLowerCase().includes('example opened')",
            timeout=15000,
        )
    except Exception as exc:  # noqa: BLE001 - reported below, with the page text
        waited = f"{type(exc).__name__}: {str(exc)[:160]}"
    print(
        f"examples: notice wait {waited} after {time.time() - t0:.1f}s, hash {pg.evaluate('location.hash')}"
    )
    rep.check(
        f"[{tag}] the example is copied into the folder",
        (Path(dest) / "example.py").is_file(),
        dest,
    )
    view = pg.evaluate("document.getElementById('view').innerText").lower()
    rep.check(
        f"[{tag}] the page says the example was opened",
        "example opened" in view,
        view[:300].replace("\n", " | "),
    )
    d.shot(f"{tag}-examples-opened")
    link = pg.locator("#view a:has-text('Open in Editor')").first
    href = link.get_attribute("href") or ""
    rep.check(f"[{tag}] Open in Editor points at the Editor page with the folder",
              href.startswith("#/editor?folder="), href)  # fmt: skip
    mine_rows = pg.locator("#view table tbody tr").count()
    rep.check(
        f"[{tag}] My examples lists the opened folder",
        mine_rows >= 1 and dest in d.text(),
        mine_rows,
    )
    if keyboard:
        rep.check(f"[{tag}] Tab reaches Open in Editor",
                  tab_to(pg, lambda f: f.get("name") == "Open in Editor") is not None, "")  # fmt: skip
        pg.keyboard.press("Enter")
    else:
        link.click()
    d.settle(0.8)
    rep.check(f"[{tag}] Open in Editor opens the Editor page",
              pg.evaluate("location.hash").startswith("#/editor"), pg.evaluate("location.hash"))  # fmt: skip
    probs = d.take_problems()
    rep.check(f"[{tag}] Examples: no console / page / network error", not probs, probs[:3])


def run_mouse(d, rep, base, data_csv):
    for label, h in PAGES:
        audit_page(d, label, h, rep, "mouse")
    # navigating by clicking the six sections of the top bar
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
    chrome_tools(d, rep, keyboard=False)
    toolbox_page(d, rep, keyboard=False)
    examples_page(d, rep, False, OUT_DIR)
    design_in_ui(d, rep, "mouse", keyboard=False)
    offline_retry(d, rep)


def first_run_keyboard(d, rep):
    """The First run card of an empty workspace, by keyboard only: the three steps with their state as
    text, the sample's profile, the run as a job, and the focus on "Open the results" when it ends."""
    pg = d.page
    d.go("#/home")
    card = pg.locator("#first-run")
    rep.check("an empty workspace shows the First run card", card.count() == 1, d.text()[:120])
    steps = pg.locator("#first-run .firstrun-state").all_inner_texts()
    rep.check(
        "every step states its state as text",
        len(steps) == 3 and all(re.search(r"to do|running|done|failed", x) for x in steps),
        steps,
    )
    d.shot("keyboard-first-run")
    to_top(pg)
    f = focus_by_label(pg, r"^Show the profile$")
    rep.check("the profile button is reachable by Tab and is a button", bool(f), f)
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#first-run dl", timeout=30000)
    rep.check(
        "the profile says what the data is and means",
        re.search(r"Plugin.*tabular.*What it means", d.text(), re.IGNORECASE) is not None,
        d.text()[:300],
    )
    pg.select_option("#fr-kind", "file")
    rep.check(
        "with no data file the card says so and points to the upload page",
        pg.locator("#first-run").inner_text().count("no data file yet") >= 1
        and pg.locator("#fr-file").is_disabled()
        and pg.locator("#first-run a[href='#/projects/files']").count() >= 1,
        d.text()[:200],
    )
    pg.select_option("#fr-kind", "sample")
    pg.click("#fr-profile")
    pg.wait_for_selector("#first-run dl", timeout=30000)
    run = pg.locator("#fr-run")
    rep.check("Run is enabled once the checks passed and a profile is shown", run.is_enabled(), "")
    run.focus()
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#fr-job:not([hidden])", timeout=30000)
    pg.reload()  # F5 in the middle of the run: the card finds its job again
    d.settle()
    pg.wait_for_selector("#fr-job:not([hidden])", timeout=30000)
    rep.check(
        "after a reload step 3 is running, the log link is back and Run cannot start a second run",
        "running" in pg.locator("#fr-state-run").inner_text()
        and pg.locator("#fr-job").is_visible(),
        pg.locator("#fr-state-run").inner_text(),
    )
    pg.select_option("#fr-kind", "sample")
    pg.click("#fr-profile")
    pg.wait_for_selector("#first-run dl", timeout=30000)
    rep.check(
        "Run stays disabled while the first run is running", pg.locator("#fr-run").is_disabled(), ""
    )
    pg.wait_for_selector("#fr-results:not([hidden])", timeout=600000)
    rep.check(
        "when the run ends the focus is on Open the results",
        pg.evaluate("document.activeElement.id") == "fr-results",
        pg.evaluate("document.activeElement.outerHTML.slice(0,80)"),
    )
    pg.keyboard.press("Enter")
    time.sleep(1.5)
    rep.check(
        "Open the results opens the Results page of that run",
        "#/results/run/" in pg.evaluate("location.hash"),
        pg.evaluate("location.hash"),
    )
    d.go("#/home")
    rep.check("the card is gone once a run exists", pg.locator("#first-run").count() == 0, "")
    d.take_problems()


def run_keyboard(d, rep, base, data_csv):
    pg = d.page
    first_run_keyboard(d, rep)  # on an empty workspace: the data file is made after it
    make_csv(data_csv)
    pg.reload(wait_until="load")  # a real load: blur() does not reset where Tab starts
    pg.wait_for_selector("#skip", state="attached", timeout=30000)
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
        to_top(pg)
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

    # the six sections of the top bar by keyboard
    d.go("#/home")
    for label, h in SECTIONS[1:]:
        to_top(pg)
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
        dialog = pg.locator(MODAL).count()
        rep.check(f"Enter on '{opener['name']}' opens a dialog", dialog == 1, dialog)
        if dialog:
            d.shot("keyboard-dialog-open")
            inside = True
            for _ in range(25):
                pg.keyboard.press("Tab")
                inside = inside and pg.evaluate(
                    "document.querySelector('[role=dialog][aria-modal=true]').contains(document.activeElement)"
                )
            rep.check("Tab stays inside the dialog", inside, "")
            pg.keyboard.press("Escape")
            time.sleep(0.5)
            rep.check("Esc closes the dialog", pg.locator(MODAL).count() == 0, "")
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
    chrome_tools(d, rep, keyboard=True)
    toolbox_page(d, rep, keyboard=True)
    examples_page(d, rep, True, OUT_DIR)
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
        data = {"path": f"{ws}/data/data.csv"}
        if mode == "mouse":  # the keyboard run needs an empty workspace first (the First run card)
            make_csv(data["path"])
        with sync_playwright() as pw:
            d = Page(pw, base, art, rep)
            try:
                (run_mouse if mode == "mouse" else run_keyboard)(d, rep, base, data["path"])
            finally:
                d.browser.close()
    finally:
        lib.stop(SERVER["p"])
    log = Path(f"{ws}/ui.log").read_text()
    at = log.find(lib.TRACE)
    rep.check("no traceback in the server log", at < 0, log[max(at - 300, 0) : at + 700])
    return rep.done()


if __name__ == "__main__":
    sys.exit(main())
