"""CHAT_DRIVE: the Chat of v2.7.0, driven like a person against fake agent CLIs.

Since v2.9.0 the Chat is the dock that the Chat toggle of the top bar opens on the right of every
page (`dlnet/ui/js/chat_dock.js`), not a section of the navigation. The drive opens the dock and
works inside it. In 2.9.0 the dock is only a placeholder ("No conversation yet"): the conversation
arrives with the chat package, so the scenario cannot run yet and stays PENDING until a message
composer exists in the dock.

    chat_drive.py mouse      new session, model picker, send, streamed reply, usage panel,
                             Continue in... (handoff), Undo of the edit - by clicking
    chat_drive.py keyboard   the same flow with Tab / Enter / Esc and the `/` menu only

Written before the feature (upgrade/v2.7.0.md): the matrix marks it `pending`. While the dock has
no message composer this prints `CHAT FEATURE MISSING: ...` and exits 1, which the runner reports as
PENDING. Once the dock holds a conversation the checks below are the acceptance test; adjust the accessible names
(CHAT_NAMES) to the final UI strings, nothing else. `fake_agent.py` provides claude, codex and agy
on PATH, so no network or login is used.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import lib
import ui_drive as ud

# accessible names the Chat page is expected to expose (regex, case-insensitive)
CHAT_NAMES = {
    "nav": r"^chat$",  # the toggle button of the top bar (#chat-toggle)
    "new": r"new (chat|session)",
    "model": r"model",
    "composer": r"(message|prompt|ask)",
    "send": r"^send$",
    "usage": r"usage",
    "handoff": r"continue in",
    "undo": r"^undo",
}


def find(pg, key, role="button"):
    return pg.get_by_role(role, name=re.compile(CHAT_NAMES[key], re.IGNORECASE))


def toggle(pg):
    return pg.get_by_role("button", name=re.compile(CHAT_NAMES["nav"], re.IGNORECASE))


def has_chat(d) -> str:
    """'' when the Chat dock can hold a conversation, else why not."""
    d.go("#/home")
    btn = toggle(d.page)
    if btn.count() == 0:
        return "no Chat toggle in the top bar"
    btn.first.click()
    d.settle(0.5)
    box = d.page.locator("#chat-dock").get_by_role(
        "textbox", name=re.compile(CHAT_NAMES["composer"], re.IGNORECASE)
    )
    if box.count() == 0:
        return (
            "the Chat dock opens but has no message composer (a placeholder until the chat package)"
        )
    return ""


def flow(d, rep, keyboard: bool, tag: str):
    pg = d.page
    d.take_problems()

    def act(loc, what):
        """Click, or focus + Enter when only the keyboard is allowed."""
        if not rep.check(f"[{tag}] {what}: control is there", loc.count() >= 1, what):
            return False
        if keyboard:
            loc.first.focus()
            pg.keyboard.press("Enter")
        else:
            loc.first.click()
        d.settle(0.8)
        return True

    if pg.get_attribute("#chat-toggle", "aria-expanded") != "true":
        act(toggle(pg), "open the Chat dock")
    rep.check(f"[{tag}] the Chat dock is titled", pg.locator("#chat-dock-title").count() == 1, "")
    act(find(pg, "new"), "new session")
    picker = find(pg, "model", "combobox")
    act(picker if picker.count() else find(pg, "model"), "model picker")
    if pg.get_by_role("option", name=re.compile("fake", re.IGNORECASE)).count():
        act(
            pg.get_by_role("option", name=re.compile("fake-opus|fake", re.IGNORECASE)),
            "pick a fake model",
        )
    box = pg.get_by_role("textbox", name=re.compile(CHAT_NAMES["composer"], re.IGNORECASE))
    if rep.check(f"[{tag}] composer is there", box.count() >= 1, ""):
        box.first.focus() if keyboard else box.first.click()
        if keyboard:
            pg.keyboard.type("/")
            rep.check(
                f"[{tag}] the / menu opens",
                pg.get_by_role("menu").count() + pg.get_by_role("listbox").count() >= 1,
                "",
            )
            pg.keyboard.press("Escape")
            pg.keyboard.press("Backspace")
        box.first.fill("please edit one file")
        act(find(pg, "send"), "send")
    d.settle(3)
    rep.check(f"[{tag}] the fake agent's reply is shown", "Fake" in d.text(), d.text()[:120])
    d.shot(f"chat-{tag}-reply")
    act(find(pg, "usage"), "usage panel")
    rep.check(
        f"[{tag}] usage shows tokens",
        re.search(r"token|\d+\s*in", d.text(), re.IGNORECASE) is not None,
        d.text()[:120],
    )
    d.shot(f"chat-{tag}-usage")
    act(find(pg, "handoff"), "handoff: Continue in...")
    rep.check(
        f"[{tag}] handoff lists another agent",
        re.search(r"codex|agy|claude", d.text(), re.IGNORECASE) is not None,
        d.text()[:120],
    )
    if keyboard:
        pg.keyboard.press("Escape")
    edit = Path(os.environ["SCRATCH"]) / "fake_agent_edit.txt"
    act(find(pg, "undo"), "Undo the edit")
    rep.check(
        f"[{tag}] Undo restored the file", not edit.exists() or edit.read_text() == "", str(edit)
    )
    probs = d.take_problems()
    rep.check(f"[{tag}] no console / page / network error", not probs, probs[:3])


def main() -> int:
    mode = sys.argv[1]
    rep = lib.Report(f"CHAT_DRIVE_{mode.upper()}")
    ws = os.environ["DLNET_WORKSPACE"]
    art = Path(os.environ.get("QA_ART", os.environ["SCRATCH"] + "/art")) / "chat"
    art.mkdir(parents=True, exist_ok=True)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: need browser-drive")
        return 77
    fake_bin = f"{os.environ['SCRATCH']}/fake-bin"
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fake_agent.py")), "install", fake_bin],
        check=True,
    )
    os.environ["PATH"] = f"{fake_bin}:{os.environ['PATH']}"
    port = lib.free_port()
    base = f"http://127.0.0.1:{port}/"
    argv = [lib.DLNET, "ui", "--no-browser", "--port", str(port), "--workspace", ws]
    proc = lib.spawn(argv, log=f"{ws}/ui.log")
    try:
        if not rep.check("dlnet ui starts", lib.wait_http(base), ""):
            return rep.done()
        with sync_playwright() as pw:
            d = ud.Page(pw, base, art, rep)
            try:
                missing = has_chat(d)
                if missing:
                    print(f"CHAT FEATURE MISSING: {missing}")
                    return 1
                flow(d, rep, mode == "keyboard", mode)
            finally:
                d.browser.close()
    finally:
        lib.stop(proc)
    return rep.done()


if __name__ == "__main__":
    sys.exit(main())
