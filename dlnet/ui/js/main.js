/* DLNet dashboard (`dlnet ui`). ES modules, no build step, no network access beyond this machine.
 * Every visible word comes from i18n/en.json through t(); every key used must exist and every key
 * must be used (tests/test_ui.py reads every file under ui/js/). Data is put on the page with
 * textContent only (h()), never as HTML. */

import { applyChrome, loadState, startChromePolling } from "./chrome.js";
import { initChatDock } from "./chat_dock.js";
import { S } from "./core.js";
import { initJobsPopover } from "./jobs_popover.js";
import { route } from "./router.js";

const SECTIONS = ["home", "projects", "editor", "toolbox", "examples", "results"];

/** Alt+1..6 open the six sections, Alt+S Settings, Alt+J the Jobs popover, Alt+C the Chat dock. */
function shortcuts(jobs, chat) {
  document.addEventListener("keydown", (e) => {
    if (!e.altKey || e.ctrlKey || e.metaKey) return;
    const k = e.key.toLowerCase();
    const n = SECTIONS[Number(k) - 1];
    if (n) location.hash = "#/" + n;
    else if (k === "s") location.hash = "#/settings";
    else if (k === "j") jobs.toggle();
    else if (k === "c") chat.toggle();
    else return;
    e.preventDefault();
  });
}

async function boot() {
  S.dict = await fetch("/static/i18n/en.json").then((r) => r.json());
  document.getElementById("skip").addEventListener("click", (e) => {
    e.preventDefault();
    document.getElementById("view").focus();
  });
  applyChrome();
  const jobs = initJobsPopover();
  const chat = initChatDock();
  shortcuts(jobs, chat);
  try { await loadState(); } catch (e) { /* the banner explains; the router renders the error page */ }
  chat.draw();  // the workspace is known now
  window.addEventListener("hashchange", route);
  route();
  startChromePolling();
}

boot();
