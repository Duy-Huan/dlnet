/* DLNet dashboard (`dlnet ui`). ES modules, no build step, no network access beyond this machine.
 * Every visible word comes from i18n/en.json through t(); every key used must exist and every key
 * must be used (tests/test_ui.py reads every file under ui/js/). Data is put on the page with
 * textContent only (h()), never as HTML. */

import { applyChrome, loadState, pollChrome, setTheme } from "./chrome.js";
import { S, store } from "./core.js";
import { route } from "./router.js";

async function boot() {
  S.dict = await fetch("/static/i18n/en.json").then((r) => r.json());
  document.getElementById("theme").addEventListener("click", () => {
    const order = ["auto", "light", "dark"];
    setTheme(order[(order.indexOf(store("theme") || "auto") + 1) % order.length]);
  });
  document.getElementById("skip").addEventListener("click", (e) => {
    e.preventDefault();
    document.getElementById("view").focus();
  });
  applyChrome();
  try { await loadState(); } catch (e) { /* the banner explains; the router renders the error page */ }
  window.addEventListener("hashchange", route);
  route();
  pollChrome();
  setInterval(() => { if (!document.hidden) pollChrome(); }, 5000);
}

boot();
