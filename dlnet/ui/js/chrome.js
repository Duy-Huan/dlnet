/* The page frame: version, theme, and the live signals of the top bar (running jobs, MCP server). */

import { api } from "./api.js";
import { S, VERSION, icon, put, store, t } from "./core.js";

export function applyChrome() {
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-ico]")) put(el, icon(el.dataset.ico));
  document.getElementById("ver").textContent = VERSION;
  document.getElementById("main-nav").setAttribute("aria-label", t("chrome.main_nav"));
}

export function setTheme(next) {
  store("theme", next);
  if (next === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", next);
  applyChrome();
}

export async function loadState() {
  S.state = await api("GET", "/api/state");
  applyChrome();
}

let chromeBusy = false;

/** Re-reads the chrome signals every 5 s while a job runs, every 20 s otherwise (and never in a hidden tab). */
export function startChromePolling() {
  const tick = async () => {
    if (!document.hidden) await pollChrome();
    setTimeout(tick, chromeBusy ? 5000 : 20000);
  };
  tick();
}

/** Running jobs (badge on Jobs) and the MCP server (dot on Settings); both are read out politely. */
export async function pollChrome() {
  try {
    const st = await api("GET", "/api/state");  // one request: the job count rides along with the MCP state
    const n = st.jobs_running || 0;
    chromeBusy = n > 0;
    const b = document.getElementById("jobs-badge");
    b.hidden = !n;
    b.textContent = n;
    b.setAttribute("aria-label", t("chrome.jobs_running", { n }));
    const dot = document.getElementById("mcp-dot");
    dot.classList.toggle("on", !!st.mcp.running);
    dot.title = st.mcp.running ? t("ai.running") : t("ai.stopped");
    dot.setAttribute("aria-label", dot.title);
  } catch (e) { /* the next tick tries again */ }
}
