/* The page frame: version, theme, workspace link, and the live signals in the navigation. */

import { api } from "./api.js";
import { S, VERSION, busy, icon, store, t } from "./core.js";

export function applyChrome() {
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-ico]")) el.replaceChildren(icon(el.dataset.ico));
  document.getElementById("ver").textContent = VERSION;
  const th = store("theme") || "auto";
  const btn = document.getElementById("theme");
  btn.textContent = t("theme." + th);
  btn.setAttribute("aria-label", t("chrome.theme"));
  const ws = S.state ? S.state.workspace : "";
  const link = document.getElementById("ws-link");
  link.textContent = ws ? "▸ " + ws : t("nav.workspace");
  link.title = t("nav.workspace") + (ws ? ": " + ws : "");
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

/** Running jobs (badge on Lab) and the MCP server (dot on Connect); both are read out politely. */
export async function pollChrome() {
  try {
    const { jobs } = await api("GET", "/api/jobs");
    const n = jobs.filter((j) => busy(j.status)).length;
    const b = document.getElementById("jobs-badge");
    b.hidden = !n;
    b.textContent = n;
    b.setAttribute("aria-label", t("chrome.jobs_running", { n }));
    const st = await api("GET", "/api/state");
    const dot = document.getElementById("mcp-dot");
    dot.classList.toggle("on", !!st.mcp.running);
    dot.title = st.mcp.running ? t("ai.running") : t("ai.stopped");
    dot.setAttribute("aria-label", dot.title);
  } catch (e) { /* the next tick tries again */ }
}
