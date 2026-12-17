/* Hash router. Five sections (Start, Designs, Lab, Files, Connect); old hashes are redirected, an
 * unknown hash gets a real "not found" page, and every change of page moves focus to <main> and
 * announces the page title. */

import { ctaLink, head, subnav } from "./components.js";
import { S, VERSION, clearTimers, h, put, t } from "./core.js";
import { viewCommands } from "./pages/commands.js";
import { viewConnect } from "./pages/connect.js";
import { viewEditor } from "./pages/editor.js";
import { viewFiles } from "./pages/files.js";
import { viewJobs } from "./pages/jobs.js";
import { viewLab } from "./pages/lab.js";
import { viewModel } from "./pages/model.js";
import { viewModels } from "./pages/models.js";
import { viewNew } from "./pages/new.js";
import { viewRun } from "./pages/run.js";
import { viewRuns } from "./pages/runs.js";
import { viewStart } from "./pages/start.js";
import { viewSystem } from "./pages/system.js";
import { viewWorkspace } from "./pages/workspace.js";

/* path -> page. `rest` means the page takes the remaining path (a run name, a command...); `need` that it must have one. */
export const ROUTES = {
  "start": { view: viewStart, nav: "start", title: () => t("nav.overview") },
  "start/new": { view: viewNew, nav: "start", title: () => t("new.title"), narrow: true },
  "start/workspace": { view: viewWorkspace, nav: "start", title: () => t("ws.title"), narrow: true },
  "designs": { view: viewRuns, nav: "designs", title: () => t("nav.runs") },
  "designs/run": { view: viewRun, nav: "designs", title: () => t("nav.run"), rest: true, need: true, sub: "designs" },
  "designs/models": { view: viewModels, nav: "designs", title: () => t("nav.models") },
  "designs/model": { view: viewModel, nav: "designs", title: () => t("nav.model"), rest: true, need: true, sub: "designs/models" },
  "lab": { view: viewLab, nav: "lab", title: () => t("nav.trials") },
  "lab/jobs": { view: viewJobs, nav: "lab", title: () => t("nav.jobs") },
  "lab/commands": { view: viewCommands, nav: "lab", title: () => t("nav.commands"), rest: true },
  "files": { view: viewFiles, nav: "files", title: () => t("nav.files") },
  "files/editor": { view: viewEditor, nav: "files", title: () => t("nav.editor") },
  "connect": { view: viewConnect, nav: "connect", title: () => t("nav.ai") },
  "connect/system": { view: viewSystem, nav: "connect", title: () => t("nav.system") },
};

/* the pages of each section, shown as tabs under the header */
const SECTION_TABS = {
  start: () => [{ key: "start", href: "#/start", label: t("nav.overview") }, { key: "start/new", href: "#/start/new", label: t("new.title") },
    { key: "start/workspace", href: "#/start/workspace", label: t("ws.title") }],
  designs: () => [{ key: "designs", href: "#/designs", label: t("nav.runs") }, { key: "designs/models", href: "#/designs/models", label: t("nav.models") }],
  lab: () => [{ key: "lab", href: "#/lab", label: t("nav.trials") }, { key: "lab/jobs", href: "#/lab/jobs", label: t("nav.jobs") },
    { key: "lab/commands", href: "#/lab/commands", label: t("nav.commands") }],
  files: () => [{ key: "files", href: "#/files", label: t("nav.files") }, { key: "files/editor", href: "#/files/editor", label: t("nav.editor") }],
  connect: () => [{ key: "connect", href: "#/connect", label: t("nav.ai") }, { key: "connect/system", href: "#/connect/system", label: t("nav.system") }],
};

/* the hashes of the nine-page layout -> where they live now */
export const LEGACY = {
  overview: "start", workspace: "start/workspace", new: "start/new", runs: "designs", run: "designs/run", models: "designs/models",
  model: "designs/model", jobs: "lab/jobs", commands: "lab/commands", ai: "connect", system: "connect/system",
};

/** "designs/run/demo?x=1" -> { key: "designs/run", rest: "demo", def } or { def: null } when unknown. */
export function resolve(path) {
  const segs = path.split("/");
  if (path === "") return { key: "start", rest: "", def: ROUTES.start };
  const two = segs.slice(0, 2).join("/");
  for (const [key, n] of [[two, 2], [segs[0], 1]]) {
    const def = ROUTES[key];
    if (!def || (n === 2 && segs.length < 2)) continue;
    const rest = segs.slice(n).join("/");
    if ((rest && !def.rest) || (def.need && !rest)) continue;
    return { key, rest, def };
  }
  return { key: null, rest: "", def: null };
}

function announce(text) {
  document.title = text + " · DLNet " + VERSION;
  const live = document.getElementById("announce");
  live.textContent = "";
  setTimeout(() => { live.textContent = text; }, 30);
}

function notFound(main, raw) {
  put(main, head(t("notfound.title"), t("notfound.lead", { path: "#/" + raw })),
    h("div", { class: "row" }, ctaLink("#/start", t("notfound.start"), true), ctaLink("#/designs", t("notfound.designs")), ctaLink("#/lab", t("notfound.lab"))));
}

/** A failed page: a friendly headline, a retry, and the technical details folded away. */
export function errorPage(main, err) {
  put(main, h("h1", {}, t("error.title")), h("p", { class: "bad", role: "alert" }, err.message),
    h("div", { class: "row" }, h("button", { type: "button", class: "primary", onclick: () => window.dispatchEvent(new HashChangeEvent("hashchange")) }, t("error.retry"))),
    err.detail && err.detail !== err.message ? h("details", { class: "more" }, h("summary", {}, t("error.details")), h("pre", { class: "code" }, err.detail)) : null);
}

let lastHash = null;  // null until the first page is shown: focus stays on the skip link at load

export async function route() {
  clearTimers();
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query] = raw.split("?");
  const first = path.split("/")[0];
  if (LEGACY[first]) {
    const rest = path.split("/").slice(1).join("/");
    location.replace("#/" + LEGACY[first] + (rest ? "/" + rest : "") + (query ? "?" + query : ""));
    return;
  }
  const { key, rest, def } = resolve(path);
  const params = Object.fromEntries(new URLSearchParams(query || ""));
  const main = document.getElementById("view");
  const moved = lastHash !== null && raw !== lastHash;
  const initial = lastHash === null;
  lastHash = raw;
  for (const a of document.querySelectorAll("[data-nav]")) {
    const on = def && a.dataset.nav === def.nav;
    a.classList.toggle("on", !!on);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  const tabs = document.getElementById("subnav");
  tabs.replaceChildren();
  S.view = key || "notfound";
  main.className = def && def.narrow ? "narrow" : "";
  if (!def) notFound(main, path);
  else {
    const mk = SECTION_TABS[def.nav];
    if (mk) tabs.append(subnav(def.sub || key, mk()));
    put(main, h("div", { class: "skeleton", "aria-busy": "true", "aria-label": t("common.loading") }, h("span"), h("span"), h("span")));
    try {
      await def.view(main, decodeURIComponent(rest), params);
    } catch (e) {
      errorPage(main, e);
    }
  }
  if (initial) announce(def ? def.title() : t("notfound.title"));
  if (moved) {
    announce(def ? def.title() : t("notfound.title"));
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
}
