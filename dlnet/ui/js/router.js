/* Hash router. Six sections plus Settings (see ROUTES); the hashes of the old layouts are redirected, an
 * unknown hash gets a real "not found" page, and every change of page moves focus to <main> and
 * announces the page title. */

import { ctaLink, head, subnav } from "./components.js";
import { S, VERSION, clearTimers, h, put, t } from "./core.js";
import { viewComing } from "./pages/coming.js";
import { viewCommands } from "./pages/commands.js";
import { viewConnect } from "./pages/connect.js";
import { viewEditor } from "./pages/editor.js";
import { viewFiles } from "./pages/files.js";
import { viewHome } from "./pages/home.js";
import { viewJobs } from "./pages/jobs.js";
import { viewLab } from "./pages/lab.js";
import { viewModel } from "./pages/model.js";
import { viewModels } from "./pages/models.js";
import { viewNew } from "./pages/new.js";
import { viewRun } from "./pages/run.js";
import { viewRuns } from "./pages/runs.js";
import { viewSettings } from "./pages/settings.js";
import { viewSystem } from "./pages/system.js";
import { viewWorkspace } from "./pages/workspace.js";

/* path -> page. `rest` means the page takes the remaining path (a run name, a command...); `need` that it must have one.
 * Six sections in the top bar (Home, Projects, Editor, Toolbox, Examples, Results) plus Settings. */
export const ROUTES = {
  "home": { view: viewHome, nav: "home", title: () => t("nav.home") },
  "home/new": { view: viewNew, nav: "home", title: () => t("new.title"), narrow: true },
  "projects": { view: viewComing("projects"), nav: "projects", title: () => t("nav.projects") },
  "projects/files": { view: viewFiles, nav: "projects", title: () => t("nav.files") },
  "editor": { view: viewComing("editor"), nav: "editor", title: () => t("nav.editor") },
  "toolbox": { view: viewComing("toolbox"), nav: "toolbox", title: () => t("nav.toolbox") },
  "toolbox/trials": { view: viewLab, nav: "toolbox", title: () => t("nav.trials") },
  "toolbox/jobs": { view: viewJobs, nav: "toolbox", title: () => t("nav.jobs") },
  "toolbox/commands": { view: viewCommands, nav: "toolbox", title: () => t("nav.commands"), rest: true },
  "examples": { view: viewComing("examples"), nav: "examples", title: () => t("nav.examples") },
  "results": { view: viewRuns, nav: "results", title: () => t("nav.results") },
  "results/run": { view: viewRun, nav: "results", title: () => t("nav.run"), rest: true, need: true, sub: "results" },
  "results/models": { view: viewModels, nav: "results", title: () => t("nav.models") },
  "results/model": { view: viewModel, nav: "results", title: () => t("nav.model"), rest: true, need: true, sub: "results/models" },
  "settings": { view: viewSettings, nav: "settings", title: () => t("nav.settings"), narrow: true },
  "settings/ai": { view: viewConnect, nav: "settings", title: () => t("nav.ai") },
  "settings/system": { view: viewSystem, nav: "settings", title: () => t("nav.system") },
  "settings/workspace": { view: viewWorkspace, nav: "settings", title: () => t("ws.title"), narrow: true },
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

/* the pages of each section, shown as tabs under the top bar (a section with one page shows none) */
const SECTION_TABS = {
  home: (key) => (key === "home/new" ? [{ key: "home", href: "#/home", label: t("nav.home") }, { key: "home/new", href: "#/home/new", label: t("new.title") }] : []),
  projects: () => [{ key: "projects", href: "#/projects", label: t("nav.projects") }, { key: "projects/files", href: "#/projects/files", label: t("nav.files") }],
  toolbox: () => [{ key: "toolbox", href: "#/toolbox", label: t("nav.toolbox") }, { key: "toolbox/trials", href: "#/toolbox/trials", label: t("nav.trials") },
    { key: "toolbox/jobs", href: "#/toolbox/jobs", label: t("nav.jobs") }, { key: "toolbox/commands", href: "#/toolbox/commands", label: t("nav.commands") }],
  results: () => [{ key: "results", href: "#/results", label: t("nav.runs") }, { key: "results/models", href: "#/results/models", label: t("nav.models") }],
  settings: () => [{ key: "settings", href: "#/settings", label: t("nav.general") }, { key: "settings/ai", href: "#/settings/ai", label: t("nav.ai") },
    { key: "settings/system", href: "#/settings/system", label: t("nav.system") }, { key: "settings/workspace", href: "#/settings/workspace", label: t("ws.title") }],
  start: () => [{ key: "start", href: "#/start", label: t("nav.overview") }, { key: "start/new", href: "#/start/new", label: t("new.title") },
    { key: "start/workspace", href: "#/start/workspace", label: t("ws.title") }],
  designs: () => [{ key: "designs", href: "#/designs", label: t("nav.runs") }, { key: "designs/models", href: "#/designs/models", label: t("nav.models") }],
  lab: () => [{ key: "lab", href: "#/lab", label: t("nav.trials") }, { key: "lab/jobs", href: "#/lab/jobs", label: t("nav.jobs") },
    { key: "lab/commands", href: "#/lab/commands", label: t("nav.commands") }],
  files: () => [{ key: "files", href: "#/files", label: t("nav.files") }, { key: "files/editor", href: "#/files/editor", label: t("nav.editor") }],
  connect: () => [{ key: "connect", href: "#/connect", label: t("nav.ai") }, { key: "connect/system", href: "#/connect/system", label: t("nav.system") }],
};

/* every hash of the earlier layouts (nine pages, then five sections) -> where the page lives now. Two-segment keys win. */
export const REDIRECTS = {
  "start/new": "home/new", "start/workspace": "settings/workspace", "designs/run": "results/run", "designs/models": "results/models",
  "designs/model": "results/model", "lab/jobs": "toolbox/jobs", "lab/commands": "toolbox/commands", "connect/system": "settings/system",
  start: "home", designs: "results", lab: "toolbox/trials", files: "projects/files", connect: "settings/ai",
  overview: "home", workspace: "settings/workspace", new: "home/new", runs: "results", run: "results/run", models: "results/models",
  model: "results/model", jobs: "toolbox/jobs", commands: "toolbox/commands", ai: "settings/ai", system: "settings/system",
};

/** "designs/run/demo" -> "results/run/demo"; null when the path is not an old one. */
export function redirectOf(path) {
  const segs = path.split("/");
  for (const n of [2, 1]) {
    const to = REDIRECTS[segs.slice(0, n).join("/")];
    if (to && (n === 1 || segs.length >= 2)) return [to, ...segs.slice(n)].join("/");
  }
  return null;
}

/** "results/run/demo?x=1" -> { key: "results/run", rest: "demo", def } or { def: null } when unknown. */
export function resolve(path) {
  const segs = path.split("/");
  if (path === "") return { key: "home", rest: "", def: ROUTES.home };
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
    h("div", { class: "row" }, ctaLink("#/home", t("notfound.home"), true), ctaLink("#/results", t("notfound.results")), ctaLink("#/toolbox", t("notfound.toolbox"))));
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
  const moved = redirectOf(path);
  if (moved) {
    location.replace("#/" + moved + (query ? "?" + query : ""));
    return;
  }
  const { key, rest, def } = resolve(path);
  const params = Object.fromEntries(new URLSearchParams(query || ""));
  const main = document.getElementById("view");
  const changed = lastHash !== null && raw !== lastHash;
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
    const items = mk ? mk(key) : [];
    if (items.length) tabs.append(subnav(def.sub || key, items));
    put(main, h("div", { class: "skeleton", "aria-busy": "true", "aria-label": t("common.loading") }, h("span"), h("span"), h("span")));
    try {
      await def.view(main, decodeURIComponent(rest), params);
    } catch (e) {
      errorPage(main, e);
    }
  }
  if (initial) announce(def ? def.title() : t("notfound.title"));
  if (changed) {
    announce(def ? def.title() : t("notfound.title"));
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
}
