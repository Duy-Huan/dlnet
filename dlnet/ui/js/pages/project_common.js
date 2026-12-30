/* Shared by the Projects pages: the registered projects, the current one (?p=<path>, else the last one
 * used), the page header with its five tabs, the typed-confirmation dialog and the lane graph SVG. */

import { api } from "../api.js";
import { commandBox, ctaLink, dialog, head, pickPath, toast } from "../components.js";
import { S, commandText, h, put, reload, store, t } from "../core.js";

export const query = (path) => "?path=" + encodeURIComponent(path);

export async function loadProjects() {
  return (await api("GET", "/api/projects")).projects;
}

/** The project a page works on: the `p` parameter, the one used last, else the first registered. */
export function current(rows, params) {
  const want = (params && params.p) || store("project");
  const row = rows.find((r) => r.path === want && r.exists) || rows.find((r) => r.exists) || null;
  if (row) store("project", row.path);
  return row;
}

export async function openFolder() {
  const path = await pickPath("folder", S.state.workspace);
  if (!path) return;
  const r = await api("POST", "/api/projects/open", { path });
  store("project", r.project.path);
  location.hash = "#/projects/git?p=" + encodeURIComponent(r.project.path);
}

/** Header of every Projects page: title, New project / Open folder, then the page body. */
export function shell(main, body, cur) {
  put(main, head(t("nav.projects"), t("projects.lead"),
    ctaLink("#/projects/new", t("projects.new"), true),
    h("button", { type: "button", onclick: () => openFolder().catch((e) => toast(e.message)) }, t("projects.open"))),
    cur ? h("p", { class: "hint" }, h("strong", {}, cur.name), " · ", h("span", { class: "mono" }, cur.path)) : null, body);
}

export function noProject() {
  return h("div", { class: "empty" }, h("p", {}, t("projects.none")), h("div", { class: "row u-justify-content-center" }, ctaLink("#/projects/new", t("projects.new"), true)));
}

/** A project without version control, a normal state of a new folder: what the page would show (`what`) and
 * the commands that start it. DLNet does not run them: `git add -A` takes everything that is in the folder. */
export function noGit(cur, what) {
  return h("section", { class: "card", id: "no-git" }, h("h2", {}, t("projects.no_git")), h("p", {}, what), h("p", {}, t("projects.no_git_do")),
    commandBox(commandText(["cd", cur.path]) + ' && git init -b main && git add -A && git commit -m "start"'),
    h("p", { class: "hint" }, t("projects.no_git_data")),
    h("button", { type: "button", class: "gap-top-sm", onclick: () => reload() }, t("projects.no_git_again")));
}

/** A yes / no dialog; resolves true when the button is pressed. */
export function confirmDialog(title, text, okLabel, danger) {
  return new Promise((resolve) => {
    const close = dialog({ onClose: () => resolve(false) }, h("h3", {}, title), h("p", {}, text),
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")),
        h("button", { type: "button", class: danger ? "danger" : "primary", onclick: () => { resolve(true); close(); } }, okLabel)));
  });
}

/** The user must type `word` to go on. Resolves the typed word, or null. */
export function typedDialog(title, text, word, okLabel) {
  return new Promise((resolve) => {
    const input = h("input", { type: "text", class: "mono", autocomplete: "off", "aria-label": t("projects.type_to_confirm", { word }) });
    const ok = h("button", { type: "button", class: "danger", disabled: true, onclick: () => { resolve(input.value); close(); } }, okLabel);
    input.addEventListener("input", () => { ok.disabled = input.value !== word; });
    const close = dialog({ onClose: () => resolve(null) }, h("h3", {}, title), h("p", {}, text),
      h("label", { class: "field" }, h("span", {}, t("projects.type_to_confirm", { word })), input),
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")), ok));
  });
}

/** A dialog with labelled text fields; resolves {name: value} or null. */
export function formDialog(title, fields, okLabel) {
  return new Promise((resolve) => {
    const inputs = fields.map((f) => h("input", { type: "text", class: f.mono ? "mono" : null, "aria-label": f.label, placeholder: f.placeholder || "" }));
    const close = dialog({ onClose: () => resolve(null) }, h("h3", {}, title),
      fields.map((f, i) => h("label", { class: "field" }, h("span", {}, f.label), inputs[i])),
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")),
        h("button", { type: "button", class: "primary", onclick: () => { resolve(Object.fromEntries(fields.map((f, i) => [f.name, inputs[i].value.trim()]))); close(); } }, okLabel)));
  });
}

const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}
export const LANE_W = 16;
export const ROW_H = 30;

/** One row of the commit graph: lines from above / through / to below, and the commit's dot. */
export function laneSvg(c, lanes, dashed) {
  const x = (i) => i * LANE_W + LANE_W / 2;
  const mid = ROW_H / 2;
  const el = svg("svg", { width: lanes * LANE_W, height: ROW_H, viewBox: `0 0 ${lanes * LANE_W} ${ROW_H}`, "aria-hidden": "true", class: "graph" });
  const line = (x1, y1, x2, y2, lane) => el.append(svg("line", { x1, y1, x2, y2, class: "lane lane-" + (lane % 6) }));
  for (const i of c.through) line(x(i), 0, x(i), ROW_H, i);
  for (const i of c.into) line(x(i), 0, x(c.col), mid, i);
  for (const j of c.out) line(x(c.col), mid, x(j), ROW_H, j);
  el.append(svg("circle", { cx: x(c.col), cy: mid, r: 4.5, class: "dot-commit lane-" + (c.col % 6) + (dashed ? " dashed" : "") }));
  return el;
}
