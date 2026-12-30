/* Reusable pieces: toast, buttons that run async actions, tables, empty states, breadcrumbs, the
 * accessible modal dialog, the folder picker and the sub-navigation of a section. */

import { api, fileUrl, tool } from "./api.js";
import { TOKEN, ago, bytes, fmt, h, oneLine, put, statusEl, store, t } from "./core.js";

export function kv(k, v) { return h("div", { class: "kv" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v)); }

export function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 3200);
}

export async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast(t("common.copied")); }
  catch (e) { toast(t("common.copy_failed")); }
}

/** Runs an async action from a button: disables it meanwhile and reports an error as a toast. */
export function act(fn) {
  return async (e) => {
    const btn = e && e.currentTarget;
    if (btn) btn.disabled = true;
    try { await fn(e); } catch (err) { toast(err.message); } finally { if (btn) btn.disabled = false; }
  };
}

export function head(title, lead, ...actions) {
  return h("div", { class: "head" }, h("div", {}, h("h1", {}, title), lead ? h("p", { class: "lead" }, lead) : null),
    actions.length ? h("div", { class: "row" }, actions) : null);
}

/** A table that collapses to stacked cards on a narrow screen (CSS reads each cell's data-label). */
export function table(cols, rows, minWidth) {
  const body = rows instanceof HTMLTableSectionElement ? rows : h("tbody", {}, rows);
  const labelCells = () => {
    for (const tr of body.rows) {
      if (tr.cells.length === 1 && tr.cells[0].colSpan > 1) { tr.classList.add("whole"); continue; }
      [...tr.cells].forEach((td, i) => {
        if (cols[i] && cols[i].label && !td.dataset.label) td.dataset.label = cols[i].label;
        // a cell with several parts (value + noise + note) stays one block when the row is stacked on a phone
        if (td.childNodes.length > 1 && !td.querySelector(":scope > .cv") && !td.classList.contains("pick")) put(td, h("span", { class: "cv" }, ...td.childNodes));
      });
    }
  };
  new MutationObserver(labelCells).observe(body, { childList: true });
  labelCells();
  return h("div", { class: "scroll" }, h("table", { style: minWidth ? "--min:" + minWidth + "px" : null },
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.r ? "r" : null, scope: "col" }, c.tip ? h("span", { class: "term", title: c.tip, tabindex: "0", "aria-label": c.label + ": " + c.tip }, c.label) : c.label)))), body));
}

/** The first cell of a row is a real link (keyboard, middle click, screen readers); a click anywhere
 * else on the row follows it too. */
export function rowLink(href, ...kids) {
  return h("a", { class: "rowlink", href }, ...kids);
}
export function clickRow(href, ...cells) {
  return h("tr", { class: "click", onclick: (e) => { if (!e.target.closest("a,button,input,label,select")) location.hash = href; } }, ...cells);
}

/** Tables show at most ROW_CAP rows; the last row offers the rest ("Show more"). */
export const ROW_CAP = 200;
export function moreRow(cols, hidden, onMore) {
  return h("tr", {}, h("td", { colspan: cols }, h("div", { class: "more-rows" },
    h("button", { type: "button", onclick: onMore }, t("common.show_more", { n: Math.min(hidden, ROW_CAP) })), " ",
    h("span", { class: "hint" }, t("common.rows_hidden", { n: hidden })))));
}

/** An empty list always says what to do next. `actions` are links or buttons. */
export function empty(message, ...actions) {
  return h("div", { class: "empty" }, h("p", { class: "u-margin-0-0-12px" }, message),
    actions.length ? h("div", { class: "row u-justify-content-center" }, actions) : null);
}
export const ctaLink = (href, label, primary) => h("a", { class: "btn" + (primary ? " primary" : ""), href }, label);

export function crumbs(...items) {
  return h("nav", { class: "crumbs", "aria-label": t("chrome.breadcrumb") },
    h("ol", {}, items.map((it, i) => h("li", i === items.length - 1 ? { "aria-current": "page" } : {},
      it.href && i < items.length - 1 ? h("a", { href: it.href }, it.label) : it.label))));
}

/** The second level of the navigation: the pages of one section as tabs. */
export function subnav(current, items) {
  return h("nav", { class: "subnav", "aria-label": t("chrome.section") },
    items.map((it) => h("a", { href: it.href, "aria-current": it.key === current ? "page" : null, class: it.key === current ? "on" : null }, it.label)));
}

/* ------------------------------------------------------------------ modal */

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/* The open dialogs, the visible one last. A dialog may open another (a form its folder picker): the lower one
 * leaves the page as it is, with everything typed in it, and comes back when the upper one closes. */
const OPEN = [];
function showTop() {
  const m = document.getElementById("modal");
  const top = OPEN[OPEN.length - 1];
  m.replaceChildren(...(top ? [top.box] : []));
  m.hidden = !top;
}

/** A real dialog: role=dialog + aria-modal, labelled by its first heading, Tab stays inside, Esc closes,
 * and focus goes back to the control that opened it. */
export const modal = (...kids) => dialog({}, ...kids);

export function dialog(opts, ...kids) {
  const m = document.getElementById("modal");
  const opener = document.activeElement;
  const box = h("div", { class: "box", role: "dialog", "aria-modal": "true", tabindex: "-1" }, ...kids);
  const title = box.querySelector("h3");
  if (title) { title.id = "modal-title"; box.setAttribute("aria-labelledby", "modal-title"); }
  const close = () => {
    const at = OPEN.indexOf(me);
    if (at < 0) return;
    const onTop = at === OPEN.length - 1;
    OPEN.splice(at, 1);
    document.removeEventListener("keydown", keys, true);
    showTop();
    if (opts.onClose) opts.onClose();
    if (onTop && opener && opener.isConnected && opener.focus) opener.focus();
  };
  const keys = (e) => {
    if (OPEN[OPEN.length - 1] !== me) return;  // another dialog is on top of this one
    if (e.key === "Escape") { e.stopPropagation(); close(); return; }
    if (e.key !== "Tab") return;
    const f = [...box.querySelectorAll(FOCUSABLE)].filter((x) => !x.hidden && x.offsetParent !== null);
    if (!f.length) { e.preventDefault(); box.focus(); return; }
    const first = f[0], last = f[f.length - 1];
    if (!box.contains(document.activeElement)) { e.preventDefault(); first.focus(); }
    else if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  };
  const me = { box, close };
  OPEN.push(me);
  m.onclick = (e) => { if (e.target === m) OPEN[OPEN.length - 1].close(); };
  document.addEventListener("keydown", keys, true);
  showTop();
  const first = box.querySelector(FOCUSABLE);
  (first || box).focus();
  return close;
}

/** Closes every open dialog, the upper one first (the page below it is gone). */
export function closeDialogs() {
  for (const d of [...OPEN].reverse()) d.close();
}

/** Runs a tool that may train on Google Colab. Such a call uploads data and spends compute units, so the
 * server first answers what it would do and starts nothing: that is shown here, and only a yes sends the
 * call again with `confirm_upload`. Returns the started job, or null when the person said no. */
export async function startWithConsent(name, args) {
  let r = await tool(name, args);
  if (r.status === "confirmation_required") {
    if (!(await uploadDialog(args, r))) return null;
    r = await tool(name, { ...args, confirm_upload: true });
  }
  if (r.started === false) throw new Error(r.message || t("colab.not_started"));
  return r;
}

function uploadDialog(args, r) {
  const e = r.estimate || {};
  const known = (v) => (v === null || v === undefined ? "?" : v);
  return new Promise((resolve) => {
    const answer = (yes) => { resolve(yes); close(); };
    const close = dialog({ onClose: () => resolve(false) }, h("h3", {}, t("colab.confirm_title")), h("p", {}, t("colab.privacy")),
      h("p", {}, t("colab.confirm_uploads")),
      h("ul", { class: "plain" }, [r.uploads, ...(args.packages || [args.package || args.trial])].map((p) => h("li", { class: "mono" }, p))),
      h("p", { class: "hint" }, t("colab.confirm_cost", { n: known(e.trials), hours: known(e.hours_each), units: known(e.units), balance: known(e.balance) })),
      h("div", { class: "row u-margin-top-14px-justify-content-flex-end" },
        h("button", { type: "button", onclick: () => answer(false) }, t("common.cancel")),
        h("button", { type: "button", class: "primary", onclick: () => answer(true) }, t("colab.confirm_go"))));
  });
}

/** Folder browser of this computer. mode "folder": returns a folder; "file": returns a file path. */
export function pickPath(mode, start) {
  return new Promise((resolve) => {
    let cur = start || "";
    const list = h("div", { class: "list u-max-height-46vh-overflow-auto" });
    const input = h("input", { type: "text", class: "mono u-flex-1", "aria-label": t("ws.folder") });
    const pick = h("button", { type: "button", class: "primary", onclick: () => { resolve(cur); close(); } }, t("pick.this_folder"));
    async function go(p) {
      try {
        const r = await api("GET", "/api/browse?files=" + (mode === "file" ? "1" : "") + "&path=" + encodeURIComponent(p || ""));
        cur = r.path;
        input.value = r.path;
        const sep = r.path.includes("\\") && !r.path.includes("/") ? "\\" : "/";
        const join = (n) => r.path.replace(/[\\/]$/, "") + sep + n;
        put(list, 
          r.parent ? h("button", { class: "item", type: "button", onclick: () => go(r.parent) }, h("span", { class: "mono" }, "../"), h("span", { class: "meta" }, t("ws.up"))) : null,
          r.dirs.map((d) => h("button", { class: "item", type: "button", onclick: () => go(join(d.name)) },
            h("span", { class: "mono" }, d.name + "/"), d.workspace ? h("span", { class: "meta" }, t("ws.badge")) : null)),
          mode === "file" ? r.files.map((f) => h("button", { class: "item", type: "button", onclick: () => { resolve(join(f.name)); close(); } },
            h("span", { class: "mono" }, f.name), h("span", { class: "meta" }, bytes(f.bytes)))) : null,
          !r.dirs.length && !(r.files || []).length ? h("p", { class: "hint" }, t("ws.no_subfolders")) : null);
      } catch (e) { toast(e.message); }
    }
    const close = dialog({ onClose: () => resolve(null) }, h("h3", {}, mode === "file" ? t("pick.file_title") : t("pick.folder_title")),
      h("p", { class: "hint u-margin-bottom-12px" }, mode === "file" ? t("pick.file_hint") : t("pick.folder_hint")),
      h("div", { class: "row u-margin-bottom-10px" }, input, h("button", { type: "button", onclick: () => go(input.value) }, t("ws.go"))),
      list,
      h("div", { class: "row u-margin-top-14px-justify-content-flex-end" },
        h("button", { type: "button", onclick: () => { resolve(null); close(); } }, t("common.cancel")), mode === "folder" ? pick : null));
    go(cur);
  });
}

export async function importFromComputer(after) {
  const src = await pickPath("file", store("import_dir") || "");
  if (!src) return;
  store("import_dir", src.replace(/[\\/][^\\/]*$/, ""));
  toast(t("files.importing"));
  try {
    const r = await api("POST", "/api/import", { src });
    toast(t("files.imported", { path: r.path }));
    if (after) after(r.path);
  } catch (e) {
    if (/exists/.test(e.message) && confirm(t("files.overwrite", { msg: e.message }))) {
      const r = await api("POST", "/api/import", { src, overwrite: true });
      toast(t("files.imported", { path: r.path }));
      if (after) after(r.path);
    } else toast(e.message);
  }
}

/** Uploads browser files into the workspace (data/ for data, papers/ for paper cards). Returns the workspace paths
 * stored, or null when one failed (the reason is already a toast). Shared by Files and Home. */
export async function uploadFiles(files) {
  const done = [];
  for (const f of files) {
    const dest = (/\.ya?ml$/i.test(f.name) ? "papers/" : "data/") + f.name.replace(/[^\w.-]/g, "_");
    toast(t("files.uploading", { name: f.name }));
    let r;
    try { r = await fetch(fileUrl(dest).split("?")[0], { method: "PUT", body: f, headers: { "X-DLNet-Token": TOKEN } }); }
    catch (e) { toast(t("error.offline")); return null; }
    if (r.status === 401) { toast(t("error.expired")); return null; }
    if (!r.ok) { toast(((await r.json().catch(() => ({}))).error) || r.statusText); return null; }
    done.push(dest);
  }
  toast(t("files.uploaded", { n: files.length }));
  return done;
}

export function jobItem(j) {
  return h("a", { class: "item", href: "#/toolbox/jobs?id=" + encodeURIComponent(j.job_id) },
    h("span", { class: "two" }, h("span", { class: "mono", title: j.title }, j.title), h("span", { class: "meta" }, t("origin." + j.origin) + " · " + ago(j.created))),
    statusEl(j.status));
}
/* the checks of `dlnet doctor` for programs DLNet works without (check_colab, check_agents in dlnet/doctor.py) */
const OPTIONAL = /^(colab|agent_\w+)$/;
/** How a health check is shown: an optional program that is not there is no warning, and a size reads as one. */
export function checkView(c) {
  const missing = c.status === "warn" && OPTIONAL.test(c.id);
  const detail = c.id === "disk" ? c.detail.replace(/^([\d,]+) MB/, (_, mb) => bytes(Number(mb.replaceAll(",", "")) * 1048576)) : c.detail;
  return missing ? { missing, detail: t("doctor.optional") } : { missing, detail };
}

/** A command to copy: one line in a box and its button. */
export const commandBox = (command) => h("div", { class: "row top" }, h("pre", { class: "code grow-1" }, oneLine(command)),
  h("button", { type: "button", onclick: () => copy(oneLine(command)) }, t("common.copy")));

export const clientState = (s) => statusEl(s, t("client.state." + s));
export function callsTable(calls) {
  return table([{ label: t("ai.col.time") }, { label: t("ai.col.client") }, { label: t("ai.col.tool") }, { label: t("ai.col.seconds"), r: 1 }, { label: t("ai.col.result") }],
    calls.map((c) => h("tr", {}, h("td", { class: "muted" }, ago(c.time)), h("td", { class: "mono u-font-size-12px" }, c.client),
      h("td", { class: "mono u-font-size-12px" }, c.tool), h("td", { class: "r num" }, fmt(c.seconds, 2)),
      h("td", { class: c.ok ? "good" : "bad" }, c.ok ? "✓ " + t("ai.ok") : "✕ " + t("ai.error")))), 560);
}

/** A figure the server drew and sanitised (/api/toolbox/*): parsed as XML and imported, never assigned
 * as HTML, so nothing in it can run. The colours come from the --dlnet-* variables of `.plot-preview`. */
export function plotFigure(svg, caption) {
  const doc = new DOMParser().parseFromString(svg, "image/svg+xml");
  const root = doc.documentElement;
  const ok = root && root.localName === "svg" && !doc.querySelector("parsererror");
  return h("figure", { class: "plot-figure" },
    h("div", { class: "plot-preview" }, ok ? document.importNode(root, true) : h("p", { class: "hint" }, t("toolbox.preview_failed"))),
    caption ? h("figcaption", { class: "hint" }, caption) : null);
}
