/* Toolbox > Functions: a browser of the domain functions (dlnet.toolbox) and the plot functions
 * (dlnet.toolbox.plot). A tree by domain, a search box, and a detail pane with the summary, the signature,
 * the citation, the docstring, the example ("copy as code") and, for a plot, a live preview drawn from
 * sample data by the real plot function. Everything is read from /api/toolbox/*; nothing here runs a function. */

import { api } from "../api.js";
import { copy, empty, head, plotFigure } from "../components.js";
import { S, h, put, t } from "../core.js";

const domainLabel = (d) => S.dict["toolbox.domain." + d] || d;

/** The tree: one expandable item per domain, its functions below. Roving tabindex, arrow keys move,
 * Right/Left open and close a domain, Enter or Space picks. */
function tree(cat, current, open, pick, searching) {
  const root = h("ul", { class: "tree", role: "tree", "aria-label": t("toolbox.tree") });
  for (const dom of cat.domains) {
    const funcs = cat.functions.filter((f) => f.domain === dom.name);
    if (!funcs.length) continue;
    const isOpen = searching || open.has(dom.name);  // a search shows every domain that has a match
    const group = h("ul", { role: "group", hidden: isOpen ? null : true });
    for (const f of funcs) {
      group.append(h("li", { role: "none" }, h("button", {
        type: "button", role: "treeitem", class: "item" + (f.name === current ? " on" : ""), "data-fn": f.name,
        "aria-selected": f.name === current ? "true" : "false", tabindex: "-1", onclick: () => pick(f.name),
      }, h("span", { class: "two" }, h("span", { class: "mono" }, f.name.replace(/^[a-z0-9]+\./, "")), h("span", { class: "meta" }, f.summary)))));
    }
    root.append(h("li", { role: "none" }, h("button", {
      type: "button", role: "treeitem", class: "item dom", "aria-expanded": isOpen ? "true" : "false", "data-dom": dom.name, tabindex: "-1",
      onclick: () => { if (open.has(dom.name)) open.delete(dom.name); else open.add(dom.name); pick(null, dom.name); },
    }, h("span", { class: "mono" }, domainLabel(dom.name)), h("span", { class: "meta" }, String(dom.count))), group));
  }
  const items = () => [...root.querySelectorAll('[role="treeitem"]')].filter((b) => !b.closest("[hidden]"));
  const first = root.querySelector(".on") || root.querySelector('[role="treeitem"]');
  if (first) first.tabIndex = 0;
  root.addEventListener("keydown", (e) => {
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (i < 0) return;
    const cur = list[i];
    let to = null;
    if (e.key === "ArrowDown") to = list[Math.min(i + 1, list.length - 1)];
    else if (e.key === "ArrowUp") to = list[Math.max(i - 1, 0)];
    else if (e.key === "Home") to = list[0];
    else if (e.key === "End") to = list[list.length - 1];
    else if (e.key === "ArrowRight" && cur.dataset.dom && cur.getAttribute("aria-expanded") === "false") { e.preventDefault(); cur.click(); return; }
    else if (e.key === "ArrowLeft" && cur.dataset.dom && cur.getAttribute("aria-expanded") === "true") { e.preventDefault(); cur.click(); return; }
    if (!to) return;
    e.preventDefault();
    for (const b of root.querySelectorAll('[role="treeitem"]')) b.tabIndex = -1;
    to.tabIndex = 0;
    to.focus();
  });
  return root;
}

/** What the nn domain adds: kinds, parameters, source with licence, cross-check, size and the vendor command. */
function nnFacts(f) {
  const cc = f.crosscheck || {};
  const inst = f.instance || {};
  const rows = [
    [t("toolbox.nn.kinds"), f.kinds_in.join(", ") + " \u2192 " + f.kind_out],
    [t("toolbox.nn.licence"), String(f.licence)],
    [t("toolbox.nn.crosscheck"), cc.status + (cc.evidence ? " (" + cc.evidence + ")" : "")],
    [t("toolbox.nn.instance"), (inst.kind || "") + " " + JSON.stringify(inst.dims) + " \u2192 " + JSON.stringify(inst.out_dims)
      + "; " + f.n_params.toLocaleString("en-US") + " " + t("toolbox.nn.params") + "; "
      + (f.flops === null ? t("toolbox.nn.flops_none") : f.flops.toLocaleString("en-US") + " FLOPs")],
  ];
  const params = f.parameters.length
    ? f.parameters.map((p) => p.name + " = " + JSON.stringify(p.default) + "   " + JSON.stringify(p.choices)).join("\n")
    : t("toolbox.nn.no_params");
  const out = [h("h3", {}, t("toolbox.nn.facts")), h("dl", { class: "facts" }, ...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    h("h3", {}, t("toolbox.nn.parameters")), h("pre", { class: "code" }, params)];
  out.push(f.vendorable
    ? h("div", { class: "row" }, h("code", {}, "dlnet vendor add " + f.name),
      h("button", { type: "button", onclick: () => copy("dlnet vendor add " + f.name) }, t("toolbox.nn.copy_vendor")),
      h("button", { type: "button", onclick: () => copy(f.vendor_example) }, t("toolbox.nn.copy_vendored")))
    : h("p", { class: "hint" }, t("toolbox.nn.not_vendorable", { why: f.vendor_error })));
  return out;
}

async function detailPane(name) {
  const f = (await api("GET", "/api/toolbox/fn?name=" + encodeURIComponent(name))).function;
  const kids = [h("h2", { class: "mono" }, f.name), h("p", {}, f.summary),
    h("h3", {}, t("toolbox.signature")), h("pre", { class: "code" }, f.signature)];
  if (f.citation) kids.push(h("h3", {}, t("toolbox.citation")), h("p", { class: "hint" }, f.citation));
  if (f.doc) kids.push(h("h3", {}, t("toolbox.description")), h("pre", { class: "code" }, f.doc));
  if (f.domain === "nn") kids.push(...nnFacts(f));
  kids.push(h("h3", {}, t("toolbox.example")),
    f.example ? h("pre", { class: "code" }, f.example) : h("p", { class: "hint" }, t("toolbox.no_example")),
    h("div", { class: "row" }, h("button", { type: "button", class: "primary", disabled: f.example ? null : true, onclick: () => copy(f.example) }, t("toolbox.copy_code")),
      h("button", { type: "button", onclick: () => copy(f.signature) }, t("toolbox.copy_signature"))));
  if (f.preview) {
    const box = h("div", {}, h("p", { class: "hint" }, t("common.loading")));
    kids.push(h("h3", {}, t("toolbox.preview")), box);
    api("GET", "/api/toolbox/preview?name=" + encodeURIComponent(f.name)).then(
      (p) => put(box, plotFigure(p.svg, p.caption), h("p", { class: "hint" }, t("toolbox.preview_hint"))),
      (e) => put(box, h("p", { class: "bad", role: "alert" }, e.message)));
  }
  return kids;
}

export async function viewToolbox(main, rest, params) {
  const open = new Set(["hsi", "plot"]);
  let current = params.fn || "";
  let query = "";
  let seq = 0;
  const side = h("div", { class: "list card u-padding-6px" });
  const pane = h("div", { class: "grow card", "aria-live": "polite" });
  const count = h("p", { class: "hint", role: "status" });
  const showDetail = async (name) => {
    put(pane, h("p", { class: "hint" }, t("common.loading")));
    try { put(pane, await detailPane(name)); } catch (e) { put(pane, h("p", { class: "bad", role: "alert" }, e.message)); }
  };
  /* `focus`: the function that was picked ({fn}) or the domain that was opened or closed ({dom}) */
  const load = async (focus) => {
    const mine = ++seq;
    const cat = await api("GET", "/api/toolbox" + (query ? "?q=" + encodeURIComponent(query) : ""));
    if (mine !== seq) return;  // a newer keystroke is already on its way
    put(count, cat.total === 1 ? t("toolbox.count_one") : t("toolbox.count", { n: cat.total }));
    if (!cat.functions.length) put(side, h("p", { class: "hint tree-none" }, t("toolbox.none")));
    else put(side, tree(cat, current, open, (name, dom) => {
      if (name) { current = name; history.replaceState(null, "", "#/toolbox?fn=" + encodeURIComponent(name)); showDetail(name); }
      load(name ? { fn: name } : { dom });
    }, !!query));
    if (focus) {
      const items = [...side.querySelectorAll('[role="treeitem"]')];
      const el = items.find((b) => (focus.fn ? b.dataset.fn === focus.fn : b.dataset.dom === focus.dom));
      if (el) {
        for (const b of items) b.tabIndex = b === el ? 0 : -1;
        el.focus();
      }
    }
  };
  const search = h("input", { type: "search", id: "toolbox-q", "aria-label": t("toolbox.search"), placeholder: t("toolbox.search"), autocomplete: "off",
    oninput: (e) => { query = e.target.value.trim(); load(null); } });
  put(main, head(t("toolbox.title"), t("toolbox.lead")),
    h("div", { class: "split" }, h("nav", { class: "side", "aria-label": t("toolbox.title") }, search, count, side), pane));
  await load(null);
  if (current) await showDetail(current);
  else put(pane, empty(t("toolbox.pick")));
}
