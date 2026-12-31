/* Results > Paper: the table of a suite or a benchmark as a paper prints it, its figure, what is still open
 * before the claim is written, and the commands that make the numbers again. The server makes all of it from
 * one selection; this page only keeps the selection and shows the answer. */
import { api } from "../api.js";
import { act, clickRow, copy, crumbs, ctaLink, empty, head, plotFigure, rowLink, table } from "../components.js";
import { S, ago, h, put, t } from "../core.js";
import { viewerCard } from "../viewer.js";

const link = (name) => "#/results/paper/" + encodeURIComponent(name);
const part = (title, ...kids) => h("section", {}, h("h2", {}, title), kids);

/* ------------------------------------------------------------------ the selection (pure) */

/** `list` with `name` in or out, in the order of `known`; the last one stays: a table shows at least one. */
export function toggle(list, name, known) {
  const next = known.filter((x) => (x === name ? !list.includes(x) : list.includes(x)));
  return next.length ? next : list;
}

/** `order` with `name` moved by `step` places; unchanged at the ends. */
export function move(order, name, step) {
  const from = order.indexOf(name);
  const to = from + step;
  if (from < 0 || to < 0 || to >= order.length) return order;
  const next = order.filter((x) => x !== name);
  next.splice(to, 0, name);
  return next;
}

/** The address of a selection: only what differs from the one the server starts with, so a plain address
 * keeps showing everything when a suite grows. */
export function query(sel, choices) {
  const q = new URLSearchParams();
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  if (!same(sel.metrics, choices.metrics.slice(0, 1))) q.set("metrics", JSON.stringify(sel.metrics));
  if (!same(sel.conditions, choices.conditions)) q.set("conditions", JSON.stringify(sel.conditions));
  if (!same(sel.methods, choices.methods)) q.set("methods", JSON.stringify(sel.methods));
  if (sel.part !== "test") q.set("part", sel.part);
  return q.toString();
}

/* ------------------------------------------------------------------ files */

/** Hands bytes to the browser as a file. */
function save(name, type, data) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  h("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
const bytesOf = (base64) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

/** Copy and download of the table as LaTeX and as CSV. */
const tableFiles = (name, latex, csv) => h("div", { class: "row paper-files" },
  latex ? [h("button", { type: "button", class: "primary", onclick: () => copy(latex) }, t("paper.copy_latex")),
    h("button", { type: "button", onclick: () => save(name + ".tex", "application/x-tex", latex) }, t("paper.save_latex"))] : null,
  h("button", { type: "button", onclick: () => copy(csv) }, t("paper.copy_csv")),
  h("button", { type: "button", onclick: () => save(name + ".csv", "text/csv", csv) }, t("paper.save_csv")));

/* ------------------------------------------------------------------ the table */

/** A score with its mark; the mark is also said in words for a screen reader. */
function scoreCell(c) {
  if (c.text === null) return h("td", {}, "–", h("span", { class: "sr-only" }, t("paper.no_score")));
  if (c.place === null) return h("td", {}, c.text);
  return h("td", {}, h(c.place === 0 ? "b" : "u", {}, c.text), h("span", { class: "sr-only" }, " " + (c.place === 0 ? t("paper.best") : t("paper.second"))));
}

/** A table that scrolls to the side and keeps its first column; it never turns into cards. */
const wide = (label, ...kids) => h("div", { class: "scroll paper-scroll", tabindex: "0", role: "region", "aria-label": label }, h("table", { class: "paper-table" }, kids));

function paperTable(data) {
  const { heads, blocks } = data.table;
  const columns = blocks[0].rows[0].cells.length;
  return wide(t("paper.table"),
    h("thead", {}, heads.map((line, i) => h("tr", {}, h("th", { scope: "col" }, i === heads.length - 1 ? t("bench.method") : ""),
      line.map(([text, span]) => h("th", { scope: span > 1 ? "colgroup" : "col", colspan: span > 1 ? span : null }, text))))),
    blocks.map((b) => h("tbody", {},
      b.title ? h("tr", { class: "block" }, h("th", { scope: "rowgroup" }, b.title), h("td", { colspan: columns })) : null,
      b.rows.map((r) => h("tr", {}, h("th", { scope: "row" }, r.name), r.cells.map(scoreCell))))));
}

/* ------------------------------------------------------------------ the list of findings */

const STATE_GLYPH = { against: "✕", open: "!", ok: "✓" };
/** `name` in a sentence of the server is code. */
const words = (text) => text.split("`").map((x, i) => (i % 2 ? h("code", {}, x) : x));
const finding = (r) => h("li", { class: "claim c-" + r.state },
  h("span", { class: "claim-state" }, h("span", { "aria-hidden": "true" }, STATE_GLYPH[r.state] + " "), t("paper.state." + r.state)),
  h("div", {}, words(r.text), r.next ? h("p", { class: "hint" }, words(r.next)) : null));

function claimsPart(rows) {
  const of = (state) => rows.filter((r) => r.state === state);
  const ok = of("ok");
  const rest = [...of("against"), ...of("open")];
  return part(t("paper.claims"),
    h("p", { class: "hint" }, t("paper.claims_lead", { against: of("against").length, open: of("open").length, ok: ok.length })),
    h("ul", { class: "claims" }, rest.map(finding)),
    ok.length ? h("details", { class: "more flush" }, h("summary", {}, t("paper.claims_ok", { n: ok.length })), h("ul", { class: "claims" }, ok.map(finding))) : null);
}

/* ------------------------------------------------------------------ the commands */

/** Commands, one per line, and one button that copies them all. */
function commandLines(list) {
  const commands = list.join("\n");
  return h("div", { class: "row top" }, h("pre", { class: "code grow-1" }, commands), h("button", { type: "button", onclick: () => copy(commands) }, t("common.copy")));
}

function repeatPart(r) {
  return part(t("paper.repeat"),
    h("p", { class: "hint paper-gap" }, r.file ? t("paper.repeat_suite", { file: r.name }) : t("paper.repeat_one")),
    commandLines(r.commands),
    r.file ? h("details", { class: "more flush" }, h("summary", {}, r.name),
      h("div", { class: "row top" }, h("pre", { class: "code grow-1" }, r.file), h("button", { type: "button", onclick: () => copy(r.file) }, t("common.copy")))) : null,
    r.made.length ? h("details", { class: "more flush" }, h("summary", {}, t("paper.made_with")),
      wide(t("paper.made_with"), h("thead", {}, h("tr", {}, [t("paper.cell"), t("paper.device"), t("paper.versions"), t("paper.data")].map((x) => h("th", { scope: "col", class: "left" }, x)))),
        h("tbody", {}, r.made.map((m) => h("tr", {}, h("th", { scope: "row" }, m.cell), [m.device || "—", m.versions, m.data].map((x) => h("td", { class: "left mono" }, x))))))) : null);
}

/** What the networks made of the test region, of one benchmark or of the cell of a suite that is chosen here. */
function picturesPart(data) {
  const { cells } = data;
  if (!cells.length) return null;
  if (!data.suite) return viewerCard("benchmark/" + cells[0].benchmark);
  const card = h("div", {});
  const show = (name) => put(card, viewerCard("benchmark/" + name, false));
  show(cells[0].benchmark);
  return part(t("view.title"), h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, t("paper.which")),
    h("select", { onchange: (e) => show(e.target.value) }, cells.map((c) => h("option", { value: c.benchmark }, c.cell))))), card);
}

/* ------------------------------------------------------------------ the pages */

const START = ["dlnet benchmark suite --template hsi-sr > my-suite.yaml", "dlnet benchmark suite check my-suite.yaml", "dlnet benchmark suite run my-suite.yaml"];

async function viewList(main) {
  const { suites, benchmarks, projects } = await api("GET", "/api/paper");
  const rows = (list, cells) => h("tbody", {}, list.map((b) => clickRow(link(b.id), h("td", {}, rowLink(link(b.id), h("span", { class: "mono" }, b.id))), cells(b), h("td", {}, ago(b.created)))));
  const count = [{ label: t("bench.name") }, { label: t("paper.finished") }, { label: t("bench.created") }];
  const project = (p) => "#/results/paper?project=" + encodeURIComponent(p.path);
  put(main, head(t("paper.title"), t("paper.lead")),
    suites.length ? part(t("bench.suites"), table(count, rows(suites, (s) => h("td", {}, t("bench.cells_done", { n: s.done, m: s.total }))))) : null,
    benchmarks.length ? part(t("bench.single"), table(count, rows(benchmarks, (b) => h("td", {}, t("status." + b.status))))) : null,
    projects.length ? part(t("paper.projects"), h("p", { class: "hint paper-gap" }, t("paper.projects_hint")), table([{ label: t("bench.name") }, { label: t("paper.folder") }],
      h("tbody", {}, projects.map((p) => clickRow(project(p), h("td", {}, rowLink(project(p), p.name)), h("td", { class: "mono" }, p.path)))))) : null,
    suites.length || benchmarks.length || projects.length ? null : empty(t("paper.empty"), ctaLink("#/toolbox/commands/benchmark", t("bench.new"), true)),
    suites.length ? null : part(t("paper.start"), h("p", {}, t("paper.start_hint")), commandLines(START)));
}

async function viewProject(main, path) {
  const p = await api("GET", "/api/paper/project?path=" + encodeURIComponent(path));
  put(main, crumbs({ label: t("paper.title"), href: "#/results/paper" }, { label: p.name }), head(p.name, t("paper.project_lead")),
    p.rows.length ? wide(t("paper.table"), h("thead", {}, h("tr", {}, p.columns.map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, p.rows.map((r) => h("tr", {}, r.map((x, i) => (i ? h("td", {}, x || "–") : h("th", { scope: "row" }, x))))))) : empty(t("paper.project_empty")),
    p.protocol.map((x) => h("p", { class: "hint" }, x)),
    tableFiles("results", p.latex, p.csv),
    p.latex ? null : h("p", { class: "hint" }, t("paper.project_no_tex")));
}

/** The controls of a table. `change(sel)` is called with the new selection. */
function controls(data, state, change) {
  const { choices, names } = data;
  const box = (label, on, onchange, attrs) => h("label", { class: "check" }, h("input", { type: "checkbox", checked: on, onchange, ...attrs }), label);
  const several = (key, title, name) => (choices[key].length < 2 ? null : h("fieldset", { class: "field" }, h("legend", {}, title),
    h("div", { class: "row" }, choices[key].map((x) => box(name(x), state.sel[key].includes(x), (e) => {
      const next = toggle(state.sel[key], x, choices[key]);
      if (next === state.sel[key]) e.target.checked = true;
      else change({ ...state.sel, [key]: next });
    })))));
  const parts = h("fieldset", { class: "field" }, h("legend", {}, t("paper.scores")), h("div", { class: "row" }, choices.parts.toReversed().map((p) =>
    h("label", { class: "check" }, h("input", { type: "radio", name: "paper-part", checked: state.sel.part === p, onchange: () => change({ ...state.sel, part: p }) }), p === "test" ? t("paper.test") : t("paper.val")))));
  const list = h("ol", { class: "methods" });
  const drawList = (focus) => {
    put(list, state.order.map((m, i) => {
      const arrow = (step, glyph, label) => h("button", { type: "button", class: "small", "aria-label": label, "aria-disabled": i + step < 0 || i + step >= state.order.length ? "true" : null, "data-move": m + step,
        onclick: () => {
          const next = move(state.order, m, step);
          if (next === state.order) return;
          state.order = next;
          drawList(m + step);
          change({ ...state.sel, methods: next.filter((x) => state.sel.methods.includes(x)) });
        } }, glyph);
      return h("li", {}, box(m, state.sel.methods.includes(m), (e) => {
        const next = toggle(state.sel.methods, m, state.order);
        if (next === state.sel.methods) e.target.checked = true;
        else change({ ...state.sel, methods: next });
      }), h("span", { class: "row" }, arrow(-1, "↑", t("paper.up", { name: m })), arrow(1, "↓", t("paper.down", { name: m }))));
    }));
    if (focus) [...list.querySelectorAll("[data-move]")].find((b) => b.dataset.move === focus).focus();
  };
  drawList();
  return h("div", { class: "card paper-controls" }, several("metrics", t("paper.metric"), (k) => names[k]), several("conditions", t("bench.condition"), (c) => c), parts,
    h("details", { class: "more flush" }, h("summary", {}, t("paper.methods")), h("p", { class: "hint" }, t("paper.methods_hint")), list));
}

/** Table, caption, files and figure of one answer of the server. */
function results(data, address) {
  const download = (kind) => act(async () => {
    const f = await api("GET", "/api/paper/figure?" + address() + "&format=" + kind);
    save(f.file, f.type, bytesOf(f.data));
  });
  return [
    part(t("paper.table"),
      paperTable(data),
      h("p", { class: "hint" }, data.caption),
      data.selected.part === "test" ? h("p", { class: "hint" }, t("paper.test_hint")) : null,
      data.table.hidden.length ? h("p", { class: "hint warn" }, t("paper.hidden", { names: data.table.hidden.join(", ") })) : null,
      tableFiles(data.id, data.latex, data.csv),
      h("p", { class: "hint" }, t("paper.booktabs"))),
    data.figure ? part(t("paper.figure"), h("div", { class: "paper-figure" }, plotFigure(data.figure.svg, data.figure.caption)),
      h("div", { class: "row paper-files" }, h("button", { type: "button", onclick: download("pdf") }, t("paper.save_pdf")), h("button", { type: "button", onclick: download("svg") }, t("paper.save_svg")))) : null,
  ];
}

export async function viewPaper(main, name, params) {
  if (!name) return params.project ? viewProject(main, params.project) : viewList(main);
  const start = new URLSearchParams(params).toString();
  const load = (q) => api("GET", "/api/paper/show?name=" + encodeURIComponent(name) + (q ? "&" + q : ""));
  const data = await load(start);
  const top = [crumbs({ label: t("paper.title"), href: "#/results/paper" }, { label: name }),
    head(name, t("paper.show_lead"), ctaLink("#/results/benchmark/" + encodeURIComponent(name), t("paper.details")))];
  const rest = [picturesPart(data), claimsPart(data.claims), repeatPart(data.repeat)];
  if (!data.table) { put(main, top, empty(t("paper.unfinished", { n: data.done, m: data.total })), rest); return; }
  const { choices } = data;
  const state = { sel: data.selected, order: [...data.selected.methods, ...choices.methods.filter((m) => !data.selected.methods.includes(m))] };
  const address = () => "name=" + encodeURIComponent(name) + "&" + query(state.sel, choices);
  const shown = h("div", {}, results(data, address));
  let turn = 0;
  const change = async (sel) => {
    state.sel = sel;
    const mine = ++turn;
    const q = query(sel, choices);
    const answer = await load(q).catch((e) => ({ error: e }));
    if (mine !== turn || S.view !== "results/paper" || !shown.isConnected) return;  // a later choice, or another page
    if (answer.error) { put(shown, h("p", { class: "bad", role: "alert" }, answer.error.message)); return; }
    history.replaceState(null, "", link(name) + (q ? "?" + q : ""));  // the address can be kept or sent
    put(shown, results(answer, address));
  };
  put(main, top, controls(data, state, change), shown, rest);
}
