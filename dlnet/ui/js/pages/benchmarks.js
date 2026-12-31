/* Benchmarks: your own network against the baselines. A suite (many scenes and conditions) shows its
 * tables and links to its cells; a cell is an ordinary benchmark. The numbers and words are the server's. */
import { tool } from "../api.js";
import { clickRow, crumbs, ctaLink, empty, head, rowLink, table } from "../components.js";
import { S, ago, fmt, h, poll, put, statusEl, t } from "../core.js";
import { viewerBox } from "../viewer.js";

/** A table under its heading. */
const part = (title, ...kids) => h("section", {}, h("h2", {}, title), kids);
const link = (name) => "#/results/benchmark/" + encodeURIComponent(name);
const newLink = () => ctaLink("#/toolbox/commands/benchmark", t("bench.new"), true);

export async function viewBenchmarks(main) {
  const { benchmarks, suites } = await tool("dlnet_benchmark", { action: "list" });
  const rows = (list, cells) => h("tbody", {}, list.map((b) => clickRow(link(b.id),
    h("td", {}, rowLink(link(b.id), h("span", { class: "mono" }, b.id))), cells(b), h("td", {}, ago(b.created)))));
  put(main,
    head(t("bench.title"), t("bench.lead"), newLink()),
    suites.length ? part(t("bench.suites"), table([{ label: t("bench.name") }, { label: t("bench.cells") }, { label: t("bench.created") }],
      rows(suites, (s) => h("td", {}, t("bench.cells_done", { n: s.done, m: s.total }))))) : null,
    benchmarks.length ? part(t("bench.single"), table([{ label: t("bench.name") }, { label: t("runs.col.status") }, { label: t("bench.created") }],
      rows(benchmarks, (b) => h("td", {}, statusEl(b.status))))) : null,
    suites.length || benchmarks.length ? null : empty(t("bench.empty"), newLink()));
}

/** A cell of a suite table: "**x**" is the best of the column, "<u>x</u>" the second best. */
export function marked(text) {
  const best = /^\*\*(.*)\*\*$/.exec(text);
  const second = /^<u>(.*)<\/u>$/.exec(text);
  return best ? h("b", {}, best[1]) : second ? h("u", {}, second[1]) : text;
}

const grid = (columns, rows) => table(columns.map((c, i) => ({ label: c, r: i ? 1 : 0 })),
  h("tbody", {}, rows.map((r) => h("tr", {}, r.map((x, i) => h("td", { class: i ? "r num" : "mono" }, marked(x)))))), 60 + 130 * columns.length);

function suiteParts(s) {
  return [
    h("ul", {}, s.headline.map((x) => h("li", {}, x))),
    part(t("bench.cells"), table([{ label: t("bench.scene") }, { label: t("bench.condition") }, { label: t("runs.col.status") }, { label: t("nav.benchmark") }],
      h("tbody", {}, s.cells.map((c) => h("tr", {}, h("td", {}, c.scene), h("td", {}, c.condition),
        h("td", {}, statusEl(c.status), c.error ? h("span", { class: "sub" }, c.error) : null),
        h("td", {}, c.benchmark ? h("a", { href: link(c.benchmark) }, c.benchmark) : "—")))))),
    ...s.tables.map((x) => part(x.title, grid([t("bench.method"), ...x.columns], x.rows))),
    ...(s.done ? [h("p", { class: "hint" }, t("bench.marks")), part(t("bench.versus"), grid(s.versus.columns, s.versus.rows))] : []),
  ];
}

function benchmarkParts(g, pictures) {
  const score = (x) => (x && typeof x.mean === "number" ? fmt(x.mean) + (typeof x.sd === "number" ? " ±" + fmt(x.sd) : "") : "—");
  const rows = (g.analysis || {}).table || [];
  return [
    h("p", {}, statusEl(g.status), " · ", t("bench.trainings", { n: g.progress.decided, m: g.progress.total }), g.error ? h("span", { class: "sub" }, g.error) : null),
    g.status === "done" && g.deleted.length ? h("p", { class: "hint" }, t("bench.deleted", { n: g.deleted.length })) : null,
    rows.length ? grid([t("bench.method"), t("runs.col.val"), t("runs.col.test")], rows.map((r) => [r.name, score(r.val), score(r.test)])) : null,
    pictures.of(g.status),
    part(t("bench.report"), h("pre", { class: "code" }, g.markdown)),
  ];
}

export async function viewBenchmark(main, name) {
  const top = (g) => [crumbs({ label: t("nav.benchmarks"), href: "#/results/benchmarks" }, { label: name }), head(name, g.tables ? t("bench.suite_lead") : t("bench.single_lead"), ctaLink("#/results/paper/" + encodeURIComponent(name), t("paper.open"), true))];
  const { suites } = await tool("dlnet_benchmark", { action: "list" });
  const isSuite = suites.some((s) => s.id === name);
  const load = () => tool("dlnet_benchmark", isSuite ? { action: "suite_show", suite: name } : { action: "show", benchmark: name });
  const pictures = viewerBox("benchmark/" + name);
  const at = location.hash;
  const here = () => S.view === "results/benchmark" && location.hash === at;
  let last = "";
  const draw = (g) => {
    const now = JSON.stringify(g);
    if (now === last || !here()) return false;  // nothing new: keep the reader's place
    last = now;
    put(main, ...top(g), ...(isSuite ? suiteParts(g) : benchmarkParts(g, pictures)));
    return true;
  };
  const busy = (g) => (isSuite ? g.cells.some((c) => c.status === "running") : g.status === "running");
  const first = await load();
  draw(first);
  if (busy(first)) poll(async () => {
    const g = await load();
    const changed = draw(g);
    return busy(g) ? changed : "stop";
  }, here, 5000, 20000);
}
