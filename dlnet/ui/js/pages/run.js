import { api, fileUrl, tool } from "../api.js";
import { act, clickRow, copy, crumbs, ctaLink, empty, head, plotFigure, rowLink, table, toast } from "../components.js";
import { picker } from "../compare.js";
import { budgetSeconds, optionOf } from "../forms.js";
import { S, busy, bytes, commandText, count, duration, fmt, h, oneLine, poll, put, reload, statusText, t } from "../core.js";
import { viewerBox } from "../viewer.js";
import { noiseLegend, score, uneven, verdictKey, verdictLine, vsCell, vsReference } from "../scores.js";
import { verdictText } from "./runs.js";

/* "Why #1" is fetched once per finished run, not on every poll */
const EXPLAIN = new Map();

/** What a running design says about itself in its log: "[search] 30 candidates, rungs=(4, 12, 30)" and
 * one "[search] rung 2 (12 ep): kept 10; best val=0.9500" line per finished rung. */
export function progressOf(lines) {
  const out = { candidates: null, rungs: [], total: null };
  for (const line of lines || []) {
    const a = /\[search\] (\d+) candidates, rungs=\(([^)]*)\)/.exec(line);
    if (a) { out.candidates = Number(a[1]); out.total = a[2].split(",").filter((x) => x.trim()).length; out.rungs = []; continue; }
    const b = /\[search\] rung (\d+) \((\d+) ep\): kept (\d+); best val=(-?[\d.]+(?:e-?\d+)?)/.exec(line);
    if (b) out.rungs.push({ rung: Number(b[1]), epochs: Number(b[2]), kept: Number(b[3]), best: Number(b[4]) });
  }
  return out;
}

/** The classical baseline to show: the one the verdict names, with its scores on the splits of the first
 * model (the board's own row is the mean over all splits), else the best one that has a score. */
export function bestReference(b) {
  const v = b.verdict || {};
  const score = (r) => (typeof r.val === "number" ? r.val : -Infinity);
  const refs = (b.reference || []).slice().sort((a, c) => score(c) - score(a));
  const ref = refs.find((r) => r.name === v.best_reference) || refs[0];
  if (!ref) return null;
  const named = ref.name === v.best_reference;
  return { name: ref.name, val: named ? v.best_reference_val ?? ref.val : ref.val,
    test: named && v.best_reference_test !== undefined ? v.best_reference_test : (ref.test || {}).score };
}

function progressArea(run, log) {
  const p = progressOf(log);
  const done = p.rungs.length ? p.rungs[p.rungs.length - 1].rung : 0;
  const elapsed = run.started ? Date.now() / 1000 - run.started : null;
  const limit = budgetSeconds(run.budget || optionOf(run.command, "--budget"));
  const kids = [h("h2", {}, t("run.live.title"))];
  if (run.status === "queued") kids.push(h("p", { class: "hint" }, t("run.live.queued")));
  else if (p.total) {
    kids.push(h("label", { class: "progress" }, h("span", { class: "term", title: t("term.rung") }, t("run.live.rung", { i: done, n: p.total })),
      h("progress", { max: p.total, value: done, "aria-label": t("run.live.rung", { i: done, n: p.total }) })));
    kids.push(h("p", { class: "hint" }, t("run.live.candidates", { n: p.candidates })));
  } else kids.push(h("p", { class: "hint" }, t("run.live.starting")));
  const facts = [];
  if (elapsed !== null) facts.push(t("run.live.elapsed", { d: duration(elapsed) }));
  if (limit && elapsed !== null) facts.push(t("run.live.eta", { d: duration(Math.max(0, limit - elapsed)) }));
  if (facts.length) kids.push(h("p", { class: "hint" }, facts.join(" · ")));
  if (p.rungs.length) {
    const best = p.rungs.slice(-3).reverse();
    kids.push(h("h3", { class: "sub-h" }, t("run.live.best")),
      h("ol", { class: "plain mini" }, best.map((r) => h("li", {}, t("run.live.best_row", { r: r.rung, e: r.epochs, k: r.kept, v: fmt(r.best, 4) })))));
  }
  return kids;
}

/** Start again with the settings of this run: the command is the source of truth. */
const restartHref = (name) => "#/home/new?from=" + encodeURIComponent(name);

function failedCard(run, log, name) {
  const lines = (log || []).filter((x) => x.trim()).slice(-15);
  return h("section", { class: "alert bad", role: "alert" },
    h("h2", {}, t("run.failed.title", { s: statusText(run.status) })),
    h("p", {}, run.reason ? t("run.failed.reason", { r: run.reason }) : t("run.failed.no_reason")),
    lines.length ? h("pre", { class: "code" }, lines.join("\n")) : null,
    h("div", { class: "row" },
      run.job_id ? h("a", { class: "btn", href: "#/toolbox/jobs?id=" + encodeURIComponent(run.job_id) }, t("run.open_log")) : null,
      run.command ? h("a", { class: "btn primary", href: restartHref(name) }, t("run.failed.again")) : null));
}

/** A paired comparison in words: the difference, its interval and on how many samples it was better. */
export function pairedText(p) {
  if (!p || p.diff === null || p.diff === undefined) return "";
  const s = (x) => (x >= 0 ? "+" : "") + fmt(x, 4);
  const parts = [p.low === null ? t("run.pair.bare", { d: s(p.diff) }) : t("run.pair.diff", { d: s(p.diff), l: s(p.low), h: s(p.high) })];
  if (typeof p.better_on === "number") parts.push(t("run.pair.on", { b: p.better_on, n: p.samples, w: p.worse_on }));
  if (!p.reliable) parts.push(t("run.pair.few", { u: p.units }));
  return parts.join("; ");
}

/** The paired comparisons of the verdict: validation against the best reference, test against every one. */
function pairedList(v) {
  const p = (v || {}).paired;
  if (!p) return null;
  const line = (head, x) => h("li", {}, head, " ", h("span", { class: "num" }, pairedText(x)));
  return h("ul", { class: "plain mini" }, line(t("run.pair.val", { ref: p.val.reference }), p.val),
    p.test.map((x) => line(t("run.pair.test", { ref: x.reference }), x)));
}

/** Everything the run warned about, word for word: what the numbers below cannot say. */
function warningList(warnings) {
  if (!(warnings || []).length) return null;
  return h("section", { class: "alert warn gap-bottom", id: "run-warnings" }, h("strong", {}, t("run.warnings")),
    h("ul", {}, warnings.map((w) => h("li", {}, w))));
}

/** What the explain tool says: ranks 2-3 against #1 by the rule of the groups, and why #1 is first. */
function whyCard(b, ex) {
  const rows = b.top_k;
  const top = rows[0];
  const facts = (ex && ex.facts) || {};
  const lines = rows.slice(1, 3).map((r) => {
    const same = r.group === top.group;
    const x = (facts.against_top1 || []).find((y) => y.rank === r.rank);
    return h("li", {}, h("span", { class: "mono" }, "#" + r.rank + " " + r.name), " ",
      x ? t("run.why.gap", { g: fmt(x.gap, 4), n: fmt(x.noise, 4) }) : null, " ",
      h("span", { class: same ? "tag warn-tag" : "tag ok-tag" }, same ? t("run.why.same") : t("run.why.clear")),
      r.vs_top1 ? h("span", { class: "sub" }, pairedText(r.vs_top1)) : null,
      x && x.why ? h("p", { class: "hint" }, t("run.why.because", { why: x.why })) : null);
  });
  const kids = [h("h2", {}, t("run.why.title"))];
  if (ex && ex.statements && ex.statements[0]) kids.push(h("p", {}, ex.statements[0]));
  if (lines.length) kids.push(h("ul", { class: "plain" }, lines));
  else kids.push(h("p", { class: "hint" }, t("run.why.alone")));
  const cost = [facts.params_order ? t("run.why.params", { o: facts.params_order }) : null, facts.flops_order ? t("run.why.flops", { o: facts.flops_order }) : null].filter(Boolean);
  if (cost.length) kids.push(h("p", { class: "hint" }, cost.join(" · ")));
  const v = b.verdict;
  if (v) {
    kids.push(h("p", { class: v.beats_reference ? "good" : "warn" }, verdictLine(v),
      " ", t("run.why.margin", { m: fmt(v.val_margin, 4), n: fmt(v.val_noise, 4), ref: v.best_reference || "?" })));
    const list = pairedList(v);
    if (list) kids.push(list);
  }
  if (top.n_runs === 1) kids.push(h("p", { class: "hint" }, t("run.single")));
  return h("section", { class: "card why" }, kids);
}

async function loadExplain(name, b, run, box) {
  const top = b.top_k[0];
  const key = [name, top.name, top.val_mean, b.top_k.length].join("|");
  if (!EXPLAIN.has(key)) {
    try { EXPLAIN.set(key, await tool("dlnet_explain", { package: (run.path || "runs/" + name) + "/" + top.name })); }
    catch (e) { EXPLAIN.set(key, null); }  // the board alone still answers the question
  }
  put(box, whyCard(b, EXPLAIN.get(key)));
}

function boardTable(b, name, run) {
  const top = b.top_k[0];
  const pick = picker();
  const link = (r) => "#/results/model/" + encodeURIComponent(name + "/" + r.name);
  const pkgOf = (r) => (run.path || "runs/" + name) + "/" + r.name;
  const rows = b.top_k.map((r) => {
    const near = r.rank > 1 && r.group === top.group;
    return clickRow(link(r), pick.cell(pkgOf(r), r.name), h("td", { class: "muted" }, r.rank),
      h("td", {}, rowLink(link(r), h("span", { class: "mono" + (r.rank === 1 ? " strong" : "") }, r.name)),
        h("span", { class: "sub" }, [...(r.roles || []).map((x) => t("run.role", { r: x })), near ? t("run.near_top") : null].filter(Boolean).join(" · "))),
      h("td", { class: "r num" }, count(r.params)), h("td", { class: "r num" }, count(r.flops)),
      h("td", { class: "r num" }, score(r.val_mean, r),
        r.n_runs === 1 ? h("span", { class: "sub" }, t("run.single_short")) : null),
      h("td", { class: "r num" }, fmt((r.test || {}).score)), vsCell(r.vs_top1));
  });
  const ref = bestReference(b);
  if (ref) rows.push(h("tr", { class: "sep" }, h("td", {}, ""), h("td", {}, h("span", { class: "tag" }, t("run.tag.ref"))),
    h("td", {}, ref.name, h("span", { class: "sub" }, t("run.classical"))), h("td", { class: "r num" }, "—"), h("td", { class: "r num" }, "—"),
    h("td", { class: "r num" }, fmt(ref.val)), h("td", { class: "r num" }, fmt(ref.test)), vsCell(vsReference(b.verdict, ref.name))));
  const papers = (b.papers || []).filter((p) => p.common);
  papers.forEach((p, i) => {
    const vs = p.vs_top1 || {};
    rows.push(h("tr", { class: i === 0 ? "sep" : "" }, h("td", {}, ""), h("td", {}, h("span", { class: "tag" }, t("run.tag.paper"))),
      h("td", {}, p.paper || p.name, h("span", { class: "sub" }, t("run.paper_level", { l: p.level || "?" }))),
      h("td", { class: "r num" }, count(p.params)), h("td", { class: "r num" }, "—"),
      h("td", { class: "r num" }, score(p.common.val_mean, p.common)),
      h("td", { class: "r num" }, fmt((p.common.test || {}).score)),
      h("td", { class: "num small" }, vs.diff === null || vs.diff === undefined ? "—"
        : (vs.diff >= 0 ? "+" : "") + fmt(vs.diff) + (vs.p_holm === null || vs.p_holm === undefined ? "" : " · p " + fmt(vs.p_holm, 3)),
        h("span", { class: "sub" }, verdictText(vs.verdict)))));
  });
  const metric = b.metric || "";
  return h("section", {}, h("h2", {}, t("run.results")), pick.bar,
    table([{ label: "" }, { label: "#" }, { label: t("run.col.design") }, { label: t("run.col.params"), r: 1, tip: t("term.params") }, { label: t("run.col.flops"), r: 1, tip: t("term.flops") },
      { label: t("run.col.val", { m: metric }), r: 1, tip: t("term.val") }, { label: t("run.col.test"), r: 1, tip: t("term.test") }, { label: t("run.col.vs"), tip: t("term.vs") }], rows, 760),
    h("p", { class: "hint" }, t("run.click_model")), h("p", { class: "hint" }, t("run.legend"), " ", noiseLegend(b.top_k)),
    uneven(b.top_k) ? h("p", { class: "hint" }, t("run.adjusted", { list: b.top_k.map((r) => r.name + " " + fmt(r.val_adjusted ?? r.val_mean)).join(", ") })) : null,
    papers.length ? h("p", { class: "hint" }, t("run.papers_note")) : null,
    (b.papers_failed || []).length ? h("p", { class: "hint warn" }, t("run.papers_failed", { n: b.papers_failed.length }) + " " +
      b.papers_failed.map((f) => f.card.split("/").pop() + ": " + f.error).join("; ")) : null);
}

/** The map of the explored design space: which tags and tensor kinds of the library the search sampled
 * and which stayed empty, from `search_coverage.library` of leaderboard.json (v2.16.0). A cell is a tag
 * (or a kind) with the number of registered ops that accept the input and how many some candidate used. */
function mapGrid(title, cells) {
  const names = Object.keys(cells).sort();
  const empty = names.filter((n) => !cells[n].sampled);
  return h("div", {}, h("h3", { class: "sub-h" }, title),
    h("ul", { class: "map-grid" }, names.map((n) => {
      const c = cells[n];
      return h("li", { class: "map-cell" + (c.sampled ? "" : " map-off") },
        h("span", { class: "map-name mono" }, n),
        h("span", { class: "map-count" }, c.sampled ? t("run.map.cell", { s: c.sampled, r: c.registered }) : t("run.map.empty", { r: c.registered })),
        h("progress", { class: "map-bar", max: Math.max(c.registered, 1), value: c.sampled, "aria-label": n + ": " + c.sampled + " / " + c.registered }));
    })),
    h("p", { class: "hint" }, empty.length ? t("run.map.empty_list", { n: empty.length, of: names.length, list: empty.join(", ") }) : t("run.map.none_empty")));
}

export function spaceMap(b) {
  const lib = (b.search_coverage || {}).library;
  if (!lib || !lib.ops || !lib.ops.registered) return null;
  const o = lib.ops;
  const kids = [h("h2", {}, t("run.map.title")),
    h("p", {}, t("run.map.lead", { s: o.sampled, r: o.registered, p: Math.round(100 * o.share) }))];
  if (lib.by_tag && lib.by_kind) kids.push(mapGrid(t("run.map.tags"), lib.by_tag), mapGrid(t("run.map.kinds"), lib.by_kind));
  else kids.push(h("p", { class: "hint" }, t("run.map.old")));
  if ((o.missing || []).length) kids.push(h("details", { class: "more flush" }, h("summary", {}, t("run.map.missing", { n: o.missing.length })),
    h("p", { class: "mono small" }, o.missing.join(", "))));
  kids.push(h("p", { class: "hint" }, t("run.map.note")));
  return h("section", { class: "space-map" }, kids);
}

/** The tabs under the ranking: the top-1 design as a diagram, its curves, its confusion matrix, its report and its code.
 * Ranking and Confusion reuse the plot functions of dlnet.toolbox.plot (/api/toolbox/run_plot). A design package does not
 * record curves, and a confusion matrix only when the run holds a confusion.json: those tabs say so and point at Trials. */
function topTabs(run, design, pkg, svg, task) {
  const panel = h("div", { class: "card", role: "tabpanel", tabindex: "0" });
  const text = async (file) => {
    put(panel, h("p", { class: "hint" }, t("common.loading")));
    try {
      const r = await tool("dlnet_read_file", { path: pkg + "/" + file, limit: 60000 });
      put(panel, h("div", { class: "row u-justify-content-space-between-margin-bottom-8px" }, h("span", { class: "mono" }, file),
        h("button", { type: "button", class: "chip", onclick: () => copy(r.text) }, t("common.copy"))),
        h("pre", { class: "code u-max-height-60vh-overflow-auto" }, r.text + (r.more ? "\n…" : "")));
    } catch (e) { put(panel, h("p", { class: "hint" }, t("run.tab.missing", { file }))); }
  };
  const later = (msg) => () => put(panel, h("p", { class: "hint" }, msg), h("a", { class: "btn", href: "#/toolbox/trials" }, t("nav.trials")));
  const chart = (name, otherwise) => async () => {
    put(panel, h("p", { class: "hint" }, t("common.loading")));
    try {
      const r = await api("GET", "/api/toolbox/run_plot?run=" + encodeURIComponent(run) + "&name=" + name);
      if (r.svg) put(panel, plotFigure(r.svg, r.caption)); else otherwise();
    } catch (e) { put(panel, h("p", { class: "hint" }, t("run.tab.ranking_failed", { why: e.message }))); }
  };
  const TABS = [
    ["diagram", t("run.tab.diagram"), () => put(panel, svg ? h("div", { class: "diagram" }, h("img", { src: fileUrl(svg.path), alt: t("run.diagram_alt", { name: design }) }))
      : h("div", { class: "empty" }, t("run.no_diagram")))],
    ["ranking", t("run.tab.ranking"), chart("ranking_bars", () => {})],
    ["curves", t("run.tab.curves"), later(t("run.tab.curves_later"))],
    task === "classification" ? ["confusion", t("run.tab.confusion"), chart("confusion_matrix", later(t("run.tab.confusion_later")))] : null,
    ["report", t("run.tab.report"), () => text("report.md")],
    ["code", t("run.tab.code"), () => text("model.py")],
  ].filter(Boolean);
  const bar = h("div", { class: "tabs", role: "tablist", "aria-label": t("run.tab.label", { name: design }) });
  const select = (i, focus) => {
    [...bar.children].forEach((b, j) => { b.classList.toggle("on", i === j); b.setAttribute("aria-selected", i === j ? "true" : "false"); b.tabIndex = i === j ? 0 : -1; });
    if (focus) bar.children[i].focus();
    TABS[i][2]();
  };
  TABS.forEach(([key, label], i) => bar.append(h("button", { type: "button", role: "tab", id: "tab-" + key, "aria-selected": "false", onclick: () => select(i) }, label)));
  bar.addEventListener("keydown", (e) => {
    const cur = [...bar.children].findIndex((b) => b.getAttribute("aria-selected") === "true");
    const to = { ArrowRight: (cur + 1) % TABS.length, ArrowLeft: (cur + TABS.length - 1) % TABS.length, Home: 0, End: TABS.length - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); select(to, true); }
  });
  const box = h("section", {}, h("h2", {}, design), bar, panel);
  select(0);
  return box;
}

/** The page of a run that has no folder: its job has just started, or it ended before the folder was made,
 * or the run was deleted (or never existed). `jobs`: the newest first. */
export function missingRun(name, jobs) {
  const job = jobs.find((j) => j.out === "runs/" + name) || null;
  return { job, state: !job ? "gone" : busy(job.status) ? "starting" : "ended" };
}

const whatIsMissing = async (name) => missingRun(name, (await api("GET", "/api/jobs")).jobs || []);

async function noRunYet(main, name) {
  const { job, state } = await whatIsMissing(name);
  const said = { gone: t("run.none_gone", { name }), starting: t("run.none_starting"), ended: t("run.none_ended", { s: job ? statusText(job.status) : "" }) }[state];
  put(main, crumbs({ label: t("nav.results"), href: "#/results" }, { label: name }), head(name),
    empty(said, job ? ctaLink("#/toolbox/jobs?id=" + encodeURIComponent(job.job_id), t("run.open_log"), true) : null, ctaLink("#/results", t("notfound.results"))));
  return state;
}

export async function viewRun(main, name) {
  let prev = null;     // the detail of the last full render
  const pictures = viewerBox("run/" + name);
  let live = null;     // the progress area of a running design: the only part a poll rewrites
  const mine = () => S.view === "results/run";
  function render(d) {
    const b = d.board;
    const run = d.run || {};
    const kids = [];
    const actions = [
      h("a", { class: "btn", href: "#/editor" }, t("run.open_editor")),
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: run.path || "runs/" + name })) }, t("common.reveal")),
      run.job_id ? h("a", { class: "btn", href: "#/toolbox/jobs?id=" + encodeURIComponent(run.job_id) }, t("run.open_log")) : null,
      busy(run.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await api("POST", "/api/job/cancel", { id: run.job_id }); toast(t("run.cancelled")); poll1(); }) }, t("run.cancel"))
        : h("button", { type: "button", class: "danger", onclick: act(async () => {
          if (!confirm(t("run.trash_confirm", { name }))) return;
          const r = await api("POST", "/api/run/trash", { name });
          toast(t("run.trashed", { path: r.moved_to }));
          location.hash = "#/results";
        }) }, t("run.trash")),
    ].filter(Boolean);
    if (b) {
      const top = b.top_k[0];
      const whyBox = h("div");
      const v = b.verdict || {};
      kids.push(h("div", { class: "verdict" + { beats: "", few: " warn", unclear: " warn", worse: " bad" }[verdictKey(v)], role: "note" }, h("strong", {}, t("run.verdict") + " "),
        verdictLine(v)), warningList(b.warnings), boardTable(b, name, run));
      loadExplain(name, b, run, whyBox).catch(() => {});
      actions.unshift(h("a", { class: "btn primary", href: "#/results/model/" + encodeURIComponent(name + "/" + top.name) }, t("run.use_best")));
      const files = (d.files || []).filter((f) => f.type === "file");
      const svg = files.find((f) => f.path.endsWith("/architecture.svg") && f.path.includes("/" + top.name + "/"));
      const pkg = (run.path || "runs/" + name) + "/" + top.name;
      kids.push(pictures.of(top.name + "|" + top.val_mean + "|" + (run.finished || "")));
      kids.push(spaceMap(b), topTabs(name, top.name, pkg, svg, b.task), h("section", {}, h("h2", {}, t("run.files")), h("div", { class: "list" },
        files.filter((f) => /\/(leaderboard\.md|results\.tex|baselines\.ipynb)$/.test(f.path) || /\/top\d+_[^/]+\/(model\.py|report\.md|train\.py)$/.test(f.path))
          .slice(0, 14).map((f) => h("a", { class: "item", href: fileUrl(f.path), target: "_blank", rel: "noopener" },
            h("span", { class: "mono", title: f.path }, f.path.split("/").slice(2).join("/")), h("span", { class: "meta" }, bytes(f.bytes))))),
        h("button", { type: "button", class: "gap-top", onclick: act(async () => {
          const z = await tool("dlnet_archive", { path: run.path || "runs/" + name });
          location.href = fileUrl(z.path || z.zip, true);
        }) }, t("run.download_zip"))), whyBox);
    } else if (busy(run.status)) {
      live = h("section", { class: "card", "aria-live": "off" }, progressArea(run, d.log));
      kids.push(live);
    } else {
      if (["failed", "lost", "cancelled"].includes(run.status)) kids.push(failedCard(run, d.log, name));
      else kids.push(h("p", { class: "lead" }, statusText(run.status)));
    }
    if (b && ["failed", "lost"].includes(run.status)) kids.unshift(failedCard(run, d.log, name));
    const cmd = commandText(run.command);
    kids.push(h("section", {}, h("details", { class: "more flush" }, h("summary", {}, t("run.command")),
      cmd ? h("div", { class: "row top" }, h("pre", { class: "code grow-1" }, cmd),
        h("button", { type: "button", onclick: () => copy(oneLine(cmd)) }, t("common.copy")))
        : h("p", { class: "hint" }, t("run.no_command")))));
    if (d.latex) {
      kids.push(h("section", {}, h("details", { class: "more flush" }, h("summary", {}, t("run.latex")),
        h("div", { class: "row gap-bottom" }, h("button", { type: "button", onclick: () => copy(d.latex) }, t("common.copy")),
          h("a", { class: "btn", href: fileUrl(run.path + "/results.tex", true) }, t("common.download"))),
        h("pre", { class: "code" }, d.latex))));
    }
    const sub = b ? [b.task, t("run.metric", { m: b.metric }), (b.budget || {}).budget ? t("run.budget", { b: b.budget.budget }) : null].filter(Boolean).join(" · ") : null;
    put(main, crumbs({ label: t("nav.results"), href: "#/results" }, { label: name }),
      head(name, sub, ...actions), ...kids);
    prev = d;
  }
  async function fetchDetail() { return api("GET", "/api/run/" + encodeURIComponent(name)); }
  async function poll1() {
    const d = await fetchDetail();
    if (!mine()) return "stop";
    const was = prev && prev.run ? prev.run.status : null;
    const now = (d.run || {}).status;
    if (busy(now) && busy(was) && live && !d.board) {
      // same run, still going: rewrite only the progress area, so scroll, focus and open details stay
      const before = JSON.stringify(progressOf(prev.log)) + (prev.run.progress || "");
      put(live, progressArea(d.run, d.log));
      prev = d;
      return before !== JSON.stringify(progressOf(d.log)) + (d.run.progress || "");
    }
    render(d);
    return busy(now) ? true : "stop";
  }
  let d0;
  try { d0 = await fetchDetail(); } catch (e) {
    if (e.code !== "E-NOT-FOUND") throw e;
    if ((await noRunYet(main, name)) === "starting") poll(async () => {
      const there = await fetchDetail().then(() => true, () => false);
      if (!there && (await whatIsMissing(name)).state === "starting") return false;
      reload();
      return "stop";
    }, mine, 3000, 6000);
    return;
  }
  render(d0);
  if (busy((d0.run || {}).status)) poll(poll1, mine);
}
