/* Examples: the packaged examples as a gallery grouped by field (Built-in), the folders you opened
 * (My examples), the Open dialog (folder, git, GitHub), Run all with a live log, and the benchmark
 * table of a finished run. Everything goes through /api/examples/*; the run is an ordinary job. */

import { api } from "../api.js";
import { act, copy, dialog, empty, head, kv, pickPath, table, toast } from "../components.js";
import { fmt, h, poll, put, statusEl, statusText, t } from "../core.js";

const TABS = ["builtin", "mine"];
const fieldName = (f) => f.split("_").map((w) => (w.length <= 3 ? w.toUpperCase() : w[0].toUpperCase() + w.slice(1))).join(" ");
const editorHref = (dest) => "#/editor?folder=" + encodeURIComponent(dest);
const jobHref = (id) => "#/toolbox/jobs?id=" + encodeURIComponent(id);

/** One gallery card: title, task, data and run time, and the two actions. */
function card(e, onOpen) {
  return h("article", { class: "card ex-card" },
    h("h3", {}, e.title),
    h("div", { class: "row" }, h("span", { class: "tag" }, e.task || "—"), h("span", { class: "tag" }, t("examples.runtime", { time: e.runtime_cpu || "—" }))),
    h("p", { class: "hint" }, t("examples.data", { data: e.data_source || "—" })),
    h("div", { class: "row" },
      h("button", { type: "button", class: "primary", onclick: () => onOpen(e) }, t("examples.open")),
      h("button", { type: "button", onclick: act(() => details(e)) }, t("examples.details"))));
}

async function details(e) {
  const r = await api("GET", "/api/examples/show?id=" + encodeURIComponent(e.id));
  const close = dialog({}, h("h3", {}, e.title), h("pre", { class: "code u-max-height-60vh-overflow-auto" }, r.readme || t("examples.no_readme")),
    h("div", { class: "row u-margin-top-14px-justify-content-flex-end" }, h("button", { type: "button", onclick: () => close() }, t("common.close"))));
}

/** The Open dialog: where to put it, git, GitHub (none / create / owner-name) and its visibility. */
function openDialog(e, done) {
  const dest = h("input", { type: "text", class: "mono u-flex-1", id: "ex-dest", placeholder: t("examples.dest_placeholder") });
  const name = h("input", { type: "text", id: "ex-name", value: e.topic });
  const git = h("input", { type: "checkbox", id: "ex-git" });
  const gh = h("select", { id: "ex-github" }, h("option", { value: "none" }, t("examples.gh.none")), h("option", { value: "create" }, t("examples.gh.create")),
    h("option", { value: "link" }, t("examples.gh.link")));
  const repo = h("input", { type: "text", id: "ex-repo", class: "mono", placeholder: "owner/name", hidden: true, "aria-label": t("examples.gh.repo") });
  const vis = (v) => h("input", { type: "radio", name: "ex-vis", value: v, checked: v === "public" });
  const pub = vis("public"), priv = vis("private");
  const visBox = h("fieldset", { class: "field", hidden: true }, h("legend", {}, t("examples.visibility")),
    h("label", { class: "check" }, pub, t("examples.vis.public")), h("label", { class: "check" }, priv, t("examples.vis.private")));
  const say = h("p", { class: "hint", "aria-live": "polite" });
  /* The same open as one command line with --jupyter, for the user to copy and run in a terminal. The dashboard
   * never starts Jupyter itself. */
  const cmd = h("pre", { class: "code", id: "ex-cmd", tabindex: "0", "aria-label": t("examples.jupyter_cmd") });
  const quote = (v) => "'" + v.replace(/'/g, "'\\''") + "'";
  const showCmd = () => {
    const parts = ["dlnet", "example", "open", e.id, "--to", dest.value.trim() ? quote(dest.value.trim()) : "<folder>"];
    if (name.value.trim() && name.value.trim() !== e.topic) parts.push("--name", quote(name.value.trim()));
    if (gh.value === "create") parts.push("--github", "create", priv.checked ? "--private" : "--public");
    else if (gh.value === "link" && repo.value.trim()) parts.push("--github", quote(repo.value.trim()), priv.checked ? "--private" : "--public");
    else if (git.checked) parts.push("--git");
    parts.push("--jupyter");
    cmd.textContent = parts.join(" ");
  };
  const jupyter = h("details", {}, h("summary", {}, t("examples.jupyter_title")), h("p", { class: "hint" }, t("examples.jupyter_hint")), cmd,
    h("button", { type: "button", onclick: () => copy(cmd.textContent) }, t("examples.jupyter_copy")));
  const err = h("p", { class: "field-error", role: "alert" });
  const sync = () => {
    const on = gh.value !== "none";
    visBox.hidden = !on;
    repo.hidden = gh.value !== "link";
    if (on) git.checked = true;
    git.disabled = on;
    const word = priv.checked ? t("examples.vis.private_word") : t("examples.vis.public_word");
    put(say, on ? (gh.value === "create" ? t("examples.say_create", { visibility: word }) : t("examples.say_link", { visibility: word }))
      : git.checked ? t("examples.say_git") : t("examples.say_copy"));
  };
  for (const el of [gh, git, pub, priv]) el.addEventListener("change", () => { sync(); showCmd(); });
  for (const el of [dest, name, repo]) el.addEventListener("input", showCmd);
  sync();
  showCmd();
  const go = h("button", { type: "button", class: "primary", onclick: async () => {
    err.textContent = "";
    go.disabled = true;
    try {
      const target = gh.value === "link" ? repo.value.trim() : gh.value;
      const res = await api("POST", "/api/examples/open", { id: e.id, dest: dest.value.trim(), name: name.value.trim(), git: git.checked,
        github: target, visibility: priv.checked ? "private" : "public" });
      close();
      done(res);
    } catch (x) { err.textContent = x.message; go.disabled = false; }
  } }, t("examples.open_go"));
  const close = dialog({}, h("h3", {}, t("examples.open_title", { title: e.title })), h("p", { class: "hint" }, t("examples.open_lead")),
    h("label", { class: "field", for: "ex-dest" }, h("span", {}, t("examples.folder")),
      h("div", { class: "row" }, dest, h("button", { type: "button", onclick: async () => { const p = await pickPath("folder"); if (p) { dest.value = p; showCmd(); } } }, t("examples.browse")))),
    h("label", { class: "field", for: "ex-name" }, h("span", {}, t("examples.name")), name),
    h("label", { class: "check", for: "ex-git" }, git, t("examples.git")),
    h("label", { class: "field", for: "ex-github" }, h("span", {}, t("examples.github")), gh), repo, visBox, say, jupyter, err,
    h("div", { class: "row u-margin-top-14px-justify-content-flex-end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")), go));
}

/** Shown after an example was opened: where it is, and the next steps. */
function openedNote(res) {
  return h("section", { class: "card", role: "status" }, h("h2", {}, t("examples.opened_title")),
    h("p", { class: "mono" }, res.dest),
    res.git ? h("p", { class: "hint" }, t("examples.opened_git", { branch: res.git.branch || "main" })) : null,
    res.github ? h("p", { class: "hint" }, t("examples.opened_github", { name: res.github.name || res.github.url || "" })) : null,
    h("div", { class: "row" }, h("a", { class: "btn primary", href: editorHref(res.dest) }, t("examples.open_editor"))));
}

function builtin(main, data, notice) {
  if (!data.builtin.length) return empty(t("examples.none"));
  const by = {};
  for (const e of data.builtin) (by[e.field] = by[e.field] || []).push(e);
  return h("div", {}, notice,
    data.fields.map((f) => h("section", { class: "u-margin-top-20px" }, h("h2", {}, fieldName(f)),
      h("div", { class: "ex-grid" }, by[f].map((e) => card(e, (x) => openDialog(x, async (res) => { data.mine = (await api("GET", "/api/examples")).mine; put(main, ...page(main, data, "mine", openedNote(res))); })))))));
}

/** The live log of one job (the same offset log the Jobs page reads), until the job ends. */
function liveLog(jobId, onEnd) {
  const pre = h("pre", { class: "code u-max-height-46vh-overflow-auto", tabindex: "0", "aria-label": t("examples.log") });
  const state = h("span", {});
  let offset = 0;
  poll(async () => {
    const r = await api("GET", "/api/job/log?id=" + encodeURIComponent(jobId) + "&offset=" + offset);
    if (r.offset < offset) pre.textContent = "";
    pre.append(r.text);
    offset = r.offset + new TextEncoder().encode(r.text).length;
    pre.scrollTop = pre.scrollHeight;
    put(state, statusEl(r.job.status, statusText(r.job.status)));
    if (r.job.status === "queued" || r.job.status === "running") return r.text.length > 0;
    onEnd(r.job);
    return "stop";
  }, () => pre.isConnected, 1500, 5000);
  return h("section", { class: "card u-margin-top-20px" }, h("div", { class: "row" }, h("h2", {}, t("examples.log")), state,
    h("a", { class: "btn", href: jobHref(jobId) }, t("examples.in_jobs"))), pre);
}

function mine(main, data, notice) {
  const logBox = h("div", {});
  const rerun = () => put(main, ...page(main, data, "mine"));
  const start = async (path) => {
    const r = await api("POST", path.run ? "/api/examples/run" : "/api/examples/run_all", path.run ? { path: path.run } : {});
    toast(t("examples.started"));
    put(logBox, liveLog(r.job_id, async () => { data.mine = (await api("GET", "/api/examples")).mine; rerun(); }));
  };
  const runAll = h("button", { type: "button", class: "primary", disabled: !data.mine.length, onclick: act(() => start({})) }, t("examples.run_all"));
  const rows = data.mine.map((m) => h("tr", {}, h("td", {}, h("strong", {}, m.name), h("div", { class: "hint" }, m.title)),
    h("td", { class: "mono u-overflow-wrap-anywhere" }, m.dest),
    h("td", {}, m.has_results ? statusEl("done", t("examples.has_results")) : statusEl("empty", t("examples.no_results"))),
    h("td", {}, h("div", { class: "row" },
      h("button", { type: "button", onclick: act(() => start({ run: m.dest })) }, t("examples.run")),
      m.has_results ? h("a", { class: "btn", href: "#/examples?tab=mine&results=" + encodeURIComponent(m.dest) }, t("examples.results")) : null,
      h("a", { class: "btn", href: editorHref(m.dest) }, t("examples.open_editor"))))));
  return h("div", {}, notice,
    data.mine.length ? h("section", {}, h("div", { class: "row u-justify-content-space-between-margin-bottom-8px" }, h("h2", {}, t("examples.tab.mine")), runAll),
      table([{ label: t("examples.col.name") }, { label: t("examples.col.folder") }, { label: t("examples.col.status") }, { label: t("examples.col.actions") }], rows, 640))
      : empty(t("examples.mine_empty"), h("a", { class: "btn primary", href: "#/examples" }, t("examples.tab.builtin"))),
    logBox);
}

/** The benchmark table of one finished run: the designed network against each baseline. */
async function resultsView(main, path) {
  const r = await api("GET", "/api/examples/results?path=" + encodeURIComponent(path));
  const b = r.benchmark;
  const back = h("a", { class: "btn", href: "#/examples?tab=mine" }, t("examples.back"));
  put(main, head(t("examples.results_title", { name: r.name }), r.summary || t("examples.results_none"), back, h("a", { class: "btn", href: editorHref(path) }, t("examples.open_editor"))),
    b ? h("section", { class: "card" }, h("div", { class: "grid3" },
      kv(t("examples.bench.metric"), b.metric), kv(t("examples.bench.seeds"), String(b.n_seeds)),
      kv(t("examples.bench.designed"), fmt(b.designed_mean) + " ± " + fmt(b.designed_std)), kv(t("examples.bench.alpha"), String(b.alpha)))) : empty(t("examples.results_none")),
    r.rows.length ? table([{ label: t("examples.bench.baseline") }, { label: t("examples.bench.baseline_mean"), r: 1 }, { label: t("examples.bench.diff"), r: 1 },
      { label: t("examples.bench.p_adj"), r: 1 }, { label: t("examples.bench.verdict") }],
      r.rows.map((c) => h("tr", {}, h("td", { class: "mono" }, c.baseline), h("td", { class: "r num" }, fmt(c.baseline_mean)), h("td", { class: "r num" }, fmt(c.diff)),
        h("td", { class: "r num" }, fmt(c.p_adj)), h("td", {}, c.verdict))), 560) : null,
    r.checks.length ? h("section", { class: "card u-margin-top-20px" }, h("h2", {}, t("examples.checks")),
      h("ul", { class: "plain" }, r.checks.map((c) => h("li", {}, statusEl(c.ok ? "done" : "failed", c.metric + " = " + fmt(c.value) + " " + t("examples.in_range", { lo: c.range[0], hi: c.range[1] })))))) : null);
}

function page(main, data, tab, notice) {
  const bar = h("div", { class: "tabs", role: "tablist", "aria-label": t("examples.tabs") });
  const select = (key) => { history.replaceState(null, "", "#/examples" + (key === "mine" ? "?tab=mine" : "")); put(main, ...page(main, data, key)); };
  TABS.forEach((key) => bar.append(h("button", { type: "button", role: "tab", class: key === tab ? "on" : "", "aria-selected": String(key === tab),
    onclick: () => select(key) }, (key === "mine" ? t("examples.tab.mine") : t("examples.tab.builtin")) + (key === "mine" ? " (" + data.mine.length + ")" : ""))));
  return [head(t("examples.title"), t("examples.lead")), bar, tab === "mine" ? mine(main, data, notice) : builtin(main, data, notice)];
}

export async function viewExamples(main, rest, params) {
  if (params.results) return resultsView(main, params.results);
  const data = await api("GET", "/api/examples");
  put(main, ...page(main, data, params.tab === "mine" ? "mine" : "builtin"));
}
