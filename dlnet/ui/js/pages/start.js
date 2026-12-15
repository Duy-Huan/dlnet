/* Start: where the work begins. KPI cards (each with a status pill), what is running, the best designs
 * and the AI clients. New design and Workspace are the other two pages of this section. */

import { api } from "../api.js";
import { callsTable, clickRow, clientState, ctaLink, empty, head, jobItem, rowLink, table } from "../components.js";
import { CLIENTS, S, ago, busy, everyWhenBusy, fmt, h, put, statusEl, t } from "../core.js";

export async function viewStart(main) {
  const kpis = h("div", { class: "kpis" });
  const steps = h("ol", { class: "steps card", hidden: true },
    [["files", t("overview.step1"), "#/files", t("overview.add_data")], ["new", t("overview.step2"), "#/start/new", t("runs.new")], ["read", t("overview.step3"), "#/designs", t("nav.runs")]]
      .map(([k, txt, href, cta]) => h("li", {}, h("span", {}, txt), h("a", { class: "btn" + (k === "files" ? " primary" : ""), href }, cta))));
  const jobsBox = h("div");
  const runsBox = h("div");
  const clientsBox = h("div", { class: "cols3" });
  const callsBox = h("div");
  const doctorBox = h("div", { class: "list" });
  let aiSection, callsSection, doctorSection;
  put(main, 
    head(t("overview.title"), t("overview.lead", { ws: S.state.workspace }),
      h("a", { class: "btn", href: "#/files" }, t("overview.add_data")), h("a", { class: "btn primary", href: "#/start/new" }, t("runs.new"))),
    steps,
    doctorSection = h("section", { class: "card", hidden: true }, h("h2", {}, t("doctor.title")), h("p", { class: "hint" }, t("doctor.lead")), doctorBox,
      h("p", { class: "hint" }, t("doctor.sample")),
      h("button", { class: "btn", type: "button", onclick: () => loadDoctor(false) }, t("doctor.update_btn"))),
    kpis,
    h("div", { class: "cols2 u-margin-top-20px" },
      h("div", { class: "card" }, h("h2", {}, t("overview.active_jobs")), jobsBox),
      h("div", { class: "card" }, h("h2", {}, t("overview.best")), runsBox)),
    aiSection = h("section", {}, h("div", { class: "head u-margin-bottom-12px" }, h("h2", { class: "u-margin-0" }, t("overview.ai")), h("a", { href: "#/connect" }, t("overview.manage"))), clientsBox),
    callsSection = h("section", {}, h("h2", {}, t("overview.calls")), callsBox));
  const tone = { ok: "ready", warn: "stale", fail: "failed" };
  async function loadDoctor(offline) {
    const r = await api("GET", "/api/doctor" + (offline ? "?offline=1" : ""));
    put(doctorBox, ...r.checks.map((c) => h("div", { class: "row" }, statusEl(tone[c.status], c.status), h("span", { class: "u-font-weight-500" }, c.name),
      h("span", { class: "sub" }, c.detail), c.fix ? h("span", { class: "hint" }, t("doctor.fix", { fix: c.fix })) : null)));
  }
  async function load() {
    const o = await api("GET", "/api/overview");
    const c = o.counts;
    const kpi = (href, k, v, s, pill) => h("a", { class: "kpi", href }, h("div", { class: "k" }, k), h("div", { class: "v" }, v),
      h("div", { class: "s" }, s || " "), pill ? h("div", { class: "pill" }, pill) : null);
    const fresh = !c.runs && !c.data && !c.models && !c.running && !c.failed;
    steps.hidden = !fresh;
    if (fresh && doctorSection.hidden) loadDoctor(true).catch(() => {});  // offline first: the update check is a button
    doctorSection.hidden = !fresh;
    kpis.hidden = fresh;
    aiSection.hidden = fresh;  // AI / MCP counters live on Connect until there is something to show
    callsSection.hidden = fresh;
    put(kpis,
      kpi("#/designs", t("overview.k_runs"), c.runs, t("overview.k_data", { n: c.data }), c.runs ? statusEl("succeeded", t("overview.p_designed")) : statusEl("empty", t("overview.p_none"))),
      kpi("#/designs/models", t("overview.k_models"), c.models, null, c.models ? statusEl("ready", t("overview.p_ready")) : statusEl("empty", t("overview.p_none"))),
      kpi("#/lab/jobs", t("overview.k_jobs"), c.running, t("overview.k_queued", { n: c.queued }), c.running ? statusEl("running") : statusEl("empty", t("overview.p_idle"))),
      kpi("#/lab/jobs", t("overview.k_failed"), c.failed, null, c.failed ? statusEl("failed") : statusEl("succeeded", t("overview.p_none_failed"))));
    const active = o.jobs.filter((j) => busy(j.status));
    put(jobsBox, active.length ? h("div", { class: "list" }, active.map((j) => jobItem(j))) :
      h("div", {}, h("p", { class: "hint u-margin-0-0-10px" }, t("overview.no_active")),
        o.jobs.length ? h("div", { class: "list" }, o.jobs.slice(0, 4).map((j) => jobItem(j))) : ctaLink("#/start/new", t("runs.new"), true)));
    put(runsBox, o.runs.length ? table([{ label: t("runs.col.run") }, { label: t("runs.col.top1") }, { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 }],
      o.runs.map((r) => clickRow("#/designs/run/" + encodeURIComponent(r.name),
        h("td", {}, rowLink("#/designs/run/" + encodeURIComponent(r.name), r.name), h("span", { class: "sub" }, r.task || "")), h("td", { class: "mono u-font-size-12px" }, r.top1),
        h("td", { class: "r num" }, fmt(r.val)), h("td", { class: "r num" }, fmt(r.test))))) : empty(t("runs.empty"), ctaLink("#/start/new", t("runs.new"), true), ctaLink("#/files", t("overview.add_data"))));
    put(clientsBox, ...o.clients.map((x) => h("a", { class: "kpi", href: "#/connect" },
      h("div", { class: "row u-justify-content-space-between" }, h("span", { class: "u-font-weight-500" }, x.title), clientState(x.state)),
      h("div", { class: "s u-margin-top-6px" }, x.last_seen ? t("ai.last_seen", { t: ago(x.last_seen) }) : x.program ? t("ai.installed") : t("ai.not_installed")))));
    put(callsBox, o.calls.length ? callsTable(o.calls) : o.mcp.running ? h("p", { class: "hint" }, t("ai.no_calls")) : empty(t("overview.mcp_off"), ctaLink("#/connect", t("overview.connect_ai"), true)));    return active.length > 0 || c.running > 0 || c.queued > 0;
  }
  let active = await load();
  everyWhenBusy(4000, async () => { if (S.view === "start") active = await load().catch(() => active); }, () => active);
}
