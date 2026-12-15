/* Start: where the work begins. KPI cards (each with a status pill), what is running, the best designs
 * and the AI clients. New design and Workspace are the other two pages of this section. */

import { api } from "../api.js";
import { callsTable, clickRow, clientState, ctaLink, empty, head, jobItem, rowLink, table } from "../components.js";
import { CLIENTS, S, ago, busy, every, fmt, h, statusEl, t } from "../core.js";

export async function viewStart(main) {
  const kpis = h("div", { class: "kpis" });
  const jobsBox = h("div");
  const runsBox = h("div");
  const clientsBox = h("div", { class: "cols3" });
  const callsBox = h("div");
  main.replaceChildren(
    head(t("overview.title"), t("overview.lead", { ws: S.state.workspace }),
      h("a", { class: "btn", href: "#/files" }, t("overview.add_data")), h("a", { class: "btn primary", href: "#/start/new" }, t("runs.new"))),
    kpis,
    h("div", { class: "cols2", style: "margin-top:20px" },
      h("div", { class: "card" }, h("h2", {}, t("overview.active_jobs")), jobsBox),
      h("div", { class: "card" }, h("h2", {}, t("overview.best")), runsBox)),
    h("section", {}, h("div", { class: "head", style: "margin-bottom:12px" }, h("h2", { style: "margin:0" }, t("overview.ai")), h("a", { href: "#/connect" }, t("overview.manage"))), clientsBox),
    h("section", {}, h("h2", {}, t("overview.calls")), callsBox));
  async function load() {
    const o = await api("GET", "/api/overview");
    const c = o.counts;
    const kpi = (href, k, v, s, pill) => h("a", { class: "kpi", href }, h("div", { class: "k" }, k), h("div", { class: "v" }, v),
      h("div", { class: "s" }, s || " "), pill ? h("div", { class: "pill" }, pill) : null);
    const activeClients = o.clients.filter((x) => x.state === "active").length;
    kpis.replaceChildren(
      kpi("#/designs", t("overview.k_runs"), c.runs, t("overview.k_data", { n: c.data }), c.runs ? statusEl("succeeded", t("overview.p_designed")) : statusEl("empty", t("overview.p_none"))),
      kpi("#/designs/models", t("overview.k_models"), c.models, null, c.models ? statusEl("ready", t("overview.p_ready")) : statusEl("empty", t("overview.p_none"))),
      kpi("#/lab/jobs", t("overview.k_jobs"), c.running, t("overview.k_queued", { n: c.queued }), c.running ? statusEl("running") : statusEl("empty", t("overview.p_idle"))),
      kpi("#/lab/jobs", t("overview.k_failed"), c.failed, null, c.failed ? statusEl("failed") : statusEl("succeeded", t("overview.p_none_failed"))),
      kpi("#/connect", t("overview.k_mcp"), o.mcp.running ? t("ai.running") : t("ai.stopped"), o.mcp.running ? o.mcp.local_url : null,
        o.mcp.running ? statusEl("active", t("ai.running")) : statusEl("offline", t("ai.stopped"))),
      kpi("#/connect", t("overview.k_clients"), activeClients + " / " + CLIENTS.length, t("overview.k_clients_sub", { n: o.clients.filter((x) => x.registered).length }),
        activeClients ? statusEl("active", t("client.state.active")) : statusEl("not_configured", t("client.state.not_configured"))));
    const active = o.jobs.filter((j) => busy(j.status));
    jobsBox.replaceChildren(active.length ? h("div", { class: "list" }, active.map((j) => jobItem(j))) :
      h("div", {}, h("p", { class: "hint", style: "margin:0 0 10px" }, t("overview.no_active")),
        o.jobs.length ? h("div", { class: "list" }, o.jobs.slice(0, 4).map((j) => jobItem(j))) : ctaLink("#/start/new", t("runs.new"), true)));
    runsBox.replaceChildren(o.runs.length ? table([{ label: t("runs.col.run") }, { label: t("runs.col.top1") }, { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 }],
      o.runs.map((r) => clickRow("#/designs/run/" + encodeURIComponent(r.name),
        h("td", {}, rowLink("#/designs/run/" + encodeURIComponent(r.name), r.name), h("span", { class: "sub" }, r.task || "")), h("td", { class: "mono", style: "font-size:12px" }, r.top1),
        h("td", { class: "r num" }, fmt(r.val)), h("td", { class: "r num" }, fmt(r.test))))) : empty(t("runs.empty"), ctaLink("#/start/new", t("runs.new"), true), ctaLink("#/files", t("overview.add_data"))));
    clientsBox.replaceChildren(...o.clients.map((x) => h("a", { class: "kpi", href: "#/connect" },
      h("div", { class: "row", style: "justify-content:space-between" }, h("span", { style: "font-weight:500" }, x.title), clientState(x.state)),
      h("div", { class: "s", style: "margin-top:6px" }, x.last_seen ? t("ai.last_seen", { t: ago(x.last_seen) }) : x.program ? t("ai.installed") : t("ai.not_installed")))));
    callsBox.replaceChildren(o.calls.length ? callsTable(o.calls) : o.mcp.running ? h("p", { class: "hint" }, t("ai.no_calls")) : empty(t("overview.mcp_off"), ctaLink("#/connect", t("overview.connect_ai"), true)));
  }
  await load();
  every(4000, () => { if (S.view === "start") load().catch(() => {}); });
}
