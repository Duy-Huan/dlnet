import { api, fileUrl } from "../api.js";
import { act, copy, ctaLink, empty, head, toast } from "../components.js";
import { S, ago, busy, bytes, commandText, duration, every, h, oneLine, statusEl, statusText, store, t, when } from "../core.js";

export async function viewJobs(main, _rest, params) {
  const st = { id: params.id || null, filter: store("jobs_filter") || "all", offset: 0, follow: true, jobs: [] };
  const list = h("div", { class: "list" });
  const detail = h("div", { class: "grow card" });
  const logPre = h("pre", { class: "log", role: "log", "aria-live": "off", tabindex: "0", "aria-label": t("run.log") });
  const live = h("p", { class: "sr-only", role: "status", "aria-live": "polite" });  // announces a job changing state, not every log line
  const filters = h("div", { class: "tabs" });
  logPre.addEventListener("scroll", () => { st.follow = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 8; });
  function drawFilters() {
    filters.replaceChildren(...["all", "active", "failed", "ui", "mcp"].map((f) => h("button", { type: "button", class: f === st.filter ? "on" : "",
      onclick: () => { st.filter = f; store("jobs_filter", f); drawFilters(); drawList(); } }, t("jobs.filter." + f))));
  }
  function drawList() {
    const keep = (j) => st.filter === "all" || (st.filter === "active" && busy(j.status)) || (st.filter === "failed" && (j.status === "failed" || j.status === "lost")) || j.origin === st.filter;
    const shown = st.jobs.filter(keep);
    list.replaceChildren(...(shown.length ? shown.map((j) => h("button", { class: "item" + (j.job_id === st.id ? " on" : ""), type: "button", onclick: () => select(j.job_id) },
      h("span", { class: "two" }, h("span", { class: "mono", title: j.title }, j.title), h("span", { class: "meta" }, t("origin." + j.origin) + " · " + ago(j.created) + (j.run_seconds ? " · " + duration(j.run_seconds) : ""))),
      statusEl(j.status))) : [empty(t("jobs.empty"), ctaLink("#/start/new", t("runs.new"), true), ctaLink("#/lab/commands", t("nav.commands")))]));
  }
  function select(id) {
    st.id = id;
    st.offset = 0;
    st.follow = true;
    logPre.textContent = "";
    history.replaceState(null, "", "#/lab/jobs?id=" + encodeURIComponent(id));
    drawList();
    tick();
  }
  async function tick() {
    if (!st.id) { detail.replaceChildren(h("p", { class: "hint" }, t("jobs.pick"))); return; }
    const r = await api("GET", "/api/job/log?id=" + encodeURIComponent(st.id) + "&offset=" + st.offset);
    const j = r.job;
    if (st.liveFor !== j.job_id) { st.liveFor = j.job_id; st.liveStatus = j.status; }
    else if (st.liveStatus !== j.status) { st.liveStatus = j.status; live.textContent = t("jobs.changed", { title: j.title, status: statusText(j.status) }); }
    if (r.offset < st.offset || st.offset === 0) logPre.textContent = "";
    logPre.append(r.text);
    st.offset = r.offset + new TextEncoder().encode(r.text).length;
    if (st.follow) logPre.scrollTop = logPre.scrollHeight;
    const cmd = commandText(j.argv);
    const headEl = h("div", { class: "head", style: "margin-bottom:12px" },
      h("div", { style: "min-width:0" }, h("h3", { class: "mono", style: "overflow-wrap:anywhere" }, j.title),
        h("div", { class: "row", style: "font-size:12px; color:var(--muted)" }, statusEl(j.status), t("origin." + j.origin), "·", when(j.created),
          j.run_seconds ? "· " + duration(j.run_seconds) : null, j.error ? h("span", { class: "bad" }, "· " + j.error) : null)),
      h("div", { class: "row" },
        j.out ? h("a", { class: "btn", href: j.out.startsWith("runs/") && j.out.split("/").length === 2 ? "#/designs/run/" + encodeURIComponent(j.out.split("/")[1]) : fileUrl(j.out) }, t("jobs.output")) : null,
        h("a", { class: "btn", href: fileUrl(j.log, true) }, t("jobs.download_log")),
        busy(j.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await api("POST", "/api/job/cancel", { id: j.job_id }); toast(t("run.cancelled")); tick(); }) }, t("jobs.cancel")) : null));
    detail.replaceChildren(headEl, cmd ? h("details", { style: "margin-bottom:10px" }, h("summary", { class: "hint" }, t("run.command")),
      h("div", { class: "row", style: "align-items:flex-start; margin-top:8px" }, h("pre", { class: "code", style: "flex:1" }, cmd), h("button", { type: "button", class: "chip", onclick: () => copy(oneLine(cmd)) }, t("common.copy")))) : null,
      logPre, h("p", { class: "hint" }, t("jobs.log_hint", { size: bytes(r.size) })));
  }
  async function load() {
    st.jobs = (await api("GET", "/api/jobs")).jobs;
    if (!st.id && st.jobs.length) st.id = (st.jobs.find((j) => busy(j.status)) || st.jobs[0]).job_id;
    drawList();
  }
  main.replaceChildren(head(t("jobs.title"), t("jobs.lead")), live,
    h("div", { class: "split" }, h("div", { class: "side" }, filters, h("div", { class: "card", style: "padding:6px; max-height:70vh; overflow:auto" }, list)), detail));
  drawFilters();
  await load();
  await tick();
  let n = 0;
  every(1500, async () => {
    if (S.view !== "lab/jobs") return;
    try { if (++n % 3 === 0) await load(); await tick(); } catch (e) { /* next tick */ }
  });
}
