/* Home: ten seconds to the first design. Drop data (or pick a file of the workspace), check the target and the
 * time budget, press Design. Everything else (ground truth, papers, output name, every CLI option) is on the
 * full form, "More options". Below: the examples (a placeholder until the Examples page exists) and the latest runs. */

import { api, tool } from "../api.js";
import { clickRow, ctaLink, empty, rowLink, table, toast, uploadFiles } from "../components.js";
import { DATA_EXT, ext, ago, fmt, h, isTable, put, statusEl, t } from "../core.js";
import { firstRunCard } from "./first_run.js";
import { autoRunName, csvColumns, guessTarget, userFiles } from "../forms.js";

const BUDGETS = ["5m", "10m", "1h", "400ep"];
const RECENT = 5;

export async function viewHome(main, rest, params) {
  const first = await firstRunCard(params || {});
  const files = (await userFiles()).filter((e) => DATA_EXT.includes(ext(e.path)));
  const st = { data: files[0] ? files[0].path : "", target: "", cols: [], budget: "10m", busy: false };
  const errBox = h("div", { class: "alert bad", role: "alert", hidden: true });
  const dataSel = h("select", { id: "home-data", "aria-label": t("home.data"), onchange: (e) => { st.data = e.target.value; drawData(); detect(); } });
  const targetSel = h("select", { id: "home-target", "aria-label": t("home.target"), onchange: (e) => { st.target = e.target.value; } });
  const budgetSel = h("select", { id: "home-budget", "aria-label": t("home.budget"), onchange: (e) => { st.budget = e.target.value; } },
    BUDGETS.map((b) => h("option", { value: b, selected: b === st.budget ? "selected" : null }, t("new.preset." + { "5m": "quick", "10m": "balanced", "1h": "thorough", "400ep": "repro" }[b]) + " · " + b)));
  const dataField = h("label", { class: "field" }, h("span", {}, t("home.data")), dataSel);
  const targetField = h("label", { class: "field", hidden: true }, h("span", {}, t("home.target")), targetSel);
  const hint = h("p", { class: "hint" });
  const go = h("button", { type: "button", class: "primary", onclick: () => design() }, t("home.design"));
  const more = h("a", { class: "plain-link", href: "#/home/new" }, t("home.more"));
  const picker = h("input", { type: "file", multiple: true, hidden: true, "aria-label": t("home.choose"), onchange: () => take(picker.files) });
  const drop = h("div", { class: "drop", id: "home-drop" }, h("p", { class: "big" }, t("home.drop")), h("p", { class: "hint" }, t("home.drop_kinds")),
    h("button", { type: "button", onclick: () => picker.click() }, t("home.choose")), picker);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files); });

  function drawData() {
    dataField.hidden = !files.length;
    put(dataSel, files.map((f) => h("option", { value: f.path, selected: f.path === st.data ? "selected" : null }, f.path)));
    more.href = "#/home/new" + (st.data ? "?data=" + encodeURIComponent(st.data) : "");
    go.textContent = ext(st.data) === ".mat" ? t("task.home_open") : t("home.design");
    go.disabled = !st.data || st.busy;
  }
  async function take(list) {
    const done = await uploadFiles([...list]);
    const data = (done || []).find((p) => DATA_EXT.includes(ext(p)));
    if (!data) return;
    if (!files.some((f) => f.path === data)) files.unshift({ path: data, type: "file" });
    st.data = data;
    drawData();
    detect();
  }
  let seq = 0;
  async function detect() {
    const mine = ++seq;
    st.target = "";
    st.cols = [];
    targetField.hidden = true;
    hint.textContent = ext(st.data) === ".mat" ? t("task.home_hint") : "";
    if (!isTable(st.data)) return;
    try {
      const cols = await csvColumns(st.data);
      if (mine !== seq) return;
      st.cols = cols;
      st.target = guessTarget(cols);
      put(targetSel, cols.map((c) => h("option", { value: c, selected: c === st.target ? "selected" : null }, c)));
      targetField.hidden = false;
    } catch (e) { if (mine === seq) hint.textContent = e.message; }
  }
  async function design() {
    if (ext(st.data) === ".mat") { location.hash = "#/home/new?data=" + encodeURIComponent(st.data); return; }  // a scene can be used for several things
    st.busy = true;
    errBox.hidden = true;
    drawData();
    try {
      const args = { data: st.data, budget: st.budget, topk: 3, name: autoRunName(st.data) };
      if (st.target) args.target = st.target;
      const job = await tool("dlnet_design", args);
      toast(t("new.started"));
      location.hash = job.job_id ? "#/toolbox/jobs?id=" + encodeURIComponent(job.job_id) : "#/results";
    } catch (e) {
      put(errBox, h("strong", {}, t("new.start_failed")), " ", e.message);
      errBox.hidden = false;
    } finally { st.busy = false; drawData(); }
  }
  const recent = h("div");
  put(main, h("div", { class: "home" },
    first,
    h("h1", {}, t("home.title")), h("p", { class: "lead" }, t("home.lead")),
    drop,
    h("div", { class: "design-row" }, dataField, targetField, h("label", { class: "field" }, h("span", {}, t("home.budget")), budgetSel), h("span", { class: "spacer" }),
      more, go),
    hint, errBox,
    h("section", {}, h("h2", {}, t("home.examples")), empty(t("home.examples_soon"), ctaLink("#/examples", t("home.all_examples")))),
    h("section", {}, h("h2", {}, t("home.continue")), recent,
      h("div", { class: "row gap-top-sm" }, ctaLink("#/examples", t("home.all_examples")), ctaLink("#/projects", t("home.open_project"))))));
  drawData();
  detect();
  const runs = ((await api("GET", "/api/runs")).runs || []).slice(0, RECENT);
  put(recent, runs.length ? table([{ label: t("runs.col.run") }, { label: t("runs.col.top1") }, { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.when") }, { label: t("runs.col.status"), r: 1 }],
    runs.map((r) => clickRow("#/results/run/" + encodeURIComponent(r.name), h("td", {}, rowLink("#/results/run/" + encodeURIComponent(r.name), r.name)),
      h("td", { class: "mono small" }, r.top1 || "—"), h("td", { class: "r num" }, fmt(r.val)), h("td", { class: "muted" }, ago(r.modified)), h("td", { class: "r" }, statusEl(r.status)))), 560)
    : empty(t("home.no_runs")));
}
