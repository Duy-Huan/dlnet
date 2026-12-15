import { api, tool } from "../api.js";
import { act, head, kv, table, toast } from "../components.js";
import { bytes, h, reload, t } from "../core.js";

export async function viewSystem(main) {
  const gpuBox = h("div", { class: "card" }, h("p", { class: "hint" }, t("files.detecting")));
  const runEnv = (values) => act(async () => { const r = await api("POST", "/api/command", { command: "env", values }); location.hash = "#/lab/jobs?id=" + encodeURIComponent(r.job_id); });
  tool("dlnet_env", { action: "status" }).then((e) => {
    const sc = e.scan, tc = e.torch || {};
    gpuBox.replaceChildren(
      sc.gpus.length ? h("div", { class: "list" }, sc.gpus.map((g) => h("div", { class: "item" }, h("span", { class: "two" }, h("span", { class: "mono" }, "GPU " + g.index + " · " + g.name),
        h("span", { class: "meta" }, g.memory_mb ? bytes(g.memory_mb * 1048576) + " · driver " + g.driver : ""))))) : h("p", { class: "hint" }, t("system.no_gpu")),
      h("div", { class: "grid3 sunken", style: "margin:12px 0" }, kv(t("system.torch_seen"), (tc.version || tc.error || "—") + " (" + (e.build || "—") + ")"),
        kv(t("system.torch_dev"), (tc.devices || []).join(", ") || "CPU"), kv(t("system.plan"), e.plan.wheel), kv(t("system.env_ready"), e.ready ? t("common.yes") : t("common.no"))),
      h("p", { class: "hint" }, e.plan.reason + " · " + e.env_dir),
      h("div", { class: "row" },
        h("button", { type: "button", class: "primary", onclick: runEnv({ action: "setup" }) }, t("system.env_setup")),
        h("button", { type: "button", onclick: runEnv({ action: "setup", dry_run: true }) }, t("system.env_dry")),
        h("button", { type: "button", onclick: () => reload() }, t("system.env_scan"))),
      h("p", { class: "hint" }, t("system.env_note")));
  }).catch((err) => gpuBox.replaceChildren(h("p", { class: "bad" }, err.message)));
  const infoBox = h("div", { class: "grid3 sunken" }, h("p", { class: "hint" }, t("files.detecting")));
  const zooBody = h("tbody");
  const kindSel = h("select", { "aria-label": t("system.kind"), onchange: () => loadZoo() }, h("option", { value: "" }, t("system.all_kinds")),
    ["vec", "seq", "ser", "map", "vol", "graph", "ids"].map((k) => h("option", { value: k }, k)));
  const q = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: () => drawZoo() });
  let ops = [];
  function drawZoo() {
    const s = q.value.trim().toLowerCase();
    const rows = ops.filter((o) => !s || JSON.stringify(o).toLowerCase().includes(s)).slice(0, 400);
    zooBody.replaceChildren(...rows.map((o) => h("tr", {}, h("td", { class: "mono", style: "font-size:12px" }, o.op || o.name),
      h("td", { style: "font-size:12px" }, (o.kinds || o.kind || []).toString()), h("td", { style: "font-size:12px" }, (o.tags || []).join(", ")),
      h("td", { class: "muted", style: "font-size:12px" }, o.source || o.paper || ""))));
  }
  async function loadZoo() {
    const r = await tool("dlnet_zoo", kindSel.value ? { kind: kindSel.value } : {});
    const raw = r.ops || r.modules || r.catalogue || r;
    ops = Array.isArray(raw) ? raw : Object.entries(raw).map(([k, v]) => ({ op: k, ...(typeof v === "object" ? v : {}) }));
    drawZoo();
  }
  main.replaceChildren(
    head(t("system.title"), t("system.lead"),
      h("button", { type: "button", class: "primary", onclick: act(async () => { const r = await api("POST", "/api/command", { command: "selfcheck", values: {} }); location.hash = "#/lab/jobs?id=" + encodeURIComponent(r.job_id); }) }, t("system.selfcheck"))),
    infoBox,
    h("section", {}, h("h2", {}, t("system.gpu")), gpuBox),
    h("section", {}, h("div", { class: "head", style: "margin-bottom:10px" }, h("h2", { style: "margin:0" }, t("system.zoo")), h("div", { class: "row" }, q, kindSel)),
      table([{ label: t("system.col.op") }, { label: t("system.col.kinds") }, { label: t("system.col.tags") }, { label: t("system.col.source") }], zooBody, 640)));
  tool("dlnet_info", {}).then((i) => {
    const dev = i.device || {};
    infoBox.replaceChildren(kv("DLNet", i.dlnet), kv("PyTorch", i.torch),
      kv(t("system.device"), dev.cuda ? "CUDA · " + dev.gpu : dev.mps ? "Apple MPS" : "CPU"), kv(t("system.threads"), dev.cpu_threads),
      kv(t("system.modules"), (i.zoo || {}).modules));
  }).catch((e) => infoBox.replaceChildren(h("p", { class: "bad" }, e.message)));
  loadZoo().catch((e) => toast(e.message));
}
