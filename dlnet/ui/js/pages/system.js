import { api, tool } from "../api.js";
import { act, checkView, copy, head, kv, table, toast } from "../components.js";
import { reopenFirstRun } from "./first_run.js";
import { bytes, h, put, reload, statusEl, t } from "../core.js";

/** "Check for updates": asks the server only when pressed (the server runs `dlnet update --check --json`). */
function updateCard() {
  const out = h("div", { "aria-live": "polite" });
  const btn = h("button", { type: "button", onclick: act(async () => {
    btn.disabled = true;
    put(out, h("p", { class: "hint" }, t("update.checking")));
    try {
      const r = await api("POST", "/api/update/check", {});
      if (!r.available) { put(out, h("p", { class: "hint" }, t("update.unavailable", { message: r.message }))); return; }
      put(out, h("div", { class: "grid3 sunken" }, kv(t("update.current"), r.current), kv(t("update.latest"), r.latest), kv(t("update.kind"), r.kind)),
        h("p", { class: r.newer ? "warn" : "good" }, r.newer ? t("update.newer") : t("update.uptodate")),
        r.newer && r.command ? h("div", { class: "row top" }, h("pre", { class: "code grow-1" }, r.command),
          h("button", { type: "button", onclick: () => copy(r.command) }, t("common.copy"))) : null);
    } finally { btn.disabled = false; }
  }) }, t("update.check"));
  return h("section", {}, h("h2", {}, t("update.title")), h("p", { class: "hint" }, t("update.hint")), h("div", { class: "row gap-bottom" }, btn), out);
}

/** The health check (what works on this computer and what to fix); it moved here from the old Start page. */
function doctorCard() {
  const box = h("div", { class: "list" });
  const tone = { ok: "ready", warn: "stale", fail: "failed" };
  async function load(offline) {
    const r = await api("GET", "/api/doctor" + (offline ? "?offline=1" : ""));
    put(box, ...r.checks.map((c) => [c, checkView(c)]).map(([c, v]) => h("div", { class: "row" }, v.missing ? statusEl("empty", t("doctor.not_installed")) : statusEl(tone[c.status], c.status), h("span", { class: "u-font-weight-500" }, c.name),
      h("span", { class: "sub" }, v.detail), c.fix ? h("span", { class: "hint" }, v.missing ? t("doctor.optional_fix", { fix: c.fix }) : t("doctor.fix", { fix: c.fix })) : null)));
  }
  load(true).catch((e) => put(box, h("p", { class: "bad" }, e.message)));
  return h("section", { class: "card" }, h("h2", {}, t("doctor.title")), h("p", { class: "hint" }, t("doctor.lead")), box,
    h("p", { class: "hint" }, t("doctor.sample"), " ", h("a", { href: "#/home?firstrun=1", onclick: () => reopenFirstRun() }, t("doctor.first_run"))),
    h("button", { class: "btn", type: "button", onclick: act(() => load(false)) }, t("doctor.update_btn")));
}

export async function viewSystem(main) {
  const gpuBox = h("div", { class: "card" }, h("p", { class: "hint" }, t("files.detecting")));
  const runEnv = (values) => act(async () => { const r = await api("POST", "/api/command", { command: "env", values }); location.hash = "#/toolbox/jobs?id=" + encodeURIComponent(r.job_id); });
  tool("dlnet_env", { action: "status" }).then((e) => {
    const sc = e.scan, tc = e.torch || {};
    put(gpuBox, 
      sc.gpus.length ? h("div", { class: "list" }, sc.gpus.map((g) => h("div", { class: "item" }, h("span", { class: "two" }, h("span", { class: "mono" }, "GPU " + g.index + " · " + g.name),
        h("span", { class: "meta" }, g.memory_mb ? bytes(g.memory_mb * 1048576) + " · driver " + g.driver : ""))))) : h("p", { class: "hint" }, t("system.no_gpu")),
      h("div", { class: "grid3 sunken u-margin-12px-0" }, kv(t("system.torch_seen"), (tc.version || tc.error || "—") + " (" + (e.build || "—") + ")"),
        kv(t("system.torch_dev"), (tc.devices || []).join(", ") || "CPU"), kv(t("system.plan"), e.plan.wheel), kv(t("system.env_ready"), e.ready ? t("common.yes") : t("common.no"))),
      h("p", { class: "hint" }, e.plan.reason + " · " + e.env_dir),
      h("div", { class: "row" },
        h("button", { type: "button", class: "primary", onclick: runEnv({ action: "setup" }) }, t("system.env_setup")),
        h("button", { type: "button", onclick: runEnv({ action: "setup", dry_run: true }) }, t("system.env_dry")),
        h("button", { type: "button", onclick: () => reload() }, t("system.env_scan"))),
      h("p", { class: "hint" }, t("system.env_note")));
  }).catch((err) => put(gpuBox, h("p", { class: "bad" }, err.message)));
  const infoBox = h("div", { class: "grid3 sunken" }, h("p", { class: "hint" }, t("files.detecting")));
  const zooBody = h("tbody");
  const kindSel = h("select", { "aria-label": t("system.kind"), onchange: () => loadZoo() }, h("option", { value: "" }, t("system.all_kinds")),
    ["vec", "seq", "ser", "map", "vol", "graph", "ids"].map((k) => h("option", { value: k }, k)));
  const q = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: () => drawZoo() });
  let ops = [];
  function drawZoo() {
    const s = q.value.trim().toLowerCase();
    const rows = ops.filter((o) => !s || JSON.stringify(o).toLowerCase().includes(s)).slice(0, 400);
    put(zooBody, ...rows.map((o) => h("tr", {}, h("td", { class: "mono u-font-size-12px" }, o.op || o.name),
      h("td", { class: "u-font-size-12px" }, (o.kinds || o.kind || []).toString()), h("td", { class: "u-font-size-12px" }, (o.tags || []).join(", ")),
      h("td", { class: "muted u-font-size-12px" }, o.source || o.paper || ""))));
  }
  async function loadZoo() {
    const r = await tool("dlnet_zoo", kindSel.value ? { kind: kindSel.value } : {});
    const raw = r.ops || r.modules || r.catalogue || r;
    ops = Array.isArray(raw) ? raw : Object.entries(raw).map(([k, v]) => ({ op: k, ...(typeof v === "object" ? v : {}) }));
    drawZoo();
  }
  put(main, 
    head(t("system.title"), t("system.lead"),
      h("button", { type: "button", class: "primary", onclick: act(async () => { const r = await api("POST", "/api/command", { command: "selfcheck", values: {} }); location.hash = "#/toolbox/jobs?id=" + encodeURIComponent(r.job_id); }) }, t("system.selfcheck"))),
    doctorCard(), infoBox, updateCard(),
    h("section", {}, h("h2", {}, t("system.gpu")), gpuBox),
    h("section", {}, h("div", { class: "head u-margin-bottom-10px" }, h("h2", { class: "u-margin-0" }, t("system.zoo")), h("div", { class: "row" }, q, kindSel)),
      table([{ label: t("system.col.op") }, { label: t("system.col.kinds") }, { label: t("system.col.tags") }, { label: t("system.col.source") }], zooBody, 640)));
  tool("dlnet_info", {}).then((i) => {
    const dev = i.device || {};
    put(infoBox, kv("DLNet", i.dlnet), kv("PyTorch", i.torch),
      kv(t("system.device"), dev.cuda ? "CUDA · " + dev.gpu : dev.mps ? "Apple MPS" : "CPU"), kv(t("system.threads"), dev.cpu_threads),
      kv(t("system.modules"), (i.zoo || {}).modules));
  }).catch((e) => put(infoBox, h("p", { class: "bad" }, e.message)));
  loadZoo().catch((e) => toast(e.message));
}
