import { api, tool } from "../api.js";
import { LAB_COLORS, curvesChart } from "../charts.js";
import { act, ctaLink, empty, head, modal, startWithConsent, table, toast } from "../components.js";
import { DATA_EXT, S, busy, duration, everyWhenBusy, ext, fmt, h, isTable, put, statusEl, store, t, when } from "../core.js";
import { csvColumns, guessTarget } from "../forms.js";
import { viewerBox } from "../viewer.js";
import { colabCard } from "./lab_colab.js";
import { sweepsCard } from "./lab_sweeps.js";

export async function viewLab(main, _rest, params) {
  const st = { id: params.id || null, filter: store("lab_filter") || "all", trials: [], picked: new Set(), compare: false, offset: 0, rows: [], report: "" };
  const list = h("div", { class: "list" });
  const detail = h("div", { class: "grow card" });
  const filters = h("div", { class: "tabs" });
  let pictures = { id: null, box: null };  // of the trial that is shown: kept while the page draws itself again
  const cmpBtn = h("button", { type: "button", onclick: () => { st.compare = true; drawDetail(); } });
  const FIN = ["succeeded", "failed", "cancelled", "lost"];
  const test = (x) => ((x.final || {}).test || {}).score;
  function drawFilters() {
    put(filters, ...["all", "active", "succeeded", "failed"].map((f) => h("button", { type: "button", class: f === st.filter ? "on" : "",
      onclick: () => { st.filter = f; store("lab_filter", f); drawFilters(); drawList(); } }, t("lab.filter." + f))));
  }
  function drawList() {
    const keep = (x) => st.filter === "all" || (st.filter === "active" && busy(x.status)) || (st.filter === "succeeded" && x.status === "succeeded") || (st.filter === "failed" && (x.status === "failed" || x.status === "lost"));
    const shown = st.trials.filter(keep);
    cmpBtn.textContent = t("lab.compare", { n: st.picked.size });
    cmpBtn.disabled = st.picked.size < 2;
    put(list, ...(shown.length ? shown.map((x) => h("div", { class: "item u-gap-8px" + (x.id === st.id && !st.compare ? " on" : "") },
      h("input", { type: "checkbox", "aria-label": t("lab.compare", { n: "" }), checked: st.picked.has(x.id),
        onchange: (e) => { if (e.target.checked) st.picked.add(x.id); else st.picked.delete(x.id); drawList(); } }),
      h("button", { type: "button", class: "item u-flex-1-min-width-0", onclick: () => { st.id = x.id; st.compare = false; st.offset = 0; st.rows = []; history.replaceState(null, "", "#/toolbox/trials?id=" + encodeURIComponent(x.id)); drawList(); drawDetail(); } },
        h("span", { class: "two" }, h("span", { class: "mono", title: x.title }, x.title),
          h("span", { class: "meta" }, x.id + " · " + (x.epochs_done || 0) + " " + t("lab.k_epochs").toLowerCase() + (x.best_val !== null && x.best_val !== undefined ? " · " + fmt(x.best_val) : ""))),
        statusEl(x.status)))) : [empty(t("lab.empty"), ctaLink("#/results/models", t("lab.pick_network"), true))]));
  }
  function picturesOf(x) {
    if (pictures.id !== x.id) pictures = { id: x.id, box: viewerBox("trial/" + x.id) };
    return pictures.box.of(x.status + x.epochs_done);
  }
  async function control(action, extra) {
    return tool("dlnet_trial_control", { trial: st.id, action, ...(extra || {}) });
  }
  async function drawDetail() {
    if (st.compare) return drawCompare();
    if (!st.id) { put(detail, h("p", { class: "hint" }, t("lab.pick"))); return; }
    const id = st.id;
    const x = await tool("dlnet_trial", { trial: id });
    if (id !== st.id || st.compare) return;
    const m = await tool("dlnet_trial_curve", { trial: id, offset: st.offset });
    if (id !== st.id) return;
    st.rows = st.offset && m.offset >= st.offset ? st.rows.concat(m.rows) : m.rows;
    st.offset = m.offset;
    if (!busy(x.status) && (!st.report || st.reportId !== id || st.reportFor !== x.status + x.epochs_done)) {
      st.report = (await tool("dlnet_trial_report", { trial: id })).report;
      st.reportId = id;
      st.reportFor = x.status + x.epochs_done;
    } else if (busy(x.status)) st.report = "";
    const hp = x.hparams || {}, se = x.searched || {};
    const rowsHp = [["lr", t("lab.lr")], ["wd", t("lab.wd")], ["batch", t("lab.batch")], ["epochs", t("lab.k_epochs")]].map(([k, lab]) =>
      h("tr", {}, h("td", {}, lab), h("td", { class: "r num" }, hp[k] !== undefined ? String(hp[k]) : h("span", { class: "hint" }, t("lab.hp.default"))), h("td", { class: "r num" }, se[k] !== undefined && se[k] !== null ? String(se[k]) : "—")));
    for (const k of ["seed", "device", "amp", "target"]) if (hp[k] !== undefined) rowsHp.push(h("tr", {}, h("td", {}, k), h("td", { class: "r num" }, String(hp[k])), h("td", {}, "")));
    const fin = FIN.includes(x.status);
    const kpi = (k, v) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v));
    put(detail, ...[
      h("div", { class: "head u-margin-bottom-12px" },
        h("div", { class: "u-min-width-0" }, h("h3", { class: "u-overflow-wrap-anywhere" }, x.title),
          h("div", { class: "row u-font-size-12px-color-var-muted" }, statusEl(x.status), h("span", { class: "mono" }, x.id), "·", when(x.created), x.error ? h("span", { class: "bad" }, "· " + x.error) : null)),
        h("div", { class: "row" },
          busy(x.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await control("cancel"); toast(t("run.cancelled")); drawDetail(); }) }, t("lab.stop")) : null,
          fin && x.files.includes("last.pt") ? h("button", { type: "button", onclick: act(async () => { await control("resume"); drawDetail(); }) }, t("lab.resume")) : null,
          h("button", { type: "button", onclick: act(async () => { const c = await startWithConsent("dlnet_trial_control", { trial: st.id, action: "clone" }); if (!c) return; st.id = c.id; st.offset = 0; st.rows = []; await load(); drawDetail(); }) }, t("lab.clone")),
          x.weights && fin ? h("button", { type: "button", onclick: act(async () => { await control("promote"); toast(t("lab.promoted")); }) }, t("lab.promote")) : null,
          fin ? h("button", { type: "button", class: "danger", onclick: act(async () => { if (!confirm(t("lab.confirm_delete"))) return; await control("delete"); st.id = null; history.replaceState(null, "", "#/toolbox/trials"); await load(); drawDetail(); }) }, t("lab.delete")) : null)),
      h("div", { class: "kpis u-margin-bottom-16px" }, kpi(t("lab.k_epochs"), String(x.epochs_done) + (se.epochs ? " / " + (hp.epochs || se.epochs) : "")), kpi(t("lab.k_best"), fmt(x.best_val)), kpi(t("lab.k_test"), fmt(((x.final || {}).test || {}).score)), kpi(t("lab.k_time"), duration(x.seconds))),
      h("h2", {}, t("lab.curves")),
      h("div", { class: "cols2 u-grid-template-columns-repeat-auto-fit-minmax-280px-1fr" }, curvesChart([{ rows: st.rows, color: LAB_COLORS[1] }], "train_loss", t("lab.loss")), curvesChart([{ rows: st.rows, color: LAB_COLORS[2] }], "val", t("lab.val"))),
      h("h2", {}, t("lab.hparams")),
      table([{ label: "" }, { label: t("lab.hp.used"), r: 1 }, { label: t("lab.hp.searched"), r: 1 }], rowsHp),
      h("p", { class: "hint" }, t("lab.package") + ": ", h("a", { href: "#/results/model/" + encodeURIComponent(x.package) }, x.package), " · " + t("lab.data") + ": ", h("span", { class: "mono" }, x.data), " · " + t("lab.backend") + ": " + (x.host || x.backend) + (x.colab_units !== null && x.colab_units !== undefined ? " · " + t("colab.units_used", { n: x.colab_units }) : "") + " · " + t("lab.files") + ": " + x.files.join(", ")),
      x.job_id ? h("p", {}, h("a", { href: "#/toolbox/jobs?id=" + encodeURIComponent(x.job_id) }, t("lab.open_job"))) : null,
      /^https?:\/\//.test(x.mlflow_url || "") ? h("p", {}, h("a", { href: x.mlflow_url, target: "_blank", rel: "noopener noreferrer" }, t("lab.open_mlflow"))) : null,
      fin ? picturesOf(x) : null,
      st.report ? h("details", { open: true }, h("summary", { class: "hint" }, t("lab.report")), h("pre", { class: "code u-white-space-pre-wrap" }, st.report)) : null].filter(Boolean));
  }
  async function drawCompare() {
    const ids = [...st.picked];
    const c = await tool("dlnet_trial_compare", { trials: ids });
    const series = c.trials.map((x, i) => ({ rows: x.curve, color: LAB_COLORS[i % LAB_COLORS.length] }));
    put(detail, 
      h("div", { class: "head u-margin-bottom-12px" }, h("h3", {}, t("lab.cmp_title")), h("button", { type: "button", onclick: () => { st.compare = false; drawList(); drawDetail(); } }, t("lab.cmp_back"))),
      curvesChart(series, "val", t("lab.cmp_curves")),
      h("div", { class: "row u-margin-8px-0" }, c.trials.map((x, i) => h("span", { class: "chip swatch-" + (i % LAB_COLORS.length) }, x.id))),
      table([{ label: t("lab.col.trial") }, { label: t("lab.col.network") }, { label: "lr", r: 1 }, { label: "wd", r: 1 }, { label: "batch", r: 1 }, { label: t("lab.k_epochs"), r: 1 }, { label: t("lab.col.val"), r: 1 }, { label: t("lab.col.test"), r: 1 }, { label: t("lab.col.time"), r: 1 }],
        c.trials.map((x) => { const hp = x.hparams || {}, se = x.searched || {}; const v = (k) => (hp[k] !== undefined ? hp[k] : se[k]);
          return h("tr", {}, h("td", { class: "mono" }, x.id, x.id === c.best ? h("span", { class: "sub" }, t("lab.cmp_best")) : null), h("td", {}, x.package.split("/").pop()),
            h("td", { class: "r num" }, v("lr") ?? "—"), h("td", { class: "r num" }, v("wd") ?? "—"), h("td", { class: "r num" }, v("batch") ?? "—"), h("td", { class: "r num" }, v("epochs") ?? "—"),
            h("td", { class: "r num" }, fmt(x.best_val)), h("td", { class: "r num" }, fmt(test(x))), h("td", { class: "r num" }, duration(x.seconds))); })));
  }
  async function newDialog() {
    const models = (await api("GET", "/api/models")).models.filter((m) => m.package);
    if (!models.length) { toast(t("lab.no_models")); return; }
    const files = (await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 })).entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    if (!files.length) { toast(t("files.empty")); return; }
    const cd = cc.data || {};
    const o = { package: models[0].package, data: files[0].path, target: "", epochs: "", seed: "", lr: "", wd: "", batch: "", device: "auto", amp: "auto", promote: false, backend: "local", gpu: "T4" };
    const colabReady = cd.installed && cd.logged_in;
    const colabNote = h("p", { class: "hint", hidden: true }, t("colab.privacy"));
    const deviceRow = h("div", { class: "row" });
    const drawBackend = () => {
      colabNote.hidden = o.backend !== "colab";
      put(deviceRow, o.backend === "colab" ?
        h("label", { class: "field" }, h("span", {}, t("colab.gpu")), h("select", { onchange: (e) => { o.gpu = e.target.value; } }, [...(cd.gpus || ["T4"]), "cpu"].map((d) => h("option", { value: d, selected: d === o.gpu ? "selected" : null }, d)))) :
        h("label", { class: "field" }, h("span", {}, t("models.device")), h("select", { onchange: (e) => { o.device = e.target.value; } }, ["auto", "cpu", "cuda", "mps"].map((d) => h("option", { value: d }, d)))),
        h("label", { class: "field" }, h("span", {}, t("lab.amp")), h("select", { onchange: (e) => { o.amp = e.target.value; } }, ["auto", "off", "bf16", "fp16"].map((d) => h("option", { value: d }, d)))));
    };
    const targetBox = h("div");
    async function drawTarget() {
      o.target = "";
      if (!isTable(o.data)) { targetBox.replaceChildren(); return; }
      try {
        const cols = await csvColumns(o.data);
        o.target = guessTarget(cols);
        put(targetBox, h("label", { class: "field" }, h("span", {}, t("new.target")),
          h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
      } catch (e) { put(targetBox, h("p", { class: "bad" }, e.message)); }
    }
    const num = (k, lab, step) => h("label", { class: "field" }, h("span", {}, t(lab)), h("input", { type: "number", step: step || "any", min: 0, class: "w-120", oninput: (e) => { o[k] = e.target.value; } }));
    const close = modal(h("h3", {}, t("lab.new_title")),
      h("label", { class: "field" }, h("span", {}, t("lab.network")), h("select", { onchange: (e) => { o.package = e.target.value; } }, models.map((m) => h("option", { value: m.package }, m.package + (m.trained ? " ✓" : ""))))),
      h("label", { class: "field" }, h("span", {}, t("lab.dataset")), h("select", { onchange: (e) => { o.data = e.target.value; drawTarget(); } }, files.map((f) => h("option", { value: f.path }, f.path)))),
      targetBox,
      h("div", { class: "row" }, num("epochs", "models.epochs", 1), num("seed", "models.seed", 1), num("batch", "lab.batch", 1)),
      h("div", { class: "row" }, num("lr", "lab.lr"), num("wd", "lab.wd")),
      h("label", { class: "field" }, h("span", {}, t("colab.where")),
        h("select", { onchange: (e) => { o.backend = e.target.value; drawBackend(); } }, h("option", { value: "local" }, t("colab.local")), h("option", { value: "colab", disabled: colabReady ? null : "disabled" }, t("colab.colab") + (colabReady ? "" : " (" + t("colab.login_first") + ")")))),
      deviceRow, colabNote,
      h("label", { class: "row u-margin-8px-0" }, h("input", { type: "checkbox", onchange: (e) => { o.promote = e.target.checked; } }), t("lab.promote_opt")),
      h("div", { class: "row u-margin-top-14px-justify-content-flex-end" },
        h("button", { type: "button", class: "primary", onclick: act(async () => {
          const a = { package: o.package, data: o.data, promote: o.promote };
          for (const k of ["target", "epochs", "seed", "lr", "wd", "batch"]) if (o[k] !== "") a[k] = ["target"].includes(k) ? o[k] : Number(o[k]);
          if (o.backend === "local" && o.device !== "auto") a.device = o.device;
          if (o.amp !== "auto") a.amp = o.amp;
          if (o.backend === "colab") { a.backend = "colab"; a.gpu = o.gpu; }
          const r = await startWithConsent("dlnet_train", { ...a, wait: 0 });
          if (!r) return;  // nothing was uploaded or started: the form stays
          close();
          toast(t("lab.started"));
          if (r.trial) { st.id = r.trial; st.compare = false; st.offset = 0; st.rows = []; }
          await load();
          drawDetail();
        }) }, t("lab.start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
    drawTarget();
    drawBackend();
  }
  async function load() {
    st.trials = (await tool("dlnet_trials", { limit: 200 })).trials;
    for (const id of [...st.picked]) if (!st.trials.some((x) => x.id === id)) st.picked.delete(id);
    if (!st.id && st.trials.length) st.id = (st.trials.find((x) => busy(x.status)) || st.trials[0]).id;
    drawList();
  }
  const cc = colabCard();
  const sc = sweepsCard(() => cc.data);
  put(main, head(t("lab.title"), t("lab.lead"), h("button", { type: "button", class: "primary", onclick: act(newDialog) }, t("lab.new")), cmpBtn), cc.el, sc.el,
    h("div", { class: "split" }, h("div", { class: "side" }, filters, h("div", { class: "card u-padding-6px-max-height-70vh-overflow-auto" }, list), h("p", { class: "hint" }, t("lab.compare_hint"))), detail));
  drawFilters();
  await load();
  cc.refresh().catch((e) => toast(e.message));
  sc.refresh().catch((e) => toast(e.message));
  await drawDetail();
  let tick = 0;
  everyWhenBusy(2000, async () => {
    if (S.view !== "toolbox/trials") return;
    try {
      await load();
      if (!st.compare) await drawDetail();
      const lg = (cc.data || {}).login || {};
      if (tick % 2 === 0) await sc.refresh();
      if (++tick % 10 === 0 || ["starting", "url", "checking"].includes(lg.state)) await cc.refresh();
    } catch (e) { /* next tick */ }
  }, () => st.trials.some((x) => busy(x.status)));
}
