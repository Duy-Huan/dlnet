import { api, fileUrl, tool } from "../api.js";
import { act, copy, crumbs, head, importFromComputer, kv, modal, toast } from "../components.js";
import { DATA_EXT, bytes, count, ext, fmt, h, t } from "../core.js";
import { csvColumns, guessTarget } from "../forms.js";

export async function viewModel(main, path) {
  const pkg = "runs/" + path;
  const [run, name] = path.split("/");
  const info = await tool("dlnet_package", { package: pkg });
  const files = (await tool("dlnet_files", { folder: pkg, depth: 1, limit: 100 })).entries.filter((e) => e.type === "file");
  const has = (f) => files.some((e) => e.path.endsWith("/" + f));
  const out = h("div");
  const cfg = info.config || {};
  const row = ((await api("GET", "/api/models")).models || []).find((r) => r.package === pkg) || {};
  async function job(toolName, args) {
    const j = await tool(toolName, { ...args, wait: 0 });
    toast(t("models.job_started"));
    location.hash = "#/lab/jobs?id=" + encodeURIComponent(j.job_id);
  }
  async function dataPicker(title, onPick) {
    const r = await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 });
    const list = r.entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    const close = modal(h("h3", {}, title), h("p", { class: "hint", style: "margin-bottom:12px" }, t("models.pick_data_hint")),
      list.length ? h("div", { class: "list" }, list.map((e) => h("button", { class: "item", type: "button", onclick: () => { close(); onPick(e.path); } },
        h("span", { class: "mono" }, e.path), h("span", { class: "meta" }, bytes(e.bytes))))) : h("p", { class: "hint" }, t("new.no_data")),
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", onclick: () => { close(); importFromComputer((p) => onPick(p)); } }, t("files.import")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
  }
  async function trainDialog(data) {
    // the options of train.py: the target column of a table, the ground truth of a hyperspectral cube, epochs, seed, device
    const o = { data, target: "", gt: "", epochs: "", seed: "", device: "auto" };
    const fields = [];
    if (ext(data) === ".csv") {
      let cols = [];
      try { cols = await csvColumns(data); } catch (e) { toast(e.message); return; }
      o.target = guessTarget(cols);
      fields.push(h("label", { class: "field" }, h("span", {}, t("new.target")),
        h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
    }
    if (/hsi/.test(cfg.plugin || "")) {
      const r = await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 });
      const others = r.entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)) && e.path !== data);
      fields.push(h("label", { class: "field" }, h("span", {}, t("new.gt")),
        h("select", { onchange: (e) => { o.gt = e.target.value; } }, h("option", { value: "" }, t("new.gt_none")), others.map((f) => h("option", { value: f.path }, f.path)))));
    }
    const dflt = (cfg.recipe || {}).epochs || (cfg.hyperparameters || {}).epochs || "";
    fields.push(
      h("label", { class: "field" }, h("span", {}, t("models.epochs")), h("input", { type: "number", min: 1, placeholder: String(dflt), style: "width:110px", oninput: (e) => { o.epochs = e.target.value; } })),
      h("label", { class: "field" }, h("span", {}, t("models.seed")), h("input", { type: "number", min: 0, placeholder: "0", style: "width:110px", oninput: (e) => { o.seed = e.target.value; } })),
      h("label", { class: "field" }, h("span", {}, t("models.device")),
        h("select", { onchange: (e) => { o.device = e.target.value; } }, ["auto", "cpu", "cuda", "mps"].map((d) => h("option", { value: d }, d)))));
    const close = modal(h("h3", {}, t("models.train")), h("p", { class: "hint mono", style: "margin-bottom:12px" }, data), ...fields,
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", class: "primary", onclick: () => {
          const a = { package: pkg, data };
          for (const k of ["target", "gt", "epochs", "seed"]) if (o[k] !== "") a[k] = o[k];
          if (o.device !== "auto") a.device = o.device;
          close();
          job("dlnet_train", a).catch((e) => toast(e.message));
        } }, t("models.train_start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
  }
  const show = async (f) => {
    const r = await tool("dlnet_read_file", { path: pkg + "/" + f, limit: 60000 });
    out.replaceChildren(h("div", { class: "row", style: "justify-content:space-between; margin-bottom:8px" }, h("span", { class: "mono" }, f),
      h("div", { class: "row" }, h("button", { type: "button", class: "chip", onclick: () => copy(r.text) }, t("common.copy")), h("a", { class: "btn", href: fileUrl(pkg + "/" + f, true) }, t("common.download")))),
      h("pre", { class: "code", style: "max-height:60vh; overflow:auto" }, r.text + (r.more ? "\n…" : "")));
  };
  const tabs = h("div", { class: "tabs", role: "tablist" }, ["report.md", "model.py", "config.yaml", "train.py", "predict.py"].filter(has).map((f) =>
    h("button", { type: "button", role: "tab", "aria-selected": "false", onclick: (e) => { for (const b of tabs.children) { b.classList.toggle("on", b === e.currentTarget); b.setAttribute("aria-selected", b === e.currentTarget ? "true" : "false"); } show(f).catch((err) => toast(err.message)); } }, f)));
  const spec = cfg.spec || cfg.architecture;
  main.replaceChildren(
    crumbs({ label: t("nav.designs"), href: "#/designs" }, { label: t("nav.runs"), href: "#/designs" }, { label: run, href: "#/designs/run/" + encodeURIComponent(run) }, { label: name }),
    head(name, [cfg.family, cfg.task || cfg.domain].filter(Boolean).join(" · ") || pkg,
      h("button", { type: "button", class: "primary", onclick: () => dataPicker(t("models.train"), (d) => trainDialog(d)) }, t("models.train")),
      h("button", { type: "button", onclick: () => dataPicker(t("models.predict"), (d) => job("dlnet_predict", { package: pkg, data: d }).catch((e) => toast(e.message))) }, t("models.predict")),
      h("button", { type: "button", onclick: act(async () => { const r = await api("POST", "/api/command", { command: "standalone", values: { packages: [pkg] } }); location.hash = "#/lab/jobs?id=" + encodeURIComponent(r.job_id); }) }, t("models.standalone")),
      h("button", { type: "button", onclick: act(async () => { const z = await tool("dlnet_archive", { path: pkg }); location.href = fileUrl(z.path || z.zip, true); }) }, t("common.zip")),
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: pkg })) }, t("common.reveal"))),
    h("div", { class: "grid3 sunken" },
      kv(t("run.col.params"), count(row.params)), kv(t("models.flops"), count(row.flops)),
      kv(t("runs.col.val"), row.val === null || row.val === undefined ? "—" : fmt(row.val) + (row.val_std ? " ± " + fmt(row.val_std) : "")),
      kv(t("runs.col.test"), fmt(row.test)),
      kv(t("models.weights"), has("model.pt") ? t("models.trained") : t("models.not_trained"))),
    h("section", { class: "split" },
      h("div", { class: "grow" }, h("h2", {}, t("models.diagram")), has("architecture.svg") ? h("div", { class: "diagram" }, h("img", { src: fileUrl(pkg + "/architecture.svg"), alt: t("run.diagram_alt", { name }) }))
        : h("div", { class: "empty" }, t("run.no_diagram"))),
      h("div", { class: "side" }, h("h2", {}, t("run.files")), h("div", { class: "list" }, files.map((f) => h("a", { class: "item", href: fileUrl(f.path), target: "_blank", rel: "noopener" },
        h("span", { class: "mono" }, f.path.split("/").pop()), h("span", { class: "meta" }, bytes(f.bytes))))))),
    spec ? h("section", {}, h("h2", {}, t("models.spec")), h("pre", { class: "code", style: "max-height:320px; overflow:auto" }, JSON.stringify(spec, null, 1))) : null,
    h("section", {}, tabs, out));
  if (tabs.firstChild) tabs.firstChild.click();
}
