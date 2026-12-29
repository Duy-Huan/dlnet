import { api, tool } from "../api.js";
import { act, modal, startWithConsent, table, toast } from "../components.js";
import { DATA_EXT, ext, fmt, h, isTable, put, statusEl, store, t } from "../core.js";
import { csvColumns, guessTarget } from "../forms.js";

export function sweepsCard(colabData) {
  const box = h("details", { class: "card u-margin-bottom-16px", open: store("sweep_open") === "1" ? "open" : null });
  box.addEventListener("toggle", () => store("sweep_open", box.open ? "1" : "0"));
  const body = h("div");
  const st = { id: null, list: [], cur: null };
  const verdictText = (v) => ({ best: t("sweep.v_best"), worse: t("sweep.v_worse"), better: t("sweep.v_better"), "no significant difference": t("sweep.v_same"),
    "not tested": t("sweep.v_untested"), "-": t("sweep.v_none") })[v] || v;
  const cfg = (hp) => Object.entries(hp).filter(([k]) => k !== "target").sort().map(([k, v]) => k + "=" + (typeof v === "number" ? +v.toPrecision(4) : v)).join(" ");
  function detail(g) {
    const kids = [h("div", { class: "row u-align-items-center" }, h("strong", { class: "mono" }, g.id), statusEl(g.status),
      h("span", { class: "hint" }, g.done + "/" + g.total + " · " + g.backends.join(" + ") + (g.colab_units !== null && g.colab_units !== undefined ? " · " + t("colab.units_used", { n: g.colab_units }) : "")))];
    if (g.estimate) kids.push(h("p", { class: "hint" }, t("sweep.estimate", { units: g.estimate.units === null ? "?" : g.estimate.units, n: g.estimate.trials, balance: g.estimate.balance === null ? "?" : g.estimate.balance })));
    if (g.waiting) kids.push(h("p", { class: "warn" }, t("sweep.waiting") + " " + g.waiting));
    if (g.error) kids.push(h("p", { class: "bad" }, g.error));
    const refused = g.items.find((i) => i.error);
    if (refused) kids.push(h("p", { class: "bad" }, refused.error));
    if (g.promoted) kids.push(h("p", { class: "hint" }, t("sweep.promoted", { pkg: g.promoted.package })));
    kids.push(g.ranking.length ? table([{ label: "#" }, { label: t("lab.network") }, { label: t("sweep.config") }, { label: "n", r: true }, { label: t("sweep.mean"), r: true }, { label: "±", r: true }, { label: "p (Holm)", r: true }, { label: t("sweep.verdict") }],
      g.ranking.map((r) => h("tr", {}, h("td", {}, r.rank), h("td", { class: "mono" }, r.package.split("/").slice(-1)[0]), h("td", { class: "mono" }, cfg(r.hparams)), h("td", { class: "r" }, r.n),
        h("td", { class: "r" }, fmt(r.mean)), h("td", { class: "r" }, r.std === null ? "—" : fmt(r.std)), h("td", { class: "r" }, r.p_adj === null ? "—" : r.p_adj.toFixed(3)), h("td", {}, verdictText(r.verdict)))), 560) :
      h("p", { class: "hint" }, t("sweep.no_rank")));
    kids.push(h("p", { class: "hint" }, t("sweep.rule")));
    kids.push(h("div", { class: "row" },
      g.status === "running" ? h("button", { type: "button", class: "danger", onclick: act(async () => { await tool("dlnet_sweep", { action: "cancel", sweep: g.id }); refresh(); }) }, t("lab.stop")) : null,
      g.ranking.length ? h("button", { type: "button", onclick: act(async () => { await tool("dlnet_sweep", { action: "promote", sweep: g.id }); toast(t("sweep.promote_done")); refresh(); }) }, t("sweep.promote")) : null,
      g.status !== "running" ? h("button", { type: "button", class: "danger", onclick: act(async () => { if (!confirm(t("sweep.confirm_delete"))) return; await tool("dlnet_sweep", { action: "delete", sweep: g.id }); st.id = null; refresh(); }) }, t("lab.delete")) : null));
    return kids;
  }
  async function newDialog() {
    const models = (await api("GET", "/api/models")).models.filter((m) => m.package);
    if (!models.length) { toast(t("lab.no_models")); return; }
    const files = (await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 })).entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    if (!files.length) { toast(t("files.empty")); return; }
    const cd = colabData() || {};
    const colabReady = cd.installed && cd.logged_in;
    const o = { packages: new Set([models[0].package]), data: files[0].path, target: "", space: "", mode: "grid", n: 8, seeds: 3, local: true, colab: false, gpu: "T4", slots: 1, hours: 0.25, promote: false, epochs: "" };
    const targetBox = h("div");
    async function drawTarget() {
      o.target = "";
      if (!isTable(o.data)) { targetBox.replaceChildren(); return; }
      try {
        const cols = await csvColumns(o.data);
        o.target = guessTarget(cols);
        put(targetBox, h("label", { class: "field" }, h("span", {}, t("new.target")), h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
      } catch (e) { put(targetBox, h("p", { class: "bad" }, e.message)); }
    }
    const note = h("p", { class: "hint" });
    const preview = async () => {
      try {
        const a = { action: "plan", packages: [...o.packages], space: o.space, mode: o.mode, n: Number(o.n), seeds: Number(o.seeds) };
        const r = await tool("dlnet_sweep", a);
        note.className = "hint";
        note.textContent = t("sweep.plan_n", { n: r.count });
      } catch (e) { note.className = "bad"; note.textContent = e.message; }
    };
    const field = (k, lab, type, w) => h("label", { class: "field" }, h("span", {}, lab), h("input", { type: type || "text", class: (type ? "" : "mono ") + "w-" + (w || 150), value: String(o[k]), oninput: (e) => { o[k] = e.target.value; preview(); } }));
    const close = modal(h("h3", {}, t("sweep.new_title")),
      h("div", { class: "field" }, h("span", {}, t("sweep.packages")), h("div", { class: "u-max-height-140px-overflow-auto" }, models.map((m) => h("label", { class: "row u-margin-2px-0" },
        h("input", { type: "checkbox", checked: o.packages.has(m.package), onchange: (e) => { if (e.target.checked) o.packages.add(m.package); else o.packages.delete(m.package); preview(); } }), m.package)))),
      h("label", { class: "field" }, h("span", {}, t("lab.dataset")), h("select", { onchange: (e) => { o.data = e.target.value; drawTarget(); } }, files.map((f) => h("option", { value: f.path }, f.path)))),
      targetBox,
      h("label", { class: "field" }, h("span", {}, t("sweep.space")), h("input", { type: "text", class: "mono w-full", placeholder: "lr=0.001,0.003 wd=0.01,0.05", oninput: (e) => { o.space = e.target.value; preview(); } })),
      h("p", { class: "hint" }, t("sweep.space_hint")),
      h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, t("sweep.mode")), h("select", { onchange: (e) => { o.mode = e.target.value; preview(); } }, h("option", { value: "grid" }, t("sweep.grid")), h("option", { value: "random" }, t("sweep.random")))),
        field("n", t("sweep.n"), "number", 80), field("seeds", t("sweep.seeds"), "number", 80), field("epochs", t("models.epochs"), "number", 90)),
      note,
      h("div", { class: "row" },
        h("label", { class: "row" }, h("input", { type: "checkbox", checked: true, onchange: (e) => { o.local = e.target.checked; } }), t("colab.local")),
        h("label", { class: "row" }, h("input", { type: "checkbox", disabled: colabReady ? null : "disabled", onchange: (e) => { o.colab = e.target.checked; } }), t("colab.colab") + (colabReady ? "" : " (" + t("colab.login_first") + ")")),
        field("slots", t("sweep.slots"), "number", 70), field("hours", t("sweep.hours_each"), "number", 80)),
      h("p", { class: "hint" }, t("colab.privacy")),
      h("label", { class: "row u-margin-8px-0" }, h("input", { type: "checkbox", onchange: (e) => { o.promote = e.target.checked; } }), t("sweep.promote_opt")),
      h("div", { class: "row u-margin-top-14px-justify-content-flex-end" },
        h("button", { type: "button", class: "primary", onclick: act(async () => {
          const backends = [o.local ? "local" : null, o.colab ? "colab" : null].filter(Boolean);
          const a = { action: "start", packages: [...o.packages], data: o.data, space: o.space, mode: o.mode, n: Number(o.n), seeds: Number(o.seeds), backends,
            gpu: o.gpu, hours_each: Number(o.hours), local_slots: Number(o.slots), promote_best: o.promote };
          if (o.target) a.target = o.target;
          if (o.epochs !== "") a.epochs = Number(o.epochs);
          const g = await startWithConsent("dlnet_sweep", a);
          if (!g) return;  // nothing was uploaded or started: the form stays
          close();
          toast(t("sweep.started"));
          st.id = g.id;
          box.open = true;
          await refresh();
        }) }, t("lab.start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
    drawTarget();
    preview();
  }
  function draw() {
    const list = st.list.length ? table([{ label: "id" }, { label: t("sweep.status") }, { label: t("sweep.progress"), r: true }, { label: t("sweep.best"), r: true }],
      st.list.map((x) => h("tr", { class: x.id === st.id ? "on" : "", onclick: (e) => { if (!e.target.closest("button")) { st.id = x.id; refresh(); } } },
        h("td", { class: "mono" }, h("button", { type: "button", class: "rowlink", "aria-current": x.id === st.id ? "true" : null, onclick: () => { st.id = x.id; refresh(); } }, x.id)), h("td", {}, statusEl(x.status)), h("td", { class: "r" }, x.done + "/" + x.total), h("td", { class: "r" }, x.best === null || x.best === undefined ? "—" : fmt(x.best))))) :
      h("p", { class: "hint" }, t("sweep.empty"));
    put(box, h("summary", {}, h("strong", {}, t("sweep.title")), " ", h("span", { class: "hint" }, String(st.list.length))), body);
    put(body, h("p", { class: "hint" }, t("sweep.lead")), h("div", { class: "row" }, h("button", { type: "button", class: "primary", onclick: act(newDialog) }, t("sweep.new"))), list,
      ...(st.cur ? [h("div", { class: "u-margin-top-12px" }, ...detail(st.cur))] : []));
  }
  async function refresh() {
    st.list = (await tool("dlnet_sweep", { action: "list" })).sweeps;
    if (!st.id && st.list.length) st.id = (st.list.find((x) => x.status === "running") || st.list[0]).id;
    st.cur = st.id && st.list.some((x) => x.id === st.id) ? await tool("dlnet_sweep", { action: "show", sweep: st.id }) : null;
    draw();
  }
  return { el: box, refresh };
}
