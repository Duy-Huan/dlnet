import { api, tool } from "../api.js";
import { copy, head, importFromComputer, kv, table, toast } from "../components.js";
import { DATA_EXT, S, bytes, duration, ext, fmt, h, oneLine, reload, t } from "../core.js";
import { BASIC, cliLine, commands, csvColumns, guessTarget, optionForm } from "../forms.js";

export async function viewNew(main, _rest, params) {
  const r = await tool("dlnet_files", { depth: 4, limit: 1000 });
  const files = r.entries.filter((e) => e.type === "file");
  const dataFiles = files.filter((e) => e.path.startsWith("data/") && DATA_EXT.includes(ext(e.path)));
  const cards = files.filter((e) => /\.ya?ml$/i.test(e.path) && !e.path.startsWith("runs/"));
  const st = { data: params.data || (dataFiles[0] || {}).path || "", gt: "", name: "", budget: "10m", topk: 3,
    papers: new Set(), recipe: false, plugin: null, extra: {}, target: "", cols: [] };
  if (!dataFiles.length) {
    main.replaceChildren(head(t("new.title"), t("new.lead")), h("div", { class: "empty" }, t("new.no_data"), " ",
      h("a", { href: "#/files" }, t("new.go_files")), " ",
      h("button", { type: "button", class: "primary", onclick: () => importFromComputer((p) => { location.hash = "#/start/new?data=" + encodeURIComponent(p); reload(); }) }, t("files.import"))));
    return;
  }
  const design = (await commands()).find((c) => c.name === "design");
  const advanced = design.options.filter((o) => !BASIC.includes(o.dest));
  const info = h("div", { class: "grid3 sunken" });
  const gtWrap = h("div", { class: "field" });
  const targetWrap = h("div", { class: "field" });
  const cmdPre = h("pre", { class: "code" });
  const planBox = h("div");
  const budgets = h("div", { class: "row" });
  const custom = h("input", { type: "text", class: "mono", style: "width:110px", placeholder: "2h", "aria-label": t("new.custom_budget"),
    oninput: () => { if (custom.value.trim()) { st.budget = custom.value.trim(); drawBudgets(); update(); } } });

  function extra() {
    const o = {};
    for (const [k, v] of Object.entries(st.extra)) if (v !== null && v !== undefined && v !== "" && v !== false) o[k] = v;
    return o;
  }
  function values() {
    const v = { data: st.data, budget: st.budget, topk: Number(st.topk) || 3, out: "runs/" + (st.name || autoName()), ...extra() };
    if (st.gt) v.gt = st.gt;
    if (st.target && !v.target) v.target = st.target;
    if (st.papers.size) { v.papers = [...st.papers]; if (st.recipe) v.paper_recipe = true; }
    return v;
  }
  function autoName() {
    const base = st.data.split("/").pop().replace(/\.[^.]+$/, "").replace(/[^\w.-]/g, "_");
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    return base + "-" + p(d.getMonth() + 1) + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes());
  }
  function update() { cmdPre.textContent = cliLine("design", design.options, values()); }
  function drawBudgets() {
    budgets.replaceChildren(...BUDGETS.map((b) => h("button", { type: "button", class: "choice" + (b === st.budget ? " on" : ""),
      onclick: () => { st.budget = b; custom.value = ""; drawBudgets(); update(); } }, b)), custom);
  }
  function drawTarget() {
    if (ext(st.data) !== ".csv" || !st.cols.length) { targetWrap.replaceChildren(); return; }
    targetWrap.replaceChildren(h("span", {}, t("new.target")),
      h("select", { "aria-label": t("new.target"), onchange: (e) => { st.target = e.target.value; update(); detect(true); } },
        st.cols.map((c) => h("option", { value: c, selected: c === st.target ? "selected" : null }, c))),
      h("p", { class: "hint" }, t("new.target_hint")));
  }
  async function detect(keepTarget) {
    info.replaceChildren(h("div", { class: "hint" }, t("files.detecting")));
    gtWrap.replaceChildren();
    if (!keepTarget) { st.target = ""; st.cols = []; targetWrap.replaceChildren(); }
    try {
      if (ext(st.data) === ".csv" && !keepTarget) {
        st.cols = await csvColumns(st.data);
        st.target = guessTarget(st.cols);
        drawTarget();
        update();
      }
      const args = { data: st.data };
      if (st.gt) args.gt = st.gt;
      if (st.target) args.target = st.target;
      const p = await tool("dlnet_profile", args);
      const pr = p.profile || {};
      st.plugin = p.plugin;
      info.replaceChildren(kv(t("files.kind"), t("kind." + (p.plugin || "unknown"))),
        kv(t("files.task"), pr.task || "—"),
        kv(t("files.shape"), pr.shape ? pr.shape.join(" × ") : (pr.n_features ? t("files.features", { n: pr.n_features }) : "—")),
        kv(t("files.classes"), pr.n_classes || "—"));
    } catch (e) {
      info.replaceChildren(h("p", { class: "hint warn" }, e.message));
    }
    if (ext(st.data) === ".mat" || st.plugin === "hsi" || st.plugin === "hsi_sr") drawGt();
  }
  function drawGt() {
    const others = dataFiles.filter((f) => f.path !== st.data && DATA_EXT.includes(ext(f.path)));
    if (!st.gt) {
      const guess = others.find((f) => /gt|ground/i.test(f.path) && f.path.split("/").slice(0, -1).join("/") === st.data.split("/").slice(0, -1).join("/"));
      if (guess) { st.gt = guess.path; update(); }
    }
    gtWrap.replaceChildren(h("span", {}, t("new.gt")), h("select", { onchange: (e) => { st.gt = e.target.value; update(); } },
      h("option", { value: "" }, t("new.gt_none")), others.map((f) => h("option", { value: f.path, selected: f.path === st.gt ? "selected" : null }, f.path))),
      h("p", { class: "hint" }, t("new.gt_hint")));
  }
  function toolArgs() {
    const v = values();
    const a = { data: v.data, budget: v.budget, topk: v.topk };
    if (v.gt) a.gt = v.gt;
    if (v.target) a.target = v.target;
    if (v.papers) { a.papers = v.papers; if (v.paper_recipe) a.paper_recipe = true; }
    return a;
  }
  const useCli = () => Object.keys(extra()).length > 0;  // advanced options: run through the CLI itself
  async function estimate(btn) {
    btn.disabled = true;
    planBox.replaceChildren(h("p", { class: "hint" }, t("new.estimating")));
    try {
      let job = await tool("dlnet_plan", toolArgs());
      while (job.ok === null || job.ok === undefined) {
        if (S.view !== "start/new") return;
        planBox.replaceChildren(h("p", { class: "hint" }, t("new.estimating"), " ", h("span", { class: "mono" }, ((job.log_tail || []).slice(-1)[0] || "").slice(0, 90))));
        await new Promise((res) => setTimeout(res, 2000));
        job = await tool("dlnet_job", { job_id: job.job_id, log_lines: 2 });
      }
      if (!job.ok) throw new Error((job.error || "") + " " + (job.log_tail || []).slice(-3).join(" "));
      planBox.replaceChildren(renderPlan(job.plan));
    } catch (e) {
      planBox.replaceChildren(h("p", { class: "bad" }, t("new.plan_failed") + " " + e.message));
    } finally { btn.disabled = false; }
  }
  async function start(btn) {
    btn.disabled = true;
    try {
      const v = values();
      if (useCli()) {
        const r = await api("POST", "/api/command", { command: "design", values: v });
        toast(t("new.started"));
        location.hash = "#/lab/jobs?id=" + encodeURIComponent(r.job_id);
        return;
      }
      const job = await tool("dlnet_design", { ...toolArgs(), name: v.out.split("/").pop() });
      toast(t("new.started"));
      const name = (job.out || "").split("/").pop();
      location.hash = name ? "#/designs/run/" + encodeURIComponent(name) : "#/designs";
    } catch (e) { toast(e.message); btn.disabled = false; }
  }
  const nameInput = h("input", { type: "text", class: "mono", placeholder: autoName(), "aria-label": t("new.output"), oninput: (e) => { st.name = e.target.value.trim(); update(); } });
  main.replaceChildren(
    head(t("new.title"), t("new.lead")),
    h("div", { class: "card" }, h("h2", {}, t("new.input")),
      h("div", { class: "row", style: "margin-bottom:12px" },
        h("select", { style: "flex:1", "aria-label": t("new.input"), onchange: (e) => { st.data = e.target.value; st.gt = ""; nameInput.placeholder = autoName(); update(); detect(); } },
          dataFiles.map((f) => h("option", { value: f.path, selected: f.path === st.data ? "selected" : null }, f.path + "  (" + bytes(f.bytes) + ")"))),
        h("button", { type: "button", onclick: () => importFromComputer((p) => { location.hash = "#/start/new?data=" + encodeURIComponent(p); reload(); }) }, t("files.import"))),
      info, targetWrap, gtWrap),
    h("div", { class: "card", style: "margin-top:16px" }, h("h2", {}, t("new.output")),
      h("div", { class: "row" }, h("span", { class: "mono muted" }, "runs/"), nameInput),
      h("p", { class: "hint" }, t("new.output_hint")),
      h("h2", { style: "margin-top:20px" }, t("new.budget")), budgets, h("p", { class: "hint" }, t("new.budget_hint")),
      h("label", { class: "check", style: "margin-top:8px" }, t("new.topk"), h("input", { type: "number", min: 1, max: 10, value: st.topk, style: "width:72px",
        oninput: (e) => { st.topk = e.target.value; update(); } }))),
    h("div", { class: "card", style: "margin-top:16px" }, h("h2", {}, t("new.papers")),
      cards.length ? h("div", {}, cards.map((c) => h("label", { class: "check", style: "display:flex" },
        h("input", { type: "checkbox", onchange: (e) => { if (e.target.checked) st.papers.add(c.path); else st.papers.delete(c.path); update(); } }),
        h("span", { class: "mono" }, c.path))),
        h("label", { class: "check" }, h("input", { type: "checkbox", onchange: (e) => { st.recipe = e.target.checked; update(); } }), t("new.recipe")))
        : h("p", { class: "hint" }, t("new.no_cards")),
      h("p", { class: "hint" }, t("new.papers_hint")),
      h("details", { class: "more" }, h("summary", {}, t("new.advanced", { n: advanced.length })),
        h("p", { class: "hint", style: "margin:0 0 12px" }, t("new.advanced_hint")), optionForm(advanced, st.extra, update))),
    h("section", {}, h("h2", {}, t("new.command")), cmdPre,
      h("div", { class: "row", style: "margin-top:12px" },
        h("button", { type: "button", onclick: (e) => estimate(e.currentTarget) }, t("new.estimate")),
        h("button", { type: "button", class: "primary", onclick: (e) => start(e.currentTarget) }, t("new.run")),
        h("button", { type: "button", onclick: () => copy(oneLine(cmdPre.textContent)) }, t("new.copy_command"))),
      planBox));
  drawBudgets();
  update();
  detect();
}
function renderPlan(p) {
  const rows = [];
  const tm = p.timing || {};
  rows.push(kv(t("plan.candidates"), t("plan.candidates_v", { valid: p.candidates.valid, gen: p.candidates.generated, fam: p.candidates.families.length })));
  rows.push(kv(t("plan.epoch"), tm.sec_per_epoch_median ? t("plan.epoch_v", { s: tm.sec_per_epoch_median.toFixed(2), lo: tm.sec_per_epoch_range[0].toFixed(2), hi: tm.sec_per_epoch_range[1].toFixed(2) }) : "—"));
  rows.push(kv(t("plan.design"), duration(p.seconds_design)));
  if (p.papers) rows.push(kv(t("plan.papers_time"), duration(p.seconds_papers)));
  rows.push(kv(t("plan.total"), duration(p.seconds_total)));
  const ref = (p.reference || [])[0];
  if (ref) rows.push(kv(t("plan.to_beat"), ref.name + " · val " + fmt(ref.val) + " · test " + fmt(ref.test)));
  const kids = [h("h2", { style: "margin-top:24px" }, t("plan.title")), h("div", { class: "grid3 sunken" }, rows)];
  if (p.rungs) kids.push(h("p", { class: "hint" }, p.rungs.map((r) => t("plan.rung", { r: r.rung, e: r.epochs, n: r.candidates })).join(" → ")));
  if (p.papers) {
    kids.push(h("div", { style: "margin-top:14px" }, table([{ label: t("plan.paper") }, { label: t("run.col.params"), r: 1 }, { label: t("plan.time"), r: 1 }, { label: t("plan.reported") }, { label: t("runs.col.status") }],
      p.papers.map((x) => h("tr", {}, h("td", {}, x.paper || x.card.split("/").pop()),
        h("td", { class: "r num" }, x.params ? x.params.toLocaleString() : "—"), h("td", { class: "r num" }, x.code === "ok" ? duration(x.seconds) : "—"),
        h("td", { style: "font-size:12px" }, (x.reported || []).filter((y) => y.metric).map((y) => (y.dataset || "?") + ": " + y.metric + " " + y.value).join("; ") || "—"),
        h("td", { class: x.code === "ok" ? "good" : "warn", style: "font-size:12px" }, t("plan.status." + (x.code || "fail"), x.detail || {})))))));
  }
  for (const w of p.warnings || []) kids.push(h("p", { class: "warn" }, t("plan.warn." + w.code, w.params || {})));
  kids.push(h("p", { class: "hint" }, t("plan.note")));
  return h("div", {}, kids);
}
