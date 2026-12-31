import { api, tool } from "../api.js";
import { copy, head, importFromComputer, kv, table, toast } from "../components.js";
import { DATA_EXT, S, bytes, duration, ext, fmt, h, isTable, oneLine, put, reload, t } from "../core.js";
import { BASIC, BUDGET_RE, autoRunName, cliLine, commands, csvColumns, csvSample, guessGt, guessTarget, guessWhy, optionForm, parseCommand, relPath, userFiles } from "../forms.js";
import { readable } from "./first_run.js";
import { adopt, leave, scoreCard, settingsForm, taskCards } from "./new_task.js";

const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;

/* the options about the data that the server's check (dlnet_profile) takes, next to data, gt and target */
export const DATA_OPTIONS = [
  "plugin", "task", "x_key", "y_key", "cube_key", "gt_key", "patch", "pca", "split", "train_per_class",
  "val_per_class", "small_classes", "split_file", "scale", "sr_patch", "sr_base", "degrade", "sr_split", "region_place",
  "test_region", "val_region", "sr_stride", "blur_sigma", "blur_size", "blur_sigma2", "blur_angle",
  "blur_length", "noise", "noise_sigma", "noise_snr", "valid_max", "keep_invalid", "msi_bands",
  "msi_response", "wavelengths", "msi_noise_snr",
];

/* options of design that only write files: an estimate leaves them out */
const OUTPUT_OPTIONS = ["out", "save_split", "json", "view_mb"];
/* options of design that `dlnet plan` takes and does not use (dlnet/plan.py); options of one kind of data are all used */
const NOT_PLANNED = [
  "cv_splits", "final_share", "evolve", "evolve_pop", "evolve_population", "tournament", "rung_score",
  "dse", "seed_proxies", "seed_order", "no_proxies", "surrogate_weight", "no_builtin_meta", "meta_store",
  "extra_specs", "recipe", "hparams", "objective", "goal", "cost", "tolerance", "target_cost",
  "cost_weight", "context", "advisor", "advisor_cmd", "advisor_weight", "advisor_proposals",
  "advisor_timeout",
];

/** The values of `dlnet plan` for a filled form: the command Run starts, without what only writes files. */
export const planValues = (values) => Object.fromEntries(Object.entries(values).filter(([k]) => !OUTPUT_OPTIONS.includes(k)));

/** The flags that were set and that the estimate cannot take into account. */
export const notPlanned = (options, values) => options.filter((o) => NOT_PLANNED.includes(o.dest) && values[o.dest] !== undefined)
  .map((o) => (values[o.dest] === false && o.no_flag) || o.flag);

/** Problems of the form fields, as message keys (null = fine). Pure, so it can be tested on its own. */
export function validate(v, existing) {
  const out = { budget: null, topk: null, name: null };
  if (!BUDGET_RE.test(v.budget || "")) out.budget = "budget";
  const k = Number(v.topk);
  if (!Number.isInteger(k) || k < 1 || k > 10) out.topk = "topk";
  if (v.name && !NAME_RE.test(v.name)) out.name = "name_chars";
  else if (v.name && existing.has(v.name)) out.name = "name_exists";
  return out;
}

export async function viewNew(main, _rest, params) {
  const files = await userFiles();  // data may live anywhere in the workspace, not only in data/
  const dataFiles = readable(files).map((path) => files.find((f) => f.path === path) || { path });  // a folder of pictures too
  const cards = files.filter((e) => /\.ya?ml$/i.test(e.path));
  const existing = new Set(((await api("GET", "/api/runs")).runs || []).map((x) => x.name));
  const st = { data: params.data || (dataFiles[0] || {}).path || "", gt: "", gtTouched: false, name: "", budget: "10m", topk: 3,
    papers: new Set(), recipe: false, plugin: null, extra: {}, target: "", cols: [], task: "",
    choices: [], card: "", against: [], asked: params.task || "", set: {} };  // set: the options the card has put in
  const ui = { detecting: false, detectFailed: false, starting: false, drawn: null };
  if (!dataFiles.length) {
    put(main, head(t("new.title"), t("new.lead")), h("div", { class: "empty" }, t("new.no_data"), " ",
      h("a", { href: "#/projects/files" }, t("new.go_files")), " ",
      h("button", { type: "button", class: "primary", onclick: () => importFromComputer((p) => { location.hash = "#/home/new?data=" + encodeURIComponent(p); reload(); }) }, t("files.import"))));
    return;
  }
  const design = (await commands()).find((c) => c.name === "design");
  const card = () => st.choices.find((c) => c.id === st.card);
  const basic = design.options.filter((o) => !BASIC.includes(o.dest));
  const advanced = () => basic.filter((o) => !(card() ? card().settings : []).includes(o.dest));
  if (params.from) {  // "Start again with these settings": the command of that run fills the form
    try {
      const old = (await api("GET", "/api/run/" + encodeURIComponent(params.from))).run || {};
      const v = parseCommand(design.options, old.command);
      const root = S.state.workspace;
      if (v.data) st.data = relPath(v.data, root);
      if (v.gt) st.gt = relPath(v.gt, root);
      if (v.target) st.target = v.target;
      if (v.budget) st.budget = v.budget;
      if (v.topk) st.topk = v.topk;
      if (v.papers) { st.papers = new Set(v.papers.map((p) => relPath(p, root))); st.recipe = !!v.paper_recipe; }
      for (const o of basic) if (v[o.dest] !== undefined) st.extra[o.dest] = v[o.dest];
    } catch (e) { toast(e.message); }
  }
  // a file that is in no list (deeper than the listing, or outside of the workspace) is still the one used
  for (const path of [st.gt, st.data]) if (path && !dataFiles.some((f) => f.path === path)) dataFiles.unshift({ path });
  const info = h("div", { class: "grid3 sunken" });
  const gtWrap = h("div", { class: "field" });
  const targetWrap = h("div", { class: "field" });
  const taskWrap = h("div", { class: "field" });
  const cardsBox = h("div");
  const settingsBox = h("div");
  const scoreBox = h("div", { class: "task-parts", "aria-live": "polite" });
  const advancedBox = h("div");
  const advancedTitle = h("summary");
  const cmdPre = h("pre", { class: "code" });
  const planBox = h("div");
  const startError = h("div", { class: "alert bad", role: "alert", hidden: true });
  const budgets = h("div", { class: "row" });
  const presetHint = h("p", { class: "hint" });
  const errBudget = h("p", { class: "field-error", role: "alert", id: "err-budget" });
  const errTopk = h("p", { class: "field-error", role: "alert", id: "err-topk" });
  const errName = h("p", { class: "field-error", role: "alert", id: "err-name" });
  const runBtn = h("button", { type: "button", class: "primary", onclick: () => start() }, t("new.run"));
  const estBtn = h("button", { type: "button", onclick: () => estimate() }, t("new.estimate"));
  const custom = h("input", { type: "text", class: "mono narrow-in", placeholder: "2h", "aria-label": t("new.custom_budget"), "aria-describedby": "err-budget",
    oninput: () => { if (custom.value.trim()) { st.budget = custom.value.trim(); drawBudgets(); update(); } } });
  const topkInput = h("input", { type: "number", min: 1, max: 10, value: st.topk, class: "narrow-in", "aria-describedby": "err-topk",
    oninput: (e) => { st.topk = e.target.value; update(); } });
  const nameInput = h("input", { type: "text", class: "mono", placeholder: autoName(), "aria-label": t("new.output"), "aria-describedby": "err-name",
    oninput: (e) => { st.name = e.target.value.trim(); update(); } });

  function extra() {
    const o = {};
    for (const [k, v] of Object.entries(st.extra)) if (v !== null && v !== undefined && v !== "" && v !== false) o[k] = v;
    return o;
  }
  function values() {
    const v = { data: st.data, budget: st.budget, topk: Number(st.topk) || 3, out: "runs/" + (st.name || autoName()), ...extra() };
    if (st.gt && (!card() || card().labels)) v.gt = st.gt;
    if (st.target && !v.target) v.target = st.target;
    if (st.papers.size) { v.papers = [...st.papers]; if (st.recipe) v.paper_recipe = true; }
    return v;
  }
  /** The advanced options that change how the data is read. */
  function dataOptions() {
    return Object.fromEntries(Object.entries(extra()).filter(([k]) => DATA_OPTIONS.includes(k)));
  }
  function detectArgs() {
    const a = { data: st.data, ...dataOptions() };
    if (isTable(st.data)) delete a.task;  // the check finds it: "Detected: ..." must not repeat the choice
    if (values().gt) a.gt = st.gt;
    if (st.target) a.target = st.target;
    return a;
  }
  /** An option changed: the data is read again when the check depends on it, once the typing has stopped; the card
   *  and the picture of the parts are asked for in any case (the server knows which options they depend on). */
  let checked = "";
  let waiting = null;
  /** The picture of the parts belongs to other settings than those of the page, until the next one is there. */
  const outdated = (yes) => { if (yes && scoreBox.firstChild) scoreBox.setAttribute("aria-busy", "true"); else scoreBox.removeAttribute("aria-busy"); };
  function onOption() {
    clearTimeout(waiting);
    S.timers.delete(waiting);
    const again = async () => {
      if (!checked || JSON.stringify(detectArgs()) !== checked) return detect(true);
      const mine = seq;
      try { await askTask(mine); } catch (e) { outdated(false); return toast(e.message); }
      if (mine === seq && !ui.detectFailed) await drawParts();
    };
    outdated(true);
    S.timers.add(waiting = setTimeout(again, 700));
    update();
  }
  /** The cards for this file, and the one that is on; its options go into the form. */
  async function askTask(mine) {
    const ask = () => api("POST", "/api/task/choices", { data: st.data, gt: st.gt, target: st.target, values: values(), task: st.asked });
    const take = (r) => Object.assign(st, { choices: r.choices, card: r.chosen || "", against: r.against });
    let r = await ask();
    if (mine !== seq) return;
    take(r);
    const sent = JSON.stringify(values());
    if (card()) putOptions(false);
    if (JSON.stringify(values()) !== sent) {  // what contradicts the card is known only when its options are in
      r = await ask();
      if (mine !== seq) return;
      take(r);
    }
    drawCards(r.name);
  }
  /** `byHand`: the user pressed the card, so its label map counts even when "none" was chosen before. */
  function putOptions(byHand) {
    const { gt, ...options } = card().options;
    if (gt && !st.gt && (byHand || !st.gtTouched)) st.gt = gt;
    adopt(st.extra, st.set, options);
  }
  function pick(id) {
    const before = card();
    st.asked = st.card = id;
    leave(st.extra, st.set, before ? before.settings : [], card().settings);
    putOptions(true);
    ui.drawn = null;
    detect(true);
  }
  function drawCards(name) {
    put(cardsBox, st.choices.length ? taskCards(cardsBox, name, st, pick) : null);
    if (ui.drawn === st.data + " " + st.card) return;  // the form keeps the focus while its values change
    ui.drawn = st.data + " " + st.card;
    put(settingsBox, card() ? settingsForm(design.options, card(), st.extra, onOption) : null);
    drawAdvanced();
  }
  function drawAdvanced() {
    put(advancedTitle, t("new.advanced", { n: advanced().length }));
    put(advancedBox, optionForm(advanced(), st.extra, onOption));
  }
  let drawing = 0;
  async function drawParts() {
    const mine = ++drawing;
    const show = (r) => { if (mine === drawing) put(scoreBox, scoreCard(r, (n) => { st.extra.region_place = n || null; drawAdvanced(); onOption(); }, scoreBox)); };
    if (!scoreBox.firstChild) show({ loading: true });
    outdated(true);
    try { show(await api("POST", "/api/task/parts", { values: values() })); } catch (e) { show({ error: e.message, next: e.next }); }
    if (mine === drawing) outdated(false);
  }
  function clearParts() { drawing++; put(scoreBox); outdated(false); }
  function autoName() { return autoRunName(st ? st.data : ""); }
  function problems() { return validate({ budget: st.budget, topk: st.topk, name: st.name }, existing); }
  function update() {
    cmdPre.textContent = cliLine("design", design.options, values());
    const p = problems();
    for (const [box, key, input] of [[errBudget, p.budget, custom], [errTopk, p.topk, topkInput], [errName, p.name, nameInput]]) {
      box.textContent = key ? t("new.err." + key) : "";
      input.setAttribute("aria-invalid", key ? "true" : "false");
    }
    // a kind of data the user chose is their word: the message stays, the run may start
    const unread = ui.detectFailed && !extra().plugin;
    const open = st.choices.length > 0 && !st.card && !extra().plugin;  // nothing is chosen yet
    const blocked = Object.values(p).some(Boolean) || ui.detecting || unread || ui.starting || open;
    runBtn.disabled = blocked;
    estBtn.disabled = blocked;
    runBtn.title = ui.detecting ? t("new.wait_detect") : open ? t("task.choose_first") : unread ? t("new.fix_data") : "";
  }
  const PRESETS = [
    { b: "5m", label: t("new.preset.quick"), hint: t("new.preset.quick_hint") },
    { b: "10m", label: t("new.preset.balanced"), hint: t("new.preset.balanced_hint") },
    { b: "1h", label: t("new.preset.thorough"), hint: t("new.preset.thorough_hint") },
    { b: "400ep", label: t("new.preset.repro"), hint: t("new.preset.repro_hint") },
  ];
  budgets.append(custom);  // attached once; drawBudgets only replaces the preset buttons before it
  function drawBudgets() {
    const on = PRESETS.find((p) => p.b === st.budget);
    for (const b of [...budgets.querySelectorAll("button")]) b.remove();  // never touch `custom`: moving it drops the focus
    budgets.prepend(...PRESETS.map((p) => h("button", { type: "button", class: "choice" + (p.b === st.budget ? " on" : ""), "aria-pressed": p.b === st.budget ? "true" : "false",
      onclick: () => { st.budget = p.b; custom.value = ""; drawBudgets(); update(); } }, p.label, h("span", { class: "mono tiny" }, p.b))));
    if (!on && !custom.value) custom.value = st.budget;  // the budget of an earlier run
    presetHint.textContent = on ? on.hint : t("new.preset.custom_hint");
  }
  function drawTarget(sample) {
    if (!isTable(st.data) || !st.cols.length) { targetWrap.replaceChildren(); return; }
    const why = guessWhy(st.cols, st.target);
    put(targetWrap, h("span", {}, t("new.target")),
      h("select", { "aria-label": t("new.target"), onchange: (e) => { st.target = e.target.value; update(); detect(true); } },
        st.cols.map((c) => h("option", { value: c, selected: c === st.target ? "selected" : null }, c))),
      h("p", { class: "hint" }, t("new.target_hint"), " ", t("new.target_why." + why)),
      sample ? h("p", { class: "hint" }, t("new.target_sample", { n: sample.distinct, rows: sample.rows, v: sample.sample.join(", ") })) : null);
  }
  function drawTask(task) {
    const opt = design.options.find((o) => o.dest === "task");
    if (!opt || !task || !["classification", "regression"].includes(task)) { taskWrap.replaceChildren(); return; }
    st.task = st.extra.task || task;
    put(taskWrap, h("span", {}, t("new.task")),
      h("select", { "aria-label": t("new.task"), onchange: (e) => { if (e.target.value === task) delete st.extra.task; else st.extra.task = e.target.value; st.task = e.target.value; update(); } },
        ["classification", "regression"].map((k) => h("option", { value: k, selected: k === st.task ? "selected" : null }, t("new.task." + k)))),
      h("p", { class: "hint" }, t("new.task_hint", { task })));
  }
  let seq = 0;  // a slow answer for the file chosen before must not overwrite the one chosen now
  async function detect(keepTarget) {
    const mine = ++seq;
    ui.detecting = true;
    ui.detectFailed = false;
    st.plugin = null;
    update();
    put(info, h("div", { class: "hint" }, t("files.detecting")));
    if (!keepTarget) { gtWrap.replaceChildren(); if (!params.from || mine > 1) st.target = ""; st.cols = []; targetWrap.replaceChildren(); taskWrap.replaceChildren(); }
    try {
      let sample = null;
      if (isTable(st.data)) {
        if (!keepTarget) {
          st.cols = await csvColumns(st.data);
          if (mine !== seq) return;
          if (!st.target || !st.cols.includes(st.target)) st.target = guessTarget(st.cols);
        }
        sample = await csvSample(st.data, st.target).catch(() => null);
        if (mine !== seq) return;
        drawTarget(sample);
        update();
      }
      await askTask(mine);
      if (mine !== seq) return;
      if (st.choices.length && !st.card && !extra().plugin) {  // what to do with the file is still open
        ui.detecting = false;
        put(info, h("p", { class: "hint" }, t("task.choose_first")));
        clearParts();
        if (ext(st.data) === ".mat") drawGt();
        update();
        return;
      }
      update();
      checked = JSON.stringify(detectArgs());
      const p = await tool("dlnet_profile", detectArgs());
      if (mine !== seq) return;
      const pr = p.profile || {};
      st.plugin = p.plugin;
      put(info, kv(t("files.kind"), t("kind." + (p.plugin || "unknown"))),
        kv(t("files.task"), pr.task || "—"),
        kv(t("files.shape"), pr.shape ? pr.shape.join(" × ") : (pr.n_features ? t("files.features", { n: pr.n_features }) : "—")),
        pr.task === "classification" ? kv(t("files.classes"), pr.n_classes || "—") : null,
        (p.warnings || []).map((w) => h("p", { class: "alert warn" }, w)));
      if (p.plugin === "tabular") drawTask(pr.task);
    } catch (e) {
      if (mine !== seq) return;
      if (!st.gt && !st.gtTouched) {  // the labels of a scene are often in a file of their own: try the one that belongs to it, once
        const guess = guessGt(st.data, dataFiles.map((f) => f.path));
        if (guess) { st.gt = guess; st.gtTouched = true; return detect(true); }
      }
      ui.detectFailed = true;
      put(info, h("div", { class: "alert warn" }, h("p", {}, t("new.detect_failed", { msg: e.message })),
        ext(st.data) === ".mat" && !st.gt && (!card() || card().labels) ? h("p", {}, t("new.gt_need")) : null));
    }
    if (mine !== seq) return;
    ui.detecting = false;
    if (ext(st.data) === ".mat" || /^hsi/.test(st.plugin || extra().plugin || "")) drawGt();
    else gtWrap.replaceChildren();
    update();
    if (ui.detectFailed) clearParts();
    else await drawParts();
  }
  function drawGt() {
    const others = dataFiles.filter((f) => f.path !== st.data && DATA_EXT.includes(ext(f.path)));
    const focused = gtWrap.contains(document.activeElement);
    put(gtWrap, h("span", {}, t("new.gt")), h("select", { "aria-label": t("new.gt"), onchange: (e) => { st.gt = e.target.value; st.gtTouched = true; detect(true); } },
      h("option", { value: "" }, t("new.gt_none")), others.map((f) => h("option", { value: f.path, selected: f.path === st.gt ? "selected" : null }, f.path))),
      h("p", { class: "hint" }, t("new.gt_hint")));
    if (focused) gtWrap.querySelector("select").focus();
  }
  /** Another file: what the card of the file before has set goes with it. */
  function newData() {
    leave(st.extra, st.set, card() ? card().settings : [], []);
    Object.assign(st, { choices: [], card: "", against: [], asked: "" });
    put(cardsBox);
    put(settingsBox);
    clearParts();
    drawAdvanced();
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
  let estimating = 0;
  async function estimate() {
    const mine = ++estimating;  // leaving the page and coming back must not leave two loops polling
    estBtn.disabled = true;
    put(planBox, h("p", { class: "hint" }, t("new.estimating")));
    try {
      const planned = values();
      let job = await api("POST", "/api/command", { command: "plan", values: planValues(planned) });
      while (job.ok === null || job.ok === undefined) {
        if (S.view !== "home/new" || mine !== estimating) return;
        put(planBox, h("p", { class: "hint" }, t("new.estimating"), " ", h("span", { class: "mono" }, ((job.log_tail || []).slice(-1)[0] || "").slice(0, 90))));
        await new Promise((res) => setTimeout(res, 2000));
        job = await tool("dlnet_job", { job_id: job.job_id, log_lines: 2 });
      }
      if (!job.ok) throw new Error((job.error || "") + " " + (job.log_tail || []).slice(-3).join(" "));
      put(planBox, renderPlan(job.plan, notPlanned(design.options, planned)));
    } catch (e) {
      put(planBox, h("p", { class: "alert bad", role: "alert" }, t("new.plan_failed") + " " + e.message));
    } finally { if (mine === estimating) update(); }
  }
  async function start() {
    ui.starting = true;
    startError.hidden = true;
    update();
    try {
      const v = values();
      if (useCli()) {
        const res = await api("POST", "/api/command", { command: "design", values: v });
        toast(t("new.started"));
        location.hash = "#/toolbox/jobs?id=" + encodeURIComponent(res.job_id);
        return;
      }
      const job = await tool("dlnet_design", { ...toolArgs(), name: v.out.split("/").pop() });
      toast(t("new.started"));
      // the run folder does not exist while the job starts: show the job, which links to the run when it is there
      location.hash = job.job_id ? "#/toolbox/jobs?id=" + encodeURIComponent(job.job_id) : "#/results";
    } catch (e) {
      // stays on the page until the next try: a toast is gone in 3 seconds
      put(startError, h("strong", {}, t("new.start_failed")), " ", e.message);
      startError.hidden = false;
      startError.scrollIntoView({ block: "nearest" });
    } finally { ui.starting = false; update(); }
  }
  put(main,
    head(t("new.title"), t("new.lead")),
    h("div", { class: "card" }, h("h2", {}, t("new.input")),
      h("div", { class: "row gap-bottom" },
        h("select", { class: "grow-1", "aria-label": t("new.input"), onchange: (e) => { st.data = e.target.value; st.gt = ""; st.gtTouched = false; newData(); nameInput.placeholder = autoName(); update(); detect(); } },
          dataFiles.map((f) => h("option", { value: f.path, selected: f.path === st.data ? "selected" : null }, f.path + (f.bytes === undefined ? "" : "  (" + bytes(f.bytes) + ")")))),
        h("button", { type: "button", onclick: () => importFromComputer((p) => { location.hash = "#/home/new?data=" + encodeURIComponent(p); reload(); }) }, t("files.import"))),
      targetWrap, cardsBox, gtWrap, taskWrap, info, settingsBox),
    scoreBox,
    h("div", { class: "card gap-top" }, h("h2", {}, t("new.output")),
      h("div", { class: "row" }, h("span", { class: "mono muted" }, "runs/"), nameInput), errName,
      h("p", { class: "hint" }, t("new.output_hint")),
      h("h2", { class: "gap-top" }, t("new.budget")), budgets, errBudget, presetHint,
      h("label", { class: "check gap-top-sm" }, t("new.topk"), topkInput), errTopk),
    h("details", { class: "card gap-top more flush" }, advancedTitle,
      h("h2", {}, t("new.papers")),
      cards.length ? h("div", {}, cards.map((c) => h("label", { class: "check block-check" },
        h("input", { type: "checkbox", checked: st.papers.has(c.path), onchange: (e) => { if (e.target.checked) st.papers.add(c.path); else st.papers.delete(c.path); update(); } }),
        h("span", { class: "mono" }, c.path))),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: st.recipe, onchange: (e) => { st.recipe = e.target.checked; update(); } }), t("new.recipe")))
        : h("p", { class: "hint" }, t("new.no_cards")),
      h("p", { class: "hint" }, t("new.papers_hint"),),
      h("p", { class: "hint" }, t("new.advanced_hint")), advancedBox),
    planBox,
    h("details", { class: "more flush" }, h("summary", {}, t("new.show_command")), cmdPre,
      h("div", { class: "row gap-top-sm" }, h("button", { type: "button", onclick: () => copy(oneLine(cmdPre.textContent)) }, t("new.copy_command")))),
    h("div", { class: "sticky-foot" }, startError, h("div", { class: "row" }, runBtn, estBtn)));
  drawBudgets();
  drawAdvanced();
  update();
  detect();
}
function renderPlan(p, unused) {
  const rows = [];
  const tm = p.timing || {};
  rows.push(kv(t("plan.candidates"), t("plan.candidates_v", { valid: p.candidates.valid, gen: p.candidates.generated, fam: p.candidates.families.length })));
  rows.push(kv(t("plan.epoch"), tm.sec_per_epoch_median ? t("plan.epoch_v", { s: tm.sec_per_epoch_median.toFixed(2), lo: tm.sec_per_epoch_range[0].toFixed(2), hi: tm.sec_per_epoch_range[1].toFixed(2) }) : "—"));
  rows.push(kv(t("plan.design"), duration(p.seconds_design)));
  if (p.papers) rows.push(kv(t("plan.papers_time"), duration(p.seconds_papers)));
  rows.push(kv(t("plan.total"), duration(p.seconds_total)));
  const ref = (p.reference || [])[0];
  if (ref) rows.push(kv(t("plan.to_beat"), ref.name + " · val " + fmt(ref.val) + " · test " + fmt(ref.test)));
  const kids = [h("h2", { class: "u-margin-top-24px" }, t("plan.title")), h("div", { class: "grid3 sunken" }, rows)];
  if (p.rungs) kids.push(h("p", { class: "hint" }, p.rungs.map((r) => t("plan.rung", { r: r.rung, e: r.epochs, n: r.candidates })).join(" → ")));
  if (p.papers) {
    kids.push(h("div", { class: "u-margin-top-14px" }, table([{ label: t("plan.paper") }, { label: t("run.col.params"), r: 1 }, { label: t("plan.time"), r: 1 }, { label: t("plan.reported") }, { label: t("runs.col.status") }],
      p.papers.map((x) => h("tr", {}, h("td", {}, x.paper || x.card.split("/").pop()),
        h("td", { class: "r num" }, x.params ? x.params.toLocaleString() : "—"), h("td", { class: "r num" }, x.code === "ok" ? duration(x.seconds) : "—"),
        h("td", { class: "u-font-size-12px" }, (x.reported || []).filter((y) => y.metric).map((y) => (y.dataset || "?") + ": " + y.metric + " " + y.value).join("; ") || "—"),
        h("td", { class: "u-font-size-12px " + (x.code === "ok" ? "good" : "warn") }, t("plan.status." + (x.code || "fail"), x.detail || {})))))));
  }
  for (const w of p.warnings || []) kids.push(h("p", { class: "warn" }, t("plan.warn." + w.code, w.params || {})));
  if (unused.length) kids.push(h("p", { class: "warn" }, t("plan.not_planned", { list: unused.join(", ") })));
  kids.push(h("p", { class: "hint" }, t("plan.note")));
  return h("div", {}, kids);
}
