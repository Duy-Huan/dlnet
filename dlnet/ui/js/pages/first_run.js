/* The First run card of Home: the three steps of `dlnet start` without a terminal. 1 the checks of
 * `dlnet doctor`, 2 the data (a built-in sample or a file of the workspace) and its profile, 3 the run with the
 * proposed budget as an ordinary job. The server (dlnet/start_flow.py) owns the logic; this file only draws it.
 * Every step shows its state as text (to do / running / done / failed), never by colour alone. */

import { api } from "../api.js";
import { act, checkView } from "../components.js";
import { DATA_EXT, ext, every, h, isTable, put, statusEl, store, t } from "../core.js";
import { csvColumns, guessTarget, userFiles } from "../forms.js";

const CLOSED = "firstrun.closed";
const CUBE_EXT = [".h5", ".he5", ".hdf5", ".tif", ".tiff", ".hdr"];  // read by dlnet/importers as they are
const FOLDER_EXT = [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".wav"];  // one file says little: offer its folder

/** What the first run can read, from the files of the workspace: data files, cubes, and each folder of pictures
 *  or recordings once (`data/photos` for `data/photos/cat/1.png`). */
export function readable(files) {
  const folders = files.filter((e) => FOLDER_EXT.includes(ext(e.path)) && e.path.includes("/")).map((e) => {
    const parts = e.path.split("/").slice(0, -1);
    return parts.slice(0, parts[0] === "data" ? 2 : 1).join("/");
  });
  return [...files.map((e) => e.path).filter((p) => [...DATA_EXT, ...CUBE_EXT].includes(ext(p))), ...new Set(folders)];
}
const STATE = () => ({
  todo: statusEl("empty", t("firstrun.state.todo")), running: statusEl("running", t("firstrun.state.running")),
  done: statusEl("succeeded", t("firstrun.state.done")), failed: statusEl("failed", t("firstrun.state.failed")),
});
const CHECK = () => ({
  ok: statusEl("ready", t("firstrun.check.ok")), warn: statusEl("stale", t("firstrun.check.warn")), fail: statusEl("failed", t("firstrun.check.fail")),
});

/** Remember that the card was closed (with the other UI state); Settings shows it again. */
export const closeFirstRun = () => store(CLOSED, "1");
export const reopenFirstRun = () => store(CLOSED, "0");

/** The card, or null when it is not wanted: a run exists, or the user closed it (`?firstrun=1` forces it). */
export async function firstRunCard(params) {
  const st = await api("GET", "/api/start");
  if (params.firstrun === "1") reopenFirstRun();
  else if (!st.visible || store(CLOSED) === "1") return null;
  const m = { checks: "todo", data: "todo", run: "todo", profile: null, blocked: true };
  const stepState = (name) => h("span", { class: "firstrun-state", id: "fr-state-" + name }, STATE()[m[name]]);
  const live = h("p", { class: "hint", role: "status", "aria-live": "polite" });
  const err = h("p", { class: "bad", role: "alert", hidden: true });
  const fail = (e) => { put(err, e.message); err.hidden = false; };

  // ---- 1 checks
  const checkBox = h("div", { class: "list" });
  const checkState = h("div");
  const recheck = h("button", { type: "button", id: "fr-recheck", onclick: act(() => loadChecks()) }, t("firstrun.recheck"));
  async function loadChecks() {
    m.checks = "running"; drawStates();
    try {
      const r = await api("GET", "/api/start/checks");
      put(checkBox, ...r.checks.map((c) => [c, checkView(c)]).map(([c, v]) => h("div", { class: "row" }, v.missing ? statusEl("empty", t("doctor.not_installed")) : CHECK()[c.status], h("span", { class: "u-font-weight-500" }, c.name),
        h("span", { class: "sub" }, v.detail), c.fix && c.status !== "ok" ? h("span", { class: "hint" }, v.missing ? t("doctor.optional_fix", { fix: c.fix }) : t("doctor.fix", { fix: c.fix })) : null)));
      m.blocked = r.blocking.length > 0;
      m.checks = m.blocked ? "failed" : "done";
      put(checkState, h("p", { class: m.blocked ? "bad" : "hint" }, m.blocked ? t("firstrun.checks_failed", { names: r.blocking.join(", ") }) : t("firstrun.checks_ok", { verdict: r.verdict })));
    } catch (e) { m.checks = "failed"; fail(e); }
    drawStates();
    if (m.checks === "failed") recheck.focus();
  }

  // ---- 2 data
  const sampleSel = h("select", { id: "fr-sample", "aria-label": t("firstrun.sample") });
  const fileSel = h("select", { id: "fr-file", "aria-label": t("firstrun.file") });
  const targetSel = h("select", { id: "fr-target", "aria-label": t("firstrun.target") });
  const targetField = h("label", { class: "field", hidden: true }, h("span", {}, t("firstrun.target")), targetSel);
  const kind = h("select", { id: "fr-kind", "aria-label": t("firstrun.source"), onchange: () => drawSource() },
    h("option", { value: "sample" }, t("firstrun.source_sample")), h("option", { value: "file" }, t("firstrun.source_file")));
  const sampleField = h("label", { class: "field" }, h("span", {}, t("firstrun.sample")), sampleSel);
  const fileField = h("label", { class: "field", hidden: true }, h("span", {}, t("firstrun.file")), fileSel, targetField);
  const noFiles = h("p", { class: "hint", role: "status", hidden: true });
  const profileBox = h("div", { "aria-live": "polite" });
  const showProfile = h("button", { type: "button", id: "fr-profile", onclick: act(() => loadProfile()) }, t("firstrun.profile_btn"));
  const budget = h("input", { id: "fr-budget", type: "text", "aria-label": t("firstrun.budget"), size: 8 });
  const go = h("button", { type: "button", class: "primary", id: "fr-run", disabled: true, onclick: act(() => start()) }, t("firstrun.run"));
  let seq = 0;  // a slow answer for the data chosen before must not count for the data chosen now
  const source = () => (kind.value === "file" ? { data: fileSel.value, target: targetSel.value || undefined } : { sample: sampleSel.value });
  function drawSource() {
    sampleField.hidden = kind.value !== "sample";
    fileField.hidden = kind.value !== "file";
    noFiles.hidden = fileField.hidden || !!fileSel.options.length;
    changed();
    if (kind.value === "file") onFile();
  }
  /** Other data: what step 2 found is about the data before, so it is open again. */
  function changed() {
    seq++;
    m.profile = null; m.data = "todo"; put(profileBox); go.disabled = true; drawStates();
  }
  async function onFile() {
    targetField.hidden = true;
    if (!isTable(fileSel.value)) return;
    const mine = seq;
    try {
      const cols = await csvColumns(fileSel.value);
      if (mine !== seq) return;
      const g = guessTarget(cols);
      put(targetSel, cols.map((c) => h("option", { value: c, selected: c === g ? "selected" : null }, c)));
      targetField.hidden = false;
    } catch (e) { fail(e); }
  }
  async function loadProfile() {
    err.hidden = true; m.data = "running"; drawStates();
    const mine = ++seq;
    try {
      const body = source();
      if (!body.sample && !body.data) throw new Error(t("firstrun.no_file"));
      const p = await api("POST", "/api/start/profile", body);
      if (mine !== seq) return;
      m.profile = p; m.data = "done";
      budget.value = p.proposal.budget;
      put(profileBox, h("dl", { class: "kv" }, h("dt", {}, t("firstrun.p_data")), h("dd", {}, p.what), h("dt", {}, t("firstrun.p_plugin")), h("dd", {}, p.plugin + " (" + p.note + ")"),
        p.meaning.flatMap((m) => [h("dt", {}, m.title), h("dd", {}, m.text)])), p.meaning.length ? null : h("p", { class: "hint" }, t("firstrun.too_large")),
        ((p.understood || {}).notes || []).map((x) => h("p", { class: "hint" }, x)), h("p", { class: "hint" }, p.sample ? t("firstrun.proposal_sample", { budget: p.proposal.budget }) : t("firstrun.proposal_own", { budget: p.proposal.budget })));
      go.disabled = m.blocked || m.run === "running";
      budget.focus();
    } catch (e) { if (mine !== seq) return; m.data = "failed"; m.profile = null; go.disabled = true; fail(e); }
    drawStates();
  }

  // ---- 3 run
  const jobLink = h("a", { class: "btn", id: "fr-job", hidden: true }, t("firstrun.see_log"));
  const results = h("a", { class: "btn primary", id: "fr-results", hidden: true }, t("firstrun.open_results"));
  async function start() {
    err.hidden = true;
    const r = await api("POST", "/api/start/run", { ...source(), budget: budget.value.trim() || undefined }).catch((e) => { fail(e); m.run = "failed"; drawStates(); return null; });
    if (!r) return;
    watch({ id: r.job_id, run: r.run, status: "queued" });
  }
  /** Follow a first-run job (a new one, or the one found after a reload) until it ends. */
  function watch(job) {
    m.run = "running"; go.disabled = true; drawStates();
    jobLink.href = "#/toolbox/jobs?id=" + encodeURIComponent(job.id); jobLink.hidden = false;
    put(live, t("firstrun.running", { run: job.run }));
    const finish = (s) => {
      if (s.status === "succeeded") {
        m.run = "done"; put(live, t("firstrun.finished"));
        results.href = "#/results/run/" + encodeURIComponent(job.run); results.hidden = false; closeFirstRun();
        drawStates(); results.focus();
      } else {
        m.run = "failed"; go.disabled = m.blocked || !m.profile; put(live, t("firstrun.failed", { reason: s.reason || s.status }));
        drawStates(); jobLink.focus();
      }
    };
    every(2000, async () => {
      const s = (await api("GET", "/api/start")).job;
      if (!s || s.id !== job.id || s.status === "queued" || s.status === "running") return null;
      finish(s);
      return "stop";
    });
  }

  const states = { checks: h("span"), data: h("span"), run: h("span") };
  function drawStates() { for (const k of Object.keys(states)) put(states[k], stepState(k)); }
  const step = (name, title, ...body) => h("li", { class: "firstrun-step" }, h("h3", { id: "fr-h-" + name }, title + " ", states[name]), ...body);
  const card = h("section", { class: "card", id: "first-run", "aria-labelledby": "fr-title" },
    h("div", { class: "head" }, h("div", {}, h("h2", { id: "fr-title" }, t("firstrun.title")), h("p", { class: "hint" }, t("firstrun.lead"))),
      h("button", { type: "button", id: "fr-close", onclick: () => { closeFirstRun(); card.remove(); } }, t("firstrun.close"))),
    h("ol", { class: "plain" },
      step("checks", t("firstrun.step_checks"), checkBox, checkState, h("div", { class: "row" }, recheck)),
      step("data", t("firstrun.step_data"), h("label", { class: "field" }, h("span", {}, t("firstrun.source")), kind), sampleField, fileField, noFiles,
        h("p", { class: "hint" }, t("firstrun.upload_hint") + " ", h("a", { href: "#/projects/files" }, t("firstrun.upload_link"))), h("div", { class: "row" }, showProfile), profileBox),
      step("run", t("firstrun.step_run"), h("label", { class: "field" }, h("span", {}, t("firstrun.budget")), budget),
        h("div", { class: "row" }, go, jobLink, results), live)),
    err);
  drawStates();
  const [catalog, files] = await Promise.all([api("GET", "/api/start/samples"),
    userFiles().then(readable)]);
  put(sampleSel, catalog.samples.map((s) => h("option", { value: s.plugin, selected: s.plugin === "tabular" ? "selected" : null }, s.plugin + " - " + s.what)));
  put(fileSel, files.map((f) => h("option", { value: f }, f)));
  fileSel.disabled = !files.length;
  if (!files.length) put(noFiles, t("firstrun.no_files"), " ", h("a", { href: "#/projects/files" }, t("firstrun.upload_link")));
  fileSel.onchange = changed;
  fileSel.addEventListener("change", onFile);
  sampleSel.onchange = changed;
  targetSel.onchange = changed;
  budget.value = catalog.proposal.budget;
  const j = st.job;
  if (j && (j.status === "queued" || j.status === "running")) watch(j);
  else if (j && ["failed", "lost", "cancelled"].includes(j.status)) {
    m.run = "failed"; jobLink.href = "#/toolbox/jobs?id=" + encodeURIComponent(j.id); jobLink.hidden = false;
    put(live, t("firstrun.failed", { reason: j.reason || j.status }));
  } else if (j && j.status === "succeeded") {
    m.run = "done"; put(live, t("firstrun.finished")); results.href = "#/results/run/" + encodeURIComponent(j.run); results.hidden = false;
    jobLink.href = "#/toolbox/jobs?id=" + encodeURIComponent(j.id); jobLink.hidden = false;
  }
  drawStates();
  loadChecks();
  return card;
}
