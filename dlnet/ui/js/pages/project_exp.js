/* Experiments of a project: one worktree, one branch and one agent each. The table, Validate (every gate
 * step with its reason; a long step is a job with a log and a Cancel button), Merge (only after a passing
 * validate of this commit and this main; a tie or below-best is accepted on purpose, never pre-ticked),
 * Update from main, Close (reason required) and the requests of agents that wait for the user. */

import { api } from "../api.js";
import { act, dialog, empty, table, toast } from "../components.js";
import { every, fmt, h, put, statusEl, t } from "../core.js";
import { current, loadProjects, noGit, noProject, query, shell } from "./project_common.js";

const CAP = 4000;  // characters of a job log shown

function steps(report) {
  return h("ol", { class: "plain gate" }, report.steps.map((s) => h("li", { class: "change" },
    h("strong", {}, s.n + ". " + s.title), " ", statusEl(s.status === "ok" ? "succeeded" : s.status === "failed" ? "failed" : "empty", t("exp.step." + s.status)),
    s.message ? h("div", {}, s.message) : null,
    s.status === "failed" && s.fix ? h("div", { class: "hint" }, t("exp.fix") + " " + s.fix) : null)));
}

function bestText(r) {
  const b = r.best;
  return b && b.value !== null ? b.metric + " " + fmt(b.value) + (b.seeds.length ? " (" + t("exp.seeds", { n: b.seeds.length }) + ")" : "") : "—";
}

export const viewExperiments = async (main, rest, params) => {
  const cur = current(await loadProjects(), params);
  if (!cur) { shell(main, noProject()); return; }
  if (cur.state === "no_git") { shell(main, noGit(cur, t("projects.no_git_exp")), cur); return; }
  const path = cur.path;
  const reload = () => viewExperiments(main, rest, params);
  const data = await api("GET", "/api/projects/exp" + query(path));
  const out = h("div", { class: "stack", "aria-live": "polite" });

  /* a job: its log follows, Cancel stops it, the report is shown when it ends */
  async function follow(job, label) {
    let offset = 0;
    const log = h("pre", { class: "log u-max-height-46vh-overflow-auto", tabindex: "0", "aria-label": t("exp.log") });
    const cancel = h("button", { type: "button", class: "danger", onclick: act(() => api("POST", "/api/job/cancel", { id: job.job_id })) }, t("exp.cancel"));
    const body = h("div", {});
    put(out, h("section", { class: "card" }, h("h2", {}, label), h("p", { class: "hint" }, t("exp.job_hint")), log, h("div", { class: "row u-margin-top-12px" }, cancel), body));
    out.scrollIntoView({ block: "nearest" });
    every(1500, async () => {
      const r = await api("GET", "/api/job/log?id=" + encodeURIComponent(job.job_id) + "&offset=" + offset);
      offset = r.offset + new TextEncoder().encode(r.text).length;
      if (r.text) { log.textContent = (log.textContent + r.text).slice(-CAP); log.scrollTop = log.scrollHeight; }
      if (["queued", "running"].includes(r.job.status)) return null;
      cancel.disabled = true;
      const v = await api("GET", "/api/projects/exp/job?job=" + encodeURIComponent(job.job_id));
      put(body, v.report ? [h("p", { class: v.report.ok ? "good" : "bad", role: "status" }, (v.report.merged ? "✓ " + t("exp.merged") : v.report.ok ? "✓ " + t("exp.passes") : "✕ " + t("exp.fails"))), steps(v.report)]
        : h("p", { class: "bad", role: "alert" }, t("exp.no_report", { status: r.job.status })));
      if (v.report && v.report.merged) setTimeout(reload, 1500);
      return "stop";
    });
  }

  const start = (action, row, extra) => api("POST", "/api/projects/exp/run", { path, action, id: row.id, ...extra });

  async function doValidate(row) {
    const job = await start("validate", row, {});
    await follow(job, t("exp.validating", { id: row.id }));
  }

  /* Merge: shows what the report needs accepted and why; nothing is pre-ticked */
  function mergeDialog(row) {
    const seen = row.last_validate;
    const boxes = seen.needs.map((n) => h("input", { type: "checkbox", "aria-label": t("exp.accept", { what: n.accept }) }));
    const reason = h("input", { type: "text", "aria-label": t("exp.reason"), autocomplete: "off" });
    const tag = h("input", { type: "checkbox", "aria-label": t("exp.tag", { id: row.id }) });
    const ok = h("button", { type: "button", class: "primary", disabled: true }, t("exp.merge_go", { target: row.target }));
    const sync = () => { ok.disabled = !(boxes.every((b) => b.checked) && (!boxes.length || reason.value.trim())); };
    [...boxes, reason].forEach((el) => el.addEventListener("input", sync));
    sync();
    const close = dialog({}, h("h3", {}, t("exp.merge_title", { id: row.id })),
      h("p", {}, t("exp.merge_text", { target: row.target })),
      h("pre", { class: "log" }, seen.message || ""),
      seen.needs.map((n, i) => h("label", { class: "field" }, h("span", {}, boxes[i], " ", t("exp.accept", { what: n.accept })), h("span", { class: "hint" }, n.why))),
      seen.needs.length ? h("label", { class: "field" }, h("span", {}, t("exp.reason")), reason) : null,
      h("label", { class: "field" }, h("span", {}, tag, " ", t("exp.tag", { id: row.id }))),
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")), ok));
    ok.addEventListener("click", act(async () => {
      const job = await start("merge", row, { accept: seen.needs.map((n) => n.accept), reason: reason.value.trim(), tag: tag.checked });
      close();
      await follow(job, t("exp.merging", { id: row.id }));
    }));
  }

  async function update(row) {
    const r = await api("POST", "/api/projects/exp/update", { path, id: row.id });
    if (r.ok) { toast(r.merged ? t("exp.updated") : t("exp.up_to_date")); await reload(); return; }
    const close = dialog({}, h("h3", {}, t("exp.conflicts_title", { id: row.id })), h("p", {}, r.next),
      h("ul", { class: "plain" }, r.conflicts.map((f) => h("li", { class: "mono" }, f))),
      h("div", { class: "row end" }, h("button", { type: "button", class: "primary", onclick: () => close() }, t("common.close"))));
  }

  function closeDialog(row) {
    const reason = h("input", { type: "text", "aria-label": t("exp.reason"), autocomplete: "off" });
    const del = h("input", { type: "checkbox", "aria-label": t("exp.delete_branch") });
    const dirty = h("input", { type: "checkbox", "aria-label": t("exp.discard_dirty") });
    const ok = h("button", { type: "button", class: "danger", disabled: true }, t("exp.close_go"));
    reason.addEventListener("input", () => { ok.disabled = !reason.value.trim(); });
    const close = dialog({}, h("h3", {}, t("exp.close_title", { id: row.id })),
      h("p", {}, t("exp.close_text", { id: row.id })),
      h("ul", { class: "plain" }, [t("exp.close_runs", { id: row.id }), t("exp.close_branch", { id: row.id }), t("exp.close_log")].map((x) => h("li", {}, x))),
      h("label", { class: "field" }, h("span", {}, t("exp.reason")), reason),
      h("label", { class: "field" }, h("span", {}, del, " ", t("exp.delete_branch"))),
      row.dirty ? h("label", { class: "field" }, h("span", {}, dirty, " ", t("exp.discard_dirty"))) : null,
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")), ok));
    ok.addEventListener("click", act(async () => {
      await api("POST", "/api/projects/exp/close", { path, id: row.id, reason: reason.value.trim(), delete_branch: del.checked, discard_uncommitted: dirty.checked });
      close();
      toast(t("exp.closed", { id: row.id }));
      await reload();
    }));
  }

  function startDialog() {
    const text = h("input", { type: "text", "aria-label": t("exp.hypothesis"), autocomplete: "off" });
    const ok = h("button", { type: "button", class: "primary", disabled: true }, t("exp.start_go"));
    text.addEventListener("input", () => { ok.disabled = !text.value.trim(); });
    const close = dialog({}, h("h3", {}, t("exp.start")), h("p", { class: "hint" }, t("exp.start_text")),
      h("label", { class: "field" }, h("span", {}, t("exp.hypothesis")), text),
      h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.cancel")), ok));
    ok.addEventListener("click", act(async () => { const r = await api("POST", "/api/projects/exp/start", { path, hypothesis: text.value.trim() }); close(); await reload(); if (r.note) said(r.id, r.note); }));
  }

  /** What to do first, with its commands: it stays until it is closed. */
  function said(id, note) {
    const close = dialog({}, h("h3", {}, id), h("p", {}, note), h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.close"))));
  }

  const cols = [{ label: t("exp.col_id") }, { label: t("exp.col_state") }, { label: t("exp.col_agent") }, { label: t("exp.col_runs"), r: true },
    { label: t("exp.col_best") }, { label: t("exp.col_verdict") }, { label: t("exp.col_mlflow") }, { label: "" }];
  const rows = data.experiments.map((r) => {
    const active = r.state === "active";
    const btn = (label, fn, extra) => h("button", { type: "button", class: "chip", onclick: act(fn), ...extra }, label);
    return h("tr", {},
      h("td", {}, h("strong", {}, r.id), " ", h("span", { class: "muted" }, r.hypothesis), h("div", { class: "mono muted" }, r.branch + " +" + r.ahead + "/-" + r.behind)),
      h("td", { class: r.state === "merged" ? "good" : r.state === "rejected" ? "bad" : "" }, t("exp.state." + r.state), r.dirty ? " · " + t("exp.dirty") : "", r.running ? " · " + t("exp.running") : ""),
      h("td", {}, r.agent || "—"), h("td", { class: "r num" }, String(r.runs)), h("td", { class: "num" }, bestText(r)),
      h("td", {}, r.provisional.text, r.last_validate ? h("div", { class: "hint" }, r.last_validate.ok ? t("exp.last_ok") : t("exp.last_failed")) : null),
      h("td", {}, r.mlflow ? h("a", { href: r.mlflow.url, target: "_blank", rel: "noopener noreferrer" }, t("exp.mlflow")) : h("span", { class: "muted" }, "—")),
      h("td", {}, active ? h("div", { class: "row" },
        btn(t("exp.validate"), () => doValidate(r)),
        btn(t("exp.merge"), () => mergeDialog(r), { disabled: !!r.merge_ready, title: r.merge_ready || t("exp.merge_title", { id: r.id }) }),
        btn(t("exp.update"), () => update(r)), btn(t("exp.close"), () => closeDialog(r))) : null));
  });
  const approvals = data.approvals.length ? h("section", { class: "card" }, h("h2", {}, t("exp.requests")), h("p", { class: "hint" }, t("exp.requests_hint")),
    h("ul", { class: "plain" }, data.approvals.map((a) => h("li", { class: "change" }, h("strong", {}, t("exp.request", { action: a.action, id: a.exp })), " ", h("span", { class: "muted" }, a.hypothesis),
      h("div", { class: "mono muted" }, JSON.stringify(a.args)),
      h("div", { class: "row" },
        h("button", { type: "button", class: "primary", onclick: act(async () => { await api("POST", "/api/projects/exp/approval", { path, id: a.id, allow: true }); await reload(); }) }, t("exp.allow")),
        h("button", { type: "button", onclick: act(async () => { await api("POST", "/api/projects/exp/approval", { path, id: a.id, allow: false }); await reload(); }) }, t("exp.deny"))))))) : null;
  shell(main, [
    h("div", { class: "row u-margin-bottom-12px" }, h("button", { type: "button", class: "primary", onclick: startDialog }, t("exp.start")),
      h("span", { class: "hint" }, data.protect_main ? t("exp.protected", { target: data.target }) : t("exp.unprotected", { target: data.target }))),
    approvals,
    rows.length ? table(cols, rows, 900) : empty(t("exp.none")),
    out,
    data.other_worktrees.length ? h("p", { class: "hint" }, t("exp.others", { n: data.other_worktrees.length })) : null], cur);
};
