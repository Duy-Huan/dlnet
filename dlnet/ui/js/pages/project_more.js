/* Worktrees, GitHub (read-only issues / PRs / releases; visibility changes need the visibility typed back)
 * and Project health (`dlnet project check`). */

import { api } from "../api.js";
import { act, empty, kv, table, toast } from "../components.js";
import { h, t } from "../core.js";
import { current, formDialog, loadProjects, noGit, noProject, query, shell, typedDialog } from "./project_common.js";

/** `what`: the text of the page for a project without version control (what it would show). */
async function withProject(main, params, build, what) {
  const cur = current(await loadProjects(), params);
  if (!cur) { shell(main, noProject()); return; }
  if (cur.state === "no_git") { shell(main, noGit(cur, what()), cur); return; }
  CUR = cur;
  await build(cur.path);
}
let CUR = null;  // the project of the page being drawn
const show = (main, body) => shell(main, body, CUR);

export const viewWorktrees = (main, rest, params) => withProject(main, params, async (path) => {
  const reload = () => viewWorktrees(main, rest, params);
  const { worktrees } = await api("GET", "/api/projects/worktrees" + query(path));
  const cols = [{ label: t("wt.col_branch") }, { label: t("wt.col_path") }, { label: t("wt.col_changes"), r: true }, { label: t("wt.col_notes") }, { label: "" }];
  const base = (p) => p.split(/[\\/]/).pop();
  async function remove(w) {
    let body = { path, op: "remove", name: base(w.path) };
    if (w.dirty) {
      const typed = await typedDialog(t("wt.remove_title"), t("wt.remove_dirty", { n: w.changed_count }), body.name, t("wt.remove"));
      if (typed === null) return;
      body = { ...body, force: true, confirm_name: typed };
    }
    await api("POST", "/api/projects/worktree", body);
    await reload();
  }
  show(main, [
    table(cols, worktrees.map((w) => h("tr", {}, h("td", {}, w.branch.replace(/^refs\/heads\//, ""), w.is_main ? h("span", { class: "tag" }, t("wt.main")) : null),
      h("td", { class: "mono muted" }, w.path), h("td", { class: "r" }, String(w.changed_count)),
      h("td", { class: "warn" }, w.newer_edits_elsewhere ? t("wt.newer") : ""),
      h("td", {}, w.is_main ? null : h("button", { type: "button", class: "chip", onclick: act(() => remove(w)) }, t("wt.remove"))))), 640),
    h("div", { class: "row u-margin-top-12px" }, h("button", { type: "button", class: "primary", onclick: act(async () => {
      const f = await formDialog(t("wt.add_title"), [{ name: "name", label: t("wt.name"), mono: true }, { name: "branch", label: t("wt.branch"), mono: true, placeholder: t("wt.branch_hint") }, { name: "base", label: t("wt.base"), mono: true, placeholder: "main" }], t("wt.add"));
      if (f && f.name) { await api("POST", "/api/projects/worktree", { path, op: "add", ...f }); await reload(); }
    }) }, t("wt.add_title"))),
    h("p", { class: "hint" }, t("wt.hint"))]);
}, () => t("projects.no_git_worktrees"));

export const viewGithub = (main, rest, params) => withProject(main, params, async (path) => {
  const reload = () => viewGithub(main, rest, params);
  const g = await api("GET", "/api/projects/github" + query(path));
  const list = (items, label, line) => h("section", {}, h("h3", {}, label), items.length ? h("ul", { class: "plain" }, items.map((i) => h("li", { class: "change" }, line(i)))) : h("p", { class: "hint" }, t("gh.none")));
  const link = (i) => h("a", { href: i.url, target: "_blank", rel: "noopener noreferrer" }, "#" + i.number + " " + i.title);
  const target = g.repo && g.repo.visibility === "public" ? "private" : "public";
  const repoCard = h("section", { class: "card" }, h("h2", {}, t("gh.repo")),
    g.slug ? h("div", { class: "mono" }, g.slug) : h("p", { class: "hint" }, t("gh.no_remote")),
    g.linked ? [h("p", {}, t("gh.who"), " ", h("strong", { class: g.repo.visibility === "public" ? "warn" : "good" }, g.repo.visibility === "public" ? t("gh.public") : t("gh.private"))),
      h("div", { class: "row" },
        h("button", { type: "button", onclick: act(async () => {
          const typed = await typedDialog(t("gh.vis_title", { vis: target }), t("projects.vis_confirm", { vis: target, repo: g.slug }), target, t("gh.make", { vis: target }));
          if (typed === null) return;
          await api("POST", "/api/projects/visibility", { path, visibility: target, confirm_visibility: typed });
          toast(t("gh.vis_done", { vis: target }));
          await reload();
        }) }, t("gh.make", { vis: target })),
        h("a", { class: "btn", href: g.repo.url, target: "_blank", rel: "noopener noreferrer" }, t("gh.open"))),
      h("p", { class: "hint" }, t("gh.vis_hint"))] : null,
    g.repo_error ? h("p", { class: "bad", role: "alert" }, g.repo_error) : null);
  const account = h("section", { class: "card" }, h("h2", {}, t("gh.account")),
    g.auth.authenticated ? h("p", { class: "good" }, "✓ " + t("gh.signed_in", { account: g.auth.account || "?" }))
      : h("p", {}, g.auth.missing ? t("gh.missing") : t("gh.not_signed_in"), " ", h("code", {}, "gh auth login")));
  show(main, h("div", { class: "two-col" }, h("div", { class: "stack" }, repoCard, account),
    h("section", { class: "card" }, list(g.prs, t("gh.prs"), link), list(g.issues, t("gh.issues"), link),
      list(g.releases, t("gh.releases"), (r) => [h("strong", {}, r.tagName), " ", h("span", { class: "muted" }, r.name || "")]),
      g.errors.map((e) => h("p", { class: "hint" }, e)))));
}, () => t("projects.no_git_github"));

export const viewHealth = (main, rest, params) => withProject(main, params, async (path) => {
  const r = await api("GET", "/api/projects/health" + query(path));
  const c = r.check;
  const rowsOf = (items) => items.map((i) => h("tr", {}, h("td", {}, i.kind), h("td", { class: "mono" }, i.path || i.entry || ""),
    h("td", {}, i.pattern || (i.size ? String(i.size) : "") || i.ext || "")));
  const cols = [{ label: t("health.kind") }, { label: t("health.where") }, { label: t("health.detail") }];
  show(main, [
    h("p", { class: c.ok ? "good" : "bad", role: "status" }, (c.ok ? "✓ " : "✕ ") + (c.ok ? t("health.ok", { w: c.warnings.length, files: c.checked_files }) : t("health.failed", { n: c.errors.length, w: c.warnings.length, files: c.checked_files }))),
    c.errors.length ? [h("h2", {}, t("health.errors")), table(cols, rowsOf(c.errors), 560)] : null,
    c.warnings.length ? [h("h2", {}, t("health.warnings")), table(cols, rowsOf(c.warnings), 560)] : null,
    c.lfs_hints.length ? [h("h2", {}, t("health.lfs")), h("ul", { class: "plain" }, c.lfs_hints.map((x) => h("li", {}, x)))] : null,
    !c.errors.length && !c.warnings.length ? empty(t("health.clean")) : null,
    h("section", { class: "card u-margin-top-16px" }, h("h2", {}, t("health.config")),
      Object.keys(r.config).length ? Object.entries(r.config).map(([k, v]) => kv(k, String(v))) : h("p", { class: "hint" }, t("health.no_config")))]);
}, () => t("projects.no_git_health"));
