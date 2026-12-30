/* Git and Sync: commit graph with branch lanes and a row for uncommitted changes, changes with checkboxes
 * (Commit / Commit and Push / Push), branch switcher, live diff with per-hunk revert, conflicts with
 * per-hunk choices, versions and stash. A push is never forced; a refused push says why. */

import { api } from "../api.js";
import { act, dialog, empty, toast } from "../components.js";
import { ago, h, put, t } from "../core.js";
import { confirmDialog, current, formDialog, laneSvg, loadProjects, noGit, noProject, query, shell } from "./project_common.js";

const post = (route, body) => api("POST", "/api/projects/" + route, body);
const choices = () => [["mine", t("git.choice_mine")], ["theirs", t("git.choice_theirs")], ["both", t("git.choice_both")], ["both-reversed", t("git.choice_both_reversed")]];

export async function viewProjectGit(main, rest, params) {
  const rows = await loadProjects();
  const cur = current(rows, params);
  if (!cur) { shell(main, noProject()); return; }
  if (cur.state === "no_git") { shell(main, noGit(cur, t("projects.no_git_git")), cur); return; }
  const path = cur.path;
  let limit = 40;
  let picked = null;
  const reload = () => draw();

  async function draw() {
    const st = await api("GET", "/api/projects/git" + query(path) + "&limit=" + limit);
    const diffBox = h("section", { class: "card", hidden: true });
    const checked = new Set(st.changed.filter((f) => !st.conflicts.includes(f.path)).map((f) => f.path));
    const message = h("input", { type: "text", "aria-label": t("git.message"), placeholder: t("git.message") });
    const refused = h("p", { class: "bad", role: "alert" });

    async function showDiff(file) {
      picked = file;
      diffBox.hidden = false;
      const d = await api("GET", "/api/projects/diff" + query(path) + "&file=" + encodeURIComponent(file));
      put(diffBox, h("h2", {}, t("git.diff", { file })),
        d.binary ? h("p", { class: "hint" }, t("git.binary")) : null,
        !d.hunks.length && !d.binary ? h("p", { class: "hint" }, t("git.no_diff")) : null,
        d.hunks.map((hk) => h("div", { class: "hunk" },
          h("div", { class: "hunk-head" }, h("span", { class: "mono" }, hk.header),
            d.revertable ? h("button", { type: "button", class: "chip", onclick: act(async () => {
              if (await confirmDialog(t("git.revert_title"), t("git.revert_confirm", { file }), t("git.revert_hunk"), true)) {
                await post("revert", { path, file, hunk: hk.index, confirm: true });
                await reload();
              }
            }) }, t("git.revert_hunk")) : null),
          h("pre", { class: "code diff" }, hk.lines.map((ln) => h("span", { class: "dl " + (ln[0] === "+" ? "add" : ln[0] === "-" ? "del" : "ctx") }, ln + "\n"))))),
        d.revertable ? h("div", { class: "row" }, h("button", { type: "button", onclick: act(async () => {
          if (await confirmDialog(t("git.revert_title"), t("git.revert_confirm", { file }), t("git.revert_file"), true)) {
            await post("revert", { path, file, confirm: true });
            await reload();
          }
        }) }, t("git.revert_file"))) : null);
    }

    async function doCommit(push) {
      const files = [...main.querySelectorAll(".changes input[type=checkbox][data-path]")].filter((i) => i.checked).map((i) => i.dataset.path);
      refused.textContent = "";
      let r;
      try { r = await post("commit", { path, message: message.value, files, push }); } catch (e) { refused.textContent = e.message; return; }
      toast(t("git.committed", { sha: r.commit.short }));
      if (r.push_error) {
        if (/project check failed/.test(r.push_error)) await pushWithReason();
        else { refused.textContent = t("git.push_refused", { error: r.push_error }); return; }
      }
      await reload();
    }
    async function pushWithReason() {
      const f = await formDialog(t("git.check_failed_title"), [{ name: "reason", label: t("git.override_reason") }], t("git.push"));
      if (!f || !f.reason) return;
      await post("push", { path, override_reason: f.reason });
      toast(t("git.pushed"));
    }
    async function doPush() {
      try { await post("push", { path }); toast(t("git.pushed")); await reload(); }
      catch (e) {
        if (/project check failed/.test(e.message)) { await pushWithReason(); await reload(); } else refused.textContent = t("git.push_refused", { error: e.message });
      }
    }
    async function doPull() {
      const r = await post("pull", { path });
      toast(r.ok ? t("git.pulled") : t("git.pull_conflicts", { n: r.conflicts.length }));
      await reload();
    }
    async function switchTo(name) {
      let stash = false;
      if (st.uncommitted) {
        if (!(await confirmDialog(t("git.switch_title"), t("git.switch_stash", { name }), t("git.switch_do")))) { await reload(); return; }
        stash = true;
      }
      await post("branch", { path, op: "switch", name, stash });
      await reload();
    }
    async function newBranch() {
      const f = await formDialog(t("git.new_branch"), [{ name: "name", label: t("git.branch_name"), mono: true }], t("git.create"));
      if (f && f.name) { await post("branch", { path, op: "create", name: f.name }); await reload(); }
    }

    const branchSel = h("select", { "aria-label": t("git.branch"), onchange: act(async (e) => { await switchTo(e.target.value); }) },
      st.branches.map((b) => h("option", { value: b.name, selected: b.current }, b.name)));
    const ahead = st.ahead;

    /* ---- commit graph */
    const width = Math.max(1, st.lane_count);
    const graph = h("div", { class: "graph-list", role: "list" },
      st.uncommitted ? h("div", { class: "graph-row dirty", role: "listitem" }, laneSvg({ col: st.log.length ? st.log[0].col : 0, into: [], through: [], out: [] }, width, true),
        h("span", { class: "warn" }, t("git.uncommitted", { n: st.uncommitted }))) : null,
      st.log.map((c) => h("button", { type: "button", class: "graph-row", role: "listitem", onclick: act(() => showCommit(c)) },
        laneSvg(c, width, false), h("span", { class: "mono sha" }, c.short), h("span", { class: "subject" }, c.subject),
        c.branches.map((b) => h("span", { class: "tag ref" }, b)), c.tags.map((tg) => h("span", { class: "tag ok-tag" }, tg)),
        c.refs.some((r) => r.startsWith("HEAD")) ? h("span", { class: "tag head-tag" }, t("git.head")) : null,
        h("span", { class: "meta" }, c.author + ", " + ago(Date.parse(c.date) / 1000)))));
    async function showCommit(c) {
      const d = await api("GET", "/api/projects/diff" + query(path) + "&rev=" + c.hash);
      const close = dialog({}, h("h3", {}, c.short + " " + c.subject),
        h("ul", { class: "plain" }, d.files.map((f) => h("li", {}, h("span", { class: "tag" }, f.status), " ", h("span", { class: "mono" }, f.path)))),
        h("pre", { class: "code diff" }, d.diff.split("\n").map((ln) => h("span", { class: "dl " + (ln[0] === "+" ? "add" : ln[0] === "-" ? "del" : "ctx") }, ln + "\n"))),
        h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.close"))));
    }

    /* ---- changes */
    const all = h("input", { type: "checkbox", checked: true, "aria-label": t("git.select_all"), onchange: (e) => { for (const i of main.querySelectorAll(".changes input[data-path]")) i.checked = e.target.checked; } });
    const changes = h("section", { class: "card changes" }, h("h2", {}, t("git.changes")),
      st.changed.length ? [h("label", { class: "check" }, all, " ", t("git.select_all")),
        h("ul", { class: "plain" }, st.changed.map((f) => h("li", { class: "change" },
          h("input", { type: "checkbox", checked: checked.has(f.path), "data-path": f.path, "aria-label": f.path }),
          h("span", { class: "tag" }, f.status.trim() || "?"),
          h("button", { type: "button", class: "linkish mono", onclick: act(() => showDiff(f.path)) }, f.path))))] : h("p", { class: "hint" }, t("git.clean")),
      message,
      h("div", { class: "row u-margin-top-12px" },
        h("button", { type: "button", onclick: act(() => doCommit(false)), disabled: !st.changed.length }, t("git.commit")),
        h("button", { type: "button", class: "primary", onclick: act(() => doCommit(true)), disabled: !st.changed.length || !Object.keys(st.remotes).length }, t("git.commit_push")),
        h("button", { type: "button", onclick: act(doPush), disabled: !Object.keys(st.remotes).length }, t("git.push_n", { n: ahead }))),
      refused, h("p", { class: "hint" }, t("git.never_forced")));

    /* ---- conflicts */
    let conflictCard = null;
    if (st.merging) {
      const c = await api("GET", "/api/projects/conflicts" + query(path));
      conflictCard = h("section", { class: "card conflicts" }, h("h2", {}, t("git.conflicts")), h("p", { class: "warn" }, t("git.conflicts_lead")),
        c.files.map((f) => h("div", {}, h("h3", { class: "mono" }, f.path),
          f.kind === "text" ? null : h("p", { class: "hint" }, f.kind === "whole" ? t("git.whole_file") : t("git.no_markers")),
          f.kind === "text" ? null : h("div", { class: "row" }, (f.kind === "whole" ? choices().slice(0, 2) : [["mine", t("git.mark_resolved")]]).map(([choice, label]) => h("button", { type: "button", onclick: act(async () => {
            await post("resolve", { path, file: f.path, choice });
            await reload();
          }) }, label))),
          f.hunks.map((hk) => h("div", { class: "hunk" },
            h("div", { class: "two-sides" },
              h("div", {}, h("div", { class: "hint" }, t("git.side_mine", { label: hk.ours_label })), h("pre", { class: "code diff" }, hk.ours)),
              h("div", {}, h("div", { class: "hint" }, t("git.side_theirs", { label: hk.theirs_label })), h("pre", { class: "code diff" }, hk.theirs))),
            h("div", { class: "row" }, choices().map(([choice, label]) => h("button", { type: "button", onclick: act(async () => {
              await post("resolve", { path, file: f.path, hunk: hk.index, choice });  // indices come fresh from the file, so they stay right after each choice
              await reload();
            }) }, label)))))),
        ),
        h("div", { class: "row" }, h("button", { type: "button", class: "primary", disabled: c.files.length > 0, onclick: act(async () => { await post("resolve", { path, complete: true }); toast(t("git.merge_done")); await reload(); }) }, t("git.complete_merge"))));
    }

    /* ---- versions and stash */
    const versions = h("section", { class: "card" }, h("h2", {}, t("git.versions")),
      st.versions.length ? h("ul", { class: "plain" }, st.versions.map((v) => h("li", { class: "change" }, h("strong", {}, v.tag), h("span", { class: "muted" }, v.message),
        h("button", { type: "button", class: "chip", onclick: act(async () => {
          if (await confirmDialog(t("git.restore_title"), t("git.restore_text", { tag: v.tag }), t("git.restore_do"))) { await post("version", { path, op: "restore", tag: v.tag }); await reload(); }
        }) }, t("git.go_back"))))) : h("p", { class: "hint" }, t("git.no_versions")),
      h("button", { type: "button", onclick: act(async () => {
        const f = await formDialog(t("git.create_version"), [{ name: "tag", label: t("git.tag"), mono: true, placeholder: "v1.0" }, { name: "message", label: t("git.tag_message") }], t("git.create"));
        if (f && f.tag) { await post("version", { path, op: "create", tag: f.tag, message: f.message }); await reload(); }
      }) }, t("git.create_version")), h("p", { class: "hint" }, t("git.go_back_hint")));
    const stashes = h("section", { class: "card" }, h("h2", {}, t("git.stash")),
      st.stashes.length ? h("ul", { class: "plain" }, st.stashes.map((s) => h("li", { class: "change" }, h("span", { class: "muted" }, s.message),
        h("button", { type: "button", class: "chip", onclick: act(async () => { await post("stash", { path, op: "apply", ref: s.ref }); await reload(); }) }, t("git.apply")),
        h("button", { type: "button", class: "chip", onclick: act(async () => {
          if (await confirmDialog(t("git.drop_title"), t("git.drop_text"), t("git.drop"), true)) { await post("stash", { path, op: "drop", ref: s.ref, confirm: true }); await reload(); }
        }) }, t("git.drop"))))) : h("p", { class: "hint" }, t("git.no_stash")),
      h("button", { type: "button", disabled: !st.uncommitted, onclick: act(async () => { await post("stash", { path, op: "save" }); await reload(); }) }, t("git.stash_save")),
      h("p", { class: "hint" }, t("git.backup_hint")));

    shell(main, [
      h("div", { class: "row split u-margin-bottom-12px" },
        h("div", { class: "row" }, h("strong", {}, st.name), h("span", { class: "tag" }, st.branch), h("span", { class: "muted" }, t("git.changes_n", { n: st.uncommitted }))),
        h("div", { class: "row" }, branchSel, h("button", { type: "button", onclick: act(newBranch) }, t("git.new_branch")),
          h("button", { type: "button", onclick: act(doPull), disabled: !Object.keys(st.remotes).length }, t("git.pull")))),
      conflictCard,
      h("div", { class: "two-col" },
        h("section", { class: "card" }, h("h2", {}, t("git.graph")), h("p", { class: "hint" }, t("git.graph_hint")), graph,
          st.log.length >= limit ? h("button", { type: "button", onclick: () => { limit += 40; reload(); } }, t("git.load_more")) : null,
          !st.log.length ? empty(t("git.no_commits")) : null),
        h("div", { class: "stack" }, changes, diffBox)),
      h("div", { class: "two-col" }, versions, stashes)], cur);
    if (picked && st.changed.some((f) => f.path === picked)) await showDiff(picked);
  }
  await draw();
}
