/* Projects: the registered project folders with branch, changes, GitHub link and sync state. */

import { clickRow, table } from "../components.js";
import { h, put, store, t } from "../core.js";
import { loadProjects, noProject, shell } from "./project_common.js";

const STATE = {
  up_to_date: () => t("projects.state_up_to_date"), ahead: () => t("projects.state_ahead"), behind: () => t("projects.state_behind"),
  diverged: () => t("projects.state_diverged"), missing: () => t("projects.state_missing"), no_git: () => t("projects.state_no_git"),
};

export async function viewProjects(main, rest, params) {
  const rows = await loadProjects();
  const filter = h("input", { type: "search", "aria-label": t("projects.search"), placeholder: t("projects.search") });
  const body = h("tbody", {});
  const cols = [{ label: t("projects.col_name") }, { label: t("projects.col_path") }, { label: t("projects.col_branch") },
    { label: t("projects.col_changes"), r: true }, { label: t("projects.col_github") }, { label: t("projects.col_state") }, { label: "" }];
  const draw = () => {
    const q = filter.value.toLowerCase();
    const shown = rows.filter((r) => !q || (r.name + " " + r.path).toLowerCase().includes(q));
    put(body, shown.map((r) => {
      const href = "#/projects/git?p=" + encodeURIComponent(r.path);
      const link = h("a", { class: "rowlink", href, onclick: () => store("project", r.path) }, r.name, store("project") === r.path ? " *" : "");
      return clickRow(href, h("td", {}, link), h("td", { class: "mono muted" }, r.path), h("td", {}, r.branch || "—"),
        h("td", { class: "r" }, String(r.changed_count)),
        h("td", {}, r.github ? h("a", { href: r.github_url, target: "_blank", rel: "noopener noreferrer" }, r.github) : h("span", { class: "muted" }, t("projects.not_linked"))),
        h("td", { class: r.state === "up_to_date" ? "good" : "warn" }, STATE[r.state]()),
        h("td", {}, h("a", { href: "#/editor" }, t("projects.open_editor"))));
    }));
  };
  filter.addEventListener("input", draw);
  draw();
  shell(main, rows.length ? [h("div", { class: "row u-margin-bottom-12px" }, filter), table(cols, body, 760), h("p", { class: "hint" }, t("projects.current_hint"))] : noProject());
}
