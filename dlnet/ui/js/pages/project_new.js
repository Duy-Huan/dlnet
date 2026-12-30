/* New project wizard: name and folder, empty or template (super-resolution asks for the scene), git init (main + dev), agent memory, Git LFS and
 * GitHub none / public / private. A GitHub repository is created only after its visibility is typed back. */

import { api } from "../api.js";
import { act, head, pickPath, toast } from "../components.js";
import { S, h, put, store, t } from "../core.js";
import { typedDialog } from "./project_common.js";

export async function viewProjectNew(main) {
  const name = h("input", { type: "text", class: "mono", autocomplete: "off", "aria-label": t("pnew.name") });
  const folder = h("input", { type: "text", class: "mono", "aria-label": t("pnew.folder"), value: S.state.workspace.replace(/[\\/][^\\/]*$/, "") });
  const template = h("select", { "aria-label": t("pnew.template") },
    h("option", { value: "empty" }, t("pnew.tpl_empty")), h("option", { value: "tabular" }, t("pnew.tpl_tabular")),
    h("option", { value: "image" }, t("pnew.tpl_image")), h("option", { value: "hsi" }, t("pnew.tpl_hsi")),
    h("option", { value: "hsi-sr" }, t("pnew.tpl_hsi_sr")));
  const data = h("input", { type: "text", class: "mono", "aria-label": t("pnew.sr_data") });
  const key = h("input", { type: "text", class: "mono", autocomplete: "off", "aria-label": t("pnew.sr_key") });
  const scale = h("input", { type: "number", min: "2", step: "1", value: "4", "aria-label": t("pnew.sr_scale") });
  const sr = h("fieldset", { class: "field", hidden: true }, h("legend", {}, t("pnew.sr_title")),
    h("div", { class: "field" }, h("span", {}, t("pnew.sr_data")),
      h("div", { class: "row" }, data, h("button", { type: "button", onclick: async () => { const p = await pickPath("file", data.value); if (p) data.value = p; } }, t("ws.choose"))),
      h("p", { class: "hint" }, t("pnew.sr_data_hint"))),
    h("label", { class: "field" }, h("span", {}, t("pnew.sr_key")), key, h("p", { class: "hint" }, t("pnew.sr_key_hint"))),
    h("label", { class: "field" }, h("span", {}, t("pnew.sr_scale")), scale));
  const check = (label, on) => { const i = h("input", { type: "checkbox", checked: on }); return [i, h("label", { class: "check" }, i, " ", label)]; };
  const [git, gitL] = check(t("pnew.git"), true);
  const [mem, memL] = check(t("pnew.memory"), true);
  const [lfs, lfsL] = check(t("pnew.lfs"), true);
  template.addEventListener("change", () => {
    const on = template.value === "hsi-sr";
    sr.hidden = !on;
    memL.hidden = lfsL.hidden = on; /* this template always has both */
  });
  const radio = (value, label, on) => h("label", { class: "check" }, h("input", { type: "radio", name: "gh", value, checked: on }), " ", label);
  const radios = [radio("none", t("pnew.gh_none"), true), radio("public", t("pnew.gh_public"), false), radio("private", t("pnew.gh_private"), false)];
  const err = h("p", { class: "field-error", role: "alert" });
  const vis = () => main.querySelector('input[name="gh"]:checked').value;
  async function create() {
    err.textContent = "";
    const body = { name: name.value.trim(), folder: folder.value.trim(), template: template.value, git: git.checked,
      agent_memory: mem.checked, lfs: lfs.checked, github: vis() };
    if (body.template === "hsi-sr") Object.assign(body, { data: data.value.trim(), cube_key: key.value.trim(), scale: scale.value });
    if (body.github !== "none") {
      const typed = await typedDialog(t("pnew.confirm_title", { vis: body.github }), t("pnew.confirm_text", { vis: body.github, name: body.name }), body.github, t("pnew.create"));
      if (typed === null) return;
      body.confirm_visibility = typed;
    }
    try {
      const r = await api("POST", "/api/projects/new", body);
      store("project", r.project.path);
      if (r.project.data) toast(r.project.data);
      if (r.github_error) toast(t("pnew.gh_failed", { error: r.github_error }));
      location.hash = "#/projects/git?p=" + encodeURIComponent(r.project.path);
    } catch (e) { err.textContent = e.message; }
  }
  put(main, head(t("pnew.title"), t("pnew.lead")),
    h("form", { class: "card", onsubmit: (e) => { e.preventDefault(); } },
      h("label", { class: "field" }, h("span", {}, t("pnew.name")), name, h("p", { class: "hint" }, t("pnew.name_hint"))),
      h("div", { class: "field" }, h("span", {}, t("pnew.folder")),
        h("div", { class: "row" }, folder, h("button", { type: "button", onclick: async () => { const p = await pickPath("folder", folder.value); if (p) folder.value = p; } }, t("ws.choose")))),
      h("label", { class: "field" }, h("span", {}, t("pnew.template")), template), sr,
      h("div", { class: "field" }, h("span", {}, t("pnew.options")), gitL, memL, lfsL),
      h("fieldset", { class: "field" }, h("legend", {}, t("pnew.github")), radios, h("p", { class: "hint" }, t("pnew.gh_hint"))),
      err,
      h("div", { class: "row" }, h("button", { type: "submit", class: "primary", onclick: act(create) }, t("pnew.create")),
        h("a", { class: "btn", href: "#/projects" }, t("common.cancel")))));
}
