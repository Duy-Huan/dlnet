import { api } from "../api.js";
import { loadState } from "../chrome.js";
import { act, head, pickPath, toast } from "../components.js";
import { S, h, t } from "../core.js";

export async function viewWorkspace(main) {
  const newName = h("input", { type: "text", class: "mono", placeholder: t("ws.new_placeholder"), "aria-label": t("ws.new_name") });
  async function openWs(path, create) {
    try {
      await api("POST", "/api/workspace", { path, create });
      await loadState();
      toast(t("ws.opened", { path: S.state.workspace }));
      location.hash = "#/start";
    } catch (e) { toast(e.message); }
  }
  const recent = S.state.recent || [];
  main.replaceChildren(
    head(t("ws.title"), t("ws.lead")),
    h("div", { class: "card" }, h("h2", {}, t("ws.current_title")), h("div", { class: "mono", style: "overflow-wrap:anywhere" }, S.state.workspace),
      h("div", { class: "row", style: "margin-top:12px" },
        h("button", { type: "button", class: "primary", onclick: async () => { const p = await pickPath("folder", S.state.workspace); if (p) openWs(p, false); } }, t("ws.choose")),
        h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: "." })) }, t("common.reveal")))),
    h("section", {}, h("h2", {}, t("ws.recent")),
      recent.length ? h("div", { class: "list card", style: "padding:6px" }, recent.map((p) => h("button", { class: "item" + (p === S.state.workspace ? " on" : ""), type: "button", onclick: () => openWs(p, false) },
        h("span", { class: "mono" }, p), p === S.state.workspace ? h("span", { class: "meta" }, t("ws.current")) : null)))
        : h("p", { class: "hint" }, t("ws.no_recent"))),
    h("section", {}, h("h2", {}, t("ws.create")),
      h("div", { class: "row" }, newName, h("button", { type: "button", onclick: async () => {
        const n = newName.value.trim();
        if (!/^[\w.-]+$/.test(n)) { toast(t("ws.bad_name")); return; }
        const parent = await pickPath("folder", S.state.workspace.replace(/[\\/][^\\/]*$/, ""));
        if (parent) openWs(parent.replace(/[\\/]$/, "") + "/" + n, true);
      } }, t("ws.create_btn"))),
      h("p", { class: "hint" }, t("ws.create_hint"))));
}
