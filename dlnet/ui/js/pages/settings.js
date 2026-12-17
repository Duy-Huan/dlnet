/* Settings: the general page (theme, workspace, keyboard) and the doors to the pages that used to be Connect
 * and System (AI clients, health check, updates, workspace switcher). */

import { head } from "../components.js";
import { setTheme } from "../chrome.js";
import { S, VERSION, h, put, store, t } from "../core.js";

const THEMES = ["auto", "light", "dark"];

export async function viewSettings(main) {
  const keys = [["Alt+1…6", t("settings.key_sections")], ["Alt+J", t("settings.key_jobs")], ["Alt+C", t("settings.key_chat")], ["Alt+S", t("settings.key_settings")]];
  const draw = () => {
    const now = store("theme") || "auto";
    put(main,
      head(t("settings.title"), t("settings.lead")),
      h("section", { class: "settings-block" }, h("h2", {}, t("settings.appearance")),
        h("div", { class: "row", role: "group", "aria-label": t("chrome.theme") }, THEMES.map((k) => h("button", { type: "button", class: "choice" + (k === now ? " on" : ""),
          "aria-pressed": k === now ? "true" : "false", onclick: () => { setTheme(k); draw(); } }, t("theme." + k))))),
      h("section", { class: "settings-block" }, h("h2", {}, t("settings.workspace")),
        h("p", { class: "mono" }, S.state.workspace), h("a", { class: "btn", href: "#/settings/workspace" }, t("settings.change_workspace"))),
      h("section", { class: "settings-block" }, h("h2", {}, t("settings.more")),
        h("div", { class: "row" }, h("a", { class: "btn", href: "#/settings/ai" }, t("nav.ai")), h("a", { class: "btn", href: "#/settings/system" }, t("nav.system")))),
      h("section", { class: "settings-block" }, h("h2", {}, t("settings.keyboard")),
        h("ul", { class: "plain" }, keys.map(([k, label]) => h("li", {}, h("kbd", {}, k), " ", label)))),
      h("p", { class: "hint gap-top-lg" }, t("settings.version", { v: VERSION })));
  };
  draw();
}
