/* The sections that are not built yet (Projects, Editor, Toolbox, Examples) are real pages: they say what is
 * coming and link to the page that does the job today, so every top-bar entry leads somewhere useful. */

import { ctaLink, head } from "../components.js";
import { h, put, t } from "../core.js";

/* section -> the pages that cover it today (label, href) */
const TODAY = {
  projects: () => [[t("nav.files"), "#/projects/files"], [t("ws.title"), "#/settings/workspace"]],
  editor: () => [[t("nav.files"), "#/projects/files"], [t("nav.commands"), "#/toolbox/commands"]],
  toolbox: () => [[t("nav.trials"), "#/toolbox/trials"], [t("nav.jobs"), "#/toolbox/jobs"], [t("nav.commands"), "#/toolbox/commands"]],
  examples: () => [[t("nav.home"), "#/home"], [t("nav.files"), "#/projects/files"]],
};

/** A page factory: viewComing("editor") is the view of #/editor. The texts are coming.<section>.title|lead|soon. */
export function viewComing(section) {
  return async (main) => {
    put(main, h("div", { class: "coming" },
      h("span", { class: "tag" }, t("coming.badge")),
      head(t("coming." + section + ".title"), t("coming." + section + ".lead")),
      h("section", { class: "card" }, h("h2", {}, t("coming.soon")), h("p", {}, t("coming." + section + ".soon"))),
      h("section", { class: "card u-margin-top-20px" }, h("h2", {}, t("coming.today")),
        h("div", { class: "row" }, TODAY[section]().map(([label, href], i) => ctaLink(href, label, i === 0))))));
  };
}
