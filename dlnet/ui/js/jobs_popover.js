/* The Jobs indicator of the top bar: a button with the running count (chrome.js keeps the badge) that opens a
 * small popover with the latest jobs. Esc or a click outside closes it and the focus goes back to the button. */

import { api } from "./api.js";
import { jobItem } from "./components.js";
import { busy, h, put, t } from "./core.js";

const SHOWN = 8;

export function initJobsPopover() {
  const btn = document.getElementById("jobs-toggle");
  const pop = document.getElementById("jobs-pop");
  const close = (back) => {
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    if (back) btn.focus();
  };
  async function open() {
    pop.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    put(pop, h("h3", { id: "jobs-pop-title" }, t("jobs.pop_title")), h("p", { class: "hint" }, t("common.loading")));
    try {
      const jobs = (await api("GET", "/api/jobs")).jobs || [];
      const shown = [...jobs.filter((j) => busy(j.status)), ...jobs.filter((j) => !busy(j.status))].slice(0, SHOWN);
      put(pop, h("h3", { id: "jobs-pop-title" }, t("jobs.pop_title")),
        shown.length ? h("div", { class: "list" }, shown.map((j) => jobItem(j))) : h("p", { class: "hint" }, t("jobs.pop_empty")),
        h("p", {}, h("a", { href: "#/toolbox/jobs" }, t("jobs.pop_all"))));
    } catch (e) { put(pop, h("h3", { id: "jobs-pop-title" }, t("jobs.pop_title")), h("p", { class: "bad", role: "alert" }, e.message)); }
  }
  btn.addEventListener("click", () => (pop.hidden ? open() : close(true)));
  pop.addEventListener("click", (e) => { if (e.target.closest("a")) close(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) close(true); });
  document.addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target) && !btn.contains(e.target)) close(false); });
  window.addEventListener("hashchange", () => close(false));
  return { toggle: () => btn.click() };
}
