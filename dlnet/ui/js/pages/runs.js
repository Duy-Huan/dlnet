import { api } from "../api.js";
import { ROW_CAP, clickRow, ctaLink, empty, moreRow, rowLink, table } from "../components.js";
import { S, ago, busy, fmt, h, poll, put, statusEl, t } from "../core.js";

export async function viewRuns(main) {
  const body = h("tbody");
  const lead = h("p", { class: "lead" });
  const search = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: () => { cap = ROW_CAP; draw(); } });
  let runs = [];
  let cap = ROW_CAP;
  put(main, 
    h("div", { class: "head" }, h("div", {}, h("h1", {}, t("runs.title")), lead),
      h("div", { class: "row" }, search, h("a", { class: "btn primary", href: "#/home/new" }, t("runs.new")))),
    table([{ label: t("runs.col.run") }, { label: t("runs.col.top1") }, { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 },
      { label: t("runs.col.when") }, { label: t("runs.col.status"), r: 1 }], body, 760),
    h("p", { class: "hint mono gap-top-lg" }, "dlnet ui --workspace " + S.state.workspace));
  function draw() {
    const q = search.value.trim().toLowerCase();
    const shown = runs.filter((r) => !q || [r.name, r.task, r.top1].join(" ").toLowerCase().includes(q));
    if (!shown.length) {
      put(body, h("tr", {}, h("td", { colspan: 6 }, runs.length ? empty(t("common.no_match")) : empty(t("runs.empty"), ctaLink("#/home/new", t("runs.new"), true), ctaLink("#/projects/files", t("overview.add_data"))))));
      return;
    }
    put(body, ...shown.slice(0, cap).map((r) => {
      const sub = [r.task, r.budget, r.papers ? t("runs.papers", { n: r.papers }) : null].filter(Boolean).join(" · ");
      const href = "#/results/run/" + encodeURIComponent(r.name);
      return clickRow(href,
        h("td", {}, rowLink(href, r.name), h("span", { class: "sub" }, sub || r.path)),
        h("td", {}, busy(r.status) ? h("span", { class: "muted mono small" }, (r.progress || "").slice(0, 80)) : h("span", { class: "mono small" }, r.top1 || "—"),
          r.reason && !busy(r.status) && ["failed", "lost", "cancelled"].includes(r.status) ? h("span", { class: "sub bad-text", title: r.reason }, r.reason.slice(0, 90)) : null),
        h("td", { class: "r num" }, fmt(r.val), r.val_std ? h("span", { class: "pm" }, " ±" + fmt(r.val_std)) : null),
        h("td", { class: "r num" }, fmt(r.test)),
        h("td", { class: "muted" }, ago(r.modified)),
        h("td", { class: "r" }, statusEl(r.status)));
    }), shown.length > cap ? moreRow(6, shown.length - cap, () => { cap += ROW_CAP; draw(); }) : null);
  }
  async function load() {
    runs = (await api("GET", "/api/runs")).runs;
    lead.textContent = t("runs.lead", { n: runs.length });
    draw();
    return runs.some((r) => busy(r.status));
  }
  if (await load()) poll(async () => (await load()) ? true : "stop", () => S.view === "results", 5000, 20000);
}

export function verdictText(v) {
  const k = { better: "better", worse: "worse", "no significant difference": "same", "not tested": "untested" }[v];
  return k ? t("verdict." + k) : "—";
}
