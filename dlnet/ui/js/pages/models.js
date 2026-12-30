import { api, fileUrl } from "../api.js";
import { ROW_CAP, clickRow, ctaLink, empty, head, moreRow, rowLink, table } from "../components.js";
import { picker } from "../compare.js";
import { count, fmt, h, put, store, t } from "../core.js";
import { noiseLegend, score } from "../scores.js";

export async function viewModels(main) {
  const { models } = await api("GET", "/api/models");
  const runs = [...new Set(models.map((m) => m.run))];
  const st = { q: "", run: "", sort: store("models_sort") || "recent" };
  const body = h("tbody");
  let cap = ROW_CAP;
  const pick = picker();
  const search = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: (e) => { st.q = e.target.value.toLowerCase(); cap = ROW_CAP; draw(); } });
  const runSel = h("select", { "aria-label": t("models.run"), onchange: (e) => { st.run = e.target.value; cap = ROW_CAP; draw(); } },
    h("option", { value: "" }, t("models.all_runs")), runs.map((r) => h("option", { value: r }, r)));
  const sortSel = h("select", { "aria-label": t("models.sort"), onchange: (e) => { st.sort = e.target.value; store("models_sort", st.sort); cap = ROW_CAP; draw(); } },
    ["recent", "val", "test", "params"].map((k) => h("option", { value: k, selected: st.sort === k ? "selected" : null }, t("models.sort." + k))));
  function draw() {
    let rows = models.filter((m) => (!st.run || m.run === st.run) && (!st.q || [m.name, m.run, m.family, m.task].join(" ").toLowerCase().includes(st.q)));
    const key = { val: (m) => -(m.val ?? -Infinity), test: (m) => -(m.test ?? -Infinity), params: (m) => m.params ?? Infinity }[st.sort];
    if (key) rows = rows.slice().sort((a, b) => key(a) - key(b));
    put(body, ...(rows.length ? [...rows.slice(0, cap).map((m) => clickRow("#/results/model/" + encodeURIComponent(m.run + "/" + m.name),
      m.package ? pick.cell(m.package, m.name) : h("td", {}),
      h("td", {}, m.diagram ? h("img", { class: "thumb", src: fileUrl(m.diagram), alt: "", loading: "lazy" }) : h("span", { class: "tag" }, "—")),
      h("td", {}, rowLink("#/results/model/" + encodeURIComponent(m.run + "/" + m.name), h("span", { class: "mono" }, m.name)), h("span", { class: "sub" }, [m.family, m.task].filter(Boolean).join(" · "))),
      h("td", {}, m.run, h("span", { class: "sub" }, "#" + m.rank)),
      h("td", { class: "r num" }, count(m.params)), h("td", { class: "r num" }, count(m.flops)),
      h("td", { class: "r num" }, score(m.val, m)),
      h("td", { class: "r num" }, fmt(m.test)),
      h("td", {}, m.trained ? h("span", { class: "tag" }, t("models.trained")) : null))),
      rows.length > cap ? moreRow(9, rows.length - cap, () => { cap += ROW_CAP; draw(); }) : null]
      : [h("tr", {}, h("td", { colspan: 9 }, models.length ? empty(t("common.no_match")) : empty(t("models.empty"), ctaLink("#/home/new", t("runs.new"), true), ctaLink("#/results", t("nav.runs")))))]));
  pick.sync();
  }
  put(main, 
    head(t("models.title"), t("models.lead", { n: models.length, r: runs.length }), search, runSel, sortSel),
    pick.bar,
    table([{ label: "" }, { label: "" }, { label: t("run.col.design") }, { label: t("models.run") }, { label: t("run.col.params"), r: 1 }, { label: t("models.flops"), r: 1 },
      { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 }, { label: "" }], body, 860),
    h("p", { class: "hint" }, noiseLegend(models)));
  draw();
}
