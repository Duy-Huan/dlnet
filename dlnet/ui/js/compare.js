/* Side-by-side comparison of 2-4 designs (the dlnet_compare tool), opened from a checkbox column. */

import { tool } from "./api.js";
import { dialog, table, toast } from "./components.js";
import { count, fmt, h, t } from "./core.js";
import { score } from "./scores.js";

export const MIN_COMPARE = 2;
export const MAX_COMPARE = 4;

/** A selection of packages shared by the checkbox cells of one table and its "Compare (n)" button. */
export function picker() {
  const sel = new Set();
  const boxes = [];
  const button = h("button", { type: "button", class: "primary", onclick: () => openCompare([...sel]) });
  const hint = h("span", { class: "hint" }, t("compare.hint", { min: MIN_COMPARE, max: MAX_COMPARE }));
  function sync() {
    button.textContent = t("compare.button", { n: sel.size });
    button.disabled = sel.size < MIN_COMPARE;
    for (const b of boxes) if (b.isConnected) b.disabled = !b.checked && sel.size >= MAX_COMPARE;
  }
  /** The checkbox cell of one row; a click on it never follows the row link. */
  function cell(pkg, label) {
    const box = h("input", { type: "checkbox", checked: sel.has(pkg), "aria-label": t("compare.pick", { name: label }),
      onchange: (e) => { if (e.target.checked) sel.add(pkg); else sel.delete(pkg); sync(); } });
    boxes.push(box);
    return h("td", { class: "pick" }, box);
  }
  sync();
  return { cell, sync, bar: h("div", { class: "row compare-bar" }, button, hint) };
}

const shortName = (pkg) => pkg.split("/").slice(-2).join("/");

/** Opens the comparison of `packages` (folders such as runs/demo/top1_cnn). */
export async function openCompare(packages) {
  const at = location.hash;
  let r;
  try { r = await tool("dlnet_compare", { packages }); } catch (e) { toast(e.message); return; }
  if (location.hash !== at) return;  // the page was left while the answer was on its way
  const es = r.entries || [];
  const best = r.best || {};
  const vals = es.map((e) => e.val_mean).filter((v) => v !== null && v !== undefined);
  const top = vals.length ? Math.max(...vals) : null;
  const star = (e, key) => (best[key] === e.package ? " ★" : "");
  const valCell = (e) => {
    const noise = e.val_noise || 0;
    const tie = top !== null && e.package !== best.val_mean && top - e.val_mean <= noise;
    return h("span", {}, score(e.val_mean, e), star(e, "val_mean"),
      tie ? h("span", { class: "tag" }, t("compare.within_noise")) : null);
  };
  const testOf = (e) => (e.test && typeof e.test === "object" ? e.test.score : null);
  const rows = [
    [t("compare.rank"), (e) => "#" + (e.rank ?? "—")],
    [t("compare.family"), (e) => e.family || "—"],
    [t("compare.val", { m: r.metric || "" }), valCell],
    [t("compare.test"), (e) => fmt(testOf(e))],
    [t("compare.params"), (e) => count(e.params) + star(e, "params")],
    [t("compare.flops"), (e) => count(e.flops) + star(e, "flops")],
    [t("compare.epochs"), (e) => e.epochs ?? "—"],
    [t("compare.runs"), (e) => e.n_runs ?? "—"],
    [t("compare.trained"), (e) => (e.trained ? t("compare.yes") : t("compare.no"))],
  ];
  const cols = [{ label: "" }, ...es.map((e) => ({ label: shortName(e.package) }))];
  const body = rows.map(([label, f]) => h("tr", {}, h("th", { scope: "row", class: "rowhead" }, label), es.map((e) => h("td", { class: "num" }, f(e)))));
  const close = dialog({}, h("h3", {}, t("compare.title", { n: es.length })),
    h("p", { class: "hint" }, t("compare.note")),
    table(cols.map((c, i) => (i ? c : { label: t("compare.measure") })), body, 480),
    h("div", { class: "row end" }, h("button", { type: "button", onclick: () => close() }, t("common.close"))));
}
