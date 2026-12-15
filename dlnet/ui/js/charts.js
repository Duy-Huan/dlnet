import { t } from "./core.js";

export const LAB_COLORS = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)"]  /* themed: see --c1..--c6 in app.css */;

/** Training loss / validation score per epoch as inline SVG; `series` = [{rows, color}] drawn over each other. */
export function curvesChart(series, key, label, xlabel) {
  const NS = "http://www.w3.org/2000/svg";
  const W = 420, H = 190, L = 44, B = 24, T = 18, R = 8;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "curve");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const add = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.append(e);
    return e;
  };
  add("text", { x: L, y: 12, class: "ct" }, label);
  const pts = series.map((s) => ({ ...s, p: s.rows.filter((r) => r[key] !== null && r[key] !== undefined && Number.isFinite(r[key])).map((r) => [r.epoch, r[key]]) }));
  const all = pts.flatMap((s) => s.p);
  add("rect", { x: L, y: T, width: W - L - R, height: H - T - B, class: "cf" });
  if (all.length < 2) { add("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "ct" }, t("lab.no_curve")); return svg; }
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (y) => T + (H - T - B) - ((y - y0) / (y1 - y0 || 1)) * (H - T - B);
  add("text", { x: L - 4, y: T + 9, "text-anchor": "end", class: "ct" }, Number(y1).toPrecision(3));
  add("text", { x: L - 4, y: H - B, "text-anchor": "end", class: "ct" }, Number(y0).toPrecision(3));
  add("text", { x: L, y: H - 6, class: "ct" }, (xlabel || t("lab.epoch")) + " " + x0);
  add("text", { x: W - R, y: H - 6, "text-anchor": "end", class: "ct" }, String(x1));
  for (const s of pts) if (s.p.length) add("path", { d: s.p.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" "), fill: "none", stroke: s.color, "stroke-width": 1.8 });
  return svg;
}
