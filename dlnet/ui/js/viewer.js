/* What the networks made of the test region: pictures side by side with their error maps, the spectrum of a
 * pixel, the classes of a map and the figure for a paper. The server draws and counts (/api/view*, dlnet/view.py);
 * this module only says which part is shown. `viewerCard("run/<name>" | "trial/<id>" | "benchmark/<name>")`. */
import { api } from "./api.js";
import { act, plotFigure, table } from "./components.js";
import { fmt, h, put, t } from "./core.js";

const NS = "http://www.w3.org/2000/svg";
const SMALLEST = 8;  // pixels of a side of the smallest part that can be shown

// ------------------------------------------------------------------ what a choice means (no page, no server)

/** The address of an answer: which methods, image, band and part. `at`: the chosen pixel. */
export function viewQuery(route, source, st, extra) {
  const q = { source, ids: st.ids.join(",") || "none", image: st.image || null, band: st.band, box: st.box ? st.box.join(",") : null, ...(extra || {}) };
  return "/api/view/" + route + "?" + Object.entries(q).filter(([, v]) => v !== null && v !== undefined)
    .map(([k, v]) => k + "=" + encodeURIComponent(v)).join("&");
}

const within = (v, low, high) => Math.min(Math.max(v, low), high);

/** The pixel [row, column] of the image under a point of a picture: `x`, `y` in 0..1 of its sides. */
export const pixelAt = (x, y, [r, c, hh, w]) => [r + within(Math.floor(y * hh), 0, hh - 1), c + within(Math.floor(x * w), 0, w - 1)];

/** The part [row, column, height, width] between two pixels, at least SMALLEST on each side, inside the image. */
export function partBetween([r0, c0], [r1, c1], [height, width]) {
  const side = (a, b, n) => {
    const long = Math.min(Math.max(Math.abs(a - b) + 1, SMALLEST), n);
    return [within(Math.min(a, b), 0, n - long), long];
  };
  const [r, hh] = side(r0, r1, height), [c, w] = side(c0, c1, width);
  return [r, c, hh, w];
}

/** The part after a step of zoom around a pixel; null when it is the whole image. */
export function zoomed([r, c, hh, w], [row, col], [height, width], factor) {
  const side = (n, all) => within(Math.round(n * factor), Math.min(SMALLEST, all), all);
  const nh = side(hh, height), nw = side(w, width);
  if (nh === height && nw === width) return null;
  return [within(row - Math.floor(nh / 2), 0, height - nh), within(col - Math.floor(nw / 2), 0, width - nw), nh, nw];
}

/** The pixel after an arrow key (with Shift ten pixels), inside the part that is shown; null for another key. */
export function moved([row, col], key, fast, [r, c, hh, w]) {
  const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[key];
  if (!d) return null;
  const n = fast ? 10 : 1;
  return [within(row + n * d[0], r, r + hh - 1), within(col + n * d[1], c, c + w - 1)];
}

const inside = ([row, col], [r, c, hh, w]) => row >= r && row < r + hh && col >= c && col < c + w;
const percent = (x) => (x === null || x === undefined ? "—" : (100 * x).toFixed(1));

/** A mean with its spread, in percent; kappa as it is. */
export function cellText(cell, plain) {
  if (!cell || cell.mean === null || cell.mean === undefined) return "—";
  const f = plain ? (x) => fmt(x, 3) : percent;
  return f(cell.mean) + (cell.std === null || cell.std === undefined ? "" : " ± " + f(cell.std));
}

/** The end of a scale: three digits, no zeros behind them. */
export const scaleText = (x) => String(Number(Number(x).toPrecision(3)));

/** The numbers under a picture: they are those of this picture. */
export function scoreText(s) {
  if (s.psnr !== null && s.psnr !== undefined) {
    return t("view.psnr", { v: s.psnr.toFixed(2) }) + (s.sam === null || s.sam === undefined ? "" : " · " + t("view.sam", { v: s.sam.toFixed(2) }));
  }
  return s.accuracy === null || s.accuracy === undefined ? "" : t("view.oa", { v: percent(s.accuracy) });
}

// ------------------------------------------------------------------ the parts of the card

const whyNot = (state) => ({ run: t("view.none.run"), trial: t("view.none.trial"), many: t("view.none.many"),
  benchmark: t("view.none.benchmark"), damaged: t("view.none.damaged") })[state] || t("view.none.damaged");

function svgEl(tag, attrs, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}

/** The ring around the chosen pixel, in the pixels of the part. */
function ring(at, [r, c, hh, w]) {
  const size = Math.max(hh, w) / 40 + 0.5;
  const one = (cls, width) => svgEl("circle", { class: cls, cx: at[1] - c + 0.5, cy: at[0] - r + 0.5, r: size, "stroke-width": width });
  return inside(at, [r, c, hh, w]) ? [one("view-ring-out", size / 1.6), one("view-ring-in", size / 4)] : [];
}

function classTable(info) {
  const c = info.classes, m = info.methods;
  const cols = [{ label: t("view.class") }, { label: t("view.train"), r: 1 }, { label: t("view.test"), r: 1 }, ...m.map((x) => ({ label: x.name, r: 1 }))];
  const rows = c.rows.map((r) => h("tr", {},
    h("td", {}, h("img", { class: "view-swatch", src: r.swatch, alt: "" }), " " + r.class + (r.name ? " " + r.name : "")),
    h("td", { class: "r num" }, r.train ?? "—"), h("td", { class: "r num" }, r.test ?? "—"),
    m.map((x) => h("td", { class: "r num" }, cellText(r.cells[x.id])))));
  c.totals.forEach((r, i) => rows.push(h("tr", { class: i ? "" : "sep" }, h("td", {}, h("strong", {}, r.name)), h("td", {}, ""), h("td", {}, ""),
    m.map((x) => h("td", { class: "r num" }, cellText(r.cells[x.id], r.name === "kappa"))))));
  const alone = m.filter((x) => c.seed0.includes(x.id)).map((x) => x.name);
  return h("div", {}, h("h3", { class: "sub-h" }, t("view.classes")), table(cols, rows, 320 + 110 * m.length),
    h("p", { class: "hint" }, t("view.classes_note")),
    alone.length ? h("p", { class: "hint" }, t("view.seed_alone", { list: alone.join(", ") })) : null);
}

function pixelTable(info, r) {
  if (r.empty) return h("p", { class: "hint" }, info.kind === "cube" ? t("view.pixel_gap") : t("view.pixel_none"));
  if (info.kind === "cube") {
    return table([{ label: t("view.method") }, { label: t("view.angle"), r: 1 }, { label: t("view.error"), r: 1 }],
      r.rows.map((x) => h("tr", {}, h("td", {}, x.name), h("td", { class: "r num" }, fmt(x.angle, 2)), h("td", { class: "r num" }, fmt(x.error, 3)))));
  }
  return h("div", {}, h("p", {}, t("view.truth_is", { c: r.truth })), table([{ label: t("view.method") }, { label: t("view.gives") }, { label: "" }],
    r.rows.map((x) => h("tr", {}, h("td", {}, x.name), h("td", {}, x.class), h("td", { class: x.right ? "good" : "bad" }, x.right ? "✓ " + t("view.right") : "✕ " + t("view.wrong"))))));
}

/** Give the browser a file that the server made. */
async function save(source, st, as) {
  const f = await api("GET", viewQuery("figure", source, st, { as, at: (st.at || []).join(",") }));
  const href = f.href || URL.createObjectURL(new Blob([f.svg], { type: "image/svg+xml" }));
  h("a", { href, download: f.name }).click();
  if (!f.href) setTimeout(() => URL.revokeObjectURL(href), 10000);
}

const imageName = (info, i, k) => (info.kind === "cube" && info.scenes > 1 ? t("view.image_of", { n: k + 1, s: i.scene + 1 }) : t("view.image", { n: k + 1 }));

/** The card with everything that can be chosen. `info`: the answer of /api/view. */
function content(source, info) {
  const cube = info.kind === "cube";
  const st = { ids: info.shown.slice(), image: 0, band: null, box: null, at: null };
  let shown = null;  // the last answer with pictures
  let asked = 0, askedPixel = 0;  // an answer that comes after a newer question is not drawn
  const grid = h("div", { class: "view-grid" }), scale = h("div", { class: "view-scale" }), below = h("div", { class: "view-pixel" });
  const said = h("p", { class: "sr-only", role: "status" });
  const trouble = (e) => put(scale, h("p", { class: "bad", role: "alert" }, e.message));
  const part = () => st.box || [0, 0, ...shown.size];

  const drawRings = () => { for (const s of grid.querySelectorAll("svg")) put(s, ring(st.at, part())); };
  async function drawPixel() {
    const mine = ++askedPixel;
    const r = await api("GET", viewQuery("pixel", source, st, { at: st.at.join(",") }));
    if (mine !== askedPixel) return;
    const place = t("view.place", { r: r.scene_row, c: r.scene_col });
    put(said, place);
    put(below, h("h3", { class: "sub-h" }, cube ? t("view.spectrum") : t("view.pixel"), " ", h("span", { class: "muted" }, place)),
      h("div", { class: "view-two" }, r.svg ? plotFigure(r.svg) : null, pixelTable(info, r)));
  }
  const choose = (at) => { st.at = at; drawRings(); drawPixel().catch(trouble); };
  async function draw() {
    const mine = ++asked;
    grid.setAttribute("aria-busy", "true");
    const r = await api("GET", viewQuery("pictures", source, st));
    if (mine !== asked) return;
    grid.removeAttribute("aria-busy");
    shown = r;
    if (!st.at || !inside(st.at, r.box)) st.at = r.start;
    const keep = document.activeElement && grid.contains(document.activeElement) ? document.activeElement.dataset.id : null;
    put(grid, r.panels.map((p) => panel(p, r)));
    if (keep) { const again = [...grid.querySelectorAll("button")].find((b) => b.dataset.id === keep); if (again) again.focus(); }
    drawRings();
    put(scale, cube ? [h("span", { class: "num" }, "0"), h("img", { class: "view-ramp", src: r.ramp, alt: t("view.ramp_alt") }), h("span", { class: "num" }, t("view.top", { v: scaleText(r.top) })),
      h("span", {}, r.band === null ? t("view.error_mean") : t("view.error_band"))] : h("span", {}, t("view.map_legend")),
      cube ? h("span", { class: "muted" }, t("view.shows", { what: r.bands })) : null);
    await drawPixel();
  }
  const redraw = () => { draw().catch(trouble); };

  /** One picture is a button: a click or the arrow keys choose the pixel, a drag chooses the part. */
  function panel(p, r) {
    const [, , hh, w] = r.box;
    let from = null;
    const spot = (e) => { const b = e.currentTarget.getBoundingClientRect(); return pixelAt((e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height, r.box); };
    const face = (src, alt) => h("span", { class: "view-face" }, h("img", { src, alt, width: w, height: hh, draggable: "false" }),
      svgEl("svg", { viewBox: "0 0 " + w + " " + hh, "aria-hidden": "true" }));
    const on = {
      onpointerdown: (e) => { from = { at: spot(e), x: e.clientX, y: e.clientY }; },
      onclick: (e) => {
        if (e.detail === 0) return;  // Enter or space: the arrows move the pixel
        const far = from && e.pointerType !== "touch" && Math.hypot(e.clientX - from.x, e.clientY - from.y) > 6;
        if (far) { st.box = partBetween(from.at, spot(e), shown.size); st.at = null; redraw(); } else choose(spot(e));
        from = null;
      },
      onkeydown: (e) => { const to = moved(st.at, e.key, e.shiftKey, part()); if (to) { e.preventDefault(); choose(to); } },
    };
    const truth = p.id === "truth", name = truth ? t("view.truth") : p.name;
    const button = (id, src, alt) => h("button", { type: "button", class: "view-pic", "data-id": id, "aria-label": t("view.pic_label", { name: alt }), ...on }, face(src, alt));
    return h("figure", { class: "view-panel" },
      h("figcaption", {}, h("strong", { title: name }, name), h("span", { class: "num muted" }, truth ? t("view.measured") : scoreText(p.scores))),
      button(p.id, p.src, name),
      p.error ? button(p.id + "-error", p.error, cube ? t("view.error_of", { name }) : t("view.wrong_of", { name })) : h("p", { class: "hint view-below" }, cube ? t("view.below_cube") : t("view.below_map")));
  }

  const zoom = (factor) => () => { st.box = zoomed(part(), st.at, shown.size, factor); redraw(); };
  const button = (label, onclick) => h("button", { type: "button", onclick: () => { if (shown) onclick(); } }, label);
  const bandNumber = h("input", { type: "number", min: 1, max: info.bands, value: 1, disabled: true, "aria-label": t("view.band_number", { n: info.bands || 0 }) });
  const bandOf = () => within(Math.round(Number(bandNumber.value)) || 1, 1, info.bands) - 1;
  bandNumber.addEventListener("change", () => { st.band = bandOf(); bandNumber.value = st.band + 1; redraw(); });
  const tools = h("div", { class: "row view-tools" },
    cube && info.images.length > 1 ? h("label", { class: "field" }, h("span", {}, t("view.which")),
      h("select", { onchange: (e) => { st.image = Number(e.target.value); st.box = null; st.at = null; redraw(); } }, info.images.map((i, k) => h("option", { value: String(k) }, imageName(info, i, k))))) : null,
    cube ? h("label", { class: "field" }, h("span", {}, t("view.colours")),
      h("select", { onchange: (e) => { bandNumber.disabled = e.target.value === "rgb"; st.band = bandNumber.disabled ? null : bandOf(); redraw(); } },
        h("option", { value: "rgb" }, t("view.true_colour")), h("option", { value: "band" }, t("view.one_band")))) : null,
    cube ? h("label", { class: "field" }, h("span", {}, t("view.band")), bandNumber) : null,
    button(t("view.zoom_in"), zoom(0.5)), button(t("view.zoom_out"), zoom(2)), button(t("view.whole"), () => { st.box = null; redraw(); }));
  const picks = h("fieldset", { class: "field view-picks" }, h("legend", {}, t("view.methods")),
    info.methods.map((m) => h("label", {}, h("input", { type: "checkbox", checked: st.ids.includes(m.id), onchange: (e) => {
      st.ids = info.methods.map((x) => x.id).filter((id) => (id === m.id ? e.target.checked : st.ids.includes(id)));
      redraw();
    } }), " " + m.name)));
  const files = h("div", { class: "row gap-top" }, h("button", { type: "button", onclick: act(() => save(source, st, "pdf")) }, t("view.save_pdf")),
    h("button", { type: "button", onclick: act(() => save(source, st, "svg")) }, t("view.save_svg")),
    h("button", { type: "button", onclick: act(() => save(source, st, "png")) }, t("view.save_png")), h("span", { class: "hint" }, t("view.save_note")));
  redraw();
  return [tools, picks, h("p", { class: "hint" }, t("view.how")), grid, scale, below, said, files, cube ? null : classTable(info)];
}

function notes(source, info) {
  const part = info.cut ? info.images.map((i) => i.height + " x " + i.width + " / " + i.region[2] + " x " + i.region[3]) : [];
  return [
    h("p", {}, source.startsWith("trial/") ? t("view.lead_trial") : t("view.lead")),
    info.cut ? h("p", { class: "alert warn" }, t("view.cut", { list: part.join(", ") }), info.scenes > info.images.length ? " " + t("view.cut_images", { n: info.images.length, of: info.scenes }) : null) : null,
    (info.left_out || []).length ? h("p", { class: "hint" }, t("view.left_out"), " ", info.left_out.map((x) => x.name + ": " + x.reason).join("; "), ".") : null];
}

/** The card. It is empty and hidden for a kind of data without pictures, and says why when there are none.
 * `heading`: false for a page that has a heading of its own around it. */
export function viewerCard(source, heading = true) {
  const card = h("section", { class: "viewer", hidden: true });
  const title = () => (heading ? h("h2", {}, t("view.title")) : null);
  api("GET", "/api/view?source=" + encodeURIComponent(source)).then((info) => {
    if (info.state === "other") return;
    card.hidden = false;
    put(card, title(), info.state === "ok" ? [notes(source, info), content(source, info)] : h("p", { class: "hint" }, whyNot(info.state)));
  }).catch((e) => { card.hidden = false; put(card, title(), h("p", { class: "bad" }, e.message)); });
  return card;
}

/** The card on a page that draws itself again: `of(key)` gives the same card (with its zoom and its choices)
 * until the key changes, which says that there may be other pictures. */
export function viewerBox(source) {
  let last = null, card = null;
  return { of(key) {
    if (key !== last) { last = key; card = viewerCard(source); }
    return card;
  } };
}
