/* Two parts of New design: "What do you want to do with FILE?" with the settings that matter for the answer, and
 * "Where the score comes from". The server (dlnet/ui_tasks.py) decides what is possible, which parts a run has and
 * what the numbers are; this file draws its answers. The options, their choices and helps are those of the parser. */

import { table } from "../components.js";
import { h, t } from "../core.js";
import { optionForm } from "../forms.js";

const NS = "http://www.w3.org/2000/svg";

/** Put the options of a card into the form; an option set by hand stays as it is. `set` remembers what the card
 *  has put in. Pure, like `leave`, so both can be tested on their own. */
export function adopt(extra, set, options) {
  for (const [k, v] of Object.entries(options)) {
    if (extra[k] === undefined || extra[k] === null || extra[k] === "") extra[k] = v;
    if (extra[k] === v) set[k] = v;
  }
}

/** Another card: take out what the old one has put in, and its settings the new one does not have. */
export function leave(extra, set, settings, kept) {
  for (const [k, v] of Object.entries(set)) { if (extra[k] === v) delete extra[k]; delete set[k]; }
  for (const k of settings) if (!kept.includes(k)) delete extra[k];
}

/** The question, one radio button per use; a use that is not possible says what is missing. */
export function taskCards(box, name, st, onPick) {
  const focused = box.contains(document.activeElement);
  const one = (c) => {
    const on = c.id === st.card;
    const input = h("input", { type: "radio", name: "task", id: "task-" + c.id, checked: on, disabled: !c.possible,
      "aria-describedby": "task-d-" + c.id, onchange: () => onPick(c.id) });
    if (focused && on) queueMicrotask(() => input.focus());
    return h("label", { class: "task-card" + (on ? " on" : "") + (c.possible ? "" : " off"), for: "task-" + c.id }, input,
      h("span", { class: "task-title" }, c.title),
      h("span", { class: "hint", id: "task-d-" + c.id }, c.what, c.why ? h("span", { class: "task-why" }, t("task.not_yet") + " " + c.why) : null));
  };
  return h("fieldset", { class: "task-cards" }, h("legend", {}, t("task.question", { file: name })), st.choices.map(one),
    st.against.length ? h("p", { class: "alert warn", role: "status" }, t("task.against", { set: st.against.join(" ") })) : null);
}

const LABELS = () => ({
  scale: t("task.opt.scale"), degrade: t("task.opt.degrade"), blur_sigma: t("task.opt.blur_sigma"), noise_snr: t("task.opt.noise_snr"),
  sr_base: t("task.opt.sr_base"), msi_bands: t("task.opt.msi_bands"), noise: t("task.opt.noise"), noise_sigma: t("task.opt.noise_sigma"),
  blur_length: t("task.opt.blur_length"), split: t("task.opt.split"), patch: t("task.opt.patch"), lookback: t("task.opt.lookback"),
  horizon: t("task.opt.horizon"),
});
const NOTES = () => ({ split: [t("task.note.split_a"), t("task.note.split_b"), t("task.note.split_c")], sr_base: [t("task.note.sr_base")] });

/** The options of the program that matter for this card, with a name in words next to the flag. */
export function settingsForm(options, card, values, onChange) {
  if (!card.settings.length) return null;
  const labels = LABELS();
  const own = card.settings.map((k) => options.find((o) => o.dest === k))
    .map((o) => ({ ...o, flag: labels[o.dest] + " (" + o.flag + ")", help: (o.help || "").replace(/^\[[^\]]*\]\s*/, "") }));
  const notes = card.settings.flatMap((k) => NOTES()[k] || []);
  return h("section", { class: "task-settings", "aria-labelledby": "task-settings-h" }, h("h3", { id: "task-settings-h" }, t("task.settings", { task: card.title })),
    optionForm(own, values, onChange), notes.length ? h("ul", { class: "hint" }, notes.map((x) => h("li", {}, x))) : null);
}

function svg(tag, attrs, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}

/** The scene with a labelled box for every region; the size of the words follows the size of the scene. */
function scene(p) {
  const size = Math.max(p.width, p.height) / 30;
  const boxes = p.boxes.flatMap((b) => [
    svg("rect", { x: b.col, y: b.row, width: b.width, height: b.height, class: "task-box is-" + b.part }),
    svg("text", { x: b.col + b.width / 2, y: b.row + b.height / 2, "font-size": size, "text-anchor": "middle", "dominant-baseline": "middle", class: "task-box-name" }, b.name)]);
  return svg("svg", { viewBox: `0 0 ${p.width} ${p.height}`, role: "img", "aria-label": p.alt, class: "task-scene" },
    svg("image", { href: p.src, width: p.width, height: p.height, preserveAspectRatio: "none" }), ...boxes);
}

const swatch = (src, id) => (src ? h("img", { class: "task-swatch", src, alt: "" }) : h("span", { class: "task-swatch is-" + id, "aria-hidden": "true" }));

const legend = (items) => h("ul", { class: "task-legend" }, items.map((x) => h("li", {}, swatch(x.swatch, x.id), h("span", {}, h("strong", {}, x.name), " ", x.note))));

function classTable(r) {
  if (!r.classes.length) return null;
  const n = (v) => h("td", { class: "r num" }, v.toLocaleString("en"));
  return h("div", { class: "gap-top" }, r.class_warnings.map((w) => h("p", { class: "alert warn" }, w)), h("details", { class: "more" }, h("summary", {}, t("task.classes")),
    table([{ label: t("task.class") }, { label: t("task.train"), r: 1 }, { label: t("task.val"), r: 1 }, { label: t("task.test"), r: 1 }, { label: t("task.left_out"), r: 1 }],
      r.classes.map((c) => h("tr", {}, h("td", {}, h("span", {}, swatch(c.swatch), " ", c.class)), n(c.train), n(c.val), n(c.test), n(c.left_out))))));
}

const samples = (thumbs) => thumbs.map((x) => h("div", { class: "task-thumbs" }, h("h3", {}, x.name), x.items.map((i) => h("img", { src: i.src, alt: i.alt }))));

const places = (p, onPlace) => h("fieldset", { class: "field task-place" }, h("legend", {}, t("task.place")),
  h("div", { class: "row" }, p.choices.map((n) => h("button", { type: "button", id: "task-place-" + n, class: "choice" + (n === p.value ? " on" : ""), "aria-pressed": n === p.value ? "true" : "false",
    onclick: () => onPlace(n) }, String(n)))), h("p", { class: "hint" }, t("task.place_hint")));

/** The card "Where the score comes from" for an answer of the server, for the time until it comes, or for an error. */
export function scoreCard(r, onPlace, box) {
  const title = h("h2", {}, t("task.score"));
  if (r.loading) return h("section", { class: "card gap-top" }, title, h("p", { class: "hint", role: "status" }, t("task.loading")));
  if (r.error) return h("section", { class: "card gap-top" }, title, h("p", { class: "alert warn" }, t("task.failed"), " ", r.error, r.next ? " " + r.next : ""));
  const focused = box.contains(document.activeElement) ? document.activeElement.id : "";
  if (focused) queueMicrotask(() => document.getElementById(focused)?.focus());
  const p = r.picture;
  const words = h("dl", { class: "task-facts" },
    h("dt", {}, t("task.parts")), h("dd", {}, h("ul", { class: "plain" }, r.counts.map((c) => h("li", {}, h("strong", {}, c.name), " ", c.text)))),
    r.facts.flatMap((f) => [h("dt", {}, f.title), h("dd", {}, f.text)]),
    h("dt", {}, t("task.leakage")), h("dd", {}, r.leakage), h("dt", {}, t("task.seed")), h("dd", {}, r.seed));
  const drawn = p || r.thumbs.length || r.place;
  return h("section", { class: "card gap-top", id: "task-score" }, title, h("p", { class: "hint" }, t("task.score_lead")),
    [r.too_large, r.few].filter(Boolean).map((x) => h("p", { class: "alert warn" }, x)),
    h("div", { class: "task-score" + (drawn ? "" : " no-picture") },
      drawn ? h("div", {}, p ? [scene(p), legend(p.legend)] : null, samples(r.thumbs), r.place ? places(r.place, onPlace) : null) : null, words),
    r.maps.length ? h("div", { class: "task-maps" }, r.maps.map((m) => h("figure", {}, h("img", { src: m.src, alt: m.alt }), h("figcaption", { class: "hint" }, m.title)))) : null,
    classTable(r));
}
