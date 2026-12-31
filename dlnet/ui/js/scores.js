/* What a score, its noise and a verdict say, in one place: the run page, the comparison, the Runs and the
 * Models pages show the same quantity with the same digits (BUG-339 to BUG-342). */

import { fmt, h, t } from "./core.js";

/** The error of one score as the leaderboard has it: the larger of the spread over the runs and the sampling
 * error of the validation set (`noise_source` says which). A board of an old version, or a network of a
 * paper, has the spread only. Null when nothing is known (one run without a record). */
export function noiseOf(r) {
  const value = r.val_noise ?? r.val_std;
  return value ? { value, sampling: r.val_noise !== undefined && r.val_noise !== null && r.noise_source === "validation sampling" } : null;
}

const noiseTip = (noise) => (noise.sampling ? t("noise.sampling") : t("noise.runs"));

/** A validation score as [text, " ±noise"]; hovering over the ± says what it is. */
export function score(value, r) {
  const noise = value === null || value === undefined ? null : noiseOf(r);
  return [fmt(value), noise ? h("span", { class: "pm", title: noiseTip(noise) }, " ±" + fmt(noise.value)) : null];
}

/** What the ± of these rows is, for the legend of their table. */
export function noiseLegend(rows) {
  const kinds = [...new Set(rows.map(noiseOf).filter(Boolean).map(noiseTip))];
  return kinds.length ? t("noise.legend", { what: kinds.join("; ") }) : null;
}

/** "beats", "worse", "few" (too few independent samples for a verdict) or "unclear". Worse is the rule of leaderboard.md (`_worse` in dlnet/export.py): the margin is
 * below zero by more than its noise, on a split with enough independent samples. */
export function verdictKey(v) {
  if (v.beats_reference) return "beats";
  if (v.few_units && v.paired && !v.leaky_split && !v.test_optimistic) return "few";
  return !v.few_units && v.val_margin < -v.val_noise ? "worse" : "unclear";
}

/** The verdict in one sentence. */
export function verdictLine(v) {
  const key = verdictKey(v);
  if (key === "beats") return t("run.beats");
  if (key === "unclear") return t("run.not_beats");
  if (key === "few") return t("run.few", { u: Math.min(...[v.paired.val, ...v.paired.test].map((p) => p.units)), unit: v.paired.val.unit });
  return t("run.worse", { ref: v.best_reference, a: fmt(v.top1_val), b: fmt(v.best_reference_val), m: fmt(v.val_margin), n: fmt(v.val_noise) });
}

/** Did a network run on other splits than the rest? Only then the adjusted score differs (dlnet/export.py, `_splits_md`). */
export const uneven = (rows) => rows.some((r) => (r.val_adjusted ?? r.val_mean) !== r.val_mean);

/** The reference minus #1. The verdict holds #1 minus the reference, so the difference and its interval turn
 * around. Null when the verdict is about another reference or has no record per sample. */
export function vsReference(verdict, name) {
  const p = ((verdict || {}).paired || {}).val;
  if (!p || p.reference !== name) return null;
  return p.low === null ? { ...p, diff: -p.diff } : { ...p, diff: -p.diff, low: -p.high, high: -p.low };
}

const signed = (x) => (x >= 0 ? "+" : "") + fmt(x);

/** The cell "vs top-1": the difference (this row minus #1) and its 95 % interval below it; too few samples have none. */
export function vsCell(p) {
  if (!p || p.diff === null || p.diff === undefined) return h("td", { class: "num small" }, "—");
  return h("td", { class: "num small" }, signed(p.diff), p.low === null ? null : h("span", { class: "sub" }, "[" + signed(p.low) + ", " + signed(p.high) + "]"),
    p.reliable ? null : h("span", { class: "sub" }, t("run.pair.few", { u: p.units })));
}
