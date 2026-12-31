/* Shared state, string table, DOM helper and formatters. Imported by every other module. */

export const TOKEN = document.querySelector('meta[name="dlnet-token"]').content;
export const VERSION = document.querySelector('meta[name="dlnet-version"]').content;
export const DATA_EXT = [".npz", ".npy", ".mat", ".csv", ".tsv"];
export const TEXT_EXT = [".md", ".py", ".yaml", ".yml", ".json", ".txt", ".tex", ".log", ".csv", ".tsv", ".ipynb"];
export const CLIENTS = ["claude", "codex", "antigravity"];
export const S = { dict: {}, state: null, timers: new Set(), view: null, chrome: null };

export function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem("dlnet." + key);
    localStorage.setItem("dlnet." + key, value);
  } catch (e) { /* private mode: settings are not remembered */ }
  return null;
}

/** The text of a key. "{n}" is replaced by the parameter, "{n|run|runs}" by the word for that number. */
export function t(key, params) {
  let s = S.dict[key];
  if (s === undefined) return key;
  if (params) s = s.replace(/\{(\w+)\|([^|}]*)\|([^}]*)\}/g, (_, k, one, many) => (Number(params[k]) === 1 ? one : many));
  if (params) for (const k of Object.keys(params)) s = s.split("{" + k + "}").join(String(params[k]));
  return s;
}

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** Replaces the children of `el`. Unlike el.replaceChildren(), a null / false / undefined child is skipped
 * (the DOM method would print the word "null"), and nested arrays are flattened. */
export function put(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export const ICONS = {
  home: ["M3 11l9-7 9 7", "M5 10v10h14V10", "M10 20v-6h4v6"],
  projects: ["M3 7h6l2 2h10v10H3z"],
  editor: ["M4 4h16v16H4z", "M9 9l-3 3 3 3", "M15 9l3 3-3 3"],
  toolbox: ["M3 8h18v12H3z", "M9 8V5h6v3", "M3 13h18"],
  examples: ["M12 3l2.6 5.6 6.1.7-4.5 4.2 1.2 6L12 16.5 6.6 19.5l1.2-6L3.3 9.3l6.1-.7z"],
  results: ["M4 20V10", "M10 20V4", "M16 20v-8", "M22 20H2"],
  settings: ["M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", "M4 12h2", "M18 12h2", "M12 4v2", "M12 18v2", "M6.3 6.3l1.4 1.4", "M16.3 16.3l1.4 1.4", "M6.3 17.7l1.4-1.4", "M16.3 7.7l1.4-1.4"],
  chat: ["M4 5h16v11H9l-5 4z"],
  jobs: ["M4 5h16v14H4z", "M8 10l3 2-3 2", "M13 15h3"],
};
export function icon(name) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ICONS[name] || []) {
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

export const fmt = (x, d = 4) => (x === null || x === undefined || Number.isNaN(x) ? "—"
  : d > 2 && x && Math.abs(x) < 10 ** -d ? Number(x).toExponential(2) // 0.0000 says nothing
  : Number(x).toFixed(d));
export const isTable = (p) => [".csv", ".tsv"].includes(ext(p));
export const ext = (p) => { const i = p.lastIndexOf("."); return i < 0 ? "" : p.slice(i).toLowerCase(); };
export function bytes(n) {
  if (n === undefined || n === null) return "";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return (i ? n.toFixed(1) : n) + " " + u[i];
}
export function count(n) {
  if (n === null || n === undefined) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "G";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}
export function duration(s) {
  if (s === null || s === undefined) return "—";
  if (s < 90) return t("unit.seconds", { n: Math.round(s) });
  if (s < 5400) return t("unit.minutes", { n: Math.round(s / 60) });
  if (s < 172800) return t("unit.hours", { n: (s / 3600).toFixed(1) });
  return t("unit.days", { n: Math.round(s / 86400) });
}
export function ago(ts) {
  if (!ts) return "—";
  return t("unit.ago", { d: duration(Math.max(0, Date.now() / 1000 - ts)) });
}
export const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString("en") : "—");
export const statusText = (s) => t("status." + (s || "empty"));
/* A status is never conveyed by colour alone: every state has its own glyph next to its text. */
export const STATUS_GLYPH = {
  running: "↻", queued: "…", ready: "◆", active: "●", connected: "●", succeeded: "✓", done: "✓", failed: "✕", lost: "✕", stale: "!",
  cancelled: "⊘", empty: "–", not_configured: "–", offline: "○", server_stopped: "○",
};
export const statusEl = (s, label) => h("span", { class: "status s-" + (s || "empty") },
  h("span", { class: "glyph", "aria-hidden": "true" }, STATUS_GLYPH[s || "empty"] || "•"), label || statusText(s));
export const busy = (s) => s === "running" || s === "queued";

/** argv of a job -> the command a user would type (`dlnet design ...`), one option per line. */
export function commandText(argv) {
  if (!argv || !argv.length) return "";
  let i = argv.findIndex((a) => a === "-m" || /(^|[\\/])dlnet(\.exe)?$/.test(a));
  if (i >= 0 && argv[i] === "-m") i += 1;
  const rest = i >= 0 ? argv.slice(i + 1) : argv;
  const parts = i >= 0 ? ["dlnet", ...rest] : argv;
  const quote = (a) => (/^[\w./:=+,@%-]+$/.test(a) ? a : "'" + a.replace(/'/g, "'\\''") + "'");
  const lines = [];
  let cur = [];
  for (const p of parts) {
    if (p.startsWith("--") && cur.length > 1) { lines.push(cur.join(" ")); cur = []; }
    cur.push(quote(p));
  }
  lines.push(cur.join(" "));
  return lines.join(" \\\n  ");
}
export const oneLine = (cmd) => cmd.replace(/ \\\n {2}/g, " ");

/** Re-runs the current route (after a retry, or when the page must be rebuilt). */
export const reload = () => window.dispatchEvent(new HashChangeEvent("hashchange"));

/** Page timers. The router clears all of them on every route change (clearTimers), so a page may start
 * several loops; each one is also skipped while the tab is hidden. `fn` returns "stop" to end its own loop. */
export function every(ms, fn) {
  const id = setInterval(async () => {
    if (document.hidden) return;
    if ((await fn()) === "stop") { clearInterval(id); S.timers.delete(id); }
  }, ms);
  S.timers.add(id);
  return id;
}
/** `every`, but while `isBusy()` is false only every `slow`-th tick runs: an idle page stops polling hard. */
export function everyWhenBusy(ms, fn, isBusy, slow = 6) {
  let n = 0;
  return every(ms, () => { if (isBusy() || ++n % slow === 0) return fn(); });
}
export function clearTimers() {
  for (const id of S.timers) { clearInterval(id); clearTimeout(id); }
  S.timers.clear();
}

/** Polls `fn` with back-off: every `ms`, 1.5x longer after each tick that changed nothing, up to `max`.
 * `fn` returns "stop" (done: no more ticks), true (something changed) or false (nothing changed).
 * Stops by itself when the page is left (the router clears the timers, and `alive()` is checked). */
export function poll(fn, alive, ms = 10000, max = 30000) {
  let delay = ms;
  let id = null;
  const tick = async () => {
    if (!alive()) return;
    let r = false;
    if (!document.hidden) {
      try { r = await fn(); } catch (e) { r = false; }
    }
    if (r === "stop" || !alive()) return;
    delay = r ? ms : Math.min(max, Math.round(delay * 1.5));
    S.timers.delete(id);
    id = setTimeout(tick, delay);
    S.timers.add(id);
  };
  id = setTimeout(tick, delay);
  S.timers.add(id);
}
