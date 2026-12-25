import { api, tool } from "./api.js";
import { commandText, h, t } from "./core.js";

let COMMANDS = null;
export async function commands() {
  if (!COMMANDS) COMMANDS = (await api("GET", "/api/commands")).commands;
  return COMMANDS;
}

/** One input per CLI option; `values` is filled in place. Returns the form element. */
export function optionForm(options, values, onChange) {
  const fields = options.map((o) => {
    const label = (o.flag || o.dest) + (o.required ? " *" : "");
    const set = (v) => { values[o.dest] = v; onChange(); };
    let input;
    if (o.kind === "bool") {
      return h("label", { class: "check u-display-flex", title: o.help }, h("input", { type: "checkbox", checked: values[o.dest] === true, onchange: (e) => set(e.target.checked) }),
        h("span", { class: "mono u-font-size-12px" }, label));
    }
    if (o.choices) {
      input = h("select", { onchange: (e) => set(e.target.value || null) }, h("option", { value: "" }, o.default !== null && o.default !== undefined ? t("cmd.default", { v: o.default }) : "—"),
        o.choices.map((c) => h("option", { value: c, selected: String(values[o.dest]) === c ? "selected" : null }, c)));
    } else {
      const ph = o.default !== null && o.default !== undefined && o.default !== false && String(o.default) !== "" ? String(Array.isArray(o.default) ? o.default.join(" ") : o.default) : "";
      input = h("input", { type: o.kind === "int" || o.kind === "float" ? "number" : "text", step: o.kind === "float" ? "any" : null, class: "mono", placeholder: ph,
        value: Array.isArray(values[o.dest]) ? values[o.dest].join(" ") : values[o.dest] ?? "",
        oninput: (e) => {
          const v = e.target.value.trim();
          if (!v) return set(null);
          if (o.kind === "list") return set(v.split(/\s+/));
          if (o.kind === "int") return set(parseInt(v, 10));
          if (o.kind === "float") return set(parseFloat(v));
          return set(v);
        } });
    }
    return h("label", { class: "field" }, h("span", { class: "mono" }, label), input, o.help ? h("span", { class: "hint" }, o.help) : null);
  });
  return h("div", { class: "form-grid" }, fields);
}

export function cliLine(name, options, values) {
  const argv = ["dlnet", name];
  for (const o of options.filter((x) => x.positional)) {
    const v = values[o.dest];
    if (v !== undefined && v !== null && v !== "") argv.push(...(Array.isArray(v) ? v : [v]).map(String));
  }
  for (const o of options.filter((x) => !x.positional)) {
    const v = values[o.dest];
    if (v === undefined || v === null || v === "" || v === false || (Array.isArray(v) && !v.length)) continue;
    if (v === true) argv.push(o.flag);
    else argv.push(o.flag, ...(Array.isArray(v) ? v : [v]).map(String));
  }
  return commandText(argv);
}
/** "data/iris.csv" -> "iris-0131-0942": a run name that is readable and (almost) never taken. */
export function autoRunName(data) {
  const base = (data || "").split("/").pop().replace(/\.[^.]+$/, "").replace(/[^\w.-]/g, "_");
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return base + "-" + p(d.getMonth() + 1) + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes());
}

/** The budgets `--budget` takes: 90s, 5m, 1.5h, 1h30m, 300 (seconds) or 400ep (parse_budget_mode). */
export const BUDGET_RE = /^(?:(?:\d+(?:\.\d+)?[hms])+|\d+(?:\.\d+)?(?:ep)?)$/i;
const BUDGET_SECONDS = { s: 1, m: 60, h: 3600 };

/** "1h30m" -> 5400 seconds; an epoch budget ("400ep") has no wall-clock length: null. */
export function budgetSeconds(text) {
  const s = String(text || "").trim().toLowerCase();
  if (!BUDGET_RE.test(s) || s.endsWith("ep")) return null;
  return [...s.matchAll(/(\d+(?:\.\d+)?)([hms]?)/g)].reduce((sum, m) => sum + Number(m[1]) * BUDGET_SECONDS[m[2] || "s"], 0);
}

/* The folders DLNet writes itself or keeps for code (Workspace.WRITE_PROTECTED): never offered as data. */
export const OWN_FOLDERS = ["jobs", "runs", "trials", "sweeps", "studies", "benchmarks", "models", "chats", "novelty", "packs"];

/** The files a form may offer: data/ first and asked for on its own (a workspace full of runs fills the
 * listing before "data" comes), then the files the user put anywhere else in the workspace. */
export async function userFiles() {
  const ask = (folder) => tool("dlnet_files", { folder, depth: 4, limit: 1000 }).then((r) => r.entries.filter((e) => e.type === "file"));
  const [data, all] = await Promise.all([ask("data").catch(() => []), ask(".")]);
  const known = new Set(data.map((e) => e.path));
  return [...data, ...all.filter((e) => !known.has(e.path) && !OWN_FOLDERS.includes(e.path.split("/")[0]))];
}

/** A path of the workspace the way the lists name it: a stored command holds absolute paths. */
export function relPath(path, root) {
  const full = String(path).replaceAll("\\", "/");
  const base = String(root || "").replaceAll("\\", "/").replace(/\/$/, "") + "/";
  return full.startsWith(base) ? full.slice(base.length) : path;
}

export const BASIC = ["data", "gt", "out", "budget", "topk", "papers", "paper_recipe"];

/* the header of a CSV: the target column is chosen from it (DLNet cannot guess which one is the label) */
export async function csvColumns(path) {
  const r = await tool("dlnet_read_file", { path, limit: 8192 });
  const line = (r.text || "").split(/\r?\n/)[0] || "";
  const sep = [",", ";", "\t", "|"].map((c) => [c, line.split(c).length]).sort((a, b) => b[1] - a[1])[0][0];
  return line.split(sep).map((c) => c.trim().replace(/^"|"$/g, "")).filter(Boolean);
}
export const guessTarget = (cols) => cols.find((c) => /^(label|target|class|y|outcome|species)$/i.test(c)) || cols[cols.length - 1] || "";

/** Why the target was guessed: by its name, or just because it is the last column (then say "check it"). */
export function guessWhy(cols, target) {
  return /^(label|target|class|y|outcome|species)$/i.test(target) ? "name" : cols.length && target === cols[cols.length - 1] ? "last" : "first";
}

/** The first rows of a CSV: sample values and the number of distinct values of one column. */
export async function csvSample(path, column) {
  const r = await tool("dlnet_read_file", { path, limit: 8192 });
  const lines = (r.text || "").split(/\r?\n/).filter(Boolean);
  const cols = await csvColumns(path);
  const i = cols.indexOf(column);
  const sep = [",", ";", "\t", "|"].map((c) => [c, (lines[0] || "").split(c).length]).sort((a, b) => b[1] - a[1])[0][0];
  const vals = lines.slice(1).map((l) => (l.split(sep)[i] || "").trim().replace(/^"|"$/g, "")).filter((v) => v !== "");
  return { rows: vals.length, distinct: new Set(vals).size, sample: [...new Set(vals)].slice(0, 5) };
}

/** `dlnet design` argv of a finished or failed run -> form values (the inverse of cliLine). */
export function parseCommand(options, argv) {
  const out = {};
  const at = (argv || []).indexOf("design");
  const args = at >= 0 ? argv.slice(at + 1) : [];
  const byFlag = new Map(options.map((o) => [o.flag, o]));
  for (let i = 0; i < args.length; i++) {
    const o = byFlag.get(args[i]);
    if (!o) continue;
    if (o.kind === "bool") { out[o.dest] = true; continue; }
    const vals = [];
    while (i + 1 < args.length && !args[i + 1].startsWith("--")) vals.push(args[++i]);
    out[o.dest] = o.kind === "list" ? vals : o.kind === "int" ? parseInt(vals[0], 10) : o.kind === "float" ? parseFloat(vals[0]) : vals.join(" ");
  }
  return out;
}
