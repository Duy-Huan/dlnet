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
      return h("label", { class: "check", style: "display:flex", title: o.help }, h("input", { type: "checkbox", checked: values[o.dest] === true, onchange: (e) => set(e.target.checked) }),
        h("span", { class: "mono", style: "font-size:12px" }, label));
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
export const BASIC = ["data", "gt", "out", "budget", "topk", "papers", "paper_recipe"];

/* the header of a CSV: the target column is chosen from it (DLNet cannot guess which one is the label) */
export async function csvColumns(path) {
  const r = await tool("dlnet_read_file", { path, limit: 8192 });
  const line = (r.text || "").split(/\r?\n/)[0] || "";
  const sep = [",", ";", "\t", "|"].map((c) => [c, line.split(c).length]).sort((a, b) => b[1] - a[1])[0][0];
  return line.split(sep).map((c) => c.trim().replace(/^"|"$/g, "")).filter(Boolean);
}
export const guessTarget = (cols) => cols.find((c) => /^(label|target|class|y|outcome|species)$/i.test(c)) || cols[cols.length - 1] || "";
