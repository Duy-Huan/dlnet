import { api } from "../api.js";
import { act, copy, head, pickPath, toast } from "../components.js";
import { h, oneLine, store, t } from "../core.js";
import { cliLine, commands, optionForm } from "../forms.js";

export async function viewCommands(main, rest) {
  const cmds = await commands();
  const runnable = cmds.filter((c) => c.options);
  const current = runnable.find((c) => c.name === rest) || runnable.find((c) => c.name === "plan") || runnable[0];
  const values = {};
  const pre = h("pre", { class: "code" });
  const update = () => { pre.textContent = cliLine(current.name, current.options, values); };
  const req = current.options.filter((o) => o.required);
  const opt = current.options.filter((o) => !o.required);
  main.replaceChildren(
    head(t("cmd.title"), t("cmd.lead")),
    h("div", { class: "split" },
      h("nav", { class: "side" }, h("div", { class: "list card", style: "padding:6px" }, cmds.map((c) => c.options
        ? h("a", { class: "item" + (c === current ? " on" : ""), href: "#/lab/commands/" + c.name }, h("span", { class: "two" }, h("span", { class: "mono" }, "dlnet " + c.name), h("span", { class: "meta", style: "white-space:normal" }, c.help)))
        : h("div", { class: "item", style: "opacity:.7" }, h("span", { class: "two" }, h("span", { class: "mono" }, "dlnet " + c.name), h("span", { class: "meta", style: "white-space:normal" }, t("cmd.managed", { where: t("cmd.where." + c.name) }))))))),
      h("div", { class: "grow card" },
        h("h3", { class: "mono" }, "dlnet " + current.name), h("p", { class: "hint", style: "margin:0 0 16px" }, current.help),
        req.length ? optionForm(req, values, update) : null,
        opt.length ? h("details", { class: "more", open: req.length ? null : true }, h("summary", {}, t("cmd.options", { n: opt.length })), optionForm(opt, values, update)) : h("p", { class: "hint" }, t("cmd.no_options")),
        h("h2", { style: "margin-top:18px" }, t("run.command")), pre,
        h("div", { class: "row", style: "margin-top:12px" },
          h("button", { type: "button", class: "primary", onclick: act(async () => {
            const r = await api("POST", "/api/command", { command: current.name, values });
            toast(t("cmd.started"));
            location.hash = "#/lab/jobs?id=" + encodeURIComponent(r.job_id);
          }) }, t("cmd.run")),
          h("button", { type: "button", onclick: () => copy(oneLine(pre.textContent)) }, t("new.copy_command")),
          h("button", { type: "button", onclick: () => pickPath("file", store("import_dir") || "").then((p) => { if (p) copy(p); }) }, t("cmd.copy_path"))),
        h("p", { class: "hint" }, t("cmd.paths_hint")))));
  update();
}
