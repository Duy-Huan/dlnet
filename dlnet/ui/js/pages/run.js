import { api, fileUrl, tool } from "../api.js";
import { act, clickRow, copy, crumbs, head, rowLink, table, toast } from "../components.js";
import { S, busy, bytes, commandText, every, fmt, h, oneLine, statusText, t } from "../core.js";
import { verdictText } from "./runs.js";

export async function viewRun(main, name) {
  async function load() {
    const d = await api("GET", "/api/run/" + encodeURIComponent(name));
    const b = d.board;
    const run = d.run || {};
    const kids = [];
    const actions = [
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: run.path || "runs/" + name })) }, t("common.reveal")),
      run.job_id ? h("a", { class: "btn", href: "#/lab/jobs?id=" + encodeURIComponent(run.job_id) }, t("run.open_log")) : null,
      busy(run.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await api("POST", "/api/job/cancel", { id: run.job_id }); toast(t("run.cancelled")); load(); }) }, t("run.cancel"))
        : h("button", { type: "button", class: "danger", onclick: act(async () => {
          if (!confirm(t("run.trash_confirm", { name }))) return;
          const r = await api("POST", "/api/run/trash", { name });
          toast(t("run.trashed", { path: r.moved_to }));
          location.hash = "#/designs";
        }) }, t("run.trash")),
    ].filter(Boolean);
    if (b) {
      const top = b.top_k[0];
      const v = b.verdict || {};
      kids.push(h("p", { class: v.beats_reference ? "good" : "warn" }, v.beats_reference ? t("run.beats") : t("run.not_beats")));
      const rows = b.top_k.map((r) => clickRow("#/designs/model/" + encodeURIComponent(name + "/" + r.name),
        h("td", { class: "muted" }, r.rank), h("td", {}, rowLink("#/designs/model/" + encodeURIComponent(name + "/" + r.name), h("span", { class: "mono", style: r.rank === 1 ? "font-weight:600" : "" }, r.name))),
        h("td", { class: "r num" }, (r.params || 0).toLocaleString()),
        h("td", { class: "r num" }, fmt(r.val_mean), h("span", { class: "pm" }, r.val_std ? " ±" + fmt(r.val_std) : "")),
        h("td", { class: "r num" }, fmt((r.test || {}).score)), h("td", {}, "")));
      const ref = (b.reference || []).slice().sort((a, c) => (c.val || 0) - (a.val || 0))[0];
      if (ref) rows.push(h("tr", { class: "sep" }, h("td", { class: "muted" }, "R"),
        h("td", {}, ref.name, h("span", { class: "sub" }, t("run.classical"))), h("td", { class: "r num" }, "—"),
        h("td", { class: "r num" }, fmt(ref.val)), h("td", { class: "r num" }, fmt((ref.test || {}).score)), h("td", {}, "")));
      const papers = (b.papers || []).filter((p) => p.common);
      papers.forEach((p, i) => {
        const vs = p.vs_top1 || {};
        rows.push(h("tr", { class: i === 0 ? "sep" : "" }, h("td", { class: "muted" }, "P"),
          h("td", {}, p.paper || p.name, h("span", { class: "sub" }, t("run.paper_level", { l: p.level || "?" }))),
          h("td", { class: "r num" }, (p.params || 0).toLocaleString()),
          h("td", { class: "r num" }, fmt(p.common.val_mean), h("span", { class: "pm" }, p.common.val_std ? " ±" + fmt(p.common.val_std) : "")),
          h("td", { class: "r num" }, fmt((p.common.test || {}).score)),
          h("td", { class: "num", style: "font-size:12px" }, vs.diff === null || vs.diff === undefined ? "—"
            : (vs.diff >= 0 ? "+" : "") + fmt(vs.diff) + (vs.p_holm === null || vs.p_holm === undefined ? "" : " · p " + fmt(vs.p_holm, 3)),
            h("span", { class: "sub" }, verdictText(vs.verdict)))));
      });
      kids.push(h("section", { style: "margin-top:16px" }, h("h2", {}, t("run.results")), table([{ label: "#" }, { label: t("run.col.network") }, { label: t("run.col.params"), r: 1 },
        { label: t("run.col.val", { n: top.n_runs || 1 }), r: 1 }, { label: t("run.col.test"), r: 1 }, { label: t("run.col.vs") }], rows, 700),
        h("p", { class: "hint" }, t("run.click_model")),
        papers.length ? h("p", { class: "hint" }, t("run.papers_note", { n: top.n_runs || 1 })) : null,
        (b.papers_failed || []).length ? h("p", { class: "hint warn" }, t("run.papers_failed", { n: b.papers_failed.length }) + " " +
          b.papers_failed.map((f) => f.card.split("/").pop() + ": " + f.error).join("; ")) : null));
      const files = (d.files || []).filter((f) => f.type === "file");
      const svg = files.find((f) => f.path.endsWith("/architecture.svg") && f.path.includes("/" + top.name + "/"));
      kids.push(h("section", { class: "split" },
        h("div", { class: "grow" }, h("h2", {}, top.name),
          svg ? h("div", { class: "diagram" }, h("img", { src: fileUrl(svg.path), alt: t("run.diagram_alt", { name: top.name }) }))
            : h("div", { class: "empty" }, t("run.no_diagram"))),
        h("div", { class: "side" }, h("h2", {}, t("run.files")), h("div", { class: "list" },
          files.filter((f) => /\/(leaderboard\.md|results\.tex|baselines\.ipynb)$/.test(f.path) || /\/top\d+_[^/]+\/(model\.py|report\.md|train\.py)$/.test(f.path))
            .slice(0, 14).map((f) => h("a", { class: "item", href: fileUrl(f.path), target: "_blank", rel: "noopener" },
              h("span", { class: "mono", title: f.path }, f.path.split("/").slice(2).join("/")), h("span", { class: "meta" }, bytes(f.bytes))))),
          h("button", { type: "button", style: "margin-top:12px", onclick: act(async () => {
            const z = await tool("dlnet_archive", { path: run.path || "runs/" + name });
            location.href = fileUrl(z.path || z.zip, true);
          }) }, t("run.download_zip")))));
    } else {
      kids.push(h("p", { class: "lead" }, statusText(run.status)));
    }
    const cmd = commandText(run.command);
    kids.push(h("section", {}, h("h2", {}, t("run.command")),
      cmd ? h("div", { class: "row", style: "align-items:flex-start" }, h("pre", { class: "code", style: "flex:1 1 420px" }, cmd),
        h("button", { type: "button", onclick: () => copy(oneLine(cmd)) }, t("common.copy")))
        : h("p", { class: "hint" }, t("run.no_command"))));
    if (d.latex) {
      kids.push(h("section", {}, h("h2", {}, t("run.latex")),
        h("div", { class: "row", style: "margin-bottom:10px" }, h("button", { type: "button", onclick: () => copy(d.latex) }, t("common.copy")),
          h("a", { class: "btn", href: fileUrl(run.path + "/results.tex", true) }, t("common.download"))),
        h("pre", { class: "code" }, d.latex)));
    }
    if (d.log && d.log.length && busy(run.status)) kids.push(h("section", {}, h("h2", {}, t("run.log")), h("pre", { class: "code" }, d.log.join("\n"))));
    const sub = b ? [b.task, t("run.metric", { m: b.metric }), (b.budget || {}).budget ? t("run.budget", { b: b.budget.budget }) : null].filter(Boolean).join(" · ") : null;
    main.replaceChildren(crumbs({ label: t("nav.designs"), href: "#/designs" }, { label: t("nav.runs"), href: "#/designs" }, { label: name }),
      head(name, sub, ...actions), ...kids);
    return busy(run.status);
  }
  if (await load()) every(4000, async () => { if (S.view === "designs/run" && !(await load())) clearInterval(S.timer); });
}
