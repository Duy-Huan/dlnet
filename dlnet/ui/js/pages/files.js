import { api, fileUrl, tool } from "../api.js";
import { act, empty, head, importFromComputer, kv, toast } from "../components.js";
import { DATA_EXT, TEXT_EXT, TOKEN, bytes, ext, h, t } from "../core.js";

export async function viewFiles(main) {
  const tree = h("div", { class: "list" });
  const preview = h("div", { class: "grow card" });
  let selected = null;
  const drop = h("div", { class: "drop" }, t("files.drop"));
  const picker = h("input", { type: "file", multiple: true, style: "display:none", onchange: () => upload(picker.files) });
  drop.append(" ", h("button", { type: "button", class: "chip", onclick: () => picker.click() }, t("files.choose")), picker);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); });

  async function upload(files) {
    for (const f of files) {
      const dest = (/\.ya?ml$/i.test(f.name) ? "papers/" : "data/") + f.name.replace(/[^\w.-]/g, "_");
      toast(t("files.uploading", { name: f.name }));
      let r;
      try { r = await fetch(fileUrl(dest).split("?")[0], { method: "PUT", body: f, headers: { "X-DLNet-Token": TOKEN } }); }
      catch (e) { toast(t("error.offline")); return; }
      if (r.status === 401) { toast(t("error.expired")); return; }
      if (!r.ok) { toast(((await r.json().catch(() => ({}))).error) || r.statusText); return; }
    }
    toast(t("files.uploaded", { n: files.length }));
    load();
  }
  async function show(entry) {
    selected = entry.path;
    for (const b of tree.querySelectorAll(".item")) b.classList.toggle("on", b.dataset.path === selected);
    const kids = [h("div", { class: "mono", style: "font-weight:500; overflow-wrap:anywhere" }, entry.path),
      h("div", { class: "hint", style: "margin:4px 0 16px" }, bytes(entry.bytes) + " · " + entry.modified)];
    const e = ext(entry.path);
    const actions = h("div", { class: "row", style: "margin-top:16px" });
    if (DATA_EXT.includes(e) && entry.path.startsWith("data/")) {
      const info = h("div", { class: "grid3 sunken" }, h("div", { class: "hint" }, t("files.detecting")));
      kids.push(info);
      actions.append(h("a", { class: "btn primary", href: "#/start/new?data=" + encodeURIComponent(entry.path) }, t("files.use_input")));
      if (e === ".csv") {
        info.replaceChildren(h("p", { class: "hint" }, t("files.csv_hint")));
      } else tool("dlnet_profile", { data: entry.path }).then((p) => {
        if (selected !== entry.path) return;
        const pr = p.profile || {};
        info.replaceChildren(
          kv(t("files.kind"), t("kind." + (p.plugin || "unknown"))),
          kv(t("files.task"), pr.task || "—"),
          kv(t("files.shape"), pr.shape ? pr.shape.join(" × ") : (pr.n_features ? t("files.features", { n: pr.n_features }) : "—")),
          kv(t("files.samples"), pr.n_train ? t("files.train_samples", { n: pr.n_train }) : "—"),
          kv(t("files.classes"), pr.n_classes || "—"));
      }).catch((err) => { if (selected === entry.path) info.replaceChildren(h("p", { class: "hint warn" }, t("files.not_data") + " " + err.message)); });
    }
    if (TEXT_EXT.includes(e) && entry.bytes < 2_000_000) {
      const pre = h("pre", { class: "code", style: "max-height:420px; overflow:auto" }, "…");
      kids.push(h("div", { style: "margin-top:14px" }, pre));
      tool("dlnet_read_file", { path: entry.path, limit: 6000 }).then((r) => { pre.textContent = r.text + (r.more ? "\n…" : ""); })
        .catch((err) => { pre.textContent = err.message; });
    }
    actions.append(h("a", { class: "btn", href: fileUrl(entry.path), target: "_blank", rel: "noopener" }, t("files.open_raw")),
      h("a", { class: "btn", href: fileUrl(entry.path, true) }, t("common.download")));
    kids.push(actions);
    preview.replaceChildren(...kids);
  }
  async function load() {
    const r = await tool("dlnet_files", { depth: 3, limit: 600 });
    const entries = r.entries.filter((e) => !e.path.startsWith("jobs/") && !e.path.startsWith("runs/_trash"));
    let last = null;
    const items = [];
    for (const e of entries) {
      const folder = e.path.includes("/") ? e.path.slice(0, e.path.lastIndexOf("/") + 1) : "./";
      if (folder !== last) { items.push(h("div", { class: "mono hint", style: "padding:12px 10px 4px; overflow-wrap:anywhere" }, folder)); last = folder; }
      if (e.type === "dir") continue;
      items.push(h("button", { class: "item", type: "button", "data-path": e.path, onclick: () => show(e) },
        h("span", { class: "mono", title: e.path }, e.path.slice(folder === "./" ? 0 : folder.length)), h("span", { class: "meta" }, bytes(e.bytes))));
    }
    tree.replaceChildren(...(items.length ? items : [empty(t("files.empty"), h("button", { type: "button", class: "primary", onclick: () => importFromComputer(() => load()) }, t("files.import")))]));
    if (!selected) preview.replaceChildren(h("p", { class: "hint" }, t("files.pick")));
  }
  main.replaceChildren(
    head(t("files.title"), t("files.lead"),
      h("button", { type: "button", class: "primary", onclick: () => importFromComputer(() => load()) }, t("files.import")),
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: "data" })) }, t("common.reveal"))),
    drop,
    h("div", { class: "split", style: "margin-top:20px" }, h("nav", { class: "side card", style: "padding:6px; max-height:70vh; overflow:auto", "aria-label": t("files.title") }, tree), preview));
  await load();
}
