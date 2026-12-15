import { api } from "../api.js";
import { LAB_COLORS, curvesChart } from "../charts.js";
import { act, table, toast } from "../components.js";
import { h, statusEl, store, t } from "../core.js";

export function colabCard() {
  const box = h("details", { class: "card", style: "margin-bottom:16px", open: store("colab_open") !== "0" ? "open" : null });
  box.addEventListener("toggle", () => store("colab_open", box.open ? "1" : "0"));
  const body = h("div");
  const codeIn = h("input", { type: "text", class: "mono", placeholder: t("colab.code_ph"), "aria-label": t("colab.code_ph"), style: "min-width:260px" });
  const st = { data: null };
  const post = (sub, b) => api("POST", "/api/lab/colab" + sub, b || {});
  function alertsBox(d) {
    return d.alerts.map((a) => h("p", { class: a.level === "block" ? "bad" : "warn", style: "margin:6px 0" },
      t("colab.alert." + a.code, { balance: a.balance !== undefined ? a.balance.toFixed(2) : "", limit: a.limit, hours: a.hours })));
  }
  function loginPart(d) {
    const lg = d.login || {};
    const parts = [h("p", { class: "hint" }, t("colab.not_logged_in"))];
    if (lg.state === "url" || lg.state === "checking") {
      parts.push(h("p", {}, h("a", { href: lg.url, target: "_blank", rel: "noopener" }, t("colab.open_url"))),
        h("div", { class: "row" }, codeIn, h("button", { type: "button", class: "primary", disabled: lg.state === "checking" ? "disabled" : null,
          onclick: act(async () => { await post("/login/code", { code: codeIn.value }); codeIn.value = ""; refresh(); }) }, t("colab.submit_code"))),
        h("p", { class: "hint" }, lg.state === "checking" ? t("colab.checking") : t("colab.paste_hint")));
    } else {
      if (lg.state === "failed") parts.push(h("p", { class: "bad" }, lg.error || t("colab.login_failed")));
      parts.push(h("button", { type: "button", class: "primary", disabled: lg.state === "starting" ? "disabled" : null,
        onclick: act(async () => { await post("/login"); refresh(); }) }, t("colab.login")));
    }
    return parts;
  }
  function settingsForm(d) {
    const v = { ...d.settings };
    const num = (k, lab, step) => h("label", { class: "field" }, h("span", {}, lab),
      h("input", { type: "number", min: 0, step: step || "any", value: String(v[k]), style: "width:110px", oninput: (e) => { v[k] = e.target.value; } }));
    return h("details", {}, h("summary", { class: "hint" }, t("colab.settings")),
      h("div", { class: "row", style: "margin-top:8px" }, num("warn_units", t("colab.warn_units")), num("warn_hours", t("colab.warn_hours")), num("block_units", t("colab.block_units")), num("max_sessions", t("colab.max_sessions"), 1),
        h("button", { type: "button", onclick: act(async () => { await post("/settings", v); toast(t("colab.saved")); refresh(); }) }, t("colab.save"))),
      h("p", { class: "hint" }, t("colab.settings_hint")));
  }
  function draw(d) {
    st.data = d;
    const kids = [];
    if (!d.installed) kids.push(h("p", {}, d.platform_ok ? t("colab.not_installed") : t("colab.no_windows")));
    else if (d.logged_in === false) kids.push(...loginPart(d));
    else {
      if (d.logged_in === null) kids.push(h("p", { class: "warn" }, t("colab.unknown") + " " + (d.error || "")), d.raw ? h("pre", { class: "code" }, d.raw) : null);
      kids.push(...alertsBox(d));
      kids.push(h("div", { class: "kpis", style: "margin:8px 0" },
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.balance")), h("div", { class: "v" }, d.balance === null ? "—" : d.balance.toFixed(2))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.rate")), h("div", { class: "v" }, d.rate === null ? "—" : d.rate.toFixed(2))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.hours_left")), h("div", { class: "v" }, d.hours_left === null ? "—" : d.hours_left.toFixed(1))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.active")), h("div", { class: "v" }, d.assignments === null ? "—" : d.assignments))));
      const hist = d.history.map((r, i) => ({ epoch: i + 1, balance: r.balance }));
      if (hist.length > 1) kids.push(curvesChart([{ rows: hist, color: LAB_COLORS[0] }], "balance", t("colab.history"), t("colab.sample")));
      kids.push(h("h3", {}, t("colab.sessions")));
      kids.push(d.sessions.length ? table([{ label: t("colab.s_name") }, { label: t("colab.s_hw") }, { label: t("colab.s_shape") }, { label: t("colab.s_status") }, { label: "" }],
        d.sessions.map((x) => h("tr", {}, h("td", { class: "mono" }, x.name), h("td", {}, x.hardware), h("td", {}, x.shape), h("td", {}, x.status || ""),
          h("td", { class: "r" }, x.name !== "?" ? h("button", { type: "button", class: "danger", onclick: act(async () => { await post("/stop", { name: x.name }); refresh(); }) }, t("lab.stop")) : "")))) :
        h("p", { class: "hint" }, d.sessions_error || t("colab.no_sessions")));
      if (d.unparsed.length) kids.push(h("p", { class: "warn" }, t("colab.unparsed")), h("pre", { class: "code" }, d.unparsed.join("\n")));
      kids.push(settingsForm(d), h("div", { class: "row", style: "margin-top:8px" }, h("button", { type: "button", onclick: act(async () => { await post("/logout"); refresh(); }) }, t("colab.logout")),
        h("button", { type: "button", onclick: () => refresh(true) }, t("colab.refresh"))));
    }
    kids.push(h("p", { class: "hint" }, t("colab.privacy")));
    box.replaceChildren(h("summary", {}, h("strong", {}, t("colab.title")), " ", d.logged_in ? statusEl("succeeded", t("colab.ready")) : statusEl("empty", t("colab.off"))), body);
    body.replaceChildren(...kids.filter(Boolean));
  }
  async function refresh(fresh) { draw(await api("GET", "/api/lab/colab" + (fresh ? "?refresh=1" : ""))); }
  return { el: box, refresh, get data() { return st.data; } };
}
