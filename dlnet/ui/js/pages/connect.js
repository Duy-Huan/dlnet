import { api } from "../api.js";
import { act, callsTable, clientState, copy, head, table, toast } from "../components.js";
import { S, ago, duration, every, h, statusEl, t } from "../core.js";

function clientSnippet(c, url, token) {
  const tok = token || "<token>";
  if (c === "claude") return 'claude mcp add --scope user --transport http dlnet ' + url + ' \\\n  --header "Authorization: Bearer ' + tok + '"';
  if (c === "codex") return '# ~/.codex/config.toml\n[mcp_servers.dlnet]\nurl = "' + url + '"\nhttp_headers = { Authorization = "Bearer ' + tok + '" }';
  return '// ~/.gemini/config/mcp_config.json\n{\n  "mcpServers": {\n    "dlnet": {\n      "serverUrl": "' + url + '",\n      "headers": { "Authorization": "Bearer ' + tok + '" }\n    }\n  }\n}';
}

export async function viewConnect(main) {
  const st = { showToken: false, form: null, data: null, snippet: null };
  const serverBox = h("div", { class: "card" });
  const toolboxBox = h("div", { class: "card" });
  const clientsBox = h("div", { class: "cols3" });
  const sessionsBox = h("div");
  const callsBox = h("div");
  const logPre = h("pre", { class: "code", style: "max-height:280px; overflow:auto" });
  const testOut = h("p", { class: "hint" });
  const { tools } = await api("GET", "/api/tools");

  async function refresh() {
    st.data = await api("GET", "/api/mcp");
    if (!st.form) st.form = { ...st.data.settings };
    if (!serverBox.contains(document.activeElement) || document.activeElement.tagName === "BUTTON") drawServer();
    drawClients();
    drawToolbox();
    const a = st.data.activity;
    sessionsBox.replaceChildren(a && a.sessions.length ? table([{ label: t("ai.col.client") }, { label: t("ai.col.protocol") }, { label: t("ai.col.since") }, { label: t("ai.col.seen") }],
      a.sessions.map((s) => h("tr", {}, h("td", { class: "mono", style: "font-size:12px" }, s.client), h("td", { class: "mono", style: "font-size:12px" }, s.version),
        h("td", { class: "muted" }, ago(s.created)), h("td", { class: "muted" }, ago(s.seen)))), 520)
      : h("p", { class: "hint" }, st.data.running ? t("ai.no_sessions") : t("overview.mcp_off")));
    callsBox.replaceChildren(a && a.calls.length ? callsTable(a.calls.slice(0, 30)) : h("p", { class: "hint" }, st.data.running ? t("ai.no_calls") : t("overview.mcp_off")));
    const stick = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 8;
    logPre.textContent = (st.data.log || []).slice(-60).join("\n") || t("ai.no_activity");
    if (stick) logPre.scrollTop = logPre.scrollHeight;
  }
  function field(label, input) { return h("label", { class: "field", style: "margin:0" }, h("span", {}, label), input); }
  function drawServer() {
    const d = st.data;
    const f = st.form;
    const on = d.running;
    const token = on ? d.token : d.settings.token;
    const num = (k, w) => h("input", { type: "number", value: f[k], style: "width:" + w + "px", oninput: (e) => { f[k] = Number(e.target.value); } });
    const chk = (k, label) => h("label", { class: "check", style: "display:flex" }, h("input", { type: "checkbox", checked: f[k], onchange: (e) => { f[k] = e.target.checked; } }), label);
    serverBox.replaceChildren(
      h("div", { class: "head", style: "margin-bottom:8px" },
        h("div", {}, h("div", { class: "row" }, statusEl(on ? "active" : "offline", on ? t("ai.running") : t("ai.stopped")),
          on ? h("span", { class: "mono muted", style: "font-size:12px" }, d.url) : null),
          on ? h("p", { class: "hint" }, t("ai.uptime", { d: duration(d.activity ? d.activity.uptime : null), pid: d.pid })) : null),
        h("div", { class: "row" },
          on ? h("button", { type: "button", onclick: act(async () => { await api("POST", "/api/mcp/stop", {}); await refresh(); }) }, t("ai.stop"))
            : h("button", { type: "button", class: "primary", onclick: act(async () => { await api("POST", "/api/mcp/start", f); toast(t("ai.started")); await refresh(); }) }, t("ai.start")),
          on ? h("button", { type: "button", onclick: act(async () => { await api("POST", "/api/mcp/start", f); toast(t("ai.restarted")); await refresh(); }) }, t("ai.restart")) : null,
          h("button", { type: "button", disabled: !on, onclick: act(test) }, t("ai.test")))),
      testOut, d.container ? h("p", { class: "hint" }, t("ai.container_hint", { url: d.url })) : null,
      h("div", { class: "row", style: "margin-top:12px" }, h("span", { class: "muted" }, t("ai.token")),
        h("span", { class: "mono", style: "font-size:12px; overflow-wrap:anywhere" }, st.showToken ? token : "•".repeat(16)),
        h("button", { type: "button", class: "chip", onclick: () => { st.showToken = !st.showToken; drawServer(); drawToolbox(); } }, st.showToken ? t("ai.hide") : t("ai.show")),
        h("button", { type: "button", class: "chip", onclick: () => copy(token) }, t("common.copy")),
        h("button", { type: "button", class: "chip", onclick: act(async () => {
          if (!confirm(t("ai.rotate_confirm"))) return;
          await api("POST", "/api/mcp/settings", { rotate_token: true });
          if (on) await api("POST", "/api/mcp/start", f);
          st.form = null;
          await refresh();
          toast(t("ai.rotated"));
        }) }, t("ai.rotate"))),
      h("p", { class: "hint" }, t("ai.token_hint")),
      h("details", { class: "more", open: !on ? true : null }, h("summary", {}, t("ai.settings")),
        h("div", { class: "row", style: "gap:18px; align-items:flex-end" },
          field(t("ai.port"), num("port", 100)), field(t("ai.max_jobs"), num("max_jobs", 80)),
          field(t("ai.max_budget"), h("input", { type: "text", class: "mono", value: f.max_budget, style: "width:100px", oninput: (e) => { f.max_budget = e.target.value; } }))),
        h("div", { style: "margin-top:10px" }, d.container ? null : chk("lan", t("ai.lan")), chk("allow_fetch", t("ai.fetch")), chk("autostart", t("ai.autostart"))),
        h("p", { class: "hint" }, t("ai.lan_hint")),
        h("div", { class: "row", style: "margin-top:10px" }, h("button", { type: "button", onclick: act(async () => {
          await api("POST", "/api/mcp/settings", f);
          if (on) { await api("POST", "/api/mcp/start", f); toast(t("ai.restarted")); } else toast(t("ai.saved"));
          await refresh();
        }) }, on ? t("ai.save_restart") : t("ai.save")),
        h("span", { class: "hint mono", style: "margin:0" }, "dlnet serve --port " + f.port + (f.lan ? " --host 0.0.0.0" : "") + " --max-jobs " + f.max_jobs + " --max-budget " + f.max_budget + (f.allow_fetch ? " --allow-fetch" : "")))));
  }
  /* The exact commands to put DLNet in an agent toolbox (the agent's own MCP configuration). The copy
   * button always copies the real token; the screen shows it only after "Show". */
  function drawToolbox() {
    const d = st.data;
    const url = d.running ? d.url : "http://127.0.0.1:" + d.settings.port + "/mcp";
    const token = d.running ? d.token : d.settings.token;
    const shown = (cmd) => (st.showToken || !token ? cmd : cmd.split(token).join("<token>"));
    const row = (title, cmd, note, tag) => h("div", { class: "toolrow" },
      h("div", { class: "row" }, h("strong", {}, title), tag ? h("span", { class: "tag" }, tag) : null),
      h("div", { class: "row", style: "align-items:flex-start" }, h("pre", { class: "code", style: "flex:1 1 420px" }, shown(cmd)),
        h("button", { type: "button", "aria-label": t("connect.copy_cmd", { what: title }), onclick: () => copy(cmd) }, t("common.copy"))),
      note ? h("p", { class: "hint" }, note) : null);
    const podman = "podman run --rm -p 127.0.0.1:8765:8765 -v ./work:/workspace:Z -e DLNET_TOKEN=" + token + " dlnet serve --host 0.0.0.0 --workspace /workspace";
    toolboxBox.replaceChildren(h("h2", {}, t("connect.toolbox")), h("p", { class: "hint", style: "margin:-4px 0 14px" }, t("connect.toolbox_hint")),
      row(t("connect.stdio_npx"), "npx -y dlnet-mcp", t("connect.stdio_npx_note"), t("connect.not_published")),
      row(t("connect.stdio_cli"), "dlnet mcp --stdio", t("connect.stdio_cli_note")),
      row(t("connect.http"), "url: " + url + "\nAuthorization: Bearer " + token, t("connect.http_note", { state: d.running ? t("ai.running") : t("ai.stopped") })),
      row(t("connect.podman"), podman, t("connect.podman_note")),
      h("div", { class: "row" }, h("button", { type: "button", class: "chip", onclick: () => { st.showToken = !st.showToken; drawServer(); drawToolbox(); } }, st.showToken ? t("ai.hide") : t("ai.show")),
        h("span", { class: "hint", style: "margin:0" }, t("connect.token_hint"))));
  }
  function drawClients() {
    const d = st.data;
    clientsBox.replaceChildren(...d.clients.map((c) => {
      const url = d.running ? d.url : "http://127.0.0.1:" + d.settings.port + "/mcp";
      const connectBtn = h("button", { type: "button", class: c.state === "not_configured" || c.state === "stale" ? "primary" : "", onclick: act(async () => {
        const r = await api("POST", "/api/clients/connect", { client: c.client });
        toast(t("ai.registered", { client: c.title, file: r.file }));
        await refresh();
      }) }, c.registered ? (c.state === "stale" ? t("ai.update") : t("ai.rewrite")) : t("ai.register"));
      const offBtn = c.registered ? h("button", { type: "button", class: "danger", onclick: act(async () => {
        if (!confirm(t("ai.unregister_confirm", { client: c.title }))) return;
        await api("POST", "/api/clients/connect", { client: c.client, on: false });
        toast(t("ai.unregistered", { client: c.title }));
        await refresh();
      }) }, t("ai.unregister")) : null;
      const snip = h("pre", { class: "code", hidden: !c.container && st.snippet !== c.client }, clientSnippet(c.client, url, st.showToken ? (d.running ? d.token : d.settings.token) : null));
      return h("div", { class: "card client" },
        h("div", { class: "top" }, h("h3", { style: "margin:0" }, c.title), clientState(c.state)),
        h("p", { class: "hint", style: "margin:0" }, t("client.help." + (c.container ? "container." : "") + c.state)),
        h("div", { class: "facts" },
          c.container ? null : h("span", {}, c.program ? t("ai.program_found", { p: c.program }) : t("ai.not_installed")),
          c.container ? null : h("span", { class: "mono", style: "overflow-wrap:anywhere" }, t("ai.config_file", { f: c.file })),
          c.url && c.url !== url ? h("span", { class: "warn" }, t("ai.points_to", { u: c.url })) : null,
          c.last_seen ? h("span", {}, t("ai.last_seen", { t: ago(c.last_seen) }) + " · " + t("ai.calls_n", { n: c.calls }) + (c.reported_as ? " · " + c.reported_as : "")) : null,
          c.error ? h("span", { class: "bad" }, c.error) : null),
        c.container ? h("div", { class: "row" }, h("button", { type: "button", class: "chip", onclick: () => copy(snip.textContent) }, t("common.copy")))
          : h("div", { class: "row" }, connectBtn, offBtn,
            h("button", { type: "button", class: "chip", onclick: () => { st.snippet = st.snippet === c.client ? null : c.client; drawClients(); } }, t("ai.manual"))),
        snip);
    }));
  }
  async function test() {
    testOut.className = "hint";
    testOut.textContent = t("ai.testing");
    const r = await api("POST", "/api/mcp/test", {});
    testOut.className = r.ok ? "good" : "bad";
    testOut.textContent = r.ok ? t("ai.test_ok", { tools: r.tools, ms: r.ms, proto: r.protocol }) : t("ai.test_fail", { err: r.error });
  }
  main.replaceChildren(
    head(t("ai.title"), t("ai.lead")),
    toolboxBox,
    h("h2", { style: "margin-top:32px" }, t("ai.server")), serverBox,
    h("section", {}, h("h2", {}, t("ai.clients")), h("p", { class: "hint", style: "margin:-6px 0 12px" }, t("ai.clients_hint")), clientsBox),
    h("div", { class: "cols2", style: "margin-top:32px" },
      h("div", { class: "card" }, h("h2", {}, t("ai.sessions")), sessionsBox),
      h("div", { class: "card" }, h("h2", {}, t("ai.calls")), callsBox)),
    h("section", {}, h("h2", {}, t("ai.activity")), logPre),
    h("section", {}, h("details", {}, h("summary", { class: "hint" }, t("ai.abilities", { n: tools.length })),
      h("ul", { class: "plain", style: "margin-top:10px" }, tools.map((x) => h("li", {}, h("span", { class: "mono", style: "font-size:12px" }, x.name), " — ", t("tool." + x.name)))))));
  await refresh();
  every(3000, () => { if (S.view === "connect") refresh().catch(() => {}); });
}
