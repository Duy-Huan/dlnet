import { api } from "../api.js";
import { copy, head, toast } from "../components.js";
import { h, put, reload, statusEl, t } from "../core.js";

/** The server URL opened on `folder` (the folder an example was opened into), or as it is. */
function onFolder(url, folder) {
  if (!folder) return url;
  const u = new URL(url);
  u.searchParams.set("folder", folder);
  return u.toString();
}

export async function viewEditor(main, rest, params = {}) {
  const st = await api("GET", "/api/ide");
  if (st.url) st.url = onFolder(st.url, params.folder);

  const statusLine = h("div", { class: "ide-bar card" });
  const info = h("div", { class: "row" },
    statusEl(st.running ? "running" : "offline", st.running ? t("editor.running") : t("editor.stopped")),
    h("span", { class: "mono hint" },
      st.running
        ? t("editor.origin_line", { kind: st.kind, origin: st.origin, pid: st.pid })
        : st.installed
          ? t("editor.ready_line", { kind: st.kind })
          : t("editor.missing_line")));

  const actions = h("div", { class: "row" });
  if (!st.running) {
    const startBtn = h("button", {
      type: "button",
      class: "primary",
      disabled: !st.installed,
      onclick: async () => {
        startBtn.disabled = true;
        try {
          await api("POST", "/api/ide/start", {});
          toast(t("editor.started"));
          location.reload();
        } catch (e) {
          startBtn.disabled = !st.installed;
          toast(e.message);
        }
      },
    }, t("editor.start"));
    actions.append(startBtn);
  } else {
    const stopBtn = h("button", {
      type: "button",
      onclick: async () => {
        stopBtn.disabled = true;
        try {
          await api("POST", "/api/ide/stop", {});
          toast(t("editor.stopped_toast"));
          reload();
        } catch (e) {
          stopBtn.disabled = false;
          toast(e.message);
        }
      },
    }, t("editor.stop"));
    actions.append(stopBtn);
    if (st.url) {
      actions.append(h("a", {
        class: "btn",
        href: st.url,
        target: "_blank",
        rel: "noopener noreferrer",
      }, t("editor.open_tab")));
    }
  }
  statusLine.append(info, actions);
  if (st.password) {  // code-server asks for it on its own login page; it is in no URL
    const shown = h("span", { class: "mono" }, "•".repeat(16));
    const show = h("button", { type: "button", class: "chip", "aria-pressed": "false", onclick: () => {
      const on = show.getAttribute("aria-pressed") !== "true";
      show.setAttribute("aria-pressed", String(on));
      show.textContent = on ? t("ai.hide") : t("ai.show");
      shown.textContent = on ? st.password : "•".repeat(16);
    } }, t("ai.show"));
    statusLine.append(h("div", { class: "row" }, h("span", { class: "muted" }, t("editor.password")), shown, show,
      h("button", { type: "button", class: "chip", onclick: () => copy(st.password) }, t("common.copy")),
      h("span", { class: "hint" }, t("editor.password_hint"))));
  }

  let body;
  if (st.running && st.url) {
    body = h("iframe", {
      class: "ide-frame",
      src: st.url,
      title: t("editor.frame_title"),
    });
  } else if (st.guidance) {
    body = h("div", { class: "card ide-guide" },
      h("h2", {}, t("editor.guide_title")),
      h("p", { class: "hint" }, st.guidance.summary),
      h("ul", {}, ...(st.guidance.options || []).map((opt) =>
        h("li", {}, h("strong", {}, opt.name), " (", opt.license, "): ", opt.steps))));
  } else {
    body = h("div", { class: "card" },
      h("p", { class: "hint" }, t("editor.stopped_hint")));
  }

  put(main, head(t("editor.title"), t("editor.lead")), statusLine, body);
}
