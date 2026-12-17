/* The Chat dock: a panel on the right side of every page, opened by the Chat button (Alt+C) and remembered.
 * The conversation itself arrives with the chat package, which fills #chat-body; until then the dock says so
 * and points at the AI clients page. */

import { h, put, store, t } from "./core.js";

export function initChatDock() {
  const btn = document.getElementById("chat-toggle");
  const dock = document.getElementById("chat-dock");
  put(dock, h("div", { class: "dock-head" }, h("h2", { id: "chat-dock-title" }, t("chat.title")),
    h("button", { type: "button", class: "chip", id: "chat-close" }, t("chat.close"))),
    h("div", { id: "chat-body", class: "empty" }, h("p", {}, t("chat.empty")), h("a", { class: "btn", href: "#/settings/ai" }, t("chat.connect"))));
  const show = (on, focus) => {
    dock.hidden = !on;
    btn.setAttribute("aria-expanded", on ? "true" : "false");
    btn.classList.toggle("on", on);
    store("chat", on ? "1" : "0");
    if (focus) (on ? dock.querySelector("#chat-close") : btn).focus();
  };
  btn.addEventListener("click", () => show(dock.hidden, true));
  document.getElementById("chat-close").addEventListener("click", () => show(false, true));
  dock.addEventListener("keydown", (e) => { if (e.key === "Escape") show(false, true); });
  show(store("chat") === "1", false);
  return { toggle: () => btn.click() };
}
