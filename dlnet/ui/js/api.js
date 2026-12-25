/* HTTP layer. Every failure becomes an ApiError whose message is safe to show to a person; the raw
 * status / server text stays in `detail` (shown inside a "Details" disclosure, never as the headline). */

import { TOKEN, h, put, reload, t } from "./core.js";

export class ApiError extends Error {
  constructor(kind, message, detail) {
    super(message);
    this.kind = kind;      // "auth" | "network" | "server" | "request"
    this.detail = detail || "";
  }
}

function banner(kind) {
  const el = document.getElementById("banner");
  if (!el) return;
  if (!kind) { el.hidden = true; el.replaceChildren(); return; }
  el.hidden = false;
  el.className = "banner " + kind;
  put(el, 
    h("span", {}, kind === "auth" ? t("error.expired") : t("error.offline")),
    kind === "auth" ? h("button", { type: "button", onclick: () => location.reload() }, t("error.reload"))
      : h("button", { type: "button", onclick: () => { banner(null); reload(); } }, t("error.retry")));
}

export async function api(method, path, body) {
  const opt = { method, headers: { "X-DLNet-Token": TOKEN } };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  let r;
  try { r = await fetch(path, opt); }
  catch (e) {
    banner("network");
    throw new ApiError("network", t("error.offline"), String(e && e.message || e));
  }
  banner(null);
  let data = {};
  try { data = await r.json(); } catch (e) { data = {}; }
  if (r.ok) return data;
  const raw = data.error || r.status + " " + r.statusText;
  if (r.status === 401) {
    banner("auth");
    throw new ApiError("auth", t("error.expired"), raw);
  }
  if (r.status >= 500) throw new ApiError("server", t("error.server"), r.status + " " + raw);
  throw new ApiError("request", data.next ? raw + " " + data.next + (data.error_id ? " [" + data.error_id + "]" : "") : raw, r.status + " " + raw);
}

export const tool = async (name, args) => (await api("POST", "/api/tool/" + name, args || {})).result;
export const fileUrl = (rel, download) => "/files/" + rel.split("/").map(encodeURIComponent).join("/") +
  "?t=" + encodeURIComponent(TOKEN) + (download ? "&download=1" : "");
