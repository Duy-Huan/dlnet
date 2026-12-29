#!/usr/bin/env node
"use strict";
// dlnet-mcp: start DLNet as a stdio MCP server.
//   1. `dlnet` on PATH            -> dlnet mcp --stdio
//   2. Podman (else Docker)       -> <engine> run -i --rm (your user) -v WS:/workspace:Z ghcr.io/duy-huan/dlnet:<version> mcp --stdio
//   3. otherwise                  -> install instructions on stderr, exit 1
//   --url URL [--token T]         -> bridge stdio to an already running Streamable HTTP server
// stdout carries MCP protocol bytes only; every diagnostic goes to stderr.

const fs = require("node:fs");
const path = require("node:path");
const { spawn, spawnSync } = require("node:child_process");

const VERSION = require("../package.json").version;
const IMAGE_REPO = "ghcr.io/duy-huan/dlnet";

const HELP = `dlnet-mcp ${VERSION}: run DLNet as a stdio MCP server

Usage: dlnet-mcp [options]

  --workspace DIR     workspace directory (default: $DLNET_WORKSPACE or the current directory)
  --image IMAGE       container image (default: ${IMAGE_REPO}:${VERSION})
  --engine ENGINE     podman or docker (default: podman, then docker)
  --url URL           bridge stdio to a running DLNet MCP server (Streamable HTTP)
  --token TOKEN       bearer token for --url (default: $DLNET_TOKEN)
  -h, --help          show this help
  -v, --version       show the version

Order: 'dlnet' on PATH, then Podman/Docker, otherwise an error with install links.
`;

const INSTALL_HELP = `dlnet-mcp: cannot start DLNet. Neither 'dlnet' nor Podman/Docker was found on PATH.
Install one of:
  - DLNet:  https://github.com/Duy-Huan/DLNet/releases   (installer for Windows, macOS, Linux)
  - Podman: https://podman.io/docs/installation
  - Docker: https://docs.docker.com/get-docker/
Or point at a server that is already running: dlnet-mcp --url http://127.0.0.1:8781/mcp --token <token>
`;

class UsageError extends Error {}

function parseArgs(argv, env = process.env) {
  const o = {
    workspace: env.DLNET_WORKSPACE || "",
    image: "",
    engine: "",
    url: "",
    token: env.DLNET_TOKEN || "",
    help: false,
    version: false,
  };
  const names = { "--workspace": "workspace", "--image": "image", "--engine": "engine", "--url": "url", "--token": "token" };
  for (let i = 0; i < argv.length; i++) {
    let a = argv[i];
    if (a === "-h" || a === "--help") o.help = true;
    else if (a === "-v" || a === "--version") o.version = true;
    else {
      let value;
      const eq = a.indexOf("=");
      if (a.startsWith("--") && eq > 0) {
        value = a.slice(eq + 1);
        a = a.slice(0, eq);
      }
      if (!(a in names)) throw new UsageError(`unknown option: ${a}`);
      if (value === undefined) {
        value = argv[++i];
        if (value === undefined) throw new UsageError(`${a} needs a value`);
      }
      o[names[a]] = value;
    }
  }
  if (o.engine && !["podman", "docker"].includes(o.engine)) {
    throw new UsageError("--engine must be podman or docker");
  }
  return o;
}

function which(cmd, env = process.env) {
  const exts = process.platform === "win32" ? (env.PATHEXT || ".EXE;.CMD;.BAT").split(";") : [""];
  for (const dir of (env.PATH || "").split(path.delimiter)) {
    if (!dir) continue;
    for (const ext of exts) {
      const p = path.join(dir, cmd + ext);
      try {
        if (fs.statSync(p).isFile()) {
          if (process.platform !== "win32") fs.accessSync(p, fs.constants.X_OK);
          return p;
        }
      } catch (_) {
        /* not here */
      }
    }
  }
  return null;
}

// Which user the container runs as, so that it can write the mounted workspace and the files stay yours. The
// image's own user is uid 1000. On macOS and Windows the engine's virtual machine maps the owner by itself.
function userArgs(engine, { platform, uid, gid, rootlessDocker }) {
  if (platform !== "linux") return [];
  // rootless Podman: you become uid 1000 inside. Without this, uid 1000 is a foreign user id on the host.
  if (engine === "podman" && uid !== 0) return ["--userns=keep-id:uid=1000,gid=1000"];
  // rootless Docker has no keep-id: there root inside the container is you, with your rights
  if (engine === "docker" && rootlessDocker) return ["--user", "0:0"];
  return ["--user", `${uid}:${gid}`];
}

function dockerIsRootless(bin) {
  const r = spawnSync(bin, ["info", "--format", "{{.SecurityOptions}}"], { encoding: "utf8", timeout: 10000 });
  return r.status === 0 && /name=rootless/.test(r.stdout);
}

// Podman's own id map ("inside outside count" lines): the subordinate user ids of this user.
function podmanIdMap(bin) {
  const r = spawnSync(bin, ["unshare", "cat", "/proc/self/uid_map"], { encoding: "utf8", timeout: 10000 });
  return r.status === 0 ? r.stdout : "";
}

// Files of a container that ran without keep-id belong to a subordinate user id: say how to get them back.
function foreignFiles(ws, uid, idMap) {
  let names;
  try {
    names = fs.readdirSync(ws).filter((n) => fs.lstatSync(path.join(ws, n)).uid !== uid);
  } catch (_) {
    return ""; // no such folder or not readable: the engine says it
  }
  if (!names.length) return "";
  const ranges = idMap().trim().split("\n").map((l) => l.trim().split(/\s+/).map(Number)).filter((r) => r[0] > 0);
  const found = names.find((n) => {
    const owner = fs.lstatSync(path.join(ws, n)).uid;
    return ranges.some(([, first, count]) => owner >= first && owner < first + count);
  });
  if (!found) return ""; // a colleague's file in a shared folder: not ours to change
  const quoted = `'${ws.replace(/'/g, "'\\''")}'`;
  return `dlnet-mcp: ${path.join(ws, found)} belongs to the user of an older DLNet container, so DLNet cannot change it. ` +
    `Make the files yours again: podman unshare chown -R 0:0 ${quoted}\n`;
}

// Decide what to run. Returns {cmd, args} or null when nothing is installed.
function plan(opts, env = process.env) {
  const ws = path.resolve(opts.workspace || process.cwd());
  if (!opts.engine) {
    const dlnet = which("dlnet", env);
    if (dlnet) {
      const args = ["mcp", "--stdio"];
      if (opts.workspace) args.push("--workspace", ws);
      return { cmd: dlnet, args, mode: "native" };
    }
  }
  const engines = opts.engine ? [opts.engine] : ["podman", "docker"];
  for (const e of engines) {
    const bin = which(e, env);
    if (!bin) continue;
    const image = opts.image || `${IMAGE_REPO}:${VERSION}`;
    const linux = process.platform === "linux";
    const user = userArgs(e, {
      platform: process.platform,
      uid: linux ? process.getuid() : 0,
      gid: linux ? process.getgid() : 0,
      rootlessDocker: linux && e === "docker" && dockerIsRootless(bin),
    });
    if (linux && e === "podman" && process.getuid() !== 0) process.stderr.write(foreignFiles(ws, process.getuid(), () => podmanIdMap(bin)));
    const args = ["run", "-i", "--rm", ...user, "-v", `${ws}:/workspace:Z`, "-e", "DLNET_WORKSPACE=/workspace", image, "mcp", "--stdio"];
    return { cmd: bin, args, mode: e };
  }
  return null;
}

function runChild({ cmd, args }) {
  // tell `dlnet update` / `dlnet uninstall` (when dlnet runs from here) that the npm package launched it
  const env = { ...process.env, DLNET_INSTALLED_VIA: "npm", DLNET_NPM_VERSION: VERSION };
  const child = spawn(cmd, args, { stdio: "inherit", env });
  const forwarded = ["SIGINT", "SIGTERM", "SIGHUP"];
  const handlers = forwarded.map((sig) => {
    const h = () => child.kill(sig);
    process.on(sig, h);
    return [sig, h];
  });
  child.on("error", (err) => {
    process.stderr.write(`dlnet-mcp: cannot run ${cmd}: ${err.message}\n`);
    process.exit(1);
  });
  child.on("exit", (code, signal) => {
    for (const [sig, h] of handlers) process.removeListener(sig, h);
    if (signal) process.exit(128 + (require("node:os").constants.signals[signal] || 0));
    process.exit(code === null ? 1 : code);
  });
}

// ---- HTTP bridge --------------------------------------------------------------------------

// Split an SSE body incrementally into complete events; returns the data payload of each.
function sseDataEvents(buffer) {
  const events = [];
  let rest = buffer.replace(/\r\n?/g, "\n");
  let idx;
  while ((idx = rest.indexOf("\n\n")) >= 0) {
    const block = rest.slice(0, idx);
    rest = rest.slice(idx + 2);
    const data = block
      .split("\n")
      .filter((l) => l.startsWith("data:"))
      .map((l) => l.slice(5).replace(/^ /, ""))
      .join("\n");
    if (data) events.push(data);
  }
  return { events, rest };
}

function createBridge({ url, token, write, fetchImpl = fetch, log = (m) => process.stderr.write(m + "\n") }) {
  let sessionId = "";
  let initializing = Promise.resolve(); // later messages wait for initialize so they carry its session id
  const emit = (text) => {
    // Re-serialize so a message is always exactly one line, whatever the server sent.
    try {
      write(JSON.stringify(JSON.parse(text)) + "\n");
    } catch (_) {
      log(`dlnet-mcp: dropped a non-JSON message from the server: ${text.slice(0, 200)}`);
    }
  };
  const errorReply = (msg, message) => {
    if (msg && msg.id !== undefined && msg.method !== undefined) {
      emit(JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32603, message } }));
    } else {
      log(`dlnet-mcp: ${message}`);
    }
  };
  const headers = () => {
    const h = { "Content-Type": "application/json", Accept: "application/json, text/event-stream" };
    if (token) h.Authorization = `Bearer ${token}`;
    if (sessionId) h["Mcp-Session-Id"] = sessionId;
    return h;
  };

  function post(line) {
    const isInit = /"method"\s*:\s*"initialize"/.test(line);
    const run = initializing.then(() => send(line));
    if (isInit) initializing = run.catch(() => {});
    return run;
  }

  async function send(line) {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch (_) {
      log(`dlnet-mcp: ignoring a stdin line that is not JSON: ${line.slice(0, 200)}`);
      return;
    }
    const first = Array.isArray(msg) ? msg.find((m) => m && m.id !== undefined) : msg;
    let res;
    try {
      res = await fetchImpl(url, { method: "POST", headers: headers(), body: line });
    } catch (err) {
      errorReply(first, `cannot reach ${url}: ${err.message}`);
      return;
    }
    const sid = res.headers.get("mcp-session-id");
    if (sid) sessionId = sid;
    if (!res.ok) {
      let detail = "";
      try {
        detail = (await res.text()).slice(0, 200);
      } catch (_) {
        /* ignore */
      }
      errorReply(first, `HTTP ${res.status} from ${url}${detail ? `: ${detail}` : ""}`);
      return;
    }
    if (res.status === 202 || !res.body) return;
    const type = (res.headers.get("content-type") || "").toLowerCase();
    if (type.includes("text/event-stream")) {
      const decoder = new TextDecoder();
      let buf = "";
      for await (const chunk of res.body) {
        buf += decoder.decode(chunk, { stream: true });
        const { events, rest } = sseDataEvents(buf);
        buf = rest;
        events.forEach(emit);
      }
      buf += decoder.decode();
      sseDataEvents(buf + "\n\n").events.forEach(emit);
    } else {
      const text = (await res.text()).trim();
      if (text) emit(text);
    }
  }

  async function close() {
    if (!sessionId) return;
    try {
      await fetchImpl(url, { method: "DELETE", headers: headers() });
    } catch (_) {
      /* best effort */
    }
  }

  return { post, close };
}

function runBridge(opts) {
  const bridge = createBridge({ url: opts.url, token: opts.token, write: (s) => process.stdout.write(s) });
  const pending = new Set();
  let buf = "";
  const take = (line) => {
    if (!line.trim()) return;
    const p = bridge.post(line).catch((e) => process.stderr.write(`dlnet-mcp: ${e.message}\n`));
    pending.add(p);
    p.finally(() => pending.delete(p));
  };
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (d) => {
    buf += d;
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      take(buf.slice(0, i));
      buf = buf.slice(i + 1);
    }
  });
  process.stdin.on("end", async () => {
    take(buf);
    while (pending.size) await Promise.allSettled([...pending]);
    await bridge.close();
    process.exit(0);
  });
  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sig, () => process.exit(0));
}

function main(argv = process.argv.slice(2)) {
  let opts;
  try {
    opts = parseArgs(argv);
  } catch (err) {
    if (!(err instanceof UsageError)) throw err;
    process.stderr.write(`dlnet-mcp: ${err.message}\n\n${HELP}`);
    process.exit(2);
  }
  if (opts.help) return void process.stdout.write(HELP);
  if (opts.version) return void process.stdout.write(`${VERSION}\n`);
  if (opts.url) {
    if (typeof fetch !== "function") {
      process.stderr.write("dlnet-mcp: --url needs Node 18 or newer\n");
      process.exit(1);
    }
    return runBridge(opts);
  }
  const p = plan(opts);
  if (!p) {
    process.stderr.write(INSTALL_HELP);
    process.exit(1);
  }
  runChild(p);
}

module.exports = { parseArgs, plan, userArgs, foreignFiles, which, sseDataEvents, createBridge, UsageError, VERSION };

if (require.main === module) main();
