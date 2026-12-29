"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");
const { spawn, spawnSync } = require("node:child_process");

const BIN = path.join(__dirname, "..", "bin", "dlnet-mcp.js");
const { parseArgs, sseDataEvents, userArgs, foreignFiles, VERSION } = require(BIN);

function tmp() {
  return fs.mkdtempSync(path.join(os.tmpdir(), "dlnet-npm-"));
}

// A fake executable that records its argv and env, then behaves per FAKE_MODE.
function fakeBin(dir, name) {
  const p = path.join(dir, name);
  const sleep = spawnSync("sh", ["-c", "command -v sleep"], { encoding: "utf8" }).stdout.trim();
  if (!fs.existsSync(path.join(dir, "sleep"))) fs.symlinkSync(sleep, path.join(dir, "sleep"));
  fs.writeFileSync(
    p,
    `#!/bin/sh
printf '%s\\n' "$@" > "$FAKE_OUT/${name}.args"
echo "$DLNET_WORKSPACE" > "$FAKE_OUT/${name}.ws"
echo "$DLNET_INSTALLED_VIA $DLNET_NPM_VERSION" > "$FAKE_OUT/${name}.via"
case "$FAKE_MODE" in
  echo) read -r line; echo "$line" ;;
  exit7) exit 7 ;;
  wait) trap 'echo got-term > "$FAKE_OUT/${name}.sig"; exit 0' TERM; echo ready; while true; do sleep 0.1; done ;;
esac
`,
    { mode: 0o755 },
  );
}

// PATH holding only the fakes (plus the node binary's dir so `#!/usr/bin/env node` is not needed).
function env(bin, out, extra = {}) {
  const e = { PATH: bin, FAKE_OUT: out, ...extra };
  delete e.DLNET_WORKSPACE;
  return { ...e, ...extra };
}

function run(args, e, input) {
  return spawnSync(process.execPath, [BIN, ...args], { env: e, input, encoding: "utf8" });
}
const lines = (f) => fs.readFileSync(f, "utf8").trim().split("\n");

test("parseArgs: options, = form, env defaults, errors", () => {
  const o = parseArgs(["--workspace", "/w", "--engine=docker", "--url", "http://x/mcp"], { DLNET_TOKEN: "t" });
  assert.equal(o.workspace, "/w");
  assert.equal(o.engine, "docker");
  assert.equal(o.url, "http://x/mcp");
  assert.equal(o.token, "t");
  assert.equal(parseArgs([], { DLNET_WORKSPACE: "/e" }).workspace, "/e");
  assert.throws(() => parseArgs(["--nope"]), /unknown option/);
  assert.throws(() => parseArgs(["--image"]), /needs a value/);
  assert.throws(() => parseArgs(["--engine", "lxc"]), /podman or docker/);
});

test("sseDataEvents: joins data lines, ignores comments, keeps the partial tail", () => {
  const r = sseDataEvents(": ping\n\nevent: message\ndata: {\"a\":1}\n\ndata: {\"b\"\ndata: :2}\n\ndata: part");
  assert.deepEqual(r.events, ['{"a":1}', '{"b"\n:2}']);
  assert.equal(r.rest, "data: part");
});

test("--version and --help print to stdout and exit 0", () => {
  const v = run(["--version"], env("", tmp()));
  assert.equal(v.stdout.trim(), VERSION);
  assert.match(run(["--help"], env("", tmp())).stdout, /Usage: dlnet-mcp/);
  const bad = run(["--bogus"], env("", tmp()));
  assert.equal(bad.status, 2);
  assert.equal(bad.stdout, "");
});

test("1. dlnet on PATH: spawns `dlnet mcp --stdio`, stdio inherited, workspace forwarded", () => {
  const bin = tmp(), out = tmp();
  fakeBin(bin, "dlnet");
  fakeBin(bin, "podman"); // must not be used while dlnet exists
  const r = run(["--workspace", "/tmp/ws"], env(bin, out, { FAKE_MODE: "echo" }), '{"jsonrpc":"2.0"}\n');
  assert.equal(r.status, 0, r.stderr);
  assert.equal(r.stdout, '{"jsonrpc":"2.0"}\n');
  assert.deepEqual(lines(path.join(out, "dlnet.args")), ["mcp", "--stdio", "--workspace", "/tmp/ws"]);
  assert.equal(fs.existsSync(path.join(out, "podman.args")), false);
});

test("1. dlnet: exit code is propagated", () => {
  const bin = tmp(), out = tmp();
  fakeBin(bin, "dlnet");
  assert.equal(run([], env(bin, out, { FAKE_MODE: "exit7" })).status, 7);
});

const USER = userArgs("podman", { platform: process.platform, uid: process.getuid(), gid: process.getgid() });

test("2. the user of the container: rootless Podman keeps your id, each other engine gets what works there", () => {
  const me = { platform: "linux", uid: 1001, gid: 1002 };
  assert.deepEqual(userArgs("podman", me), ["--userns=keep-id:uid=1000,gid=1000"]);
  assert.deepEqual(userArgs("podman", { ...me, uid: 0, gid: 0 }), ["--user", "0:0"]); // rootful
  assert.deepEqual(userArgs("docker", me), ["--user", "1001:1002"]);
  assert.deepEqual(userArgs("docker", { ...me, rootlessDocker: true }), ["--user", "0:0"]);
  for (const platform of ["darwin", "win32"]) {
    assert.deepEqual(userArgs("podman", { ...me, platform }), []);
    assert.deepEqual(userArgs("docker", { ...me, platform }), []);
  }
});

test("2. files of an older container: the command that gives them back is on stderr", () => {
  const ws = tmp();
  const map = () => "         0       1000          1\n         1     100000      65536\n";
  assert.equal(foreignFiles(path.join(ws, "missing"), 1000, map), "");
  fs.mkdirSync(path.join(ws, "runs"));
  const owner = fs.statSync(path.join(ws, "runs")).uid;
  assert.equal(foreignFiles(ws, owner, map), "");
  const lstat = fs.lstatSync;
  fs.lstatSync = () => ({ uid: 100999 });
  try {
    const msg = foreignFiles(ws, 1000, map);
    assert.match(msg, /runs belongs to/);
    assert.ok(msg.includes(`podman unshare chown -R 0:0 '${ws}'`));
    assert.equal(foreignFiles(ws, 1000, () => ""), ""); // podman did not say
    fs.lstatSync = () => ({ uid: 1001 }); // a colleague's
    assert.equal(foreignFiles(ws, 1000, map), "");
  } finally {
    fs.lstatSync = lstat;
  }
});

test("2. rootless Docker is asked for", { skip: process.platform !== "linux" }, () => {
  const bin = tmp(), out = tmp();
  fs.writeFileSync(path.join(bin, "docker"),
    `#!/bin/sh\nif [ "$1" = info ]; then echo "[name=seccomp name=rootless]"; else printf '%s\\n' "$@" > "$FAKE_OUT/docker.args"; fi\n`,
    { mode: 0o755 });
  run([], env(bin, out));
  assert.deepEqual(lines(path.join(out, "docker.args")).slice(0, 5), ["run", "-i", "--rm", "--user", "0:0"]);
});

test("2. no dlnet: Podman with the pinned image, mount and :Z", () => {
  const bin = tmp(), out = tmp(), ws = tmp();
  fakeBin(bin, "podman");
  fakeBin(bin, "docker");
  const r = run(["--workspace", ws], env(bin, out, { FAKE_MODE: "exit7" }));
  assert.equal(r.status, 7);
  assert.deepEqual(lines(path.join(out, "podman.args")), [
    "run", "-i", "--rm", ...USER, "-v", `${ws}:/workspace:Z`, "-e", "DLNET_WORKSPACE=/workspace",
    `ghcr.io/duy-huan/dlnet:${VERSION}`, "mcp", "--stdio",
  ]);
  assert.equal(fs.existsSync(path.join(out, "docker.args")), false);
});

test("2. Docker when Podman is absent; --image and --engine are honoured", () => {
  const bin = tmp(), out = tmp();
  fakeBin(bin, "docker");
  run([], env(bin, out, { FAKE_MODE: "exit7" }));
  assert.equal(lines(path.join(out, "docker.args"))[0], "run");
  const bin2 = tmp(), out2 = tmp();
  fakeBin(bin2, "dlnet");
  fakeBin(bin2, "docker");
  run(["--engine", "docker", "--image", "my/img:1"], env(bin2, out2, { FAKE_MODE: "exit7" }));
  assert.ok(lines(path.join(out2, "docker.args")).includes("my/img:1"));
  assert.equal(fs.existsSync(path.join(out2, "dlnet.args")), false);
});

test("2. DLNET_WORKSPACE from the environment is the mount", () => {
  const bin = tmp(), out = tmp(), ws = tmp();
  fakeBin(bin, "podman");
  run([], env(bin, out, { FAKE_MODE: "exit7", DLNET_WORKSPACE: ws }));
  assert.ok(lines(path.join(out, "podman.args")).includes(`${ws}:/workspace:Z`));
});

test("3. nothing installed: install links on stderr, nothing on stdout, exit 1", () => {
  const r = run([], env(tmp(), tmp()));
  assert.equal(r.status, 1);
  assert.equal(r.stdout, "");
  assert.match(r.stderr, /podman\.io/);
  assert.match(r.stderr, /releases/);
  const e = run(["--engine", "docker"], env(tmp(), tmp()));
  assert.equal(e.status, 1);
});

test("signals are forwarded to the child", async () => {
  const bin = tmp(), out = tmp();
  fakeBin(bin, "dlnet");
  const child = spawn(process.execPath, [BIN], { env: env(bin, out, { FAKE_MODE: "wait" }), stdio: ["ignore", "pipe", "pipe"] });
  await new Promise((res) => child.stdout.once("data", res)); // child printed "ready"
  child.kill("SIGTERM");
  const code = await new Promise((res) => child.on("exit", res));
  assert.equal(code, 0);
  assert.equal(fs.readFileSync(path.join(out, "dlnet.sig"), "utf8").trim(), "got-term");
});

// ---- bridge mode -----------------------------------------------------------------------

function fakeServer(handler) {
  const seen = [];
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (d) => (body += d));
    req.on("end", () => {
      seen.push({ method: req.method, headers: req.headers, body });
      handler(req, res, body);
    });
  });
  return new Promise((res) => server.listen(0, "127.0.0.1", () => res({ server, seen, url: `http://127.0.0.1:${server.address().port}/mcp` })));
}

function bridge(url, args, input) {
  return new Promise((resolve) => {
    const c = spawn(process.execPath, [BIN, "--url", url, ...args], { env: { PATH: "" }, stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "", stderr = "";
    c.stdout.on("data", (d) => (stdout += d));
    c.stderr.on("data", (d) => (stderr += d));
    c.on("exit", (status) => resolve({ status, stdout, stderr }));
    c.stdin.end(input);
  });
}

test("bridge: JSON replies, SSE replies, 202, session id, bearer token, DELETE on close", async () => {
  const { server, seen, url } = await fakeServer((req, res, body) => {
    if (req.method === "DELETE") return res.writeHead(204).end();
    const m = JSON.parse(body);
    if (m.method === "initialize") {
      res.writeHead(200, { "Content-Type": "application/json", "Mcp-Session-Id": "S1" });
      return res.end(JSON.stringify({ jsonrpc: "2.0", id: m.id, result: { ok: 1 } }));
    }
    if (m.method === "notifications/initialized") return res.writeHead(202).end();
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.write(`: keep-alive\n\nevent: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", method: "notifications/progress", params: {} })}\n\n`);
    res.end(`data: ${JSON.stringify({ jsonrpc: "2.0", id: m.id, result: { tools: [] } })}\r\n\r\n`);
  });
  try {
    const input = [
      '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}',
      "",
      '{"jsonrpc":"2.0","method":"notifications/initialized"}',
      '{"jsonrpc":"2.0","id":2,"method":"tools/list"}',
    ].join("\n") + "\n";
    const r = await bridge(url, ["--token", "sekret"], input);
    assert.equal(r.status, 0, r.stderr);
    const out = r.stdout.trim().split("\n").map((l) => JSON.parse(l)); // every stdout line is JSON
    assert.ok(out.some((m) => m.id === 1 && m.result.ok === 1));
    assert.ok(out.some((m) => m.method === "notifications/progress"));
    assert.ok(out.some((m) => m.id === 2 && Array.isArray(m.result.tools)));
    assert.equal(out.length, 3);
    for (const s of seen) assert.equal(s.headers.authorization, "Bearer sekret");
    const posts = seen.filter((s) => s.method === "POST");
    assert.match(posts[0].headers.accept, /text\/event-stream/);
    assert.equal(posts[0].headers["mcp-session-id"], undefined);
    assert.equal(posts.at(-1).headers["mcp-session-id"], "S1");
    assert.equal(seen.at(-1).method, "DELETE");
  } finally {
    server.close();
  }
});

test("bridge: HTTP error becomes a JSON-RPC error for requests; garbage stdin goes to stderr only", async () => {
  const { server, url } = await fakeServer((req, res) => res.writeHead(401).end("nope"));
  try {
    const r = await bridge(url, [], 'not json\n{"jsonrpc":"2.0","id":5,"method":"tools/list"}\n{"jsonrpc":"2.0","method":"notifications/x"}\n');
    const out = r.stdout.trim().split("\n").map((l) => JSON.parse(l));
    assert.equal(out.length, 1);
    assert.equal(out[0].id, 5);
    assert.match(out[0].error.message, /HTTP 401/);
    assert.match(r.stderr, /not JSON/);
  } finally {
    server.close();
  }
});

test("bridge: unreachable server yields a JSON-RPC error, not a crash", async () => {
  const { server, url } = await fakeServer(() => {});
  server.close();
  await new Promise((r) => setTimeout(r, 50));
  const r = await bridge(url, [], '{"jsonrpc":"2.0","id":9,"method":"ping"}\n');
  assert.equal(r.status, 0);
  assert.match(JSON.parse(r.stdout).error.message, /cannot reach/);
});

test("the child learns it was started by the npm package (dlnet update reads this)", () => {
  const bin = tmp();
  const out = tmp();
  fakeBin(bin, "dlnet");
  const r = run([], env(bin, out));
  assert.equal(r.status, 0);
  assert.equal(lines(path.join(out, "dlnet.via"))[0], `npm ${VERSION}`);
});
