"""What every scenario of the matrix is: id, axes, what it covers, exact steps, machine-checkable
expectations, tier. `all_scenarios()` is deterministic; `generate.py` writes it to matrix.json.

A scenario `covers` inventory ids (qa/matrix/inventory.py). A scenario is `automated` only when
`run_matrix.py` really runs it on an installed product; anything else is `human` with the reason
and the steps to follow by hand, and is listed as not automated in matrix.md and in every report.

Steps run in one bash script inside the target. `$SUPPORT` holds qa/matrix/support/ and
`dlnet run-script` runs a support script on the bundled Python of the installed product.
"""

from __future__ import annotations

import inventory

DEFAULTS = {
    "axes": {}, "covers": [], "needs": [], "timeout": 300, "steps": "", "expect": [], "cleanup": "",
    "support": [], "reason": "", "human_steps": "", "isolated": False, "image": "", "tier": "automated", "pending": "",
    "serial": False,
}  # fmt: skip

# what an operation touches, per entry point (inventory ids)
OP_CLI = {
    "design": ["cli:design"], "plan": ["cli:plan"], "trial": ["cli:trials"], "sweep": ["cli:sweep"],
    "report": ["cli:trials"], "paper-check": ["cli:paper"], "notebook": ["cli:notebook"],
    "standalone": ["cli:standalone"],
    "example-open": ["cli:example"], "example-check": ["cli:example"], "example-run": ["cli:example"],
    "toolbox-doc": ["cli:toolbox"], "plot": ["cli:plot"], "vendor-add": ["cli:vendor"],
    "vendor-check": ["cli:vendor"], "project-new": ["cli:project"], "project-check": ["cli:project"],
    "git-commit": ["cli:git"], "worktree-add": ["cli:worktree"], "ide-start": ["cli:ide"],
    "mlflow-set": ["cli:mlflow"], "mlflow-status": ["cli:mlflow"],
}  # fmt: skip
OP_TOOL = {
    "design": "dlnet_design", "plan": "dlnet_plan", "check-spec": "dlnet_check_spec",
    "explain": "dlnet_explain", "trial": "dlnet_train", "sweep": "dlnet_sweep",
    "report": "dlnet_trial_report", "paper-check": "dlnet_paper", "export": "dlnet_export",
    "example-open": "dlnet_example", "example-check": "dlnet_example", "example-run": "dlnet_example",
    "toolbox-doc": "dlnet_toolbox", "mlflow-status": "dlnet_mlflow",
}  # fmt: skip
GROUPED = {
    "image_restoration": ["plugin:image_restoration", "plugin:grouped"],
    "audio": ["plugin:audio", "plugin:grouped"],
    "volume": ["plugin:volume", "plugin:grouped"],
    "forecasting": ["plugin:forecasting"],
    "anomaly": ["plugin:anomaly"],
    "text": ["plugin:text", "plugin:grouped"],
    "pointset": ["plugin:pointset", "plugin:grouped"],
    "video": ["plugin:video", "plugin:grouped"],
}
PLUGIN_EXTRA = {"hsi-block-split": ["plugin:arrays"], "image": ["plugin:arrays"], "timeseries": ["plugin:arrays"], "segmentation": ["plugin:arrays"],
                "graph": ["plugin:arrays"], "recsys": ["plugin:arrays"], "reconstruction": ["plugin:arrays"]}  # fmt: skip
HUMAN_CHANNEL = {
    "npm": ("Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); "
            "without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it"),
    "container": ("podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, "
                  "`podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart`"),
    "wheel": "python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version",
    "pipx": "pipx install dlnet-X-py3-none-any.whl && dlnet --version",
    "uv": "uv tool install dlnet-X-py3-none-any.whl && dlnet --version",
    "source": "git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version",
    "windows-setup": "",
}  # fmt: skip
LIFE_HUMAN = {
    "install": "install the package the way the channel documents it, then `dlnet --version` prints X",
    "first-run": "`dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green",
    "update": "`dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it",
    "uninstall": "`dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone",
    "reinstall": "install again after the uninstall; `dlnet --version` runs and the workspace is still there",
    "upgrade-workspace": "a workspace written by the previous release (runs, trials, sweeps) opens in this release",
}  # fmt: skip


def sc(sid: str, title: str, group: str, **kw) -> dict:
    out = {**DEFAULTS, "id": sid, "title": title, "group": group}
    out.update({k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in kw.items()})
    out["covers"] = sorted(set(out["covers"]))
    out["support"] = sorted(set(out["support"]))
    return out


def _items(inv: dict, prefix: str) -> list[str]:
    return sorted(k for k in inv if k == prefix or k.startswith((prefix + ":", prefix + "/")))


# ------------------------------------------------------------------ families


def cli_probes(inv: dict) -> list[dict]:
    """One scenario per top-level command: --help works and every option is accepted by the parser."""
    out = []
    tops = sorted({k.split(":")[1].split("/")[0] for k in inv if k.startswith("cli:")})
    for top in tops:
        ids = _items(inv, f"cli:{top}")
        out.append(sc(
            f"CLI-{top}", f"`dlnet {top}`: help, every subcommand and option is accepted", "CLI",
            covers=ids, support=["lib.py", "cli_probe.py", "inventory.json"], timeout=max(240, 3 * len(ids) + 120),
            steps=f'dlnet run-script "$SUPPORT/cli_probe.py" {top}',
            expect=["exit 0", f"stdout contains: CLI_{top} DONE ok={len(ids)} bad=0"],
        ))  # fmt: skip
    return out


def mcp_scenarios(inv: dict) -> list[dict]:
    tools = [k for k in inv if k.startswith("mcp:")]
    return [
        sc(
            "MCP-stdio",
            "dlnet mcp --stdio: every method, tool, prompt and resource answers well-formed",
            "MCP",
            covers=[t for t in tools if not t.endswith(("http-token", "http-no-token"))],
            support=["lib.py", "mcp_probe.py", "inventory.json"],
            timeout=900,
            steps='dlnet run-script "$SUPPORT/mcp_probe.py" stdio',
            expect=["exit 0", "stdout matches: MCP_STDIO DONE ok=\\d+ bad=0"],
        ),
        sc(
            "MCP-http-token",
            "dlnet serve with a token: 401 without or with a wrong token, same tools as stdio",
            "MCP",
            covers=["mcp:transport:http-token", "cli:serve"],
            support=["lib.py", "mcp_probe.py", "inventory.json"],
            timeout=600,
            steps='dlnet run-script "$SUPPORT/mcp_probe.py" http',
            expect=["exit 0", "stdout matches: MCP_HTTP DONE ok=\\d+ bad=0"],
        ),
        sc(
            "MCP-http-open",
            "dlnet serve without a token never answers anonymous tool calls",
            "MCP",
            covers=["mcp:transport:http-no-token"],
            support=["lib.py", "mcp_probe.py", "inventory.json"],
            timeout=300,
            steps='dlnet run-script "$SUPPORT/mcp_probe.py" http-open',
            expect=["exit 0", "stdout matches: MCP_HTTP_OPEN DONE ok=\\d+ bad=0"],
        ),
    ]


def ui_scenarios(inv: dict) -> list[dict]:
    ui = [k for k in inv if k.startswith("ui:")]
    pages = [k for k in ui if k.startswith("ui:page:")]
    states = [k for k in ui if k.startswith("ui:state:")]
    return [
        sc(
            "UI-http",
            "dashboard over HTTP: pages, assets, every endpoint, every form, tokens and Host checks",
            "UI",
            covers=[k for k in ui if not k.startswith("ui:state:")] + states,
            support=["lib.py", "ui_probe.py", "inventory.json"],
            timeout=600,
            steps='dlnet run-script "$SUPPORT/ui_probe.py"',
            expect=["exit 0", "stdout matches: UI_HTTP DONE ok=\\d+ bad=0"],
        ),
        sc(
            "UI-browser",
            "dashboard in headless Chromium: every page at 360, 768 and 1280 px, no console errors, screenshots",
            "UI",
            covers=pages + states,
            needs=["browser"],
            support=["lib.py", "ui_browser.py"],
            timeout=1500,
            steps='dlnet run-script "$SUPPORT/ui_browser.py"',
            expect=["exit 0", "stdout matches: UI_BROWSER DONE ok=\\d+ bad=0"],
        ),
        sc(
            "UI-drive-mouse",
            "dashboard driven by mouse in a real browser: the six sections, Settings, the Chat toggle and the Jobs popover, every page, New design to a finished run, Results, Trials, Settings, theme, offline banner and Retry; screenshots",
            "UI",
            covers=pages + states,
            needs=["browser-drive"],
            support=["lib.py", "ui_drive.py"],
            timeout=1800,
            steps='/opt/qa-pw/bin/python "$SUPPORT/ui_drive.py" mouse',
            expect=["exit 0", "stdout matches: UI_DRIVE_MOUSE DONE ok=\\d+ bad=0"],
        ),
        sc(
            "UI-drive-keyboard",
            "dashboard by keyboard only: skip link, focus ring and name on every Tab stop, no trap, sections by Enter, dialog Esc and focus return, a design started and read with the keyboard",
            "UI",
            covers=pages[:2] + [k for k in states if "error." in k],
            needs=["browser-drive"],
            support=["lib.py", "ui_drive.py"],
            timeout=1800,
            steps='/opt/qa-pw/bin/python "$SUPPORT/ui_drive.py" keyboard',
            expect=["exit 0", "stdout matches: UI_DRIVE_KEYBOARD DONE ok=\\d+ bad=0"],
        ),
        sc(
            "UI-expiry",
            "the page token expires while the page is open",
            "UI",
            tier="human",
            covers=[k for k in states if "expired" in k],
            reason="needs the page token to age out (hours) or a hand-edited server",
            human_steps="`dlnet ui`; leave the page open until the token expires (or restart the server with a new token) and check the 'expired' message offers a reload that works.",
        ),
    ]


def client_scenarios(inv: dict) -> list[dict]:
    return [*client_rows(inv), *client_extra()]


def client_extra() -> list[dict]:
    return [
        sc("CLIENT-claude-config-dir", "BUG-056: register claude with CLAUDE_CONFIG_DIR set writes the file the client reads",
           "CLIENT", covers=["client:claude", "cli:mcp:action"], support=["lib.py", "client_probe.py"], timeout=300,
           steps='dlnet run-script "$SUPPORT/client_probe.py" claude-config-dir',
           expect=["exit 0", "stdout matches: CLIENT_CLAUDE_CONFIG_DIR DONE ok=\\d+ bad=0"])
    ]  # fmt: skip


def client_rows(inv: dict) -> list[dict]:
    return [
        sc(f"CLIENT-{c.split(':')[1]}", f"register / list / unregister the {c.split(':')[1]} client in a throwaway HOME",
           "CLIENT", covers=[c, "cli:mcp:action", "cli:mcp:client"], support=["lib.py", "client_probe.py"], timeout=180,
           steps=f'dlnet run-script "$SUPPORT/client_probe.py" {c.split(":")[1]}',
           expect=["exit 0", f"stdout matches: CLIENT_{c.split(':')[1].upper().replace('-', '_')} DONE ok=\\d+ bad=0"])
        for c in sorted(k for k in inv if k.startswith("client:"))
    ]  # fmt: skip


def net_scenarios() -> list[dict]:
    covers = {
        "update": ["cli:update:--check", "lifecycle:update"], "fetch": ["mcp:tool:dlnet_fetch"],
        "paper-import": ["cli:paper:--repo"], "advisor": ["cli:design:--advisor-cmd"],
        "env-plan": ["cli:env:--index-url"],
    }  # fmt: skip
    titles = {
        "update": "`dlnet update --check` reaches GitHub over HTTPS (frozen bundle has a CA store)",
        "fetch": "MCP dlnet_fetch downloads an https URL (needs --allow-fetch)",
        "paper-import": "`dlnet paper import --repo https://...` clones over HTTPS",
        "advisor": "a design with an advisor command still finishes; the advisor's HTTPS is its own",
        "env-plan": "`dlnet env plan` asks the torch wheel index over HTTPS",
    }
    return [
        sc(f"NET-{k}", titles[k], "NET", covers=v, needs=["network"], support=["lib.py", "net_probe.py"], timeout=300,
           steps=f'dlnet run-script "$SUPPORT/net_probe.py" {k}',
           expect=["exit 0", f"stdout matches: NET_{k.upper().replace('-', '_')} DONE ok=\\d+ bad=0"])
        for k, v in covers.items()
    ]  # fmt: skip


def research_scenarios() -> list[dict]:
    props = {
        "seed": ("same seed gives the same ranking and metrics (two designs, compared)", ["cli:design:--seed"]),
        "leakage": ("leakage canary: labels independent of X must score at chance on test and never beat the reference", ["cli:design:--cv-splits"]),
        "package": ("the exported package trains and predicts standalone with only PyTorch", ["cli:standalone"]),
        "consistency": ("leaderboard numbers equal the exported package's own metrics; reference/ baseline present", ["cli:design:--topk"]),
        "verdict": ("verdict wording is honest: noise thresholds named, no win claimed inside the noise", ["cli:design:--json"]),
        "reproducible": ("report, notebook and LaTeX outputs are reproducible for the same seed", ["cli:latex", "cli:notebook"]),
    }  # fmt: skip
    return [
        sc(f"RES-{k}", t, "RES", covers=c + ["plugin:tabular"], support=["lib.py", "research.py"], timeout=900,
           steps=f'dlnet run-script "$SUPPORT/research.py" {k}',
           expect=["exit 0", f"stdout matches: RES_{k.upper()} DONE ok=\\d+ bad=0"])
        for k, (t, c) in props.items()
    ]  # fmt: skip


def ops_scenarios() -> list[dict]:
    ops = {
        "basics": ("doctor, info, selfcheck, completion (bash, zsh, fish), zoo, quickstart", ["cli:doctor", "cli:info", "cli:selfcheck", "cli:completion", "cli:zoo", "cli:quickstart"], 900),
        "trials": ("trial train / list / show / curve / report / compare / resume / cancel / promote / delete", ["cli:trials", "lifecycle:first-run"], 900),
        "sweep": ("sweep plan / run / list / rank / show / cancel / delete", ["cli:sweep"], 900),
        "env": ("env scan / plan / status / setup --dry-run", ["cli:env"], 300),
        "unfold": ("deep unfolding on a synthetic inverse problem", ["cli:unfold", "plugin:unfold"], 600),
        "advisor": ("a fake agent CLI proposes specs through --advisor-cmd; DLNet evaluates them", ["cli:design:--advisor", "cli:design:--advisor-cmd"], 600),
        "chat": ("`dlnet chat` with a fake agent CLI: one message, --json, --list, resume, a failing and a missing CLI, a terminal-only command", ["cli:chat", "cli:chat:--message", "cli:chat:--json", "cli:chat:--list", "cli:chat:--session", "cli:chat:--permission", "cli:chat:--model"], 300),
        "colab": ("colab commands without the colab program or login: a clear message, no traceback", ["cli:colab"], 180),
        "uninstall": ("uninstall --dry-run lists the plan and removes nothing; update --check answers", ["cli:uninstall", "cli:update", "lifecycle:uninstall"], 180),
        "paper": ("paper check / build on a card", ["cli:paper", "cli:paper:cards"], 600),
    }  # fmt: skip
    return [
        sc(f"OPS-{k}", f"operation: {t}", "OPS", covers=c, support=["lib.py", "ops.py"], timeout=to,
           steps=f'dlnet run-script "$SUPPORT/ops.py" {k}',
           expect=["exit 0", f"stdout matches: OPS_{k.upper()} DONE ok=\\d+ bad=0"])
        for k, (t, c, to) in ops.items()
    ]  # fmt: skip


def start_scenarios() -> list[dict]:
    """`dlnet start` on the built-in sample of each of every plugin, on the own-data path, and
    the new health commands (`doctor --offline`, `plugins`)."""
    samples = ["anomaly", "audio", "forecasting", "graph", "hsi", "hsi_sr", "image_classification", "image_reconstruction",
               "image_restoration", "image_segmentation", "pointset", "recsys", "tabular", "text", "timeseries", "video", "volume"]  # fmt: skip
    out = []
    for name in samples:
        extra = [
            "cli:start",
            "cli:start:--sample",
            "cli:start:--json",
            "cli:start:--out",
            "cli:start:--budget",
        ]
        out.append(sc(
            f"START-{name}", f"`dlnet start --sample {name}`: checks, sample data, a design, the Top-K",
            "START", covers=extra if name == "tabular" else ["cli:start:--sample", *GROUPED.get(name, [])],
            timeout=900,
            steps=f'dlnet start --sample {name} --out "$SCRATCH/s" --budget 30s --json 2>&1; '
                  f'echo "rc=$?"',
            expect=["exit 0", f'stdout contains: "plugin": "{name}"', 'stdout contains: "sample": true',
                    "stdout contains: [4/4] results", "stdout contains: best network ", "stdout not contains: Traceback",
                    "file $SCRATCH/s/run/leaderboard.json exists"],
        ))  # fmt: skip
    out.append(sc(
        "START-own-data", "`dlnet start --data F --target y`: the own-data path, same four steps",
        "START", covers=["cli:start:--data", "cli:start:--target"], timeout=900,
        support=["lib.py"],
        steps='printf "a,b,y\n' + "".join(f"{i % 7},{(i * 3) % 5},{int(i % 7 > 3)}\\n" for i in range(120))
              + '" > "$SCRATCH/own.csv"; dlnet start --data "$SCRATCH/own.csv" --target y --out "$SCRATCH/o" '
                '--budget 30s --json 2>&1; echo "rc=$?"',
        expect=["exit 0", 'stdout contains: "sample": false', "stdout contains: your file",
                "stdout not contains: Traceback"],
    ))  # fmt: skip
    out.append(sc(
        "START-doctor", "`dlnet doctor --offline --no-smoke` and `dlnet plugins` answer without network",
        "START", covers=["cli:doctor:--offline", "cli:doctor:--no-smoke", "cli:doctor:--json", "cli:plugins",
                         "cli:plugins:--json"], timeout=300,
        steps='dlnet doctor --offline --no-smoke; echo "doctor rc=$?"; dlnet doctor --offline --no-smoke --json | head -c 300; '
              'dlnet plugins; dlnet plugins --json | head -c 300',
        expect=["stdout contains: doctor: all good", "stdout contains: tabular", "stdout not contains: Traceback"],
    ))  # fmt: skip
    out.append(sc(
        "START-skills", "`dlnet skills` lists, shows, installs into a client folder and uninstalls without touching others",
        "START", covers=["cli:skills:--dest", "cli:skills:--json"], timeout=300,
        steps='N=$(dlnet skills list | wc -l); echo "packaged skills: $N"; dlnet skills list; '
              'dlnet skills show dlnet-quickstart | head -n 3; '
              'mkdir -p "$SCRATCH/sk/mine"; out=$(dlnet skills install claude --dest "$SCRATCH/sk"); echo "$out"; '
              'case "$out" in "installed $N skills"*) echo SKILLS-INSTALLED-ALL;; esac; '
              'ls "$SCRATCH/sk"; out=$(dlnet skills uninstall claude --dest "$SCRATCH/sk"); echo "$out"; '
              'case "$out" in "removed $N skills"*) echo SKILLS-REMOVED-ALL;; esac; ls "$SCRATCH/sk"',
        expect=["stdout contains: dlnet-design-workflow", "stdout contains: name: dlnet-quickstart",
                "stdout contains: SKILLS-INSTALLED-ALL", "stdout contains: SKILLS-REMOVED-ALL",
                "stdout contains: mine", "stdout not contains: Traceback"],
    ))  # fmt: skip
    return out


def regression_scenarios() -> list[dict]:
    """RB-BUG-nnn: the black-box check of a bug on the installed product (qa/regression.md)."""
    spec = {
        "033": ("the project template's train script takes seeds", ["cli:project"], 300),
        "035": ("`dlnet exp` offers commit and train", ["cli:exp"], 120),
        "038": ("`project check` names the error and the file", ["cli:project"], 300),
        "046": ("`mlflow set <address>` uses the address and shows no traceback", ["cli:mlflow"], 120),
        "047": ("`exp train --seeds 1,2,3` starts a training", ["cli:exp"], 1500),
        "049": ("the design progress goes to stderr, not to a log file's stdout", ["cli:design"], 700),
        "051": ("a trial killed before its first epoch is resumed", ["cli:trials"], 1500),
        "053": ("`dlnet exp check` runs the project's checks before a training", ["cli:exp"], 900),
        "057": ("the toolbox counts attn_pool and a design with a fixed seed ends with exit 0", ["cli:toolbox", "cli:design"], 1200),
        "087": ("a folder and file names with accented letters work through design, train, predict", ["cli:design", "cli:project"], 1500),
        "089": ("a `;` table with decimal commas and a `.tsv` design, train and predict; a wrong file gives one line", ["cli:design"], 2400),
        "090": ("`predict.py` refuses files of the wrong kind (NaN, empty, channels, text) with one line", ["cli:design"], 3000),
        "092": ("`dlnet notebook` on a run, then `predict.py` and `dlnet trials` still work", ["cli:notebook", "cli:trials"], 1500),
        "093": ("an array in the layout of PyTorch gets a `transpose` warning in the output and in `dlnet_profile`", ["cli:design", "mcp:tool:dlnet_profile"], 1200),
        "094": ("`dlnet sweep plan` refuses a missing folder and `amp=maybe`", ["cli:sweep"], 1200),
        "096": ("a column in a small unit (times 1e-9) is still used by the networks", ["cli:design"], 1500),
        "097": ("`dlnet run-script` shows the text of sys.exit; an unreadable table ends in one line", ["cli:run-script", "cli:design"], 1500),
        "095": ("a rare category in validation rows: the error stays near the noise and predict.py says what it left out", ["cli:design"], 1500),
        "055": ("the dashboard killed during a trial leaves a trial that can be resumed (no init)", ["cli:trials", "cli:ui"], 7200),
    }  # fmt: skip
    out = []
    for n, (title, covers, to) in spec.items():
        extra = {"isolated": True, "image": "fedora", "needs": ["pkg:rpm"]} if n == "055" else {}
        out.append(
            sc(f"RB-BUG-{n}", f"BUG-{n}: {title}", "RB", covers=covers,
               support=["lib.py", "reg_checks.py", "reg_data.py", *(["journey.py"] if n == "055" else [])], timeout=to,
               steps=("""dnf install -y -q "$PKG_DIR"/*.rpm >/dev/null || exit 1\n""" if n == "055" else "")
               + f'dlnet run-script "$SUPPORT/reg_checks.py" {n}',
               expect=["exit 0", f"stdout matches: REG_BUG_{n} DONE ok=\\d+ bad=0"], **extra)
        )  # fmt: skip
    return out


def pack_journeys() -> list[dict]:
    """J12 / J13: the research pack of the installed product by what a researcher types."""
    both = ["cli:design", "cli:novelty", "cli:benchmark", "cli:pack"]
    return [
        sc("J12-research-pack", "design, novelty, benchmark of an own network in two files, pack --zip, pack verify",
           "J", covers=both, support=["lib.py", "research_pack.py"], timeout=3600,
           steps='dlnet run-script "$SUPPORT/research_pack.py" j12',
           expect=["exit 0", "stdout matches: J12 DONE ok=\\d+ bad=0"]),
        sc("J13-pack-one-byte", "the same pack with one changed byte fails pack verify and names the file",
           "J", covers=both, support=["lib.py", "research_pack.py"], timeout=3600,
           steps='dlnet run-script "$SUPPORT/research_pack.py" j13',
           expect=["exit 0", "stdout matches: J13 DONE ok=\\d+ bad=0"]),
    ]  # fmt: skip


def research2_scenarios() -> list[dict]:
    """A researcher's whole journey per dataset: design with a real budget, verdict, package, seed repeat."""
    sets = {
        "digits": (
            "scikit-learn digits as 8x8 images (1797), image plugin",
            ["plugin:image_classification"],
        ),
        "wine": ("scikit-learn wine table (178 rows, 3 classes), tabular", ["plugin:tabular"]),
        "breast-cancer": (
            "scikit-learn breast-cancer table (569 rows, binary), tabular",
            ["plugin:tabular"],
        ),
        "diabetes": (
            "scikit-learn diabetes table (442 rows, regression: an error metric), tabular",
            ["plugin:tabular"],
        ),
        "hsi": (
            "a seeded synthetic HSI scene (48x48, 30 bands, 6 land-cover regions)",
            ["plugin:hsi"],
        ),
        "timeseries": (
            "a seeded 3-class multichannel time series (600 x 64 x 3)",
            ["plugin:timeseries"],
        ),
    }
    return [
        sc(f"RES2-{k}", f"researcher journey on {t}: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline",
           "RES2", covers=c + ["cli:design:--seed", "cli:design:--budget", "cli:design:--topk"],
           support=["lib.py", "research.py", "research2.py"], timeout=3600,
           steps=f'dlnet run-script "$SUPPORT/research2.py" {k}',
           expect=["exit 0", f"stdout matches: RES2_{k.upper().replace('-', '_')} DONE ok=\\d+ bad=0"])
        for k, (t, c) in sets.items()
    ]  # fmt: skip


def chat_scenarios() -> list[dict]:
    """The Chat of v2.7.0 (the dock, since 2.9.0) (upgrade/v2.7.0.md), written before the feature.

    `pending` makes the runner report PENDING while the page is missing (the driver prints
    `CHAT FEATURE MISSING`), a FAIL if it crashes, and UNEXPECTED PASS once it works. They cover no
    inventory item yet: when the Chat route, `dlnet chat` and the chat MCP tools land in the code,
    regenerate the inventory and add them to `covers`, then remove `pending`.
    """
    out = []
    for mode, what in (
        (
            "mouse",
            "new session, model picker, send, streamed reply, usage panel, Continue in..., Undo",
        ),
        (
            "keyboard",
            "the same flow with Tab / Enter / Esc / the `/` menu only, focus names and no trap",
        ),
    ):
        out.append(
            sc(
                f"CHAT-drive-{mode}",
                f"Chat dock by {mode} against fake claude / codex / agy CLIs on PATH: {what}",
                "CHAT",
                needs=["browser-drive"],
                support=["lib.py", "ui_drive.py", "chat_drive.py", "fake_agent.py"],
                timeout=1500,
                pending="v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder",
                steps=f'/opt/qa-pw/bin/python "$SUPPORT/chat_drive.py" {mode}',
                expect=["exit 0", f"stdout matches: CHAT_DRIVE_{mode.upper()} DONE ok=\\d+ bad=0"],
            )
        )
    return out


def upgrade_scenarios() -> list[dict]:
    return [
        sc(
            "UPG-workspace",
            "a workspace made by the previous release (design, trial, sweep) opens in this release",
            "UPG",
            needs=["upgrade"],
            covers=["lifecycle:upgrade-workspace", "lifecycle:update"],
            support=["lib.py", "upgrade_probe.py"],
            timeout=900,
            steps='dlnet run-script "$SUPPORT/upgrade_probe.py"',
            expect=["exit 0", "stdout matches: UPGRADE DONE ok=\\d+ bad=0"],
        ),
    ]


def journey_scenarios(spec: dict) -> list[dict]:
    """J-<journey>-<entry>: every journey through every entry it can be driven by (axes.yaml `journeys`).

    J5 needs a signed-in AI CLI (tier `agent`: NOT RUN without `--agent`, and NOT RUN again when the
    target has no signed-in CLI, never a failure). J7 installs and removes the package itself, so it
    runs in a fresh container. J6 needs the update path. J10 starts experiments of its own project; J11 listens on the default ports 8780 / 8781
    and so runs alone (`serial`). Real GitHub is the human-tier `J-J8-github`.
    """
    import journey_titles as jt

    out = []
    for jid, entries in spec["journeys"].items():
        for e in entries:
            kw: dict = {}
            needs: list[str] = []
            if jid == "J5":
                kw["tier"] = "agent"
            if jid == "J6":
                needs.append("upgrade")
            if jid in (
                "J2",
                "J8",
            ):  # `git init`, `dlnet git commit`, `git clone`: git is part of the story
                needs.append("tool:git")
            if jid == "J10":  # git worktrees, and the merge gate runs the project's own pytest
                needs += ["tool:git", "tool:pytest"]
            if jid == "J2":  # the vendored lib is run with a system `python3 -I`, without DLNet
                needs.append("tool:python3")
            if jid == "J7":
                kw.update(isolated=True, image="fedora")
                needs.append("pkg:rpm")
            if jid == "J11":
                kw["serial"] = True
                needs.append("tool:python3")  # a real Python holds the stand-in's port
            # J7 installs the rpm itself, removes it, and installs it again: it cannot be run by the
            # program it removes, so a system python3 runs it (the image has no dlnet yet)
            # J2 runs the vendored library with a system `python3 -I`: it needs numpy there
            steps = (f'dlnet run-script "$SUPPORT/journey.py" {jid} {e}' if jid not in ("J7", "J2") else
                     f'dnf install -y -q --setopt=install_weak_deps=False python3 python3-numpy >/dev/null; '
                     f'dlnet run-script "$SUPPORT/journey.py" {jid} {e}' if jid == "J2" else
                     "dnf install -y -q --setopt=install_weak_deps=False python3 python3-numpy python3-scipy python3-pandas >/dev/null"
                     f' && python3 "$SUPPORT/journey.py" {jid} {e}')  # fmt: skip
            support = ["lib.py", "journey.py", *(["fake_mlflow.py"] if jid == "J9" else []),
                       *(["port_holder.py"] if jid == "J11" else [])]  # fmt: skip
            out.append(sc(
                f"J-{jid}-{e}", f"journey {jid} via {e}: {jt.TITLES[jid]}", "J",
                covers=jt.COVERS[jid], needs=needs, support=support, timeout=jt.TIMEOUT[jid],
                steps=steps,
                expect=["exit 0", f"stdout matches: JOURNEY_{jid}_{e.upper().replace('-', '_')} DONE ok=\\d+ bad=0"],
                **kw,
            ))  # fmt: skip
    out.append(sc(
        "J-J8-github", "journey J8 on a real GitHub account: project new --github create, push, branch protection, delete", "J",
        tier="human", covers=["cli:github", "cli:project:--github"],
        reason="needs a signed-in `gh` and creates and deletes a repository on the owner's account",
        human_steps="`gh auth login`; `dlnet project new qa-gh --dest /tmp --git --github create --visibility private`; "
                    "`dlnet git commit --repo /tmp/qa-gh -m x --all` then `dlnet git push --repo /tmp/qa-gh`; "
                    "`dlnet project check --repo /tmp/qa-gh`; delete the repository with `dlnet github repo --op delete "
                    "--confirm-delete` and check it is gone.",
    ))  # fmt: skip
    return out


# ------------------------------------------------------------------ rows


def _row_covers(row: dict, spec: dict) -> list[str]:
    cov = [f"plugin:{spec['data_plugin'][row['data']]}", *PLUGIN_EXTRA.get(row["data"], [])]
    if row["data"] == "gan":
        cov.append("cli:gan")
    if row["entry"] == "cli":
        cov += OP_CLI.get(row["operation"], [])
    else:
        tool = OP_TOOL.get(row["operation"])
        cov += [f"mcp:tool:{tool}"] if tool and row["entry"].startswith("mcp") else []
        cov += ["mcp:transport:stdio"] if row["entry"] == "mcp-stdio" else []
        cov += ["mcp:transport:http-token"] if row["entry"] == "mcp-http" else []
        cov += ["ui:api:/api/command"] if row["entry"] == "ui" else []
    return cov


# a row about gh meets the git check first (a missing git is named before a missing gh)
GH_FAILURES = ("gh-missing", "gh-not-signed-in")
# a clean image has no git identity; `git commit` of the rows needs one
GIT_IDENTITY_SH = ("export GIT_AUTHOR_NAME=qa GIT_AUTHOR_EMAIL=qa@example.org "
                   "GIT_COMMITTER_NAME=qa GIT_COMMITTER_EMAIL=qa@example.org; ")  # fmt: skip
GIT_OPERATIONS = ("git-commit", "worktree-add", "project-new", "project-check")  # they run `git`


def row_scenario(sid: str, title: str, row: dict, spec: dict, group: str) -> dict:
    a = {k: row[k] for k in spec["axes"]}
    args = " ".join(f"--{k} {v}" for k, v in a.items() if k != "environment")
    isolated = "ports" in row.get("note", "")
    return sc(
        sid, title, group, axes=a, covers=_row_covers(row, spec),
        needs=["tool:git"] if row["operation"] in GIT_OPERATIONS or row["failure"] in GH_FAILURES
        else [],
        support=["lib.py", "row.py"], isolated=isolated,
        timeout=900 if row["operation"] in ("sweep", "trial") else 420,
        steps=f'{GIT_IDENTITY_SH}dlnet run-script "$SUPPORT/row.py" {args} --env {row["environment"]}',
        expect=["exit 0", "stdout matches: ROW (PASS|SKIP)"],
    )  # fmt: skip


def git_missing_scenarios() -> list[dict]:
    """BUG-026: on a machine without git the commands that need it say so (and how to install it),
    not "file not found: git". The rpm only RECOMMENDS git, so it is installed without weak
    dependencies in a fresh container; every row that is about git has `tool:git` instead."""
    steps = r"""dnf install -y -q --setopt=install_weak_deps=False "$PKG_DIR"/*.rpm >/dev/null || exit 1
command -v git >/dev/null && { echo "BAD git is in the clean image"; exit 1; }
bad=0
for argv in "git status --repo $SCRATCH" "project check --repo $SCRATCH" "worktree list --repo $SCRATCH" "project new p --dest $SCRATCH --git"; do
  out=$(dlnet $argv 2>&1); rc=$?
  if [ $rc -ne 0 ] && echo "$out" | grep -q "git is not installed" && echo "$out" | grep -q "E-GIT-MISSING" \
     && echo "$out" | grep -q "dnf install git" && ! echo "$out" | grep -qi "file not found"; then
    echo "OK dlnet $argv"
  else
    echo "BAD dlnet $argv: rc=$rc $out"; bad=$((bad+1))
  fi
done
echo "GIT_MISSING DONE bad=$bad"
test $bad -eq 0"""
    return [sc(
        "EO-cli-git-missing", "cli: git commands on a machine without git name the missing program (BUG-026)", "EO",
        covers=["cli:git", "cli:worktree", "cli:project"], isolated=True, image="fedora", needs=["pkg:rpm"],
        steps=steps, expect=["exit 0", "stdout matches: GIT_MISSING DONE bad=0"], timeout=600,
    )]  # fmt: skip


def import_bundle_scenarios() -> list[dict]:
    """v2.21.0 Packaging: installed product reads Excel, TIFF, HDF5 and JPEG out of the box and
    gives actionable conversion guidance (not pip) for unbundled Parquet and NIfTI."""
    return [
        sc(
            "IMP-bundled-formats",
            "installed product imports bundled formats (xlsx, tif, h5, EXIF jpg)",
            "IMP",
            covers=["cli:import"],
            support=["import_bundled.py"],
            timeout=300,
            steps='dlnet run-script "$SUPPORT/import_bundled.py" bundled',
            expect=["exit 0", "stdout contains: IMPORT_BUNDLED DONE ok=4 bad=0"],
        ),
        sc(
            "IMP-unbundled-refusals",
            "installed product refuses Parquet and NIfTI with conversion one-liners (no pip)",
            "IMP",
            covers=["cli:import"],
            support=["import_bundled.py"],
            timeout=180,
            steps='dlnet run-script "$SUPPORT/import_bundled.py" refusals',
            expect=["exit 0", "stdout contains: IMPORT_REFUSALS DONE ok=2 bad=0"],
        ),
    ]


def flow_scenarios() -> list[dict]:
    """FLOW-Fnn: generated sessions of 4-7 operations across entries, some with a seeded fault."""
    import json
    import shlex

    import flows

    out = []
    for f in flows.generate():
        steps = " -> ".join(f"{s['op']}[{s['entry']}]" for s in f["steps"])
        fault = (
            f"; fault {f['fault']['kind']} after step {f['fault']['after'] + 1}"
            if f["fault"]
            else ""
        )
        spec = shlex.quote(json.dumps(f, sort_keys=True, separators=(",", ":")))
        cov = sorted(
            {
                OP_CLI[s["op"]][0] if s["entry"] == "cli" else f"mcp:tool:{OP_TOOL[s['op']]}"
                for s in f["steps"]
            }
        )
        out.append(
            sc(f"FLOW-{f['id']}", f"flow {steps}{fault}", "FLOW", covers=cov,
               support=["lib.py", "row.py", "row_extra.py", "flow_run.py"], timeout=1800,
               steps=f'dlnet run-script "$SUPPORT/flow_run.py" {spec}',
               expect=["exit 0", "stdout matches: FLOW DONE ok=\\d+ bad=0"])
        )  # fmt: skip
    return out


def all_scenarios(spec: dict, rows: list[dict]) -> list[dict]:
    inv = inventory.load()
    out: list[dict] = []
    out += cli_probes(inv)
    out += mcp_scenarios(inv)
    out += ui_scenarios(inv)
    out += client_scenarios(inv)
    out += net_scenarios()
    out += research_scenarios()
    out += ops_scenarios()
    out += start_scenarios()
    out += research2_scenarios()
    out += chat_scenarios()
    out += upgrade_scenarios()
    out += journey_scenarios(spec)
    out += git_missing_scenarios()
    out += import_bundle_scenarios()
    out += flow_scenarios()
    out += pack_journeys()
    out += regression_scenarios()
    ax = spec["axes"]

    # exhaustive: entry x operation (every supported combination)
    import generate

    for e in ax["entry"]:
        for o in ax["operation"]:
            if generate.allowed(spec, "entry", e, "operation", o):
                data = "image" if o in ("explain",) else "tab-binary"
                row = {"environment": "container", "entry": e, "operation": o, "data": data,
                       "failure": "none", "pathstyle": "absolute"}  # fmt: skip
                out.append(
                    row_scenario(f"EO-{e}-{o}", f"{e} runs {o} on a clean install", row, spec, "EO")
                )
    # exhaustive: every data kind through design
    for d in ax["data"]:
        row = {"environment": "container", "entry": "cli", "operation": "design", "data": d,
               "failure": "none", "pathstyle": "absolute"}  # fmt: skip
        out.append(
            row_scenario(
                f"DD-{d}", f"design on {d} data (plugin {spec['data_plugin'][d]})", row, spec, "DD"
            )
        )
    # the pairwise rows
    for i, row in enumerate(rows, 1):
        title = f"{row['entry']} {row['operation']} on {row['data']}, failure {row['failure']}, path {row['pathstyle']}"
        out.append(row_scenario(f"PW-{i:03d}", title, row, spec, "PW"))
    # exhaustive: channel x lifecycle
    for ch, how in spec["channel"].items():
        for life in spec["lifecycle"]:
            sid = f"LC-{ch}-{life}"
            cov = [f"channel:{ch}", f"lifecycle:{life}"]
            title = f"{ch}: {life}"
            if how == "automated":
                out.append(sc(sid, title, "LC", covers=cov, isolated=True, needs=[f"pkg:{ch}"],
                              image="debian" if ch == "deb" else "fedora",
                              support=["lifecycle.sh"], timeout=900,
                              steps=f'bash "$SUPPORT/lifecycle.sh" {ch} {life}',
                              expect=["exit 0", "stdout matches: LIFECYCLE DONE ok=\\d+ bad=0"]))  # fmt: skip
            else:
                steps = HUMAN_CHANNEL.get(ch) or inventory.MANUAL_CHANNELS.get(ch, "")
                out.append(sc(sid, title, "LC", tier="human", covers=cov,
                              reason=f"{ch} cannot be installed by this runner (another platform or a heavy toolchain)",
                              human_steps=f"{steps}\n{LIFE_HUMAN[life]}"))  # fmt: skip
    out.sort(key=lambda s: (s["group"], s["id"]))
    return out
