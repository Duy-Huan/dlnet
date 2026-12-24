"""The checklist matrix: what a researcher does (rows) x how they do it and what can go wrong (columns).

    python qa/checklist_gen.py --write          # qa/checklist.md (committed, checked by a test)
    python qa/checklist_gen.py --check          # exit 1 when qa/checklist.md is stale
    python qa/checklist_gen.py --fill qa/reports/2.15.0/results.json --out qa/reports/2.15.0/checklist.md

Columns: for each entry (CLI, dashboard, MCP) three cells: `works`, `wrong input`, `stopped and
resumed`. A cell is one of:
  - scenario ids that prove it (found in `qa/matrix/matrix.json` by rule, never typed by hand, so
    a renamed or removed scenario shows up as an empty cell and fails `tests/test_qa_release.py`),
  - a human step with exact steps and the expected result (an open box `[ ]` in the report),
  - a reason why the cell is empty (`why`).
`--fill` marks each automated cell with the states in a `results.json` (qa/results.py); human cells
stay open. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATRIX = HERE / "matrix" / "matrix.json"
OUT = HERE / "checklist.md"
ENTRIES = ("cli", "ui", "mcp")  # mcp = mcp-stdio + mcp-http
ENTRY_TITLE = {"cli": "CLI", "ui": "Dashboard", "mcp": "MCP"}
KINDS = ("works", "wrong", "resume")
KIND_TITLE = {"works": "works", "wrong": "wrong input", "resume": "stopped, resumed"}
ENTRY_NAMES = {"cli": ("cli",), "ui": ("ui",), "mcp": ("mcp-stdio", "mcp-http")}
WRONG = ("missing-file", "unreadable-file", "bad-json", "empty-dataset", "nan-data", "wrong-target",
         "gh-missing", "gh-not-signed-in", "git-conflict", "vendor-hand-edited", "ide-missing",
         "jupyter-missing", "port-busy", "no-network", "readonly-workspace")  # fmt: skip
STOP = ("sigterm-resume", "sigkill-resume", "cancel-midrun", "ctrl-c", "out-of-disk", "two-jobs", "low-memory")  # fmt: skip
MAX_ROWS = 60
# An empty cell always says why. Two defaults: the dashboard runs the CLI command through one code
# path (so a CLI cell proves it), and everything else is a GAP: nothing proves it yet. The gaps are
# counted in every report, and a test pins their number so it can only go down.
SHARED_UI = "the dashboard runs the same command as the CLI (one code path): the CLI cell proves it"
GAP = "GAP: no scenario and no human step proves this yet"
MAX_GAPS = 31  # the number of gaps today; lower it when a gap is closed, never raise it


@dataclass
class Human:
    steps: str
    expect: str


@dataclass
class Rule:
    """How the ids of one cell are found: journeys, `EO` operations, pairwise rows, fixed ids."""

    journeys: tuple[str, ...] = ()  # J1..: J-<journey>-<entry>
    ops: tuple[str, ...] = ()  # EO-<entry>-<op> (works) and PW rows of these operations
    data: tuple[str, ...] = ()  # PW rows over these data kinds as well


@dataclass
class Row:
    key: str
    title: str
    works: Rule = field(default_factory=Rule)
    wrong: Rule = field(default_factory=Rule)
    resume: Rule = field(default_factory=Rule)
    fixed_entry: dict[str, tuple[str, ...]] = field(default_factory=dict)  # "cli:works" -> ids
    human: dict[str, Human] = field(default_factory=dict)  # "ui:resume" -> steps
    why: dict[str, str] = field(default_factory=dict)  # "mcp:wrong" -> reason
    why_entry: dict[str, str] = field(default_factory=dict)  # "mcp" -> reason for all 3 cells


def H(steps: str, expect: str) -> Human:
    return Human(steps, expect)


ROWS: list[Row] = [
    Row(
        "install",
        "Install DLNet (rpm / deb)",
        fixed_entry={
            "cli:works": (
                "LC-rpm-install",
                "LC-deb-install",
                "LC-rpm-first-run",
                "LC-deb-first-run",
            )
        },
        human={
            "cli:wrong": H(
                "On a machine with an older Fedora, install the rpm of this release.",
                "dnf names the missing dependency; nothing is half-installed (`rpm -q dlnet` fails).",
            ),
            "cli:resume": H(
                "Press Ctrl-C during `dnf install` of the rpm, then install again.",
                "The second install completes; `dlnet doctor` says all good.",
            ),
        },
        why_entry={
            "ui": "installing happens before the dashboard exists",
            "mcp": "installing happens before an MCP server exists",
        },
    ),
    Row(
        "update",
        "Update to the next release (`dlnet update`)",
        works=Rule(journeys=("J6",)),
        fixed_entry={
            "cli:works": ("LC-rpm-update", "LC-deb-update", "UPG-workspace", "NET-update")
        },
        human={
            "cli:wrong": H(
                "Run `dlnet update --yes` with the network off (airplane mode).",
                "A clear message that the release cannot be reached; the installed version still runs.",
            ),
            "cli:resume": H(
                "Interrupt `dlnet update --yes` with Ctrl-C after the download starts, then run it again.",
                "The second run finishes; `dlnet --version` is the new version and the workspace opens.",
            ),
            "ui:works": H(
                "Open Settings in the dashboard, press Update when a newer release exists.",
                "The dashboard shows the new version after the restart; Results of the old runs are still listed.",
            ),
        },
        why={
            "ui:wrong": "the dashboard only shows the update; its error text is the CLI's (covered in the CLI cell)",
            "ui:resume": "same as CLI: the dashboard calls the same command",
            "mcp:works": "an update replaces the running server; no MCP tool updates the program",
            "mcp:wrong": "no MCP tool for update",
            "mcp:resume": "no MCP tool for update",
        },
    ),
    Row(
        "first-design",
        "First design on a sample (`dlnet quickstart`, `dlnet design`)",
        works=Rule(journeys=("J1",), ops=("design", "plan", "explain", "check-spec")),
        wrong=Rule(ops=("design", "plan")),
        resume=Rule(ops=("design",)),
        fixed_entry={"cli:works": ("CLI-quickstart", "CLI-design", "CLI-plan", "START-doctor")},
    ),
    Row(
        "own-tabular",
        "Design on my own table (CSV, target column)",
        works=Rule(
            ops=("design",),
            data=(
                "tab-binary",
                "tab-multiclass",
                "tab-regression",
                "tab-missing",
                "tab-categorical",
                "tab-idcol",
                "tab-tiny",
                "tab-large",
                "tab-dup-columns",
            ),
        ),
        wrong=Rule(
            ops=("design", "plan"),
            data=("tab-binary", "tab-multiclass", "tab-regression", "tab-categorical"),
        ),
        resume=Rule(ops=("design",), data=("tab-binary", "tab-regression")),
        fixed_entry={
            "cli:works": (
                "DD-tab-binary",
                "DD-tab-multiclass",
                "DD-tab-regression",
                "DD-tab-large",
                "START-own-data",
                "RES2-wine",
                "RES2-diabetes",
                "RES2-breast-cancer",
                "RES-leakage",
                "RES-verdict",
            )
        },
    ),
    Row(
        "images-series",
        "Images and time series",
        works=Rule(ops=("design",), data=("image", "timeseries", "segmentation")),
        wrong=Rule(ops=("design",), data=("image", "timeseries")),
        resume=Rule(ops=("design",), data=("image", "timeseries")),
        fixed_entry={
            "cli:works": (
                "DD-image",
                "DD-timeseries",
                "DD-segmentation",
                "RES2-digits",
                "RES2-timeseries",
                "START-image_classification",
                "START-forecasting",
            )
        },
    ),
    Row(
        "hsi",
        "Hyperspectral image classification (HSI lab)",
        works=Rule(journeys=("J2",), ops=("design",), data=("hsi", "hsi-block-split")),
        wrong=Rule(ops=("design",), data=("hsi",)),
        resume=Rule(ops=("design",), data=("hsi",)),
        fixed_entry={"cli:works": ("DD-hsi", "DD-hsi-block-split", "RES2-hsi", "START-hsi")},
        human={
            "ui:resume": H(
                "In the dashboard start an HSI design with a 5 min budget, close the browser tab, reopen it.",
                "The run is still listed with its progress and finishes; no job is lost.",
            )
        },
    ),
    Row(
        "hsi-sr",
        "Hyperspectral super-resolution (`hsi_sr`, diffusion)",
        works=Rule(data=("hsi-sr",), ops=("design",)),
        wrong=Rule(data=("hsi-sr",), ops=("design",)),
        resume=Rule(data=("hsi-sr",), ops=("design",)),
        fixed_entry={"cli:works": ("DD-hsi-sr", "START-hsi_sr")},
        human={
            "cli:resume": H(
                "Start `dlnet design` on an hsi_sr dataset with `--diffusion`, kill it with SIGKILL after 2 min, run `dlnet trials resume`.",
                "The trial continues from `last.pt`; every epoch appears once in `metrics.jsonl`.",
            )
        },
    ),
    Row(
        "trial-resume",
        "Train a baseline (trial), stop it, resume it",
        works=Rule(journeys=("J3",), ops=("trial",)),
        wrong=Rule(ops=("trial",)),
        resume=Rule(journeys=("J3",), ops=("trial",)),
        fixed_entry={"cli:works": ("CLI-trials", "OPS-trials")},
    ),
    Row(
        "sweep",
        "Sweep a hyperparameter and compare runs",
        works=Rule(journeys=("J4",), ops=("sweep", "report")),
        wrong=Rule(ops=("sweep", "report")),
        resume=Rule(ops=("sweep",)),
        fixed_entry={"cli:works": ("CLI-sweep", "OPS-sweep")},
    ),
    Row(
        "study",
        "Study (variants of one baseline, `dlnet study`)",
        fixed_entry={"cli:works": ("CLI-study",)},
        human={
            "cli:wrong": H(
                "Run `dlnet study --data missing.npz --target y`.",
                "A one-line message naming the file; exit code not 0; no traceback.",
            ),
            "cli:resume": H(
                "Start `dlnet study` with 4 variants, SIGKILL it after the first variant, run it again with the same `--name`.",
                "Finished variants are not repeated; the table lists every variant once.",
            ),
            "ui:works": H(
                "Open Study in the dashboard, run a 2-variant study on a sample.",
                "The table fills; the best variant has a verdict line.",
            ),
            "mcp:works": H(
                "Ask the agent: 'run dlnet_study on the sample with 2 variants'.",
                "The tool call is in the transcript and the result table is in the workspace.",
            ),
        },
        why={
            "ui:wrong": "same validation as the CLI (one parser)",
            "ui:resume": "same as CLI",
            "mcp:wrong": "same validation as the CLI",
            "mcp:resume": "same as CLI",
        },
    ),
    Row(
        "export-predict",
        "Export a package, predict, standalone script",
        works=Rule(ops=("export", "standalone", "notebook")),
        wrong=Rule(ops=("export", "standalone", "notebook")),
        resume=Rule(ops=("export", "standalone", "notebook")),
        fixed_entry={
            "cli:works": ("CLI-standalone", "CLI-notebook", "RES-package", "RES-reproducible")
        },
    ),
    Row(
        "latex",
        "LaTeX table and figures for the paper (`dlnet latex`, `dlnet plot`)",
        works=Rule(journeys=("J4",), ops=("plot",)),
        wrong=Rule(ops=("plot",)),
        resume=Rule(ops=("plot",)),
        fixed_entry={"cli:works": ("CLI-latex", "CLI-plot")},
    ),
    Row(
        "project-exp",
        "Project, experiment, validate, merge (`dlnet project`, `dlnet exp`)",
        works=Rule(
            journeys=("J8", "J10"),
            ops=("project-new", "project-check", "git-commit", "worktree-add"),
        ),
        wrong=Rule(ops=("project-new", "project-check", "git-commit", "worktree-add")),
        resume=Rule(ops=("project-new", "git-commit")),
        fixed_entry={"cli:works": ("CLI-project", "CLI-exp", "CLI-git", "CLI-worktree")},
        human={
            "cli:resume": H(
                "Start two `dlnet exp merge` of two finished experiments at once from two terminals.",
                "One merges, the other says the lock is held and waits or refuses; the main branch has no half merge.",
            )
        },
    ),
    Row(
        "vendor",
        "Vendored code and hand edits (`dlnet vendor`)",
        works=Rule(ops=("vendor-add", "vendor-check")),
        wrong=Rule(ops=("vendor-add", "vendor-check")),
        resume=Rule(ops=("vendor-add",)),
        fixed_entry={"cli:works": ("CLI-vendor",)},
    ),
    Row(
        "mlflow",
        "Record runs in MLflow (`dlnet mlflow`)",
        works=Rule(journeys=("J9",), ops=("mlflow-set", "mlflow-status")),
        wrong=Rule(ops=("mlflow-set", "mlflow-status")),
        resume=Rule(journeys=("J9",), ops=("mlflow-set",)),
        fixed_entry={"cli:works": ("CLI-mlflow",)},
    ),
    Row(
        "mcp-client",
        "Connect an AI client over MCP (Claude, Codex, Cursor, VS Code, Gemini)",
        fixed_entry={
            "cli:works": (
                "CLI-mcp",
                "MCP-stdio",
                "MCP-http-open",
                "MCP-http-token",
                "CLIENT-claude",
                "CLIENT-codex",
                "CLIENT-cursor",
                "CLIENT-vscode",
                "CLIENT-gemini",
                "CLIENT-claude-desktop",
                "CLIENT-antigravity",
            ),
            "mcp:works": ("MCP-stdio", "MCP-http-open", "MCP-http-token"),
            "mcp:wrong": ("MCP-http-token",),
        },
        works=Rule(journeys=("J1", "J5")),
        resume=Rule(journeys=("J3",)),
        human={
            "cli:wrong": H(
                "Run `dlnet mcp register claude` with a read-only `~/.claude.json`.",
                "A message that names the file and the reason; the file is unchanged.",
            ),
            "ui:works": H(
                "In Settings, press Register for each AI client you use.",
                "The client lists a `dlnet` server after its restart.",
            ),
        },
    ),
    Row(
        "dashboard",
        "Dashboard pages (`dlnet ui`)",
        fixed_entry={
            "ui:works": ("UI-http", "UI-browser", "UI-drive-mouse", "UI-drive-keyboard"),
            "ui:wrong": ("UI-expiry",),
        },
        human={
            "ui:resume": H(
                "Open the dashboard, start a design, stop `dlnet ui` with Ctrl-C, start it again.",
                "The job list shows the design (finished or interrupted with the reason); nothing is lost on disk.",
            )
        },
        why_entry={
            "cli": "the dashboard rows are the dashboard column",
            "mcp": "pages are not an MCP surface",
        },
    ),
    Row(
        "doctor-env",
        "Doctor, environment and GPU (`dlnet doctor`, `dlnet env`)",
        fixed_entry={
            "cli:works": ("CLI-doctor", "CLI-env", "OPS-env", "NET-env-plan", "CLI-selfcheck")
        },
        human={
            "cli:wrong": H(
                "Run `dlnet env setup` on a machine with no GPU driver.",
                "It says CPU build and keeps the old environment; `dlnet doctor` stays green.",
            ),
            "cli:resume": H(
                "Interrupt `dlnet env setup` with Ctrl-C during the download, run it again.",
                "The second run completes; the previous environment was not damaged by the first.",
            ),
        },
        why={
            "ui:works": "the dashboard shows doctor output (covered by UI-http)",
            "ui:wrong": "same as CLI",
            "ui:resume": "same as CLI",
            "mcp:works": "dlnet_doctor is in the J1 row",
            "mcp:wrong": "same as CLI",
            "mcp:resume": "same as CLI",
        },
    ),
    Row(
        "ports",
        "Next to another program (a busy dashboard or MCP port, LeafGit on 8765)",
        works=Rule(journeys=("J11",)),
        wrong=Rule(ops=("design", "plan", "check-spec", "explain", "ide-start")),
        why_entry={},
        why={
            "cli:resume": "a port is not a stoppable job",
            "ui:resume": "same",
            "mcp:resume": "same",
        },
    ),
    Row(
        "advisor-chat",
        "Ask an AI to advise or chat (`dlnet advise`, `dlnet chat`)",
        fixed_entry={
            "cli:works": ("CLI-advise", "CLI-chat", "OPS-advisor", "OPS-chat", "NET-advisor")
        },
        human={
            "ui:works": H(
                "Open Chat in the dashboard with a signed-in agent CLI and ask what the leaderboard means.",
                "An answer arrives; no file outside the workspace is changed.",
            ),
            "cli:resume": H(
                "Start `dlnet chat --exp <id>` with the printed line, stop it, start it with `--session`.",
                "The conversation continues in the same session.",
            ),
        },
        why={
            "cli:wrong": "a missing agent CLI is covered by OPS-chat",
            "ui:wrong": "same as CLI",
            "ui:resume": "same as CLI",
            "mcp:works": "the agent is the MCP client here",
            "mcp:wrong": "same",
            "mcp:resume": "same",
        },
    ),
    Row(
        "paper",
        "Import a model from a paper (`dlnet paper`)",
        works=Rule(ops=("paper-check",)),
        wrong=Rule(ops=("paper-check",)),
        fixed_entry={"cli:works": ("CLI-paper", "OPS-paper", "NET-paper-import")},
        why={
            "cli:resume": "an import is a single quick step",
            "ui:resume": "same",
            "mcp:resume": "same",
        },
    ),
    Row(
        "unfold-gan",
        "Inverse problems and GANs (`dlnet unfold`, `dlnet gan`)",
        fixed_entry={
            "cli:works": (
                "CLI-unfold",
                "OPS-unfold",
                "CLI-gan",
                "DD-gan",
                "DD-reconstruction",
                "START-image_reconstruction",
            )
        },
        works=Rule(data=("gan", "reconstruction"), ops=("design",)),
        wrong=Rule(data=("gan", "reconstruction"), ops=("design",)),
        resume=Rule(data=("gan", "reconstruction"), ops=("design",)),
    ),
    Row(
        "other-data",
        "Other data kinds (graph, recsys, audio, anomaly, point sets)",
        fixed_entry={
            "cli:works": (
                "DD-graph",
                "DD-recsys",
                "START-graph",
                "START-recsys",
                "START-audio",
                "START-anomaly",
                "START-pointset",
            )
        },
        works=Rule(data=("graph", "recsys"), ops=("design",)),
        wrong=Rule(data=("graph", "recsys"), ops=("design",)),
        resume=Rule(data=("graph", "recsys"), ops=("design",)),
    ),
    Row(
        "colab",
        "Train on Google Colab (`dlnet colab`)",
        fixed_entry={"cli:works": ("CLI-colab", "OPS-colab")},
        human={
            "cli:resume": H(
                "Start a Colab trial from `dlnet colab`, disconnect the runtime, reconnect.",
                "The trial is resumable from the saved checkpoint and its metrics are pulled back.",
            )
        },
        why={
            "cli:wrong": "covered by OPS-colab (no account)",
            "ui:works": "the dashboard calls the same command",
            "ui:wrong": "same",
            "ui:resume": "same",
            "mcp:works": "dlnet_train takes `backends`; Colab is a human check",
            "mcp:wrong": "same",
            "mcp:resume": "same",
        },
    ),
    Row(
        "skills-zoo",
        "Skills, zoo and plugins (`dlnet skills`, `dlnet zoo`, `dlnet plugins`)",
        fixed_entry={
            "cli:works": (
                "CLI-skills",
                "CLI-zoo",
                "CLI-plugins",
                "START-skills",
                "CLI-info",
                "CLI-version",
                "CLI-completion",
            )
        },
        why_entry={"ui": "read-only listings", "mcp": "read-only listings"},
        why={"cli:wrong": "a listing has no input", "cli:resume": "a listing is not a job"},
    ),
    Row(
        "uninstall",
        "Uninstall and reinstall (the workspace stays)",
        works=Rule(journeys=("J7",)),
        fixed_entry={
            "cli:works": (
                "LC-rpm-uninstall",
                "LC-deb-uninstall",
                "LC-rpm-reinstall",
                "LC-deb-reinstall",
                "OPS-uninstall",
                "CLI-uninstall",
            )
        },
        human={
            "cli:wrong": H(
                "Run `dlnet uninstall` and answer no at the question.", "Nothing is removed."
            ),
            "cli:resume": H(
                "Run `dlnet uninstall`, interrupt it, run it again.",
                "The second run finishes; the workspace folder is untouched.",
            ),
        },
        why={
            "ui:wrong": "same as CLI",
            "ui:resume": "same as CLI",
            "mcp:wrong": "no MCP tool uninstalls",
            "mcp:resume": "no MCP tool uninstalls",
        },
    ),
    Row(
        "novelty",
        "Is this network known already (`dlnet novelty`)",
        fixed_entry={"cli:works": ("CLI-novelty",)},
        human={
            "cli:wrong": H(
                "Run `dlnet novelty <package>` with a folder that is not a package.",
                "One English line names the input and what to give; exit code is not 0; nothing is written.",
            ),
            "cli:resume": H(
                "Run `dlnet novelty <package>`, press Ctrl-C while it works, run it again.",
                "The second run finishes with the same answer as an uninterrupted run.",
            ),
            "ui:works": H(
                "Open the form of `dlnet novelty` in the dashboard and run it.",
                "The answer lists the nearest known designs and what was not seen, as the CLI does",
            ),
            "mcp:works": H(
                "Ask the connected AI agent to call `dlnet_novelty` on the same input.",
                "The answer lists the nearest known designs and what was not seen, as the CLI does",
            ),
            "mcp:wrong": H(
                "Call `dlnet_novelty` with a folder that is not a package.",
                "The tool answers with an error that names the input and what to give; the server keeps running.",
            ),
        },
        why={
            "mcp:resume": "it is one quick call: there is nothing to resume",
            "ui:resume": "it is one quick call: there is nothing to resume",
        },
    ),
    Row(
        "pack",
        "Research pack a reviewer can check (`dlnet pack`)",
        fixed_entry={"cli:works": ("CLI-pack",)},
        human={
            "cli:wrong": H(
                "Run `dlnet pack <run>` with a run folder that does not exist.",
                "One English line names the input and what to give; exit code is not 0; nothing is written.",
            ),
            "cli:resume": H(
                "Run `dlnet pack <run>`, press Ctrl-C while it works, run it again.",
                "The second run finishes with the same answer as an uninterrupted run.",
            ),
            "ui:works": H(
                "Open the form of `dlnet pack` in the dashboard and run it.",
                "The pack folder is written and `dlnet pack --check` says it is complete",
            ),
            "mcp:works": H(
                "Ask the connected AI agent to call `dlnet_pack` on the same input.",
                "The pack folder is written and `dlnet pack --check` says it is complete",
            ),
            "mcp:wrong": H(
                "Call `dlnet_pack` with a run folder that does not exist.",
                "The tool answers with an error that names the input and what to give; the server keeps running.",
            ),
        },
        why={
            "mcp:resume": "a quick call: run it again",
            "ui:resume": "a quick call: run it again",
        },
    ),
    Row(
        "benchmark",
        "Your own network against the baselines (`dlnet benchmark`)",
        fixed_entry={"cli:works": ("CLI-benchmark",)},
        human={
            "cli:wrong": H(
                "Run `dlnet benchmark <run> --model <file>` with a model file that does not define a network.",
                "One English line names the input and what to give; exit code is not 0; nothing is written.",
            ),
            "cli:resume": H(
                "Run `dlnet benchmark <run> --model <file>`, press Ctrl-C while it works, run it again.",
                "The second run finishes with the same answer as an uninterrupted run.",
            ),
            "ui:works": H(
                "Open the form of `dlnet benchmark` in the dashboard and run it.",
                "One table ranks your network among the baselines of the run, same epochs",
            ),
            "mcp:works": H(
                "Ask the connected AI agent to call `dlnet_benchmark` on the same input.",
                "One table ranks your network among the baselines of the run, same epochs",
            ),
            "mcp:wrong": H(
                "Call `dlnet_benchmark` with a model file that does not define a network.",
                "The tool answers with an error that names the input and what to give; the server keeps running.",
            ),
        },
        why={
            "mcp:resume": "the training can be resumed with `dlnet trials resume`; the table is rebuilt from it",
            "ui:resume": "the training can be resumed with `dlnet trials resume`; the table is rebuilt from it",
        },
    ),
    Row(
        "exp-check",
        "Check an experiment before merging (`dlnet exp check`)",
        fixed_entry={"cli:works": ("CLI-exp",)},
        human={
            "cli:wrong": H(
                "Run `dlnet exp check <id>` with an experiment id that does not exist.",
                "One English line names the input and what to give; exit code is not 0; nothing is written.",
            ),
            "cli:resume": H(
                "Run `dlnet exp check <id>`, press Ctrl-C while it works, run it again.",
                "The second run finishes with the same answer as an uninterrupted run.",
            ),
            "ui:works": H(
                "Open the form of `dlnet exp` in the dashboard and run it.",
                "The check lists what passes and what blocks the merge, as the CLI does",
            ),
        },
        why={
            "mcp:works": "no MCP tool for this command; the CLI cell is the proof",
            "mcp:wrong": "no MCP tool for this command",
            "mcp:resume": "it is one quick check: run it again",
            "ui:resume": "it is one quick check: run it again",
        },
    ),
]


def gaps(scs: list[dict] | None = None) -> list[str]:
    """`row/entry/kind` of every cell that has neither a scenario nor a human step nor a real reason."""
    scs = scs if scs is not None else load_matrix()
    return [
        f"{r.key} {e}:{k}"
        for r in ROWS
        for (e, k), c in cells(r, scs).items()
        if not c["ids"] and not c["human"] and c["why"] == GAP
    ]


# ------------------------------------------------------------------ finding the ids


def load_matrix() -> list[dict]:
    return json.loads(MATRIX.read_text(encoding="utf-8"))["scenarios"]


def cell_ids(row: Row, entry: str, kind: str, scs: list[dict]) -> list[str]:
    """The scenario ids that prove one cell: found by rule in matrix.json, never typed."""
    by_id = {s["id"] for s in scs}
    ids: list[str] = list(row.fixed_entry.get(f"{entry}:{kind}", ()))
    rule: Rule = getattr(row, kind)
    names = ENTRY_NAMES[entry]
    if kind == "works":
        ids += [f"J-{j}-{n}" for j in rule.journeys for n in names]
        ids += [f"EO-{n}-{op}" for op in rule.ops for n in names]
    elif kind == "resume":
        ids += [f"J-{j}-{n}" for j in rule.journeys for n in names]
    pw_failures = {"works": ("none",), "wrong": WRONG, "resume": STOP}[kind]
    if rule.ops or rule.data:
        for s in scs:
            a = s["axes"] if s["group"] == "PW" else None
            if not a or a["entry"] not in names or a["failure"] not in pw_failures:
                continue
            if (not rule.ops or a["operation"] in rule.ops) and (
                not rule.data or a["data"] in rule.data
            ):
                ids.append(s["id"])
    return [i for i in dict.fromkeys(ids) if i in by_id]


def cells(row: Row, scs: list[dict]) -> dict[tuple[str, str], dict]:
    """`{(entry, kind): {ids, human, why}}` for one row."""
    out = {}
    for e in ENTRIES:
        for k in KINDS:
            key = f"{e}:{k}"
            ids = cell_ids(row, e, k, scs)
            out[(e, k)] = {
                "ids": ids,
                "human": row.human.get(key),
                "why": row.why.get(key)
                or row.why_entry.get(e)
                or (SHARED_UI if e == "ui" and k != "works" else GAP),
            }
    return out


def problems(scs: list[dict] | None = None) -> list[str]:
    """What is wrong with the spec: an empty cell without a reason, an id that does not exist,
    a human step without expected result, too many rows. Empty list = fine."""
    scs = scs if scs is not None else load_matrix()
    by_id = {s["id"] for s in scs}
    bad: list[str] = []
    if len(ROWS) > MAX_ROWS:
        bad.append(f"{len(ROWS)} rows (at most {MAX_ROWS})")
    keys = [r.key for r in ROWS]
    if len(keys) != len(set(keys)):
        bad.append("duplicate row keys")
    for row in ROWS:
        for key, ids in row.fixed_entry.items():
            bad += [f"{row.key} {key}: no scenario {i}" for i in ids if i not in by_id]
        for key in {*row.human, *row.why}:
            if key.split(":")[0] not in ENTRIES or key.split(":")[1] not in KINDS:
                bad.append(f"{row.key}: bad cell key {key}")
        for (e, k), c in cells(row, scs).items():
            if c["human"] and not (c["human"].steps.strip() and c["human"].expect.strip()):
                bad.append(f"{row.key} {e}:{k}: human step without steps or expected result")
    return bad


# ------------------------------------------------------------------ rendering


def _worst(states: list[str]) -> str:
    for s in ("FAIL", "BLOCKED"):
        if s in states:
            return s
    if "PASS" in states:
        return "PASS" if all(s == "PASS" for s in states) else "PASS (partly)"
    return states[0] if states else "not run"


def render(results: dict | None = None, title: str = "QA checklist matrix") -> str:
    """The matrix as Markdown. With a `results.json` document each automated cell shows its state."""
    scs = load_matrix()
    state = {r["id"]: r["state"] for r in results["rows"]} if results else {}
    head = ["Researcher does"] + [
        f"{ENTRY_TITLE[e]} {KIND_TITLE[k]}" for e in ENTRIES for k in KINDS
    ]
    lines = [
        f"# {title}", "",
        ("Generated by `python qa/checklist_gen.py`; do not edit. Rows are what a researcher does; "
         "columns are the entry point (CLI, dashboard, MCP) and what is asked of it: it works, it "
         "gets wrong input, it is stopped and resumed. A cell is: automated (`A<n>` = n scenarios, "
         "listed below; in a filled report the worst state), human (`H<n>`, open box below) or empty "
         "with a reason (`-<n>`)."), "",
        "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
    ]  # fmt: skip
    notes: list[str] = []
    humans: list[str] = []
    n_h = n_w = 0
    for row in ROWS:
        cs = cells(row, scs)
        cols = []
        for e in ENTRIES:
            for k in KINDS:
                c = cs[(e, k)]
                parts = []
                if c["ids"]:
                    if results:
                        sts = [state.get(i, "not run") for i in c["ids"]]
                        parts.append(f"{_worst(sts)} ({sum(s == 'PASS' for s in sts)}/{len(sts)})")
                    else:
                        parts.append(f"A{len(c['ids'])}")
                if c["human"]:
                    n_h += 1
                    parts.append(f"[ ] H{n_h}")
                    humans.append(
                        f"- [ ] **H{n_h}** {row.title} - {ENTRY_TITLE[e]}, {KIND_TITLE[k]}\n"
                        f"  - Steps: {c['human'].steps}\n  - Expected: {c['human'].expect}"
                    )
                if not parts:
                    n_w += 1
                    parts.append(f"-{n_w}")
                    notes.append(
                        f"- **-{n_w}** {row.title} - {ENTRY_TITLE[e]}, {KIND_TITLE[k]}: {c['why']}"
                    )
                cols.append(" ".join(parts))
        lines.append(f"| {row.title} | " + " | ".join(cols) + " |")
    lines += ["", "## Scenarios behind each row", ""]
    for row in ROWS:
        cs = cells(row, scs)
        for e in ENTRIES:
            for k in KINDS:
                ids = cs[(e, k)]["ids"]
                if ids:
                    shown = ", ".join(
                        f"{i}{' ' + state.get(i, 'not run') if results else ''}" for i in ids
                    )
                    lines.append(f"- **{row.title}** / {ENTRY_TITLE[e]} {KIND_TITLE[k]}: {shown}")
    gap_list = gaps(scs)
    lines += ["", f"Gaps (nothing proves the cell yet): **{len(gap_list)}**.", ""]
    lines += ["", "## Human steps", ""] + (humans or ["(none)"])
    lines += ["", "## Empty cells and why", ""] + (notes or ["(none)"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="write qa/checklist.md")
    ap.add_argument("--check", action="store_true", help="exit 1 when qa/checklist.md is stale")
    ap.add_argument("--fill", type=Path, help="a results.json: mark every automated cell")
    ap.add_argument("--out", type=Path, help="with --fill: where to write")
    args = ap.parse_args(argv)
    bad = problems()
    if bad:
        print("checklist spec problems:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    if args.fill:
        doc = json.loads(args.fill.read_text(encoding="utf-8"))
        text = render(doc, f"QA checklist - DLNet {doc['run']['product_version']}")
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    text = render()
    if args.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(
                "qa/checklist.md is stale: run `python qa/checklist_gen.py --write`",
                file=sys.stderr,
            )
            return 1
        return 0
    if args.write:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry
    sys.exit(main())
