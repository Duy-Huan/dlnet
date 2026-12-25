"""Which black-box check on the INSTALLED product answers each bug (read by `qa/regression_gen.py`).

A value is one of

    ("new", "<scenario id>")       a check written for this bug (qa/matrix/support/reg_checks.py)
    ("rows", ["<id>", ...])        rows that already exercise it: matrix scenario ids, stress rows
                                   (`S5`), `file:qa/scenarios/<ID>.md`, or `pw:<axis>=<value>` (every
                                   pairwise row with that value)
    ("reason", "<text>")           why there is none (a check would need a GPU, a real agent, a package
                                   built for another platform, or the bug lives in the dashboard's
                                   JavaScript); the unit test of the bug stays

`tests/test_qa_regression.py` fails for a BUG-NNN that has no entry here.
"""

SPEC: dict[str, tuple[str, object]] = {
    "BUG-001": ("rows", ["NET-update", "LC-rpm-update"]),
    "BUG-002": ("rows", ["file:qa/scenarios/MCP-002.md"]),
    "BUG-003": (
        "reason",
        "needs the bundled /opt/dlnet/_internal of the rpm and a child program that prints its environment; only the unit test (tests/test_regression.py) looks at LD_LIBRARY_PATH",
    ),
    "BUG-004": ("rows", ["EO-mcp-http-design"]),
    "BUG-005": ("rows", ["pw:failure=ctrl-c"]),
    "BUG-006": ("rows", ["pw:failure=nan-data"]),
    "BUG-007": ("rows", ["pw:failure=out-of-disk", "S6"]),
    "BUG-008": ("rows", ["DD-gan", "pw:failure=missing-file"]),
    "BUG-009": ("rows", ["pw:failure=bad-json"]),
    "BUG-010": (
        "reason",
        "not reproducible on the current code (needs an rpm built before the fix); the uninstall rows LC-*-uninstall run in fresh containers",
    ),
    "BUG-011": ("rows", ["pw:failure=empty-dataset", "pw:failure=cancel-midrun"]),
    "BUG-012": ("rows", ["CLIENT-claude", "CLIENT-codex"]),
    "BUG-013": (
        "reason",
        "a keyboard-focus defect of one field of the dashboard: the UI rows drive the page but do not type into this field; unit test only",
    ),
    "BUG-014": (
        "reason",
        "a dashboard message after pressing Run: covered by the UI journeys J-J1-ui only when the run name differs from its folder; unit test only",
    ),
    "BUG-015": ("rows", ["pw:failure=cancel-midrun", "pw:failure=sigterm-resume"]),
    "BUG-016": ("rows", ["S3", "MCP-http-token"]),
    "BUG-017": ("rows", ["S1", "S3"]),
    "BUG-018": ("rows", ["pw:failure=out-of-disk", "pw:failure=readonly-workspace", "S6"]),
    "BUG-019": ("rows", ["pw:failure=git-conflict"]),
    "BUG-020": ("rows", ["pw:failure=port-busy"]),
    "BUG-021": (
        "reason",
        "an install hint inside the code; checked by reading the messages of the CLI rows (CLI-*), no row asserts the package name",
    ),
    "BUG-022": (
        "reason",
        "reads the CUDA version of the NVIDIA driver: needs a GPU machine (the gpu stage)",
    ),
    "BUG-023": (
        "reason",
        "the wheel tags are a table; checked against PyPI by scripts/verify_torch_wheels.py, not by a row",
    ),
    "BUG-024": (
        "reason",
        "needs CUDA to build a network with a 5-D weight (the gpu stage runs a design on the GPU)",
    ),
    "BUG-025": ("rows", ["OPS-trials", "OPS-sweep"]),
    "BUG-026": ("rows", ["EO-cli-git-missing"]),
    "BUG-027": ("rows", ["RES-package"]),
    "BUG-028": ("rows", ["OPS-env", "NET-env-plan"]),
    "BUG-029": ("rows", ["RES-reproducible"]),
    "BUG-030": ("rows", ["EO-cli-git-commit"]),
    "BUG-031": ("rows", ["NET-update"]),
    "BUG-032": (
        "reason",
        "TabM with several targets: no row builds a multilabel table; unit test only",
    ),
    "BUG-033": ("new", "RB-BUG-033"),
    "BUG-034": (
        "reason",
        "needs `pip install -e .` of a project into the environment of the installed program and a second checkout on the path; the check would test pip, not DLNet; unit test only",
    ),
    "BUG-035": ("new", "RB-BUG-035"),
    "BUG-036": (
        "reason",
        "needs a chat with an agent CLI inside a project (the agent stage with --agent runs it for real); unit test only",
    ),
    "BUG-037": (
        "reason",
        "needs an agent process idle in a worktree while a merge gate runs (the agent stage); unit test only",
    ),
    "BUG-038": ("new", "RB-BUG-038"),
    "BUG-039": (
        "reason",
        "the Allow button needs a dashboard and an agent's refused merge in two workspaces; unit test only",
    ),
    "BUG-040": (
        "reason",
        "a loss weight of moe_ffn (a number inside training): no row compares it with the reference code; unit test closed form",
    ),
    "BUG-041": (
        "reason",
        "a layer compared with PyG's GCNConv: needs torch_geometric, which is not in the installed program; scripts/verify_audit.py does it in the dev image",
    ),
    "BUG-042": ("rows", ["RES2-breast-cancer"]),
    "BUG-043": (
        "reason",
        "needs an MLflow server and a trained project; the fake server of the QA (qa/matrix/support/fake_mlflow.py) accepts any name, so it cannot show this; unit test with the strict stand-in",
    ),
    "BUG-044": (
        "reason",
        "needs a real MLflow server that closes a run as KILLED; unit test with the stand-in",
    ),
    "BUG-045": ("rows", ["DD-tab-binary"]),
    "BUG-046": ("new", "RB-BUG-046"),
    "BUG-047": ("new", "RB-BUG-047"),
    "BUG-048": (
        "reason",
        "needs a design on a GPU where every child of a generation fails (Indian Pines, --dse all); unit test only",
    ),
    "BUG-049": ("new", "RB-BUG-049"),
    "BUG-050": (
        "reason",
        "needs a running program whose module is `<name>.cli` on the dashboard port; unit test only",
    ),
    "BUG-051": ("new", "RB-BUG-051"),
    "BUG-052": (
        "reason",
        "needs a block-split hyperspectral design with a 148-pixel validation part (long); unit test with the numbers of the report",
    ),
    "BUG-053": ("new", "RB-BUG-053"),
    "BUG-054": ("rows", ["NET-update"]),
    "BUG-055": ("new", "RB-BUG-055"),
    "BUG-056": ("rows", ["CLIENT-claude-config-dir"]),
    "BUG-057": ("new", "RB-BUG-057"),
    "BUG-059": ("rows", ["RB-BUG-053"]),
    "BUG-058": ("rows", ["S8"]),
}

# bugs that have no `qa/reports/<v>/bugs/BUG-NNN.md` yet (found after the last report was written)
TITLES: dict[str, str] = {
    "BUG-056": "`dlnet mcp register claude` with CLAUDE_CONFIG_DIR set wrote ~/.claude.json, a file Claude Code does not read there",
}
