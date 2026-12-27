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
    "BUG-060": (
        "reason",
        "the SVM comparison of a benchmark needs a finished benchmark with its stored splits; the regression suite checks the numbers, a user sees no wrong output without them",
    ),
    "BUG-061": (
        "reason",
        "ranking of models on different splits is arithmetic over stored results; only the regression suite can see it",
    ),
    "BUG-062": (
        "reason",
        "needs a benchmark followed by a changed data file and a rerun with a stored fingerprint; unit test only",
    ),
    "BUG-063": (
        "reason",
        "needs a failed benchmark or study and its immediate rerun; the failure has to be made by a fault injection in the unit test",
    ),
    "BUG-064": (
        "reason",
        "needs a novelty reference database with an identical network; the regression test builds it, a black-box row would need the same fixture",
    ),
    "BUG-065": (
        "reason",
        "a printed next command that breaks at a space needs a path with a space in a printed hint; covered by the unit test of the printer",
    ),
    "BUG-066": (
        "reason",
        "the privacy filter of `dlnet pack` damages a pack only with secrets in specific files; the unit test plants them, a black-box row would plant private data in a report",
    ),
    "BUG-067": (
        "reason",
        "a client of the MCP server planting code and reading tokens is a security test with a hostile client; unit test only, never run against an installed product",
    ),
    "BUG-068": (
        "reason",
        "needs the dashboard and a run in a state the dashboard showed wrongly (job record versus run); unit test with the stored records",
    ),
    "BUG-069": (
        "reason",
        "needs MCP jobs and the dashboard of the same workspace; unit test with the job store",
    ),
    "BUG-070": (
        "reason",
        "`dlnet sweep` with weight decay 0: covered by the sweep rows of the matrix once the plan is built (see BUG-094 row)",
    ),
    "BUG-071": (
        "reason",
        "needs two designs in one run folder and the stored weights of the first; unit test with fixed scores",
    ),
    "BUG-072": (
        "reason",
        "two servers on one workspace start the same trial needs a race between two processes; unit test with the lock",
    ),
    "BUG-073": (
        "reason",
        "MATLAB 7.3 files and cubes with NaN need such a file, which the QA data makers do not write; unit test with a generated file",
    ),
    "BUG-074": (
        "reason",
        "data nobody can learn from (constant, one class) ends in a message: covered by the one-line-message rows of BUG-090; the case itself needs per-plugin files, unit test",
    ),
    "BUG-075": (
        "reason",
        "accented or spaced file names in the git functions of a project: the BUG-087 row covers the names through design and project new",
    ),
    "BUG-076": (
        "reason",
        "conflict resolution with the wrong side needs a merge conflict made by hand in a project; unit test with fixed files",
    ),
    "BUG-077": (
        "reason",
        "the Git page of the dashboard committing unticked files needs a browser drive of that page; unit test of the endpoint",
    ),
    "BUG-078": (
        "reason",
        "needs a Google Colab session; never reachable from the QA containers",
    ),
    "BUG-079": (
        "reason",
        "printed commands in a folder with spaces and accents: the BUG-087 row covers the folder names",
    ),
    "BUG-080": (
        "reason",
        "two experiments with the same ID needs two parallel `exp start` calls; unit test with the lock",
    ),
    "BUG-081": (
        "reason",
        "a piped `dlnet exp` command inside its worktree needs a worktree and a pipe; unit test",
    ),
    "BUG-082": (
        "reason",
        "a chat after its first stopped turn needs a real or scripted AI agent; unit test with the scripted agent",
    ),
    "BUG-083": (
        "reason",
        "MLflow 3 on another machine needs a real MLflow server; the fake server of the QA accepts anything",
    ),
    "BUG-084": (
        "reason",
        "chat messages lost to a line separator and a model given to the wrong agent need an agent; unit test",
    ),
    "BUG-085": (
        "reason",
        "`dlnet gan` ranking untrained networks and bad input for gan and unfold: covered by the GAN and unfold rows of the matrix; the ranking itself is a unit test",
    ),
    "BUG-086": (
        "reason",
        "`dlnet example run` of an opened example: covered by the example rows of the matrix (EX group)",
    ),
    "BUG-087": ("new", "RB-BUG-087"),
    "BUG-088": (
        "reason",
        "two plots that no real result could feed need a result of that shape; unit test with the plot data",
    ),
    "BUG-089": ("new", "RB-BUG-089"),
    "BUG-090": ("new", "RB-BUG-090"),
    "BUG-091": (
        "reason",
        "names, silences and old numbers are many small messages; unit tests (the matrix rows read the messages)",
    ),
    "BUG-092": ("new", "RB-BUG-092"),
    "BUG-093": ("new", "RB-BUG-093"),
    "BUG-094": ("new", "RB-BUG-094"),
    "BUG-095": ("new", "RB-BUG-095"),
    "BUG-096": ("new", "RB-BUG-096"),
    "BUG-097": ("new", "RB-BUG-097"),
    "BUG-098": (
        "reason",
        "sandboxed MCP package execution requires a crafted client-writable package; unit test in test_regression.py",
    ),
    "BUG-099": (
        "reason",
        "sandboxed MCP example run with client-modified code; unit test in test_regression.py",
    ),
    "BUG-100": (
        "reason",
        "sandboxed MCP pack build on client-writable folder; unit test in test_regression.py",
    ),
    "BUG-101": (
        "reason",
        "sandboxed MCP benchmark against client-writable package; unit test in test_regression.py",
    ),
    "BUG-102": (
        "reason",
        "UI PUT /files/data/../models/ dotdot escape; unit test in test_regression.py",
    ),
    "BUG-103": (
        "reason",
        "gan_data train-only min/max scaling; unit test in test_regression.py",
    ),
    "BUG-104": (
        "reason",
        "NaN model evaluation and objectives ranking; unit test in test_regression.py",
    ),
    "BUG-105": (
        "reason",
        "array_data._finish multilabel and multi-output regression; unit test in test_regression.py",
    ),
    "BUG-106": (
        "reason",
        "array_data.build_forecast core.spread scaling; unit test in test_regression.py",
    ),
    "BUG-107": (
        "reason",
        "datacard.image_card class count check on CV subsample; unit test in test_regression.py",
    ),
    "BUG-108": (
        "reason",
        "profile.twonn_intrinsic_dim on n_train < 3; unit test in test_regression.py",
    ),
    "BUG-109": (
        "reason",
        "sampling_noise for auroc/f1_macro and compare_diffusion alignment; unit test in test_regression.py",
    ),
    "BUG-110": (
        "reason",
        "inference.prepare_input graph feature count validation; unit test in test_regression.py",
    ),
    "BUG-111": (
        "reason",
        "pack_verify scrubbed benchmark name containing <user>; unit test in test_regression.py",
    ),
    "BUG-112": (
        "reason",
        "pack.find_files renamed fallback and subdirectory data search; unit test in test_regression.py",
    ),
    "BUG-113": (
        "reason",
        "pack_private JSON-escaped Windows path scrubbing; unit test in test_regression.py",
    ),
    "BUG-114": (
        "reason",
        "pack_cli ServiceError on non-zip/non-pack inputs; unit test in test_regression.py",
    ),
    "BUG-115": (
        "reason",
        "benchmark_wrapper._arguments keyword passing for --model-arg; unit test in test_regression.py",
    ),
    "BUG-116": (
        "reason",
        "sweep read-only advance=False, local_slots sizing, and deleted trial handling; unit test in test_regression.py",
    ),
    "BUG-117": (
        "reason",
        "gpuenv.setup rebuild on missing/dangling bin/python; unit test in test_regression.py",
    ),
    "BUG-118": (
        "reason",
        "envsetup.setup marker written only after GPU and matmul verification; unit test in test_regression.py",
    ),
    "BUG-119": (
        "reason",
        "concurrency locks and unique temp filenames in ui_state, ui_mcp, novelty, and tool_plan; unit test in test_regression.py",
    ),
    "BUG-120": (
        "reason",
        "mcp_clients Codex TOML comment/subtable handling and 0600 temp files; unit test in test_regression.py",
    ),
    "BUG-121": (
        "reason",
        "TensorLoRALinear device and dtype preservation on init and merge; unit test in test_regression.py",
    ),
    "BUG-122": (
        "reason",
        "ops_pyg._masked_softmax float16 AMP overflow fix; unit test in test_regression.py",
    ),
    "BUG-123": (
        "reason",
        "paper_import static rpow support; unit test in test_regression.py",
    ),
    "BUG-124": (
        "reason",
        "SDTABlock c/scales validation and SGFormer zero-norm clamping; unit test in test_regression.py",
    ),
    "BUG-125": (
        "reason",
        "paper_import.draft YAML quoting and OFFICIAL_MODEL_PY stub_modules/method/sys.modules; unit test in test_regression.py",
    ),
    "BUG-058": ("rows", ["S8"]),
}

# bugs that have no `qa/reports/<v>/bugs/BUG-NNN.md` yet (found after the last report was written)
TITLES: dict[str, str] = {
    "BUG-056": "`dlnet mcp register claude` with CLAUDE_CONFIG_DIR set wrote ~/.claude.json, a file Claude Code does not read there",
}
