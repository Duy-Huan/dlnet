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
    "BUG-126": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/search.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-127": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/core.py, dlnet/search.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-128": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/search.py, dlnet/hparams.py, dlnet/export.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-129": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/search.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-130": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/core.py, dlnet/plugins/tabular.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-131": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/design_run.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-132": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/advisor.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-133": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/design_run.py, dlnet/search.py, dlnet/plan.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-134": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/core.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-135": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plan.py, dlnet/design_run.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-136": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/plugins/forecasting.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-137": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/gan_data.py, dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-138": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/__init__.py, dlnet/plugins/arrays.py, dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-139": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/hsi_sr_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-140": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/plugins/arrays.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-141": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/arrays.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-142": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-143": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/core.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-144": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/core.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-145": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-146": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-147": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/hsi.py, dlnet/hsi_data.py, dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-148": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-149": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py, dlnet/gan_data.py, dlnet/hsi_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-150": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/__init__.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-151": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/hsi.py, dlnet/plugins/forecasting.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-152": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-153": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/problem_spec.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-154": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/plugins/grouped.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-155": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/landing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-156": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/verdict.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-157": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-158": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/sweep.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-159": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/sweep.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-160": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/colab_runner.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-161": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/landing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-162": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-163": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-164": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials_cli.py, dlnet/sweep_cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-165": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/core.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-166": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-167": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/service.py, dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-168": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/agents.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-169": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mlflow_cli.py, dlnet/service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-170": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp_service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-171": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/lifecycle.py, dlnet/exp/verdict.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-172": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/sweep_cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-173": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/agents.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-174": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-175": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/exp/landing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-176": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/trials.py, dlnet/sweep.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-177": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_lab.py, dlnet/pack.py, dlnet/study_motifs.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-178": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/study.py, dlnet/benchmark_model.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-179": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/study.py, dlnet/benchmark.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-180": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack.py, dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-181": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_private.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-182": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/benchmark_model.py, dlnet/benchmark.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-183": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-184": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/benchmark.py, dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-185": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/study_stats.py, dlnet/benchmark_stats.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-186": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-187": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-188": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-189": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack.py, dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-190": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_private.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-191": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/pack_private.py, dlnet/pack.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-192": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/benchmark_wrapper.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-193": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/study.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-194": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/stats.py, dlnet/study_stats.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-195": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/benchmark_stats.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-196": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/study_motifs.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-197": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/novelty_form.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-198": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/benchmark_wrapper.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-199": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/unmixing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-200": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/graph.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-201": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/static.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-202": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/unmixing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-203": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_static.py, dlnet/paper/package.py, dlnet/paper/card.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-204": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/diagram.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-205": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/graph.py, dlnet/zoo/core.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-206": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/tracing.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-207": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper/official.py, dlnet/paper/package.py, dlnet/paper_import/card.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-208": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_paper.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-209": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/transform.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-210": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/static.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-211": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/latex.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-212": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/plot/diagnostics.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-213": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/io.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-214": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/transform.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-215": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/paper_import/graph.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-216": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/vendor/ops.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-217": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/toolbox/hsi/detect.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-218": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/branch.py, dlnet/gitops/worktrees.py, dlnet/projects_service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-219": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/repo.py, dlnet/projects_service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-220": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/commit.py, dlnet/projects_service.py, dlnet/project/check.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-221": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/project/runinfo.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-222": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/resolve.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-223": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_example.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-224": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/commit.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-225": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/versions.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-226": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/check.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-227": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/project/promote.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-228": (
        "reason",
        "found by the 2.19.1 bug hunt in examples/prepare_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-229": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/repo.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-230": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/resolve.py, dlnet/projects_service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-231": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/branch.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-232": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/notebook/sync.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-233": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/notebook/catalog.py, dlnet/mcp_tools_example.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-234": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/project/skeleton.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-235": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/project/check.py, dlnet/project/skeleton.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-236": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/worktrees.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-237": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/skills/__init__.py, dlnet/skills_cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-238": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/projects_service.py, dlnet/gitops/repo.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-239": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/project/explog.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-240": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/notebook/open_project.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-241": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/project.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-242": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/core_blocks.py, dlnet/zoo/core.py, dlnet/zoo/families.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-243": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_tensorly.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-244": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_diffusion.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-245": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_graph.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-246": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_freq.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-247": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/tensor.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-248": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_v21.py, dlnet/zoo/ops_seq2.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-249": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_graph2.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-250": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_pyg.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-251": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_graph2.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-252": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/tensor_lora.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-253": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_v18.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-254": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_seq2.py, dlnet/zoo/ops_freq.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-255": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/core_blocks.py, dlnet/zoo/ops_graph.py, dlnet/zoo/ops_vec.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-256": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui/js/components.js, dlnet/ui/js/pages/examples.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-257": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui/js/pages/lab.js, dlnet/ui/js/pages/lab_sweeps.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-258": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/runner.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-259": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/runner.py, dlnet/chat/permissions.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-260": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/cli_schema.py, dlnet/ui/js/forms.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-261": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui/js/forms.js, dlnet/ui/js/pages/run.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-262": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui_app.py, dlnet/ui/js/pages/workspace.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-263": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ide.py, dlnet/ui_examples.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-264": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/start_flow.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-265": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ide.py, dlnet/ui/js/pages/editor.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-266": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/runner.py, dlnet/chat/usage.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-267": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/runner.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-268": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/store.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-269": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui_server.py, dlnet/ui_app.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-270": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui/js/forms.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-271": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui_app.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-272": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-273": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui/js/pages/toolbox.js; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-274": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_example.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-275": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_example.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-276": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_example.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-277": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/notebook/catalog.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-278": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-279": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-280": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/export.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-281": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/design_run.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-282": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-283": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/standalone.py, dlnet/cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-284": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/design_run.py, dlnet/plugins/hsi_sr.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-285": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gan_run.py, dlnet/unfold_run.py, dlnet/errors.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-286": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-287": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gan_run.py, dlnet/gan_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-288": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gan_run.py, dlnet/unfold_run.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-289": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/unfold_run.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-290": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/design_run.py, dlnet/array_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-291": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/objectives.py, dlnet/design_run.py, dlnet/export.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-292": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/report.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-293": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/inference.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-294": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_cnn.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-295": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_cnn.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-296": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_next_mobile.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-297": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_basic.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-298": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_cnn.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-299": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_hsi.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-300": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_hsisr_transformer.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-301": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/zoo/ops_next.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-302": (
        "reason",
        "found by the 2.19.1 bug hunt in packaging/npm/bin/dlnet-mcp.js, dlnet/cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-303": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/selfmanage.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-304": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/envsetup.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-305": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ports.py, dlnet/ui_server.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-306": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/cli.py, dlnet/doctor.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-307": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-308": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/latex.py, dlnet/notebook/baselines.py, dlnet/standalone.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-309": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/cli.py, dlnet/cli_util.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-310": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gpuenv.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-311": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/skills/dlnet-hsi-super-resolution/SKILL.md, dlnet/skills/dlnet-pick-data-and-plugin/SKILL.md; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-312": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/cli_tools.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-313": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/selfmanage.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-314": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/selfmanage.py, dlnet/selfmanage_cli.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-315": (
        "reason",
        "found by the 2.19.1 bug hunt in packaging/container/dlnet.container, packaging/container/dlnet-ide.container; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-316": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/envsetup.py, dlnet/selfmanage.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-317": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/netutil.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-318": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/hsi_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-319": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/standalone.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-320": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ide.py, dlnet/ui_app.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-321": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_lab.py, dlnet/mcp_schema.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-322": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/mcp_tools_lab.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-324": (
        "reason",
        "found by the 2.19.2 merge-review hunt in dlnet/envsetup.py, dlnet/pack_verify.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-323": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/gitops/repo.py, dlnet/exp/mergetree.py, dlnet/project/runinfo.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-325": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/service.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-326": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/ui_examples.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-327": (
        "reason",
        "found by the 2.19.1 bug hunt in dlnet/chat/runner.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-328": (
        "reason",
        "one pair of trials in 65536 of the same second; no row can provoke it, unit test in test_regression.py",
    ),
    "BUG-329": (
        "reason",
        "the numbers of one GPU design on Pavia University decide it; no row on the installed product can repeat them, unit test in test_regression.py",
    ),
    "BUG-330": (
        "reason",
        "found by the review of 2.19.2 in dlnet/benchmark_stats.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-331": (
        "reason",
        "found by the review of 2.19.2 in dlnet/hsi_data.py; no row on the installed product counts the classes of the split yet, unit test in test_regression.py",
    ),
    "BUG-332": (
        "reason",
        "found by the survey of 2.19.2 in dlnet/plugins; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-333": (
        "reason",
        "needs a scene with invalid values (KSC, 57 MB, is not in the repository); unit test on a synthetic scene in test_regression.py",
    ),
    "BUG-334": (
        "reason",
        "found by the survey of 2.19.2 in dlnet/plugins/tabular.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-335": (
        "reason",
        "found while BUG-331 was fixed, in dlnet/hsi_data.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-336": (
        "reason",
        "needs a scene with wrapped negative numbers (KSC, 57 MB, is not in the repository); unit test on a synthetic scene in test_regression.py",
    ),
    "BUG-337": (
        "reason",
        "the time of the stages before the search on the installed product varies with the machine; the unit test in test_regression.py counts the operations",
    ),
    "BUG-338": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-339": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-340": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-341": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-342": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-343": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-344": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-345": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-346": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-347": (
        "reason",
        "the time of the references on the installed product varies with the machine; the unit test in test_regression.py checks that the fits overlap",
    ),
    "BUG-348": (
        "reason",
        "found by the coverage run before 2.21.0 in dlnet/importers/tables.py; no row on the installed product covers it yet, unit test in test_regression.py",
    ),
    "BUG-349": (
        "reason",
        "the scores of the installed product cannot be compared with a known value on any scene; unit tests against the region in one piece in test_regression.py",
    ),
    "BUG-350": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-351": (
        "reason",
        "needs a CUDA GPU, which the machines of the matrix do not have; unit test with a kernel on another device in test_regression.py",
    ),
    "BUG-352": (
        "reason",
        "in the training script of the hsi-sr project template; no row on the installed product trains it with a motion blur, unit test in test_regression.py",
    ),
    "BUG-353": (
        "reason",
        "needs a CUDA GPU, which the machines of the matrix do not have; the unit test in test_regression.py uses a network whose first step is slow",
    ),
    "BUG-354": (
        "reason",
        "what a figure looks like at its edge; the rows check that a figure is written, not where its text ends, unit test in test_regression.py",
    ),
    "BUG-357": (
        "reason",
        "a fusion design of a cube with 200 bands takes minutes on the machines of the matrix; unit tests in test_regression.py",
    ),
    "BUG-360": (
        "reason",
        "needs a file in the layout MATLAB 7.3 writes, which the rows do not make; unit tests in test_regression.py",
    ),
    "BUG-361": (
        "reason",
        "needs a finished benchmark whose trainings are deleted, minutes on the machines of the matrix; unit tests in test_regression.py",
    ),
    "BUG-362": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-363": (
        "reason",
        "needs a run whose finalists differ on every sample and have one training, which no row makes on purpose; unit test in test_regression.py",
    ),
    "BUG-364": (
        "reason",
        "a page of the dashboard; the page logic runs in a browser, which no row on the installed product starts, unit test in test_regression.py",
    ),
    "BUG-365": (
        "reason",
        "one warning inside the report of the gate, which no row reads; unit test in test_regression.py",
    ),
    "BUG-366": (
        "reason",
        "needs a baseline that was finished on dev and not merged, which no row leaves behind; unit test in test_regression.py",
    ),
    "BUG-058": ("rows", ["S8"]),
}

# bugs that have no `qa/reports/<v>/bugs/BUG-NNN.md` yet (found after the last report was written)
TITLES: dict[str, str] = {
    "BUG-056": "`dlnet mcp register claude` with CLAUDE_CONFIG_DIR set wrote ~/.claude.json, a file Claude Code does not read there",
}
