"""Titles, covered flows and timeouts of the journeys J1..J11 (what `scenarios.py` needs; the steps
themselves are in `support/journey.py`, which runs inside the installed product and so cannot be imported
by the generator without torch-free care)."""

TITLES = {
    "J1": "first use: install, doctor, quickstart on sample data, design, Results",
    "J2": "HSI PhD lab: example open, data, design, multi-seed compare, figure, vendor add, git init, clone, run with python -I without DLNet",
    "J3": "long train and resume: trial, SIGKILL, resume, results match",
    "J4": "sweep and report, dlnet latex, the paper table",
    "J5": "an AI agent drives DLNet over MCP (needs a signed-in AI CLI)",
    "J6": "update: a workspace of the old version, dlnet update, reopen the old run, continue training",
    "J7": "uninstall, reinstall, the workspace stays intact",
    "J8": "project and git: project new, commit, experiment worktree, project check",
    "J9": "MLflow: mlflow set, trials record epochs, params and artifacts; server lost mid-run, mlflow sync completes it",
    "J10": "experiment cycle: start two experiments, validate (a tie is blocked), merge the better one into main, close the tie",
    "J11": "next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, doctor clean, a busy port names its holder",
}
COVERS = {
    "J1": [
        "cli:doctor",
        "cli:design",
        "mcp:tool:dlnet_doctor",
        "mcp:tool:dlnet_design",
        "lifecycle:first-run",
    ],
    "J2": ["cli:example", "cli:design", "cli:plot", "cli:vendor", "cli:git", "plugin:hsi"],
    "J3": ["cli:trials", "mcp:tool:dlnet_trial_control", "mcp:tool:dlnet_train"],
    "J4": ["cli:sweep", "cli:latex", "cli:trials"],
    "J5": ["mcp:transport:stdio", "cli:mcp:action", "mcp:tool:dlnet_doctor"],
    "J6": ["lifecycle:update", "lifecycle:upgrade-workspace", "cli:update"],
    "J7": ["lifecycle:uninstall", "lifecycle:reinstall", "cli:uninstall"],
    "J8": ["cli:project", "cli:git", "cli:worktree"],
    "J9": ["cli:mlflow", "mcp:tool:dlnet_mlflow", "cli:mlflow:--uri", "cli:trials"],
    "J10": ["cli:exp", "mcp:tool:dlnet_experiment"],
    "J11": ["cli:ui", "cli:serve", "cli:doctor", "cli:ui:--port", "cli:serve:--port"],
}
TIMEOUT = {
    "J1": 900,
    "J2": 1500,
    "J3": 1500,
    "J4": 1800,
    "J5": 1500,
    "J6": 1500,
    "J7": 1800,
    "J8": 600,
    "J9": 1500,
    "J10": 1800,
    "J11": 600,
}
