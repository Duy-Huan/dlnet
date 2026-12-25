"""The error catalog: an id, a cause and a next step for every error a person can hit.

One table serves the three front ends. `CliError` (command line) and `ServiceError` (MCP tools and
dashboard) take an `error_id`; the CLI prints the next step under the message, an MCP tool error
carries it in its text and the dashboard API returns it as `error_id` and `next`.
tests/test_error_catalog.py fails when a raise site names an id that is missing here, when an entry
has no next step, or when an entry is never raised.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    cause: str
    next: str


CATALOG: dict[str, Entry] = {
    "E-MLFLOW-UNREACHABLE": Entry(
        "The MLflow server did not answer within 3 seconds, or answered with an error.",
        "Check the address with `dlnet mlflow status`; training is not affected, and "
        "`dlnet mlflow sync` records the runs once the server is back.",
    ),
    "E-MLFLOW-AUTH": Entry(
        "The MLflow server refused the token or the user name and password.",
        "Set them again with `dlnet mlflow set --token ...` (or --username and --password).",
    ),
    "E-PLUGIN-UNKNOWN": Entry(
        "The --plugin name is not one of the installed data plugins.",
        "Use --plugin auto, or one of the names listed in the message.",
    ),
    "E-DATA-MISSING": Entry(
        "The file given with --data does not exist.",
        "Check the path (relative to the current folder), or run `dlnet start` to try a built-in sample.",
    ),
    "E-DATA-TYPE": Entry(
        "The data file has an extension DLNet cannot read.",
        "Convert it to .csv, .npz, .npy or .mat (see doc/user-guide.md, data formats).",
    ),
    "E-TARGET-MISSING": Entry(
        "A CSV needs to know which column holds the label.",
        "Add --target <column>; the message lists the columns (the label is usually the last one).",
    ),
    "E-TARGET-UNKNOWN": Entry(
        "The --target name is not a column of the CSV.",
        "Pick one of the columns listed in the message; names are case-sensitive.",
    ),
    "E-CSV-UNREADABLE": Entry(
        "The CSV could not be parsed.",
        "Check that it has a header row and the same number of fields on every line.",
    ),
    "E-BUDGET-BAD": Entry(
        "The budget is not a time or an epoch count DLNet understands.",
        "Write it as 90s, 5m, 2h, 1h30m, or 400ep for a number of training epochs.",
    ),
    "E-BUDGET-ZERO": Entry(
        "A budget of zero leaves no time to train anything.",
        "Give a budget above zero, for example --budget 5m.",
    ),
    "E-BUDGET-LIMIT": Entry(
        "The server was started with a ceiling on the budget of one run.",
        "Ask for a shorter budget, or restart `dlnet serve` with a larger --max-budget.",
    ),
    "E-DEVICE-BAD": Entry(
        "The requested --device is not available on this machine.",
        "Use --device auto or cpu, or run `dlnet doctor` to see which accelerators torch can use.",
    ),
    "E-DATA-UNUSABLE": Entry(
        "The file was read but cannot be used for training (too few rows, no usable label).",
        "Fix the data as the message says; about 30 labelled samples are the minimum for a split.",
    ),
    "E-NO-CANDIDATE-LIMITS": Entry(
        "No network survived generation, or all were over the size limits.",
        "Loosen --max-params / --max-flops / --max-vram, or raise --per-family / --zoo.",
    ),
    "E-ALL-FAILED": Entry(
        "Every candidate failed or diverged during training.",
        "Check the data (scaling, label column) and read the [search] lines above for the cause.",
    ),
    "E-BUDGET-EXHAUSTED": Entry(
        "The budget ended before one candidate finished training, so there is no Top-1.",
        "Raise --budget as the message suggests, or lower --zoo / --per-family / --seeds.",
    ),
    "E-PAPER-NO-CARD": Entry(
        "`dlnet paper` was called without a card file.",
        "Pass one or more .yaml/.json cards, for example `dlnet paper check card.yaml`.",
    ),
    "E-NO-LEADERBOARD": Entry(
        "The folder has no leaderboard.json, so it is not a finished design run.",
        "Run `dlnet design ... --out <folder>` first, or point --out at a finished run.",
    ),
    "E-FILE-MISSING": Entry(
        "A file or folder named on the command line (a dataset, a card, a config) does not exist.",
        "Check the path (relative to the current folder) and the spelling.",
    ),
    "E-DISK-WRITE": Entry(
        "DLNet could not write its output (the disk is full, the folder is read-only or not yours).",
        "Free space or choose another --out folder; nothing half-written is left behind.",
    ),
    "E-DATA-EMPTY": Entry(
        "The data file has a header but no rows.",
        "Add rows to the file, or point --data at the right file.",
    ),
    "E-ADVISOR-UNKNOWN": Entry(
        "--advisor names a preset that does not exist.",
        "Use one of the presets listed in the message, or give your own command with --advisor-cmd.",
    ),
    "E-PAPER-OPTION": Entry(
        "A `dlnet paper` action was called without an option it needs.",
        "Add the option named in the message (see `dlnet paper --help`).",
    ),
    "E-OPTION-VALUE": Entry(
        "An option has a value of the wrong form or outside its range.",
        "Use the form the message shows (see `dlnet <command> --help` for the option).",
    ),
    "E-OUT-NOT-EMPTY": Entry(
        "--out points at a folder that has other files and is not a DLNet output, so nothing was written there.",
        "Pick an empty or new folder for --out; nothing in the old one was deleted.",
    ),
    "E-GAN-SIZE": Entry(
        "No generator architecture fits the image size of the data.",
        "Resize the images to a power of two between 8 and 128 pixels per side.",
    ),
    "E-PAPER-NEEDS-YAML": Entry(
        "A YAML paper card needs PyYAML and it is not installed.",
        "Run `pip install pyyaml`, or write the card as .json.",
    ),
    "E-PAPER-OFFICIAL-ROOT": Entry(
        "--official-root is not a checkout of the authors' repository at the pinned commit.",
        "Clone the repository named in the message, check out that commit and pass its folder.",
    ),
    "E-PLUGIN-UNDETECTED": Entry(
        "No data plugin recognises the file, so DLNet cannot tell what kind of data it is.",
        "Pass --plugin with one of the names in the message (`dlnet plugins` lists them), or fix the array names.",
    ),
    "E-DATA-SHAPE": Entry(
        "An array in the file has a shape the chosen plugin cannot use.",
        "Reshape the data as the message says (doc/user-guide.md, data formats).",
    ),
    "E-ARGS-INVALID": Entry(
        "A tool or form argument is missing, unknown or has the wrong form.",
        "Fix the argument as the message says; `dlnet_help` (MCP) and `dlnet <command> --help` list every option.",
    ),
    "E-NOT-FOUND": Entry(
        "The job, run, trial, sweep, client, prompt or resource named in the request does not exist.",
        "List what exists first (`dlnet_jobs`, `dlnet_files runs`, `dlnet trials list`, `dlnet sweep list`) and copy the id from there.",
    ),
    "E-PATH-REFUSED": Entry(
        "The path or name is outside the workspace, reserved for the service, private, or of the wrong kind (file versus folder).",
        "Use a path inside the workspace (`dlnet_files` lists it); jobs/, runs/, trials/, sweeps/ and chats/ are written by DLNet only.",
    ),
    "E-EXISTS": Entry(
        "Something with that name already exists and would be overwritten.",
        "Choose another name, or pass overwrite=true when replacing it is what you want.",
    ),
    "E-JOB-BUSY": Entry(
        "A job, trial or sweep is still running or queued for this item, or runs in another DLNet process.",
        "Wait for it to finish, or cancel/stop it first (`dlnet_cancel`, `dlnet trials stop`, `dlnet sweep cancel`).",
    ),
    "E-NETWORK-REFUSED": Entry(
        "Your network (the --model file) could not be built, or failed one forward and backward pass on a real batch of the data.",
        "Read the message: it names the line of your file and what to change. `dlnet benchmark --template KIND` prints a file that works; "
        "`dlnet benchmark check ...` repeats the check without training.",
    ),
    "E-PACKAGE-INVALID": Entry(
        "The folder is not a usable exported package: no config.yaml/train.py/weights/leaderboard, a failed manifest check, or an export from an older DLNet.",
        "Point at a `top<k>_<name>` folder of a finished design run; re-run `dlnet design` if the package is old or was edited.",
    ),
    "E-LIMIT": Entry(
        "The request is over a size, count or budget limit of this server.",
        "Send less (a smaller file, fewer epochs or trials), or raise the limit where the server is started (see doc/mcp-server.md).",
    ),
    "E-FETCH-REFUSED": Entry(
        "A download was refused or failed: downloads are off, the URL is not public https, or the transfer broke.",
        "Start the server with --allow-fetch for public https URLs, or upload the file yourself (dlnet_write / PUT /files).",
    ),
    "E-CLIENT-CONFIG": Entry(
        "An AI client's configuration file cannot be read or does not support this entry.",
        "Fix the file by hand as the message says (valid JSON/TOML, no comments); DLNet does not touch it until it parses.",
    ),
    "E-COLAB": Entry(
        "Google Colab cannot be used for this request: not installed, no session service, an unknown accelerator or not enough compute units.",
        "Run `dlnet colab status`; install google-colab-cli and log in, or train with --backend local.",
    ),
    "E-SERVER-STATE": Entry(
        "The server or dashboard is in a state that cannot do this (port busy, server stopped, container, no file manager, no job queue).",
        "Read the message: pick another port, start the server again, or do the step on the host computer.",
    ),
    "E-INPUT-INVALID": Entry(
        "The data file was read but its content does not fit what the chosen data type needs.",
        "Fix the data as the message says (shapes, NaN values, array names); doc/user-guide.md lists the formats.",
    ),
    "E-PROFILE-UNUSABLE": Entry(
        "The profile.json cannot be read or does not say which data plugin made it.",
        "Point `dlnet advise` at the folder of a finished `dlnet design` run (or its profile.json).",
    ),
    "E-TARGET-REQUIRED": Entry(
        "Tabular data needs a target column and none was given.",
        "Add --target <column>; for .npz arrays leave --plugin auto.",
    ),
    "E-GITOPS": Entry(
        "A git, GitHub, worktree, version, or project operation failed or was refused by a safety check.",
        "Read the message above; run `dlnet git status`, `dlnet project check`, or `dlnet github auth` to inspect the state.",
    ),
    "E-GIT-MISSING": Entry(
        "The command runs `git` and git is not installed (or not on PATH) on this machine.",
        "Install git (Fedora `sudo dnf install git`, Ubuntu `sudo apt install git`, Windows `winget install --id Git.Git -e`) and run the command again.",
    ),
    "E-CONFIRM": Entry(
        "An agent asked for something that changes main (`merge` or `close` of an experiment) and "
        "the user has not allowed that call yet. A request was written for the dashboard.",
        "Ask the user to allow the request on the Projects page of the dashboard (`dlnet ui`), then "
        "repeat the same call once; or run the chat turn at permission `full`.",
    ),
    "E-EXP": Entry(
        "An experiment worktree operation (`dlnet exp ...`) was refused or failed: the project is not a "
        "git research project, the base branch has uncommitted changes, the ID is taken, the worktree "
        "or branch is missing, something runs in the worktree, or a registry or lock file is busy.",
        "Read the message above; `dlnet exp list` and `dlnet exp status E012` show the state, "
        "`dlnet exp update E012` restores a worktree folder that was deleted by hand.",
    ),
    "E-SAMPLE-UNKNOWN": Entry(
        "The built-in sample name is not one the first run offers.",
        "Pick a sample from the list of the First run card (or `dlnet start --sample <name>`; "
        "`dlnet start --help` lists them).",
    ),
    "E-FIRST-RUN-BUSY": Entry(
        "A first run of this workspace is still queued or running (started in another tab, or before "
        "the page was reloaded).",
        "Open the job named in the message on the Jobs page, or wait for it to end; then run again.",
    ),
    "E-CHECKS-FAILED": Entry(
        "A health check of this computer failed, so the first run would not work.",
        "Read the fix next to each failed check on the First run card (the same as `dlnet doctor`), "
        "apply it and press Check again; warnings do not block.",
    ),
    "E-NOTEBOOK-EXTRA": Entry(
        "This notebook sync or execution step needs optional notebook packages (nbclient, nbformat, jupytext).",
        "Install them with `pip install nbclient nbformat jupytext`; the installed program (setup.exe, rpm, deb) cannot load them: use `dlnet run-script example.py` or the dashboard's Examples page.",
    ),
    "E-JUPYTER-MISSING": Entry(
        "`dlnet example open --jupyter` needs JupyterLab and it was not found on PATH or in this Python.",
        "Install it with `pip install jupyterlab` (or `pipx install jupyterlab`) so that `jupyter` is on PATH, and run the command again.",
    ),
}


def lookup(error_id: str) -> Entry:
    """The entry of `error_id`; a KeyError for an id that is not in the catalog (a typo)."""
    return CATALOG[error_id]


def describe(error_id: str) -> dict:
    """`{"id", "cause", "next"}`, ready for JSON (dashboard and MCP)."""
    e = lookup(error_id)
    return {"id": error_id, "cause": e.cause, "next": e.next}


def next_step(exc: BaseException) -> str:
    """` next: ... [E-ID]` for an exception that carries an `error_id`, else an empty string."""
    eid = getattr(exc, "error_id", None)
    return f"next: {lookup(eid).next} [{eid}]" if eid else ""
