"""Declarative side of the DLNet MCP server: tool definitions with JSON Schema 2020-12 input and
output schemas, the server instructions and the sample prompts. No behaviour lives here; the
handlers are in `mcp_tools.Service`.
"""

from __future__ import annotations

from .service import ServiceError

RESOURCE_FILES = {"report.md": "text/markdown", "leaderboard.md": "text/markdown", "model.py": "text/x-python",
    "architecture.svg": "image/svg+xml"}  # fmt: skip
DIAGRAM_LIMIT = 100_000  # characters of an SVG a tool returns
MAX_EPOCHS = 5000  # epochs one train / trial / sweep trial / epoch budget may ask for
S, I, B, N, O, A = (
    {"type": t} for t in ("string", "integer", "boolean", "number", "object", "array")
)
SR_OPTIONS = (
    "sr_split",
    "region_place",
    "test_region",
    "val_region",
    "sr_stride",
    "blur_sigma",
    "blur_size",
    "blur_sigma2",
    "blur_angle",
    "blur_length",
    "noise",
    "noise_sigma",
    "noise_snr",
    "valid_max",
    "keep_invalid",
    "msi_bands",
    "msi_response",
    "wavelengths",
    "msi_noise_snr",
    "sr_base",
)  # fmt: skip  - options of hsi_sr and image_restoration that go to the command line as they are
SR_SENSORS = (
    "ikonos3",
    "ikonos4",
    "worldview2",
    "worldview3",
)  # hsi_sr_data.SENSORS, without importing torch
DATA_ARGS = {
    "data": {**S, "description": "dataset file in the workspace, e.g. data/train.csv (.csv, .npz, .npy, .mat)"},
    "plugin": {**S, "description": "force a plugin: tabular | image | timeseries | hsi | hsi_sr | image_restoration | segmentation | graph | recsys "
               "(default: detected from the file)"},
    "target": {**S, "description": "tabular: name of the target column"},
    "task": {**S, "enum": ["auto", "classification", "regression", "multilabel", "fusion",
                               "denoising", "deblurring", "super_resolution"],
             "description": "default auto; fusion: hsi_sr with a simulated multispectral image as second input; denoising, "
             "deblurring, super_resolution: required by the plugin image_restoration"},
    "x_key": {**S, "description": "arrays (.npz): name of the inputs (default X)"},
    "y_key": {**S, "description": "arrays (.npz): name of the targets (default y)"},
    "gt": {**S, "description": "hyperspectral: ground-truth file (.mat / .npy) of the cube given as data"},
    "cube_key": {**S, "description": "hyperspectral: variable name of the cube in the .mat file"},
    "gt_key": {**S, "description": "hyperspectral: variable name of the ground truth in its file"},
    "patch": {**I, "description": "hyperspectral: spatial patch size (default 9)"},
    "pca": {**I, "description": "hyperspectral: PCA components kept (default 30; 0 = all bands)"},
    "split": {**S, "enum": ["auto", "disjoint", "pixel", "block"], "description": "hyperspectral: disjoint = every "
              "class in all parts and no shared input pixel (honest); pixel = random, as many papers do, "
              "optimistic when patch > 1; block = whole blocks (auto: disjoint when patch > 1, else pixel)"},
    "train_per_class": {**I, "description": "hyperspectral: training pixels of every class (split disjoint or pixel)"},
    "val_per_class": {**I, "description": "hyperspectral: validation pixels of every class (default: as train_per_class)"},
    "small_classes": {**S, "enum": ["keep-train", "drop"], "description": "hyperspectral, split disjoint: a class too "
                      "small for all three parts is only trained on, or left out"},
    "split_file": {**S, "description": "hyperspectral: .mat / .npz of the workspace with the maps train and test "
                   "(and val): class number per pixel, 0 = not used"},
    "scale": {**I, "description": "hsi_sr, image_restoration: upsampling factor (default 2)"},
    "sr_patch": {**I, "description": "hsi_sr, image_restoration: side of a (high-resolution) training patch, a multiple of scale (default 32)"},
    "degrade": {**S, "enum": ["bicubic", "gauss", "moffat", "airy", "sinc", "lorentzian2", "kolmogorov", "parabolic", "aniso-gauss", "motion"],
                "description": "hsi_sr, image_restoration: how the input is simulated (bicubic downscaling, or a blur with this kernel; deblurring needs a kernel)"},
    "sr_split": {**S, "enum": ["auto", "region", "cube", "tile"], "description": "hsi_sr: region = fixed test and validation regions "
                 "in each scene (default below 5 cubes), cube = whole cubes, tile = random tiles as before 2.20.0"},
    "region_place": {**I, "description": "hsi_sr: 0 to 3, where the default regions lie; another place checks that a result does not depend on it"},
    "test_region": {**S, "description": "hsi_sr: test region in pixels, 'row,col,height,width'"},
    "val_region": {**S, "description": "hsi_sr: validation region in pixels, 'row,col,height,width'"},
    "sr_stride": {**I, "description": "hsi_sr: distance between training patches, a multiple of scale (default half a patch with regions)"},
    "blur_sigma": {**N, "description": "hsi_sr: width of the blur kernel in pixels, as a Gaussian sigma (default scale / 2)"},
    "blur_size": {**I, "description": "hsi_sr: side of the kernel window, even for an even scale and odd for an odd one"},
    "blur_sigma2": {**N, "description": "hsi_sr, degrade aniso-gauss: sigma across the main direction"},
    "blur_angle": {**N, "description": "degrade aniso-gauss or motion: main direction in degrees (default 45)"},
    "blur_length": {**N, "description": "degrade motion: length of the motion in pixels (default 9)"},
    "noise": {**S, "enum": ["white", "per-band", "stripes", "deadlines", "impulse", "mixture"],
              "description": "image_restoration: the noise that is added (default white; the others are for cubes)"},
    "noise_sigma": {**S, "description": "image_restoration: standard deviation of the Gaussian noise on the 0-255 scale (default for "
                    "denoising 25), or a list like 10,30,50,70 for noise per band"},
    "noise_snr": {**N, "description": "hsi_sr, image_restoration: white noise on the input, SNR in dB per band (default: none)"},
    "valid_max": {**N, "description": "hsi_sr: values above this are not measurements"},
    "keep_invalid": {**B, "description": "hsi_sr: take fill, wrapped and saturated values as measurements"},
    "msi_bands": {**I, "description": "hsi_sr, task fusion: channels of the simulated multispectral image (default 4)"},
    "msi_response": {**S, "description": "hsi_sr, task fusion: ikonos3 | ikonos4 | worldview2 | worldview3 (they need wavelengths), or a "
                     "file in the workspace with the matrix (channels x bands)"},
    "wavelengths": {**S, "description": "hsi_sr, task fusion: file in the workspace with the wavelength of every band in nm"},
    "sr_base": {**S, "enum": ["bicubic", "back-projection", "both"], "description": "hsi_sr, image_restoration with task "
                "super_resolution: the image a network starts from: bicubic (default), iterative back-projection with the known "
                "blur (often better without noise, can be worse with noise), or both (validation decides)"},
    "msi_noise_snr": {**N, "description": "hsi_sr, task fusion: white noise on the multispectral image, SNR in dB"},
}  # fmt: skip
WAIT = {**N, "description": "seconds to wait for the job before returning its id instead of the result "
        "(poll with dlnet_job); keep it below your client's tool timeout"}  # fmt: skip
RO = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
RW = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}


def tool(name, title, description, props, required=(), annotations=RO):
    return {"name": name, "title": title, "description": description, "annotations": annotations,
            "inputSchema": {"type": "object", "properties": props, "required": list(required),
                            "additionalProperties": False}}  # fmt: skip


def out(props=None, required=()):
    """JSON Schema of a tool's structuredContent: the fields named here are typed, the others stay open."""
    return {"type": "object", "properties": props or {}, "required": list(required),
            "additionalProperties": True}  # fmt: skip


JOB = {"job_id": S, "kind": S, "title": S, "status": S, "ok": {"type": ["boolean", "null"]}, "out": {"type": ["string", "null"]},
       "run_seconds": {"type": ["number", "null"]}, "log": S, "log_tail": {**A, "items": S}, "error": {"type": ["string", "null"]},
       "next": S}  # fmt: skip
PAGE = {"total": I, "offset": I, "next_offset": {"type": ["integer", "null"]}}
OUTPUTS = {
    "dlnet_info": out(
        {"dlnet": S, "torch": S, "device": O, "workspace": O, "limits": O, "zoo": O, "how_to": S}
    ),
    "dlnet_doctor": out({"ok": B, "version": S, "checks": {**A, "items": O}}, ["ok", "checks"]),
    "dlnet_files": out({"folder": S, "entries": {**A, "items": O}, "truncated": B}, ["entries"]),
    "dlnet_read_file": out({"path": S, "chars": I, "offset": I, "text": S, "more": B}, ["text"]),
    "dlnet_write_file": out(
        {"path": S, "bytes": I, "size": I, "next_offset": I}, ["path", "bytes"]
    ),
    "dlnet_fetch": out({"path": S, "bytes": I}, ["path"]),
    "dlnet_profile": out({"plugin": S, "profile": O, "data_card": O}, ["plugin", "profile"]),
    "dlnet_candidates": out(
        {
            "plugin": S,
            "input": {"type": ["object", "null"]},
            "data_card": O,
            "candidates": {**A, "items": O},
        }
    ),
    "dlnet_zoo": out({"ops": {**A, "items": O}, **PAGE, "more": B}, ["ops"]),
    "dlnet_check_spec": out(
        {"valid": B, "error": S, "params": I, "diagram_svg": S, "diagram_truncated": B}, ["valid"]
    ),
    "dlnet_design": out(
        {**JOB, "run": S, "task": S, "metric": S, "verdict": O, "top_k": {**A, "items": O}}
    ),
    "dlnet_plan": out({**JOB, "plan": O}),
    "dlnet_job": out({**JOB, "log_page": O}, ["job_id", "status"]),
    "dlnet_jobs": out({"jobs": {**A, "items": O}}, ["jobs"]),
    "dlnet_cancel": out(JOB, ["job_id", "status"]),
    "dlnet_leaderboard": out(
        {
            "run": S,
            "task": S,
            "metric": S,
            "verdict": O,
            "top_k": {**A, "items": O},
            "leaderboard_md": {"type": ["string", "null"]},
        },
        ["run", "top_k"],
    ),
    "dlnet_package": out(
        {"package": S, "files": {**A, "items": S}, "config": O, "trained": B}, ["package", "config"]
    ),
    "dlnet_train": out({**JOB, "trial": S, "package": S, "val": O, "test": O, "params": I}),
    "dlnet_env": out(),
    "dlnet_colab_usage": out(),
    "dlnet_mlflow": out(
        {
            "enabled": B,
            "uri": {"type": ["string", "null"]},
            "reachable": {"type": ["boolean", "null"]},
        }
    ),
    "dlnet_trials": out({"trials": {**A, "items": O}, "count": I}, ["trials"]),
    "dlnet_trial": out({"id": S, "status": S}),
    "dlnet_trial_curve": out({"rows": {**A, "items": O}}),
    "dlnet_trial_report": out(),
    "dlnet_trial_compare": out({"markdown": S}),
    "dlnet_trial_control": out(),
    "dlnet_sweep": out(),
    "dlnet_study": out({"id": S, "status": S, "analysis": O}),
    "dlnet_novelty": out(
        {
            "target": S,
            "run": {"type": ["string", "null"]},
            "designs": {**A, "items": O},
            "sources": {**A, "items": O},
            "markdown": S,
        },
        ["designs", "sources"],
    ),
    "dlnet_pack": out(
        {**JOB, "pack": S, "kind": S, "files": I, "report": O, "ok": {"type": ["boolean", "null"]}}
    ),
    "dlnet_benchmark": out(),
    "dlnet_predict": out({**JOB, "predictions": S, "bytes": {"type": ["integer", "null"]}}),
    "dlnet_paper": out({**JOB, "output": S}),
    "dlnet_archive": out({"path": S, "bytes": I}, ["path"]),
    "dlnet_compare": out(
        {
            "run": {"type": ["string", "null"]},
            "metric": {"type": ["string", "null"]},
            "entries": {**A, "items": O},
            "best": O,
            "markdown": S,
        },
        ["entries"],
    ),
    "dlnet_explain": out(
        {"package": S, "run": S, "rank": I, "facts": O, "statements": {**A, "items": S}},
        ["statements"],
    ),
    "dlnet_export": out({**JOB, "format": S, "path": S, "bytes": {"type": ["integer", "null"]}}),
    "dlnet_experiment": out(
        {"action": S, "experiments": {**A, "items": O}, "approval": O, "report": O}
    ),
    "dlnet_delete_run": out({"deleted": S, "files": I, "bytes": I}, ["deleted"]),
    "dlnet_skills": out({"skills": {**A, "items": O}, "skill": O, "text": S}),
    "dlnet_toolbox": out({"functions": {**A, "items": O}, "total": I, "function": O, "text": S}),
    "dlnet_example": out(
        {
            "examples": {**A, "items": O},
            "example": O,
            "example_id": S,
            "path": S,
            "ok": {"type": ["boolean", "null"]},
            "errors": {**A, "items": S},
            "job_id": S,
            "status": S,
            "registered": B,
        }
    ),
}


DESIGN_ARGS = {**DATA_ARGS,
          "name": {**S, "description": "name of the run: results go to runs/<name> (default: made up)"},
          "budget": {**S, "default": "5m", "description": "wall clock (90s, 10m, 2h) or training epochs (400ep: "
                     "reproducible on any machine)"},
          "topk": {**I, "default": 3}, "objective": {**S, "enum": ["accuracy", "params", "flops", "balanced", "pareto"]},
          "goal": {**S, "enum": ["accuracy", "small", "balanced"]},
          "context": {**S, "description": "what the data is, in words (e.g. 'satellite images of crops'): steers the seeds"},
          "seeds": {**I, "description": "keep only the N best-ranked seed candidates (0 = all)"},
          "zoo": {**I, "description": "random zoo architectures added to the pool"},
          "evolve": {**I, "description": "children created by evolution"},
          "rung_score": {**S, "enum": ["val", "tse", "val+tse"], "description": "how successive halving ranks "
                         "a rung: validation, training speed estimate, or both"},
          "rungs": {**S, "description": "epochs at the end of each rung, e.g. 1,4,12,30"},
          "dse": {**S, "description": "design space exploration at library scale (off by default): all, or a "
                  "comma list of predictor, bohb, lc, qd, motifs; writes search_report.json"},
          "per_family": I, "seed": I, "cv_splits": I, "max_params": I,
          "device": {**S, "description": "auto | cpu | cuda | cuda:1 | mps"}, "threads": I,
          "papers": {**A, "items": S, "description": "paper cards (.yaml) or folders of cards in the workspace"},
          "paper_recipe": {**B, "description": "also train each paper network with its authors' recipe"},
          "extra_specs": {**A, "items": O, "description": "zoo specs to add to the candidates"},
          "meta_store": S, "wait": {**WAIT, "default": 45}}  # fmt: skip

TOOLS = [
    tool("dlnet_info", "DLNet service information",
         "Version, compute device, workspace layout, limits and the recommended order of the tools. Call it first.", {}),
    tool("dlnet_doctor", "Check this DLNet installation",
         "Health checks of the machine DLNet runs on: install kind, torch build and GPU, workspace permissions "
         "and disk, ports, CA store and release-server reachability, agent CLIs. Each check has a status "
         "(ok | warn | fail) and, unless ok, a fix. `smoke` adds a 5 second design run; `offline` skips the "
         "release-server lookup.",
         {"smoke": {**B, "default": False}, "offline": {**B, "default": False}}),
    tool("dlnet_files", "List workspace files",
         "List files of the workspace (data/, runs/<run>/, a package folder). Paths are relative to the workspace.",
         {"folder": {**S, "description": "default: the workspace root"}, "depth": {**I, "default": 2},
          "limit": {**I, "default": 300}}),
    tool("dlnet_read_file", "Read a text file",
         "Read a text file of the workspace: report.md, leaderboard.md, config.yaml, model.py (the generated "
         "network as plain PyTorch), a job log, a paper card. Returns at most `limit` characters from `offset` "
         "(or the end with tail=true).",
         {"path": S, "offset": {**I, "default": 0}, "limit": {**I, "default": 20000}, "tail": {**B, "default": False}},
         ["path"]),
    tool("dlnet_write_file", "Write a small file",
         "Write a file into the workspace (a CSV dataset, a paper card .yaml, a JSON of zoo specs): `text`, or "
         "`base64` for binary content, at most 5 MB per call. A larger file is written in pieces: call again with "
         "`offset` = the `next_offset` of the previous call (or append=true); piece 1 has offset 0. "
         "Over HTTP: PUT /files/data/<name>.",
         {"path": {**S, "description": "e.g. data/iris.csv"}, "text": S, "base64": S,
          "overwrite": {**B, "default": False},
          "offset": {**I, "description": "byte position of this piece: 0 starts the file, otherwise it must "
                     "equal the bytes already written (the `next_offset` returned)"},
          "append": {**B, "default": False, "description": "add this piece at the end of the file"}}, ["path"],
         {**RW, "idempotentHint": True}),
    tool("dlnet_fetch", "Download a dataset",
         "Download a public https URL into data/ (only when the server was started with --allow-fetch; private "
         "and local addresses are refused).",
         {"url": S, "name": {**S, "description": "file name under data/ (default: taken from the URL)"},
          "overwrite": {**B, "default": False}}, ["url"], {**RW, "openWorldHint": True}),
    tool("dlnet_profile", "Profile a dataset",
         "Load a dataset with DLNet and return the detected plugin, its profile (sizes, classes, task) and, for "
         "images, the data card (spectrum, structure size, position dependence, colour, probes).",
         DATA_ARGS, ["data"]),
    tool("dlnet_candidates", "Seed architectures for a dataset",
         "The seed pool DLNet would search for this dataset (model families, zoo presets, random architectures), "
         "each with traits, size, FLOPs, the DLNet prior score and its zoo spec.",
         {**DATA_ARGS, "zoo": {**I, "default": 24}, "per_family": {**I, "default": 2}, "context": S,
          "limit": {**I, "default": 40}}, ["data"]),
    tool("dlnet_zoo", "Module catalogue",
         "Catalogue of zoo modules (ops) with input kinds, parameter values, tags and sources; use it to write "
         "new architectures as zoo specs. Give `kind` to get only the modules usable on that tensor kind. "
         "Paged: `limit` modules from `offset` (default 40); `more` says whether `next_offset` has more.",
         {"kind": {**S, "description": "vec | seq | ser | map | vol | graph | ids"},
          "offset": {**I, "default": 0}, "limit": {**I, "default": 40}}),
    tool("dlnet_check_spec", "Check an architecture",
         "Statically check a zoo spec for an input kind and shape (no training): returns parameters, FLOPs and "
         "output shape, or the error to fix. With diagram=true also returns the block diagram (SVG, left out "
         "when it is over 100 kB).",
         {"spec": {**O, "description": 'e.g. {"op": "seq", "body": [{"op": "conv_bn_act", "out": 32}, ...]}'},
          "kind": S, "dims": {**A, "items": I, "description": "input shape without the batch, e.g. [3, 32, 32]"},
          "diagram": {**B, "default": False}}, ["spec", "kind", "dims"]),
    tool("dlnet_design", "Design baselines (search + train)",
         "Run `dlnet design` on a dataset: generate candidate networks, search within the budget, train and "
         "evaluate the Top-K (validation mean ± std over repeated runs, one test evaluation), write one package "
         "per baseline (model.py as plain PyTorch, weights, train.py, predict.py, report.md, architecture.svg) "
         "plus leaderboard.md and a Colab notebook. Runs as a background job: returns the result when it ends "
         "within `wait` seconds, otherwise a job_id to poll with dlnet_job. `extra_specs` (zoo specs written by "
         "you) and `papers` (paper cards) join the comparison under the same protocol.",
         DESIGN_ARGS, ["data"], RW),
    tool("dlnet_plan", "Estimate a design run",
         "What dlnet_design with the same arguments would do, before spending the budget: candidates, the "
         "number reaching each rung, seconds per epoch (one timed step per network), the wall-clock time of "
         "the search and of the paper comparison, the classical score to beat and which paper cards will be "
         "skipped. Scores are not predicted. Takes the arguments of dlnet_design; a job (about 1-3 minutes).",
         {**{k: v for k, v in DESIGN_ARGS.items() if k != "name"}, "wait": {**WAIT, "default": 120}}, ["data"]),
    tool("dlnet_job", "Status of a job",
         "Status, timing and the last log lines of a background job; when it has ended, its result (leaderboard "
         "of a design run, metrics of a training run, ...). `wait` blocks up to that many seconds for the end.",
         {"job_id": S, "wait": {**WAIT, "default": 0}, "log_lines": {**I, "default": 20},
          "offset": {**I, "description": "also return `log_page`: the log from this byte (0 = the start); call "
                     "again with its `next_offset` to follow a long job without re-reading the log"}}, ["job_id"]),
    tool("dlnet_jobs", "List jobs", "Recent background jobs, newest first.", {"limit": {**I, "default": 30}}),
    tool("dlnet_cancel", "Cancel a job", "Stop a queued or running job (its partial output stays in the workspace).",
         {"job_id": S}, ["job_id"], {**RW, "destructiveHint": True, "idempotentHint": True}),
    tool("dlnet_leaderboard", "Results of a design run",
         "leaderboard.md, the verdict and the Top-K table (validation mean ± std, test, parameters, FLOPs, package "
         "folder) of a finished design run.",
         {"run": {**S, "description": "run name or folder, e.g. my-run or runs/my-run"}}, ["run"]),
    tool("dlnet_package", "Inspect a baseline package",
         "One package of a run (e.g. runs/my-run/top1_cnn): its files, config (architecture spec, recipe, "
         "preprocessing), metrics and the first part of report.md.",
         {"package": {**S, "description": "package folder"}}, ["package"]),
    tool("dlnet_train", "Train a baseline in full",
         "Run the package's own train.py (the full recipe) on a dataset and report validation and test metrics; "
         "the weights (model.pt) and preprocess.json are saved in the package. Every training is recorded as a "
         "trial (see dlnet_trials: hyperparameters, one metrics row per epoch, report). Background job, like "
         "dlnet_design.",
         {"package": S, **{k: DATA_ARGS[k] for k in ("data", "target", "x_key", "y_key", "gt", "cube_key", "gt_key")},
          "epochs": I, "seed": I, "device": S, "amp": {**S, "enum": ["auto", "off", "bf16", "fp16"]},
          "lr": {"type": "number", "description": "learning rate (default: the one the design searched)"},
          "wd": {"type": "number", "description": "weight decay"}, "batch": {**I, "description": "batch size"},
          "backend": {**S, "enum": ["local", "colab"], "default": "local",
                      "description": "colab trains on a Google Colab machine (needs a login; the data is uploaded "
                      "to Google and compute units are spent): see dlnet_colab_usage first"},
          "gpu": {**S, "description": "colab only: T4 | L4 | G4 | H100 | A100 | cpu (default T4)"},
          "confirm_upload": {**B, "description": "colab only: must be true. Without it nothing is uploaded and the "
                             "compute-unit estimate is returned, so the person can agree to the upload first"},
          "promote": {"type": "boolean", "default": True, "description": "also copy the weights into the package "
                      "(so dlnet_predict uses them); false keeps them in the trial only"},
          "wait": {**WAIT, "default": 45}}, ["package", "data"], RW),
    tool("dlnet_env", "GPU and PyTorch build of this machine",
         "What accelerators the machine has (NVIDIA GPUs with memory and driver, the highest CUDA the driver "
         "runs, ROCm, Apple MPS), the PyTorch wheel that fits them and why, and the torch a fresh Python gets "
         "now. `action` scan | plan | status. Installing the build is `dlnet env setup` (CLI or the "
         "dashboard), not a tool: it downloads gigabytes.",
         {"action": {**S, "enum": ["scan", "plan", "status"], "default": "status"}}),
    tool("dlnet_colab_usage", "Google Colab compute units and sessions",
         "Whether the colab program is installed and logged in, the compute-unit balance, the usage rate per "
         "hour, the hours left at that rate, the sessions running on the account (GPU, shape, status), the "
         "alerts against the user's thresholds and the balance history. Read this before starting a trial "
         "or sweep with backend colab; `estimate_hours` and `estimate_trials` add the expected cost of a batch.",
         {"refresh": {**B, "default": False}, "estimate_trials": I, "estimate_hours": {"type": "number"}}),
    tool("dlnet_mlflow", "Record training runs on the user's MLflow server",
         "`action` status (default): whether runs are recorded on an MLflow server (address, experiment, how "
         "the user signs in, never the secrets) and whether the server answers. `action` sync: record the "
         "finished trials that are not recorded yet (or not closed) on that server, optionally only the "
         "given `trials`; safe to repeat. The server is set by the user with `dlnet mlflow set`; trials, "
         "sweeps and `dlnet design` then record themselves. Errors: E-MLFLOW-UNREACHABLE, E-MLFLOW-AUTH.",
         {"action": {**S, "enum": ["status", "sync"], "default": "status"},
          "trials": {**A, "items": S, "description": "sync: trial ids (default: every finished trial)"}},
         annotations={**RW, "idempotentHint": True, "openWorldHint": True}),
    tool("dlnet_trials", "List training trials",
         "The trials (real trainings of designed networks) of this workspace, newest first: id, status, network, "
         "data, hyperparameters, epochs done, best validation score, final scores, time. Filter by status "
         "(queued | running | succeeded | failed | cancelled | lost) or package.",
         {"status": S, "package": S, "limit": {**I, "default": 50}}),
    tool("dlnet_trial", "One training trial",
         "Everything about a trial: hyperparameters (used and searched by the design), state, device, the last "
         "epochs of metrics, final scores, files.",
         {"trial": {**S, "description": "trial id, tr-YYMMDD-HHMMSS-xxxx"}}, ["trial"]),
    tool("dlnet_trial_curve", "Per-epoch metrics of a trial",
         "The rows of metrics.jsonl (epoch, train_loss, val, lr, seconds, gpu_mem_mb) from byte `offset`; call "
         "again with the returned `offset` to follow a running trial. `final` holds the closing scores.",
         {"trial": S, "offset": {**I, "default": 0}}, ["trial"]),
    tool("dlnet_trial_report", "Analysis report of a trial",
         "Write and return report.md of a trial (hyperparameters, result, rule-based analysis: overfitting, "
         "convergence, noise, comparison with the design's estimate) and curves.svg.",
         {"trial": S}, ["trial"]),
    tool("dlnet_trial_compare", "Compare trials",
         "Hyperparameters, best/final scores, time and curves of two or more trials side by side, as data and "
         "as a markdown table; names the best.",
         {"trials": {"type": "array", "items": S, "minItems": 2}}, ["trials"]),
    tool("dlnet_trial_control", "Stop, resume, clone, promote or delete a trial",
         "action: cancel a running trial; resume an interrupted one from its checkpoint; clone it (optionally "
         "with other epochs / seed / lr / wd / batch / device / amp) as a new trial; promote copies its weights "
         "into the original package; delete removes it. Cloning a Colab trial uploads its data again "
         "and spends compute units, so it needs confirm_upload=true, like dlnet_train.",
         {"trial": S, "action": {**S, "enum": ["cancel", "resume", "clone", "promote", "delete"]},
          "epochs": I, "seed": I, "device": S, "amp": {**S, "enum": ["auto", "off", "bf16", "fp16"]},
          "lr": {"type": "number"}, "wd": {"type": "number"}, "batch": I,
          "confirm_upload": {**B, "description": "clone of a Colab trial: must be true. Without it nothing is "
                             "uploaded and the compute-unit estimate is returned"}}, ["trial", "action"], RW),
    tool("dlnet_sweep", "Hyperparameter sweep of designed networks",
         "Try many hyperparameter values for one or several packages (the Top-K of a run) and rank them. "
         "`action`: plan (the trials a sweep would make), start (runs in the server; poll with show), list, "
         "show (progress + ranking), rank, cancel, promote (best configuration -> package best_hparams.json "
         "and its weights), delete. Ranking = mean over seeds, paired t-test against the best, Holm "
         "correction; one seed is 'not tested'. `space` like \"lr=0.001,0.003 wd=0.01\" (names: lr, wd, batch, "
         "epochs, seed, amp); empty: the searched lr x0.5/x1/x2. `backends` local and/or colab run in "
         "parallel; colab spends compute units: the estimate is checked against the balance first.",
         {"action": {**S, "enum": ["plan", "start", "list", "show", "rank", "cancel", "promote", "delete"],
                     "default": "list"},
          "sweep": {**S, "description": "sweep id sw-YYMMDD-HHMMSS-xxxx (show, rank, cancel, promote, delete)"},
          "packages": {"type": "array", "items": S, "description": "package folders (plan, start)"},
          "data": S, "target": S, "epochs": I, "space": S,
          "mode": {**S, "enum": ["grid", "random"], "default": "grid"}, "n": {**I, "default": 8},
          "seeds": {**I, "default": 1},
          "backends": {"type": "array", "items": {**S, "enum": ["local", "colab"]}, "default": ["local"]},
          "gpu": S, "hours_each": {"type": "number", "default": 0.25}, "local_slots": {**I, "default": 1},
          "confirm_upload": {**B, "description": "start with backends containing colab: must be true. Without it "
                             "nothing is uploaded and the estimate is returned"},
          "promote_best": B}, [], RW),
    tool("dlnet_study", "Take a design apart: ablation with paired statistics, and motifs of the best designs",
         "Defend a design: which part gives the gain, and is the gain real. `action`: plan (the variants of a "
         "package or run folder: remove a module, replace it by the plain op of the same kind and shape, shrink "
         "it; nothing is trained), start (trains the original and every variant with the recipe, data, split and "
         "seeds of the original, as ordinary trials; runs in the server, poll with show; the same call again goes "
         "on where a stopped study was), show (progress + the table), export (study.json, study.md, study.tex), "
         "cancel, list, motifs (ops, op pairs and skips that recur in the top-K of the stored runs, per data kind, "
         "with counts and a Wilson interval; fewer than `min_runs` runs of a kind: 'too few runs', no ranking). "
         "The table gives per variant the mean difference to the original on the VALIDATION score, its sd over "
         "the seeds, a paired effect size, a paired t test with Holm over all variants, parameters and FLOPs; "
         "a difference inside the noise is 'not distinguishable', never a win; a difference identical on every seed is 'constant difference' (no test possible), equal scores 'identical scores'; plan returns min_effect, the smallest |difference|/sd the seeds and variants can detect. An ablation shows what happens "
         "when the part is gone in THIS network and claims nothing more; differences between parts do not add up. "
         "The test score is reported, never used to decide.",
         {"action": {**S, "enum": ["plan", "start", "show", "export", "cancel", "list", "motifs"], "default": "list"},
          "package": {**S, "description": "plan, start: a package folder or the run folder of dlnet_design (its top package)"},
          "data": S, "target": S, "x_key": S, "y_key": S, "epochs": {**I, "description": "epochs of EVERY network (default: the recipe of the package)"},
          "seeds": {**I, "default": 5, "description": "seeds per network, at least 3"},
          "max_variants": {**I, "default": 24, "description": "variants beyond this are listed as 'not run'"},
          "only": {**A, "items": S, "description": "train only variants of these ops"}, "rank": {**I, "default": 1},
          "name": {**S, "description": "start: study name (default: made from the settings, so the same call goes on)"},
          "study": {**S, "description": "show, export, cancel: the study name"},
          "runs": {**A, "items": S, "description": "motifs: run folders (default: runs/)"},
          "min_runs": {**I, "default": 5}, "top": {**I, "default": 15}}, [], RW),
    tool("dlnet_novelty", "Is this network known already? Nearest known designs, distances, what was not seen",
         "Answer the committee's question for a package or a run folder of dlnet_design: which designs of the "
         "library (zoo presets and family recipes), the paper cards (`papers/` of the workspace), the stored runs "
         "of the workspace and a meta store it is nearest to, how far (two tree edit distances on the written "
         "network, kept apart: on the ops, and with the parameters; the overlap of op sets and of op pairs), what "
         "differs in words, which ops and op pairs are not seen in those sources, the list of sources that were "
         "checked with their sizes and dates, and what was not checked. The literature is never searched: the "
         "answer says only 'not seen in the checked sources'. A small distance is not a "
         "copy and a large distance is not an improvement. A run is never its own neighbour: its other designs "
         "are named apart (`same_run`). Writes only the index `novelty/index.json` of the workspace; the same "
         "inputs give the same answer. Every design exported by dlnet_design already carries this block in "
         "leaderboard.json and report.md.",
         {"target": {**S, "description": "a package folder or a run folder of dlnet_design (every design)"},
          "rank": {**I, "description": "a run folder: only the design of this rank"},
          "meta_store": {**S, "description": "a meta store (jsonl) whose stored candidates are checked too"},
          "papers": {**S, "description": "folder of paper cards (default: papers/ of the workspace)"},
          "top": {**I, "default": 3, "description": "nearest designs listed per design"}}, ["target"], RW),
    tool("dlnet_pack", "Write or check a research pack",
         "Hand a committee or a reviewer everything behind a result in one folder (and zip) that they can check "
         "with one command. `action` build: pack the run folder of dlnet_design, a study of dlnet_study (its "
         "name), a benchmark of dlnet_benchmark (its name; your network's files are packed as they were trained) or an experiment id (E012 of the project folder): manifest with the sha256 of every file, data "
         "hashes (no raw data unless with_data), split indices, seeds, recipes, packages, stored weights, results "
         "with the statistics, environment lock, BibTeX and the modules used with source and licence (a "
         "non-commercial or missing licence is said at the top), and REPRODUCE.md. `action` verify: a changed "
         "file fails and is named; the data given must have the stored hash; the stored weights must give the "
         "stored scores; training again on the stored seeds must give the stored numbers (not with quick). "
         "Bit for bit on the CPU with one thread and on one GPU with the same torch build; anywhere else the "
         "stored weights must agree within rounding and the retrained networks by their mean over the seeds; the "
         "report says which rule judged each number. "
         "No token, home folder, user name, MLflow address or e-mail is put in a pack. Both actions run as a "
         "background job; the pack folder is under packs/.",
         {"action": {**S, "enum": ["build", "verify"], "default": "build"},
          "target": {**S, "description": "build: a run folder, a study or benchmark name, or an experiment id"},
          "out": {**S, "description": "build: the new folder, under packs/ (default packs/<name>)"},
          "pack": {**S, "description": "verify: the pack folder under packs/"},
          "zip": {**B, "description": "build: also write <out>.zip"},
          "with_data": {**B, "description": "build: put the data files in the pack"},
          "data": {**A, "items": S, "description": "build: where a data file is when it is not where the run "
                   "read it; verify: the data files of the reviewer (workspace paths)"},
          "project": {**S, "description": "build, experiment id: the folder of the research project"},
          "quick": {**B, "description": "verify: no retraining"}, "device": {**S, "default": "cpu"},
          "wait": {**WAIT, "default": 45}}, [], RW),
    tool("dlnet_benchmark", "Your own network against the baselines of a run, in one table",
         "The table of a paper: your network (a plain PyTorch file, a class or function called Name(in_dim, out_dim)) "
         "against the baselines and classical references of a run folder of dlnet_design, on the same split, "
         "preprocessing, epochs and seeds. `action`: template (a working file for a data kind: tabular, image, series, "
         "hsi), check (build your network and run one forward and backward pass on a real batch; each failure says what "
         "to change), start (the whole benchmark as ordinary trials; runs in the server, poll with show; the same call "
         "again goes on where a stopped one was, a changed file is reported and never mixed with old results), show "
         "(progress + the table), export (benchmark.json, benchmark.md, benchmark.tex), cancel, list. Many scenes, scales, blurs "
         "or splits in one table: suite_template (a commented suite file), suite_check (reads every scene, a few timed steps of "
         "every network, estimated time; trains nothing), suite_run (resumable; both are background jobs), suite_show, "
         "suite_export (Markdown, CSV, LaTeX, provenance). The learning rate "
         "is searched the same way for every network on the validation score (lr_grid, a tuning seed that is not an "
         "evaluation seed); `lr` fixes yours only and the report says it is one-sided. The table gives mean and sd over "
         "the seeds, the paired difference to yours with Holm over all baselines, the words of the one verdict rule "
         "(better, worse, not distinguishable), parameters, FLOPs, seconds per epoch; a network that loses to a classical "
         "reference says so first. The test score is reported, never used to decide. Your file runs with the rights of "
         "this server: in sandbox mode it must be in models/, which a client cannot write.",
         {"action": {**S, "enum": ["template", "check", "start", "show", "export", "cancel", "list",
                                   "suite_template", "suite_check", "suite_run", "suite_show", "suite_export"], "default": "list"},
          "kind": {**S, "enum": ["tabular", "image", "series", "hsi", "hsi-sr"], "description": "template: the data kind; suite_template: hsi-sr or hsi"},
          "suite": {**S, "description": "suite_check, suite_run: the suite file (.yaml or .json); suite_show, suite_export: the name of the suite"},
          "tables": {**S, "enum": ["metric", "scene"], "description": "suite_show, suite_export: one table per metric (default) or per scene"},
          "wait": {**WAIT, "default": 45},
          "model": {**A, "items": S, "description": "check, start: FILE.py:Name (in models/ in sandbox mode); the first is the one compared with"},
          "model_arg": {**A, "items": S, "description": "key=value or Name:key=value for the arguments your class or function declares"},
          "against": {**A, "items": S, "description": "a run folder of dlnet_design or a package folder; repeat for several"},
          "data": S, "target": S, "x_key": S, "y_key": S, "cube_key": S, "gt_key": S, "gt": S,
          "epochs": {**I, "description": "epochs of EVERY network (default: the recipe of the first baseline)"},
          "seeds": {**I, "default": 5, "description": "seeds per network, at least 3"},
          "lr": {"type": "number", "description": "start: fix the learning rate of YOUR network (the baselines are still searched)"},
          "lr_grid": {**A, "items": {"type": "number"}, "description": "start: learning rates every network is tried at (one rate = no search)"},
          "tune": {**B, "default": True, "description": "start: false = no search, each network keeps its recipe's rate"},
          "wd": {"type": "number"}, "batch": I,
          "name": {**S, "description": "start: benchmark name (default: made from the settings, so the same call goes on)"},
          "sr_base": {**S, "enum": ["bicubic", "back-projection"], "description": "check, start: super-resolution: the image every "
                      "network starts from (default: each baseline as designed, yours like the first one)"},
          "benchmark": {**S, "description": "show, export, cancel: the benchmark name"}}, [], RW),
    tool("dlnet_predict", "Predict with a trained baseline",
         "Run the package's predict.py on new data (same columns / shape as the training data, labels not "
         "needed) and write the predictions (.npy, or .csv). Background job.",
         {"package": S, "data": S, "out": {**S, "description": "default: <package>/predictions.npy"},
          "device": S, "wait": {**WAIT, "default": 45}}, ["package", "data"], RW),
    tool("dlnet_paper", "Paper cards",
         "Work with paper cards (a published network written as YAML, see doc/user-guide.md): `check` validates "
         "cards and reports parameters and fidelity level; `build` writes the package of each card into a new run.",
         {"action": {**S, "enum": ["check", "build"]}, "cards": {**A, "items": S},
          "name": {**S, "description": "build: run name"}, "wait": {**WAIT, "default": 45}}, ["action", "cards"], RW),
    tool("dlnet_archive", "Zip a run or a package",
         "Zip a run or a package folder for one download; returns the zip's path and, over HTTP, its URL.",
         {"path": S}, ["path"], {**RW, "idempotentHint": True}),
    tool("dlnet_compare", "Compare designs side by side",
         "Packages of a run side by side, from leaderboard.json: family, origin, parameters, FLOPs, validation "
         "mean ± noise, test, epochs, runs, whether the weights are trained, and the run's verdict. Give "
         "`packages` (two or more folders of one or several runs) or `run` (all its Top-K). Names the best per column.",
         {"packages": {**A, "items": S, "description": "package folders, e.g. runs/my-run/top1_cnn"},
          "run": {**S, "description": "run name or folder: compare its whole Top-K"}}),
    tool("dlnet_explain", "Why a design ranked where it did",
         "The facts behind the rank of one package, taken from leaderboard.json (no new numbers): validation "
         "against its neighbours and the noise, whether it is in the indistinguishable group of the one above, "
         "cost against the others, test, and for rank 1 the verdict against the classical reference.",
         {"package": {**S, "description": "package folder, e.g. runs/my-run/top2_cnn"}}, ["package"]),
    tool("dlnet_export", "Export a trained package for deployment",
         "Save the trained network of a package as a deployable graph with the package's own predict.py: "
         "`format` onnx (needs the onnx and onnxscript packages), torchscript (a traced .ts) or pt2 (torch.export). "
         "`data` is a few rows of the data (same format as for dlnet_predict) used as the example input. "
         "Needs the weights: run dlnet_train first. Background job.",
         {"package": S, "data": S, "format": {**S, "enum": ["onnx", "torchscript", "pt2"], "default": "onnx"},
          "device": S, "wait": {**WAIT, "default": 45}}, ["package", "data"], RW),
    tool("dlnet_skills", "DLNet skills: how to use DLNet",
         "Short, checked playbooks for using DLNet well (quickstart, design workflow, picking data and plugin, "
         "reading results honestly, composing architectures, train / export / predict, HSI super-resolution, "
         "troubleshooting, reproducible studies). Without `name`: the list with descriptions, triggers and the "
         "tools each one uses. With `name`: the whole skill. Also served as the resources dlnet://skills/<name>.",
         {"name": {**S, "description": "skill name, e.g. dlnet-design-workflow (default: list them all)"}}),
    tool("dlnet_toolbox", "Domain toolbox functions: list, search, describe",
         "Read-only index of the classical NumPy/SciPy functions in the DLNet toolboxes (for example the "
         "hyperspectral `hsi.*` functions: target detection, unmixing, band selection, denoising, "
         "pansharpening, superpixels) and, as domain `nn`, every neural block of the module zoo (`nn.<op>`: "
         "kinds in and out, parameters with defaults, source paper or repository with its licence, "
         "cross-check status, size of a small instance and a runnable example). `action`: list (optionally one `domain`), search (`query` matches names, "
         "summaries, docstrings and citations) or describe (`name`, full or unique short name: signature, "
         "paper citation, docstring and an example). It does not run a function; call it from Python with "
         "`from dlnet.toolbox.hsi import ...`; copy an `nn` block into a project with `dlnet vendor add nn.<op>`.",
         {"action": {**S, "enum": ["list", "search", "describe"], "default": "list"},
          "domain": {**S, "description": "list, search: only this domain, e.g. hsi or nn"},
          "query": {**S, "description": "search: keyword text"},
          "name": {**S, "description": "describe: function name, e.g. hsi.sam or sam"}}),
    tool("dlnet_example", "Example notebooks: list, show, copy, import, check, run, status, results, register",
         "Work with DLNet example notebooks (percent-cell `example.py` + `example.ipynb`). "
         "`action`: list (built-in and workspace examples), show (metadata + README + script), "
         "copy (built-in example into workspace), import (read `.m`/`.mlx`/`.py`/`.ipynb` or inline text), "
         "check (structure lint, output size, split leakage), run (example.ipynb or example.py, as a job), "
         "status (poll run job), results (validate results.json against expected.json ranges), "
         "register (add a checked workspace example to My examples).",
         {"action": {**S, "enum": ["list", "show", "copy", "import", "check", "run", "status", "results", "register"],
                     "default": "list"},
          "example": {**S, "description": "show/copy: built-in example id <field>/<topic>"},
          "slug": {**S, "description": "copy: relative destination folder inside workspace"},
          "path": {**S, "description": "check/run/results/register: relative folder path inside workspace"},
          "source": {**S, "description": "import: relative path to .m/.mlx/.py/.ipynb inside workspace"},
          "text": {**S, "description": "import: inline source code or text"},
          "field": {**S, "description": "register: domain field name (default tabular)"},
          "topic": {**S, "description": "register: topic slug (default folder name)"},
          "job_id": {**S, "description": "status: job id returned by run"},
          "timeout": {**I, "default": 600, "description": "run: timeout of one notebook cell in seconds"},
          "wait": {**WAIT, "default": 45}}, [], RW),
    tool("dlnet_experiment", "Experiment worktrees: start, commit, check, train, validate, merge, close",
         "The experiment cycle of a research project (one git worktree, one branch and one agent per "
         "experiment). `action`: list (the table: state, runs, best metric with seeds, provisional "
         "verdict), status (one experiment), start (worktree + branch + log row; give `hypothesis`), "
         "update (merge main into the experiment; conflicts are listed, never resolved), commit "
         "(every change in the worktree, on the experiment's branch; needs `message`), check (before a "
         "training: the tree, the project's tests and `dlnet project check`; no verdict, counts as no "
         "validation; a job), train (the "
         "project's scripts/train.py, one run per seed, from a committed tree; long: a job, poll with "
         "dlnet_job; then commit the log row it wrote), validate (the merge gate: tree and a dry run against main, the project's tests, project check, the "
         "multi-seed verdict, the runs; changes nothing; long: a job, poll with dlnet_job), merge "
         "(validate again and land the experiment on main), close (record it rejected, remove the "
         "worktree; needs `reason`). A tie or a result below the best on main passes only with "
         "`accept` (tie, below-best) and a `reason`. `merge` and `close` change main: they are "
         "refused unless the caller has permission `full`; any other caller gets a request the user "
         "must allow in the dashboard (Projects page), then calls again with the same arguments. "
         "Experiment branches are never pushed.",
         {"action": {**S, "enum": ["list", "status", "start", "update", "commit", "check", "train",
                                         "validate", "merge", "close"],
                     "default": "list"},
          "project": {**S, "description": "registered project: its name or folder (default: the only one)"},
          "id": {**S, "description": "experiment ID, e.g. E012 (start: optional, the next free one)"},
          "hypothesis": {**S, "description": "start: what the experiment tests"},
          "message": {**S, "description": "commit: what changed and why"},
          "seeds": {**S, "description": "train: seeds, 1,2,3 (default: `seeds` of the config)"},
          "device": {**S, "description": "train: auto | cpu | cuda | cuda:1 (default: `train.device` of the config)"},
          "base": {**S, "description": "start: branch to start from (default: main)"},
          "agent": {**S, "enum": ["claude", "codex", "agy"], "description": "start: the agent CLI of this experiment"},
          "model": {**S, "description": "start: the model the agent asks for"},
          "baseline": {**S, "description": "validate, merge: baseline experiment (default: from the log, else the best on main)"},
          "metric": {**S, "description": "validate, merge: validation metric that decides (a val_* name)"},
          "mode": {**S, "enum": ["max", "min"], "description": "validate, merge: which way is better"},
          "accept": {**A, "items": {**S, "enum": ["tie", "below-best"]},
                     "description": "validate, merge: results that may pass on purpose (needs `reason`)"},
          "reason": {**S, "description": "validate, merge: why a tie or below-best is accepted; close: why it is rejected"},
          "tag": {**B, "default": False, "description": "merge: tag the merge commit exp/<ID>"},
          "delete_branch": {**B, "default": False, "description": "close: delete the branch instead of keeping dlnet/archive/<ID>"},
          "discard_runs": {**B, "default": False, "description": "close: do not copy the runs to runs/archive/<ID>"},
          "discard_uncommitted": {**B, "default": False, "description": "close: remove the worktree although it has uncommitted changes"},
          "wait": {**WAIT, "default": 45}}, [],
         {**RW, "destructiveHint": True}),
    tool("dlnet_delete_run", "Delete a run",
         "Delete a run folder of runs/ (its packages, leaderboard, trial copies stay with their trials). "
         "Refused while a job of the run is queued or running. Irreversible: archive it first to keep it.",
         {"run": {**S, "description": "run name or folder, e.g. my-run or runs/my-run"}}, ["run"],
         {**RW, "destructiveHint": True, "idempotentHint": True}),
]  # fmt: skip
for _t in TOOLS:
    _t["outputSchema"] = OUTPUTS[_t["name"]]

INSTRUCTIONS = """DLNet turns a dataset into Top-K trained PyTorch baselines and compares them with \
networks from papers under one protocol. All paths are relative to the server's workspace: \
datasets live in data/, results in runs/<name>/. Start with dlnet_info and dlnet_files. Typical flow: \
dlnet_profile (what the data is) -> dlnet_plan (cost, before spending the budget) -> optionally \
dlnet_zoo + dlnet_check_spec (write your own architectures as zoo specs) -> dlnet_design (search, \
train, evaluate; long: it returns a job_id when it does not finish within `wait`) -> dlnet_job (poll; \
`offset` follows the log) -> dlnet_leaderboard -> dlnet_compare / dlnet_explain (side by side; why a \
design ranked where it did) -> dlnet_read_file (report.md, model.py; also MCP resources) -> \
dlnet_train -> dlnet_predict / dlnet_export (ONNX, TorchScript) on a package; dlnet_archive to \
download, dlnet_delete_run to clean up. dlnet_experiment runs the experiment cycle of a research project \
(start a worktree, update, validate, merge, close); merge and close change main and need the user's allowance. dlnet_skills lists and reads the DLNet skills (how to use \
these tools well: reading a verdict honestly, picking a plugin, troubleshooting): read the one that \
fits before you start a task. dlnet_toolbox lists, searches and describes the classical domain functions \
(HSI detectors, unmixing, band selection ...) with their paper citations. A file over 5 MB is written in pieces with dlnet_write_file \
(`offset`). Report numbers exactly as the tools return them (validation mean ± std and the single \
test evaluation); do not invent results."""

PROMPTS = [
    {"name": "design_baselines", "title": "Design baselines for a dataset",
     "description": "Profile a dataset, run a design within a budget and report the leaderboard honestly.",
     "arguments": [{"name": "data", "description": "dataset path in the workspace", "required": True},
                   {"name": "budget", "description": "e.g. 10m or 400ep", "required": False},
                   {"name": "context", "description": "what the data is", "required": False}]},
    {"name": "propose_architecture", "title": "Propose and test a new architecture",
     "description": "Write new zoo specs for a dataset, check them and compare them with DLNet's own baselines.",
     "arguments": [{"name": "data", "description": "dataset path in the workspace", "required": True},
                   {"name": "idea", "description": "the idea to try", "required": False}]},
    {"name": "compare_with_papers", "title": "Compare with published networks",
     "description": "Run a design with paper cards as extra baselines under the same protocol.",
     "arguments": [{"name": "data", "description": "dataset path in the workspace", "required": True},
                   {"name": "cards", "description": "paper cards or a folder of them", "required": True}]},
]  # fmt: skip


def prompt_text(name: str, a: dict) -> str:
    data = a.get("data", "<dataset>")
    if name == "design_baselines":
        return (f"Use the DLNet tools on the dataset `{data}`. 1) dlnet_info and dlnet_profile: say what the data "
                f"is. 2) dlnet_design with budget {a.get('budget', '10m')}"
                + (f" and context {a['context']!r}" if a.get("context") else "")
                + "; poll dlnet_job until it ends. 3) dlnet_leaderboard: report the Top-K with validation mean ± "
                "std, the test score, parameters, and the verdict against the classical reference, exactly as "
                "returned. 4) dlnet_compare on the run and dlnet_explain on the top-1 package: say why it ranked "
                "first and whether the packages below it are statistically distinguishable. 5) Read report.md of "
                "the top-1 package and summarise the architecture and the recipe.")  # fmt: skip
    if name == "propose_architecture":
        return (f"For the dataset `{data}`: dlnet_profile, then dlnet_zoo for its tensor kind. Write 2-4 new "
                f"architectures as zoo specs{' for this idea: ' + a['idea'] if a.get('idea') else ''}; validate each "
                "with dlnet_check_spec (fix what it reports). Run dlnet_design with them as extra_specs so they are "
                "trained under the same protocol as DLNet's own candidates, and report where they rank.")  # fmt: skip
    if name == "compare_with_papers":
        return (f"For the dataset `{data}`: dlnet_paper check on {a.get('cards', '<cards>')}, then dlnet_design with "
                "papers set to those cards. Report the 'Paper baselines' table next to DLNet's Top-K: the paper's "
                "reported number, the result under DLNet's protocol, and the fidelity level of each card.")  # fmt: skip
    raise ServiceError(f"unknown prompt {name!r}", error_id="E-NOT-FOUND")
