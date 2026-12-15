"""The tools of the DLNet MCP server (`dlnet serve`).

`Service.call(name, arguments, progress, cancelled)` runs one tool and returns a JSON-able dict;
problems the caller can fix raise `ServiceError` (reported as a tool error, `isError: true`, so
the model can correct itself: MCP 2025-11-25, "input validation errors are tool execution
errors"). Tool definitions (`TOOLS`) carry JSON Schema 2020-12 input schemas and the standard
annotations (readOnlyHint, destructiveHint, idempotentHint, openWorldHint).

Typical session of an AI client:
    dlnet_info -> dlnet_files -> dlnet_profile -> (dlnet_zoo, dlnet_check_spec: write own specs)
    -> dlnet_design (extra_specs / papers) -> dlnet_job (poll) -> dlnet_leaderboard
    -> dlnet_read_file (report.md, model.py) -> dlnet_train -> dlnet_predict -> dlnet_archive
"""

from __future__ import annotations

import base64
import http.client
import io
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from . import envsetup, manifest, service, trials
from .service import ServiceError

RESOURCE_FILES = {"report.md": "text/markdown", "leaderboard.md": "text/markdown", "model.py": "text/x-python",
    "architecture.svg": "image/svg+xml"}  # fmt: skip
DIAGRAM_LIMIT = 100_000  # characters of an SVG a tool returns
BUDGET = re.compile(r"^(\d+(?:\.\d+)?)(s|m|h|ep)$")
MAX_EPOCHS = 5000  # epochs one train / trial / sweep trial / epoch budget may ask for
S, I, B, N, O, A = (
    {"type": t} for t in ("string", "integer", "boolean", "number", "object", "array")
)
DATA_ARGS = {
    "data": {**S, "description": "dataset file in the workspace, e.g. data/train.csv (.csv, .npz, .npy, .mat)"},
    "plugin": {**S, "description": "force a plugin: tabular | image | timeseries | hsi | hsi_sr | segmentation | graph | recsys "
               "(default: detected from the file)"},
    "target": {**S, "description": "tabular: name of the target column"},
    "task": {**S, "enum": ["auto", "classification", "regression"], "description": "default auto"},
    "x_key": {**S, "description": "arrays (.npz): name of the inputs (default X)"},
    "y_key": {**S, "description": "arrays (.npz): name of the targets (default y)"},
    "gt": {**S, "description": "hyperspectral: ground-truth file (.mat / .npy) of the cube given as data"},
    "cube_key": {**S, "description": "hyperspectral: variable name of the cube in the .mat file"},
    "gt_key": {**S, "description": "hyperspectral: variable name of the ground truth in its file"},
    "patch": {**I, "description": "hyperspectral: spatial patch size (default 9)"},
    "pca": {**I, "description": "hyperspectral: PCA components kept (default 30; 0 = all bands)"},
    "split": {**S, "enum": ["pixel", "block"], "description": "hyperspectral: how train / test pixels are separated"},
    "scale": {**I, "description": "hsi_sr: upsampling factor (default 2)"},
    "sr_patch": {**I, "description": "hsi_sr: side of a high-resolution tile, a multiple of scale (default 32)"},
    "degrade": {**S, "enum": ["bicubic", "gauss"], "description": "hsi_sr: how the low-resolution input is simulated"},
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
    "dlnet_trials": out({"trials": {**A, "items": O}, "count": I}, ["trials"]),
    "dlnet_trial": out({"id": S, "status": S}),
    "dlnet_trial_curve": out({"rows": {**A, "items": O}}),
    "dlnet_trial_report": out(),
    "dlnet_trial_compare": out({"markdown": S}),
    "dlnet_trial_control": out(),
    "dlnet_sweep": out(),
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
    "dlnet_delete_run": out({"deleted": S, "files": I, "bytes": I}, ["deleted"]),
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
          "per_family": I, "seed": I, "cv_splits": I, "max_params": I,
          "device": {**S, "description": "auto | cpu | cuda | cuda:1 | mps"}, "threads": I,
          "papers": {**A, "items": S, "description": "paper cards (.yaml) or folders of cards in the workspace"},
          "paper_recipe": {**B, "description": "also train each paper network with its authors' recipe"},
          "extra_specs": {**A, "items": O, "description": "zoo specs to add to the candidates"},
          "meta_store": S, "wait": {**WAIT, "default": 45}}  # fmt: skip

TOOLS = [
    tool("dlnet_info", "DLNet service information",
         "Version, compute device, workspace layout, limits and the recommended order of the tools. Call it first.", {}),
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
         "into the original package; delete removes it.",
         {"trial": S, "action": {**S, "enum": ["cancel", "resume", "clone", "promote", "delete"]},
          "epochs": I, "seed": I, "device": S, "amp": {**S, "enum": ["auto", "off", "bf16", "fp16"]},
          "lr": {"type": "number"}, "wd": {"type": "number"}, "batch": I}, ["trial", "action"], RW),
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
download, dlnet_delete_run to clean up. A file over 5 MB is written in pieces with dlnet_write_file \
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
    raise ServiceError(f"unknown prompt {name!r}")


def _bound(x, items: int = 200, text: int = 5000):
    """A JSON value with long lists and strings cut (marked), so one tool result stays small."""
    if isinstance(x, dict):
        return {k: _bound(v, items, text) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [_bound(v, items, text) for v in x[:items]]
        return out + [f"... {len(x) - items} more"] if len(x) > items else out
    if isinstance(x, str) and len(x) > text:
        return x[:text] + f"... ({len(x) - text} more characters)"
    return x


def _seconds(budget: str) -> float | None:
    """Seconds of a wall-clock budget; None for an epoch budget."""
    m = BUDGET.match(str(budget).strip().lower())
    if not m:
        raise ServiceError(f"budget {budget!r}: use 90s, 10m, 2h or 400ep")
    v, unit = float(m.group(1)), m.group(2)
    return None if unit == "ep" else v * {"s": 1, "m": 60, "h": 3600}[unit]


def _pm(mean, noise, n_runs, source=None) -> str:
    """`mean ± noise`, or the mean alone for a single run (a spread of 0 would read as exact)."""
    if mean is None:
        return "-"
    if (n_runs or 0) <= 1:
        return f"{mean} (single run{', noise ' + str(noise) + ' from ' + str(source) if noise else ''})"
    return f"{mean} ± {noise}"


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    """Refuse to talk to a non-public address: checked on the address actually connected to, so a DNS
    answer that changes between the check and the request (DNS rebinding) cannot reach the intranet."""

    def connect(self):
        super().connect()
        ip = self.sock.getpeername()[0]
        if not ipaddress.ip_address(ip.split("%")[0]).is_global:
            self.sock.close()
            raise OSError(f"{self.host} connected to a non-public address ({ip}); refused")


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PublicHTTPSConnection, req)


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is a new request: it must be https too (its address is checked on connect)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError(f"redirect to a non-https URL refused: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_fetch_opener = urllib.request.build_opener(_PublicHTTPSHandler, _HttpsOnlyRedirect)


def _open(req, timeout):
    return _fetch_opener.open(req, timeout=timeout)


class Service:
    """Workspace + jobs + the tool handlers. One instance per server."""

    def __init__(self, workspace=None, sandbox: bool = True, max_jobs: int = 1, default_wait: float = 45.0,
                 max_budget: str = "12h", allow_fetch: bool = False, base_url: str | None = None):  # fmt: skip
        self._root = workspace or os.environ.get("DLNET_WORKSPACE") or "dlnet-workspace"
        self.sandbox, self.max_jobs = sandbox, max_jobs
        self.default_wait, self.allow_fetch, self.base_url = default_wait, allow_fetch, base_url
        self.max_budget = max_budget
        self.max_seconds = _seconds(max_budget)
        # the epoch limit: the server's own when it is given in epochs, else a fixed ceiling (an epoch
        # budget has no wall clock, so a wall-clock limit alone would not bound it)
        m = BUDGET.match(str(max_budget).strip().lower())
        self.max_epochs = int(float(m.group(1))) if m and m.group(2) == "ep" else MAX_EPOCHS
        self._ws: service.Workspace | None = None
        self._jobs: service.Jobs | None = None
        self._trials = None
        self._sweeps = None
        self._colab = None
        self._lock = threading.Lock()  # workspace / jobs creation
        self._torch = threading.Lock()  # one in-process torch tool at a time
        self.started = time.time()

    # the workspace is created on first use
    @property
    def ws(self) -> service.Workspace:
        with self._lock:
            if self._ws is None:
                self._ws = service.Workspace(self._root, self.sandbox)
            return self._ws

    @property
    def jobs(self) -> service.Jobs:
        ws = self.ws
        with self._lock:
            if self._jobs is None:
                self._jobs = service.Jobs(ws, self.max_jobs)
            return self._jobs

    @property
    def colab(self):
        from .colab import ColabService

        root = self.ws.root
        with self._lock:
            if self._colab is None:
                self._colab = ColabService(root)
            return self._colab

    @property
    def trials(self):
        from .trials import Trials

        ws, jobs, colab = self.ws, self.jobs, self.colab
        with self._lock:
            if self._trials is None:
                self._trials = Trials(ws, jobs, colab)
            return self._trials

    @property
    def sweeps(self):
        from .sweep import Sweeps

        tr = self.trials
        with self._lock:
            if self._sweeps is None:
                self._sweeps = Sweeps(tr)
            return self._sweeps

    def close(self) -> None:
        if self._colab is not None:
            self._colab.close()
        if self._jobs is not None:
            self._jobs.shutdown()

    # ------------------------------------------------------------------ dispatch

    def call(self, name: str, a: dict, progress=None, cancelled=None) -> dict:
        fn = (
            getattr(self, "tool_" + name.removeprefix("dlnet_"), None)
            if name.startswith("dlnet_")
            else None
        )
        if fn is None:
            raise KeyError(name)
        if not isinstance(a, dict):
            raise ServiceError("arguments must be an object")
        spec = next(t for t in TOOLS if t["name"] == name)["inputSchema"]
        unknown = sorted(set(a) - set(spec["properties"]))
        if unknown:
            raise ServiceError(
                f"unknown argument(s) {unknown}; {name} takes {sorted(spec['properties'])}"
            )
        missing = [k for k in spec["required"] if a.get(k) in (None, "")]
        if missing:
            raise ServiceError(f"missing required argument(s) {missing}")
        self._progress, self._cancelled = progress, cancelled
        return fn(a, progress or (lambda *_: None), cancelled or (lambda: False))

    # ------------------------------------------------------------------ small tools

    def tool_info(self, a, progress, cancelled):
        import torch

        from . import __version__, zoo
        from .zoo import families

        cuda = torch.cuda.is_available()
        return {
            "dlnet": __version__, "torch": torch.__version__,
            "gpus": envsetup.scan()["gpus"],
            "device": {"cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
                       "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                       "cpu_threads": os.cpu_count()},
            "workspace": {"root": str(self.ws.root) if not self.sandbox else "(server side)",
                          "layout": {"data/": "datasets and paper cards", "runs/": "one folder per design run",
                                     "jobs/": "job state and logs"},
                          "sandboxed": self.sandbox},
            "limits": {"max_parallel_jobs": self.max_jobs, "max_budget": self.max_budget,
                       "default_wait_seconds": self.default_wait, "write_file_bytes": service.WRITE_LIMIT,
                       "fetch_enabled": self.allow_fetch},
            "zoo": {"modules": len(zoo.OPS),
                    "families": {k: list(v[0]) for k, v in families.DOMAINS.items()}},
            "http": ({"upload": f"PUT {self.base_url}/files/data/<name>", "download": f"GET {self.base_url}/files/<path>"}
                     if self.base_url else None),
            "how_to": INSTRUCTIONS,
        }  # fmt: skip

    def tool_files(self, a, progress, cancelled):
        return self.ws.listing(
            a.get("folder") or ".", int(a.get("depth", 2)), int(a.get("limit", 300))
        )

    def tool_read_file(self, a, progress, cancelled):
        return self.ws.read_text(
            a["path"], int(a.get("offset", 0)), int(a.get("limit", 20000)), bool(a.get("tail"))
        )

    def tool_write_file(self, a, progress, cancelled):
        if (a.get("text") is None) == (a.get("base64") is None):
            raise ServiceError("give exactly one of `text` and `base64`")
        try:
            data = (
                a["text"].encode()
                if a.get("text") is not None
                else base64.b64decode(a["base64"], validate=True)
            )
        except (ValueError, AttributeError) as e:
            raise ServiceError(f"invalid content: {e}") from e
        if len(data) > service.WRITE_LIMIT:
            raise ServiceError(f"{len(data):,} bytes is over the {service.WRITE_LIMIT:,} byte limit of this tool; "
                               "send it in pieces (`offset`, `append`) or upload it over HTTP (PUT /files/data/<name>)")  # fmt: skip
        if a.get("offset") is not None or a.get("append"):
            return self.ws.write_chunk(a["path"], data, None if a.get("offset") is None else int(a["offset"]),
                                       bool(a.get("append")), bool(a.get("overwrite")))  # fmt: skip
        return self.ws.write(a["path"], data, bool(a.get("overwrite")))

    def tool_fetch(self, a, progress, cancelled):
        if not self.allow_fetch:
            raise ServiceError("downloads are disabled on this server (start it with --allow-fetch), "
                               "or upload the file: PUT /files/data/<name>")  # fmt: skip
        u = urllib.parse.urlsplit(a["url"])
        if u.scheme != "https" or not u.hostname:
            raise ServiceError("only https URLs are downloaded")
        try:
            addrs = {i[4][0] for i in socket.getaddrinfo(u.hostname, u.port or 443)}
        except OSError as e:
            raise ServiceError(f"cannot resolve {u.hostname}: {e}") from e
        for ip in addrs:
            if not ipaddress.ip_address(ip.split("%")[0]).is_global:
                raise ServiceError(f"{u.hostname} resolves to a non-public address ({ip}); refused")
        name = a.get("name") or Path(urllib.parse.unquote(u.path)).name or "download"
        if not service.NAME.match(name):
            raise ServiceError("name: letters, digits, '.', '_' and '-' only")
        dest = self.ws.path(f"data/{name}")
        if dest.exists() and not a.get("overwrite"):
            raise ServiceError(f"data/{name} exists; pass overwrite=true")
        cap, got = 4 * 1024**3, 0
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(a["url"], headers={"User-Agent": "dlnet-service"})
        try:
            with _open(req, 60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    got += len(chunk)
                    if got > cap:
                        raise ServiceError("download larger than 4 GB: refused")
                    f.write(chunk)
                    progress(got, None, f"{got / 1e6:.0f} MB")
                    if cancelled():
                        raise ServiceError("cancelled")
            tmp.replace(dest)
        except OSError as e:
            raise ServiceError(f"download failed: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)
        return {"path": self.ws.rel(dest), "bytes": got}

    # ------------------------------------------------------------------ in-process analysis

    def _namespace(self, a: dict):
        data = self.ws.path(a["data"], must_exist=True)
        gt = self.ws.path(a["gt"], must_exist=True) if a.get("gt") else None
        return types.SimpleNamespace(
            data=str(data), seed=int(a.get("seed", 0)), x_key=a.get("x_key"), y_key=a.get("y_key"),
            task=a.get("task", "auto"), target=a.get("target"), gt=str(gt) if gt else None,
            cube_key=a.get("cube_key"), gt_key=a.get("gt_key"), split=a.get("split", "pixel"), frac=None,
            patch=int(a.get("patch", 9)), pca=int(a.get("pca", 30)), block_size=16,
            scale=int(a.get("scale", 2)), sr_patch=int(a.get("sr_patch", 32)), degrade=a.get("degrade", "bicubic"),
        )  # fmt: skip

    def _prepare(self, a: dict):
        from . import plugins

        ns = self._namespace(a)
        try:
            p = plugins.get_plugin(a["plugin"]) if a.get("plugin") else plugins.route(ns.data)
        except (KeyError, ValueError, SystemExit) as e:
            raise ServiceError(f"plugin: {e}") from e
        with redirect_stdout(io.StringIO()):
            data = p.prepare(ns)
            prof = p.profile(data)
        card = {"n_train": prof.get("n_train")}
        if data.get("kind") in ("image", "segmentation") and data["Xtr"].dim() == 4:
            from .datacard import image_card

            card = image_card(data)
        return p, data, prof, card

    def tool_profile(self, a, progress, cancelled):
        with self._torch:
            p, _, prof, card = self._prepare(a)
        return {"plugin": p.name, "profile": _bound(prof), "data_card": _bound(card)}

    def tool_candidates(self, a, progress, cancelled):
        from . import advisor, seeds

        with self._torch:
            p, data, prof, card = self._prepare(a)
            with redirect_stdout(io.StringIO()):
                cands = p.generate(prof, int(a.get("per_family", 2)), 0) + p.generate_zoo(
                    data, prof, int(a.get("zoo", 24)), 0, True, 16
                )
                cands, _ = seeds.select(cands, card, 0, a.get("context", ""))
        table = advisor.candidate_table(cands)[: int(a.get("limit", 40))]
        for row, c in zip(table, cands, strict=False):
            row["spec"] = c.get("spec")
        inp = p.zoo_input(data)
        return {"plugin": p.name, "input": {"kind": inp[0], "dims": list(inp[1])} if inp else None,
                "data_card": card, "candidates": table}  # fmt: skip

    def tool_zoo(self, a, progress, cancelled):
        from .advisor import ops_catalogue
        from .zoo import KINDS, OPS

        kind = a.get("kind")
        if kind:
            if kind not in KINDS:
                raise ServiceError(f"kind {kind!r}: one of {list(KINDS)}")
            rows = ops_catalogue(kind)
        else:
            rows = [{"op": n, "kinds": list(o.kin), "params": o.space, "tags": sorted(o.tags),
                     "source": o.source} for n, o in OPS.items()]  # fmt: skip
        off, lim = max(int(a.get("offset", 0)), 0), max(1, min(int(a.get("limit", 40)), 200))
        more = off + lim < len(rows)
        return {"ops": rows[off : off + lim], "total": len(rows), "offset": off,
                "next_offset": off + lim if more else None, "more": more}  # fmt: skip

    def tool_check_spec(self, a, progress, cancelled):
        from . import zoo

        try:
            with self._torch:
                info = zoo.check(a["spec"], a["kind"], tuple(a["dims"]))
        except (ValueError, KeyError, TypeError) as e:
            return {"valid": False, "error": str(e)}
        out = {
            "valid": True,
            **{k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()},
        }
        if a.get("diagram"):
            from . import diagram

            cfg = {
                "spec": a["spec"],
                "input": {"kind": a["kind"], "dims": list(a["dims"])},
                "head": "none",
            }
            try:
                svg = diagram.svg(cfg)
                if len(svg) > DIAGRAM_LIMIT:
                    out["diagram_truncated"] = True
                    out["diagram_error"] = (f"the diagram is {len(svg):,} characters, over the {DIAGRAM_LIMIT:,} "
                                            "limit: left out (check a smaller spec)")  # fmt: skip
                else:
                    out["diagram_svg"] = svg
            except (ValueError, KeyError, TypeError) as e:
                out["diagram_error"] = str(e)
        return out

    # ------------------------------------------------------------------ jobs

    def _wait(self, job, a, progress, cancelled) -> dict:
        """Wait up to `wait` seconds for the job, reporting progress; then the job's description
        with its result when it has ended."""
        wait = a.get("wait")
        wait = self.default_wait if wait is None else float(wait)
        t0, last = time.time(), None
        while not job.done.is_set() and time.time() - t0 < wait and not cancelled():
            job.done.wait(min(2.0, max(wait - (time.time() - t0), 0.05)))
            tail = self.jobs.log_tail(job, 1)
            line = tail[0] if tail else job.status
            if line != last:
                last = line
            progress(round(time.time() - t0, 1), None, f"[{job.status}] {line}"[:300])
        return self._result(job, int(a.get("log_lines", 20)))

    def _result(self, job, log_lines: int = 20) -> dict:
        d = self.jobs.describe(job, log_lines)
        d["ok"] = job.status == "succeeded" if job.status in service.FINAL else None
        if job.status not in service.FINAL:
            d["next"] = (
                f"still {job.status}: call dlnet_job with job_id {job.id!r} (wait up to your tool timeout)"
            )
            return d
        if job.status == "succeeded":
            try:
                d.update(self._outcome(job))
            except (OSError, ValueError, KeyError) as e:
                d["ok"] = False
                d["result_error"] = f"the job ended but its result could not be read: {e}"
        return d

    def _outcome(self, job) -> dict:
        ws = self.ws
        if job.kind == "design":
            return self._board(ws.path(job.out))
        if job.kind == "plan":
            return {"plan": json.loads(ws.path(job.extra["plan"]).read_text())}
        if job.kind == "train":
            return {"package": job.extra.get("package"), **self._train_result(job)}
        log = (
            (self.jobs.log_path(job).read_text(errors="replace"))
            if self.jobs.log_path(job).exists()
            else ""
        )
        if job.kind == "export":
            p = ws.path(job.extra["export"])
            return {"format": job.extra["format"], "path": ws.rel(p),
                    "bytes": p.stat().st_size if p.exists() else None, **self._link(p)}  # fmt: skip
        if job.kind == "predict":
            p = ws.path(job.extra["out"])
            return {"predictions": ws.rel(p), "bytes": p.stat().st_size if p.exists() else None,
                    **self._link(p)}  # fmt: skip
        if job.kind == "paper":
            return {"output": log[-6000:], "run": job.out}
        return {}

    def _train_result(self, job) -> dict:
        """val / test / params of a finished training: the result.json that train.py writes into the
        trial's folder (core.report_final), else the closing row of its metrics.jsonl."""
        tid = job.extra.get("trial")
        if not tid:
            return {}
        self.trials.get(tid)  # brings an older package's scores from its log into metrics.jsonl
        d = self.trials.path(tid)
        f = d / "result.json"
        if f.exists():
            return json.loads(f.read_text())
        final = trials.read_metrics(d)["final"] or {}
        return {k: final[k] for k in ("val", "test") if k in final}

    def _link(self, p: Path) -> dict:
        if not self.base_url:
            return {}
        return {"url": f"{self.base_url}/files/{urllib.parse.quote(self.ws.rel(p))}"}

    def _board(self, out: Path) -> dict:
        f = out / "leaderboard.json"
        if not f.exists():
            raise ServiceError(f"{self.ws.rel(out)} has no leaderboard.json: not a finished design run "
                               "(see dlnet_jobs / dlnet_files)")  # fmt: skip
        b = json.loads(f.read_text())
        keys = (
            "rank",
            "name",
            "origin",
            "params",
            "flops",
            "roles",
            "group",
            "val_mean",
            "val_std",
            "val_noise",
            "noise_source",
            "n_runs",
            "n_splits",
            "epochs",
            "test",
            "test_std",
        )
        top = [{k: r.get(k) for k in keys if k in r} for r in b.get("top_k", [])]
        for r in top:
            if (r.get("n_runs") or 0) <= 1:  # one run has no spread: "0" would pass for exact
                r["val_std"] = r["test_std"] = None
                r["single_run"] = True
        for r in top:
            if r.get("name") and (out / r["name"]).is_dir():
                r["package"] = self.ws.rel(out / r["name"])
        md = out / "leaderboard.md"
        return {"run": self.ws.rel(out), "task": b.get("task"), "metric": b.get("metric"),
                "verdict": b.get("verdict"), "top_k": top, "reference": b.get("reference"),
                "papers": b.get("papers"), "warnings": b.get("warnings"), "budget": b.get("budget"),
                "leaderboard_md": md.read_text()[:12000] if md.exists() else None,
                "files": [e["path"] for e in self.ws.listing(self.ws.rel(out), 1, 60)["entries"]]}  # fmt: skip

    def _check_budget(self, budget) -> None:
        """Refuse a design budget over this server's limit. An epoch budget has no wall clock, so it
        is capped in epochs (MAX_EPOCHS, or the server's own epoch limit)."""
        sec = _seconds(budget)
        if sec is None:
            self._check_epochs(
                int(float(BUDGET.match(str(budget).strip().lower()).group(1))), budget
            )
        elif self.max_seconds is not None and sec > self.max_seconds:
            raise ServiceError(f"budget {budget} is over this server's limit ({self.max_budget})")

    def _check_epochs(self, n, label=None) -> None:
        """Refuse an epoch count over the server's limit (`dlnet_train`, trials, sweeps, epoch budgets)."""
        cap = self.max_epochs
        if n > cap:
            raise ServiceError(f"{label or str(n) + ' epochs'} is over this server's limit "
                               f"({cap} epochs; max budget {self.max_budget})")  # fmt: skip

    def _check_hp_epochs(self, hp: dict) -> None:
        if hp.get("epochs") not in (None, ""):
            try:
                n = int(float(hp["epochs"]))
            except (TypeError, ValueError) as e:
                raise ServiceError(f"epochs: {hp['epochs']!r} is not a number") from e
            self._check_epochs(n)

    def _design_argv(self, a: dict, cmd: str, out: Path) -> list[str]:
        """`dlnet design` (or `plan`) arguments for the tool arguments `a`."""
        ws = self.ws
        self._check_budget(a.get("budget", "5m"))
        ns = self._namespace(a)
        argv = [*service.python(), cmd, "--data", ns.data, "--out", str(out),
                "--budget", str(a.get("budget", "5m")), "--topk", str(int(a.get("topk", 3)))]  # fmt: skip
        flags = {"objective": "--objective", "goal": "--goal", "context": "--context", "seeds": "--seeds",
                 "target": "--target", "plugin": "--plugin", "device": "--device", "threads": "--threads",
                 "zoo": "--zoo", "evolve": "--evolve", "per_family": "--per-family", "seed": "--seed",
                 "cv_splits": "--cv-splits", "max_params": "--max-params", "rung_score": "--rung-score",
                 "rungs": "--rungs", "task": "--task", "x_key": "--x-key",
                 "y_key": "--y-key", "cube_key": "--cube-key", "gt_key": "--gt-key", "patch": "--patch",
                 "pca": "--pca", "split": "--split", "scale": "--scale", "sr_patch": "--sr-patch",
                 "degrade": "--degrade"}  # fmt: skip
        for k, flag in flags.items():
            if a.get(k) not in (None, ""):
                argv += [flag, str(a[k])]
        if ns.gt:
            argv += ["--gt", ns.gt]
        if a.get("meta_store"):
            argv += ["--meta-store", str(ws.path(a["meta_store"]))]
        if a.get("papers"):
            argv += ["--papers", *[str(ws.path(p, must_exist=True)) for p in a["papers"]]]
            if a.get("paper_recipe"):
                argv.append("--paper-recipe")
        if a.get("extra_specs"):
            out.parent.mkdir(parents=True, exist_ok=True)
            spec_file = out.parent / f"{out.name}.extra_specs.json"
            spec_file.write_text(json.dumps(a["extra_specs"]))
            argv += ["--extra-specs", str(spec_file)]
        return argv

    def tool_design(self, a, progress, cancelled):
        ws = self.ws
        out = ws.run_dir(a.get("name"))
        try:
            argv = self._design_argv(a, "design", out)
            job = self.jobs.submit(
                "design",
                argv,
                out=out,
                title=f"design {ws.rel(Path(self._namespace(a).data))} ({a.get('budget', '5m')})",
            )
        except BaseException:  # the name was reserved but no job owns it: give it back
            ws.release_run(out)
            raise
        return self._wait(job, a, progress, cancelled)

    def tool_plan(self, a, progress, cancelled):
        ws = self.ws
        a = {k: v for k, v in a.items() if k != "name"}
        save = ws.root / "jobs" / f"plan-{time.strftime('%m%d%H%M%S')}-{os.getpid()}.json"
        argv = self._design_argv(a, "plan", ws.root / "runs" / "_plan") + ["--save", str(save)]
        job = self.jobs.submit(
            "plan", argv, title=f"plan {ws.rel(Path(self._namespace(a).data))} ({a.get('budget', '5m')})",
            extra={"plan": ws.rel(save)},
        )  # fmt: skip
        return self._wait(job, {**a, "wait": a.get("wait", 120)}, progress, cancelled)

    def tool_job(self, a, progress, cancelled):
        job = self.jobs.get(a["job_id"])
        out = self._wait(job, {**a, "wait": a.get("wait", 0)}, progress, cancelled)
        if a.get("offset") is not None:
            out["log_page"] = self.jobs.log_from(job, int(a["offset"]))
        return out

    def tool_jobs(self, a, progress, cancelled):
        return {"jobs": self.jobs.listing(int(a.get("limit", 30)))}

    def tool_cancel(self, a, progress, cancelled):
        return self.jobs.describe(self.jobs.cancel(a["job_id"]), 5)

    def _run_folder(self, name: str) -> Path:
        ws = self.ws
        direct = ws.path(name)
        if (direct / "leaderboard.json").exists() or not service.NAME.match(name):
            return direct
        return ws.root / "runs" / name

    def tool_leaderboard(self, a, progress, cancelled):
        return self._board(self._run_folder(a["run"]))

    def _package(self, p: str) -> Path:
        pkg = self.ws.path(p, must_exist=True)
        if not (pkg / "config.yaml").exists():
            raise ServiceError(f"{self.ws.rel(pkg)} is not a package (no config.yaml); packages are the "
                               "top<k>_<name> folders of a run, see dlnet_leaderboard")  # fmt: skip
        return pkg

    def tool_package(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        cfg = json.loads((pkg / "config.yaml").read_text())
        report = pkg / "report.md"
        return {"package": self.ws.rel(pkg), "files": sorted(f.name for f in pkg.iterdir()),
                "config": cfg, "trained": (pkg / "model.pt").exists(),
                "report_md": report.read_text()[:8000] if report.exists() else None,
                "model_py": self.ws.rel(pkg / "model.py") if (pkg / "model.py").exists() else None}  # fmt: skip

    def tool_train(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        if not (pkg / "train.py").exists():
            raise ServiceError(f"{self.ws.rel(pkg)} has no train.py")
        ns = self._namespace(a)  # checks the data (and ground truth) paths
        if a.get("backend") == "colab" and a.get("confirm_upload") is not True:
            return self._needs_upload_consent(a, a["data"], 1, 1.0)
        hp = {k: a[k] for k in trials.FLAGS if a.get(k) not in (None, "")}
        self._check_hp_epochs(hp)
        t = self.trials.start(
            self.ws.rel(pkg),
            self.ws.rel(Path(ns.data)),
            hp,
            a.get("backend") or "local",
            promote=a.get("promote", True) is not False,
            options={"gpu": a.get("gpu")},
        )
        out = self._wait(self.jobs.get(t["job_id"]), a, progress, cancelled)
        self.trials.get(
            t["id"]
        )  # the weights of a succeeded trial are copied into the package here
        return {**out, "trial": t["id"]}

    def _needs_upload_consent(self, a, data: str, n_trials: int, hours_each: float) -> dict:
        """Colab copies the dataset to Google and spends compute units: say so and do nothing yet."""
        try:
            est = self.colab.estimate(n_trials, hours_each)
        except Exception as e:  # noqa: BLE001 - no login / no colab program: the estimate is only advice
            est = {"units": None, "error": str(e)}
        return {
            "status": "confirmation_required",
            "started": False,
            "uploads": data,
            "estimate": {**est, "trials": n_trials, "hours_each": hours_each},
            "message": f"backend colab uploads {data!r} to Google Colab and spends compute units; nothing was "
                       "started. Ask the person, then call again with confirm_upload=true",
        }  # fmt: skip

    def tool_colab_usage(self, a, progress, cancelled):
        out = self.colab.summary(fresh=bool(a.get("refresh")))
        if out["balance"] is not None:
            self.colab.record(
                {"balance": out["balance"], "rate": out["rate"], "assignments": out["assignments"]}
            )
        if a.get("estimate_trials"):
            out["estimate"] = self.colab.estimate(
                int(a["estimate_trials"]), float(a.get("estimate_hours") or 1.0)
            )
        return out

    def tool_env(self, a, progress, cancelled):
        act = a.get("action", "status")
        if act == "scan":
            return envsetup.scan()
        if act == "plan":
            return envsetup.plan(envsetup.scan())
        return envsetup.status()

    def tool_trials(self, a, progress, cancelled):
        rows = self.trials.listing(int(a.get("limit", 50)), a.get("status"), a.get("package"))
        return {"trials": rows, "count": len(rows)}

    def tool_trial(self, a, progress, cancelled):
        t = self.trials.get(a["trial"])
        t["recent"] = trials.read_metrics(self.trials.path(a["trial"]))["rows"][-5:]
        return t

    def tool_trial_curve(self, a, progress, cancelled):
        return self.trials.metrics(a["trial"], int(a.get("offset", 0)))

    def tool_trial_report(self, a, progress, cancelled):
        from . import report

        return report.build(self.trials, a["trial"])

    def tool_trial_compare(self, a, progress, cancelled):
        from . import report

        data = self.trials.compare(list(a["trials"]))
        return {**data, "markdown": report.compare_markdown(data)}

    def tool_sweep(self, a, progress, cancelled):
        from .sweep import parse_space

        act, sw = a.get("action", "list"), self.sweeps
        if act in ("plan", "start"):
            base = {k: a[k] for k in ("target", "epochs") if a.get(k) not in (None, "")}
            self._check_hp_epochs(base)
            for n in parse_space(a.get("space")).get("epochs", []):
                self._check_epochs(n)
            pk = a.get("packages") or []
            if act == "plan":
                items = sw.plan(
                    pk,
                    a.get("space"),
                    a.get("mode", "grid"),
                    int(a.get("n", 8)),
                    int(a.get("seeds", 1)),
                    base,
                )
                return {"trials": items, "count": len(items)}
            if not a.get("data"):
                raise ServiceError("start needs `data`")
            backends = a.get("backends") or ["local"]
            if "colab" in backends and a.get("confirm_upload") is not True:
                n = len(sw.plan(pk, a.get("space"), a.get("mode", "grid"), int(a.get("n", 8)),
                                int(a.get("seeds", 1)), base))  # fmt: skip
                each = float(a.get("hours_each", 0.25))
                return self._needs_upload_consent(a, a["data"], n if backends == ["colab"] else -(-n // len(backends)), each)  # fmt: skip
            return sw.start(pk, a["data"], a.get("space"), a.get("mode", "grid"), int(a.get("n", 8)),
                            int(a.get("seeds", 1)), base, a.get("backends") or ["local"], a.get("gpu") or "T4",
                            float(a.get("hours_each", 0.25)), int(a.get("local_slots", 1)),
                            bool(a.get("promote_best")))  # fmt: skip
        if act == "list":
            return {"sweeps": sw.listing()}
        if not a.get("sweep"):
            raise ServiceError(f"{act} needs `sweep`")
        sid = a["sweep"]
        return {"show": lambda: sw.get(sid), "rank": lambda: self._rank_of(sw.get(sid)),
                "cancel": lambda: sw.cancel(sid), "promote": lambda: sw.promote(sid),
                "delete": lambda: sw.delete(sid)}[act]()  # fmt: skip

    @staticmethod
    def _rank_of(g: dict) -> dict:
        return {"ranking": g["ranking"], "unranked": g["unranked"]}

    def tool_trial_control(self, a, progress, cancelled):
        act, tid = a["action"], a["trial"]
        if act == "cancel":
            return self.trials.cancel(tid)
        if act == "resume":
            return self.trials.resume(tid)
        if act == "promote":
            return self.trials.promote(tid)
        if act == "delete":
            return self.trials.delete(tid)
        hp = {k: a[k] for k in trials.FLAGS if a.get(k) not in (None, "")}
        self._check_hp_epochs(hp)
        return self.trials.clone(tid, hp)

    def tool_predict(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        if not (pkg / "model.pt").exists():
            raise ServiceError(
                f"{self.ws.rel(pkg)} has no trained weights (model.pt): run dlnet_train first"
            )
        manifest.verify(pkg)  # predict.py / model.py / core.py are the ones the export wrote
        data = self.ws.path(a["data"], must_exist=True)
        out = self.ws.path(a["out"]) if a.get("out") else pkg / "predictions.npy"
        argv = [
            *service.package_python(),
            str(pkg / "predict.py"),
            "--data",
            str(data),
            "--out",
            str(out),
        ]
        if a.get("device"):
            argv += ["--device", str(a["device"])]
        job = self.jobs.submit("predict", argv, cwd=pkg, out=pkg, title=f"predict {self.ws.rel(pkg)}",
                               extra={"out": self.ws.rel(out)})  # fmt: skip
        return self._wait(job, a, progress, cancelled)

    def tool_paper(self, a, progress, cancelled):
        if a["action"] not in ("check", "build"):
            raise ServiceError("action: check or build")
        if not isinstance(a["cards"], list) or not a["cards"]:
            raise ServiceError("cards: a non-empty list of card files")
        cards = [str(self.ws.path(c, must_exist=True)) for c in a["cards"]]
        argv = [*service.python(), "paper", a["action"], *cards]
        out = None
        if a["action"] == "build":
            out = self.ws.run_dir(a.get("name"), "papers")
            argv += ["--out", str(out)]
        try:
            job = self.jobs.submit("paper", argv, out=out, title=f"paper {a['action']}")
        except BaseException:
            self.ws.release_run(out)
            raise
        return self._wait(job, a, progress, cancelled)

    # ------------------------------------------------------------------ compare / explain / export

    def _entry(self, pkg: Path) -> tuple[dict, dict, Path]:
        """(leaderboard row of a package, leaderboard.json of its run, run folder)."""
        run = pkg.parent
        f = run / "leaderboard.json"
        if not f.exists():
            raise ServiceError(f"{self.ws.rel(pkg)} is not in a finished design run (no leaderboard.json "
                               f"in {self.ws.rel(run)}): see dlnet_leaderboard")  # fmt: skip
        b = json.loads(f.read_text())
        row = next((r for r in b.get("top_k", []) if r.get("name") == pkg.name), None)
        if row is None:
            raise ServiceError(f"{self.ws.rel(pkg)} is not a Top-K package of {self.ws.rel(run)}")
        return row, b, run

    def _flat(self, pkg: Path, row: dict, b: dict) -> dict:
        arch = {}
        if (pkg / "config.yaml").exists():
            arch = json.loads((pkg / "config.yaml").read_text()).get("arch") or {}
        e = {"package": self.ws.rel(pkg), "rank": row.get("rank"), "family": arch.get("family"),
             "origin": row.get("origin"), "roles": row.get("roles"), "params": row.get("params"),
             "flops": row.get("flops"), "val_mean": row.get("val_mean"), "val_noise": row.get("val_noise"),
             "noise_source": row.get("noise_source"), "n_splits": row.get("n_splits"),
             "test": row.get("test"), "test_std": row.get("test_std"), "epochs": row.get("epochs"),
             "n_runs": row.get("n_runs"), "group": row.get("group"), "trained": (pkg / "model.pt").exists()}  # fmt: skip
        if row.get("rank") == 1:
            e["verdict"] = b.get("verdict")
        return e

    def tool_compare(self, a, progress, cancelled):
        pkgs = [self._package(p) for p in a.get("packages") or []]
        run = None
        if a.get("run"):
            if pkgs:
                raise ServiceError("give `packages` or `run`, not both")
            folder = self._run_folder(a["run"])
            board = self._board(folder)
            pkgs = [self.ws.path(r["package"]) for r in board["top_k"] if r.get("package")]
            run = board["run"]
        if len(pkgs) < 2:
            raise ServiceError(
                "compare needs two or more packages (`packages`) or a `run` with a Top-K of two or more"
            )
        entries, metric = [], None
        for pkg in pkgs:
            row, b, _ = self._entry(pkg)
            metric = metric or b.get("metric")
            entries.append(self._flat(pkg, row, b))
        best = {}
        for key, hi in (("val_mean", True), ("params", False), ("flops", False)):
            vals = [(e[key], e["package"]) for e in entries if e.get(key) is not None]
            if vals:
                best[key] = (max if hi else min)(vals)[1]
        md = [
            "| package | family | params | MFLOPs | val (mean ± noise) | test | trained |",
            "|---|---|---|---|---|---|---|",
        ]
        for e in entries:
            t = e["test"]
            ts = ", ".join(f"{k} {v}" for k, v in t.items()) if isinstance(t, dict) else "-"
            fl = "-" if e["flops"] is None else format(e["flops"] / 1e6, ".1f")
            md.append(f"| {e['package']} | {e['family']} | {'-' if e['params'] is None else format(e['params'], ',')} | {fl} | {_pm(e['val_mean'], e['val_noise'], e['n_runs'], e.get('noise_source'))} "
                      f"| {ts} | {'yes' if e['trained'] else 'no'} |")  # fmt: skip
        return {
            "run": run,
            "metric": metric,
            "entries": entries,
            "best": best,
            "markdown": "\n".join(md),
        }

    def tool_explain(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        row, b, run = self._entry(pkg)
        rows = b.get("top_k", [])
        rk, metric = row["rank"], b.get("metric")
        facts = {"rank": rk, "of": len(rows), "val_mean": row.get("val_mean"), "val_noise": row.get("val_noise"),
                 "noise_source": row.get("noise_source"), "n_splits": row.get("n_splits"),
                 "test_std": row.get("test_std"), "n_runs": row.get("n_runs"), "epochs": row.get("epochs"), "group": row.get("group"),
                 "roles": row.get("roles"), "params": row.get("params"), "flops": row.get("flops"),
                 "test": row.get("test"), "origin": row.get("origin")}  # fmt: skip
        st = [
            (
                f"{pkg.name} is rank {rk} of {len(rows)} in {self.ws.rel(run)} "
                f"(metric {metric}, validation "
                f"{_pm(row.get('val_mean'), row.get('val_noise'), row.get('n_runs'), row.get('noise_source'))} "
                f"over {row.get('n_runs')} run(s), {row.get('epochs')} epochs)."
            )
        ]
        if row.get("roles"):
            st.append(f"Roles it holds: {', '.join(row['roles'])}.")
        for other in rows:
            if abs(other["rank"] - rk) != 1:
                continue
            rel = "above" if other["rank"] < rk else "below"
            gap = round(abs(other["val_mean"] - row["val_mean"]), 5)
            noise = max(row.get("val_noise") or 0, other.get("val_noise") or 0)
            same = other.get("group") == row.get("group")
            facts[f"{rel}_neighbour"] = {"name": other["name"], "val_mean": other["val_mean"], "gap": gap,
                                         "noise": noise, "same_group": same}  # fmt: skip
            st.append(
                f"{other['name']} ({rel}) has validation {other['val_mean']}: a gap of {gap} against a noise of "
                f"{noise}; "
                + (
                    "same indistinguishable group (the order between them is not significant)."
                    if same
                    else "a different group (the difference is larger than the noise)."
                )
            )
        if rk > 1 and rows[0].get("epochs") != row.get("epochs"):
            st.append(f"It was ranked at {row.get('epochs')} epochs; rank 1 at {rows[0].get('epochs')} "
                      "(models are ranked within the same epochs, more epochs first).")  # fmt: skip
        for key, label in (("params", "parameters"), ("flops", "FLOPs")):
            vals = sorted(r[key] for r in rows if r.get(key) is not None)
            if row.get(key) is not None and vals:
                pos = vals.index(row[key]) + 1
                facts[f"{key}_order"] = f"{pos} of {len(vals)} (1 = smallest)"
                st.append(f"{label}: {row[key]:,}, the {pos}. smallest of {len(vals)}.")
        ob = b.get("objective") or {}
        if ob.get("objective"):
            front = [r.get("family") for r in ob.get("pareto_front", [])]
            facts["objective"] = ob["objective"]
            st.append(
                f"The run's objective was {ob['objective']}; Pareto front (validation, parameters): {front}."
            )
        if rk == 1 and b.get("verdict"):
            v = b["verdict"]
            facts["verdict"] = v
            st.append(("It beats" if v.get("beats_reference") else "It does NOT significantly beat")
                      + f" the best reference ({v.get('best_reference')}): validation margin {v.get('val_margin')} "
                      f"vs noise {v.get('val_noise')}, test margin {v.get('test_margin')} vs noise {v.get('test_noise')}.")  # fmt: skip
        elif b.get("reference"):
            ref = max(b["reference"], key=lambda r: r.get("val", float("-inf")))
            st.append(f"Best reference {ref['name']}: validation {ref['val']} (this package: {row.get('val_mean')}). "
                      "The verdict is computed for rank 1 only.")  # fmt: skip
        for w in b.get("warnings") or []:
            st.append(f"Run warning: {w}")
        return {
            "package": self.ws.rel(pkg),
            "run": self.ws.rel(run),
            "rank": rk,
            "facts": facts,
            "statements": st,
        }

    def tool_export(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        if not (pkg / "model.pt").exists():
            raise ServiceError(
                f"{self.ws.rel(pkg)} has no trained weights (model.pt): run dlnet_train first"
            )
        fmt = a.get("format") or "onnx"
        ext = {"onnx": ".onnx", "torchscript": ".ts", "pt2": ".pt2"}.get(fmt)
        if ext is None:
            raise ServiceError("format: onnx, torchscript or pt2")
        data = self.ws.path(a["data"], must_exist=True)
        dest = pkg / f"model{ext}"
        argv = [*service.package_python(), str(pkg / "predict.py"), "--data", str(data), "--out",
                str(self.ws.root / "jobs" / f"export-{secrets.token_hex(3)}.npy"), "--export", str(dest)]  # fmt: skip
        if a.get("device"):
            argv += ["--device", str(a["device"])]
        job = self.jobs.submit("export", argv, cwd=pkg, out=pkg, title=f"export {self.ws.rel(pkg)} ({fmt})",
                               extra={"export": self.ws.rel(dest), "format": fmt})  # fmt: skip
        return self._wait(job, a, progress, cancelled)

    def tool_delete_run(self, a, progress, cancelled):
        run = self._run_folder(a["run"])
        rel = self.ws.rel(run)
        if run.parent != self.ws.root / "runs" or not run.is_dir():
            raise ServiceError(f"{a['run']!r} is not a run folder of runs/ (see dlnet_files runs)")
        for j in self.jobs.on_disk(100_000):  # also the jobs of other servers on this workspace
            if (
                j["status"] not in service.FINAL
                and j.get("out")
                and (self.ws.path(j["out"]) == run or run in self.ws.path(j["out"]).parents)
            ):
                where = "" if j["local"] else " in another server (stop it there)"
                raise ServiceError(
                    f"job {j['job_id']} ({j['status']}) still works in {rel}{where}: cancel it first (dlnet_cancel)"
                )
        files = [f for f in run.rglob("*") if f.is_file()]
        size = sum(f.stat().st_size for f in files)
        shutil.rmtree(run)
        return {"deleted": rel, "files": len(files), "bytes": size}

    # ------------------------------------------------------------------ resources

    def resource_list(self, cursor=None, page: int = 100) -> dict:
        """report.md, model.py, architecture.svg of every package and leaderboard.md of every run (MCP resources)."""
        runs = self.ws.root / "runs"
        items = []
        for r in (
            sorted((d for d in runs.iterdir() if d.is_dir()), key=lambda d: -d.stat().st_mtime)
            if runs.is_dir()
            else []
        ):
            for f in sorted(r.glob("leaderboard.md")) + sorted(r.glob("top*/*")):
                if f.name in RESOURCE_FILES and f.is_file():
                    rel = self.ws.rel(f)
                    items.append({"uri": f"dlnet://{rel}", "name": rel, "mimeType": RESOURCE_FILES[f.name],
                                  "size": f.stat().st_size})  # fmt: skip
        try:
            start = max(int(cursor or 0), 0)
        except (TypeError, ValueError) as e:
            raise ServiceError(f"cursor {cursor!r} is not one this server gave") from e
        res = {"resources": items[start : start + page]}
        if start + page < len(items):
            res["nextCursor"] = str(start + page)
        return res

    def resource_read(self, uri: str) -> dict:
        if not isinstance(uri, str) or not uri.startswith("dlnet://runs/"):
            raise ServiceError(
                f"unknown resource {uri!r}: dlnet://runs/<run>/... (see resources/list)"
            )
        full = self.ws.path(urllib.parse.unquote(uri.removeprefix("dlnet://")))
        if self.ws.root / "runs" not in full.parents:
            raise ServiceError(f"unknown resource {uri!r}: only files of runs/ are resources")
        if full.name not in RESOURCE_FILES or not full.is_file():
            raise KeyError(uri)
        text = full.read_bytes()[: service.TEXT_LIMIT * 4].decode("utf-8", errors="replace")
        if len(text) > service.TEXT_LIMIT:
            text = (
                text[: service.TEXT_LIMIT]
                + "\n... (cut: read the rest with dlnet_read_file offset)"
            )
        return {"contents": [{"uri": uri, "mimeType": RESOURCE_FILES[full.name], "text": text}]}

    def tool_archive(self, a, progress, cancelled):
        r = self.ws.archive(a["path"])
        return {**r, **self._link(self.ws.path(r["path"]))}
