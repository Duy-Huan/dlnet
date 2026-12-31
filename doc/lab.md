# Training Lab

Since v2.3, DLNet does not stop at "design and rank on a trial basis on CPU": designed networks are **really trained**, on this machine's GPU and/or on Google Colab, every parameter and measurement is recorded, and the report can be read on the web, in the CLI and through MCP.

## Trial: one training run

Each training run is a folder `<workspace>/trials/tr-YYMMDD-HHMMSS-xxxx/` (start time and four random digits; an id that is taken is never used twice):

| File | Contents |
|---|---|
| `trial.json` | source package, data, hyperparameters used (and the hyperparameters the design found), backend, device, status, job id |
| `metrics.jsonl` | one line per epoch `{epoch, train_loss, val, lr, seconds, gpu_mem_mb}`; the last line `{final: true, val, test}` |
| `last.pt` | checkpoint for `resume` (local backend only) |
| `package/` | copy of the package; `model.pt` after training finishes |
| `report.md`, `curves.svg` | rule-based analysis report (overfitting, convergence, noise, comparison with the design's estimate) and the curves |
| `colab.json` | (Colab) session name, GPU, stage, time |

```bash
dlnet trials train --package runs/x/top1_resmlp --data data/d.csv --target label --epochs 100 --lr 0.003
dlnet trials list --json          dlnet trials show TRIAL --json
dlnet trials curve TRIAL          dlnet trials report TRIAL --json
dlnet trials compare TRIAL TRIAL  dlnet trials resume|clone|promote|cancel|delete TRIAL
```

`--package` may be any folder of the workspace when you type the command, also the `dlnet_out/top1_*` of `dlnet design`; the dashboard, the MCP server and the jobs they start train packages under `runs/` only. A changed `train.py` is refused either way (`MANIFEST.sha256.json`). Ctrl+C, SIGTERM or a closed terminal stop the training; under `nohup` it goes on. `clone` uses the hyperparameters of its trial, not defaults that were promoted since; `promote` refuses a package that was designed again after the trial.

On the dashboard: the **Lab** page (list, live curves, comparing several trials, the Stop / Resume / Clone / Use weights buttons). Through MCP: `dlnet_train` (creates a trial), `dlnet_trials`, `dlnet_trial`, `dlnet_trial_curve`, `dlnet_trial_report`, `dlnet_trial_compare`, `dlnet_trial_control`. The same data serves all three ways, so AI can read the report without the interface. Cloning a Colab trial uploads its data again and spends compute units, so `dlnet_trial_control` (`clone`) asks first like `dlnet_train` does: nothing starts without `confirm_upload: true`. A Colab trial cannot be resumed; clone it.

A package exported before v2.3 has a `train.py` that does not accept `--lr/--wd/--batch`: rerun the design to get a new package (DLNet refuses with a clear message instead of a confusing error). The `core.py` of an old package is replaced automatically so that tracking works.

## GPU and self-installing PyTorch

`dlnet env scan|plan|setup|status [--dry-run] [--auto]` (MCP tool `dlnet_env`, the GPU card on the System page). DLNet scans `nvidia-smi` (GPU, memory, driver, highest CUDA), ROCm and Apple MPS, picks a `cu134` / `cu132` / `cu130` / `cu126` / `rocm7.2` / `cpu` wheel (one table, `envsetup.WHEEL_TABLE`; the first row the driver runs; `cu130` and `cu126` carry torch 2.14.1, which the plan says), checks that the index has the right torch version, then installs into `DLNET_ENV_DIR` (container: `/workspace/.env`, in the volume so it survives a restart; outside a container: `~/.dlnet/env`) and runs a matrix multiplication as a smoke test. Every process and every trial uses that directory first.

Container: a small image (CPU torch); when a GPU is detected, the first start runs `env setup --auto` by itself (`DLNET_AUTO_ENV=0` to turn it off). Give the container the GPU with `devices: nvidia.com/gpu=all` (Podman CDI, after `nvidia-ctk cdi generate`) or `gpus: all` (Docker); see `compose.yaml` and the Quadlet. With several GPUs: a new trial picks the least busy GPU.

## Google Colab

Requires `pip install google-colab-cli` (already in the container image; Linux and macOS, not Windows).

- **Sign in** right on the Lab page (or `dlnet colab login`): open Google's URL, approve, paste the code. DLNet never sees your password. In the container the token lives in the separate volume `/colab` (permissions 0600), apart from the workspace.
- **Run a trial**: `dlnet trials train --backend colab --gpu T4|L4|G4|H100|A100|cpu`, or choose "Google Colab" in the New training dialog. A job on this machine creates the session, uploads the package and data, runs `train.py`, downloads `metrics.jsonl` every 20 seconds (the curves update in near real time), downloads the result and **always stops the session** (even on error, when stopped, or when `colab new` gave no answer in time; three tries, then the log says that it still runs). A trial whose weights or last metrics could not be fetched is `failed`. Google can cut Colab off; the trial is then `failed` and keeps what was downloaded. Colab does not resume: use Clone.
- **Privacy**: the package and data leave this machine for Google. The dashboard lists the files with the estimated compute units and uploads nothing before you press **Upload and start**.
- **Compute unit monitoring** (`dlnet colab usage [--json]`, tool `dlnet_colab_usage`, the Colab card on the Lab page): balance, rate per hour, hours remaining, balance history (`lab/colab_usage.jsonl`), units spent by each trial, a list of sessions with a Stop button. Thresholds are set by you (`dlnet colab settings`): warn when under 10 units or under 1 hour remain, block new sessions under 2 units, at most 1 session at a time. If the output format of `colab` is unfamiliar, DLNet shows it verbatim with a warning instead of guessing.

## Hyperparameter sweeps

```bash
dlnet sweep plan --package runs/x/top1_a --package runs/x/top2_b --space "lr=0.001,0.003 wd=0.01,0.05" --seeds 3
dlnet sweep run  --package runs/x/top1_a --data data/d.csv --target label --space "lr=0.001,0.003" --seeds 3 \
                 --backends local,colab --local-slots 2 --hours-each 0.25 --promote-best
dlnet sweep list | show SWEEP | rank SWEEP | cancel SWEEP | promote SWEEP | delete SWEEP
```

Sweepable names: `lr`, `wd`, `batch`, `epochs`, `seed`, `amp`. Leave `--space` empty: the found lr x0.5, x1, x2. `--mode random --n 8` picks at random instead of a grid. Trials run in parallel on this machine and on Colab (Colab within the session limit); before running, the estimated compute units are compared with the balance and the sweep is refused if they are not enough.

Ranking: mean over seeds, only among configurations with the same number of successful seeds and the same epochs (the others are listed as `unranked` with the reason: one lucky seed does not beat three, and 5 epochs are not ranked against 50); each configuration is compared with the best one with a paired t-test (seed against seed), Holm correction. A single seed means "not tested", not "equal". `promote` writes the best configuration into the package's `best_hparams.json` (later trainings take it as the default) and copies the weights of the best trial. A sweep in which no trial succeeded ends `failed`. Promotion rule: automatic promotion (`dlnet_train`, `--promote-best`, sweep `promote`) replaces a package's weights only when the trial's best validation beats the score promoted before (kept in `lab/promoted.json`); `dlnet trials promote TRIAL` is an explicit request and always copies. `model.pt` and `preprocess.json` are swapped together. A resumed trial continues from its last checkpoint (`last.pt`: written after the first epoch, then every 5 epochs or 5 minutes, whichever comes first; `DLNET_CKPT_EVERY=1` writes it after every epoch) and drops the epochs after it from `metrics.jsonl` before replaying them; a trial stopped before its first epoch ended starts from epoch 1. MCP tool `dlnet_sweep`; the Lab page has a "Hyperparameter sweeps" card.

## What has not been verified in this version

CI and the development environment have no GPU or Colab account, so the following parts are only checked with simulations (a fake `nvidia-smi`, a fake `colab` program that runs the real `train.py`):

- installing real CUDA/ROCm torch and running on a real GPU;
- real Colab sign-in, sessions and compute units (the output format of `colab` was checked against the documentation, not tried on a real account);
- storing the token with `keyrings.alt` in a real container; building the image and showing the GHCR package.

Checklist to try on your machine:

1. `dlnet env scan` sees the right GPU; after `dlnet env setup` finishes, `dlnet env status` reports `cuda available`.
2. A short trial with `--device cuda`: `metrics.jsonl` has `gpu_mem_mb`, `report.md` names the GPU.
3. `dlnet colab login` (or the button on the Lab page), `dlnet colab usage` matches the figure on colab.research.google.com.
4. A trial `--backend colab --gpu T4 --epochs 3`: the session is created, the curves rise, the session is stopped when done (`dlnet colab sessions` is empty), the units consumed show on the trial.
5. Stop a Colab trial midway: the session is still stopped.
