# DLNet user guide

Contents: [1. Installation](#1-installation) · [2. First run](#2-first-run) · [3. Preparing data](#3-preparing-data) · [4. Running by problem type](#4-running-by-problem-type) · [5. Choosing the optimization objective](#5-choosing-the-optimization-objective) · [6. Context and seed selection](#6-context-and-seed-selection) · [7. Budget and cost limits](#7-budget-and-cost-limits) · [8. Reading the results](#8-reading-the-results) · [9. Retraining a baseline](#9-retraining-a-baseline) · [10. Learning from previous runs](#10-learning-from-previous-runs) · [11. Other commands](#11-other-commands) · [12. Troubleshooting](#12-troubleshooting)

Every option is in [cli.md](cli.md).

## 1. Installation

**No Python needed:** each release has Windows x64, Fedora (.rpm) and Ubuntu (.deb) installers and the npm launcher (macOS, ARM64 and portable builds: use npm, pip or the container; no new installers since v2.9.0). After installing, type `dlnet` in place of `python -m dlnet`; the scripts of an output package run with `dlnet run-script train.py ...`. See [install.md](install.md). Install from source as below when you need an NVIDIA GPU or want to modify DLNet.

Python 3.10–3.13 is required (CI runs the tests with 3.10, 3.11 and 3.12 on Linux; on Windows it installs DLNet, runs `dlnet selfcheck`, and builds, installs and uses the setup program).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# Machine WITHOUT an NVIDIA GPU: install the CPU torch FIRST (otherwise the next step downloads the multi-GB CUDA build)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt      # numpy, pandas, scipy, scikit-learn, threadpoolctl, torch (pinned)
python -m dlnet selfcheck            # about 20 seconds; prints "selfcheck OK"
```

The scripts `scripts/setup_env.sh` / `setup_env.ps1` do all the steps above.

Machine with an NVIDIA GPU: install the CUDA build of torch following the instructions at pytorch.org (for example `--index-url https://download.pytorch.org/whl/cu134`; `dlnet env plan` tells you which tag your driver can run), and check with `python -c "import torch; print(torch.cuda.is_available())"`. DLNet uses the GPU automatically when torch sees it (section 7).

## 2. First run

```bash
dlnet                                  # a short welcome: the commands to start with
dlnet doctor                           # python, torch, device, writable folder, a 5 second smoke design
dlnet quickstart                       # synthetic CSV -> design (1m, Top-2) -> leaderboard path + next commands
dlnet design -d my_data.csv -t label -b 5m -k 3
```

`start [--data PATH --target COL | --sample KIND] [--plugin KIND] [--task TASK] [--time COL] [--budget 1m] [--json]` is the guided first run. `PATH` is anything `dlnet import` reads: a table, a cube, a folder of pictures or recordings. It asks nothing and prints four steps:

1. the health checks of this computer;
2. what DLNet understood, read from your data: what the data are, what will be learned, how it will be judged, and what stays unseen until the end. When the data could mean something else (numbers that are few whole values, a table with a date, pictures without labels), it names the other meaning and the command for it. A table without `--target` stops here, with its columns and the complete command to run again;
3. the design run;
4. what came out: the best network next to the best simple method, whether a higher or a lower number is better, a verdict in one sentence with the statistics below it, at most three warnings, and the next commands for your data (a longer design, using the model on new data, the dashboard).

`--plugin`, `--task` and `--time` correct step 2 and mean the same as in `dlnet design`. `--json` prints the same facts as fields (`understood`, `result`, `next`). A short first run ranks roughly: when a simple method wins, `start` says so and gives the command with more time.

`doctor [--json] [--no-smoke] [--offline]` prints each check (python, install kind, torch, device, workspace, disk, ports, CA store, update server, agent CLIs, a smoke design) as ok / warn / fail with a fix hint and exits 0 (no fail) or 1; the same checks are the MCP tool `dlnet_doctor` and the dashboard first-run panel; every error the CLI prints ends with a `next:` line and an `[E-...]` id from the error catalog (`dlnet/errors.py`); `selfcheck` is the older 30 second end-to-end check. `info [--json]` prints the version, python, torch, device, workspace and install kind (pip, frozen, container). `dlnet completion bash|zsh|fish` prints a shell completion script generated from the CLI itself.

**First run in the dashboard.** `dlnet ui` on a workspace without a run shows a "First run" card on Home, the same three steps as `dlnet start` and driven by the same code: (1) the health checks of `dlnet doctor` (a failed check shows its fix, warnings do not block; press *Check again* after you fixed one), (2) the data: a built-in sample of any plugin, or a file of the workspace (upload one on the Files page) or a folder of pictures or recordings) with the same sentences as step 2 above (data too large to read while the page waits are described in the log of the run instead), (3) *Run* with the proposed budget (1m for a sample, 5m for your own data; you can change it), which starts an ordinary design job: *Open the live log* shows it on the Jobs page and *Open the results* leads to the Results page of the run. Each step states its state in words (to do, running, done, failed). The card disappears as soon as a run exists, *Close* hides it (the choice is remembered in the browser) and System, "show the First run card on Home", brings it back.

Short flags of `design` and `plan`: `-d` data, `-t` target, `-b` budget, `-o` out, `-k` topk. Defaults can come from the environment: `DLNET_BUDGET`, `DLNET_OUT`, `DLNET_DEVICE`; `--workspace` defaults to `$DLNET_WORKSPACE`, else the current folder.

**Scripts and agents.** Progress lines (`[plugin]`, `[budget]`, `[done]` ...) go to stderr. `design --json` and `plan --json` print only the result on stdout: for `design` the output folder, leaderboard paths, `top_k`, `beats_reference`, `warnings` and `artifacts` (notebook, LaTeX); `zoo`, `latex`, `paper check` and `doctor` also take `--json`.

**Exit codes** (same for every command):

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | a check or action failed (`doctor`, `selfcheck`, `paper`, `colab status` when colab is missing or not logged in) |
| 2 | usage or input error: bad option, missing file, unknown `--target` column, `notebook` / `latex` on a folder without `leaderboard.json` |
| 3 | data error: the file was read but cannot be used (for example too few rows) |
| 4 | no valid candidate (nothing generated, everything over `--max-params` / `--max-flops` / `--max-vram`, or every candidate failed) |
| 5 | the budget ended before any candidate finished training, so there is no Top-1 |

DLNet recognizes the data type by itself, prints each step (`[plugin]`, `[profile]`, `[datacard]`, `[reference]`, `[seeds]`, `[search]`, `[evolve]`, `[hparams]`, `[done]`, `[verdict]`) and writes the results to `dlnet_out/`. Open `dlnet_out/leaderboard.md` first. A model ranked on a short search is marked "ranked at N epochs, not trained to full budget" (leaderboard note, verdict section, `report.md`, `trained_to_full_budget` in `leaderboard.json`); re-train it with its `train.py` for the full recipe. `--final-share 0.3` reserves 30 % of the budget to retrain the Top-K with the full recipe right away: the leaderboard then has a "Final training" table (validation and test after the longer training); the ranking and verdict are still the search's. It helps only when the reserved share per model is well above the search epochs (about 480 epochs of budget or more); at `--budget 60ep` it did not help (`qa/reports/2.7.0/final-share/`). Hyperspectral `--split block` adds a warning that validation may not transfer to test.

**New design in the dashboard.** After you choose a file, the page asks "What do you want to do with it?" and shows one card per thing DLNet can do with this file: classify the pixels of a scene, make it sharper, fuse it with a multispectral image, remove noise or blur; for a folder of pictures and for a table with dates the cards that fit them. A card that is not possible says what is missing. Labels in a file next to the scene (`PaviaU.mat` and `PaviaU_gt.mat`) are found by their name. A file with only one use shows no question. The settings that matter for the card are on the page, every other option stays under "Advanced options"; an option you set there by hand wins over the card, and the page says so. `#/home/new?data=data/PaviaU.mat&task=super_resolution` opens a card directly.

Below the settings, **Where the score comes from** shows the parts of the run before it starts. A scene is drawn with its test and validation region as boxes (super-resolution, noise, blur), or with every training, validation and test pixel in its colour and one class map per part (classification). Striped pixels are used for nothing, chequered ones hold no measurement. When a file has no wavelengths, three of its bands stand for red, green and blue, so the colours are not true. Next to the picture: the samples per part, what the network sees, whether it can have seen something of the test part, and what another `--seed` changes. The card also says when validation or test has fewer than the 10 independent samples a verdict needs (a few pictures, a few spatial blocks): the run then ranks the networks but declares no win. Change the split, the patch size or the place of the test region (`--region-place`) and look again; choose the place before you see a score, not after. The parts are made by the same code as those of the run. A scene of more than 60 million values gets the numbers without the picture.

## 3. Preparing data

### I have ... -> run ...

Point `dlnet import PATH` (or `dlnet design --data PATH`, `plan`, `start`, `benchmark`) directly at the files or folders you already have. `dlnet import --check PATH` shows what DLNet understood before writing anything; when writing, it saves a `.npz` or `.csv` plus `FILE.origin.json` (source paths, SHA-256 digests, choices made, versions). When `design` imports a source, it caches the result inside the workspace and reuses it whenever the source has not changed.

| I have ... | Run ... | Installer & container | pip install (`import` extra) |
|---|---|---|---|
| Folder of images per class (`photos/cat/*.png`, `photos/dog/*.png`) or pre-split (`train/cat/`, `val/cat/`, `test/cat/`) | `dlnet design --data photos/ --budget 5m` (pre-split with a `test/` folder: `dlnet import split/ --only train,val`) | Included (`Pillow` bundled; EXIF orientation applied) | none for 8-bit PNG; `Pillow` for JPEG/WebP/16-bit |
| Paired image + mask folders (`images/` + `masks/` or `img/` + `label/`, matching stem or `_mask`/`_label`/`_gt`/`_seg`) | `dlnet design --data seg/ --budget 5m` | Included (`Pillow` bundled) | none for 8-bit PNG; `Pillow` for other image formats |
| Folder of images without labels (autoencoder) | `dlnet design --data frames/ --budget 5m` | Included (`Pillow` bundled) | none for 8-bit PNG; `Pillow` for other image formats |
| Folder of clean pictures, or one picture, to learn denoising, deblurring or enlarging | `dlnet design --data photos/ --plugin image_restoration --task denoising --budget 30m` ([details](#image-restoration-from-the-files-you-have)) | Included (`Pillow` bundled) | none for PNG (8 and 16 bit); `Pillow` for other image formats |
| Two folders with the same file names: `noisy`/`clean`, `input`/`target`, `blur`/`sharp`, `lq`/`gt` or `low`/`high` | `dlnet design --data pairs/ --budget 30m` | Included (`Pillow` bundled) | none for PNG (8 and 16 bit); `Pillow` for other image formats |
| Folder of images + CSV of file name and label/number | `dlnet design --data dataset/ --target label --budget 5m` | Included (`Pillow` bundled) | none for 8-bit PNG; `Pillow` for other image formats |
| Folder of WAV files per class (8/16/24/32-bit PCM) | `dlnet design --data wavs/ --budget 5m` (`--sample-rate` for mixed rates) | Included (stdlib `wave`) | none (stdlib `wave`) |
| Excel workbook (`.xlsx`) | `dlnet design --data table.xlsx --target y --budget 5m` | Included (`openpyxl` bundled) | `openpyxl` |
| Parquet table (`.parquet`) | `dlnet design --data table.parquet --target y --budget 5m` | Not bundled (prints one-line pandas -> CSV command) | `pyarrow` |
| CSV with free text and labels (`text, label`) | `dlnet design --data reviews.csv --plugin text --budget 5m` (`--plugin auto` reads it as text and prints how to keep `--plugin tabular`) | Included | none |
| CSV with a date column (`date, store, sales`, ISO or `DD/MM/YYYY`) | `dlnet design --data sales.csv --target sales --time date` (`--date-format dmy\|mdy` if ambiguous) or `dlnet import sales.csv --as forecasting --time date --series store --target sales` | Included | none |
| ENVI hyperspectral cube (`.dat`/`.raw`/`.img` + `.hdr`) | `dlnet design --data scene.dat --budget 10m` | Included (pure NumPy, memory-mapped) | none (pure NumPy, memory-mapped) |
| GeoTIFF / multi-page TIFF (`.tif`, `.tiff`) | `dlnet design --data scene.tif --budget 10m` (`--band-axis 0\|1\|2` if needed) | Included (`tifffile` bundled) | `tifffile` |
| HDF5 / HE5 / MATLAB 7.3 (`.h5`, `.he5`, `.mat`, incl. PRISMA HCO) | `dlnet import data.he5 --key <dataset>` (omit `--key` to list arrays; `--band-axis 0\|1\|2`; saves `wavelengths` in nm) | Included (`h5py` + HDF5 bundled) | `h5py` |
| NIfTI 3D volumes (`.nii`/`.nii.gz` class folders or folder + CSV) | `dlnet design --data scans/ --budget 10m` | Not bundled (prints one-line nibabel -> `.npz` command) | `nibabel` |

For a source or wheel pip install, add all optional import readers with `pip install -e ".[import]"` (or `pip install "dlnet[import] @ <wheel in the Release>"`); standalone installers and the product container already bundle `Pillow`, `openpyxl`, `tifffile` and `h5py` (`requirements-bundle.txt`). Images or volumes of different sizes (except for image restoration, where nothing is ever resized) are aligned using an explicit rule (`--resize-mode resize|crop`, `--size HxW` or `DxHxW`, default median size after EXIF orientation), never silently; files or folders that would exceed half of available RAM (`--max-ram-mb`) are refused with an estimate before loading; symlinks pointing outside the source folder are ignored with a note. When `design` imports a source, it prints `data for train.py: <path>` in the log, `leaderboard.md` and `report.md` so you know what file to pass to `train.py`, `predict.py`, `trials` or `sweep`.

### Native plugin formats

| Problem | File | Contents |
|---|---|---|
| Tabular | `.csv`, `.tsv` | one target column (`--target`); separated by `,`, `;` or a tab (found from the header), with decimal commas (`1,5`) when the separator is not a comma, in UTF-8 or the UTF-16 of a spreadsheet; text columns are encoded automatically; an empty cell or `inf` / `-inf` counts as a missing value (imputed from the training rows, with a warning for `inf`), and so does a cell that is not a number in a column of numbers; a row whose target is not a number is left out when the target is a quantity |
| Image classification / regression | `.npz` | `X` (N, H, W) or (N, H, W, C); `y` (N,). Text labels, or integers that are consecutive class codes (0..K−1 or 1..K) → classification, real numbers → regression; DLNet prints a warning when unsure, force it with `--task classification` / `--task regression` |
| Image segmentation | `.npz` | `X` as above; `y` (N, H, W) or (N, H, W, 1) integers with at least two classes, `-100` or a negative value = ignore |
| Autoencoder / VAE | `.npz` | only `X` (no `y`). To remove noise or blur, or to enlarge images, use image restoration (below) |
| Time series | `.npz` | `X` (N, T) or (N, T, C); `y` (N,) |
| Audio (`audio`, v2.8) | `.npz` | `wave` (N, T) or (N, T, C) windows; `y` (N,); `recording` (N,) = the recording each window was cut from (optional `sr`). The split keeps every recording whole; without `recording` each window counts as its own recording and DLNet warns |
| 3D volumes (`volume`, v2.8) | `.npz` | `vol` (N, D, H, W) or (N, D, H, W, C); `y` (N,); `subject` (N,) = the subject each volume came from. The split keeps every subject whole; without `subject` each volume counts as its own subject and DLNet warns |
| Video (`video`, v2.8) | `.npz` | `clip` (N, T, H, W) or (N, T, H, W, C): N clips of T frames; `y` (N,); `video` (N,) = the video each clip was cut from (optional). The split keeps every video whole; clips are read as volumes whose depth is time |
| Point sets (`pointset`, v2.8) | `.npz` | `points` (N, P, D): N sets of P points with D coordinates; `y` (N,); `object` (N,) = the object each set was sampled from (optional). The split keeps every object whole; the models do not depend on the order of the points |
| Text (`text`, v2.8) | `.npz` | `text` (N,) strings read character by character (vocabulary from the training documents, `--max-len` default 128) or `tokens` (N, L) integer ids (0 = padding); `y` (N,); `document` (N,) = the document of each row (optional). The split keeps every document whole; without `document` each row counts as its own document and DLNet warns |
| Anomaly detection (`anomaly`, v2.8) | `.npz` | `X` images and `anomaly` (N,) of 0/1 (1 = anomalous). The autoencoder learns normal images only; the leaderboard metric is AUROC of the reconstruction error (references: isolation forest, PCA residual). `predict.py` prints a score per image |
| Image regression | `.npz` | `X` images and a real-valued `y` (N,): a regression (RMSE, R2). Whole-number counts are read as classes unless `--task regression` is given |
| Several targets | `.csv` / `.npz` | CSV: `--target a,b`. NPZ: `y` of shape (N, K). Real-valued columns = multi-output regression (RMSE and mean per-output R2); all-0/1 columns (or `--task multilabel`) = multi-label classification (macro F1, `predict.py` writes one 0/1 column per label) |
| Forecasting (`forecasting`, v2.8) | `.npz` | `series` (T,) or (T, C): one long series. `--lookback L` samples are read, the next `--horizon H` are forecast. The split is in time order with a gap of H samples; the leaderboard also lists persistence (last value repeated) as the reference |
| Hyperspectral (HSI) | `.mat`, `.npz`, `.npy` | cube (H, W, bands) without NaN, and ground truth (H, W), `0` = unlabeled. A MATLAB 7.3 file (`save -v7.3`) is read the same way; a Python environment of your own needs the package `h5py` for it, the installed program brings it |
| Hyperspectral super-resolution (`hsi_sr`, v2.0) | `.npz` with `hr`, or `.mat` / `.npy` with `--plugin hsi_sr` | high-resolution cube (H, W, bands) or several cubes (N, H, W, bands); no labels needed |
| Image restoration (`image_restoration`, v2.21.0) | `.npz`, `.mat`, `.npy` | real pairs: `noisy` (or `input`) and `clean` (or `target`), the same shape (N, H, W) or (N, H, W, C), detected automatically; or clean images only: `X`, or one cube with `--cube-key`; or a folder of pictures, one picture, ENVI, GeoTIFF, HDF5 as they are; clean images with `--plugin image_restoration --task denoising`, `deblurring` or `super_resolution` |
| Graph | `.npz` | `X` (G, N, F) node features, `A` (G, N, N) adjacency, `y` (G,) |
| Recommender | `.npz` | `ids` (N, F) integers (for example user, item), `y` (N,) rating or click |

If the arrays have other names, use `--x-key`, `--y-key` (images, series) together with `--plugin`, or `--cube-key`, `--gt-key` (HSI). To choose the plugin instead of letting DLNet guess: `--plugin image_segmentation`.

Several samples of one patient, machine or session must not sit in training and test at once. Name the array that holds the id of each sample with `--group-key patient`: the split then keeps every group whole. It works for images, masks, series, graphs and interactions, and replaces the default array of audio, volumes, video, text and point sets; the other kinds refuse it.

Numbers are centred before they are stored in 32 bits, so map coordinates (a northing of 4600000 m) or a signal on a high level need no preparation. Complex arrays are refused: save the real and the imaginary part as two channels.

Example of creating an image file:

```python
import numpy as np

np.savez("images.npz", X=images.astype("float32"), y=labels.astype("int64"))  # images: (N, H, W, C)
np.savez(
    "images.npz", X=tensor.numpy().transpose(0, 2, 3, 1), y=labels
)  # from PyTorch: (N, C, H, W)
np.savez("signals.npz", X=tensor.numpy().transpose(0, 2, 1), y=labels)  # from PyTorch: (N, C, T)
```

The channels are the last axis. When the sizes look like the layout of PyTorch, DLNet asks in its first lines and in the warnings; it does not turn the array round. `y` holds class numbers or names, not one-hot rows (those are read as multilabel, with a warning). Spectra or signals of one channel, X (N, T), need `--plugin timeseries`; a table of features goes into a `.csv`.

## 4. Running by problem type

```bash
# image classification; segmentation masks; autoencoder
python -m dlnet design --data images.npz --budget 10m
python -m dlnet design --data masks.npz --budget 15m
python -m dlnet design --data images_only.npz --plugin image_reconstruction --budget 10m

# time series, graphs, recommender
python -m dlnet design --data series.npz --budget 10m
python -m dlnet design --data graphs.npz --budget 10m
python -m dlnet design --data interactions.npz --budget 10m

# hyperspectral: by default no two parts of the split share an input pixel
python -m dlnet design --data cube.mat --gt gt.mat --patch 9 --pca 30 --budget 10m
```

### Hyperspectral classification: which split for which claim (v2.20.0)

A network that looks at a patch of 9 x 9 pixels sees the neighbours of a pixel too. When a test pixel lies less than 9 pixels from a training pixel, the two patches share input, and the score says more about memory than about new ground. DLNet measures that share for every split and writes it into the leaderboard.

| You want to say | Use | Remember |
|---|---|---|
| "It works on ground it has not seen" | the default, `--split disjoint` | every class with enough room is in training, validation and test; pixels between the parts are left out; scores are lower than in most papers |
| "Under the protocol of paper X" | `--split pixel --train-per-class N` | optimistic: the leaderboard says so and declares no win |
| "Same number of labels, without the leak" | `--split disjoint --train-per-class N` | |
| "On the official training and test pixels" | `--split-file split.mat` | validation is taken from the training pixels |

```bash
# honest on new ground, and keep the split for the other methods of the table
dlnet design --data PaviaU.mat --gt PaviaU_gt.mat --patch 9 --budget 30m --save-split pavia_split.npz

# like the papers: 50 random training pixels and 10 validation pixels of every class, the rest is test
dlnet design --data Indian_pines_corrected.mat --gt Indian_pines_gt.mat --split pixel --train-per-class 50 --val-per-class 10 --patch 9 --budget 30m
```

- **Fractions or counts.** `--frac 0.25,0.15,0.6` (the default of `disjoint`) or `--train-per-class N` with `--val-per-class M` (default: M = N). With counts a small class gives at most half of its pixels for training and half of the rest for validation: the 20 pixels of Oats become 10 + 5 + 5. The shares of `disjoint` are targets: the test part gets what is left after the pixels between the parts are taken out.
- **Classes that are too small.** A class needs three groups of at least 5 pixels that are a patch apart. If it has no room for that, a warning names it with its size. `--small-classes keep-train` (the default) trains on it, so a map can still show it, but no score covers it; `drop` takes it out of the problem. The default keeps it because the classes of the model are then always those of the ground truth. A smaller `--patch` needs less room.
- **A split file** has two maps of the size of the ground truth, `train` and `test` (`TR` / `TE` also work), each pixel with its class number and 0 = not used; a map of 0 and 1 is fine too. Two files: `--split-file train.mat,test.mat`. The ground truth is needed as well; if you have only the maps: `numpy.save("gt.npy", numpy.maximum(train, test))`. A map `val` fixes the validation pixels. Without it DLNet takes a fifth of the training pixels of every class (or `--val-per-class M`) as one compact group and leaves out the training pixels that touch it; a class where that would cost more than half of its pixels gives none. If training and test overlap already, the validation pixels are drawn at random. The leaderboard says which of these happened.
- **`--save-split FILE`** (`.npz` or `.mat`) writes the maps `train`, `val` and `test`. Reading them with `--split-file` gives the identical split.
- **Several splits.** By default the finalists are ranked on three splits of `disjoint`; they share the test pixels and differ in training and validation. With `--split block` every split has its own test blocks, so no win can be declared: use `--cv-splits 1` with it, or `disjoint`.
- **Pixels per class** are in `leaderboard.md` and `profile.json` (`class_pixels`). Look at the smallest test number before you quote AA: with 5 test pixels one pixel is 20 % of that class.

Measured on the scenes of `examples/hsi` with `--patch 9`, seeds 0 to 4 (patch 5 and 13: `qa/reports/2.20.0/hsi-splits.md`):

| scene (classes) | split | classes missing in train / val / test | too small for the patch | labelled pixels left out | validation pixels |
|---|---|---|---|---|---|
| Pavia University (9) | `disjoint` | 0 / 0 / 0 | - | 12 to 15 % | 6452 to 7282 |
| Pavia University (9) | `block` | 0 / 0 to 2 / 0 | - | 46 to 57 % | 671 to 1825 |
| Salinas (16) | `disjoint` | 0 / 0 / 0 | - | 22 to 25 % | 10138 to 10926 |
| Salinas (16) | `block` | 0 / 2 to 6 / 0 | - | 38 to 55 % | 932 to 1660 |
| Indian Pines (16) | `disjoint` | 0 / 4 / 4 | 1, 7, 9, 16 | 44 to 50 % | 792 to 1665 |
| Indian Pines (16) | `block` | 3 to 5 / 6 to 10 / 2 to 4 | - | 46 to 55 % | 148 to 450 |
| Botswana (14) | `disjoint` | 0 / 0 / 0 | - | 18 to 21 % | 520 to 581 |
| Botswana (14) | `block` | 2 to 5 / 6 to 10 / 0 to 2 | - | 46 to 70 % | 72 to 163 |
| KSC (13) | `disjoint` | 0 / 1 / 1 | 7 | 19 to 21 % | 978 to 1065 |
| KSC (13) | `block` | 0 to 3 / 7 to 12 / 0 to 2 | - | 49 to 65 % | 11 to 126 |

No validation or test patch shares a pixel with a training patch in either split. On Indian Pines the classes 1, 7, 9 and 16 have no room for three parts at patch 9; class 16 has room with `--patch 5`.

**Hyperspectral image super-resolution (plugin `hsi_sr`, since v2.0).** Give it a **high-resolution** cube; DLNet creates the low-resolution input images itself with a known degradation (Wald protocol, the standard of HSI SR benchmarks), so every metric is measured against real pixels:

```bash
python -m dlnet design --data scene.npz --budget 20m                          # .npz with an hr array: plugin detected automatically
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --budget 30m
python -m dlnet design --data cave.npz --plugin hsi_sr --scale 2 --sr-patch 48 --degrade gauss
```

| Option | Default | Meaning |
|---|---|---|
| `--scale` | 2 | upscaling factor (2, 3, 4, ...) |
| `--sr-patch` | 32 | side of one high-resolution tile, must be divisible by `--scale`; low-resolution tile = `sr-patch / scale` ≥ 4 |
| `--degrade` | `bicubic` | `bicubic`: anti-aliased bicubic downscaling; `gauss`: Gaussian blur (sigma = scale/2) sampled at the centre of every block of `scale` x `scale` pixels. Before 2.19.2 even scales were half a pixel off, so their scores cannot be compared with newer ones. Since 2.20.0 also `moffat`, `airy`, `sinc`, `lorentzian2`, `kolmogorov`, `parabolic`, `aniso-gauss`: a blur with this kernel, sampled at the same place |
| `--sr-split` | `auto` | `region`: one fixed test region and one fixed validation region in every scene; `cube`: whole cubes, drawn with `--seed`; `tile`: tiles of one scene drawn with `--seed`, the split before 2.20.0; `auto`: `cube` from 5 cubes, else `region` (`tile` with a warning when a scene is too small for regions) |
| `--region-place` | 0 | where the default regions lie: 0 test at the start (top or left) and validation at the end of the longer side, 1 swapped, 2 and 3 the same along the shorter side. Each takes about 20 % of that side, in whole tiles, over the full width |
| `--test-region`, `--val-region` | | your own regions as `row,col,height,width` in pixels, for example `--test-region 0,0,128,320`; row and column are multiples of `--scale` |
| `--sr-stride` | half a tile | distance of the training patches; smaller than `--sr-patch` means they overlap (a whole tile with `--sr-split cube`) |
| `--blur-sigma`, `--blur-size` | scale/2, 4 sigma to each side | width of the kernel in high-resolution pixels, and side of its window (even for an even scale, odd for an odd one). The width of every kernel is that of a Gaussian with this sigma at half of the peak, so two kernels with one sigma differ in shape only |
| `--blur-sigma2`, `--blur-angle` | sigma/2, 45 | `aniso-gauss`: sigma across the main direction, and that direction in degrees |
| `--noise-snr` | none | white Gaussian noise on the low-resolution cube, in dB per band |
| `--valid-max`, `--keep-invalid` | | values that are not measurements, see below |
| `--cube-key` | | name of the cube array if the file has several arrays (default: `hr`, then the only 3-D / 4-D array) |
| `--task fusion` | | LR-HSI + HR-MSI fusion (below); the default is single-image super-resolution |
| `--diffusion-steps` | 0 | conditional diffusion (SR3 training, DDIM sampling with this many steps, 1 to 1000); 0 turns it off. Not combined with `--task fusion` |
| `--msi-bands` | 4 | fusion: channels of the simulated multispectral image |
| `--msi-response` | | fusion: spectral response (msi channels x bands) as `.npy`, `.npz` (array `response`) or `.mat`; default: the bands cut into contiguous groups with orthonormal rows. Or the name of a sensor: `ikonos3`, `ikonos4`, `worldview2` (8 channels), `worldview3` (16 channels) |
| `--wavelengths` | array `wavelengths` of the data file | fusion with a named sensor: the wavelength of every band in nm (text, CSV, `.npy`, `.npz` or `.mat`) |
| `--msi-noise-snr` | none | fusion: white Gaussian noise on the multispectral image, in dB per channel |

**Which options for a paper** (v2.20.0). The defaults are a fixed test region, a margin and overlapping training patches. What is left to choose is the degradation, and a paper should show more than one, because the order of methods changes with the blur (HyperBench, arXiv:2605.21671):

```bash
# single image: a scene, x4, Gaussian blur and 30 dB noise; then the same with another kernel and another place of the regions
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --degrade gauss --noise-snr 30 --seeds 3 --budget 60m --out runs/pavia_x4_gauss
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --degrade moffat --noise-snr 30 --seeds 3 --budget 60m --out runs/pavia_x4_moffat
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --degrade gauss --noise-snr 30 --region-place 1 --seeds 3 --budget 60m --out runs/pavia_x4_place1

# fusion: x8, four IKONOS-like channels, noise on both images. PaviaU.mat has no wavelengths: its 103 bands cover 430 to 860 nm
python -c "import numpy as np; np.savetxt('pavia_nm.txt', np.linspace(430, 860, 103))"
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --task fusion --scale 8 --degrade gauss --msi-response ikonos4 \
    --wavelengths pavia_nm.txt --noise-snr 30 --msi-noise-snr 40 --seeds 3 --budget 60m --out runs/pavia_fusion_x8
```

`leaderboard.md` lists the conditions under "Data protocol", in sentences you can use in the paper; `profile.json` and the `config.yaml` of every package hold them too, and `train.py` repeats them. Scales 8, 16 and 32 need larger tiles: at least `4 x scale`, so `--sr-patch 64` for x16 and `--sr-patch 128` for x32. Few such tiles fit into one scene (PaviaU x32: 2 test tiles), so use large or several scenes there. Networks for x16 and x32 are large, because the last layer makes `bands x scale^2` channels.

- **Split**: from 5 cubes up, whole cubes go to train / val / test (60/20/20), so the test score is on **unseen scenes**; with fewer, every scene has a fixed test region and a fixed validation region (since 2.20.0). The regions do not depend on `--seed`: the seed changes the training only. Training patches keep a margin from both regions that is as wide as the reach of the blur, so no training input or target contains a pixel of them. The low-resolution image is made from the whole scene, as a sensor would. **A region is restored in one piece**: every method gets the low-resolution image of the whole region, and the scores are taken over its blocks of `--sr-patch` pixels. A network that takes images of any size gets the region (or large windows of it); one that only takes its training tile gets overlapping windows, of which only the inner part counts. DLNet finds out which by trying; `train.py` prints the answer in the line `scored:`. Before, every tile was restored alone and had a wrong border on each side, which cost 0.2 to 0.3 dB on PaviaU x4 and changed the order of close methods, so **scores of runs made before this change are not comparable**; packages of older versions keep their own code. With `--sr-split cube` whole cubes are restored in one piece in the same way. With `--sr-split tile` the neighbours of a test tile are training tiles, so each tile is still restored alone. The test is still on the **same scene** (DLNet prints a warning), neighbouring tiles of one region are not fully independent, and the place matters: on PaviaU x4 bicubic interpolation has 29.4, 29.1, 27.5 and 30.3 dB at the places 0 to 3. Compare methods at one place, and repeat with another place to see whether the order holds. Up to 2.19 the tiles were drawn at random with the seed; `--sr-split tile` repeats such a number.
- **Value scale**: divided by the maximum of the training patches, so PSNR is computed with peak 1 as in the papers.
- **Invalid values** (since 2.20.0): NaN, fill values (-9999, 65535, ...), a group of numbers farther from all others than those are apart, and pixels with one value in every band are not measurements. They do not set the value scale, and tiles that would see one are left out; the run says what was found. Example: KSC holds 65509 to 65535 among reflectances up to 1244, which are small negative numbers stored as unsigned integers. With them the scale was 65535 and bicubic interpolation "reached" 58 dB; after `cube.astype('int16')` it is 25.6 dB. `--valid-max` sets a limit by hand (saturated values next to normal ones are not found by themselves); `--keep-invalid` takes every number as it is. A clean scene gives the same numbers with and without this check.
- **Noise**: SNR = 10 log10(mean(x^2) / sigma^2) per band, x being the noise-free training tiles in the units of the file. One noise level per band holds for the whole scene, as in a sensor, so a darker test region has a lower SNR. The noise is the same in every run; the target stays clean.
- **Metrics**: MPSNR (mean per-band PSNR, the main metric), MSSIM, SAM (spectral angle, degrees), ERGAS, RMSE.
- **Classical baselines**: nearest, bilinear and bicubic interpolation, and (since 2.20.0) iterative back-projection (Irani and Peleg 1991), all on the same region in one piece. Back-projection is not trained but knows the blur, as your network does: on PaviaU x4 it is 0.6 dB above bicubic interpolation, with a Gaussian blur and noise (30 dB) 0.9 dB, so a gain over bicubic alone proves little. A network is accepted when it beats the best of them on the same blocks ("Reading the results"). Next to the PSNR of the pooled error (`psnr`, the score) every report has the mean of the PSNR and SSIM of the single images (`psnr_image`, `ssim_image`), as most papers average, and the universal image quality index (`uiqi`, Wang and Bovik 2002).
- **Model families**: `srcnn` (SRCNN), `vdsr` (VDSR), `edsr` (EDSR), `rcan` (RCAN), `sspsr` (the spatial–spectral block of SSPSR, without band grouping), `fcnn3d` (3D-FCNN), `swinir` (SwinIR residual Swin blocks: shifted-window attention), `mst` (MST++ spectral-wise attention blocks), `lowrank` (CP-factorised convolution plus a low-rank spectral subspace correction), `unfold` (unrolled proximal gradient: the blur + decimation operator as data term, a learned conv prox per stage), plus architectures from the zoo (`--zoo`) that keep the spatial size. Fusion blocks for LR-HSI + HR-MSI (`fuse_concat`, `fuse_gated`, `fuse_cross_attn`, `fuse_inject`, `fusion_out`) are in the zoo (`dlnet zoo`); `design --plugin hsi_sr --task fusion` assembles them (packed `[hsi | msi]` input). Every network ends with an `srN` head: 3x3 conv → pixel shuffle ×N, adding the bicubic-interpolated input image (global residual). The loss is L1, the augmentation is flip / transpose (the 8 dihedral operations) applied to the input and target images simultaneously.
- **Expectations** (measured on Salinas and Indian Pines, `qa/reports/v2.0.0/`): bicubic interpolation is a tough opponent. With one scene and 10 minutes of CPU, the best network only equals or beats bicubic by a few tenths of a dB; fully training the top-1 package (`train.py`, 100 epochs) beats bicubic by 0.55 dB on Salinas ×4. Use multiple scenes, a large budget or a GPU.

<a id="super-resolution-start"></a>
**Start from back-projection (`--sr-base`, since 2.20.0).** A super-resolution network does not make the whole image: it adds a correction to a simple enlargement of the input. By default that is bicubic interpolation, which knows nothing about the blur. With `--sr-base back-projection` it is the back-projection reference: the same known blur and the same number of iterations, chosen once on the validation tiles. An untrained network then equals that reference, and training only has to learn what it still misses.

```bash
python -m dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --sr-base both --budget 30m
```

`bicubic` (default) keeps every earlier result as it was; `back-projection` starts every network from it; `both` makes the start one more setting of each candidate, and validation decides. Measured as a suite ("Many scenes and conditions in one table") with the `edsr` network, x4, 60 epochs, on one GPU: PSNR of the test region, restored in one piece, mean of three seeds (standard deviation at most 0.03 dB):

| scene | condition | bicubic start | back-projection start | back-projection alone (iterations) | bicubic alone |
|---|---|---|---|---|---|
| PaviaU | `bicubic` | 29.96 | **30.04** | 29.94 (50) | 29.39 |
| Salinas | `bicubic` | 45.97 | 46.07 | **46.08** (100) | 45.66 |
| KSC | `bicubic` | 25.93 | 25.98 | **25.99** (100) | 25.65 |
| Botswana | `bicubic` | 39.86 | **40.04** | 39.72 (50) | 39.40 |
| Indian Pines | `bicubic` | 40.14 | 40.57 | **40.64** (8) | 40.16 |
| PaviaU | `gauss`, 30 dB noise | **29.79** | 29.57 | 29.42 (3) | 28.54 |
| Salinas | `gauss`, 30 dB noise | **44.99** | 43.52 | 43.50 (3) | 44.26 |
| KSC | `gauss`, 30 dB noise | 25.86 | **25.91** | 25.88 (5) | 25.20 |
| Botswana | `gauss`, 30 dB noise | **39.23** | 38.96 | 38.61 (1) | 38.59 |
| Indian Pines | `gauss`, 30 dB noise | 37.29 | 37.29 | 37.19 (0) | 37.19 |

- **When it helps**: without noise. It was better than the bicubic start on all five scenes, by 0.05 to 0.43 dB. Back-projection alone stays hard to beat: on three of the five scenes no network passed it. Keep its row in your table.
- **When it hurts**: with noise. The iterations amplify it: on three of the five scenes the network lost 0.2 to 1.5 dB, and the spectral angle rose (PaviaU from 5.3 to 6.1 degrees, Salinas from 2.4 to 3.6). DLNet says so when the data have `--noise-snr`; use `both` there. On Indian Pines validation chose 0 iterations, which is the bicubic start.
- **What it does not show**: five scenes, one test region each. The test over scenes needs at least six, and Indian Pines has only 4 test blocks.
- **Where you see it**: `-ibp` in the name of a network (`top1_edsr-ibp`), a line under the leaderboard and in `report.md` with the number of iterations, and the protocol lines of `profile.json`. The package holds the iterations and the blur in `config.yaml`; `train.py` and `predict.py` do not choose again.
- **It needs a known blur**: refused for `--task fusion`, `--diffusion-steps`, denoising, deblurring and real pairs. It works the same for `--plugin image_restoration --task super_resolution`.
- **Time**: the images of the training tiles are made once and kept in memory. On PaviaU x4 (400 training tiles, `edsr`, 4 CPU threads) that took 1 to 9 seconds, and an epoch then takes 1 to 1.3 times as long as before. Without that, 50 iterations made an epoch 6 to 11 times longer. Above 2 GB of images, and with noise that is new in every epoch (`image_restoration`), they are made in every step instead.
- **Directional blurs** (`aniso-gauss`, `motion`): training tiles are not flipped for a network with this start, because a flipped tile has another blur.

- **Prediction**: `predict.py --data low_res_cube.npy --out sr.npy` takes a **low-resolution** cube (H, W, bands) of any size, and returns a cube (H·scale, W·scale, bands) in the original scale. It restores the cube by the rule of the test score: in one piece when the network takes it, else in overlapping windows of which only the inner part is used, so there are no seams from averaged borders.
- **Fusion** (`--task fusion`, v2.6.0): the same cube is the ground truth; the low-resolution cube is simulated as above and a multispectral image msi = R x is simulated on the high-resolution grid with a spectral response R (a file, or the documented default). Splitting, scaling (training part only) and metrics are the same as for single-image super-resolution; the MSI uses the training constants, so nothing of validation or test reaches training. The network input is the packed state `[bicubic-upsampled low-resolution cube | MSI]` on the high-resolution grid; the `fuse` head adds the HSI part back, so an untrained network is the bicubic baseline. Families: `fusion_concat`, `fusion_gated`, `fusion_attn`, `fusion_inject`, `fusion_hybrid` (blocks of the zoo: `fuse_concat`, `fuse_gated`, `fuse_cross_attn`, `fuse_inject`). Classical references: interpolation of the low-resolution cube, and `lowrank_subspace_fusion`, a per-pixel low-rank least-squares fusion whose subspace comes from the training pixels and whose rank and prior weight are picked on validation. The free zoo grammar is not used (it would break the packed state). Prediction: `predict.py --data low_res_cube.npy --msi msi.npy` takes both inputs (the MSI on the high-resolution grid, in the same units as the cube). A named sensor is an approximation: smooth curves through half of the peak at the band edges published by ESA, not the response tables of the vendor. The MSI is simulated, so a fusion score says how well the network inverts your response and degradation, not how it handles a real sensor pair.

**Image restoration (plugin `image_restoration`, since v2.21.0): denoising, deblurring and super-resolution** of photos, grey images and cubes. Give clean images and name the task; DLNet makes the degraded input itself, so every score compares with real pixels. A file with real pairs (`noisy` and `clean`) is used as it is and needs neither `--plugin` nor `--task`.

<a id="image-restoration-from-the-files-you-have"></a>
*From the files you have.* No conversion is needed:

```bash
python -m dlnet start --data photos/ --task denoising                       # first look: five minutes of design
python -m dlnet design --data photos/ --plugin image_restoration --task denoising --budget 30m    # a folder of clean pictures
python -m dlnet design --data photo.png --plugin image_restoration --task denoising --budget 30m  # one picture, split by regions
python -m dlnet design --data pairs/ --budget 30m                           # pairs/noisy/001.png and pairs/clean/001.png
python -m dlnet design --data scene.tif --plugin image_restoration --task denoising --budget 30m  # a cube: also ENVI, HDF5, HE5, MATLAB 7.3
python -m dlnet import photos/ --as image_restoration --out photos.npz      # only write the file, to look at it
```

- **Pictures are never resized**, because resizing removes the noise and the fine detail a network should learn to restore. Pictures of different sizes are cut into pieces of one size; DLNet prints the size and how many percent of the pixels are used.
- **All pieces of one photo stay together** in training, validation or test. With fewer than five photos there are not enough to keep whole ones apart, so the regions of the photos are split instead; the test pixels are unseen then, the scenes are not.
- **Pairs** are matched by file name. A picture without its partner is an error that names the file. `low`/`high` is only read as a pair when the two pictures show the same scene.
- 16-bit pictures keep their 16 bits. A transparency channel is dropped, and DLNet says so.
- **JPEG** pictures already carry the marks of their compression, so "clean" means "as the JPEG shows it". Use PNG, TIFF or camera originals when you have them.

The imported file path is printed as `data for train.py`; pass it to the package's `train.py`. `predict.py` takes one degraded picture directly.

*Denoising photos.* `photos.npz` holds `X` (N, H, W, 3), 8-bit:

```bash
python -m dlnet design --data photos.npz --plugin image_restoration --task denoising --noise-sigma 25 --budget 30m --out runs/denoise
cd runs/denoise/top1_*                                            # the best package
python train.py --data ../../../photos.npz --epochs 100           # full training, same split and same test noise
python predict.py --data noisy.png --truth clean.png --out restored.png
```

*Deblurring*, a motion of 15 pixels at 30 degrees and a little noise (without noise, inverting the blur is almost exact and says nothing about a camera):

```bash
python -m dlnet design --data photos.npz --plugin image_restoration --task deblurring \
    --degrade motion --blur-length 15 --blur-angle 30 --noise-sigma 2 --budget 30m --out runs/deblur
```

*Denoising a hyperspectral cube*, first white noise, then the mixture of the QRNN3D paper:

```bash
python -m dlnet design --data PaviaU.mat --plugin image_restoration --task denoising --noise-sigma 25 --budget 30m --out runs/pavia_25
python -m dlnet design --data PaviaU.mat --plugin image_restoration --task denoising --noise mixture --budget 30m --out runs/pavia_mixture
```

| Option | Default | Meaning |
|---|---|---|
| `--task` | none | `denoising`, `deblurring` or `super_resolution`. Not guessed, because it decides what is simulated |
| `--noise-sigma` | 25 for denoising, else no noise | standard deviation on the 0-255 scale, whatever the units of the file. For noise per band a list to draw from (default `10,30,50,70`) |
| `--noise-snr` | | instead of a level: SNR in dB per band |
| `--noise` | `white` | for cubes also `per-band`, `stripes`, `deadlines`, `impulse`, `mixture` (formulas: `doc/algorithms.md` 3f) |
| `--degrade` | none (`bicubic` for super-resolution) | the blur; deblurring needs one: `gauss`, `motion`, or any kernel of `hsi_sr` |
| `--blur-sigma` | 1.6 (scale / 2 for super-resolution) | width of the blur in pixels |
| `--blur-length`, `--blur-angle` | 9, 45 | `motion`: length in pixels, direction in degrees from the columns to the rows |
| `--scale` | 2 | super-resolution only |
| `--sr-patch`, `--sr-stride` | 32, a whole patch (half a patch with regions) | side and distance of the training patches |
| `--group-key` | | array with one label per image: images of one group (a video, a patient, the crops of one photo) stay in one part |
| `--sr-split`, `--region-place`, `--test-region`, `--val-region`, `--valid-max`, `--keep-invalid` | | as for `hsi_sr` |

- **Split**: whole images from 5 on (60/20/20 with the seed), scored whole; if they have more than 8 million pixels together, their middle. Fewer images: fixed regions of each, restored in one piece and scored by blocks, as for `hsi_sr` (before, tile by tile: PaviaU with noise of level 25, non-local means 30.46 dB then, 31.13 dB now).
- **Noise**: validation and test noise is drawn once per image, so it is the same for every network, every seed and in the package. Training patches get new noise every time they are read.
- **Metrics**: PSNR of each image, then the mean over the images; SSIM; with RGB super-resolution also `psnr_y` (luminance, border removed); with more than 4 bands the mean PSNR over the bands, SAM and ERGAS. `leaderboard.md` states the definition.
- **References**, with their parameter chosen on validation: the degraded input itself, Gaussian and median filter, total variation, non-local means, for cubes a low-rank projection; for a known blur Wiener deconvolution and Richardson-Lucy; for super-resolution the interpolations and iterative back-projection.
- **Networks**: DnCNN, DRUNet, NAFNet, EDSR, RCAN and SwinIR bodies, for cubes also SSPSR, MST++ and low-rank ones, and blocks of the module zoo in the trunk of EDSR (`--zoo`). All take images of any size; one that does not is left out. They add a correction to their input; for a noisy cube with more than 16 bands they give the clean cube itself, because noise in 103 bands does not fit through 64 channels.
- **Prediction**: `predict.py` takes degraded `.npy`, `.npz` or (with Pillow) `.png` images of any size; above 256 x 256 output pixels it works in overlapping windows and uses only their inner part. It does not degrade anything.

**What to expect** (v2.21.0, measured once, one seed, denoising with level 25 or the mixture, `--budget 5m` for the photos and `4m` for the cube on 2 CPU threads, `--per-family 1 --zoo 0 --evolve 0`; PSNR / SSIM on the test part; the PaviaU rows were measured with tiles restored alone, before regions were scored in one piece):

| data | degraded input | classical method with the highest test score | best network of the search |
|---|---|---|---|
| 72 crops (256 x 256) of 12 Kodak photos, `--group-key photo` | 20.17 / 0.223 | non-local means 30.41 / 0.762 (total variation 30.01 / 0.771) | DRUNet body, 0.58 M parameters, 30 epochs in 150 s: 31.90 / 0.830 |
| PaviaU, level 25 in every band | 20.18 / 0.277 | low-rank projection 34.55 / 0.877 | EDSR trunk, 0.12 M, 30 epochs in 72 s: 36.99 / 0.938 |
| PaviaU, `--noise mixture` | 13.90 / 0.146 | low-rank projection 24.57 / 0.596 | NAFNet, 0.09 M, 30 epochs in 74 s: 31.71 / 0.848 |

One seed is not a result: DLNet itself calls these runs indicative and declares no win. The photo test part is 12 crops of 2 photos. Give `--seeds 3` and a larger budget for a paper. BM3D, a stronger classical opponent than non-local means, is not included.

**Diffusion (`--diffusion-steps N`, v2.13.0).** Conditional diffusion with SR3 conditioning (the bicubic-upsampled cube) and noise schedule, predicting the clean cube minus the condition (`x0_res`). Adds the families `sr3_unet`, `ddpm_resnet`, `dit_sr` and `adaln_net` and a section "Diffusion against the best non-diffusion model" in the leaderboard. When to use it: you want sharper texture than an L1-trained network may give and can pay for it. What it costs: every validation or test image needs N network passes (20 steps means about 20 times the forward cost of a plain network), training needs many more steps to converge, so under a short budget diffusion usually loses on PSNR and SAM; the comparison reports the numbers either way (same epochs, same split, at least 3 seeds, noise threshold). The package's `predict.py --data cube.npy --seed 0 --steps 20` samples with DDIM and prints the number of steps used; the same seed gives the same result. Measured on an RTX 3060 with `dlnet design --data cube.npy --plugin hsi_sr --scale 2 --diffusion-steps 20 --rungs 1,4,12,3000 --seed 0 --device cuda`, where `cube.npy` is Indian Pines (`Indian_pines_corrected.mat`) with every 8th band (25 bands) in its raw integer values (not rescaled), 32 px tiles, split seed 0 (10 train / 3 val / 3 test tiles; since 2.20.0 this needs `--sr-split tile`), 3000 optimiser steps, 3 seeds: on the test split `dit_sr` reached 43.60 +/- 0.05 dB PSNR / 1.97 deg SAM, the best non-diffusion model `zoo_simam` 43.27 +/- 0.06 dB / 2.02 deg, and bicubic interpolation 43.68 dB / 1.98 deg. The verdict is "no difference beyond the noise": with 3 test tiles the noise threshold is 3.5 dB, so this split is too small to tell the models apart (the three are within 0.4 dB). The bicubic figure depends on the cube's scaling and on the split seed: on the raw cube it is 43.68 / 1.98 (seed 0), 44.22 (seed 1) and 44.04 dB (seed 42); a cube first min-max scaled to [0, 1] removes the offset of 955 and gives 42.67 dB / 2.60 deg for seed 0, 43.19 and 43.05 dB for seeds 1 and 42. Why noise prediction is not the default: it must output the noise of every band of every pixel (full rank, `bands` values per position, more than a narrow network has), and its error is multiplied by about 100 in the first DDIM step; on a comparable cube and budget the published setting reached 7 to 25 dB test PSNR for the four families, against 40 to 41 dB with clipped x0-prediction and 42 to 44 dB with the residual to the condition (measured by the reviewer, 3000 steps). `prediction: eps` (SR3 as published) stays available.

**Frequency-domain families for hyperspectral images** (FFT → a learned operation on the frequency spectrum → iFFT, `dlnet/zoo/ops_freq.py`): `gfnet2d` (GFNet, global 2-D filtering), `afno2d` (AFNO), `fno2d` (Fourier Neural Operator), `ffc2d` (Fast Fourier Convolution), `fcanet2d` (channel attention with DCT), `spec_fft2d` (Fourier coefficients of each pixel's spectrum, then a ResNet), `fourier_ss` (Fourier filtering along the spectral axis, then a spatial GFNet). These families are already in the HSI search space; the grammar (`--zoo`) also inserts the ops `gfnet_block`, `fno_block`, `afno_block`, `ffc_block`, `fca`, `spectral_gf` into the sampled architectures. The two families that work on the **spectral axis** (`spec_fft2d`, `fourier_ss`) only make physical sense when the band order is kept: use `--pca 0` (with PCA, the channel axis holds principal components, not wavelengths).

```bash
python -m dlnet design --data cube.mat --gt gt.mat --patch 9 --pca 0 --budget 20m
```

**New families of v1.0** (written from the official code, numerically compared with the original code; list of sources in `THIRD_PARTY.md`):

| Data | New families | Notes |
|---|---|---|
| Hyperspectral images | `mambahsi`, `mambahsi_plus`, `ssftt`, `fahm` | Mamba / Transformer for HSI; the Mamba families run slowly on CPU (sequential scan) |
| Hyperspectral images (v2.12.0) | `vmamba`, `vim_hsi`, `spectralformer`, `spectral_moe` | VMamba SS2D cross-scan, Vision Mamba over the band sequence, SpectralFormer (group-wise embedding + cross-layer fusion), band-token transformer with a sparse mixture-of-experts feed-forward layer whose balancing loss is added to the training loss. The scans are sequential: at most 256 positions (H*W, or bands) per block, slow on CPU; ops `vss_block`, `vim_block`, `gse_embed`, `caf_encoder`, `moe_ffn` are also drawn by the grammar |
| Tabular | `realmlp` | RealMLP-TD (NeurIPS 2024) |
| Time series | `timemixer`, `timexer`, `xlstm`, `gated_deltanet` | `xlstm` / `gated_deltanet` can mix information across channels |
| Images | `mambavision`, `kat` | hybrid Mamba–attention; ViT with GR-KAN |
| Graphs | `gps_net`, `polynormer_net`, `sgformer_net` | graph transformers (small graphs, dense adjacency matrix) |
| Recommender | `finalmlp`, `dcnv3`, `wukong` | CTR models |

**Families added in v1.4** (the zoo was reviewed against timm, PyTorch Geometric, Time-Series-Library, FuxiCTR; every module is numerically compared with the original code):

| Data | New families | Notes |
|---|---|---|
| Tabular | `tide_mlp` | TiDE residual block: MLP with a linear shortcut and LayerNorm |
| Time series | `dlinear`, `tsmixer` | the two "linear / MLP" reference points that every time series paper reports; `dlinear` has almost no hyperparameters |
| Images | `inceptionnext`, `focalnet`, `pvt` | stem, three stages of blocks, 3x3 stride-2 conv between stages |
| Graphs | `gatv2_net`, `gcnii_net`, `appnp_net`, `sgc_net` | dense adjacency matrix (small graphs); `gcnii_net` is `4 x depth` layers deep |
| Recommender | `xdeepfm`, `autoint`, `fibinet` | CIN, self-attention between fields, SENET + bilinear interaction |

**Families added in v2.1** (2024–2026 sequence architectures, written in pure PyTorch following flash-linear-attention 0.6.0 and `state-spaces/mamba`; numerical comparison in the CI job `verify-v21`, see `THIRD_PARTY.md`):

| Data | New families | Notes |
|---|---|---|
| Time series | `rwkv7` | RWKV-7 "Goose" (2025): generalized delta rule, per-channel decay |
| Time series | `kimi_linear` | Kimi Linear (2025): Kimi Delta Attention blocks followed by one Multi-head Latent Attention block (DeepSeek) |
| Time series | `fox` | Forgetting Transformer (ICLR 2025): softmax attention with a forget gate |
| Time series | `mamba3` | Mamba-3 (2025): trapezoidal discretization, rotating (complex) state, no conv |
| Images | `mamba3_vision` | Mamba-3 blocks on patches |

New standalone modules: `rwkv7_block`, `kda_block`, `fox_block`, `mla_block`, `mamba3_block` (sequences) and `scan2d_block` (images / HSI: runs one of five mixers over the pixels in two directions, then averages, like Vision Mamba and Vision-LSTM). The `--zoo` grammar uses them automatically. On CPU the recurrent blocks (RWKV-7, KDA, Mamba-3) run sequentially over time, so they are slower than attention on long sequences.

Standalone modules used in `--zoo`, paper cards and the grammar: `attn_pool`, `pma`, `isab` (set / token pooling), `non_local`, `simam`, `blur_pool`, `gem` (images).

The `--zoo` grammar also uses new blocks such as `gated_attn_block`, `diff_attn_block`, `dyt`, `rope_vit_block`, `wtconv`, `uib`, `mobile_mqa`, `lsnet_block`, `star_block`, `efficientvit_block`, `msca_block`, `gr_kan`. List them with `python -m dlnet zoo`.

CPU budget hint: 5–15 minutes for a few thousand small samples; raise `--budget` when the data is larger. Results from a short budget are a **preliminary ranking**: adjacent ranks may swap after full training (the `group` column in the leaderboard shows which models cannot be told apart within the noise).

## 5. Choosing the optimization objective

`--objective` decides what "best" means, and it is applied at every step: dropping candidates between rungs, choosing parents in evolution, ranking the Top-K.

| Command | When to use | How it ranks |
|---|---|---|
| `--objective accuracy` (default) | you need the highest accuracy | validation score |
| `--objective params --tolerance 0.01` | you need the smallest model that loses almost no accuracy | the model with the fewest parameters among those worse than the best model by at most `tolerance` (0.01 = 1 percentage point of accuracy; for RMSE or PSNR targets it is a fraction of the best score: 0.01 = within 1 % of the best RMSE) |
| `--objective flops` | you need fast inference | like `params` but by FLOPs per sample |
| `--objective balanced [--target-cost 200k] [--cost-weight -0.07] [--cost params\|flops]` | balance two goals with one number | MnasNet reward: `acc × (cost / T)^w`; T defaults to the median cost of the candidates; a more negative w = a stronger preference for small models |
| `--objective pareto [--cost params\|flops]` | you want to see the whole trade-off | non-dominated models (no model is both better and smaller) come first; within the same Pareto front, models in sparse regions come first so the Top-K is spread out |

Examples:

```bash
# smallest within 0.5 percentage points of the best model, at most 300 thousand parameters
python -m dlnet design --data images.npz --objective params --tolerance 0.005 --max-params 300k

# balanced with a target of 100 thousand parameters
python -m dlnet design --data images.npz --objective balanced --target-cost 100k

# the whole Pareto front (accuracy, FLOPs)
python -m dlnet design --data images.npz --objective pareto --cost flops --topk 5
```

Whichever objective you choose, `leaderboard.md` always has a **Pareto front** table (validation, parameters) so you can pick the trade-off point yourself.

## 6. Context and seed selection

For images, DLNet computes a **data card** (printed at `[datacard]`): frequency spectrum, structure magnitude, position dependence, color channel correlation, difficulty, and a test of whether convolutional features help more than raw pixels. Combined with your description of the problem, DLNet orders the seed architectures:

```bash
python -m dlnet design --data scans.npz --context "medical CT, small lesions"
python -m dlnet design --data frames.npz --context "real-time on mobile camera" --objective flops
python -m dlnet design --data fabric.npz --context "texture defect inspection"
```

Recognized keywords: medical / CT / MRI, satellite / aerial, mobile / edge / real-time, texture / defect, document / digit, small object, natural / photo. The `[seeds]` line prints each rule that was applied and why.

- `--seeds N`: keeps only the N best seeds by ranking (default 0 = keep all, only reorder). **Honest note:** on MNIST, Fashion-MNIST and two synthetic sets, the data card ranking could not yet predict the post-training ranking (`agent.md` §16.5), so do not set `--seeds` too small.
- `--seed-proxies`: adds the zero-cost proxies' votes to the seed ranking.
- `--scheduler hyperband`: replaces the single successive halving bracket with Hyperband (several early-stopping levels).
- `--rungs 4,12,30` (default): the number of epochs of each successive halving round. `--rung-score val` (default) ranks each round by validation score; `tse` by the speed of training loss decrease (Ru et al. 2021); `val+tse` combines the two. Measured at v1.5: does not improve top-1 (see `doc/algorithms.md`), so only worth trying when the first round is very short (`--rungs 1,4,12,30`).

### Learning the data → seed mapping from runs (ZAP surrogate)

For image classification, DLNet has a built-in meta-dataset (14 image sets × 24 architectures), and your runs with `--meta-store` are added to it (every `design` automatically records the result of each candidate). From that, DLNet trains a **zero-shot surrogate** (the ZAP algorithm, see [algorithms.md](algorithms.md#3-seed-selection-and-learning-from-earlier-runs)) that predicts which architecture fits the new dataset's data card, and feeds it into the seed ranking (`--surrogate-weight`, default 1; `0` to turn off; `--no-builtin-meta` to use only your data). Measured leave-one-dataset-out: Spearman +0.67 versus +0.19 for the hand rules. Build a meta-dataset in advance from several image sets:

```bash
python scripts/build_meta.py --data a.npz b.npz c.npz --n 24 --epochs 4 --out meta_image.jsonl
python -m dlnet design --data new.npz --meta-store meta_image.jsonl
```

### AI involved in seed selection (optional)

`--advisor claude | codex | gemini` or `--advisor-cmd "..."`: an AI CLI ranks the seeds and proposes new architectures; DLNet checks every proposal before using it. Full guide, including the MCP server `dlnet mcp` for Claude Code / Codex / Antigravity: [ai-advisor.md](ai-advisor.md).

`--extra-specs my_specs.json`: adds architectures written by you (or the AI) as zoo specs to the pool (not with `--task fusion`, whose networks take two images).

## 7. Budget and cost limits

| Option | Meaning |
|---|---|
| `--budget 10m` | total time (`90s`, `10m`, `2h`, `1h30m`; a bare `300` means seconds; `400ep` = training epochs); must be above 0, and the run echoes `[budget] 10m = 600s`; there is always at least one result even if time runs out early. The result depends on machine speed |
| `--budget 400ep` | **epoch-based** budget: every epoch of any candidate counts 1; non-training steps (profile, baselines, proxies) do not count. The same command gives the same leaderboard on a fast or a slow machine: use it when you need reproducible results, to compare two configurations, or to run in CI. The same command always trains the same candidates for the same epochs; with `--threads` left at auto, an epoch budget on a CPU runs on **1 thread** (the log says so), so two runs with the same `--seed` give the same leaderboard to the last digit; set `--threads N` to trade that for speed (several threads sum floats in a varying order, so the last bits, and sometimes a test score by a sample or two, differ between runs). On a GPU nothing is pinned: GPU arithmetic is not deterministic anyway |
| `--device auto` | training device: `auto` (CUDA GPU if present, then Apple MPS, then CPU), `cpu`, `cuda`, `cuda:1`, `mps`. Choosing `cuda` without a GPU fails immediately, before spending any budget |
| `--amp auto` | mixed precision: `auto` = bfloat16 on supported GPUs (fp16 with loss scaling on old GPUs), float32 on CPU/MPS; `off` turns it off; `bf16`/`fp16` force it (slower than float32 on CPU, only for trying) |
| `--recipe modern` | training recipe: `modern` (default) = augmentation for images (shift up to 1/8 of the side; horizontal flip for color images and segmentation) and label smoothing 0.1; `plain` = none (as in DLNet ≤ 0.21) |
| `--threads 4` | number of CPU threads for torch, BLAS, OpenMP. Default `0` = the number of idle CPUs at start, except with an epoch budget (`--budget 400ep`) on a CPU, where auto means 1 thread so the run repeats exactly. **Running several commands at once** on one machine: set the total `--threads` ≤ the number of CPUs (for example 4 commands on an 8-CPU machine: `--threads 2`); letting every command use all CPUs can make a baseline hang for a very long time. For two runs identical bit for bit on CPU: `--budget Nep --seed S` (add `--threads N` only if you accept small last-digit differences) |
| `--max-params 500k`, `--max-flops 50M`, `--max-vram 4000` | drops candidates over the limit before training (VRAM is an estimate, not yet checked against a GPU) |
| `--zoo 12`, `--evolve 1`, `--evolve-pop 8` | number of architectures from the zoo, number of evolution generations, number of children per generation |
| `--per-family 8` | number of random configurations per model family |
| `--cv-splits 3` | ranks the finalists on 3 data splits (more stable, slower); a forecasting series has one split, in time order, and the option is not used there |
| `--no-cache` | does not reuse trainings already finished in `--out`. They are reused only for the same data (all three parts), configuration and seed; on an epoch budget a reused training still counts its epochs, so the result stays the same |

**GPU.** On a GPU, each data array is copied to the GPU once (if it takes less than half of the free GPU memory, otherwise it is copied batch by batch), images use the `channels_last` layout (only the weights of 2-D convolutions are converted, so networks with a 3-D convolution work too), and training uses mixed precision. The auxiliary steps (data card, zero-cost proxies, surrogate, classical baselines) still run on CPU. A seconds budget on GPU lets more candidates through; an epoch budget gives the same number of epochs but the numeric results may differ slightly from CPU (GPU computation is not deterministic). The device and precision are recorded in the `budget` block of the leaderboard.

**How the budget is split (since v0.21).** Each successive halving rung (4, 12, 30 epochs) gets an equal share, so with a moderate budget fewer candidates are tried but the finalists are trained more deeply. Evolution skips itself when the budget is not enough (`[evolve] skipped`). The rest is used to re-run the best finalists (to measure real noise), and only then to estimate hyperparameters (`--hparams auto`: only for finalists with ≥ 2 runs; `on`: always; `off`: disabled).

**Before the first training (v2.21.0).** On a seconds budget, making the candidates and measuring their costs gets 20 % of the budget, and the zero-cost proxies get 10 %. When that is short, DLNet makes fewer candidates but keeps every family, at least 12 candidates in all, and the leaderboard says so. An epoch budget has no such limit, because what it tries must not depend on the speed or the load of the machine; only the zero-cost proxies of networks that are very slow on this data are left out (they do not change the ranking), unless you ask for them with `--seed-proxies`. When a seconds budget cannot train one generation of `--evolve`, the first search gets that time (`[evolve] off`).

**Long series and recordings.** Networks that read a series step by step (`mamba3`, `rwkv7`, `kimi_linear`, `gated_deltanet`, `gru`) and networks that compare every step with every other one (`fox`, `xlstm`, `ts_transformer`) get slow or need many GB when the series has thousands of values. DLNet estimates the memory of one training step, and with a seconds budget also the time of the first 4 epochs, and leaves out the networks that cannot make it; the warnings of the leaderboard name them. The memory limit is that of your graphics card, or the RAM of the machine or container, so with an epoch budget a machine with very little memory can try fewer networks than a larger one. The audio plugin gives the waveform to the network as it is: it computes no spectrogram. For recordings of 1 s at 16 kHz (16000 values) mostly convolutional networks (`tcn`) are left on a CPU. For more choice, cut the recordings into shorter windows (give all windows of one recording the same `recording` id) or resample them to a lower rate.

**Following a long run.** All progress goes to stderr, line by line: `dlnet design ... > design.log 2>&1 &` (or `nohup`, a systemd unit, a cluster job) and `tail -f design.log` show where the search is. A rung of the search that takes longer than a minute reports once a minute how many candidates are trained and the best validation score (`[search] rung 1 (4 ep): 37/188 trained; best val=0.8125`). One slow network, or a stage without such a count, reports too: `[progress] hparams: 812 epochs trained so far, 61 of 120 min`.

Candidates are built one at a time when their turn comes (since v1.0.2), so memory only holds the models being trained; a candidate that cannot be built (for example attention on a very large image, out of memory) is dropped and recorded in the warnings section of the leaderboard instead of breaking the run. DLNet only starts a training when it predicts that it will finish before the deadline, so the seconds budget is kept tight; the epoch budget is never exceeded. The prediction uses the measured time per epoch; for a candidate not yet trained, since v1.0 DLNet really measures one forward+backward step and multiplies by the number of steps per epoch. Previously the prediction was by FLOPs, but FLOPs do not count the Python loops of MambaVision, KAT, xLSTM (10–100 times slower than their FLOPs suggest), so `--budget 90s` once ran for more than 12 minutes. The **Budget** section at the end of `leaderboard.md` says how many seconds and epochs each stage took.

## 8. Reading the results

`leaderboard.md` contains:

0. **Warnings** (if any): top-1 trained for few epochs, a model that ran only once, a Top-K mixing different epoch counts, candidates that failed/diverged and were dropped (`failed_candidates` in the JSON), an HSI split whose test patches share pixels with training patches (spatial leakage), unusual CSV columns. Read this section first.
1. **Top-K table**: family, role, `group` (same number = the validation scores cannot be told apart, also on the samples the two models share), `epochs` (the number of epochs trained), `runs` (the number of runs: seed × split), parameters, MFLOPs, estimated VRAM, hyperparameters, validation (mean ± noise), test.
   - **The ranking only compares models with the same number of epochs**: a model with more epochs comes first; before ranking, DLNet tries to train the models with fewer epochs further to the same level if budget remains.
   - **Several splits** (`--cv-splits`): one split can be much easier than another. When the budget ends before every model ran on all of them, the order uses `val_adjusted`, the score each model would have over all splits, and the verdict reads the classical baselines on the splits top-1 ran on; the leaderboard says so.
   - **± noise** is the deviation across runs, but never smaller than the sampling error of the validation set (for example accuracy: √(p(1−p)/n)). For balanced accuracy, AUROC, average precision and macro F1 it follows from the class sizes, so a rare class gives a large ± (formulas: `doc/algorithms.md`). With `runs` = 1 this is the only noise estimate, so there is no "± 0" any more.
   - Roles: `best-small` is only assigned when smaller than top-1; `most-stable` only when every model ran ≥ 2 times; `most-different` is a family different from top-1.
2. **Classical baselines** and the **verdict** (`beats_reference`): "yes" only when top-1 beats the best baseline on validation **and** beats every baseline on test (see "How a difference is judged" below), **and** the split has no leakage (an HSI `--split pixel` with patches does) **and** the top-1 has at least two runs (with one run the +/- is only the validation sampling error, so the leaderboard says "Indicative, single seed" and declares no win; a larger `--budget` gives the best models 3 seeds). "No" means you should consider the classical baseline first. When top-1 is worse than the best baseline by more than the noise, the verdict says "worse than the best reference" with both numbers; when its validation score is at or within the noise of the majority-class share (accuracy) or 1 / classes (balanced accuracy), it adds that top-1 is no better than always predicting the same answer, or, when the test score is clearly above that share, that the validation part is too small or too different to rank the models (common with an HSI block split: repeat with another `--seed` or use `--cv-splits`). These sentences only describe the result: the rule above and the `leaderboard.json` fields are unchanged.
   - **How a difference is judged (v2.20.0).** Two models are compared on the samples they share. A line such as `+0.46 (95 % interval +0.40 to +0.52; better on 38 of 38 samples, worse on 0)` says: top-1 is 0.46 better in the metric of the table, other samples of the same kind would give something between 0.40 and 0.52, and it was better on each of the 38 samples. A win needs the validation difference to be larger than the spread over the runs, and every interval (validation against the best baseline, test against each baseline) above 0. This is why a gain can count although it is smaller than the ± of the scores: the ± is about one score, and the samples that are hard for one model are hard for the other too. Samples that belong together (one recording, one time block, one spatial block, one cube) count as one; with fewer than 10 such units the interval is marked `not reliable` and no win is declared: give more data, `--cv-splits`, or smaller blocks. Method, sources and simulation: [algorithms.md](algorithms.md) section 14.
3. **Objective and Pareto front**.
4. **Zero-cost proxies**: correlation with real training results (for reference only).
5. **Budget**: seconds and epochs per stage (load, reference, generate, proxies, seed_selection, search, evolution, hparams, export), number of threads (a `Threads: N` line; add `--threads N` to repeat a run), percentage over budget.

Result integrity (what the warnings mean):
- **Failed runs.** If a seed or split run of a model raised an error (for example out of memory) or diverged, it is not counted: `runs` shows fewer runs, `failed_runs` in `leaderboard.json` lists them, and a warning appears. When the Top-K models have different numbers of runs, the verdict lists `seed_counts` and `unequal_seeds`.
- **Classes that the split cannot judge.** The warnings name every class that the training, validation or test part does not have, with its counts (`4 0/0/185`: no training sample, 185 test samples). It happens with classes of a few samples, and with the block split of a hyperspectral cube: on Indian Pines with blocks of 16 pixels, 9 of the 16 classes are missing somewhere. Try a smaller `--block-size` or another `--seed`, or leave the class out; report such a class apart.
- **Test set.** With `--cv-splits` > 1 all splits share one test set. If a data type cannot do that, the leaderboard says "test numbers are optimistic" and the verdict is "inconclusive" (`test_optimistic`): use a single split for an honest test number.
- **Interrupted runs.** The new output is built in `.dlnet_export_tmp` and swapped in at the end, so cancelling an export keeps the previous result readable; run the same command again to continue. Ctrl-C prints `dlnet: interrupted` and exits 130 (a command whose reader leaves, `| head`, ends quietly with 141); a full or read-only disk ends in one line (`cannot write ...`, exit 1) and leaves no `.dlnet_export_tmp` behind.
- **Cache.** Old `.dlnet_cache.json` entries are not reused after upgrading (the key changed); delete the file or ignore it.

`leaderboard.json` holds the same information in machine-readable form (standard JSON: unknown values are written as `null`), plus `seed_selection` (data card, rules, ranking), `module_zoo` (evolution), `objective`.

## 9. Retraining a baseline

Each `top<i>_*` is a self-contained package: it needs torch and numpy; a tabular package also needs pandas, an HSI package needs scipy (when reading `.mat`). `python train.py --seed N` repeats: the same seed, data and epochs give the same weights on one machine with one torch version (packages exported before 2.10.1 do not; export again). This holds on a CUDA GPU, and on the CPU with one thread: `OMP_NUM_THREADS=1 python train.py ...`. With several CPU threads, a few percent of the runs of some networks (FFT blocks) end in other last bits, which a long training can turn into another score; report means over seeds. The commands run from any folder (`python train.py`, `python predict.py`, and `python -m pytest <package>/tests`, whose `conftest.py` puts the package on `sys.path`). A new run into the same `--out` replaces the reports and packages of the last run. A package you changed or put files into is renamed to `kept_<name>`, and your own files next to the packages stay.

```bash
python dlnet_out/top1_resnet/train.py --data images.npz --epochs 100 --seed 0   # uses the GPU automatically if present
python dlnet_out/top1_resnet/train.py --data images.npz --device cpu --amp off  # force CPU, float32
python -m pytest dlnet_out/top1_resnet/tests -q   # needs pytest: `pip install pytest` (the installed DLNet does not bundle it)
```

### Training notebook (Jupyter / Google Colab) and block diagram

Each output folder has **`baselines.ipynb`** and each package has **`architecture.svg`** (since v1.1). The notebook contains:

1. **Setup**: running locally needs no changes; on Colab choose `SOURCE = "git"` (clones the repo and enters the right folder) or `"zip"` (upload a zip file); it installs what is missing (`torchview`, `graphviz`, `matplotlib`) and picks the GPU by itself.
2. **Data**: the same file, the same split and preprocessing as the search (using the package's own data code).
3. **Each baseline**: the paper-style block diagram (`architecture.svg`), the layer-by-layer graph from [torchview](https://github.com/mert-kurttutan/torchview), then full training with the package's recipe (warm-up + cosine, keeping the best checkpoint), loss / validation curves, test metrics; saves `model.pt`, `preprocess.json`.
4. **Comparison** of the baselines (table, curves, bar chart).
5. **Reuse**: loads each saved package in turn, re-evaluates, and plots the results (HSI class map, segmentation mask, confusion matrix).

`EPOCHS = None` uses each package's own number of epochs; set `EPOCHS = 30` for a quick run. For an old output folder: `python -m dlnet notebook dlnet_out --data images.npz` (HSI adds `--gt`, tabular adds `--target`; `--git-url`, `--git-subdir` make the notebook clone by itself on Colab).

**Block diagram** (`dlnet/diagram.py`, no external library needed): drawn from the network's spec, top to bottom: blocks colored by type (convolution, attention, frequency domain, recurrent / state space, MLP, pooling, normalization), the main parameters, and the real output size on the right; a residual is a dashed frame with a shortcut into a ⊕ node; parallel branches are drawn side by side and then merged; a repeated block is labeled "x n"; an encoder–decoder draws the encoder stages, the decoder stages and the skip connections.

### Networks from papers: YAML cards, rebuilding and checking against the original code

To compare against a published network, write it as a **card** in `papers/` (see `papers/starnet_s1.yaml`, `papers/resnet20_cifar.yaml`):

```yaml
paper:      {name: StarNet-S1, venue: CVPR 2024, url: ..., reported: [{params: 2900000}, {dataset: ImageNet-1k, metric: accuracy, value: 0.735}]}
official:   {repo: https://github.com/ma-xu/Rewrite-the-Stars, commit: c999eb5, entry: "imagenet/starnet.py:StarNet", init_args: {base_dim: 24, depths: [2, 2, 8, 3]}}
input:      {kind: map, dims: [3, 224, 224]}
classes:    1000
blocks:                                   # the paper's own blocks; "$dim" is taken from args when used
  star:
    - {id: dw,   module: conv, args: {out: $dim, k: 7, groups: depthwise}}
    - {id: f1,   from: dw, module: conv, args: {out: "$dim * 4", k: 1}}
    - {id: f2,   from: dw, module: conv, args: {out: "$dim * 4", k: 1}}
    - {id: star, from: [f1, f2], module: mul}
    - {id: sum,  from: [star, input], module: add}
architecture:                             # one block per line in the diagram
  - {id: stem,   module: conv, args: {out: 32, k: 3, s: 2, pad: 1}}
  - {id: stage1, module: star, repeats: 2, args: {dim: 24}}
  - {id: pool,   module: gap}
training:   {optimizer: adamw, lr: 3.0e-3, epochs: 300}
```

- `from`: the block (or list of blocks) that this block reads; empty = the block right above; `input` = the input of the network or of the block.
- `module`: a zoo module (`python -m dlnet zoo`), a block in `blocks`, or `concat` / `add` / `mul`. Primitive layers for cards: `conv` (no norm, no activation, with `bias`, `pad`, `groups`), `linear`, plus `norm`, `act`, `pool`, `gap`, `dropout`.

```bash
python -m dlnet paper check  papers/starnet_s1.yaml        # size of each block, parameter count versus the paper
python -m dlnet paper build  papers/starnet_s1.yaml --out pkgs          # pure PyTorch model.py + architecture.svg
python -m dlnet paper build  papers/ssftt.yaml --into dlnet_out         # same data, train.py, into the run's notebook
python -m dlnet paper verify papers/starnet_s1.yaml --official-root <checkout of the authors' repo>
```

**Generating a draft card from the original code** (v1.3): when the paper has code, there is no need to copy the diagram by hand.

```bash
python -m dlnet paper import --official-root <checkout> --repo <URL> --commit <hash> \
    --entry imagenet/starnet.py:StarNet --init-args '{"base_dim": 24, "depths": [2, 2, 8, 3]}' \
    --dims 3,224,224 --classes 1000 --name "StarNet-S1" --out papers/starnet_s1_imported.yaml
python -m dlnet paper verify papers/starnet_s1_imported.yaml --official-root <checkout>
```

`import` (rewritten in v1.8) traces the original model's graph with `torch.fx`, runs it once on real data to learn the concrete value of every size, and then writes each node as one line of the card using the **base layer library** (`dlnet/zoo/ops_prim.py`).

The library includes:
- nearly all of `torch.nn`: conv / conv transpose with per-axis parameters, every normalization with the exact eps, about 25 activations, pooling, upsample, pad, LSTM / GRU, MultiheadAttention;
- the tensor operations between them: reshape, permute, `x[:, 0]`, chunk / split, reduce, operations with constants, `roll`, einsum, scaled dot-product attention;
- learnable parameters such as class token, position embedding, layer scale (the `param` node);
- computations only on the network's weights, such as a relative position bias table looked up by index (the `static` node).

The importer also handles:
- a layer reused several times (`share`: the same set of weights);
- the batch axis being merged and then split again when splitting windows (Swin, DaViT);
- `permute(2, 0, ...)` of qkv;
- the time-major tensor of LSTM;
- large constants: saved to `<card>.constants.npz` next to the card;
- (v1.8.1) `if` / `len` / `int` on sizes in forward: when plain `torch.fx` cannot trace them, the importer traces again and runs each operation on real data, so a branch on a size follows the value of that run (the card is written for one input size);
- (v1.8.1) sliding windows (`unfold` / `fold`), in-place operations (`x.mul_(g)`), weight normalization.

Each node records the original layer name (`ref`), so `paper verify` copies weights **by layer name** instead of guessing by order.

Measured with `scripts/bench_import.py`:
- **75/75 torchvision classification networks are rebuilt bit-for-bit** (ResNet, ResNeXt, Wide ResNet, VGG, DenseNet, GoogLeNet, Inception v3, MobileNet v2/v3, EfficientNet v1/v2, MNASNet, ShuffleNet v2, SqueezeNet, RegNet, ConvNeXt, ViT-B, Swin v1/v2, MaxViT, AlexNet);
- timm 1.0.31: a fixed sample of 200 networks, **161/163 measurable networks bit-for-bit identical (99 %)** (v1.8.0: 115/163); 37 networks over 160M parameters are not measured. Details in `agent.md` §16.8.

When it meets an operation with no equivalent, it stops and names the spot: then write that block with a zoo module, or use an A-level card. Remaining limitations:
- a model that mixes samples within the batch (timm's CSATv2: `q @ k.T` on a (B, N) tensor) or has per-sample weights (CondConv) cannot be written as a per-sample card: use an A-level card;
- an option of a torch function that a card cannot hold (`antialias=True`, `dtype=`, an attention mask, a learned initial state of a recurrent layer, two index lists in one `x[...]`) stops the import with the name of the option: it is never dropped;
- also use an A-level card for a model that returns several outputs.

A draft is only a hypothesis; `paper verify` is the proof.

**Comparing within the same run** (v1.3):

```bash
python -m dlnet design --data cube.mat --gt gt.mat --patch 13 --pca 30 --budget 10m \
    --papers papers/ssftt.yaml --paper-recipe
```

After the search finishes (outside `--budget`), every card whose input matches the data is trained under the **shared protocol**: the same splits, number of runs, number of epochs and training function as the top-1 baseline, using top-1's lr / weight decay / batch, so the only difference is the architecture. `--paper-recipe` adds a run with the **authors' recipe** (`training` in the card: `sgd` / `adam` / `adamw`, lr, weight decay, batch; the number of epochs is capped by `--paper-epochs`, default 100). `leaderboard.md` gets an extra **Paper baselines** table: fidelity level, parameter count, *number reported by the paper* (copied from the paper, not directly comparable), *shared protocol* (val ± deviation, test), *authors' recipe*. The package `paper_<name>/` sits next to the `top<k>_*` ones and appears in `baselines.ipynb`. A card whose input differs from the data is skipped with the reason given.

**Comparing against many papers at once** (v1.7):

When writing a paper you often need to compare 10–20 baselines. Put every card into one folder and pass that folder:

```bash
dlnet plan   --data cube.mat --gt gt.mat --budget 400ep --papers papers/    # estimate first, 1-3 minutes
dlnet design --data cube.mat --gt gt.mat --budget 400ep --papers papers/ --out runs/hsi
```

**`dlnet plan`** tells you before you spend the budget:
- the number of candidates per round;
- the search time;
- the training time of each paper and the total;
- which cards will be skipped, with the reason;
- the classical baseline score you need to beat.

It does not predict scores. How it is computed: [ui.md](ui.md#estimating-before-you-run-dlnet-plan).

**In `design`:**
- The cards run one after another (`[papers] 3/15 ...`). A card that fails is recorded with its error, and the other cards keep running.
- The **Paper baselines** table has two more columns:
  - **Δ test**: the paper's test minus top-1's test, paired by run. The two networks use the same seed and the same split, so they can be paired.
  - **p (Holm)**: paired t-test with Holm correction across all papers to keep the type I error under control when comparing many baselines. With a verdict of *better* / *worse* / *no significant difference*.
- With only 3 runs the test is weak. A large p means the difference is **not yet proven**, not that the two networks are equal. To be more certain, increase the number of runs with a larger budget or `--cv-splits`.

**LaTeX table:**
- `design` writes `results.tex` (booktabs) containing the Top-K, the best classical baseline and the papers, as mean ± std.
- The best test score is in bold.
- A paper that is statistically significantly worse or better than top-1 is marked † / ‡.
- Regenerate for an old run: `dlnet latex runs/hsi`. Needs `\usepackage{booktabs}`.

**Fidelity level** (recorded in `report.md`, the notebook and `<card>.fidelity.json`), measured rather than assumed:

| Level | Meaning | Evidence |
|---|---|---|
| A | uses the authors' own class (the card has no `architecture`) | identical by definition; the package clones the repo itself at the pinned commit |
| B | the card's network was checked against the original code | copies the original model's weights over, the same input gives the same output (deviation ≤ 1e-5), equal parameter count |
| C | written from the paper, not checked against the original code | only the sizes and the parameter count are checked against `reported.params` (a deviation over 2 % is reported) |

`paper verify` runs where the authors' code can run; in this repo that is the job `verify-papers` on GitHub Actions for every card in `papers/`. `official` also has `input_ops` / `output_ops` (for example `[[unsqueeze, 1]]`), `method`, `compare: features` (compare the feature part, skipping the classification layer), `ignore_params` (parameters the original code declares but does not use), `stub_modules` (packages the model file imports but the model does not use: they need not be installed; a model that does use one stops with an error that names it), `sys_path`.

### Using the network in a notebook or your own project

The `model.py` of each package is **the generated network itself, written in pure PyTorch**: it does not import DLNet, and copying this file alone is enough to use it.

```python
import sys, torch

sys.path.insert(0, "dlnet_out/top1_resnet")
from model import build_model

model = build_model()  # torch.nn.Module
model.load_state_dict(torch.load("dlnet_out/top1_resnet/model.pt"))  # optional: the trained weights
```

`model.pt2` (from `predict.py --export model.pt2`) only contains the graph and weights; before v1.0.1 this file accidentally included the whole dataset and was very large, re-exporting fixes that.

The docstring at the top of the file records the input size, output size, parameter count and source (paper, repo) of each block. `config.yaml` is DLNet's own format (JSON content), not a PyTorch standard: it holds the spec, the hyperparameters (`hyperparameters`) and how to rebuild the data; `model.py` does not need it. A package exported by an old version (with a `zoo/` folder): `python -m dlnet standalone dlnet_out/top1_resnet`.

`train.py` uses the search's recipe (`config.yaml` → `recipe`: warm-up then cosine, augmentation and label smoothing if `modern`), keeps the best checkpoint by validation, then **saves `model.pt` (weights) and `preprocess.json`** (the TRAIN normalization statistics, column names, class list, ...).

### Predicting on new data

```bash
python dlnet_out/top1_resnet/predict.py --data new_images.npz --out predictions.npy
python dlnet_out/top1_tabular_mlp/predict.py --data new_rows.csv --out predictions.csv   # tabular: a CSV with the same columns, no target column needed; written in UTF-8
python dlnet_out/top1_resnet/predict.py --data new_images.npz --export model.pt2          # extra: deployment graph (torch.export)
```

The new file has the same format as the training data and needs no labels. In a table the training file decides what each column is: a cell that is not a number, or a column that is not there, gets the training median, a category the training data did not have counts as none, and each of these is printed. A column that never changes in the training rows (a constant setting, a category that only other rows have) teaches nothing and is left out, as in the reference models; `predict.py` names it when the new file has other values there. The unit of a column does not matter (a capacitance in farad is fine); a column or a target that only changes in the last digits of a large number, such as a time stamp in seconds, gets a warning: subtract a constant first. An array with another number of channels, no first axis (N samples; for one image give `X[None]`), or NaN is refused; images of another size are only said, when the network can take them. Results are in the original units: original class labels (for example `"cat"`, `21`), original regression values, masks with the original class values (segmentation), reconstructed images in the original scale, a class map (H, W) for hyperspectral images, a super-resolved cube (H·scale, W·scale, bands) for `hsi_sr`. `--export model.onnx` needs `pip install onnx onnxscript`. In Python code: `import sys; sys.path.insert(0, "dlnet_out/top1_resnet"); import inference; model, meta, cfg = inference.load("dlnet_out/top1_resnet"); y = inference.predict_file(model, meta, cfg, "new.npz")`; several packages can be loaded in one Python. The exported graph takes any number of samples; a network that fixes its batch size is exported for that size, and the command says so.

## 10. Learning from previous runs

```bash
python -m dlnet design --data a.npz --meta-store runs.jsonl
python -m dlnet design --data b.npz --meta-store runs.jsonl   # uses the experience of a
```

Each run appends a line to `runs.jsonl`. From 3 runs of the same plugin onward, the most similar datasets vote on the order of model families and DLNet builds a **portfolio** (a set of complementary families, the algorithm of Auto-sklearn 2.0). This is the most effective way to make seed selection gradually better on your own data.

### Search at library scale (`--dse`)

With a large module library the default search (one successive-halving bracket, one round of mutation) covers a small part of the space. `--dse` adds learned parts to it; it is **off by default**, and the default search stays as it is unless the stored comparison in `examples/search_scale/results.md` says otherwise (it does not so far; see `doc/algorithms.md` section 9).

```bash
python -m dlnet design --data a.npz --meta-store runs.jsonl --dse all      # all parts
python -m dlnet design --data b.npz --meta-store runs.jsonl --dse predictor,qd
python -m dlnet design --data c.npz --scheduler hyperband --dse bohb      # model-based Hyperband
```

- `predictor`: an ensemble of small networks over the path encoding of the architectures, trained on the runs of **other** datasets in `--meta-store` and on this run's own measurements, orders the pool and chooses which evolution children to train (6 times as many are proposed as trained).
- `bohb`: with `--scheduler hyperband`, the next bracket takes the candidates whose density ratio l(x)/g(x) is highest (BOHB). The model needs 36 finished trainings at one budget (2 x (17 + 1)); with fewer it does nothing, and the log and `search_report.json` say how many proposals were guided (`bohb: 0 of N proposals were guided: 22 observations, 36 needed`).
- `lc`: at each rung the candidates that are trained longer are chosen by a model of the final score built from their learning curve (needs stored curves).
- `qd`: promotion and evolution parents are spread over cells (family, size, cost), so the search does not collapse onto one family.
- `motifs`: stages and blocks of the best candidates are reused as units of mutation and crossover.

The predictor never sees the dataset it is designing (it is dropped from the store by name), never a test score, and never the validation score of the candidate it predicts. With fewer than 10 stored observations a part does nothing and says so (`[dse] ... fallback` in the log, `notes` in `search_report.json`); the same seed and budget in epochs give the same proposals. The first run on a new `--meta-store` therefore behaves like the default search and fills the store; later runs on other datasets use it.

Output: `search_report.json` next to `leaderboard.json` (proposals with predicted and measured scores, epochs per fidelity, motif library, archive). `leaderboard.json` always has `search_coverage.library` (share of the registered ops, tags and kinds that the search sampled and the ops never sampled). In the dashboard the option appears on the design form (Search group) like every CLI option; for an AI agent the MCP tool `dlnet_design` takes `dse`.


## 11. Other commands

```bash
python -m dlnet zoo                                               # list modules
python -m dlnet plugins                                           # list the domain plugins (formats, tasks, split unit)
python -m dlnet skills list                                       # the DLNet skills for AI agents (show NAME, install claude|codex|agy)
python -m dlnet advise dlnet_out [--meta-store store.jsonl]       # which families to try first on a finished run's data, and why
python -m dlnet unfold --data problem.npz --layers 4,8,16         # LISTA for y = A x + noise
python -m dlnet gan --data images.npz --budget 5m              # DCGAN, ranked by MMD²
python -m dlnet serve --workspace ~/dlnet-workspace                 # MCP server over HTTP for AI clients (doc/mcp-server.md)
python -m dlnet ui                                                # optional web interface on this machine (doc/ui.md)
python -m dlnet chat --message "profile data/train.csv"           # chat with your Claude Code / Codex / agy over DLNet's tools
python -m dlnet plan --data d.npz --budget 10m --papers papers/   # estimate a design run before running it
python -m dlnet latex runs/my-run                                 # rewrite results.tex (LaTeX table) of a run
python -m dlnet plot list                                         # list SVG comparison & diagnostic plots
python -m dlnet plot show ranking_bars --run runs/my-run --out rank.svg
python -m dlnet plot show ranking_bars --run runs/my-run --out rank.pdf   # a page for a paper
```

`dlnet gan` wants square images of one size (`X` of shape N, H, W or N, H, W, C) and at least 10 of them; `dlnet unfold` wants `A`, `Y` and `X`, all without NaN. The same `--seed` gives the same result on the CPU as long as the budget is counted in epochs (`--budget 400ep`, over all candidates and seeds) or the time is not used up. `config.yaml` of the package holds the seed and the epochs of the exported weights, and `python train.py --data FILE` trains them again. Both declare a win over the baselines only from two or more `--seeds`; one seed is "indicative, single seed".

### Plotting and comparison (`dlnet plot`)

`dlnet.toolbox.plot` provides SVG-first, stdlib-only figures with a colour-blind-safe palette, light/dark CSS variables, no inline JavaScript, exact plotted numbers via `.data()`, and data-generated captions via `.caption`:

- **Design comparison (Group 1):** `ranking_bars`, `paired_difference` (using `dlnet.stats` paired t-test + Holm correction and noise band), `verdict_strip`, `cd_diagram` (Friedman/Nemenyi per Demsar 2006 with caveat), `seed_variance`, `pareto_front`; and from training trials (`--run trials/<id>`, or `--run trials` for all of them): `learning_curves`, `budget_vs_score` (score against the training time).
- **Classification diagnostics (Group 2):** `confusion_matrix`, `per_class_metrics`, `oa_aa_kappa`, `roc_curve`, `pr_curve`, `calibration_curve` (reliability diagram + ECE).

Render run-level figures from any finished `dlnet design` folder:

```bash
dlnet plot list [--json]
dlnet plot show paired_difference --run runs/my-run --out paired.svg
```

**Web interface** (v1.7, optional): `dlnet ui` opens a page at `http://127.0.0.1:8780` (the MCP server uses 8781; if a port is busy DLNet names the program that holds it and does not pick another, so pass `--port`) with six screens (workspace, runs, files, new run with an estimate, result details with a LaTeX table, AI/MCP), light and dark. Every action shows the corresponding CLI command. A hyperspectral cube whose labels are in a second file (`PaviaU.mat` and `PaviaU_gt.mat`) can be designed there directly: the page finds the label file by its name and lets you choose another. See [ui.md](ui.md).

- `dlnet update [--check] [--yes]`: update DLNet the way it was installed (GitHub release package or npm); prints the plan unless `--yes`; `--check` exits 0 / 1 / 2 (current / newer exists / lookup failed). The newest version is asked from GitHub's API and, when that does not answer (blocked, or its 60 calls per hour and address are used up, as on a campus network), read from the release page; the package is always verified against SHA256SUMS. Without any network the message says so and the installed version keeps working.
- `dlnet uninstall [--yes] [--purge-env] [--purge-workspace PATH]`: remove DLNet's user-level traces (servers, MCP client entries, state), then the package. Plan only without `--yes`; your workspace is kept. See [install.md](install.md#uninstalling).

### Chat with an agent (`dlnet chat`)

`dlnet chat` talks to the agent CLI you already use (Claude Code, Codex or agy; sign in to it first) and lets it call DLNet's MCP tools in your workspace: profile a dataset, start a design, read the leaderboard, train, predict. DLNet starts the CLI headless, one process per message; nothing is sent anywhere else and no key is read.

```bash
dlnet chat --message "Profile data/train.csv and tell me what you see"      # one message; the answer on stdout
dlnet chat --provider codex --model gpt-5 --message "..." --json            # one JSON document with every event
dlnet chat                                                                  # a loop: type, read, /help, /exit
dlnet chat --list                                                           # your chats
dlnet chat --session 3fa9 --message "now design a model for it"             # continue one (the first characters of its id)
```

Progress (tool calls, notes) and the session id go to stderr, so stdout can be piped. In the loop, `/permission LEVEL`, `/model NAME`, `/effort LEVEL`, `/provider NAME`, `/new`, `/list`, `/session`, `/help` and `/exit` are the loop's own (`/provider` also sets the model back to the default of the new agent); any other `/command` goes to the agent (a skill or custom command of the CLI). Commands that only work in an interactive CLI (`/compact`, `/clear`, `/mcp`, ...) are refused with a message. Ctrl-C while the agent is answering cancels it.

**Permission levels** (`--permission`, default `ask`). A headless agent cannot answer a prompt, so a tool that is not allowed is refused, never asked:

| Level | DLNet tools | The agent's own tools |
|---|---|---|
| `ask` | read-only ones (`readOnlyHint`: info, profile, leaderboard, files, ...) | none |
| `approve_safe` | + tools that start work or write (design, train, predict, write_file, ...) | read files (Read, Grep, Glob) |
| `accept_edits` | the same | + edit files (Edit, Write) |
| `full` | all, including `destructiveHint` ones (cancel a job, delete a run) | everything, no prompts at all |

Below `full` the file tools of **Claude Code** get the limits the DLNet tools already have: the folders DLNet writes itself (`jobs/`, `runs/`, `trials/`, `sweeps/`, `models/`, `chats/`, ...) and hidden names (`.env/`, `.git`, `.claude/`, `.dlnet/registry`, ...; not `.agents/`, `.gitignore`, `.gitattributes` and the worktrees below `.dlnet/`) cannot be written, and the private files (`jobs/dashboard.json`, `jobs/ide.token`, `chats/*/meta.json`, ...) cannot be read. With `--project` or `--exp` this holds for the workspace as well as for the folder the agent runs in.

**Codex and agy** have no such list per file, only a mode for the whole run: at `ask` and `approve_safe` Codex runs in its `read-only` sandbox and agy in `plan` mode, so they change nothing themselves, but they can read files even at `ask`; at `accept_edits` Codex runs in its `workspace-write` sandbox and agy with `accept-edits`, without the limits above.

**A turn that was stopped**, timed out or failed (a usage limit) can be followed by the next message: it goes on in the same session of the agent CLI, which remembers what was said.

**What is stored.** `<workspace>/chats/<id>/` holds `meta.json` (title, provider, model, permission, effort, one native session id per provider), `messages.jsonl`, `events.jsonl` (what each turn did, read by the dashboard by offset) and `attachments/`. The agent's own DLNet tools cannot write `chats/` or read `meta.json`. The next message resumes the CLI's own session so it remembers the conversation; when that session is gone, a fresh one is started.

**How the agent gets DLNet's tools.** For each message DLNet gives the CLI a configuration made for that message only: Claude Code `--mcp-config <temp file> --strict-mcp-config` (only DLNet's server, none of your other MCP servers; the file is removed afterwards) and Codex `-c mcp_servers.dlnet=...` (nothing written; the server is limited to the tools of the level). Your own client files (`~/.claude.json`, `~/.codex/config.toml`) are never changed. The server is `dlnet mcp --stdio --workspace <workspace>`: no port, no token. **agy** has no per-session way to take an MCP server (`--settings` refuses it, `agy mcp add` edits the global file), so an agy turn has DLNet's tools only if you ran `dlnet mcp register antigravity`; the turn says so.

**Limits.** An answer may take up to 30 minutes (`DLNET_CHAT_TIMEOUT` seconds to change it). One message at a time per chat. The agent CLI must be on the same machine as `dlnet chat`; the official container image does not include them.
### DLNet skills for AI agents

A skill is a short Markdown playbook (`SKILL.md`, with `name`, `description`, `triggers` and `tools` in its header) that tells an agent how to use DLNet well. Thirteen ship with the package: `dlnet-quickstart`, `dlnet-design-workflow`, `dlnet-pick-data-and-plugin`, `dlnet-read-results-honestly`, `dlnet-compose-architecture`, `dlnet-train-export-predict`, `dlnet-hsi-super-resolution`, `dlnet-hsi-classification`, `dlnet-image-restoration`, `dlnet-troubleshoot`, `dlnet-research-study`, `dlnet-toolbox`, `dlnet-research-project`.

```bash
dlnet skills list [--json]                    # names and descriptions
dlnet skills show dlnet-design-workflow       # the whole text
dlnet skills install claude                   # ~/.claude/skills (or $CLAUDE_CONFIG_DIR/skills)
dlnet skills install codex                    # ~/.agents/skills
dlnet skills install agy                      # ~/.gemini/config/skills
dlnet skills install claude --dest ./skills   # another folder; --force replaces a folder DLNet did not write
dlnet skills uninstall claude                 # removes only what install made (each folder holds a .dlnet-skill marker)
```

An agent connected over MCP needs no install: the tool `dlnet_skills` lists and reads them and the resources `dlnet://skills/<name>` serve the same files. These are the skills for **using** DLNet; the playbooks in `skills/` of the repository are for **changing** its code. A skill is checked against the code by `tests/test_skills.py`, so every tool, option, command and error id it names exists.
### Models, usage limits and continuing a chat session

The chat of `dlnet ui` / `dlnet chat` (v2.7.0) picks a model from a live list per agent. The list comes from the provider API (when its key is in the environment), from the agent CLI, from `models.json` in the chat config folder or from a built-in list, and every entry says which (`live`, `cli`, `config`, `offline`); an offline list means the live sources did not answer and the page says why. Usage windows (5-hour, 7-day: percent used and when they reset) come from each agent's own interface; a number an agent does not report is shown as unknown, never 0% (Claude's appear after the first turn in DLNet; your Claude settings are not changed). **Continue in...** opens a new session on another agent or model with the goal, pinned files, the latest leaderboard and the last 6 turns as its first prompt. Details: [ui.md](ui.md#chat-models-usage-limits-and-handoff).

### Domain toolboxes (`dlnet toolbox`)

`dlnet/toolbox/` provides plain NumPy/SciPy classical domain functions (data I/O, visualization, preprocessing, transforms, matching, unmixing, detection, clustering), kept separate from the trainable neural modules in `dlnet/zoo/`. Third-party or user packages can register additional toolboxes through the `dlnet.toolboxes` Python entry point group.

```bash
dlnet toolbox list [--domain hsi] [--json]   # list registered functions
dlnet toolbox search anomaly [--json]        # search by keyword across names, summaries and docs
dlnet toolbox doc hsi.fcls [--json]          # show signature, reference paper and usage example
```

Group 2 adds target detection (`hsi.cem`, `hsi.matched_filter`, `hsi.ace`), `hsi.sam_classify`, PPI endmembers (`hsi.ppi`), `hsi.band_selection` (variance, or mutual information with labels computed on training pixels only), `hsi.mnf_denoise`, Brovey and PCA pansharpening, and `hsi.slic` superpixels; each docstring names its paper. An AI agent over MCP uses the read-only tool `dlnet_toolbox` (`action` `list`, `search` or `describe`) and the skill `dlnet-toolbox`; the tool only describes, the function is called from Python (`from dlnet.toolbox.hsi import ace`).

The generated reference table of all registered functions is in [toolbox.md](toolbox.md). The dashboard **Toolbox > Functions** page (`dlnet ui`, `#/toolbox`) browses the same functions and the plot functions: tree by domain, search, signature, citation, example with **Copy as code**, and a live preview of every plot drawn from sample data ([ui.md](ui.md#toolbox)).

### Neural blocks as a toolbox (`nn`)

Every op of the module zoo is also a toolbox entry in the domain `nn`, generated from the zoo registry (there is no second list: an op that is registered shows up as `nn.<op>` by itself). You write your own network, find a block, read where it comes from, try it and copy it into your project as plain PyTorch:

```bash
dlnet toolbox list --domain nn                 # every block with its one-line summary
dlnet toolbox search mamba --domain nn         # names, summaries, sources, kinds, tags
dlnet toolbox doc nn.se                        # the full entry (add --json for the same as data)
dlnet vendor add nn.se                         # copy it into lib/ (plain PyTorch, no DLNet needed there)
```

An entry gives: the summary; the **kinds** it takes and returns (`vec`, `seq`, `map`, `ser`, `vol`, `graph`, `ids`, `nd`); the **parameters** with their default and choices; the **source** (paper or repository) with the **licence of that source** as recorded in `THIRD_PARTY.md` (`not recorded yet` where it is not); the **cross-check status**; the parameter count and forward FLOPs (batch 1) of a small default instance; and a runnable **example** (build, forward, backward, print the output shape) that needs only DLNet and PyTorch. A test builds the example of every block, runs it forward and backward and compares the printed shape with the shape the text claims; a block without a runnable example fails the suite.

The cross-check line is read from `THIRD_PARTY.md` by `dlnet/toolbox/crosscheck.py` and stored in `dlnet/data/crosscheck.json` (regenerated by `python scripts/gen_docs.py`). `cross-checked` means the document names this block in a comparison with the original code (a "Cross-check:" paragraph, the Verification tables or the generated "Audit results" table of `scripts/verify_audit.py`) **and** records the largest difference as a number; a record without a number is shown as `compared, no number recorded`. `wraps torch` marks an op that only calls one torch layer or function (tested against the torch call in `tests/test_torch_wrappers.py`). `read against the paper` names equations and was not run against code. `not cross-checked` is the default and covers three cases: no comparison is recorded, the block was written from the paper, or its section records a cross-check that does not name this block (the line says which; read the section before relying on it). The FLOPs come from `torch.utils.flop_counter`; an operation it cannot count is missing from the number, and a block it cannot run says `not counted`.

`dlnet toolbox list --domain hsi` does not import PyTorch: the `nn` entries are generated the first time that domain is asked for (`list`, `search`, `doc nn.<op>`, the dashboard page, the MCP tool). The dashboard **Toolbox** page shows the domain "Neural blocks (zoo)" with the same facts and **Copy as code** (the example), **Copy the vendor command** and **Copy the vendored code**; a search opens every domain that has a match. The MCP tool `dlnet_toolbox` lists, searches and describes `nn.<op>` like any other entry.

### Vendoring DLNet code into a project (`dlnet vendor`, experimental)

A project that should run from a clean `git clone` without DLNet installed keeps the DLNet code it uses in its own `lib/`:

```bash
dlnet vendor add hsi.pca nn.se              # a toolbox function and a neural block (from lib.nn import se)
dlnet vendor add model runs/exp1/top1_net   # an exported standalone model.py (it must not import dlnet)
dlnet vendor sync                           # vendor what scripts and notebooks use (lib.* or dlnet.toolbox); names files it cannot parse
dlnet vendor check [--json]                 # exit 1 on an error: hand edit, missing file, dlnet import, ...
dlnet vendor update [--force]               # re-copy from the installed DLNet, print the diff, commit nothing
```

Only the definitions a target needs are copied (the closure is computed on the AST, as in `dlnet/standalone.py`); a file is byte-identical to its source apart from a header (origin module, DLNet version, reference), the import lines (rewritten to relative imports) and the removed `@op(...)` registration. If anything would still need `dlnet` at run time, `vendor add` fails instead of importing it. `lib/MANIFEST.json` records the DLNet version and, per file, the origin module, the LF-normalised sha256 and the paper reference; `requirements.txt` lists only the packages the vendored files import (`numpy`, `torch`, `scipy`, ...). **DLNet is UNLICENSED**, so vendoring is experimental: read `lib/LICENSES/README.md` before you share a project that contains `lib/`.

**Neural blocks** (`dlnet vendor add nn.<op>`, `from lib.nn import <op>`): the block and exactly the helper definitions it needs are copied into `lib/zoo/` (the same files `dlnet vendor add se` writes; `lib/nn/__init__.py` exports the block under its zoo name). The header of each file keeps the origin module, the source of the port with the licence of that source (`Reference: <source> (licence of the source: <licence>)`) and the DLNet version; the copy imports only `torch` and the standard library (`requirements.txt` says `torch>=2.1`), runs in an interpreter where `dlnet` cannot be imported, and with the same weights returns the same numbers as the zoo block (a test vendors every block into one project, runs it in such an interpreter and compares the output with the zoo block for the same state dict). The builder keeps the zoo signature: `se((8, 16, 16), kind="map", ratio=0.25)` returns the `nn.Module`; `dlnet toolbox doc nn.<op>` prints the call for a default instance. `vendor check`, `vendor update` (shows the diff) and `vendor sync` (a script with `from lib.nn import se` pulls `nn.se` in) work for these entries like for the rest. A bare name (`dlnet vendor add se`) still vendors as `lib.zoo.se`.

**Every block can be copied**, `nn.conv`, `nn.maxpool` and `nn.avgpool` (the paper-card primitives of `dlnet/zoo/ops_paper.py`) included.

Notebooks start with the cells from `dlnet.vendor.bootstrap_cells(["hsi"])` (put the project root on `sys.path`, `from lib import hsi`, `lib.env_check()` which lists the missing packages and the `pip install` line); `bootstrap_percent()` gives the same as a `# %%` script. `dlnet.vendor.check(project)` returns the problems as `Problem` records for other tools.
### Projects, Git, GitHub, worktrees and versions

DLNet manages project repositories using your own `git` and `gh` executables (no tokens are ever stored by DLNet).

```bash
dlnet project new demo --template bare       # only dlnet.project.yaml, AGENTS.md, .gitignore, main + dev (the default template is the research layout, see below)
dlnet project check --repo .                 # secrets, >100 MB files, misplaced data, LFS hints, .gitignore
dlnet git resolve FILE --choice theirs       # a merge conflict; a binary or deleted file takes one side whole
dlnet git status|diff|log|commit|push|pull   # backup commit before pull; push refused when behind
dlnet git branch|stash|resolve               # per-hunk conflict resolution (mine/theirs/both/both-reversed); `dlnet git commit` refuses while a merge has conflicts (finish with `resolve --complete`) (it works in a new repository before its first commit)
dlnet worktree add exp1 --branch exp-one     # creates git-ignored <repo>/.dlnet/worktree/exp1
dlnet github auth|repo|visibility|issue|pr|release
dlnet version create|restore|release v1.0    # restore creates a new commit, preserving history
```

Safety rules: `dlnet github repo --op create` defaults to public (pass `--private` for private); visibility changes require `--confirm`; `--force` push requires `--confirm-force force-push:<branch>`; deleting a remote repository requires `--confirm-delete <owner/repo>`; and `dlnet project check` blocks the first push on errors unless `--override-reason` is provided (it checks the branch that is pushed, also when another one is checked out; a file that Git LFS tracks counts with the size git stores).

Your work stays yours: `dlnet version restore TAG --no-backup` makes no backup commit, and refuses, before it changes a file, when uncommitted work is in the way; `dlnet git branch --op switch --stash` puts the stash back when git refuses the switch; `dlnet project new DIR --template bare` takes a folder that has files already, and refuses when it would overwrite one of them (`dlnet project open DIR` registers a folder as it is). `dlnet git resolve` tells a line `=======` of the file itself from the marker of git; when it cannot (the file was edited in between) it asks you to finish that conflict by hand. File names are taken literally: `a[1].txt` is that file, not a pattern.

### Research project (`dlnet project new ... --git`)

A PhD project runs for months; a single `example.py` loses the link between a reported number and its commit, config and data. The research template keeps that link.

```bash
dlnet project new thesis --dest ~/research --git     # the layout below; --github create|owner/name adds a GitHub repo (never pushed)
cd ~/research/thesis && pip install -e . && python -m pytest -q
dlnet project exp new "Wider layers help on the small split"   # E001: configs/exp/E001.yaml + a planned row in experiments/LOG.md
git add -A && git commit -m "E001: config"           # the config is committed before training
python scripts/train.py E001                         # one training per seed of `seeds` (1, 2, 3), on the GPU when there is one
python scripts/eval.py E001                          # the test split: look at it once, at the end
dlnet project check --repo .                         # the rules below
dlnet project promote ~/dlnet-projects/my_lab --repo .          # a lab becomes notebooks/my_lab and an experiment ID
dlnet chat --project ~/research/thesis               # the agent runs in the project and reads its AGENTS.md
```

**The first baseline.** A new project is checked out on its work branch `dev`; experiments start from `main` and are compared with what is finished on `main`. So train the baseline first, commit the log row that the training wrote, and bring it over: `git commit -am "E001: result"`, `git switch main`, `git merge dev`. Until then `dlnet exp start` and `dlnet exp validate` say that `main` has nothing to compare with, name the branch that has a finished baseline and give the commands. IDs are never given twice: `dlnet project exp new` and `dlnet exp start` count the logs of every branch and the experiments that run in their worktrees.

Layout: `pyproject.toml`, `src/<pkg>/` (`data.py`, `models/`, `losses.py`, `metrics.py`, `training.py`, `lib/`), `configs/base.yaml` and `configs/exp/E0NN.yaml`, `data/README.md` and `data/manifest.json` (sha256 per file; the data itself is git-ignored), `splits/splits.json`, `notebooks/`, `scripts/` (`train.py`, `eval.py`, `make_figures.py`), `tests/`, `experiments/LOG.md`, `runs/` (git-ignored), `paper/figures` and `paper/tables`, `requirements.lock`, `AGENTS.md` with a `CLAUDE.md` link, `.agents/memory.md`, `.gitignore` and `.gitattributes`. `lib/` holds the log, manifest, run and MLflow helpers copied from DLNet (standard library plus PyYAML): after `pip install -e .` the project and its tests run with `python -I` and without DLNet.

`experiments/LOG.md` is one markdown table with the columns `ID`, `hypothesis`, `config`, `commit`, `data`, `result`, `mlflow`, `status` (see the statuses below); tools read it, so keep the columns. `scripts/train.py` refuses a tree with uncommitted changes (`--allow-dirty` makes a scratch run and the log marks the commit `+dirty`; the mean over the seeds never mixes scratch runs with clean ones). `python -m <pkg>.lib.manifest update|verify|digest` hashes `data/`.

**Seeds and the GPU.** `configs/base.yaml` has `seeds: [1, 2, 3]`: `train.py` trains each one into `runs/E001/seed-N/` (`run.json`, `metrics.jsonl`, `model.pt`) and prints the mean and the standard deviation; the log row holds the mean over the seeds and `seeds=3`. `--seeds 4 5` (or `4,5`) trains others, `--device cpu|cuda` (or `train.device`) chooses the device (`auto`: the GPU when torch can use one). Compare experiments on the same seeds: `dlnet exp validate` needs at least three, the same on both sides.

**A project made with DLNet 2.10** has one run per experiment and no `--seeds`: its experiments cannot pass the merge gate, and in an experiment worktree its `scripts/train.py` runs the code of the main checkout when the project was installed with `pip install -e .`. Make a new project with 2.11 next to it and copy `scripts/`, `src/<pkg>/cli.py`, `training.py`, `figures.py` and `lib/` over yours (keep your changes in `training.py`: the parts that matter are `runinfo.check_code`, `runinfo.run_dir` and `folder=run_dir`), put `seeds: [1, 2, 3]` and `data.seed: 1234` into `configs/base.yaml`, `pythonpath = ["src"]` into `[tool.pytest.ini_options]`, and train the baselines again.

`dlnet project check` adds to the secret, size and `.gitignore` checks: the config of every logged experiment is committed and unchanged, data hashes match `data/manifest.json`, the splits file has a seed and fractions that sum to 1, or stored indices with a matching hash (template `hsi-sr`: a scale and two regions per scene), and is committed unchanged, `requirements.lock` exists, and no finished run came from a dirty tree or an unknown commit. A manifest or a `run.json` that cannot be read is an error of the report (`manifest_malformed`, `run_malformed`). `dlnet project promote LAB_DIR` is safe to repeat: it refuses, with nothing changed, to overwrite a file of yours in `notebooks/<lab>/` (also a copy you edited there), and a second lab with the same name. `research` is the default template; `--template hsi-sr` is described below; `--template bare` creates the small repository without the layout, and `--dest`, `--git` and `--github` never change the template. Log statuses are `planned`, `running`, `done`, `failed`, `abandoned`, plus `merged` and `rejected`, which the experiment merge and close of a later release write; `project check` refuses any other status.

### See what the networks did

For `hsi`, `hsi_sr` (also fusion) and `image_restoration`, the run page of the dashboard has the card **What the networks made of the test region**. The Lab shows the same card for a training that has ended, the page of a benchmark for all its networks, and Results > Paper for the cell of a suite you choose.

- **Pictures side by side**: the truth, the networks in the order of the table, the classical methods. True colour uses one contrast for all, taken from the truth, so a darker picture really is darker; or choose one band in grey. PSNR and SAM under a picture are of this picture: the training with seed 0. The table of results has the mean over all runs.
- **Error maps** below, all on one scale with its legend.
- **One pixel**: click a picture, or use the arrow keys (Shift: ten pixels). You see its spectrum for every method and the spectral angle to the truth. The axis is in nanometres when the file has `wavelengths` or you gave `--wavelengths`.
- **Zoom**: drag over a picture, or press Zoom in; all pictures show the same part.
- **Classification**: the map of every method next to the truth, a map of right and wrong pixels, and the accuracy of every class. Class names come from `class_names` in the data file, when it has them.
- **For the paper**: *Figure as PDF* (or *SVG*) is what is on the screen, 17 cm wide; *Pictures as PNG* has the pictures alone.

**Disk space.** The pictures are in `view/` of the run folder (`view.json` and one `.npz` per picture, 16-bit numbers), at most about 25 MB. A larger test region is cut to its middle, all bands stay, and the page says so. `--view-mb 100` keeps more, `--view-mb 0` keeps none; for trainings and benchmarks set `DLNET_VIEW_MB`. A benchmark keeps the pictures of seed 0 only and the truth once; the trainings of a sweep or an ablation study keep none, and neither do trainings on Colab.

**A run without pictures** was made before v2.22.0 or with `--view-mb 0`: run its command again, or train one of its networks.

`dlnet pack` leaves `view/` out, because the truth in it is a part of your data; `--with-data` puts it in. If you hand over a run folder yourself, delete `view/` first when the data must not be passed on.

### Start a thesis project: hyperspectral super-resolution (`--template hsi-sr`)

The same project as above, with the parts of a super-resolution study in place of the toy classifier. From an empty folder to the first table:

```bash
dlnet project new thesis --dest ~/research --git --template hsi-sr --data ~/scenes/PaviaU.mat --cube-key paviaU --scale 4
cd ~/research/thesis && git switch main              # the first baseline belongs on main
pip install -e ".[dev]" && python -m pytest -q
python scripts/train.py E001                         # the ready first experiment, seeds 1, 2 and 3
python scripts/eval.py E001                          # the test region: once, when the method is fixed
python scripts/make_figures.py                       # paper/tables and paper/figures
git commit -am "E001: result"
dlnet exp start "a wider network helps"              # the next idea, compared with E001 by `dlnet exp validate`
```

**Your scene** is copied into `data/` (it stays out of git) and listed with its sha256 in `data/manifest.json`. Without `--data` the project starts with a small synthetic scene: everything runs, but the numbers are no result, and the tables say `SYNTHETIC`. Put the real scene in later with `python scripts/make_split.py --scene FILE --cube-key NAME`.

**The protocol** is one committed file, `splits/splits.json`: for every scene one test region and one validation region, the scale, tile size, blur, noise and the rule for invalid values, made by the same code as `dlnet design --plugin hsi_sr` (see the options there). Training never loads the test region. The default is bicubic downscaling without noise, as in `dlnet design`; `python scripts/make_split.py --degrade gauss --noise-snr 30` changes it, for all scenes. Every run records the hash of this file, and `dlnet exp validate` refuses to compare two runs of different files, so decide it before you train.

- **More scenes:** `make_split.py --scene FILE2` adds one. Each scene gets a network of its own (scenes of different sensors have different bands); the log shows the mean over the scenes, the tables show each.
- **Another place of the regions:** `make_split.py --place 1 --out splits/place-1.json`, and `data: {splits: splits/place-1.json}` in the config of an experiment. The tables keep the places apart.

**What you compare with.** `bicubic` knows nothing about the blur. `back_projection` (Irani and Peleg 1991) does, and picks its number of iterations on the validation region, so it is the harder opponent; a gain over bicubic alone proves little. `small_edsr` is a small residual network after EDSR (Lim et al. 2017) that starts as bicubic interpolation. With `base: back_projection` under `small_edsr` in the config it starts as back-projection instead ([when that helps](#super-resolution-start)). Your own network goes into `src/<pkg>/models/`: `models/__init__.py` shows the four lines, and the project's tests check it at once. `AGENTS.md` tells your AI agent the same rules.

**What you get.** `paper/tables/results.csv` and `results.tex`: PSNR, SSIM, SAM and ERGAS of both classical methods and every evaluated experiment, mean and standard deviation over the seeds, and the difference to each classical method tile by tile (mean, on how many tiles it is better, p value of the Wilcoxon signed-rank test; neighbouring tiles are not quite independent, so do not lean on a p value near 0.05). `paper/figures/`: validation curves, one test tile in false colour with its error maps, its mean spectrum and the error of every band. The tile is the one with the median bicubic PSNR, not one that looks good. The scores of every tile are in `runs/E001/seed-1/<scene>/samples.npz`.

**How long it takes.** E001 (100 epochs) on a cut of PaviaU of 256 x 256 pixels, 103 bands, x4 (90 training patches, 16 test tiles) took 45 to 70 seconds per seed on four CPU cores, and the evaluation of the three seeds 11 seconds. The time grows with the number of training patches: the whole PaviaU scene has 400, so expect about four to five times as long. A GPU is used when torch finds one (`train.device: auto`); nothing has to be changed. The result on that cut: bicubic 29.40 dB, back-projection 29.75 dB, E001 29.80 ± 0.02 dB. Tile by tile E001 is 0.37 dB better than bicubic (on 15 of 16 tiles) but not better than back-projection (−0.02 dB, on 7 of 16): a network this small, trained on so little, is a starting point to beat, not a result. The two numbers can differ in sign because the PSNR of the table pools the error of all tiles, so tiles with large errors weigh more, while the difference is the mean over the tiles.

### Experiments: one worktree and one agent each (`dlnet exp`)

An experiment is a git worktree of the project with its own branch, so an agent can try an idea without touching `main`. It needs a research project in a git repository with `main` committed.

```bash
cd ~/research/thesis
dlnet exp start "Wider layers help on the small split" --agent claude --model sonnet   # E001 (E012 "..." picks the ID)
dlnet exp start E007                       # start a row that `dlnet project exp new` planned and you committed
dlnet exp list                             # id, state, folder ok/MISSING, ahead/behind main, dirty, running
dlnet exp status E001                      # branch, base sha, agent, runs, what runs there (--json for tools)
dlnet chat --exp E001 --permission accept_edits --message "try a lower learning rate, train and validate it"   # the agent runs in .dlnet/worktrees/E001
cd .dlnet/worktrees/E001 && python scripts/train.py E001 && cd -   # or train it yourself: the code of that folder, seeds 1 2 3; `scripts/eval.py E001` there, before the merge, adds the test number to the report
dlnet exp commit E001 "lr 0.003"           # every change of that folder, on the experiment's branch
dlnet exp check E001                       # before a training: the project's tests and `project check` on what would be merged
dlnet exp train E001                       # its scripts/train.py in the project's python (--seeds 1,2,3 --device cuda)
dlnet exp update E001                      # merge main into the experiment (experiments/LOG.md by row)
dlnet exp validate E001                    # the merge gate, every step reported, changes nothing
dlnet exp merge E001 --tag                 # the same gate under the main lock, then --no-ff into main
dlnet exp close E001 --reason "no gain"    # record it as rejected on main, remove the worktree
```

`start` creates the worktree `.dlnet/worktrees/E001` on branch `dlnet/exp/E001-wider-layers-help-on-the-small-split` (from `--from`, default the `default_branch` of `dlnet.project.yaml`, `main`), writes the log row and `configs/exp/E001.yaml` with the same code as `dlnet project exp new`, commits both, and records the experiment in `.dlnet/registry/worktrees.json` (id, branch, base sha, agent, model, state, MLflow experiment `<project>/E001`). `.dlnet/` is listed in `<git-common-dir>/info/exclude`, so `git status` is clean on main. Starting is refused when the base branch has uncommitted changes (the experiment would not contain what you see), when the ID already has a worktree, branch or log row, or when the folder is not a git research project. Two `start` at the same time are safe: each gets its own ID.

**Data.** The project ignores the contents of `data/`, so a worktree starts without data. `start` and `update` link every file under the project's `data/` into the worktree's `data/` (symbolic links, git-ignored like the data), so training and `dlnet project check` (the manifest hashes) work in the worktree and nothing is copied; `runs/` stays in the worktree. On Windows enable symbolic links (developer mode).

**Update.** `dlnet exp update E001` runs `git merge --no-ff` of the base branch into the experiment. If the worktree folder was deleted by hand, it is restored first (the branch is the source of truth). Conflicts are listed and left in the worktree for you to decide (`dlnet git resolve --repo .dlnet/worktrees/E001`, then `--complete`); nothing is resolved silently, and the command exits 1. It refuses a dirty tree, a detached HEAD and a worktree where another agent session or a program such as a training runs (the message names it). An agent window, an editor or an MCP server that only sits in the folder does not count here, nor in `train`, `validate` and `merge`; `close` waits for them too, because it removes the folder.

**Agent.** `dlnet chat --exp E001` runs the agent CLI in the worktree with the experiment's `--agent` and `--model` as defaults, `MLFLOW_EXPERIMENT_NAME` set, and `DLNET_EXP` in its environment. There is one writing agent per worktree: a second session on the same experiment gets the `ask` (read-only) level and a note. **What the agent may do** follows `--permission`: `ask` (the default) only reads; `accept_edits` lets it edit the files of the worktree and, through the tool `dlnet_experiment`, `commit` them on the experiment's branch, `check` them before a training (the project's tests and `project check`: gate steps 1 to 3, no verdict, not counted as a validation), `train` (a job with a log, polled with `dlnet_job`) and `validate`, without a shell and without `merge` or `close`, which it can only ask you for; `full` gives it every tool. `check`, `train` and `validate` run the project's code, so an agent that may edit that code can run what it wrote on your account: use `accept_edits` for an agent you would let work in the folder. `protect_main` (on by default; `dlnet project config --set protect_main=false` turns it off) keeps an agent from writing on `main`: in an agent session `dlnet git commit|push|pull|resolve|version|branch delete|stash apply` are refused on `main` or a detached HEAD at `main`, and `dlnet chat --project .` on a project checked out on `main` accepts only `--permission ask`. A person at a terminal is never blocked. Experiment branches (`dlnet/exp/*`, `dlnet/archive/*`) are never pushed: `dlnet git push` refuses them; GitHub gets `main` and tags only.

**Runs.** A run made in an experiment worktree writes `exp`, `branch`, `commit` and `seed` into `runs/<ID>/seed-N/run.json` and the tags `dlnet.exp`, `dlnet.branch`, `dlnet.commit` into its MLflow run (see "Record runs to MLflow"; without a server nothing changes). Worktrees made by `dlnet worktree add` (`.dlnet/worktree/<name>`) are listed by `dlnet exp list` apart, below the experiments, and are never treated as experiments. Merging and closing are the next section. The Python API is `dlnet.exp` (see its docstring).

#### The merge gate: `dlnet exp validate|merge|close`

An experiment reaches `main` only when it passes; a failed one leaves its numbers in the log. `validate` runs every step and changes nothing (it only counts a look, below); `merge` runs the same steps while holding the main lock (`.dlnet/locks/main.lock`, one change to `main` at a time; a second merge waits, then gives up naming the holder) and lands the experiment only if all pass. Exit code 0 means every step is `ok`.

| step | what it checks | when it fails |
|---|---|---|
| 1 tree | the experiment tree is clean, its branch has its row in `experiments/LOG.md`, no merge is open there, nothing runs there (the agent session that runs the command, an agent window, an editor, a viewer such as `tail -f` and the programs you pipe the command into do not count), the checkout of `main` (if any) is clean, and a merge into the CURRENT `main` has no conflict (`git merge-tree`, no checkout) | uncommitted changes, a running training, a conflict (the files are named: `dlnet exp update E001`) |
| 2 tests | the project's own `python -m pytest` in a scratch checkout of the merge commit (`.dlnet/tmp/`, gone afterwards): the merged result, not the branch | a failing test, no tests at all, a timeout (`--test-timeout`), pytest missing in the project's python (the message names it and the `pip install`) |
| 3 project_check | `dlnet project check` on that merged result; the data match `data/manifest.json`; no real file in the experiment's `data/` (it holds symbolic links to main's files, so a script that writes to `data/` changes the data of every other experiment: caught as a hash mismatch); the experiment does not touch `data/manifest.json` or `splits/` | any error of the check, a changed manifest or split |
| 4 verdict | E001 against the baseline, on the validation metric, at least 3 seeds on each side, through `dlnet.stats` | `tie` (unless accepted), `worse`, too few seeds |
| 5 runs | every run behind the verdict, on both sides, is countable (finished, a finite number for the metric, an integer seed, one run per seed, a `run.json` that parses: a run is never skipped silently, the message names it); the experiment's runs were trained from a clean commit on the branch, made in this experiment, from the code that is merged, with the same data version, split and epochs as the baseline's runs, and the baseline's runs come from commits of `main` | a dirty or foreign commit, a bad run, code changed after the runs (`trained before src/x.py changed in <sha>: train again`), a run that does not record its data, split or epochs |

Steps 2 and 3 are `skipped` when step 1 fails (a merge that cannot land is not worth testing); the report says why for every `failed` and `skipped` step and what to do. `--json` prints the report: `{id, ok, steps: [{n, name, title, status: ok|failed|skipped, message, fix, details}], verdict, baseline, metric, mode, validations, notes, message, accepted: [..], reason, tag, branch, head, target, target_tip}`. `verdict.verdict` is `better`, `tie`, `worse`, `too_few_seeds` or `seeds_differ`.

**The verdict.** The baseline is, in this order, `--baseline E007`, the one the hypothesis in the log names (`baseline: E007` anywhere in the text), or the best result on `main` (the mean over its runs of the metric, among the `done` and `merged` rows). The metric is `--metric`, else `metric` in `dlnet.project.yaml`, else the `val_*` that most runs have; only a validation metric decides (`val_`, `val.`, `val-`, `validation_`): `test_*`, `train_*`, `OA` and `oa_test` are refused (test is reported next to it, never decides). The direction is `--mode max|min`, else `metric_mode` in `dlnet.project.yaml`, else read from the WORDS of the name (`val_cancer_auc` is higher, `val_sam`, `val_loss`, `val_rmse` are lower; the lists are `HIGHER` and `LOWER` in `dlnet/exp/verdict.py`); a name with no known word, or with words of both kinds, is refused with "say --mode max|min or metric_mode", never guessed, and every report line says "higher is better" or "lower is better". Runs are paired by seed (`runs/E001/seed-N/run.json`) and both sides must have exactly the same seeds: otherwise the verdict is `seeds_differ`, no mean or difference is printed, and the message names the seeds to train (extra seeds on one side are never averaged in). They are compared with `dlnet.stats.paired` + Holm, the test `design` uses. `better` needs the test to reject at 0.05 and a mean difference larger than the seed noise (the larger standard deviation of the two sides). `worse` is the mirror image. Everything else is a `tie`: `--accept tie --reason "..."` lets it through, and the reason goes in the merge commit; `worse`, fewer than 3 seeds and `seeds_differ` never pass. When the baseline was chosen (`--baseline`, or `baseline:` in the log) and is not the best result on `main`, an experiment that beats it but not the best one needs `--accept below-best --reason "..."` too (`--accept` can be given twice); the merge subject then reads `E001 0.9000 (best on main E003 0.9300)` and the row says `chosen baseline E001, best on main E003 0.9300`. A constant gain with no variance cannot be tested and is a tie; a constant loss is `worse`.

**Same code.** The code that is merged must be the code that was measured: when the experiment's OWN commits changed anything outside `experiments/`, `doc/`, `docs/`, `tests/`, `paper/`, `.agents/`, `runs/` and `*.md` after a run, step 5 fails for that run (`trained before <file> changed in <sha>: train again`); a changed `configs/exp/E001.yaml` counts. Three seeds from three versions of the code do not pass. When only `main`'s commits changed code since the runs (after `exp update`), the gate passes and says so in `notes` and in the merge commit. Also noted, never failing: tests the experiment deleted or changed, and files whose name looks like `metric`, `eval`, `split` or `score` ("may change what the metric means").

**The python that runs the tests.** `--python`, else `test_python` in `dlnet.project.yaml`, else the project's own `.venv`, else the python that runs dlnet, and, when dlnet is an installed program (rpm, deb, setup.exe: `sys.executable` is `dlnet` itself), DLNet's GPU environment when `dlnet env setup` made one (it has torch and pytest), then `python3` or `python` on the PATH; `dlnet exp train` uses the same python; step 2 shows the command and where the python came from, and says so when there is none or pytest is missing in it.

**Runs are never removed to make a verdict pass.** Deleting a run after the numbers are known is cherry-picking: the messages say "train them on the baseline", never "remove the extra runs". A run that crashed may be deleted only with its reason noted in the log (`experiments/LOG.md`).

**What the gate cannot see.** `run.json` is a file on disk that whoever trains can edit: the gate checks that the runs are consistent and clean, not that they are honest. An experiment that changes the evaluation code (the metric, the split reading, the data loader) changes the meaning of its own metric; the notes point at such files, a person must read the diff. A test that was weakened to pass is listed, not judged.

**What the verdict cannot tell you** (every report says so in `notes`). The choice of baseline matters: the default, the best result on `main`, was itself picked for being the best, so its score is optimistic and the comparison is conservative; a baseline you pick that is not the best one makes a win easier and the claim is only "better than that baseline". Validating the same experiment again is another look: more seeds added after a tie, or another metric after a miss, inflate the result and the p-values do not account for earlier looks. DLNet therefore counts them (`validations` in the report, kept in the registry, never in git) and the merged log row says `validated 3x`; quote the count with the number. The verdict is on the validation metric over the seeds of one fixed split: it cannot see the sampling noise of the validation set, nor how many ideas were tried before this one.

**Merge.** `--no-ff` with the message `exp(E001): <hypothesis> | <metric> <value> vs <baseline> <value> | mlflow:<link>` (the link is the `mlflow` cell of the row, `-` when empty). The log row of the experiment is part of that commit: status `merged`, `commit` the experiment's last commit, `data`, and `result` (`val_acc=0.9503 vs E001 0.9000 (delta +0.0503, n=3, p=0.0004); test_acc=0.91; validated 1x`). `--tag` adds the tag `exp/E001` on it (tags `exp/*` are never pushed). `main` moves in one compare-and-swap `git update-ref`: if anything after the commit fails (the checkout of `main`, the registry), `main` is put back to exactly what it was, and nobody else's change to `main` is ever overwritten. It works when `main` is checked out in the project folder (that checkout is updated, and the merge refuses when it has uncommitted changes) and when it is not (nothing is checked out). The worktree is not removed after a merge; the runs are copied to `runs/archive/E001` (see below).

**The log.** Every experiment appends its row to `experiments/LOG.md`, so two experiments in parallel would conflict on every merge. `exp merge` and `exp update` merge that one file by row (union by ID): rows added or changed on one side are kept, rows with different IDs on both sides come out in ID order, and the same ID changed on both sides stays a conflict (`exp update` leaves it in the worktree for `dlnet git resolve`; `exp merge` refuses). No other file is resolved automatically.

**A merge that was killed.** `main` moves in one step and its checkout follows; if the process dies between the two, the checkout still holds the OLD files, so `git status` there shows the inverse of the merge as staged work: do NOT commit or stash it (that would write a commit that reverts the experiment). The next `dlnet exp merge E001` sees that `main` already holds the merge and brings the checkout to it with a two-way `read-tree`, which keeps your edits to files the merge does not touch (`checkout_repaired` in the result) and finishes the bookkeeping. When an edit collides with the merge (or the index is neither the old nor the new tree) it changes nothing and prints the commands that are safe: `git diff <old> --binary > my-edits.patch`, `git reset --hard main`, `git apply -3 my-edits.patch`, then the merge command again.

**Close.** `dlnet exp close E001 --reason "..."` records the experiment as `rejected` on `main` with the reason and the numbers (the mean of every metric over the finished runs, the count of validations). It is ONE commit on `main` built without a checkout: the log row and the experiment's config file (`project check` wants a committed config for every logged row), no code, data or split. Then the worktree is removed and the branch is kept as `dlnet/archive/E001` (`--delete-branch` removes it: its commits then live only until git collects them). Closing is refused, with nothing changed, while an agent or a trial runs there, while the worktree has uncommitted work (it names the files; `--discard-uncommitted` throws them away on purpose), while a merge is open, while HEAD is detached at commits that no branch holds, and when `main` is checked out and dirty. A merged experiment can be closed too, to clean up (no log change, no reason needed). Safe to repeat after a failure half way.

**Runs.** They are ignored by git, so removing the worktree would delete them. Both `merge` and `close` first copy `runs/E001` to `runs/archive/E001` of the project (plain copies, never hard links, so training that goes on in the worktree cannot change the archive); later experiments find a merged baseline's runs there. The archive always holds the runs that were judged: a refused or failed command puts it back as it was, and when other runs of that ID are there already they move to `runs/archive/E001.old-<time>` (`runs_aside` in the result), as do runs trained after the merge when a merged experiment is closed. `close --discard-runs` skips the copy when you really want them gone. Runs must record `epochs` and `split_sha256` next to `data` for step 5: `scripts/train.py` of the project template does since 2.11.0; older runs are trained again.

**Agents.** In an agent session (`DLNET_AGENT_SESSION=1`) the `dlnet` commands that commit, pull, resolve, tag, stash, drop a stash or revert refuse on `main`, and a stash made on `main` cannot be popped or dropped from another worktree. This is a safety net against accidents, not a security boundary: an agent with a shell can call git itself. The session cannot switch the rule off: `dlnet project config --set protect_main=...` and `default_branch=...` are refused (the same through the dashboard and MCP, which pass `via_agent`). `exp merge` and `exp close` write on `main`, so an agent may run them only at the permission level `full` that the user chose for the session (`dlnet chat --permission full`; the runner puts it in `DLNET_AGENT_PERMISSION`, an unknown level counts as the lowest); `validate` only reads and is open to every level. `dlnet git push` takes a plain branch name only: a refspec (`HEAD:main`, `+branch`, `a:b`, `refs/tags/...`) is refused, so the push rules cannot be walked around, and the tags `exp/*` are never pushed.


**From an AI agent and from the browser.** The MCP tool `dlnet_experiment` (`list`, `status`, `start`, `update`, `commit`, `check`, `train`, `validate`, `merge`, `close`) and the **Experiments** tab of the Projects page call the same code as `dlnet exp`; neither has a rule of its own. `merge` and `close` change `main`: an agent may run them only with permission `full`; over HTTP (`dlnet serve`) the server cannot know the agent's level, so the call is refused with a request that you allow in the dashboard (**Allow** on the Experiments tab) and the agent then repeats the same call once. An agent cannot choose the `python` that runs the project's tests (`test_python` of `dlnet.project.yaml` or the project's `.venv`; the report names the one used); a `validate` an agent asked for runs as that agent, and a `merge` you allowed runs only if the branch and `main` are still at the commits you saw (`dlnet exp merge --expect-head SHA --expect-target SHA`). `validate` and `merge` run the project's tests, so they are jobs with a log and a Cancel button (`dlnet exp validate E012 --progress --report FILE` is what the job runs).

### DLNet + leafgit in one toolbox

DLNet and leafgit (the paper repository: LaTeX, Overleaf sync) install next to each other and do not share a port:

| Program | Dashboard / IDE | MCP |
|---|---|---|
| DLNet | `dlnet ui`: 8780 | `dlnet serve`: 8781 (HTTP), `dlnet mcp --stdio` (no port) |
| leafgit | `leafgit ui`: 8765 (`--port`) | `leafgit mcp` (stdio, no port) |

`dlnet doctor` says whether leafgit is installed, which port it uses and that there is no conflict; a port held by DLNet itself is shown as running, and only a different program on a DLNet or leafgit port is a warning.

Register both servers over stdio (no token, no port), once per client:

```bash
# Claude Code
dlnet mcp register claude          # or: claude mcp add dlnet -- dlnet mcp --stdio
claude mcp add leafgit -- leafgit mcp
# Codex
dlnet mcp register codex           # or: codex mcp add dlnet -- dlnet mcp --stdio
codex mcp add leafgit -- leafgit mcp
# Gemini / Google Antigravity (agy)
dlnet mcp register antigravity     # or: agy mcp add ...   (see `agy mcp add --help`)
agy mcp add --help                 # add `leafgit mcp` the same way
```

From a merged experiment to the paper: the experiment lands on `main` of the research project with its numbers in `experiments/LOG.md`; make the table with `dlnet latex runs/<run>` (or the run's `results.tex`), copy or `\input` it into the paper repository's `tables/`, and let leafgit commit and sync that repository (`leafgit push`). The merge commit message `exp(E012): ... | metric value vs baseline | mlflow:<link>` is the sentence to cite; state how many validations the experiment had (the merged row says `validated 3x`).

### Example notebooks (`dlnet example`)

Curated examples live under `examples/<field>/<topic>/` (`example.py` in jupytext percent format as source of truth, generated `example.ipynb`, `README.md`, and `expected.json` metric ranges) and are packaged into `dlnet/examples_pkg/` without large data files. Each notebook follows the same eight-step order: Load and visualize, Profile and honest split, Standard baselines, Design a new network with DLNet, Load the designed model as a baseline row, Benchmark (multi-seed verdict via `dlnet.stats`), Results (generated from `results.json`), and References.

```bash
dlnet example list [--json]
dlnet example show tabular/sample_classification
dlnet example open tabular/sample_classification --to ~/dlnet-projects/sample_classification
dlnet example data tabular/sample_classification --to ~/dlnet-projects/sample_classification/data
dlnet example check ~/dlnet-projects/sample_classification
dlnet example run ~/dlnet-projects/sample_classification   # runs example.py; writes results.json next to it
dlnet example open tabular/sample_classification --to ~/labs/sc --jupyter --no-browser --port 8890
```

In the dashboard the **Examples** page does the same (gallery by field, an Open dialog for folder, git and GitHub, Run / Run all, benchmark tables, Open in Editor) and shows the `--jupyter` command line as text to copy; it never starts Jupyter itself ([ui.md](ui.md#examples)).

`dlnet example open` copies the example outside the DLNet repository and workspace into your own project folder and writes `AGENTS.md`, `.agents/memory.md`, `.gitignore`, `.gitattributes` (Git LFS rules for large datasets), and `dlnet.project.yaml` (no tokens or absolute paths). `--git` runs `git init` (first commit on `main`, then work on `dev`; an existing repository is left alone) and `--github create` makes a repository named after the folder through your own `gh` (public by default, `--private` on request; `--github owner/name` only links `origin`). Neither pushes: use `dlnet project check` and then `dlnet git push`. A failing `git` or `gh` is reported with the error id `E-GITOPS`. `--jupyter` then starts `jupyter lab` with the lab folder as its root (`--ServerApp.root_dir`, working directory = the lab folder) and returns when you stop it (Ctrl-C); it binds `127.0.0.1` unless you pass `--ip` (any non-loopback address prints a one-line warning, because the server is then reachable from the network), and `--no-browser` and `--port N` are passed through. DLNet uses `jupyter` from `PATH`, else `python -m jupyterlab` of the current interpreter; if neither exists it stops with `E-JUPYTER-MISSING` before copying anything and names `pip install jupyterlab`. The dashboard form for `example open` shows the same options. The MCP tool `dlnet_example` has no `open` action (it has `copy`) and never starts Jupyter: a server process must not spawn an interactive server. `dlnet example check` verifies step order, bootstrap cell, verdict cell, notebook output size, and split leakage via `dlnet.leakage`; your own text may be in any language. `dlnet example run` executes `example.ipynb` when the folder has one and `nbclient` and `nbformat` are installed (`pip install nbclient nbformat`), else `example.py` as a script, which needs nothing more than DLNet; the MCP tool does the same.

### Defend a design: ablation and motifs (`dlnet study`)

A PhD student has a design (a package, or a run of `dlnet design`) and must answer two questions: which part gives the gain, and is the gain real. `dlnet study` takes the design apart and says what happens, with statistics.

```bash
dlnet study plan   runs/a                       # the variants and the cost; nothing is trained
dlnet study ablate runs/a --data data.csv --target y --seeds 5     # train the original and every variant (resumable)
dlnet study show ab-top1_resmlp-1a2b3c4d        # the table again; also: export, cancel, list
dlnet study motifs runs                         # which ops, pairs and skips recur in the best designs of stored runs
```

- **What is taken apart.** One edit per variant: a module is *removed*; it is *replaced* by the plain op of the same kind and shape (attention on a map or a series becomes a 3x3 conv-BN-ReLU of the same width, attention or a block on tokens becomes a token-wise FFN, a block on a map becomes a conv of the same width and stride, a factorised layer becomes the dense layer, a skip connection is dropped, a mixture of experts becomes one expert; the plan says which op and why, and only ops of the registry are used); or it is *shrunk* (half the width, one layer less). A variant that does not build is listed `not possible` with the reason, one that crashes is `failed`, one over `--max-variants` (default 24; `--only se,attn_seq` picks ops) is `not run`: none is dropped in silence.
- **Same recipe.** The original and every variant train for the same number of epochs (the recipe of the package, or `--epochs`), with the lr, weight decay, batch size, data and split of the original, on seeds 0..N-1 (`--seeds`, default 5, at least 3). Each is an ordinary trial (`dlnet trials list`). The report says when the design was ranked on a shorter recipe than the one trained here.
- **The table** (`studies/<name>/study.md`, `study.json`, `study.tex`): per variant the mean validation difference to the original (variant minus original), its standard deviation over the seeds, a paired effect size, the paired t test with Holm over all variants, parameters and FLOPs. `n` is the number of seeds a row was compared on; the seeds that did not train are listed below the table with the reason. The words are `lower` / `higher` than the original only when the adjusted p is below 0.05 AND the difference is larger than the seed noise; anything else is `not distinguishable`, which is not "equal" and not "useless". The **validation** score decides; the test score is shown and never used to decide. `constant difference` (every seed lost exactly the same amount: no variance, no test) and `identical scores` are their own words. `plan` and `ablate` print, before any training, the smallest effect (mean difference over the sd of the differences) the chosen seeds and number of variants can ever call `lower` or `higher`; if your expected effect is smaller, raise `--seeds` or pick the parts with `--only` before looking at results. Formulas: [doc/algorithms.md](algorithms.md) section 9.
- **What it does not say.** An ablation shows what happens when the part is gone *in this network*. It does not say what the part is worth elsewhere, and the differences of different rows do not add up: parts interact. The sd comes from seeds on one split, so it does not contain the sampling noise of the validation set.
- **Resume.** Run the same command again: the study name is made from the package (its path, code and configuration) and every setting, so it finds its folder, resumes a trial that was stopped from its checkpoint, trains again one that had none or that failed, and never trains a finished trial twice. A package that was designed again gets a new study; the old one stays. If the *original* does not train, the study stops at once. `--jobs N` trains N networks at the same time; Ctrl+C stops cleanly.
- **Motifs.** `dlnet study motifs [run folders]` reads the top-K of the stored runs (`leaderboard.json` + each package's spec) and lists, per kind of data (`plugin/input kind`), the ops, op pairs (`a -> b`) and skip patterns (`res(op)`) that recur, counted once per run with a Wilson 95% interval. With fewer than `--min-runs` (5) runs of a kind it says `too few runs` and ranks nothing. Only winners are stored, so a motif that recurs is not shown to help.
- **MCP and dashboard.** The MCP tool `dlnet_study` has the same actions (plan, start, show, export, cancel, list, motifs); the dashboard Commands page has the form of `dlnet study` because it is drawn from the CLI parser.

### Is this network known already? (`dlnet novelty`)

The committee asks whether your design is known. `dlnet novelty runs/a` (or one package) answers with evidence, from what is on your machine:

```bash
dlnet novelty runs/a                    # every design of the run; add --rank 1 for one, --json for scripts
dlnet novelty runs/a/top1_resmlp --meta-store store.jsonl --papers papers/
```

- **What it is nearest to, how far.** The nearest designs of the library (zoo presets and family recipes), the paper cards, the earlier runs of the workspace and the meta store, with two tree edit distances kept apart (on the ops; with the parameters), the overlap of op sets and of op pairs, and what differs in words ("the neighbour has `se` where this design has `eca`"). Two specs that build the same computation written differently have distance 0.
- **What is unseen.** The ops and op pairs of the design that occur in none of the checked sources. The text says "not seen in the checked sources", never "new".
- **What was not checked.** The sources are listed with their sizes and dates, then what is missing (no meta store, no cards, a card that could not be read). **The literature is never searched.** A small distance does not mean the design is copied, and a large distance does not mean it is better.
- **Not its own neighbour.** The design itself is left out; the other designs of the same run are listed apart (`same_run`) and do not count as evidence that an op is known.
- **Every exported design carries it**: a `novelty` block in each row of `leaderboard.json` and a "Nearest known designs" section in `report.md`, made after the search (outside the budget). The index is `novelty/index.json` of the workspace (never inside a package); it is rebuilt per source when the files it reads change, about 0.2 s on this repository. A `design` whose `--out` is not in a `runs/` folder uses `$DLNET_NOVELTY_HOME`, else `~/.cache/dlnet/novelty-workspace` (it never writes into your project folder).
- **The Results page** shows the map of the explored design space: which tags and tensor kinds of the library the run sampled and which stayed empty. An empty cell is a region the search did not visit, not a region that is bad.
- **MCP and dashboard.** The MCP tool `dlnet_novelty` takes the same options; the dashboard Commands page has the form because it is drawn from the CLI parser. Method and limits: [doc/algorithms.md](algorithms.md) section 11.

### Hand over a pack: `dlnet pack`

A reviewer or a committee should be able to check every number with one command, without asking you anything.

```bash
dlnet pack runs/a --out packs/a --zip              # a design run (leaderboard.json)
dlnet pack ab-top1_resmlp-1a2b3c4d --out packs/s   # a study of the workspace; E012 --project . for an experiment
dlnet pack bm-mynet-3e50543b --out packs/b --zip   # a benchmark (`dlnet benchmark`): your network against the baselines
dlnet pack verify packs/a --data data.csv          # the reviewer: hashes, stored weights, training again
dlnet pack verify packs/a.zip --data data.csv --quick   # without training again
python reproduce.py --data data.csv                # the same, inside the pack, with Python and torch only
```

- **What is inside.** `pack.json` (data hashes, units, stored scores), `MANIFEST.sha256.json` (the sha256 of every file), `protocol/` (protocol, split indices, data card), `units/` and `packages/` (the exported packages and their trained weights), `results/`, `study/` or `run/` or `project/`, `environment/` (lock of Python, torch, CUDA, DLNet and every installed package, the git commit), `CITATION.bib`, `MODULES.md` (each module used with source and licence; a non-commercial or missing upstream licence is said at the top), `REPRODUCE.md` and `tools/` (the checker, standard library only). The `novelty` block of the leaderboard is copied when there is one.
- **Raw data.** Not copied unless `--with-data`. The pack stores the sha256, the size, the shape and how to load the file; with it the file is copied byte for byte, private text included (the command says when it finds some). The data of a run is looked for by name in `data/` and its subfolders; of several files with that name the one with the stored sha256 is taken (a run made before 2.19.0 stored none: give the files with `--data`, the cube before the ground truth when both have one name). `verify` first checks that your file is the same (`--data` once per file; a file named like the stored one in the current folder is found by itself).
- **What `verify` checks.** (a) every hash: a changed result, split or package fails and is named; (b) the stored weights give the stored test scores (not for a design run, which keeps no weights); (c) training again on the stored seeds gives the stored numbers, and a design run is run again with its stored command line. It says first how long (c) takes, from the seconds the runs recorded (without the start-up of each process). `--quick` skips (c).
- **The rule of each number** is in the report: `exact` when the device kind, the torch version and the CUDA version are the same and the run is on CPU with one thread, or it scores the stored weights on the same GPU model; then the numbers must be equal. Everywhere else there are two rules. `close`, for the stored weights scored again: only the rounding of the arithmetic differs, so half a percentage point of a share (accuracy, F1, R2) is allowed, at least two predictions of the split, two points for an average over classes (balanced accuracy, kappa, IoU) and 1 % of a number with a unit (RMSE, PSNR). `mean`, for training again on a GPU (also the same one: about one block in six does not train to the same bits twice) or on another machine: rounding grows during training, so a seed gives another network there; the mean over the seeds of each network is compared with the stored mean (t test), and a network with one seed is `unchecked` unless it repeats bit for bit. With few seeds only large differences are found: the re-evaluation is the sharp check, the retraining the independent one. A tolerance is never widened to make a check pass.
- **Exit codes.** 0 all checks passed (a check that does not apply, such as retraining under `--quick`, is `n/a`), 1 a check failed, 2 usage or a pack that is not one, 3 INCOMPLETE: something was skipped or unchecked (the data was not given, the search cannot be repeated, one seed, a design run again with another Top-K). `"ok"` in the JSON report is true only for exit code 0.
- **Private text.** Tokens, MLflow addresses, e-mail addresses and the home, folder, user and host names known to DLNet are replaced by `<token>`, `<mlflow>`, `<email>`, `<name>` (the git `user.name`), `<home>`, `<folder>`, `<user>`, `<host>` in every text file copied from your machine (whatever its suffix, also as JSON, LaTeX, a URL or a Windows path with forward slashes write them), and the pack is refused if one is left. Not changed, but said when the pack is made: the data files of `--with-data`, your network's code, and file names. A target column, a column or class, a data file or a file of your network that holds your user, host or git name keeps it, because the checks need it; that word then stays in the whole pack. The text DLNet writes from its own public data (`CITATION.bib`, `MODULES.md`, `modules.json`, and the DLNet URL) is written as it is: a git name equal to the owner of that URL or to an author named in `MODULES.md` does not change it. A user name shorter than 5 characters is only taken out inside paths.
- **Windows.** Names with `:` `<` `>` `|` `?` `*`, trailing dots or spaces, reserved names, paths over 200 characters and names that differ only in case are refused; the zip has no links and fixed dates; `verify` refuses a zip with a member that leaves its folder.
- **What the pack cannot guarantee.** Bit-identical numbers of a training on a GPU, on other hardware, another torch build or another thread count (the report says `close` and `mean` then, weaker statements). A design run is repeated only when it ran on an epoch budget (not a time budget), without the AI advisor or a meta store, and not on top of the cache of an earlier run; otherwise the check is `skip` and the verdict INCOMPLETE. A trial or a study run with the default thread count has no `exact` rule on CPU. Packages exported before 2.17.0 cannot be re-evaluated. A pack does not prove that the data is what you say it is, or that the split is honest: it proves that the numbers come from these files. The installed packages are listed, not installed; `requirements.lock.txt` is the list to install. Source code of an experiment comes from the branch in the registry; uncommitted changes are not in the pack.
- **A benchmark** (`dlnet pack NAME`, the name of `benchmarks/NAME`, finished and exported) is packed like a study: every network and every evaluation seed is a unit (package, flags with the learning rate, scores, weights), the network files you wrote are in `packages/<net>/` exactly as they were trained (`user_model.py` and the files it imports; byte for byte, their sha256 is the one the benchmark stored). Their licence is not known to DLNet: the pack says so at the top and invents none. Code is never edited: a path, name or address found in it is not removed, it is listed in `pack.json` (`benchmark.user_code.private`) and printed when the pack is made, so you can change the file and run the benchmark again. The learning-rate stage (every network at each rate, tuning seed 1000, validation only) is stored with its scores; `verify` does not repeat it, it checks that the rate each network uses is the best of the stored scores and repeats the evaluation seeds at that rate. The classical references are numbers of the design run: stored, not repeated (`n/a` in the report). `verify` rebuilds `benchmark.json`, `benchmark.md` and `benchmark.tex` from the stored per-seed scores with the same functions (`benchmark_stats`, `study_stats`) and compares: the numbers of `benchmark.json` within a relative 1e-9 (another scipy or numpy may differ in the 12th digit; a larger difference is FAIL and names the network and the field), the verdict, its words and the network meant exactly; `benchmark.md`, `.tex` and the other sentences byte for byte only when your DLNet is the version that wrote the pack, otherwise the report says `n/a (written by DLNet X, this is Y)`. It also checks that the scores the table was built from are the stored scores of the units. This step needs DLNet (without it: SKIP, INCOMPLETE).
- **MCP and dashboard.** The tool `dlnet_pack` (action build or verify, as jobs; folders only under `packs/`) and the form of `dlnet pack` on the Commands page.

### Benchmark your own network (`dlnet benchmark`)

You wrote a network. The paper needs one table: your network against the baselines, on the same split, with the same preprocessing, the same number of epochs and the same seeds, with statistics a reviewer accepts. From an empty file to that table:

```bash
# 1. baselines on your data (once; this is the usual design)
dlnet design --data data/d.csv --target y --budget 10m --out runs/d
# 2. a working file for your kind of data (tabular | image | series | hsi), then edit it into your network
dlnet benchmark --template image > models/mymodel.py
# 3. check it: builds the network and runs one forward and one backward pass on a real batch; trains nothing
dlnet benchmark check --model models/mymodel.py:Net --against runs/d --data data/d.csv --target y
# 4. the table (resumable; Ctrl+C and the same command goes on)
dlnet benchmark --model models/mymodel.py:Net --against runs/d --data data/d.csv --target y --seeds 5
```

- **The file is plain PyTorch.** No base class, no `import dlnet`. `FILE.py:Name` names a class (an `nn.Module`) or a function that returns one. It is called `Name(in_dim, out_dim)`, or with the keyword arguments it declares: `in_dim`, `out_dim`, `input_shape` (the shape of ONE sample) and anything else you declare and give with `--model-arg width=64` (`Net:width=64` when several `--model` are given). `forward(x)` gets the batch the data plugin builds, the same for every network: tabular `(batch, features)` with `in_dim` = features; image `(batch, channels, H, W)` with `in_dim` = channels; series `(batch, channels, time)`; hsi `(batch, bands, patch, patch)` with `in_dim` = bands after PCA (a 3-D CNN adds the channel axis itself: `x.unsqueeze(1)`). It returns ONE tensor of raw scores `(batch, out_dim)` (regression: `out_dim` is 1). No softmax at the end: training applies cross-entropy to the scores itself. `dlnet benchmark --template KIND` prints a file that follows all of this, with the interface as a comment at the top.
- **Before anything trains** the file is imported, the network built, and one forward and backward pass run on a real batch of your data, in a throwaway copy. Each thing that goes wrong names what to change: the file is not found; it raises at import (with the line of your file); the class is missing; an argument cannot be given or has no default; the object is not an `nn.Module`; the network has no parameters or all are frozen; the input shape is wrong (the message shows the batch shape and what your code raised, with your line); `forward` returns a tuple; it ends in softmax; the last layer has the wrong width; no gradient reaches the parameters (`.detach()`, `.item()`, numpy, `argmax` or `no_grad` in `forward`); it fails on a batch of one sample in evaluation. A last training batch of one sample is skipped by the Trainer, so BatchNorm networks are fine. A network that needs a fixed input size works when its size matches the data; otherwise the shape error says what it got.
- **One file or several.** The network may live in several files of the folder of your model file: `import blocks`, `from layers.attn import Attn`, a package with relative imports (`layers/__init__.py`, `from . import util`). They are found by reading the source (`ast`, nothing is imported in the DLNet process), recursively, and copied into the package next to your file, sealed by the manifest; torch, einops and any installed package are left alone. The sha256 that decides "your file changed" covers all of them (`config.yaml` lists file -> sha256) and the refusal on resume names the file that changed, was added or removed. A local module named like a file of the package (`core`, `model`, `train`, `data_io`...) or of the standard library or torch is refused with what to rename; an import that leaves the folder (`from ..x import y`, a symlink to outside) is refused; a relative import in the model file itself cannot work (write `from blocks import X`); a module that is neither a file next to your network nor installed says so. Through MCP every copied file must be in `models/`, too.
- **Same everything.** Every network (yours, the baselines of the run, the classical references) trains as an ordinary trial (`dlnet trials list`; the folder keeps a copy of your file and its sha256) with the same Trainer (the current `core.py` is copied into every package), the same split and preprocessing (the data recipe of the first baseline; a baseline of another recipe is refused), the same epochs (`--epochs`, default the recipe of the first baseline) and the seeds 0..N-1 (`--seeds`, default 5, at least 3).
- **Fair hyperparameters.** By default the same small learning-rate search for every network: each is trained at every rate of `--lr-grid` (default 0.0003, 0.001, 0.003) on a tuning seed (1000) that is not one of the evaluation seeds, same split and epochs, and keeps the rate with the best VALIDATION score; the test score takes no part. With one rate there is nothing to choose: no search run is trained and the report says that the rate was given. `--lr X` fixes the rate of yours only (the baselines are still searched): the report then says in capitals that the comparison is one-sided. `--no-tune` skips the search (each baseline keeps the rate of its design, yours that of the first baseline). Weight decay and batch size: each baseline has the value its design searched, yours the value of the first baseline unless `--wd` / `--batch` is given; what a sweep promoted into a package is not used. The table shows lr, weight decay and batch of every network, and says how each lr was chosen.
- **The table** (`benchmarks/<name>/benchmark.md`, `.json`, `.tex`): per network the mean and sd of the validation score over the seeds, the test score (reported), parameters, FLOPs of one sample (counted the same way for every network), seconds per epoch; for HSI also OA, AA and kappa and the accuracy of every class; per baseline the paired difference to yours (yours minus it), its sd, effect size, the paired t test with Holm over ALL baselines and classical references, and the words of the one verdict rule (`exp/verdict.py::judge`): `better` or `worse` (beyond the seed noise, and since v2.20.0 also on the validation samples: the interval in brackets does not contain 0) or `not distinguishable`, with the reason. A benchmark therefore says the same as `dlnet design` about the same samples; networks trained before v2.20.0 have no per-sample record (`samples.npz` in the trial folder), there the seeds decide alone and the notes say so. "Not distinguishable" and "worse" are results and are said as such. The first lines say who beats yours; **a network that loses to a classical reference (SVM, random forest, logistic regression...) says so at the top.** The reference is one number on the same split, compared with your per-seed scores by a one-sample test (when your score is the same on every seed no test is possible, and the first lines give the difference); it is listed as `not compared`, with the reason, when the run was made before v2.19 with several splits (its score on this split is not stored: run `dlnet design` again) or on another data file. The validation score decides; the test score is only reported. How large a difference must be with your seeds: [algorithms.md](algorithms.md) section 13.
- **Resume, and a changed file.** The benchmark name is made from the settings, so the same command finds its folder and goes on: a trial that was stopped resumes from its checkpoint and a finished one is never trained twice (Ctrl+C or a power cut alike). If your file changed since (its sha256 is in the state), the command refuses, says which file changed, and never mixes old and new results: choose another `--run-name` (MCP: `name`) or remove `benchmarks/<name>`. The same holds for the data file. After a failure (a full disk, a GPU in use) the same command trains again what failed and keeps what finished, also when only some baselines failed and the benchmark is done. Baselines that were designed again (another split, preprocessing or recipe) make a new benchmark.
- **Free the disk.** The trainings (`trials/`, by far the largest folder of a workspace) can be deleted with `dlnet trials delete ID` when a benchmark or a study is done: it keeps its table, every metric of every seed and the comparison (`benchmark.json`) and says that they are the saved ones. The weights are gone then, so make the pack before (`dlnet pack`). One that is still running trains a deleted training again.
- **Several networks.** Repeat `--model`: the first is the one the table is about, the others are compared with it like baselines. `--against` takes a run folder of `dlnet design` (its top-K packages and its classical references) or a package, repeated for several; preset names are not accepted: build them with `dlnet design`.
- **Safety.** Your file is code, and it runs with your rights, in the trial process, as every `train.py` does. Through the MCP server (`dlnet_benchmark`: template, check, start, show, export, cancel, list) the file must be in `models/`, a folder a client cannot write (like `runs/`), so a client cannot make the server run code it wrote itself.
- **Next steps.** A benchmarked network is a trial folder like every other (`trials/<id>/package`). `dlnet pack NAME --out DIR --zip` packs the whole benchmark for a reviewer (see "Hand over a pack" above): every network and seed with its weights, the learning-rate search, your files as they were trained, the table; `dlnet pack verify DIR --data FILE` re-evaluates and retrains the evaluation seeds and rebuilds the table. `dlnet study ablate` of a benchmarked network is not built yet. In a project of `dlnet project new`, `dlnet exp` trains the project's own scripts (see "Experiments" above); `dlnet benchmark` is the table of a network against the baselines of a design, and the two do not touch each other.

#### Many scenes and conditions in one table (`dlnet benchmark suite`)

A paper on hyperspectral images needs more than one scene and more than one blur, scale or split. A suite is a file that names them all; every scene under every condition (a *cell*) becomes an ordinary benchmark, and the suite joins the results. The complete example, super-resolution of Pavia University, Salinas and KSC by 4 with two degradations:

```bash
dlnet benchmark --template hsi-sr > models/mymodel.py            # a working network; edit it into yours
dlnet benchmark suite --template hsi-sr > sr-suite.yaml          # a working suite file; edit it (hsi: classification)
dlnet benchmark suite check sr-suite.yaml     # reads every scene, a few steps of every network, the time it will take
dlnet benchmark suite run sr-suite.yaml       # trains; Ctrl+C or a power cut, and the same command goes on
dlnet benchmark suite show sr-suite           # the report so far (sr-suite.yaml works too)
dlnet benchmark suite export sr-suite --tables scene     # benchmarks/sr-suite/export/
```

```yaml
name: sr-suite
plugin: hsi_sr                  # or hsi
scenes:
  - {name: PaviaU, file: data/PaviaU.mat, cube_key: paviaU}
  - {name: Salinas, file: data/Salinas_corrected.mat, cube_key: salinas_corrected}
  - {name: KSC, file: data/KSC.mat, cube_key: KSC, dtype: int16}      # see "Signed scenes"
conditions:
  x4-bicubic: {scale: 4, degrade: bicubic}
  x4-gauss-30dB: {scale: 4, degrade: gauss, blur_sigma: 2, noise_snr: 30}
models:
  - models/mymodel.py:Net       # or {file: models/mymodel.py:Net, args: {width: 48}}
baselines: [edsr, rcan, sspsr, mst]
epochs: 100
seeds: 5
lr: [0.0003, 0.001, 0.003]
```

- **Scenes.** `file` and `cube_key`, for `plugin: hsi` also `gt` and `gt_key`. `options` holds options for this scene only (they go before those of the condition): `options: {test_region: [0, 0, 128, 128]}`. `against` names packages or run folders of `dlnet design` made on this scene; they join the cells whose data recipe is the same, and because they exist for one scene only they are in its tables and not in the ranks.
- **Conditions** are the options of `dlnet design` for that plugin without the dashes, so everything the plugin can do is available: scale, blur, noise, regions, fusion; split, patch, training pixels per class. An unknown name is refused with the list of the known ones.
- **Baselines** are network families with fixed settings close to their papers, the same in every cell; nothing is searched on your scenes but the learning rate. The report lists width, depth, batch and source of each and what differs from the paper. Change one with `{family: edsr, width: 64, depth: 16}`. They are trained with the recipe of DLNet, so their numbers are not those of the papers. For super-resolution: `srcnn`, `vdsr`, `edsr`, `rcan`, `sspsr`, `fcnn3d`, `swinir`, `mst`, `lowrank`, `unfold`; the classical references (bicubic interpolation, iterative back-projection...; SVM and others for `hsi`) are always rows.
- **Two starts in one table.** For super-resolution a baseline can name the image it starts from: `baselines: [edsr, {family: edsr, base: back-projection}]` gives the rows `edsr` and `edsr-ibp` in the same cells ([what that is](#super-resolution-start)). `sr_base: back-projection` in a condition sets the start of all networks of that condition, yours too. `both` is refused, because a benchmark does not search.
- **The same budget for all**: `epochs`, `seeds` and the learning-rate rule hold for every network (`lr: recipe` = no search, each keeps the rate of its settings; one rate = no search, every network trains at it). 3 seeds are the least for a verdict; with 2 you get scores and spreads, and nothing is counted as won or lost.
- **`check`** lists every scene that cannot be read, every network that does not fit a cell, and the warnings of the data, before hours of training. Its time comes from a few real steps of each network in each cell on this computer.
- **`run`** trains one cell after the other, on a GPU one training at a time. A cell that fails is reported and the others go on (exit code 1); the same command tries it again. A finished cell is never trained twice, and new scenes or conditions can be added to the file. When the settings, your network or a scene of a started cell changed, the command refuses: give the changed suite another `name`.
- **The report.** Validation decides, and one table shows it; the test tables (PSNR, SSIM, SAM, ERGAS, UIQI; OA, AA, Kappa) are marked "reported only". Best bold, second underlined, mean ± standard deviation over the seeds. Then your first network against every method: mean rank, wins, ties and losses over the cells (a win needs the seeds and the paired interval over the samples of the cell to agree), the paired difference in every cell, and how far the rank of each method moves between the conditions.
- **Statistics over the scenes** (Friedman with Iman-Davenport, then Wilcoxon with Holm) need at least 6 scenes; with fewer the report says so and gives no p value. The conditions of one scene are averaged first, they are not independent scenes. See [algorithms.md](algorithms.md), section 13.
- **Export**: `suite.md`, `suite.csv` (every number), `suite.tex` (booktabs), `results.json`, your suite file, and `provenance.json` with the sha256 of the data and of your files, and the versions, processor or GPU of every cell. Each cell can also go to a reviewer: `dlnet pack sr-suite.PaviaU.x4-bicubic`.
- **Before you write the claim.** `suite show`, `suite export` and `suite.md` list what a reviewer will ask, each `AGAINST` the claim, `OPEN` or `OK`, with the numbers and the next step. The rules are fixed and read only the files: wins, ties and losses against every method (the best classical one on its own), whether test confirms the wins of validation, whether there are enough scenes for a test and for the number of methods compared, cells with too few independent samples (they are not ties), an order that changes with the condition or the metric, one test region only, unequal seeds or learning-rate search, a network larger than every baseline, baselines that differ from their papers, files changed since the training, different versions or devices. It does not judge the idea.
- **Signed scenes.** `KSC.mat` stores small negative reflectances as unsigned numbers (65535 is -1). `dtype: int16` reads such a cube as signed; the copy is in `benchmarks/<suite>/scenes/`, your file is not changed. `dlnet design` with `hsi` or `hsi_sr` warns about such a file.
- **What a suite does not do.** Every network is trained and tested on the same scene. Training on one scene and testing on another is a different question, and a suite does not answer it. It has no plugins but `hsi_sr` and `hsi`.
- **MCP and dashboard.** `dlnet_benchmark` has the actions `suite_template`, `suite_check`, `suite_run` (background jobs), `suite_show` and `suite_export`; your network must be in `models/`. In the dashboard, Results > Benchmarks lists suites and benchmarks, a suite links to its cells, and the form is on the Commands page (`benchmark`, action `suite`).

#### The table and the figure for a paper (Results > Paper)

In the dashboard, **Results > Paper** lists the suites, the single benchmarks and the thesis projects that have a results table. For a suite or a benchmark it shows:

- **The table.** Choose the scores, the conditions, test or validation, the methods and their order. It starts with the test scores, which a paper prints; validation decided which network is better. Bold is the best and underlined the second best of the methods shown; a method you leave out that would have been one of the two is named. With several scenes a column is a scene and every condition or score is a block of rows, so the table fits on a page.
- **Copy LaTeX, Copy CSV**, or download them: exactly the table on the screen. The LaTeX needs `\usepackage{booktabs}` and nothing else; its caption says what is shown, the scale and degradation, epochs, seeds and what bold means. A table of five scenes fits a page with margins of one inch and the full width of a two-column journal; between the wider default margins of `article` it does not: show fewer scenes, or add `\usepackage[margin=1in]{geometry}`.
- **The figure** (SVG or PDF): your network minus every method, one mark per scene and condition. A filled mark: the 95 % paired interval of that cell leaves 0 out; hollow: it does not; a cross: not judged. From 6 scenes on, a line shows the interval over the scenes that belongs to the signed-rank test of the report. Of the classical methods only the best is drawn.
- **The pictures** of the cell you choose, as described under [See what the networks did](#see-what-the-networks-did), with their own figure as PDF.
- **Before you write the claim**, the list described above, and **the commands to repeat it** with the suite file, versions, device and data fingerprints.

The PDF names the standard fonts Helvetica and Symbol and does not embed them. When a journal asks for embedded fonts: `gs -o out.pdf -sDEVICE=pdfwrite -dPDFSETTINGS=/prepress in.pdf`.

### Record runs to MLflow

If you keep an [MLflow](https://mlflow.org) server (for example on a mini PC on your LAN), DLNet records every training run there: per-epoch curves, hyperparameters, the final validation and test scores and the run files. DLNet needs no `mlflow` package: it talks to the server's REST API with the standard library.

```bash
# on the mini PC (MLflow 3.5 and later answer only to names they know; an address like 192.168.1.20 needs no --allowed-hosts):
#   mlflow server --host 0.0.0.0 --serve-artifacts --allowed-hosts "minipc.lan:5000,localhost:*"
# once per workspace:
dlnet mlflow set http://minipc.lan:5000 --experiment my-phd           # [--token T | --username U --password P]
dlnet mlflow status                                                    # settings and "the server answers"
dlnet trials train ...                                                 # now appears on http://minipc.lan:5000
dlnet design --data data.csv --target y --out runs/a                   # a parent run + one child per Top-K entry
dlnet mlflow sync                                                      # record finished trials that were missed
dlnet mlflow off                                                       # stop recording (settings are kept)
```

- **What is recorded.** Per epoch (`step` = epoch): `train_loss`, `val`, `lr`, `seconds`, `gpu_mem_mb`. Params come from the package's `config.yaml`. Tags: `dlnet.trial_id`, `dlnet.package`, the git commit and, for design children, `mlflow.parentRunId`. At the end `val_*` and `test_*` scores, `params`, the run is set to FINISHED, and the artifacts `config.yaml`, `report.md` and `metrics.jsonl` are uploaded (the server needs the artifact proxy, `--serve-artifacts`, and no `--default-artifact-root`; an experiment keeps the place it was created with). When the server does not take the files, one warning says so and the run still gets its numbers and its end. The weights (`model.pt`) are uploaded only with `dlnet mlflow set --model` (or `DLNET_MLFLOW_MODEL=1`).
- **Research projects and experiments.** With a server set, `dlnet exp train E012` records every seed as one run `E012-seed-1`, `E012-seed-2`, ... in the MLflow experiment `<project>/E012`: one point per epoch for every number of `metrics.jsonl`, the merged config as params, the tags `dlnet.exp`, `dlnet.branch`, `dlnet.commit` and `dlnet.seed`; `scripts/eval.py` adds `test_acc`. The `mlflow` cell of `experiments/LOG.md`, and with it the merge message, links that MLflow experiment; `run.json` has the page of each run. `dlnet exp train` takes the settings of `dlnet mlflow set` made **in the project folder**, else those of the workspace. When you start `python scripts/train.py E001` yourself (the baseline on `main`), set the address in the shell first: `export MLFLOW_TRACKING_URI=http://minipc.lan:5000`. The link holds the address of your server and is committed with the log: use a name that you may publish if the repository is public. When the server is away the training goes on, its numbers stay in `runs/<ID>/seed-N/`, and that seed has no page.
- **A project made with DLNet 2.10 or 2.11** does not record. Make a new project next to it and copy `src/<pkg>/lib/` over yours; in your `training.py` add `mlflow_log` to the import from `.lib`, call `runinfo.write_config(run_dir, cfg)`, open the run with `with mlflow_log.project_run(run_dir, **runinfo.mlflow_run(root, cfg, state)) as track:` around the epochs, call `track.row(row)` after each epoch, pass `mlflow=track.url` to `runinfo.finish_run`, and call `mlflow_log.add_scores(run_dir, {"test_acc": test_acc})` in `evaluate`.
- **Training never depends on the server.** Each request has a 3 s timeout; the first failure prints one warning and turns MLflow off for that run. `metrics.jsonl` stays the source of truth, and `dlnet mlflow sync [TRIAL_ID ...]` records what is missing (it also completes a run that stopped halfway, and marks failed trials FAILED). Running it twice records nothing twice; a trial that the server refuses, for example because its run was deleted on the MLflow page, is named and the others go on (exit code 1). A resumed trial continues in the same MLflow run without repeating epochs. If the server refuses the parameters, one warning says why and the metrics are still recorded.
- **Settings.** `dlnet mlflow set` writes `<workspace>/mlflow.json` (mode 0600; the file tools refuse to read it; in a git checkout it is listed in `.git/info/exclude`, so it is never committed). Trials, sweeps, the dashboard and `dlnet design` pass it to the programs they start as `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_TRACKING_TOKEN` (or `MLFLOW_TRACKING_USERNAME`/`MLFLOW_TRACKING_PASSWORD`); a variable you set yourself wins, and with another `MLFLOW_TRACKING_URI` (or your own user or token) the stored sign-in is not sent. A package you run by hand (`python train.py`) records when those variables are set in your shell.
- **Colab.** A Google machine cannot reach a LAN server, so a Colab trial is recorded from this computer after it is downloaded.
- **Disk errors.** A full disk, a read-only workspace or a quota ends any command in one line, `E-DISK-WRITE`, with the path and exit code 1; free space or choose another folder and run it again (a finished run is not touched).
- **Errors.** `E-MLFLOW-UNREACHABLE` (no answer in 3 s, or a server error) and `E-MLFLOW-AUTH` (token or password refused) come with the next step. The trial page of the dashboard has an "Open in MLflow" link; the MCP tool `dlnet_mlflow` (`status`, `sync`) does the same for an agent.

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `cannot tell the data type` | the message lists the arrays in the file: rename them to `X`, `y` or use `--x-key`, `--y-key` together with `--plugin` |
| `--out` already has old results | DLNet does not delete a folder it does not recognize; choose a different `--out` |
| `no valid candidate: ... none fits --max-params ...` | relax the limit (the message tells how many parameters the smallest candidate has) or raise `--per-family`, `--zoo` |
| Only a few candidates are trained | raise `--budget`, or lower `--zoo`, `--per-family`, or use `--seeds N` |
| Verdict "does not beat the baseline" | that is a real result: the classical baseline is good enough for this data, or the budget is too short |
| `every candidate failed to train` | see `failed_candidates`/the log: usually an lr that is too large, data containing `inf`, or a faulty spec in `--extra-specs` |
| A run takes much longer than the budget, especially when running several commands at once | see the Budget section in `leaderboard.md`; set `--threads` so the total number of threads ≤ the number of CPUs |
| A training was stopped (power cut, reboot, killed) | `dlnet trials list`, then `dlnet trials resume TRIAL`: it goes on from `last.pt`, written after the first epoch and then every 5 epochs or 5 minutes; a trial stopped before its first epoch ended starts again. A trial whose dashboard or server was killed is shown as `lost` and can be resumed too |
| Out of GPU memory | set `--max-vram`, lower `--zoo-width` |
