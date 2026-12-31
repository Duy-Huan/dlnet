"""Packager: write Top-K baseline packages, leaderboard and profile."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
from fnmatch import fnmatch
from pathlib import Path

from . import jsonsafe, manifest, paired, plain_words, sr_start, standalone, view
from .cli_util import EXIT_FAIL, CliError, log
from .novelty import markdown as novelty_md

HERE = Path(__file__).parent

TESTS_CONFTEST = """\"\"\"Puts the package folder on sys.path, so `python -m pytest <package>/tests` runs from any folder.\"\"\"
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""

PREDICT_PY = '''"""Predict with this baseline after `python train.py` (which writes model.pt, preprocess.json).

    python predict.py --data new_file [--msi msi_file] [--out predictions.npy|.csv] [--export model.pt2|model.onnx]

new_file has the same format as the training data, without labels (CSV: the same columns;
.npz: the same array names; HSI: a cube). Output: class labels / target values in the original
units (segmentation: masks, reconstruction: images, HSI: a class map, hsi_sr: the super-resolved
cube of a LOW-resolution input cube; fusion: also give --msi, the high-resolution multispectral
image of the same scene). Requires: torch, numpy.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import inference

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="predictions.npy", help=".npy, or .csv for one value per row")
ap.add_argument("--device", default="cpu")
ap.add_argument("--msi", help="hsi_sr fusion packages: the high-resolution multispectral image (the second input)")
ap.add_argument("--export", help="also save a deployable graph: model.pt2 (torch.export) or model.onnx")
a = ap.parse_args()

model, meta, cfg = inference.load(HERE, a.device)
X = inference.prepare_input(meta, cfg, a.data, a.msi)
pred = inference.predict(model, meta, X, device=a.device)
if a.out.endswith(".csv"):
    with open(a.out, "w", newline="", encoding="utf-8") as f:  # quotes a label that has a comma
        rows = np.asarray(pred).reshape(len(pred), -1)
        csv.writer(f, lineterminator="\\n").writerows([str(v) for v in row] for row in rows)
else:
    a.out += "" if a.out.endswith(".npy") else ".npy"  # numpy adds it to the name
    np.save(a.out, pred)
print(f"predictions {np.shape(pred)} -> {a.out}")
if a.export:
    idx = np.arange(min(2, len(X)))
    sample = X[idx] if hasattr(X, "map_shape") else X[: len(idx)]
    print("exported", inference.export(model, sample.to(a.device), a.export))
'''


def core_recipe() -> str:
    from . import core

    return core.RECIPE


def core_recipe_detail() -> dict:
    from . import core

    return dict(core.RECIPES[core.RECIPE])


def restoration_text(m: dict) -> str:
    from .restoration_data import text

    return text(m)


def _fmt(m: dict, task: str) -> str:
    if task == "super_resolution":
        more = ""
        if "psnr_image" in m:  # a run of an older version has only the pooled numbers
            more = (f"; mean over the images: PSNR {m['psnr_image']:.2f} dB, SSIM {m['ssim_image']:.4f}; "
                    f"UIQI {m['uiqi']:.4f}")  # fmt: skip
        return (f"PSNR {m['psnr']:.2f} dB (SSIM {m['ssim']:.4f}, SAM {m['sam']:.2f} deg, "
                f"ERGAS {m['ergas']:.3f}{more})")  # fmt: skip
    if task == "restoration":
        return restoration_text(m)
    if task == "reconstruction":
        return f"MSE {jsonsafe.score_text(m['mse'])} (PSNR {m['psnr']:.2f} dB)"
    if task == "regression":
        return f"{jsonsafe.score_text(m['rmse'])} (R2 {m['r2']:.3f})"
    if task == "anomaly":
        return f"AUROC {m['auroc']:.4f} (average precision {m['average_precision']:.4f})"
    if task == "multilabel":
        return f"F1 macro {m['f1_macro']:.4f} (micro {m['f1_micro']:.4f}, exact {m['subset_accuracy']:.4f})"
    extra = f", kappa {m['kappa']:.4f}" if "kappa" in m else ""
    if "miou" in m:
        return f"mIoU {m['miou']:.4f} (pixel acc {m['accuracy']:.4f}{extra})"
    return f"{m['accuracy']:.4f} (bal {m['balanced_accuracy']:.4f}{extra})"


def _short(t: dict, task: str) -> str:
    if task == "super_resolution":
        more = (
            f", per image: psnr {t['psnr_image']} dB, ssim {t['ssim_image']}; uiqi {t['uiqi']}"
            if "psnr_image" in t
            else ""
        )
        return f"psnr {t['psnr']} dB, ssim {t['ssim']}, sam {t['sam']}{more}"
    if task == "restoration":
        return restoration_text(t)
    if task == "reconstruction":
        return f"mse {t['mse']}, psnr {t['psnr']} dB"
    if task == "regression":
        return f"rmse {t['rmse']}"
    if task == "anomaly":
        return f"auroc {t['auroc']}, ap {t['average_precision']}"
    if task == "multilabel":
        return f"f1 macro {t['f1_macro']}, exact {t['subset_accuracy']}"
    k = f", kappa {t['kappa']}" if "kappa" in t else ""
    if "miou" in t:
        return f"mIoU {t['miou']}, pixel acc {t['accuracy']}{k}"
    return f"acc {t['accuracy']}, bal {t['balanced_accuracy']}{k}"


def _cost_line(cfg: dict) -> str:
    if cfg.get("flops") is None:
        return "not measured"
    return (
        f"{cfg['flops']:,} forward FLOPs per sample (matrix multiply and convolution only), about "
        f"{cfg['vram_mb']:.0f} MB training memory at batch {cfg['batch']} (estimate, not measured on a GPU)"
    )


def _hp_note(hp: dict) -> str:
    src = hp.get("source")
    if not src or src["estimated"] is None:
        return " (searched; not estimated)"
    e = src["estimated"]
    gns = (e.get("gradient_noise_scale") or {}).get("b_simple")
    gns = f", B_simple {gns:.0f}" if gns else ""
    return (
        f"\n  - Adopted: {src['adopted']}. Estimated lr {e['lr']:.2g}, batch {e['batch']}, "
        f"wd {e['wd']:.2g}{gns}; validation {jsonsafe.score_text(src['val_searched'])} (searched) vs "
        f"{'n/a' if src['val_estimated'] is None else format(src['val_estimated'], '.4f')} (estimated)"
    )


def verdict(top1: dict, reference: list[dict], n_val: int, task: str, primary: str = "accuracy",
            n_test: int | None = None, test_optimistic: bool = False,
            seed_counts: list[int] | None = None, leaky_split: bool = False,
            y_val=None, y_test=None) -> dict:  # fmt: skip
    """Acceptance rule (conservative). A win needs all of:

      - on validation, a margin over the best reference (picked on validation) beyond the run-to-run
        std of top1, and the paired interval of the difference over the validation samples above 0;
      - on the held-out test split, the paired interval of the difference above 0 against EVERY
        reference model, not only the validation winner.
    Comparing on validation alone is optimistic: top1 is the best of many candidates.

    The paired interval (`paired.compare`) is the sampling error of the DIFFERENCE: both models are
    scored on the same samples. The sampling error of one score (`search.sampling_noise`) is up to 30
    times larger and hid real wins (BUG-329).

    No correction for the number of references: "beats every reference" is an intersection-union test
    (Berger, Technometrics 24(4), 1982, Theorem 1). The hypothesis to reject is "at least one reference
    is as good"; it is rejected only when every single comparison rejects at its level, and the chance
    of that is at most the level of the one comparison whose hypothesis is true. A correction (Holm,
    Bonferroni) is for the opposite claim, "beats at least one".

    `val_noise` and `test_noise` are what the margin must exceed: the larger of the std over the runs
    (validation) and the distance from the margin to the limit of the interval (`paired.noise`), so
    `margin > noise` is the rule. `paired` holds the intervals themselves: `val` (the best reference),
    `test` (one entry per reference, the one hardest to beat first). Results without a per-sample record (a
    reference or a run of an older version): `paired` is None and the noise is the sampling error of one
    score, as before v2.20. Fewer than `paired.MIN_UNITS` independent samples: no win (`few_units`).

    `test_optimistic`: some test rows were used to select the model (the splits of this data type
    are not nested), so the test numbers cannot support a win: beats_reference is False.
    `y_val`, `y_test`: the labels of the two parts. The sampling error of a balanced accuracy, AUROC,
    average precision or macro F1 depends on the class sizes; without the labels it is the one of an
    accuracy, which is too small when a class is rare (BUG-128).
    `seed_counts`: number of runs of each Top-K model; unequal counts are reported.
    `leaky_split`: validation and test samples share information with training samples (pixels
    inside the patches of training pixels), so every score is optimistic: no win is declared.
    A top-1 with ONE run has no seed-to-seed spread to compare with (the +/- is then only the
    sampling error of the validation set, which research QA measured at 1.7 to 3.2 times smaller
    than the gap between two seeds, UX-005): the margins are still reported as an indication
    (`indicative_win`) but `beats_reference` stays False (the project protocol asks for several
    seeds, agent.md 12.3).
    """
    from .search import sampling_noise

    best_ref = reference[0]
    margin = top1["val_mean"] - best_ref["va"]["score"]
    test_margin = top1["test"]["score"] - max(
        r["te"]["score"] for r in reference
    )  # vs every reference
    pairs = _paired_with(top1, reference)
    rows = [] if pairs is None else [pairs["val"], *pairs["test"]]
    few = not all(p["reliable"] for p in rows)
    if rows and all(p["low"] is not None for p in rows):
        noise = paired.noise(margin, top1["val_std"], rows[0])
        test_noise = paired.noise(test_margin, 0.0, rows[1])
    else:  # nothing to pair, or one unit only: the error of one score stands in
        noise = max(top1["val_std"], sampling_noise(top1["val_mean"], primary, n_val, y_val))
        test_noise = sampling_noise(top1["test"]["score"], primary, n_test or n_val, y_test)
    passes = (
        margin > noise and test_margin > test_noise and not (test_optimistic or leaky_split or few)
    )
    counts = list(seed_counts) if seed_counts else []
    single = bool(counts) and counts[0] < 2
    ok = passes and not single
    return {
        "beats_reference": bool(ok),
        "single_seed": single,
        "indicative_win": bool(passes and single),
        "leaky_split": bool(leaky_split),
        "test_optimistic": bool(test_optimistic),
        "seed_counts": counts,
        "unequal_seeds": len(set(counts)) > 1,
        "few_units": few,
        "paired": None
        if pairs is None
        else {"val": paired.tidy(pairs["val"]), "test": [paired.tidy(p) for p in pairs["test"]]},
        "val_margin": jsonsafe.tidy(margin),
        "val_noise": jsonsafe.tidy(noise),
        "test_margin": jsonsafe.tidy(test_margin),
        "test_noise": jsonsafe.tidy(test_noise),
        "top1_val": jsonsafe.tidy(top1["val_mean"]),
        "best_reference": best_ref["name"],
        "best_reference_val": jsonsafe.tidy(best_ref["va"]["score"]),
        "best_reference_test": jsonsafe.tidy(best_ref["te"]["score"]),
    }


def _paired_with(top1: dict, reference: list[dict]) -> dict | None:
    """The paired comparisons of the verdict: top1 with the best reference on validation, and with every
    reference on test, the smallest lower limit first. None when one of them has no record."""
    val = paired.against(top1, reference[0], "va")
    rows = []
    for r in reference:
        p = paired.against(top1, r, "te")
        if p is None:
            return None
        rows.append({"reference": r["name"], **p})
    if val is None:
        return None
    rows.sort(key=lambda p: float("-inf") if p["low"] is None else p["low"])
    return {"val": {"reference": reference[0]["name"], **val}, "test": rows}


def mean_reference(per_fold: list[list[dict]]) -> list[dict]:
    """Average each reference model over the splits (one list of results per split, the split of the
    packages first); `splits` keeps the scores of every split for `reference_on`."""
    if len(per_fold) == 1:
        return per_fold[0]
    out = []
    for name in [r["name"] for r in per_fold[0]]:
        rs = [r for fold in per_fold for r in fold if r["name"] == name]
        m = {"name": name, "seconds": round(sum(r["seconds"] for r in rs), 1), "n_splits": len(rs)}
        if "code" in rs[0]:
            m["code"] = rs[0]["code"]
        m["splits"] = [{k: r[k] for k in ("va", "te", "samples") if k in r} for r in rs]
        for sp in ("va", "te"):
            m[sp] = _mean_metrics([r[sp] for r in rs])
        out.append(m)
    out.sort(key=lambda r: -r["va"]["score"])
    return out


def _mean_metrics(ms: list[dict]) -> dict:
    return {k: float(sum(m[k] for m in ms) / len(ms)) for k in ms[0]}


def reference_on(reference: list[dict], splits: list[int] | None) -> list[dict]:
    """The references as they score on the splits one model ran on (`search.splits_of`: a split run
    twice counts twice), best validation first. A budget that ends early leaves a model on split 0
    only, and one split can be much easier than the mean over all of them (BUG-060). `reference`
    itself when there is one split, when the runs are not known or when they cover every split
    equally often."""
    n = len(reference[0].get("splits") or [])
    if n < 2 or not splits or len({splits.count(i) for i in range(n)}) == 1:
        return reference
    out = [
        {**r, **{sp: _mean_metrics([r["splits"][i][sp] for i in splits]) for sp in ("va", "te")}}
        for r in reference
    ]
    return sorted(out, key=lambda r: -r["va"]["score"])


def hyperparameters(r: dict, recipe_epochs: int) -> dict:
    """The full training setting of one baseline, plus how it was obtained."""
    cfg = r["cfg"]
    hp = {
        "optimizer": "AdamW",
        "lr": cfg["lr"],
        "weight_decay": cfg["wd"],
        "batch_size": cfg["batch"],
        "epochs": recipe_epochs,
        "lr_schedule": "cosine",
        "grad_clip_norm": 5.0,
        "dropout": cfg["dropout"],
        **{
            k: cfg[k]
            for k in (
                "width",
                "depth",
                "rank",
                "rank_ratio",
                "patch",
                "encoder",
                "attention",
                "experts",
            )
            if k in cfg
        },
    }
    est = r.get("hparams")
    if est:
        hp["source"] = {
            "adopted": est["adopted"],
            "searched": est["searched"],
            "estimated": est["estimated"],
            "val_searched": est["val_searched"],
            "val_estimated": est["val_estimated"],
            "methods": [
                "LR range test (Smith 1506.01186)",
                "gradient noise scale B_simple (McCandlish 1812.06162)",
                "normalized weight decay (Loshchilov & Hutter 1711.05101)",
            ],
        }
    return hp


_OWN = (
    "leaderboard.md",
    "leaderboard.json",
    "profile.json",
    "reference/results.json",
    "reference/samples.npz",
    "results.tex",
)
# what the export and the commands of a package write into it; its code is in the manifest
_PACKAGE_FILES = (manifest.NAME, "report.md", "architecture.svg", "best_hparams.json", "preprocess.json",
                  "model.*", "generator.pt", "weights.pt", "predictions.*", "samples.npy",
                  "tests/test_model.py", "tests/conftest.py")  # fmt: skip
_CACHES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
REFERENCE_SAMPLES = "reference/samples.npz"  # `<index>.<va|te>.<name>`: `reference_samples`
CACHE_NAME = ".dlnet_cache.json"  # kept between runs (resume); see search.RunCache
TMP_NAME = ".dlnet_export_tmp"  # the new output is built here, then swapped in
PARTIAL_NAME = ".dlnet_export_partial"  # exists only while the swap runs: a cancel leaves it


def reference_samples(run) -> dict[str, dict]:
    """`{name: {"va", "te"}}`: what every classical reference of a finished run did on each sample of the
    split of the packages; {} for a run of an older version."""
    kept = paired.load(Path(run) / REFERENCE_SAMPLES, depth=2)
    try:
        rows = json.loads((Path(run) / "reference" / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {r["name"]: kept[str(i)] for i, r in enumerate(rows) if str(i) in kept}


def check_out_dir(out) -> bool:
    """Refuse a non-empty directory that is not a DLNet output. True if old output is present.

    A folder left by a cancelled export (only the temp folder / partial marker, or a previous
    output) is accepted, so the user can simply run again."""
    from .search import RunCache

    out = Path(out)
    if out.is_file():
        raise CliError(f"--out {out} is a file; give a folder", error_id="E-OPTION-VALUE")
    kept = (CACHE_NAME, RunCache.SAMPLES)
    files = [p for p in out.iterdir() if p.name not in kept] if out.exists() else []
    own = (out / "leaderboard.json").exists() or (out / PARTIAL_NAME).exists()
    if files and not own and any(p.name != TMP_NAME for p in files):
        raise CliError(
            f"--out {out} is not empty and does not look like a DLNet output; "
            "pick an empty or new directory (nothing was deleted)",
            error_id="E-OUT-NOT-EMPTY",
        )
    return bool(files)


def _recorded(out: Path) -> list[str]:
    """The package folders the last run says it wrote into `out`: the rows of leaderboard.json (those of
    `gan` and `unfold` have no name, only the first --topk of them have a folder), or the marker of a
    swap that broke off."""
    names: list = []
    with contextlib.suppress(OSError, ValueError, AttributeError, TypeError, KeyError):
        board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
        for i, r in enumerate(board["top_k"], 1):
            if board.get("task") in ("gan", "unfold"):
                names.append(
                    f"top{i}_dcgan" if board["task"] == "gan" else f"top{i}_lista_K{r['K']}"
                )
            else:
                names.append(r["name"])
    with contextlib.suppress(OSError, UnicodeDecodeError):
        names += (out / PARTIAL_NAME).read_text(encoding="utf-8").splitlines()[1:]
    return [n for n in dict.fromkeys(names) if re.fullmatch(r"top\d+_[^/\\]+", str(n))]


def _as_written(pkg: Path) -> bool:
    """Is everything in the package folder from DLNet: its code as exported, no other files?"""
    if pkg.is_symlink() or manifest.problems(pkg):
        return False
    code = json.loads((pkg / manifest.NAME).read_text(encoding="utf-8"))["sha256"]
    files = [p.relative_to(pkg) for p in pkg.rglob("*") if not p.is_dir() or p.is_symlink()]
    return all(_CACHES & set(f.parts) or f.as_posix() in code
               or any(fnmatch(f.as_posix(), n) for n in _PACKAGE_FILES) for f in files)  # fmt: skip


def _set_aside(p: Path) -> None:
    new, i = p.with_name(f"kept_{p.name}"), 1
    while new.exists() or new.is_symlink():
        i += 1
        new = p.with_name(f"kept_{p.name}_{i}")
    p.rename(new)
    log(f"[out] {p} was changed or holds files DLNet did not write: kept as {new.name}")


def _clear_old(out: Path, packages: list[str]) -> None:
    """Remove only what a previous DLNet run is known to have written: its reports and the folders
    `packages`, when nobody changed them or added a file (those are renamed). Everything else stays,
    whatever its name (BUG-280)."""
    for p in (out / n for n in _OWN):
        if p.is_file():
            p.unlink()
    view.remove(out)
    with contextlib.suppress(OSError):  # it holds other files, or is not there
        (out / "reference").rmdir()
    for d in (out / n for n in packages):
        if d.is_dir() and _as_written(d):
            shutil.rmtree(d)
        elif d.exists():
            _set_aside(d)
    left = sorted(p.name for p in out.glob("top[0-9]*_*"))
    if left:
        log(f"[out] not written by the last run, left as they are: {', '.join(left[:8])}"
            + (" ..." if len(left) > 8 else ""))  # fmt: skip


def _prepare_tmp_dir(out: Path) -> Path:
    """Create `out` and an empty temp folder inside it for the new output; the old output stays
    untouched until the new one is complete (see `_publish`)."""
    check_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / TMP_NAME
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    return tmp


def _publish(tmp: Path, out: Path) -> None:
    """Swap the finished output in: the package folders first, leaderboard.json last (it is what
    readers look for), all inside a window marked by PARTIAL_NAME."""
    marker = out / PARTIAL_NAME
    old = _recorded(out)
    names = sorted(p.name for p in tmp.iterdir() if p.name != "leaderboard.json")
    marker.write_text("\n".join(["export in progress; run dlnet again", *old, *_recorded(tmp)]) + "\n",
                      encoding="utf-8")  # fmt: skip
    _clear_old(out, old)
    for n in [*names, "leaderboard.json"]:
        if (out / n).exists():
            _set_aside(out / n)
        (tmp / n).replace(out / n)
    tmp.rmdir()
    marker.unlink()


@contextlib.contextmanager
def staged(out_dir):
    """The folder to write a new result into; it replaces the old one in `out_dir` when the block ends
    well (`design`, `gan`, `unfold`). A disk that cannot take it (full, read-only, over quota) ends in
    one line and no temp folder; the previous output is untouched (BUG-007, BUG-285)."""
    out = Path(out_dir)
    try:
        tmp = _prepare_tmp_dir(out)
        yield tmp
        _publish(tmp, out)
    except OSError as e:
        shutil.rmtree(out / TMP_NAME, ignore_errors=True)
        raise CliError(
            f"cannot write {out_dir}: {e.strerror or e}", EXIT_FAIL, error_id="E-DISK-WRITE"
        ) from e


def _write_model_files(d, i, cfg, plugin, data) -> str:
    """Copy the runtime files into the package and write `model.py`; return the note for report.md.

    model.py is the network itself as plain PyTorch source (dlnet/standalone.py), checked against
    the searched model. Only if that is not possible: the spec interpreter + a copy of the zoo."""
    shutil.copy(HERE / "core.py", d / "core.py")
    shutil.copy(
        HERE / "mlflow_log.py", d / "mlflow_log.py"
    )  # core.py imports it when MLflow is switched on
    shutil.copy(HERE / "view_keep.py", d / "view_keep.py")  # the picture of a tracked training
    shutil.copy(HERE / "inference.py", d / "inference.py")
    for name, src in plugin.extra_files.items():
        shutil.copy(src, d / name)
    return write_model(d, i, cfg, plugin, data["out_dim"])


def write_model(d, i, cfg, plugin, out_dim) -> str:
    """`model.py` of a package (with `zoo/` beside it when it cannot be one file); the note for report.md."""
    model_note = "`model.py` is plain PyTorch (no DLNet import): the network's own source"
    try:
        if not cfg.get("spec"):
            raise standalone.Unsupported("no zoo spec")
        how = standalone.write_package(
            d, {k: v for k, v in cfg.items() if k != "params"}, out_dim,
            f"Network `{sr_start.name(cfg)}` (top{i})",
        )  # fmt: skip
        return model_note + f", {how} to the searched network"
    except standalone.Unsupported as e:
        shutil.copy(plugin.model_file, d / "model.py")
        if cfg.get("spec"):
            for name, src in plugin.extra_dirs.items():
                shutil.copytree(src, d / name, ignore=shutil.ignore_patterns("__pycache__"),
                                dirs_exist_ok=True)  # fmt: skip
        if cfg.get("base"):
            (d / "sr_base.py").write_text(standalone.start_source(), encoding="utf-8")
        return f"`model.py` builds the network from config.yaml with the bundled `zoo/` ({e})"


def _config_of(r, arch, hp, plugin, data, seed, epochs_recipe) -> dict:
    return {
        "plugin": plugin.name,
        "task": data["task"],
        "split_seed": seed,
        "in_dim": data["in_dim"],
        "out_dim": data["out_dim"],
        "primary_metric": data["primary"],
        "arch": arch,
        "hyperparameters": hp,
        "data": plugin.data_config(data),
        "recipe": {
            "epochs": epochs_recipe,
            "schedule": "linear warm-up (5 %) then cosine",
            "select": "best-val checkpoint",
            "name": core_recipe(),
            **core_recipe_detail(),
        },
        "search_result": {
            "val_mean": r["val_mean"],
            "val_std": r["val_std"],
            "epochs_used": r["epochs"],
            "seeds": r["n_seeds"],
            "splits": r.get("n_splits", 1),
            "test_std": r.get("test_std"),
        },
    }


RECIPE_EPOCHS = 100  # the length of the full training recipe written into every package


def full_budget_note(epochs: int, recipe: int, final: int | None = None) -> str | None:
    """Words for a model whose rank came from a short search, not from the full recipe.
    `final` = epochs of the optional final retrain (design --final-share)."""
    if max(epochs, final or 0) >= recipe:
        return None
    again = "" if final is None else f", retrained for {final} epochs"
    return (f"ranked at {epochs} epochs{again}, not trained to full budget "
            f"(the full recipe is {recipe} epochs)")  # fmt: skip


def _budget_line(r: dict, recipe: int) -> str:
    final = (r.get("final_train") or {}).get("epochs")
    note = full_budget_note(r["epochs"], recipe, final)
    out = "" if note is None else f"- Training length: {note}.\n"
    if final is not None:
        f = r["final_train"]
        out += (f"- Final training ({final} epochs, full recipe, not used for ranking): "
                f"validation {f['val']}, test {f['test']}\n")  # fmt: skip
    return out


def _against_line(v: dict | None) -> str:
    """The lines of the top-1 report that say how it stands against the references."""
    lines = paired.verdict_lines(v or {})
    if not lines:
        return ""
    return "- Against the classical references, on the same samples:\n" + "".join(
        f"  - {x}\n" for x in lines
    )


def _paired_md(v: dict) -> list[str]:
    lines = paired.verdict_lines(v)
    if not lines:
        return [("\nNo record of what each model did on every sample (a cached run of an older version, or a "
                "metric without one), so the margins are held against the sampling error of one score: a "
                "small real difference stays hidden.")]  # fmt: skip
    unit = v["paired"]["val"]["unit"]
    return [
        (
            "\nThe same samples, model against model (the difference of the primary metric with its 95 % "
            "interval):\n"
        ),
        *(f"- {x}" for x in lines),
        (
            "\nBoth models are scored on the same samples, so this interval is about the difference, not about "
            f"either score. It comes from drawing the {v['paired']['val']['units']} independent units of the "
            f"validation part (unit: {unit}; test likewise) again and again. A win needs every interval "
            "above 0 and a validation margin beyond the spread over the runs."
        ),
    ]


def _report_of(i, r, cfg, arch, hp, data, model_note, nov=None, v=None) -> str:
    task = data["task"]
    caveats = ""
    if data.get("leaky_split"):
        caveats += ("- **Caveat: leaky split.** Validation and test samples overlap the patches of "
                    "training samples: these scores are optimistic and not reliable.\n")  # fmt: skip
    if r["n_seeds"] < 2:
        caveats += ("- **Caveat: single seed.** One run: the +/- is only the validation sampling "
                    "error; the seed-to-seed spread is unknown and can be several times larger.\n")  # fmt: skip
    data_line = f"- data for train.py: `{data['data_path']}`\n" if data.get("data_path") else ""
    return (
        f"# top{i}: {sr_start.name(cfg)}  {r['roles']}\n\n{caveats}"
        f"- Config: `{arch}`\n- Origin: {cfg.get('origin', 'legacy family')}\n- Params: {cfg['params']:,}\n"
        f"- Cost model: {_cost_line(cfg)}\n"
        + (
            f"- Start: the network adds its correction to {sr_start.text(cfg['base'])}\n"
            if cfg.get("base")
            else ""
        )
        + f"- Validation ({data['primary']}): {jsonsafe.score_text(r['val_mean'])} +/- {jsonsafe.score_text(r.get('val_noise', r['val_std']))} "
        f"({r['n_seeds']} runs on {r.get('n_splits', 1)} split(s), {r['epochs']} epochs)\n"
        f"- Test (mean over runs): {_fmt(r['test'], task)}, "
        f"primary metric +/- {jsonsafe.score_text(r.get('test_std', 0.0))}\n"
        f"- Hyperparameters: lr {hp['lr']:.2g}, weight decay {hp['weight_decay']:.2g}, "
        f"batch {hp['batch_size']}, dropout {hp['dropout']}, AdamW, cosine, "
        f"{hp['epochs']} epochs (full recipe), clip {hp['grad_clip_norm']}"
        f"{_hp_note(hp)}\n"
        f"{_budget_line(r, hp['epochs'])}"
        f"- Model file: {model_note}\n"
        f"{data_line}"
        f"- Search time spent on this candidate: {r['train_seconds']}s\n"
        f"- Indistinguishable-group id: {r['group']} (same id = the validation scores cannot be told apart)\n"
        f"{_against_line(v)}\n"
        f"Short search budget only. Re-train with the full recipe (see `python train.py -h`); "
        f"neighbouring ranks may reorder.\n\n"
        f"Use: `python train.py --data ...` writes model.pt and preprocess.json; then "
        f"{data.get('use') or '`python predict.py --data new_file` predicts in the original label units'} "
        f"(`--export model.pt2` saves a deployable graph). Training recipe: {core_recipe()} "
        f"{core_recipe_detail()}.\n\n"
        f"Tests: `pip install pytest torch pyyaml` once (an installed DLNet does not bundle pytest), "
        f"then `python -m pytest tests` in this folder.\n"
        + (f"\n{novelty_md(nov)}" if nov is not None else "")
    )


PREDICT_DIFFUSION_PY = '''"""Super-resolve a low-resolution cube with this diffusion model (DDIM sampling) after `python train.py`.

    python predict.py --data low_resolution_cube [--out sr.npy] [--seed 0] [--steps N] [--device cpu]

The sampler starts from noise: --seed picks that noise (the same weights, cube, --steps and --seed
give the same cube), --steps is the number of DDIM steps (default: the number this model was designed
with; fewer is faster and blurrier, more is slower). Requires: torch, numpy.
"""
import argparse
from pathlib import Path

import numpy as np

import inference

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="predictions.npy", help=".npy")
ap.add_argument("--device", default="cpu")
ap.add_argument("--seed", type=int, default=0, help="seed of the sampler's noise")
ap.add_argument("--steps", type=int, help="DDIM steps (default: the designed number)")
ap.add_argument("--export", help="not available for a sampler: the network takes the noisy cube and gamma")
a = ap.parse_args()
if a.export:
    raise SystemExit("--export saves one forward pass; a diffusion model is a sampler, export is not offered")

model, meta, cfg = inference.load(HERE, a.device)
n = inference.diffusion_steps(meta, a.steps)
print(f"DDIM sampling: {n} steps, seed {a.seed}, eta {meta['diffusion'].get('eta', 0.0)}")
X = inference.prepare_input(meta, cfg, a.data)
pred = inference.predict(model, meta, X, device=a.device, seed=a.seed, steps=a.steps)
a.out += "" if a.out.endswith(".npy") else ".npy"  # numpy adds it to the name
np.save(a.out, pred)
print(f"predictions {np.shape(pred)} -> {a.out} ({n} DDIM steps, seed {a.seed})")
'''


def _paired_rows(chosen: list) -> list[dict]:
    """For every Top-K model: `vs_top1` and `vs_above`, its validation score minus that of the first
    model and of the model one place above, paired on the validation samples; None for the first
    one, for another number of epochs and without a per-sample record."""
    out: list[dict] = []
    for i, r in enumerate(chosen):
        others = {"vs_top1": chosen[0], "vs_above": chosen[max(i - 1, 0)]}
        out.append({k: paired.tidy(paired.between(r, q, "va")) if i and q["epochs"] == r["epochs"] else None
                    for k, q in others.items()})  # fmt: skip
    return out


def start_row(cfg: dict) -> dict:
    """`start` of a leaderboard row: the image a super-resolution network starts from, unless it is bicubic."""
    b = cfg.get("base")
    return {"start": {"kind": b["kind"], "iterations": b["steps"]}} if b else {}


def start_md(rows: list[dict]) -> list[str]:
    """What `-ibp` in a name of the table means; nothing when no network has it."""
    n = next((r["start"]["iterations"] for r in rows if r.get("start")), None)
    if n is None:
        return []
    return [(f"\n`{sr_start.TAG}`: the network adds its correction to iterative back-projection of the input ({n} "
            f"iteration{'' if n == 1 else 's'}, chosen on validation), the others to bicubic interpolation.")]  # fmt: skip


def _leaderboard_row(i, d, r, cfg, hp, nov=None) -> dict:
    return {
        "rank": i,
        "name": d.name,
        "roles": r["roles"],
        "group": r["group"],
        "params": cfg["params"],
        "hyperparameters": hp,
        "val_mean": jsonsafe.tidy(r["val_mean"]),
        **({"val_adjusted": jsonsafe.tidy(r["val_adjusted"])} if "val_adjusted" in r else {}),
        "val_std": jsonsafe.tidy(r["val_std"]),
        "val_noise": jsonsafe.tidy(r.get("val_noise", r["val_std"])),
        "noise_source": r.get("noise_source", "runs"),
        "epochs": r["epochs"],
        "trained_to_full_budget": max(r["epochs"], (r.get("final_train") or {}).get("epochs", 0))
        >= hp["epochs"],
        **({"final_train": r["final_train"]} if r.get("final_train") else {}),
        "origin": cfg.get("origin"),
        **start_row(cfg),
        "flops": cfg.get("flops"),
        "vram_mb": None if cfg.get("vram_mb") is None else round(cfg["vram_mb"], 3),
        "n_runs": r["n_seeds"],
        "n_splits": r.get("n_splits", 1),
        "test_std": jsonsafe.tidy(r.get("test_std", 0.0)),
        "test": {k: jsonsafe.tidy(x) for k, x in r["test"].items()},
        "runs": {k: [jsonsafe.tidy(x) for x in v] for k, v in (r.get("runs") or {}).items()},
        "failed_runs": r.get("failed_runs") or [],
        **({"novelty": nov} if nov is not None else {}),
    }


def _write_package(out, i, r, plugin, data, seed, epochs_recipe, nov=None, v=None) -> dict:
    """One Top-K package (`top<i>_<family>/`); returns its leaderboard row."""
    cfg = r["cfg"]
    d = out / f"top{i}_{sr_start.name(cfg)}"
    (d / "tests").mkdir(parents=True)
    model_note = _write_model_files(d, i, cfg, plugin, data)
    arch = {k: v for k, v in cfg.items() if k != "params"}
    hp = hyperparameters(r, epochs_recipe)
    config = _config_of(r, arch, hp, plugin, data, seed, epochs_recipe)
    (d / "config.yaml").write_text(jsonsafe.dumps(config, indent=2), encoding="utf-8")
    (d / "train.py").write_text(plugin.train_template, encoding="utf-8")
    (d / "predict.py").write_text(
        PREDICT_DIFFUSION_PY if cfg.get("diffusion") else plugin.predict_template or PREDICT_PY,
        encoding="utf-8",
    )
    (d / "tests" / "test_model.py").write_text(plugin.test_template, encoding="utf-8")
    (d / "tests" / "conftest.py").write_text(TESTS_CONFTEST, encoding="utf-8")
    (d / "report.md").write_text(
        _report_of(i, r, cfg, arch, hp, data, model_note, nov, v), encoding="utf-8"
    )
    manifest.seal(d)  # train.py / model.py / ... are verified against this before they run
    return _leaderboard_row(i, d, r, cfg, hp, nov)


def export(out_dir, plugin, data, prof, chosen, reference, seed, epochs_recipe=RECIPE_EPOCHS, extras=None,
           test_optimistic=False, novelty=None):  # fmt: skip
    """Write the packages and the leaderboard (see `staged`)."""
    with staged(out_dir) as tmp:
        return _export(tmp, plugin, data, prof, chosen, reference, seed, epochs_recipe,
                       extras, test_optimistic, novelty)  # fmt: skip


def _export(out, plugin, data, prof, chosen, reference, seed, epochs_recipe, extras,
            test_optimistic, novelty=None):  # fmt: skip
    from . import core, search

    task = data["task"]
    fair = plugin.reference_for(chosen[0]["cfg"], reference)  # e.g. PCA with the same code size
    ran_on = search.splits_of(chosen[0])
    same = reference_on(fair, ran_on)
    v = verdict(chosen[0], same, len(data["yva"]), task, data["primary"], len(data["yte"]),
                test_optimistic=test_optimistic, seed_counts=[r["n_seeds"] for r in chosen],
                leaky_split=bool(data.get("leaky_split")),
                y_val=data["y_raw"].get("va"), y_test=data["y_raw"].get("te"))  # fmt: skip
    if fair is not reference:
        v["reference_matched_to"] = [r["name"] for r in fair]
    if same is not fair:
        v["reference_splits"] = sorted(set(ran_on or []))

    (out / "profile.json").write_text(jsonsafe.dumps(prof, indent=2), encoding="utf-8")
    (out / "reference").mkdir()
    (out / "reference" / "results.json").write_text(
        jsonsafe.dumps([_numbers(x) for x in reference], indent=2), encoding="utf-8"
    )
    first = {x["name"]: x["splits"][0] if x.get("splits") else x for x in reference}
    kept = {f"{i}.{sp}": st for i, x in enumerate(first.values())
            for sp, st in (x.get("samples") or {}).items()}  # fmt: skip
    if any(kept.values()):  # `dlnet benchmark` pairs your network with them
        core.save_samples(out / REFERENCE_SAMPLES, kept)

    rows = [
        _write_package(
            out, i, r, plugin, data, seed, epochs_recipe, novelty[i - 1] if novelty else None,
            v if i == 1 else None,
        ) | versus
        for i, (r, versus) in enumerate(zip(chosen, _paired_rows(chosen), strict=True), 1)
    ]  # fmt: skip
    view.write(out, data, chosen, rows)
    ref_rows = [
        {
            "name": x["name"],
            "val": jsonsafe.tidy(x["va"]["score"]),
            "test": {k: jsonsafe.tidy(a) for k, a in x["te"].items()},
            **_per_split(x),
        }
        for x in reference
    ]
    (out / "leaderboard.json").write_text(
        jsonsafe.dumps(
            {
                "task": task,
                "metric": data["primary"],
                "verdict": v,
                "top_k": rows,
                "reference": ref_rows,
                **(extras or {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md = _leaderboard_md(task, data, rows, ref_rows, v, extras)
    (out / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return v


def _numbers(x: dict) -> dict:
    """A reference without its per-sample record."""
    out = {k: v for k, v in x.items() if k != "samples"}
    if out.get("splits"):
        out["splits"] = [_numbers(s) for s in out["splits"]]
    return out


def _per_split(x: dict) -> dict:
    """The scores of a reference on every split, the split of the packages first (what `dlnet
    benchmark` compares with: it trains on that one split)."""
    if not x.get("splits"):
        return {}
    return {
        "n_splits": x["n_splits"],
        "splits": [
            {"val": jsonsafe.tidy(s["va"]["score"]), "test": jsonsafe.tidy(s["te"]["score"])}
            for s in x["splits"]
        ],
    }


def _splits_md(rows, ref_rows, v) -> list:
    """The sentences about models and references that were not scored on the same splits."""
    out = []
    if any(
        r.get("val_adjusted", r["val_mean"]) != r["val_mean"] for r in rows
    ):  # else: another finalist
        adj = "; ".join(
            f"top{r['rank']} {r.get('val_adjusted', r['val_mean'])} (ran on split(s) "
            f"{', '.join(str(s + 1) for s in sorted(set(r['runs']['split'])))})"
            for r in rows
        )
        out.append(
            "\nThe models did not all run on the same splits (the budget ended), and one split can be "
            "easier than another: the order and the groups use the validation score each model would "
            f"have over all splits (least squares, model + split): {adj}."
        )
    if v.get("reference_splits"):
        n = max(r["n_splits"] for r in ref_rows)
        out.append(
            f"\nThe verdict compares on the same splits: top1 ran on split "
            f"{', '.join(str(s + 1) for s in v['reference_splits'])} of {n}, so the references are taken "
            f"there ({v['best_reference']}: val {v['best_reference_val']}), not from the mean in the table below."
        )
    return out


def _worse(v: dict) -> bool:
    """Is top1 below the best reference beyond the noise, on a split that can say so?"""
    return not v["few_units"] and v["val_margin"] < -v["val_noise"]


def _metric_md(primary: str) -> list[str]:
    """What the primary metric measures, in plain words."""
    judged = plain_words.metric(primary)
    sign = (
        ", stored with a minus sign so that higher is better: -2 is an error of 2"
        if judged.error
        else ""
    )
    return [f"`{primary}`: {judged.name}{sign}.\n"]


def _leaderboard_md(task, data, rows, ref_rows, v, extras) -> list:
    md = [f"# Leaderboard ({task}, primary metric = {data['primary']}, higher is better)\n"]
    md += _metric_md(data["primary"])
    time_col = (data.get("preprocess") or {}).get("time_column")
    if data.get("data_path"):
        extra = f" (time-ordered split on `{time_col}`)" if time_col else ""
        md.append(f"data for train.py: `{data['data_path']}`{extra}\n")
    warns = (extras or {}).get("warnings") or []
    if warns:
        md.append("**Warnings**\n")
        md += [f"- {w}" for w in warns]
        md.append("")
    if data.get("protocol"):  # what a paper has to state: split, degradation, noise
        md += ["**Data protocol**\n", *[f"- {line}" for line in data["protocol"]], ""]
    md.append(
        "| rank | model | roles | group | epochs | runs | params | MFLOPs | MB | lr | wd | batch | val (mean+/-noise) | test |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ts, h = _short(r["test"], task), r["hyperparameters"]
        md.append(
            f"| {r['rank']} | {r['name']} | {', '.join(r['roles'])} | {r['group']} | {r['epochs']} | "
            f"{r['n_runs']} | {r['params']:,} | "
            f"{'-' if r['flops'] is None else format(r['flops'] / 1e6, '.1f')} | "
            f"{'-' if r['vram_mb'] is None else format(r['vram_mb'], '.0f')} | {h['lr']:.2g} | {h['weight_decay']:.2g} | {h['batch_size']} | "
            f"{r['val_mean']} +/- {r['val_noise']} | {ts} (+/- {r['test_std']}) |"
        )
    md += start_md(rows)
    ns = max(r["n_splits"] for r in rows)
    md.append(
        f"\nEach number is a mean over `runs` (seeds); +/- is the larger of the std over those runs "
        f"and the sampling error of the validation set (the only noise estimate when runs = 1). It is the "
        f"error of one score; whether two models differ is decided on the samples they share (`group`, "
        f"the verdict). "
        f"Models are ranked within the same `epochs` (more epochs first). "
        f"Finalists were ranked on {ns} split(s)"
        + (", so the std includes split-to-split noise." if ns > 1 else ".")
    )
    short = [r for r in rows if not r.get("trained_to_full_budget", True)]
    if short:
        md.append("\nNot trained to full budget: " + "; ".join(
            f"top{r['rank']} {full_budget_note(r['epochs'], r['hyperparameters']['epochs'], r.get('final_train', {}).get('epochs'))}"
            for r in short) + ". The scores above come from that short run; re-train with "
            "`train.py` for the full recipe.")  # fmt: skip
    if v["unequal_seeds"]:
        md.append(f"\nThe Top-K models have different numbers of runs: {v['seed_counts']} "
                  "(a run that failed is not counted; see `failed_runs` in leaderboard.json).")  # fmt: skip
    md += _splits_md(rows, ref_rows, v)
    n_ref = max((r.get("n_splits", 1) for r in ref_rows), default=1)
    md.append(
        "\n## Reference baselines ("
        + (f"mean over {n_ref} splits" if n_ref > 1 else "same split")
        + ")\n"
    )
    md.append("| model | val | test |\n|---|---|---|")
    for r in ref_rows:
        ts = _short(r["test"], task)
        md.append(f"| {r['name']} | {r['val']} | {ts} |")
    md += data.get("split_md") or []
    md.append("\n## Verdict\n")
    close = (f"How close it was: best reference {v['best_reference']}, val margin {v['val_margin']} vs "
             f"noise {v['val_noise']}; test margin {v['test_margin']} vs noise {v['test_noise']}.")  # fmt: skip
    below = (f" top1 is below the reference by more than the noise estimate (val {v['top1_val']} vs "
             f"{v['best_reference_val']}).") if _worse(v) else ""  # fmt: skip
    if v["test_optimistic"]:
        md.append(
            "**Inconclusive: the test numbers are optimistic.** The extra splits of this data type "
            "re-split all rows, so some test rows were used to select the architecture and epochs; "
            "no win over the reference is declared from them. Run with --cv-splits 1 for an honest test. "
            + close
            + below
        )
    elif v["leaky_split"]:
        md.append(
            "**Not reliable: leaky split.** Validation and test samples overlap the patches of "
            "training samples, so every score is optimistic and no win over the reference is "
            "declared. Re-run with `--split disjoint`. " + close + below
        )
    elif v["single_seed"]:
        md.append(
            f"**Indicative, single seed.** top1 has one run, so its +/- is only the sampling error "
            f"of the validation set and the seed-to-seed spread is unknown (it can be several times "
            f"larger). Val margin {v['val_margin']} vs noise {v['val_noise']}; test margin "
            f"{v['test_margin']} vs noise {v['test_noise']}: "
            + (
                "the margins exceed the noise (a possible win over "
                if v["indicative_win"]
                else "the margins do not exceed the noise (no win over "
            )
            + f"{v['best_reference']}). No win is declared; a larger `--budget` lets the best models run on 3 seeds, which decides it."
            + below
        )
    elif v["few_units"]:
        units = min(p["units"] for p in [v["paired"]["val"], *v["paired"]["test"]])
        md.append(
            f"**No win declared: too few independent samples.** The smallest part of the split has {units} "
            f"independent units ({v['paired']['val']['unit']}); below {paired.MIN_UNITS} the interval of a "
            "difference is not reliable. Give more validation and test data, more splits (--cv-splits) or "
            "smaller spatial blocks. " + close
        )
    elif v["beats_reference"]:
        md.append(
            f"top1 beats the best reference ({v['best_reference']}): val margin {v['val_margin']} "
            f"(> noise {v['val_noise']}) and test margin {v['test_margin']} (> noise {v['test_noise']})."
        )
    elif _worse(v):  # worse beyond the noise: say so, not just "no win"
        md.append(
            f"**top1 is worse than the best reference ({v['best_reference']}), not just "
            f"inconclusive.** Val {v['top1_val']} vs {v['best_reference_val']} (margin "
            f"{v['val_margin']}, beyond the noise {v['val_noise']}); test margin "
            f"{v['test_margin']} vs noise {v['test_noise']}. Use the reference baseline; this "
            "search did not find a deep model that matches it (a larger `--budget` may)."
        )
    else:
        md.append(
            f"**No significant win over the best reference ({v['best_reference']}).** "
            f"Val margin {v['val_margin']} vs noise {v['val_noise']}; test margin {v['test_margin']} "
            f"vs noise {v['test_noise']}. "
            "Consider the reference baseline first; the deep-learning candidates below are still valid to try."
        )
    md += _paired_md(v)
    md += _chance_md(v, data, rows[0]["test"]["score"])
    if not rows[0].get("trained_to_full_budget", True):
        md.append(f"\ntop1 was {full_budget_note(rows[0]['epochs'], rows[0]['hyperparameters']['epochs'], rows[0].get('final_train', {}).get('epochs'))}; "
                  "this verdict compares the short-run scores.")  # fmt: skip
    md += _final_md(task, rows)
    md += _extras_md(extras)
    return md


def chance_score(data, labels: str = "yva") -> tuple[str, float] | None:
    """(name, score) of a classifier that ignores the input, in the primary metric of the run:
    the majority-class share of the validation labels (`labels="yte"`: of the test labels) for
    accuracy, 1 / classes for balanced accuracy. None for other metrics and for multi-output
    labels."""
    import numpy as np

    primary = data.get("primary")
    if primary not in ("accuracy", "balanced_accuracy"):
        return None
    y = np.asarray(data.get(labels))
    if y.ndim != 1 or y.size == 0:
        return None
    counts = np.unique(y, return_counts=True)[1]
    if primary == "accuracy":
        return "majority-class", float(max(counts)) / y.size
    return "chance", 1.0 / len(counts)


def _chance_md(v, data, top1_test: float) -> list:
    """Flag a top1 whose validation score is not above what ignoring the input gives (UX-002). When
    its test score is above that, the network did learn and the validation part is what is weak: a
    few blocks of an image, with other classes than the test blocks (BUG-052)."""
    base, test = chance_score(data), chance_score(data, "yte")
    if base is None or v["top1_val"] > base[1] + v["val_noise"]:
        return []
    on_val = (
        f"its val {v['top1_val']} is at or within the noise ({v['val_noise']}) of the {base[0]} "
        f"score {jsonsafe.tidy(base[1])}"
    )
    if test and top1_test > test[1] + v["test_noise"]:
        text = (
            f"**The validation part says little about top1:** {on_val}, but its test score "
            f"{top1_test} is above the {test[0]} score {jsonsafe.tidy(test[1])} of the test part. The "
            "network learned; the ranking, which uses validation only, is weak evidence here. "
            "Repeat with another --seed (another validation part) or rank on more splits "
            "(--cv-splits)."
        )
    else:
        text = (
            f"**top1 is not better than always predicting the same answer:** {on_val}. Treat the "
            "exported packages as untrained."
        )
    return ["\n" + text]


def _final_md(task, rows) -> list:
    """The optional retrain of the Top-K (`design --final-share`): informational numbers only."""
    fin = [r for r in rows if r.get("final_train")]
    if not fin:
        return []
    md = ["\n## Final training (retrained, informational)\n",
          ("The Top-K were retrained after the search with the full recipe for as many epochs as the "
          "reserved budget share allowed. The ranking, the groups and the verdict above come from "
          "the search; nothing was picked with these numbers, and the test column was read once.\n"),
          "| rank | model | epochs | val | test |", "|---|---|---|---|---|"]  # fmt: skip
    for r in fin:
        f = r["final_train"]
        md.append(
            f"| {r['rank']} | {r['name']} | {f['epochs']} | {f['val']} | {_short(f['test'], task)} |"
        )
    return md


def _diffusion_md(dc: dict) -> list:
    """The head-to-head of the best diffusion model and the best non-diffusion model of the run."""
    md = ["\n## Diffusion against the best non-diffusion model\n"]
    if dc["status"] != "compared":
        return md + [f"Not compared: {dc['reason']}.\n"]
    d, b = dc["diffusion"], dc["baseline"]
    md.append(
        f"Both trained for {dc['epochs']} epochs on the same split, {dc['runs']} runs each (run i = seed i); "
        f"the diffusion model is scored on DDIM samples of {dc['steps']} steps (sampling is the cost: "
        f"{dc['steps']} forward passes per tile), never on the one-step noise loss. Test split:\n"
    )
    md.append("| model | params | PSNR dB | SAM deg | SSIM | ERGAS |\n|---|---|---|---|---|---|")
    for name, m in (("diffusion " + d["family"], d), ("baseline " + b["family"], b)):
        t = m["test"]
        cells = [
            f"{t[k]['mean']:.3f} +/- {t[k]['std']:.3f}" for k in ("psnr", "sam", "ssim", "ergas")
        ]
        md.append(f"| {name} | {m['params']:,} | " + " | ".join(cells) + " |")
    md.append(
        f"\nPSNR difference (diffusion - baseline): validation {dc['psnr_val_diff']:+.3f} dB (noise "
        f"{dc['noise_val']:.3f}), test {dc['psnr_test_diff']:+.3f} dB (noise {dc['noise_test']:.3f}); SAM "
        f"difference {dc['sam_test_diff']:+.3f} deg (lower is better). Verdict: **{dc['verdict']}**. "
        "The noise is the larger of the seed spread and the half of the paired interval that points to 0 "
        "(both models on the same tiles); a difference inside it is not a result either way.\n"
    )
    for part, res in (dc.get("paired") or {}).items():
        if res:
            md.append(f"- {part}, diffusion minus baseline: {paired.words(res, 3)}")
    return md


def _extras_md(extras) -> list:
    """The optional leaderboard sections: objective, zero-cost proxies, budget."""
    md: list = []
    ob = (extras or {}).get("objective")
    if ob:
        md.append(f"\n## Objective: {ob['objective']}\n")
        if ob["objective"] != "accuracy":
            md.append(
                "Top-K is ordered by this objective, not by validation alone (see doc/user-guide.md).\n"
            )
        md.append("Pareto front of (validation, parameters) among the ranked finalists:\n")
        md.append("| family | val | params | FLOPs |\n|---|---|---|---|")
        for r in ob["pareto_front"]:
            fl = "-" if r["flops"] is None else f"{r['flops']:,}"
            md.append(f"| {r['family']} | {r['val_mean']} | {r['params']:,} | {fl} |")
    dc = (extras or {}).get("diffusion")
    if dc:
        md += _diffusion_md(dc)
    zc = (extras or {}).get("zero_cost_proxies")
    if zc:
        md.append("\n## Zero-cost proxies (information only, nothing was pruned)\n")
        md.append(f"Spearman rank correlation with the {zc['target']}:\n")
        md.append("| proxy | Spearman | candidates |\n|---|---|---|")
        md += [f"| {k} | {v['spearman']} | {v['n']} |" for k, v in zc["proxies"].items()]
        md.append(
            f"\nClearly better than the parameter count: {zc['better_than_param_count'] or 'none'}."
        )
    bu = (extras or {}).get("budget")
    if bu:
        unit = "seconds" if bu["mode"] == "time" else "training epochs"
        md.append(f"\n## Budget: {bu['budget']} ({unit})\n")
        md.append(f"Wall clock {bu['wall_seconds']} s, {bu['epochs_trained']} epochs trained, "
                  f"overrun {bu['overrun_pct']}%.\n")  # fmt: skip
        thr = bu.get("threads")
        if thr:
            md.append(f"Threads: {thr} (torch, BLAS, OpenMP); results depend on it, "
                      f"add `--threads {thr}` to repeat this run.\n")  # fmt: skip
        md.append("| stage | seconds | epochs |\n|---|---|---|")
        md += [f"| {d['stage']} | {d['seconds']} | {d['epochs']:.0f} |" for d in bu["stages"]]
    return md
