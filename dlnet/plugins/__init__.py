"""Domain plugins: everything that depends on the kind of data.

The core (search, ranking, export) only talks to this interface.
"""

from __future__ import annotations

import contextlib
import functools
import zipfile
import zlib
from pathlib import Path
from typing import ClassVar

import numpy as np

from .. import array_data, core, leakage, problem_spec
from ..cli_util import EXIT_DATA, CliError

RESTORATION_TASKS = ("denoising", "deblurring", "super_resolution")


def _described(profile):
    """`profile` of every plugin ends with the ProblemSpec fields (dlnet/problem_spec.py)."""

    @functools.wraps(profile)
    def wrapper(self, data):
        prof = profile(self, data)
        if "problem_spec" not in prof:
            prof["problem_spec"] = problem_spec.fields(self, data, prof)
            key = data.get("keys", {}).get("group_key")
            if (
                key and not self.group_key
            ):  # --group-key on a kind that is split by sample by default
                prof["problem_spec"]["independent_unit"] = f"group ({key})"
        return prof

    wrapper.described = True
    return wrapper


def _keep_rows(plugin, data: dict, splits: list) -> None:
    """`data["sample_rows"]`: which row of the file every validation and test sample is, for data that do
    not say it themselves (`split`, `groups`, `units`). Splits that share rows (`--cv-splits`) are
    then compared as what they are, one set of samples (dlnet/paired.py)."""
    if any(data.get(k) for k in ("split", "groups", "units")) or len(splits) != 1:
        return
    _, va, te = splits[0]
    if (len(va), len(te)) == (len(data["yva"]), len(data["yte"])):
        data["sample_rows"] = {
            "unit": plugin.split_unit.split(" (")[0] or "sample",
            "val": va,
            "test": te,
        }


def _checked(prepare):
    """`prepare` of every plugin reports duplicate samples that crossed the split (dlnet/leakage.py)
    and arrays that look like channels first."""

    @functools.wraps(prepare)
    def wrapper(self, args):
        if getattr(args, "group_key", None) and not self.splits_groups:
            raise CliError(
                f"--group-key {args.group_key}: the plugin {self.name} cannot split by groups "
                f"(it splits by {self.split_unit})",
                error_id="E-OPTION-VALUE",
            )
        task = getattr(args, "task", None)
        own = self.name == "image_restoration" or (self.name, task) == (
            "hsi_sr",
            "super_resolution",
        )
        if task in RESTORATION_TASKS and not own:
            raise CliError(
                f"--task {task} is for --plugin image_restoration, and this data was read as {self.name}: "
                "add --plugin image_restoration",
                error_id="E-OPTION-VALUE",
            )
        with core.recorded_splits() as splits:
            data = leakage.check(prepare(self, args))
        _keep_rows(self, data, splits)
        for note in filter(None, (array_data.layout_note(data), core.target_note(data))):
            print(f"[load] {note}")  # now: the list of warnings comes when the search is over
            data.setdefault("warnings", []).append(note)
        return data

    wrapper.leak_checked = True
    return wrapper


def pick_task(y, args, labels: bool = False):
    """(task, [warnings]): `--task`, checked against the shape of the targets, or a guess from them."""
    asked = getattr(args, "task", "auto")

    def refuse(why):
        raise CliError(why, error_id="E-OPTION-VALUE")

    if asked == "fusion":
        refuse("--task fusion is for hyperspectral cubes (--plugin hsi_sr)")
    if y.dtype.kind in "cmMV":
        refuse(f"the target holds {y.dtype} values: save class labels or real numbers")
    if y.ndim > 2:
        refuse(
            f"the target has the shape {y.shape}: masks (N, H, W) are for --plugin image_segmentation"
        )
    if asked == "auto":
        task = core.detect_task(y, labels=labels)
        note = core.task_note(y, task)
        return task, [note] if note else []
    if asked == "classification" and y.ndim == 2:
        refuse(f"--task classification needs one target column, got {y.shape}: for one-hot rows save the "
               "class numbers, y.argmax(1)")  # fmt: skip
    if asked == "multilabel" and y.ndim == 1:
        refuse("--task multilabel needs one 0/1 column per label, the target has one column")
    if asked == "multilabel" and not np.isin(y, (0, 1)).all():
        refuse("--task multilabel: the columns of the target must hold only 0 and 1")
    return asked, []


class DomainPlugin:
    name = "base"
    model_file: Path  # copied into each package as model.py
    extra_files: ClassVar[dict[str, Path]] = {}  # other standalone files copied into each package
    train_template = ""
    test_template = ""
    predict_template = ""  # predict.py of a package; empty: the common one (export.PREDICT_PY)
    metric_keys: tuple[str, ...] = ()  # metrics shown in the leaderboard
    # What `dlnet plugins` and doc/plugins.md print (generated from these, so they cannot drift):
    formats: tuple[str, ...] = ()  # file formats the plugin reads
    tasks: tuple[str, ...] = ()  # what it can be asked to learn
    group_key: str = (
        ""  # the array that names the independent unit, for plugins that read it unasked
    )
    splits_groups = False  # `--group-key` can name the unit to keep whole; refused elsewhere
    split_unit: str = ""  # the independent unit one split keeps whole (never a window or a patch)

    def add_arguments(self, parser) -> None:
        """Register plugin-specific CLI options."""

    def detect(self, path: str) -> float:
        """Confidence in [0, 1] that `path` is data for this plugin."""
        return 0.0

    def __init_subclass__(cls, **kw) -> None:
        super().__init_subclass__(**kw)
        own = cls.__dict__.get("prepare")
        if own is not None and not getattr(own, "leak_checked", False):
            cls.prepare = _checked(own)  # type: ignore[method-assign]
        prof = cls.__dict__.get("profile")
        if prof is not None and not getattr(prof, "described", False):
            cls.profile = _described(prof)  # type: ignore[method-assign]

    def prepare(self, args) -> dict:
        """Load + split + preprocess. Returns the data dict consumed by Trainer."""
        raise NotImplementedError

    def profile(self, data: dict) -> dict:
        raise NotImplementedError

    def generate(self, prof: dict, n_per_family: int, seed: int) -> list[dict]:
        raise NotImplementedError

    def build_model(self, cfg: dict, in_dim: int, out_dim: int):
        raise NotImplementedError

    def reference(self, data: dict) -> list[dict]:
        raise NotImplementedError

    def reference_for(self, cfg: dict, reference: list[dict]) -> list[dict]:
        """The references the top-1 config is judged against (default: all of them)."""
        return reference

    extra_dirs: ClassVar[dict[str, Path]] = {}  # whole packages copied into an exported baseline
    zoo_train: ClassVar[dict] = {"lr": [1e-3, 3e-3], "wd": [1e-4, 1e-2], "batch": [32, 64]}

    def zoo_input(self, data: dict):
        """(tensor kind, per-sample shape, head) the module zoo should build for, or None."""
        return

    def generate_zoo(
        self, data: dict, prof: dict, n: int, seed: int, presets=True, width=16
    ) -> list[dict]:
        """Candidates from the module zoo: presets and random grammar samples, statically checked."""
        spec = self.zoo_input(data)
        if spec is None or n <= 0:
            return []
        from ..zoo import space

        kind, dims, head = spec
        return space.population(
            kind,
            dims,
            data["out_dim"],
            n,
            seed,
            prof["max_params"],
            head,
            self.zoo_train,
            presets,
            width,
        )

    def back_projection_steps(self, data: dict) -> int:
        """Super-resolution: the number of iterations the back-projection reference chose on validation."""
        raise NotImplementedError

    def with_start(self, cands: list[dict], prof: dict, seed: int) -> list[dict]:
        """Networks that did not come from `generate` or `generate_zoo` (of the user, of the advisor), with
        what this plugin draws for each of its own (super-resolution: the image it starts from)."""
        return cands

    def default_cv_splits(self, args) -> int:
        """How many different splits rank the finalists when --cv-splits is not given."""
        return 1

    def data_config(self, data: dict) -> dict:
        """Data-side settings written to config.yaml so train.py can rebuild the same data."""
        return {}


ALIASES = {
    "image": "image_classification",
    "segmentation": "image_segmentation",
    "recommendation": "recsys",
    "autoencoder": "image_reconstruction",
    "reconstruction": "image_reconstruction",
    "super_resolution": "hsi_sr",
    "hsi_super_resolution": "hsi_sr",
    "restoration": "image_restoration",
    "denoising": "image_restoration",
    "deblurring": "image_restoration",
}


def _registry() -> dict[str, DomainPlugin]:
    from .anomaly import AnomalyPlugin
    from .arrays import (
        GraphClassificationPlugin,
        ImageClassificationPlugin,
        ImageReconstructionPlugin,
        ImageSegmentationPlugin,
        RecommendationPlugin,
        TimeSeriesPlugin,
    )
    from .audio import AudioPlugin
    from .forecasting import ForecastingPlugin
    from .hsi import HSIPlugin
    from .hsi_sr import HSISuperResolutionPlugin
    from .image_restoration import ImageRestorationPlugin
    from .pointset import PointsetPlugin
    from .tabular import TabularPlugin
    from .text import TextPlugin
    from .video import VideoPlugin
    from .volume import VolumePlugin

    plugins = (
        TabularPlugin(),
        HSIPlugin(),
        HSISuperResolutionPlugin(),
        ImageRestorationPlugin(),
        ImageClassificationPlugin(),
        ImageSegmentationPlugin(),
        ImageReconstructionPlugin(),
        TimeSeriesPlugin(),
        AudioPlugin(),
        VolumePlugin(),
        ForecastingPlugin(),
        AnomalyPlugin(),
        TextPlugin(),
        PointsetPlugin(),
        VideoPlugin(),
        GraphClassificationPlugin(),
        RecommendationPlugin(),
    )
    return {p.name: p for p in plugins}


def get_plugin(name: str) -> DomainPlugin:
    reg = _registry()
    name = ALIASES.get(name, name)
    if name not in reg:
        raise CliError(
            f"unknown plugin {name!r}; available: {sorted(reg)}", error_id="E-PLUGIN-UNKNOWN"
        )
    return reg[name]


@contextlib.contextmanager
def readable(path):
    """Around every read of a data file: a `.npz` that is no archive (a web page saved under that
    name, one array written with np.save) or that broke off gets one clear message."""
    try:
        if str(path).lower().endswith(".npz"):
            zipfile.ZipFile(path).close()
        yield
    except (zipfile.BadZipFile, zlib.error) as e:
        raise CliError(
            f"{str(path)!r} is not a complete .npz file ({e}): copy or download it again, or write it "
            "with numpy.savez",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        ) from None


def route(path: str) -> DomainPlugin:
    """Plugin router: pick the plugin with the highest detect() confidence."""
    from pathlib import Path

    if not Path(path).exists():
        raise CliError(f"--data {path!r}: file not found", error_id="E-DATA-MISSING")
    with readable(path):
        scored = sorted(((p.detect(path), p.name) for p in _registry().values()), reverse=True)
    if scored[0][0] < 0.1:
        hint = ""
        if str(path).lower().endswith(".npz"):
            shapes, objects = [], []
            with np.load(path) as z:
                for k in z.files:
                    try:
                        shapes.append(f"{k} {z[k].shape}")
                    except ValueError:  # numpy does not unpickle: that can run any code
                        objects.append(k)
            if objects:
                raise CliError(
                    f"{path!r} holds Python objects in the array(s) {', '.join(objects)}, which are not "
                    "read: save numbers or text, e.g. numpy.savez(..., y=y.astype(str))",
                    EXIT_DATA,
                    error_id="E-DATA-UNUSABLE",
                )
            flat = [s for s in shapes if s.count(",") == 1 and not s.endswith(",)")]
            what = (f" {flat[0]} is a list of rows: for signals or spectra (N, T) pass --plugin timeseries, a "
                    "table goes into a .csv with its target as a column.") if flat else ""  # fmt: skip
            hint = (f"{what} Arrays in the file: {', '.join(shapes)}. Name them "
                        "X and y (or pass --x-key/--y-key with --plugin image_classification / timeseries / "
                        "image_segmentation), and check that X and y have one row per sample.")  # fmt: skip
        from .. import importers

        msg = importers.undetected_message(path)
        raise CliError(f"{msg}{hint}", error_id="E-PLUGIN-UNDETECTED")
    return get_plugin(scored[0][1])
