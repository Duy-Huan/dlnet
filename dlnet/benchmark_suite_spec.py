"""The suite file of `dlnet benchmark suite`: what it may say, and what is wrong with it.

A suite is a small YAML or JSON file: scenes x conditions = cells, your networks, the baselines and one
training budget for all of them (`template` prints a commented one). `load` reads and checks it without
looking at the data. The options of a condition are the options of the plugin in `dlnet design`, checked
by the plugin's own argparse parser, so a new option of a plugin is a new option of a suite."""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

from . import sr_start
from .service import NAME, ServiceError, Workspace

PLUGINS = {"hsi-sr": "hsi_sr", "hsi": "hsi"}  # name of the template -> plugin
MIN_SEEDS = 2  # two give a spread; the verdict of a cell needs three (`exp.verdict.MIN_SEEDS`)
TOP = ("name", "plugin", "scenes", "conditions", "models", "baselines", "epochs", "seeds", "lr", "wd",
       "batch", "device", "amp", "split_seed")  # fmt: skip
SCENE = ("name", "file", "cube_key", "gt", "gt_key", "dtype", "against", "options")
KEYS = ("cube_key", "gt", "gt_key")  # where the arrays are: of a scene, never of a condition
# options of `dlnet design` that say nothing about a cell: one writes a file, one adds candidates
NOT_HERE = (*KEYS, "save_split", "diffusion_steps")
FILES = (
    "split_file",
    "wavelengths",
    "msi_response",
)  # options that may name files of the workspace

TEMPLATES = {
    "hsi-sr": """\
# A benchmark suite: every network on every scene under every condition, with seeds and statistics.
#   dlnet benchmark suite check sr-suite.yaml    reads all, trains nothing, says how long it will take
#   dlnet benchmark suite run sr-suite.yaml      trains; the same command goes on where it stopped
name: sr-suite
plugin: hsi_sr
scenes:                         # one network is trained per scene and condition
  - {name: PaviaU, file: data/PaviaU.mat, cube_key: paviaU}
  - {name: Salinas, file: data/Salinas_corrected.mat, cube_key: salinas_corrected}
  # the file of KSC stores small negative reflectances as unsigned numbers near 65535: read them as signed
  - {name: KSC, file: data/KSC.mat, cube_key: KSC, dtype: int16}
conditions:                     # options of `dlnet design --plugin hsi_sr`, without the dashes
  x4-bicubic: {scale: 4, degrade: bicubic}
  x4-gauss-30dB: {scale: 4, degrade: gauss, blur_sigma: 2, noise_snr: 30}
models:                         # yours; the first one is compared with every other method
  - models/mymodel.py:Net       # a working file: dlnet benchmark --template hsi-sr > models/mymodel.py
baselines: [edsr, rcan, sspsr, mst]   # fixed settings after the papers; the report lists them
epochs: 100                     # the same for every network
seeds: 5                        # 3 or more, or nothing can be called better
lr: [0.0003, 0.001, 0.003]      # every network is tried at each rate (validation only); `recipe` = no search
device: auto
""",
    "hsi": """\
# A benchmark suite: every network on every scene under every condition, with seeds and statistics.
#   dlnet benchmark suite check hsi-suite.yaml   reads all, trains nothing, says how long it will take
#   dlnet benchmark suite run hsi-suite.yaml     trains; the same command goes on where it stopped
name: hsi-suite
plugin: hsi
scenes:                         # one network is trained per scene and condition
  - {name: PaviaU, file: data/PaviaU.mat, cube_key: paviaU, gt: data/PaviaU_gt.mat}
  - {name: Salinas, file: data/Salinas_corrected.mat, cube_key: salinas_corrected, gt: data/Salinas_gt.mat}
  # the file of KSC stores small negative reflectances as unsigned numbers near 65535: read them as signed
  - {name: KSC, file: data/KSC.mat, cube_key: KSC, gt: data/KSC_gt.mat, dtype: int16}
conditions:                     # options of `dlnet design --plugin hsi`, without the dashes
  disjoint-p9: {split: disjoint, patch: 9}
  disjoint-p9-30: {split: disjoint, patch: 9, train_per_class: 30}
models:                         # yours; the first one is compared with every other method
  - models/mymodel.py:Net       # a working file: dlnet benchmark --template hsi > models/mymodel.py
baselines: [ssrn, hybridsn, ssftt]    # fixed settings after the papers; the report lists them
epochs: 100                     # the same for every network
seeds: 5                        # 3 or more, or nothing can be called better
lr: [0.0003, 0.001, 0.003]      # every network is tried at each rate (validation only); `recipe` = no search
device: auto
""",
}


def bad(text: str, error_id: str = "E-ARGS-INVALID") -> ServiceError:
    return ServiceError(text, error_id=error_id)


def template(kind: str) -> str:
    """A commented suite file (printed by `dlnet benchmark suite --template KIND`)."""
    if kind not in TEMPLATES:
        raise bad(f"no suite template for {kind!r}: one of {', '.join(TEMPLATES)}")
    return TEMPLATES[kind]


# ------------------------------------------------------------------ the options of a condition


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise bad(message)


def option_parser(plugin: str) -> argparse.ArgumentParser:
    """The options of the plugin, as `dlnet design` has them."""
    from . import plugins

    p = _Parser(prog="suite", add_help=False, allow_abbrev=False)
    if plugin == "hsi_sr":
        p.add_argument("--task", default="auto", choices=("auto", "super_resolution", "fusion"))
        p.add_argument("--cube-key")
    plugins.get_plugin(plugin).add_arguments(p)
    return p


def option_names(plugin: str) -> list[str]:
    return sorted(a.dest for a in option_parser(plugin)._actions if a.dest not in NOT_HERE)


def _unknown(names, known, what: str) -> None:
    for n in names:
        if n not in known:
            near = difflib.get_close_matches(str(n), known, 1)
            hint = f" (did you mean {near[0]!r}?)" if near else ""
            raise bad(f"{what} has no option {n!r}{hint}. It takes: {', '.join(known)}")


def options(plugin: str, given: dict, what: str) -> dict:
    """`{option: value as text}` of a condition, checked by the parser of the plugin."""
    if not isinstance(given, dict):
        raise bad(f"{what}: write options as `name: value`, for example {{scale: 4}}")
    given = {str(k).replace("-", "_"): v for k, v in given.items() if v is not None}
    _unknown(given, option_names(plugin), what)
    text = {k: ",".join(map(str, v)) if isinstance(v, list) else v for k, v in given.items()}
    try:
        option_parser(plugin).parse_args(argv(text))
    except ServiceError as e:
        raise bad(f"{what}: {e}") from None
    if text.get("sr_base") == sr_start.BOTH:
        raise bad(f"{what}: {sr_start.NO_SEARCH}")
    return text


def argv(opts: dict) -> list[str]:
    """The options as a command line: `true` is a switch, `false` leaves it out."""
    flags = [(f"--{k.replace('_', '-')}", v) for k, v in opts.items() if v is not False]
    return [f if v is True else f"{f}={v}" for f, v in flags]


def arguments(spec: dict, scene: dict, condition: str, data: Path, ws: Workspace) -> argparse.Namespace:  # fmt: skip
    """What `plugin.prepare` takes for one cell. Options of the scene go before those of the condition."""
    opts = {**spec["conditions"][condition], **scene["options"]}
    for k in FILES:
        if isinstance(opts.get(k), str):
            opts[k] = ",".join(_file(part, ws) for part in opts[k].split(","))
    args = option_parser(spec["plugin"]).parse_args(argv(opts))
    for k in KEYS:
        setattr(args, k, scene.get(k))
    if scene.get("gt"):
        args.gt = str(ws.path(scene["gt"], must_exist=True))
    args.data, args.seed = str(data), spec["split_seed"]
    return args


def _file(text: str, ws: Workspace) -> str:
    """A file of the workspace as a full path; a name that is no file (`ikonos4`) stays as it is."""
    from .hsi_sr_data import SENSORS

    return text if text in SENSORS else str(ws.path(text, must_exist=True))


# ------------------------------------------------------------------ the parts of the file


def _named(rows: list[str], what: str) -> None:
    for n in rows:
        if not NAME.match(n):
            raise bad(f"{what} {n!r}: a name is letters, digits, '.', '_' and '-' (it names a folder)")  # fmt: skip
        if rows.count(n) > 1:
            raise bad(f"two {what}s are called {n!r}: give each its own name")


def _scene(raw, plugin: str) -> dict:
    if not isinstance(raw, dict) or not raw.get("file"):
        raise bad(f"a scene is {{name: ..., file: ..., cube_key: ...}}, got {raw!r}")
    s = {k: v for k, v in raw.items() if v is not None}
    s["name"] = str(s.get("name") or Path(str(s["file"])).stem)
    what = f"scene {s['name']!r}"
    _unknown(s, SCENE, what)
    if plugin != "hsi" and (s.get("gt") or s.get("gt_key")):
        raise bad(f"{what}: gt and gt_key are for classification (plugin hsi)")
    if s.get("dtype") not in (None, "int16"):
        raise bad(f"{what}: dtype {s['dtype']!r}: only int16 (read unsigned 16-bit numbers as signed)")  # fmt: skip
    against = s.get("against") or []
    s["against"] = [str(a) for a in (against if isinstance(against, list) else [against])]
    s["options"] = options(plugin, s.get("options") or {}, what)
    return s


def _model(raw) -> dict:
    """`FILE.py:Name`, or `{file: FILE.py:Name, args: {width: 64}}`."""
    if isinstance(raw, str):
        raw = {"file": raw}
    if not isinstance(raw, dict) or not raw.get("file"):
        raise bad(f"a model is FILE.py:Name or {{file: FILE.py:Name, args: {{width: 64}}}}, got {raw!r}")  # fmt: skip
    _unknown(raw, ("file", "args"), "a model")
    args = raw.get("args") or {}
    if not isinstance(args, dict):
        raise bad(f"model {raw['file']}: args are `name: value`, for example {{width: 64}}")
    return {"file": str(raw["file"]), "args": args}


def _number(doc: dict, key: str, kind, low, default):
    value = default if doc.get(key) is None else doc[key]
    try:
        n = kind(value)
        ok = not isinstance(value, bool) and n >= low and n == float(value)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise bad(f"{key}: {value!r} is not a {'whole ' if kind is int else ''}number of {low} or more")  # fmt: skip
    return n


def _rates(value) -> list[float] | str:
    """The learning rates every network is tried at, or `recipe` (no search)."""
    from .benchmark import LR_GRID

    if value == "recipe":
        return "recipe"
    rows = list(LR_GRID) if value is None else value if isinstance(value, list) else [value]
    try:
        rates = [float(x) for x in rows]  # YAML reads 1e-3 as text
    except (TypeError, ValueError):
        rates = []
    if not rates or not all(0 < r < float("inf") for r in rates):
        raise bad(f"lr: {value!r}: a list of rates above 0, for example [0.0003, 0.001], or `recipe`")  # fmt: skip
    return rates


def _list(doc: dict, key: str, example: str) -> list:
    rows = doc.get(key)
    if not isinstance(rows, list) or not rows:
        raise bad(f"{key}: a list with at least one entry is needed, for example {example}")
    return rows


def check(doc, where: str = "the suite") -> dict:
    """The suite with every default filled in; raises with what to change."""
    from . import benchmark_suite_baselines as baselines

    if not isinstance(doc, dict):
        raise bad(f"{where} is not a suite (`name: value` lines): print one with `dlnet benchmark suite --template hsi-sr`")  # fmt: skip
    _unknown(doc, TOP, "a suite")
    plugin = str(doc.get("plugin") or "").replace("-", "_")
    if plugin not in PLUGINS.values():
        raise bad(f"plugin: {doc.get('plugin')!r}: one of {', '.join(PLUGINS.values())}")
    scenes = [_scene(s, plugin) for s in _list(doc, "scenes", "- {name: PaviaU, file: data/PaviaU.mat}")]  # fmt: skip
    _named([s["name"] for s in scenes], "scene")
    raw = doc.get("conditions")
    if not isinstance(raw, dict) or not raw:
        raise bad("conditions: at least one is needed, for example `x4: {scale: 4}`")
    conditions = {str(k): options(plugin, v or {}, f"condition {str(k)!r}") for k, v in raw.items()}
    _named(list(conditions), "condition")
    fusion = {o.get("task") == "fusion" for o in conditions.values()}
    if len(fusion) > 1:
        raise bad("some conditions are `task: fusion` and some are not: they need other networks, so give fusion its own suite")  # fmt: skip
    models = [_model(m) for m in _list(doc, "models", "- models/mymodel.py:Net")]
    calls = [m["file"].rpartition(":")[2] for m in models]
    if len(set(calls)) < len(calls):
        raise bad(f"models: two networks are called {next(c for c in calls if calls.count(c) > 1)!r}: the table needs a name for each, rename a class")  # fmt: skip
    amp = doc.get("amp")
    spec = {
        "name": str(doc.get("name") or ""), "plugin": plugin, "scenes": scenes, "conditions": conditions,
        "models": models,
        "baselines": baselines.settings(plugin, True in fusion, _list(doc, "baselines", "[edsr, rcan]")),
        "epochs": _number(doc, "epochs", int, 1, 100), "seeds": _number(doc, "seeds", int, MIN_SEEDS, 5),
        "lr": _rates(doc.get("lr")), "device": str(doc.get("device") or "auto"),
        "amp": "off" if amp is False else amp,  # YAML reads `off` as false
        "wd": None if doc.get("wd") is None else _number(doc, "wd", float, 0, 0),
        "batch": None if doc.get("batch") is None else _number(doc, "batch", int, 1, 1),
        "split_seed": _number(doc, "split_seed", int, 0, 0),
    }  # fmt: skip
    _named([spec["name"]], "suite")
    for s in scenes:
        for c in conditions:
            _named([f"{spec['name']}.{s['name']}.{c}"], "cell")
    return spec


def load(path: Path) -> dict:
    """The checked suite of a .yaml, .yml or .json file. A suite without a name is called like its file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise bad(f"{path.name} cannot be read: {e}") from None
    try:
        if path.suffix.lower() == ".json":
            doc = json.loads(text)
        else:
            import yaml

            doc = yaml.safe_load(text)
    except Exception as e:  # noqa: BLE001 - yaml.YAMLError and ValueError: both say where
        raise bad(f"{path.name} is not valid {'JSON' if path.suffix.lower() == '.json' else 'YAML'}: {e}") from None  # fmt: skip
    if isinstance(doc, dict) and not doc.get("name"):
        doc = {**doc, "name": re.sub(r"[^A-Za-z0-9._-]+", "-", path.stem)}
    return check(doc, path.name)
