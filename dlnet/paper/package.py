"""`paper build`: write a card as a standalone package."""

from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path

from .card import CardError, check, fidelity, fidelity_path, level, slug, to_arch
from .official import _Stub, _stub_module

OFFICIAL_MODEL_PY = '''"""{name}: the authors' own model class (fidelity level A: identical by construction).

Needs the authors' repository at the pinned commit:
    {repo} @ {commit}   ({entry})
Nothing is downloaded by default: set DLNET_OFFICIAL_ROOT to a checkout you made and read, or opt in
to the clone with DLNET_ALLOW_OFFICIAL_CLONE=1 (it needs an https repository and the full 40-character
commit sha; the checked-out commit is compared with it). The authors' code RUNS in your process: only
allow it for a repository you trust. That repository keeps its own licence.
"""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

from torch import nn

HERE = Path(__file__).resolve().parent
OFFICIAL = {official!r}


def _root() -> Path:
    env = os.environ.get("DLNET_OFFICIAL_ROOT")
    if env:
        return Path(env)
    root = HERE / "official_src"
    if root.exists():
        return root
    repo, commit = OFFICIAL["repo"], OFFICIAL["commit"]
    if os.environ.get("DLNET_ALLOW_OFFICIAL_CLONE") != "1":
        raise RuntimeError(
            f"this model needs the authors' code ({{repo}} @ {{commit}}): nothing is downloaded unless you allow it. "
            "Set DLNET_OFFICIAL_ROOT to a checkout you have read, or DLNET_ALLOW_OFFICIAL_CLONE=1 to clone it here"
        )
    if not repo.startswith("https://") or len(commit) != 40 or set(commit) - set("0123456789abcdef"):
        raise RuntimeError(
            f"refusing to clone {{repo}} @ {{commit}}: it needs an https:// URL and the full 40-character commit sha"
        )
    subprocess.run(["git", "clone", "-q", "--no-checkout", "--", repo, str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "-q", "--detach", commit], check=True)
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    if head.stdout.strip() != commit:
        raise RuntimeError(f"{{repo}}: checked out {{head.stdout.strip()}}, not the pinned {{commit}}")
    return root


{stubs}

class Official(nn.Module):
    """The authors' network behind DLNet's input / output conventions."""

    def __init__(self):
        super().__init__()
        file, cls = OFFICIAL["entry"].split(":")
        path = _root() / file
        for p in [path.parent, *(_root() / x for x in OFFICIAL.get("sys_path") or [])]:
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        for stub in OFFICIAL.get("stub_modules") or []:
            if stub not in sys.modules:
                sys.modules[stub] = _stub_module(stub)
        spec = importlib.util.spec_from_file_location("official_model", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        _Stub.loading = True
        try:
            spec.loader.exec_module(mod)
        finally:
            _Stub.loading = False
        self.net = getattr(mod, cls)(**(OFFICIAL.get("init_args") or {{}}))
        self.ensemble_k = 0

    def forward(self, x):
        for name, *args in OFFICIAL.get("input_ops") or []:
            x = x[args[0]] if name == "index" else getattr(x, name)(*args)
        method = OFFICIAL.get("method")
        y = getattr(self.net, method)(x) if method else self.net(x)
        for name, *args in OFFICIAL.get("output_ops") or []:
            y = y[args[0]] if name == "index" else getattr(y, name)(*args)
        return y


def build_model(*_unused) -> nn.Module:
    return Official()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
'''

LEVEL_TEXT = {
    "A": "A: the authors' own class is used (identical by construction)",
    "B": "B: verified against the authors' code (same weights give the same outputs)",
    "C": "C: written from the paper, NOT verified against the authors' code",
}


def _report(card, res, lvl) -> str:
    p = card["paper"]
    lines = [f"# {p['name']} (paper baseline)", ""]
    for k in ("title", "venue", "url", "code"):
        if p.get(k):
            lines.append(f"- {k.capitalize()}: {p[k]}")
    lines.append(f"- Fidelity level: {LEVEL_TEXT[lvl]}")
    fid = fidelity(card)
    if (card.get("official") or {}).get("skip_verify"):
        lines.append(f"- Not compared with the authors' code: {card['official']['skip_verify']}")
    if fid:
        lines.append(f"- Check against {fid['official']['repo']} @ {fid['official']['commit']}: parameters "
                     f"{fid['params_card']:,} vs {fid['params_official']:,}, max |output difference| {fid.get('max_abs_diff')}")  # fmt: skip
    if res.get("params"):
        rp = res.get("reported_params")
        lines.append(
            f"- Parameters: {res['params']:,}"
            + (f" (paper: {rp:,}, {res['params_diff']:+.1%})" if rp else "")
        )
    rep = [r for r in p.get("reported") or [] if "metric" in r]
    if rep:
        lines += ["", "Reported by the paper (not measured here):", ""]
        lines += [
            f"- {r.get('dataset', '?')}: {r['metric']} {r['value']} ({r.get('protocol', 'protocol not given')})"
            for r in rep
        ]
    if card.get("training"):
        lines += ["", f"Authors' training recipe: `{card['training']}`"]
    return "\n".join(lines) + "\n"


def _read_run(card, into, log):
    """The design run a card joins: its leaderboard, its top-1 package and that package's config;
    refuses a card whose input is not the input of the run."""
    into = Path(into)
    board = json.loads((into / "leaderboard.json").read_text(encoding="utf-8"))
    top1 = into / board["top_k"][0]["name"]
    run_cfg = json.loads((top1 / "config.yaml").read_text(encoding="utf-8"))
    out_dim = run_cfg["out_dim"]
    run_dims = list(run_cfg["arch"]["input"]["dims"])
    if (
        list(card["input"]["dims"]) != run_dims
        or card["input"]["kind"] != run_cfg["arch"]["input"]["kind"]
    ):
        raise CardError(
            f"the card's input {card['input']['kind']} {list(card['input']['dims'])} is not the input of this run "
            f"({run_cfg['arch']['input']['kind']} {run_dims}); run `dlnet design` with the paper's input size "
            "(for HSI: --patch / --pca), or write a card for this size"
        )
    if card.get("classes") and int(card["classes"]) != out_dim:
        log(
            f"[paper] the card says {card['classes']} classes, this data has {out_dim}: built for {out_dim}"
        )
    return board, top1, run_cfg


def _plain(v):
    """The arrays read from <card>.constants.npz as lists: model.py and config.yaml are text."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v.tolist() if hasattr(v, "tolist") else v


def _write_model_py(card, pkg, res, out_dim, log, task=None):
    """model.py of the package (plain PyTorch, or the level-A wrapper); returns the arch spec or None."""
    from .. import diagram, standalone

    arch = None
    if "architecture" in card:
        arch = _plain(to_arch(card, out_dim))
        if task and arch["head"] == "ensemble":  # the task of the run the card joins (BUG-242)
            arch["task"] = task
        how = standalone.write_package(
            pkg, arch, arch["out_dim"], f"{card['paper']['name']} (from the paper card)"
        )
        diagram.write(
            {**arch, "params": res["params"]}, pkg / "architecture.svg", card["paper"]["name"]
        )
        log(
            f"[paper] {pkg / 'model.py'}: plain PyTorch, {how} to the card's network; {res['params']:,} parameters"
        )
    else:
        (pkg / "model.py").write_text(
            OFFICIAL_MODEL_PY.format(
                stubs=inspect.getsource(_Stub) + "\n\n" + inspect.getsource(_stub_module),
                name=card["paper"]["name"],
                official=card["official"],
                **card["official"],
            ),
            encoding="utf-8",
        )
        log(
            f"[paper] {pkg / 'model.py'}: wrapper around the authors' class ({card['official']['entry']})"
        )
    return arch


def build(card: dict, out=None, into=None, out_dim: int | None = None, log=print) -> Path:
    """Write the package of a card: model.py (plain PyTorch, or the level-A wrapper),
    architecture.svg, card and report. `into` = a DLNet output folder: the package then gets the
    run's data pipeline (train.py, the same split) and joins its notebook."""
    lvl = level(card)
    run_cfg = None
    if into:
        into = Path(into)
        board, top1, run_cfg = _read_run(card, into, log)
        out_dim = run_cfg["out_dim"]
        out = into
    pkg = Path(out) / f"paper_{slug(card)}"
    pkg.mkdir(parents=True, exist_ok=True)
    res = check(card, out_dim)
    if not res["ok"] and res.get("params") is None:
        raise CardError("; ".join(res["issues"]))
    arch = _write_model_py(card, pkg, res, out_dim, log, (run_cfg or {}).get("task"))
    shutil.copyfile(card["_path"], pkg / ("card" + Path(card["_path"]).suffix))
    side = Path(card["_path"]).with_name(Path(card["_path"]).stem + ".constants.npz")
    if side.exists():
        shutil.copyfile(side, pkg / side.name)
    if fidelity(card):
        shutil.copyfile(fidelity_path(card), pkg / "fidelity.json")
    meta = {"paper": card["paper"], "official": card.get("official"), "training": card.get("training"),
            "fidelity_level": lvl, "fidelity": fidelity(card), "check": res}  # fmt: skip
    if run_cfg:
        tr = card.get("training") or {}
        a = arch or {"family": f"paper_{slug(card)}", "input": run_cfg["arch"]["input"], "lr": float(tr.get("lr", 1e-3)),
                     "wd": float(tr.get("weight_decay", 1e-4)), "batch": int(tr.get("batch", 64))}  # fmt: skip
        cfg = {**run_cfg, "arch": a, **meta}
        cfg.pop("search_result", None)
        cfg["hyperparameters"] = {**run_cfg.get("hyperparameters", {}), "lr": a["lr"], "weight_decay": a["wd"],
                                  "batch_size": a["batch"], "source": "paper card"}  # fmt: skip
        for f in top1.iterdir():  # the run's training / data / inference code
            if f.suffix == ".py" and f.name != "model.py":
                shutil.copyfile(f, pkg / f.name)
        if (top1 / "tests").exists():
            shutil.copytree(top1 / "tests", pkg / "tests", dirs_exist_ok=True)
        entry = {"name": pkg.name, "paper": card["paper"]["name"], "level": lvl, "params": res.get("params"),
                 "reported": card["paper"].get("reported") or []}  # fmt: skip
        board["papers"] = [p for p in board.get("papers", []) if p["name"] != pkg.name] + [entry]
        (into / "leaderboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8")
        _refresh_notebook(into, log)
    else:
        cfg = {
            "arch": arch,
            "in_dim": card["input"]["dims"][0],
            "out_dim": (arch or {}).get("out_dim"),
            **meta,
        }
    (pkg / "config.yaml").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (pkg / "report.md").write_text(_report(card, res, lvl), encoding="utf-8")
    for issue in res["issues"]:
        log(f"[paper] warning: {issue}")
    log(f"[paper] {pkg}  (fidelity level {LEVEL_TEXT[lvl]})")
    return pkg


def _refresh_notebook(out, log):
    from .. import notebook

    board = json.loads((Path(out) / "leaderboard.json").read_text(encoding="utf-8"))
    src = board.get("notebook")
    if src:
        notebook.write(
            out, src["source"], src.get("git_url", ""), src.get("git_subdir", ""), log=log
        )
    else:
        log(
            "[paper] baselines.ipynb not updated (written by an older DLNet): run `dlnet notebook <out> --data ...`"
        )
