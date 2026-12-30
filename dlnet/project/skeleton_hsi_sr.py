"""File contents of a super-resolution project (`dlnet project new --template hsi-sr`).

The files are real ones, in `hsi_sr_files/`; what does not differ from the research template comes from
`skeleton`. `lib/hsi_sr_data.py` (the protocol) and `lib/hsi_sr_ref.py` (back-projection) are copies of
DLNet's own modules, `lib/sr_metrics.py` is cut out of `dlnet/core.py`: no formula is written twice.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from . import skeleton

FILES = Path(__file__).with_name("hsi_sr_files")
DLNET = Path(__file__).parent.parent
SYNTHETIC_SPLIT = {
    "kind": "hsi_sr", "seed": 0, "scale": 4, "patch": 32, "stride": None, "degradation": "bicubic",
    "blur": None, "noise_snr": None, "valid_max": None, "keep_invalid": False, "place": 0,
    "scenes": {"synthetic": {"file": None, "cube_key": None, "shape": [192, 96, 16]}},
}  # fmt: skip
METRICS_HEAD = '''"""The super-resolution metrics of DLNet, cut out of `dlnet/core.py` by `dlnet project new`; do not
edit by hand: then the numbers no longer compare with `dlnet design --plugin hsi_sr`."""

from __future__ import annotations

'''
HYPOTHESIS = "A small EDSR is better than back-projection on every scene"


def _binds(node: ast.stmt) -> list[str]:
    """The names a statement of a module defines."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [a.asname or a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else []


def extract(source: Path, names: tuple[str, ...]) -> str:
    """The source of the functions `names` with everything of the module they use, in its order."""
    text = source.read_text(encoding="utf-8")
    defined = {name: node for node in ast.parse(text).body for name in _binds(node)}
    wanted, todo = set(), list(names)
    while todo:
        name = todo.pop()
        if name in defined and name not in wanted:
            wanted.add(name)
            todo += [n.id for n in ast.walk(defined[name]) if isinstance(n, ast.Name)]
    imports, parts, last = [], [], None
    for name in sorted(wanted, key=lambda n: defined[n].lineno):
        node = defined[name]
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            alias = [a for a in node.names if (a.asname or a.name.split(".")[0]) == name]
            imports.append(ast.unparse(type(node)(**{**vars(node), "names": alias})))
        elif node is not last:
            parts.append(ast.get_source_segment(text, node) or "")
        last = node
    return METRICS_HEAD + "\n".join(imports) + "\n\n\n" + "\n\n\n".join(parts) + "\n"


def _read(rel: str) -> str:
    return (FILES / rel).read_text(encoding="utf-8")


def files(pkg: str, name: str, version: str) -> dict[str, str]:
    """Relative path -> content of every text file of a new project (no `lib/` copies of the project
    helpers, no lock, no log)."""
    src = f"src/{pkg}"
    out = skeleton.files(pkg, name, version)
    for rel in (f"{src}/models/mlp.py", "tests/test_data.py", "tests/test_models.py"):
        del out[rel]
    out["pyproject.toml"] = out["pyproject.toml"].replace('"pyyaml", ', '"pyyaml", "scipy", ')
    common, _ = out[f"{src}/cli.py"].split("\n\ndef figures_main", 1)
    out[f"{src}/cli.py"] = common.rstrip("\n") + "\n" + _read("cli_tail.py")
    for path in sorted((FILES / "src").rglob("*.py")):
        out[f"{src}/{path.relative_to(FILES / 'src').as_posix()}"] = path.read_text("utf-8")
    for path in sorted((FILES / "tests").glob("*.py")):
        out[f"tests/{path.name}"] = path.read_text("utf-8").replace("__PKG__", pkg)
    for module in ("hsi_sr_data", "hsi_sr_ref"):
        out[f"{src}/lib/{module}.py"] = (DLNET / f"{module}.py").read_text(encoding="utf-8")
    out[f"{src}/lib/sr_metrics.py"] = extract(DLNET / "core.py", ("sr_metrics",))
    script = skeleton.SCRIPT.replace("__PKG__", pkg).replace("__FUNC__", "split_main")
    out["scripts/make_split.py"] = script.replace("__DOC__", "Add a scene or change the protocol.")
    out["configs/base.yaml"] = _read("base.yaml")
    out["configs/exp/E001.yaml"] = _read("E001.yaml")
    out["splits/splits.json"] = json.dumps(SYNTHETIC_SPLIT, indent=1) + "\n"
    out["README.md"] = _read("README.md").replace("__NAME__", name)
    out["AGENTS.md"] += _read("AGENTS.md").replace("__PKG__", pkg)
    out["paper/related.md"] = _read("related.md")
    return out
