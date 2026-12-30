"""The nn domain of the toolbox (upgrade/v2.12.0.md, scope 8, `toolbox-nn`).

Every zoo op is a toolbox entry generated from the registry; its example runs forward and backward
and prints the shape the text claims; `dlnet vendor add nn.<op>` gives plain PyTorch that runs where
`dlnet` cannot be imported and returns the same numbers as the zoo op with the same weights.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")

import torch

from dlnet import cli, toolbox
from dlnet.toolbox import crosscheck
from dlnet.toolbox import nn as tbnn
from dlnet.toolbox.registry import Registry
from dlnet.vendor import VendorError, add, check, sync, update
from dlnet.zoo import core
from dlnet.zoo.core import OPS, OpDef

ROOT = Path(__file__).resolve().parent.parent
NAMES = sorted(OPS)


def _entries() -> dict[str, toolbox.ToolboxEntry]:
    return {e.name: e for e in toolbox.list_entries("nn")}


# ------------------------------------------------------------------ one entry per zoo op


def test_every_zoo_op_is_an_nn_entry_and_nothing_else_is():
    got = _entries()
    assert sorted(got) == [f"nn.{n}" for n in NAMES]
    assert all(e.domain == "nn" for e in got.values())


def test_a_new_op_shows_up_by_itself(monkeypatch):
    fresh = OpDef("planted_new", ("vec",), None, {"w": [4, 8]}, frozenset(), "DLNet test",
                  lambda dims, kind, w: torch.nn.Linear(dims[0], w), "", {"w": 4})  # fmt: skip
    monkeypatch.setitem(OPS, "planted_new", fresh)
    reg = Registry()
    assert tbnn.register_nn(reg) == len(OPS)
    entry = reg.get("nn.planted_new")
    assert entry.meta["parameters"] == [{"name": "w", "default": 4, "choices": [4, 8]}]
    d = entry.details()
    assert d["instance"]["kind"] == "vec" and d["n_params"] == 16 * 4 + 4 and d["flops"] > 0
    assert d["example"].count("planted_new") >= 1


def test_entry_facts_come_from_the_registry():
    for name, entry in _entries().items():
        o = OPS[tbnn.short(name)]
        m = entry.meta
        assert m["kinds_in"] == list(o.kin) and m["kind_out"] == (o.kout or "same")
        assert [p["name"] for p in m["parameters"]] == list(o.space)
        assert all(p["default"] == p["choices"][0] for p in m["parameters"])
        assert m["source"] == o.source == entry.citation and entry.summary
        assert m["licence"], name  # a source without a recorded licence says so, it is never empty
        assert m["crosscheck"]["status"] in (
            "cross-checked",
            "compared, no number recorded",
            "not cross-checked",
            "wraps torch",
            "read against the paper",
        )
        assert m["crosscheck"]["evidence"]
        json.dumps(entry.to_dict(), default=str)


def test_summary_is_the_first_line_of_the_docstring_or_the_source():
    doc = OpDef("d", ("vec",), None, {}, frozenset(), "src", lambda *a: None, "First line.\nMore.")
    plain = OpDef("p", ("vec",), None, {}, frozenset(), "src", lambda *a: None)
    long = OpDef("l", ("vec",), None, {}, frozenset(), "word " * 60, lambda *a: None)
    assert tbnn._summary(doc) == "First line."
    assert tbnn._summary(plain) == "src"
    assert len(tbnn._summary(long)) <= 160 and tbnn._summary(long).endswith(" ...")


def test_plain_makes_json_from_anything():
    assert tbnn._plain({"a": (1, [2.5, None]), "b": object}) == {
        "a": [1, [2.5, None]],
        "b": "<class 'object'>",
    }


# ------------------------------------------------------------------ the examples really run


@pytest.mark.parametrize("name", NAMES)
def test_example_runs_forward_and_backward_and_prints_the_claimed_shape(name):
    d = _entries()[f"nn.{name}"].details()
    code = d["example"]
    claim = re.search(r"# (\(.*\))\s*$", code.strip().splitlines()[-1])
    assert claim, code
    out = io.StringIO()
    ns: dict = {}
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"nn.{name}", "exec"), ns)  # noqa: S102 - the example is what users copy
    assert out.getvalue().strip() == claim.group(1), name
    inst = d["instance"]
    assert eval(claim.group(1)) == (2, *inst["out_dims"])
    assert any(p.grad is not None for p in ns["block"].parameters()) or not list(
        ns["block"].parameters()
    )
    assert d["n_params"] == sum(p.numel() for p in ns["block"].parameters())


def test_an_op_no_default_instance_fits_is_a_failure_with_the_fix_in_the_message(monkeypatch):
    def broken(dims, kind):
        raise RuntimeError("needs something special")

    monkeypatch.setitem(
        OPS, "planted_broken", OpDef("planted_broken", ("vec",), None, {}, frozenset(), "x", broken)
    )
    with pytest.raises(ValueError, match="HINTS"):
        tbnn.default_instance("planted_broken")
    monkeypatch.setitem(tbnn.HINTS, "planted_broken", ("vec", (4,), {}))
    with pytest.raises(ValueError, match="needs something special"):
        tbnn.default_instance("planted_broken")


def test_every_hint_names_a_real_op_and_gives_an_instance_it_accepts():
    for name, (kind, dims, over) in tbnn.HINTS.items():
        assert name in OPS
        assert core.check({"op": name, **over}, kind, dims)["dims"]


def test_an_op_whose_block_runs_on_no_example_input_is_a_failure(monkeypatch):
    class Picky(torch.nn.Module):
        def forward(self, x):
            if x.abs().sum() > 0:
                raise RuntimeError("only the zero tensor is accepted")
            return x

    monkeypatch.setitem(
        OPS,
        "planted_picky",
        OpDef("planted_picky", ("vec",), None, {}, frozenset(), "x", lambda dims, kind: Picky()),
    )
    with pytest.raises(ValueError, match="no example input"):
        tbnn.details_of("planted_picky")


def test_flops_not_counted_is_said_not_reported_as_zero(monkeypatch):
    def refuse(*a, **k):
        raise RuntimeError("counter cannot run this")

    monkeypatch.setattr(tbnn.cost, "model_cost", refuse)
    d = tbnn.details_of("se")
    assert d["flops"] is None
    entry = tbnn.entry_for("se")
    assert "not counted" in tbnn.describe_entry(entry)


def test_graph_and_ids_examples_build_their_own_input():
    kinds = {e.details()["instance"]["kind"] for e in _entries().values()}
    assert {"graph", "ids"} <= kinds
    assert "randint" in tbnn.example_code("x", "ids", (5, 7), {}, (3,))
    code = tbnn.example_code("x", "graph", (8, 12), {}, (3,))
    assert "torch.rand(2, 8, 8)" in code and "torch.randn(2, 8, 4)" in code


# ------------------------------------------------------------------ lookups, CLI, cheap import


def test_get_search_and_domains():
    assert toolbox.get("nn.se").name == "nn.se"
    assert toolbox.get("se").name == "nn.se"  # a short name
    with pytest.raises(KeyError):
        toolbox.get("nn.no_such_block")
    with pytest.raises(KeyError):
        toolbox.get("no_such_block")
    assert "nn.se" in {e.name for e in toolbox.search("squeeze", domain="nn")}
    assert not toolbox.search("squeeze", domain="hsi")
    assert {e.domain for e in toolbox.list_entries()} == {"hsi", "nn"} | {
        e.domain for e in toolbox.list_entries() if e.domain not in ("hsi", "nn")
    }
    assert toolbox.domains() == sorted({"hsi", "nn"} | {e.domain for e in toolbox.list_entries()})
    assert toolbox.describe("se").startswith("nn.se(")


def test_a_short_name_loads_the_zoo_on_demand(monkeypatch):
    monkeypatch.setattr(toolbox, "DEFAULT_REGISTRY", Registry())
    monkeypatch.setattr(toolbox, "_NN_LOADED", False)
    assert toolbox.get("se").name == "nn.se"
    with pytest.raises(KeyError):  # loaded now: a second miss is just a miss
        toolbox.get("no_such_block")


def test_no_short_name_of_a_block_hides_a_hand_registered_function():
    short = {e.name.split(".", 1)[1] for e in toolbox.list_entries() if e.domain != "nn"}
    assert short.isdisjoint(set(NAMES))


def test_cli_list_doc_search_and_json(capsys):
    assert cli.main(["toolbox", "list", "--domain", "nn"]) == 0
    out = capsys.readouterr().out
    assert out.count("[nn]") == len(NAMES)
    assert cli.main(["toolbox", "search", "squeeze", "--domain", "nn"]) == 0
    assert "nn.se " in capsys.readouterr().out
    assert cli.main(["toolbox", "doc", "nn.se"]) == 0
    text = capsys.readouterr().out
    for needle in ("Kinds: in", "Source:", "Licence of the source: BSD-3-Clause", "Cross-check:",
                   "Parameters (default, choices):", "Default instance:", "forward FLOPs",
                   "Example (runs with DLNet installed)", "dlnet vendor add nn.se"):  # fmt: skip
        assert needle in text, needle
    assert cli.main(["toolbox", "doc", "nn.dncnn_block"]) == 0
    assert "Library plan: ported" in capsys.readouterr().out
    assert cli.main(["toolbox", "doc", "nn.se", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["n_params"] > 0 and row["vendorable"] is True and "OPS['se']" in row["example"]
    assert cli.main(["toolbox", "list", "--domain", "nn", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(NAMES) and "example" in rows[0] and "n_params" not in rows[0]


def test_importing_toolbox_and_listing_hsi_does_not_load_torch():
    code = textwrap.dedent(
        """
        import sys
        from dlnet import toolbox
        assert len(toolbox.list_entries("hsi")) > 0
        toolbox.get("hsi.sam"); toolbox.search("sam", domain="hsi"); toolbox.domains()
        from dlnet.vendor.scan import known_packages
        assert "nn" in known_packages()
        assert "torch" not in sys.modules, "torch was imported"
        toolbox.list_entries("nn")
        assert "torch" in sys.modules
        """
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=False
    )
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------ cross-check status


def test_stored_crosscheck_file_is_what_the_parser_reads_from_third_party():
    text = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    assert crosscheck.dumps(crosscheck.parse(text, OPS)) == crosscheck.DATA.read_text(
        encoding="utf-8"
    )


def test_crosscheck_never_claims_more_than_the_text_says():
    rec = crosscheck.load()
    assert set(rec) == set(OPS)
    yes = {k for k, v in rec.items() if v["status"] in ("cross-checked", crosscheck.COMPARED)}
    assert {"se", "basic_block", "cst_block", "tabm", "mamba_block", "dncnn_block"} <= yes
    # written from a paper, or only named under "Not ported": never cross-checked
    assert not ({"inn_coupling_block", "cross_net", "tr_linear"} & yes)
    assert {
        "gla_block",
        "cheb_conv",
        "agnn_conv",
        "rebased_block",
    } <= yes  # named in their paragraphs
    assert (
        rec["hgrn2_block"]["status"] == "not cross-checked"
    )  # checked against our own recurrence only
    assert "does not name this op" in rec["hgrn2_block"]["evidence"]
    assert rec["tr_linear"]["evidence"] == crosscheck.NONE_RECORDED
    assert rec["gcn"]["status"] == "cross-checked"  # since the audit: against PyG GCNConv


MINI = (
    """\
# Third-party

## Verification

| Block | Origin | Largest difference |
|---|---|---|
| `alpha` | torchvision | 0 |
| `ghost`, other | timm | 0 |

### Section one

| Original | Op in DLNet | Differences |
|---|---|---|
| `OrigBeta` (Smith) | `beta` | none |
| `OrigGamma` | `gamma` | none |
| Delta | `delta` | none |

Cross-check: `verify_one.py` runs the original `OrigBeta` against `beta` and `epsilon`.
Result: largest difference 2.0e-07. Not ported: `zeta` (the zoo has `zeta`).

### Section two

| Original | Op in DLNet | Differences |
|---|---|---|
| `Whatever` | `eta` | none |

Cross-check: none against an original (written from the paper).

### Section three

Cross-check: nothing named here. """
    + "A very long sentence " * 40
    + """that never stops
"""
)


def test_parser_on_a_small_text():
    ops = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    rec = crosscheck.parse(MINI, ops)
    assert rec["alpha"]["status"] == crosscheck.COMPARED  # compared, but no number is recorded
    assert rec["alpha"]["evidence"].startswith("compared with torchvision")
    assert rec["alpha"]["section"] == "Verification"
    assert rec["beta"]["status"] == "cross-checked" and rec["beta"]["section"] == "Section one"
    assert rec["epsilon"]["status"] == "cross-checked"  # named in the paragraph itself
    assert (
        rec["gamma"]["status"] == "not cross-checked"
        and "does not name" in rec["gamma"]["evidence"]
    )
    assert rec["delta"]["evidence"].startswith("the section records")
    assert rec["zeta"]["evidence"] == crosscheck.NONE_RECORDED  # only under "Not ported"
    assert rec["eta"]["status"] == "not cross-checked" and "none against" in rec["eta"]["evidence"]
    assert rec["theta"] == {
        "status": "not cross-checked",
        "evidence": crosscheck.NONE_RECORDED,
        "section": "",
    }


def test_first_sentences_cut_long_text():
    assert crosscheck._first_sentences("One. Two.") == "One. Two."
    assert crosscheck._first_sentences("A" * 50 + ". " + "B" * 50 + ".", limit=60) == "A" * 50 + "."
    assert crosscheck._first_sentences("x " * 300).endswith(" ...")


def test_missing_data_file_means_not_cross_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(crosscheck, "DATA", tmp_path / "none.json")
    assert crosscheck.load() == {}
    assert crosscheck.status_of("se")["status"] == "not cross-checked"


# ------------------------------------------------------------------ vendor: plain PyTorch, same numbers


@pytest.fixture(scope="module")
def vendored(tmp_path_factory):
    project = tmp_path_factory.mktemp("nn_project")
    add(project, [f"nn.{n}" for n in NAMES])
    return project, NAMES


def test_every_op_vendors():
    assert not [n for n, e in _entries().items() if not e.details()["vendorable"]]


def test_a_refused_op_fails_with_a_clear_error_and_writes_nothing(tmp_path, monkeypatch):
    from dlnet.vendor import closure

    with pytest.raises(VendorError, match="no zoo op"):
        add(tmp_path, ["nn.no_such_block"])
    # no op is refused any more (BUG-208): a zoo function that would be, under the name of one
    real = closure.resolve_target

    def resolve(name, project_dir=None):
        return dataclasses.replace(real(name), module="dlnet.zoo.core", symbol="_graph")

    monkeypatch.setattr(closure, "resolve_target", resolve)
    entry = tbnn.entry_for("avgpool")
    assert "Cannot be vendored: dlnet.zoo.core._graph has a relative import inside its body" in (
        tbnn.describe_entry(entry)
    )
    with pytest.raises(VendorError, match="relative import inside its body"):
        closure.build_closure([resolve("nn.avgpool")])
    assert not (tmp_path / "lib").exists()


def test_vendored_files_import_only_torch_and_the_standard_library(vendored):
    project, _ = vendored
    manifest = json.loads((project / "lib" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["requirements"] == ["torch>=2.1"]
    for path in sorted((project / "lib").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                tops = {(node.module or "").split(".")[0]}
            else:
                continue
            assert tops <= {"torch", "math", "typing", "collections", "functools", "itertools",
                            "dataclasses", "warnings", "abc", "enum", "re", "__future__"} | set(sys.stdlib_module_names), (path, tops)  # fmt: skip
            assert "dlnet" not in tops, path


def test_vendored_header_keeps_the_source_and_its_licence(tmp_path):
    add(tmp_path, ["nn.se", "nn.cst_block"])
    se = (tmp_path / "lib" / "zoo").glob("*.py")
    heads = {p.name: p.read_text(encoding="utf-8") for p in se}
    text = "\n".join(heads.values())
    assert (
        "# Reference: pytorch/vision SqueezeExcitation; Hu et al. (licence of the source: BSD-3-Clause)"
        in text
    )
    assert "(licence of the source: MIT)" in text  # Tomchenshi/CST
    assert "# Origin: dlnet.zoo." in text and "Status: EXPERIMENTAL" in text
    assert "licence of the source" in (tmp_path / "lib" / "LICENSES" / "README.md").read_text(
        encoding="utf-8"
    )


EQUIV_CHILD = """
import json, sys
sys.modules["dlnet"] = None            # `import dlnet` (and any submodule) raises ImportError
sys.path.insert(0, sys.argv[1])
import torch
import lib.nn as nnlib
data = torch.load(sys.argv[2], weights_only=False)
torch.set_num_threads(int(sys.argv[4]))  # as the parent: sums over other chunks round otherwise
res = {}
for name, d in data.items():
    try:
        block = getattr(nnlib, name)(tuple(d["dims"]), kind=d["kind"], **d["params"])
        block.load_state_dict(d["state"], strict=True)
        block.eval()
        with torch.no_grad():
            y = block(d["x"])
        res[name] = "shape" if y.shape != d["y"].shape else float((y - d["y"]).abs().max())
    except Exception as exc:  # reported, not raised: one run covers every op
        res[name] = repr(exc)[:200]
assert "dlnet" not in {m for m, v in sys.modules.items() if v is not None}
json.dump(res, open(sys.argv[3], "w"))
"""


def test_vendored_ops_run_without_dlnet_and_match_the_zoo_op_with_the_same_weights(
    vendored, tmp_path
):
    project, names = vendored
    entries = _entries()
    payload = {}
    for name in names:
        detail = entries[f"nn.{name}"].details()
        inst = detail["instance"]
        kind, dims, params = inst["kind"], tuple(inst["dims"]), inst["parameters"]
        torch.manual_seed(0)
        block = OPS[name].build(tuple(inst["dims"]), kind=kind, **params).eval()
        x = tbnn.make_input(kind, dims, detail["input_mode"])
        with torch.no_grad():
            y = block(x)
        payload[name] = {"kind": kind, "dims": list(dims), "params": params,
                         "state": block.state_dict(), "x": x, "y": y}  # fmt: skip
    pt, out = tmp_path / "payload.pt", tmp_path / "result.json"
    torch.save(payload, pt)
    r = subprocess.run(
        [sys.executable, "-I", "-c", EQUIV_CHILD, str(project), str(pt), str(out), str(torch.get_num_threads())],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text(encoding="utf-8"))
    assert set(res) == set(names)
    bad = {k: v for k, v in res.items() if not isinstance(v, float) or v > 1e-6}
    assert bad == {}


def test_vendor_check_update_sync_and_edit_detection_work_for_nn(tmp_path, capsys):
    add(tmp_path, ["nn.se"])
    assert check(tmp_path) == []
    assert "from ..zoo." in (tmp_path / "lib" / "nn" / "__init__.py").read_text(encoding="utf-8")
    assert update(tmp_path)["updated"] == []
    assert cli.main(["vendor", "check", "--project", str(tmp_path)]) == 0
    assert cli.main(["vendor", "update", "--project", str(tmp_path)]) == 0
    assert "up to date" in capsys.readouterr().out
    (tmp_path / "train.py").write_text(
        "from lib.nn import eca\nfrom lib import nn\nnn.cbam\n", encoding="utf-8"
    )
    assert sync(tmp_path)["added"] == ["nn.cbam", "nn.eca"]
    assert check(tmp_path) == []
    target = next((tmp_path / "lib" / "zoo").glob("ops_*.py"))
    target.write_text(target.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert {p.code for p in check(tmp_path)} == {"VENDOR_MODIFIED"}
    assert cli.main(["vendor", "check", "--project", str(tmp_path)]) == 1
    capsys.readouterr()
    res = update(tmp_path, force=True)
    assert res["updated"] and "edited" in "".join(res["diffs"].values())
    assert check(tmp_path) == []


def test_a_bare_block_name_still_vendors_as_lib_zoo(tmp_path):
    res = add(tmp_path, ["se"])
    assert res["targets"] == ["zoo.se"]
    assert (
        "se"
        in json.loads((tmp_path / "lib" / "MANIFEST.json").read_text(encoding="utf-8"))["exports"][
            "zoo"
        ]
    )
    with pytest.raises(VendorError, match="unknown vendor target"):
        add(tmp_path, ["zoo.no_such_block"])


# ------------------------------------------------------------------ dashboard and MCP


def test_dashboard_catalog_and_detail_include_the_nn_domain():
    from dlnet import ui_toolbox

    cat = ui_toolbox.catalog("nn", "")
    assert cat["total"] == len(NAMES) and {d["name"] for d in cat["domains"]} >= {
        "hsi",
        "nn",
        "plot",
    }
    hit = ui_toolbox.catalog("", "squeezeexcitation")
    assert "nn.se" in {f["name"] for f in hit["functions"]}
    f = ui_toolbox.detail("nn.se")["function"]
    assert (
        f["domain"] == "nn"
        and f["n_params"] > 0
        and "OPS['se']" in f["example"]
        and f["vendorable"]
    )
    assert "n_params" not in ui_toolbox.detail("hsi.sam")["function"]
    ns: dict = {}
    exec(compile(f["example"], "copied", "exec"), ns)  # noqa: S102 - what the Copy button copies


def test_mcp_describe_returns_the_nn_facts():
    import mcp_fixtures  # noqa: F401  (tests dir on sys.path)

    from dlnet.mcp_tools_toolbox import ToolboxTools

    out = ToolboxTools().tool_toolbox({"action": "describe", "name": "nn.se"}, None, None)
    assert out["function"]["instance"]["kind"] and "Cross-check:" in out["text"]
    listed = ToolboxTools().tool_toolbox({"action": "list", "domain": "nn"}, None, None)
    assert listed["total"] == len(NAMES)
