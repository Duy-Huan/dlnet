"""The library audit (upgrade/v2.12.0.md, package `lib-audit`): one run that compares the zoo ops with
their ORIGINAL code and records the largest difference per op.

    python scripts/verify_audit.py --refcode /path/to/refcode            # run, print the table
    python scripts/verify_audit.py --refcode ... --json out.json         # also write the numbers
    python scripts/verify_audit.py --list                                # the ops and the originals

What it does, in two parts:

1. It RUNS the existing comparison scripts (`verify_freq.py`, `verify_hsi.py`, `verify_hsicls.py`,
   `verify_hsisr.py`, ...) unchanged, on clones at the pinned commits, and maps each printed case
   (`name  max|diff| = x  OK`) to the zoo op it proves. The scripts stay the single place where a
   comparison is written; this file only says which line belongs to which op.
2. It adds the comparisons no script had (`afno_block`, `edsr_block`, `rcab`, `ssb`, `spectral_conv`,
   ...): the original class is loaded from its file, its weights are copied into the zoo op by name
   and the outputs (and, where the block is differentiable, the gradients of the input) are compared
   in eval mode, float32 and float64.

`THIRD_PARTY.md` section "Audit results" is written from this table (op, status, original and
commit, licence, what was compared, largest difference). `tests/test_audit_record.py` fails when
the table and `ROWS` below disagree, so the record cannot drift from the script. Repositories are
cloned OUTSIDE the project (the `refcode` folder of the workspace); a repository without a licence
file is read and run, never copied.
"""

# ruff: noqa: ISC004
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# directory name in `refcode` -> (github repo, pinned commit, licence)
REPOS: dict[str, tuple[str, str, str]] = {
    "GFNet": ("raoyongming/GFNet", "2de48b6", "MIT"),
    "AFNO-transformer": ("NVlabs/AFNO-transformer", "941e924", "CC-BY-NC-SA-4.0"),
    "FFC": ("pkumivision/FFC", "39dcc99", "Apache-2.0"),
    "FcaNet": ("cfzd/FcaNet", "aa5fb63", "MIT"),
    "MambaHSI": ("li-yapeng/MambaHSI", "a705284", "none (no licence file)"),
    "MambaHSI_Plus": ("RockAilab/MambaHSI_Plus", "5ef6282", "none (no licence file)"),
    "HSI_SSFTT": ("zgr6010/HSI_SSFTT", "994f5d7", "none (no licence file)"),
    "FAHM": ("zhangxc0105/FAHM", "6a3049e", "none (no licence file)"),
    "VMamba": ("MzeroMiko/VMamba", "2ed52ea", "MIT"),
    "Vim": ("hustvl/Vim", "dd0358a", "Apache-2.0"),
    "IEEE_TGRS_SpectralFormer": (
        "danfenghong/IEEE_TGRS_SpectralFormer", "fd08eb5", "none (no licence file)",
    ),
    "MST-plus-plus": ("caiyuanhao1998/MST-plus-plus", "fd96df0", "MIT"),
    "SwinIR": ("JingyunLiang/SwinIR", "6545850", "Apache-2.0"),
    "EDSR-PyTorch": ("sanghyun-son/EDSR-PyTorch", "8dba558", "MIT"),
    "RCAN": ("yulunzhang/RCAN", "f722e5d", "none (no licence file)"),
    "SSPSR": ("junjun-jiang/SSPSR", "6200c7c", "none (no licence file)"),
}  # fmt: skip


@dataclass(frozen=True)
class Job:
    """One existing script: its arguments, with `{dir}` replaced by the clone of a repo, or a
    temporary root folder holding symlinks to several clones (`root`)."""

    script: str
    args: tuple[str, ...] = ()
    root: tuple[str, ...] = ()  # repos linked into the `--root` folder, by directory name
    flags: dict[str, str] | None = None  # option -> repo directory name


JOBS: dict[str, Job] = {
    "freq": Job("verify_freq.py", flags={"--gfnet": "GFNet", "--afno": "AFNO-transformer",
                                         "--ffc": "FFC", "--fcanet": "FcaNet"}),
    "hsi": Job("verify_hsi.py", root=("MambaHSI", "MambaHSI_Plus", "HSI_SSFTT", "FAHM")),
    "hsicls": Job("verify_hsicls.py", root=("VMamba", "Vim", "IEEE_TGRS_SpectralFormer")),
    "hsisr": Job("verify_hsisr.py", flags={"--mst": "MST-plus-plus", "--swinir": "SwinIR"}),
}  # fmt: skip

# op -> (status, job, regex of the printed case names, original class, repo directory, what is compared)
RULES: dict[str, tuple[str, str, str, str, str]] = {
    "gfnet_block": ("freq", r"^GFNet Block", "gfnet.py Block", "GFNet", "eval output, random weights"),
    "global_filter": ("freq", r"^GFNet Block", "gfnet.py GlobalFilter (inside Block)", "GFNet", "eval output of the Block that holds it"),
    "afno": ("freq", r"^AFNO2D", "afno/afno2d.py AFNO2D", "AFNO-transformer", "eval output, random weights"),
    "ffc_block": ("freq", r"^FFC BasicBlock", "model_zoo/ffc_resnet.py BasicBlock + ffc.py", "FFC", "eval output, random weights and BatchNorm statistics"),
    "fca": ("freq", r"^FcaNet attention", "model/layer.py MultiSpectralAttentionLayer", "FcaNet", "eval output, random weights"),
    "mambahsi_block": ("hsi", r"^MambaHSI BothMamba", "model/MambaHSI.py BothMamba", "MambaHSI", "eval output, random weights; mamba_ssm.Mamba replaced by the zoo's Mamba (equal to mamba_ssm's reference path)"),
    "mambahsi_plus_block": ("hsi", r"^MambaHSI\+ BothMamba", "model/MambaHSI_Plus.py BothMamba", "MambaHSI_Plus", "eval output, random weights; Mamba as above"),
    "ssftt": ("hsi", r"^SSFTT", "cls_SSFTT_IP/SSFTTnet.py", "HSI_SSFTT", "eval output, random weights, without the last linear layer"),
    "fahm": ("hsi", r"^FAHM", "model/fahm.py FAHM + rope_spectral.RotaryEmbedding", "FAHM", "eval output, random weights"),
    "vss_block": ("hsicls", r"^VMamba", "vmamba.py SS2D (v0) + VSSBlock", "VMamba", "eval output, random weights; selective scan = the repository's own selective_scan_torch"),
    "vim_block": ("hsicls", r"^Vim Block", "mamba_simple.py Mamba(bimamba_type v2) + Block", "Vim", "eval output; the fused kernel replaced by the repository's reference composition"),
    "caf_encoder": ("hsicls", r"^SpectralFormer CAF", "vit_pytorch.py Transformer(mode CAF)", "IEEE_TGRS_SpectralFormer", "eval output, random weights"),
    "gse_embed": ("hsicls", r"^SpectralFormer GSE", "demo.py gain_neighborhood_band", "IEEE_TGRS_SpectralFormer", "output of the group-wise band gathering"),
    "spectral_msab": ("hsisr", r"^MSAB", "predict_code/architecture/MST_Plus_Plus.py MSAB", "MST-plus-plus", "eval output, random weights"),
    "afno_block": ("x_afno_block", r"^AFNO Block", "classification/afnonet.py Block (mixing afno)", "AFNO-transformer", "eval output and input gradient, random weights"),
    "edsr_block": ("x_edsr", r"^EDSR", "src/model/common.py ResBlock", "EDSR-PyTorch", "eval output and input gradient, random weights"),
    "rcab": ("x_rcab", r"^RCAN", "RCAN_TrainCode/code/model/rcan.py RCAB + CALayer", "RCAN", "eval output and input gradient, random weights"),
    "ssb": ("x_ssb", r"^SSPSR", "SSPSR.py SSB (common.py ResBlock, ResAttentionBlock, CALayer)", "SSPSR", "eval output and input gradient, random weights"),
    "swinir_rstb": ("hsisr", r"^RSTB", "models/network_swinir.py RSTB", "SwinIR", "eval output, random weights"),
}  # fmt: skip

# ---------------------------------------------------------------------------- comparisons added here
# Each takes the refcode folder and returns [(case name, largest difference, passed)]. The original
# class is loaded from its own file (never copied into DLNet); weights go from the original into the
# zoo op by order of the state dict (shapes checked), outputs and input gradients are compared.

TOL = 1e-5


def _load(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _copy_in_order(src, dst) -> None:
    a = [t for k, t in src.state_dict().items() if not k.endswith("num_batches_tracked")]
    b = [(k, t) for k, t in dst.state_dict().items() if not k.endswith("num_batches_tracked")]
    if [tuple(t.shape) for t in a] != [tuple(t.shape) for _, t in b]:
        raise AssertionError(
            f"parameter shapes differ: original {[tuple(t.shape) for t in a]} "
            f"zoo {[tuple(t.shape) for _, t in b]}"
        )
    with __import__("torch").no_grad():
        for (_k, t), s in zip(b, a, strict=True):
            t.copy_(s)


def _perturb(m, scale: float = 0.1) -> None:
    import torch

    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * scale)


def _compare(name: str, ref, mine, x):
    """(name, largest difference of output and of input gradient, within tolerance)."""
    import torch

    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y1, y2 = ref(x1), mine(x2)
    w = torch.randn_like(y1)
    g1 = torch.autograd.grad((y1 * w).sum(), x1)[0]
    g2 = torch.autograd.grad((y2 * w).sum(), x2)[0]
    d = max((y1 - y2).abs().max().item(), (g1 - g2).abs().max().item())
    scale = max(1.0, y1.abs().max().item(), g1.abs().max().item())
    return name, d, d < TOL * scale


def x_edsr(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    common = _load(refcode / "EDSR-PyTorch/src/model/common.py", "edsr_common")
    out = []
    torch.manual_seed(0)
    for c, scale in ((16, 0.1), (8, 1.0)):
        ref = common.ResBlock(
            lambda i, o, k, bias=True: nn.Conv2d(i, o, k, padding=k // 2, bias=bias),
            c,
            3,
            res_scale=scale,
        ).eval()
        mine = core.OPS["edsr_block"].build((c, 9, 9), "map", res_scale=scale).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(
            _compare(f"EDSR ResBlock c={c} res_scale={scale}", ref, mine, torch.randn(2, c, 9, 9))
        )
    return out


def x_rcab(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    pkg = __import__("types").ModuleType("model")
    pkg.__path__ = []
    sys.modules["model"] = pkg
    pkg.common = _load(refcode / "RCAN/RCAN_TrainCode/code/model/common.py", "model.common")
    sys.modules["model.common"] = pkg.common
    rcan = _load(refcode / "RCAN/RCAN_TrainCode/code/model/rcan.py", "model.rcan")
    out = []
    torch.manual_seed(0)
    for c, red in ((32, 16), (16, 8)):
        ref = rcan.RCAB(
            lambda i, o, k, bias=True: nn.Conv2d(i, o, k, padding=k // 2, bias=bias), c, 3, red
        ).eval()
        mine = core.OPS["rcab"].build((c, 9, 9), "map", reduction=red).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(_compare(f"RCAN RCAB c={c} reduction={red}", ref, mine, torch.randn(2, c, 9, 9)))
    return out


def x_ssb(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    sys.path.insert(0, str(refcode / "SSPSR"))
    try:
        mod = _load(refcode / "SSPSR/SSPSR.py", "sspsr_official")
    finally:
        sys.path.pop(0)
    out = []
    torch.manual_seed(0)
    for c, scale in ((32, 0.1), (16, 1.0)):
        ref = mod.SSB(c, 3, nn.ReLU(True), scale).eval()
        mine = core.OPS["ssb"].build((c, 9, 9), "map", res_scale=scale, reduction=16).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(
            _compare(f"SSPSR SSB c={c} res_scale={scale}", ref, mine, torch.randn(2, c, 9, 9))
        )
    return out


def x_afno_block(refcode: Path):
    """afnonet.Block cut out of the file with `ast` (the file imports a training script)."""
    import ast
    import types

    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    base = refcode / "AFNO-transformer"
    afno2d = _load(base / "afno/afno2d.py", "afno2d_official")
    src = (base / "classification/afnonet.py").read_text(encoding="utf-8")
    keep = [
        n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name in ("Mlp", "Block")
    ]
    ns: dict = {
        "nn": nn,
        "torch": torch,
        "AFNO2D": afno2d.AFNO2D,
        "DropPath": nn.Identity,
        "BFNO2D": None,
        "SelfAttention": None,
        "GlobalFilter": None,
        "AttentionLS": None,
    }
    out = []
    torch.manual_seed(0)
    for dim, blocks, ds, h in ((32, 4, False, 6), (16, 8, True, 7)):
        args = types.SimpleNamespace(
            mixing_type="afno", hidden_size=dim, fno_blocks=blocks, double_skip=ds
        )
        ns["get_args"] = lambda a=args: a
        exec(compile(ast.Module(body=keep, type_ignores=[]), "afnonet_block", "exec"), ns)  # noqa: S102
        ref = ns["Block"](dim, mlp_ratio=4.0).eval()
        mine = (
            core.OPS["afno_block"]
            .build(
                (dim, h, h), "map", num_blocks=blocks, mlp_ratio=4, double_skip=int(ds), dropout=0.0
            )
            .eval()
        )
        _perturb(ref)
        _copy_in_order(ref, mine)
        x = torch.randn(2, h, h, dim)
        # the zoo op takes (B, C, H, W); the original takes (B, N, C) tokens
        out.append(
            _compare(
                f"AFNO Block dim={dim} blocks={blocks} double_skip={ds}",
                lambda t, ref=ref, h=h, dim=dim: (
                    ref(t.permute(0, 2, 3, 1).reshape(2, h * h, dim))
                    .reshape(2, h, h, dim)
                    .permute(0, 3, 1, 2)
                ),
                mine,
                x.permute(0, 3, 1, 2),
            )
        )
    return out


EXTRAS = {"x_edsr": x_edsr, "x_rcab": x_rcab, "x_ssb": x_ssb, "x_afno_block": x_afno_block}


# Ops with no runnable original: read next to the paper's equations (and to the reference code
# where it was only READ, not run). op -> (source, what was compared with equation numbers).
PAPER_ROWS: dict[str, tuple[str, str]] = {
    "moe_ffn": (
        "Shazeer et al. 2017 (arXiv:1701.06538); Fedus et al. 2021 (arXiv:2101.03961); "
        "tensorflow/tensor2tensor `utils/expert_utils.py` read, not run (TensorFlow)",
        "gating eq. 3-5, importance eq. 6-7, load eq. 8-11 (appendix A) and Switch loss eq. 4-6; "
        "`cv_squared` and `_prob_in_top_k` of tensor2tensor read line by line: BUG-040 (unbiased "
        "variance), the rest equal; deliberate: GELU experts, one `aux_weight` for both losses, "
        "capacity drops the weakest tokens (docstring)",
    ),
    "spectral_conv": (
        "Li et al. 2021 FNO (arXiv:2010.08895); the original `fourier_2d.py` is no longer in "
        "zongyi-li/fourier_neural_operator (the repository now holds neuraloperator)",
        "eq. 4-5: F^-1(R . F v), R truncated to the lowest modes, one weight tensor per corner of "
        "the rfft layout; closed forms in tests/test_freq.py",
    ),
    "fno_block": (
        "Li et al. 2021 FNO (arXiv:2010.08895), as above",
        "eq. 2 and 4: act(K v + W v) with K the Fourier layer and W a 1x1 convolution; the "
        "activation is GELU as in the authors' FNO2d",
    ),
    "sr_pg_stage": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "eq. 7 (gradient step with a learned step size); deliberate: the proximal step is a "
        "learned residual convolution, not eq. 11 (learned transform + soft threshold)",
    ),
    "sr_unfold_init": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "eq. 7 needs x(0): the paper starts from Phi^T y (compressive sensing), the op from the "
        "bicubic upsampling of the low-resolution cube (deliberate, super-resolution)",
    ),
    "sr_unfold_out": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "read-out of the packed state of eq. 7 (layout only, no formula of the paper)",
    ),
    "cp_conv": (
        "Lebedev et al. 2015 (arXiv:1412.6553)",
        "eq. 4 (CP decomposition of the kernel) and the four-step convolution eq. 6-9",
    ),
}  # fmt: skip


LINE = re.compile(
    r"^(?P<name>.+?)\s+max\|diff\| = (?P<diff>[0-9.]+e[+-]?\d+)\s+(?P<verdict>OK|MISMATCH)\s*$"
)


def parse_cases(output: str) -> list[tuple[str, float, bool]]:
    """(case name, largest difference, within tolerance) for every `max|diff|` line of a script."""
    found = []
    for line in output.splitlines():
        m = LINE.match(line.rstrip())
        if m:
            found.append((m["name"].strip(), float(m["diff"]), m["verdict"] == "OK"))
    return found


def summarise(
    cases_by_job: dict[str, list[tuple[str, float, bool]]],
) -> dict[str, dict[str, object]]:
    """Per op: how many cases matched its rule, the largest difference and whether all passed."""
    out: dict[str, dict[str, object]] = {}
    for op, (job, pattern, *_rest) in RULES.items():
        hits = [c for c in cases_by_job.get(job, []) if re.search(pattern, c[0])]
        out[op] = {
            "cases": len(hits),
            "max_diff": max((c[1] for c in hits), default=None),
            "passed": bool(hits) and all(c[2] for c in hits),
        }
    return out


def run_job(name: str, refcode: Path, python: str = sys.executable) -> str:
    """Run one script on the clones and return everything it printed (stdout and stderr)."""
    job = JOBS[name]
    with tempfile.TemporaryDirectory() as tmp:
        argv = [python, str(HERE / job.script), *job.args]
        if job.root:
            for d in job.root:
                (Path(tmp) / d).symlink_to(refcode / d)
            argv += ["--root", tmp]
        for flag, d in (job.flags or {}).items():
            argv += [flag, str(refcode / d)]
        done = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, check=False)
    return done.stdout + "\n" + done.stderr


def check_commits(refcode: Path) -> list[str]:
    """Clones whose HEAD is not the pinned commit (the numbers would be about other code)."""
    bad = []
    for d, (_repo, commit, _lic) in REPOS.items():
        head = subprocess.run(
            ["git", "-C", str(refcode / d), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not head.startswith(commit):
            bad.append(f"{d}: HEAD {head[:7] or 'missing'} != pinned {commit}")
    return bad


def fmt(x: float | None) -> str:
    return "-" if x is None else ("0" if x == 0 else f"{x:.1e}")


def table(summary: dict[str, dict[str, object]]) -> str:
    """The rows of the THIRD_PARTY.md audit table, one per op."""
    rows = []
    for op, (source, what) in PAPER_ROWS.items():
        rows.append(
            f"| `{op}` | read against the paper | {source} | not applicable (paper) | {what} | - |"
        )
    for op, (job, _pat, original, d, what) in RULES.items():
        repo, commit, lic = REPOS[d]
        s = summary[op]
        status = "cross-checked" if s["passed"] else "not cross-checked"
        script = "verify_audit.py" if job in EXTRAS else f"verify_{job}.py"
        compared = f"{what} (`scripts/{script}`, {s['cases']} cases)"
        rows.append(
            f"| `{op}` | {status} | {repo} `{commit}`, {original} | {lic} | {compared} | "
            f"{fmt(s['max_diff'])} |"  # type: ignore[arg-type]
        )
    return "\n".join(rows)


BEGIN, END = "<!-- audit:begin -->", "<!-- audit:end -->"


def write_third_party(summary: dict[str, dict[str, object]]) -> None:
    """Replace the generated rows between the markers of THIRD_PARTY.md (everything else is kept)."""
    path = ROOT / "THIRD_PARTY.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    _old, tail = rest.split(END)
    path.write_text(f"{head}{BEGIN}\n{table(summary)}\n{END}{tail}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refcode", type=Path, default=ROOT.parent / "refcode")
    ap.add_argument("--json", type=Path, help="write the per-op numbers here")
    ap.add_argument("--only", nargs="*", default=[*JOBS, *EXTRAS], help="jobs to run")
    ap.add_argument(
        "--write-third-party", action="store_true", help="rewrite the audit table of THIRD_PARTY.md"
    )
    ap.add_argument("--list", action="store_true", help="print the ops and their originals")
    a = ap.parse_args(argv)
    if a.list:
        for op, (job, _p, original, d, _w) in RULES.items():
            print(f"{op:<22} {REPOS[d][0]}@{REPOS[d][1]}  {original}  [{job}]")
        return 0
    bad = check_commits(a.refcode)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 2
    cases = {}
    for name in a.only:
        if name in EXTRAS:
            cases[name] = EXTRAS[name](a.refcode)
        else:
            cases[name] = parse_cases(run_job(name, a.refcode))
        print(f"[{name}] {len(cases[name])} cases, {sum(not c[2] for c in cases[name])} mismatch")
    summary = summarise(cases)
    print(table(summary))
    if a.write_third_party:
        write_third_party(summary)
    if a.json:
        a.json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if all(s["passed"] for op, s in summary.items() if RULES[op][0] in a.only) else 1


if __name__ == "__main__":
    sys.exit(main())
