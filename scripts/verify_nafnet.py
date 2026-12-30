"""Numerical equivalence of the NAFNet blocks (dlnet/zoo/ops_restoration.py) with the authors' code.

    git clone https://github.com/megvii-research/NAFNet /tmp/nafnet && git -C /tmp/nafnet checkout 2b4af71  # MIT
    python scripts/verify_nafnet.py --nafnet /tmp/nafnet

The original `NAFNet_arch.py` is run unchanged on random weights (a random beta and gamma too: they start
at 0, where a block is the identity); weights are copied by name with `strict=True`. Two parts of basicsr that
it imports are given here: `LayerNorm2d` from the original `arch_util.py`, cut out because the rest of that
file needs compiled extensions, and an empty `Local_Base`, used only by the variant that is not compared.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import torch
from torch import nn

from dlnet.zoo import ops_restoration as O


def original(repo: Path) -> types.ModuleType:
    folder = repo / "basicsr" / "models" / "archs"
    code = (folder / "arch_util.py").read_text(encoding="utf-8")
    start = code.index("class LayerNormFunction")
    util = types.ModuleType("basicsr.models.archs.arch_util")
    exec(  # noqa: S102  (the original file)
        "import torch\nimport torch.nn as nn\n"
        + code[start : code.index("# handle multiple input")],
        util.__dict__,
    )
    local = types.ModuleType("basicsr.models.archs.local_arch")
    local.Local_Base = type("Local_Base", (), {})  # type: ignore[attr-defined]
    for name in ("basicsr", "basicsr.models", "basicsr.models.archs"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules[util.__name__], sys.modules[local.__name__] = util, local
    out = types.ModuleType("nafnet_original")
    body = (folder / "NAFNet_arch.py").read_text(encoding="utf-8").split("if __name__")[0]
    exec(compile(body, "NAFNet_arch.py", "exec"), out.__dict__)  # noqa: S102  (the original file)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--nafnet", required=True, type=Path, help="a clone of megvii-research/NAFNet")
    ref = original(ap.parse_args().nafnet)
    torch.manual_seed(0)
    worst = 0.0
    for levels, blocks, middle, size in (
        (1, 1, 1, 16),
        (2, 1, 2, 32),
        (2, 2, 1, 27),
        (3, 1, 1, 40),
    ):
        them = ref.NAFNet(3, 8, middle, [blocks] * levels, [blocks] * levels).eval()
        for p in them.parameters():
            nn.init.normal_(p, std=0.2)
        them.intro, them.ending = nn.Identity(), nn.Identity()
        ours = O.NAFNetBody(8, levels, blocks, middle).eval()
        ours.load_state_dict(them.state_dict(), strict=True)
        x = torch.randn(2, 8, size, size)
        with torch.no_grad():
            want = them(x) - x  # the original adds its input at the end
            diff = float((ours(x) - want).abs().max() / want.abs().max())
        worst = max(worst, diff)
        print(
            f"nafnet_body levels={levels} blocks={blocks} middle={middle} {size} x {size}: relative difference {diff:.2e}"
        )
        if levels == 1:
            naf = O.NAFBlock(8, 2, 2)
            naf.load_state_dict(them.encoders[0][0].state_dict(), strict=True)
            with torch.no_grad():
                d = float((naf(x) - them.encoders[0][0](x)).abs().max())
            worst = max(worst, d)
            print(f"nafblock: largest difference {d:.2e}")
    print("OK" if worst < 1e-5 else f"FAILED: {worst:.2e}")
    return int(worst >= 1e-5)


if __name__ == "__main__":
    raise SystemExit(main())
