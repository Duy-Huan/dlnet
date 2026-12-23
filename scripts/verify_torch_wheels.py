"""Ask the real PyTorch index whether every row of dlnet.envsetup.WHEEL_TABLE exists.

    python scripts/verify_torch_wheels.py [--index https://download.pytorch.org/whl/]

Exit 0 when every (tag, torch version) has wheels on the index, 1 otherwise. Not run by the unit
tests (they must not use the network): only `parse_index` and `check_rows` are tested, against a
local fake service (tests/test_verify_torch_wheels.py). Run it after every torch bump (BUG-023).
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dlnet import envsetup


def rows() -> tuple[tuple[str, str], ...]:
    """(tag, torch version) of every GPU row of the table, ROCm included."""
    return (*((t, v) for _, t, v in envsetup.WHEEL_TABLE), (envsetup.ROCM_TAG, envsetup.ROCM_TORCH))


def parse_index(text: str, tag: str, version: str) -> dict[str, list[str]]:
    """The Python tags and platforms of `torch-<version>+<tag>-...whl` links in an index page."""
    pat = re.compile(
        rf"torch-{re.escape(version)}(?:%2B|\+){re.escape(tag)}-(cp\d+)-cp\d+t?-([\w.]+?)\.whl"
    )
    found = pat.findall(text)
    return {
        "python": sorted({py for py, _ in found}),
        "platform": sorted({pl for _, pl in found}),
    }


def check_rows(wanted, index: str, timeout: float = 60) -> list[dict]:
    """One result per (tag, version): {tag, torch, ok, python, platform, error}."""
    out = []
    for tag, version in wanted:
        res = {"tag": tag, "torch": version, "ok": False, "python": [], "platform": [], "error": ""}
        try:
            with urllib.request.urlopen(f"{index.rstrip('/')}/{tag}/torch/", timeout=timeout) as r:
                found = parse_index(r.read().decode("utf-8", "replace"), tag, version)
            res.update(found, ok=bool(found["python"]))
            if not res["ok"]:
                res["error"] = f"torch {version} is not on the index for {tag}"
        except (urllib.error.URLError, OSError) as e:
            res["error"] = f"index not reachable: {e}"
        out.append(res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=envsetup.PYTORCH_INDEX)
    args = ap.parse_args(argv)
    bad = 0
    for r in check_rows(rows(), args.index):
        state = "ok     " if r["ok"] else "MISSING"
        print(f"{state} {r['tag']:8} torch {r['torch']:7} python {' '.join(r['python']) or '-'}"
              f"  platforms {', '.join(r['platform']) or '-'} {r['error']}")  # fmt: skip
        bad += not r["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
