"""Installed-product QA support script: verify bundled readers (xlsx/tif/h5/jpg) and unbundled refusals."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def _run_dlnet(*argv: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["dlnet", *argv], cwd=cwd, capture_output=True, text=True, timeout=300, check=False
    )


def check_bundled(work: Path) -> int:
    import h5py
    import openpyxl
    import tifffile
    from PIL import Image

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["x", "y"])
    for i in range(40):
        ws.append([float(i), i % 2])
    wb.save(work / "sample.xlsx")

    tifffile.imwrite(work / "sample.tif", np.ones((3, 8, 8), dtype="float32"))

    with h5py.File(work / "sample.h5", "w") as f:
        f.create_dataset("cube", data=np.ones((8, 8, 4), dtype="float32"))

    ex = Image.Exif()
    ex[274] = 6
    for cls in ("cat", "dog"):
        d = work / "photos" / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            Image.fromarray(np.full((12, 16, 3), 100, dtype="uint8")).save(d / f"{i}.jpg", exif=ex)

    cases = [
        ("xlsx", ["import", "sample.xlsx", "--out", "sample.csv"]),
        ("tif", ["import", "sample.tif", "--out", "tif.npz"]),
        ("h5", ["import", "sample.h5", "--key", "cube", "--out", "h5.npz"]),
        ("jpg", ["import", "photos", "--out", "jpg.npz"]),
    ]
    ok = bad = 0
    for name, argv in cases:
        r = _run_dlnet(*argv, cwd=work)
        if r.returncode != 0:
            print(f"BAD {name}: rc={r.returncode} {r.stdout} {r.stderr}")
            bad += 1
        else:
            ok += 1
    if bad == 0:
        assert len((work / "sample.csv").read_text(encoding="utf-8").splitlines()) == 41
        assert np.load(work / "tif.npz")["hr"].shape == (8, 8, 3)
        assert np.load(work / "h5.npz")["hr"].shape == (8, 8, 4)
        assert np.load(work / "jpg.npz")["X"].shape == (4, 16, 12, 3)
    print(f"IMPORT_BUNDLED DONE ok={ok} bad={bad}")
    return 0 if bad == 0 else 1


def check_refusals(work: Path) -> int:
    pq = work / "data.parquet"
    pq.write_bytes(b"PAR1" + b"\x00" * 16 + b"PAR1")
    nii_dir = work / "scans"
    for cls in ("a", "b"):
        (nii_dir / cls).mkdir(parents=True, exist_ok=True)
        (nii_dir / cls / "s0.nii.gz").write_bytes(b"\x1f\x8b" + b"\x00" * 16)

    ok = bad = 0
    for name, pkg, argv, needle in (
        ("parquet", "pyarrow", ["import", str(pq)], "read_parquet"),
        ("nifti", "nibabel", ["import", str(nii_dir), "--as", "volume"], "savez"),
    ):
        r = _run_dlnet(*argv, cwd=work)
        out = r.stdout + r.stderr
        if importlib.util.find_spec(pkg) is not None:
            # In an environment where the package IS installed, just confirm no traceback on bad stub
            if "Traceback" not in out:
                ok += 1
            else:
                print(f"BAD {name}: Traceback in output")
                bad += 1
            continue
        if (
            r.returncode != 0
            and "Traceback" not in out
            and needle in out
            and "-m pip install" not in out
        ):
            ok += 1
        else:
            print(f"BAD {name}: rc={r.returncode} {out}")
            bad += 1
    print(f"IMPORT_REFUSALS DONE ok={ok} bad={bad}")
    return 0 if bad == 0 else 1


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "bundled"
    work = Path(os.environ.get("SCRATCH", ".")) / f"imp_{mode}"
    work.mkdir(parents=True, exist_ok=True)
    if mode == "bundled":
        return check_bundled(work)
    return check_refusals(work)


if __name__ == "__main__":
    raise SystemExit(main())
