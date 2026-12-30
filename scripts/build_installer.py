"""Build the installable DLNet program for THIS operating system, test it, package it.

    python scripts/build_installer.py            # build + smoke test + installer into dist/installers/
    python scripts/build_installer.py --skip-build   # reuse dist/dlnet (re-test and re-package)

Steps
  1. PyInstaller (packaging/dlnet.spec): one folder dist/dlnet/ with the dlnet program, Python,
     torch (CPU) and every dependency of `design`, `serve`, `paper`.
  2. Smoke test of the FROZEN program, not of the source: `--version` must print this version,
     `selfcheck` runs a whole design, `run-script` runs a package's predict.py, and `serve` must
     answer /healthz and an MCP initialize. A failure stops the build: no installer is written.
  3. Installer for the OS, all named DLNet-<version>-<os>-<arch>.<ext> (scripts/release.py
     `assets` lists what a release must hold):
       Windows  -setup.exe (Inno Setup: Program Files or per-user, PATH, Start-menu entries)
       Linux    .deb and .rpm (/opt/dlnet, /usr/bin/dlnet); the .rpm is built in a Fedora
                container (Podman or Docker)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, container_engine, run
from release import RPM_ARCH, asset_names, pyproject_version

DIST = ROOT / "dist"
APP = DIST / "dlnet"
OUT = DIST / "installers"


def os_arch() -> tuple[str, str]:
    osn = "windows" if sys.platform == "win32" else "linux"
    m = platform.machine().lower()
    arch = "arm64" if m in ("arm64", "aarch64") else "x64"
    return osn, arch


def exe() -> Path:
    return APP / ("dlnet.exe" if sys.platform == "win32" else "dlnet")


def build() -> None:
    shutil.rmtree(APP, ignore_errors=True)
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST,
         "--workpath", ROOT / "build" / "pyinstaller", ROOT / "packaging" / "dlnet.spec"])  # fmt: skip


# ----------------------------------------------------------------------------- smoke test


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def smoke_bundled_imports(dlnet_exe: Path, workdir: Path) -> None:
    """Create tiny .xlsx, .tif, .h5 and EXIF JPEG files with the bundled Python and import them."""
    mk = workdir / "_mk_bundle_samples.py"
    mk.write_text(
        "from pathlib import Path\n"
        "import h5py, numpy as np, openpyxl, tifffile\n"
        "from PIL import Image\n"
        "root = Path('.')\n"
        "# 1. Excel (.xlsx)\n"
        "wb = openpyxl.Workbook()\n"
        "ws = wb.active\n"
        "ws.append(['x', 'y'])\n"
        "for i in range(40): ws.append([float(i), i % 2])\n"
        "wb.save(root / 'sample.xlsx')\n"
        "# 2. Multi-band TIFF (.tif) in (B, H, W)\n"
        "tifffile.imwrite(root / 'sample.tif', np.ones((3, 8, 8), dtype='float32'))\n"
        "# 3. HDF5 cube (.h5)\n"
        "with h5py.File(root / 'sample.h5', 'w') as f:\n"
        "    f.create_dataset('cube', data=np.ones((8, 8, 4), dtype='float32'))\n"
        "# 4. JPEG class folders with EXIF orientation 6 (raw 12x16 -> 16x12)\n"
        "ex = Image.Exif(); ex[274] = 6\n"
        "for cls in ('cat', 'dog'):\n"
        "    d = root / 'photos' / cls; d.mkdir(parents=True, exist_ok=True)\n"
        "    for i in range(2):\n"
        "        Image.fromarray(np.full((12, 16, 3), 100, dtype='uint8')).save(d / f'{i}.jpg', exif=ex)\n",
        encoding="utf-8",
    )
    run([dlnet_exe, "run-script", mk], cwd=workdir, timeout=300)
    run([dlnet_exe, "import", "sample.xlsx", "--out", "sample.csv"], cwd=workdir, timeout=300)
    run([dlnet_exe, "import", "sample.tif", "--out", "tif.npz"], cwd=workdir, timeout=300)
    run(
        [dlnet_exe, "import", "sample.h5", "--key", "cube", "--out", "h5.npz"],
        cwd=workdir,
        timeout=300,
    )
    run([dlnet_exe, "import", "photos", "--out", "jpg.npz"], cwd=workdir, timeout=300)

    chk = workdir / "_check_bundle_samples.py"
    chk.write_text(
        "from pathlib import Path\n"
        "import numpy as np\n"
        "assert Path('sample.csv').is_file() and Path('sample.csv.origin.json').is_file()\n"
        "assert len(Path('sample.csv').read_text(encoding='utf-8').splitlines()) == 41\n"
        "assert np.load('tif.npz')['hr'].shape == (8, 8, 3)\n"
        "assert np.load('h5.npz')['hr'].shape == (8, 8, 4)\n"
        "assert np.load('jpg.npz')['X'].shape == (4, 16, 12, 3)\n",
        encoding="utf-8",
    )
    run([dlnet_exe, "run-script", chk], cwd=workdir, timeout=300)
    print("[smoke] bundled imports (xlsx, tif, h5, jpg) OK")


def smoke(version: str) -> None:
    out = subprocess.run(
        [exe(), "--version"], capture_output=True, encoding="utf-8", timeout=300, check=False
    )
    assert out.returncode == 0 and version in out.stdout + out.stderr, (out.stdout, out.stderr)
    print(f"[smoke] --version: {(out.stdout + out.stderr).strip()}")
    # a folder and a column that no code page of a Windows in English can write (BUG-087)
    with tempfile.TemporaryDirectory(prefix="lu\u1eadn \u00e1n ") as tmp:
        t0 = time.time()
        r = subprocess.run(
            [exe(), "selfcheck"],
            capture_output=True,
            encoding="utf-8",
            timeout=900,
            cwd=tmp,
            check=False,
        )
        print(r.stdout[-1500:], r.stderr[-1500:])
        assert r.returncode == 0 and "selfcheck OK" in r.stdout, "selfcheck failed"
        print(f"[smoke] selfcheck OK in {time.time() - t0:.0f}s")
        # a design whose package is then used through run-script, as the MCP tools do
        import numpy as np

        rng = np.random.default_rng(0)
        csv = Path(tmp) / "d.csv"
        X = rng.normal(size=(200, 4))
        rows = [
            "\u0111\u1ed9 \u1ea9m,b,c,d,y",
            *(
                ",".join(f"{v:.4f}" for v in x)
                + (",\u0111\u1ea5t" if x[0] > 0 else ",n\u01b0\u1edbc")
                for x in X
            ),
        ]
        csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        run([exe(), "design", "--data", csv, "--target", "y", "--budget", "20ep", "--topk", "1", "--zoo", "2",
             "--evolve", "0", "--per-family", "1", "--out", Path(tmp) / "out"], cwd=tmp, timeout=900)  # fmt: skip
        pkg = next((Path(tmp) / "out").glob("top1_*"))
        run(
            [
                exe(),
                "run-script",
                pkg / "train.py",
                "--data",
                csv,
                "--target",
                "y",
                "--epochs",
                "3",
            ],
            cwd=tmp,
            timeout=900,
        )
        pred = Path(tmp) / "pred.csv"
        run(
            [exe(), "run-script", pkg / "predict.py", "--data", csv, "--out", pred],
            cwd=tmp,
            timeout=600,
        )
        assert pred.exists() and len(pred.read_text(encoding="utf-8").splitlines()) >= 200, (
            "predict.py wrote no predictions"
        )
        src = (pkg / "model.py").read_text(encoding="utf-8")
        assert "import torch" in src, "model.py is not the standalone source"
        print("[smoke] design -> run-script train.py -> predict.py OK")
        imp_dir = Path(tmp) / "bundle_imports"
        imp_dir.mkdir()
        smoke_bundled_imports(exe(), imp_dir)
        # the MCP server
        port = _free_port()
        env = {**os.environ, "DLNET_TOKEN": "smoke-token"}
        srv = subprocess.Popen([exe(), "serve", "--port", str(port), "--workspace", str(Path(tmp) / "ws"), "--quiet"],
                               env=env)  # fmt: skip
        try:
            for _ in range(240):
                try:
                    h = json.loads(
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2).read()
                    )
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise AssertionError("dlnet serve did not answer /healthz")
            assert h["version"] == version, h
            body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0"}}}).encode()  # fmt: skip
            req = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", data=body, headers={
                "Authorization": "Bearer smoke-token", "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream"})  # fmt: skip
            with urllib.request.urlopen(req, timeout=30) as r:
                init = json.loads(r.read())
                sid = r.headers["Mcp-Session-Id"]
            assert init["result"]["serverInfo"]["version"] == version and sid
            print("[smoke] serve: /healthz and MCP initialize OK")
        finally:
            srv.terminate()
            try:
                srv.wait(20)
            except subprocess.TimeoutExpired:
                srv.kill()
        # the web UI: its static files are package data, they must be inside the frozen program
        port = _free_port()
        env = {**os.environ, "DLNET_UI_STATE": str(Path(tmp) / "ui.json")}
        ui = subprocess.Popen([exe(), "ui", "--port", str(port), "--workspace", str(Path(tmp) / "uiws"), "--no-browser"],
                              env=env)  # fmt: skip
        try:
            for _ in range(240):
                try:
                    page = (
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
                        .read()
                        .decode()
                    )
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise AssertionError("dlnet ui did not answer")
            assert 'name="dlnet-token"' in page and version in page, "dlnet ui served no page"
            for f in ("js/main.js", "js/pages/home.js", "app.css", "i18n/en.json"):
                body = urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/static/{f}", timeout=10
                ).read()
                assert len(body) > 100, f"dlnet ui: static/{f} missing from the program"
            print("[smoke] ui: page and static files OK")
        finally:
            ui.terminate()
            try:
                ui.wait(20)
            except subprocess.TimeoutExpired:
                ui.kill()


# ----------------------------------------------------------------------------- installers


def windows(version: str, names: dict) -> None:
    iscc = shutil.which("iscc") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    run([iscc, f"/DAppVersion={version}", f"/DSourceDir={APP}", f"/DOutputDir={OUT}",
         ROOT / "packaging" / "windows" / "dlnet.iss"])  # fmt: skip


RPM_IMAGE = "registry.fedoraproject.org/fedora:latest"


def rpm(version: str, names: dict) -> None:
    """Repackage the bundle as a Fedora RPM with rpmbuild inside a Fedora container."""
    engine = container_engine()
    if not engine:
        raise SystemExit("building the .rpm needs podman or docker (a Fedora container)")
    arch = RPM_ARCH[os_arch()[1]]
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:  # under dist/: visible to a remote engine
        spec = Path(tmp) / "dlnet.spec"
        spec.write_text(
            (ROOT / "packaging" / "linux" / "dlnet.spec.in")
            .read_text()
            .replace("@VERSION@", version)
        )
        OUT.mkdir(parents=True, exist_ok=True)
        script = (
            "set -e; dnf install -y rpm-build >/dev/null; "
            # --noclean: rpm 6 runs `chmod -Rf` over the whole build tree after writing the rpm and
            # that step failed on the real bundle (rpm already written); the container is thrown away
            "rpmbuild -bb --noclean --define '_topdir /tmp/rpmtop' --define '_dlnet_app /app' "
            "/spec/dlnet.spec; "
            f"cp /tmp/rpmtop/RPMS/{arch}/dlnet-{version}-1.{arch}.rpm /out/{names['rpm']}"
        )
        run([engine, "run", "--rm", "--security-opt", "label=disable", "-v", f"{APP}:/app:ro", "-v", f"{tmp}:/spec:ro",
             "-v", f"{OUT}:/out", RPM_IMAGE, "bash", "-c", script])  # fmt: skip


def linux(version: str, names: dict) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "pkg"
        shutil.copytree(APP, pkg / "opt" / "dlnet", symlinks=True)
        deb = pkg / "DEBIAN"
        deb.mkdir()
        size = sum(f.stat().st_size for f in (pkg / "opt").rglob("*") if f.is_file()) // 1024
        control = (
            (ROOT / "packaging" / "linux" / "control")
            .read_text()
            .replace("{version}", version)
            .replace("{arch}", {"x64": "amd64", "arm64": "arm64"}[os_arch()[1]])
        )
        (deb / "control").write_text(control + f"Installed-Size: {size}\n")
        for s in ("postinst", "prerm"):
            shutil.copy2(ROOT / "packaging" / "linux" / s, deb / s)
            (deb / s).chmod(0o755)
        run(["dpkg-deb", "--root-owner-group", "--build", pkg, OUT / names["installer"]])
    rpm(version, names)


def checksums() -> None:
    lines = []
    for f in sorted(OUT.iterdir()):
        if f.is_file() and f.suffix != ".txt":
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda fh=fh: fh.read(1 << 20), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {f.name}")
    osn, arch = os_arch()
    (OUT / f"SHA256SUMS-{osn}-{arch}.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument(
        "--skip-smoke", action="store_true", help="only for debugging the packaging step"
    )
    a = ap.parse_args()
    version = pyproject_version()
    osn, arch = os_arch()
    names = asset_names(version)[(osn, arch)]
    if not a.skip_build:
        build()
    if not exe().exists():
        raise SystemExit(f"no program at {exe()}: build first")
    if not a.skip_smoke:
        smoke(version)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    {"windows": windows, "linux": linux}[osn](version, names)
    missing = [n for n in names.values() if not (OUT / n).exists()]
    if missing:
        raise SystemExit(f"installer files missing: {missing}")
    checksums()
    for f in sorted(OUT.iterdir()):
        print(f"{f.stat().st_size / 1e6:9.1f} MB  {f.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
