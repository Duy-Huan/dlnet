# PyInstaller spec of the installed DLNet program (one folder: dlnet[.exe] + _internal/).
# Built by scripts/build_installer.py; see doc/install.md.
#
# The package's .py sources are shipped as data next to the compiled modules: DLNet copies its own
# source into every output package (core.py, zoo/) and the standalone model.py is written from the
# source of the zoo classes, so `dlnet.<module>.__file__` must point at a real file.
import importlib.util
import sys
from pathlib import Path

# Fail loudly at build time if any bundled data reader is absent from the build environment.
BUNDLED_READERS = ("PIL", "openpyxl", "tifffile", "h5py")
missing_readers = [m for m in BUNDLED_READERS if importlib.util.find_spec(m) is None]
if missing_readers:
    raise SystemExit(
        "packaging/dlnet.spec: bundled data reader(s) missing from build environment: "
        f"{', '.join(missing_readers)}; install them with `pip install -r requirements-bundle.txt`"
    )

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 (defined by PyInstaller)

hidden = collect_submodules("dlnet") + collect_submodules("sklearn") + [
    "scipy.special._cdflib", "pandas", "yaml", "threadpoolctl", "certifi",
]
datas = collect_data_files("dlnet", include_py_files=True, excludes=["**/__pycache__/**"])
datas += collect_data_files("certifi")  # CA bundle for HTTPS when the system has none
binaries = []

for _pkg in ("PIL", "openpyxl", "et_xmlfile", "tifffile", "h5py"):
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hidden += _h

# Ensure wheel-bundled native libraries (Linux h5py.libs / pillow.libs, macOS .dylibs, Windows DLLs)
# are always present in the bundle; Linux *.libs go to "." (_internal/) so PyInstaller deduplicates
# them with ELF-resolved copies rather than shipping two copies of libhdf5.
_seen_bins = {Path(src).resolve() for src, _dst in binaries}
for _mod_name, _libs_dir in (("h5py", "h5py.libs"), ("PIL", "pillow.libs")):
    _spec = importlib.util.find_spec(_mod_name)
    if _spec and _spec.submodule_search_locations:
        _pkg_dir = Path(_spec.submodule_search_locations[0])
        for _folder, _dest in (
            (_pkg_dir.parent / _libs_dir, "."),
            (_pkg_dir / ".dylibs", f"{_mod_name}/.dylibs"),
            (_pkg_dir, _mod_name),
        ):
            if _folder.is_dir():
                for _lib in sorted(_folder.iterdir()):
                    if _lib.is_file() and (
                        ".so" in _lib.name or _lib.suffix.lower() in (".dll", ".dylib")
                    ):
                        _rp = _lib.resolve()
                        if _rp not in _seen_bins:
                            binaries.append((str(_lib), _dest))
                            _seen_bins.add(_rp)

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=[
        "tkinter", "PIL.ImageTk", "matplotlib", "IPython", "notebook", "jupyter",
        "pytest", "torchvision.datasets", "pyarrow", "nibabel",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [("X utf8", None, "OPTION")],  # text files and pipes are UTF-8, not the code page of Windows
    exclude_binaries=True,
    name="dlnet",
    console=True,
    icon=None,
    target_arch=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="dlnet", strip=False, upx=False)  # noqa: F821
