"""Shared fixtures: tiny synthetic datasets (no downloads, a few seconds each)."""

from __future__ import annotations

import os

import numpy as np
import pytest


def synth_cube(h=48, w=48, bands=40, k=4, seed=0):
    rng = np.random.default_rng(seed)
    gt = np.zeros((h, w), dtype=np.int64)
    gt[: h // 2, : w // 2], gt[: h // 2, w // 2 :] = 1, 2
    gt[h // 2 :, : w // 2], gt[h // 2 :, w // 2 :] = 3, 4
    base = np.cumsum(rng.normal(size=(k, bands)), axis=1)
    cube = base[gt - 1] + rng.normal(scale=0.8, size=(h, w, bands))
    return cube.astype(np.float32), gt


@pytest.fixture
def cube_gt():
    return synth_cube()


@pytest.fixture
def tabular_csv(tmp_path):
    """200 rows, 6 numeric features, one NaN-containing column, binary target."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["y"] = y
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def hsi_npz(tmp_path, cube_gt):
    cube, gt = cube_gt
    p = tmp_path / "cube.npz"
    np.savez(p, cube=cube, gt=gt)
    return p


@pytest.fixture(autouse=True)
def _wall_clock_budget():
    """Every test starts with the default wall-clock budget mode (dlnet/clock.py is global)."""
    from dlnet import clock

    clock.start("time")
    yield
    clock.start("time")


@pytest.fixture(autouse=True)
def _novelty_index_outside_the_checkout(monkeypatch, tmp_path_factory):
    """`dlnet design` keeps its index of known designs in the workspace (`novelty/`): with an output
    folder outside a `runs/` folder uses $DLNET_NOVELTY_HOME (its own variable: child processes keep
    resolving their workspace from the current folder). A test that sets it overrides this."""
    monkeypatch.setenv("DLNET_NOVELTY_HOME", str(tmp_path_factory.mktemp("novelty_ws")))


@pytest.fixture(autouse=True)
def _accept_unsealed_packages(monkeypatch):
    """Tests build packages by hand (no export manifest); the manifest tests clear this variable."""
    monkeypatch.setenv("DLNET_ALLOW_UNSEALED", "1")


@pytest.fixture(autouse=True)
def _client_configs_follow_the_patched_home(monkeypatch):
    """`mcp_clients.config_path` prefers XDG_CONFIG_HOME / APPDATA / CLAUDE_CONFIG_DIR over
    `Path.home()`. A CI runner sets XDG_CONFIG_HOME, so a test that only patches the home folder
    wrote the real VS Code / Claude Desktop file of the machine (and would write the real Claude
    Code file where CLAUDE_CONFIG_DIR is set). No test may see these variables."""
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)


# ----------------------------------------------------------------------------- fakes (v2.9.0 item 7)
_FAKE_DIR = None  # the directory of the active `fake_bins`, if any
_EXTRA_FAKE_DIRS: set = set()  # other stand-in folders (the chat tests' fake agent CLIs)


@pytest.fixture(autouse=True)
def _no_real_external_binary(monkeypatch):
    """podman, docker, dnf, gh, claude, codex, agy and jupyter of the machine are never started by a test:
    a call that does not resolve to a `fake_bins` stub fails as if the program were not installed
    (the same as on a CI runner). Tests that need the answer of such a program use `fake_bins`."""
    import subprocess

    from fakes import is_fake_or_not_external

    real_init = subprocess.Popen.__init__

    def guarded(self, args, *a, **kw):
        if not is_fake_or_not_external(
            args, kw.get("env") or os.environ, {_FAKE_DIR, *_EXTRA_FAKE_DIRS} - {None}
        ):
            name = str(args if isinstance(args, str) else args[0])
            raise FileNotFoundError(2, f"No such file or directory: {name!r}")
        real_init(self, args, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)


@pytest.fixture
def fake_bins(tmp_path, monkeypatch):
    """Stubs named podman, docker, dnf, gh, claude, codex, agy and jupyter first on PATH: `.script(name,
    stdout=, stderr=, code=, args=)` sets the answer, `.calls(name)` and `.stdin(name)` read back."""
    from fakes import FakeBins

    global _FAKE_DIR
    bins = FakeBins(tmp_path / "fakebin")
    monkeypatch.setenv("PATH", f"{bins.dir}{os.pathsep}{os.environ.get('PATH', '')}")
    _FAKE_DIR = bins.dir
    yield bins
    _FAKE_DIR = None


@pytest.fixture
def fake_mlflow():
    """A scripted MLflow tracking server: `.url`, `.runs`, `.experiments`, `.artifacts`, `.metric(run, key)`."""
    from fakes import FakeMlflow

    server = FakeMlflow()
    yield server
    server.close()


@pytest.fixture
def fake_http():
    """A local HTTP service: `.route(method, path, payload, status=200)`, `.url`, `.requests`."""
    from fakes import FakeHttp

    http = FakeHttp()
    yield http
    http.close()
