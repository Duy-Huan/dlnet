"""Use a trained baseline package: load it, turn a new data file into model input, predict.

This file is copied into every exported package (next to model.py, core.py, train.py) and needs
only torch and numpy (pandas for tables, scipy for .mat cubes). `python train.py` writes model.pt
and preprocess.json; `python predict.py --data new_file` uses them through the functions below.

    import inference
    model, meta, cfg = inference.load(".")
    labels = inference.predict_file(model, meta, cfg, "new.npz")
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch


def _build_model(pkg, cfg):
    """The network of `pkg`/model.py. The file is loaded by its path, under a name of its own: a plain
    `import model` gives the network of the package loaded before, or a model.py of the current
    folder (BUG-279). The same for a `zoo/` folder next to it (packages without a plain model.py)."""
    name = "model_" + hashlib.sha256(str(pkg).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, pkg / "model.py")
    module = importlib.util.module_from_spec(spec)
    others = {}
    if (pkg / "zoo").is_dir():
        others = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "zoo"}
    for n in others:
        del sys.modules[n]
    sys.modules[name] = module
    sys.path.insert(0, str(pkg))
    try:
        spec.loader.exec_module(module)
        return module.build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"])
    finally:
        sys.path.remove(str(pkg))
        if others:
            for n in [n for n in sys.modules if n.split(".")[0] == "zoo"]:
                del sys.modules[n]
            sys.modules.update(others)


def load(pkg_dir=".", device="cpu"):
    """(model in eval mode, preprocess.json, config.yaml) of a package trained with train.py. Several
    packages can be loaded in one Python; each gets the network of its own folder."""
    pkg = Path(pkg_dir).resolve()
    if not (pkg / "model.pt").exists():
        raise SystemExit(f"{pkg / 'model.pt'} not found: run `python train.py --data ...` first")
    cfg = json.loads((pkg / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((pkg / "preprocess.json").read_text(encoding="utf-8"))
    model = _build_model(pkg, cfg)
    model.load_state_dict(torch.load(pkg / "model.pt", map_location=device, weights_only=True))
    if (
        str(pkg) not in sys.path
    ):  # last: for hsi_data.py and the like, if this file is of another package
        sys.path.append(str(pkg))
    return model.to(device).eval(), meta, cfg


# ----------------------------------------------------------------------------- input


def _npz(path, key):
    try:
        z = np.load(path, allow_pickle=False)
        if hasattr(z, "files"):
            if key not in z.files:
                raise SystemExit(f"{path}: array {key!r} not found (has {z.files})")
            return np.asarray(z[key])
    except (ValueError, OSError, EOFError, zipfile.BadZipFile):
        pass  # not a file of numpy, or an array of Python objects
    raise SystemExit(f"{path}: need a .npz file with the array {key!r} (numbers or text), written "
                     "with numpy.savez")  # fmt: skip


def _numbers(path, key, dtype=None):
    """The array `key`, refused like in training when it is empty or holds NaN: a model answers such
    an input with some label, and nothing shows that it means nothing (BUG-090). `dtype` None: float32, or
    float64 for numbers float32 does not hold, to be centred before the cast as in training (BUG-137)."""
    a = _npz(path, key)
    if a.dtype.kind not in "biuf" or not a.size:
        raise SystemExit(f"{path}: {key!r} must hold numbers, got {a.dtype} of shape {a.shape}")
    if bad := int((~np.isfinite(a)).sum()):
        raise SystemExit(
            f"{path}: {key!r} has {bad} NaN or infinite value(s); clean the data first"
        )
    return a.astype(dtype or np.result_type(a.dtype, np.float32))


def _expect(ok, path, form, got):
    if not ok:
        raise SystemExit(f"{path}: the model was trained on {form}, got the shape {got}")


def prepare_input(meta, cfg, path, msi=None):
    """New data file -> model input, with the TRAINING statistics of preprocess.json.

    `msi`: the high-resolution multispectral image of a fusion package (the second input)."""
    pre, keys = meta["preprocess"], cfg.get("data", {})
    t = pre["type"]
    for file in filter(None, (path, msi)):
        if not Path(file).is_file():
            raise SystemExit(f"{file} not found")
    if msi and not (t == "hsi_sr" and pre.get("fusion")):
        raise SystemExit("--msi is only for fusion packages (trained with --task fusion)")
    if t == "table":
        try:
            from . import core
        except ImportError:
            import core  # type: ignore[no-redef]

        try:
            if pre.get("time_column"):
                try:
                    from . import tabular_time
                except ImportError:
                    import tabular_time  # type: ignore[no-redef]

                X = tabular_time.load_features_time(path, pre, core)
            else:
                X = core.load_features(path, pre["columns"], pre.get("target"))
        except ValueError as e:  # not a table: a binary file, an empty one, another encoding
            raise SystemExit(str(e) if str(path) in str(e) else f"{path}: {e}") from None
        if not len(X):
            raise SystemExit(f"{path} has a header and no rows")
        med, mu, sd = (np.asarray(pre[k], dtype=np.float32) for k in ("median", "mean", "std"))
        bad = np.isnan(X)
        X[bad] = np.take(med, np.nonzero(bad)[1])
        Z = ((X - mu) / sd).astype(np.float32)
        # columns that never changed in the training rows: nothing was learned from them, the network
        # saw a 0 (their divisor is core.LEFT_OUT; 1e-6 in a package made before 2.19.0)
        still = (sd > 1e11) | (sd == np.float32(1e-6))
        Z[:, still] = 0.0
        if (new := still & (np.abs(X - mu) > 1e-4 * (1 + np.abs(mu))).any(axis=0)).any():
            names = [str(pre["columns"][j]) for j in np.flatnonzero(new)[:20]]
            print(
                f"[note] left out, because they never changed in the training rows: {', '.join(names)}"
            )
        return torch.from_numpy(Z)
    if (
        t == "channels" and pre["layout"] == "forecast"
    ):  # the newest window: the forecast follows it
        s = _numbers(path, keys.get("x_key") or "series")
        s = s[:, None] if s.ndim == 1 else s
        L, n = pre["lookback"], len(pre["mean"])
        _expect(s.ndim == 2 and s.shape[1] == n, path, f"a series (T, {n})", s.shape)
        if len(s) < L:
            raise SystemExit(f"{path}: {len(s)} samples, the model looks back {L}")
        mu, sd = (np.asarray(pre[k], dtype=s.dtype) for k in ("mean", "std"))
        return torch.from_numpy(
            np.ascontiguousarray(((s[-L:] - mu) / sd).T[None], dtype=np.float32)
        )
    if t == "channels" and pre["layout"] == "points":  # sets (N, P, D), no transposition
        X = _numbers(path, keys.get("x_key") or "points")
        if X.ndim != 3 or X.shape[2] != len(pre["mean"]):
            raise SystemExit(f"points must be (N, P, {len(pre['mean'])}), got {X.shape}")
        mu, sd = (np.asarray(pre[k], dtype=X.dtype) for k in ("mean", "std"))
        return torch.from_numpy(np.ascontiguousarray((X - mu) / sd, dtype=np.float32))
    if t == "channels":
        raw = X = _numbers(path, keys.get("x_key") or "X")
        size = {"volume": "D, H, W", "image": "H, W"}.get(pre["layout"], "T")
        dims, n = size.count(",") + 3, len(pre["mean"])
        if X.ndim == dims - 1:  # one channel, without its axis
            X = X[..., None]
        _expect(X.ndim == dims and X.shape[-1] == n, path, f"samples (N, {size}, {n})"
                + (f" or (N, {size})" if n == 1 else ""), raw.shape)  # fmt: skip
        X = np.moveaxis(X, -1, 1)
        trained = list(keys.get("shape") or X.shape[1:])[1:]
        if list(X.shape[2:]) != trained:
            print(
                f"[note] the samples have the size {list(X.shape[2:])}, those of the training {trained}"
            )
        shape = [1, -1] + [1] * (X.ndim - 2)
        mu, sd = (np.asarray(pre[k], dtype=X.dtype).reshape(shape) for k in ("mean", "std"))
        return torch.from_numpy(np.ascontiguousarray((X - mu) / sd, dtype=np.float32))
    if t == "graph":
        Xn, A = _numbers(path, keys.get("x_key") or "X"), _numbers(path, "A")
        f = pre["features"]
        n = (keys.get("shape") or Xn.shape[1:])[0]  # the nodes of a graph
        _expect(Xn.ndim == 3 and Xn.shape[1] == n and A.shape == (len(Xn), n, n), path,
                f"node features (N, {n}, {f}) with A (N, {n}, {n})", f"{Xn.shape} with A {A.shape}")  # fmt: skip
        if Xn.shape[2] != f:
            raise SystemExit(f"node features have {Xn.shape[2]} columns, the model expects {f}")
        Xn = (Xn - np.asarray(pre["mean"], dtype=Xn.dtype)) / np.asarray(pre["std"], dtype=Xn.dtype)
        return torch.from_numpy(np.concatenate([Xn, A], axis=2).astype(np.float32))
    if t == "ids":
        ids = _numbers(path, keys.get("x_key") or "ids", np.int64)
        cards = pre["cards"]
        if ids.ndim != 2 or ids.shape[1] != len(cards) or (ids < 0).any():
            raise SystemExit(f"ids must be (N, {len(cards)}) non-negative integers")
        unseen = ids >= np.asarray(cards)
        if unseen.any():
            raise SystemExit(f"{int(unseen.sum())} id(s) above the training range {cards}: the model has no "
                             "embedding for them")  # fmt: skip
        return torch.from_numpy(ids)
    if t == "text":
        import array_data

        x = _npz(path, keys.get("x_key") or "text")
        if pre["mode"] == "char":
            _expect(x.dtype.kind in "US" and x.ndim == 1 and len(x), path, "an array of strings (N,)",
                    f"{x.shape} of {x.dtype}")  # fmt: skip
            return torch.from_numpy(array_data.encode_text(x, pre["vocab"], pre["max_len"]))
        _expect(x.dtype.kind in "iu" and x.ndim == 2 and len(x), path, "token ids (N, L)", x.shape)
        ids = x.astype(np.int64)[:, : pre["max_len"]]
        if ids.ndim != 2 or ids.shape[1] != pre["max_len"] or (ids < 0).any():
            raise SystemExit(f"token ids must be (N, {pre['max_len']}) non-negative integers")
        return torch.from_numpy(np.where(ids >= pre["n_vocab"], array_data.UNK, ids))
    if str(path).lower().endswith(".npy"):  # one array without a name (BUG-286)
        keys = {**keys, "cube_key": None}
    if t == "hsi":
        return _hsi_patches(meta, path, keys)
    if t == "hsi_sr":  # a LOW-resolution cube: in one piece, or in overlapping windows
        import hsi_sr_data

        try:
            cube = hsi_sr_data.load(path, keys.get("cube_key"))
            if len(cube) != 1:
                raise SystemExit(
                    f"{path}: give one low-resolution cube (H, W, bands), got {len(cube)}"
                )
            count = getattr(hsi_sr_data, "count_invalid", None)  # not in a package before 2.20.0
            if count and (bad := count(cube, pre)):
                print(f"[note] {path}: {bad} value(s) are outside the range of the measurements in the training "
                      "scene (fill, wrapped or saturated values): the output there means nothing")  # fmt: skip
            if pre.get("fusion"):
                if not msi:
                    raise SystemExit("this is a fusion package: give the high-resolution multispectral "
                                     "image with --msi")  # fmt: skip
                return hsi_sr_data.FusionTiles(cube[0], hsi_sr_data.load_msi(msi), pre)
            return hsi_sr_data.Tiles(cube[0], pre)
        except (ValueError, OSError) as e:
            raise SystemExit(str(e)) from None
    if t == "restoration":  # degraded images of any size, large ones in overlapping tiles
        import restoration_data

        try:
            return restoration_data.Images(restoration_data.read_input(path, keys, pre)[0], pre)
        except (ValueError, OSError) as e:
            raise SystemExit(str(e)) from None
    raise SystemExit(f"unknown preprocessing type {t!r}")


def _hsi_patches(meta, path, keys):
    """Every pixel of a new cube as a patch (the model labels the centre pixel); returns a store."""
    import hsi_data

    pre = meta["preprocess"]
    try:
        cube = hsi_data.load_scene(path, keys.get("cube_key"))
    except (ValueError, OSError) as e:  # NaN, another array, not a file of MATLAB or numpy
        raise SystemExit(f"{path}: {e}") from None
    mean, std, V, scale = (
        np.asarray(pre[k], dtype=np.float64) for k in ("mean", "std", "components", "scale")
    )
    if cube.shape[2] != len(mean):
        raise SystemExit(f"cube has {cube.shape[2]} bands, the model was trained on {len(mean)}")
    t = (((cube - mean) / std) @ V / scale).astype(np.float32)
    p = pre["patch"] // 2
    pad = torch.from_numpy(np.pad(t, ((p, p), (p, p), (0, 0)), mode="reflect"))
    h, w = cube.shape[:2]
    rows, cols = np.divmod(np.arange(h * w), w)
    store = hsi_data.PatchStore(pad, rows, cols, pre["patch"])
    store.map_shape = (h, w)
    return store


# ---------------------------------------------------------------------------- output


def diffusion_steps(meta, steps=None) -> int:
    """DDIM steps a diffusion package samples with: `steps`, else the number it was designed with."""
    import diffusion

    cfg = diffusion.settings(meta["diffusion"])
    if steps is None:
        return int(cfg["steps"])
    if not 1 <= int(steps) <= int(cfg["timesteps"]):
        raise SystemExit(
            f"--steps {steps}: the number of DDIM steps must be 1 to {cfg['timesteps']}"
        )
    return int(steps)


def restore(model, meta, X, device="cpu", seed=0, steps=None):
    """The restored images: whole when the network takes that size, else from overlapping windows of which
    the inner part counts, the rule of the validation and test scores (`X.restore`, hsi_sr_data.py)."""

    def run(windows):
        if meta.get("diffusion"):
            return sample_tiles(model, meta, windows.x, device, seed, steps, windows.batch)
        return torch.cat([model(xb.to(device)).float().cpu() for xb in windows.x.split(windows.batch)])  # fmt: skip

    try:
        return X.restore(run)
    except (RuntimeError, ValueError) as e:
        raise SystemExit(f"the model failed on its training size {tuple(X[0].shape)}: {e}") from e


def sample_tiles(model, meta, X, device="cpu", seed=0, steps=None, batch=16):
    """Super-resolved tiles of a diffusion package: DDIM sampling (dlnet/diffusion.py) conditioned
    on the bicubic-upsampled low-resolution tiles. The sampler has its own generator: the same
    weights, input, `steps` and `seed` give the same cube, whichever device runs them."""
    import diffusion

    cfg = diffusion.settings(meta["diffusion"])
    sched = diffusion.Schedule.from_config(cfg)
    gen = torch.Generator().manual_seed(int(seed))
    scale, outs = int(meta["preprocess"]["scale"]), []
    for i in range(0, len(X), batch):
        idx = torch.arange(i, min(i + batch, len(X)))
        xb = X[idx].to(device)
        cond = 2 * diffusion.upsample_condition(xb.float(), scale) - 1
        x = diffusion.ddim_sample(
            model, cond, sched, diffusion_steps(meta, steps), gen, **diffusion.sampler_args(cfg)
        )
        outs.append(((x.clamp(-1, 1) + 1) / 2).float().cpu())
    return torch.cat(outs)


@torch.no_grad()
def predict(model, meta, X, batch=1024, device="cpu", seed=0, steps=None):
    """Model input -> predictions in the units of the training labels.

    `seed` and `steps` are for diffusion packages (the DDIM sampler's generator and step count).

    classification: original class labels; regression: original target units; segmentation: a mask
    of original class values; reconstruction: images in the original intensity scale (N, C, H, W);
    hsi: a class map (H, W); hsi_sr: the super-resolved cube (H * scale, W * scale, bands);
    image_restoration: the restored images (N, H * scale, W * scale, C)."""
    task = meta["task"]
    if task in ("super_resolution", "restoration"):
        return restore(model, meta, X, device, seed, steps)
    outs = []
    for i in range(0, len(X), batch):
        idx = torch.arange(i, min(i + batch, len(X)))
        xb = X[idx] if hasattr(X, "map_shape") else X[i : i + batch]
        try:
            outs.append(model(xb.to(device)).float().cpu())
        except RuntimeError as e:  # most often samples of another size than in training
            raise SystemExit(
                f"the model failed on samples of the shape {tuple(xb.shape[1:])}: {e}"
            ) from e
    out = torch.cat(outs)
    if task == "regression":
        return out.squeeze(-1).numpy() * meta["y_std"] + meta["y_mean"]
    if task == "reconstruction":
        pre = meta["preprocess"]
        shape = [1, -1] + [1] * (out.dim() - 2)
        mu, sd = (torch.tensor(pre[k]).reshape(shape) for k in ("mean", "std"))
        return (out * sd + mu).numpy()
    if task == "anomaly":  # reconstruction error per sample, in standardised units: higher = odder
        return ((out - X.float().cpu()) ** 2).flatten(1).mean(1).numpy()
    if task == "multilabel":  # one 0/1 column per label
        return (out > 0).numpy().astype(np.int64)
    classes = np.asarray(meta["classes"])
    pred = classes[out.argmax(1).numpy()]
    return pred.reshape(X.map_shape) if hasattr(X, "map_shape") else pred


def predict_file(model, meta, cfg, path, device="cpu", msi=None, seed=0, steps=None):
    return predict(model, meta, prepare_input(meta, cfg, path, msi), device=device, seed=seed,
                   steps=steps)  # fmt: skip


# ---------------------------------------------------------------------------- export


def _graph(model, sample):
    """The network as a torch.export graph for any number of samples, checked against the network with
    1 sample and with one more than the example. A network that cannot be exported that way (its
    code fixes the batch size) gets a graph for the number of samples of `sample`, and that is said."""
    two = sample if len(sample) > 1 else torch.cat([sample, sample])  # a size of 1 would be fixed
    try:
        batch = torch.export.Dim("batch")
        prog = torch.export.export(model, (two,), dynamic_shapes=({0: batch},))
        graph = prog.module()
        with torch.no_grad():
            for x in (two[:1], torch.cat([two, two[:1]])):
                torch.testing.assert_close(graph(x), model(x), rtol=1e-3, atol=1e-4)
        return prog
    except Exception as e:  # noqa: BLE001 - torch.export has many ways to refuse a network
        print(f"[note] the exported graph takes exactly {len(sample)} sample(s) at a time: this network "
              f"cannot be exported for any number ({type(e).__name__})")  # fmt: skip
        return torch.export.export(model, (sample,))


def export(model, sample, path):
    """Save a deployable graph of the model: .pt2 (torch.export, no extra package), .ts (TorchScript trace) or .onnx
    (needs `pip install onnx onnxscript`). `sample` = a model input batch (e.g. 2 rows)."""
    path = Path(path)
    # A slice of the data set shares its storage, and torch.export.save writes the whole storage of
    # the example input: a 73k-parameter CIFAR model became a 74 MB .pt2 (agent.md 9.10).
    sample = sample.detach().clone()
    if path.suffix == ".onnx":
        try:
            torch.onnx.export(_graph(model, sample), (), str(path), dynamo=True)
        except ImportError as e:
            raise SystemExit(f"ONNX export needs `pip install onnx onnxscript` ({e})") from None
        return path
    if path.suffix in (".ts", ".torchscript"):
        if not hasattr(torch.jit, "trace"):
            raise SystemExit(
                f"torch {torch.__version__} has no TorchScript (removed in 2.16): export to .pt2 "
                "(torch.export) or .onnx instead, or install torch < 2.16"
            )
        with torch.no_grad():
            torch.jit.trace(model, (sample,)).save(str(path))
        return path
    torch.export.save(_graph(model, sample), str(path))
    return path
