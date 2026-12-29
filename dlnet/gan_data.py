"""Data and training of `dlnet gan`; copied into its packages (torch + numpy only)."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

MIN_IMAGES = 10  # 6 to train, 2 to validate, 2 to test: MMD^2 compares pairs inside each sample


def load(path, key=None, seed=0):
    """Images X (N, H, W[, C]) of a .npz, scaled to [-1, 1] and split 60/20/20."""
    key = key or "X"
    try:
        z = np.load(path)
    except ValueError:  # no NumPy file at all
        z = None
    if key not in getattr(z, "files", ()):
        raise SystemExit(f"{path}: need a .npz file with the array {key!r}")
    X = np.asarray(z[key])
    if X.dtype.kind == "c":
        raise ValueError(
            f"the array {key!r} holds complex numbers: save the real part or two channels"
        )
    # float64 until it is scaled: float32 would round a small signal on a high level away
    X = X.astype(np.result_type(X.dtype, np.float32) if X.dtype.kind in "biuf" else np.float32)
    if X.ndim == 3:
        X = X[..., None]
    if X.ndim != 4:
        raise SystemExit(f"image data must be (N, H, W) or (N, H, W, C), got {X.shape}")
    if len(X) < MIN_IMAGES:
        raise ValueError(f"too few images ({len(X)}): at least {MIN_IMAGES} for a 60/20/20 split")
    if not np.isfinite(X).all():
        raise ValueError(
            f"the array {key!r} has NaN or infinite values: repair or drop those images"
        )
    perm = np.random.default_rng(seed).permutation(len(X))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    # contiguous: a transposed view made torch 2.15 crash in the backward pass of convolutions
    X = np.ascontiguousarray(X.transpose(0, 3, 1, 2))
    lo, hi = float(X[perm[:a]].min()), float(X[perm[:a]].max())
    X = (2 * (X - lo) / max(hi - lo, 1e-9) - 1).astype(np.float32)
    t = torch.from_numpy
    return {"train": t(X[perm[:a]]), "val": t(X[perm[a:b]]), "test": t(X[perm[b:]])}


def mmd2(x: torch.Tensor, y: torch.Tensor) -> float:
    """Unbiased MMD^2 between two samples of flattened images, mixture of three Gaussian kernels."""
    x, y = x.flatten(1).double(), y.flatten(1).double()
    n, m = len(x), len(y)
    z = torch.cat([x, y])
    d2 = torch.cdist(z, z).square()
    med = d2[~torch.eye(len(z), dtype=torch.bool)].median().clamp_min(1e-9)
    k = torch.stack([torch.exp(-d2 / (s * med)) for s in (0.5, 1.0, 2.0)]).sum(0)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return float(
        (kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
        + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
        - 2 * kxy.mean()
    )


def train_gan(G, D, Xtr, Xva, zdim, epochs, batch=64, lr=2e-4, seed=0, deadline=None, n_eval=400):
    """Standard GAN training. G ends with the weights of its best epoch (lowest validation MMD^2);
    returns them (`state`) with their score (`best_mmd`) and the score of every epoch (`curve`).
    A batch larger than the training set is cut to it, or no step would be made."""
    torch.manual_seed(seed)
    opt_g = torch.optim.Adam(G.parameters(), lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr, betas=(0.5, 0.999))
    bce, val, batch = nn.BCEWithLogitsLoss(), Xva[:n_eval], min(batch, len(Xtr))
    best, best_state, curve = float("inf"), None, []
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        G.train()
        D.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr) - batch + 1, batch):
            real = Xtr[perm[i : i + batch]]
            fake = G(torch.randn(batch, zdim))
            loss_d = bce(D(real).squeeze(1), torch.ones(batch)) + bce(
                D(fake.detach()).squeeze(1), torch.zeros(batch)
            )
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
            loss_g = bce(D(fake).squeeze(1), torch.ones(batch))  # non-saturating generator loss
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
        G.eval()
        with torch.no_grad():
            score = mmd2(G(torch.randn(len(val), zdim)), val)
        curve.append(score)
        if best_state is None or score < best:
            best = score if np.isfinite(score) else best  # a diverged first epoch is no best one
            best_state = {k: v.clone() for k, v in G.state_dict().items()}
        if deadline is not None and time.time() > deadline:
            break
    best_state = best_state or dict(G.state_dict())  # no epoch at all
    G.load_state_dict(best_state)
    return {"best_mmd": best, "state": best_state, "curve": curve}
