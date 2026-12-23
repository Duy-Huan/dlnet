"""Numerical cross-check of dlnet/diffusion.py and the diffusion ops against the original formulas and code.

    git clone https://github.com/ermongroup/ddim /tmp/ddim && git -C /tmp/ddim checkout e8df66c   # MIT
    git clone https://github.com/facebookresearch/DiT /tmp/DiT && git -C /tmp/DiT checkout ed81ce2  # CC-BY-NC
    pip install --no-deps timm            # the DiT block imports timm's Attention and Mlp
    python scripts/verify_diffusion.py --ddim /tmp/ddim --dit /tmp/DiT

What is compared, and the tolerance of each (float64 unless noted):
  schedule, q_sample, posterior mean / variance   the closed forms of DDPM (arXiv:2006.11239 eq. 4, 6, 7)
                                                  written independently of the implementation; 1e-12
  DDIM sampler                                    `generalized_steps` of ermongroup/ddim (MIT), unchanged
                                                  (its hard-coded `.to('cuda')` is redirected to the CPU),
                                                  same network, same x_T, 1, 10, 20 and 50 steps, eta 0 and 1
                                                  (same random stream); float32, 1e-5 relative
  EMA                                             `EMAHelper` of ermongroup/ddim, mu = 0.999 once the ramp
                                                  is over; 1e-6
  DiT block, final layer, positional embedding    `DiTBlock`, `FinalLayer` and `get_2d_sincos_pos_embed`
                                                  of facebookresearch/DiT (CC-BY-NC: run here, never
                                                  copied into DLNet), weights copied by name; float32, 1e-5
Not cross-checked (no runnable licensed original): the sinusoidal time embedding and the residual / attention
blocks of the DDPM U-Net (hojonathanho/diffusion is TensorFlow and has no licence file; the closed form of the
embedding is tested in tests/test_zoo_diffusion.py), the SR3 gamma sampling and loss (no official code), the
EMA decay ramp.
"""

from __future__ import annotations

import argparse
import importlib.abc
import importlib.util
import sys
import types
from typing import ClassVar

import numpy as np
import torch
from _verify_common import load, report
from torch import nn

from dlnet import diffusion
from dlnet.zoo import ops_diffusion as D


def schedule_and_posterior() -> bool:
    ok = True
    s = diffusion.Schedule.from_config({})
    b = np.linspace(1e-4, 0.02, 1000, dtype=np.float64)  # DDPM sec. 4
    ok &= report(
        "betas (linear 1e-4 .. 0.02, T = 1000)", torch.tensor(b), torch.tensor(s.betas), 1e-12
    )
    ok &= report(
        "gamma = cumprod(1 - beta)", torch.tensor(np.cumprod(1 - b)), torch.tensor(s.gammas), 1e-12
    )
    g = torch.Generator().manual_seed(0)
    x0, xt = (
        torch.randn(4, 3, 5, 5, generator=g).double(),
        torch.randn(4, 3, 5, 5, generator=g).double(),
    )
    noise = torch.randn(4, 3, 5, 5, generator=g).double()
    t = torch.tensor([1, 50, 500, 999])
    gam = torch.tensor(np.cumprod(1 - b))[t].reshape(-1, 1, 1, 1)
    ok &= report(
        "q_sample (eq. 4)",
        gam.sqrt() * x0 + (1 - gam).sqrt() * noise,
        s.q_sample(x0, t, noise),
        1e-12,
    )
    a, bt, gp = (
        torch.tensor(v)[t].reshape(-1, 1, 1, 1)
        for v in (1 - b, b, np.append(1.0, np.cumprod(1 - b)[:-1]))
    )
    prec = a / bt + 1.0 / (1.0 - gp)  # product of two Gaussians: precision and mean
    mean = (a.sqrt() * xt / bt + gp.sqrt() * x0 / (1.0 - gp)) / prec
    m, v, _ = s.q_posterior(x0, xt, t)
    ok &= report("posterior mean (eq. 7)", mean, m, 1e-10)
    ok &= report("posterior variance (eq. 7)", (1.0 / prec).expand_as(m), v.expand_as(m), 1e-10)
    return bool(ok)


def ddim(repo: str) -> bool:
    sys.path.insert(0, repo)
    real_to = torch.Tensor.to
    torch.Tensor.to = lambda self, *a, **k: real_to(
        self, *[("cpu" if x == "cuda" else x) for x in a], **k
    )
    try:
        from functions.denoising import generalized_steps
    finally:
        pass
    sched = diffusion.Schedule.from_config({})
    betas = torch.from_numpy(sched.betas).float()
    torch.manual_seed(1)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.Tanh(), nn.Conv2d(8, 3, 3, padding=1)
    ).eval()
    ok = True
    try:
        for steps in (1, 10, 20, 50):
            for eta in (0.0, 1.0):
                torch.manual_seed(7)
                x_T = torch.randn(2, 3, 6, 6)
                ref = generalized_steps(
                    x_T.clone(), diffusion.tau(1000, steps), lambda x, t: net(x), betas, eta=eta
                )[0][-1]
                g = torch.Generator().manual_seed(
                    7
                )  # the same stream: x_T first, then the noise of every step
                with torch.no_grad():
                    out = diffusion.ddim_sample(
                        lambda p: net(p[:, :3]),
                        torch.zeros(2, 3, 6, 6),
                        sched,
                        steps,
                        g,
                        eta,
                        prediction="eps",
                        clip=False,
                    )
                ok &= report(
                    f"DDIM {steps:>2} steps, eta {eta:g} vs ermongroup/ddim", ref, out, 1e-5
                )
    finally:
        torch.Tensor.to = real_to
    # the official sequence `range(0, T, T // S)` is ours when S divides T
    ok &= diffusion.tau(1000, 20) == list(range(0, 1000, 1000 // 20))
    print(f"{'sequence tau = range(0, T, T // S) for S | T':<52} {'OK' if ok else 'MISMATCH'}")
    from models.ema import EMAHelper

    lin = nn.Linear(4, 3)
    off, mine = EMAHelper(mu=0.999), diffusion.EMA(lin, 0.999)
    mine.n = (
        10**6
    )  # the ramp min(mu, (1 + n) / (10 + n)) is over: the plain EMA of the official helper
    off.register(lin)
    for _ in range(5):
        with torch.no_grad():
            lin.weight.add_(torch.randn_like(lin.weight))
        off.update(lin)
        mine.update(lin)
    return bool(
        ok
        & report("EMA vs EMAHelper (mu = 0.999)", off.shadow["weight"], mine.shadow["weight"], 1e-6)
    )


class _Dummy(type):
    """A class whose every attribute is a string (`InterpolationMode.NEAREST`)."""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return name


class _Anything(types.ModuleType):
    """A module whose every attribute is a dummy class (stands in for torchvision's)."""

    __path__: ClassVar[list] = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Dummy(name, (nn.Module,), {})


class _TorchvisionStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name == "torchvision" or name.startswith("torchvision."):
            return importlib.util.spec_from_loader(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Anything(spec.name)

    def exec_module(self, module):
        return None


def dit(repo: str) -> bool:
    sys.path.insert(0, repo)
    try:
        import torchvision  # noqa: F401
    except (
        ImportError
    ):  # timm imports torchvision at start-up; its Attention and Mlp use none of it
        sys.meta_path.insert(0, _TorchvisionStub())
    ref = load(f"{repo}/models.py", "dit_models")
    ok = True
    torch.manual_seed(0)
    for c, heads, ratio in ((32, 4, 4.0), (48, 6, 2.0)):
        a = ref.DiTBlock(c, heads, ratio).eval()
        b = D.DiTCore(c, c, heads, ratio).eval()
        with torch.no_grad():
            for p in a.parameters():
                p.copy_(torch.randn_like(p) * 0.2)  # no zero start: every path is exercised
        b.load_state_dict(a.state_dict(), strict=True)  # same names, same shapes
        x, e = torch.randn(2, 16, c), torch.randn(2, c)
        with torch.no_grad():
            ok &= report(
                f"DiT block, hidden {c}, {heads} heads, mlp x{ratio:g}", a(x, e), b(x, e), 1e-5
            )
    c, p = 24, 2
    fa = ref.FinalLayer(c, p, c).eval()
    fb = D.Unpatchify(c, c, p).eval()
    with torch.no_grad():
        for q in fa.parameters():
            q.copy_(torch.randn_like(q) * 0.2)
        fb.adaLN_modulation.load_state_dict(fa.adaLN_modulation.state_dict())
        # DiT lays the p x p x C outputs of a token out as (p, q, c); ours as (c, p, q) for the pixel shuffle
        perm = torch.arange(p * p * c).reshape(p * p, c).T.reshape(-1)
        fb.linear.weight.copy_(fa.linear.weight[perm])
        fb.linear.bias.copy_(fa.linear.bias[perm])
        x, e = torch.randn(2, c, 3, 3), torch.randn(2, c)
        tok = fa(x.flatten(2).transpose(1, 2), e)  # (2, 9, p * p * c)
        want = (
            tok.reshape(2, 3, 3, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(2, c, 3 * p, 3 * p)
        )  # DiT unpatchify
        got = fb(D._join(x, e))
        ok &= report("DiT final layer + unpatchify", want, got, 1e-5)
    pos = ref.get_2d_sincos_pos_embed(24, 4)  # (16, 24)
    mine = D.sincos_2d(24, 4, 4)[0].flatten(1).T
    ok &= report("2-D sine-cosine positional embedding", torch.from_numpy(pos).float(), mine, 1e-6)
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ddim", help="checkout of ermongroup/ddim")
    ap.add_argument("--dit", help="checkout of facebookresearch/DiT")
    a = ap.parse_args(argv)
    ok = schedule_and_posterior()
    if a.ddim:
        ok &= ddim(a.ddim)
    else:
        print("DDIM sampler, EMA: not cross-checked (give --ddim)")
    if a.dit:
        ok &= dit(a.dit)
    else:
        print("DiT block, final layer, positional embedding: not cross-checked (give --dit)")
    print("ALL OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
