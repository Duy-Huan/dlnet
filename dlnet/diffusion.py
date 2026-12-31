"""Conditional diffusion for hyperspectral super-resolution: SR3-style training, DDIM sampling.

Copied into every exported `hsi_sr` package (needs torch, numpy only). Every formula below is taken
from the paper (and, where the code is licensed, the official code); "not cross-checked" marks what
is not:

  schedule      beta_t linear from 1e-4 to 0.02 over T = 1000 steps (DDPM, Ho et al. 2020,
                arXiv:2006.11239 sec. 4 and appendix B), `get_beta_schedule` of hojonathanho/diffusion
                (no licence file: read, not copied). gamma_t = prod(1 - beta_i) is SR3's name for
                DDPM's alpha-bar (Saharia et al. 2021, arXiv:2104.07636 eq. 3).
  forward       q(y_t | y_0) = N(sqrt(gamma_t) y_0, (1 - gamma_t) I): DDPM eq. 4, SR3 eq. 3 and 5.
  posterior     q(y_{t-1} | y_t, y_0): DDPM eq. 6-7, SR3 eq. 4 (`q_posterior`).
  training      SR3 algorithm 1: t ~ U{1..T}, gamma ~ U(gamma_t, gamma_{t-1}) (sec. 2.4), the network
                gets the scalar gamma (not t), loss ||eps - f(x, sqrt(gamma) y_0 + sqrt(1-gamma) eps,
                gamma)||_p with p in {1, 2} (eq. 6; SR3 found L1 slightly better, appendix ablation).
  condition     the low-resolution cube, bicubically upsampled to the target size, is concatenated
                with the noisy target along the channel axis (SR3 sec. 2.4, figure A.1).
  sampler       DDIM (Song, Meng, Ermon, ICLR 2021, arXiv:2010.02502) eq. 12 with sigma_t = eta *
                sqrt((1 - a_prev)/(1 - a_t)) * sqrt(1 - a_t/a_prev) (eq. 16); eta = 0 is the
                deterministic sampler. Sub-sequence tau_i = floor(i T / S): the official code
                (ermongroup/ddim, MIT, `generalized_steps`) uses `range(0, T, T // S)`, which is the
                same sequence when S divides T and has more than S entries when it does not; the
                floor form always has exactly S (the paper's linear tau, appendix C.1).
  EMA           shadow = mu * shadow + (1 - mu) * weights after every step (ermongroup/ddim
                `EMAHelper`). DDPM used decay 0.9999 over 800k steps; with a few thousand steps that
                decay never leaves the initial weights, so the default is 0.999 and the decay ramps
                up as min(mu, (1 + n) / (10 + n)) (TensorFlow `ExponentialMovingAverage` with
                `num_updates`): not cross-checked against the DDPM training code.
  data range    cubes are scaled linearly to [-1, 1] (DDPM sec. 3.3); a sample is clamped back to the
                data range before the metrics (DDPM `clip_denoised`).

Randomness: training draws t, gamma and the noise from one CPU generator that lives in the trainer
(and in its checkpoint); the sampler takes its own generator, so the same weights and the same seed
give the same cube on every device.
"""

from __future__ import annotations

import contextlib
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:  # inside the dlnet package
    from . import core as _core
    from .clock import mode as _mode
    from .clock import spend as _spend
except ImportError:  # pragma: no cover - an exported package (tested in a subprocess)
    import core as _core  # type: ignore[no-redef]

    def _spend(n: float) -> None:
        return None

    def _mode() -> str:
        return "time"


DEFAULTS = {
    "timesteps": 1000,
    "beta_start": 1e-4,
    "beta_end": 0.02,
    "schedule": "linear",
    "steps": 20,  # DDIM sampling steps
    "eta": 0.0,  # 0: deterministic DDIM
    "loss": "l1",  # SR3 eq. 6, p = 1
    # What the network outputs. "eps": the noise (DDPM / SR3 as published). "x0": the clean cube
    # (x-prediction: Salimans & Ho 2022, arXiv:2202.00512 sec. 4; Li & He 2025, arXiv:2511.13720).
    # "x0_res": the clean cube minus the upsampled condition, i.e. the network output is added to
    # the condition (the residual of SRDiff, Li et al. 2021, arXiv:2104.14951, but only added to
    # the network output: SRDiff diffuses the residual itself, here the diffusion state stays the
    # cube). The default: noise prediction needs `bands` outputs of full rank per pixel and, with
    # no clipping, the first DDIM step multiplies its error by 1 / sqrt(gamma_T) (about 100).
    "prediction": "x0_res",
    "clip": True,  # clip the predicted x0 to [-1, 1] at every sampling step (DDPM, SR3 samplers)
    "ema": 0.999,
    "sample_seed": 0,
}
PREDICTIONS = ("x0_res", "x0", "eps")
HEAD_START = 1e-2  # scale of the output head at the start of x0_res training
EVAL_BATCH = 16  # validation tiles sampled together


def settings(d: dict | None) -> dict:
    """The diffusion block of a config with every default filled in."""
    out = {**DEFAULTS, **(d or {})}
    if int(out["steps"]) < 1 or int(out["steps"]) > int(out["timesteps"]):
        raise ValueError(f"diffusion steps must be in [1, {out['timesteps']}], got {out['steps']}")
    if out["loss"] not in ("l1", "l2"):
        raise ValueError(f"diffusion loss must be l1 or l2, got {out['loss']!r}")
    if out["prediction"] not in PREDICTIONS:
        raise ValueError(
            f"diffusion prediction must be one of {PREDICTIONS}, got {out['prediction']!r}"
        )
    return out


def beta_schedule(kind: str, timesteps: int, beta_start: float, beta_end: float) -> np.ndarray:
    """`get_beta_schedule` of the official DDPM / DDIM code: linear, quad (float64)."""
    if kind == "linear":
        return np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    if kind == "quad":
        return np.linspace(beta_start**0.5, beta_end**0.5, timesteps, dtype=np.float64) ** 2
    raise ValueError(f"unknown beta schedule {kind!r}: linear or quad")


class Schedule:
    """The constants of a diffusion with T steps, in float64; index t = 0 is DDPM's step 1."""

    def __init__(self, betas: np.ndarray):
        betas = np.asarray(betas, dtype=np.float64)
        if betas.ndim != 1 or not ((betas > 0) & (betas <= 1)).all():
            raise ValueError("betas must be a 1-D array with values in (0, 1]")
        self.T = int(betas.shape[0])
        self.betas = betas
        self.alphas = 1.0 - betas
        self.gammas = np.cumprod(self.alphas)  # gamma_t = prod alpha_i (DDPM alpha-bar)
        self.gammas_prev = np.append(1.0, self.gammas[:-1])
        # posterior q(y_{t-1} | y_t, y_0), DDPM eq. 7 / SR3 eq. 4
        self.post_var = betas * (1.0 - self.gammas_prev) / (1.0 - self.gammas)
        self.post_logvar = np.log(np.append(self.post_var[1], self.post_var[1:]))  # clipped at 0
        self.post_coef1 = betas * np.sqrt(self.gammas_prev) / (1.0 - self.gammas)
        self.post_coef2 = (1.0 - self.gammas_prev) * np.sqrt(self.alphas) / (1.0 - self.gammas)

    @classmethod
    def from_config(cls, d: dict) -> Schedule:
        s = settings(d)
        return cls(
            beta_schedule(s["schedule"], int(s["timesteps"]), s["beta_start"], s["beta_end"])
        )

    @staticmethod
    def _at(table: np.ndarray, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        v = torch.from_numpy(table).to(like.device)[t.to(like.device)].to(like.dtype)
        return v.reshape(-1, *([1] * (like.dim() - 1)))

    def q_sample(self, x0, t, noise):
        """y_t = sqrt(gamma_t) y_0 + sqrt(1 - gamma_t) eps at the integer step t (DDPM eq. 4)."""
        return (
            self._at(np.sqrt(self.gammas), t, x0) * x0
            + self._at(np.sqrt(1.0 - self.gammas), t, x0) * noise
        )

    def q_posterior(self, x0, xt, t):
        """Mean, variance and clipped log-variance of q(y_{t-1} | y_t, y_0)."""
        mean = self._at(self.post_coef1, t, xt) * x0 + self._at(self.post_coef2, t, xt) * xt
        return mean, self._at(self.post_var, t, xt), self._at(self.post_logvar, t, xt)

    def sample_gamma(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """gamma ~ p(gamma) = sum_t 1/T U(gamma_t, gamma_{t-1}) (SR3 sec. 2.4): t uniform, then
        gamma uniform between the two neighbouring cumulative products. (n,) float32 on the CPU."""
        t = torch.randint(0, self.T, (n,), generator=generator)
        u = torch.rand(n, generator=generator, dtype=torch.float64)
        lo, hi = torch.from_numpy(self.gammas)[t], torch.from_numpy(self.gammas_prev)[t]
        return (lo + (hi - lo) * u).float()


def tau(timesteps: int, steps: int) -> list[int]:
    """The DDIM sub-sequence: tau_i = floor(i T / S), i = 0 .. S - 1 (exactly S steps)."""
    if not 1 <= steps <= timesteps:
        raise ValueError(f"steps must be in [1, {timesteps}], got {steps}")
    return [int(i * timesteps / steps) for i in range(steps)]


def pack(xt: torch.Tensor, cond: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """The network input [y_t | upsampled condition | gamma]: 2 bands + 1 channels."""
    g = gamma.to(xt).reshape(-1, 1, 1, 1).expand(-1, 1, *xt.shape[-2:])
    return torch.cat([xt, cond, g], dim=1)


def upsample_condition(lr: torch.Tensor, scale: int) -> torch.Tensor:
    """Bicubic upsampling of the low-resolution cube to the target grid (SR3 sec. 2.4)."""
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)


def ddim_step(x, eps, g: float, g_next: float, eta: float = 0.0, noise=None):
    """One DDIM update from gamma = g to g_next (DDIM eq. 12 with sigma of eq. 16):
    x_prev = sqrt(g_next) x0_pred + sqrt(1 - g_next - sigma^2) eps + sigma z, where
    x0_pred = (x - sqrt(1 - g) eps) / sqrt(g). Official code: `generalized_steps`, ermongroup/ddim."""
    x0 = (x - math.sqrt(1.0 - g) * eps) / math.sqrt(g)
    sigma = eta * math.sqrt((1.0 - g / g_next) * (1.0 - g_next) / (1.0 - g))
    out = math.sqrt(g_next) * x0 + math.sqrt(max(1.0 - g_next - sigma**2, 0.0)) * eps
    return out if noise is None else out + sigma * noise


def target_of(x0, noise, cond, prediction: str):
    """What the network is trained to output (the L1 / L2 loss target) for `prediction`."""
    if prediction == "eps":
        return noise
    return x0 - cond if prediction == "x0_res" else x0


def x0_of(out, x, cond, g: float, prediction: str):
    """The clean cube a network output stands for, at noise level gamma = g. The one place that
    converts: training targets (`target_of`), validation, the exported package and `predict.py`
    all go through the sampler that calls it. eps: x0 = (x - sqrt(1 - g) eps) / sqrt(g)."""
    if prediction == "eps":
        return (x - math.sqrt(1.0 - g) * out) / math.sqrt(g)
    return out + cond if prediction == "x0_res" else out


def sampler_args(cfg: dict) -> dict:
    """The sampler keywords of a diffusion block of a config (`ddim_sample(..., **sampler_args)`)."""
    s = settings(cfg)
    return {"eta": s["eta"], "prediction": s["prediction"], "clip": bool(s["clip"])}


@torch.no_grad()
def ddim_sample(
    model, cond, sched: Schedule, steps: int, generator, eta: float = 0.0,
    prediction: str = "x0_res", clip: bool = True,
):  # fmt: skip
    """Deterministic DDIM sampling (eta = 0) of y_0 given the upsampled condition `cond` in [-1, 1].

    `model(packed)` returns what `prediction` says. With `clip` the predicted x0 is clipped to
    [-1, 1] and eps is recomputed from it before the DDIM step (the DDPM and SR3 samplers clip x0
    in the same way). `prediction="eps", clip=False` is the plain DDIM of ermongroup/ddim
    (`generalized_steps`), which scripts/verify_diffusion.py compares with. The sampler draws y_T
    and (for eta > 0) the per-step noise from `generator` (a CPU generator)."""
    if prediction not in PREDICTIONS:
        raise ValueError(f"prediction must be one of {PREDICTIONS}, got {prediction!r}")
    seq = tau(sched.T, steps)
    n, dev = cond.shape[0], cond.device
    x = torch.randn(cond.shape, generator=generator).to(dev, cond.dtype)
    for i, j in zip(reversed(seq), reversed([-1, *seq[:-1]]), strict=True):
        g = float(sched.gammas[i])
        g_next = float(sched.gammas[j]) if j >= 0 else 1.0  # step -1 is the data: gamma = 1
        out = model(pack(x, cond, torch.full((n,), g))).float()
        if prediction == "eps" and not clip:
            eps = out
        else:
            x0 = x0_of(out, x, cond, g, prediction)
            if clip:
                x0 = x0.clamp(-1.0, 1.0)
            eps = (x - math.sqrt(g) * x0) / math.sqrt(1.0 - g)
        noise = torch.randn(x.shape, generator=generator).to(dev, x.dtype) if eta else None
        x = ddim_step(x, eps, g, g_next, eta, noise)
    return x


class EMA:
    """Exponential moving average of the parameters (see the module docstring)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.n = float(decay), 0
        self.shadow = {
            k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        self.n += 1
        mu = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in self.shadow:
                    self.shadow[k].mul_(mu).add_(p.detach(), alpha=1.0 - mu)

    def state_dict(self) -> dict:
        return {"n": self.n, "decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, s: dict) -> None:
        self.n, self.decay = int(s["n"]), float(s["decay"])
        self.shadow = {k: v.clone() for k, v in s["shadow"].items()}

    @contextlib.contextmanager
    def applied(self, model: nn.Module):
        """The averaged weights inside the block, the training weights back afterwards."""
        saved = {k: p.detach().clone() for k, p in model.named_parameters() if k in self.shadow}
        self._copy(model, self.shadow)
        try:
            yield model
        finally:
            self._copy(model, saved)

    @staticmethod
    def _copy(model, values) -> None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in values:
                    p.copy_(values[k].to(p.device))


def start_at_condition(model: nn.Module, diffusion: dict | None = None) -> None:
    """Make a FRESH model's output start near 0, so that with `prediction: x0_res` the first
    sample is the bicubic cube. Scales the head by HEAD_START (not to exactly 0: DiT's final layer
    and the U-Net blocks already start at zero, and two zero layers in a row pass no gradient to
    each other, the model would not move). Call it only where a model is made for training, never
    on trained weights (`make_trainer(..., fresh=True)`, `train_full`, the search)."""
    if settings(diffusion)["prediction"] != "x0_res":
        return
    head = getattr(model, "head", None)
    for p in head.parameters() if head is not None else ():
        with torch.no_grad():
            p.mul_(HEAD_START)
            if p.dim() == 1:
                p.zero_()


class DiffusionTrainer(_core.Trainer):
    """`core.Trainer` for a conditional diffusion model of a super-resolution split.

    data["Xtr"] holds the low-resolution tiles and data["ytr"] the high-resolution ones, as for a
    regression network; the training loss is SR3's noise prediction and `evaluate` returns the
    metrics of the DDIM sample (with the averaged weights), so the validation score is the quality
    of the cube the user would get, not of the one-step noise loss."""

    def __init__(self, model, data, diffusion=None, **kw):
        super().__init__(model, data, **kw)
        if data.get("info", {}).get("task", "super_resolution") != "super_resolution":
            raise ValueError("diffusion supports the super-resolution task only")
        self.dcfg = settings(diffusion)
        self.sched = Schedule.from_config(self.dcfg)
        self.ema = EMA(model, self.dcfg["ema"])
        self.scale = int(data["scale"])
        self.last_eval_seconds = 0.0
        self.side = None  # the windows of a region that the network takes (hsi_sr_data.restore)
        if self.dcfg["loss"] == "l2":
            self.loss_fn = nn.MSELoss()
        self.steps = int(self.dcfg["steps"])

    # ---------------------------------------------------------------- training

    def _targets(self, xb, yb):
        """(upsampled condition, target) scaled to [-1, 1]."""
        return 2 * upsample_condition(xb.float(), self.scale) - 1, 2 * yb.float() - 1

    def _batch_loss(self, xb, yb):
        cond, x0 = self._targets(xb, yb)
        gamma = self.sched.sample_gamma(len(x0), self.gen)
        noise = torch.randn(x0.shape, generator=self.gen).to(x0.device)
        g = gamma.to(x0.device).reshape(-1, 1, 1, 1)
        xt = g.sqrt() * x0 + (1.0 - g).sqrt() * noise
        out = self.model(pack(xt, cond, gamma))
        return self.loss_fn(out.float(), target_of(x0, noise, cond, self.dcfg["prediction"]))

    def _after_step(self):
        self.ema.update(self.model)

    def snapshot(self) -> dict:
        """The weights a checkpoint keeps: the averaged ones (what `evaluate` samples with)."""
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        state.update({k: v.clone() for k, v in self.ema.shadow.items()})
        return state

    def restore(self, state: dict) -> None:
        """Load a `snapshot()`: the averaged weights become the model's and the EMA's."""
        super().restore(state)
        self.ema.shadow = {k: state[k].clone() for k in self.ema.shadow}

    # ------------------------------------------------------------- evaluation

    def eval_due(self, epoch: int, epochs: int) -> bool:
        """Sampling a whole validation split is `steps` forwards per tile: do it about five times
        per run (and after the last epoch), not after every epoch."""
        every = max(1, epochs // 5)
        return epoch == epochs or epoch % every == 0

    def eval_cost(self, split: str = "va") -> float:
        """Seconds (or work units) of one evaluation: `steps` forward passes over the split, or over the
        windows in which its regions go through the network."""
        if _mode() == "work":
            n = self._tiles(split)
            return (
                self.steps * n / (3.0 * max(len(self.data["Xtr"]), 1))
            )  # a forward is ~1/3 of a step
        if not self.last_eval_seconds:
            self.last_eval_seconds = self.steps * self._probe_pass(split)
        return self.last_eval_seconds

    def _tiles(self, split: str) -> float:
        """How many training tiles one evaluation of `split` is worth."""
        region = self.data.get("whole", {}).get(split)
        if region is None:
            return len(self.data["X" + split])
        if self.side is None:  # the network decides between one piece and windows: ask it once
            self._probe_pass(split)
        return region.work(self.side)

    def _forward_once(self, X, step: int) -> torch.Tensor:
        """One forward pass over the low-resolution inputs `X`, as every step of the sampler makes."""
        outs = []
        for i in range(0, len(X), step):
            xb = self.batch_of(X, torch.arange(i, min(i + step, len(X))))
            cond = upsample_condition(xb.float(), self.scale)
            with self._autocast():
                out = self.model(pack(cond, cond, torch.full((len(xb),), 0.5)))
            outs.append(out.float().cpu())
        return torch.cat(outs)

    @torch.no_grad()
    def _probe_pass(self, split: str) -> float:
        """Seconds of one forward pass over the split. The first call is a warm-up (kernel selection,
        allocator); for a region it also finds out which windows the network takes."""
        region, X = self.data.get("whole", {}).get(split), self.split("X" + split)
        self.model.eval()
        if region is None:
            batches, X, step = math.ceil(len(X) / EVAL_BATCH), X[:EVAL_BATCH], EVAL_BATCH
        else:
            run = lambda w: self._forward_once(w.x, w.batch)
            windows, self.side = region.windows_for(run)
            batches, X, step = math.ceil(len(windows.x) / windows.batch), windows.x[: windows.batch], windows.batch  # fmt: skip
        self._forward_once(X, step)
        self._sync()
        t0 = time.time()
        self._forward_once(X, step)
        self._sync()
        return (time.time() - t0) * batches

    def _sync(self) -> None:
        """Wait for the GPU: without it the clock only times the kernel launches."""
        if self.device.type == "cuda":  # pragma: no cover - needs a CUDA GPU (CI has none)
            torch.cuda.synchronize(self.device)

    def _sample(self, X, step: int) -> torch.Tensor:
        """DDIM samples for the low-resolution inputs `X`, always from the same noise."""
        gen, outs = torch.Generator().manual_seed(int(self.dcfg["sample_seed"])), []
        for i in range(0, len(X), step):
            xb = self.batch_of(X, torch.arange(i, min(i + step, len(X)))).float()
            cond = 2 * upsample_condition(xb, self.scale) - 1
            with self._autocast():
                x = ddim_sample(
                    self.model, cond, self.sched, self.steps, gen, **sampler_args(self.dcfg)
                )
            outs.append(((x.clamp(-1, 1) + 1) / 2).float().cpu())
        return torch.cat(outs)

    @torch.no_grad()
    def evaluate(self, split: str) -> dict:
        t0 = time.time()
        self.scored, region = None, self.data.get("whole", {}).get(split)
        with self.ema.applied(self.model):
            self.model.eval()
            if region is None:
                out = self._sample(self.split("X" + split), EVAL_BATCH)
            else:  # in one piece, as every other method (BUG-349)
                out, self.side = region.restore(lambda w: self._sample(w.x, w.batch))
                self.scored = region.text(self.side)
        self.last_eval_seconds = time.time() - t0
        if _mode() == "work":
            _spend(self.eval_cost(split))
        d = self.data
        pred = out.numpy()
        self.last_pred = pred if np.isfinite(pred).all() else None  # core.samples_of
        return _core.compute_metrics(
            d["y_raw"][split], pred, d["task"], d["primary"], d.get("scale", 1)
        )
