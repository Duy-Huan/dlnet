"""Conditional diffusion for HSI super-resolution (dlnet/diffusion.py): schedule, SR3 training, DDIM
sampling, EMA, the trainer, and the closed-form checks of every formula (DDPM, SR3, DDIM papers)."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import core, diffusion, hsi_sr_data
from dlnet.zoo import build_model as zoo_build
from dlnet.zoo import families

T = 1000


@pytest.fixture(scope="module")
def sched():
    return diffusion.Schedule.from_config({})


def tiny_data(bands=3, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32] / 32
    cube = np.stack([np.sin(4 * xx + k) * np.cos(3 * yy + k) for k in range(bands)], -1)
    cube = (cube - cube.min() + 0.05 * rng.random(cube.shape)).astype(np.float32)
    return hsi_sr_data.build(cube[None], scale=2, patch=16, seed=0)


def tiny_model(data, family="ddpm_resnet", width=16):
    bands = data["out_dim"]
    cfg = {"family": family, "width": width, "depth": 1, "dropout": 0.0, "scale": 2}
    families.complete(cfg, "hsi_diffusion", (2 * bands + 1, 16, 16), bands)
    torch.manual_seed(0)
    return zoo_build(cfg)


# ------------------------------------------------------------------------ schedule (DDPM sec. 4)


def test_linear_schedule_is_the_one_of_the_ddpm_paper(sched):
    b = diffusion.beta_schedule("linear", T, 1e-4, 0.02)
    assert b[0] == 1e-4 and b[-1] == 0.02 and b.dtype == np.float64
    assert np.allclose(np.diff(b), (0.02 - 1e-4) / (T - 1))
    assert np.array_equal(sched.betas, b)
    # gamma_T is "approximately 4e-5" (DDPM sec. 4: the forward process ends at pure noise)
    assert 3e-5 < sched.gammas[-1] < 5e-5


def test_quad_schedule_and_the_refusals():
    q = diffusion.beta_schedule("quad", 10, 1e-4, 0.02)
    assert np.allclose(np.sqrt(q), np.linspace(1e-2, 0.02**0.5, 10))
    with pytest.raises(ValueError, match="unknown beta schedule"):
        diffusion.beta_schedule("cosine", 10, 1e-4, 0.02)
    for bad in (np.zeros(5), np.array([0.5, 1.5]), np.ones((2, 2)) * 0.1):
        with pytest.raises(ValueError, match="betas must be"):
            diffusion.Schedule(bad)


def test_gamma_is_the_cumulative_product_and_prev_is_shifted(sched):
    assert np.allclose(sched.gammas, np.cumprod(1.0 - sched.betas))
    assert sched.gammas_prev[0] == 1.0 and np.array_equal(sched.gammas_prev[1:], sched.gammas[:-1])
    assert sched.T == T


def test_q_sample_has_the_mean_and_variance_of_ddpm_eq_4(sched):
    g = torch.Generator().manual_seed(0)
    x0 = torch.full((20000, 1, 1, 1), 0.7)
    t = torch.full((20000,), 400)
    xt = sched.q_sample(x0, t, torch.randn(x0.shape, generator=g))
    gam = sched.gammas[400]
    assert abs(float(xt.mean()) - math.sqrt(gam) * 0.7) < 0.02
    assert abs(float(xt.var()) - (1 - gam)) < 0.02


def test_q_posterior_is_the_gaussian_conjugate_of_ddpm_eq_6_7(sched):
    """q(x_{t-1}|x_t,x0) is proportional to N(x_t; sqrt(a_t) x_{t-1}, b_t) N(x_{t-1}; sqrt(g_{t-1}) x0,
    1 - g_{t-1}): precision and mean of the product, computed here without the paper's coefficients."""
    x0, xt = torch.tensor([0.3]).double(), torch.tensor([-0.8]).double()
    for t in (1, 10, 500, 999):
        a, b, gp = sched.alphas[t], sched.betas[t], sched.gammas_prev[t]
        prec = a / b + 1.0 / (1.0 - gp)
        mean = (math.sqrt(a) * xt / b + math.sqrt(gp) * x0 / (1.0 - gp)) / prec
        m, v, lv = sched.q_posterior(x0, xt, torch.tensor([t]))
        assert torch.allclose(m.reshape(()), mean.reshape(()), atol=1e-9)
        assert abs(float(v) - 1.0 / prec) < 1e-7 * max(1.0, 1 / prec)
        assert abs(float(lv) - math.log(1.0 / prec)) < 1e-4


def test_posterior_log_variance_is_clipped_at_the_first_step(sched):
    assert sched.post_var[0] == 0.0
    assert sched.post_logvar[0] == sched.post_logvar[1]  # DDPM: posterior_log_variance_clipped


def test_sample_gamma_follows_the_piecewise_uniform_of_sr3(sched):
    g = diffusion.Schedule.sample_gamma(sched, 4000, torch.Generator().manual_seed(0))
    assert g.dtype == torch.float32 and g.shape == (4000,)
    assert float(g.min()) >= sched.gammas[-1] - 1e-9 and float(g.max()) <= 1.0
    # the SR3 distribution is uniform over t, then uniform in (gamma_t, gamma_{t-1}): the mean of
    # gamma is the mean over t of the midpoints
    expect = float(((sched.gammas + sched.gammas_prev) / 2).mean())
    assert abs(float(g.mean()) - expect) < 0.02
    again = sched.sample_gamma(4000, torch.Generator().manual_seed(0))
    assert torch.equal(g, again)


def test_settings_fill_the_defaults_and_refuse_nonsense():
    assert (
        diffusion.settings(None)["steps"] == 20 and diffusion.settings({"steps": 5})["eta"] == 0.0
    )
    for bad in ({"steps": 0}, {"steps": 1001}, {"loss": "l3"}, {"prediction": "v"}):
        with pytest.raises(ValueError):
            diffusion.settings(bad)


# ------------------------------------------------------------------------------- DDIM sampling


def test_tau_has_exactly_the_steps_asked_and_is_the_official_range_when_it_divides():
    assert diffusion.tau(1000, 20) == list(range(0, 1000, 50))
    assert diffusion.tau(1000, 1000) == list(range(1000))
    t30 = diffusion.tau(1000, 30)
    assert len(t30) == 30 and t30[0] == 0 and t30 == sorted(set(t30)) and t30[-1] < 1000
    assert len(range(0, 1000, 1000 // 30)) == 31  # the official code would take 31
    for bad in (0, 1001):
        with pytest.raises(ValueError, match="steps must be"):
            diffusion.tau(1000, bad)


def test_pack_and_condition_shapes():
    xt, cond = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
    p = diffusion.pack(xt, cond, torch.tensor([0.25, 0.75]))
    assert p.shape == (2, 7, 8, 8)
    assert torch.equal(p[:, :3], xt) and torch.equal(p[:, 3:6], cond)
    assert torch.all(p[0, 6] == 0.25) and torch.all(p[1, 6] == 0.75)
    up = diffusion.upsample_condition(torch.randn(2, 3, 4, 5), 2)
    assert up.shape == (2, 3, 8, 10)


def _oracle(x0):
    """The exact noise estimate for data x0: eps = (x_t - sqrt(gamma) x0) / sqrt(1 - gamma)."""

    def model(packed):
        c = x0.shape[1]
        xt, g = packed[:, :c], packed[:, -1, 0, 0].reshape(-1, 1, 1, 1)
        return (xt - g.sqrt() * x0) / (1 - g).sqrt()

    return model


@pytest.mark.parametrize("steps", [1, 4, 20, 1000])
@pytest.mark.parametrize("clip", [False, True])
def test_ddim_with_the_exact_noise_estimate_recovers_the_data(sched, steps, clip):
    x0 = torch.rand(2, 3, 6, 6) * 2 - 1
    out = diffusion.ddim_sample(
        _oracle(x0), x0, sched, steps, torch.Generator().manual_seed(1), prediction="eps", clip=clip
    )
    assert float((out - x0).abs().max()) < (5e-3 if steps == 1 else 1e-4)


@pytest.mark.parametrize("prediction", ["x0", "x0_res", "eps"])
def test_every_parameterisation_recovers_the_data_from_its_exact_output(sched, prediction):
    x0, cond = torch.rand(2, 3, 6, 6) * 2 - 1, torch.rand(2, 3, 6, 6) * 2 - 1

    def model(packed):
        xt, g = packed[:, :3], packed[:, -1, 0, 0].reshape(-1, 1, 1, 1)
        eps = (xt - g.sqrt() * x0) / (1 - g).sqrt()
        return {"eps": eps, "x0": x0, "x0_res": x0 - cond}[prediction]

    out = diffusion.ddim_sample(
        model, cond, sched, 10, torch.Generator().manual_seed(1), prediction=prediction
    )
    assert float((out - x0).abs().max()) < 1e-4


def test_the_training_target_and_the_conversion_are_inverse_of_each_other():
    x0, cond, noise = torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4)
    g = 0.3
    xt = math.sqrt(g) * x0 + math.sqrt(1 - g) * noise
    for prediction in diffusion.PREDICTIONS:
        out = diffusion.target_of(x0, noise, cond, prediction)
        assert torch.allclose(diffusion.x0_of(out, xt, cond, g, prediction), x0, atol=1e-5)


def test_the_sampler_output_stays_in_range_for_a_network_that_returns_nonsense(sched):
    cond = torch.rand(2, 3, 6, 6) * 2 - 1
    for prediction in diffusion.PREDICTIONS:
        out = diffusion.ddim_sample(
            lambda p: 50 * torch.randn_like(p[:, :3]), cond, sched, 4,
            torch.Generator().manual_seed(0), prediction=prediction,
        )  # fmt: skip
        assert float(out.abs().max()) <= 1.0 + 1e-5  # rounding of sqrt(g) x0 / sqrt(g)
    with pytest.raises(ValueError, match="prediction"):
        diffusion.ddim_sample(lambda p: p[:, :3], cond, sched, 2, None, prediction="v")


def test_sampler_args_follow_the_config():
    assert diffusion.sampler_args(None) == {"eta": 0.0, "prediction": "x0_res", "clip": True}
    assert diffusion.sampler_args({"prediction": "eps", "clip": 0})["clip"] is False


def test_ddim_step_matches_eq_12_and_the_ddpm_posterior_at_eta_1(sched):
    """DDIM eq. 12 with sigma(eta = 1) has the mean and variance of the DDPM posterior (DDIM sec. 4.1)."""
    x, x0 = torch.randn(1, 1, 1, 1).double(), torch.tensor([[[[0.4]]]]).double()
    for t in (3, 100, 700):
        g, gp = float(sched.gammas[t]), float(sched.gammas_prev[t])
        eps = (x - math.sqrt(g) * x0) / math.sqrt(1 - g)
        mean = diffusion.ddim_step(x, eps, g, gp, eta=1.0)  # noise-free part
        pm, pv, _ = sched.q_posterior(x0, x, torch.tensor([t]))
        assert abs(float(mean) - float(pm)) < 1e-6
        sigma = float(
            diffusion.ddim_step(x, eps, g, gp, 1.0, torch.ones(1, 1, 1, 1).double()) - mean
        )
        assert abs(sigma**2 - float(pv)) < 1e-9
    assert torch.equal(
        diffusion.ddim_step(x, eps, g, 1.0, 1.0, torch.ones(1, 1, 1, 1).double()),
        diffusion.ddim_step(x, eps, g, 1.0, 0.0),
    )  # the last step (to the data, gamma = 1) adds no noise whatever eta is


def test_the_sampler_repeats_with_its_generator_and_differs_with_another(sched):
    data = tiny_data()
    model = tiny_model(data, "adaln_net").eval()
    cond = torch.rand(2, 3, 16, 16) * 2 - 1
    for m in model.modules():  # a random head, so the output depends on the noise it starts from
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.normal_(m.weight, std=0.1)

    def draw(seed, eta=0.0):
        return diffusion.ddim_sample(
            model, cond, sched, 3, torch.Generator().manual_seed(seed), eta
        )

    assert torch.equal(draw(1), draw(1)) and not torch.equal(draw(1), draw(2))
    assert torch.equal(draw(1, 1.0), draw(1, 1.0)) and not torch.equal(draw(1, 1.0), draw(1, 0.0))


# --------------------------------------------------------------------------------------- EMA


def test_ema_follows_the_formula_with_the_decay_ramp():
    m = torch.nn.Linear(2, 1)
    ema = diffusion.EMA(m, 0.999)
    start = ema.shadow["weight"].clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)  # n = 1: mu = min(0.999, 2 / 11)
    mu = 2 / 11
    assert torch.allclose(ema.shadow["weight"], mu * start + (1 - mu) * m.weight)
    for _ in range(9100):
        ema.update(m)
    assert abs(min(0.999, (1 + ema.n) / (10 + ema.n)) - 0.999) < 1e-12  # the ramp is over


def test_ema_applied_swaps_and_restores_and_roundtrips():
    m = torch.nn.Linear(2, 1)
    ema = diffusion.EMA(m, 0.9)
    original = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.zero_()
    ema.update(m)
    zeros = m.weight.detach().clone()
    with ema.applied(m):
        assert torch.equal(m.weight, ema.shadow["weight"]) and not torch.equal(m.weight, zeros)
    assert torch.equal(m.weight, zeros)
    with pytest.raises(RuntimeError), ema.applied(m):
        raise RuntimeError("boom")
    assert torch.equal(m.weight, zeros)  # restored even when the block fails
    other = diffusion.EMA(m, 0.5)
    other.load_state_dict(ema.state_dict())
    assert other.n == ema.n and other.decay == 0.9
    assert torch.equal(other.shadow["weight"], ema.shadow["weight"])
    assert original.shape == m.weight.shape


# ----------------------------------------------------------------------------------- trainer


def test_make_trainer_picks_the_diffusion_trainer_only_for_a_diffusion_config():
    data = tiny_data()
    model = tiny_model(data)
    cfg = {"lr": 1e-3, "wd": 0.0, "batch": 4}
    plain = core.make_trainer(cfg, model, data, 0)
    assert type(plain) is core.Trainer
    dif = core.make_trainer({**cfg, "diffusion": {"steps": 2}}, model, data, 0)
    assert isinstance(dif, diffusion.DiffusionTrainer) and dif.steps == 2


def test_the_trainer_refuses_fusion():
    data = tiny_data()
    data["info"] = {**data["info"], "task": "fusion"}
    with pytest.raises(ValueError, match="super-resolution task only"):
        diffusion.DiffusionTrainer(tiny_model(data), data, diffusion={})


def test_the_loss_is_sr3_noise_prediction_with_l1_or_l2():  # prediction="eps" is SR3 as published
    data = tiny_data()
    model = tiny_model(data)
    losses = {}
    for kind in ("l1", "l2"):
        tr = diffusion.DiffusionTrainer(
            model, data, diffusion={"loss": kind, "prediction": "eps"}, batch=4, seed=3
        )
        idx = torch.arange(2)  # the two training tiles
        xb, yb = tr.batch_of(tr.split("Xtr"), idx), tr.batch_of(tr.split("ytr"), idx)
        losses[kind] = float(tr._batch_loss(xb, yb).detach())
        assert isinstance(tr.loss_fn, torch.nn.L1Loss if kind == "l1" else torch.nn.MSELoss)
    # a network that outputs 0 has the loss E|eps| = sqrt(2/pi) (L1) or 1 (L2) on a standard normal
    assert 0.3 < losses["l1"] < 1.5 and 0.3 < losses["l2"] < 3.0


def test_training_is_repeatable_and_ema_is_updated():
    data = tiny_data()

    def run(seed):
        model = tiny_model(data)
        tr = diffusion.DiffusionTrainer(model, data, diffusion={}, batch=4, lr=1e-3, seed=seed)
        tr.fit(2)
        return tr

    a, b, c = run(0), run(0), run(1)
    assert all(
        torch.equal(x, y)
        for x, y in zip(a.model.state_dict().values(), b.model.state_dict().values())
    )
    assert any(
        not torch.equal(x, y)
        for x, y in zip(a.model.state_dict().values(), c.model.state_dict().values())
    )
    assert a.ema.n == b.ema.n == 2  # two training tiles: one batch per epoch, two epochs
    assert any(not torch.equal(a.ema.shadow[k], v) for k, v in a.model.named_parameters())


def test_evaluate_is_the_metrics_of_ddim_samples_and_repeats():
    data = tiny_data()
    tr = diffusion.DiffusionTrainer(
        tiny_model(data), data, diffusion={"steps": 2, "prediction": "x0"}, batch=4, seed=0
    )  # x0 keeps the random head, so the sample depends on the noise it starts from
    first = tr.evaluate("va")
    again = tr.evaluate("va")
    assert first == again and set(first) >= {"psnr", "sam", "ssim", "ergas", "score"}
    assert first["score"] == first["psnr"] and tr.last_eval_seconds > 0
    tr2 = diffusion.DiffusionTrainer(
        tiny_model(data),
        data,
        diffusion={"steps": 2, "sample_seed": 5, "prediction": "x0"},
        batch=4,
    )
    assert tr2.evaluate("va") != first  # another sampler seed: other noise, other cube


def test_eval_is_sparse_and_the_best_checkpoint_is_the_averaged_weights():
    data = tiny_data()
    tr = diffusion.DiffusionTrainer(tiny_model(data), data, diffusion={}, batch=4)
    assert [e for e in range(1, 11) if tr.eval_due(e, 10)] == [2, 4, 6, 8, 10]
    assert [e for e in range(1, 4) if tr.eval_due(e, 3)] == [1, 2, 3]
    tr.fit(1)
    snap = tr.snapshot()
    assert all(torch.equal(snap[k], tr.ema.shadow[k]) for k in tr.ema.shadow)
    tr.fit(1)
    tr.restore(snap)  # the model AND the average now hold the snapshot
    assert all(
        torch.equal(dict(tr.model.named_parameters())[k], v) for k, v in tr.ema.shadow.items()
    )
    assert all(torch.equal(tr.ema.shadow[k], snap[k]) for k in tr.ema.shadow)


def test_the_validation_cost_is_steps_times_a_forward(monkeypatch):
    data = tiny_data()
    tr = diffusion.DiffusionTrainer(tiny_model(data), data, diffusion={"steps": 8}, batch=4)
    cheap = diffusion.DiffusionTrainer(tiny_model(data), data, diffusion={"steps": 1}, batch=4)
    monkeypatch.setattr(diffusion, "_mode", lambda: "work")
    n_va, n_tr = len(data["Xva"]), len(data["Xtr"])
    assert tr.eval_cost() == pytest.approx(8 * n_va / (3 * n_tr))
    assert tr.eval_cost() == pytest.approx(8 * cheap.eval_cost())
    monkeypatch.setattr(diffusion, "_mode", lambda: "time")
    assert core.Trainer.eval_cost(tr) == 0.0  # a one-forward network: nothing to add
    t = tr.eval_cost()
    assert t > 0 and tr.eval_cost() == t  # measured once, then kept (and replaced by real timings)
    spent = []
    monkeypatch.setattr(diffusion, "_mode", lambda: "work")
    monkeypatch.setattr(diffusion, "_spend", spent.append)
    tr.evaluate("va")
    assert spent == [pytest.approx(8 * n_va / (3 * n_tr))]  # work budgets pay for sampling


def test_train_full_scores_on_samples_sparsely_and_keeps_the_best_averaged_weights():
    data = tiny_data()
    model = tiny_model(data)
    tr, best = core.train_full(model, data, 1e-3, 0.0, 4, 10, seed=0, diffusion={"steps": 2})
    vals = [h["val"] for h in tr.history]
    assert [v is not None for v in vals] == [e % 2 == 0 for e in range(1, 11)]  # every 2nd epoch
    assert best == max(v for v in vals if v is not None)
    assert tr.evaluate("va")["score"] == pytest.approx(best)  # the weights in `model` ARE the best
    assert all(torch.equal(dict(model.named_parameters())[k], v) for k, v in tr.ema.shadow.items())


def test_a_diffusion_run_stopped_and_resumed_gives_the_same_weights(tmp_path, monkeypatch):
    """BUG-029 for the sampler's trainer: the checkpoint holds the generator (t, gamma, noise) and the EMA."""
    data = tiny_data()

    def run(folder, resume=False, stop_after=None):
        monkeypatch.setenv("DLNET_TRACK", str(folder))
        monkeypatch.setenv("DLNET_CKPT_EVERY", "1")
        monkeypatch.setenv("DLNET_RESUME", "1" if resume else "0")
        model = tiny_model(data)
        if stop_after:
            real, calls = core.Trainer.fit, []

            def fit(self, *a, **k):
                if len(calls) == stop_after:
                    raise KeyboardInterrupt
                calls.append(1)
                return real(self, *a, **k)

            monkeypatch.setattr(core.Trainer, "fit", fit)
            with pytest.raises(KeyboardInterrupt):
                core.train_full(model, data, 1e-3, 0.0, 4, 4, seed=5, diffusion={"steps": 2})
            monkeypatch.setattr(core.Trainer, "fit", real)
            return None
        tr, _ = core.train_full(model, data, 1e-3, 0.0, 4, 4, seed=5, diffusion={"steps": 2})
        return model.state_dict(), [h["train_loss"] for h in tr.history], tr.ema.n

    whole, loss_whole, n_whole = run(tmp_path / "whole")
    run(tmp_path / "cut", stop_after=2)
    resumed, loss_resumed, n_resumed = run(tmp_path / "cut", resume=True)
    assert loss_whole == loss_resumed and n_whole == n_resumed
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)


def test_save_artifacts_keeps_the_diffusion_block_for_predict(tmp_path):
    data = tiny_data()
    model = tiny_model(data)
    core.save_artifacts(model, data, tmp_path)
    import json

    assert "diffusion" not in json.loads((tmp_path / "preprocess.json").read_text())
    core.save_artifacts(model, data, tmp_path, diffusion={"steps": 7})
    assert json.loads((tmp_path / "preprocess.json").read_text())["diffusion"] == {"steps": 7}


# ------------------------------------------------- what the parameterisation does on a cube


def _psnr(a, b):
    return float(core.compute_metrics(a, b, "super_resolution", "psnr", 2)["psnr"])


def test_the_network_starts_at_the_condition():
    """x0_res with a zero-start head: step 0 is the bicubic cube (clipped), not noise."""
    data = tiny_data()
    tr = core.make_trainer(
        {"lr": 1e-3, "wd": 0.0, "batch": 4, "diffusion": {"steps": 3}},
        tiny_model(data),
        data,
        0,
        fresh=True,
    )
    assert all(float(v.abs().max()) < 0.05 for v in tr.model.head.parameters())  # scaled down
    assert all(torch.equal(tr.ema.shadow[k], v) for k, v in tr.model.named_parameters())
    X = tr.split("Xva")
    cond = 2 * diffusion.upsample_condition(X.float(), 2) - 1
    out = diffusion.ddim_sample(
        tr.model.eval(), cond, tr.sched, 3, torch.Generator().manual_seed(0), prediction="x0_res"
    )
    assert float((out - cond.clamp(-1, 1)).abs().max()) < 0.05  # bicubic quality at step 0
    eps_tr = diffusion.DiffusionTrainer(
        tiny_model(data), data, diffusion={"prediction": "eps"}, batch=4
    )
    assert any(float(p.abs().sum()) > 0 for p in eps_tr.model.head.parameters())  # not touched


def test_training_loss_goes_down_with_more_bands_than_width():
    yy, xx = np.mgrid[0:32, 0:32] / 32  # a texture the bicubic condition misses, spectrally rank 2
    pattern = np.stack([np.sin(40 * xx) * np.cos(37 * yy), np.sin(25 * xx + 30 * yy)], -1)
    mix = np.random.default_rng(0).random((2, 12)) + 0.2
    cube = ((pattern @ mix) * 0.2 + 0.5).astype(np.float32)
    data = hsi_sr_data.build(cube[None], scale=2, patch=16, seed=0)
    tr = diffusion.DiffusionTrainer(
        tiny_model(data, "adaln_net", width=8), data, diffusion={}, batch=4, lr=2e-3, seed=0
    )
    tr.fit(120)
    first, last = tr.epoch_losses[0], float(np.mean(tr.epoch_losses[-5:]))
    assert last < 0.7 * first


def test_a_short_run_on_a_smooth_cube_stays_near_bicubic_and_the_package_scores_the_same(
    monkeypatch,
):
    """The sample of a briefly trained network is within a few dB of bicubic (not at 5 dB), and
    the exported-package path (inference.sample_tiles) scores exactly what the search measured."""
    import sys

    from dlnet import inference

    monkeypatch.setitem(sys.modules, "diffusion", diffusion)  # the exported package's flat import
    data = tiny_data()
    tr = core.make_trainer(
        {"lr": 1e-3, "wd": 0.0, "batch": 4, "diffusion": {"steps": 4}},
        tiny_model(data, "ddpm_resnet", 16), data, 0, fresh=True,
    )  # fmt: skip
    tr.fit(150)
    got = tr.evaluate("te")
    bicubic = diffusion.upsample_condition(torch.as_tensor(data["Xte"]).float(), 2).numpy()
    base = _psnr(data["y_raw"]["te"], bicubic)
    assert got["psnr"] > base - 4.0, (got["psnr"], base)
    with tr.ema.applied(tr.model):
        tiles = inference.sample_tiles(
            tr.model.eval(), {"diffusion": tr.dcfg, "preprocess": {"scale": 2}}, data["Xte"],
            seed=int(tr.dcfg["sample_seed"]),
        )  # fmt: skip
    again = core.compute_metrics(
        data["y_raw"]["te"], tiles.numpy(), data["task"], data["primary"], 2
    )
    assert again == got


def test_the_probe_forward_times_a_warm_forward(monkeypatch):
    data = tiny_data()
    tr = diffusion.DiffusionTrainer(tiny_model(data), data, diffusion={}, batch=4)
    calls = []
    real = tr.model.forward
    monkeypatch.setattr(tr.model, "forward", lambda x: (calls.append(1), real(x))[1])
    assert tr._probe_pass("va") > 0 and len(calls) == 2  # one warm-up, one timed


@pytest.mark.parametrize("family", ["dit_sr", "sr3_unet", "ddpm_resnet", "adaln_net"])
def test_the_start_is_not_a_dead_zero_every_layer_gets_a_gradient_at_step_0(family):
    """Zero-start layers in a row (DiT's final layer, the head) must not freeze the model."""
    data = tiny_data()
    tr = diffusion.DiffusionTrainer(tiny_model(data, family, 16), data, diffusion={}, batch=4)
    idx = torch.arange(2)
    xb, yb = tr.batch_of(tr.split("Xtr"), idx), tr.batch_of(tr.split("ytr"), idx)
    tr._batch_loss(xb, yb).backward()
    live = [n for n, p in tr.model.body.named_parameters() if p.grad is not None and p.grad.any()]
    assert live, "no gradient reaches the body: two zero-start layers in a row"


def test_a_trainer_around_a_trained_model_leaves_it_alone():
    """The notebook's evaluate_saved builds a trainer on trained weights: the constructor must not
    touch them (the zero start belongs to a FRESH model only) and the score is the same."""
    data = tiny_data()
    cfg = {"lr": 1e-3, "wd": 0.0, "batch": 4, "diffusion": {"steps": 2}}
    tr = core.make_trainer(cfg, tiny_model(data), data, 0, fresh=True)
    tr.fit(3)
    tr.restore(tr.snapshot())  # what a package keeps: the averaged weights are the model's
    before = tr.evaluate("te")
    weights = {k: v.clone() for k, v in tr.model.state_dict().items()}
    again = core.make_trainer(cfg, tr.model, data, 0)  # not fresh
    assert all(torch.equal(weights[k], v) for k, v in again.model.state_dict().items())
    assert again.evaluate("te") == before
    diffusion.start_at_condition(tr.model, {"prediction": "eps"})  # nothing to do for eps
    assert all(torch.equal(weights[k], v) for k, v in tr.model.state_dict().items())
    bare = torch.nn.Conv2d(2, 2, 1)  # a model without a head
    diffusion.start_at_condition(bare, {})


def test_a_frozen_parameter_is_left_out_of_the_average_and_the_unclipped_x0_sampler_runs(sched):
    m = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    m[1].weight.requires_grad_(False)
    before = m[1].weight.detach().clone()
    ema = diffusion.EMA(m, 0.9)
    assert "1.weight" not in ema.shadow and "0.weight" in ema.shadow
    m[0].weight.data.add_(1.0)
    ema.update(m)
    with ema.applied(m):
        assert torch.equal(m[1].weight, before)
    cond = torch.rand(1, 3, 4, 4) * 2 - 1
    out = diffusion.ddim_sample(
        lambda p: torch.zeros_like(p[:, :3]),
        cond,
        sched,
        3,
        torch.Generator().manual_seed(0),
        prediction="x0_res",
        clip=False,
    )
    assert torch.allclose(out, cond, atol=1e-5)  # a zero residual: the sample is the condition
