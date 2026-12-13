"""Offline MNIST DDPM tests: tiny U-Nets, small T, random tensors; no downloads, no Supabase."""
import json
import math

import pytest
import torch
from torch.utils.data import TensorDataset

from api.mnist_data import make_loader
from api.mnist_ddpm import (
    DDPMConfig,
    DiffusionSchedule,
    EMA,
    UNet,
    diffusion_loss,
    load_checkpoint,
    q_sample,
    read_checkpoint,
    reverse_step,
    sample_images,
    save_checkpoint,
    select_timesteps,
)
from api.train_mnist_ddpm import eval_epoch, fit

CPU = torch.device("cpu")


def _cfg(T=20, attention=True, mults=(1, 2, 2)):
    return DDPMConfig(timesteps=T, base_channels=8, channel_mults=mults, attention=attention)


def _unet(cfg=None, seed=0):
    torch.manual_seed(seed)
    return UNet(cfg or _cfg())


# ------------------------------------------------------------- model / loss
@pytest.mark.parametrize("attention,mults", [(True, (1, 2, 2)), (False, (1, 2, 2)), (True, (1, 2)), (True, (1,))])
def test_unet_shape_finite_loss_and_gradients(attention, mults):
    cfg = _cfg(attention=attention, mults=mults)
    net, sched = _unet(cfg), DiffusionSchedule(cfg)
    x = torch.rand(3, 1, 28, 28)
    t = torch.randint(0, cfg.timesteps, (3,))
    noise = torch.randn_like(x)
    assert net(q_sample(sched, x * 2 - 1, t, noise), t).shape == x.shape
    loss = diffusion_loss(net, sched, x, t, noise)
    assert loss.shape == (3,) and torch.isfinite(loss).all()
    loss.mean().backward()
    grads = [p.grad for p in net.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_config_validation():
    for bad in (dict(schedule="cosine"), dict(timesteps=1), dict(beta_start=0.05), dict(base_channels=12),
                dict(channel_mults=(1, 2, 4, 8))):
        with pytest.raises(ValueError):
            DDPMConfig(**bad)


# ------------------------------------------------------------------ schedule
def test_schedule_and_forward_process():
    cfg = DDPMConfig()  # defaults: linear, T=1000
    s = DiffusionSchedule(cfg)
    assert s.T == 1000 and math.isclose(s.betas[0].item(), 1e-4) and math.isclose(s.betas[-1].item(), 0.02)
    ab = s.alpha_bars
    assert (ab > 0).all() and (ab < 1).all() and (ab[1:] < ab[:-1]).all()
    assert ab[0].item() == pytest.approx(1 - 1e-4) and ab[-1].item() < 1e-4  # ~clean at t=0, ~pure noise at T-1
    x0, noise = torch.rand(2, 1, 28, 28) * 2 - 1, torch.randn(2, 1, 28, 28)
    t = torch.tensor([0, 999])
    xt = q_sample(s, x0, t, noise)
    a0, a1 = ab[0].item(), ab[999].item()
    assert torch.allclose(xt[0], math.sqrt(a0) * x0[0] + math.sqrt(1 - a0) * noise[0], atol=1e-6)
    assert torch.allclose(xt[1], math.sqrt(a1) * x0[1] + math.sqrt(1 - a1) * noise[1], atol=1e-6)
    assert (xt[1] - noise[1]).abs().max() < 0.02 * 1.0 + 0.01  # essentially noise


def test_select_timesteps():
    assert select_timesteps(20, 20) == list(range(19, -1, -1))
    for S in (1, 2, 5, 7, 19):
        ts = select_timesteps(20, S)
        assert len(ts) == S and ts[0] == 19 and all(a > b for a, b in zip(ts, ts[1:]))
        if S >= 2:
            assert ts[-1] == 0
    assert select_timesteps(1000, 50)[0] == 999 and select_timesteps(1000, 50)[-1] == 0
    for bad in (0, 21):
        with pytest.raises(ValueError):
            select_timesteps(20, bad)


# --------------------------------------------- sampler correctness (the key part)
def _posterior_step(x_t, eps, t, sched, z, clip):
    """Independent textbook DDPM step q(x_{t-1}|x_t, x0_hat) with x0_hat clamped like the sampler."""
    ab, beta = sched.alpha_bars[t].item(), sched.betas[t].item()
    ab_prev = sched.alpha_bars[t - 1].item() if t > 0 else 1.0
    x0 = (x_t - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
    if clip:
        x0 = x0.clamp(-1, 1)
    mean = math.sqrt(ab_prev) * beta / (1 - ab) * x0 + math.sqrt(1 - beta) * (1 - ab_prev) / (1 - ab) * x_t
    var = (1 - ab_prev) / (1 - ab) * beta
    return mean + math.sqrt(var) * z, x0


@pytest.mark.parametrize("clip", [True, False])
def test_reverse_step_matches_ddpm_posterior_at_every_timestep(clip):
    sched = DiffusionSchedule(DDPMConfig())  # real T=1000 schedule
    g = torch.Generator().manual_seed(0)
    clipped_somewhere = False
    for t in (0, 1, 2, 10, 500, 998, 999):
        x_t = torch.randn(4, 1, 28, 28, generator=g, dtype=torch.float64) * 2
        eps = torch.randn(4, 1, 28, 28, generator=g, dtype=torch.float64)
        z = torch.randn(4, 1, 28, 28, generator=g, dtype=torch.float64)
        ab = sched.alpha_bars_list
        ab_prev = ab[t - 1] if t > 0 else 1.0
        got, got_x0 = reverse_step(x_t, eps, ab[t], ab_prev, 1.0, z, clip_x0=clip)
        want, want_x0 = _posterior_step(x_t, eps, t, sched, z, clip)
        assert torch.allclose(got, want, atol=1e-8), f"t={t}"
        assert torch.allclose(got_x0, want_x0, atol=1e-8)
        clipped_somewhere |= bool(((x_t - math.sqrt(1 - ab[t]) * eps) / math.sqrt(ab[t])).abs().gt(1).any())
    assert clipped_somewhere or not clip  # clipping branch was actually exercised
    # final transition: ab_prev=1 -> no noise, returns x0_hat exactly
    out, x0 = reverse_step(x_t, eps, ab[0], 1.0, 1.0, None, clip_x0=clip)
    assert torch.equal(out, x0)


def test_full_step_sampler_equals_manual_ddpm_ancestral_loop():
    cfg = _cfg(T=20)
    sched = DiffusionSchedule(cfg)
    net = lambda x, t: 0.4 * x + 0.1 * torch.sin(3 * x) * (1 + t.float().view(-1, 1, 1, 1) / 20)  # noqa: E731
    res = sample_images(net, sched, 4, steps=20, eta=1.0, seed=5, clip_x0=True)

    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 1, 28, 28, generator=g)
    for t in range(19, -1, -1):
        eps = net(x, torch.full((4,), t))
        z = torch.randn(x.shape, generator=g) if t > 0 else torch.zeros_like(x)  # t=0: no noise drawn
        x, _ = _posterior_step(x, eps, t, sched, z, clip=True)
    assert torch.allclose(res.images, (x.clamp(-1, 1) + 1) / 2, atol=1e-4)
    assert res.metadata["sampler"] == "ddpm_ancestral" and res.metadata["equivalent_to_ddpm_ancestral"]


@pytest.mark.parametrize("steps", [20, 7, 1])
@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_oracle_network_recovers_clean_image_and_uses_trained_schedule(steps, eta):
    """With a perfect eps-predictor for a fixed target c, every sampler must end exactly at c,
    and (eta=0) every intermediate x_t must equal sqrt(ab[tau]) c + sqrt(1-ab[tau]) eps* using
    the TRAINED alpha_bar at the visited timestep (checks timestep indexing and the final step)."""
    cfg = _cfg(T=20)
    sched = DiffusionSchedule(cfg)
    ab = sched.alpha_bars_list
    c = 0.8 * torch.sin(torch.linspace(0, 6, 28 * 28)).view(1, 1, 28, 28)

    def oracle(x, t):
        a = torch.tensor([ab[int(i)] for i in t], dtype=x.dtype).view(-1, 1, 1, 1)
        return (x - a.sqrt() * c) / (1 - a).sqrt()

    res = sample_images(oracle, sched, 2, steps=steps, eta=eta, seed=3, trajectory_points=2 if steps > 1 else 0)
    assert torch.allclose(res.images, ((c.expand(2, -1, -1, -1)) + 1) / 2, atol=1e-4)
    assert res.metadata["timesteps"][0] == 19
    if eta == 0.0 and res.trajectory:
        x_T = torch.randn(2, 1, 28, 28, generator=torch.Generator().manual_seed(3))
        eps_star = (x_T - math.sqrt(ab[19]) * c) / math.sqrt(1 - ab[19])
        for s in res.trajectory[:-1]:
            a = ab[s["timestep"]]
            assert torch.allclose(s["x_t"], math.sqrt(a) * c + math.sqrt(1 - a) * eps_star, atol=1e-3)
        assert res.trajectory[-1]["timestep"] == "final"


def test_sampler_metadata_labels_and_determinism():
    cfg = _cfg(T=20)
    net, sched = _unet(cfg).eval(), DiffusionSchedule(cfg)
    a = sample_images(net, sched, 3, steps=5, eta=0.0, seed=1)
    b = sample_images(net, sched, 3, steps=5, eta=0.0, seed=1)
    c = sample_images(net, sched, 3, steps=5, eta=0.0, seed=2)
    assert a.images.shape == (3, 1, 28, 28) and 0 <= a.images.min() and a.images.max() <= 1
    assert torch.equal(a.images, b.images) and not torch.equal(a.images, c.images)
    m = a.metadata
    assert (m["sampler"], m["steps"], m["eta"], m["seed"]) == ("ddim", 5, 0.0, 1)
    assert m["timesteps"] == select_timesteps(20, 5) and not m["equivalent_to_ddpm_ancestral"]
    assert "uniform" in m["timestep_selection"] and m["clip_x0"] is True and "NOT the DDPM" in m["sampler_detail"]
    # stochastic eta>0 is seed-deterministic too, and reduced-step eta=1 is NOT labelled DDPM
    d1 = sample_images(net, sched, 3, steps=5, eta=1.0, seed=1)
    d2 = sample_images(net, sched, 3, steps=5, eta=1.0, seed=1)
    assert torch.equal(d1.images, d2.images) and d1.metadata["sampler"] == "ddim"
    assert sample_images(net, sched, 2, steps=20, eta=1.0, seed=1).metadata["sampler"] == "ddpm_ancestral"
    assert sample_images(net, sched, 2, steps=20, eta=0.0, seed=1).metadata["sampler"] == "ddim"


# ------------------------------------------------------- training-side behaviour
def _loaders(n_train=20, n_val=11, bs=8, seed=0):
    g = torch.Generator().manual_seed(123)
    mk = lambda n: TensorDataset(torch.rand(n, 1, 28, 28, generator=g), torch.zeros(n))  # noqa: E731
    return make_loader(mk(n_train), batch_size=bs, shuffle=True, seed=seed), make_loader(mk(n_val), batch_size=bs)


def test_validation_is_fixed_sample_weighted_and_leaves_rng_alone():
    cfg = _cfg()
    net, sched = _unet(cfg), DiffusionSchedule(cfg)
    _, val = _loaders(n_val=11, bs=4)  # batches 4,4,3 (partial last)
    torch.manual_seed(77)
    state_before = torch.get_rng_state()
    v1 = eval_epoch(net, sched, val, CPU, val_seed=9)
    v2 = eval_epoch(net, sched, val, CPU, val_seed=9)
    assert v1 == v2  # same t/noise every call
    assert torch.equal(torch.get_rng_state(), state_before)  # global RNG untouched
    assert eval_epoch(net, sched, val, CPU, val_seed=10) != v1  # different seed -> different draw

    g = torch.Generator().manual_seed(9)
    tot = 0.0
    for x, _ in val:
        t = torch.randint(0, cfg.timesteps, (x.shape[0],), generator=g)
        n = torch.randn(tuple(x.shape), generator=g)
        with torch.no_grad():
            tot += diffusion_loss(net, sched, x, t, n).mean().item() * x.shape[0]
    assert v1 == pytest.approx(tot / 11, rel=1e-6)


def test_ema_warmup_and_tracking():
    net = _unet()
    ema = EMA(net, decay=0.999)
    start = [p.clone() for p in ema.net.parameters()]
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    ema.update(net)  # n=1 -> d = min(.999, 2/11) = 2/11
    for e, s, p in zip(ema.net.parameters(), start, net.parameters()):
        assert torch.allclose(e, s * (2 / 11) + p * (9 / 11), atol=1e-6)
    assert not any(p.requires_grad for p in ema.net.parameters())


def test_checkpoint_reload_preserves_outputs_and_weight_choice(tmp_path):
    cfg = _cfg()
    raw, ema_net = _unet(cfg, seed=1), _unet(cfg, seed=2)  # deliberately different weights
    path = tmp_path / "best.pt"
    save_checkpoint(path, raw, ema_net, cfg, extra={"best_epoch": 4})
    x, t = torch.randn(3, 1, 28, 28), torch.tensor([0, 7, 19])
    r2, cfg2, extra = load_checkpoint(path, weights="raw")
    e2, _, _ = load_checkpoint(path, weights="ema")
    assert cfg2 == cfg and extra == {"best_epoch": 4} and not r2.training
    with torch.no_grad():
        assert torch.equal(r2(x, t), raw.eval()(x, t))
        assert torch.equal(e2(x, t), ema_net.eval()(x, t))
        assert not torch.equal(r2(x, t), e2(x, t))
    s_a = sample_images(e2, DiffusionSchedule(cfg2), 2, steps=4, eta=0.0, seed=0).images
    s_b = sample_images(ema_net, DiffusionSchedule(cfg), 2, steps=4, eta=0.0, seed=0).images
    assert torch.equal(s_a, s_b)
    with pytest.raises(ValueError):
        load_checkpoint(path, weights="best")


def _run_fit(run_dir, max_epochs, resume, seed=0, init_seed=0):
    cfg = _cfg(T=20)
    train, val = _loaders(seed=seed)
    torch.manual_seed(init_seed)
    net = UNet(cfg)
    ema = EMA(net, 0.9)
    return fit(
        net, ema, DiffusionSchedule(cfg), cfg, train, val, CPU, run_dir,
        lr=1e-3, max_epochs=max_epochs, seed=seed, resume=resume, log=lambda *_: None,
    )


def test_latest_checkpoint_resume_matches_uninterrupted_run(tmp_path):
    straight_dir, split_dir = tmp_path / "straight", tmp_path / "split"
    h_straight = _run_fit(straight_dir, 3, resume=False)
    _run_fit(split_dir, 1, resume=False)
    # the resumed process starts from a differently-initialised model and different global RNG
    h_split = _run_fit(split_dir, 3, resume=True, seed=0, init_seed=999)

    a, b = read_checkpoint(straight_dir / "latest.pt"), read_checkpoint(split_dir / "latest.pt")
    assert a["training"]["epoch"] == b["training"]["epoch"] == 3
    for key in ("state_dict", "ema_state_dict"):
        for k in a[key]:
            assert torch.allclose(a[key][k], b[key][k], atol=1e-6), (key, k)
    assert len(h_split) == 3
    for r1, r2 in zip(h_straight, h_split):
        for k in ("train_loss", "val_loss_raw", "val_loss_ema"):
            assert r1[k] == pytest.approx(r2[k], rel=1e-5)
    assert (split_dir / "best.pt").exists() and (split_dir / "metrics.csv").exists()
    assert "optimizer" in b["training"] and "rng" in b["training"]


def test_fit_refuses_to_overwrite_existing_run(tmp_path):
    _run_fit(tmp_path / "r", 1, resume=False)
    with pytest.raises(FileExistsError):
        _run_fit(tmp_path / "r", 1, resume=False)


def test_early_stopping_and_best_selection(tmp_path):
    cfg = _cfg(T=20)
    train, val = _loaders()
    net = _unet(cfg)
    h = fit(net, EMA(net, 0.9), DiffusionSchedule(cfg), cfg, train, val, CPU, tmp_path / "es",
            lr=0.0, max_epochs=10, patience=2, seed=0, log=lambda *_: None)  # lr=0: no improvement after epoch 1
    assert len(h) == 3  # epoch 1 best, then 2 stale epochs -> stop
    m = json.loads((tmp_path / "es" / "metrics.json").read_text())
    assert m["summary"]["stopped_early"] and m["summary"]["best_epoch"] == 1
    assert m["summary"]["early_stopping"] == {"patience": 2, "min_delta": 0.0}
    assert m["summary"]["total_training_seconds"] > 0


# ------------------------------------------------------------- artifact command
def test_artifact_generation_from_tiny_checkpoint(tmp_path):
    from api.mnist_ddpm_artifacts import generate

    cfg = _cfg(T=20)
    net = _unet(cfg)
    save_checkpoint(tmp_path / "best.pt", net, net, cfg, extra={"best_epoch": 1})
    (tmp_path / "config.json").write_text(json.dumps({"smoke": True}))
    m = generate(tmp_path, sampler="ddim", steps=5, eta=0.0, n_samples=32, n_traj=3, traj_points=4)
    for f in m["files"]:
        assert (tmp_path / f).exists()
    assert m["smoke"] and m["n_samples"] == 32
    assert m["sampling"]["sampler"] == "ddim" and m["sampling"]["steps"] == 5
    assert m["trajectory"]["columns_timesteps"][-1] == "final"
    with pytest.raises(ValueError):
        generate(tmp_path, sampler="ddpm", steps=5, n_samples=32)  # ddpm = all T steps, eta=1
    with pytest.raises(ValueError):
        generate(tmp_path, n_samples=8)


def test_schedule_gather_is_float32_cast_from_float64_master_and_cached():
    s = DiffusionSchedule(DDPMConfig())
    like = torch.zeros(3, 1, 28, 28)  # float32 CPU stand-in for an accelerator tensor
    t = torch.tensor([0, 500, 999])
    g = s.gather(s.sqrt_one_minus_alpha_bars, t, like)
    assert g.dtype == torch.float32 and g.shape == (3, 1, 1, 1)
    # float64 precision is preserved up to the final float32 rounding (even where 1-ab ~ 1e-4)
    want = s.sqrt_one_minus_alpha_bars[t].to(torch.float32).view(-1, 1, 1, 1)
    assert torch.equal(g, want)
    assert s.sqrt_one_minus_alpha_bars.dtype == torch.float64  # master stays float64 on CPU
    assert len(s._dev_cache) == 1 and torch.equal(s.gather(s.sqrt_one_minus_alpha_bars, t, like), g)
