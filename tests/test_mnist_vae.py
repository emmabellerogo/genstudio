"""Offline MNIST VAE tests: random tensors only; no downloads, no Supabase."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from api.mnist_vae import MnistVAE, VAEConfig, elbo_terms, load_checkpoint, save_checkpoint, vae_loss
from api.train_mnist_vae import run_epoch


def _batch(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, 28, 28, generator=g)


def _model(latent=7, seed=0):
    torch.manual_seed(seed)
    return MnistVAE(VAEConfig(latent_dim=latent))


def test_shapes_and_latent_dim_configurable():
    for d in (2, 7, 20):
        m, x = _model(d), _batch(4)
        logits, mu, logvar = m(x)
        assert logits.shape == (4, 1, 28, 28)
        assert mu.shape == logvar.shape == (4, d)
        probs = m.decode(mu)
        assert probs.shape == (4, 1, 28, 28) and 0 <= probs.min() and probs.max() <= 1
        assert m.sample(3, torch.Generator().manual_seed(1)).shape == (3, 1, 28, 28)


def test_loss_finite_signs_and_gradients():
    m, x = _model(), _batch()
    logits, mu, logvar = m(x)
    t = vae_loss(x, logits, mu, logvar)
    assert all(torch.isfinite(t[k]) for k in ("recon", "kl", "neg_elbo"))
    assert t["recon"] > 0 and t["kl"] >= 0
    assert torch.isclose(t["neg_elbo"], t["recon"] + t["kl"])
    t["loss"].backward()
    grads = [p.grad for p in m.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_kl_zero_at_prior_and_recon_matches_manual_bce():
    x = _batch(3)
    zeros = torch.zeros(3, 4)
    logits = torch.randn(3, 1, 28, 28)
    t = elbo_terms(x, logits, zeros, zeros)
    assert torch.allclose(t["kl"], torch.zeros(3))
    p = torch.sigmoid(logits)
    manual = -(x * p.log() + (1 - x) * (1 - p).log()).flatten(1).sum(1)
    assert torch.allclose(t["recon"], manual, rtol=1e-4)
    # stable even for extreme logits (naive sigmoid+log would give inf/nan)
    big = elbo_terms(x, torch.full((3, 1, 28, 28), 1e4), zeros, zeros)["recon"]
    assert torch.isfinite(big).all()


def test_reparameterize_is_differentiable_and_seedable():
    mu = torch.zeros(2, 3, requires_grad=True)
    logvar = torch.zeros(2, 3, requires_grad=True)
    z = MnistVAE.reparameterize(mu, logvar, torch.Generator().manual_seed(3))
    z.sum().backward()
    assert mu.grad is not None and logvar.grad is not None
    z2 = MnistVAE.reparameterize(mu, logvar, torch.Generator().manual_seed(3))
    assert torch.equal(z, z2)


def test_interpolate_full_latent_endpoints():
    m = _model(7)
    za, zb = torch.randn(7), torch.randn(7)
    out = m.interpolate(za, zb, steps=5)
    assert out.shape == (5, 1, 28, 28)
    assert torch.allclose(out[0], m.decode(za[None])[0], atol=1e-6)
    assert torch.allclose(out[-1], m.decode(zb[None])[0], atol=1e-6)


def test_checkpoint_reload_preserves_outputs(tmp_path):
    m, x, z = _model(7, seed=1).eval(), _batch(4, 2), torch.randn(4, 7, generator=torch.Generator().manual_seed(9))
    path = tmp_path / "best.pt"
    save_checkpoint(path, m, extra={"best_epoch": 3})
    m2, extra = load_checkpoint(path)
    assert extra == {"best_epoch": 3} and m2.latent_dim == 7 and not m2.training
    with torch.no_grad():
        assert torch.equal(m.encode(x)[0], m2.encode(x)[0])
        assert torch.equal(m.decode(z), m2.decode(z))
    assert torch.equal(m.reconstruct(x), m2.reconstruct(x))


def test_epoch_average_is_sample_weighted_with_partial_batch():
    m = _model().eval()
    x = _batch(5, 4)
    loader = DataLoader(TensorDataset(x, torch.zeros(5)), batch_size=3)  # batches of 3 and 2

    # make the forward deterministic so run_epoch can be compared to a one-shot computation
    orig = MnistVAE.reparameterize
    MnistVAE.reparameterize = staticmethod(lambda mu, logvar, generator=None: mu)
    try:
        got = run_epoch(m, loader, torch.device("cpu"))
        logits, mu, logvar = m(x)
        want = elbo_terms(x, logits, mu, logvar)["neg_elbo"].mean().item()
    finally:
        MnistVAE.reparameterize = orig
    assert math.isclose(got["neg_elbo"], want, rel_tol=1e-5)
    assert math.isclose(got["elbo"], -got["neg_elbo"])
    assert math.isclose(got["neg_elbo"], got["recon"] + got["kl"], rel_tol=1e-5)
