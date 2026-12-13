"""Small MLP VAE for MNIST (GenStudio): model, loss, sampling, checkpoint I/O.

Pure torch -- no FastAPI, Supabase, or dataset code -- so it can be trained
locally and reused later by the API.

Conventions
-----------
* Inputs: float32 ``[B, 1, 28, 28]`` in [0, 1] (see ``api/mnist_data.py``).
* The decoder outputs **logits** for a per-pixel Bernoulli. ``decode`` applies a
  sigmoid to give pixel probabilities in [0, 1].
* Objective (to MINIMISE), per example, in **nats**:

      negative ELBO = recon + beta * KL
      recon = sum over the 784 pixels of BCE-with-logits(logits, x)
      KL    = KL( N(mu, diag(exp(logvar))) || N(0, I) ), summed over latent dims
      ELBO  = -negative ELBO   (to MAXIMISE; always <= 0 here)

  Terms are summed over features and averaged over examples. beta=1 is the
  standard ELBO. Caveat: MNIST pixels are grayscale, not binary, so BCE with
  soft targets omits the continuous-Bernoulli normaliser; values are comparable
  within this convention only, not with binarised-MNIST literature.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

IMG_PIXELS = 28 * 28
DEFAULT_LATENT_DIM = 20
CHECKPOINT_FORMAT = 1


@dataclass(frozen=True)
class VAEConfig:
    """Everything needed to rebuild the architecture (stored in checkpoints)."""

    latent_dim: int = DEFAULT_LATENT_DIM
    hidden1: int = 512
    hidden2: int = 256


class MnistVAE(nn.Module):
    def __init__(self, config: VAEConfig | None = None):
        super().__init__()
        self.config = config or VAEConfig()
        c = self.config
        self.encoder = nn.Sequential(
            nn.Linear(IMG_PIXELS, c.hidden1), nn.ReLU(),
            nn.Linear(c.hidden1, c.hidden2), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(c.hidden2, c.latent_dim)
        self.fc_logvar = nn.Linear(c.hidden2, c.latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(c.latent_dim, c.hidden2), nn.ReLU(),
            nn.Linear(c.hidden2, c.hidden1), nn.ReLU(),
            nn.Linear(c.hidden1, IMG_PIXELS),  # logits, no sigmoid
        )

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x.flatten(1))
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """z = mu + sigma * eps, eps ~ N(0, I): differentiable w.r.t. mu, logvar."""
        eps = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, 1, 28, 28)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Pixel probabilities in [0, 1], shape [B, 1, 28, 28]."""
        return torch.sigmoid(self.decode_logits(z))

    def forward(self, x: torch.Tensor):
        """Returns ``(logits, mu, logvar)``; z is sampled with the global RNG."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode_logits(z), mu, logvar

    @torch.no_grad()
    def sample(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Decode ``n`` draws from the prior N(0, I). Pass a CPU generator for seeding."""
        p = next(self.parameters())
        z = torch.randn(n, self.latent_dim, generator=generator).to(p.device, p.dtype)
        return self.decode(z)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction: decode the posterior MEAN (no sampling)."""
        mu, _ = self.encode(x)
        return self.decode(mu)

    @torch.no_grad()
    def interpolate(self, z_a: torch.Tensor, z_b: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """Decode a straight line in the full latent space from ``z_a`` to ``z_b``.

        ``z_a``/``z_b`` are ``[latent_dim]`` vectors (e.g. posterior means of two
        encoded images, or two prior samples). Returns ``[steps, 1, 28, 28]``.
        Works for any latent_dim; nothing is limited to 2-D.
        """
        if steps < 2:
            raise ValueError("steps must be >= 2")
        t = torch.linspace(0.0, 1.0, steps, device=z_a.device, dtype=z_a.dtype).unsqueeze(1)
        return self.decode(z_a.unsqueeze(0) * (1 - t) + z_b.unsqueeze(0) * t)


def elbo_terms(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Per-example ``[B]`` terms (nats): ``recon``, ``kl``, ``neg_elbo``."""
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").flatten(1).sum(1)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
    return {"recon": recon, "kl": kl, "neg_elbo": recon + beta * kl}


def vae_loss(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Batch-mean (scalar) ``recon``, ``kl``, ``neg_elbo``; ``loss`` = ``neg_elbo``."""
    t = {k: v.mean() for k, v in elbo_terms(x, logits, mu, logvar, beta).items()}
    t["loss"] = t["neg_elbo"]
    return t


# --------------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path | str, model: MnistVAE, extra: Optional[dict] = None) -> None:
    """Save ``state_dict`` + architecture config (+ plain-data ``extra``). No pickled models."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(model.config),
        "state_dict": state,
        "extra": extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path | str, device: str | torch.device = "cpu") -> Tuple[MnistVAE, dict]:
    """Rebuild the model from a checkpoint (``weights_only=True``); returns ``(model.eval(), extra)``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")
    model = MnistVAE(VAEConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload["extra"]
