"""Small DDPM for MNIST (GenStudio): U-Net, noise schedule, loss, samplers, checkpoints.

Pure torch -- no FastAPI, Supabase, or dataset code.

Conventions
-----------
* Datasets give images in [0, 1]; this module rescales to [-1, 1] INSIDE the loss
  (``x = 2*x01 - 1``) and maps samples back to [0, 1] on output.
* Timesteps are 0-indexed: ``t in {0, ..., T-1}``. Index ``t`` uses ``alpha_bar[t]``
  both in training (``q_sample``) and in sampling, and is the value fed to the
  network. "Step t=0" is the least noisy level (``alpha_bar[0] = 1 - beta[0]``).
  The textbook t=1..T is this index plus one.
* Schedule: linear betas, ``alpha = 1 - beta``, ``alpha_bar[t] = prod_{s<=t} alpha[s]``.

Training objective ("simple" loss of Ho et al. 2020)
----------------------------------------------------
Forward marginal: ``x_t = sqrt(ab_t) x_0 + sqrt(1-ab_t) eps``, ``eps ~ N(0, I)``.
Loss: ``mean over pixels of (eps - eps_theta(x_t, t))^2``, averaged over examples,
with ``t`` uniform on {0..T-1}. This is the variational bound with the per-step
weights dropped.

Sampling (one code path for DDPM and DDIM)
------------------------------------------
Pick a strictly decreasing subsequence ``tau_0 = T-1 > ... > tau_{S-1} = 0`` of the
TRAINED timesteps. A transition from ``tau_i`` to ``tau_{i+1}`` uses the trained
alpha_bars at those two indices (never the per-step beta of an adjacent step), and
the last transition goes to ``alpha_bar_prev = 1`` (clean x_0):

    x0_hat  = (x_t - sqrt(1-ab_t) * eps_theta) / sqrt(ab_t)      [clipped to [-1,1] if clip_x0]
    eps_hat = (x_t - sqrt(ab_t) * x0_hat) / sqrt(1-ab_t)         [recomputed when clipped,
                                                                  so x_t = sqrt(ab_t) x0_hat
                                                                  + sqrt(1-ab_t) eps_hat holds]
    sigma   = eta * sqrt((1-ab_prev)/(1-ab_t)) * sqrt(1 - ab_t/ab_prev)
    x_prev  = sqrt(ab_prev) x0_hat + sqrt(1-ab_prev-sigma^2) eps_hat + sigma * z

With ``steps = T`` and ``eta = 1`` this is exactly the DDPM ancestral posterior
``q(x_{t-1} | x_t, x0_hat)`` with variance ``beta_tilde_t`` (verified in tests,
including the final step, which has sigma = 0 and returns x0_hat). With fewer steps
it is the generalised DDIM update (Song et al. 2021, eq. 12) on the trained
schedule; ``eta = 0`` is deterministic DDIM. Reduced-step quality is NOT assumed to
match full-step quality; that has to be measured.
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

IMG_SIZE = 28
CHECKPOINT_FORMAT = 1


# ------------------------------------------------------------------------ config
@dataclass(frozen=True)
class DDPMConfig:
    """Schedule + architecture; stored in every checkpoint and used to rebuild both."""

    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    schedule: str = "linear"
    base_channels: int = 32
    channel_mults: Tuple[int, ...] = (1, 2, 4)  # resolutions 28 -> 14 -> 7
    attention: bool = True  # one self-attention layer at the 7x7 bottleneck

    def __post_init__(self):
        object.__setattr__(self, "channel_mults", tuple(int(m) for m in self.channel_mults))
        if self.schedule != "linear":
            raise ValueError(f"unsupported schedule {self.schedule!r} (only 'linear')")
        if self.timesteps < 2:
            raise ValueError("timesteps must be >= 2")
        if not 0 < self.beta_start < self.beta_end < 1:
            raise ValueError("need 0 < beta_start < beta_end < 1")
        if not 1 <= len(self.channel_mults) <= 3:
            raise ValueError("channel_mults must have 1-3 entries (28 -> 14 -> 7)")
        if self.base_channels % 8 or self.base_channels < 8:
            raise ValueError("base_channels must be a positive multiple of 8 (GroupNorm(8, .))")


# ---------------------------------------------------------------------- schedule
class DiffusionSchedule:
    """float64 master copy of the noise schedule (CPU); gathered per batch as needed."""

    def __init__(self, cfg: DDPMConfig):
        self.T = cfg.timesteps
        self.betas = torch.linspace(cfg.beta_start, cfg.beta_end, self.T, dtype=torch.float64)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_list: List[float] = self.alpha_bars.tolist()
        # computed in float64 BEFORE casting: 1 - alpha_bar is ~1e-4 at t=0, and float32 loses digits there
        self.sqrt_alpha_bars = self.alpha_bars.sqrt()
        self.sqrt_one_minus_alpha_bars = (1.0 - self.alpha_bars).sqrt()

    def gather(self, arr: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """``arr[t]`` as ``[B,1,1,1]`` on ``like``'s device/dtype.

        ``arr`` is a float64 CPU master (MPS has no float64). It is cast to ``like.dtype``
        ON THE CPU once, then cached on the target device, so each call is a pure
        on-device index (no device->CPU sync, no float64 on the accelerator).
        """
        key = (id(arr), str(like.device), like.dtype)
        cache = self.__dict__.setdefault("_dev_cache", {})
        if key not in cache:
            cache[key] = arr.to(dtype=like.dtype).to(like.device)
        return cache[key][t.to(like.device)].view(-1, 1, 1, 1)


def q_sample(schedule: DiffusionSchedule, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Forward process: ``x_t = sqrt(ab_t) x0 + sqrt(1-ab_t) noise`` (x0 in [-1,1])."""
    sq_ab = schedule.gather(schedule.sqrt_alpha_bars, t, x0)
    sq_1m = schedule.gather(schedule.sqrt_one_minus_alpha_bars, t, x0)
    return sq_ab * x0 + sq_1m * noise


def diffusion_loss(
    net: Callable, schedule: DiffusionSchedule, x01: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Per-example noise-prediction MSE ``[B]`` (mean over pixels). ``x01`` is in [0,1]."""
    x0 = x01 * 2.0 - 1.0
    pred = net(q_sample(schedule, x0, t, noise), t)
    return (pred - noise).pow(2).flatten(1).mean(1)


# ------------------------------------------------------------------------- U-Net
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Single-head spatial self-attention (used only at the 7x7 bottleneck)."""

    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)  # each [b, c, n]
        scores = torch.einsum("bcn,bcm->bnm", q, k) / math.sqrt(c)
        out = torch.einsum("bcm,bnm->bcn", v, scores.softmax(dim=-1)).reshape(b, c, h, w)
        return x + self.proj(out)


class Upsample(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    """eps-prediction U-Net for [B,1,28,28]; ``forward(x_t, t_index)`` -> same shape."""

    def __init__(self, cfg: DDPMConfig):
        super().__init__()
        self.cfg = cfg
        chs = [cfg.base_channels * m for m in cfg.channel_mults]
        n = len(chs)
        tdim = cfg.base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.base_channels, tdim), nn.SiLU(), nn.Linear(tdim, tdim)
        )
        self.conv_in = nn.Conv2d(1, chs[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = chs[0]
        for i, ch in enumerate(chs):
            self.down_blocks.append(ResBlock(prev, ch, tdim))
            self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1) if i < n - 1 else nn.Identity())
            prev = ch

        self.mid1 = ResBlock(chs[-1], chs[-1], tdim)
        self.mid_attn = SelfAttention(chs[-1]) if cfg.attention else nn.Identity()
        self.mid2 = ResBlock(chs[-1], chs[-1], tdim)

        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, ch in enumerate(chs):  # index i = resolution level; used in reverse order
            self.up_blocks.append(ResBlock(2 * ch, ch, tdim))  # concat with the level-i skip
            self.ups.append(Upsample(ch, chs[i - 1]) if i > 0 else nn.Identity())

        self.out_norm = nn.GroupNorm(8, chs[0])
        self.out_conv = nn.Conv2d(chs[0], 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.cfg.base_channels))
        h = self.conv_in(x)
        skips = []
        for blk, down in zip(self.down_blocks, self.downs):
            h = blk(h, emb)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for i in reversed(range(len(self.up_blocks))):
            h = self.up_blocks[i](torch.cat([h, skips[i]], dim=1), emb)
            h = self.ups[i](h)
        return self.out_conv(F.silu(self.out_norm(h)))


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# --------------------------------------------------------------------------- EMA
class EMA:
    """Exponential moving average of a network's weights.

    Uses a warm-up ``decay_n = min(decay, (1+n)/(10+n))`` so short runs are not
    dominated by the random initial weights. The EMA copy is what gets sampled from.
    """

    def __init__(self, net: nn.Module, decay: float = 0.999):
        self.net = copy.deepcopy(net).eval().requires_grad_(False)
        self.decay = decay
        self.num_updates = 0

    @torch.no_grad()
    def update(self, net: nn.Module) -> None:
        self.num_updates += 1
        n = self.num_updates
        d = min(self.decay, (1.0 + n) / (10.0 + n))
        for e, p in zip(self.net.parameters(), net.parameters()):
            e.lerp_(p, 1.0 - d)  # e = d*e + (1-d)*p
        for eb, b in zip(self.net.buffers(), net.buffers()):
            eb.copy_(b)


# ---------------------------------------------------------------------- samplers
def select_timesteps(T: int, steps: int) -> List[int]:
    """Uniformly spaced, strictly decreasing subsequence of {T-1, ..., 0}.

    ``round(linspace(T-1, 0, steps))``: always starts at T-1 and (for steps>=2) ends
    at 0. ``steps == T`` gives every step. ``steps == 1`` is the single jump T-1 -> clean.
    """
    if not 1 <= steps <= T:
        raise ValueError(f"steps must be in [1, {T}], got {steps}")
    ts = torch.linspace(T - 1, 0, steps, dtype=torch.float64).round().long().tolist()
    ts = list(dict.fromkeys(ts))
    assert len(ts) == steps and all(a > b for a, b in zip(ts, ts[1:]))
    return ts


def step_sigma(ab_t: float, ab_prev: float, eta: float) -> float:
    """DDIM noise scale; equals sqrt(beta_tilde_t) when eta=1 and ab_prev is the adjacent step."""
    return eta * math.sqrt((1.0 - ab_prev) / (1.0 - ab_t)) * math.sqrt(max(1.0 - ab_t / ab_prev, 0.0))


def reverse_step(
    x_t: torch.Tensor,
    eps_pred: torch.Tensor,
    ab_t: float,
    ab_prev: float,
    eta: float,
    noise: Optional[torch.Tensor],
    clip_x0: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One transition ``x_t -> x_prev`` (see module docstring). Returns ``(x_prev, x0_hat)``.

    ``ab_prev = 1.0`` is the final transition to clean x_0 (sigma = 0, x_prev = x0_hat).
    ``noise`` is required only when sigma > 0.
    """
    sq_ab, sq_1m = math.sqrt(ab_t), math.sqrt(1.0 - ab_t)
    x0 = (x_t - sq_1m * eps_pred) / sq_ab
    eps = eps_pred
    if clip_x0:
        x0 = x0.clamp(-1.0, 1.0)
        eps = (x_t - sq_ab * x0) / sq_1m  # keep x_t = sqrt(ab) x0 + sqrt(1-ab) eps consistent
    sigma = step_sigma(ab_t, ab_prev, eta)
    dir_coef = math.sqrt(max(1.0 - ab_prev - sigma**2, 0.0))
    x_prev = math.sqrt(ab_prev) * x0 + dir_coef * eps
    if sigma > 0.0:
        if noise is None:
            raise ValueError("noise required when sigma > 0")
        x_prev = x_prev + sigma * noise
    return x_prev, x0


@dataclass
class SampleResult:
    images: torch.Tensor  # [N,1,28,28] in [0,1], CPU
    metadata: dict
    trajectory: List[dict]  # entries: {"timestep": int | "final", "x_t", "x0_pred"} in [-1,1], CPU


@torch.no_grad()
def sample_images(
    net: Callable,
    schedule: DiffusionSchedule,
    n: int,
    *,
    steps: Optional[int] = None,
    eta: float = 1.0,
    seed: int = 0,
    clip_x0: bool = True,
    trajectory_points: int = 0,
    device: str | torch.device = "cpu",
    x_T: Optional[torch.Tensor] = None,
) -> SampleResult:
    """Seeded sampling. All noise comes from one CPU ``torch.Generator(seed)``.

    ``steps=None`` means all T steps. ``trajectory_points=K>=2`` records K evenly
    spaced loop steps (state ENTERING the step: x_t and the predicted x0 at that
    timestep) plus a final entry for the clean result.

    ``x_T`` (``[n,1,28,28]``, only with ``eta=0``) supplies the initial noise, so a
    batch can use one seed per image (``api.evaluation``); ``seed`` is then unused.
    """
    T = schedule.T
    steps = T if steps is None else steps
    ts = select_timesteps(T, steps)
    ab = schedule.alpha_bars_list
    g = torch.Generator().manual_seed(seed)
    was_training = net.training if isinstance(net, nn.Module) else None
    if isinstance(net, nn.Module):
        net.eval()

    rec_idx = set()
    if trajectory_points:
        if trajectory_points < 2:
            raise ValueError("trajectory_points must be >= 2 (or 0)")
        rec_idx = set(torch.linspace(0, steps - 1, trajectory_points).round().long().tolist())
    trajectory: List[dict] = []

    if x_T is None:
        x = torch.randn(n, 1, IMG_SIZE, IMG_SIZE, generator=g).to(device)
    else:
        if eta != 0 or x_T.shape != (n, 1, IMG_SIZE, IMG_SIZE):
            raise ValueError("x_T needs eta=0 and shape [n,1,28,28]")
        x = x_T.to(device)
    for i, tau in enumerate(ts):
        ab_t = ab[tau]
        ab_prev = ab[ts[i + 1]] if i + 1 < len(ts) else 1.0
        eps = net(x, torch.full((n,), tau, device=x.device, dtype=torch.long))
        sigma = step_sigma(ab_t, ab_prev, eta)
        noise = torch.randn(x.shape, generator=g).to(x.device) if sigma > 0.0 else None
        x_prev, x0 = reverse_step(x, eps, ab_t, ab_prev, eta, noise, clip_x0)
        if i in rec_idx:
            trajectory.append({"timestep": tau, "x_t": x.detach().cpu(), "x0_pred": x0.detach().cpu()})
        x = x_prev
    x = x.clamp(-1.0, 1.0)
    if trajectory_points:
        trajectory.append({"timestep": "final", "x_t": x.cpu(), "x0_pred": x.cpu()})
    if was_training:
        net.train()

    exact_ddpm = steps == T and eta == 1.0
    metadata = {
        "sampler": "ddpm_ancestral" if exact_ddpm else "ddim",
        "sampler_detail": (
            "DDPM ancestral, posterior variance beta_tilde_t, all trained steps"
            if exact_ddpm
            else "generalised DDIM (Song et al. 2021, eq. 12) on the trained alpha_bar schedule; "
            "NOT the DDPM ancestral sampler"
        ),
        "steps": steps,
        "eta": eta,
        "num_train_timesteps": T,
        "timestep_selection": "uniform: round(linspace(T-1, 0, steps)), 0-indexed trained timesteps",
        "timesteps": ts,
        "final_transition": "last step uses alpha_bar_prev=1 (sigma=0): x_prev = x0_hat",
        "clip_x0": clip_x0,
        "clip_convention": "x0_hat clamped to [-1,1], eps recomputed from clamped x0_hat" if clip_x0 else "none",
        "seed": seed,
        "noise_source": "CPU torch.Generator(seed): x_T first, then per-step noise in order",
        "equivalent_to_ddpm_ancestral": exact_ddpm,
        "quality_note": "no claim that fewer-step samples match full-step quality; measure it",
    }
    return SampleResult(images=(x.cpu() + 1.0) / 2.0, metadata=metadata, trajectory=trajectory)


# ------------------------------------------------------------------- checkpoints
def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: Path | str,
    unet: nn.Module,
    ema_unet: nn.Module,
    cfg: DDPMConfig,
    extra: Optional[dict] = None,
    training_state: Optional[dict] = None,
) -> None:
    """state_dicts (raw + EMA) + config (+ plain-data extra, + resumable training state)."""
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(cfg),
        "state_dict": {k: v.detach().cpu() for k, v in unet.state_dict().items()},
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_unet.state_dict().items()},
        "extra": extra or {},
    }
    if training_state is not None:
        payload["training"] = training_state
    _atomic_save(payload, Path(path))


def read_checkpoint(path: Path | str) -> dict:
    """Raw payload dict, loaded with ``weights_only=True`` (no pickled objects)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")
    return payload


def load_checkpoint(
    path: Path | str, weights: str = "ema", device: str | torch.device = "cpu"
) -> Tuple[UNet, DDPMConfig, dict]:
    """Rebuild ``(unet.eval(), config, extra)``; ``weights`` is ``"ema"`` or ``"raw"``."""
    if weights not in ("ema", "raw"):
        raise ValueError("weights must be 'ema' or 'raw'")
    payload = read_checkpoint(path)
    cfg = DDPMConfig(**payload["model_config"])
    unet = UNet(cfg)
    unet.load_state_dict(payload["ema_state_dict" if weights == "ema" else "state_dict"])
    return unet.to(device).eval(), cfg, payload["extra"]
