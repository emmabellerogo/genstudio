"""Generate a seeded sample gallery and a denoising-trajectory figure from a DDPM checkpoint.

    .venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/full \\
        --sampler ddpm                      # all T steps, ancestral
    .venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/full \\
        --sampler ddim --steps 50 --eta 0   # reduced-step DDIM on the trained schedule

Separate from training: it only RELOADS a checkpoint (default ``best.pt``, EMA weights).
File names carry the checkpoint, its epoch and the sampler settings, e.g.
``samples_best-ep37_ddim_50steps_eta0_seed0_ema.png``, so galleries from different
checkpoints/epochs/samplers never overwrite each other (use ``--checkpoint latest`` to
inspect intermediate galleries during training). Metadata (sampler,
steps, eta, timestep selection, clipping, seed, weights) is written next to the images.
Smoke runs get a red banner. No claim is made that fewer-step quality matches full-step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch

from api.mnist_ddpm import DiffusionSchedule, load_checkpoint, sample_images
from api.mnist_vae_artifacts import BANNER, add_header, tensor_grid


def _to01(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1) / 2


def generate(
    run_dir: Path,
    *,
    checkpoint: str = "best",
    weights: str = "ema",
    seed: int = 0,
    n_samples: int = 64,
    sampler: str = "ddpm",
    steps: Optional[int] = None,
    eta: Optional[float] = None,
    clip_x0: bool = True,
    n_traj: int = 8,
    traj_points: int = 10,
    device: str = "cpu",
) -> dict:
    if n_samples < 32:
        raise ValueError("need at least 32 samples")
    if not 1 <= n_traj <= n_samples:
        raise ValueError("n_traj must be in [1, n_samples]")
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.json"
    smoke = bool(json.loads(cfg_path.read_text()).get("smoke")) if cfg_path.exists() else False
    ckpt = run_dir / f"{checkpoint}.pt"
    net, cfg, extra = load_checkpoint(ckpt, weights=weights, device=device)
    schedule = DiffusionSchedule(cfg)

    if sampler == "ddpm":
        if steps not in (None, cfg.timesteps) or eta not in (None, 1.0):
            raise ValueError("--sampler ddpm is ancestral with all T steps and eta=1; use --sampler ddim to change them")
        steps, eta = cfg.timesteps, 1.0
    elif sampler == "ddim":
        steps = 50 if steps is None else steps
        eta = 0.0 if eta is None else eta
    else:
        raise ValueError("sampler must be 'ddpm' or 'ddim'")

    res = sample_images(
        net, schedule, n_samples, steps=steps, eta=eta, seed=seed, clip_x0=clip_x0,
        trajectory_points=traj_points, device=device,
    )
    epoch = extra.get("best_epoch") if checkpoint == "best" else extra.get("epoch")
    stem = f"{checkpoint}-ep{epoch}_{sampler}_{steps}steps_eta{eta:g}_seed{seed}_{weights}"
    tag = f"{BANNER} | " if smoke else ""
    desc = f"{res.metadata['sampler']} {steps} steps, eta={eta:g}, clip_x0={clip_x0}, {weights} weights, seed {seed}"

    add_header(tensor_grid(res.images, ncols=8), f"{tag}{desc} (n={n_samples})", smoke).save(
        run_dir / f"samples_{stem}.png"
    )

    rows = []
    for j in range(n_traj):
        rows.append(torch.stack([_to01(s["x_t"][j]) for s in res.trajectory]))
        rows.append(torch.stack([_to01(s["x0_pred"][j]) for s in res.trajectory]))
    cols = [s["timestep"] for s in res.trajectory]
    add_header(
        tensor_grid(torch.cat(rows), ncols=len(cols)),
        f"{tag}x_t (odd rows) / predicted x0 (even rows); columns t={cols}; {desc}",
        smoke,
    ).save(run_dir / f"trajectory_{stem}.png")

    manifest = {
        "checkpoint": str(ckpt),
        "weights": weights,
        "checkpoint_best_epoch": extra.get("best_epoch"),
        "checkpoint_val_loss_raw": extra.get("val_loss_raw"),
        "checkpoint_val_loss_ema": extra.get("val_loss_ema"),
        "smoke": smoke,
        "n_samples": n_samples,
        "trajectory": {"n_samples_shown": n_traj, "columns_timesteps": cols},
        "device": device,
        "sampling": res.metadata,
        "files": [f"samples_{stem}.png", f"trajectory_{stem}.png"],
    }
    (run_dir / f"manifest_{stem}.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: Optional[list] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", choices=["best", "latest"], default="best")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm")
    p.add_argument("--steps", type=int, default=None, help="ddim only (default 50); ddpm always uses all T")
    p.add_argument("--eta", type=float, default=None, help="ddim only (default 0 = deterministic)")
    p.add_argument("--no-clip-x0", action="store_true", help="do not clamp predicted x0 to [-1, 1]")
    p.add_argument("--n-traj", type=int, default=8)
    p.add_argument("--traj-points", type=int, default=10)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    a = p.parse_args(argv)
    m = generate(
        a.run_dir, checkpoint=a.checkpoint, weights=a.weights, seed=a.seed, n_samples=a.n_samples,
        sampler=a.sampler, steps=a.steps, eta=a.eta, clip_x0=not a.no_clip_x0,
        n_traj=a.n_traj, traj_points=a.traj_points, device=a.device,
    )
    print(json.dumps({k: v for k, v in m.items() if k != "sampling"}, indent=2))
    print(f"sampler={m['sampling']['sampler']} steps={m['sampling']['steps']} eta={m['sampling']['eta']}")


if __name__ == "__main__":
    main()
