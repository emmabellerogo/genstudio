"""Local MNIST DDPM training CLI (no FastAPI, no Supabase).

    .venv/bin/python -m api.train_mnist_ddpm --help

Which weights are used for what
-------------------------------
* TRAINING updates the raw U-Net; an EMA copy tracks it (``--ema-decay``).
* EVALUATION each epoch computes the validation noise-prediction MSE for BOTH raw and
  EMA weights, on identical fixed (timestep, noise) draws.
* SELECTION / early stopping uses ``--select-on`` (default ``ema``), because the EMA
  weights are the ones used for sampling. ``best.pt`` stores both weight sets.
* SAMPLING (artifact command) defaults to the EMA weights of ``best.pt``.
The official test set is never loaded here.

Validation is fixed: a dedicated CPU generator (``--val-seed``) is re-created at the
start of every validation pass, so every epoch sees the same timesteps and noise for
the same images; neither the global RNG nor the training RNG is touched.

Checkpoints in ``<output-dir>/<run-name>/``:
    best.pt    lowest selected validation loss (raw + EMA weights, config)
    latest.pt  end of the last finished epoch; resumable (``--resume``): optimizer, EMA
               state, epoch, history, early-stopping counters and RNG states
Also: config.json, metrics.json/.csv (per-epoch losses, seconds), loss_curve.png.

Reproducibility: the seed fixes init, timestep/noise draws (dedicated CPU generator),
and shuffling, so same-device, same-torch-build reruns should match closely. Not
bitwise-guaranteed; CPU vs Apple MPS differ numerically. The DDPM loss is noisy and
flattens early while sample quality keeps improving, so judge convergence from
samples too, not only from the loss curve.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from api.mnist_data import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_VAL_SIZE,
    load_mnist,
    make_loader,
    split_train_val,
)
from api.mnist_ddpm import (
    DDPMConfig,
    DiffusionSchedule,
    EMA,
    UNet,
    count_parameters,
    diffusion_loss,
    read_checkpoint,
    save_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "mnist_ddpm"
DEFAULT_VAL_SEED = 1234


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is not available")
    return torch.device(name)


def sync(device: torch.device) -> None:
    """Block until queued accelerator work finishes, so wall-clock timings are honest."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def train_epoch(
    unet: nn.Module,
    ema: EMA,
    schedule: DiffusionSchedule,
    loader: DataLoader,
    device: torch.device,
    opt: torch.optim.Optimizer,
    gen: torch.Generator,
    grad_clip: float,
) -> float:
    """One pass over ``loader``; returns the SAMPLE-WEIGHTED mean noise-MSE (partial last batch handled)."""
    unet.train()
    total, n = 0.0, 0
    for x, _ in loader:
        b = x.shape[0]
        x = x.to(device)
        t = torch.randint(0, schedule.T, (b,), generator=gen).to(device)
        noise = torch.randn(tuple(x.shape), generator=gen).to(device)
        loss = diffusion_loss(unet, schedule, x, t, noise).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(unet.parameters(), grad_clip)
        opt.step()
        ema.update(unet)
        total += loss.item() * b
        n += b
    if n == 0:
        raise ValueError("empty loader")
    return total / n


@torch.no_grad()
def eval_epoch(
    net: nn.Module,
    schedule: DiffusionSchedule,
    loader: DataLoader,
    device: torch.device,
    val_seed: int = DEFAULT_VAL_SEED,
) -> float:
    """Sample-weighted validation noise-MSE with FIXED timesteps/noise.

    A fresh private generator is seeded on every call, so repeated calls (and raw vs
    EMA within an epoch) see identical (t, noise) for the same batches (the loader must
    be unshuffled with a fixed batch size). Global and training RNG states are untouched.
    """
    net.eval()
    gen = torch.Generator().manual_seed(val_seed)
    total, n = 0.0, 0
    for x, _ in loader:
        b = x.shape[0]
        x = x.to(device)
        t = torch.randint(0, schedule.T, (b,), generator=gen).to(device)
        noise = torch.randn(tuple(x.shape), generator=gen).to(device)
        total += diffusion_loss(net, schedule, x, t, noise).mean().item() * b
        n += b
    if n == 0:
        raise ValueError("empty loader")
    return total / n


def fit(
    unet: nn.Module,
    ema: EMA,
    schedule: DiffusionSchedule,
    cfg: DDPMConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    run_dir: Path,
    *,
    lr: float,
    max_epochs: int,
    patience: int = 0,
    min_delta: float = 0.0,
    select_on: str = "ema",
    grad_clip: float = 1.0,
    seed: int = DEFAULT_SEED,
    val_seed: int = DEFAULT_VAL_SEED,
    resume: bool = False,
    smoke: bool = False,
    extra_config: Optional[dict] = None,
    log=print,
) -> List[dict]:
    """Train; write best.pt (lowest selected val loss) and resumable latest.pt every epoch."""
    if select_on not in ("ema", "raw"):
        raise ValueError("select_on must be 'ema' or 'raw'")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_p, latest_p = run_dir / "best.pt", run_dir / "latest.pt"
    if not resume and (best_p.exists() or latest_p.exists()):
        raise FileExistsError(f"{run_dir} already has checkpoints; use --resume or a new --run-name")

    opt = torch.optim.Adam(unet.parameters(), lr=lr)
    train_gen = torch.Generator().manual_seed(seed)
    history: List[dict] = []
    best, best_epoch, stale, elapsed_before, start_epoch = float("inf"), 0, 0, 0.0, 1

    if resume:
        if not latest_p.exists():
            raise FileNotFoundError(f"cannot resume: {latest_p} not found")
        st = read_checkpoint(latest_p)
        tr = st["training"]
        unet.load_state_dict(st["state_dict"])
        ema.net.load_state_dict(st["ema_state_dict"])
        ema.num_updates = tr["ema_num_updates"]
        opt.load_state_dict(tr["optimizer"])
        history = list(tr["history"])
        best, best_epoch, stale = tr["best_val"], tr["best_epoch"], tr["stale"]
        elapsed_before, start_epoch = tr["elapsed_seconds"], tr["epoch"] + 1
        train_gen.set_state(tr["rng"]["train_gen"])
        train_loader.generator.set_state(tr["rng"]["loader_gen"])
        torch.set_rng_state(tr["rng"]["torch_cpu"])
        log(f"resumed from {latest_p} at epoch {tr['epoch']} (optimizer lr from checkpoint)")

    t_start = time.perf_counter()
    stopped_early = False
    for epoch in range(start_epoch, max_epochs + 1):
        sync(device)
        t0 = time.perf_counter()
        train_loss = train_epoch(unet, ema, schedule, train_loader, device, opt, train_gen, grad_clip)
        sync(device)
        t1 = time.perf_counter()
        val_raw = eval_epoch(unet, schedule, val_loader, device, val_seed)
        val_ema = eval_epoch(ema.net, schedule, val_loader, device, val_seed)
        sync(device)
        t2 = time.perf_counter()
        selected = val_ema if select_on == "ema" else val_raw
        improved = selected < best - min_delta
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss_raw": val_raw,
                "val_loss_ema": val_ema,
                "epoch_seconds": t2 - t0,
                "train_seconds": t1 - t0,
                "val_seconds": t2 - t1,  # raw + EMA evaluation
            }
        )
        if improved:
            best, best_epoch, stale = selected, epoch, 0
            save_checkpoint(
                best_p, unet, ema.net, cfg,
                extra={
                    "best_epoch": epoch, "selected_on": f"val_loss_{select_on}",
                    "train_loss": train_loss, "val_loss_raw": val_raw, "val_loss_ema": val_ema,
                    "seed": seed, "smoke": smoke, "ema_decay": ema.decay,
                    "default_sampling_weights": "ema",
                },
            )
        else:
            stale += 1
        sync(device)
        elapsed = elapsed_before + (time.perf_counter() - t_start)
        save_checkpoint(
            latest_p, unet, ema.net, cfg,
            extra={"epoch": epoch, "seed": seed, "smoke": smoke, "ema_decay": ema.decay},
            training_state={
                "optimizer": opt.state_dict(),
                "ema_num_updates": ema.num_updates,
                "epoch": epoch,
                "history": history,
                "best_val": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "elapsed_seconds": elapsed,
                "rng": {
                    "train_gen": train_gen.get_state(),
                    "loader_gen": train_loader.generator.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                },
            },
        )
        log(
            f"epoch {epoch:3d} | train {train_loss:.4f} | val raw {val_raw:.4f} | val ema {val_ema:.4f} "
            f"| {history[-1]['epoch_seconds']:.1f}s{'  *best*' if improved else ''}"
        )
        if patience > 0 and stale >= patience:
            stopped_early = True
            log(f"early stopping: no {select_on} val improvement > {min_delta} for {patience} epochs")
            break

    sync(device)
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best,
        "selected_on": f"val_loss_{select_on}",
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "early_stopping": {"patience": patience, "min_delta": min_delta},
        "total_training_seconds": elapsed_before + (time.perf_counter() - t_start),
    }
    if history:
        write_metrics(run_dir, history, summary)
        plot_loss_curve(run_dir / "loss_curve.png", history, best_epoch, smoke)
    return history


def write_metrics(run_dir: Path, history: List[dict], summary: dict) -> None:
    info = {
        "units": "noise-prediction MSE: mean over pixels of (eps - eps_theta)^2, averaged over examples "
        "(dimensionless; eps has unit variance). Lower is better. Validation uses fixed t/noise draws.",
        "weights": "train_loss = raw weights during the epoch; val_loss_raw / val_loss_ema = end-of-epoch weights",
    }
    (run_dir / "metrics.json").write_text(json.dumps({**info, "summary": summary, "epochs": history}, indent=2))
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def plot_loss_curve(path: Path, history: List[dict], best_epoch: int, smoke: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep, [h["train_loss"] for h in history], marker="o", label="train (raw)")
    ax.plot(ep, [h["val_loss_raw"] for h in history], marker="o", label="validation (raw)")
    ax.plot(ep, [h["val_loss_ema"] for h in history], marker="o", label="validation (EMA)")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("noise-prediction MSE (lower is better)")
    title = "MNIST DDPM loss"
    if smoke:
        title = "SMOKE TEST - NOT A TRAINED MODEL\n" + title
    ax.set_title(title, color="red" if smoke else "black")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_loaders(args) -> Dict[str, DataLoader]:
    """Train/val only (the test set is deliberately not loaded). Subsets = first N of each split."""
    full_train, _test = load_mnist(args.data_dir, download=False)
    tr, va = split_train_val(full_train, val_size=args.val_size, seed=args.seed)
    if args.train_subset:
        tr = Subset(tr, range(min(args.train_subset, len(tr))))
    if args.val_subset:
        va = Subset(va, range(min(args.val_subset, len(va))))
    kw = dict(batch_size=args.batch_size, seed=args.seed, num_workers=args.num_workers)
    return {"train": make_loader(tr, shuffle=True, **kw), "val": make_loader(va, **kw)}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="full", help="subdirectory of --output-dir")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--val-seed", type=int, default=DEFAULT_VAL_SEED, help="seed for fixed validation t/noise")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-clip", type=float, default=1.0, help="max grad norm; 0 disables")
    p.add_argument("--select-on", choices=["ema", "raw"], default="ema", help="weights whose val loss selects best.pt")
    p.add_argument("--patience", type=int, default=0, help="epochs without improvement before stopping; 0 disables")
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--beta-start", type=float, default=1e-4)
    p.add_argument("--beta-end", type=float, default=0.02)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--attention", action=argparse.BooleanOptionalAction, default=True,
                   help="self-attention at the 7x7 bottleneck")
    p.add_argument("--val-size", type=int, default=DEFAULT_VAL_SIZE)
    p.add_argument("--train-subset", type=int, default=0, help="first N training images (0 = all)")
    p.add_argument("--val-subset", type=int, default=0, help="first N validation images (0 = all)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <run-dir>/latest.pt")
    p.add_argument("--smoke", action="store_true", help="label outputs as a smoke test, NOT a trained model")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = DDPMConfig(
        timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end,
        base_channels=args.base_channels, attention=args.attention,
    )
    resumed_from = None
    if args.resume:  # architecture/schedule come from the checkpoint, not the CLI
        st = read_checkpoint(run_dir / "latest.pt")
        cfg, resumed_from = DDPMConfig(**st["model_config"]), st["training"]["epoch"]

    torch.manual_seed(args.seed)  # network init
    loaders = build_loaders(args)
    unet = UNet(cfg).to(device)
    ema = EMA(unet, args.ema_decay)
    schedule = DiffusionSchedule(cfg)

    cfg_path = run_dir / "config.json"
    record = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "resolved_device": str(device),
        "n_train": len(loaders["train"].dataset),
        "n_val": len(loaders["val"].dataset),
        "model_config": cfg.__dict__ | {"channel_mults": list(cfg.channel_mults)},
        "n_parameters": count_parameters(unet),
        "early_stopping": {"patience": args.patience, "min_delta": args.min_delta, "monitor": f"val_loss_{args.select_on}"},
        "weights_policy": {
            "evaluated": "raw and EMA validation loss every epoch (fixed t/noise)",
            "selected_on": args.select_on,
            "default_for_sampling": "ema",
        },
        "selection_metric": "validation noise-prediction MSE (test set not used)",
        "torch_version": torch.__version__,
    }
    if args.resume and cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        old.setdefault("resumes", []).append(
            {"from_epoch": resumed_from, "max_epochs": args.max_epochs, "device": str(device)}
        )
        record = old
    (cfg_path).write_text(json.dumps(record, indent=2))
    if args.smoke:
        (run_dir / "SMOKE_NOT_FINAL.txt").write_text(
            "SMOKE TEST ONLY. Tiny data subset, <=2 epochs. This checkpoint is NOT the\n"
            "final trained model and says nothing about convergence or sample quality.\n"
        )
    print(
        f"run dir: {run_dir}\ndevice: {device} | train {record['n_train']} / val {record['n_val']} images "
        f"| U-Net parameters: {record['n_parameters']:,}"
    )

    history = fit(
        unet, ema, schedule, cfg, loaders["train"], loaders["val"], device, run_dir,
        lr=args.lr, max_epochs=args.max_epochs, patience=args.patience, min_delta=args.min_delta,
        select_on=args.select_on, grad_clip=args.grad_clip, seed=args.seed, val_seed=args.val_seed,
        resume=args.resume, smoke=args.smoke,
    )
    print(f"done: {len(history)} epochs total -> {run_dir}")


if __name__ == "__main__":
    main()
