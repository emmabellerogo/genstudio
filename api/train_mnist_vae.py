"""Local MNIST VAE training CLI (no FastAPI, no Supabase).

    .venv/bin/python -m api.train_mnist_vae --help

Model selection uses VALIDATION negative ELBO only; the official test set is
never loaded here. Writes to ``<output-dir>/<run-name>/``:

    best.pt            state_dict + model config + best-epoch info (weights_only-loadable)
    config.json        all CLI/training settings incl. early stopping, device, versions
    metrics.json/.csv  per-epoch train/val recon, KL, negative ELBO, ELBO, seconds
    elbo_curve.png     ELBO (= -negative ELBO) vs epoch, train and validation

Reproducibility: the seed fixes weight init, reparameterisation noise, and data
shuffling, so a rerun on the SAME device/torch build should match closely. It is
NOT bitwise-guaranteed, and CPU vs Apple MPS results will differ numerically.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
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
from api.mnist_vae import DEFAULT_LATENT_DIM, MnistVAE, VAEConfig, save_checkpoint, vae_loss

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "mnist_vae"
METRIC_KEYS = ("recon", "kl", "neg_elbo")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is not available")
    return torch.device(name)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)  # seeds CPU and (if used) MPS global generators


def run_epoch(
    model: MnistVAE,
    loader: DataLoader,
    device: torch.device,
    beta: float = 1.0,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, float]:
    """One pass over ``loader``. Returns SAMPLE-WEIGHTED means (nats/image).

    Each batch contributes (batch-mean * batch_size); the total is divided by the
    number of examples seen, so a smaller final batch is weighted correctly.
    """
    train = optimizer is not None
    model.train(train)
    totals = {k: 0.0 for k in METRIC_KEYS}
    n = 0
    with torch.set_grad_enabled(train):
        for x, _ in loader:
            x = x.to(device)
            logits, mu, logvar = model(x)
            terms = vae_loss(x, logits, mu, logvar, beta)
            if train:
                optimizer.zero_grad(set_to_none=True)
                terms["loss"].backward()
                optimizer.step()
            b = x.shape[0]
            n += b
            for k in METRIC_KEYS:
                totals[k] += terms[k].item() * b
    if n == 0:
        raise ValueError("empty loader")
    out = {k: totals[k] / n for k in METRIC_KEYS}
    out["elbo"] = -out["neg_elbo"]
    return out


def train(
    model: MnistVAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    run_dir: Path,
    *,
    lr: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    beta: float = 1.0,
    extra_config: Optional[dict] = None,
    log=print,
) -> List[dict]:
    """Train; keep the checkpoint with the lowest validation negative ELBO."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[dict] = []
    best = float("inf")
    best_epoch = 0
    stale = 0
    stopped_early = False
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        tr = run_epoch(model, train_loader, device, beta, opt)
        va = run_epoch(model, val_loader, device, beta)
        row = {"epoch": epoch, "epoch_seconds": time.perf_counter() - t0}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        history.append(row)

        improved = va["neg_elbo"] < best - min_delta
        if improved:
            best, best_epoch, stale = va["neg_elbo"], epoch, 0
            save_checkpoint(
                run_dir / "best.pt",
                model,
                extra={
                    "best_epoch": epoch,
                    "val": va,
                    "train": tr,
                    "seed": (extra_config or {}).get("seed"),
                    "smoke": (extra_config or {}).get("smoke", False),
                },
            )
        else:
            stale += 1
        log(
            f"epoch {epoch:3d} | train -ELBO {tr['neg_elbo']:.3f} | val -ELBO {va['neg_elbo']:.3f} "
            f"(recon {va['recon']:.3f} + KL {va['kl']:.3f}) | {row['epoch_seconds']:.1f}s"
            f"{'  *best*' if improved else ''}"
        )
        if patience > 0 and stale >= patience:
            stopped_early = True
            log(f"early stopping: no val improvement > {min_delta} for {patience} epochs")
            break

    total = time.perf_counter() - t_start
    summary = {
        "best_epoch": best_epoch,
        "best_val_neg_elbo": best,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "total_training_seconds": total,
    }
    write_metrics(run_dir, history, summary)
    plot_elbo_curve(run_dir / "elbo_curve.png", history, best_epoch, bool((extra_config or {}).get("smoke")))
    return history


def write_metrics(run_dir: Path, history: List[dict], summary: dict) -> None:
    units = {
        "units": "nats per image (summed over features, averaged over examples)",
        "signs": "recon>=0, kl>=0, neg_elbo=recon+beta*kl (minimised), elbo=-neg_elbo (maximised, <=0)",
    }
    (run_dir / "metrics.json").write_text(
        json.dumps({**units, "summary": summary, "epochs": history}, indent=2)
    )
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def plot_elbo_curve(path: Path, history: List[dict], best_epoch: int, smoke: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep, [h["train_elbo"] for h in history], marker="o", label="train ELBO")
    ax.plot(ep, [h["val_elbo"] for h in history], marker="o", label="validation ELBO")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("ELBO (nats / image, higher is better)")
    title = "MNIST VAE ELBO"
    if smoke:
        title = "SMOKE TEST - NOT A TRAINED MODEL\n" + title
    ax.set_title(title, color="red" if smoke else "black")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_loaders(args) -> Dict[str, DataLoader]:
    """Train/val only (test set is deliberately not loaded). Subsets = first N of each split."""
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
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
    p.add_argument("--beta", type=float, default=1.0, help="KL weight; 1.0 = standard ELBO")
    p.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    p.add_argument("--patience", type=int, default=10, help="epochs without val improvement before stopping; 0 disables")
    p.add_argument("--min-delta", type=float, default=0.0, help="min val neg-ELBO decrease that counts as improvement")
    p.add_argument("--val-size", type=int, default=DEFAULT_VAL_SIZE)
    p.add_argument("--train-subset", type=int, default=0, help="use only first N training images (0 = all)")
    p.add_argument("--val-subset", type=int, default=0, help="use only first N validation images (0 = all)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="label outputs as a smoke test, NOT a trained model")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    loaders = build_loaders(args)
    model = MnistVAE(VAEConfig(latent_dim=args.latent_dim)).to(device)

    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "resolved_device": str(device),
        "n_train": len(loaders["train"].dataset),
        "n_val": len(loaders["val"].dataset),
        "early_stopping": {"patience": args.patience, "min_delta": args.min_delta, "monitor": "val_neg_elbo"},
        "selection_metric": "validation negative ELBO (test set not used)",
        "torch_version": torch.__version__,
        "model_config": model.config.__dict__,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    if args.smoke:
        (run_dir / "SMOKE_NOT_FINAL.txt").write_text(
            "SMOKE TEST ONLY. Tiny data subset, <=2 epochs. This checkpoint is NOT the\n"
            "final trained model and says nothing about convergence or sample quality.\n"
        )
    print(f"run dir: {run_dir}\ndevice: {device} | train {config['n_train']} / val {config['n_val']} images")

    history = train(
        model, loaders["train"], loaders["val"], device, run_dir,
        lr=args.lr, max_epochs=args.max_epochs, patience=args.patience,
        min_delta=args.min_delta, beta=args.beta, extra_config=config,
    )
    total = sum(h["epoch_seconds"] for h in history)
    print(f"done: {len(history)} epochs, {total:.1f}s -> {run_dir}")


if __name__ == "__main__":
    main()
