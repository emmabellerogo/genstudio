"""Generate sample/reconstruction galleries from a saved best checkpoint.

    .venv/bin/python -m api.mnist_vae_artifacts --run-dir artifacts/mnist_vae/full

Separate from training: it only RELOADS ``best.pt`` (chosen earlier by validation
negative ELBO). Held-out TEST images are used here purely for display of
reconstructions; they never influence checkpoint selection.

Outputs (in the run dir): ``samples.png`` (seeded prior samples),
``reconstructions.png`` (originals above posterior-mean reconstructions) and
``artifacts_manifest.json``. Runs whose config says ``smoke`` get a red banner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
from PIL import Image, ImageDraw

from api.mnist_data import DEFAULT_DATA_DIR, load_mnist
from api.mnist_vae import load_checkpoint

BANNER = "SMOKE TEST - NOT A TRAINED MODEL"


def tensor_grid(imgs: torch.Tensor, ncols: int, scale: int = 3, pad: int = 2) -> Image.Image:
    """Tile ``[N,1,28,28]`` images in [0,1] into one grayscale PIL image."""
    n = imgs.shape[0]
    nrows = (n + ncols - 1) // ncols
    cell = 28 * scale
    canvas = Image.new("L", (ncols * (cell + pad) + pad, nrows * (cell + pad) + pad), 128)
    arr = (imgs.clamp(0, 1) * 255).round().to(torch.uint8).squeeze(1).cpu().numpy()
    for i in range(n):
        tile = Image.fromarray(arr[i]).resize((cell, cell), Image.NEAREST)
        canvas.paste(tile, (pad + (i % ncols) * (cell + pad), pad + (i // ncols) * (cell + pad)))
    return canvas


def add_header(img: Image.Image, text: str, red: bool) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + 22), (255, 255, 255))
    out.paste(img.convert("RGB"), (0, 22))
    ImageDraw.Draw(out).text((4, 5), text, fill=(200, 0, 0) if red else (0, 0, 0))
    return out


def generate(run_dir: Path, seed: int, n_samples: int, n_recon: int, data_dir: Path, device: str = "cpu") -> dict:
    if n_samples < 32 or n_recon < 32:
        raise ValueError("need at least 32 samples and 32 reconstruction pairs")
    cfg_path = run_dir / "config.json"
    smoke = bool(json.loads(cfg_path.read_text()).get("smoke")) if cfg_path.exists() else False
    model, extra = load_checkpoint(run_dir / "best.pt", device=device)

    g = torch.Generator().manual_seed(seed)
    samples = model.sample(n_samples, generator=g)
    tag = f"{BANNER} | " if smoke else ""
    add_header(tensor_grid(samples, ncols=8), f"{tag}prior samples (seed {seed}, n={n_samples})", smoke).save(
        run_dir / "samples.png"
    )

    # Held-out official test set: the FIRST n_recon images (fixed, deterministic).
    _, test = load_mnist(data_dir, download=False)
    x = torch.stack([test[i][0] for i in range(n_recon)]).to(device)
    recon = model.reconstruct(x)  # posterior mean -> reproducible
    ncols = 8  # each group of 8 columns: a row of originals then the matching row of reconstructions
    rows = []
    for s in range(0, n_recon, ncols):
        rows += [x[s : s + ncols], recon[s : s + ncols]]
    # pad any short final chunk so rows align
    rows = [torch.cat([r, torch.zeros(ncols - len(r), 1, 28, 28, device=r.device)]) if len(r) < ncols else r for r in rows]
    add_header(
        tensor_grid(torch.cat(rows), ncols=ncols),
        f"{tag}test originals (odd rows) / posterior-mean reconstructions (even rows), first {n_recon} test images",
        smoke,
    ).save(run_dir / "reconstructions.png")

    manifest = {
        "checkpoint": str(run_dir / "best.pt"),
        "checkpoint_best_epoch": extra.get("best_epoch"),
        "checkpoint_val": extra.get("val"),
        "smoke": smoke,
        "sample_seed": seed,
        "n_samples": n_samples,
        "n_reconstruction_pairs": n_recon,
        "reconstruction_test_indices": f"0..{n_recon - 1} (official test set)",
        "reconstruction_mode": "posterior mean (deterministic)",
        "device": device,
        "files": ["samples.png", "reconstructions.png"],
    }
    (run_dir / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: Optional[list] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0, help="seed for prior samples")
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--n-recon", type=int, default=32)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    a = p.parse_args(argv)
    m = generate(a.run_dir, a.seed, a.n_samples, a.n_recon, a.data_dir, a.device)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
