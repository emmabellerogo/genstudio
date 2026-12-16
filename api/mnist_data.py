"""MNIST loading and preparation for GenStudio.

Nothing here touches the network at import time. Data is downloaded ONLY when
``load_mnist(..., download=True)`` is called explicitly (see ``python -m
api.mnist_data``). Everything else works on an already-cached copy.

Tensor contract: grayscale float32 images shaped ``[batch, 1, 28, 28]`` with
values in [0, 1]. Any model-specific scaling (e.g. DDPM's [-1, 1]) belongs in
the model code, not here.

Splits: the official 60,000-image training set is split deterministically
(seeded) into 55,000 train / 5,000 validation. The official 10,000-image test
set is never mixed in; it is reserved for final evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
# Git-ignored (see .gitignore).
DEFAULT_DATA_DIR = REPO_ROOT / "data"

DEFAULT_SEED = 42
DEFAULT_VAL_SIZE = 5_000
DEFAULT_BATCH_SIZE = 128
# 0 workers: avoids multiprocessing/spawn overhead and pitfalls on macOS.
DEFAULT_NUM_WORKERS = 0


def load_mnist(
    root: Path | str = DEFAULT_DATA_DIR, download: bool = False
) -> Tuple[Dataset, Dataset]:
    """Return ``(official_train, official_test)`` MNIST datasets.

    ``download=False`` (default) raises ``RuntimeError`` if the data is not
    already cached under ``root``; pass ``download=True`` to fetch it.
    """
    tf = transforms.ToTensor()  # uint8 [0,255] HxW -> float32 [1,H,W] in [0,1]
    train = datasets.MNIST(str(root), train=True, download=download, transform=tf)
    test = datasets.MNIST(str(root), train=False, download=download, transform=tf)
    return train, test


def load_mnist_test(root: Path | str = DEFAULT_DATA_DIR) -> Dataset:
    """Return only the official test split from the cache; never downloads.

    The training images are not read into memory. torchvision still requires all
    four official raw files to exist, and raises ``RuntimeError`` otherwise.
    """
    return datasets.MNIST(str(root), train=False, download=False, transform=transforms.ToTensor())


def split_train_val(
    dataset: Dataset, val_size: int = DEFAULT_VAL_SIZE, seed: int = DEFAULT_SEED
) -> Tuple[Subset, Subset]:
    """Deterministically split ``dataset`` into (train, validation) subsets.

    The same ``seed`` always yields the same disjoint partition; it uses its own
    ``torch.Generator`` so global RNG state is neither read nor changed.
    """
    n = len(dataset)  # type: ignore[arg-type]
    if not 0 < val_size < n:
        raise ValueError(f"val_size must be in (0, {n}), got {val_size}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    return Subset(dataset, perm[val_size:]), Subset(dataset, perm[:val_size])


def make_loader(
    dataset: Dataset,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = False,
    seed: int = DEFAULT_SEED,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> DataLoader:
    """Reproducible DataLoader: seeded shuffling, no pinned memory (CPU/MPS)."""
    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g,
        num_workers=num_workers,
        pin_memory=False,
    )


def make_loaders(
    root: Path | str = DEFAULT_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    val_size: int = DEFAULT_VAL_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    download: bool = False,
) -> Dict[str, DataLoader]:
    """Return ``{"train", "val", "test"}`` loaders. Only train is shuffled."""
    full_train, test = load_mnist(root, download=download)
    train, val = split_train_val(full_train, val_size=val_size, seed=seed)
    kw = dict(batch_size=batch_size, seed=seed, num_workers=num_workers)
    return {
        "train": make_loader(train, shuffle=True, **kw),
        "val": make_loader(val, **kw),
        "test": make_loader(test, **kw),
    }


def main() -> None:
    """Explicitly download MNIST, then print split sizes and a batch summary."""
    loaders = make_loaders(download=True)
    for name, loader in loaders.items():
        print(f"{name:5s}: {len(loader.dataset)} samples, {len(loader)} batches")
    x, y = next(iter(loaders["train"]))
    print(
        f"batch: x{tuple(x.shape)} {x.dtype} min={x.min():.3f} max={x.max():.3f}; "
        f"y{tuple(y.shape)} {y.dtype}"
    )
    print(f"cache: {DEFAULT_DATA_DIR}")


if __name__ == "__main__":
    main()
