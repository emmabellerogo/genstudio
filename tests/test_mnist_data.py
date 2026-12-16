"""Offline MNIST data tests: a tiny idx-format fixture, no download, no Supabase."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from api import mnist_data as md

N_TRAIN, N_TEST = 100, 20


def _write_idx(path, arr):
    arr = np.asarray(arr, dtype=np.uint8)
    magic = 0x0800 + arr.ndim  # unsigned byte, ndim dims
    with open(path, "wb") as f:
        f.write(struct.pack(">I", magic))
        f.write(struct.pack(">" + "I" * arr.ndim, *arr.shape))
        f.write(arr.tobytes())


@pytest.fixture(scope="module")
def mnist_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("mnist")
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for prefix, n in (("train", N_TRAIN), ("t10k", N_TEST)):
        imgs = rng.integers(0, 256, size=(n, 28, 28))
        imgs[:, 0, 0] = np.arange(n)  # unique marker -> identify samples
        imgs[0, 1, 1], imgs[0, 1, 2] = 0, 255  # ensure both extremes present
        _write_idx(raw / f"{prefix}-images-idx3-ubyte", imgs)
        _write_idx(raw / f"{prefix}-labels-idx1-ubyte", rng.integers(0, 10, size=n))
    return root


def _ids(subset):
    return [int(round(subset.dataset[i][0][0, 0, 0].item() * 255)) for i in subset.indices]


def test_import_and_loading_do_not_download(mnist_root, tmp_path):
    # Without cached data and download=False, loading must fail, not fetch.
    with pytest.raises(RuntimeError):
        md.load_mnist(tmp_path / "empty", download=False)
    train, test = md.load_mnist(mnist_root)
    assert (len(train), len(test)) == (N_TRAIN, N_TEST)


def test_test_only_loader_builds_just_the_official_test_split(mnist_root, tmp_path, monkeypatch):
    built, real = [], md.datasets.MNIST

    def spy(*args, **kwargs):
        built.append((kwargs.get("train"), kwargs.get("download")))
        return real(*args, **kwargs)

    monkeypatch.setattr(md.datasets, "MNIST", spy)
    test = md.load_mnist_test(mnist_root)
    assert built == [(False, False)]  # the training set is never constructed
    assert len(test) == N_TEST
    x, _ = test[3]
    assert tuple(x.shape) == (1, 28, 28) and str(x.dtype) == "torch.float32"
    assert int(round(x[0, 0, 0].item() * 255)) == 3  # the t10k marker, in order
    with pytest.raises(RuntimeError):
        md.load_mnist_test(tmp_path / "empty")


def test_split_is_reproducible_and_seed_dependent(mnist_root):
    train, _ = md.load_mnist(mnist_root)
    a_tr, a_va = md.split_train_val(train, val_size=10, seed=7)
    b_tr, b_va = md.split_train_val(train, val_size=10, seed=7)
    c_tr, _ = md.split_train_val(train, val_size=10, seed=8)
    assert a_tr.indices == b_tr.indices and a_va.indices == b_va.indices
    assert a_tr.indices != c_tr.indices
    assert (len(a_tr), len(a_va)) == (90, 10)


def test_train_val_disjoint_and_cover_everything(mnist_root):
    train, _ = md.load_mnist(mnist_root)
    tr, va = md.split_train_val(train, val_size=10, seed=1)
    assert set(tr.indices).isdisjoint(va.indices)
    assert sorted(tr.indices + va.indices) == list(range(N_TRAIN))
    assert set(_ids(tr)).isdisjoint(_ids(va))


def test_batch_shape_dtype_range(mnist_root):
    loaders = md.make_loaders(mnist_root, batch_size=16, val_size=10)
    x, y = next(iter(loaders["train"]))
    assert tuple(x.shape) == (16, 1, 28, 28)
    assert str(x.dtype) == "torch.float32"
    assert 0.0 <= x.min().item() and x.max().item() <= 1.0
    assert y.shape == (16,)
    assert len(loaders["val"].dataset) == 10 and len(loaders["test"].dataset) == N_TEST
    assert all(l.num_workers == 0 for l in loaders.values())


def test_loader_order_reproducible(mnist_root):
    def first_labels():
        l = md.make_loaders(mnist_root, batch_size=16, seed=3, val_size=10)["train"]
        return next(iter(l))[1].tolist()

    assert first_labels() == first_labels()
