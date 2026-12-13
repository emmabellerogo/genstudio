"""Sampling-speed measurements (``python -m api.evaluate timing``).

Times model generation and PNG encoding only: no signing, database, HTTP or
model loading. Two modes, never mixed:

* ``batch``     one forward pass per timestep for ``n`` images (throughput).
* ``per_image`` ``n`` independent batch-of-1 generations with their own seeds,
                which is how ``/sample_vae`` and ``/sample_ddpm`` generate (on CPU).

Compare models only within one device and one mode.
"""
from __future__ import annotations

import platform
import statistics
import time
from datetime import datetime, timezone
from typing import Callable

import torch

from api.evaluation import BASE_SEED, generate_batch, on_device, require_device, sampler_settings
from api.sampling import png_bytes


def synchronize(device: str) -> None:
    """GPU work is queued asynchronously; wait for it at every timing boundary."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def time_trials(
    fn: Callable[[], object], *, warmup: int, repeats: int, device: str = "cpu",
    clock: Callable[[], float] = time.perf_counter, check: Callable[[], None] = lambda: None,
) -> tuple[list[float], object]:
    """``(seconds per timed trial, last result)`` after ``warmup`` untimed calls."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats >= 1")
    result = None
    for _ in range(warmup):
        check()
        result = fn()
    seconds = []
    for _ in range(repeats):
        check()
        synchronize(device)
        start = clock()
        result = fn()
        synchronize(device)
        seconds.append(clock() - start)
    return seconds, result


def summarize(seconds: list[float], n_images: int) -> dict:
    mean = statistics.fmean(seconds)
    return {
        "trials": len(seconds),
        "batch_seconds": {
            "mean": mean,
            "stdev": statistics.stdev(seconds) if len(seconds) > 1 else 0.0,
            "median": statistics.median(seconds),
            "min": min(seconds),
            "max": max(seconds),
        },
        "ms_per_image": 1000 * mean / n_images,
        "images_per_second": n_images / mean,
    }


def benchmark_model(
    model, *, n_images: int, repeats: int, warmup: int, device: str, mode: str, ddim_steps: int,
    check: Callable[[], None] = lambda: None,
) -> dict:
    if mode not in ("batch", "per_image"):
        raise ValueError("mode must be 'batch' or 'per_image'")
    nets = on_device(model, device)
    seeds = range(BASE_SEED, BASE_SEED + n_images)
    batches = [seeds] if mode == "batch" else [range(s, s + 1) for s in seeds]

    def generate():
        return torch.cat([generate_batch(model.family, nets, model.schedule, b, ddim_steps, device) for b in batches])

    generation, images = time_trials(
        generate, warmup=warmup, repeats=repeats, device=device, check=check
    )  # generate_batch returns CPU tensors, so the transfer back is included
    encoding, _ = time_trials(
        lambda: [png_bytes(image) for image in images], warmup=warmup, repeats=repeats, check=check
    )
    return {
        "checkpoint_sha256": model.checkpoint_sha256,
        "sampler": sampler_settings(model.family, ddim_steps),
        "generation": summarize(generation, n_images),
        "png_encoding": summarize(encoding, n_images),
        "generation_plus_png": summarize([g + e for g, e in zip(generation, encoding)], n_images),
    }


def run_benchmark(
    models: list, *, n_images: int = 64, repeats: int = 7, warmup: int = 2, device: str = "cpu",
    mode: str = "batch", ddim_steps: int = 50, check: Callable[[], None] = lambda: None,
) -> dict:
    if not 1 <= n_images <= 1024 or not 1 <= repeats <= 100 or not 0 <= warmup <= 20:
        raise ValueError("need 1<=images<=1024, 1<=repeats<=100 and 0<=warmup<=20")
    require_device(device)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conditions": {
            "device": device, "mode": mode, "n_images": n_images, "repeats": repeats, "warmup": warmup,
            "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
            "platform": f"{platform.system()} {platform.machine()}",
            "includes": "generation (with transfer to CPU) and PNG encoding, reported separately",
            "excludes": "model loading, signing, database, network, HTTP",
        },
        "models": {
            m.family: benchmark_model(
                m, n_images=n_images, repeats=repeats, warmup=warmup, device=device, mode=mode,
                ddim_steps=ddim_steps, check=check,
            )
            for m in models
        },
    }
