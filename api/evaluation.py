"""Reproducible FID / Inception Score evaluation of the MNIST VAE and DDPM.

The CLI (``python -m api.evaluate``) and the FastAPI job (``api/evaluation_api.py``)
both call ``run_evaluation``. Nothing here runs at import time, downloads anything
or touches the database.

Image contract (no double preprocessing)
----------------------------------------
Real and generated images are both ``[N,1,28,28]`` floats in [0, 1]. They are
quantised to 8 bits (``round(x*255)``, the same rounding as the served PNGs) and
the gray channel is repeated 3 times. That ``uint8 [N,3,28,28]`` tensor is what
torch-fidelity's ``inception-v3-compat`` extractor takes: it does its own
TensorFlow-1.x-compatible bilinear resize to 299x299 and ``(x - 128) / 128``.
No resizing or normalisation is done here.

Metrics are computed by torch-fidelity's own functions from features this module
extracts once and keeps, so the bootstrap never re-runs Inception.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "artifacts" / "evaluations"
WEIGHTS_FILE = "weights-inception-2015-12-05-6726825d.pth"
DEFAULT_WEIGHTS = REPO_ROOT / "artifacts" / "inception" / WEIGHTS_FILE
WEIGHTS_URL = f"https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/{WEIGHTS_FILE}"
WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"

SCHEMA = "genstudio.evaluation/1"
EXTRACTOR = "inception-v3-compat"
FID_LAYER, ISC_LAYER = "2048", "logits_unbiased"
FID_DIM = 2048
TEST_SET_SIZE = 10_000
CANONICAL_N = 10_000
CANONICAL_DDIM_STEPS = 50
BASE_SEED = 1_000_000
REFERENCE_SEED = 2026
ISC_SPLITS = 10
ISC_RNG_SEED = 2020  # torch-fidelity's default shuffle seed
BOOTSTRAP_SEED = 7
MAX_SMOKE_N = 512
Z_95 = 1.959963984540054

PREPROCESSING = (
    "[1,28,28] in [0,1] -> uint8 round(x*255) -> gray repeated to 3 channels; "
    "torch-fidelity then applies its TF1-compatible bilinear resize to 299x299 and (x-128)/128"
)


class EvaluationError(RuntimeError):
    """The message is safe to show to a client."""


class EvaluationTimeout(EvaluationError):
    pass


def make_check(max_seconds: Optional[float], clock: Callable[[], float] = time.monotonic) -> Callable[[], None]:
    """Cooperative time limit: called between batches and bootstrap replicates."""
    if not max_seconds:
        return lambda: None
    deadline = clock() + max_seconds

    def check() -> None:
        if clock() > deadline:
            raise EvaluationTimeout(f"evaluation exceeded its {max_seconds:g} second limit")

    return check


@dataclass(frozen=True)
class Settings:
    n_samples: int = CANONICAL_N
    smoke: bool = False
    base_seed: int = BASE_SEED
    reference_seed: int = REFERENCE_SEED
    ddim_steps: int = CANONICAL_DDIM_STEPS
    generation_batch: int = 250
    feature_batch: int = 50
    isc_splits: int = ISC_SPLITS
    bootstrap: int = 1000  # Inception Score replicates; 0 = no interval
    fid_bootstrap: int = 0  # FID replicates; 0 = no interval
    generation_device: str = "cpu"
    feature_device: str = "cpu"

    def __post_init__(self):
        if not 2 * self.isc_splits <= self.n_samples <= TEST_SET_SIZE:
            raise EvaluationError(f"n_samples must be in [{2 * self.isc_splits}, {TEST_SET_SIZE}]")
        if self.smoke and self.n_samples > MAX_SMOKE_N:
            raise EvaluationError(f"a smoke run is limited to {MAX_SMOKE_N} samples")
        if min(self.generation_batch, self.feature_batch, self.isc_splits, self.ddim_steps) < 1:
            raise EvaluationError("batch sizes, splits and steps must be positive")
        if self.bootstrap < 0 or self.fid_bootstrap < 0 or self.bootstrap == 1 or self.fid_bootstrap == 1:
            raise EvaluationError("bootstrap replicates must be 0 or at least 2")
        if not 0 <= self.base_seed <= 2**32 - 1 - self.n_samples:
            raise EvaluationError("base_seed is out of range")
        for device in (self.generation_device, self.feature_device):
            if device not in ("cpu", "mps", "cuda"):
                raise EvaluationError("device must be cpu, mps or cuda")


def require_device(device: str) -> None:
    if device == "mps" and not torch.backends.mps.is_available():
        raise EvaluationError("mps is not available on this machine")
    if device == "cuda" and not torch.cuda.is_available():
        raise EvaluationError("cuda is not available on this machine")


# ------------------------------------------------------------------- images
def select_reference_indices(n: int, seed: int = REFERENCE_SEED, total: int = TEST_SET_SIZE) -> list[int]:
    """All test images when ``n == total``; otherwise a seeded subset, sorted."""
    if not 0 < n <= total:
        raise EvaluationError(f"reference size must be in [1, {total}]")
    if n == total:
        return list(range(total))
    return sorted(torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n].tolist())


def indices_sha256(indices: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, indices)).encode("ascii")).hexdigest()


def to_uint8_rgb(images01: torch.Tensor) -> torch.Tensor:
    if images01.dim() != 4 or images01.shape[1:] != (1, 28, 28) or not images01.is_floating_point():
        raise EvaluationError("expected float images shaped [N,1,28,28]")
    low, high = float(images01.min()), float(images01.max())
    if not (low >= -1e-6 and high <= 1 + 1e-6):  # also rejects NaN
        raise EvaluationError("image values must lie in [0, 1]")
    return (images01.clamp(0, 1) * 255).round().to(torch.uint8).repeat(1, 3, 1, 1)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def reference_images(test_dataset, indices: list[int]) -> torch.Tensor:
    return to_uint8_rgb(torch.stack([test_dataset[i][0] for i in indices]))


def load_test_dataset():
    """The official MNIST test set from the local cache. Never downloads."""
    from api.mnist_data import load_mnist_test

    try:
        return load_mnist_test()
    except RuntimeError:
        raise EvaluationError("MNIST is not cached; run: python -m api.mnist_data") from None


# --------------------------------------------------------------- generation
def _initial_noise(shape: tuple, seeds: range) -> torch.Tensor:
    """Row ``i`` is exactly what a batch-of-1 request with ``seeds[i]`` would draw."""
    return torch.cat([torch.randn(1, *shape, generator=torch.Generator().manual_seed(s)) for s in seeds])


def on_device(model, device: str):
    """A private copy on ``device`` so a model cached by the API is never moved."""
    if device == "cpu":
        return model.nets
    nets = model.nets["ema"] if model.family == "ddpm" else model.nets
    net = copy.deepcopy(nets).to(device)
    return {"ema": net} if model.family == "ddpm" else net


@torch.inference_mode()
def generate_batch(family: str, nets, schedule, seeds: range, ddim_steps: int, device: str) -> torch.Tensor:
    """Images ``[len(seeds),1,28,28]`` in [0,1] on CPU. DDPM: EMA weights, DDIM, eta=0, clipped x0."""
    if family == "vae":
        z = _initial_noise((nets.latent_dim,), seeds)
        return nets.decode(z.to(device)).cpu()
    from api.mnist_ddpm import sample_images

    x_t = _initial_noise((1, 28, 28), seeds)
    return sample_images(
        nets["ema"], schedule, len(seeds), steps=ddim_steps, eta=0.0, x_T=x_t, clip_x0=True, device=device
    ).images


def generate_images(model, settings: Settings, check: Callable[[], None]) -> torch.Tensor:
    nets = on_device(model, settings.generation_device)
    out = []
    for start in range(0, settings.n_samples, settings.generation_batch):
        check()
        count = min(settings.generation_batch, settings.n_samples - start)
        seeds = range(settings.base_seed + start, settings.base_seed + start + count)
        out.append(generate_batch(
            model.family, nets, model.schedule, seeds, settings.ddim_steps, settings.generation_device
        ))
    return torch.cat(out)


# ----------------------------------------------------------------- features
def verify_weights(path: Path) -> Path:
    """Checked BEFORE torch-fidelity unpickles the file."""
    path = Path(path)
    if not path.is_file():
        raise EvaluationError("Inception weights are missing; run: python -m api.evaluate download-weights")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise EvaluationError("Inception weights do not match the pinned SHA-256")
    return path


def weights_path() -> Path:
    return Path(os.environ.get("GENSTUDIO_INCEPTION_WEIGHTS", "").strip() or DEFAULT_WEIGHTS)


def load_extractor(device: str, path: Optional[Path] = None):
    from torch_fidelity.utils import create_feature_extractor

    require_device(device)
    path = verify_weights(path or weights_path())
    extractor = create_feature_extractor(
        EXTRACTOR, [FID_LAYER, ISC_LAYER], cuda=False, feature_extractor_weights_path=str(path), verbose=False
    )
    return extractor.to(device)


@torch.inference_mode()
def extract_features(
    extractor, images: torch.Tensor, batch_size: int, device: str, check: Callable[[], None]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(pool features [N,2048], unbiased logits [N,1008])`` as float32 on CPU."""
    pool, logits = [], []
    for batch in images.split(batch_size):
        check()
        features, scores = extractor(batch.to(device))
        pool.append(features.cpu())
        logits.append(scores.cpu())
    return torch.cat(pool), torch.cat(logits)


# ------------------------------------------------------------------ metrics
def compute_fid(features_a: torch.Tensor, features_b: torch.Tensor) -> float:
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric

    out = fid_statistics_to_metric(
        fid_features_to_statistics(features_a), fid_features_to_statistics(features_b), False
    )
    return float(out["frechet_inception_distance"])


def compute_isc(logits: torch.Tensor, splits: int = ISC_SPLITS, shuffle: bool = True) -> tuple[float, float]:
    """``(mean, standard deviation across splits)``. The latter is NOT a confidence interval."""
    from torch_fidelity.metric_isc import isc_features_to_metric

    out = isc_features_to_metric(logits, splits, shuffle, ISC_RNG_SEED)
    return float(out["inception_score_mean"]), float(out["inception_score_std"])


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def normal_interval(point: float, replicates: list[float], floor: float) -> dict:
    """95% bootstrap standard-error interval ``point +/- 1.96 * sd(replicates)``.

    Centred on the point estimate because resampling with replacement repeats
    images, which shifts both FID and IS; the shift is reported as ``boot_mean``
    and the raw percentiles are kept beside it. It does not remove finite-sample bias.
    """
    values = np.asarray(replicates, dtype=np.float64)
    sd = float(values.std(ddof=1))
    return {
        "available": True,
        "method": "bootstrap standard error, normal approximation (point +/- 1.96*sd)",
        "level": 0.95,
        "replicates": len(replicates),
        "resampling_seed": BOOTSTRAP_SEED,
        "low": max(floor, point - Z_95 * sd),
        "high": point + Z_95 * sd,
        "boot_mean": float(values.mean()),
        "boot_sd": sd,
        "percentile_2_5": float(np.percentile(values, 2.5)),
        "percentile_97_5": float(np.percentile(values, 97.5)),
    }


def bootstrap_isc(logits: torch.Tensor, point: float, replicates: int, splits: int, check) -> dict:
    """Resample generated images with replacement; rerun the split-mean IS on each."""
    if replicates == 0:
        return unavailable("not requested")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n, values = len(logits), []
    for _ in range(replicates):
        check()
        index = torch.from_numpy(rng.integers(0, n, n))
        values.append(compute_isc(logits[index], splits, shuffle=False)[0])  # draws are already random
    return normal_interval(point, values, floor=1.0)


def symmetric_fid(features_a: torch.Tensor, features_b: torch.Tensor) -> float:
    """The same Frechet distance as ``compute_fid``, several times faster.

    ``tr sqrt(S1 S2)`` equals the sum of square roots of the eigenvalues of the
    symmetric matrix ``L' S2 L`` where ``S1 = L L'``. Used for bootstrap
    replicates only; reported values always come from torch-fidelity.
    """
    a, b = features_a.double(), features_b.double()
    cov_a, cov_b = torch.cov(a.T), torch.cov(b.T)
    root, info = torch.linalg.cholesky_ex(cov_a)
    if int(info) != 0:  # singular (e.g. constant features): use an eigendecomposition
        values, vectors = torch.linalg.eigh(cov_a)
        root = vectors * values.clamp(min=0).sqrt()
    trace = torch.linalg.eigvalsh(root.T @ cov_b @ root).clamp(min=0).sqrt().sum()
    diff = a.mean(0) - b.mean(0)
    return float(diff @ diff + cov_a.trace() + cov_b.trace() - 2 * trace)


def bootstrap_fid(reference: torch.Tensor, generated: torch.Tensor, point: float, replicates: int, check) -> dict:
    """Resample reference and generated features independently; recompute FID."""
    if min(len(reference), len(generated)) <= FID_DIM:
        return unavailable(f"covariances are rank-deficient with at most {FID_DIM} images per set")
    if replicates == 0:
        return unavailable(
            "not requested: each replicate recomputes two 2048x2048 covariances and an eigendecomposition"
        )
    check()
    if not math.isclose(symmetric_fid(reference, generated), point, rel_tol=1e-3, abs_tol=1e-2):
        return unavailable("the fast FID formula disagrees with torch-fidelity on these features")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(replicates):
        check()
        a = torch.from_numpy(rng.integers(0, len(reference), len(reference)))
        b = torch.from_numpy(rng.integers(0, len(generated), len(generated)))
        values.append(symmetric_fid(reference[a], generated[b]))
    return {
        **normal_interval(point, values, floor=0.0),
        "replicate_formula": "symmetric eigendecomposition, checked against torch-fidelity on the full data",
    }


# ----------------------------------------------------------------- metadata
def sampler_settings(family: str, ddim_steps: int) -> dict:
    if family == "vae":
        return {"sampler": "vae_prior", "weights": "model", "label": "VAE decoder on N(0, I) prior draws"}
    return {
        "sampler": "ddim", "steps": ddim_steps, "eta": 0.0, "clip_x0": True, "weights": "ema",
        "label": f"DDPM-trained, DDIM sampling ({ddim_steps} steps, eta=0), EMA weights",
    }


def environment(settings: Settings) -> dict:
    from importlib.metadata import version

    def git(*args) -> Optional[str]:
        try:
            done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "torch_threads": torch.get_num_threads(),
        "generation_device": settings.generation_device,
        "feature_device": settings.feature_device,
        "versions": {p: version(p) for p in ("torch", "torchvision", "torch-fidelity", "numpy", "pillow")},
        "git_commit": os.environ.get("RENDER_GIT_COMMIT") or git("rev-parse", "HEAD"),
        "git_uncommitted_changes": None if status is None else bool(status),
    }


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_canonical(record: dict) -> bool:
    """Only this protocol may fill ``runs.fid`` / ``runs.is_score``. Derived, never trusted."""
    protocol, sampler = record["protocol"], record["sampler"]
    family = record["model"]["family"]
    return (
        record["smoke"] is False
        and protocol["reference"]["n"] == CANONICAL_N
        and protocol["generation"] == {**protocol["generation"], "n": CANONICAL_N, "base_seed": BASE_SEED}
        and protocol["isc"]["splits"] == ISC_SPLITS
        and protocol["feature_extractor"]["weights_sha256"] == WEIGHTS_SHA256
        and sampler == sampler_settings(family, CANONICAL_DDIM_STEPS)
    )


def build_protocol(settings: Settings, indices: list[int], reference_pixels_sha256: str) -> dict:
    return {
        "reference": {
            "dataset": "mnist", "split": "official test", "n": len(indices),
            "selection": "all 10,000 in order" if len(indices) == TEST_SET_SIZE
            else "torch.randperm(10000, seed)[:n], sorted",
            "seed": settings.reference_seed,
            "indices_sha256": indices_sha256(indices),
            "pixels_sha256": reference_pixels_sha256,
        },
        "generation": {
            "n": settings.n_samples, "base_seed": settings.base_seed,
            "seed_rule": "image i draws its latent / x_T from a CPU torch.Generator(base_seed + i)",
        },
        "preprocessing": PREPROCESSING,
        "feature_extractor": {
            "library": "torch-fidelity", "name": EXTRACTOR, "weights_sha256": WEIGHTS_SHA256,
            "fid_layer": FID_LAYER, "isc_layer": ISC_LAYER,
        },
        "isc": {"splits": settings.isc_splits, "shuffle_seed": ISC_RNG_SEED},
        "batch_sizes": {"generation": settings.generation_batch, "features": settings.feature_batch},
    }


def comparison_key(protocol: dict, env: dict) -> str:
    """Equal keys = the two models were measured under the same conditions."""
    return digest({
        "reference": protocol["reference"], "n": protocol["generation"]["n"],
        "preprocessing": protocol["preprocessing"], "extractor": protocol["feature_extractor"],
        "isc": protocol["isc"], "versions": env["versions"], "feature_device": env["feature_device"],
    })


# --------------------------------------------------------------- evaluation
def run_evaluation(
    models: list,
    settings: Settings,
    *,
    extractor=None,
    test_dataset=None,
    out_dir: Path = RESULTS_DIR,
    check: Callable[[], None] = lambda: None,
    progress: Callable[[str], None] = lambda message: None,
) -> list[dict]:
    """Evaluate each model against ONE reference set and write one record per model.

    ``models`` are ``model_registry.LoadedModel``-like (family, run_id,
    checkpoint_sha256, nets, schedule). Cached features stay under ``out_dir``
    (git-ignored); nothing is written to the database.

    To limit peak memory, all images are generated first, then all features are
    extracted, then all metrics are computed. An extractor loaded here is not in
    memory during either the first or the last of those stages.
    """
    require_device(settings.generation_device)
    owns_extractor = extractor is None
    if owns_extractor:
        require_device(settings.feature_device)  # fail before the slow generation
    if test_dataset is None:
        test_dataset = load_test_dataset()

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    folder = Path(out_dir) / batch_id
    folder.mkdir(parents=True)

    indices = select_reference_indices(settings.n_samples, settings.reference_seed)
    reference = reference_images(test_dataset, indices)
    (folder / "reference_indices.json").write_text(json.dumps(indices))

    generated = []  # (uint8 images, seconds), in the order of ``models``
    for model in models:
        progress(f"{model.family}: generating {settings.n_samples} images")
        started = time.perf_counter()
        images = to_uint8_rgb(generate_images(model, settings, check))
        generated.append((images, time.perf_counter() - started))

    if owns_extractor:
        extractor = load_extractor(settings.feature_device)
    progress(f"reference: {len(indices)} test images; extracting features")
    started = time.perf_counter()
    ref_pool, ref_logits = extract_features(
        extractor, reference, settings.feature_batch, settings.feature_device, check
    )
    reference_seconds = time.perf_counter() - started
    protocol = build_protocol(settings, indices, tensor_sha256(reference))
    del reference

    extracted = []
    for model in models:
        images, generation_seconds = generated.pop(0)  # released once its features exist
        progress(f"{model.family}: extracting features")
        started = time.perf_counter()
        pool, logits = extract_features(extractor, images, settings.feature_batch, settings.feature_device, check)
        feature_seconds = time.perf_counter() - started
        np.savez(folder / f"features_{model.family}.npz", reference_pool=ref_pool.numpy(),
                 reference_logits=ref_logits.numpy(), pool=pool.numpy(), logits=logits.numpy())
        extracted.append((model, pool, logits, tensor_sha256(images), generation_seconds, feature_seconds))
        del images

    # Inception is no longer needed; the FID matrices must not sit on top of it.
    extractor = None
    if owns_extractor:
        gc.collect()

    reference_is, _ = compute_isc(ref_logits, settings.isc_splits)
    records = []
    for model, pool, logits, pixels_sha256, generation_seconds, feature_seconds in extracted:
        progress(f"{model.family}: metrics and bootstrap")
        check()
        started = time.perf_counter()
        fid = compute_fid(ref_pool, pool)
        inception, split_std = compute_isc(logits, settings.isc_splits)
        point_seconds = time.perf_counter() - started
        started = time.perf_counter()
        is_interval = bootstrap_isc(logits, inception, settings.bootstrap, settings.isc_splits, check)
        is_bootstrap_seconds = time.perf_counter() - started
        started = time.perf_counter()
        fid_interval = bootstrap_fid(ref_pool, pool, fid, settings.fid_bootstrap, check)
        fid_bootstrap_seconds = time.perf_counter() - started
        if not all(map(math.isfinite, (fid, inception, split_std))):
            raise EvaluationError("a metric is not finite")

        env = environment(settings)
        sampler = sampler_settings(model.family, settings.ddim_steps)
        record = {
            "schema": SCHEMA,
            "evaluation_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "smoke": settings.smoke,
            "model": {
                "family": model.family, "run_id": model.run_id,
                "checkpoint_sha256": model.checkpoint_sha256,
            },
            "sampler": sampler,
            "protocol": protocol,
            "environment": env,
            "metrics": {
                "fid": {"value": fid, "interval": fid_interval},
                "inception_score": {"value": inception, "split_std": split_std, "interval": is_interval},
                "reference_inception_score": reference_is,
            },
            "generated_pixels_sha256": pixels_sha256,
            "seconds": {
                "reference_features": reference_seconds, "generation": generation_seconds,
                "features": feature_seconds, "point_metrics": point_seconds,
                "is_bootstrap": is_bootstrap_seconds, "fid_bootstrap": fid_bootstrap_seconds,
            },
            "protocol_id": digest({"protocol": protocol, "sampler": sampler}),
            "comparison_key": comparison_key(protocol, env),
        }
        record["canonical"] = is_canonical(record)
        (folder / f"result_{model.family}.json").write_text(json.dumps(record, indent=2))
        records.append(record)
    return records


def settings_dict(settings: Settings) -> dict:
    return asdict(settings)


# -------------------------------------------------------------- persistence
def validate_for_persistence(record: dict) -> None:
    try:
        if record["schema"] != SCHEMA:
            raise EvaluationError("unknown record schema")
        if record["smoke"] is not False:
            raise EvaluationError("smoke results are never persisted")
        uuid.UUID(record["evaluation_id"])
        fid = record["metrics"]["fid"]["value"]
        score = record["metrics"]["inception_score"]["value"]
        if not (math.isfinite(fid) and fid >= 0 and math.isfinite(score) and score >= 1):
            raise EvaluationError("metric values are out of range")
        for name in ("fid", "inception_score"):
            interval = record["metrics"][name]["interval"]
            if interval["available"] is True:
                low, high = interval["low"], interval["high"]
                if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
                    raise EvaluationError("interval bounds are out of range")
            elif interval["available"] is not False or "low" in interval or "high" in interval:
                raise EvaluationError("interval availability is inconsistent")
        if record["canonical"] is not is_canonical(record):
            raise EvaluationError("the canonical flag does not match the protocol")
        if record["protocol_id"] != digest({"protocol": record["protocol"], "sampler": record["sampler"]}):
            raise EvaluationError("protocol_id does not match the protocol")
    except (KeyError, TypeError, ValueError):
        raise EvaluationError("the record is incomplete or malformed") from None


def persist_record(record: dict, database, timing: Optional[dict] = None) -> dict:
    """Append one evaluation to history; canonical ones also fill the run's columns.

    Safe to repeat: the database ignores an identical ``evaluation_id``.
    """
    validate_for_persistence(record)
    model = record["model"]
    found = database.find_runs_by_checkpoint(model["family"], model["checkpoint_sha256"])
    if len(found) != 1:
        raise EvaluationError(f"expected exactly one {model['family']} run for this checkpoint, found {len(found)}")
    run_id = found[0]["id"]
    if model.get("run_id") not in (None, run_id):
        raise EvaluationError("the record names a different run than the database")
    stored = {**record, "model": {**model, "run_id": run_id}}
    if timing is not None:
        entry = (timing.get("models") or {}).get(model["family"])
        if not entry or entry.get("checkpoint_sha256") != model["checkpoint_sha256"]:
            raise EvaluationError("the timing file does not measure this checkpoint")
        stored["timing"] = {**{k: v for k, v in timing.items() if k != "models"}, "model": entry}
    database.record_evaluation(stored)
    return {"run_id": run_id, "evaluation_id": record["evaluation_id"], "promoted": record["canonical"]}
