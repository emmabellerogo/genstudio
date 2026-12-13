"""Configured MNIST checkpoints: verify against their ``runs`` row, load once, cache.

Environment (per family, ``VAE`` or ``DDPM``)::

    GENSTUDIO_<FAMILY>_CHECKPOINT   path to best.pt (relative = repo root)
    GENSTUDIO_<FAMILY>_RUN_ID       id printed by ``python -m api.register_models``

A model is served only if the run row names the same family, the MNIST dataset and
the SHA-256 of the exact bytes being loaded. Successful loads are cached for the
life of the process (restart to pick up a replaced file); failures are not cached.

The torch model modules are imported on first load, not at import time.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = "mnist"
FAMILIES = ("vae", "ddpm")
MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024

log = logging.getLogger("genstudio")


class ModelError(Exception):
    """``code`` and ``message`` are safe to send to a client."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class LoadedModel:
    family: str
    run_id: int
    checkpoint_sha256: str
    nets: Any  # VAE: MnistVAE. DDPM: {"ema": UNet, "raw": UNet}
    config: Any = None  # DDPMConfig
    schedule: Any = None


_cache: dict = {}
_lock = threading.Lock()


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def configured_run_id(family: str) -> int | None:
    value = os.environ.get(f"GENSTUDIO_{family.upper()}_RUN_ID", "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def _configuration(family: str) -> tuple[Path, int]:
    name = f"GENSTUDIO_{family.upper()}_CHECKPOINT"
    raw, run_id = os.environ.get(name, "").strip(), configured_run_id(family)
    if not raw or run_id is None:
        raise ModelError(
            "model_not_configured",
            f"the {family} model is not configured: set {name} and a positive GENSTUDIO_{family.upper()}_RUN_ID",
        )
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path), run_id


def read_checkpoint_bytes(path: Path) -> tuple[bytes, str]:
    """The file's bytes and their SHA-256, so the hashed bytes are the loaded ones."""
    with open(path, "rb") as handle:
        data = handle.read(MAX_CHECKPOINT_BYTES + 1)
    if len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError("checkpoint is too large")
    return data, hashlib.sha256(data).hexdigest()


def _build(family: str, data: bytes) -> tuple[Any, Any, Any]:
    """``(nets, config, schedule)`` on CPU in eval mode, via ``weights_only=True`` loaders."""
    if family == "vae":
        from api.mnist_vae import load_checkpoint

        model, _ = load_checkpoint(io.BytesIO(data), device="cpu")
        return model.requires_grad_(False), None, None
    from api.mnist_ddpm import DDPMConfig, DiffusionSchedule, UNet, read_checkpoint

    payload = read_checkpoint(io.BytesIO(data))
    config = DDPMConfig(**payload["model_config"])
    nets = {}
    for weights, key in (("ema", "ema_state_dict"), ("raw", "state_dict")):
        net = UNet(config)
        net.load_state_dict(payload[key])
        nets[weights] = net.eval().requires_grad_(False)
    return nets, config, DiffusionSchedule(config)


def _verify_run(family: str, run_id: int, sha256: str) -> None:
    from api import db  # lazy: importing it loads .env

    try:
        row = db.get_run(run_id)
    except Exception as exc:
        log.warning("run lookup failed: %s", type(exc).__name__)
        raise ModelError("database_unavailable", "the database is unavailable") from None
    hyper = (row or {}).get("hyperparameters") or {}
    wrong = []
    if row is None:
        wrong.append("run does not exist")
    else:
        if row.get("model_family") != family:
            wrong.append("model family")
        if hyper.get("dataset") != DATASET:
            wrong.append("dataset")
        if hyper.get("checkpoint_sha256") != sha256:
            wrong.append("checkpoint SHA-256")
    if wrong:
        raise ModelError(
            "model_verification_failed",
            f"configured {family} run {run_id} does not match the checkpoint: {', '.join(wrong)}",
        )


def get_model(family: str) -> LoadedModel:
    path, run_id = _configuration(family)
    key = (family, str(path), run_id)
    cached = _cache.get(key)  # without the lock: a slow first load must not stall hits
    if cached is not None:
        return cached
    with _lock:
        if key in _cache:
            return _cache[key]
        try:
            data, sha256 = read_checkpoint_bytes(path)
        except (OSError, ValueError) as exc:
            log.warning("%s checkpoint unreadable: %s", family, type(exc).__name__)
            raise ModelError("checkpoint_unavailable", f"the {family} checkpoint cannot be read") from None
        _verify_run(family, run_id, sha256)  # before deserialising anything
        try:
            nets, config, schedule = _build(family, data)
        except Exception as exc:
            log.warning("%s checkpoint failed to load: %s", family, type(exc).__name__)
            raise ModelError("checkpoint_unavailable", f"the {family} checkpoint cannot be loaded") from None
        _cache[key] = LoadedModel(family, run_id, sha256, nets, config, schedule)
        return _cache[key]
