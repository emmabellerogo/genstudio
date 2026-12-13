"""Shared inputs for the provenance tests. Every key here is ephemeral."""
from __future__ import annotations

import io

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image

from api.provenance import Signer, vae_settings


def new_signer() -> Signer:
    return Signer(Ed25519PrivateKey.generate())


def png(shade: int = 0, size: int = 28, mode: str = "L") -> bytes:
    buffer = io.BytesIO()
    color = shade if mode == "L" else (shade, shade, shade)
    Image.new(mode, (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


def sample_kwargs(**overrides) -> dict:
    """Arguments for ``prepare_sample`` (minus the signer)."""
    values = {
        "png_bytes": png(10),
        "run_id": 7,
        "checkpoint_sha256": "ab" * 32,
        "seed": 123,
        "generation": vae_settings(latent_dim=20, torch_version="2.4.1"),
    }
    values.update(overrides)
    return values
