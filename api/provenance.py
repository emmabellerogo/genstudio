"""Signed provenance manifests for GenStudio samples (Ed25519).

A custom, C2PA-*style* manifest. It is NOT a C2PA implementation: nothing is
embedded in the PNG, there is no certificate chain, and C2PA tools cannot read it.

Pure ``cryptography`` + ``pydantic``: no torch, FastAPI or Supabase, so a verifier
needs very little installed.

Signed envelope::

    {"envelope_version": 1, "key_id": "ed25519:<sha256 of public key>",
     "signature_alg": "Ed25519", "signature": "<base64>", "payload": {...}}

Canonical serialization (``genstudio-canonical-json-v1``)
----------------------------------------------------------
The signed bytes are ``SIGNING_CONTEXT + canonical_json(payload)``:

* JSON with keys sorted by code point, no whitespace, non-ASCII escaped (ASCII out).
* Only objects (string keys), arrays, strings, booleans and integers with
  ``|n| <= 2**53 - 1``. **Floats and null are rejected.** Real numbers (``eta``,
  latent ``z``) are stored as strings holding Python's shortest ``repr``. This
  keeps the bytes stable through Postgres ``jsonb``, which re-formats numbers.
* Strings may not contain NUL or unpaired surrogates.

Verification
------------
The caller supplies the trusted public key(s). Nothing inside an envelope is ever
used as a key; ``key_id`` only selects among keys the caller already trusts, and
it is part of the signed payload.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Any, List, Literal, Mapping, Optional, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ENVELOPE_VERSION = 1
MANIFEST_VERSION = 1
MANIFEST_TYPE = "genstudio.provenance"
SIGNATURE_ALG = "Ed25519"
SIGNING_CONTEXT = b"genstudio-provenance-v1\n"  # domain separation
HASH_ALG = "sha256"
HASH_INPUT = "exact_png_file_bytes_before_base64"
MAX_SAFE_INT = 2**53 - 1
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_HEX64 = r"^[0-9a-f]{64}$"
_KEY_ID = r"^ed25519:[0-9a-f]{64}$"
_ENVELOPE_KEYS = {"envelope_version", "key_id", "signature_alg", "signature", "payload"}


class ProvenanceError(ValueError):
    """Base class for manifest, signing and verification failures."""


class ManifestError(ProvenanceError):
    """Malformed, unsupported or ambiguous manifest content."""


class UntrustedKeyError(ProvenanceError):
    """The manifest was not signed under a key the caller trusts."""


class SignatureError(ProvenanceError):
    """The signature does not match the payload."""


class ImageMismatchError(ProvenanceError):
    """The supplied PNG bytes are not the bytes the manifest describes."""


# ------------------------------------------------------------- canonical bytes
def _check_canonical(value: Any, path: str) -> None:
    if isinstance(value, str):
        if "\x00" in value or any("\ud800" <= ch <= "\udfff" for ch in value):
            raise ManifestError(f"{path}: string contains NUL or an unpaired surrogate")
    elif isinstance(value, bool):
        return
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INT:
            raise ManifestError(f"{path}: integer outside +/-(2**53 - 1)")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestError(f"{path}: object keys must be strings")
            _check_canonical(key, path)
            _check_canonical(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _check_canonical(item, f"{path}[{i}]")
    else:
        raise ManifestError(f"{path}: unsupported value type {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    """The one serialization that gets signed (see module docstring)."""
    _check_canonical(value, "$")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def encode_float(value: float) -> str:
    """A finite real number as its canonical string (``-0.0`` becomes ``"0.0"``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError("expected a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ManifestError("non-finite numbers are not allowed")
    return repr(number if number != 0.0 else 0.0)


def _require_float_string(text: str) -> str:
    try:
        canonical = encode_float(float(text))
    except ValueError as exc:
        raise ValueError("not a finite number string") from exc
    if canonical != text:
        raise ValueError(f"number string is not canonical (expected {canonical!r})")
    return text


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------- schema
class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ModelInfo(_Strict):
    family: Literal["vae", "ddpm"]
    checkpoint_sha256: str = Field(pattern=_HEX64)


class _Generation(_Strict):
    """Fields that fix which draw of the noise produced this particular image."""

    batch_size: int = Field(ge=1, le=10_000)
    batch_index: int = Field(ge=0)
    noise_source: str = Field(min_length=1, max_length=200)
    device: str = Field(pattern=r"^(cpu|mps|cuda(:[0-9]+)?)$")
    torch_version: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _index_in_batch(self):
        if self.batch_index >= self.batch_size:
            raise ValueError("batch_index must be < batch_size")
        return self


class VaeSettings(_Generation):
    kind: Literal["vae"]
    latent_dim: int = Field(ge=1, le=4096)
    latent_source: Literal["prior", "supplied"]
    z: Optional[List[str]] = None  # only for latent_source="supplied"

    @field_validator("z")
    @classmethod
    def _z_strings(cls, value):
        for item in value or []:
            _require_float_string(item)
        return value

    @model_validator(mode="after")
    def _z_matches_source(self):
        if self.latent_source == "prior" and self.z is not None:
            raise ValueError("z is only recorded for a supplied latent")
        if self.latent_source == "supplied" and (self.z is None or len(self.z) != self.latent_dim):
            raise ValueError("a supplied latent needs z with latent_dim entries")
        return self


class DdpmSettings(_Generation):
    kind: Literal["ddpm"]
    sampler: Literal["ddpm_ancestral", "ddim"]
    steps: int = Field(ge=1, le=100_000)
    eta: str
    num_train_timesteps: int = Field(ge=2, le=100_000)
    timestep_selection: str = Field(min_length=1, max_length=200)
    timesteps: List[int]
    clip_x0: bool
    weights: Literal["raw", "ema"]

    @field_validator("eta")
    @classmethod
    def _eta_range(cls, value):
        if not 0.0 <= float(_require_float_string(value)) <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        return value

    @model_validator(mode="after")
    def _consistent(self):
        ts, total = self.timesteps, self.num_train_timesteps
        if self.steps > total or len(ts) != self.steps:
            raise ValueError("timesteps must have `steps` entries, at most num_train_timesteps")
        if ts[0] != total - 1 or ts[-1] < 0 or any(a <= b for a, b in zip(ts, ts[1:])):
            raise ValueError("timesteps must start at T-1 and strictly decrease")
        if self.steps > 1 and ts[-1] != 0:
            raise ValueError("timesteps must end at 0")
        ancestral = self.steps == total and float(self.eta) == 1.0
        if ancestral != (self.sampler == "ddpm_ancestral"):
            raise ValueError("sampler 'ddpm_ancestral' means exactly all steps with eta=1")
        return self


class ImageInfo(_Strict):
    sha256: str = Field(pattern=_HEX64)
    hash_algorithm: Literal["sha256"]
    hash_input: Literal["exact_png_file_bytes_before_base64"]
    media_type: Literal["image/png"]


class ThumbnailInfo(_Strict):
    sha256: str = Field(pattern=_HEX64)
    hash_algorithm: Literal["sha256"]
    hash_input: Literal["exact_png_file_bytes_before_base64"]


class Manifest(_Strict):
    """Version 1 of the signed payload. Every field here is covered by the signature."""

    manifest_type: Literal["genstudio.provenance"]
    manifest_version: int = Field(ge=MANIFEST_VERSION, le=MANIFEST_VERSION)
    sample_id: str
    run_id: int = Field(ge=1)
    key_id: str = Field(pattern=_KEY_ID)
    signature_alg: Literal["Ed25519"]
    model: ModelInfo
    dataset: str = Field(pattern=r"^[a-z0-9][a-z0-9._:/-]{0,127}$")
    seed: int = Field(ge=0, le=MAX_SAFE_INT)
    generation: Annotated[Union[VaeSettings, DdpmSettings], Field(discriminator="kind")]
    image: ImageInfo
    thumbnail: ThumbnailInfo
    created_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")

    @field_validator("sample_id")
    @classmethod
    def _canonical_uuid(cls, value):
        if str(uuid.UUID(value)) != value:
            raise ValueError("sample_id must be a lowercase hyphenated UUID")
        return value

    @field_validator("created_at")
    @classmethod
    def _real_time(cls, value):
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
        return value

    @model_validator(mode="after")
    def _family_matches_settings(self):
        if self.model.family != self.generation.kind:
            raise ValueError("model.family and generation.kind disagree")
        return self


def validate_payload(payload: Any) -> Manifest:
    canonical_json(payload)  # rejects floats, null, huge ints, non-string keys, ...
    try:
        return Manifest.model_validate(payload)
    except ValidationError as exc:
        where = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '$'}: {e['msg']}" for e in exc.errors()[:5]
        )
        raise ManifestError(f"invalid manifest: {where}") from None


# ------------------------------------------------------------- settings helpers
def vae_settings(
    *,
    latent_dim: int,
    torch_version: str,
    z: Optional[List[float]] = None,
    batch_size: int = 1,
    batch_index: int = 0,
    device: str = "cpu",
) -> dict:
    """VAE generation settings. ``z`` is given only for a caller-chosen latent."""
    settings = {
        "kind": "vae",
        "latent_dim": latent_dim,
        "latent_source": "prior" if z is None else "supplied",
        "noise_source": (
            "z = randn(batch_size, latent_dim) from CPU torch.Generator(seed)"
            if z is None
            else "none: latent supplied by the caller"
        ),
        "batch_size": batch_size,
        "batch_index": batch_index,
        "device": device,
        "torch_version": torch_version,
    }
    if z is not None:
        settings["z"] = [encode_float(v) for v in z]
    return settings


def ddpm_settings(
    sampling_metadata: Mapping[str, Any],
    *,
    weights: str,
    torch_version: str,
    batch_size: int = 1,
    batch_index: int = 0,
    device: str = "cpu",
) -> dict:
    """DDPM/DDIM settings copied from ``api.mnist_ddpm.sample_images(...).metadata``.

    ``weights`` is not part of that metadata: pass what ``load_checkpoint`` was
    asked for ("ema" for the trained GenStudio model).
    """
    m = sampling_metadata
    return {
        "kind": "ddpm",
        "sampler": m["sampler"],
        "steps": m["steps"],
        "eta": encode_float(m["eta"]),
        "num_train_timesteps": m["num_train_timesteps"],
        "timestep_selection": m["timestep_selection"],
        "timesteps": list(m["timesteps"]),
        "clip_x0": m["clip_x0"],
        "noise_source": m["noise_source"],
        "weights": weights,
        "batch_size": batch_size,
        "batch_index": batch_index,
        "device": device,
        "torch_version": torch_version,
    }


def build_payload(
    *,
    sample_id: str,
    run_id: int,
    checkpoint_sha256: str,
    dataset: str,
    seed: int,
    generation: Mapping[str, Any],
    png_bytes: bytes,
    thumbnail_png: bytes,
    created_at: Optional[datetime] = None,
) -> dict:
    """Payload without the key fields; ``sign_manifest`` adds those and validates."""
    if not isinstance(png_bytes, bytes) or not png_bytes.startswith(PNG_SIGNATURE):
        raise ManifestError("png_bytes must be the bytes of a PNG file")
    when = created_at or datetime.now(timezone.utc)
    if when.utcoffset() is None:
        raise ManifestError("created_at must be timezone-aware")
    return {
        "manifest_type": MANIFEST_TYPE,
        "manifest_version": MANIFEST_VERSION,
        "sample_id": sample_id,
        "run_id": run_id,
        "model": {"family": generation.get("kind"), "checkpoint_sha256": checkpoint_sha256},
        "dataset": dataset,
        "seed": seed,
        "generation": dict(generation),
        "image": {
            "sha256": sha256_hex(png_bytes),
            "hash_algorithm": HASH_ALG,
            "hash_input": HASH_INPUT,
            "media_type": "image/png",
        },
        "thumbnail": {
            "sha256": sha256_hex(thumbnail_png),
            "hash_algorithm": HASH_ALG,
            "hash_input": HASH_INPUT,
        },
        "created_at": when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    }


# ------------------------------------------------------------- sign and verify
def key_id_for(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
    return f"ed25519:{sha256_hex(raw)}"


class Signer:
    """Holds a private key without exposing it through ``repr``."""

    def __init__(self, private_key: Ed25519PrivateKey):
        if not isinstance(private_key, Ed25519PrivateKey):
            raise ProvenanceError("signing needs an Ed25519 private key")
        self._private_key = private_key
        self.public_key = private_key.public_key()
        self.key_id = key_id_for(self.public_key)

    def sign(self, data: bytes) -> bytes:
        return self._private_key.sign(data)

    def __repr__(self) -> str:
        return f"Signer(key_id={self.key_id!r})"


def sign_manifest(payload: Mapping[str, Any], signer: Signer) -> dict:
    """Return the signed envelope. There is no unsigned fallback."""
    if not isinstance(signer, Signer):
        raise ProvenanceError("a Signer is required; unsigned manifests are never produced")
    full = {**payload, "key_id": signer.key_id, "signature_alg": SIGNATURE_ALG}
    validate_payload(full)
    data = canonical_json(full)
    return {
        "envelope_version": ENVELOPE_VERSION,
        "key_id": signer.key_id,
        "signature_alg": SIGNATURE_ALG,
        "signature": base64.b64encode(signer.sign(SIGNING_CONTEXT + data)).decode("ascii"),
        "payload": json.loads(data),  # a detached copy of exactly what was signed
    }


def parse_envelope(text: Union[str, bytes]) -> dict:
    """Parse envelope JSON text, rejecting duplicate keys, floats, NaN and Infinity."""

    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ManifestError("duplicate key in JSON object")
        return obj

    def reject_number(token):
        raise ManifestError(f"floating-point or non-finite number not allowed: {token}")

    try:
        value = json.loads(
            text, object_pairs_hook=unique_object, parse_float=reject_number, parse_constant=reject_number
        )
    except ManifestError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ManifestError("not valid JSON") from exc
    if not isinstance(value, dict):
        raise ManifestError("envelope must be a JSON object")
    return value


@dataclass(frozen=True)
class VerifiedManifest:
    manifest: Manifest
    payload: dict
    key_id: str
    image_checked: bool  # False: the signature is good but no image was compared


TrustedKeys = Union[Ed25519PublicKey, Mapping[str, Ed25519PublicKey]]


def verify_envelope(
    envelope: Mapping[str, Any], trusted_keys: TrustedKeys, image_bytes: Optional[bytes] = None
) -> VerifiedManifest:
    """Check schema, key, signature and (when given) the PNG bytes. Raises on any failure.

    ``trusted_keys`` is one public key, or a ``{key_id: public_key}`` mapping,
    obtained by the caller from somewhere it trusts.
    """
    if not isinstance(envelope, Mapping) or set(envelope) != _ENVELOPE_KEYS:
        raise ManifestError(f"envelope must have exactly the keys {sorted(_ENVELOPE_KEYS)}")
    version = envelope["envelope_version"]
    if type(version) is not int or version != ENVELOPE_VERSION:
        raise ManifestError("unsupported envelope_version")
    if envelope["signature_alg"] != SIGNATURE_ALG:
        raise ManifestError("unsupported signature_alg")
    payload = envelope["payload"]
    manifest = validate_payload(payload)
    key_id = envelope["key_id"]
    if key_id != manifest.key_id:
        raise ManifestError("envelope key_id differs from the signed key_id")

    if isinstance(trusted_keys, Ed25519PublicKey):
        public_key = trusted_keys
    else:
        public_key = trusted_keys.get(key_id)
    if not isinstance(public_key, Ed25519PublicKey) or key_id_for(public_key) != key_id:
        raise UntrustedKeyError(f"no trusted key matches key_id {key_id}")

    try:
        signature = base64.b64decode(envelope["signature"], validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise SignatureError("signature is not valid base64") from None
    if base64.b64encode(signature).decode("ascii") != envelope["signature"]:
        raise SignatureError("signature base64 is not canonical")
    data = canonical_json(payload)
    try:
        public_key.verify(signature, SIGNING_CONTEXT + data)
    except InvalidSignature:
        raise SignatureError("signature does not match the payload") from None

    if image_bytes is not None and sha256_hex(image_bytes) != manifest.image.sha256:
        raise ImageMismatchError("PNG bytes do not match the signed SHA-256")
    return VerifiedManifest(manifest, json.loads(data), key_id, image_bytes is not None)
