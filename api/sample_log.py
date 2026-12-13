"""Audited sample logging: sign once, then insert sample + manifest atomically.

Usage (the future sampling endpoints)::

    record = prepare_sample(png_bytes=png, run_id=..., checkpoint_sha256=...,
                            seed=..., generation=ddpm_settings(...))
    sample_id = log_sample(record)   # raises -> do NOT report a successful generation
    return png                       # the full PNG only ever lives in memory

Retrying: call ``log_sample`` again with the SAME record. Preparing a new one
changes the timestamp and signature, which is rejected as a conflict for an
existing ``sample_id``.

``api.db`` is imported lazily because importing it loads ``.env``.
"""
from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional

from api.provenance import (
    ImageMismatchError,
    ProvenanceError,
    Signer,
    TrustedKeys,
    VerifiedManifest,
    build_payload,
    sha256_hex,
    sign_manifest,
    verify_envelope,
)
from api.signing_keys import load_signer
from api.thumbnails import ThumbnailError, check_thumbnail_b64, make_thumbnail

RPC_NAME = "log_sample_with_manifest"
CONFLICT_CODE = "GS409"  # raised by migration 003
DATASET_MNIST = "mnist"
_SAMPLE_COLS = (
    "id,run_id,sample_hash,generation_seed,denoising_steps_or_latent_summary,thumbnail_b64,created_at"
)
_MANIFEST_COLS = "sample_id,signed_manifest_json,signature_alg,signed_at"


class SampleLogError(RuntimeError):
    """The audit record was not confirmed: treat the whole operation as failed."""


class SampleConflictError(SampleLogError):
    """``sample_id`` already holds different content; the original was not changed."""


class MissingManifestError(SampleLogError):
    """A stored sample has no manifest: an integrity failure, not an outage."""


class AuditIntegrityError(ProvenanceError):
    """Stored rows disagree with each other or with the signed manifest."""


@dataclass(frozen=True)
class SampleRecord:
    """Exactly what is persisted. No full image and no key material."""

    sample_id: str
    run_id: int
    sample_hash: str
    generation_seed: int
    summary: dict
    thumbnail_b64: str
    signed_manifest: dict

    def rpc_params(self) -> dict:
        return copy.deepcopy(
            {
                "p_sample_id": self.sample_id,
                "p_run_id": self.run_id,
                "p_sample_hash": self.sample_hash,
                "p_generation_seed": self.generation_seed,
                "p_summary": self.summary,
                "p_thumbnail_b64": self.thumbnail_b64,
                "p_signed_manifest": self.signed_manifest,
            }
        )


def prepare_sample(
    *,
    png_bytes: bytes,
    run_id: int,
    checkpoint_sha256: str,
    seed: int,
    generation: Mapping[str, Any],
    dataset: str = DATASET_MNIST,
    signer: Optional[Signer] = None,
    sample_id: Optional[str] = None,
    created_at: Optional[datetime] = None,
) -> SampleRecord:
    """Hash, thumbnail and sign one generated PNG. Writes nothing.

    With ``signer=None`` the key comes from the environment; missing
    configuration raises ``SigningConfigError``.
    """
    signer = signer or load_signer()
    sample_id = str(uuid.uuid4()) if sample_id is None else str(uuid.UUID(str(sample_id)))
    thumbnail_b64 = make_thumbnail(png_bytes)
    envelope = sign_manifest(
        build_payload(
            sample_id=sample_id,
            run_id=run_id,
            checkpoint_sha256=checkpoint_sha256,
            dataset=dataset,
            seed=seed,
            generation=generation,
            png_bytes=png_bytes,
            thumbnail_png=check_thumbnail_b64(thumbnail_b64),
            created_at=created_at,
        ),
        signer,
    )
    payload = envelope["payload"]
    return SampleRecord(
        sample_id=sample_id,
        run_id=payload["run_id"],
        sample_hash=payload["image"]["sha256"],
        generation_seed=payload["seed"],
        summary=copy.deepcopy(payload["generation"]),
        thumbnail_b64=thumbnail_b64,
        signed_manifest=envelope,
    )


def _client(client):
    if client is not None:
        return client
    from api import db

    return db.get_client()


def log_sample(record: SampleRecord, client=None) -> str:
    """Insert sample + manifest in one database transaction; return the sample_id."""
    check_thumbnail_b64(record.thumbnail_b64)  # enforced here as well as in Postgres
    try:
        response = _client(client).rpc(RPC_NAME, record.rpc_params()).execute()
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code == CONFLICT_CODE:
            raise SampleConflictError(
                f"sample {record.sample_id} already exists with different content"
            ) from exc
        raise SampleLogError(
            f"logging sample {record.sample_id} failed ({type(exc).__name__}, code={code}); "
            "it may be retried with the same record"
        ) from exc
    if response.data != record.sample_id:
        raise SampleLogError(f"logging sample {record.sample_id} was not confirmed by the database")
    return record.sample_id


def get_sample_audit(sample_id: str, client=None) -> Optional[dict]:
    """``{"sample": row, "manifest": row}`` for a sample_id, or ``None`` if unknown.

    Retrieval only: call :func:`verify_sample_audit` before trusting the contents.
    """
    sample_id = str(uuid.UUID(str(sample_id)))
    try:
        api = _client(client)
        samples = api.table("samples").select(_SAMPLE_COLS).eq("id", sample_id).limit(1).execute().data
        if not samples:
            return None
        manifests = (
            api.table("provenance_manifests")
            .select(_MANIFEST_COLS)
            .eq("sample_id", sample_id)
            .limit(1)
            .execute()
            .data
        )
    except Exception as exc:
        raise SampleLogError(f"could not retrieve sample {sample_id} ({type(exc).__name__})") from exc
    if not manifests:
        raise MissingManifestError(f"sample {sample_id} has no manifest (integrity failure)")
    return {"sample": samples[0], "manifest": manifests[0]}


def verify_sample_audit(
    audit: Mapping[str, Any], trusted_keys: TrustedKeys, image_bytes: Optional[bytes] = None
) -> VerifiedManifest:
    """Verify the signature AND that the unsigned database columns agree with it."""
    sample, row = audit["sample"], audit["manifest"]
    result = verify_envelope(row["signed_manifest_json"], trusted_keys, image_bytes)
    payload = result.payload
    try:
        thumbnail_hash = sha256_hex(check_thumbnail_b64(sample["thumbnail_b64"]))
    except ThumbnailError as exc:
        raise AuditIntegrityError(f"stored thumbnail is invalid: {exc}") from exc
    checks = {
        "sample id": (sample["id"], payload["sample_id"]),
        "manifest sample_id": (row["sample_id"], payload["sample_id"]),
        "run_id": (sample["run_id"], payload["run_id"]),
        "sample_hash": (sample["sample_hash"], payload["image"]["sha256"]),
        "generation_seed": (sample["generation_seed"], payload["seed"]),
        "generation settings": (sample["denoising_steps_or_latent_summary"], payload["generation"]),
        "thumbnail": (thumbnail_hash, payload["thumbnail"]["sha256"]),
        "signature_alg": (row["signature_alg"], payload["signature_alg"]),
    }
    wrong = [name for name, (stored, signed) in checks.items() if stored != signed]
    if wrong:
        raise AuditIntegrityError(f"stored columns disagree with the signed manifest: {', '.join(wrong)}")
    return result


__all__ = [
    "AuditIntegrityError",
    "ImageMismatchError",
    "MissingManifestError",
    "SampleConflictError",
    "SampleLogError",
    "SampleRecord",
    "get_sample_audit",
    "log_sample",
    "prepare_sample",
    "verify_sample_audit",
]
