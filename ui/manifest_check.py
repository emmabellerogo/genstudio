"""Optional signature check of a stored manifest, against a key configured in the UI.

The trusted public key comes from the UI's own secrets, never from the API or the
database. Uses ``api.provenance`` (pure cryptography + pydantic, no ML code).
"""
from __future__ import annotations

import hashlib

from audit_store import thumbnail_bytes

NOT_CHECKED, VERIFIED, FAILED = "not_checked", "verified", "failed"


def check_manifest(audit: dict, public_key_pem: str) -> tuple[str, str]:
    """``(status, explanation)``. VERIFIED only if signature AND stored columns agree."""
    manifest_row = audit.get("manifest")
    if not manifest_row:
        return FAILED, "This sample has no stored manifest. That is an integrity failure."
    if not public_key_pem:
        return NOT_CHECKED, (
            "Signature NOT verified: no trusted public key (PROVENANCE_PUBLIC_KEY) is configured."
        )
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        from api.provenance import ProvenanceError, verify_envelope
    except ImportError:
        return NOT_CHECKED, "Signature NOT verified: the verification library is not installed."
    try:
        key = load_pem_public_key(public_key_pem.encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError
    except (ValueError, TypeError):
        return NOT_CHECKED, "Signature NOT verified: PROVENANCE_PUBLIC_KEY is not an Ed25519 public key."
    try:
        result = verify_envelope(manifest_row["signed_manifest_json"], key)
    except ProvenanceError as exc:
        return FAILED, f"Verification FAILED: {exc}"

    sample, payload = audit["sample"], result.payload
    thumbnail = thumbnail_bytes(sample.get("thumbnail_b64"))
    checks = {
        "sample id": (sample.get("id"), payload["sample_id"]),
        "manifest sample id": (manifest_row.get("sample_id"), payload["sample_id"]),
        "run id": (sample.get("run_id"), payload["run_id"]),
        "image hash": (sample.get("sample_hash"), payload["image"]["sha256"]),
        "seed": (sample.get("generation_seed"), payload["seed"]),
        "generation settings": (sample.get("denoising_steps_or_latent_summary"), payload["generation"]),
        "thumbnail": (thumbnail and hashlib.sha256(thumbnail).hexdigest(), payload["thumbnail"]["sha256"]),
        "signature algorithm": (manifest_row.get("signature_alg"), payload["signature_alg"]),
    }
    wrong = [name for name, (stored, signed) in checks.items() if stored != signed]
    if wrong:
        return FAILED, f"Stored columns disagree with the signed manifest: {', '.join(wrong)}."
    return VERIFIED, (
        f"Signature verified with the configured trusted key ({result.key_id}) and the stored row "
        "agrees with the signed payload. The full image was not checked; upload it below to compare."
    )
