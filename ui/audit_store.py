"""READ-ONLY Supabase access with the anon key. SELECT only; no Streamlit here."""
from __future__ import annotations

import base64
import binascii
import json
import uuid
from typing import Optional

from supabase import create_client
from supabase.lib.client_options import ClientOptions

SAMPLE_COLS = (
    "id,run_id,sample_hash,generation_seed,denoising_steps_or_latent_summary,thumbnail_b64,created_at"
)
MANIFEST_COLS = "sample_id,signed_manifest_json,signature_alg,signed_at"
RUN_COLS = "id,model_family,hyperparameters,training_duration,fid,is_score,created_at"
MAX_THUMBNAIL_B64 = 4096


class AuditError(Exception):
    """Safe to display: never contains URLs or keys."""


def check_anon_key(key: str) -> None:
    """Refuse a secret or service-role key, which would bypass row-level security."""
    if key.startswith("sb_secret_"):
        raise AuditError("SUPABASE_ANON_KEY holds a secret key. Use the public anon key only.")
    parts = key.split(".")
    if len(parts) == 3:  # legacy JWT keys carry their role
        try:
            claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
            role = claims.get("role")
        except (ValueError, binascii.Error, AttributeError):
            role = None
        if role is not None and role != "anon":
            raise AuditError("SUPABASE_ANON_KEY is not an anon key. Use the public anon key only.")


def make_client(url: str, key: str):
    if not url or not key:
        raise AuditError("SUPABASE_URL and SUPABASE_ANON_KEY are not configured.")
    check_anon_key(key)
    try:
        return create_client(url, key, options=ClientOptions(postgrest_client_timeout=10))
    except Exception as exc:
        raise AuditError(f"Could not set up the database client ({type(exc).__name__}).") from None


def _failed(exc: Exception) -> AuditError:
    code = getattr(exc, "code", None)
    suffix = f", code {code}" if code else ""
    return AuditError(f"The audit database could not be read ({type(exc).__name__}{suffix}).")


def list_samples(client, limit: int, offset: int) -> tuple[list, int]:
    """One page, newest first, and the total number of samples."""
    try:
        response = (
            client.table("samples")
            .select(SAMPLE_COLS, count="exact")
            .order("created_at", desc=True)
            .order("id")
            .range(offset, offset + limit - 1)
            .execute()
        )
    except Exception as exc:
        if getattr(exc, "code", None) != "PGRST103":  # offset past the last row
            raise _failed(exc) from None
        return [], offset
    rows = response.data or []
    return rows, response.count if response.count is not None else offset + len(rows)


def parse_sample_id(text: str) -> str:
    try:
        return str(uuid.UUID(text.strip()))
    except (ValueError, AttributeError):
        raise AuditError("A sample id is a UUID such as 123e4567-e89b-12d3-a456-426614174000.") from None


def get_sample(client, sample_id: str) -> Optional[dict]:
    """``{"sample", "manifest", "run"}``; None if unknown. ``manifest`` may be None."""
    sample_id = parse_sample_id(sample_id)

    def first(table: str, columns: str, column: str, value):
        rows = client.table(table).select(columns).eq(column, value).limit(1).execute().data
        return rows[0] if rows else None

    try:
        sample = first("samples", SAMPLE_COLS, "id", sample_id)
        if sample is None:
            return None
        manifest = first("provenance_manifests", MANIFEST_COLS, "sample_id", sample_id)
        run = first("runs", RUN_COLS, "id", sample["run_id"])
    except Exception as exc:
        raise _failed(exc) from None
    return {"sample": sample, "manifest": manifest, "run": run}


def thumbnail_bytes(text) -> Optional[bytes]:
    if not isinstance(text, str) or len(text) > MAX_THUMBNAIL_B64:
        return None
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if raw.startswith(b"\x89PNG\r\n\x1a\n") else None
