"""Offline tests for thumbnails and the logging/retrieval helpers.

The database here is MOCKED. These tests show what the Python code sends and how
it reacts to responses; they say nothing about the SQL in migration 003. Real
Postgres behaviour is checked only by tests/test_live_audit.py (opt-in).
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from postgrest import SyncPostgrestClient
from postgrest.utils import SyncClient

from api import sample_log
from api.provenance import ImageMismatchError, sha256_hex, verify_envelope
from api.sample_log import (
    AuditIntegrityError,
    SampleConflictError,
    SampleLogError,
    get_sample_audit,
    log_sample,
    prepare_sample,
    verify_sample_audit,
)
from api.thumbnails import MAX_THUMBNAIL_B64_BYTES, ThumbnailError, check_thumbnail_b64, make_thumbnail
from tests.audit_helpers import new_signer, png, sample_kwargs


@pytest.fixture(scope="module")
def signer():
    return new_signer()


@pytest.fixture
def record(signer):
    return prepare_sample(signer=signer, **sample_kwargs())


def _client(handler) -> SyncPostgrestClient:
    """The REAL postgrest client with only the HTTP transport faked."""
    client = SyncPostgrestClient("http://db.invalid")
    client.session = SyncClient(base_url="http://db.invalid", transport=httpx.MockTransport(handler))
    return client


def _error(status, code, message="boom"):
    return lambda request: httpx.Response(
        status, json={"code": code, "message": message, "details": None, "hint": None}
    )


# ------------------------------------------------------------ thumbnails
def test_large_noisy_image_becomes_a_small_thumbnail():
    pixels = np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", dpi=(300, 300))
    encoded = make_thumbnail(buffer.getvalue())
    assert len(encoded.encode()) <= MAX_THUMBNAIL_B64_BYTES
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert image.format == "PNG" and image.size == (14, 11) and "dpi" not in image.info


def _noisy_png(width, height):
    pixels = np.random.default_rng(2).integers(0, 256, (height, width), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def test_generated_28x28_image_is_stored_as_a_smaller_preview(signer):
    full = _noisy_png(28, 28)
    record = prepare_sample(signer=signer, **sample_kwargs(png_bytes=full))
    preview = base64.b64decode(record.thumbnail_b64)
    assert Image.open(io.BytesIO(preview)).size == (14, 14)
    assert len(record.thumbnail_b64.encode()) <= MAX_THUMBNAIL_B64_BYTES

    payload = record.signed_manifest["payload"]
    assert payload["image"]["sha256"] == record.sample_hash == sha256_hex(full)
    assert payload["thumbnail"]["sha256"] == sha256_hex(preview)
    assert payload["image"]["sha256"] != payload["thumbnail"]["sha256"]
    verify_envelope(record.signed_manifest, signer.public_key, full)
    with pytest.raises(ImageMismatchError):  # the preview is not the returned image
        verify_envelope(record.signed_manifest, signer.public_key, preview)


@pytest.mark.parametrize("width,height", [(15, 15), (28, 28), (15, 1), (1, 15)])
def test_preview_over_14_pixels_is_rejected(width, height):
    with pytest.raises(ThumbnailError, match="14x14"):
        check_thumbnail_b64(base64.b64encode(_noisy_png(width, height)).decode())


def _png_of_length(length):
    """A valid 14x14 PNG padded to exactly ``length`` bytes with a text chunk."""

    def build(padding):
        info = PngImagePlugin.PngInfo()
        info.add_text("p", "x" * padding)
        buffer = io.BytesIO()
        Image.new("L", (14, 14)).save(buffer, format="PNG", pnginfo=info)
        return buffer.getvalue()

    raw = build(length - len(build(0)))
    assert len(raw) == length
    return raw


def test_thumbnail_limit_is_on_the_base64_text():
    at_limit = base64.b64encode(_png_of_length(3072)).decode()
    assert len(at_limit) == 4096 and check_thumbnail_b64(at_limit)
    with pytest.raises(ThumbnailError, match="4096"):
        check_thumbnail_b64(base64.b64encode(_png_of_length(3073)).decode())
    for bad in ("not base64!", base64.b64encode(b"GIF89a").decode()):
        with pytest.raises(ThumbnailError):
            check_thumbnail_b64(bad)
    with pytest.raises(ThumbnailError):
        make_thumbnail(b"\x89PNG\r\n\x1a\ntruncated")


def test_oversized_thumbnail_is_never_submitted(record):
    calls = []
    bad = type(record)(**{**record.__dict__, "thumbnail_b64": "A" * 4097})
    with pytest.raises(ThumbnailError):
        log_sample(bad, _client(lambda request: calls.append(request)))
    assert not calls


# ------------------------------------------------------------ logging
def test_log_sends_hash_and_thumbnail_but_never_the_full_png(signer):
    pixels = np.random.default_rng(1).integers(0, 256, (112, 112), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    record = prepare_sample(signer=signer, **sample_kwargs(png_bytes=buffer.getvalue()))
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=record.sample_id)  # scalar RPC result

    assert log_sample(record, _client(handler)) == record.sample_id
    (request,) = seen
    assert request.method == "POST" and request.url.path.endswith("/rpc/log_sample_with_manifest")
    body = json.loads(request.content)
    assert body == record.rpc_params()
    assert base64.b64encode(buffer.getvalue())[:100] not in request.content
    assert b"PRIVATE" not in request.content
    assert body["p_sample_hash"] == body["p_signed_manifest"]["payload"]["image"]["sha256"]


def test_retry_resends_the_identical_record(record):
    bodies = []

    def handler(request):
        bodies.append(request.content)
        if len(bodies) == 1:
            raise httpx.ReadTimeout("lost response", request=request)
        return httpx.Response(200, json=record.sample_id)

    client = _client(handler)
    with pytest.raises(SampleLogError, match="same record"):
        log_sample(record, client)
    assert log_sample(record, client) == record.sample_id
    assert bodies[0] == bodies[1]


def test_conflict_maps_to_its_own_error(record):
    with pytest.raises(SampleConflictError):
        log_sample(record, _client(_error(400, "GS409")))


@pytest.mark.parametrize(
    "handler",
    [
        _error(400, "22023"),
        _error(401, "42501"),
        _error(404, "PGRST202"),
        lambda request: httpx.Response(502, content=b"<html>bad gateway</html>"),
        lambda request: httpx.Response(200, json=str(uuid.uuid4())),  # some other id
        lambda request: httpx.Response(200, json=None),
    ],
)
def test_any_unconfirmed_log_is_a_failure(record, handler):
    with pytest.raises(SampleLogError):
        log_sample(record, _client(handler))


def test_outage_is_a_failure(record):
    def handler(request):
        raise httpx.ConnectError("supabase down", request=request)

    with pytest.raises(SampleLogError):
        log_sample(record, _client(handler))


# ------------------------------------------------------------ retrieval
def _rows(record):
    sample = {
        "id": record.sample_id,
        "run_id": record.run_id,
        "sample_hash": record.sample_hash,
        "generation_seed": record.generation_seed,
        "denoising_steps_or_latent_summary": record.summary,
        "thumbnail_b64": record.thumbnail_b64,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    manifest = {
        "sample_id": record.sample_id,
        "signed_manifest_json": record.signed_manifest,
        "signature_alg": "Ed25519",
        "signed_at": "2026-01-01T00:00:00+00:00",
    }
    return copy.deepcopy({"sample": sample, "manifest": manifest})


def _table_handler(sample_rows, manifest_rows):
    def handler(request):
        rows = manifest_rows if request.url.path.endswith("/provenance_manifests") else sample_rows
        return httpx.Response(200, json=rows)

    return handler


def test_retrieve_and_verify(signer, record):
    rows = _rows(record)
    audit = get_sample_audit(record.sample_id, _client(_table_handler([rows["sample"]], [rows["manifest"]])))
    assert verify_sample_audit(audit, signer.public_key, png(10)).image_checked


@pytest.mark.parametrize(
    "table,column,value",
    [
        ("sample", "run_id", 8),
        ("sample", "sample_hash", "0" * 64),
        ("sample", "generation_seed", 124),
        ("sample", "denoising_steps_or_latent_summary", {}),
        ("sample", "thumbnail_b64", make_thumbnail(png(200))),
        ("sample", "id", "00000000-0000-4000-8000-000000000009"),
        ("manifest", "signature_alg", "none"),
    ],
)
def test_edited_database_column_is_detected(signer, record, table, column, value):
    audit = _rows(record)
    audit[table][column] = value
    with pytest.raises(AuditIntegrityError):
        verify_sample_audit(audit, signer.public_key)


def test_unknown_sample_missing_manifest_and_outage(record):
    assert get_sample_audit(record.sample_id, _client(_table_handler([], []))) is None
    with pytest.raises(SampleLogError, match="no manifest"):
        get_sample_audit(record.sample_id, _client(_table_handler([_rows(record)["sample"]], [])))
    with pytest.raises(SampleLogError):
        get_sample_audit(record.sample_id, _client(_error(500, "XX000")))
    with pytest.raises(ValueError):
        get_sample_audit("not-a-uuid", _client(_table_handler([], [])))


# ------------------------------------------------------------ safety
def test_importing_audit_modules_does_not_load_dotenv():
    """api.db loads .env; importing it at collection would un-skip the legacy live test."""
    code = (
        "import sys, api.sample_log, api.signing_keys, tests.audit_helpers, tests.test_live_audit;"
        "sys.exit('api.db' in sys.modules)"
    )
    root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUPABASE_")}
    assert subprocess.run([sys.executable, "-c", code], cwd=root, env=env).returncode == 0
    assert sample_log.RPC_NAME == "log_sample_with_manifest"
