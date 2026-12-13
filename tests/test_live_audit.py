"""OPT-IN check of migration 003 against a REAL Supabase project.

Skipped unless ``GENSTUDIO_LIVE_AUDIT_CHECK=1``. When enabled it WRITES to the
project named in .env: one temporary ``runs`` row plus a few samples, all removed
afterwards (deleting the run cascades). It signs with a throwaway key, not yours.

Needs SUPABASE_URL, SUPABASE_SERVICE_KEY and SUPABASE_ANON_KEY. Run ONLY this file::

    GENSTUDIO_LIVE_AUDIT_CHECK=1 .venv/bin/python -m pytest tests/test_live_audit.py -v
"""
from __future__ import annotations

import copy
import os
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from api.sample_log import (
    RPC_NAME,
    SampleConflictError,
    SampleLogError,
    get_sample_audit,
    log_sample,
    prepare_sample,
    verify_sample_audit,
)
from tests.audit_helpers import new_signer, png, sample_kwargs

pytestmark = pytest.mark.skipif(
    os.environ.get("GENSTUDIO_LIVE_AUDIT_CHECK") != "1",
    reason="Opt-in: set GENSTUDIO_LIVE_AUDIT_CHECK=1 (writes to real Supabase).",
)


@pytest.fixture(scope="module")
def live():
    from dotenv import load_dotenv
    from supabase import create_client

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    names = ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "SUPABASE_ANON_KEY")
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.fail(f"missing environment variables: {', '.join(missing)}")
    url, service_key, anon_key = (os.environ[n] for n in names)
    service, anon = create_client(url, service_key), create_client(url, anon_key)
    run = (
        service.table("runs")
        .insert(
            {
                "model_family": "vae",
                "hyperparameters": {"purpose": "temporary live audit check"},
                "training_duration": 0,
            }
        )
        .execute()
        .data[0]
    )
    try:
        yield {"service": service, "anon": anon, "run_id": run["id"], "signer": new_signer()}
    finally:
        service.table("runs").delete().eq("id", run["id"]).execute()


def _record(live, **overrides):
    return prepare_sample(signer=live["signer"], **sample_kwargs(run_id=live["run_id"], **overrides))


def _sample_rows(live, sample_id):
    return live["service"].table("samples").select("id").eq("id", sample_id).execute().data


def _code(call) -> str:
    from postgrest.exceptions import APIError

    with pytest.raises(APIError) as caught:
        call()
    return caught.value.code


def test_log_retrieve_verify_and_retry(live):
    record = _record(live)
    assert log_sample(record, live["service"]) == record.sample_id
    for role in ("service", "anon"):  # anon may read the audit trail
        audit = get_sample_audit(record.sample_id, live[role])
        verify_sample_audit(audit, live["signer"].public_key, png(10))

    assert log_sample(record, live["service"]) == record.sample_id  # identical retry
    conflicting = _record(live, sample_id=record.sample_id, seed=record.generation_seed + 1)
    with pytest.raises(SampleConflictError):
        log_sample(conflicting, live["service"])
    after = get_sample_audit(record.sample_id, live["service"])
    assert after["manifest"]["signed_manifest_json"] == record.signed_manifest
    assert after["sample"]["generation_seed"] == record.generation_seed


def test_disagreeing_row_is_rejected(live):
    record = _record(live)
    with pytest.raises(SampleLogError):
        log_sample(replace(record, sample_hash="0" * 64), live["service"])
    assert _sample_rows(live, record.sample_id) == []


def test_failed_manifest_insert_rolls_back_the_sample(live):
    record = _record(live)
    params = record.rpc_params()
    # Passes the function's checks, inserts the sample, then violates the
    # manifest table's non-empty signature_alg constraint.
    envelope = copy.deepcopy(params["p_signed_manifest"])
    envelope["signature_alg"] = envelope["payload"]["signature_alg"] = ""
    params["p_signed_manifest"] = envelope
    from postgrest.exceptions import APIError

    with pytest.raises(APIError) as caught:
        live["service"].rpc(RPC_NAME, params).execute()
    assert caught.value.code == "23514"
    assert "provenance_alg_nonempty_check" in caught.value.message
    assert _sample_rows(live, record.sample_id) == []


def test_anon_cannot_write_or_execute(live):
    anon = live["anon"]
    existing = _record(live)
    log_sample(existing, live["service"])
    fresh = _record(live)

    assert _code(lambda: anon.rpc(RPC_NAME, fresh.rpc_params()).execute()) == "42501"
    row = {
        "id": str(uuid.uuid4()),
        "run_id": live["run_id"],
        "sample_hash": fresh.sample_hash,
        "generation_seed": 1,
        "denoising_steps_or_latent_summary": {},
        "thumbnail_b64": fresh.thumbnail_b64,
    }
    manifest = {"sample_id": existing.sample_id, "signed_manifest_json": {}, "signature_alg": "x"}
    assert _code(lambda: anon.table("samples").insert(row).execute()) == "42501"
    assert _code(lambda: anon.table("provenance_manifests").insert(manifest).execute()) == "42501"
    assert _code(lambda: anon.table("samples").delete().eq("id", existing.sample_id).execute()) == "42501"
    assert (
        _code(
            lambda: anon.table("provenance_manifests")
            .update({"signature_alg": "x"})
            .eq("sample_id", existing.sample_id)
            .execute()
        )
        == "42501"
    )
    assert _sample_rows(live, fresh.sample_id) == []
    verify_sample_audit(get_sample_audit(existing.sample_id, live["service"]), live["signer"].public_key)
