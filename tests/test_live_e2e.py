"""OPT-IN end-to-end check: real checkpoints, registered runs, your signing key, real Supabase.

Skipped unless ``GENSTUDIO_LIVE_E2E=1``. Before running it: apply migrations
001-005, register both models and put the printed ids in ``.env``.

It WRITES 4 samples and 4 manifests that STAY in the project (the backend has no
delete privilege on them). It does not register, train or evaluate anything::

    GENSTUDIO_LIVE_E2E=1 .venv/bin/python -m pytest tests/test_live_e2e.py -v -s

The API runs in-process (no uvicorn, no Render).
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("GENSTUDIO_LIVE_E2E") != "1",
    reason="Opt-in: set GENSTUDIO_LIVE_E2E=1 (writes permanent rows to real Supabase).",
)


def test_live_end_to_end():
    from fastapi.testclient import TestClient

    from api import db, model_registry  # importing api.db loads .env
    from api.main import app
    from api.signing_keys import DEFAULT_KEY_DIR, PUBLIC_NAME, load_public_key
    from tests.e2e_checks import run_e2e_checks

    names = ["SUPABASE_URL", "SUPABASE_SERVICE_KEY"] + [
        f"GENSTUDIO_{f}_{kind}" for f in ("VAE", "DDPM") for kind in ("CHECKPOINT", "RUN_ID")
    ]
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.fail(f"missing environment variables: {', '.join(missing)}")

    # Trust comes from the public key file, not from the server's /public-key.
    trusted = load_public_key(
        os.environ.get("GENSTUDIO_TRUSTED_PUBLIC_KEY_FILE") or DEFAULT_KEY_DIR / PUBLIC_NAME
    )
    expected = {}
    for family in model_registry.FAMILIES:
        path = os.environ[f"GENSTUDIO_{family.upper()}_CHECKPOINT"]
        _, sha256 = model_registry.read_checkpoint_bytes(model_registry.REPO_ROOT / path)
        expected[family] = (model_registry.configured_run_id(family), sha256)

    model_registry.clear_cache()
    with TestClient(app) as client:
        for sample_id in run_e2e_checks(client, trusted, expected, db.get_client()):
            print("verified sample", sample_id)
